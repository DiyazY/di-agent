"""Evaluation harness: predictions JSONL + labelgen dataset JSONL -> JSON summary.

    python ladder-study/eval/harness.py --dataset data/tier1/val.jsonl \
        --predictions runs/gbt.jsonl --out results/gbt.json [--items-out items.jsonl] \
        [--reweight '{"plain": 0.6, "shared_driver": 0.2, ...}' | --reweight weights.json]

Metrics are computed per (model_id, technique, seed), overall and per stratum
(labelgen's ``stratum``); ``--reweight`` adds overall metrics reweighted to a target
stratum mix next to those of the generated mix. The dataset, prediction
and items-out record schemas are in SCHEMA.md (labelgen's record is canonical:
predictions join on the dataset ``id``); README.md gives the plan section each
metric comes from.

Held-out rule (plan, Task 0.11): until pre-registration no model is evaluated on
the ``saturation`` or ``twin`` families or on the real set. The harness refuses,
with a hard error, any dataset file under a path component starting with
``real`` or any record with ``source == "real"``, and any evaluated item whose
family is held out -- unless ``--allow-heldout`` is passed.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Callable, Optional

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import metrics as M  # noqa: E402
from gate import GateResult, GateUnavailable, LabelgenGate  # noqa: E402

HELDOUT_FAMILIES = frozenset({"saturation", "twin"})


class HeldOutError(RuntimeError):
    """Evaluation on held-out data before pre-registration."""


class DataError(ValueError):
    pass


# --- loading -------------------------------------------------------------------

def read_jsonl(path: str) -> list[dict]:
    out = []
    with open(path, encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError as e:
                raise DataError(f"{path}:{n}: not JSON: {e}") from e
    return out


def is_real_file(path: str) -> bool:
    parts = list(Path(path).parts) + list(Path(path).resolve().parts)
    return any(p.lower().startswith("real") for p in parts)


REQUIRED_FIELDS = ("id", "candidate_id", "scenario", "family", "seed", "from", "to", "undirected", "label",
                   "tier0")


def item_key(rec: dict) -> str:
    """The join key: labelgen's ``id`` (``<scenario key>/<candidate_id>``).
    ``candidate_id`` is *not* a key -- the same pair recurs across scenarios."""
    k = rec.get("id")
    if k is None or k == "":
        raise DataError(f"dataset record has no id (labelgen schema, see SCHEMA.md): "
                        f"{ {f: rec.get(f) for f in ('candidate_id', 'scenario', 'family')} }")
    return str(k)


def _check_record(rec: dict, path: str) -> None:
    missing = [f for f in REQUIRED_FIELDS if f not in rec]
    if missing:
        raise DataError(f"{path}: record {rec.get('id')!r} lacks {missing} (labelgen schema, see SCHEMA.md)")
    if not isinstance(rec["tier0"], dict) or not isinstance(rec["tier0"].get("settled"), bool):
        raise DataError(f"{path}: record {rec['id']!r}: tier0 must be an object with a boolean 'settled'")
    if rec["undirected"] and "label_reverse" not in rec:
        raise DataError(f"{path}: undirected record {rec['id']!r} has no label_reverse")


def load_dataset(paths: list[str], allow_heldout: bool = False) -> dict[str, dict]:
    ds: dict[str, dict] = {}
    for p in paths:
        if is_real_file(p) and not allow_heldout:
            raise HeldOutError(f"{p} is a real-set file; the real set is untouched before pre-registration "
                               "(plan Task 0.11). Pass --allow-heldout only after the freeze.")
        for rec in read_jsonl(p):
            if rec.get("source") == "real" and not allow_heldout:
                raise HeldOutError(f"{p} holds real-set records (source=real); refused before pre-registration")
            k = item_key(rec)
            _check_record(rec, p)
            if k in ds:
                raise DataError(f"duplicate dataset item {k!r} ({p})")
            rec = dict(rec, _file=p)
            ds[k] = rec
    return ds


# --- scoring one item ------------------------------------------------------------

def _tier0(rec: dict) -> Optional[str]:
    """The tier-0 action if the pinned rules settled the candidate (labelgen
    ``tier0: {settled, rule, action, why}``; action is confirm or associate)."""
    t0 = rec.get("tier0") or {}
    if not t0.get("settled"):
        return None
    action = t0.get("action")
    if action not in (M.CONFIRM, M.ASSOCIATE):
        raise DataError(f"{rec['id']}: tier0 settled with unknown action {action!r}")
    return action


def _prob(pred: dict, undirected: bool) -> M.CausalProb:
    if "p_causal" in pred and pred.get("p_confirm") is None:
        pc = float(pred["p_causal"])
        if not 0 <= pc <= 1:
            raise DataError(f"p_causal out of [0,1] for {pred.get('item_id')}")
        return M.CausalProb(pc, 1.0, 1.0, False, True)
    try:
        return M.p_causal(float(pred["p_confirm"]), float(pred["p_reject"]), float(pred["p_defer"]),
                          option_mass=pred.get("option_mass"),
                          orientation_mass=pred.get("orientation_mass") if undirected else None)
    except KeyError as e:
        raise DataError(f"prediction {pred.get('item_id')} has neither p_causal nor p_confirm/p_reject/p_defer") from e


def _labels(rec: dict) -> tuple[str, Optional[str], bool]:
    undirected = bool(rec["undirected"])
    label, rev = rec["label"], rec.get("label_reverse") if undirected else None
    for lab in (label, rev) if undirected else (label,):
        if lab not in M.PRECEDENCE:
            raise DataError(f"{rec['id']}: label {lab!r} is not scorable (unlabelled candidates are excluded "
                            "from evaluation sets; see gen/split.py)")
    return label, rev, undirected


def score_item(pred: dict, rec: dict, gate: Optional[Callable], snapshots: Optional[str], level: str) -> dict:
    label, rev, undirected = _labels(rec)
    from_id, to_id = rec["from"], rec["to"]
    row = {"item_id": pred["item_id"], "candidate_id": rec["candidate_id"], "family": rec["family"],
           "scenario": rec["scenario"], "scenario_seed": rec["seed"],
           "session": rec.get("session"), "config": rec.get("config"),
           "label": M.candidate_label(label, rev, undirected), "undirected": undirected,
           "stratum": rec.get("stratum")}
    t0 = _tier0(rec)

    if "ladder_action" in pred:
        tier = int(pred.get("tier_reached", 0))
        action = pred["ladder_action"]
        if t0 is not None and (tier != 0 or action != t0):
            raise DataError(f"{pred['item_id']}: tier 0 settles this candidate as {t0!r}, but the ladder "
                            f"record says {action!r} at tier {tier}")
        eff = M.effective_action(level, tier, action)
        out = M.ladder_outcome(label, rev, undirected, eff, pred.get("ladder_from"), from_id, to_id)
        row.update(kind="ladder", action=eff, tier_reached=tier, outcome=out, utility=M.UTILITY_VALUE[out])
        return row

    tier = int(pred.get("tier", rec.get("tier", 1)))
    task = rec.get("task", "review")
    if task == "explain":
        g = _gate(pred, rec, gate, snapshots)
        val = (pred.get("answer") or {}).get("value") if isinstance(pred.get("answer"), dict) else None
        ok = M.explain_correct(val, rec["explain_truth"], rec.get("explain_tolerance", 0.0))
        row.update(kind="explain", gate_passed=g.passed, correct=ok, grounded_correct=M.grounded_correct(g.passed, ok))
        return row

    if t0 is not None:
        raise DataError(f"{pred['item_id']}: tier 0 settled this candidate ({t0}); it is not in tier-1 or "
                        "tier-2 sets")
    if tier not in (1, 2):
        raise DataError(f"{pred['item_id']}: tier must be 1 or 2, got {tier}")
    prob = _prob(pred, undirected)
    orientation = pred.get("orientation")
    fc = M.forced_choice(prob, label, rev, undirected, orientation, from_id, to_id)
    row.update(p_causal=prob.p_causal, option_mass=prob.option_mass, decision_share=prob.decision_share,
               low_mass=prob.low_mass, defined=prob.defined, confirm=fc.confirm, end=fc.end,
               correct=fc.correct, y_true=fc.y_true, y_pred=fc.y_pred,
               wrong_orientation=bool(prob.valid and fc.confirm and undirected and not fc.correct and fc.y_true == 1),
               no_orientation=bool(prob.valid and fc.confirm and undirected and not orientation))
    if tier == 1:
        row["kind"] = "tier1"
    else:
        g = _gate(pred, rec, gate, snapshots)
        row.update(kind="tier2", gate_passed=g.passed, grounded_correct=M.grounded_correct(g.passed, fc.correct))
    return row


def _gate(pred: dict, rec: dict, gate: Optional[Callable], snapshots: Optional[str]) -> GateResult:
    if gate is None:
        raise DataError("tier-2 items need a gate")
    if "answer" not in pred:
        raise DataError(f"tier-2 prediction {pred['item_id']} has no answer payload")
    sid = rec.get("snapshot_id")
    if not sid:
        raise DataError(f"tier-2 item {pred['item_id']} has no snapshot_id")
    base = snapshots or str(Path(rec["_file"]).resolve().parent.parent / "snapshots")
    path = os.path.join(base, sid if str(sid).endswith(".json") else f"{sid}.json")
    return gate(pred["answer"], path)


# --- aggregation ----------------------------------------------------------------------

def _median(xs):
    xs = [x for x in xs if x is not None]
    return statistics.median(xs) if xs else None


def _finite(x: float) -> Optional[float]:
    """NaN (e.g. macro-F1 on a single-class group) is written as null."""
    return x if x is not None and math.isfinite(x) else None


NO_STRATUM = "none"  # the strata key of rows whose record has no stratum


def _stratum(r: dict) -> str:
    return r.get("stratum") or NO_STRATUM


def _tier1_core(t1: list[dict], w=None) -> dict:
    """macro-F1, accuracy and Brier of tier-1 rows, under item weights ``w`` if given."""
    y, yp, p = [r["y_true"] for r in t1], [r["y_pred"] for r in t1], [r["p_causal"] for r in t1]
    if w is None:
        return {"macro_f1": _finite(M.macro_f1(y, yp)), "accuracy": sum(r["correct"] for r in t1) / len(t1),
                "brier": M.brier(p, y)}
    return {"macro_f1": _finite(M.weighted_macro_f1(y, yp, w)),
            "accuracy": M.weighted_mean([float(r["correct"]) for r in t1], w),
            "brier": M.weighted_brier(p, y, w)}


def summarise_strata(rows: list[dict]) -> dict:
    """Per stratum: the tier-1 metrics and label mix, and the ladder's mean utility."""
    out: dict = {}
    for s in sorted({_stratum(r) for r in rows}):
        rs = [r for r in rows if _stratum(r) == s]
        block: dict = {"n": len(rs), "labels": dict(sorted(Counter(r["label"] for r in rs).items()))}
        t1 = [r for r in rs if r["kind"] == "tier1"]
        if t1:
            block["tier1"] = {"n": len(t1), "n_positive": sum(r["y_true"] for r in t1), **_tier1_core(t1)}
        ld = [r for r in rs if r["kind"] == "ladder"]
        if ld:
            block["ladder"] = {"n": len(ld), "utility_mean": statistics.fmean(r["utility"] for r in ld)}
        out[s] = block
    return out


def summarise_reweighted(rows: list[dict], target: dict) -> dict:
    """Overall tier-1 and ladder metrics with each stratum given its ``target`` share
    (metrics.stratum_weights)."""
    out: dict = {}
    for kind in ("tier1", "ladder"):
        rs = [r for r in rows if r["kind"] == kind]
        if not rs:
            continue
        missing = [r["item_id"] for r in rs if not r.get("stratum")]
        if missing:
            raise DataError(f"--reweight needs a stratum on every record; {len(missing)} have none "
                            f"(e.g. {missing[:3]}): re-export with a labelgen that writes `stratum`")
        w, rep = M.stratum_weights([r["stratum"] for r in rs], target)
        block = {"n": len(rs), **rep}
        if kind == "tier1":
            block.update(_tier1_core(rs, w))
        else:
            block["utility_mean"] = M.weighted_mean([r["utility"] for r in rs], w)
        out[kind] = block
    return out


def summarise(rows: list[dict], preds: list[dict], level: str, reweight: Optional[dict] = None) -> dict:
    out: dict = {"n": len(rows), "families": dict(Counter(r["family"] for r in rows)),
                 "n_scenarios": len({r["scenario"] for r in rows})}
    t1 = [r for r in rows if r["kind"] == "tier1"]
    if t1:
        y, yp, p = [r["y_true"] for r in t1], [r["y_pred"] for r in t1], [r["p_causal"] for r in t1]
        out["tier1"] = {
            "n": len(t1), "n_positive": sum(y), "macro_f1": _finite(M.macro_f1(y, yp)),
            "ece_15_equal_mass": M.ece(p, y),
            "brier": M.brier(p, y), "accuracy": sum(r["correct"] for r in t1) / len(t1),
            "n_low_option_mass": sum(r["low_mass"] for r in t1), "n_undefined": sum(not r["defined"] for r in t1),
            "n_wrong_orientation": sum(r["wrong_orientation"] for r in t1),
            "n_undirected_confirm_without_orientation": sum(r["no_orientation"] for r in t1),
            "mean_option_mass": statistics.fmean(r["option_mass"] for r in t1),
            "mean_decision_share": statistics.fmean(r["decision_share"] for r in t1),
        }
    t2 = [r for r in rows if r["kind"] == "tier2"]
    if t2:
        out["tier2_review"] = {
            "n": len(t2), "grounded_correct_rate": M.grounded_correct_rate([r["gate_passed"] for r in t2],
                                                                           [r["correct"] for r in t2]),
            "gate_pass_rate": sum(r["gate_passed"] for r in t2) / len(t2),
            "forced_choice_accuracy": sum(r["correct"] for r in t2) / len(t2),
            "n_low_option_mass": sum(r["low_mass"] for r in t2),
        }
    ex = [r for r in rows if r["kind"] == "explain"]
    if ex:
        out["tier2_explain"] = {
            "n": len(ex), "grounded_correct_rate": sum(r["grounded_correct"] for r in ex) / len(ex),
            "gate_pass_rate": sum(r["gate_passed"] for r in ex) / len(ex),
            "answer_accuracy": sum(r["correct"] for r in ex) / len(ex),
        }
    if t2 or ex:
        both = t2 + ex
        out["tier2"] = {"n": len(both), "grounded_correct_rate": sum(r["grounded_correct"] for r in both) / len(both)}
    ld = [r for r in rows if r["kind"] == "ladder"]
    if ld:
        out["ladder"] = {
            "n": len(ld), "level": level, "utility_mean": statistics.fmean(r["utility"] for r in ld),
            "utility_total": sum(r["utility"] for r in ld),
            "escalation_rate": M.escalation_rate(r["tier_reached"] for r in ld),
            "outcomes": dict(Counter(r["outcome"] for r in ld)), "actions": dict(Counter(r["action"] for r in ld)),
        }
    out["strata"] = summarise_strata(rows)
    if reweight is not None:
        out["reweighted"] = summarise_reweighted(rows, reweight)
    out["cost"] = {
        "median_latency_ms": _median([p.get("latency_ms") for p in preds]),
        "peak_mem_mb": max((p["peak_mem_mb"] for p in preds if p.get("peak_mem_mb") is not None), default=None),
        "median_energy_j": _median([p.get("energy_j") for p in preds]),
    }
    return out


def evaluate(dataset: dict[str, dict], predictions: list[dict], gate: Optional[Callable] = None,
             snapshots: Optional[str] = None, level: str = "full", allow_heldout: bool = False,
             reweight: Optional[dict] = None) -> tuple[dict, list]:
    if level not in M.LEVELS:
        raise DataError(f"unknown level {level!r}")
    joined, seen = [], set()
    for p in predictions:
        for f in ("item_id", "model_id", "seed"):
            if f not in p:
                raise DataError(f"prediction lacks {f}: {p}")
        key = (str(p["item_id"]), p["model_id"], p.get("technique"), p["seed"])
        if key in seen:
            raise DataError(f"duplicate prediction {key}")
        seen.add(key)
        rec = dataset.get(str(p["item_id"]))
        if rec is None:
            raise DataError(f"prediction for unknown item {p['item_id']!r}")
        joined.append((p, rec))
    # Refuse before computing anything.
    if not allow_heldout:
        bad = sorted({str(p["item_id"]) for p, r in joined if r.get("family") in HELDOUT_FAMILIES})
        if bad:
            raise HeldOutError(f"{len(bad)} item(s) from held-out families {sorted(HELDOUT_FAMILIES)} "
                               f"(e.g. {bad[:3]}); refused before pre-registration (plan Task 0.11). "
                               "Pass --allow-heldout only after the freeze.")
    groups: dict = defaultdict(lambda: ([], []))
    items = []
    for p, rec in joined:
        row = score_item(p, rec, gate, snapshots, level)
        row.update(model_id=p["model_id"], technique=p.get("technique"), seed=p["seed"])
        g = groups[(p["model_id"], p.get("technique"), p["seed"])]
        g[0].append(row)
        g[1].append(p)
        items.append(row)
    summary = {"min_option_mass": M.MIN_OPTION_MASS, "level": level, "thresholds": M.DEFAULT_THRESHOLDS,
               "allow_heldout": allow_heldout, "groups": []}
    if reweight is not None:
        summary["reweight_target"] = dict(sorted(reweight.items()))
    for (model, tech, seed), (rows, preds) in sorted(groups.items(), key=lambda kv: tuple(map(str, kv[0]))):
        summary["groups"].append({"model_id": model, "technique": tech, "seed": seed,
                                  **summarise(rows, preds, level, reweight)})
    return summary, items


def load_reweight(arg: str) -> dict:
    """--reweight: a JSON object {stratum: weight}, inline or in a file."""
    try:
        if os.path.isfile(arg):
            with open(arg, encoding="utf-8") as f:
                w = json.load(f)
        else:
            w = json.loads(arg)
    except (OSError, json.JSONDecodeError) as e:
        raise DataError(f"--reweight: neither a readable JSON file nor a JSON object: {e}") from e
    if not isinstance(w, dict) or not w or any(
            isinstance(v, bool) or not isinstance(v, (int, float)) or v < 0 or not math.isfinite(v)
            for v in w.values()) or not any(v > 0 for v in w.values()):
        raise DataError("--reweight: want a JSON object of non-negative finite weights, at least one positive")
    return {str(k): float(v) for k, v in w.items()}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", action="append", required=True, help="labelgen JSONL (repeatable)")
    ap.add_argument("--predictions", required=True, help="predictions JSONL")
    ap.add_argument("--out", required=True, help="summary JSON")
    ap.add_argument("--items-out", help="optional per-item scored rows (JSONL), input to stats.py bootstraps")
    ap.add_argument("--snapshots", help="snapshot directory (default: <dataset dir>/../snapshots)")
    ap.add_argument("--gate-bin", help="labelgen binary for the gate (default: $LABELGEN or labelgen on PATH)")
    ap.add_argument("--level", default="full", choices=M.LEVELS, help="autonomy level for ladder records")
    ap.add_argument("--allow-heldout", action="store_true",
                    help="permit saturation/twin families and the real set (only after pre-registration)")
    ap.add_argument("--reweight", help="target stratum weights, as a JSON object or a JSON file: adds overall "
                                       "metrics reweighted to that stratum mix (see SCHEMA.md)")
    a = ap.parse_args(argv)
    try:
        reweight = load_reweight(a.reweight) if a.reweight else None
        ds = load_dataset(a.dataset, a.allow_heldout)
        summary, items = evaluate(ds, read_jsonl(a.predictions), LabelgenGate(a.gate_bin), a.snapshots,
                                  a.level, a.allow_heldout, reweight)
    except (HeldOutError, DataError, GateUnavailable) as e:
        print(f"harness: {e}", file=sys.stderr)
        return 2
    summary.update(dataset=a.dataset, predictions=a.predictions)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, sort_keys=True)
    if a.items_out:
        with open(a.items_out, "w", encoding="utf-8") as f:
            for r in items:
                f.write(json.dumps(r, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
