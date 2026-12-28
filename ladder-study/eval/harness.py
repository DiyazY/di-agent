"""Evaluation harness: predictions JSONL + labelgen dataset JSONL -> JSON summary.

    python ladder-study/eval/harness.py --dataset data/tier1/val.jsonl \
        --predictions runs/gbt.jsonl --out results/gbt.json [--items-out items.jsonl] \
        [--reweight '{"pod_node_same": 0.4, "pod_pod_same": 0.3, ...}' | --reweight weights.json] \
        [--name-cells results/name_cells.json]

Metrics are computed per (model_id, technique, seed), overall, per structural stratum
(labelgen's ``h1_stratum``: the kinds of the candidate's ends and whether their metrics
measure one resource, label-blind and the same for simulated and real records; a
stratum whose evaluated tier-1 items are all of one class is flagged ``single_class``,
its macro-F1 undefined) and per descriptive stratum (labelgen's mechanism/label-defined
``stratum``). ``--reweight`` adds overall metrics reweighted to a target mix of
``h1_stratum`` (``--reweight-by stratum`` for the descriptive one) next to those of the
generated mix. ``--name-cells`` (name_cells.py, computed from the training split only)
marks each item ``name_cell_mixed`` -- its metric-name pair occurs with both classes in
training -- and adds metrics on the mixed and unmixed subsets. The dataset, prediction
and items-out record schemas are in SCHEMA.md (labelgen's record is canonical:
predictions join on the dataset ``id``); README.md gives the plan section each
metric comes from.

P(causal) rule (plan, *Primary metrics*): "An item below `MinOptionMass` gets P(causal) = 0.5". A scored
row's ``p_causal`` -- what Brier, ECE and calibration use -- is 0.5 for an item whose option mass is below
``MIN_OPTION_MASS`` or whose P(causal) is undefined (``scored_p_causal``); the renormalised value is kept as
``p_causal_raw``.

Calibrated records (``eval/calibrate.py``, field ``calibrated``) are scored as tier-1 records -- their P(causal)
is the temperature-scaled one -- but refused as ladder records: rescaling the letters keeps P(causal) but changes
di-agent's action (``metrics.choose``), so the ladder and H5 take raw verdicts only.

Tier 2. A review task is scored from its gated answer: the answer's
``suggested_action`` and, for an undirected confirm, its ``from`` (the decision the
gate checked), under the correct-outcome table -- a confirm is correct when the pair it
asserts is causal, a reject when the candidate is not, a defer never. ``p_confirm`` /
``p_reject`` / ``p_defer`` are optional there and only reported (calibration). The
gate is called with the task's form, candidate and ``gate_require``, redacted, and --
by default, ``--require-transcript`` -- with the episode's tool calls (the
prediction's ``transcript``): an answer whose citations no tool response of the
episode showed fails, which is what makes the rendering's values uncopyable. The
summary reports ``tier2_review`` and ``tier2_explain`` apart, each with the
majority-class baseline a constant answer per task type would score, and a
fixed-weight pooled figure (``TIER2_POOL_WEIGHTS``) that does not move with the task
mix. Violations are never written to the outputs: they must not reach a model.

Held-out rule (plan, Task 0.11): ``saturation`` and ``twin`` families require
``--allow-heldout``. Real data additionally requires its candidates file to match
``real_set_candidates_sha256`` in ``ladder-study/STUDY.lock``; ``--allow-heldout``
alone cannot unlock it.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Callable, Optional

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import metrics as M  # noqa: E402
import name_cells as NC  # noqa: E402
from gate import GateError, GateResult, GateUnavailable, LabelgenGate  # noqa: E402

HELDOUT_FAMILIES = frozenset({"saturation", "twin"})

# The pooled tier-2 figure weighs review and Explain by these fixed shares, so it does
# not move with the task mix. Which figure is the H2 endpoint is a pre-registration
# decision, not this harness's.
TIER2_POOL_WEIGHTS = {"review": 0.5, "explain": 0.5}
REVIEW_ACTIONS = (M.CONFIRM, M.REJECT, M.DEFER)
# eval/calibrate.py marks every temperature-scaled record with this field; such a record is for the tier-1
# P(causal) metrics only and is refused as a ladder record (score_item).
CALIBRATED_MARKER = "calibrated"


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


def _read_jsonl_bytes(path: str) -> bytes:
    try:
        with open(path, "rb") as f:
            return f.read()
    except OSError as exc:
        raise DataError(f"cannot read {path}: {exc}") from exc


def _parse_jsonl_bytes(path: str, data: bytes) -> list[dict]:
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise DataError(f"{path}: not UTF-8: {exc}") from exc
    out = []
    for n, line in enumerate(text.splitlines(), 1):
        line = line.strip()
        if not line:
            continue
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError as exc:
            raise DataError(f"{path}:{n}: not JSON: {exc}") from exc
    return out


def is_real_file(path: str) -> bool:
    parts = list(Path(path).parts) + list(Path(path).resolve().parts)
    return any(p.lower().startswith("real") for p in parts)


def default_study_lock() -> str:
    return str(Path(__file__).resolve().parents[1] / "STUDY.lock")


def _is_candidates_file(path: str) -> bool:
    return Path(path).name == "candidates.jsonl"


_REAL_SESSION_ID = re.compile(r"^[sr][0-9]{2,}-")  # sessions.py writes s{n:02d}: s01-, s100-
# Set by load_dataset on real records it verified against the frozen candidates. A private object, so neither a
# JSONL file nor a caller writing `True` can mark a record verified.
_VERIFIED = object()


def is_real_record(rec: dict) -> bool:
    """The real-record rule (README "Held-out rule"): the one test every guard uses, here and in audit.py and
    name_cells.py."""
    source, family, session = rec.get("source"), rec.get("family"), rec.get("session")
    return (isinstance(source, str) and source.casefold() == "real"
            or isinstance(family, str) and family.casefold() == "real"
            or isinstance(session, str) and _REAL_SESSION_ID.match(session) is not None
            or any(isinstance(rec.get(k), str) and _REAL_SESSION_ID.match(rec[k]) is not None
                   for k in ("id", "item_id", "scenario", "candidate_id"))
            or bool(rec.get("_file")) and is_real_file(rec["_file"]))


_is_real_record = is_real_record


def _require_verified_real_record(rec: dict) -> None:
    if _is_real_record(rec) and rec.get("_frozen_verified") is not _VERIFIED:
        rid = rec.get("id", rec.get("item_id", "<unknown>"))
        raise HeldOutError(f"real record {rid} has not been verified against the frozen candidates")


def _frozen_candidates_hash() -> str:
    lock_path = default_study_lock()
    key = "real_set_candidates_sha256:"
    pattern = re.compile(r"^\s*real_set_candidates_sha256:\s*([0-9a-fA-F]{64})\s*$")
    values = []
    try:
        with open(lock_path, encoding="utf-8") as lock:
            for line in lock:
                if line.lstrip().startswith(key):
                    match = pattern.fullmatch(line.rstrip("\n"))
                    if not match:
                        raise HeldOutError(
                            f"real set is not frozen (invalid real_set_candidates_sha256 in {lock_path})")
                    values.append(match.group(1).lower())
    except OSError as exc:
        raise HeldOutError(
            f"real set is not frozen (no real_set_candidates_sha256 in {lock_path})") from exc
    if not values:
        raise HeldOutError(f"real set is not frozen (no real_set_candidates_sha256 in {lock_path})")
    if len(set(values)) != 1:
        raise HeldOutError(f"real set is not frozen (ambiguous real_set_candidates_sha256 in {lock_path})")
    return values[0]


def _verify_frozen_bytes(path: str, data: bytes) -> None:
    if not _is_candidates_file(path):
        raise HeldOutError(f"real-set file {path} is not candidates.jsonl; use --real-candidates <path>")
    expected = _frozen_candidates_hash()
    if hashlib.sha256(data).hexdigest() != expected:
        raise HeldOutError(f"real-set file {path} does not match the frozen hash")


def _load_frozen_candidates(path: Optional[str], kind: str = "dataset inputs") -> list[dict]:
    if not path:
        if kind == "predictions":
            raise HeldOutError("real predictions require --real-candidates <path>")
        raise HeldOutError(f"real-set {kind} require --real-candidates <path>")
    if not _is_candidates_file(path):
        raise HeldOutError(f"real-set file {path} is not candidates.jsonl; use --real-candidates <path>")
    data = _read_jsonl_bytes(path)
    _verify_frozen_bytes(path, data)
    return _parse_jsonl_bytes(path, data)


def _frozen_candidates_by_id(records: list[dict]) -> dict[str, dict]:
    by_id = {}
    for rec in records:
        rid = item_key(rec)
        if rid in by_id:
            raise DataError(f"duplicate frozen candidate id {rid!r}")
        by_id[rid] = rec
    return by_id


def _public_json(value) -> str:
    """Canonical JSON of a value without private (``_``) keys. Not dict equality: Python treats 1, 1.0 and True
    as equal, JSON does not."""
    if isinstance(value, dict):
        value = {k: v for k, v in value.items() if not k.startswith("_")}
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=True)


# Real Explain questions carry a truth, question and gate requirement computed from a snapshot, and STUDY.lock
# pins neither the snapshots nor a real tier-2 task file. Until the owner decides which to pin, they are refused.
_REAL_EXPLAIN_OPEN = ("real-set Explain items need a STUDY.lock pin (real tier-2 task file or snapshots hash); "
                      "refused until then")


def _is_explain_id(rid: str) -> bool:
    return "/explain/" in rid


def _frozen_parent(rid: str, field: str, value, frozen: dict[str, dict]) -> dict:
    parent = frozen.get(value) if isinstance(value, str) else None
    if parent is None:
        raise HeldOutError(f"real record {rid}: its {field} {value!r} is not in the frozen candidates")
    return parent


def _verify_derived_real_record(rec: dict, frozen: dict[str, dict]) -> None:
    """A real tier-2 review task is not itself in candidates.jsonl: it is verified through its tier-1 parent,
    which must be frozen, and must equal review_task(parent). Real Explain questions are refused (see
    _REAL_EXPLAIN_OPEN)."""
    rid = item_key(rec)
    if "anchor_id" in rec or rec.get("task") == "explain" or _is_explain_id(rid):
        raise HeldOutError(f"real record {rid}: {_REAL_EXPLAIN_OPEN}")
    # gen/tier2_tasks.review_task: the parent itself, plus review fields
    parent = _frozen_parent(rid, "tier1_id", rec["tier1_id"], frozen)
    pid = rec["tier1_id"]
    expected = dict(parent, id=pid + "/review", tier1_id=pid, tier=2, task="review", registry="review",
                    gate_require=[{"kind": "property", "id": parent.get("from")},
                                  {"kind": "property", "id": parent.get("to")}])
    if _public_json(rec) != _public_json(expected):
        raise HeldOutError(f"real record {rid} differs from the review task of its frozen candidate {pid}")


def _verify_real_records(records: list[dict], frozen_records: list[dict]) -> None:
    frozen = _frozen_candidates_by_id(frozen_records)
    for rec in records:
        rid = item_key(rec)
        if "tier1_id" in rec or "anchor_id" in rec or rec.get("task") == "explain" or _is_explain_id(rid):
            _verify_derived_real_record(rec, frozen)
            continue
        candidate = frozen.get(rid)
        if candidate is None:
            raise HeldOutError(f"real record {rid} is not in the frozen candidates")
        if (rec.get("label") != candidate.get("label")
                or rec.get("label_reverse") != candidate.get("label_reverse")):
            raise HeldOutError(f"real record {rid} label differs from the frozen candidates")
        if _public_json(rec) != _public_json(candidate):
            raise HeldOutError(f"real record {rid} differs from the frozen candidates")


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


def load_dataset(paths: list[str], allow_heldout: bool = False,
                 real_candidates: Optional[str] = None) -> dict[str, dict]:
    ds: dict[str, dict] = {}
    for p in paths:
        path_is_real = is_real_file(p)
        if path_is_real and not allow_heldout:
            raise HeldOutError(f"{p} is a real-set file; the real set is untouched before pre-registration "
                               "(plan Task 0.11). Pass --allow-heldout only after the freeze.")
        candidate_data = _read_jsonl_bytes(p) if _is_candidates_file(p) else None
        frozen_records = None
        if path_is_real and candidate_data is None:
            frozen_records = _load_frozen_candidates(real_candidates)
        if path_is_real and candidate_data is not None:
            _verify_frozen_bytes(p, candidate_data)
        records = _parse_jsonl_bytes(p, candidate_data) if candidate_data is not None else read_jsonl(p)
        if path_is_real and candidate_data is not None:
            frozen_records = records
        real_flags = [path_is_real or _is_real_record(rec) for rec in records]
        if any(real_flags) and not allow_heldout:
            if path_is_real:
                raise HeldOutError(f"{p} is a real-set file; the real set is untouched before pre-registration "
                                   "(plan Task 0.11). Pass --allow-heldout only after the freeze.")
            raise HeldOutError(f"{p} holds real-set records (source=real); refused before pre-registration")
        if any(real_flags):
            real_records = [rec for rec, is_real in zip(records, real_flags) if is_real]
            if frozen_records is None:
                if candidate_data is not None:
                    _verify_frozen_bytes(p, candidate_data)
                    frozen_records = records
                else:
                    frozen_records = _load_frozen_candidates(real_candidates)
            _verify_real_records(real_records, frozen_records)
        for rec, is_real in zip(records, real_flags):
            k = item_key(rec)
            _check_record(rec, p)
            if k in ds:
                raise DataError(f"duplicate dataset item {k!r} ({p})")
            rec = dict(rec, _file=p)
            if is_real:
                rec["_frozen_verified"] = _VERIFIED
            ds[k] = rec
    return ds


def _frozen_member(item_id, frozen: dict[str, dict]) -> bool:
    if item_id is None:
        return False
    rid = str(item_id)
    return rid in frozen or rid.endswith("/review") and rid[:-len("/review")] in frozen


def guard_real_predictions(path: str, predictions: list[dict], allow_heldout: bool,
                           real_candidates: Optional[str] = None) -> None:
    path_is_real = is_real_file(path)
    real_flags = [path_is_real or _is_real_record(pred) for pred in predictions]
    marked = path_is_real or any(real_flags)
    if marked and not allow_heldout:
        raise HeldOutError(f"{path} contains real-set predictions; refused before pre-registration")
    if not marked and not (allow_heldout and real_candidates):
        return
    frozen = _frozen_candidates_by_id(_load_frozen_candidates(real_candidates, "predictions"))
    # A prediction whose item_id (or its /review parent) is a frozen candidate id is a real prediction even
    # without a marker: it is verified here, so score_item can score it against its frozen record.
    real_flags = [f or _frozen_member(pred.get("item_id"), frozen) for f, pred in zip(real_flags, predictions)]
    for pred, is_real in zip(predictions, real_flags):
        if not is_real:
            continue
        item_id = pred.get("item_id")
        if item_id is None:
            raise DataError(f"real prediction in {path} has no item_id")
        rid = str(item_id)
        if _is_explain_id(rid):
            raise HeldOutError(f"real prediction {rid}: {_REAL_EXPLAIN_OPEN}")
        candidate = frozen.get(rid)
        if candidate is None and rid.endswith("/review"):  # a tier-2 review task: its tier-1 parent is frozen
            candidate = frozen.get(rid[:-len("/review")])
        if candidate is None:
            raise HeldOutError(f"real record {rid} is not in the frozen candidates")
        if "label" in pred or "label_reverse" in pred:
            if (pred.get("label") != candidate.get("label")
                    or pred.get("label_reverse") != candidate.get("label_reverse")):
                raise HeldOutError(f"real record {rid} label differs from the frozen candidates")
        pred["_frozen_verified"] = _VERIFIED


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


def scored_p_causal(prob: M.CausalProb) -> float:
    """The P(causal) an item is scored with (Brier, ECE, calibration): the plan's rule, "An item below
    `MinOptionMass` gets P(causal) = 0.5" (*Primary metrics*). An item that is not ``prob.valid`` (option mass
    below ``MIN_OPTION_MASS``, or P(causal) undefined) gets 0.5; the renormalised value is kept in the row as
    ``p_causal_raw``. The forced choice is unaffected (such an item is wrong whatever it chose)."""
    return prob.p_causal if prob.valid else 0.5


def _labels(rec: dict) -> tuple[str, Optional[str], bool]:
    undirected = bool(rec["undirected"])
    label, rev = rec["label"], rec.get("label_reverse") if undirected else None
    for lab in (label, rev) if undirected else (label,):
        if lab not in M.PRECEDENCE:
            raise DataError(f"{rec['id']}: label {lab!r} is not scorable (unlabelled candidates are excluded "
                            "from evaluation sets; see gen/split.py)")
    return label, rev, undirected


def parse_answer(answer) -> Optional[dict]:
    """A tier-2 answer as a dict: as given, or decoded from the model's text (a code
    fence or prose around the object is tolerated, as the gate tolerates it). None when
    there is no JSON object."""
    if isinstance(answer, dict):
        return answer
    if not isinstance(answer, str):
        return None
    i, j = answer.find("{"), answer.rfind("}")
    if i < 0 or j <= i:
        return None
    try:
        out = json.loads(answer[i:j + 1])
    except json.JSONDecodeError:
        return None
    return out if isinstance(out, dict) else None


def answer_key(truth):
    """An Explain answer as the majority baseline compares it (gen/tier2_tasks.py's
    answer_key): numbers to three decimals, anything else as is."""
    return round(truth, 3) if isinstance(truth, float) else truth


def _require_record_tier(pred: dict, rec: dict) -> None:
    """For a verified real record its own tier decides how it is scored: a prediction may not re-task it."""
    if rec.get("_frozen_verified") is _VERIFIED and "tier" in pred:
        if _public_json(pred["tier"]) != _public_json(rec.get("tier", 1)):
            raise HeldOutError(f"real prediction {pred.get('item_id')} has tier {pred['tier']!r}, but its frozen "
                               f"record is tier {rec.get('tier', 1)!r}")


def _require_verified_pair(pred: dict, rec: dict) -> None:
    """A verified real record is scored only with a verified prediction for that record, and a verified
    prediction only against a verified record: a prediction without real markers, or one for another item,
    cannot be scored against a frozen record, nor a frozen prediction against a relabelled copy."""
    rec_ok, pred_ok = rec.get("_frozen_verified") is _VERIFIED, pred.get("_frozen_verified") is _VERIFIED
    pid = pred.get("item_id")
    if rec_ok and not pred_ok:
        raise HeldOutError(f"real record {rec.get('id')}: prediction {pid!r} has not been verified against the "
                           "frozen candidates (guard_real_predictions, --real-candidates)")
    if pred_ok and not rec_ok:
        raise HeldOutError(f"real prediction {pid} does not join a verified frozen record")
    if rec_ok and str(pid) != item_key(rec):
        raise HeldOutError(f"real prediction {pid!r} is scored against real record {rec.get('id')!r}; "
                           "a prediction is scored only against its own item")


def score_item(pred: dict, rec: dict, gate: Optional[Callable], snapshots: Optional[str], level: str,
               require_transcript: bool = True, redact: bool = True, name_cells: Optional[dict] = None) -> dict:
    # Both sides of a real item must have passed the frozen-candidates check: the record through load_dataset,
    # the prediction through guard_real_predictions. Checked here, not only in evaluate, so a library caller
    # (grounded_reward, train/reward.py::rl_reward, audit.py) cannot score an unguarded real prediction.
    _require_verified_real_record(rec)
    _require_verified_real_record(pred)
    _require_verified_pair(pred, rec)
    _require_record_tier(pred, rec)
    label, rev, undirected = _labels(rec)
    from_id, to_id = rec["from"], rec["to"]
    cell = NC.name_cell(from_id, to_id, undirected)
    row = {"item_id": pred["item_id"], "candidate_id": rec["candidate_id"], "family": rec["family"],
           "scenario": rec["scenario"], "scenario_seed": rec["seed"],
           "session": rec.get("session"), "config": rec.get("config"),
           "label": M.candidate_label(label, rev, undirected), "undirected": undirected,
           "stratum": rec.get("stratum"), "h1_stratum": rec.get("h1_stratum"), "name_cell": cell,
           "name_cell_mixed": (cell in name_cells["mixed"]) if name_cells is not None else None,
           "name_cell_seen": (cell in name_cells["seen"]) if name_cells is not None else None}
    t0 = _tier0(rec)

    if "ladder_action" in pred:
        if CALIBRATED_MARKER in pred:
            raise DataError(f"{pred['item_id']}: a calibrated record (field {CALIBRATED_MARKER!r}, eval/calibrate.py) "
                            "cannot be scored as a ladder record: temperature scaling keeps P(causal) but changes "
                            "di-agent's action (metrics.choose), so the ladder and H5 take raw verdicts only")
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
        g = _gate(pred, rec, gate, snapshots, require_transcript, redact)
        ans = parse_answer(pred.get("answer"))
        val = ans.get("value") if ans else None
        ok = M.explain_correct(val, rec["explain_truth"], rec.get("explain_tolerance", 0.0))
        row.update(kind="explain", template=rec.get("template"), answer_key=answer_key(rec["explain_truth"]),
                   gate_passed=g.passed, correct=ok, grounded_correct=M.grounded_correct(g.passed, ok))
        return row

    if t0 is not None:
        raise DataError(f"{pred['item_id']}: tier 0 settled this candidate ({t0}); it is not in tier-1 or "
                        "tier-2 sets")
    if tier not in (1, 2):
        raise DataError(f"{pred['item_id']}: tier must be 1 or 2, got {tier}")
    if tier == 2:
        return _score_tier2_review(pred, rec, row, gate, snapshots, require_transcript, redact)
    prob = _prob(pred, undirected)
    orientation = pred.get("orientation")
    fc = M.forced_choice(prob, label, rev, undirected, orientation, from_id, to_id)
    row.update(p_causal=scored_p_causal(prob), p_causal_raw=prob.p_causal, option_mass=prob.option_mass,
               decision_share=prob.decision_share, low_mass=prob.low_mass, defined=prob.defined, confirm=fc.confirm, end=fc.end,
               correct=fc.correct, y_true=fc.y_true, y_pred=fc.y_pred,
               wrong_orientation=bool(prob.valid and fc.confirm and undirected and not fc.correct and fc.y_true == 1),
               no_orientation=bool(prob.valid and fc.confirm and undirected and not orientation),
               kind="tier1")
    return row


def _score_tier2_review(pred, rec, row, gate, snapshots, require_transcript, redact) -> dict:
    """A tier-2 review scored from its gated answer: the action and, for a confirm, the
    end it runs from (directed: the candidate's from). The p-fields, if given, are
    reported for calibration and decide nothing."""
    label, rev, undirected = _labels(rec)
    from_id, to_id = rec["from"], rec["to"]
    g = _gate(pred, rec, gate, snapshots, require_transcript, redact)
    ans = parse_answer(pred.get("answer")) or {}
    action = ans.get("suggested_action")
    if action not in REVIEW_ACTIONS:
        action = M.UNDECIDED
    end = None
    if action == M.CONFIRM:
        end = ans.get("from") if undirected else from_id
    outcome = M.ladder_outcome(label, rev, undirected, action, end, from_id, to_id)
    correct = outcome == M.CORRECT
    y_true = int(row["label"] == M.CAUSAL)
    # What each constant decision would have scored here: the majority baseline. A
    # directed candidate has one confirm, from its from, so "confirm from the to end"
    # is that confirm there.
    const = {"reject": M.ladder_outcome(label, rev, undirected, M.REJECT) == M.CORRECT,
             "confirm_from": M.ladder_outcome(label, rev, undirected, M.CONFIRM, from_id, from_id, to_id) == M.CORRECT}
    const["confirm_to"] = (M.ladder_outcome(label, rev, undirected, M.CONFIRM, to_id, from_id, to_id) == M.CORRECT
                           if undirected else const["confirm_from"])
    row.update(kind="tier2", action=action, end=end, outcome=outcome, confirm=action == M.CONFIRM,
               correct=correct, y_true=y_true, y_pred=y_true if correct else 1 - y_true, constant_correct=const,
               gate_passed=g.passed, grounded_correct=M.grounded_correct(g.passed, correct))
    if any(k in pred for k in ("p_causal", "p_confirm")):
        prob = _prob(pred, undirected)
        row.update(p_causal=scored_p_causal(prob), p_causal_raw=prob.p_causal, option_mass=prob.option_mass,
                   low_mass=prob.low_mass, defined=prob.defined)
    return row


def _gate(pred: dict, rec: dict, gate: Optional[Callable], snapshots: Optional[str],
          require_transcript: bool = True, redact: bool = True) -> GateResult:
    if gate is None:
        raise DataError("tier-2 items need a gate")
    if "answer" not in pred:
        raise DataError(f"tier-2 prediction {pred['item_id']} has no answer payload")
    sid = rec.get("snapshot_id")
    if not sid:
        raise DataError(f"tier-2 item {pred['item_id']} has no snapshot_id")
    base = snapshots or str(Path(rec["_file"]).resolve().parent.parent / "snapshots")
    path = os.path.join(base, sid if str(sid).endswith(".json") else f"{sid}.json")
    task = rec.get("task", "review")
    transcript = pred.get("transcript")
    if transcript is None and require_transcript:
        transcript = []  # no transcript: an episode that called nothing
    return gate(pred["answer"], path, task=task, candidate=rec["candidate_id"] if task == "review" else None,
                require=rec.get("gate_require") or (), transcript=transcript, redact=redact)


def grounded_reward(pred: dict, rec: dict, gate: Callable, snapshots: Optional[str] = None,
                    require_transcript: bool = True) -> float:
    """The grounded-correct indicator of one tier-2 episode: 1.0 when the item is
    grounded-correct (redacted gate, transcript required by default), else 0.0. It is
    not the RL reward: the pre-registered reward (−1 / +1 / −1 / −0.3) is
    ``train/reward.py::rl_reward``. The gate's violations are not returned: they must
    never be fed back to the model."""
    _require_verified_real_record(rec)
    row = score_item(pred, rec, gate, snapshots, "full", require_transcript=require_transcript, redact=True)
    if row["kind"] not in ("tier2", "explain"):
        raise DataError(f"{pred.get('item_id')}: not a tier-2 item")
    return 1.0 if row["grounded_correct"] else 0.0


# --- aggregation ----------------------------------------------------------------------

def _median(xs):
    xs = [x for x in xs if x is not None]
    return statistics.median(xs) if xs else None


def _finite(x: float) -> Optional[float]:
    """NaN (e.g. macro-F1 on a single-class group) is written as null."""
    return x if x is not None and math.isfinite(x) else None


NO_STRATUM = "none"  # the strata key of rows whose record has no stratum
REWEIGHT_KEYS = ("h1_stratum", "stratum")


def _stratum(r: dict, key: str = "stratum") -> str:
    return r.get(key) or NO_STRATUM


def _tier1_core(t1: list[dict], w=None) -> dict:
    """macro-F1, accuracy and Brier of tier-1 rows, under item weights ``w`` if given."""
    y, yp, p = [r["y_true"] for r in t1], [r["y_pred"] for r in t1], [r["p_causal"] for r in t1]
    if w is None:
        return {"macro_f1": _finite(M.macro_f1(y, yp)), "accuracy": sum(r["correct"] for r in t1) / len(t1),
                "brier": M.brier(p, y)}
    return {"macro_f1": _finite(M.weighted_macro_f1(y, yp, w)),
            "accuracy": M.weighted_mean([float(r["correct"]) for r in t1], w),
            "brier": M.weighted_brier(p, y, w)}


def _tier1_block(t1: list[dict]) -> dict:
    """The tier-1 metrics of a subset, flagged ``single_class`` when its items are all of
    one class (macro-F1 is then undefined, and the subset cannot test H1)."""
    npos = sum(r["y_true"] for r in t1)
    return {"n": len(t1), "n_positive": npos, "single_class": npos in (0, len(t1)), **_tier1_core(t1)}


def summarise_strata(rows: list[dict], key: str = "stratum") -> dict:
    """Per stratum (``key``: ``stratum`` or ``h1_stratum``): the tier-1 metrics and label
    mix, and the ladder's mean utility."""
    out: dict = {}
    for s in sorted({_stratum(r, key) for r in rows}):
        rs = [r for r in rows if _stratum(r, key) == s]
        block: dict = {"n": len(rs), "labels": dict(sorted(Counter(r["label"] for r in rs).items()))}
        t1 = [r for r in rs if r["kind"] == "tier1"]
        if t1:
            block["tier1"] = _tier1_block(t1)
        ld = [r for r in rs if r["kind"] == "ladder"]
        if ld:
            block["ladder"] = {"n": len(ld), "utility_mean": statistics.fmean(r["utility"] for r in ld)}
        out[s] = block
    return out


def summarise_name_cells(rows: list[dict]) -> dict:
    """Tier-1 metrics on the mixed-name-cell subset (the item's metric-name pair holds both
    classes in the training split) and on the rest, with the count of items whose cell
    the training split never held."""
    t1 = [r for r in rows if r["kind"] == "tier1" and r.get("name_cell_mixed") is not None]
    out: dict = {"n_unseen_in_training": sum(not r["name_cell_seen"] for r in t1)}
    for name, flag in (("mixed", True), ("unmixed", False)):
        rs = [r for r in t1 if r["name_cell_mixed"] is flag]
        if rs:
            out[name] = _tier1_block(rs)
    return out


def summarise_reweighted(rows: list[dict], target: dict, key: str = "h1_stratum") -> dict:
    """Overall tier-1 and ladder metrics with each stratum (``key``) given its ``target``
    share (metrics.stratum_weights)."""
    out: dict = {}
    for kind in ("tier1", "ladder"):
        rs = [r for r in rows if r["kind"] == kind]
        if not rs:
            continue
        missing = [r["item_id"] for r in rs if not r.get(key)]
        if missing:
            raise DataError(f"--reweight needs `{key}` on every record; {len(missing)} have none "
                            f"(e.g. {missing[:3]}): re-export with a labelgen that writes `{key}`")
        w, rep = M.stratum_weights([r[key] for r in rs], target)
        block = {"n": len(rs), "by": key, **rep}
        if kind == "tier1":
            block.update(_tier1_core(rs, w))
        else:
            block["utility_mean"] = M.weighted_mean([r["utility"] for r in rs], w)
        out[kind] = block
    return out


def summarise_tier2_review(t2: list[dict]) -> dict:
    n = len(t2)
    const = {k: sum(r["constant_correct"].get(k, False) for r in t2) / n
             for k in ("reject", "confirm_from", "confirm_to")}
    best = max(const, key=const.get)
    block = {"n": n, "grounded_correct_rate": sum(r["grounded_correct"] for r in t2) / n,
             "gate_pass_rate": sum(r["gate_passed"] for r in t2) / n,
             "decision_accuracy": sum(r["correct"] for r in t2) / n,
             "actions": dict(sorted(Counter(r["action"] for r in t2).items())),
             "majority_baseline": {"accuracy": const[best], "decision": best, "by_decision": const}}
    withp = [r for r in t2 if "p_causal" in r]
    block["n_with_probabilities"] = len(withp)
    if withp:
        block["brier"] = M.brier([r["p_causal"] for r in withp], [r["y_true"] for r in withp])
        block["n_low_option_mass"] = sum(r["low_mass"] for r in withp)
    return block


def _majority(keys: list) -> tuple[float, object]:
    top, k = Counter(map(json.dumps, keys)).most_common(1)[0]
    return k / len(keys), json.loads(top)


def summarise_tier2_explain(ex: list[dict]) -> dict:
    n = len(ex)
    by_t: dict = {}
    hits = 0
    for tpl in sorted({str(r.get("template")) for r in ex}):
        rs = [r for r in ex if str(r.get("template")) == tpl]
        share, top = _majority([r["answer_key"] for r in rs])
        hits += share * len(rs)
        by_t[tpl] = {"n": len(rs), "grounded_correct_rate": sum(r["grounded_correct"] for r in rs) / len(rs),
                     "answer_accuracy": sum(r["correct"] for r in rs) / len(rs),
                     "majority_baseline": {"accuracy": share, "answer": top}}
    return {"n": n, "grounded_correct_rate": sum(r["grounded_correct"] for r in ex) / n,
            "gate_pass_rate": sum(r["gate_passed"] for r in ex) / n,
            "answer_accuracy": sum(r["correct"] for r in ex) / n,
            # The constant answer per template (the template is in the question).
            "majority_baseline": {"accuracy": hits / n}, "by_template": by_t}


def summarise(rows: list[dict], preds: list[dict], level: str, reweight: Optional[dict] = None,
              reweight_by: str = "h1_stratum") -> dict:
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
        out["tier2_review"] = summarise_tier2_review(t2)
    ex = [r for r in rows if r["kind"] == "explain"]
    if ex:
        out["tier2_explain"] = summarise_tier2_explain(ex)
    if t2 and ex:
        w = TIER2_POOL_WEIGHTS
        out["tier2_pooled"] = {
            "weights": dict(w), "n_review": len(t2), "n_explain": len(ex),
            "grounded_correct_rate": (w["review"] * out["tier2_review"]["grounded_correct_rate"]
                                      + w["explain"] * out["tier2_explain"]["grounded_correct_rate"])
                                     / (w["review"] + w["explain"])}
    ld = [r for r in rows if r["kind"] == "ladder"]
    if ld:
        out["ladder"] = {
            "n": len(ld), "level": level, "utility_mean": statistics.fmean(r["utility"] for r in ld),
            "utility_total": sum(r["utility"] for r in ld),
            "escalation_rate": M.escalation_rate(r["tier_reached"] for r in ld),
            "outcomes": dict(Counter(r["outcome"] for r in ld)), "actions": dict(Counter(r["action"] for r in ld)),
        }
    out["h1_strata"] = summarise_strata(rows, "h1_stratum")
    out["strata"] = summarise_strata(rows, "stratum")
    if any(r.get("name_cell_mixed") is not None for r in rows):
        out["name_cells"] = summarise_name_cells(rows)
    if reweight is not None:
        out["reweighted"] = summarise_reweighted(rows, reweight, reweight_by)
    out["cost"] = {
        "median_latency_ms": _median([p.get("latency_ms") for p in preds]),
        "peak_mem_mb": max((p["peak_mem_mb"] for p in preds if p.get("peak_mem_mb") is not None), default=None),
        "median_energy_j": _median([p.get("energy_j") for p in preds]),
    }
    return out


def evaluate(dataset: dict[str, dict], predictions: list[dict], gate: Optional[Callable] = None,
             snapshots: Optional[str] = None, level: str = "full", allow_heldout: bool = False,
             reweight: Optional[dict] = None, require_transcript: bool = True,
             redact: bool = True, reweight_by: str = "h1_stratum",
             name_cells: Optional[dict] = None) -> tuple[dict, list]:
    for rec in dataset.values():
        _require_verified_real_record(rec)
    for pred in predictions:
        _require_verified_real_record(pred)
    if level not in M.LEVELS:
        raise DataError(f"unknown level {level!r}")
    if reweight_by not in REWEIGHT_KEYS:
        raise DataError(f"--reweight-by must be one of {REWEIGHT_KEYS}, got {reweight_by!r}")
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
        if p.get("_frozen_verified") is _VERIFIED and rec.get("_frozen_verified") is not _VERIFIED:
            raise HeldOutError(f"real prediction {p['item_id']} does not join a verified frozen record")
        _require_record_tier(p, rec)  # before anything is scored; score_item checks it again for library callers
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
        row = score_item(p, rec, gate, snapshots, level, require_transcript, redact, name_cells)
        row.update(model_id=p["model_id"], technique=p.get("technique"), seed=p["seed"])
        g = groups[(p["model_id"], p.get("technique"), p["seed"])]
        g[0].append(row)
        g[1].append(p)
        items.append(row)
    summary = {"min_option_mass": M.MIN_OPTION_MASS, "level": level, "thresholds": M.DEFAULT_THRESHOLDS,
               "allow_heldout": allow_heldout, "require_transcript": require_transcript, "redact": redact,
               "groups": []}
    if reweight is not None:
        summary["reweight_target"] = dict(sorted(reweight.items()))
        summary["reweight_by"] = reweight_by
    if name_cells is not None:
        summary["name_cells"] = {"n_mixed_in_training": len(name_cells["mixed"]),
                                 "n_cells_in_training": len(name_cells["seen"])}
    for (model, tech, seed), (rows, preds) in sorted(groups.items(), key=lambda kv: tuple(map(str, kv[0]))):
        summary["groups"].append({"model_id": model, "technique": tech, "seed": seed,
                                  **summarise(rows, preds, level, reweight, reweight_by)})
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


def _file_sha256(path: str) -> str:
    digest = hashlib.sha256()
    try:
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b""):
                digest.update(chunk)
    except OSError as e:
        raise DataError(f"cannot read {path}: {e}") from e
    return digest.hexdigest()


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
                    help="permit saturation/twin families; real data also requires a frozen candidates hash")
    ap.add_argument("--real-candidates",
                    help="frozen candidates.jsonl to verify when evaluating real predictions or other real inputs")
    ap.add_argument("--reweight", help="target stratum weights, as a JSON object or a JSON file: adds overall "
                                       "metrics reweighted to that stratum mix (see SCHEMA.md)")
    ap.add_argument("--reweight-by", default="h1_stratum", choices=REWEIGHT_KEYS,
                    help="the record field --reweight's keys name (default: the structural h1_stratum)")
    ap.add_argument("--name-cells", help="name_cells.py output, computed from the training split only: marks "
                                         "each item name_cell_mixed and reports the mixed-name-cell subset")
    ap.add_argument("--require-transcript", action=argparse.BooleanOptionalAction, default=True,
                    help="tier 2: gate each answer against its episode's tool calls (the prediction's "
                         "`transcript`); an answer without one fails (default on)")
    ap.add_argument("--redact", action=argparse.BooleanOptionalAction, default=True,
                    help="tier 2: keep the map's values out of the gate's violations (default on)")
    a = ap.parse_args(argv)
    try:
        reweight = load_reweight(a.reweight) if a.reweight else None
        cells = None
        if a.name_cells:
            try:
                cells = NC.load(a.name_cells)
            except (OSError, ValueError) as e:
                raise DataError(f"--name-cells: {e}") from e
        # Content identity for the tracker: hash the inputs before they are read and again after scoring;
        # any change in between (before, during or after parsing) shows up as a mismatch and is refused.
        digests = {str(Path(p).resolve()): _file_sha256(p) for p in [*a.dataset, a.predictions]}
        ds = load_dataset(a.dataset, a.allow_heldout, a.real_candidates)
        if is_real_file(a.predictions):
            guard_real_predictions(a.predictions, [], a.allow_heldout, a.real_candidates)
        predictions = read_jsonl(a.predictions)
        guard_real_predictions(a.predictions, predictions, a.allow_heldout, a.real_candidates)
        summary, items = evaluate(ds, predictions, LabelgenGate(a.gate_bin), a.snapshots,
                                  a.level, a.allow_heldout, reweight, a.require_transcript, a.redact,
                                  a.reweight_by, cells)
        changed = sorted(p for p, h in digests.items() if _file_sha256(p) != h)
        if changed:
            raise DataError(f"input file(s) changed while being scored: {changed}")
    except (HeldOutError, DataError, GateUnavailable, GateError, FileNotFoundError) as e:
        # GateError: the gate failed or answered outside its protocol (or a record asked it for an
        # unknown requirement); FileNotFoundError: a snapshot the
        # gate needs is missing. Both are input/setup faults: a message and exit 2, no summary written.
        print(f"harness: {e}", file=sys.stderr)
        return 2
    dataset_resolved = [str(Path(p).resolve()) for p in a.dataset]
    predictions_resolved = str(Path(a.predictions).resolve())
    summary.update(dataset=a.dataset, predictions=a.predictions,
                   dataset_resolved=dataset_resolved,
                   dataset_sha256={p: digests[p] for p in dataset_resolved},
                   predictions_resolved=predictions_resolved,
                   predictions_sha256=digests[predictions_resolved])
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
