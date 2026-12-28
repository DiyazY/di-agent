"""Score every pilot prediction file with the harness and tabulate (Task 0.11).

    python ladder-study/pilot/report.py --results <results/pilot> --labelgen <bin> \
        [--extra <dir with tier1/ tier2/> ...] [--out <dir>]

Runs ``eval/harness.py`` (the pre-registered metrics; ``--name-cells`` for tier 1, the
real gate for tier 2) on ``classical/predictions.jsonl``, ``tier1/*.jsonl`` and
``tier2/*.jsonl``, then adds what the harness does not report: scenario-cluster bootstrap
intervals of macro-F1 and paired differences, ECE per ``h1_stratum``, how often a model
defers, orientation behaviour, a tier-1-only ladder (di-agent's ``Reviewer.choose`` at
level ``full``; undecided = would escalate to tier 2), cost, and the tier-0 associate
counts on later reviews. Writes ``<results>/scored/`` (harness outputs),
``<results>/pilot_metrics.json`` and ``<results>/tables.md``. ``--extra`` adds the
prediction files of further run directories (the AIC extension) to the same tables;
``--out`` writes scored/, the metrics and the tables there instead of ``<results>``.
Sampled-answer runs (technique ``sampled-*``: no probabilities) show no ECE / Brier.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import statistics
import subprocess
import sys
from collections import Counter, defaultdict

import numpy as np

import common
from common import read_jsonl
import metrics as M
import stats as S

HARNESS = os.path.join(common.STUDY, "eval", "harness.py")
N_BOOT = 2000


def harness(dataset, preds, out, items, extra):
    cmd = [sys.executable, HARNESS, "--dataset", dataset, "--predictions", preds, "--out", out,
           "--items-out", items] + extra
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"harness failed on {preds}: {r.stderr[-2000:]}")
    with open(out) as f:
        return json.load(f)


def p_raw(r):
    """The P(causal) the frozen pilot figures were computed with. They were scored before eval 5337cd3, when the
    harness row's ``p_causal`` was the renormalised value even below MinOptionMass; since then the row's
    ``p_causal`` follows the plan's rule (0.5 below MinOptionMass or undefined) and the renormalised value is
    ``p_causal_raw``. The pilot report reads the pre-rule value so it reproduces the frozen pilot numbers (the
    pre-registration quotes them); an items file written before 5337cd3 has only ``p_causal``, which is that value."""
    return r["p_causal_raw"] if "p_causal_raw" in r else r["p_causal"]


def tier1_calibration(rows):
    """ECE and Brier of a group's tier-1 rows on the pre-rule P(causal) (``p_raw``): the pre-5337cd3 harness
    summary's ``ece_15_equal_mass`` and ``brier``, bit for bit (same rows, same order)."""
    p, y = [p_raw(r) for r in rows], [r["y_true"] for r in rows]
    return {"ece": M.ece(p, y), "brier": M.brier(p, y)}


def f1_of(arr):
    return M.macro_f1(arr[:, 0].tolist(), arr[:, 1].tolist())


def boot_f1(rows):
    arr = np.array([[r["y_true"], r["y_pred"]] for r in rows])
    d = S.HierarchicalDesign([0] * len(rows), [r["scenario"] for r in rows])
    b = S.bootstrap(lambda idx: f1_of(arr[idx]), d, n_resamples=N_BOOT, max_nan_fraction=0.05)
    return b.observed, b.ci_low, b.ci_high


def ece_of(arr):
    return M.ece(arr[:, 0].tolist(), arr[:, 1].astype(int).tolist())


def paired_delta(rows_a, rows_b):
    """macro-F1(a) - macro-F1(b) on their common items, scenario-cluster bootstrap."""
    ib = {r["item_id"]: r for r in rows_b}
    common_rows = [(r, ib[r["item_id"]]) for r in rows_a if r["item_id"] in ib]
    a = np.array([[r["y_true"], r["y_pred"]] for r, _ in common_rows])
    b = np.array([[q["y_true"], q["y_pred"]] for _, q in common_rows])
    d = S.HierarchicalDesign([0] * len(common_rows), [r["scenario"] for r, _ in common_rows])
    res = S.paired_bootstrap(f1_of, a, b, n_resamples=N_BOOT, design=d, max_nan_fraction=0.05)
    pa = np.array([[p_raw(r), r["y_true"]] for r, _ in common_rows])
    pb = np.array([[p_raw(q), q["y_true"]] for _, q in common_rows])
    e = S.paired_bootstrap(ece_of, pa, pb, n_resamples=N_BOOT, design=d)
    return {"n": len(common_rows), "delta": res.observed, "ci_low": res.ci_low, "ci_high": res.ci_high,
            "delta_ece": e.observed, "ece_ci_low": e.ci_low, "ece_ci_high": e.ci_high}


def split_half_tau(all_rows: dict, n_splits: int = 200, seed: int = 0) -> dict:
    """Ranking stability proxy: rank every tier-1 configuration by macro-F1 on two
    scenario-disjoint random halves of val; Kendall tau-b between the two rankings."""
    labs = [l for l in all_rows if len(all_rows[l]) == max(len(v) for v in all_rows.values())]
    scen = sorted({r["scenario"] for r in all_rows[labs[0]]})
    rng = np.random.default_rng(seed)
    taus = []
    for _ in range(n_splits):
        half = set(rng.permutation(scen)[: len(scen) // 2])
        fa, fb = [], []
        for l in labs:
            ra = [r for r in all_rows[l] if r["scenario"] in half]
            rb = [r for r in all_rows[l] if r["scenario"] not in half]
            fa.append(M.macro_f1([r["y_true"] for r in ra], [r["y_pred"] for r in ra]))
            fb.append(M.macro_f1([r["y_true"] for r in rb], [r["y_pred"] for r in rb]))
        taus.append(S.kendall_tau_b(fa, fb))
    taus = np.array(taus)
    return {"configs": labs, "n_configs": len(labs), "median_tau": float(np.median(taus)),
            "p05": float(np.quantile(taus, 0.05)), "share_ge_0.6": float(np.mean(taus >= 0.6))}


def ladder_tier1(pred, rec):
    """What di-agent's reviewer does with this tier-1 verdict alone (level full)."""
    if "calibrated" in pred:  # eval/calibrate.py output: P(causal) metrics only, never the ladder
        raise ValueError(f"{pred.get('item_id')}: a calibrated record cannot feed the ladder (metrics.choose)")
    if "p_confirm" in pred:
        acts = {"confirm": pred["p_confirm"], "reject": pred["p_reject"], "defer": pred["p_defer"]}
        mass = pred.get("option_mass") or 0.0
        orient = pred.get("orientation") if isinstance(pred.get("orientation"), dict) else None
    else:  # classical: P(causal) as a two-way verdict, no defer, deterministic orientation
        p = pred["p_causal"]
        acts, mass = {"confirm": p, "reject": 1 - p}, 0.0
        o = pred.get("orientation")
        orient = {o: 1.0} if isinstance(o, str) else None
    action, end = M.choose(acts, mass, rec["undirected"], orient, rec["from"], rec["to"])
    if action == M.CONFIRM and not rec["undirected"]:
        end = rec["from"]
    out = M.ladder_outcome(rec["label"], rec.get("label_reverse"), rec["undirected"], action, end,
                           rec["from"], rec["to"])
    return action, out, M.UTILITY_VALUE[out]


def tier1_extras(rows, preds, ds):
    pi = {(p["item_id"]): p for p in preds}
    llm = all("p_confirm" in pi[r["item_id"]] for r in rows)
    out = {}
    if llm:
        argmax_defer = [max(("confirm", "reject", "defer"), key=lambda k: pi[r["item_id"]][f"p_{k}"]) == "defer"
                        for r in rows]
        out["share_argmax_defer"] = float(np.mean(argmax_defer))
        out["mean_p_defer"] = float(np.mean([pi[r["item_id"]]["p_defer"] for r in rows]))
        und = [r for r in rows if r["undirected"]]
        oc = Counter()
        for r in und:
            o = pi[r["item_id"]].get("orientation") or {}
            if o:
                oc[max(o, key=o.get) == "unclear"] += 1
        out["undirected_orientation_argmax_unclear"] = (oc[True] / sum(oc.values())) if oc else None
        cu = [r for r in und if r["confirm"]]
        out["undirected_confirms"] = len(cu)
        out["undirected_confirms_wrong_by_orientation"] = sum(r["wrong_orientation"] for r in rows)
        # Diagnostic, not the pre-registered rule: the orientation argmax over the two
        # ends only (the "unclear" option ignored), to show what the unclear option costs.
        yp = []
        for r in rows:
            if r["confirm"] and r["undirected"] and r["defined"] and not r["low_mass"]:
                o = pi[r["item_id"]].get("orientation") or {}
                rec = ds[r["item_id"]]
                end = rec["from"] if o.get(rec["from"], 0) >= o.get(rec["to"], 0) else rec["to"]
                lab = rec["label"] if end == rec["from"] else rec["label_reverse"]
                ok = lab == M.CAUSAL
                yp.append(r["y_true"] if ok else 1 - r["y_true"])
            else:
                yp.append(r["y_pred"])
        out["macro_f1_orientation_ends_only"] = M.macro_f1([r["y_true"] for r in rows], yp)
    acts, outs, utils = Counter(), Counter(), []
    for r in rows:
        a, o, u = ladder_tier1(pi[r["item_id"]], ds[r["item_id"]])
        acts[a] += 1
        outs[o] += 1
        utils.append(u)
    n = len(rows)
    out["ladder_tier1_only"] = {"actions": {k: v / n for k, v in acts.items()},
                                "outcomes": {k: v / n for k, v in outs.items()},
                                "utility_mean": float(np.mean(utils)),
                                "escalation_rate_if_tier2": acts[M.UNDECIDED] / n}
    lat = [pi[r["item_id"]].get("latency_ms") for r in rows if pi[r["item_id"]].get("latency_ms") is not None]
    tps = [pi[r["item_id"]].get("prompt_tok_per_s") for r in rows if pi[r["item_id"]].get("prompt_tok_per_s")]
    out["cost"] = {"median_latency_ms": statistics.median(lat) if lat else None,
                   "p95_latency_ms": float(np.percentile(lat, 95)) if lat else None,
                   "median_prompt_tok_per_s": statistics.median(tps) if tps else None,
                   "n_errors": sum(1 for r in rows if pi[r["item_id"]].get("error"))}
    return out


def per_stratum(rows):
    by = defaultdict(list)
    for r in rows:
        by[r.get("h1_stratum") or "none"].append(r)
    out = {}
    for s, rs in sorted(by.items()):
        y = [r["y_true"] for r in rs]
        out[s] = {"n": len(rs), "n_pos": sum(y),
                  "macro_f1": None if len(set(y)) < 2 else M.macro_f1(y, [r["y_pred"] for r in rs]),
                  "accuracy": float(np.mean([r["correct"] for r in rs])),
                  "ece": M.ece([p_raw(r) for r in rs], y)}
    return out


def group_rows(items):
    g = defaultdict(list)
    for r in items:
        g[(r["model_id"], r["technique"])].append(r)
    return g


def fmt(x, d=3):
    return "–" if x is None or (isinstance(x, float) and np.isnan(x)) else (f"{x:.{d}f}" if isinstance(x, float) else str(x))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--results", required=True)
    ap.add_argument("--labelgen", required=True)
    ap.add_argument("--extra", action="append", default=[], help="further run dir with tier1/ and tier2/")
    ap.add_argument("--out", help="output dir (default: --results)")
    a = ap.parse_args(argv)
    R = a.results
    OUT = a.out or R
    run_dirs = [R] + a.extra
    sc = os.path.join(OUT, "scored")
    os.makedirs(sc, exist_ok=True)
    val = os.path.join(R, "data", "split", "tier1", "val.jsonl")
    ds = {r["id"]: r for r in read_jsonl(val)}
    nc = ["--name-cells", os.path.join(R, "data", "name_cells.json")]
    metrics = {"tier1": {}, "tier2": {}}

    # ---- tier 1 (classical + LLM) ----
    files = [os.path.join(R, "classical", "predictions.jsonl")] + sorted(
        f for d in run_dirs for f in glob.glob(os.path.join(d, "tier1", "*.jsonl")) if not f.endswith(".requests.jsonl"))
    all_rows, all_preds = {}, {}
    for f in files:
        name = os.path.basename(os.path.dirname(f)) if f.endswith("predictions.jsonl") else os.path.basename(f)[:-6]
        summ = harness(val, f, os.path.join(sc, name + ".summary.json"), os.path.join(sc, name + ".items.jsonl"), nc)
        items = read_jsonl(os.path.join(sc, name + ".items.jsonl"), check=False)
        preds = read_jsonl(f, check=False)
        pmap = defaultdict(list)
        for p in preds:
            pmap[(p["model_id"], p["technique"])].append(p)
        groups = {(g["model_id"], g["technique"]): g for g in summ["groups"]}
        for key, rows in group_rows(items).items():
            g = groups[key]
            t1 = g["tier1"]
            f1, lo, hi = boot_f1(rows)
            parr = np.array([[p_raw(r), r["y_true"]] for r in rows])
            cal = tier1_calibration(rows)  # pre-rule values, not the summary's (see p_raw)
            eb = S.bootstrap(lambda idx: ece_of(parr[idx]),
                             S.HierarchicalDesign([0] * len(rows), [r["scenario"] for r in rows]), n_resamples=N_BOOT)
            m = {"file": name, "n": t1["n"], "n_positive": t1["n_positive"], "macro_f1": t1["macro_f1"],
                 "macro_f1_ci": [lo, hi], "ece": cal["ece"], "ece_ci": [eb.ci_low, eb.ci_high], "brier": cal["brier"],
                 "accuracy": t1["accuracy"], "mean_option_mass": t1["mean_option_mass"],
                 "n_low_option_mass": t1["n_low_option_mass"], "n_undefined": t1["n_undefined"],
                 "n_wrong_orientation": t1["n_wrong_orientation"],
                 "n_undirected_confirm_without_orientation": t1["n_undirected_confirm_without_orientation"],
                 "mixed_name_cells": g.get("name_cells", {}).get("mixed"),
                 "unmixed_name_cells": g.get("name_cells", {}).get("unmixed"),
                 "h1_strata": per_stratum(rows)}
            m.update(tier1_extras(rows, pmap[key], ds))
            meta_p = os.path.join(os.path.dirname(f), name + ".meta.json")
            if os.path.exists(meta_p):
                with open(meta_p) as fh:
                    meta = json.load(fh)
                m["meta"] = {k: meta.get(k) for k in ("load_plus_first_call_s", "peak_memory", "resident_models",
                                                      "wall_seconds_last_run", "errors")}
            if name == "classical":
                with open(os.path.join(R, "classical", "classical_info.json")) as fh:
                    ci = json.load(fh)
                mi = ci["models"].get(key[0], {})
                m["cost"].update({"peak_rss_mb_process": ci.get("peak_rss_mb"), "train_seconds": mi.get("train_seconds")})
            if key[1].startswith("sampled"):
                m["calibration_meaningful"] = False
                m["n_unparseable"] = sum(1 for p in pmap[key] if (p.get("option_mass") or 0) < 1e-6 and not p.get("error"))
            label = f"{key[0]} [{key[1]}]"
            metrics["tier1"][label] = m
            all_rows[label] = rows

    # paired differences against the reference GBT (names+evidence, raw)
    ref = "gbt-names+evidence [classical-raw]"
    metrics["tier1_paired_vs_gbt"] = {lab: paired_delta(rows, all_rows[ref])
                                      for lab, rows in all_rows.items() if lab != ref and ref in all_rows}
    metrics["tier1_split_half_tau"] = split_half_tau(all_rows)
    sn = os.path.join(R, "classical", "seed_noise.json")
    if os.path.exists(sn):
        with open(sn) as fh:
            metrics["gbt_seed_noise"] = json.load(fh)

    # ---- tier 2 ----
    tasks = os.path.join(R, "data", "tier2", "val.jsonl")
    snaps = os.path.join(R, "data", "labelgen", "snapshots")
    for f in sorted(f for d in run_dirs for f in glob.glob(os.path.join(d, "tier2", "*.jsonl"))
                    if not f.endswith(".requests.jsonl")):
        name = os.path.basename(f)[:-6]
        summ = harness(tasks, f, os.path.join(sc, name + ".summary.json"), os.path.join(sc, name + ".items.jsonl"),
                       ["--snapshots", snaps, "--gate-bin", a.labelgen])
        preds = read_jsonl(f, check=False)
        g = summ["groups"][0]
        m = {k: g.get(k) for k in ("tier2_review", "tier2_explain")}
        if m.get("tier2_review") and "brier" in m["tier2_review"]:  # pre-rule value, as for tier 1 (see p_raw)
            t2rows = [r for r in read_jsonl(os.path.join(sc, name + ".items.jsonl"), check=False)
                      if r.get("kind") == "tier2" and "p_causal" in r]
            m["tier2_review"] = dict(m["tier2_review"],
                                     brier=M.brier([p_raw(r) for r in t2rows], [r["y_true"] for r in t2rows]))
        m["cost"] = {
            "n": len(preds),
            "median_wall_s": statistics.median(p["latency_ms"] / 1000 for p in preds),
            "mean_wall_s": statistics.fmean(p["latency_ms"] / 1000 for p in preds),
            "median_turns": statistics.median((p.get("turns") or 0) for p in preds),
            "median_tool_calls": statistics.median((p.get("tool_calls") or 0) for p in preds),
            "mean_tool_calls": statistics.fmean((p.get("tool_calls") or 0) for p in preds),
            "share_no_tool_call": float(np.mean([(p.get("tool_calls") or 0) == 0 for p in preds])),
            "median_prompt_tokens": statistics.median((p.get("prompt_tokens") or 0) for p in preds),
            "median_completion_tokens": statistics.median((p.get("completion_tokens") or 0) for p in preds),
            "n_turn_prompt_ge_4000": sum(1 for p in preds if (p.get("max_turn_prompt_tokens") or 0) >= 4000),
            "errors": dict(Counter(p.get("error") for p in preds if p.get("error"))),
            "n_unparsable_answer": sum(1 for p in preds if "{" not in (p.get("answer") or "")),
            "median_reasoning_chars": statistics.median((p.get("reasoning_chars") or 0) for p in preds),
        }
        metrics["tier2"][name] = m

    # ---- tier-0 associates on later reviews (labelgen reviews/, training families) ----
    t0 = Counter()
    for f in glob.glob(os.path.join(R, "data", "labelgen", "reviews", "*.jsonl")):
        for r in read_jsonl(f):
            t = r.get("tier0") or {}
            lab = M.candidate_label(r["label"], r.get("label_reverse"), bool(r["undirected"])) \
                if r["label"] in M.PRECEDENCE and (not r["undirected"] or r.get("label_reverse") in M.PRECEDENCE) else r["label"]
            t0[f"{t.get('action') or 'open'}|{lab}"] += 1
    metrics["tier0_later_reviews"] = dict(t0)
    tp = os.path.join(R, "throughput.json")
    if os.path.exists(tp):
        with open(tp) as fh:
            th = json.load(fh)
        metrics["throughput"] = {k: ({kk: vv for kk, vv in v.items() if kk != "rows"} if isinstance(v, dict) else v)
                                 for k, v in th.items()}

    with open(os.path.join(OUT, "pilot_metrics.json"), "w") as fh:
        json.dump(metrics, fh, indent=1, default=float)
    with open(os.path.join(OUT, "tables.md"), "w") as fh:
        fh.write(tables(metrics))
    print(tables(metrics))
    return 0


def tables(m) -> str:
    L = ["## Tier 1 (val, training families)\n",
         "| model [technique] | n | macro-F1 [95% CI] | ECE | Brier | acc | mixed-cell F1 (n) | option mass | argmax defer | orient. unclear | F1 ends-only* | t1-only utility | escalate | median ms |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for lab, x in sorted(m["tier1"].items(), key=lambda kv: -(kv[1]["macro_f1"] or 0)):
        mx = x.get("mixed_name_cells") or {}
        lad = x["ladder_tier1_only"]
        cal = x.get("calibration_meaningful", True)
        L.append(f"| {lab} | {x['n']} | {fmt(x['macro_f1'])} [{fmt(x['macro_f1_ci'][0])}, {fmt(x['macro_f1_ci'][1])}] | "
                 f"{fmt(x['ece']) if cal else 'n/a'} | {fmt(x['brier']) if cal else 'n/a'} | {fmt(x['accuracy'])} | {fmt(mx.get('macro_f1'))} ({mx.get('n', '–')}) | "
                 f"{fmt(x['mean_option_mass'])} | {fmt(x.get('share_argmax_defer'))} | "
                 f"{fmt(x.get('undirected_orientation_argmax_unclear'))} | {fmt(x.get('macro_f1_orientation_ends_only'))} | "
                 f"{fmt(lad['utility_mean'])} | "
                 f"{fmt(lad['escalation_rate_if_tier2'])} | {fmt(x['cost']['median_latency_ms'], 2)} |")
    strata = sorted({s for x in m["tier1"].values() for s in x["h1_strata"]})
    L += ["\n### Tier 1 per h1_stratum: macro-F1 / ECE (n, positives)\n",
          "| model [technique] | " + " | ".join(strata) + " |", "|---|" + "---|" * len(strata)]
    first = next(iter(m["tier1"].values()))
    L.append("| *(n, pos)* | " + " | ".join(f"{first['h1_strata'].get(s, {}).get('n', '–')}, "
                                         f"{first['h1_strata'].get(s, {}).get('n_pos', '–')}" for s in strata) + " |")
    for lab, x in sorted(m["tier1"].items(), key=lambda kv: -(kv[1]["macro_f1"] or 0)):
        cells = []
        for s in strata:
            v = x["h1_strata"].get(s)
            cal = x.get("calibration_meaningful", True)
            cells.append("–" if not v else f"{fmt(v['macro_f1'])} / {fmt(v['ece']) if cal else 'n/a'}")
        L.append(f"| {lab} | " + " | ".join(cells) + " |")
    if m.get("tier1_paired_vs_gbt"):
        L += ["\n### Paired macro-F1 difference vs GBT names+evidence (raw), scenario-cluster bootstrap\n",
              "| model [technique] | n common | ΔF1 | 95% CI | ΔECE | 95% CI |", "|---|---|---|---|---|---|"]
        for lab, d in sorted(m["tier1_paired_vs_gbt"].items(), key=lambda kv: -kv[1]["delta"]):
            L.append(f"| {lab} | {d['n']} | {fmt(d['delta'])} | [{fmt(d['ci_low'])}, {fmt(d['ci_high'])}] | "
                     f"{fmt(d['delta_ece'])} | [{fmt(d['ece_ci_low'])}, {fmt(d['ece_ci_high'])}] |")
    L += ["\n## Tier 2 (val, training families)\n",
          "| run | task | n | grounded-correct | gate pass | decision/answer acc | majority baseline | actions | median wall s | median tool calls | no-call share |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for name, x in m["tier2"].items():
        c = x["cost"]
        for task in ("tier2_review", "tier2_explain"):
            t = x.get(task)
            if not t:
                continue
            acc = t.get("decision_accuracy", t.get("answer_accuracy"))
            mb = (t.get("majority_baseline") or {}).get("accuracy")
            L.append(f"| {name} | {task[6:]} | {t['n']} | {fmt(t['grounded_correct_rate'])} | {fmt(t['gate_pass_rate'])} | "
                     f"{fmt(acc)} | {fmt(mb)} | {t.get('actions', '')} | {fmt(c['median_wall_s'], 1)} | "
                     f"{c['median_tool_calls']} | {fmt(c['share_no_tool_call'], 2)} |")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    raise SystemExit(main())
