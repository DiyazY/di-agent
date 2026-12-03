"""Is the AIC-served Qwen3.8-27B interchangeable with the local ``qwen3.8:27b-nvfp4`` as a
tier-1 teacher? Per-item agreement on the val items both scored (Task 0.11, AIC extension).

    python ladder-study/pilot/aic_agreement.py --results <results/pilot> --out <results/pilot/aic>

Reads the raw predictions (``<results>/tier1/<local>.jsonl``, ``<out>/tier1/<api>.jsonl``) and
the harness-scored rows report.py wrote (``<out>/scored/<name>.items.jsonl``). Reports the
argmax-action agreement (confirm / reject / defer) and the harness binary decision
agreement with Cohen's kappa, Pearson and Spearman correlation of P(confirm), orientation
argmax agreement on undirected items, and the paired macro-F1 / ECE difference
(scenario-cluster bootstrap, as report.py). Writes ``<out>/agreement.json`` and prints a
Markdown table.
"""

from __future__ import annotations

import argparse
import json
import os
from collections import Counter

import numpy as np

import common  # noqa: F401  (sys.path for eval/)
from common import read_jsonl
import report

PAIRS = [("qwen3.8_27b-nvfp4__logprobs", "Qwen3.8-27B-AIC__logprobs")]
ACTS = ("confirm", "reject", "defer")


def kappa(a, b) -> float:
    labs = sorted(set(a) | set(b))
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum(ca[l] * cb[l] for l in labs) / (n * n)
    return float("nan") if pe == 1 else (po - pe) / (1 - pe)


def ranks(x):
    x = np.asarray(x, float)
    order = x.argsort(kind="mergesort")
    r = np.empty(len(x))
    i = 0
    while i < len(x):  # average ranks for ties
        j = i
        while j + 1 < len(x) and x[order[j + 1]] == x[order[i]]:
            j += 1
        r[order[i:j + 1]] = (i + j) / 2
        i = j + 1
    return r


def corr(a, b) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    if a.std() == 0 or b.std() == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def compare(R, OUT, local, api) -> dict:
    pl = {p["item_id"]: p for p in read_jsonl(os.path.join(R, "tier1", local + ".jsonl"), check=False)}
    pa = {p["item_id"]: p for p in read_jsonl(os.path.join(OUT, "tier1", api + ".jsonl"), check=False)}
    sl = {r["item_id"]: r for r in read_jsonl(os.path.join(OUT, "scored", local + ".items.jsonl"), check=False)}
    sa = {r["item_id"]: r for r in read_jsonl(os.path.join(OUT, "scored", api + ".items.jsonl"), check=False)}
    ids = sorted(set(pl) & set(pa) & set(sl) & set(sa))
    ids = [i for i in ids if not pl[i].get("error") and not pa[i].get("error")]
    argmax = lambda p: max(ACTS, key=lambda k: p[f"p_{k}"])  # noqa: E731
    al, aa = [argmax(pl[i]) for i in ids], [argmax(pa[i]) for i in ids]
    yl, ya = [sl[i]["y_pred"] for i in ids], [sa[i]["y_pred"] for i in ids]
    cl, ca = [pl[i]["p_confirm"] for i in ids], [pa[i]["p_confirm"] for i in ids]
    und = [i for i in ids if isinstance(pl[i].get("orientation"), dict) and isinstance(pa[i].get("orientation"), dict)]
    ol = [max(pl[i]["orientation"], key=pl[i]["orientation"].get) for i in und]
    oa = [max(pa[i]["orientation"], key=pa[i]["orientation"].get) for i in und]
    paired = report.paired_delta([sa[i] for i in ids], [sl[i] for i in ids])
    m = lambda ys, ys_true: report.M.macro_f1(ys_true, ys)  # noqa: E731
    yt = [sl[i]["y_true"] for i in ids]
    return {
        "local": local, "api": api, "n": len(ids),
        "action_argmax_agreement": float(np.mean([x == y for x, y in zip(al, aa)])),
        "action_argmax_kappa": kappa(al, aa),
        "action_argmax_crosstab_local_x_api": {f"{x}|{y}": c for (x, y), c in Counter(zip(al, aa)).items()},
        "binary_decision_agreement": float(np.mean([x == y for x, y in zip(yl, ya)])),
        "binary_decision_kappa": kappa(yl, ya),
        "p_confirm_pearson": corr(cl, ca),
        "p_confirm_spearman": corr(ranks(cl), ranks(ca)),
        "p_confirm_mean_abs_diff": float(np.mean(np.abs(np.array(cl) - np.array(ca)))),
        "p_confirm_mean_local": float(np.mean(cl)), "p_confirm_mean_api": float(np.mean(ca)),
        "orientation_n": len(und),
        "orientation_argmax_agreement": float(np.mean([x == y for x, y in zip(ol, oa)])) if und else None,
        "orientation_argmax_counts_local": dict(Counter("unclear" if o == "unclear" else "end" for o in ol)),
        "orientation_argmax_counts_api": dict(Counter("unclear" if o == "unclear" else "end" for o in oa)),
        "macro_f1_local": m(yl, yt), "macro_f1_api": m(ya, yt),
        "paired_api_minus_local": paired,
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--results", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    res = [compare(a.results, a.out, l, p) for l, p in PAIRS]
    with open(os.path.join(a.out, "agreement.json"), "w") as f:
        json.dump(res, f, indent=1, default=float)
    f3 = report.fmt
    for r in res:
        d = r["paired_api_minus_local"]
        print(f"### Tier-1 agreement: {r['api']} vs {r['local']} (n = {r['n']})\n")
        print("| measure | value |\n|---|---|")
        for k, v in [("action argmax agreement (kappa)", f"{f3(r['action_argmax_agreement'])} ({f3(r['action_argmax_kappa'])})"),
                     ("binary decision agreement (kappa)", f"{f3(r['binary_decision_agreement'])} ({f3(r['binary_decision_kappa'])})"),
                     ("P(confirm) Pearson / Spearman", f"{f3(r['p_confirm_pearson'])} / {f3(r['p_confirm_spearman'])}"),
                     ("P(confirm) mean local / API; mean abs diff", f"{f3(r['p_confirm_mean_local'])} / {f3(r['p_confirm_mean_api'])}; {f3(r['p_confirm_mean_abs_diff'])}"),
                     ("orientation argmax agreement (n undirected)", f"{f3(r['orientation_argmax_agreement'])} ({r['orientation_n']})"),
                     ("macro-F1 local / API", f"{f3(r['macro_f1_local'])} / {f3(r['macro_f1_api'])}"),
                     ("ΔF1 API − local [95% CI]", f"{f3(d['delta'])} [{f3(d['ci_low'])}, {f3(d['ci_high'])}]"),
                     ("ΔECE API − local [95% CI]", f"{f3(d['delta_ece'])} [{f3(d['ece_ci_low'])}, {f3(d['ece_ci_high'])}]"),
                     ("action crosstab local|API", ", ".join(f"{k}: {v}" for k, v in sorted(r["action_argmax_crosstab_local_x_api"].items())))]:
            print(f"| {k} | {v} |")
        print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
