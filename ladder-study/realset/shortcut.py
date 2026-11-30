"""Design check: can structure alone predict the real set's labels? (no data, no model run
on testbed data — it enumerates the pairs the label table labels in ``sessions.json``)

    python shortcut.py [--sessions-json sessions.json] [--out result.json]

For every wave of every session it enumerates the labellable tier-1 pairs a session could
yield — each planted pod's metrics against every node target (directed), against the disk
(undirected) and against every other pod of its wave (undirected) — labels them with
``labels.py`` (composition and unlabelled pairs dropped), and reports:

* the two-feature rule "pod <-> pod negative; pod -> node positive iff same resource";
* names-only logistic regressions, session-grouped 5-fold CV: ``structure`` (kinds of the
  two ends and the resource of each, one-hot, additive), ``structure_cell`` (the saturated
  cell model: majority per structural cell), ``metric_names`` (one-hot metric name of each
  end plus kinds);
* the label mix per stratum (SCHEMA strata and the structural H1 strata).

The enumeration weighs every labellable pair once; the proposer's yields weigh them
differently, which only the rehearsal measures.
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import labels as L  # noqa: E402

NPROC = {"rpi4": 4, "orin8": 6, "orin16": 8}
POD_METRICS = [L.CPU_UTIL, L.THR, L.PSI, L.CONT, L.MEM_UTIL, L.MEM_PSI, L.IO_PSI]
NODE = [L.CPU_UTIL, L.USER, "system.cpu.system", L.IOWAIT, L.PSI, L.CONT,
        L.MEM_UTIL, L.MEM_PSI, "memory_contention_ratio", L.RAM_FREE, "system.ram.used",
        "system.ram.cached", "system.ram.buffers", L.IO_PSI, "system.io.in", "system.io.out"]
DISK = ["disk.io.reads", "disk.io.writes", L.DISK_UTIL]


def preflight(machine):
    return {"nproc": NPROC[machine], "ram_shmem_dims": ["used"], "ram_pagecache_dims": ["cached"],
            "psi_throttle_at_root": True}


def enumerate_items(plans, pf=preflight):
    items = []
    for s in plans:
        dev = "mmcblk0" if s["machine"] == "rpi4" else "nvme0n1"
        pods_jsonl = [{"event": "applied", "name": p["name"], "uid": p["name"]}
                      for c in s["configs"] for p in c["pods"]]
        man = L.build_manifest(s, pods_jsonl, pf(s["machine"]))
        for w in sorted({c["wave"] for c in s["configs"]}):
            pods = [p["name"] for c in s["configs"] if c["wave"] == w for p in c["pods"]]
            cand = []
            for a in pods:
                for m in POD_METRICS:
                    cand += [(f"{m}@pod:{a}", t, False) for t in NODE]
                    cand += [(f"{t}@disk:{dev}", f"{m}@pod:{a}", True) for t in DISK]
            for i, a in enumerate(pods):
                for b in pods[i + 1:]:
                    cand += [(f"{m}@pod:{a}", f"{n}@pod:{b}", True) for m in POD_METRICS for n in POD_METRICS]
            for f, t, und in cand:
                r = L.label_candidate(f, t, und, man)
                if r is None or L._best(r[0], r[1]) == L.COMPOSITION:
                    continue
                lab, rev, cfg = r
                items.append({"session": s["session"], "machine": s["machine"], "from": f, "to": t,
                              "label": L._best(lab, rev), "y": L.binary(lab, rev),
                              "stratum": L.stratum(f, t, lab, rev, man), "h1": L.h1_stratum(f, t),
                              "basis": L.label_basis(f, t, lab, rev, man), "config": cfg})
    return items


def structure(it):
    """(pod end kind, other end kind, resource of the pod-side metric, resource of the other)."""
    a, b = L.parse(it["from"]), L.parse(it["to"])
    if b.kind == "pod" and a.kind != "pod":
        a, b = b, a
    kind = lambda e: "pod" if e.kind == "pod" else "node"
    return (kind(a), kind(b), L.metric_resource(a.metric), L.metric_resource(b.metric))


def two_feature_rule(it):
    k = structure(it)
    if k[1] == "pod":
        return 0
    return int(k[2] == k[3])


def _onehot(rows, vocab=None):
    if vocab is None:
        vocab = sorted({(j, v) for r in rows for j, v in enumerate(r)})
    idx = {v: i for i, v in enumerate(vocab)}
    X = np.zeros((len(rows), len(vocab) + 1))
    X[:, -1] = 1.0
    for i, r in enumerate(rows):
        for j, v in enumerate(r):
            if (j, v) in idx:
                X[i, idx[(j, v)]] = 1.0
    return X, vocab


def logreg(X, y, l2=1e-3, iters=50):
    w = np.zeros(X.shape[1])
    for _ in range(iters):
        p = 1 / (1 + np.exp(-X @ w))
        g = X.T @ (p - y) + l2 * w
        H = (X * (p * (1 - p))[:, None]).T @ X + l2 * np.eye(X.shape[1])
        step = np.linalg.solve(H, g)
        w -= step
        if np.max(np.abs(step)) < 1e-8:
            break
    return w


def cv_accuracy(feats, y, groups, folds=5, saturated=False):
    sessions = sorted(set(groups))
    fold_of = {s: i % folds for i, s in enumerate(sessions)}
    f = np.array([fold_of[g] for g in groups])
    right = 0
    for k in range(folds):
        tr, te = f != k, f == k
        if saturated:
            cell: dict = {}
            for r, t in zip([feats[i] for i in np.where(tr)[0]], y[tr]):
                cell.setdefault(r, []).append(t)
            maj = {r: int(np.mean(v) >= 0.5) for r, v in cell.items()}
            prior = int(np.mean(y[tr]) >= 0.5)
            pred = np.array([maj.get(feats[i], prior) for i in np.where(te)[0]])
        else:
            Xtr, vocab = _onehot([feats[i] for i in np.where(tr)[0]])
            Xte, _ = _onehot([feats[i] for i in np.where(te)[0]], vocab)
            pred = (Xte @ logreg(Xtr, y[tr]) > 0).astype(int)
        right += int(np.sum(pred == y[te]))
    return right / len(y)


def report(items) -> dict:
    y = np.array([it["y"] for it in items])
    groups = [it["session"] for it in items]
    st = [structure(it) for it in items]
    names = [(structure(it)[0], structure(it)[1], L.parse(it["from"]).metric, L.parse(it["to"]).metric)
             for it in items]
    rule = np.array([two_feature_rule(it) for it in items])
    out = {"items": len(items), "positive_share": float(y.mean()),
           "majority_class_accuracy": float(max(y.mean(), 1 - y.mean())),
           "two_feature_rule_accuracy": float(np.mean(rule == y)),
           "names_only_cv_accuracy": {
               "structure": cv_accuracy(st, y, groups),
               "structure_cell": cv_accuracy(st, y, groups, saturated=True),
               "metric_names": cv_accuracy(names, y, groups),
               "metric_names_cell": cv_accuracy(names, y, groups, saturated=True)}}
    h1 = [i for i, it in enumerate(items) if it["h1"] in L.H1_STRATA]
    yh = y[h1]
    out["h1"] = {"items": len(h1), "positive_share": float(yh.mean()),
                 "two_feature_rule_accuracy": float(np.mean(rule[h1] == yh)),
                 "names_only_cv_accuracy": {
                     "structure": cv_accuracy([st[i] for i in h1], yh, [groups[i] for i in h1]),
                     "metric_names": cv_accuracy([names[i] for i in h1], yh, [groups[i] for i in h1]),
                     "metric_names_cell": cv_accuracy([names[i] for i in h1], yh, [groups[i] for i in h1],
                                                      saturated=True)}}
    # Metric-name cells holding both classes: the items names alone cannot decide.
    cells = collections.defaultdict(list)
    for i in h1:
        cells[names[i]].append(int(y[i]))
    mixed = [i for i in h1 if 0 < np.mean(cells[names[i]]) < 1]
    out["h1"]["mixed_name_cells"] = {"items": len(mixed), "share_of_h1": len(mixed) / max(1, len(h1)),
                                     "positive_share": float(np.mean(y[mixed])) if mixed else None}
    for key in ("stratum", "h1"):
        mix = collections.defaultdict(collections.Counter)
        for it in items:
            mix[it[key]][it["label"]] += 1
        out[f"mix_{key}"] = {k: {"n": sum(v.values()), "positive_share": v[L.CAUSAL] / sum(v.values()),
                                 "labels": dict(v)} for k, v in sorted(mix.items())}
    rule_cells = collections.defaultdict(collections.Counter)
    for it, s in zip(items, st):
        rule_cells[" ".join(s)][it["label"]] += 1
    out["structural_cells"] = {k: dict(v) for k, v in sorted(rule_cells.items())}
    out["by_basis"] = dict(collections.Counter(b for it in items for b in it["basis"]))
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sessions-json", default=os.path.join(HERE, "sessions.json"))
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    from sessions import load_plans   # the file, or the same schedule rebuilt from the seed
    plans = load_plans(a.sessions_json)["sessions"]
    res = report(enumerate_items(plans))
    txt = json.dumps(res, indent=1)
    if a.out:
        with open(a.out, "w") as fh:
            fh.write(txt + "\n")
    print(txt)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
