"""Metric-name cells and the mixed-name-cell indicator, from training data only.

    python ladder-study/eval/name_cells.py --split train --split-report data/split/split.json \
        --train data/split/tier1/train.jsonl [--train ...] [--min-minority 1] --out results/name_cells.json

A candidate's **name cell** is the pair of its ends' names with identities removed:
``<metric>@<subject kind>`` for a subject property (``cpu_utilization@pod``), the bare
metric for a node property (``cpu_utilization``); ``a -> b`` for a directed candidate,
the two names sorted and joined by ``<->`` for an undirected one. A cell is **mixed**
when the training split holds it with both classes (causal and not causal, the
candidate label of ``metrics.candidate_label``). Within an unmixed cell the names alone
decide the label on the training data, so the mixed-name-cell subset is where a
reviewer has to read evidence.

``--min-minority N`` (default 1) asks more of a mixed cell: its less frequent class must
hold at least N training records, so a cell with one stray record of the other class can be
counted as decided by names (N = 1: any cell holding both classes is mixed).

The guard: ``--split train`` is required (no other value is accepted) together with
``--split-report``, the ``split.json`` that ``gen/split.py`` wrote. Every record's scenario is
looked up in ``split.assign`` — the same assignment, recomputed from the report's seed,
val fraction and source directory — and a record whose scenario is not assigned ``train``
(a validation or held-out scenario, or one the source does not hold) is refused.

The file is computed from the training split only and passed to the harness
(``--name-cells``), which marks each evaluated item ``name_cell_mixed`` (true, false, or
-- for a cell the training split never held -- false with ``name_cell_seen`` false). It
refuses held-out families and the real set: they are never training data.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import metrics as M  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "gen"))
import split as SP  # noqa: E402

HELDOUT_FAMILIES = frozenset({"saturation", "twin"})


def end_name(prop_id: str) -> str:
    """``metric@kind`` for a subject property, the bare metric for a node property."""
    if "@" not in prop_id:
        return prop_id
    metric, subject = prop_id.split("@", 1)
    return f"{metric}@{subject.split(':', 1)[0]}"


def name_cell(from_id: str, to_id: str, undirected: bool) -> str:
    a, b = end_name(from_id), end_name(to_id)
    if undirected:
        a, b = sorted((a, b))
        return f"{a} <-> {b}"
    return f"{a} -> {b}"


def record_cell(rec: dict) -> str:
    return name_cell(rec["from"], rec["to"], bool(rec["undirected"]))


def cell_counts(records) -> dict:
    """{cell: {"n", "positive"}} over labelled, tier-1 records (tier 0 settles the rest)."""
    out: dict = defaultdict(lambda: {"n": 0, "positive": 0})
    for r in records:
        if (r.get("tier0") or {}).get("settled"):
            continue
        und = bool(r["undirected"])
        lab = M.candidate_label(r["label"], r.get("label_reverse") if und else None, und)
        c = out[record_cell(r)]
        c["n"] += 1
        c["positive"] += int(lab == M.CAUSAL)
    return dict(out)


def mixed(counts: dict, min_minority: int = 1) -> list:
    """Cells whose less frequent class holds at least min_minority records."""
    return sorted(c for c, v in counts.items() if min(v["positive"], v["n"] - v["positive"]) >= min_minority)


def train_assignment(report_path: str) -> dict:
    """{scenario: split} as gen/split.py assigned it: split.assign over the report's source
    directory with the report's seed and val fraction."""
    with open(report_path, encoding="utf-8") as fh:
        rep = json.load(fh)
    for k in ("source", "seed", "val_fraction"):
        if k not in rep:
            raise SystemExit(f"{report_path}: not a split.py report (no {k!r})")
    data = SP.read_dir(rep["source"])
    scen_family = {}
    for rows in data.values():
        for rec, _ in rows:
            scen_family.setdefault(rec["scenario"], rec["family"])
    return SP.assign(scen_family, rep["seed"], rep["val_fraction"])


def build(paths: list, assignment: dict | None = None, min_minority: int = 1) -> dict:
    import harness as H  # here, not at the top: harness imports this module
    recs = []
    for p in paths:
        with open(p, encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                r = json.loads(line)
                # real by the harness's own rule (source/family "real" in any case, a session-style id)
                if H._is_real_record(r) or r.get("family") in HELDOUT_FAMILIES:
                    raise SystemExit(f"{p}: {r.get('id')} is not training data (source {r.get('source')!r}, "
                                     f"family {r.get('family')!r}): name cells come from the training split only")
                if assignment is not None and assignment.get(r.get("scenario")) != "train":
                    raise SystemExit(f"{p}: {r.get('id')} is in scenario {r.get('scenario')!r}, which split.py "
                                     f"assigns to {assignment.get(r.get('scenario'))!r}, not train")
                if r.get("label") not in M.PRECEDENCE:
                    continue
                recs.append(r)
    if min_minority < 1:
        raise SystemExit("--min-minority must be at least 1")
    counts = cell_counts(recs)
    return {"definition": "name cell = end names (metric@subject-kind | node metric), directed a -> b, "
                          "undirected sorted a <-> b; mixed = both classes among tier-1 training records, "
                          "the less frequent with at least min_minority records",
            "min_minority": min_minority,
            "train_files": [os.path.basename(p) for p in paths], "n_records": sum(v["n"] for v in counts.values()),
            "cells": dict(sorted(counts.items())), "mixed": mixed(counts, min_minority)}


def load(path: str) -> dict:
    """The harness's view: {"mixed": set, "seen": set}."""
    with open(path, encoding="utf-8") as fh:
        d = json.load(fh)
    if not isinstance(d, dict) or not isinstance(d.get("mixed"), list) or not isinstance(d.get("cells"), dict):
        raise ValueError(f"{path}: not a name_cells.py file (want 'cells' and 'mixed')")
    return {"mixed": set(d["mixed"]), "seen": set(d["cells"])}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train", action="append", required=True, help="training-split labelgen JSONL (repeatable)")
    ap.add_argument("--split", required=True, choices=["train"],
                    help="the split the records must come from: train (the only value accepted)")
    ap.add_argument("--split-report", required=True,
                    help="split.json from gen/split.py: its assignment is recomputed and every record checked")
    ap.add_argument("--min-minority", type=int, default=1,
                    help="a cell is mixed when its less frequent class holds at least this many records (default 1)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    d = build(a.train, train_assignment(a.split_report), a.min_minority)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as fh:
        json.dump(d, fh, indent=1, sort_keys=True)
    print(f"{d['n_records']} records, {len(d['cells'])} cells, {len(d['mixed'])} mixed -> {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
