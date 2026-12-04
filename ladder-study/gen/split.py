"""Split labelgen output into tier-1 (and tier-0) train / val / test sets.

    python3 ladder-study/gen/split.py --in <labelgen out dir> --out ladder-study/data/split \
        [--seed 0] [--val-fraction 0.05] [--cap] [--train 20000 --val 1000 --test 2000]

Rules (plan, *Simulated data*):

* **test** = the held-out families ``saturation`` and ``twin``, and nothing else;
* **train / val** = the other families, split **by scenario**: every candidate of
  one scenario lands in the same set (tier-1 and tier-0 alike);
* **val** = about ``--val-fraction`` (5%) of each training family's scenarios:
  the scenarios with the smallest hash ``sha256("<seed>:<scenario>")``, at
  least one per family that has two or more scenarios;
* ``--cap`` trims a set to its target by dropping whole scenarios, largest hash
  first, so a capped set is a deterministic subset of the uncapped one.

Records whose ``label`` (or, undirected, ``label_reverse``) is ``unlabelled`` are
excluded and counted. Input lines are copied verbatim. The output is

    <out>/tier1/{train,val,test}.jsonl
    <out>/tier0/{train,val,test}.jsonl     (for the whole-ladder runs, H5)
    <out>/snapshots -> <in>/snapshots      (symlink; the eval harness looks there)
    <out>/split.json                       (the report printed to stdout)

The report gives achieved counts against the targets, the label mix per set and
per family, and how many more scenarios per family the targets need at the
observed candidates-per-scenario yield. Standard library only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

HELDOUT_FAMILIES = ("saturation", "twin")
SPLITS = ("train", "val", "test")
TIERS = ("tier1", "tier0")
UNLABELLED = "unlabelled"
DEFAULT_TARGETS = {"train": 20_000, "val": 1_000, "test": 2_000}  # tier-1, after tier-0 exclusion
PRECEDENCE = {"composition": 3, "causal": 2, "confounded": 1, "spurious": 0}


class SplitError(ValueError):
    pass


def scenario_hash(scenario: str, seed: int) -> float:
    """Uniform in [0, 1), a pure function of (seed, scenario name)."""
    h = hashlib.sha256(f"{seed}:{scenario}".encode("utf-8")).hexdigest()
    return int(h[:16], 16) / 2.0 ** 64


def candidate_label(rec: dict) -> str:
    """The candidate's label as a whole: an undirected candidate takes the
    higher-precedence label of its two orders (eval/metrics.candidate_label)."""
    lab = rec["label"]
    if rec.get("undirected"):
        rev = rec.get("label_reverse", UNLABELLED)
        if PRECEDENCE.get(rev, -1) > PRECEDENCE.get(lab, -1):
            return rev
    return lab


def is_unlabelled(rec: dict) -> bool:
    return rec["label"] == UNLABELLED or (bool(rec.get("undirected")) and
                                          rec.get("label_reverse", UNLABELLED) == UNLABELLED)


# --- reading ---------------------------------------------------------------------

def read_dir(src: str) -> dict:
    """{tier: [(rec, line), ...]} from <src>/tier1/*.jsonl and <src>/tier0/*.jsonl."""
    if any(p.lower().startswith("real") for p in Path(src).resolve().parts):
        raise SplitError(f"{src} looks like the real set; the real set is held out whole and never split")
    out: dict = {}
    for tier in TIERS:
        d = os.path.join(src, tier)
        if not os.path.isdir(d):
            if tier == "tier1":
                raise SplitError(f"{d} does not exist; is {src} a labelgen output directory?")
            out[tier] = []
            continue
        rows = []
        for name in sorted(os.listdir(d)):
            if not name.endswith(".jsonl"):
                continue
            path = os.path.join(d, name)
            with open(path, encoding="utf-8") as f:
                for n, line in enumerate(f, 1):
                    line = line.rstrip("\n")
                    if not line.strip():
                        continue
                    try:
                        rec = json.loads(line)
                    except json.JSONDecodeError as e:
                        raise SplitError(f"{path}:{n}: not JSON: {e}") from e
                    for k in ("id", "scenario", "family", "label"):
                        if k not in rec:
                            raise SplitError(f"{path}:{n}: record lacks {k!r}")
                    if rec.get("source") == "real":
                        raise SplitError(f"{path}:{n}: a real-set record (source=real); never split")
                    rows.append((rec, line))
        out[tier] = rows
    return out


# --- splitting ------------------------------------------------------------------------

def assign(scen_family: dict, seed: int, val_fraction: float) -> dict:
    """{scenario: split}. Held-out families -> test; per training family the
    ``round(val_fraction * n)`` (at least 1 if n >= 2) smallest-hash scenarios ->
    val, the rest -> train."""
    by_fam = defaultdict(list)
    for s, fam in scen_family.items():
        by_fam[fam].append(s)
    out = {}
    for fam, scens in by_fam.items():
        if fam in HELDOUT_FAMILIES:
            out.update({s: "test" for s in scens})
            continue
        scens = sorted(scens, key=lambda s: (scenario_hash(s, seed), s))
        k = round(val_fraction * len(scens))
        if len(scens) >= 2:
            k = max(1, k)
        k = min(k, len(scens) - 1) if len(scens) >= 2 else 0
        out.update({s: "val" for s in scens[:k]})
        out.update({s: "train" for s in scens[k:]})
    return out


def split(data: dict, seed: int = 0, val_fraction: float = 0.05, targets: dict | None = None,
          cap: bool = False) -> tuple[dict, dict]:
    """Returns ({tier: {split: [(rec, line)]}}, report)."""
    targets = dict(DEFAULT_TARGETS if targets is None else targets)
    scen_family: dict = {}
    excluded = Counter()
    kept = {t: [] for t in TIERS}
    for tier in TIERS:
        for rec, line in data.get(tier, []):
            s, fam = rec["scenario"], rec["family"]
            if scen_family.setdefault(s, fam) != fam:
                raise SplitError(f"scenario {s!r} appears in families {scen_family[s]!r} and {fam!r}; "
                                 "scenario names must be unique")
            if is_unlabelled(rec):
                excluded[(tier, fam)] += 1
                continue
            kept[tier].append((rec, line))
    where = assign(scen_family, seed, val_fraction)

    # tier-1 count per scenario, for capping and yields
    t1_per_scen = Counter(rec["scenario"] for rec, _ in kept["tier1"])
    dropped: dict = {sp: [] for sp in SPLITS}
    if cap:
        for sp in SPLITS:
            tgt = targets.get(sp)
            if tgt is None:
                continue
            scens = sorted((s for s, w in where.items() if w == sp), key=lambda s: (scenario_hash(s, seed), s))
            total = sum(t1_per_scen[s] for s in scens)
            while scens and total > tgt:
                s = scens.pop()  # largest hash first
                total -= t1_per_scen[s]
                dropped[sp].append(s)
        for sp in SPLITS:
            for s in dropped[sp]:
                where[s] = None

    out = {t: {sp: [] for sp in SPLITS} for t in TIERS}
    for tier in TIERS:
        for rec, line in kept[tier]:
            sp = where[rec["scenario"]]
            if sp is not None:
                out[tier][sp].append((rec, line))
        for sp in SPLITS:
            out[tier][sp].sort(key=lambda rl: (rl[0]["family"], rl[0]["scenario"], rl[0]["id"]))
    gen_t1 = Counter(rec["family"] for rec, _ in kept["tier1"])  # before any cap
    return out, report(out, scen_family, gen_t1, excluded, dropped, targets, seed, val_fraction, cap)


def report(out, scen_family, gen_t1, excluded, dropped, targets, seed, val_fraction, cap) -> dict:
    rep: dict = {"seed": seed, "val_fraction": val_fraction, "capped": cap, "targets_tier1": targets,
                 "heldout_families": list(HELDOUT_FAMILIES), "splits": {}, "families": {},
                 "excluded_unlabelled": {f"{t}/{fam}": n for (t, fam), n in sorted(excluded.items())},
                 "dropped_by_cap": {sp: len(v) for sp, v in dropped.items()}}
    for sp in SPLITS:
        t1, t0 = out["tier1"][sp], out["tier0"][sp]
        scens = {r["scenario"] for r, _ in t1} | {r["scenario"] for r, _ in t0}
        fams: dict = {}
        for fam in sorted({r["family"] for r, _ in t1} | {r["family"] for r, _ in t0}):
            f1 = [r for r, _ in t1 if r["family"] == fam]
            f0 = [r for r, _ in t0 if r["family"] == fam]
            fams[fam] = {"scenarios": len({r["scenario"] for r in f1 + f0}), "tier1": len(f1), "tier0": len(f0),
                         "tier1_labels": dict(sorted(Counter(candidate_label(r) for r in f1).items())),
                         "tier0_labels": dict(sorted(Counter(candidate_label(r) for r in f0).items()))}
        tgt = targets.get(sp)
        rep["splits"][sp] = {
            "scenarios": len(scens), "tier1": len(t1), "tier0": len(t0),
            "tier1_target": tgt, "tier1_shortfall": max(0, tgt - len(t1)) if tgt is not None else None,
            "tier1_labels": dict(sorted(Counter(candidate_label(r) for r, _ in t1).items())),
            "tier0_labels": dict(sorted(Counter(candidate_label(r) for r, _ in t0).items())),
            "families": fams,
        }
    # Scenarios still needed per family, at each family's observed tier-1 yield.
    # Training families share train+val targets equally; held-out families share test.
    gen_scens = Counter(scen_family.values())  # every generated scenario, capped or not
    train_fams = sorted(f for f in gen_scens if f not in HELDOUT_FAMILIES)
    test_fams = sorted(f for f in gen_scens if f in HELDOUT_FAMILIES)
    pool = {fam: (targets.get("train") or 0) + (targets.get("val") or 0) for fam in train_fams}
    for fam in train_fams:
        pool[fam] /= max(1, len(train_fams))
    for fam in test_fams:
        pool[fam] = (targets.get("test") or 0) / max(1, len(HELDOUT_FAMILIES))
    for fam in sorted(gen_scens):
        n_s, n_1 = gen_scens[fam], gen_t1[fam]
        y = n_1 / n_s if n_s else 0.0
        need = pool.get(fam, 0.0)
        more = (math.ceil(need / y) - n_s) if y > 0 else None
        rep["families"][fam] = {
            "role": "test" if fam in HELDOUT_FAMILIES else "train/val",
            "scenarios_generated": n_s, "tier1_records": n_1, "tier1_per_scenario": round(y, 3),
            "tier1_share_of_target": round(need, 1),
            "more_scenarios_needed": max(0, more) if more is not None else None,
        }
    for fam in HELDOUT_FAMILIES:
        if fam not in gen_scens:
            rep["families"][fam] = {"role": "test", "scenarios_generated": 0, "tier1_records": 0,
                                    "tier1_per_scenario": None, "more_scenarios_needed": None,
                                    "note": "family absent from the input"}
    rep["tier1_total"] = sum(len(out["tier1"][sp]) for sp in SPLITS)
    return rep


# --- writing ---------------------------------------------------------------------------------

def write(out: dict, rep: dict, src: str, dst: str, link_snapshots: bool = True) -> None:
    for tier in TIERS:
        os.makedirs(os.path.join(dst, tier), exist_ok=True)
        for sp in SPLITS:
            with open(os.path.join(dst, tier, f"{sp}.jsonl"), "w", encoding="utf-8") as f:
                for _, line in out[tier][sp]:
                    f.write(line + "\n")
    snap_src = os.path.abspath(os.path.join(src, "snapshots"))
    snap_dst = os.path.join(dst, "snapshots")
    if link_snapshots and os.path.isdir(snap_src):
        if os.path.islink(snap_dst):
            os.unlink(snap_dst)
        if not os.path.exists(snap_dst):
            os.symlink(snap_src, snap_dst)
    with open(os.path.join(dst, "split.json"), "w", encoding="utf-8") as f:
        json.dump(dict(rep, source=os.path.abspath(src)), f, indent=2, sort_keys=True)
        f.write("\n")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--in", dest="src", required=True, help="labelgen output directory (tier0/, tier1/, snapshots/)")
    ap.add_argument("--out", required=True, help="output directory")
    ap.add_argument("--seed", type=int, default=0, help="seed of the scenario hash (default 0)")
    ap.add_argument("--val-fraction", type=float, default=0.05, help="share of training-family scenarios in val")
    ap.add_argument("--train", type=int, default=DEFAULT_TARGETS["train"], help="tier-1 train target")
    ap.add_argument("--val", type=int, default=DEFAULT_TARGETS["val"], help="tier-1 val target")
    ap.add_argument("--test", type=int, default=DEFAULT_TARGETS["test"], help="tier-1 test target")
    ap.add_argument("--cap", action="store_true", help="trim each set to its target, dropping whole scenarios")
    ap.add_argument("--no-snapshot-link", action="store_true", help="do not symlink <out>/snapshots")
    a = ap.parse_args(argv)
    if not 0 <= a.val_fraction < 1:
        print("split: --val-fraction must be in [0, 1)", file=sys.stderr)
        return 2
    try:
        data = read_dir(a.src)
        out, rep = split(data, a.seed, a.val_fraction, {"train": a.train, "val": a.val, "test": a.test}, a.cap)
    except SplitError as e:
        print(f"split: {e}", file=sys.stderr)
        return 2
    write(out, rep, a.src, a.out, not a.no_snapshot_link)
    print(json.dumps(rep, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
