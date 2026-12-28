"""Build the real tier-2 task file (decision D-20) from the frozen real set.

    ladder-study/.venv/bin/python ladder-study/realset/tier2_real.py \\
        --candidates ladder-study/data/real/candidates.jsonl \\
        --out ladder-study/data/real-tier2.jsonl

Run once, inside the freeze (A-12, ``realset/README.md`` *Freeze procedure*), after
``candidates.jsonl`` and its snapshots are hashed. Writes ONE JSONL file (``--out``) whose
sha256 is pinned in ``STUDY.lock`` as ``real_set_tier2_tasks_sha256``, and a report next to
it (``<out>.report.json``, also printed) holding the exact command line to record as
``real_set_tier2_tasks_command``, the input hashes (``candidates_sha256``, and
``snapshots_sha256`` computed exactly as the README's snapshot-set pipeline computes it),
the builder's own source hashes, the counts and the answer-balance table.

The records are the shapes ``gen/tier2_tasks.py`` writes, built by its own functions
(``review_task``, ``explain_tasks``), so a real review task is what the harness's real rule
expects of it (``eval/harness.py`` ``_verify_derived_real_record``: equal to
``review_task`` of its frozen parent):

* **review** -- one per tier-1 item of ``candidates.jsonl`` (a record tier 0 left open:
  ``tier0.settled`` false) that has a snapshot, ``id = <frozen candidate id>/review``.
* **explain** -- per review moment (``snapshot_id``) that holds a tier-1 item, the
  templates' questions (``gen/tier2_tasks.TEMPLATES``, at most one per template), anchored
  to the moment's first tier-1 item by id; ``id = <snapshot_id>/explain/<template>``. A
  real anchor also lends its ``session``, ``config``, ``machine`` and ``label_basis``
  (``REAL_ANCHOR_FIELDS``): the clustered bootstrap (sessions -> configurations) and the
  label-convention sensitivity analyses read them, and a simulated record has none of them.

Selection rules -- everything else in the input becomes a task; nothing is sampled:

1. Tier-0-settled records get no task: they are not tier-1 items (``labels.summary``) and
   ``gen/tier2_tasks.py`` derives tier 2 from tier 1 only. They stay in
   ``candidates.jsonl`` for H5. Their count is reported.
2. Tier-1 items without a snapshot (``snapshot_id`` empty or absent) get no task, review or
   Explain: export-live writes them for reviews outside any capture cycle and for cycles
   whose snapshot was not written (``LiveGaps.ReviewsOutsideCycles``,
   ``MissingSnapshots``), and a tier-2 task needs the snapshot its tools run on. They stay
   tier-1 items in ``candidates.jsonl``; their count is reported as
   ``tier1_without_snapshot``.
3. Every other tier-1 item gets a review task. A record whose ``label`` (or, undirected,
   ``label_reverse``) is not one of the table's labels (``labels.PRECEDENCE``: export-live's
   ``unassigned``, or ``unlabelled``) is refused, not skipped: ``labels.apply_labels`` never
   writes one, so its presence means the file is not the frozen export.
4. Explain questions: every template that applies at a moment (a template returns nothing
   when its question has no single answer there, ``gen/tier2_tasks.py``). The templates'
   own choices (which property, which relationship) are ``pick`` with ``SEED`` = 0,
   recorded in the report.
5. No split (the real set is held out whole), no cap and no ratio, and no answer-balance
   dropping (D-20 pins one file of every real task; dropping would remove real items).
   The balance table (``answer_balance``) is reported, not enforced: a template whose
   majority answer exceeds ``MAX_MAJORITY`` is listed under ``majority_over_limit`` for
   the analysis to read against a constant-answer baseline.

Guards: the candidates file must be named ``candidates.jsonl`` and look real (a path
component starting with ``real``, ``harness.is_real_file``), the snapshot directory and
the output must look real too, and every record must be real (``harness.is_real_record``),
with ``tier0`` an object whose ``settled`` is a boolean and ``undirected`` a boolean (as
``harness._check_record``); a snapshot may not be a symbolic link (the README's ``find
-type f`` does not hash one), and it must be of its records' moment (its ``scenario``
and ``cycle`` equal theirs); the snapshot set and ``candidates.jsonl`` must hash the
same before and after the build;
the output may not be inside the candidates' or the snapshots' directory and may not
exist, nor may its report. Same inputs give a byte-identical file: records sorted by
(family, scenario, task, id), canonical JSON as ``gen/tier2_tasks.write``. Runs in the
study venv (the real-record rule is ``eval/harness.py``'s, which imports numpy).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shlex
import sys
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "gen"))
sys.path.insert(0, os.path.join(HERE, "..", "eval"))
import tier2_tasks as T  # noqa: E402
from harness import is_real_file, is_real_record  # noqa: E402
from labels import PRECEDENCE  # noqa: E402

# The templates' pick seed. Fixed: the pinned file has one reproducible form.
SEED = 0
# Fields of a real anchor an Explain question copies beyond gen/tier2_tasks.ANCHOR_FIELDS.
REAL_ANCHOR_FIELDS = T.ANCHOR_FIELDS + ("session", "config", "machine", "label_basis")


class RealTaskError(ValueError):
    pass


def _resolved(path: str) -> str:
    return os.path.realpath(os.path.abspath(path))


def _inside(path: str, directory: str) -> bool:
    p, d = _resolved(path), _resolved(directory)
    return os.path.commonpath([p, d]) == d


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def snapshot_set_sha256(snapshots: str) -> str:
    """The README's snapshot-set hash, run from the snapshot directory's parent:
    ``find <name> -type f -name '*.json' | LC_ALL=C sort | xargs shasum -a 256 | shasum -a 256``.
    Each line is ``<sha256>  <name>/<relative path>``, sorted bytewise by path. As ``find``
    (no ``-L``) does, symbolic links are neither listed nor followed, the starting point
    included, and ``<name>`` is the directory's name as given, not as resolved."""
    root = os.path.normpath(snapshots)
    parent, name = os.path.dirname(root), os.path.basename(root)
    paths = []
    if not os.path.islink(root):
        for d, _, files in os.walk(root):  # followlinks=False: a linked directory is not entered
            for f in files:
                full = os.path.join(d, f)
                if f.endswith(".json") and os.path.isfile(full) and not os.path.islink(full):
                    paths.append(os.path.join(name, os.path.relpath(full, root)))
    paths.sort(key=lambda p: p.encode("utf-8"))
    lines = "".join(f"{sha256_file(os.path.join(parent, p))}  {p}\n" for p in paths)
    return hashlib.sha256(lines.encode("utf-8")).hexdigest()


def check_paths(candidates: str, snapshots: str, out: str) -> None:
    if os.path.basename(candidates) != "candidates.jsonl":
        raise RealTaskError(f"{candidates}: the input is the frozen candidates.jsonl of the real export")
    for what, p in (("candidates", candidates), ("snapshot directory", snapshots), ("output", out)):
        if not is_real_file(p):
            raise RealTaskError(f"{what} {p} does not look like the real set (no path component starting with "
                                "'real'); this builder reads and writes the real set only")
    if not os.path.isfile(candidates):
        raise RealTaskError(f"{candidates} does not exist")
    if not os.path.isdir(snapshots):
        raise RealTaskError(f"snapshot directory {snapshots} does not exist")
    if os.path.islink(os.path.normpath(snapshots)):
        raise RealTaskError(f"snapshot directory {snapshots} is a symbolic link; the README's snapshot-set hash "
                            "(find without -L) would not cover it")
    for d in (os.path.dirname(_resolved(candidates)), snapshots):
        if _inside(out, d):
            raise RealTaskError(f"output {out} is inside the input directory {d}; write it elsewhere")
    for p in (out, report_path(out)):
        if os.path.lexists(p):
            raise RealTaskError(f"{p} exists; the builder never overwrites (the freeze writes a new file)")


def report_path(out: str) -> str:
    return out + ".report.json"


def read_candidates(path: str) -> list[dict]:
    recs, ids = [], set()
    with open(path, encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError as e:
                raise RealTaskError(f"{path}:{n}: not JSON: {e}") from e
            for k in ("id", "scenario", "family", "label", "from", "to", "undirected", "tier0"):
                if k not in rec:
                    raise RealTaskError(f"{path}:{n}: record lacks {k!r}")
            tier0 = rec["tier0"]
            if not isinstance(tier0, dict) or not isinstance(tier0.get("settled"), bool):
                raise RealTaskError(f"{path}:{n}: {rec['id']}: tier0 must be an object with a boolean 'settled'")
            if not isinstance(rec.get("undirected"), bool):
                raise RealTaskError(f"{path}:{n}: {rec['id']}: undirected must be a boolean")
            if not is_real_record(rec):
                raise RealTaskError(f"{path}:{n}: {rec['id']} is not a real-set record; the real tier-2 file is "
                                    "built from the real export alone")
            if rec["id"] in ids:
                raise RealTaskError(f"{path}:{n}: duplicate id {rec['id']}")
            ids.add(rec["id"])
            recs.append(rec)
    return recs


def load_snapshot(snapshots: str, sid: str) -> dict:
    if os.path.islink(os.path.join(snapshots, sid + ".json")):
        raise RealTaskError(f"snapshot {sid}.json is a symbolic link; the README's snapshot-set hash (find "
                            "-type f) does not cover it")
    try:
        snap = T.load_snapshot(snapshots, sid)
    except T.TaskError as e:
        raise RealTaskError(str(e)) from e
    if snap.get("snapshot_id", sid) != sid:
        raise RealTaskError(f"snapshot {sid}.json holds snapshot_id {snap['snapshot_id']!r}")
    return snap


def build(records: list[dict], snapshots: str) -> tuple[list[dict], dict]:
    """Returns (tasks, counts). See the module docstring for the selection rules."""
    settled = [r for r in records if r["tier0"]["settled"] is True]
    tier1 = sorted((r for r in records if r["tier0"]["settled"] is False), key=lambda r: r["id"])
    tasks, by_snap, no_snapshot = [], defaultdict(list), 0
    for rec in tier1:
        labels = [rec["label"]] + ([rec.get("label_reverse")] if rec.get("undirected") else [])
        if any(lab not in PRECEDENCE for lab in labels):
            raise RealTaskError(f"{rec['id']}: label {labels} is not the table's (labels.PRECEDENCE); the frozen "
                                "export holds labelled records only")
        if not rec.get("snapshot_id"):
            no_snapshot += 1  # rule 2: stays a tier-1 item, no tier-2 task
            continue
        tasks.append(T.review_task(rec))
        by_snap[rec["snapshot_id"]].append(rec)
    for sid in sorted(by_snap):
        snap = load_snapshot(snapshots, sid)
        for rec in by_snap[sid]:
            for k in ("scenario", "cycle"):
                if k not in snap or k not in rec or snap[k] != rec[k]:
                    raise RealTaskError(f"snapshot {sid}: {k} {snap.get(k)!r} is not its record {rec['id']}'s "
                                        f"{rec.get(k)!r}; a snapshot must be of its records' moment")
        tasks.extend(T.explain_tasks(snap, by_snap[sid][0], SEED, REAL_ANCHOR_FIELDS))
    dup = [k for k, n in Counter(t["id"] for t in tasks).items() if n > 1]
    if dup:
        raise RealTaskError(f"duplicate task ids: {dup[:5]}")
    tasks.sort(key=lambda t: (t["family"], t["scenario"], t["task"], t["id"]))
    table = T.answer_balance(tasks)
    counts = {
        "records": len(records), "tier0_settled_excluded": len(settled), "tier1_items": len(tier1),
        "tier1_without_snapshot": no_snapshot,
        "review": sum(t["task"] == "review" for t in tasks), "explain": sum(t["task"] == "explain" for t in tasks),
        "review_moments": len(by_snap), "sessions": len({t["scenario"] for t in tasks}),
        "explain_templates": dict(sorted(Counter(t["template"] for t in tasks if t["task"] == "explain").items())),
        "answer_balance": table, "max_majority": T.MAX_MAJORITY,
        "majority_over_limit": sorted(tpl for tpl, row in table.items() if row["majority_share"] > T.MAX_MAJORITY),
    }
    return tasks, counts


def _shown(path: str) -> str:
    """A path relative to the working directory when it lies beneath it, else absolute."""
    path = os.path.abspath(path)
    rel = os.path.relpath(path)
    return path if rel.startswith("..") else rel


def command_line(argv: list[str]) -> str:
    """The command as it is to be recorded: the interpreter and the script (relative to the
    working directory when beneath it) and the arguments exactly as given."""
    return shlex.join([_shown(sys.executable), _shown(__file__), *argv])


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--candidates", required=True, help="the frozen <real export>/candidates.jsonl")
    ap.add_argument("--snapshots", help="the export's snapshot directory (default <candidates dir>/snapshots)")
    ap.add_argument("--out", required=True, help="the real tier-2 task file to write (must not exist)")
    a = ap.parse_args(argv)
    snapshots = a.snapshots or os.path.join(os.path.dirname(a.candidates), "snapshots")
    try:
        check_paths(a.candidates, snapshots, a.out)
        cand_sha, snap_sha = sha256_file(a.candidates), snapshot_set_sha256(snapshots)
        tasks, counts = build(read_candidates(a.candidates), snapshots)
        if sha256_file(a.candidates) != cand_sha:
            raise RealTaskError(f"{a.candidates} changed while it was read")
        if snapshot_set_sha256(snapshots) != snap_sha:
            raise RealTaskError(f"the snapshot set {snapshots} changed while it was read")
    except RealTaskError as e:
        print(f"tier2_real: {e}", file=sys.stderr)
        return 2
    except T.TaskError as e:
        print(f"tier2_real: {e}", file=sys.stderr)
        return 2
    body = "".join(json.dumps(t, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n" for t in tasks)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "x", encoding="utf-8") as f:
        f.write(body)
    rep = {
        "command": command_line(argv), "seed": SEED,
        "candidates_sha256": cand_sha, "snapshots_sha256": snap_sha,
        "tier2_tasks_sha256": hashlib.sha256(body.encode("utf-8")).hexdigest(),
        "builder_sha256": {name: sha256_file(os.path.join(HERE, "..", d, name))
                           for d, name in (("realset", "tier2_real.py"), ("gen", "tier2_tasks.py"),
                                           ("gen", "split.py"), ("realset", "labels.py"))},
        **counts,
    }
    with open(report_path(a.out), "x", encoding="utf-8") as f:
        json.dump(rep, f, indent=2, sort_keys=True)
        f.write("\n")
    print(json.dumps(rep, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
