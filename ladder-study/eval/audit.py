"""Gate-gaming audit kit (pre-registered secondary analysis; plan §secondary analyses, prereg D15).

"100 random test answers per tier-2 arm (RL and distillation), blinded to arm, scored
against a written rubric for irrelevant or padded citations; grounded-correct recomputed
with flagged items as fails, reported next to H2." The gate and the reward are unchanged:
this kit only reads the harness's scored rows and a rater's flags.

    python ladder-study/eval/audit.py rubric [--rubric eval/audit_rubric.md]
    python ladder-study/eval/audit.py sample --arms rl=rl.items.jsonl distill=d.items.jsonl \\
        --predictions rl=rl.preds.jsonl distill=d.preds.jsonl --dataset data/tier2/test.jsonl \\
        --seed 7 [--n 100] [--rubric eval/audit_rubric.md] --out-dir audit/ [--allow-heldout]
    python ladder-study/eval/audit.py score --key audit/key.json --flags audit/flags.jsonl \\
        --out audit/result.json [--rubric ...] [--arms rl=... ] [--allow-heldout]

Inputs per arm (the caller names the arms; the kit does not decide which is RL or
distillation): the harness's ``--items-out`` rows (``kind``, ``grounded_correct``, the
row key ``item_id model_id technique seed``), that run's predictions file (the answer
and its ``transcript``), and the tier-2 dataset files (the question the rater judges
relevance against). Only tier-2 rows (``kind`` ``tier2`` or ``explain``) are sampled; an
arm file holding any other row is refused.

Outputs of ``sample``: ``blinded.jsonl`` (what the rater sees: no arm, model, run, item
id, gate result, correctness or reward), ``key.json`` (blind id -> arm and row key, seed,
n, sha256 of every input and of the rubric), ``flags.template.jsonl`` (one line per
blind id, every criterion null, ``note`` empty). ``score`` joins the filled flags back
through the key and recomputes grounded-correct with flagged items as fails.

Held-out rule: the audit reads test answers, so ``sample`` and ``score`` refuse test-split
files (a path component whose stem is ``test``), real-set files and records
(``harness.is_real_file``, ``source: real``, via ``harness.load_dataset``) and held-out
families unless ``--allow-heldout`` is passed -- the harness's acknowledgement, after the
freeze.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import sys
from pathlib import Path
from typing import Optional

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import harness as H  # noqa: E402
import metrics as M  # noqa: E402

DEFAULT_RUBRIC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "audit_rubric.md")
TIER2_KINDS = ("tier2", "explain")
NOTE = "note"
BLIND_ID = "blind_id"
ROW_KEY = ("item_id", "model_id", "technique", "seed")
# The answer fields the rater sees; anything else a model put in its answer is dropped.
ANSWER_FIELDS = ("analysis", "suggested_action", "from", "answer", "value", "citations")
TRANSCRIPT_FIELDS = ("tool", "args", "response")
# Fields that must never appear in a blinded record, at any depth.
FORBIDDEN_KEYS = frozenset({"arm", "model_id", "technique", "seed", "run_id", "item_id", "tier1_id",
                            "anchor_id", "candidate_id", "scenario", "family", "snapshot_id", "gate_passed",
                            "violations", "correct", "grounded_correct", "reward", "outcome", "label",
                            "label_reverse", "explain_truth", "stratum", "h1_stratum"})
_ARM_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")
_CRITERION = re.compile(r"^[a-z][a-z0-9_]*$")


class AuditError(ValueError):
    pass


# --- rubric ----------------------------------------------------------------------

def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_rubric(text: str) -> list[str]:
    """The criterion ids: the lines of the one fenced block whose info string is
    ``audit-criteria`` (a leading ``- `` is allowed). Everything outside it is prose."""
    blocks = re.findall(r"^```[ \t]*audit-criteria[ \t]*\n(.*?)^```[ \t]*$", text, re.M | re.S)
    if len(blocks) != 1:
        raise AuditError(f"rubric: want exactly one ```audit-criteria block, found {len(blocks)}")
    ids = []
    for line in blocks[0].splitlines():
        s = line.strip()
        if not s:
            continue
        s = s[2:].strip() if s.startswith("- ") else s
        if not _CRITERION.match(s):
            raise AuditError(f"rubric: criterion id {s!r} is not lower_snake_case")
        if s in (NOTE, BLIND_ID):
            raise AuditError(f"rubric: {s!r} is reserved")
        if s in ids:
            raise AuditError(f"rubric: duplicate criterion {s!r}")
        ids.append(s)
    if not ids:
        raise AuditError("rubric: the audit-criteria block is empty")
    return ids


def load_rubric(path: str) -> tuple[list[str], str]:
    with open(path, encoding="utf-8") as f:
        return parse_rubric(f.read()), sha256_file(path)


# --- held-out guard ------------------------------------------------------------------

def is_test_file(path: str) -> bool:
    parts = list(Path(path).parts) + list(Path(path).resolve().parts)
    return any(Path(p).stem.lower() == "test" for p in parts)


def guard_paths(paths: list[str], allow_heldout: bool) -> None:
    if allow_heldout:
        return
    for p in paths:
        if H.is_real_file(p):
            raise H.HeldOutError(f"{p} is a real-set file; refused before pre-registration (plan Task 0.11). "
                                 "Pass --allow-heldout only after the freeze.")
        if is_test_file(p):
            raise H.HeldOutError(f"{p} is a test-split file; the audit reads test answers only after the "
                                 "freeze. Pass --allow-heldout then.")


def guard_rows(rows: list[dict], path: str, allow_heldout: bool) -> None:
    if allow_heldout:
        return
    for r in rows:
        if r.get("source") == "real":
            raise H.HeldOutError(f"{path} holds real-set rows (source=real); refused before pre-registration")
        if r.get("family") in H.HELDOUT_FAMILIES:
            raise H.HeldOutError(f"{path} holds held-out family {r.get('family')!r} rows; refused before "
                                 "pre-registration. Pass --allow-heldout only after the freeze.")


# --- inputs -------------------------------------------------------------------------

def parse_arms(specs: list[str], what: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for s in specs:
        name, sep, path = s.partition("=")
        if not sep or not path or not _ARM_NAME.match(name):
            raise AuditError(f"{what}: want NAME=PATH, got {s!r}")
        if name in out:
            raise AuditError(f"{what}: arm {name!r} given twice")
        out[name] = path
    return out


def row_key(r: dict) -> tuple:
    missing = [f for f in ROW_KEY if f not in r]
    if missing:
        raise AuditError(f"row {r.get('item_id')!r} lacks {missing}")
    return tuple(r[f] for f in ROW_KEY)


def _skey(k: tuple) -> tuple:
    return tuple(json.dumps(x, sort_keys=True) for x in k)


def load_arm_rows(arm: str, path: str, allow_heldout: bool) -> dict[tuple, dict]:
    """An arm's harness items-out rows, keyed by row key. Refuses a file holding any
    row that is not tier 2 (tier 1, ladder): the audit is of tier-2 answers only."""
    rows = H.read_jsonl(path)
    guard_rows(rows, path, allow_heldout)
    out: dict[tuple, dict] = {}
    for r in rows:
        if r.get("kind") not in TIER2_KINDS:
            raise AuditError(f"arm {arm}: {path} holds a {r.get('kind')!r} row ({r.get('item_id')!r}); "
                             f"only tier-2 rows ({', '.join(TIER2_KINDS)}) are audited")
        if not isinstance(r.get("grounded_correct"), bool):
            raise AuditError(f"arm {arm}: row {r.get('item_id')!r} has no boolean grounded_correct")
        k = row_key(r)
        if k in out:
            raise AuditError(f"arm {arm}: duplicate row {k}")
        out[k] = r
    return out


def _transcript(t) -> list:
    if t is None:
        return []
    if isinstance(t, str):  # a path, as labelgen tools -transcript writes it; the path itself is never shown
        t = H.read_jsonl(t)
    if not isinstance(t, list):
        raise AuditError("transcript is neither a list nor a file path")
    return [{f: c.get(f) for f in TRANSCRIPT_FIELDS} for c in t if isinstance(c, dict)]


def blinded_item(rec: dict, pred: dict) -> dict:
    """What the rater sees of one answer: the question, the requirements the gate set
    from the question, the answer and the episode's tool calls. Nothing about the arm,
    the run, the item's identity, the gate result or correctness."""
    task = rec.get("task", "review")
    if task == "explain":
        q = rec.get("question")
        out = {"task": "explain", "template": rec.get("template"), "question": q}
    else:
        q = rec.get("rendering")
        out = {"task": "review", "question": q,
               "candidate": {"from": rec["from"], "to": rec["to"], "undirected": bool(rec["undirected"])}}
    if not isinstance(q, str) or not q:
        raise AuditError(f"dataset record {rec['id']!r} has no {'question' if task == 'explain' else 'rendering'}: "
                         "the rater cannot judge relevance without it")
    out["gate_require"] = rec.get("gate_require") or []
    ans = H.parse_answer(pred.get("answer"))
    if ans is None:
        out["answer"] = {"raw": pred.get("answer") if isinstance(pred.get("answer"), str) else None}
    else:
        out["answer"] = {f: ans[f] for f in ANSWER_FIELDS if f in ans}
    out["transcript"] = _transcript(pred.get("transcript"))
    return out


def _strings_and_keys(x, keys: set, strs: list):
    if isinstance(x, dict):
        for k, v in x.items():
            keys.add(k)
            _strings_and_keys(v, keys, strs)
    elif isinstance(x, list):
        for v in x:
            _strings_and_keys(v, keys, strs)
    elif isinstance(x, str):
        strs.append(x)


def check_blind(item: dict, exact: set, substrings: set) -> None:
    """Refuses a blinded record that carries a forbidden key, a string equal to an arm,
    model, technique or run name, or any item id inside any string."""
    keys: set = set()
    strs: list = []
    _strings_and_keys({k: v for k, v in item.items() if k != BLIND_ID}, keys, strs)
    bad = keys & FORBIDDEN_KEYS
    if bad:
        raise AuditError(f"blinded record would carry {sorted(bad)}")
    for s in strs:
        if s in exact:
            raise AuditError(f"blinded record would carry the identifying string {s!r}")
        for sub in substrings:
            if sub in s:
                raise AuditError(f"blinded record would carry item id {sub!r}")


# --- sample -------------------------------------------------------------------------

def sample(arms: dict[str, str], predictions: dict[str, str], datasets: list[str], n: int, seed: int,
           out_dir: str, rubric: str = DEFAULT_RUBRIC, allow_heldout: bool = False) -> dict:
    if set(arms) != set(predictions):
        raise AuditError(f"--arms {sorted(arms)} and --predictions {sorted(predictions)} name different arms")
    if not arms:
        raise AuditError("no arms")
    if isinstance(n, bool) or not isinstance(n, int) or n < 1:
        raise AuditError(f"--n must be a positive integer, got {n!r}")
    guard_paths(list(arms.values()) + list(predictions.values()) + list(datasets), allow_heldout)
    criteria, rubric_sha = load_rubric(rubric)
    ds = H.load_dataset(datasets, allow_heldout)  # the harness's real-set guard, unchanged
    guard_rows(list(ds.values()), "dataset", allow_heldout)

    rng = random.Random(seed)
    drawn: list[tuple[str, dict]] = []
    arm_meta = {}
    for arm in sorted(arms):
        rows = load_arm_rows(arm, arms[arm], allow_heldout)
        if len(rows) < n:
            raise AuditError(f"arm {arm}: {len(rows)} tier-2 rows, fewer than n={n}")
        ordered = [rows[k] for k in sorted(rows, key=_skey)]  # independent of file order
        drawn += [(arm, r) for r in rng.sample(ordered, n)]
        arm_meta[arm] = {"items": arms[arm], "items_sha256": sha256_file(arms[arm]),
                         "predictions": predictions[arm], "predictions_sha256": sha256_file(predictions[arm]),
                         "n_tier2_rows": len(rows), "n": n}
    rng.shuffle(drawn)

    preds_by_arm: dict[str, dict] = {}
    for arm in sorted(arms):
        ps = H.read_jsonl(predictions[arm])
        guard_rows(ps, predictions[arm], allow_heldout)
        idx = {}
        for p in ps:
            k = (p.get("item_id"), p.get("model_id"), p.get("technique"), p.get("seed"))
            if k in idx:
                raise AuditError(f"arm {arm}: duplicate prediction {k}")
            idx[k] = p
        preds_by_arm[arm] = idx

    exact = set(arms)
    substrings = set()
    for arm, r in drawn:
        exact.update(str(x) for x in (r.get("model_id"), r.get("technique")) if x not in (None, ""))
        exact.update(str(r[f]) for f in ("run_id",) if r.get(f))
        substrings.add(str(r["item_id"]))

    blind_ids: set = set()
    blinded, key_items = [], {}
    for arm, r in drawn:
        k = row_key(r)
        rec = ds.get(str(r["item_id"]))
        if rec is None:
            raise AuditError(f"arm {arm}: item {r['item_id']!r} is in no --dataset file")
        if (rec.get("task", "review") == "explain") != (r["kind"] == "explain"):
            raise AuditError(f"arm {arm}: row {r['item_id']!r} is kind {r['kind']!r}, the dataset says task "
                             f"{rec.get('task', 'review')!r}")
        pred = preds_by_arm[arm].get(k)
        if pred is None:
            raise AuditError(f"arm {arm}: no prediction for row {k}")
        bid = f"{rng.getrandbits(48):012x}"
        while bid in blind_ids:
            bid = f"{rng.getrandbits(48):012x}"
        blind_ids.add(bid)
        item = {BLIND_ID: bid, **blinded_item(rec, pred)}
        check_blind(item, exact, substrings)
        blinded.append(item)
        key_items[bid] = {"arm": arm, **dict(zip(ROW_KEY, k))}
    blinded.sort(key=lambda x: x[BLIND_ID])  # file order carries nothing either

    key = {"seed": seed, "n": n, "allow_heldout": allow_heldout,
           "rubric": {"path": rubric, "sha256": rubric_sha, "criteria": criteria},
           "arms": arm_meta,
           "datasets": [{"path": p, "sha256": sha256_file(p)} for p in datasets],
           "items": dict(sorted(key_items.items()))}
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "blinded.jsonl"), "w", encoding="utf-8") as f:
        for item in blinded:
            f.write(json.dumps(item, sort_keys=True) + "\n")
    with open(os.path.join(out_dir, "key.json"), "w", encoding="utf-8") as f:
        json.dump(key, f, indent=2, sort_keys=True)
    with open(os.path.join(out_dir, "flags.template.jsonl"), "w", encoding="utf-8") as f:
        for item in blinded:
            f.write(json.dumps({BLIND_ID: item[BLIND_ID], **{c: None for c in criteria}, NOTE: ""}) + "\n")
    return key


# --- score --------------------------------------------------------------------------

def load_flags(path: str, criteria: list[str], blind_ids: set) -> dict[str, dict]:
    """The rater's flags: exactly one line per blinded id, each with every criterion as
    a boolean and a string ``note``, and nothing else."""
    want = {BLIND_ID, NOTE, *criteria}
    out: dict[str, dict] = {}
    for n, f in enumerate(H.read_jsonl(path), 1):
        if not isinstance(f, dict):
            raise AuditError(f"{path}:{n}: not an object")
        if set(f) != want:
            raise AuditError(f"{path}:{n}: fields {sorted(f)}; want exactly {sorted(want)} "
                             f"(missing {sorted(want - set(f))}, extra {sorted(set(f) - want)})")
        bid = f[BLIND_ID]
        if bid not in blind_ids:
            raise AuditError(f"{path}:{n}: blind id {bid!r} is not in the sample")
        if bid in out:
            raise AuditError(f"{path}:{n}: blind id {bid!r} flagged twice")
        for c in criteria:
            if not isinstance(f[c], bool):
                raise AuditError(f"{path}:{n}: {c} must be true or false, got {f[c]!r}")
        if not isinstance(f[NOTE], str):
            raise AuditError(f"{path}:{n}: note must be a string")
        out[bid] = f
    missing = blind_ids - set(out)
    if missing:
        raise AuditError(f"{path}: {len(missing)} sampled item(s) have no flags (e.g. {sorted(missing)[:3]})")
    return out


def _block(rows: list[tuple[dict, dict]], criteria: list[str]) -> dict:
    n = len(rows)
    per = {c: sum(f[c] for _, f in rows) for c in criteria}
    anyf = [any(f[c] for c in criteria) for _, f in rows]
    gc = [r["grounded_correct"] for r, _ in rows]
    # flagged => grounded-correct false; the gate's own result is untouched
    gc_flag = [M.grounded_correct(r["grounded_correct"], not a) for (r, _), a in zip(rows, anyf)]
    rate, rate_f = sum(gc) / n, sum(gc_flag) / n
    return {"n": n,
            "flagged": {c: {"count": per[c], "share": per[c] / n} for c in criteria},
            "any_flag": {"count": sum(anyf), "share": sum(anyf) / n},
            "grounded_correct_rate": rate,
            "grounded_correct_rate_flagged_as_fail": rate_f,
            "difference": rate_f - rate,
            "n_grounded_correct_flagged": sum(g and a for g, a in zip(gc, anyf))}


def score(key_path: str, flags_path: str, rubric: Optional[str] = None, arms: Optional[dict[str, str]] = None,
          allow_heldout: bool = False) -> dict:
    with open(key_path, encoding="utf-8") as f:
        key = json.load(f)
    if key.get("allow_heldout") and not allow_heldout:
        raise H.HeldOutError("the sample was drawn with --allow-heldout; scoring it reads the same held-out "
                             "rows, so pass --allow-heldout again")
    rubric = rubric or key["rubric"]["path"]
    criteria, sha = load_rubric(rubric)
    if sha != key["rubric"]["sha256"]:
        raise AuditError(f"rubric {rubric} changed after sampling (sha256 {sha} != {key['rubric']['sha256']})")
    if criteria != key["rubric"]["criteria"]:
        raise AuditError(f"rubric criteria {criteria} differ from the sample's {key['rubric']['criteria']}")
    paths = {a: m["items"] for a, m in key["arms"].items()}
    if arms:
        if set(arms) != set(paths):
            raise AuditError(f"--arms {sorted(arms)} differ from the sample's arms {sorted(paths)}")
        paths = arms
    guard_paths(list(paths.values()), allow_heldout)
    for a, p in paths.items():
        if sha256_file(p) != key["arms"][a]["items_sha256"]:
            raise AuditError(f"arm {a}: {p} is not the rows file the sample was drawn from (sha256 differs)")
    flags = load_flags(flags_path, criteria, set(key["items"]))
    rows = {a: load_arm_rows(a, p, allow_heldout) for a, p in paths.items()}

    by_arm: dict[str, list] = {a: [] for a in paths}
    for bid, k in key["items"].items():  # the only place flags meet arms
        r = rows[k["arm"]].get(tuple(k[f] for f in ROW_KEY))
        if r is None:
            raise AuditError(f"key item {bid}: row {k} is not in arm {k['arm']}'s file")
        by_arm[k["arm"]].append((r, flags[bid]))
    out = {"seed": key["seed"], "n": key["n"], "criteria": criteria, "rubric_sha256": sha, "arms": {}}
    for a in sorted(by_arm):
        rs = by_arm[a]
        block = _block(rs, criteria)
        block["by_kind"] = {kind: _block([x for x in rs if x[0]["kind"] == kind], criteria)
                            for kind in TIER2_KINDS if any(x[0]["kind"] == kind for x in rs)}
        out["arms"][a] = block
    return out


# --- CLI ----------------------------------------------------------------------------

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("rubric", help="parse the rubric and print its criteria and sha256")
    r.add_argument("--rubric", default=DEFAULT_RUBRIC)
    s = sub.add_parser("sample", help="draw and blind n tier-2 answers per arm")
    s.add_argument("--arms", nargs="+", required=True, metavar="NAME=ITEMS", help="harness --items-out rows per arm")
    s.add_argument("--predictions", nargs="+", required=True, metavar="NAME=PREDS", help="predictions per arm")
    s.add_argument("--dataset", action="append", required=True, help="tier-2 dataset JSONL (repeatable)")
    s.add_argument("--n", type=int, default=100)
    s.add_argument("--seed", type=int, required=True)
    s.add_argument("--rubric", default=DEFAULT_RUBRIC)
    s.add_argument("--out-dir", required=True)
    s.add_argument("--allow-heldout", action="store_true",
                   help="permit test-split, real-set and held-out-family files (only after pre-registration)")
    c = sub.add_parser("score", help="join flags back through the key and recompute grounded-correct")
    c.add_argument("--key", required=True)
    c.add_argument("--flags", required=True)
    c.add_argument("--rubric", help="default: the path recorded in the key")
    c.add_argument("--arms", nargs="+", metavar="NAME=ITEMS", help="default: the paths recorded in the key")
    c.add_argument("--out", required=True)
    c.add_argument("--allow-heldout", action="store_true")
    a = ap.parse_args(argv)
    try:
        if a.cmd == "rubric":
            crit, sha = load_rubric(a.rubric)
            print(json.dumps({"rubric": a.rubric, "sha256": sha, "criteria": crit}, indent=2))
        elif a.cmd == "sample":
            key = sample(parse_arms(a.arms, "--arms"), parse_arms(a.predictions, "--predictions"), a.dataset,
                         a.n, a.seed, a.out_dir, a.rubric, a.allow_heldout)
            print(f"audit: {len(key['items'])} blinded items from {len(key['arms'])} arm(s) in {a.out_dir}")
        else:
            res = score(a.key, a.flags, a.rubric, parse_arms(a.arms, "--arms") if a.arms else None,
                        a.allow_heldout)
            Path(a.out).parent.mkdir(parents=True, exist_ok=True)
            with open(a.out, "w", encoding="utf-8") as f:
                json.dump(res, f, indent=2, sort_keys=True)
    except (H.HeldOutError, H.DataError, AuditError, OSError) as e:
        print(f"audit: {e}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
