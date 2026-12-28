"""Build the tier-2 task set from labelgen output: review tasks and Explain questions.

    python3 ladder-study/gen/tier2_tasks.py --in <labelgen out dir> --out ladder-study/data \
        [--seed 0] [--val-fraction 0.05] [--cap 5000,250,500]
        [--ratio 1:1 | 3:1,1:1,2:1]

writes ``<out>/tier2/{train,val,test}.jsonl`` and ``<out>/tier2/tier2.json`` (the
counts, also printed). The split is ``split.py``'s: the same input, seed and
validation fraction put every scenario in the same set as its tier-1 records, and the
held-out families (``saturation``, ``twin``) in test only.

Two kinds of task, both ``tier: 2``, each answered by a model that calls the
snapshot's tools (``labelgen tools -snapshot <snapshots>/<snapshot_id>.json``):

* **review** (``task: "review"``, ``registry: "review"``) -- one per labelled tier-1
  record: the record itself (its ``rendering`` is the reasoning model's prompt, as in
  ``autonomy.Chat``), with ``id = <tier-1 id>/review`` and ``tier1_id``. The model
  answers confirm / reject / defer, with an orientation for an undirected candidate;
  the harness scores the forced choice against ``label`` / ``label_reverse`` and asks
  the gate whether the answer's citations hold.
* **explain** (``task: "explain"``) -- questions from templates (``TEMPLATES``) whose
  answers are computed here from the snapshot, at most one per template per review
  moment: ``question``, ``registry`` (the tool registry that answers it),
  ``template``, ``answer_type``, ``explain_truth``, ``explain_tolerance``. A question
  names what it asks about and never the answer. Each is anchored to the first
  tier-1 record (by id) reviewed at that moment, whose candidate fields it copies, so
  it carries the scenario, family and stratum keys the harness and the bootstraps
  read; ``id = <snapshot_id>/explain/<template>``, ``anchor_id`` the record's id.

Every task carries ``gate_require``: the elements its answer must cite with a number
for the gate to pass it (``labelgen gate -require`` / ``-require-edge``) -- a review
task both ends of its candidate, an Explain question the element it asks about. It is
bookkeeping for the harness, never a model input.

Answer balance. ``relationship_sign`` is stratified 50/50 by sign and
``property_status`` 50/50 between active and quiet (stale or unobservable)
properties: a moment holding the rare class (a negative relationship, a quiet
property) is asked about it, any other moment about the common one, and ``balance``
then drops common-class items until no class keeps more than half the template's items
on the batch (``BALANCED``). Both are small where the rare class is: the report says
how many. The build then
fails if any template's majority answer exceeds ``MAX_MAJORITY`` of its items on the
batch (``check_balance``); the report carries the table (``answer_balance``).

Task mix. ``--cap TRAIN,VAL,TEST`` (the plan's 5000,250,500) caps each split at that
many tasks, review and Explain in the ``--ratio REVIEW:EXPLAIN`` proportion (default
1:1): reviews in hash order, Explain questions round-robin over (template, answer
class) so the template mix and the balance hold. When one kind runs short the other is
cut to keep the ratio. The report records, per split, what was asked for, what was
available and what was taken (``mix``).

Only ``rendering`` (review) or ``question`` (explain) and the tools are model inputs;
every other field is bookkeeping or ground truth. Standard library only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sys
from collections import Counter, defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import split as S  # noqa: E402

# The validator's float tolerance (explain.Epsilon): a value the gate accepts as
# cited correctly is the tolerance an Explain answer is held to.
EPSILON = 1e-3

# Fields an Explain question copies from its anchor record: what the harness needs
# to join and score it (REQUIRED_FIELDS), and the bootstrap and stratum keys (both strata).
ANCHOR_FIELDS = ("candidate_id", "source", "scenario", "family", "seed", "review_at_seconds", "cycle",
                 "from", "to", "undirected", "label", "label_reverse", "stratum", "h1_stratum", "tier0", "snapshot_id")


class TaskError(ValueError):
    pass


def pick(items: list, seed: int, *key) -> object:
    """A deterministic choice: the item with the smallest sha256 of (seed, key, item)."""
    def h(x):
        return hashlib.sha256(json.dumps([seed, *key, x], sort_keys=True).encode()).hexdigest()
    return min(items, key=h)


# --- templates -------------------------------------------------------------------------
#
# Each template takes (snapshot, anchor record, seed) and returns None when it does not
# apply at that moment, or a dict with the question, the registry whose tools answer
# it, the answer's type, the truth and the tolerance. A truth is read from the same
# fields the tools print, so a model that reads them can answer exactly.

def _properties(snap: dict, statuses=("active",)) -> list:
    return [p for p in snap["state"]["properties"] if p["status"] in statuses]


def _live_relationships(snap: dict) -> list:
    """Live relationships, any label: an edge citation names its relationship by label
    and ends, so a label several relationships share (every discovered one is labelled
    "discovered", every association "association") is citable checkably."""
    return [r for r in snap["relationships"] if r.get("label") and r["status"] != "retired"]


def _rel_words(r: dict, snap: dict) -> str:
    """How a question names a relationship. When it is the only live relationship
    between its two ends, by the ends alone, unordered -- so the wording tells neither
    its label nor whether it is an association, and the model learns both from the
    tools (it needs them to cite it). Otherwise by its ends and label."""
    pair = {r["from"], r["to"]}
    if sum({x["from"], x["to"]} == pair for x in _live_relationships(snap)) == 1:
        return f"the relationship between {r['from']} and {r['to']}"
    if r.get("association"):
        return f"the association between {r['from']} and {r['to']} (label {r['label']})"
    return f"the relationship from {r['from']} to {r['to']} carrying {r['label']}"


def _edge_require(r: dict) -> list:
    return [{"kind": "edge", "id": r["label"], "from": r["from"], "to": r["to"]}]


def _prop_require(*ids) -> list:
    return [{"kind": "property", "id": i} for i in ids]


def t_property_value(snap, rec, seed):
    props = _properties(snap)
    if not props:
        return None
    ends = [p for p in props if p["id"] in (rec["from"], rec["to"])]
    p = pick(ends if ends and pick([0, 1], seed, rec["id"], "end") else props, seed, rec["id"], "value")
    return {"registry": "explain", "answer_type": "number", "truth": p["value"], "tolerance": EPSILON,
            "require": _prop_require(p["id"]),
            "question": f"What is the current value of the property {p['id']} in this machine's state model? "
                        "Answer with the number as the map holds it."}


def t_property_status(snap, rec, seed):
    # Quiet (stale or unobservable) properties are rare, so a moment that holds one is
    # asked about one, and any other moment about an active property; balance() then
    # keeps as many "active" items as quiet ones over the batch, so the answer is not
    # "active" by default. Retired properties are left out: the validator refuses a
    # citation of a retired property as current state, so a grounded answer could not
    # pass.
    props = _properties(snap, ("active", "stale", "unobservable"))
    if not props:
        return None
    quiet = [p for p in props if p["status"] != "active"]
    p = pick(quiet or props, seed, rec["id"], "status")
    return {"registry": "explain", "answer_type": "string", "truth": p["status"], "tolerance": 0,
            "require": _prop_require(p["id"]),
            "question": f"What is the lifecycle status of the property {p['id']} (active, stale or "
                        "unobservable)? Answer with the status word."}


def t_relationship_sign(snap, rec, seed):
    # Negative relationships are rare, so a moment that holds one is asked about one,
    # and any other moment about a positive relationship -- an association when the
    # moment has a positive one, so the label does not tell the sign (every negative
    # relationship in these maps is an association). balance() then keeps as many
    # "+" items as "-" ones over the batch.
    rels = _live_relationships(snap)
    if not rels:
        return None
    neg = [r for r in rels if r["sign"] < 0]
    pool = neg or [r for r in rels if r.get("association")] or rels
    r = pick(pool, seed, rec["id"], "sign")
    return {"registry": "explain", "answer_type": "string", "truth": "+" if r["sign"] > 0 else "-", "tolerance": 0,
            "require": _edge_require(r),
            "question": f"Does {_rel_words(r, snap)} run positive or negative? Answer \"+\" or \"-\"."}


def t_relationship_strength(snap, rec, seed):
    rels = [r for r in _live_relationships(snap) if r.get("effective") is not None]
    if not rels:
        return None
    r = pick(rels, seed, rec["id"], "strength")
    return {"registry": "explain", "answer_type": "number", "truth": r["effective"], "tolerance": EPSILON,
            "require": _edge_require(r),
            "question": f"What is the effective strength of {_rel_words(r, snap)}, the strength the agent reasons "
                        "with? Answer with the number."}


def t_subject_count(snap, rec, seed):
    # No element to require: the count is of the whole map. The gate's grounded rule
    # and, in the harness, the transcript rule still apply.
    return {"registry": "explain", "answer_type": "integer", "truth": int(snap["state"]["counts"]["subjects"]),
            "tolerance": 0, "require": [],
            "question": "How many distinct subjects (workloads or devices narrower than the node) does the map "
                        "currently model, counting every subject with at least one property that is not retired? "
                        "Answer with the count."}


def t_neighbour_max_r(snap, rec, seed):
    cid, ends = rec["candidate_id"], (rec["from"], rec["to"])
    rows = [c for c in snap["candidates"] if c["CandidateID"] != cid and (c["FromID"] in ends or c["ToID"] in ends)]
    if len(rows) < 2:
        return None
    rows.sort(key=lambda c: -c["MIScore"])
    if rows[0]["MIScore"] - rows[1]["MIScore"] <= 1e-9:
        return None  # no single answer
    return {"registry": "review", "answer_type": "string", "truth": rows[0]["CandidateID"], "tolerance": 0,
            "require": _prop_require(rec["from"], rec["to"]),
            "question": f"Of the candidates listed for either end of the candidate {cid} (any status), not "
                        "counting that candidate itself, which has the highest |r|? Answer with its candidate id."}


TEMPLATES = {
    "property_value": t_property_value,
    "property_status": t_property_status,
    "relationship_sign": t_relationship_sign,
    "relationship_strength": t_relationship_strength,
    "subject_count": t_subject_count,
    "neighbour_max_r": t_neighbour_max_r,
}


# Templates whose question lists the possible answers; listing them gives none away.
MULTIPLE_CHOICE = ("property_status", "relationship_sign")


def _answer_in_question(q: dict) -> bool:
    """True if the question text gives its own answer away."""
    t, text = q["truth"], q["question"]
    if q["answer_type"] == "number":
        candidates = {repr(t)}
        candidates.update(f"{t:.{d}f}" for d in range(2, 7))
        for candidate in candidates:
            pattern = (r"(?<![\w])(?<!\d\.)" + re.escape(candidate) +
                       r"(?![\w])(?!\.\d)")
            if re.search(pattern, text):
                return True
        return False
    if q["answer_type"] == "integer" or q["template"] in MULTIPLE_CHOICE:
        return False  # a count is never written into a question; the options are listed by design
    return str(t) in text


# --- balance and mix ---------------------------------------------------------------------

# Templates whose answer classes are evened out over the batch: no class keeps more
# than half the template's items. property_status counts stale and unobservable as one
# class, "quiet", against "active".
BALANCED = {"relationship_sign": lambda t: t["explain_truth"],
            "property_status": lambda t: "active" if t["explain_truth"] == "active" else "quiet"}

# What else about an item could stand in for its answer class. When balance() drops
# common-class items it keeps first those whose cue the rare class has too: every
# negative relationship in these maps is an association, so the positive items kept
# are associations where there are any, and the label tells the sign less.
CUES = {"relationship_sign": lambda t: (t.get("gate_require") or [{}])[0].get("id")}

# The build fails when a template's most common answer is more than this share of its
# items on the batch: a constant answer would then score that much.
MAX_MAJORITY = 0.6
# Below this many items a template's majority share says little; it is reported, not
# checked.
MIN_ITEMS_CHECKED = 10


def _hkey(seed: int, *key) -> str:
    return hashlib.sha256(json.dumps([seed, *key], sort_keys=True).encode()).hexdigest()


def answer_key(t: dict):
    """An Explain answer as compared for the balance table: numbers to the tolerance's
    precision, anything else as is."""
    v = t["explain_truth"]
    if isinstance(v, float):
        return round(v, 3)
    return v


def balance(tasks: list, seed: int) -> tuple[list, dict]:
    """Drops items of the BALANCED templates until no answer class holds more than half
    of a template's items: of a class larger than all the others together, items go
    whose cue (CUES) no other class has, then the rest, largest hash first. A template
    with a single class is dropped whole. Returns (kept tasks, {template: {class:
    dropped}})."""
    dropped: dict = {}
    drop_ids = set()
    for tpl, cls in BALANCED.items():
        items = [t for t in tasks if t["task"] == "explain" and t["template"] == tpl]
        by = defaultdict(list)
        for t in items:
            by[cls(t)].append(t)
        cue = CUES.get(tpl, lambda t: None)
        for c, ts in by.items():
            rest = len(items) - len(ts)
            if len(ts) > rest:
                others = {cue(t) for k, o in by.items() if k != c for t in o}
                ts = sorted(ts, key=lambda t: (cue(t) not in others, _hkey(seed, "balance", t["id"])))
                for t in ts[rest:]:
                    drop_ids.add(t["id"])
                dropped.setdefault(tpl, {})[str(c)] = len(ts) - rest
    return [t for t in tasks if t["id"] not in drop_ids], dropped


def answer_balance(tasks: list) -> dict:
    """Per template: items, distinct answers, entropy (bits) and the majority answer's
    share."""
    out = {}
    by = defaultdict(list)
    for t in tasks:
        if t["task"] == "explain":
            by[t["template"]].append(answer_key(t))
    for tpl in sorted(by):
        c = Counter(by[tpl])
        n = len(by[tpl])
        top, k = c.most_common(1)[0]
        out[tpl] = {"n": n, "distinct": len(c), "entropy_bits": round(-sum(v / n * math.log2(v / n) for v in c.values()), 3),
                    "majority_share": round(k / n, 4), "majority_answer": top}
    return out


def check_balance(table: dict) -> None:
    bad = {tpl: row for tpl, row in table.items()
           if row["n"] >= MIN_ITEMS_CHECKED and row["majority_share"] > MAX_MAJORITY}
    if bad:
        raise TaskError("templates whose majority answer exceeds "
                        f"{MAX_MAJORITY:.0%} of the batch (a constant answer would score that much): "
                        + "; ".join(f"{tpl} {row['majority_answer']!r} {row['majority_share']:.2f} of {row['n']}"
                                    for tpl, row in sorted(bad.items())))


def parse_ratio(text: str) -> tuple[int, int] | dict:
    parts = text.split(",")
    if len(parts) not in (1, len(S.SPLITS)):
        raise TaskError(f"--ratio {text!r}: want REVIEW:EXPLAIN or "
                        f"three comma-separated ratios for TRAIN,VAL,TEST")

    def one(value: str) -> tuple[int, int]:
        try:
            r, e = (int(x) for x in value.split(":"))
        except ValueError as err:
            raise TaskError(f"--ratio {text!r}: want REVIEW:EXPLAIN, two non-negative integers") from err
        if r < 0 or e < 0 or r + e == 0:
            raise TaskError(f"--ratio {text!r}: want two non-negative integers, not both zero")
        return r, e

    if len(parts) == 1:
        return one(parts[0])
    return dict(zip(S.SPLITS, (one(part) for part in parts)))


def parse_cap(text: str) -> dict:
    try:
        vals = [int(x) for x in text.split(",")]
    except ValueError as err:
        raise TaskError(f"--cap {text!r}: want TRAIN,VAL,TEST") from err
    if len(vals) != len(S.SPLITS) or any(v < 0 for v in vals):
        raise TaskError(f"--cap {text!r}: want three non-negative counts TRAIN,VAL,TEST")
    return dict(zip(S.SPLITS, vals))


def _round_robin(items: list, n: int, key, seed: int) -> list:
    """n items taken in turn from each stratum (key), each stratum in hash order."""
    by = defaultdict(list)
    for t in items:
        by[key(t)].append(t)
    queues = [sorted(by[k], key=lambda t: _hkey(seed, "cap", t["id"])) for k in sorted(by, key=str)]
    out = []
    while len(out) < n and any(queues):
        for q in queues:
            if q and len(out) < n:
                out.append(q.pop(0))
    return out


def _explain_stratum(t: dict):
    cls = BALANCED.get(t["template"])
    return (t["template"], cls(t) if cls else "")


def cap_split(tasks: list, cap: int, ratio: tuple[int, int], seed: int) -> tuple[list, dict]:
    """At most cap tasks, review:Explain in ratio. Returns (tasks, mix record)."""
    rv = [t for t in tasks if t["task"] == "review"]
    ex = [t for t in tasks if t["task"] == "explain"]
    r, e = ratio
    want_r = round(cap * r / (r + e))
    want_e = cap - want_r
    n_r, n_e = min(want_r, len(rv)), min(want_e, len(ex))
    # One kind short: cut the other to keep the ratio.
    if r and e:
        n_e = min(n_e, math.floor(n_r * e / r + 1e-9)) if n_r < want_r else n_e
        n_r = min(n_r, math.floor(n_e * r / e + 1e-9)) if n_e < want_e else n_r
    take_r = sorted(rv, key=lambda t: _hkey(seed, "cap", t["id"]))[:n_r]
    take_e = _round_robin(ex, n_e, _explain_stratum, seed)
    mix = {"cap": cap, "ratio": f"{r}:{e}", "wanted": {"review": want_r, "explain": want_e},
           "available": {"review": len(rv), "explain": len(ex)},
           "taken": {"review": len(take_r), "explain": len(take_e)},
           "short": len(take_r) + len(take_e) < cap}
    return take_r + take_e, mix


# --- building --------------------------------------------------------------------------

def load_snapshot(snapshots: str, sid: str) -> dict:
    path = os.path.join(snapshots, sid + ".json")
    if not os.path.isfile(path):
        raise TaskError(f"snapshot {path} does not exist")
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def review_task(rec: dict) -> dict:
    return dict(rec, id=rec["id"] + "/review", tier1_id=rec["id"], tier=2, task="review", registry="review",
                gate_require=_prop_require(rec["from"], rec["to"]))


def explain_tasks(snap: dict, anchor: dict, seed: int, anchor_fields: tuple = ANCHOR_FIELDS) -> list:
    """The Explain questions of one review moment, anchored to ``anchor``, whose
    ``anchor_fields`` (those present) each question copies. ``realset/tier2_real.py``
    passes a longer tuple for a real anchor's cluster keys."""
    out = []
    for name, fn in TEMPLATES.items():
        q = fn(snap, anchor, seed)
        if q is None:
            continue
        q["template"] = name
        if _answer_in_question(q):
            raise TaskError(f"{anchor['snapshot_id']}/{name}: the question gives its answer away: {q['question']}")
        task = {k: anchor[k] for k in anchor_fields if k in anchor}
        task.update(id=f"{anchor['snapshot_id']}/explain/{name}", anchor_id=anchor["id"], tier=2, task="explain",
                    registry=q["registry"], template=name, question=q["question"], answer_type=q["answer_type"],
                    explain_truth=q["truth"], explain_tolerance=q["tolerance"], gate_require=q["require"])
        out.append(task)
    return out


def build(src: str, seed: int = 0, val_fraction: float = 0.05, snapshots: str | None = None,
          cap: dict | None = None,
          ratio: tuple[int, int] | dict = (1, 1)) -> tuple[dict, dict]:
    """Returns ({split: [task, ...]}, report). ``cap`` ({split: n}) and ``ratio``
    (one review/explain tuple or one tuple per split) set the task mix; without
    ``cap`` every task is kept."""
    ratio_by_split = {sp: ratio for sp in S.SPLITS} if isinstance(ratio, tuple) else ratio
    if set(ratio_by_split) != set(S.SPLITS):
        raise TaskError("--ratio mapping must contain train, val, test")
    data = S.read_dir(src)
    snapshots = snapshots or os.path.join(src, "snapshots")
    scen_family: dict = {}
    for tier in S.TIERS:
        for rec, _ in data.get(tier, []):
            s, fam = rec["scenario"], rec["family"]
            if scen_family.setdefault(s, fam) != fam:
                raise TaskError(f"scenario {s!r} appears in families {scen_family[s]!r} and {fam!r}")
    where = S.assign(scen_family, seed, val_fraction)
    records = sorted((rec for rec, _ in data["tier1"] if not S.is_unlabelled(rec)), key=lambda r: r["id"])
    excluded = sum(1 for rec, _ in data["tier1"] if S.is_unlabelled(rec))

    out = {sp: [] for sp in S.SPLITS}
    by_snap = defaultdict(list)
    for rec in records:
        if rec.get("tier0", {}).get("settled"):
            raise TaskError(f"{rec['id']}: a tier-0-settled record in tier1/")
        if not rec.get("snapshot_id"):
            raise TaskError(f"{rec['id']}: no snapshot_id")
        out[where[rec["scenario"]]].append(review_task(rec))
        by_snap[rec["snapshot_id"]].append(rec)
    for sid in sorted(by_snap):
        anchor = by_snap[sid][0]
        out[where[anchor["scenario"]]].extend(explain_tasks(load_snapshot(snapshots, sid), anchor, seed))

    ids = Counter(t["id"] for sp in out.values() for t in sp)
    dup = [k for k, n in ids.items() if n > 1]
    if dup:
        raise TaskError(f"duplicate task ids: {dup[:5]}")
    kept, dropped = balance([t for sp in S.SPLITS for t in out[sp]], seed)
    keep = {t["id"] for t in kept}
    mix = {}
    for sp in S.SPLITS:
        out[sp] = [t for t in out[sp] if t["id"] in keep]
        if cap is not None:
            out[sp], mix[sp] = cap_split(out[sp], cap[sp], ratio_by_split[sp], seed)
        out[sp].sort(key=lambda t: (t["family"], t["scenario"], t["task"], t["id"]))
    table = answer_balance([t for sp in S.SPLITS for t in out[sp]])
    check_balance(table)
    rep = report(out, excluded, len(by_snap), seed, val_fraction)
    ratio_report = None
    if cap is not None:
        ratio_report = (f"{ratio[0]}:{ratio[1]}" if isinstance(ratio, tuple)
                        else {sp: f"{ratio_by_split[sp][0]}:{ratio_by_split[sp][1]}" for sp in S.SPLITS})
    rep.update(answer_balance=table, balance_dropped=dropped, max_majority=MAX_MAJORITY,
               mix=mix if cap is not None else None, ratio=ratio_report)
    return out, rep


def report(out: dict, excluded: int, moments: int, seed: int, val_fraction: float) -> dict:
    rep = {"seed": seed, "val_fraction": val_fraction, "heldout_families": list(S.HELDOUT_FAMILIES),
           "review_moments": moments, "excluded_unlabelled_tier1": excluded, "splits": {}}
    for sp in S.SPLITS:
        ts = out[sp]
        fams = {}
        for fam in sorted({t["family"] for t in ts}):
            ft = [t for t in ts if t["family"] == fam]
            fams[fam] = {"review": sum(t["task"] == "review" for t in ft),
                         "explain": sum(t["task"] == "explain" for t in ft)}
        rep["splits"][sp] = {
            "review": sum(t["task"] == "review" for t in ts),
            "explain": sum(t["task"] == "explain" for t in ts),
            "review_labels": dict(sorted(Counter(S.candidate_label(t) for t in ts if t["task"] == "review").items())),
            "explain_templates": dict(sorted(Counter(t["template"] for t in ts if t["task"] == "explain").items())),
            "families": fams,
        }
    return rep


def write(out: dict, rep: dict, dst: str, src: str) -> None:
    d = os.path.join(dst, "tier2")
    os.makedirs(d, exist_ok=True)
    for sp in S.SPLITS:
        with open(os.path.join(d, f"{sp}.jsonl"), "w", encoding="utf-8") as f:
            for t in out[sp]:
                f.write(json.dumps(t, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n")
    with open(os.path.join(d, "tier2.json"), "w", encoding="utf-8") as f:
        json.dump(dict(rep, source=os.path.abspath(src)), f, indent=2, sort_keys=True)
        f.write("\n")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--in", dest="src", required=True, help="labelgen output directory (tier1/, snapshots/)")
    ap.add_argument("--out", required=True, help="output directory; tasks go to <out>/tier2/")
    ap.add_argument("--snapshots", help="snapshot directory (default <in>/snapshots)")
    ap.add_argument("--seed", type=int, default=0, help="split.py's seed (default 0); also seeds the templates' picks")
    ap.add_argument("--val-fraction", type=float, default=0.05, help="split.py's validation fraction")
    ap.add_argument("--cap", help="TRAIN,VAL,TEST: cap each split at that many tasks (the plan: 5000,250,500)")
    ap.add_argument("--ratio", default="1:1",
                    help="REVIEW:EXPLAIN, or three comma-separated ratios for TRAIN,VAL,TEST (default 1:1)")
    a = ap.parse_args(argv)
    if not 0 <= a.val_fraction < 1:
        print("tier2_tasks: --val-fraction must be in [0, 1)", file=sys.stderr)
        return 2
    try:
        cap = parse_cap(a.cap) if a.cap else None
        out, rep = build(a.src, a.seed, a.val_fraction, a.snapshots, cap, parse_ratio(a.ratio))
    except (TaskError, S.SplitError) as e:
        print(f"tier2_tasks: {e}", file=sys.stderr)
        return 2
    write(out, rep, a.out, a.src)
    print(json.dumps(rep, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
