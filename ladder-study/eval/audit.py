"""Gate-gaming audit kit (pre-registered secondary analysis; plan §secondary analyses, prereg D15).

"100 random test answers per tier-2 arm (RL and distillation), blinded to arm, scored
against a written rubric for irrelevant or padded citations; grounded-correct recomputed
with flagged items as fails, reported next to H2." The gate and the reward are unchanged:
this kit only reads the harness's scored rows, re-scores the drawn predictions with the
harness's own ``score_item``, and reads a rater's flags.

    python ladder-study/eval/audit.py rubric [--rubric eval/audit_rubric.md]
    python ladder-study/eval/audit.py sample --arms rl=rl.items.jsonl distill=d.items.jsonl \\
        --predictions rl=rl.preds.jsonl distill=d.preds.jsonl --dataset data/tier2/test.jsonl \\
        --seeds 0 1 2 --seed 7 [--n 100] [--rubric eval/audit_rubric.md] \\
        --out-dir audit/rater/ --key-out audit/key.json [--gate-bin labelgen [--snapshots dir]] \\
        [--allow-heldout [--real-candidates data/real/candidates.jsonl]]
    python ladder-study/eval/audit.py score --key audit/key.json --blinded audit/rater/blinded.jsonl \\
        --flags audit/rater/flags.jsonl --out audit/result.json [--rubric ...] [--arms rl=... ] [--allow-heldout]

Inputs per arm (the caller names the arms; the kit does not decide which is RL or
distillation): the harness's ``--items-out`` rows of one ``(model_id, technique)``, that
run's predictions file (the answer and its ``transcript``), and the tier-2 dataset files
(the question the rater judges relevance against). The population is every tier-2 row
(``kind`` ``tier2`` or ``explain``) of the model seeds named by ``--seeds``: the draw is
uniform over (item, model seed) rows. An arm file holding any other row is refused.

Outputs of ``sample``: in ``--out-dir`` (what the rater gets) ``blinded.jsonl`` (no arm,
model, run, item id, gate result, correctness or reward) and ``flags.template.jsonl``;
at ``--key-out`` (outside the rater's directory) ``key.json`` (blind id -> arm and row
key, seed, n, sha256 of every input, of the rubric and of blinded.jsonl). ``--seed``
drives only the per-arm draw, so the draw is reproducible; the presentation order and
the blind ids come from ``secrets``, so the seed does not reveal which arm an id is.
``score`` joins the filled flags back through the key and recomputes grounded-correct
with flagged items as fails; it refuses when any input recorded in the key (arm rows,
predictions, datasets, real candidates) no longer has the recorded sha256.

Held-out rule: the audit reads test answers. Without ``--allow-heldout`` (the harness's
acknowledgement, after the freeze) ``sample`` and ``score`` refuse real-set files and
records (``harness.is_real_file``, the harness's real-record rule, ``harness.load_dataset``),
rows of a held-out family (the families only the test split holds), and -- as an extra,
path-based check -- an input file whose name has a ``test`` token or whose parent directory
is ``test``. With ``--allow-heldout`` ``sample`` refuses a rubric with "draft" in its first
lines and requires ``--gate-bin``. Real data goes through the harness's own guards, as in
``harness.py``: the dataset through ``load_dataset`` and every predictions file through
``guard_real_predictions``, both against the frozen ``--real-candidates`` (path and sha256
recorded in the key); ``score_item`` refuses a real prediction that skipped the guard.

Binding: every drawn prediction is re-scored with ``harness.score_item``. With
``--gate-bin`` (and the harness settings the rows were scored with: ``--snapshots``,
``--no-require-transcript``, ``--no-redact``) the gate is re-run, so the citations and
transcript the rater sees are bound to the row's gate result. Without it (dev use on
synthetic data) the row's gate result is reused and only the decision fields are bound;
the key says so in ``rescored_with``.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import random
import re
import secrets
import sys
import tempfile
from pathlib import Path
from typing import Callable, Optional

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import harness as H  # noqa: E402
from gate import GateResult, GateUnavailable, LabelgenGate  # noqa: E402

DEFAULT_RUBRIC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "audit_rubric.md")
TIER2_KINDS = ("tier2", "explain")
NOTE = "note"
BLIND_ID = "blind_id"
ROW_KEY = ("item_id", "model_id", "technique", "seed")
REDACTED = "[redacted]"
MIN_NAME_LEN = 4  # model / technique names shorter than this are not redacted from free text
# The fields the rater sees, by level of the kit-built record; anything else is dropped.
ANSWER_FIELDS = ("analysis", "suggested_action", "from", "answer", "value", "citations")
CITATION_FIELDS = ("kind", "id", "from", "to", "value")
TRANSCRIPT_FIELDS = ("tool", "args", "response")
RECORD_FIELDS = frozenset({BLIND_ID, "task", "template", "question", "candidate", "gate_require", "answer",
                           "transcript"})
# Never a field of the kit-built record, at any level the kit builds.
FORBIDDEN_KEYS = frozenset({"arm", "model_id", "technique", "seed", "run_id", "item_id", "tier1_id",
                            "anchor_id", "candidate_id", "scenario", "family", "snapshot_id", "gate_passed",
                            "violations", "correct", "grounded_correct", "reward", "outcome", "label",
                            "label_reverse", "explain_truth", "stratum", "h1_stratum"})
# Row fields re-derived from the prediction by harness.score_item; any difference is refused.
RESCORE_FIELDS = {"tier2": ("kind", "action", "end", "outcome", "correct", "grounded_correct"),
                  "explain": ("kind", "template", "answer_key", "correct", "grounded_correct")}
_ARM_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")
_CRITERION = re.compile(r"^[a-z][a-z0-9_]*$")
DRAFT_HEAD_LINES = 10  # "draft" (any case) in the first lines marks the rubric as a draft


class AuditError(ValueError):
    pass


# --- strict JSON ------------------------------------------------------------------

def _no_dup_keys(pairs):
    out = {}
    for k, v in pairs:
        if k in out:
            raise AuditError(f"duplicate JSON key {k!r}")
        out[k] = v
    return out


def strict_loads(s: str, where: str):
    try:
        return json.loads(s, object_pairs_hook=_no_dup_keys)
    except json.JSONDecodeError as e:
        raise AuditError(f"{where}: not JSON: {e}") from e
    except AuditError as e:
        raise AuditError(f"{where}: {e}") from e


def strict_jsonl(path: str) -> list:
    with open(path, encoding="utf-8") as f:
        return [strict_loads(line, f"{path}:{n}") for n, line in enumerate(f, 1) if line.strip()]


def strict_json(path: str):
    with open(path, encoding="utf-8") as f:
        return strict_loads(f.read(), path)


def canonical(x) -> str:
    return json.dumps(x, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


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


def is_draft(text: str) -> bool:
    """The word "draft", in any case and anywhere, in the rubric's first DRAFT_HEAD_LINES
    lines (a heading, a status line, a comment, a quote)."""
    return "draft" in "\n".join(text.splitlines()[:DRAFT_HEAD_LINES]).lower()


def load_rubric(path: str) -> tuple[list[str], str, bool]:
    """(criteria, sha256, is_draft)."""
    with open(path, encoding="utf-8") as f:
        text = f.read()
    return parse_rubric(text), sha256_file(path), is_draft(text)


# --- held-out guard ------------------------------------------------------------------

def is_test_file(path: str) -> bool:
    """``test`` as a token of the file name (``test.jsonl``, ``tier2-test.jsonl``,
    ``test.items.jsonl``) or an immediate parent directory named exactly ``test``
    (``tier2/test/x.jsonl``), for the path as given and as resolved. Other ancestors are
    not looked at (``unit-test/val.jsonl`` passes). A heuristic on top of the family and
    real-set guards, not the test-split guard itself."""
    for q in (Path(path), Path(path).resolve()):
        if "test" in re.split(r"[._\-\s]+", q.name.lower()) or q.parent.name == "test":
            return True
    return False


def guard_paths(paths: list[str], allow_heldout: bool) -> None:
    if allow_heldout:
        return
    for p in paths:
        if H.is_real_file(p):
            raise H.HeldOutError(f"{p} is a real-set file; refused before pre-registration (plan Task 0.11). "
                                 "Pass --allow-heldout only after the freeze.")
        if is_test_file(p):
            raise H.HeldOutError(f"{p} looks like a test-split file (a 'test' name token); the audit reads test "
                                 "answers only after the freeze. Pass --allow-heldout then.")


def guard_rows(rows: list[dict], path: str, allow_heldout: bool) -> None:
    if allow_heldout:
        return
    for r in rows:
        if H.is_real_record(r):  # the harness's own rule: source/family "real" (any case), a session-style id
            raise H.HeldOutError(f"{path} holds real-set rows ({r.get('item_id', r.get('id'))!r}); refused before "
                                 "pre-registration")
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


def _is_seed(s) -> bool:
    return isinstance(s, int) and not isinstance(s, bool)


def _seed_in(s, seeds) -> bool:
    """Type-strict membership: an int model seed (not a bool, not a float)."""
    return _is_seed(s) and any(_is_seed(x) and x == s for x in seeds)


def load_arm_rows(arm: str, path: str, allow_heldout: bool, seeds: Optional[list] = None) -> dict[tuple, dict]:
    """An arm's harness items-out rows, keyed by row key. Refuses a file holding any row
    that is not tier 2 (tier 1, ladder), rows of more than one (model_id, technique), and
    -- with ``seeds`` -- rows of another model seed or a named seed with no rows."""
    rows = H.read_jsonl(path)
    guard_rows(rows, path, allow_heldout)
    out: dict[tuple, dict] = {}
    for r in rows:
        if not isinstance(r, dict):
            raise AuditError(f"arm {arm}: {path} holds a line that is not an object")
        if r.get("kind") not in TIER2_KINDS:
            raise AuditError(f"arm {arm}: {path} holds a {r.get('kind')!r} row ({r.get('item_id')!r}); "
                             f"only tier-2 rows ({', '.join(TIER2_KINDS)}) are audited")
        if not isinstance(r.get("grounded_correct"), bool):
            raise AuditError(f"arm {arm}: row {r.get('item_id')!r} has no boolean grounded_correct")
        if seeds is not None and not _seed_in(r.get("seed"), seeds):
            raise AuditError(f"arm {arm}: row {r.get('item_id')!r} has model seed {r.get('seed')!r}, not one of "
                             f"--seeds {seeds}")
        k = row_key(r)
        if k in out:
            raise AuditError(f"arm {arm}: duplicate row {k}")
        out[k] = r
    if not out:
        raise AuditError(f"arm {arm}: {path} holds no rows")
    systems = {(r["model_id"], r["technique"]) for r in out.values()}
    if len(systems) != 1:
        raise AuditError(f"arm {arm}: {path} holds rows of {len(systems)} (model_id, technique) pairs "
                         f"{sorted(map(str, systems))}; an arm is one system")
    if seeds is not None:
        absent = [s for s in seeds if not any(_seed_in(r["seed"], [s]) for r in out.values())]
        if absent:
            raise AuditError(f"arm {arm}: no rows of model seed(s) {absent} named by --seeds")
    return out


def _transcript(t, where: str, allow_heldout: bool, stats: dict) -> list:
    if t is None:
        return []
    if isinstance(t, str):  # a path, as labelgen tools -transcript writes it; the path itself is never shown
        guard_paths([t], allow_heldout)
        t = strict_jsonl(t)
    if not isinstance(t, list):
        raise AuditError(f"{where}: transcript is neither a list nor a file path")
    out = []
    for i, c in enumerate(t):
        if not isinstance(c, dict) or "tool" not in c or "response" not in c:
            raise AuditError(f"{where}: transcript entry {i} is not a tool-call object with tool and response")
        out.append({f: _canonical_text(c.get(f), stats) if f != "tool" else c.get(f) for f in TRANSCRIPT_FIELDS})
    return out


def _canonical_text(x, stats: dict):
    """Tool-call arguments and responses, re-serialised so an arm's serialiser leaves no
    trace: JSON text or objects become canonical JSON text; other text is kept as is.
    JSON text with a repeated key is shown as the raw text (re-serialising would keep one
    value and hide the other) and counted in ``stats``."""
    if isinstance(x, str):
        try:
            return canonical(json.loads(x, object_pairs_hook=_no_dup_keys))
        except json.JSONDecodeError:
            return x
        except AuditError:
            stats["n_duplicate_key_text"] = stats.get("n_duplicate_key_text", 0) + 1
            return x
    return None if x is None else canonical(x)


def _citations(cs) -> list:
    if not isinstance(cs, list):
        return cs
    return [{f: c[f] for f in CITATION_FIELDS if f in c} if isinstance(c, dict) else c for c in cs]


def blinded_item(rec: dict, pred: dict, allow_heldout: bool, stats: Optional[dict] = None) -> dict:
    """What the rater sees of one answer: the question, the requirements the gate set
    from the question, the answer and the episode's tool calls. Nothing about the arm,
    the run, the item's identity, the gate result or correctness."""
    stats = {} if stats is None else stats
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
        if "citations" in out["answer"]:
            out["answer"]["citations"] = _citations(out["answer"]["citations"])
    out["transcript"] = _transcript(pred.get("transcript"), f"item {rec['id']!r}", allow_heldout, stats)
    return out


def check_structure(item: dict) -> None:
    """The kit-built levels of a blinded record carry only whitelisted, non-identifying
    field names (model content below them is whitelisted and redacted, not checked)."""
    levels = [set(item)]
    if isinstance(item.get("candidate"), dict):
        levels.append(set(item["candidate"]))
    if isinstance(item.get("answer"), dict):
        levels.append(set(item["answer"]))
        for c in item["answer"].get("citations") or []:
            if isinstance(c, dict):
                levels.append(set(c))
    for c in item.get("transcript") or []:
        levels.append(set(c))
    for keys in levels:
        bad = keys & FORBIDDEN_KEYS
        if bad:
            raise AuditError(f"blinded record would carry {sorted(bad)}")
    if not set(item) <= RECORD_FIELDS:
        raise AuditError(f"blinded record has unexpected fields {sorted(set(item) - RECORD_FIELDS)}")


# A redacted match is a whole token: not preceded or followed by a word character.
_TOKEN_L, _TOKEN_R = r"(?<![A-Za-z0-9_])", r"(?![A-Za-z0-9_])"


class Redactor:
    """Replaces identifying whole tokens in a text: item ids (exact case) and model /
    technique names of at least MIN_NAME_LEN characters (any case). A token is a match
    not preceded or followed by [A-Za-z0-9_], so ``c1`` leaves ``c12`` and ``abc1x`` alone
    and ``node`` leaves ``nodes``."""

    def __init__(self, item_ids, names):
        pats = sorted({str(i) for i in item_ids if i}, key=len, reverse=True)
        nms = sorted({str(n) for n in names if n and len(str(n)) >= MIN_NAME_LEN}, key=len, reverse=True)
        alts = [re.escape(p) for p in pats] + [f"(?i:{re.escape(n)})" for n in nms]
        self.rx = re.compile(_TOKEN_L + "(?:" + "|".join(alts) + ")" + _TOKEN_R) if alts else None

    def __call__(self, text: str) -> tuple[str, int]:
        """(redacted text, count)."""
        if self.rx is None or not isinstance(text, str):
            return text, 0
        return self.rx.subn(REDACTED, text)


# Every rater-visible free-text field, and only those: never citation ids or values, the
# question, or tool responses (replayed from the snapshot).
FREE_TEXT_ANSWER_FIELDS = ("analysis", "answer", "raw")


def redact_free_text(item: dict, redact: Redactor) -> dict:
    """Redacts the model's free text in place -- the answer's analysis, answer text or
    raw text, and every tool call's arguments -- and returns the count per field."""
    counts: dict = {}
    ans = item.get("answer") or {}
    for f in FREE_TEXT_ANSWER_FIELDS:
        if isinstance(ans.get(f), str):
            ans[f], c = redact(ans[f])
            if c:
                counts[f] = counts.get(f, 0) + c
    for t in item.get("transcript") or []:
        if isinstance(t.get("args"), str):
            t["args"], c = redact(t["args"])
            if c:
                counts["args"] = counts.get("args", 0) + c
    return counts


def _row_gate(row: dict) -> Callable:
    """Echoes the row's recorded gate result, so score_item re-derives the decision fields
    from the prediction without calling the gate (dev use only: see RESCORED_DECISION_ONLY)."""
    if not isinstance(row.get("gate_passed"), bool):
        raise AuditError(f"row {row.get('item_id')!r} has no boolean gate_passed")
    return lambda *_a, **_k: GateResult(row["gate_passed"], [])


RESCORED_WITH_GATE = "gate (gate_passed and the decision fields reproduced)"
RESCORED_DECISION_ONLY = "decision fields only (gate result not re-checked; citations not bound)"


def rescore_check(arm: str, row: dict, pred: dict, rec: dict, gate: Optional[Callable],
                  snapshots: Optional[str], require_transcript: bool = True, redact: bool = True) -> None:
    """Binds the answer the rater sees to the row whose grounded-correct is recomputed:
    the prediction re-scored by harness.score_item must reproduce the row. With a gate,
    the gate result is re-derived too, so the citations and transcript are bound; without
    one only the decision fields are."""
    g = gate if gate is not None else _row_gate(row)
    try:
        got = H.score_item(pred, rec, g, snapshots, "full", require_transcript=require_transcript, redact=redact)
    except H.DataError as e:
        raise AuditError(f"arm {arm}: row {row.get('item_id')!r}: the prediction does not re-score: {e}") from e
    fields = RESCORE_FIELDS.get(row["kind"], ()) + (("gate_passed",) if gate is not None else ())
    diff = [f for f in fields if got.get(f) != row.get(f)]
    if diff:
        why = "the predictions file is not the one these rows were scored from"
        if gate is not None:
            why += (f", or the rows were scored with other harness settings (here: snapshots={snapshots!r}, "
                    f"require_transcript={require_transcript}, redact={redact}; see --snapshots, "
                    "--no-require-transcript, --no-redact)")
        raise AuditError(f"arm {arm}: row {row.get('item_id')!r}: the prediction re-scores differently from the "
                         f"scored row in {diff}; {why}")


# --- sample -------------------------------------------------------------------------

def _inside(path: str, directory: str) -> bool:
    p, d = Path(path).resolve(), Path(directory).resolve()
    return p == d or d in p.parents


def sample(arms: dict[str, str], predictions: dict[str, str], datasets: list[str], n: int, seed: int,
           out_dir: str, key_out: str, seeds: list, rubric: str = DEFAULT_RUBRIC, allow_heldout: bool = False,
           gate: Optional[Callable] = None, snapshots: Optional[str] = None, require_transcript: bool = True,
           redact: bool = True, real_candidates: Optional[str] = None) -> dict:
    if set(arms) != set(predictions):
        raise AuditError(f"--arms {sorted(arms)} and --predictions {sorted(predictions)} name different arms")
    if not arms:
        raise AuditError("no arms")
    if isinstance(n, bool) or not isinstance(n, int) or n < 1:
        raise AuditError(f"--n must be a positive integer, got {n!r}")
    if not seeds or not all(_is_seed(s) for s in seeds) or len(set(seeds)) != len(seeds):
        raise AuditError(f"--seeds must name the model seeds of the population, each once; got {seeds!r}")
    if not key_out:
        raise AuditError("--key-out is required")
    if _inside(key_out, out_dir):
        raise AuditError(f"--key-out {key_out} is inside --out-dir {out_dir}: the rater's directory must not hold "
                         "the unblinding key")
    if os.path.exists(key_out):
        raise AuditError(f"--key-out {key_out} exists; refusing to overwrite a key")
    if os.path.isdir(out_dir) and os.listdir(out_dir):
        raise AuditError(f"--out-dir {out_dir} is not empty; refusing to overwrite a sample")
    guard_paths(list(arms.values()) + list(predictions.values()) + list(datasets)
                + ([real_candidates] if real_candidates else []), allow_heldout)
    if real_candidates and not allow_heldout:  # refused before the candidates file is read (or hashed)
        raise AuditError("--real-candidates is only used with --allow-heldout: the frozen real candidates are read "
                         "only after the freeze, to verify real data")
    if allow_heldout and gate is None:
        raise AuditError("--allow-heldout needs --gate-bin: the audit of real answers re-runs the pinned gate on "
                         "every drawn item, which binds the citations and transcript the rater sees to the row")
    criteria, rubric_sha, draft = load_rubric(rubric)
    if draft and allow_heldout:
        raise AuditError(f"rubric {rubric} is marked DRAFT; a held-out sample locks the rubric's sha256, so it "
                         "needs the approved rubric")
    for what, files in (("--arms", arms), ("--predictions", predictions)):
        seen: dict = {}
        for a, p in sorted(files.items()):
            for ident in (str(Path(p).resolve()), sha256_file(p)):
                if ident in seen:
                    raise AuditError(f"{what}: arms {seen[ident]} and {a} are given the same file ({p})")
                seen[ident] = a
    # The bytes of the frozen candidates the key records: read and verified against STUDY.lock by the harness's
    # own read-and-verify path before the harness guards read them, and re-hashed before the key is written.
    cand_sha = None
    if real_candidates:
        cand_bytes = H._read_jsonl_bytes(real_candidates)
        H._verify_frozen_bytes(real_candidates, cand_bytes)
        cand_sha = hashlib.sha256(cand_bytes).hexdigest()
        del cand_bytes
    # The harness's real-set guard: real records are verified against the frozen candidates (--real-candidates).
    ds = H.load_dataset(datasets, allow_heldout, real_candidates)
    guard_rows(list(ds.values()), "dataset", allow_heldout)

    rows_by_arm = {a: load_arm_rows(a, arms[a], allow_heldout, seeds) for a in sorted(arms)}
    systems: dict = {}
    for a, rows in rows_by_arm.items():
        r0 = next(iter(rows.values()))
        sysk = (r0["model_id"], r0["technique"])
        if sysk in systems:
            raise AuditError(f"arms {systems[sysk]} and {a} hold the same system {sysk}")
        systems[sysk] = a

    rng = random.Random(seed)  # the draw only: reproducible from the pre-registered seed
    drawn: list[tuple[str, dict]] = []
    arm_meta = {}
    for arm, rows in rows_by_arm.items():
        if len(rows) < n:
            raise AuditError(f"arm {arm}: {len(rows)} tier-2 rows of seeds {seeds}, fewer than n={n}")
        ordered = [rows[k] for k in sorted(rows, key=_skey)]  # independent of file order
        drawn += [(arm, r) for r in rng.sample(ordered, n)]
        r0 = ordered[0]
        arm_meta[arm] = {"model_id": r0["model_id"], "technique": r0["technique"],
                         "items": arms[arm], "items_sha256": sha256_file(arms[arm]),
                         "predictions": predictions[arm], "predictions_sha256": sha256_file(predictions[arm]),
                         "n_tier2_rows": len(rows), "n": n}
    # Presentation order and blind ids: secret, independent of the seed and the arms.
    secrets.SystemRandom().shuffle(drawn)

    preds_by_arm: dict[str, dict] = {}
    for arm in sorted(arms):
        if H.is_real_file(predictions[arm]):  # as the harness CLI: refused before the file is read
            H.guard_real_predictions(predictions[arm], [], allow_heldout, real_candidates)
        ps = H.read_jsonl(predictions[arm])
        guard_rows(ps, predictions[arm], allow_heldout)
        # The harness's prediction guard: a real prediction must be a frozen candidate's, and is marked verified
        # only here, so score_item (rescore_check) refuses one that skipped it.
        H.guard_real_predictions(predictions[arm], ps, allow_heldout, real_candidates)
        idx = {}
        for p in ps:
            k = (p.get("item_id"), p.get("model_id"), p.get("technique"), p.get("seed"))
            if k in idx:
                raise AuditError(f"arm {arm}: duplicate prediction {k}")
            idx[k] = p
        preds_by_arm[arm] = idx

    ids = {str(k[0]) for rows in rows_by_arm.values() for k in rows}
    for _, r in drawn:
        rec = ds.get(str(r["item_id"]))
        if rec is not None:
            ids.update(str(rec[f]) for f in ("tier1_id", "anchor_id") if rec.get(f))
    redactor = Redactor(ids, [x for s in systems for x in s])

    blind_ids: set = set()
    blinded, key_items = [], {}
    n_redacted, n_dup = 0, 0
    for arm, r in drawn:
        k = row_key(r)
        rec = ds.get(str(r["item_id"]))
        if rec is None:
            raise AuditError(f"arm {arm}: item {r['item_id']!r} is in no --dataset file")
        pred = preds_by_arm[arm].get(k)
        if pred is None:
            raise AuditError(f"arm {arm}: no prediction for row {k}")
        rescore_check(arm, r, pred, rec, gate, snapshots, require_transcript, redact)
        bid = secrets.token_hex(8)
        while bid in blind_ids:
            bid = secrets.token_hex(8)
        blind_ids.add(bid)
        stats: dict = {}
        item = {BLIND_ID: bid, **blinded_item(rec, pred, allow_heldout, stats)}
        counts = redact_free_text(item, redactor)
        check_structure(item)
        blinded.append(item)
        n_redacted += sum(counts.values())
        n_dup += stats.get("n_duplicate_key_text", 0)
        key_items[bid] = {"arm": arm, **dict(zip(ROW_KEY, k)), "redacted": counts,
                          "n_duplicate_key_text": stats.get("n_duplicate_key_text", 0)}
    blinded.sort(key=lambda x: x[BLIND_ID])
    if real_candidates and sha256_file(real_candidates) != cand_sha:
        raise AuditError(f"real candidates: {real_candidates} changed while the sample was drawn (sha256 differs "
                         "from the bytes verified against the frozen hash); no key written")

    blinded_text = "".join(json.dumps(item, sort_keys=True) + "\n" for item in blinded)
    template_text = "".join(json.dumps({BLIND_ID: item[BLIND_ID], **{c: None for c in criteria}, NOTE: ""}) + "\n"
                            for item in blinded)
    key = {"seed": seed, "n": n, "seeds": list(seeds), "allow_heldout": allow_heldout,
           "rubric": {"path": rubric, "sha256": rubric_sha, "criteria": criteria, "draft": draft},
           "arms": arm_meta, "blinded_sha256": hashlib.sha256(blinded_text.encode("utf-8")).hexdigest(),
           "n_redacted": n_redacted, "n_duplicate_key_text": n_dup,
           "rescored_with": RESCORED_WITH_GATE if gate is not None else RESCORED_DECISION_ONLY,
           "rescore_settings": {"gate": gate is not None, "snapshots": snapshots,
                                "require_transcript": require_transcript, "redact": redact},
           "datasets": [{"path": p, "sha256": sha256_file(p)} for p in datasets],
           "real_candidates": {"path": real_candidates, "sha256": cand_sha} if real_candidates else None,
           "items": dict(sorted(key_items.items()))}
    _write_all([(os.path.join(out_dir, "blinded.jsonl"), blinded_text),
                (os.path.join(out_dir, "flags.template.jsonl"), template_text),
                (key_out, json.dumps(key, indent=2, sort_keys=True))], out_dir)
    return key


def _write_all(files: list[tuple[str, str]], out_dir: str) -> None:
    """Writes every file to a temporary file in its directory and renames them into place
    only after all were written; on any failure removes the temporaries (and an out-dir
    this call created), so nothing half-written blocks a rerun."""
    created_out = not os.path.isdir(out_dir)
    temps: list[tuple[str, str]] = []
    try:
        for path, text in files:
            d = os.path.dirname(os.path.abspath(path))
            os.makedirs(d, exist_ok=True)
            fd, tmp = tempfile.mkstemp(prefix=".audit-", suffix=".tmp", dir=d)
            temps.append((tmp, path))
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                f.write(text)
        for tmp, path in temps:
            if os.path.exists(path):
                raise AuditError(f"{path} appeared while the sample was being written")
        for tmp, path in temps:
            os.replace(tmp, path)
    except BaseException:
        for tmp, _ in temps:
            with contextlib.suppress(OSError):
                os.remove(tmp)
        if created_out:
            with contextlib.suppress(OSError):
                os.rmdir(out_dir)
        raise


def _replace_atomic(path: str, text: str) -> None:
    """Writes ``text`` to a temporary file next to ``path`` and renames it over ``path``:
    an interrupted or failed write leaves the previous file (or none) and no temporary,
    never a truncated or partial result. Unlike ``_write_all`` it may replace a file (a
    score result can be recomputed)."""
    d = os.path.dirname(os.path.abspath(path))
    os.makedirs(d, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".audit-", suffix=".tmp", dir=d)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
        os.replace(tmp, path)
    except BaseException:
        with contextlib.suppress(OSError):
            os.remove(tmp)
        raise


# --- score --------------------------------------------------------------------------

def check_key(key) -> None:
    """The key's shape: every item names a known arm and its row key, every arm has
    exactly n items."""
    if not isinstance(key, dict):
        raise AuditError("key: not an object")
    for f in ("seed", "n", "allow_heldout", "rubric", "arms", "items", "blinded_sha256"):
        if f not in key:
            raise AuditError(f"key: no {f!r}")
    n, arms, items = key["n"], key["arms"], key["items"]
    if isinstance(n, bool) or not isinstance(n, int) or n < 1:
        raise AuditError(f"key: n {n!r} is not a positive integer")
    if not isinstance(arms, dict) or not arms or not isinstance(items, dict):
        raise AuditError("key: arms and items must be non-empty objects")
    rub = key["rubric"]
    if not isinstance(rub, dict) or not isinstance(rub.get("sha256"), str) or not isinstance(rub.get("criteria"), list):
        raise AuditError("key: rubric must give sha256 and criteria")
    for a, m in arms.items():
        if not isinstance(m, dict) or not isinstance(m.get("items"), str) or not isinstance(m.get("items_sha256"), str):
            raise AuditError(f"key: arm {a!r} must give items and items_sha256")
    counts = {a: 0 for a in arms}
    for bid, it in items.items():
        if not isinstance(it, dict) or it.get("arm") not in arms or any(f not in it for f in ROW_KEY):
            raise AuditError(f"key: item {bid!r} must name a known arm and {list(ROW_KEY)}")
        counts[it["arm"]] += 1
    bad = {a: c for a, c in counts.items() if c != n}
    if bad:
        raise AuditError(f"key: arms {bad} do not hold exactly n={n} items")


def _same_file(what: str, entry, path_field: str, sha_field: str, allow_heldout: bool) -> None:
    if not isinstance(entry, dict) or not isinstance(entry.get(path_field), str) \
            or not isinstance(entry.get(sha_field), str):
        raise AuditError(f"key: {what} must give {path_field} and {sha_field}")
    p = entry[path_field]
    guard_paths([p], allow_heldout)
    try:
        got = sha256_file(p)
    except OSError as e:
        raise AuditError(f"{what}: {p} cannot be read to check it against the key: {e}") from e
    if got != entry[sha_field]:
        raise AuditError(f"{what}: {p} changed after sampling (sha256 differs from the key's)")


def check_inputs(key: dict, allow_heldout: bool) -> None:
    """The other inputs the sample was drawn from -- each arm's predictions, the datasets and the frozen
    real candidates -- must be unchanged: the flags judge answers re-scored from exactly these files."""
    for a, m in sorted(key["arms"].items()):
        _same_file(f"arm {a} predictions", m, "predictions", "predictions_sha256", allow_heldout)
    datasets = key.get("datasets")
    if not isinstance(datasets, list) or not datasets:
        raise AuditError("key: no 'datasets' list")
    for d in datasets:
        _same_file("dataset", d, "path", "sha256", allow_heldout)
    if "real_candidates" not in key:
        raise AuditError("key: no 'real_candidates' (null when the sample read no real data)")
    if key["real_candidates"] is not None:
        _same_file("real candidates", key["real_candidates"], "path", "sha256", allow_heldout)


def load_flags(path: str, criteria: list[str], blind_ids: set) -> dict[str, dict]:
    """The rater's flags: exactly one line per blinded id, each with every criterion as
    a boolean and a string ``note``, and nothing else (a repeated key is refused)."""
    want = {BLIND_ID, NOTE, *criteria}
    out: dict[str, dict] = {}
    for n, f in enumerate(strict_jsonl(path), 1):
        if not isinstance(f, dict):
            raise AuditError(f"{path}:{n}: not an object")
        if set(f) != want:
            raise AuditError(f"{path}:{n}: fields {sorted(f)}; want exactly {sorted(want)} "
                             f"(missing {sorted(want - set(f))}, extra {sorted(set(f) - want)})")
        bid = f[BLIND_ID]
        if not isinstance(bid, str) or bid not in blind_ids:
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
    # flagged => not grounded-correct; the gate's own result is untouched
    gc_flag = [g and not a for g, a in zip(gc, anyf)]
    rate, rate_f = sum(gc) / n, sum(gc_flag) / n
    return {"n": n,
            "flagged": {c: {"count": per[c], "share": per[c] / n} for c in criteria},
            "any_flag": {"count": sum(anyf), "share": sum(anyf) / n},
            "grounded_correct_rate": rate,
            "grounded_correct_rate_flagged_as_fail": rate_f,
            "difference": rate_f - rate,
            "n_grounded_correct_flagged": sum(g and a for g, a in zip(gc, anyf))}


def score(key_path: str, blinded_path: str, flags_path: str, rubric: Optional[str] = None,
          arms: Optional[dict[str, str]] = None, allow_heldout: bool = False) -> dict:
    key = strict_json(key_path)
    check_key(key)
    if key["allow_heldout"] and not allow_heldout:
        raise H.HeldOutError("the sample was drawn with --allow-heldout; scoring it reads the same held-out "
                             "rows, so pass --allow-heldout again")
    if sha256_file(blinded_path) != key["blinded_sha256"]:
        raise AuditError(f"{blinded_path} is not the blinded file this key was written with (sha256 differs): "
                         "the flags would be joined to answers the rater did not see")
    rubric = rubric or key["rubric"]["path"]
    criteria, sha, _ = load_rubric(rubric)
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
    check_inputs(key, allow_heldout)
    flags = load_flags(flags_path, criteria, set(key["items"]))
    rows = {a: load_arm_rows(a, p, allow_heldout) for a, p in paths.items()}

    by_arm: dict[str, list] = {a: [] for a in paths}
    for bid, k in key["items"].items():  # the only place flags meet arms
        r = rows[k["arm"]].get(tuple(k[f] for f in ROW_KEY))
        if r is None:
            raise AuditError(f"key item {bid}: row {k} is not in arm {k['arm']}'s file")
        by_arm[k["arm"]].append((r, flags[bid]))
    out = {"seed": key["seed"], "n": key["n"], "seeds": key.get("seeds"), "criteria": criteria,
           "rubric_sha256": sha, "blinded_sha256": key["blinded_sha256"], "arms": {}}
    for a in sorted(by_arm):
        rs = by_arm[a]
        block = {"model_id": key["arms"][a].get("model_id"), "technique": key["arms"][a].get("technique"),
                 **_block(rs, criteria)}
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
    s.add_argument("--seeds", nargs="+", required=True, type=int,
                   help="the model seeds whose rows form the population (rows of other seeds are refused)")
    s.add_argument("--n", type=int, default=100)
    s.add_argument("--seed", type=int, required=True, help="the draw's seed (drives the per-arm draw only)")
    s.add_argument("--rubric", default=DEFAULT_RUBRIC)
    s.add_argument("--out-dir", required=True, help="the rater's directory: blinded.jsonl, flags.template.jsonl")
    s.add_argument("--key-out", required=True, help="key.json, outside --out-dir; never given to the rater")
    s.add_argument("--gate-bin", help="re-gate every drawn prediction with this labelgen; required with "
                                      "--allow-heldout (without it the rows' recorded gate result is reused and only "
                                      "the decision fields are bound: dev use)")
    s.add_argument("--snapshots", help="as the harness's --snapshots: snapshot directory for the re-gate "
                                       "(default: <dataset dir>/../snapshots)")
    s.add_argument("--require-transcript", action=argparse.BooleanOptionalAction, default=True,
                   help="as the harness's flag the rows were scored with (default on)")
    s.add_argument("--redact", action=argparse.BooleanOptionalAction, default=True,
                   help="as the harness's flag the rows were scored with (default on)")
    s.add_argument("--allow-heldout", action="store_true",
                   help="permit test-split, real-set and held-out-family files (only after pre-registration)")
    s.add_argument("--real-candidates",
                   help="as the harness's flag: the frozen candidates.jsonl that real dataset records and real "
                        "predictions are verified against (its path and sha256 go in the key)")
    c = sub.add_parser("score", help="join flags back through the key and recompute grounded-correct")
    c.add_argument("--key", required=True)
    c.add_argument("--blinded", required=True, help="the blinded.jsonl the rater rated")
    c.add_argument("--flags", required=True)
    c.add_argument("--rubric", help="default: the path recorded in the key")
    c.add_argument("--arms", nargs="+", metavar="NAME=ITEMS", help="default: the paths recorded in the key")
    c.add_argument("--out", required=True)
    c.add_argument("--allow-heldout", action="store_true")
    a = ap.parse_args(argv)
    try:
        if a.cmd == "rubric":
            crit, sha, draft = load_rubric(a.rubric)
            print(json.dumps({"rubric": a.rubric, "sha256": sha, "criteria": crit, "draft": draft}, indent=2))
        elif a.cmd == "sample":
            key = sample(parse_arms(a.arms, "--arms"), parse_arms(a.predictions, "--predictions"), a.dataset,
                         a.n, a.seed, a.out_dir, a.key_out, a.seeds, a.rubric, a.allow_heldout,
                         LabelgenGate(a.gate_bin) if a.gate_bin else None, a.snapshots,
                         a.require_transcript, a.redact, a.real_candidates)
            print(f"audit: {len(key['items'])} blinded items from {len(key['arms'])} arm(s) in {a.out_dir}; "
                  f"key at {a.key_out}; {key['n_redacted']} redaction(s)")
        else:
            res = score(a.key, a.blinded, a.flags, a.rubric, parse_arms(a.arms, "--arms") if a.arms else None,
                        a.allow_heldout)
            _replace_atomic(a.out, json.dumps(res, indent=2, sort_keys=True))
            for arm, b in res["arms"].items():
                print(f"audit: arm {arm} = ({b['model_id']}, {b['technique']}): n={b['n']} "
                      f"flagged={b['any_flag']['count']} gc {b['grounded_correct_rate']:.3f} -> "
                      f"{b['grounded_correct_rate_flagged_as_fail']:.3f}")
    except (H.HeldOutError, H.DataError, AuditError, GateUnavailable, OSError) as e:
        print(f"audit: {e}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
