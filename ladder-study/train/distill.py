"""Task 1.6: distillation from teacher traces on the train split, two variants.

    python ladder-study/train/distill.py --config <config.json> --out <run dir> \
        [--explain-prompt <explain-v2 filled .md>] [--run-id ID]

The config names ``distill_variant`` (``answer`` | ``reasoning``) and ``teacher_traces``.
Pre-registered rejection rule (plan Task 1.6): a trace is kept only when its gate
passed and its decision is correct. Tier 1 has no labelgen gate; decision D-18
(2026-12-28) reads the gate step there as "a parseable decision letter" ("tier 1 uses
the frozen +1/−1/−0.3 reward with the gate step read as 'a parseable decision letter'
(unparseable → −1) [...] Same reading for tier-1 DPO pairs (Task 1.7) and tier-1
distillation rejection (Task 1.6)."), so a tier-1 trace is kept only when its letter is
readable and correct (``readable_letter``: the ``answer`` arm by ``strict_letter``, the
evaluation decider's reading; the ``reasoning`` arm, whose completion is free answer
text, by ``tier1_llm.parse_letter``, the reader its correctness cross-check uses). Unreadable is counted before wrong, as tier 2 counts a gate failure first. Before that, the whole file is refused when any
trace names an item that is not in the config's training files, comes from a teacher
other than STUDY.lock's ``teacher_version_id``, is of another tier than the config, has
an unknown or missing field, or repeats an (item, question, variant).

Teacher-traces JSONL, one trace per line, exactly these keys:

==================== =========================================================================
``item_id``          id of a record in the config's ``train_data`` (tier 1: a tier-1 record id;
                     tier 2: a tier-2 task id, ``…/review`` or ``…/explain/<template>``)
``tier``             1 or 2, the config's tier
``variant``          ``answer`` or ``reasoning``: the arm the trace was generated for; only
                     traces of the config's ``distill_variant`` are used, the rest counted
``question``         tier 1: ``action`` or ``orientation`` (the decider's two questions);
                     tier 2: absent
``completion``       tier 1: the teacher's final answer text (reasoning not included)
``reasoning``        tier 1: the teacher's reasoning text, or null
``messages``         tier 2: the episode after the system and user message -- assistant
                     turns ``{"role": "assistant", "content", "tool_calls"?, "reasoning"?}``
                     and tool results ``{"role": "tool", "content", "tool_call_id"}``, ending
                     in an assistant answer without tool calls
``tools``            tier 2: the tool schemas the episode offered (``labelgen tools -schemas``):
                     their names must be the item's registry's as STUDY.lock pins them, and
                     every trace of one item must offer identical schemas
``gate_passed``      tier 2: the gate's verdict on the answer (bool); tier 1: null -- tier 1
                     has no labelgen gate; its gate step is a readable letter (D-18), read
                     from ``completion``
``decision_correct`` bool, scored by the harness against the record
``teacher_version_id`` the teacher's version id (must equal STUDY.lock's)
==================== =========================================================================

Prompts are rebuilt from the training record by the evaluation's own code, never taken
from the trace: tier 1 as ``sft.decide_messages`` (``pilot/prompts.py``), tier 2 as
``pilot/tier2_llm.task_prompts`` with the ``cite`` variant (review: ``reasonSystem`` +
citation addendum, user = the rendering; Explain: the filled explain-v2 prompt passed
with ``--explain-prompt`` + the value addendum, user = the question). Reasoning lives
only in ``reasoning`` fields; a ``<think>`` tag in any content is refused.

* ``answer``, tier 1: the target is exactly the decision letter as the evaluation
  decider reads it, as closely as a text-only trace allows (``strict_letter``: the
  completion's first word through ``tier1_llm.letter_probs``, none when the completion
  starts with whitespace; the decider reads the first generated token, which a trace
  does not carry); a trace whose letter cannot be read that way fails D-18's
  gate step and is dropped and counted as ``unreadable``, never guessed. Thinking off.
* ``answer``, tier 2: every reasoning field is dropped, thinking off; the assistant
  contents (tool calls and the cited JSON answer the gate checked) stay as the teacher
  wrote them. Free-text reasoning inside the answer's own fields (``analysis``) is part
  of the answer and cannot be stripped mechanically.
* ``reasoning``, tier 1: the target is the reasoning (passed to the chat template as
  ``reasoning_content``) and then exactly the decision letter, as ``parse_letter`` reads
  it from the completion (``"**B**"``, ``"The answer is B"`` train content ``B``), thinking
  on; reasoning is required in the trace. So the student learns "reasoning, then the
  letter", which is what D-19(ii)'s evaluation reads (the letter right after the reasoning
  ends, ``train/score_checkpoint.py``); an unreadable completion is dropped and counted,
  as before (lead decision, P-09 round 3). The data report records the rule as
  ``tier1_reasoning_target: "letter"`` (``TIER1_REASONING_TARGET``); the scorer treats a
  tier-1 reasoning run without it as not confirmatory (a run trained before the rule).
* ``reasoning``, tier 2: the full assistant contents and their reasoning
  (``reasoning_content``), thinking on.

For tier 1 the trace's ``decision_correct`` is cross-checked against the gold letter
(``sft.action_letter`` / ``sft.orientation_letter``): an ``answer`` trace's letter as
``strict_letter`` reads it when it has one, else by ``tier1_llm.parse_letter``; a
``reasoning`` trace's by ``parse_letter`` (the sampled reader). An inconsistent trace
refuses the file.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
for _d in (HERE, STUDY / "pilot"):
    if str(_d) not in sys.path:
        sys.path.insert(0, str(_d))

import prompts as P  # noqa: E402
import sft  # noqa: E402
from config import DISTILL_VARIANTS, ConfigError, TrainConfig, load_config, read_lock  # noqa: E402
from loop import Conversation, hash_key, hash_read  # noqa: E402
from tier1_llm import letter_probs, parse_letter  # noqa: E402
from tier2_llm import task_prompts  # noqa: E402

TRACE_KEYS_1 = {"item_id", "tier", "variant", "question", "completion", "reasoning", "gate_passed",
                "decision_correct", "teacher_version_id"}
TRACE_KEYS_2 = {"item_id", "tier", "variant", "messages", "tools", "gate_passed", "decision_correct",
                "teacher_version_id"}
THINK_TAG = "<think>"
# The tools a tier-2 episode is offered are its record's toolserver registry's, pinned in
# STUDY.lock by name (``pilot/tier2_llm.schemas`` asks ``labelgen tools -schemas`` for them).
REGISTRY_TOOLS = {"review": "tier2_tools", "explain": "explain_served_from_snapshots"}
# The rule that builds the tier-1 reasoning arm's target, recorded in the data report: the
# reasoning, then the letter ``parse_letter`` reads from the completion.
TIER1_REASONING_TARGET = "letter"


class TraceError(ValueError):
    """A teacher-traces file distillation must not train on."""


def registry_tool_names(registry, lock_path=None, err: type = TraceError) -> list[str]:
    """The tool names STUDY.lock pins for a toolserver registry."""
    key = REGISTRY_TOOLS.get(registry)
    if key is None:
        raise err(f"registry {registry!r} has no tools pinned in STUDY.lock ({sorted(REGISTRY_TOOLS)})")
    lock = read_lock(lock_path) if lock_path else read_lock()
    raw = lock.get(key, "")
    if not (raw.startswith("[") and raw.endswith("]")):
        raise err(f"STUDY.lock {key} is not a [name, ...] list: {raw!r}")
    return [n.strip() for n in raw[1:-1].split(",") if n.strip()]


def check_offered_tools(tools, rec: dict, where: str, err: type = TraceError) -> None:
    """A tier-2 episode's offered ``tools``: a non-empty list of schema objects (each with a
    ``function`` object) whose names are exactly the record's registry's (STUDY.lock;
    ``registry`` defaults to ``review`` as ``pilot/tier2_llm.py`` defaults it). A trace
    offering other tools would train the student on a prompt evaluation never shows."""
    if not isinstance(tools, list) or not tools:
        raise err(f"{where}: tools must be the non-empty list of tool schemas offered")
    if not all(isinstance(t, dict) and isinstance(t.get("function"), dict) for t in tools):
        raise err(f"{where}: every offered tool must be a schema object with a 'function' object")
    names = [t["function"].get("name") for t in tools]
    want = registry_tool_names(rec.get("registry") or "review", err=err)
    if sorted(map(str, names)) != sorted(want):
        raise err(f"{where}: offered tools {names}, the record's registry {rec.get('registry')!r} offers "
                  f"{want} (STUDY.lock)")


def tools_key(tools) -> str:
    """The offered tools' identity: every episode of one item shares one prompt."""
    return json.dumps(tools, sort_keys=True)


def _bool(v, name: str, where: str) -> bool:
    if not isinstance(v, bool):
        raise TraceError(f"{where}: {name} must be true or false, got {v!r}")
    return v


def _no_think(text, where: str) -> None:
    if isinstance(text, str) and THINK_TAG in text:
        raise TraceError(f"{where}: {THINK_TAG} in content; reasoning goes in the reasoning field")


def read_traces(path: str, read_hashes: dict | None = None) -> list[dict]:
    """The traces, the file read once; the sha256 of the bytes parsed goes into ``read_hashes``."""
    raw, sha = hash_read(path)
    if read_hashes is not None:
        read_hashes[hash_key(path)] = sha
    out = []
    for n, line in enumerate(raw.decode("utf-8").splitlines(), 1):
        if line.strip():
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError as e:
                raise TraceError(f"{path}:{n}: not JSON: {e}") from e
    return out


def n_options(question: str) -> int:
    return len(P.ACTION_OPTIONS) if question == "action" else 3


def token_letter(token: str, n_opts: int) -> str | None:
    """The decision letter the evaluation decider reads from one generated token's text,
    or None: exactly ``tier1_llm.letter_probs`` on that token (trimmed of " ).:\n\t",
    upper-cased, a single option letter). Where the generated tokens exist (GRPO, the
    preference sampler) this is the reading: the first generated token's decoded text."""
    raw, mass = letter_probs([{"token": token, "logprob": 0.0}], n_opts)
    return P.LETTERS[raw.index(max(raw))] if mass > 0 else None


def strict_letter(completion: str, n_opts: int) -> str | None:
    """The decision letter of a text-only completion (teacher traces), or None: the
    closest reading of the decider's available without the generated tokens. The decider
    reads the first generated token (``token_letter``); here the completion's first
    whitespace-delimited word goes through that same function, and a completion that
    starts with whitespace has no letter (its first token would be the whitespace, which
    ``letter_probs`` trims to nothing). No search further into the text: "the answer is
    A" has no strict letter. It can still differ from the token reading where a word is
    several tokens ("A," is one word, two tokens "A" ","), so token-bearing sources use
    ``token_letter``."""
    if not completion or completion[0].isspace():
        return None
    return token_letter(completion.split()[0], n_opts)


def readable_letter(t: dict) -> str | None:
    """D-18's tier-1 gate step: the trace's decision letter as its arm is read (module
    docstring), or None."""
    n_opts = n_options(t["question"])
    if t["variant"] == "answer":
        return strict_letter(t["completion"], n_opts)
    return parse_letter(t["completion"], n_opts)


def check_trace(t: dict, tier: int, where: str) -> None:
    if not isinstance(t, dict):
        raise TraceError(f"{where}: a trace is a JSON object")
    want = TRACE_KEYS_1 if tier == 1 else TRACE_KEYS_2
    if set(t) != want:
        raise TraceError(f"{where}: keys {sorted(t)}; a tier-{tier} trace has exactly {sorted(want)}")
    if type(t["tier"]) is not int or t["tier"] != tier:
        raise TraceError(f"{where}: tier {t['tier']!r} in a tier-{tier} config")
    if t["variant"] not in DISTILL_VARIANTS:
        raise TraceError(f"{where}: variant must be one of {DISTILL_VARIANTS}")
    if not isinstance(t["item_id"], str) or not t["item_id"]:
        raise TraceError(f"{where}: item_id must be a non-empty string")
    if not isinstance(t["teacher_version_id"], str) or not t["teacher_version_id"]:
        raise TraceError(f"{where}: teacher_version_id must be a non-empty string")
    _bool(t["decision_correct"], "decision_correct", where)
    if tier == 1:
        if t["gate_passed"] is not None:
            raise TraceError(f"{where}: tier 1 has no gate; gate_passed must be null")
        if t["question"] not in ("action", "orientation"):
            raise TraceError(f"{where}: question must be action or orientation")
        if not isinstance(t["completion"], str) or not t["completion"].strip():
            raise TraceError(f"{where}: completion must be non-empty text")
        if t["reasoning"] is not None and not isinstance(t["reasoning"], str):
            raise TraceError(f"{where}: reasoning must be text or null")
        _no_think(t["completion"], where)
        _no_think(t["reasoning"], where)
        return
    _bool(t["gate_passed"], "gate_passed", where)
    if not isinstance(t["tools"], list) or not t["tools"]:
        raise TraceError(f"{where}: tools must be the non-empty list of tool schemas offered")
    msgs = t["messages"]
    if not isinstance(msgs, list) or not msgs:
        raise TraceError(f"{where}: messages must be a non-empty list")
    for i, m in enumerate(msgs):
        w = f"{where}: messages[{i}]"
        if not isinstance(m, dict) or m.get("role") not in ("assistant", "tool"):
            raise TraceError(f"{w}: only assistant and tool turns follow the system and user message")
        if m["role"] == "tool":
            if set(m) != {"role", "content", "tool_call_id"} or not isinstance(m["content"], str):
                raise TraceError(f"{w}: a tool turn is {{role, content, tool_call_id}}")
        else:
            if not set(m) <= {"role", "content", "tool_calls", "reasoning"} or not isinstance(m.get("content", ""), str):
                raise TraceError(f"{w}: an assistant turn is {{role, content, tool_calls?, reasoning?}}")
            if m.get("reasoning") is not None and not isinstance(m["reasoning"], str):
                raise TraceError(f"{w}: reasoning must be text")
            _no_think(m.get("content"), w)
            _no_think(m.get("reasoning"), w)
    last = msgs[-1]
    if last["role"] != "assistant" or last.get("tool_calls") or not (last.get("content") or "").strip():
        raise TraceError(f"{where}: the episode must end in an assistant answer without tool calls")
    check_tool_protocol(msgs, where, TraceError)


def tool_call_ok(tc) -> bool:
    """One call as ``pilot/tier2_llm.run_episode`` records it: {id?, type?: function,
    function: {name, arguments?}} with a non-empty string name and string (JSON) arguments."""
    if not isinstance(tc, dict) or not set(tc) <= {"id", "type", "function"}:
        return False
    if "id" in tc and not isinstance(tc["id"], str):
        return False
    if "type" in tc and tc["type"] != "function":
        return False
    fn = tc.get("function")
    return (isinstance(fn, dict) and set(fn) <= {"name", "arguments"} and isinstance(fn.get("name"), str)
            and bool(fn["name"]) and isinstance(fn.get("arguments", "{}"), str))


def check_tool_protocol(msgs: list, where: str, err: type) -> None:
    """The tool-call protocol of an episode whose turns are already shape-checked: an
    assistant turn that carries ``tool_calls`` has a non-empty list of well-formed calls,
    answered in order by exactly one tool turn each whose ``tool_call_id`` is the call's id
    (the loop's ``tc.get("id", "")``); a tool turn anywhere else is refused. Without this a
    malformed call reaches the chat template after the model is loaded."""
    i = 0
    while i < len(msgs):
        m, w = msgs[i], f"{where}: messages[{i}]"
        if m["role"] == "tool":
            raise err(f"{w}: a tool turn answers a call of the assistant turn before it")
        if "tool_calls" not in m or m["tool_calls"] in (None, []) and i == len(msgs) - 1:
            i += 1
            continue
        tcs = m["tool_calls"]
        if not isinstance(tcs, list) or not tcs or not all(tool_call_ok(tc) for tc in tcs):
            raise err(f"{w}: tool_calls must be a non-empty list of {{id, type: function, function: {{name, "
                      "arguments}}}} calls")
        answers = msgs[i + 1:i + 1 + len(tcs)]
        if len(answers) != len(tcs) or any(a["role"] != "tool" for a in answers):
            raise err(f"{w}: {len(tcs)} tool calls must be answered by the next {len(tcs)} tool turns")
        for k, (tc, a) in enumerate(zip(tcs, answers)):
            if not isinstance(a["tool_call_id"], str) or a["tool_call_id"] != tc.get("id", ""):
                raise err(f"{where}: messages[{i + 1 + k}]: answers call id {a['tool_call_id']!r}, "
                          f"the call is {tc.get('id', '')!r}")
        i += 1 + len(tcs)


def select(traces: list[dict], records: dict[str, dict], cfg: TrainConfig, lock_teacher: str) -> tuple[list, dict]:
    """Validate the whole file (refusing it on any bad trace), then keep the traces of
    the config's variant that pass the rejection rule. Returns (kept, report)."""
    seen = set()
    item_tools: dict[str, str] = {}
    for n, t in enumerate(traces, 1):
        where = f"trace {n}"
        check_trace(t, cfg.tier, where)
        if t["item_id"] not in records:
            raise TraceError(f"{where}: item {t['item_id']!r} is not a trainable item of the config's training files")
        if cfg.tier == 2:
            check_offered_tools(t["tools"], records[t["item_id"]], where)
            if item_tools.setdefault(t["item_id"], tools_key(t["tools"])) != tools_key(t["tools"]):
                raise TraceError(f"{where}: {t['item_id']} offered other tools than its earlier traces; all traces "
                                 "of one item share one prompt")
        if t["teacher_version_id"] != lock_teacher:
            raise TraceError(f"{where}: teacher_version_id {t['teacher_version_id']!r} is not STUDY.lock's "
                             f"{lock_teacher!r}")
        key = (t["item_id"], t.get("question"), t["variant"])
        if key in seen:
            raise TraceError(f"{where}: {key} traced twice")
        seen.add(key)
        if cfg.tier == 1:
            check_tier1_correctness(t, records[t["item_id"]], where)
    rep = {"traces": len(traces), "other_variant": 0, "gate_failed": 0, "wrong": 0, "unreadable": 0, "kept": 0}
    kept = []
    for t in traces:
        if t["variant"] != cfg.distill_variant:
            rep["other_variant"] += 1
        elif cfg.tier == 2 and not t["gate_passed"]:
            rep["gate_failed"] += 1
        elif cfg.tier == 1 and readable_letter(t) is None:
            rep["unreadable"] += 1  # D-18: the tier-1 gate step; the answer target is never guessed from prose
        elif not t["decision_correct"]:
            rep["wrong"] += 1
        else:
            kept.append(t)
    rep["kept"] = len(kept)
    if not kept:
        raise TraceError(f"no trace survives the rejection rule ({rep})")
    return kept, rep


def check_tier1_correctness(t: dict, rec: dict, where: str) -> None:
    if t["question"] == "orientation" and not rec["undirected"]:
        raise TraceError(f"{where}: an orientation trace for a directed candidate")
    gold = sft.action_letter(rec) if t["question"] == "action" else sft.orientation_letter(rec)
    n_opts = n_options(t["question"])
    # the answer arm trains the decider's first-token letter, so it is read that way (else
    # the sampled reader's parse); the reasoning arm's completion is free text, read as a
    # sampled answer is -- a completion opening with the article "a" is not the letter A
    if t["variant"] == "answer":
        got = strict_letter(t["completion"], n_opts) or parse_letter(t["completion"], n_opts)
    else:
        got = parse_letter(t["completion"], n_opts)
    if (got == gold) != t["decision_correct"]:
        raise TraceError(f"{where}: decision_correct={t['decision_correct']} but the answer letter is {got!r} "
                         f"and the gold letter {gold!r}")


def _thinking(variant: str) -> dict:
    return {"enable_thinking": variant == "reasoning"}


def tier1_conversation(t: dict, rec: dict, variant: str) -> Conversation:
    msgs = sft.decide_messages(rec, t["question"])
    if variant == "answer":
        letter = strict_letter(t["completion"], n_options(t["question"]))
        if letter is None:  # select() drops these; a direct call must not train on prose
            raise TraceError(f"{t['item_id']}#{t['question']}: no strict decision letter in the completion")
        turn = {"role": "assistant", "content": letter}
    else:  # reasoning: the letter the arm's reader (parse_letter) takes from the completion, after the reasoning
        letter = parse_letter(t["completion"], n_options(t["question"]))
        if letter is None:  # select() drops these as unreadable
            raise TraceError(f"{t['item_id']}#{t['question']}: no decision letter in the completion")
        turn = {"role": "assistant", "content": letter}
    if variant == "reasoning":
        if not (t["reasoning"] or "").strip():
            raise TraceError(f"{t['item_id']}#{t['question']}: a reasoning-variant trace without reasoning")
        turn["reasoning_content"] = t["reasoning"]
    return Conversation(f"{t['item_id']}#{t['question']}", tuple(msgs + [turn]), template_kwargs=_thinking(variant))


def tier2_conversation(t: dict, rec: dict, variant: str, explain_prompt: str | None) -> Conversation:
    if rec.get("task", "review") == "explain" and not explain_prompt:
        raise TraceError(f"{t['item_id']}: an Explain task needs --explain-prompt (the filled explain-v2 prompt)")
    system, user, _ = task_prompts(rec, "cite", explain_prompt or "")
    turns = []
    any_reasoning = False
    for m in t["messages"]:
        m = dict(m)
        r = m.pop("reasoning", None)
        if m["role"] == "assistant":
            m.setdefault("content", "")
            if variant == "reasoning" and r and r.strip():
                m["reasoning_content"] = r
                any_reasoning = True
        turns.append(m)
    if variant == "reasoning" and not any_reasoning:
        raise TraceError(f"{t['item_id']}: a reasoning-variant trace without reasoning")
    msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}] + turns
    return Conversation(t["item_id"], tuple(msgs), tools=tuple(t["tools"]), template_kwargs=_thinking(variant))


def build(cfg: TrainConfig, explain_prompt: str | None = None, lock_path=None,
          read_hashes: dict | None = None) -> tuple[list, dict, str]:
    """(conversations, data report, teacher version id); raises before any model work.
    ``read_hashes`` receives the sha256 of every file parsed (train data, traces)."""
    if cfg.technique != "distill":
        raise ConfigError(f"distill.py runs distill configs, not {cfg.technique}")
    lock = read_lock(lock_path) if lock_path else read_lock()
    teacher = lock.get("teacher_version_id")
    if not teacher:
        raise ConfigError("STUDY.lock pins no teacher_version_id")
    recs = sft.read_records(cfg, read_hashes)
    if cfg.tier == 1:
        recs = [r for r in recs if sft.check_tier1_record(r)]
    records = {r["id"]: r for r in recs}
    kept, rep = select(read_traces(cfg.teacher_traces, read_hashes), records, cfg, teacher)
    if cfg.tier == 1:
        convs = [tier1_conversation(t, records[t["item_id"]], cfg.distill_variant) for t in kept]
        if cfg.distill_variant == "reasoning":
            rep["tier1_reasoning_target"] = TIER1_REASONING_TARGET
    else:
        convs = [tier2_conversation(t, records[t["item_id"]], cfg.distill_variant, explain_prompt) for t in kept]
    return convs, rep, teacher


def prompt_text(cfg: TrainConfig, explain_prompt: str | None) -> str:
    if cfg.tier == 1:
        return sft.prompt_text()
    parts = [P.REASON_PROMPT + "/text-v2", P.REASON_SYSTEM + P.REVIEW_CITE_ADDENDUM]
    if explain_prompt:
        parts.append(explain_prompt + P.EXPLAIN_VALUE_ADDENDUM)
    return "\n".join(parts)


def main(argv=None, **inject) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--explain-prompt", help="the filled explain-v2 prompt (tier 2 with Explain tasks)")
    ap.add_argument("--run-id")
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    explain = Path(a.explain_prompt).read_text(encoding="utf-8") if a.explain_prompt else None
    hashes: dict = {}
    data, rep, teacher = build(cfg, explain, read_hashes=hashes)
    import loop
    res = loop.run(cfg, a.out, data, run_id=a.run_id, prompt_text=prompt_text(cfg, explain),
                   teacher_version_id=teacher, data_report=rep, read_hashes=hashes, **inject)
    print(f"{rep['kept']} of {rep['traces']} traces kept; {res.steps} steps, stopped by {res.stopped_by}; "
          f"manifest {res.manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
