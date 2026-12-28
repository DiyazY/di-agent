"""Rollouts from a policy: tier-1 decider answers and tier-2 tool-loop episodes, shared by
the preference sampler (``train/sample.py``, Task 1.7) and GRPO (``train/grpo.py``, Task 1.8).

Generation (``HfPolicy``). One sequence at a time, pure temperature sampling from the
policy's own distribution (no top-k / top-p: the checkpoint's ``generation_config`` is not
consulted except for its stop tokens), with a ``torch.Generator`` seeded per draw
(``derive_seed``: from the arm's seed and the draw's coordinates -- step, prompt,
completion, turn -- so a draw does not depend on what was drawn before it). A turn stops at
a stop token (the tokenizer's eos and the model's ``generation_config.eos_token_id``),
which is kept in the turn's generated tokens (the model learns to stop), or after
``max_new_tokens``. Thinking is off (``enable_thinking=False``), as the decider runs tier 1
and as DPO and the ``answer`` distillation variant train tier 2.

Tier 1 (``tier1_turn``). The decider's question as ``sft.decide_messages`` builds it (the
evaluation's own prompts), one generated turn, which keeps the decoded text of its first
generated token (``Turn.first_token``). ``tier1_letter`` reads it as the decider does: the
evaluation decider (``tier1_llm.LogprobsBackend``) reads the first generated token through
``tier1_llm.letter_probs``, so with a first token the letter is ``distill.token_letter`` of
it; a text-only completion (no tokens) falls back to ``distill.strict_letter``, the first
word, none when the text starts with whitespace. ``tier1_outcome``: ``correct`` iff that letter is the gold letter; no readable letter, or the action question's
``C`` (defer), is ``undecided``; any other letter is ``wrong`` (the orientation question's
``C``, unclear, is a gold answer for some candidates, so it is wrong where it is not gold).
The tier-1 reward (``reward.rl_reward_tier1``, decision D-18) reads the gate step first: no
readable letter is −1, not the −0.3 of ``undecided``; DPO likewise rejects it.

Tier 2 (``run_tier2``). di-agent's tool loop is ``pilot/tier2_llm.run_episode`` itself (the
Python mirror of ``autonomy.Chat.Reason``: tool budget 6, 10 for Explain; past the budget
one more turn without tools after "No more tool calls. Answer now with the JSON object.";
a model that calls tools again then gives no answer), driven by a chat function that
renders the conversation with the tokenizer's chat template and the offered tools, as a
server would, and samples the next assistant turn from the policy. Every tool call goes to
one ``labelgen tools -snapshot <snapshots>/<snapshot_id>.json -registry <registry>
-transcript <file>`` process per episode (``tier2_llm.ToolServer``), whose answer line is
the tool message byte for byte; the transcript it writes is the prediction's
``transcript`` for the gate; a tool server that exits non-zero (or dies) fails the episode
(``ToolServerError``) instead of being scored as model behaviour. The tools offered are ``labelgen tools -schemas`` for the
record's registry, refused unless their names are exactly STUDY.lock's for that registry
(``dpo.registry_tool_names``). Prompts are ``tier2_llm.task_prompts`` with the ``cite``
variant (review: ``reasonSystem`` + citation addendum; Explain: the filled explain-v2
prompt + the value addendum).

Tool calls are read from a generated turn in Qwen3's format (hermes):
``<tool_call>{"name": ..., "arguments": {...}}</tool_call>`` blocks, the text before the
first block being the turn's content. A turn with a block that is not such a JSON object
has no tool calls: its whole text is its content, i.e. the answer (as vLLM's hermes
parser falls back to text).

Scoring. ``score_tier2`` reads only ``gate_passed`` and the outcome from
``eval/harness.py::score_item`` (redacted gate, transcript required -- as
``train/reward.py::rl_reward`` scores it). The gate's violations are never returned,
logged or stored.

Gate. ``labelgen_info`` reads the binary's Go build stamp; ``require_pinned`` refuses a
binary that is not a clean build of STUDY.lock's ``di_agent_commit`` (tests opt out with an
injected argument, recorded as ``gate_pinned: false``); ``verify_labelgen`` re-hashes the
binary and re-reads its tool schemas, so a run fails if either changed under it.

Each turn keeps its context tokens (everything rendered before it: system, user, earlier
turns as the template re-renders them, tool messages) and the tokens the policy generated;
a policy-gradient or likelihood loss is taken on the generated tokens only, so tool
messages (which are only ever in a later turn's context) are never trained on. ``HfPolicy``
also keeps each generated token's log-probability under the sampling distribution
(``Turn.gen_logprobs``: logits / temperature).
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
for _d in (HERE, STUDY / "pilot", STUDY / "eval"):
    if str(_d) not in sys.path:
        sys.path.insert(0, str(_d))

import common  # noqa: E402  (pilot)
import distill  # noqa: E402
import dpo  # noqa: E402
import harness as H  # noqa: E402
import loop as L  # noqa: E402
import metrics as M  # noqa: E402
import prompts as P  # noqa: E402
import reward as RW  # noqa: E402
import sft  # noqa: E402
import tier2_llm as T2  # noqa: E402
from config import check_input_path, read_lock  # noqa: E402

THINKING_OFF = {"enable_thinking": False}
VARIANT = "cite"  # tier-2 prompts as the pilot's cite variant (the citation format the gate checks)
BUDGET_ERROR = "kept calling tools after the budget"  # tier2_llm.run_episode's


class RolloutError(ValueError):
    """A rollout that cannot be set up as the evaluation would run it."""


class ToolServerError(RuntimeError):
    """The episode's ``labelgen tools`` process died or exited non-zero: the episode is not scored."""


def derive_seed(*parts) -> int:
    """A 60-bit generator seed fixed by ``parts`` (the arm's seed and the draw's coordinates)."""
    h = hashlib.sha256(("rollout:" + ":".join(str(p) for p in parts)).encode()).hexdigest()
    return int(h[:15], 16)


# --- the policy --------------------------------------------------------------------------

def stop_ids(model, tokenizer) -> frozenset:
    ids = set()
    if tokenizer.eos_token_id is not None:
        ids.add(int(tokenizer.eos_token_id))
    eos = getattr(getattr(model, "generation_config", None), "eos_token_id", None)
    if isinstance(eos, int):
        ids.add(eos)
    elif isinstance(eos, (list, tuple)):
        ids.update(int(x) for x in eos)
    if not ids:
        raise RolloutError("neither the tokenizer nor the model names a stop token")
    return frozenset(ids)


class HfPolicy:
    """Sampling from a (PEFT-wrapped) causal LM, one sequence at a time, KV-cached."""

    def __init__(self, model, tokenizer, temperature: float, max_new_tokens: int):
        if not (isinstance(temperature, (int, float)) and temperature > 0):
            raise RolloutError(f"temperature must be > 0, got {temperature!r}")
        if isinstance(max_new_tokens, bool) or not isinstance(max_new_tokens, int) or max_new_tokens < 1:
            raise RolloutError(f"max_new_tokens must be an integer >= 1, got {max_new_tokens!r}")
        self.model, self.tokenizer = model, tokenizer
        self.temperature, self.max_new_tokens = float(temperature), max_new_tokens
        self.stop = stop_ids(model, tokenizer)

    def generate(self, context_ids, seed: int) -> tuple[list, str]:
        """(generated token ids, their text without a final stop token)."""
        torch = L.torch
        model = self.model
        device = next(model.parameters()).device
        gen = torch.Generator(device=device).manual_seed(seed)
        was_training = model.training
        model.eval()
        new: list[int] = []
        lps: list[float] = []
        try:
            with torch.no_grad():
                out = model(input_ids=torch.tensor([list(context_ids)], device=device), use_cache=True)
                for _ in range(self.max_new_tokens):
                    logp = torch.log_softmax(out.logits[0, -1].float() / self.temperature, dim=-1)
                    t = int(torch.multinomial(logp.exp(), 1, generator=gen))
                    new.append(t)
                    lps.append(float(logp[t]))
                    if t in self.stop:
                        break
                    out = model(input_ids=torch.tensor([[t]], device=device), cache=out.cache, use_cache=True)
        finally:
            model.train(was_training)
        body = new[:-1] if new and new[-1] in self.stop else new
        self.last_logprobs = tuple(lps)  # log p(token) under the sampling distribution (logits / temperature)
        return new, self.tokenizer.decode(body, skip_special_tokens=False)


def context_ids(tokenizer, messages, tools=None) -> list:
    """The prompt tokens of the next assistant turn, as a server renders it."""
    text = tokenizer.apply_chat_template(list(messages), tools=list(tools) if tools else None, tokenize=False,
                                         add_generation_prompt=True, **THINKING_OFF)
    return list(tokenizer(text, add_special_tokens=False)["input_ids"])


@dataclass(frozen=True)
class Turn:
    context_ids: tuple
    gen_ids: tuple
    text: str
    gen_logprobs: tuple = ()  # the sampler's log p of each generated token (HfPolicy), at its temperature
    first_token: Optional[str] = None  # tier 1: the first generated token decoded alone, what the decider reads


def _turn(policy, ctx, gen, text) -> Turn:
    return Turn(tuple(ctx), tuple(gen), text, tuple(getattr(policy, "last_logprobs", ()) or ()))


# --- tool calls --------------------------------------------------------------------------

_TOOL_CALL = re.compile(r"<tool_call>(.*?)</tool_call>", re.S)
_OPEN = "<tool_call>"


def parse_tool_calls(text: str, turn: int) -> tuple[str, list]:
    """(content, tool calls) of one generated turn (module docstring). Call ids are
    ``call_<turn>_<i>``; arguments are carried as JSON text, as an OpenAI tool call is."""
    blocks = _TOOL_CALL.findall(text)
    if not blocks:
        return text, []
    calls = []
    for i, b in enumerate(blocks):
        try:
            obj = json.loads(b.strip())
        except json.JSONDecodeError:
            return text, []
        if not isinstance(obj, dict) or not isinstance(obj.get("name"), str) or not obj["name"]:
            return text, []
        args = obj.get("arguments", {})
        args_text = args if isinstance(args, str) else json.dumps(args, ensure_ascii=False)
        calls.append({"id": f"call_{turn}_{i}", "type": "function",
                      "function": {"name": obj["name"], "arguments": args_text}})
    return text[:text.find(_OPEN)].strip(), calls


# --- tier 1 ------------------------------------------------------------------------------

def tier1_units(records: list) -> list:
    """(record, question) for every decider question of the trainable tier-1 records."""
    out = []
    for rec in records:
        if not sft.check_tier1_record(rec):
            continue
        out.append((rec, "action"))
        if rec["undirected"]:
            out.append((rec, "orientation"))
    return out


def first_token_text(tokenizer, gen_ids) -> str:
    """The first generated token decoded alone, special tokens kept (a stop token decodes
    to its own text, which has no letter): what the evaluation decider's ``letter_probs``
    receives as the answer token. "" when nothing was generated."""
    return tokenizer.decode([gen_ids[0]], skip_special_tokens=False) if gen_ids else ""


def tier1_turn(policy, tokenizer, rec: dict, question: str, seed: int) -> Turn:
    ctx = context_ids(tokenizer, sft.decide_messages(rec, question))
    gen, text = policy.generate(ctx, seed)
    t = _turn(policy, ctx, gen, text)
    return dataclasses.replace(t, first_token=first_token_text(tokenizer, t.gen_ids))


def tier1_letter(question: str, completion: str, first_token: Optional[str] = None) -> Optional[str]:
    """The decision letter as the evaluation decider reads it (module docstring): from the
    first generated token when given, else from the text (``distill.strict_letter``)."""
    n = distill.n_options(question)
    if first_token is not None:
        return distill.token_letter(first_token, n)
    return distill.strict_letter(completion, n)


def tier1_outcome(rec: dict, question: str, completion: str, first_token: Optional[str] = None) -> str:
    gold = sft.action_letter(rec) if question == "action" else sft.orientation_letter(rec)
    got = tier1_letter(question, completion, first_token)
    if got == gold:
        return M.CORRECT
    if got is None or (question == "action" and got == P.LETTERS[2]):
        return M.UNDECIDED_OUTCOME
    return M.WRONG


# --- tier 2 ------------------------------------------------------------------------------

_BUILDINFO_MAGIC = b"\xff Go buildinf:"
LABELGEN_MAIN = "github.com/DiyazY/di-agent/cmd/labelgen"
# Build settings a clean ``go build ./cmd/labelgen`` records; anything else (-ldflags, -gcflags,
# -asmflags, -tags, -race, -pgo, GOEXPERIMENT, ...) changes the code built and is refused.
_DEFAULT_SETTINGS = {"-buildmode": {"exe"}, "-compiler": {"gc"}, "-trimpath": {"true"}, "vcs": {"git"}}
_FREE_SETTINGS = re.compile(r"^(CGO_[A-Z]+|GOOS|GOARCH|GO(386|AMD64|ARM|ARM64|MIPS|MIPS64|PPC64|RISCV64|WASM)|"
                            r"DefaultGODEBUG|vcs\.revision|vcs\.time|vcs\.modified)$")


def _uvarint(b: bytes, pos: int) -> tuple[int, int]:
    x = shift = 0
    while True:
        if pos >= len(b) or shift > 63:
            raise ValueError("truncated varint")
        c = b[pos]
        pos += 1
        x |= (c & 0x7F) << shift
        shift += 7
        if c < 0x80:
            return x, pos


def go_buildinfo(raw: bytes) -> dict:
    """Go's embedded build info (the ``\xff Go buildinf:`` blob, inline-string format of Go
    >= 1.18, as ``debug/buildinfo`` reads it): {"go": version, "path", "settings": [(key,
    value)], "problems": [...]}. Text outside the blob (appended bytes) is never read; a
    second blob is a problem."""
    out = {"go": None, "path": None, "settings": [], "problems": []}
    n = raw.count(_BUILDINFO_MAGIC)
    if n != 1:
        out["problems"].append(f"{n} Go build-info headers (expected exactly 1)")
        if n == 0:
            return out
    i = raw.find(_BUILDINFO_MAGIC)
    d = raw[i:]
    if len(d) < 33 or not d[15] & 2:
        out["problems"].append("build info not in the inline format of Go >= 1.18")
        return out
    try:
        k, pos = _uvarint(d, 32)
        out["go"] = d[pos:pos + k].decode()
        k, pos = _uvarint(d, pos + k)
        mod = d[pos:pos + k]
    except (ValueError, UnicodeDecodeError) as e:
        out["problems"].append(f"unreadable build info: {e}")
        return out
    if len(mod) < 33 or mod[-17:-16] != b"\n":
        out["problems"].append("no module information in the build info")
        return out
    for line in mod[16:-16].decode("utf-8", "replace").splitlines():
        parts = line.split("\t")
        if parts[0] == "path" and len(parts) == 2:
            if out["path"] is not None:
                out["problems"].append("two main package paths")
            out["path"] = parts[1]
        elif parts[0] == "build" and len(parts) == 2:
            key, _, value = parts[1].partition("=")
            out["settings"].append((key, value))
    return out


class GateNotPinned(RolloutError):
    """A labelgen binary that cannot be shown to be the pinned release (STUDY.lock di_agent_commit)."""


def labelgen_info(labelgen: str) -> dict:
    """The tool server and gate binary as the manifest records it: its resolved path, sha256
    and Go build info (``go_buildinfo``; no ``go`` needed). ``pinned`` -- the gate is frozen
    at STUDY.lock's ``di_agent_commit`` -- requires all of: exactly one build-info blob; main
    package ``LABELGEN_MAIN``; ``vcs=git``, ``vcs.revision`` = the commit, once;
    ``vcs.modified=false``; no build setting outside a clean ``go build`` (``-ldflags``,
    ``-gcflags``, ``-tags`` ... refused). Build it with ``git checkout <di_agent_commit> && go
    build -buildvcs=true ./cmd/labelgen`` in ``semantic-map/go``. Threat model: this catches
    an honest mistake (a worktree build, a modified checkout, extra flags, the wrong binary),
    not a deliberately forged build -- ``go build -overlay`` leaves no trace in the build
    info; the sha256 recorded in every manifest and sampling record identifies the binary."""
    p = Path(os.path.realpath(labelgen))
    if not p.is_file() or not os.access(p, os.X_OK):
        raise RolloutError(f"labelgen {labelgen}: not an executable file (build semantic-map/go/cmd/labelgen)")
    raw = p.read_bytes()
    bi = go_buildinfo(raw)
    settings = bi["settings"]
    problems = list(bi["problems"])
    commit = read_lock().get("di_agent_commit")
    keys = [k for k, _ in settings]
    for k in sorted({k for k in keys if keys.count(k) > 1}):
        problems.append(f"build setting {k} appears {keys.count(k)} times")
    vals = dict(settings)
    if bi["path"] != LABELGEN_MAIN:
        problems.append(f"main package {bi['path']!r}, not {LABELGEN_MAIN}")
    for k, v in settings:
        if k in _DEFAULT_SETTINGS:
            if v not in _DEFAULT_SETTINGS[k]:
                problems.append(f"build setting {k}={v}")
        elif not _FREE_SETTINGS.match(k):
            problems.append(f"non-default build setting {k}={v}")
    if vals.get("vcs") != "git":
        problems.append("no git VCS stamp (built outside a git checkout, or with -buildvcs=false)")
    if vals.get("vcs.revision") != commit:
        problems.append(f"vcs.revision {vals.get('vcs.revision')!r}, not {commit}")
    if vals.get("vcs.modified") != "false":
        problems.append(f"vcs.modified {vals.get('vcs.modified')!r}")
    return {"path": str(p), "sha256": hashlib.sha256(raw).hexdigest(), "go_version": bi["go"],
            "main_path": bi["path"], "vcs_revision": vals.get("vcs.revision"),
            "vcs_modified": {"true": True, "false": False}.get(vals.get("vcs.modified")),
            "build_settings": [f"{k}={v}" for k, v in settings], "pinned_commit": commit,
            "pin_problems": problems, "pinned": not problems}


def require_pinned(info: dict, allow_unpinned: bool = False) -> bool:
    """Refuse a gate that is not the pinned release; ``allow_unpinned`` is for tests only
    (an injected argument, never a flag) and is recorded as ``gate_pinned: false``."""
    if not info["pinned"] and not allow_unpinned:
        raise GateNotPinned(f"labelgen {info['path']} is not a clean build of STUDY.lock's di_agent_commit "
                            f"{info['pinned_commit']} ({'; '.join(info['pin_problems'])}); the gate is frozen at "
                            "the pinned release")
    return bool(info["pinned"])


def verify_labelgen(info: dict, registries) -> None:
    """Re-hash the binary and re-read its tool schemas (L3): the gate and tools used are the
    ones recorded at the start, or the run fails."""
    now = hashlib.sha256(Path(info["path"]).read_bytes()).hexdigest()
    if now != info["sha256"]:
        raise RolloutError(f"labelgen {info['path']} changed during the run ({info['sha256']} -> {now})")
    for reg in registries:
        if offered_tools(info["path"], reg, fresh=True) != _schemas[(info["path"], reg)]:
            raise RolloutError(f"labelgen {info['path']}: the {reg!r} tool schemas changed during the run")


_schemas: dict = {}


def offered_tools(labelgen: str, registry: str, fresh: bool = False) -> tuple:
    """``labelgen tools -schemas -registry <registry>``, refused unless the names are
    STUDY.lock's for that registry. Cached per (binary, registry); ``fresh`` re-reads them
    without touching the cache."""
    key = (str(Path(labelgen).resolve()), registry)
    if fresh or key not in _schemas:
        out = subprocess.run([labelgen, "tools", "-schemas", "-registry", registry], capture_output=True, text=True,
                             check=True).stdout
        tools = json.loads(out)
        names = sorted(str((t.get("function") or {}).get("name")) for t in tools)
        want = sorted(dpo.registry_tool_names(registry))
        if names != want:
            raise RolloutError(f"labelgen offers {names} for registry {registry!r}; STUDY.lock pins {want}")
        if fresh:
            return tuple(tools)
        _schemas[key] = tuple(tools)
    return _schemas[key]


@dataclass(frozen=True)
class Tier2Prompt:
    item_id: str
    rec: dict
    system: str
    user: str
    max_calls: int
    registry: str
    tools: tuple
    snapshot: str


def tier2_prompt(rec: dict, explain_prompt: Optional[str], labelgen: str, snapshots: str) -> Tier2Prompt:
    if not RW._is_tier2_record(rec):
        raise RolloutError(f"{rec.get('id')}: not a tier-2 review or Explain task record")
    if rec.get("task", "review") == "explain" and not explain_prompt:
        raise RolloutError(f"{rec['id']}: an Explain task needs --explain-prompt (the filled explain-v2 prompt)")
    check_input_path(snapshots, "the snapshots directory", is_dir=True)  # held-out refusal, as config.py's
    system, user, max_calls = T2.task_prompts(rec, VARIANT, explain_prompt or "")
    registry = rec.get("registry") or "review"  # as pilot/tier2_llm.py defaults it
    sid = rec.get("snapshot_id")
    snap = os.path.join(snapshots, f"{sid}.json")
    if not sid or not os.path.isfile(snap):
        raise RolloutError(f"{rec['id']}: snapshot {snap} does not exist")
    return Tier2Prompt(rec["id"], rec, system, user, max_calls, registry, offered_tools(labelgen, registry), snap)


@dataclass(frozen=True)
class Episode:
    item_id: str
    messages: tuple        # after the system and user message, as the loop built them, the final answer turn last
    turns: tuple           # Turn per generated assistant turn
    answer: Optional[str]  # the final text, or None (no answer, or tools called again past the budget)
    transcript: tuple      # labelgen tools -transcript records
    budget_exhausted: bool
    error: Optional[str]

    def prediction(self, model_id: str, seed: int) -> dict:
        """The harness's tier-2 prediction (as ``pilot/tier2_llm.py`` writes it)."""
        return {"item_id": self.item_id, "model_id": model_id, "seed": seed, "tier": 2,
                "answer": self.answer if self.answer is not None else "", "transcript": list(self.transcript)}

    def completion_text(self) -> str:
        """The episode after the prompt, as text (RL sample dumps)."""
        return json.dumps(list(self.messages), ensure_ascii=False)


def drive_episode(prompt: Tier2Prompt, labelgen: str, chat) -> tuple[dict, list]:
    """(``tier2_llm.run_episode``'s result, the transcript) of one episode: di-agent's tool
    loop driven by ``chat(messages, tools)`` against one ``labelgen tools -snapshot ...
    -registry ... -transcript ...`` process, whose answer line is each tool message byte for
    byte. A tool server that exits non-zero fails the episode (``ToolServerError``). Shared
    by ``run_tier2`` (a sampled policy) and ``train/gold.py`` (the D-19(i) gold template)."""
    with tempfile.TemporaryDirectory(prefix="rollout-") as td:
        tr_path = os.path.join(td, "episode.jsonl")
        server = T2.ToolServer(labelgen, prompt.snapshot, prompt.registry, tr_path)
        try:
            ep = T2.run_episode(prompt.system, prompt.user, list(prompt.tools), server.call, chat, prompt.max_calls)
        finally:
            server.close()
            rc = server.p.wait(timeout=10)
            err = server.p.stderr.read()[:300] if rc else ""
            for pipe in (server.p.stdout, server.p.stderr):
                pipe.close()
        if rc != 0:
            # an infrastructure fault, not model behaviour: the episode is not scored
            raise ToolServerError(f"{prompt.item_id}: labelgen tools exited {rc}: {err}")
        transcript = common.read_jsonl(tr_path, check=False) if os.path.exists(tr_path) else []
    return ep, transcript


def run_tier2(policy, tokenizer, prompt: Tier2Prompt, labelgen: str, seed: int) -> Episode:
    turns: list[Turn] = []
    state: dict = {}

    def chat(msgs, tools):
        state["msgs"] = msgs
        ctx = context_ids(tokenizer, msgs, tools)
        gen, text = policy.generate(ctx, derive_seed(seed, "turn", len(turns)))
        content, calls = parse_tool_calls(text, len(turns))
        turns.append(_turn(policy, ctx, gen, text))
        state["content"] = content
        msg = {"role": "assistant", "content": content}
        if calls:
            msg["tool_calls"] = calls
        return {"choices": [{"message": msg}], "usage": {}}

    ep, transcript = drive_episode(prompt, labelgen, chat)
    msgs = json.loads(json.dumps(state["msgs"][2:]))
    if ep.get("error") != BUDGET_ERROR:  # the final turn (an answer, or an empty one) is not in the loop's list
        msgs.append({"role": "assistant", "content": state["content"]})
    exhausted = any(m.get("role") == "user" and m.get("content") == P.NO_MORE_CALLS for m in msgs)
    return Episode(prompt.item_id, tuple(msgs), tuple(turns), ep.get("text"), tuple(transcript), exhausted,
                   ep.get("error"))


def score_tier2(pred: dict, rec: dict, gate, snapshots: str) -> tuple[bool, str]:
    """(gate passed, outcome) of an episode, as ``rl_reward`` scores it; nothing else of the
    harness's row (and none of the gate's violations) leaves this function."""
    row = H.score_item(pred, rec, gate, snapshots, "full", require_transcript=True, redact=True)
    if row["kind"] == "tier2":
        return bool(row["gate_passed"]), row["outcome"]
    if row["kind"] == "explain":
        return bool(row["gate_passed"]), M.CORRECT if row["correct"] else M.WRONG
    raise RolloutError(f"{pred.get('item_id')}: scored as {row['kind']!r}, not a tier-2 episode")
