"""Task 1.7: DPO from the Task 1.5 SFT checkpoint of the same seed, on preference pairs
built from that checkpoint's own samples.

    python ladder-study/train/dpo.py --config <config.json> --out <run dir> \
        [--explain-prompt <explain-v2 filled .md>] [--run-id ID]

Plan, Task 1.7: "Start from the Task 1.5 gold-label SFT checkpoint of the same seed;
preference pairs: checker-passing correct vs checker-failing or wrong samples from that
model; within the reduced cap; 5 seeds." Matched budget: the cap is cap − the warm
start's hours. The config names the SFT run (``warm_start_adapter``, verified by
``loop.check_warm_start``), its GPU-hours (``warm_start_gpu_hours``), the samples file
(``preference_samples``) and optionally ``dpo_beta``.

Preference samples JSONL, one sample per line, exactly these keys:

========================= ======================================================================
``item_id``               id of a record in the config's ``train_data`` (as in ``distill.py``)
``tier``                  1 or 2, the config's tier
``question``              tier 1: ``action`` or ``orientation``; tier 2: absent
``sample``                integer >= 0: which draw of this (item, question) it is; repeats refused
``completion``            tier 1: the sampled answer text (thinking off, as the decider runs;
                          may be empty: the decider reads no letter, so never ``correct``)
``messages``              tier 2: the sampled episode after the system and user message --
                          ``{"role": "assistant", "content", "tool_calls"?}`` and tool results
                          ``{"role": "tool", "content", "tool_call_id"}`` as the tool loop
                          (``pilot/tier2_llm.run_episode``) built them; no reasoning fields.
                          Past the tool budget (6 calls, 10 for Explain) the loop's own turns
                          appear: over-budget calls answered ``{"error": "no more tool calls"}``,
                          then once the user turn ``{"role": "user", "content": "No more tool
                          calls. Answer now with the JSON object."}`` (exactly that text, right
                          after the budget's tool results), then one assistant turn: the
                          answer, or tool calls again (each answered by that error, and the
                          episode ends there without an answer). Otherwise the episode ends in
                          an assistant turn without tool calls, whose content may be empty
                          (no answer: the gate fails it)
``tools``                 tier 2: the tool schemas the episode offered: by name exactly the
                          record's registry's (STUDY.lock ``tier2_tools`` for ``review``,
                          ``explain_served_from_snapshots`` for ``explain``), and identical
                          across all samples of one item (one item, one prompt)
``gate_passed``           tier 2: the gate's verdict (bool); tier 1: null (no checker)
``outcome``               ``correct`` | ``wrong`` | ``undecided``, as the harness scores the sample
                          (tier 2 Explain has no ``undecided``)
``source_adapter_sha256`` ``loop.adapter_sha256`` of the adapter that sampled it; must be the
                          warm start's (the SFT run's manifest ``training.adapter_sha256``).
                          Only as trustworthy as the sampler that writes it: the sampler must
                          compute it from the adapter files it loaded, never copy it from the
                          manifest
``seed``                  the seed of the arm (the SFT run's and this config's)
========================= ======================================================================

The whole file is refused on an unknown or missing key, another tier, an item not in the
config's train files (tier 1: also an item tier 0 settles), another adapter or seed, a
repeated (item, question, sample), a ``<think>`` tag, tier-2 tools other than the
record's registry's or differing between samples of one item, a tier-1 outcome that contradicts
the decider's reading (``distill.strict_letter``: ``correct`` iff that letter is the
gold letter), an Explain ``undecided``, or one completion that is both chosen and rejected.

Selection (per sample). Tier 2: chosen = gate passed and correct; rejected = gate failed
(whatever the outcome) or wrong; a gate-passed undecided sample is neither and is
dropped. Tier 1 has no checker (open decision D-18): chosen = correct, rejected = wrong,
undecided dropped (tier-1 rule pending open decision D-18, which covers tier-1 DPO and
distillation rejection). Within an (item, question), samples with the same completion
count once per side (the rest are ``duplicate``); a completion's identity is what the
template renders of it (``_content``: tier 1 the text stripped at the edges; tier 2 the
tools and the turns without tool-call ids, assistant contents stripped at the edges), so
one episode under other call ids is one completion, and one completion on both sides
refuses the file before any model work. ``dpo_step`` still refuses a pair whose sides
encode to the same tokens (a template may collapse more than this identity does); that
check runs inside the budget clock. Pairing: each side's distinct completions in
canonical order, shuffled by ``random.Random("dpo-pairs:<seed>:<item key>")``, zipped:
min(#chosen, #rejected) pairs per item, each completion in at most one pair; the rest are
``unpaired``. Deterministic given the seed and the file's content (not its line order).

Sampling cost (plan, Matched budget: the cap is per arm, so sampling is the DPO arm's
cost, every attempt of it). The sampling ledger ``<warm start run>/sampling-ledger.jsonl``
(``LEDGER_NAME``) lives in the SFT run directory, fixed per seed, so another samples path
cannot start a fresh account. Each line is a ``started`` or ``ended`` event of one sampling
attempt, keyed by the arm (``arm_key``: tier, seed, student pin, warm-start adapter sha256,
cap). ``train/sample.py`` appends ``started`` before the clock starts and ``ended``
(``finished`` | ``failed``, its GPU-hours; ``finished`` also names the samples file and its
sha256) when it stops; it refuses to start while the arm has an attempt without an end or a
finished attempt (no best-of-N). ``build`` refuses while an attempt has no end (a crash that
wrote nothing: record its hours with ``sample.py --record-lost-attempt <id> --gpu-hours
<h>``, or remove the arm's samples and its ledger lines and sample again from scratch --
nothing is guessed), requires exactly one finished attempt naming this samples file with
these bytes, and charges the SUM of every ended attempt's GPU-hours to the run's budget
before step 1 (``loop.run(pre_charged_gpu_hours=…)``): the DPO run gets cap − warm start −
all sampling, and is refused before any model work when that is <= 0.

The samples file also has the sampler's record, ``<samples>.sampling.json``
(``sampling_record_path``): ``status`` finished, ``samples_sha256``,
``source_adapter_sha256``, ``seed``, ``tier``, ``gpu_hours``, ``gate_pinned`` (tier 2:
must be true -- the gate is frozen at the pinned release; tier 1: null, no gate) and the
generation settings; it must match the bytes read and goes into the manifest's
``data.sampling`` with the ledger's totals.

Prompts are rebuilt from the record by the evaluation's own code, as in ``distill.py``.
Loss: standard (sigmoid) DPO, ``-log σ(β·((π_c − ρ_c) − (π_r − ρ_r)))``, with π / ρ the
policy's / reference's log-probabilities summed over the completion's tokens only
(assistant turns, as ``loop.encode`` labels them for SFT). The reference is the frozen
warm start: its log-probabilities are computed once, before step 1, by the policy as
loaded (it *is* the SFT checkpoint then), inside the run's budget clock -- so the
precomputation is charged to the cap. At step 1 policy = reference and the loss is log 2.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import uuid
from datetime import datetime, timezone
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
for _d in (HERE, STUDY / "pilot"):
    if str(_d) not in sys.path:
        sys.path.insert(0, str(_d))

import distill  # noqa: E402
import loop as L  # noqa: E402
import sft  # noqa: E402
import prompts as P  # noqa: E402
from config import ConfigError, TrainConfig, check_input_path, load_config, read_lock  # noqa: E402

SAMPLE_KEYS_1 = {"item_id", "tier", "question", "sample", "completion", "gate_passed", "outcome",
                 "source_adapter_sha256", "seed"}
SAMPLE_KEYS_2 = {"item_id", "tier", "sample", "messages", "tools", "gate_passed", "outcome",
                 "source_adapter_sha256", "seed"}
CORRECT, WRONG, UNDECIDED = "correct", "wrong", "undecided"
OUTCOMES = (CORRECT, WRONG, UNDECIDED)
CHOSEN, REJECTED = "chosen", "rejected"
THINKING_OFF = {"enable_thinking": False}
# The tools a tier-2 episode is offered are its record's toolserver registry's, pinned in
# STUDY.lock by name (``pilot/tier2_llm.schemas`` asks ``labelgen tools -schemas`` for them).
REGISTRY_TOOLS = {"review": "tier2_tools", "explain": "explain_served_from_snapshots"}


def registry_tool_names(registry, lock_path=None) -> list[str]:
    """The tool names STUDY.lock pins for a toolserver registry."""
    key = REGISTRY_TOOLS.get(registry)
    if key is None:
        raise SampleError(f"registry {registry!r} has no tools pinned in STUDY.lock ({sorted(REGISTRY_TOOLS)})")
    lock = read_lock(lock_path) if lock_path else read_lock()
    raw = lock.get(key, "")
    if not (raw.startswith("[") and raw.endswith("]")):
        raise SampleError(f"STUDY.lock {key} is not a [name, ...] list: {raw!r}")
    return [n.strip() for n in raw[1:-1].split(",") if n.strip()]


class SampleError(ValueError):
    """A preference-samples file DPO must not train on."""


@dataclass(frozen=True)
class PreferencePair:
    item_id: str
    chosen: L.Conversation
    rejected: L.Conversation


# --- samples -------------------------------------------------------------------------

SAMPLING_SUFFIX = ".sampling.json"
SAMPLING_REQUIRED = ("status", "samples_sha256", "source_adapter_sha256", "seed", "tier", "gpu_hours",
                     "gate_pinned")
LEDGER_NAME = "sampling-ledger.jsonl"
OVER_BUDGET = json.dumps({"error": "no more tool calls"})  # pilot/tier2_llm.run_episode's tool message past the budget


# --- the sampling ledger (module docstring, "Sampling cost") ---------------------------

def arm_key(cfg: TrainConfig, adapter_hash: str) -> dict:
    pin = cfg.student_pin
    return {"technique": "dpo", "tier": cfg.tier, "seed": cfg.seed, "student_checkpoint_id": pin.repo,
            "student_checkpoint_revision": pin.revision, "warm_start_adapter_sha256": adapter_hash,
            "cap_gpu_hours": cfg.cap_gpu_hours}


def ledger_path(cfg: TrainConfig) -> Path:
    return Path(cfg.warm_start_adapter) / LEDGER_NAME


def _hours(h, where: str) -> float:
    if isinstance(h, bool) or not isinstance(h, (int, float)) or not math.isfinite(h) or h < 0:
        raise SampleError(f"{where}: gpu_hours must be a finite number >= 0, got {h!r}")
    return float(h)


def read_ledger(cfg: TrainConfig, adapter_hash: str) -> dict:
    """This arm's attempts: {attempt id: {"started": entry, "ended": entry | None}}."""
    path = ledger_path(cfg)
    key = arm_key(cfg, adapter_hash)
    out: dict = {}
    if not path.exists():
        return out
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            e = json.loads(line)
        except json.JSONDecodeError as err:
            raise SampleError(f"{path}:{n}: not JSON: {err}") from err
        if not isinstance(e, dict) or e.get("event") not in ("started", "ended") or not isinstance(e.get("attempt"), str):
            raise SampleError(f"{path}:{n}: a ledger line is a started or ended event of an attempt")
        if e.get("arm") != key:
            continue
        a = out.setdefault(e["attempt"], {"started": None, "ended": None})
        if a[e["event"]] is not None:
            raise SampleError(f"{path}:{n}: attempt {e['attempt']} {e['event']} twice")
        if e["event"] == "ended":
            if a["started"] is None:
                raise SampleError(f"{path}:{n}: attempt {e['attempt']} ended before it started")
            if e.get("status") not in ("finished", "failed"):
                raise SampleError(f"{path}:{n}: an ended attempt is finished or failed")
            _hours(e.get("gpu_hours"), f"{path}:{n}")
        a[e["event"]] = e
    return out


def _append(cfg: TrainConfig, entry: dict) -> None:
    with open(ledger_path(cfg), "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, sort_keys=True) + "\n")
        f.flush()
        os.fsync(f.fileno())


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _open_message(cfg: TrainConfig, open_ids) -> str:
    return (f"{ledger_path(cfg)}: sampling attempt(s) {sorted(open_ids)} started and never ended (a crash that "
            "wrote nothing); their GPU-hours are this arm's. Record each one's hours with `train/sample.py --config "
            "<cfg> --record-lost-attempt <id> --gpu-hours <h>`, or remove this arm's samples and its ledger lines "
            "and sample again from scratch")


def begin_sampling(cfg: TrainConfig, adapter_hash: str, samples_path) -> str:
    """The sampler's ``started`` event; refuses an arm with an unended or a finished attempt."""
    attempts = read_ledger(cfg, adapter_hash)
    open_ids = [k for k, a in attempts.items() if a["ended"] is None]
    if open_ids:
        raise SampleError(_open_message(cfg, open_ids))
    done = [k for k, a in attempts.items() if a["ended"]["status"] == "finished"]
    if done:
        raise SampleError(f"{ledger_path(cfg)}: this arm has a finished sampling already ({done[0]}, "
                          f"{attempts[done[0]]['ended']['samples']}); one sampling per arm (no best-of-N)")
    attempt = uuid.uuid4().hex
    _append(cfg, {"event": "started", "attempt": attempt, "arm": arm_key(cfg, adapter_hash),
                  "samples": str(Path(samples_path).resolve()), "at": _now()})
    return attempt


def end_sampling(cfg: TrainConfig, adapter_hash: str, attempt: str, status: str, gpu_hours: float,
                 samples_path=None, samples_sha256: str | None = None, note: str | None = None) -> None:
    entry = {"event": "ended", "attempt": attempt, "arm": arm_key(cfg, adapter_hash), "status": status,
             "gpu_hours": _hours(gpu_hours, "ended attempt"), "at": _now()}
    if status == "finished":
        entry.update(samples=str(Path(samples_path).resolve()), samples_sha256=samples_sha256)
    if note:
        entry["note"] = note
    _append(cfg, entry)


def record_lost_attempt(cfg: TrainConfig, adapter_hash: str, attempt: str, gpu_hours: float) -> None:
    """The user's record of an attempt that never ended: failed, with the hours they give."""
    attempts = read_ledger(cfg, adapter_hash)
    if attempt not in attempts or attempts[attempt]["ended"] is not None:
        raise SampleError(f"{ledger_path(cfg)}: {attempt} is not an unended attempt of this arm")
    end_sampling(cfg, adapter_hash, attempt, "failed", gpu_hours, note="recorded by the user (lost attempt)")


def sampling_charge(cfg: TrainConfig, adapter_hash: str, samples_path, samples_sha256: str) -> dict:
    """What DPO charges for this arm's sampling (module docstring); raises ``SampleError``."""
    attempts = read_ledger(cfg, adapter_hash)
    open_ids = [k for k, a in attempts.items() if a["ended"] is None]
    if open_ids:
        raise SampleError(_open_message(cfg, open_ids))
    done = [a["ended"] for a in attempts.values() if a["ended"]["status"] == "finished"]
    if len(done) != 1:
        raise SampleError(f"{ledger_path(cfg)}: {len(done)} finished samplings for this arm; DPO reads exactly one")
    fin = done[0]
    if fin.get("samples") != str(Path(samples_path).resolve()) or fin.get("samples_sha256") != samples_sha256:
        raise SampleError(f"{ledger_path(cfg)}: the arm's finished sampling wrote {fin.get('samples')} "
                          f"({fin.get('samples_sha256')}); this config's samples are {samples_path} ({samples_sha256})")
    hours = sum(a["ended"]["gpu_hours"] for a in attempts.values())
    return {"attempts": len(attempts), "failed": len(attempts) - 1, "gpu_hours": hours,
            "finished_attempt": fin["attempt"]}


def sampling_record_path(samples_path) -> Path:
    """Where the sampler's record of a samples file lives: next to it, ``<name>.sampling.json``."""
    p = Path(samples_path)
    return p.with_name(p.name + SAMPLING_SUFFIX)


def write_sampling_record(samples_path, record: dict) -> Path:
    """Write the sampling record next to the samples file; never overwrites one."""
    dest = sampling_record_path(samples_path)
    with open(dest, "x", encoding="utf-8") as f:
        json.dump(record, f, indent=1, sort_keys=True)
        f.write("\n")
    return dest


def read_sampling_record(samples_path, samples_sha256: str, adapter_hash: str, cfg: TrainConfig) -> dict:
    """The sampler's record of the samples file, checked against the bytes DPO read (module
    docstring); raises ``SampleError``."""
    path = sampling_record_path(samples_path)
    try:
        rec = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as e:
        raise SampleError(f"{path}: no readable sampling record ({e}); the sampling's GPU-hours are the DPO arm's "
                          "and must be charged (train/sample.py writes it)") from e
    if not isinstance(rec, dict) or any(k not in rec for k in SAMPLING_REQUIRED):
        raise SampleError(f"{path}: a sampling record has at least {list(SAMPLING_REQUIRED)}")
    checks = (("status", rec["status"], "finished"), ("samples_sha256", rec["samples_sha256"], samples_sha256),
              ("source_adapter_sha256", rec["source_adapter_sha256"], adapter_hash),
              ("seed", rec["seed"], cfg.seed), ("tier", rec["tier"], cfg.tier))
    for name, got, want in checks:
        if got != want or type(got) is bool:
            raise SampleError(f"{path}: {name} {got!r}, expected {want!r}")
    _hours(rec["gpu_hours"], str(path))
    if cfg.tier == 2 and rec["gate_pinned"] is not True:
        raise SampleError(f"{path}: the samples were scored by a gate that is not the pinned release "
                          f"(gate_pinned {rec['gate_pinned']!r}); the gate is frozen at STUDY.lock's di_agent_commit")
    if cfg.tier == 1 and rec["gate_pinned"] is not None:
        raise SampleError(f"{path}: tier 1 has no gate; gate_pinned must be null")
    return rec


def read_samples(path: str, read_hashes: dict | None = None) -> list[dict]:
    """The samples, the file read once; the sha256 of the bytes parsed goes into ``read_hashes``."""
    raw, sha = L.hash_read(path)
    if read_hashes is not None:
        read_hashes[L.hash_key(path)] = sha
    out = []
    for n, line in enumerate(raw.decode("utf-8").splitlines(), 1):
        if line.strip():
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError as e:
                raise SampleError(f"{path}:{n}: not JSON: {e}") from e
    return out


def _check_tier2_messages(msgs, where: str, max_calls: int) -> None:
    """The episode as ``pilot/tier2_llm.run_episode`` builds it (module docstring)."""
    if not isinstance(msgs, list) or not msgs:
        raise SampleError(f"{where}: messages must be a non-empty list")
    tools_seen, budget_turn = 0, None
    for i, m in enumerate(msgs):
        w = f"{where}: messages[{i}]"
        if not isinstance(m, dict) or m.get("role") not in ("assistant", "tool", "user"):
            raise SampleError(f"{w}: only assistant, tool and the budget's user turn follow the system and user message")
        if m["role"] == "tool":
            if set(m) != {"role", "content", "tool_call_id"} or not isinstance(m["content"], str):
                raise SampleError(f"{w}: a tool turn is {{role, content, tool_call_id}}")
            tools_seen += 1
            if tools_seen > max_calls and m["content"] != OVER_BUDGET:
                raise SampleError(f"{w}: past the budget of {max_calls} calls a tool turn is the loop's "
                                  f"{OVER_BUDGET}")
        elif m["role"] == "user":
            if set(m) != {"role", "content"} or m["content"] != P.NO_MORE_CALLS:
                raise SampleError(f"{w}: the only user turn is the loop's {P.NO_MORE_CALLS!r}")
            if budget_turn is not None or i == 0 or msgs[i - 1]["role"] != "tool" or tools_seen < max_calls:
                raise SampleError(f"{w}: {P.NO_MORE_CALLS!r} comes once, right after the budget's "
                                  f"{max_calls} tool results")
            budget_turn = i
        elif not set(m) <= {"role", "content", "tool_calls"} or not isinstance(m.get("content", ""), str):
            raise SampleError(f"{w}: an assistant turn is {{role, content, tool_calls?}} (no reasoning fields)")
        if isinstance(m.get("content"), str) and distill.THINK_TAG in m["content"]:
            raise SampleError(f"{w}: {distill.THINK_TAG} in content")
    if budget_turn is None:
        last = msgs[-1]
        if tools_seen >= max_calls:
            raise SampleError(f"{where}: the budget of {max_calls} calls was used without the loop's "
                              f"{P.NO_MORE_CALLS!r} turn")
        if last["role"] != "assistant" or last.get("tool_calls"):
            raise SampleError(f"{where}: the episode must end in an assistant turn without tool calls")
        return
    after = msgs[budget_turn + 1:]
    if not after or after[0]["role"] != "assistant":
        raise SampleError(f"{where}: one assistant turn follows {P.NO_MORE_CALLS!r}")
    calls = after[0].get("tool_calls") or []
    if not calls and len(after) != 1:
        raise SampleError(f"{where}: the answer after {P.NO_MORE_CALLS!r} ends the episode")
    if calls and (len(after) != 1 + len(calls) or any(m["role"] != "tool" or m["content"] != OVER_BUDGET
                                                      for m in after[1:])):
        raise SampleError(f"{where}: tool calls after {P.NO_MORE_CALLS!r} are each answered {OVER_BUDGET} and end "
                          "the episode")


def check_sample(s: dict, cfg: TrainConfig, adapter_hash: str, rec: dict | None, where: str) -> None:
    if not isinstance(s, dict):
        raise SampleError(f"{where}: a sample is a JSON object")
    want = SAMPLE_KEYS_1 if cfg.tier == 1 else SAMPLE_KEYS_2
    if set(s) != want:
        raise SampleError(f"{where}: keys {sorted(s)}; a tier-{cfg.tier} sample has exactly {sorted(want)}")
    if type(s["tier"]) is not int or s["tier"] != cfg.tier:
        raise SampleError(f"{where}: tier {s['tier']!r} in a tier-{cfg.tier} config")
    if not isinstance(s["item_id"], str) or not s["item_id"]:
        raise SampleError(f"{where}: item_id must be a non-empty string")
    if rec is None:
        raise SampleError(f"{where}: item {s['item_id']!r} is not a trainable item of the config's training files")
    if type(s["sample"]) is not int or s["sample"] < 0:
        raise SampleError(f"{where}: sample must be an integer >= 0")
    if s["source_adapter_sha256"] != adapter_hash:
        raise SampleError(f"{where}: sampled by adapter {s['source_adapter_sha256']!r}, not the warm start's "
                          f"{adapter_hash!r}; Task 1.7 pairs come from the SFT checkpoint it continues")
    if type(s["seed"]) is not int or s["seed"] != cfg.seed:
        raise SampleError(f"{where}: seed {s['seed']!r}, this arm's is {cfg.seed}")
    if s["outcome"] not in OUTCOMES:
        raise SampleError(f"{where}: outcome must be one of {OUTCOMES}")
    if cfg.tier == 1:
        if s["gate_passed"] is not None:
            raise SampleError(f"{where}: tier 1 has no gate; gate_passed must be null")
        if s["question"] not in ("action", "orientation"):
            raise SampleError(f"{where}: question must be action or orientation")
        if s["question"] == "orientation" and not rec["undirected"]:
            raise SampleError(f"{where}: an orientation sample for a directed candidate")
        c = s["completion"]
        if not isinstance(c, str):
            raise SampleError(f"{where}: completion must be text")
        if distill.THINK_TAG in c:
            raise SampleError(f"{where}: {distill.THINK_TAG} in the completion (the decider runs thinking off)")
        gold = sft.action_letter(rec) if s["question"] == "action" else sft.orientation_letter(rec)
        got = distill.strict_letter(c, distill.n_options(s["question"]))
        if (got == gold) != (s["outcome"] == CORRECT):
            raise SampleError(f"{where}: outcome {s['outcome']!r} but the decider reads {got!r} and the gold "
                              f"letter is {gold!r}")
        return
    if not isinstance(s["gate_passed"], bool):
        raise SampleError(f"{where}: gate_passed must be true or false")
    if not isinstance(s["tools"], list) or not s["tools"]:
        raise SampleError(f"{where}: tools must be the non-empty list of tool schemas offered")
    if rec.get("task") == "explain" and s["outcome"] == UNDECIDED:
        raise SampleError(f"{where}: an Explain answer has no undecided outcome")
    if not all(isinstance(t, dict) and isinstance(t.get("function"), dict) for t in s["tools"]):
        raise SampleError(f"{where}: every offered tool must be a schema object with a 'function' object")
    names = [t["function"].get("name") for t in s["tools"]]
    want = registry_tool_names(rec.get("registry") or "review")  # as pilot/tier2_llm.py defaults it
    if sorted(map(str, names)) != sorted(want):
        raise SampleError(f"{where}: offered tools {names}, the record's registry {rec.get('registry')!r} offers "
                          f"{want} (STUDY.lock)")
    _check_tier2_messages(s["messages"], where,
                          P.EXPLAIN_MAX_CALLS if rec.get("task") == "explain" else P.REASON_MAX_CALLS)


def side(s: dict, tier: int) -> str | None:
    """``chosen``, ``rejected`` or None (neither): the selection rule (module docstring)."""
    if tier == 2 and not s["gate_passed"]:
        return REJECTED
    return {CORRECT: CHOSEN, WRONG: REJECTED, UNDECIDED: None}[s["outcome"]]


def _item_key(s: dict) -> str:
    return f"{s['item_id']}#{s['question']}" if "question" in s else s["item_id"]


def _tools_key(s: dict) -> str:
    return json.dumps(s["tools"], sort_keys=True)


def _content(s: dict) -> str:
    """A completion's identity: what the chat template renders of it. Tier 1: the text
    without edge whitespace. Tier 2: the offered tools and the turns with tool-call ids
    (``tool_calls[].id``, ``tool_call_id``) dropped and assistant contents stripped at
    the edges -- the same episode under other call ids is the same completion."""
    if "completion" in s:
        return s["completion"].strip()
    turns = []
    for m in s["messages"]:
        m = {k: v for k, v in m.items() if k != "tool_call_id"}
        if m["role"] == "assistant":
            m["content"] = (m.get("content") or "").strip()
            if m.get("tool_calls"):
                m["tool_calls"] = [{k: v for k, v in tc.items() if k != "id"} if isinstance(tc, dict) else tc
                                   for tc in m["tool_calls"]]
        turns.append(m)
    return json.dumps({"tools": s["tools"], "messages": turns}, sort_keys=True)


def select_pairs(samples: list[dict], records: dict[str, dict], cfg: TrainConfig,
                 adapter_hash: str) -> tuple[list[tuple[dict, dict]], dict]:
    """Validate the whole file, then pair (module docstring). Returns ([(chosen, rejected)], report)."""
    seen = set()
    groups: dict[str, dict] = {}
    for n, s in enumerate(samples, 1):
        where = f"sample {n}"
        rec = records.get(s.get("item_id")) if isinstance(s, dict) and isinstance(s.get("item_id"), str) else None
        check_sample(s, cfg, adapter_hash, rec, where)
        key = (_item_key(s), s["sample"])
        if key in seen:
            raise SampleError(f"{where}: {key} sampled twice")
        seen.add(key)
        g = groups.setdefault(_item_key(s), {CHOSEN: {}, REJECTED: {}, "tools": None})
        if cfg.tier == 2:
            if g["tools"] is None:
                g["tools"] = _tools_key(s)
            elif g["tools"] != _tools_key(s):
                raise SampleError(f"{where}: {_item_key(s)} offered other tools than its earlier samples; all "
                                  "samples of one item share one prompt")
    rep = {"samples": len(samples), "chosen": 0, "rejected": 0, "items": len(groups), "items_with_pair": 0,
           "pairs": 0, "dropped": {"undecided": 0, "duplicate": 0, "unpaired": 0},
           "items_without_pair": {"no_chosen": 0, "no_rejected": 0}}
    for s in samples:
        g = groups[_item_key(s)]
        which = side(s, cfg.tier)
        if which is None:
            rep["dropped"]["undecided"] += 1
            continue
        rep[which] += 1
        c = _content(s)
        other = REJECTED if which == CHOSEN else CHOSEN
        if c in g[other]:
            raise SampleError(f"{_item_key(s)}: one completion is both chosen and rejected")
        if c in g[which]:
            rep["dropped"]["duplicate"] += 1
        else:
            g[which][c] = s
    pairs = []
    for key in sorted(groups):
        g = groups[key]
        if not g[CHOSEN] or not g[REJECTED]:
            rep["items_without_pair"]["no_chosen" if not g[CHOSEN] else "no_rejected"] += 1
            rep["dropped"]["unpaired"] += len(g[CHOSEN]) + len(g[REJECTED])
            continue
        rng = random.Random(f"dpo-pairs:{cfg.seed}:{key}")
        ch, rj = sorted(g[CHOSEN]), sorted(g[REJECTED])
        rng.shuffle(ch)
        rng.shuffle(rj)
        k = min(len(ch), len(rj))
        pairs += [(g[CHOSEN][a], g[REJECTED][b]) for a, b in zip(ch[:k], rj[:k])]
        rep["items_with_pair"] += 1
        rep["dropped"]["unpaired"] += len(ch) + len(rj) - 2 * k
    rep["pairs"] = len(pairs)
    if not pairs:
        raise SampleError(f"no preference pair survives the selection rule ({rep})")
    return pairs, rep


def conversation(s: dict, rec: dict, explain_prompt: str | None) -> L.Conversation:
    if s["tier"] == 1:
        msgs = sft.decide_messages(rec, s["question"]) + [{"role": "assistant", "content": s["completion"]}]
        return L.Conversation(f"{_item_key(s)}#s{s['sample']}", tuple(msgs), template_kwargs=dict(THINKING_OFF))
    c = distill.tier2_conversation(s, rec, "answer", explain_prompt)  # answer variant: thinking off
    return L.Conversation(f"{s['item_id']}#s{s['sample']}", c.messages, tools=c.tools,
                          template_kwargs=dict(c.template_kwargs))


def build(cfg: TrainConfig, explain_prompt: str | None = None,
          read_hashes: dict | None = None) -> tuple[list[PreferencePair], dict]:
    """(pairs, data report); raises before any model work. ``read_hashes`` receives the
    sha256 of every file parsed (train data, samples)."""
    if cfg.technique != "dpo":
        raise ConfigError(f"dpo.py runs dpo configs, not {cfg.technique}")
    hashes = {} if read_hashes is None else read_hashes
    recs = sft.read_records(cfg, hashes)
    if cfg.tier == 1:
        recs = [r for r in recs if sft.check_tier1_record(r)]
    records = {r["id"]: r for r in recs}
    warm = L.check_warm_start(cfg, hashes)
    raw_pairs, rep = select_pairs(read_samples(cfg.preference_samples, hashes), records, cfg, warm.adapter_sha256)
    sha = hashes[L.hash_key(cfg.preference_samples)]
    rep["sampling"] = read_sampling_record(cfg.preference_samples, sha, warm.adapter_sha256, cfg)
    rep["sampling_ledger"] = sampling_charge(cfg, warm.adapter_sha256, cfg.preference_samples, sha)
    left = cfg.cap_gpu_hours - cfg.warm_start_gpu_hours - rep["sampling_ledger"]["gpu_hours"]
    if left <= 0:
        raise SampleError(f"the arm's cap {cfg.cap_gpu_hours} GPU-h less the warm start "
                          f"{cfg.warm_start_gpu_hours} and all sampling {rep['sampling_ledger']['gpu_hours']} leaves "
                          f"{left} GPU-h: no DPO step fits")
    pairs = [PreferencePair(_item_key(c), conversation(c, records[c["item_id"]], explain_prompt),
                            conversation(r, records[r["item_id"]], explain_prompt)) for c, r in raw_pairs]
    rep["reference"] = "the frozen warm start; log-probabilities precomputed before step 1 inside the run's budget"
    return pairs, rep


# --- the loss --------------------------------------------------------------------------

def sequence_logprobs(model, batch: dict):
    """Per row: the sum of log p(token) over the target tokens (labels != -100), next-token shifted."""
    torch = L.torch
    logits = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).logits[:, :-1].float()
    labels = batch["labels"][:, 1:]
    mask = labels != L.IGNORE_INDEX
    lp = torch.log_softmax(logits, dim=-1).gather(-1, labels.clamp(min=0).unsqueeze(-1)).squeeze(-1)
    return (lp * mask).sum(-1)


def dpo_loss(pi_c, pi_r, ref_c, ref_r, beta: float):
    """Standard (sigmoid) DPO, the mean over the batch."""
    torch = L.torch
    return -torch.nn.functional.logsigmoid(beta * ((pi_c - ref_c) - (pi_r - ref_r))).mean()


def dpo_step(model, tokenizer, pairs: Sequence[PreferencePair], cfg: TrainConfig) -> Callable[[int], float]:
    """``make_step`` for ``loop.run``: reference log-probabilities first (the policy as
    loaded is the warm start), then one AdamW step per batch of ``cfg.batch`` pairs."""
    L.require_torch()
    torch = L.torch
    enc = [(L.encode(tokenizer, p.chosen), L.encode(tokenizer, p.rejected)) for p in pairs]
    for p, (c, r) in zip(pairs, enc):
        if c.input_ids == r.input_ids:
            raise ValueError(f"{p.item_id}: chosen and rejected encode to the same tokens")
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    if pad_id is None:
        raise ValueError("tokenizer has neither a pad nor an eos token")
    device = next(model.parameters()).device

    def to(batch):
        return {k: v.to(device) for k, v in batch.items()}

    model.eval()
    with torch.no_grad():
        ref = torch.stack([sequence_logprobs(model, to(L.collate([c, r], pad_id))).cpu() for c, r in enc])
    order = L.batch_order(len(enc), cfg.batch, cfg.seed)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=cfg.lr)

    def step(n: int) -> float:
        idx = next(order)
        batch = to(L.collate([enc[i][0] for i in idx] + [enc[i][1] for i in idx], pad_id))
        model.train()
        lp = sequence_logprobs(model, batch)
        k = len(idx)
        r = ref[idx].to(device)
        loss = dpo_loss(lp[:k], lp[k:], r[:, 0], r[:, 1], cfg.dpo_beta)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"step {n}: non-finite loss {loss.item()}")
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
        return float(loss.detach())

    return step


def main(argv=None, **inject) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--explain-prompt", help="the filled explain-v2 prompt (tier 2 with Explain tasks)")
    ap.add_argument("--run-id")
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    if a.explain_prompt:
        check_input_path(a.explain_prompt, "the explain prompt")
    explain = Path(a.explain_prompt).read_text(encoding="utf-8") if a.explain_prompt else None
    hashes: dict = {}
    pairs, rep = build(cfg, explain, read_hashes=hashes)
    inject.setdefault("make_step", dpo_step)  # tests wrap dpo_step
    res = L.run(cfg, a.out, pairs, run_id=a.run_id, prompt_text=distill.prompt_text(cfg, explain),
                data_report=rep, read_hashes=hashes, pre_charged_gpu_hours=float(rep["sampling_ledger"]["gpu_hours"]),
                **inject)
    print(f"{rep['pairs']} pairs from {rep['items_with_pair']} of {rep['items']} items; {res.steps} steps, "
          f"stopped by {res.stopped_by}; manifest {res.manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
