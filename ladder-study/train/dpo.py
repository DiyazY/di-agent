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
``first_token``           tier 1: the first generated token decoded alone, special tokens kept
                          (``rollout.first_token_text``): what the evaluation decider reads its
                          letter from (``tier1_llm.letter_probs``). The completion must start
                          with it, or be empty with a stop token (no letter) as first token
                          (``check_first_token``: what ``sample.py`` rows always are); tier 2:
                          absent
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
``gate_passed``           tier 2: the gate's verdict (bool); tier 1: null (no labelgen gate: D-18's
                          gate step, a readable letter, is read from ``completion``)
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
record's registry's or differing between samples of one item, a tier-1 ``outcome`` other
than the decider's reading of the sample (``rollout.tier1_outcome`` on its ``first_token``:
correct, wrong and undecided all recomputed, so the selection never trusts the file's
label), an Explain ``undecided``, or a tier-2 episode that is both chosen and rejected.

Selection (per sample). Tier 2: chosen = gate passed and correct; rejected = gate failed
(whatever the outcome) or wrong; a gate-passed undecided sample is neither and is
dropped. Tier 1 follows decision D-18 (2026-12-28): "tier 1 uses the frozen +1/−1/−0.3
reward with the gate step read as 'a parseable decision letter' (unparseable → −1) [...]
Same reading for tier-1 DPO pairs (Task 1.7) and tier-1 distillation rejection (Task
1.6)." So, mirroring tier 2: chosen = a readable letter (``distill.token_letter`` of the
``first_token``, the evaluation decider's reading) that is correct; rejected = no readable
letter (an empty or prose completion, a stop or whitespace first token; its ``outcome`` is
``undecided``) or wrong; a readable undecided sample (the action question's ``C``, defer)
is neither and is dropped. Within an (item, question), samples with the same completion
count once per side (the rest are ``duplicate``); a completion's identity is what the
template renders of it (``_content``: tier 1 the text stripped at the edges; tier 2 the
tools and the turns without tool-call ids, assistant contents stripped at the edges), so
one episode under other call ids is one completion. A tier-2 episode on both sides
refuses the file before any model work. At tier 1 one rendering can honestly land on
both sides, because the letter is read from the first token and the identity strips the
edges ("A" readable and correct, "\nA" with first token "\n" unreadable): such a
completion is dropped from both sides (``ambiguous``; it would make a pair of identical
sequences), never trained on. At tier 1 the side must also be decided by what is
trained: DPO trains the completion as the chat template renders it, and Qwen3's trims it
("\nA", first token "\n" and rejected, trains as "A"). A sample whose rendered target's
first token (``rendered_letter``: ``loop.encode_turns``, as the loss encodes it) reads
another letter than its ``first_token`` is dropped (``render_mismatch``; dropped, not
refused, so honest sampler files still load). ``main`` always runs this check with the
student's tokenizer; counts: samples = chosen + rejected + undecided + render_mismatch. ``dpo_step`` still refuses a pair whose sides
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
<h>``, h > 0, refused while that attempt's pid is alive on its host -- nothing is guessed,
and every attempt stays charged), requires exactly one finished attempt naming this samples file with
these bytes, and charges the SUM of every ended attempt's GPU-hours to the run's budget
before step 1 (``loop.run(pre_charged_gpu_hours=…)``): the DPO run gets cap − warm start −
all sampling, and is refused before any model work when that is <= 0. The finished attempt's
id and GPU-hours must equal the sampling record's. Every read-check-append holds an exclusive
``flock``; a malformed ledger line refuses the arm until the ledger is repaired by hand.
Threat model: an honest operator's mistakes (a crash, a rerun, another samples path, a copied
run directory -- ``loop.check_warm_start`` refuses that), not a forger editing files.

The samples file also has the sampler's record, ``<samples>.sampling.json``
(``sampling_record_path``): ``status`` finished, ``samples_sha256``,
``source_adapter_sha256``, ``seed``, ``tier``, ``gpu_hours``, ``gate_pinned`` (tier 2:
must be true -- the gate is frozen at the pinned release; tier 1: null, no gate) and the
generation settings; it must match the bytes read and goes into the manifest's
``data.sampling`` with the ledger's totals. At tier 2 the manifest also records
``data.gate_pinned: true``, as ``sft.py`` and ``grpo.py`` do (``train/score_checkpoint.py``
reads it; a tier-2 DPO run without it is not confirmatory).

Prompts are rebuilt from the record by the evaluation's own code, as in ``distill.py``.
Loss: standard (sigmoid) DPO, ``-log σ(β·((π_c − ρ_c) − (π_r − ρ_r)))``, with π / ρ the
policy's / reference's log-probabilities summed over the completion's tokens only
(every assistant turn, as ``loop.encode_turns`` labels them for SFT: a multi-turn
completion's log-probability is the sum over its turns' examples). The reference is the frozen
warm start: its log-probabilities are computed once, before step 1, by the policy as
loaded (it *is* the SFT checkpoint then), inside the run's budget clock -- so the
precomputation is charged to the cap. At step 1 policy = reference and the loss is log 2.
"""

from __future__ import annotations

import argparse
import contextlib
import fcntl
import json
import math
import os
import random
import socket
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

SAMPLE_KEYS_1 = {"item_id", "tier", "question", "sample", "completion", "first_token", "gate_passed", "outcome",
                 "source_adapter_sha256", "seed"}
SAMPLE_KEYS_2 = {"item_id", "tier", "sample", "messages", "tools", "gate_passed", "outcome",
                 "source_adapter_sha256", "seed"}
CORRECT, WRONG, UNDECIDED = "correct", "wrong", "undecided"
OUTCOMES = (CORRECT, WRONG, UNDECIDED)
CHOSEN, REJECTED = "chosen", "rejected"
THINKING_OFF = {"enable_thinking": False}
# The tools a tier-2 episode is offered: the record's toolserver registry's, pinned in
# STUDY.lock by name -- one shared definition with distillation (``distill.registry_tool_names``).
REGISTRY_TOOLS = distill.REGISTRY_TOOLS


def registry_tool_names(registry, lock_path=None) -> list[str]:
    """The tool names STUDY.lock pins for a toolserver registry (``distill.registry_tool_names``,
    refusing with ``SampleError``)."""
    return distill.registry_tool_names(registry, lock_path, err=SampleError)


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
                     "gate_pinned", "attempt")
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


def _corrupt(path, n, why) -> SampleError:
    return SampleError(f"{path}:{n}: {why}. The sampling ledger is corrupt (an interrupted write?); nothing is "
                       "skipped automatically: repair it by hand from the sampling records (<samples>.sampling.json, "
                       "which carry each finished attempt's id and GPU-hours) and the samplers' output")


def read_ledger(cfg: TrainConfig, adapter_hash: str) -> dict:
    """This arm's attempts: {attempt id: {"started": entry, "ended": entry | None}}. Any
    malformed line refuses the whole ledger (``_corrupt``)."""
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
            raise _corrupt(path, n, f"not JSON ({err})") from err
        if not isinstance(e, dict) or e.get("event") not in ("started", "ended") or not isinstance(e.get("attempt"), str):
            raise _corrupt(path, n, "a ledger line is a started or ended event of an attempt")
        if e.get("arm") != key:
            continue
        a = out.setdefault(e["attempt"], {"started": None, "ended": None})
        if a[e["event"]] is not None:
            raise _corrupt(path, n, f"attempt {e['attempt']} {e['event']} twice")
        if e["event"] == "ended":
            if a["started"] is None:
                raise _corrupt(path, n, f"attempt {e['attempt']} ended before it started")
            if e.get("status") not in ("finished", "failed"):
                raise _corrupt(path, n, "an ended attempt is finished or failed")
            try:
                _hours(e.get("gpu_hours"), f"{path}:{n}")
            except SampleError as err:
                raise _corrupt(path, n, str(err)) from err
        a[e["event"]] = e
    return out


@contextlib.contextmanager
def _locked(cfg: TrainConfig):
    """An exclusive lock (``fcntl.flock`` on ``<ledger>.lock``) around every read-check-append,
    so two samplers cannot both see an empty arm and both start. Not re-entrant."""
    with open(ledger_path(cfg).with_name(LEDGER_NAME + ".lock"), "a") as f:
        fcntl.flock(f.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(f.fileno(), fcntl.LOCK_UN)


def _append(cfg: TrainConfig, entry: dict) -> None:
    with open(ledger_path(cfg), "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, sort_keys=True) + "\n")
        f.flush()
        os.fsync(f.fileno())


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _open_message(cfg: TrainConfig, open_ids) -> str:
    return (f"{ledger_path(cfg)}: sampling attempt(s) {sorted(open_ids)} started and never ended (a crash that "
            "wrote nothing); their GPU-hours are this arm's. Record each one's hours, once its process is gone, with "
            "`train/sample.py --config <cfg> --record-lost-attempt <id> --gpu-hours <h>` (h > 0: the wall hours it "
            "held the GPU); every attempt stays charged")


def begin_sampling(cfg: TrainConfig, adapter_hash: str, samples_path) -> str:
    """The sampler's ``started`` event (with its pid and host); refuses an arm with an
    unended or a finished attempt."""
    with _locked(cfg):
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
                      "samples": str(Path(samples_path).resolve()), "at": _now(), "pid": os.getpid(),
                      "host": socket.gethostname()})
    return attempt


def _ended(cfg, adapter_hash, attempt, status, gpu_hours, samples_path=None, samples_sha256=None, note=None) -> dict:
    entry = {"event": "ended", "attempt": attempt, "arm": arm_key(cfg, adapter_hash), "status": status,
             "gpu_hours": _hours(gpu_hours, "ended attempt"), "at": _now()}
    if status == "finished":
        entry.update(samples=str(Path(samples_path).resolve()), samples_sha256=samples_sha256)
    if note:
        entry["note"] = note
    return entry


def end_sampling(cfg: TrainConfig, adapter_hash: str, attempt: str, status: str, gpu_hours: float,
                 samples_path=None, samples_sha256: str | None = None, note: str | None = None) -> None:
    with _locked(cfg):
        a = read_ledger(cfg, adapter_hash).get(attempt)
        if a is None or a["ended"] is not None:
            raise SampleError(f"{ledger_path(cfg)}: {attempt} is not an unended attempt of this arm")
        _append(cfg, _ended(cfg, adapter_hash, attempt, status, gpu_hours, samples_path, samples_sha256, note))


def _alive(pid) -> bool:
    try:
        os.kill(int(pid), 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def record_lost_attempt(cfg: TrainConfig, adapter_hash: str, attempt: str, gpu_hours: float) -> None:
    """The user's record of an attempt that never ended: failed, with the hours they give
    (> 0). Refused while its process is alive on this host, and for an attempt that ended."""
    if isinstance(gpu_hours, bool) or not isinstance(gpu_hours, (int, float)) or not math.isfinite(gpu_hours) \
            or gpu_hours <= 0:
        raise SampleError(f"a lost attempt's gpu_hours must be a finite number > 0 (the hours it held the GPU), got "
                          f"{gpu_hours!r}")
    with _locked(cfg):
        attempts = read_ledger(cfg, adapter_hash)
        if attempt not in attempts or attempts[attempt]["ended"] is not None:
            raise SampleError(f"{ledger_path(cfg)}: {attempt} is not an unended attempt of this arm")
        st = attempts[attempt]["started"]
        if st.get("host") == socket.gethostname() and st.get("pid") is not None and _alive(st["pid"]):
            raise SampleError(f"{ledger_path(cfg)}: attempt {attempt} is still running (pid {st['pid']} on "
                              f"{st['host']}); it is not lost")
        _append(cfg, _ended(cfg, adapter_hash, attempt, "failed", gpu_hours,
                            note="recorded by the user (lost attempt)"))


def sampling_charge(cfg: TrainConfig, adapter_hash: str, samples_path, samples_sha256: str, record: dict) -> dict:
    """What DPO charges for this arm's sampling (module docstring), cross-checked with the
    sampler's ``record`` (``read_sampling_record``): the finished attempt's id and GPU-hours
    must be the record's. Raises ``SampleError``."""
    with _locked(cfg):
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
    if (record.get("attempt"), record.get("gpu_hours")) != (fin["attempt"], fin["gpu_hours"]):
        raise SampleError(f"the sampling record says attempt {record.get('attempt')} spent {record.get('gpu_hours')} "
                          f"GPU-h, the ledger's finished attempt is {fin['attempt']} with {fin['gpu_hours']} GPU-h; "
                          "they must agree")
    hours = sum(a["ended"]["gpu_hours"] for a in attempts.values())
    return {"attempts": len(attempts), "failed": len(attempts) - 1, "gpu_hours": hours,
            "finished_attempt": fin["attempt"], "finished_gpu_hours": fin["gpu_hours"]}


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


def _tool_call_ok(tc) -> bool:
    if not isinstance(tc, dict) or not set(tc) <= {"id", "type", "function"}:
        return False
    if "id" in tc and not isinstance(tc["id"], str):
        return False
    if "type" in tc and tc["type"] != "function":
        return False
    fn = tc.get("function")
    return (isinstance(fn, dict) and set(fn) <= {"name", "arguments"} and isinstance(fn.get("name"), str)
            and bool(fn["name"]) and isinstance(fn.get("arguments", "{}"), str))


def _json_object(text: str) -> bool:
    try:
        return isinstance(json.loads(text), dict)
    except (json.JSONDecodeError, ValueError):
        return False


def _check_tier2_messages(msgs, where: str, max_calls: int) -> None:
    """The episode exactly as ``pilot/tier2_llm.run_episode`` builds it (module docstring),
    walked as the loop runs: an assistant turn either answers (and ends the episode) or makes
    a non-empty list of well-formed tool calls, each answered in order by one tool turn with
    its call id; a call within the budget is answered by the server (a JSON object line, never
    the loop's over-budget error), a call past it by that error; when the real calls reach the
    budget the next turn is the loop's fixed user turn, then one assistant turn that answers
    or calls again (each call answered by the error, and the episode ends)."""
    if not isinstance(msgs, list) or not msgs:
        raise SampleError(f"{where}: messages must be a non-empty list")
    calls, budget_turn, i = 0, False, 0
    while i < len(msgs):
        m, w = msgs[i], f"{where}: messages[{i}]"
        if not isinstance(m, dict) or m.get("role") not in ("assistant", "tool", "user"):
            raise SampleError(f"{w}: only assistant, tool and the budget's user turn follow the system and user message")
        if isinstance(m.get("content"), str) and distill.THINK_TAG in m["content"]:
            raise SampleError(f"{w}: {distill.THINK_TAG} in content")
        if m["role"] == "user":
            if set(m) != {"role", "content"} or m["content"] != P.NO_MORE_CALLS:
                raise SampleError(f"{w}: the only user turn is the loop's {P.NO_MORE_CALLS!r}")
            raise SampleError(f"{w}: {P.NO_MORE_CALLS!r} comes only when the calls reach the budget of {max_calls}")
        if m["role"] == "tool":
            raise SampleError(f"{w}: a tool turn answers a call of the assistant turn before it")
        if not set(m) <= {"role", "content", "tool_calls"} or not isinstance(m.get("content", ""), str):
            raise SampleError(f"{w}: an assistant turn is {{role, content, tool_calls?}} (no reasoning fields)")
        if "tool_calls" not in m:
            if i != len(msgs) - 1:
                raise SampleError(f"{w}: an answer (no tool calls) ends the episode")
            return
        tcs = m["tool_calls"]
        if not isinstance(tcs, list) or not tcs or not all(_tool_call_ok(tc) for tc in tcs):
            raise SampleError(f"{w}: tool_calls must be a non-empty list of {{id, type: function, function: {{name, "
                              "arguments}}}} calls")
        answers = msgs[i + 1:i + 1 + len(tcs)]
        if len(answers) != len(tcs):
            raise SampleError(f"{w}: {len(tcs)} tool calls, {len(answers)} answers follow")
        for k, (tc, t) in enumerate(zip(tcs, answers)):
            wt = f"{where}: messages[{i + 1 + k}]"
            if not isinstance(t, dict) or t.get("role") != "tool" or set(t) != {"role", "content", "tool_call_id"} \
                    or not isinstance(t["content"], str):
                raise SampleError(f"{wt}: a tool turn is {{role, content, tool_call_id}} answering call {k}")
            if t["tool_call_id"] != tc.get("id", ""):
                raise SampleError(f"{wt}: answers call id {t['tool_call_id']!r}, the call is {tc.get('id', '')!r}")
            if calls < max_calls and not budget_turn:
                calls += 1
                if t["content"] == OVER_BUDGET or not _json_object(t["content"]):
                    raise SampleError(f"{wt}: within the budget a call is answered by the server (one JSON object)")
            elif t["content"] != OVER_BUDGET:
                raise SampleError(f"{wt}: past the budget of {max_calls} calls a call is answered {OVER_BUDGET}")
            if distill.THINK_TAG in t["content"]:
                raise SampleError(f"{wt}: {distill.THINK_TAG} in content")
        i += 1 + len(tcs)
        if budget_turn:
            if i != len(msgs):
                raise SampleError(f"{where}: calling tools again after {P.NO_MORE_CALLS!r} ends the episode")
            return
        if i == len(msgs):
            raise SampleError(f"{where}: the episode ends in tool results; the loop always asks the model again")
        if calls >= max_calls:
            nxt = msgs[i]
            if not (isinstance(nxt, dict) and set(nxt) == {"role", "content"} and nxt.get("role") == "user"
                    and nxt.get("content") == P.NO_MORE_CALLS):
                raise SampleError(f"{where}: messages[{i}]: the calls reached the budget of {max_calls}; the loop's "
                                  f"{P.NO_MORE_CALLS!r} turn comes next")
            budget_turn = True
            i += 1
            if i == len(msgs) or not isinstance(msgs[i], dict) or msgs[i].get("role") != "assistant":
                raise SampleError(f"{where}: one assistant turn follows {P.NO_MORE_CALLS!r}")
    raise SampleError(f"{where}: the episode must end in an assistant turn")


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
        if not isinstance(s["first_token"], str):
            raise SampleError(f"{where}: first_token must be the first generated token's text")
        check_first_token(c, s["first_token"], where)
        import rollout as RO  # noqa: E402  (rollout imports this module)
        want = RO.tier1_outcome(rec, s["question"], c, s["first_token"])
        if s["outcome"] != want:
            raise SampleError(f"{where}: outcome {s['outcome']!r}, but the decider reads "
                              f"{RO.tier1_letter(s['question'], c, s['first_token'])!r} from the first token "
                              f"{s['first_token']!r}: {want!r}")
        return
    if not isinstance(s["gate_passed"], bool):
        raise SampleError(f"{where}: gate_passed must be true or false")
    if not isinstance(s["tools"], list) or not s["tools"]:
        raise SampleError(f"{where}: tools must be the non-empty list of tool schemas offered")
    if rec.get("task") == "explain" and s["outcome"] == UNDECIDED:
        raise SampleError(f"{where}: an Explain answer has no undecided outcome")
    distill.check_offered_tools(s["tools"], rec, where, SampleError)  # the record's registry's (STUDY.lock)
    _check_tier2_messages(s["messages"], where,
                          P.EXPLAIN_MAX_CALLS if rec.get("task") == "explain" else P.REASON_MAX_CALLS)


REPLACEMENT_CHAR = "\ufffd"


def check_first_token(completion: str, first: str, where: str) -> None:
    """``first_token`` is the start of ``completion`` (module docstring, ``first_token``).
    An honest sampler row always is: ``rollout.HfPolicy.generate`` returns the decoded
    generated tokens without a final stop token as the text, and ``first_token_text`` the
    first generated token decoded alone, so the text starts with that token's text -- or,
    when the first token is the stop token, the text is empty and the token is the stop
    token's own text (no letter). One more honest case: a first token ending inside a
    multi-byte character decodes alone with a replacement character, so only its text
    before that character must start the completion (such a token has no letter). Anything
    else is a forged pairing (first token "A", completion "B") and refuses the file."""
    if completion == "":
        if not first or distill.token_letter(first, 3) is not None:
            raise SampleError(f"{where}: an empty completion's first token is a stop token (no letter), got "
                              f"{first!r}")
        return
    prefix = first.split(REPLACEMENT_CHAR)[0] if REPLACEMENT_CHAR in first else first
    if not first or not completion.startswith(prefix):
        raise SampleError(f"{where}: first_token {first!r} does not start the completion {completion[:40]!r}")


def rendered_letter(s: dict, rec: dict, tokenizer) -> str | None:
    """The letter the decider would read from the first token of what DPO trains for this
    sample: the first target token of ``conversation``'s encoding (``loop.encode_turns``,
    as ``dpo_step`` takes the log-probabilities). The template may rewrite the completion
    (Qwen3 trims it: "\nA" is trained as "A")."""
    ex = L.encode_turns(tokenizer, conversation(s, rec, None))[0]
    target = [t for t, lab in zip(ex.input_ids, ex.labels) if lab != L.IGNORE_INDEX]
    first = tokenizer.decode([target[0]], skip_special_tokens=False) if target else ""
    return distill.token_letter(first, distill.n_options(s["question"]))


def readable(s: dict) -> bool:
    """D-18's tier-1 gate step: the sample has a decision letter as the evaluation decider
    reads it, from its first generated token (``distill.token_letter``)."""
    return distill.token_letter(s["first_token"], distill.n_options(s["question"])) is not None


def side(s: dict, tier: int) -> str | None:
    """``chosen``, ``rejected`` or None (neither): the selection rule (module docstring).
    The gate step decides first: tier 2 the gate's verdict, tier 1 a readable letter (D-18)."""
    if tier == 2 and not s["gate_passed"]:
        return REJECTED
    if tier == 1 and not readable(s):
        return REJECTED
    return {CORRECT: CHOSEN, WRONG: REJECTED, UNDECIDED: None}[s["outcome"]]


def _item_key(s: dict) -> str:
    return f"{s['item_id']}#{s['question']}" if "question" in s else s["item_id"]


def _tools_key(s: dict) -> str:
    return distill.tools_key(s["tools"])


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
                 adapter_hash: str, tokenizer=None) -> tuple[list[tuple[dict, dict]], dict]:
    """Validate the whole file, then pair (module docstring). Returns ([(chosen, rejected)], report).
    ``tokenizer`` (tier 1): the student's, for the rendered-target check (``render_mismatch``);
    ``build`` passes it whenever it trains (``main`` always does at tier 1)."""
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
    if cfg.tier == 1:
        rep["dropped"]["ambiguous"] = 0
        rep["dropped"]["render_mismatch"] = 0
        rep["render_check"] = tokenizer is not None
    seen_n: dict = {}
    for s in samples:
        g = groups[_item_key(s)]
        if cfg.tier == 1 and tokenizer is not None:
            rec = records[s["item_id"]]
            if rendered_letter(s, rec, tokenizer) != distill.token_letter(s["first_token"],
                                                                          distill.n_options(s["question"])):
                rep["dropped"]["render_mismatch"] += 1  # its side would be decided by what is not trained
                continue
        which = side(s, cfg.tier)
        if which is None:
            rep["dropped"]["undecided"] += 1
            continue
        rep[which] += 1
        c = _content(s)
        other = REJECTED if which == CHOSEN else CHOSEN
        if cfg.tier == 2 and c in g[other]:
            raise SampleError(f"{_item_key(s)}: one completion is both chosen and rejected")
        n = seen_n.setdefault((_item_key(s), which, c), 0)
        seen_n[(_item_key(s), which, c)] = n + 1
        if c not in g[which]:
            g[which][c] = s
    for (key, which, c), n in seen_n.items():
        g = groups[key]
        other = REJECTED if which == CHOSEN else CHOSEN
        if c in g[other] or (key, other, c) in seen_n:  # tier 1 only (tier 2 refused above)
            rep["dropped"]["ambiguous"] += n  # module docstring: one rendering on both sides
            g[which].pop(c, None)
        else:
            rep["dropped"]["duplicate"] += n - 1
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
          read_hashes: dict | None = None, tokenizer=None) -> tuple[list[PreferencePair], dict]:
    """(pairs, data report); raises before any model work. ``read_hashes`` receives the
    sha256 of every file parsed (train data, samples). ``tokenizer``: the student's, for the
    tier-1 rendered-target check (``main`` passes the injected one or ``loop.load_tokenizer``;
    without it the check is not run and ``data.render_check`` is false)."""
    if cfg.technique != "dpo":
        raise ConfigError(f"dpo.py runs dpo configs, not {cfg.technique}")
    hashes = {} if read_hashes is None else read_hashes
    recs = sft.read_records(cfg, hashes)
    if cfg.tier == 1:
        recs = [r for r in recs if sft.check_tier1_record(r)]
    records = {r["id"]: r for r in recs}
    warm = L.check_warm_start(cfg, hashes)
    samples = read_samples(cfg.preference_samples, hashes)
    select_pairs(samples, records, cfg, warm.adapter_sha256)  # the file's refusals first, before any tokenizer use
    sha = hashes[L.hash_key(cfg.preference_samples)]
    sampling = read_sampling_record(cfg.preference_samples, sha, warm.adapter_sha256, cfg)
    ledger = sampling_charge(cfg, warm.adapter_sha256, cfg.preference_samples, sha, sampling)
    left = cfg.cap_gpu_hours - cfg.warm_start_gpu_hours - ledger["gpu_hours"]
    if left <= 0:
        raise SampleError(f"the arm's cap {cfg.cap_gpu_hours} GPU-h less the warm start "
                          f"{cfg.warm_start_gpu_hours} and all sampling {ledger['gpu_hours']} leaves "
                          f"{left} GPU-h: no DPO step fits")
    raw_pairs, rep = select_pairs(samples, records, cfg, warm.adapter_sha256, tokenizer)
    rep["sampling"], rep["sampling_ledger"] = sampling, ledger
    if cfg.tier == 2:  # read_sampling_record refused anything but true: recorded as sft/grpo record theirs
        rep["gate_pinned"] = sampling["gate_pinned"]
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


def side_logprobs(model, sides: Sequence[tuple], pad_id: int, to):
    """Per side (a completion's examples, one per assistant turn, ``loop.encode_turns``):
    the sum of its examples' target-token log-probabilities, all rows in one forward pass."""
    torch = L.torch
    rows = [ex for side in sides for ex in side]
    owner = torch.tensor([j for j, side in enumerate(sides) for _ in side])
    lp = sequence_logprobs(model, to(L.collate(rows, pad_id)))
    return torch.zeros(len(sides), dtype=lp.dtype, device=lp.device).index_add(0, owner.to(lp.device), lp)


def dpo_step(model, tokenizer, pairs: Sequence[PreferencePair], cfg: TrainConfig) -> Callable[[int], float]:
    """``make_step`` for ``loop.run``: reference log-probabilities first (the policy as
    loaded is the warm start), then one AdamW step per batch of ``cfg.batch`` pairs. A
    completion's log-probability is the sum over its assistant turns' examples
    (``loop.encode_turns``: each turn in the context inference renders for it)."""
    L.require_torch()
    torch = L.torch
    enc = [(L.encode_turns(tokenizer, p.chosen), L.encode_turns(tokenizer, p.rejected)) for p in pairs]
    for p, (c, r) in zip(pairs, enc):
        if [e.input_ids for e in c] == [e.input_ids for e in r]:
            raise ValueError(f"{p.item_id}: chosen and rejected encode to the same tokens")
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    if pad_id is None:
        raise ValueError("tokenizer has neither a pad nor an eos token")
    device = next(model.parameters()).device

    def to(batch):
        return {k: v.to(device) for k, v in batch.items()}

    model.eval()
    with torch.no_grad():
        ref = torch.stack([side_logprobs(model, [c, r], pad_id, to).cpu() for c, r in enc])
    order = L.batch_order(len(enc), cfg.batch, cfg.seed)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=cfg.lr)

    def step(n: int) -> float:
        idx = next(order)
        model.train()
        lp = side_logprobs(model, [enc[i][0] for i in idx] + [enc[i][1] for i in idx], pad_id, to)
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
    tok = inject.get("tokenizer")
    if cfg.tier == 1 and tok is None:
        tok = L.load_tokenizer(cfg)  # the pinned student's, as loop.run loads it: sides decided by what is trained
    pairs, rep = build(cfg, explain, read_hashes=hashes, tokenizer=tok)
    inject.setdefault("make_step", dpo_step)  # tests wrap dpo_step
    res = L.run(cfg, a.out, pairs, run_id=a.run_id, prompt_text=distill.prompt_text(cfg, explain),
                data_report=rep, read_hashes=hashes, pre_charged_gpu_hours=float(rep["sampling_ledger"]["gpu_hours"]),
                **inject)
    print(f"{rep['pairs']} pairs from {rep['items_with_pair']} of {rep['items']} items; {res.steps} steps, "
          f"stopped by {res.stopped_by}; manifest {res.manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
