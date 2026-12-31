"""Tier-1 edge latency and memory harness (backlog P-03): median latency per decision and peak resident memory
of one tier-1 arm on one machine.

    # classical arm: a saved Task 1.1 run (train/classical.py), raw or temperature variant
    python ladder-study/deploy/tier1-latency/latency.py classical --run-dir <results/stage1/classical/<run>> \
        --items <split>/tier1/val.jsonl --warmup-file <split>/tier1/train.jsonl --out <dir> \
        [--warmup 3] [--tegrastats /usr/bin/tegrastats]
    # LLM arm: a GGUF Q8_0 built by build_gguf.py, served by the pinned llama-server (LLAMA_CPP.lock)
    python ladder-study/deploy/tier1-latency/latency.py llm --gguf <dir>/model-Q8_0.gguf --build-record <dir>/build.json \
        --tokenizer <tokenizer dir the build used> --llama-server <llama.cpp>/build/bin/llama-server \
        --items <split>/tier1/val.jsonl --warmup-file <split>/tier1/train.jsonl --out <dir> \
        [--shots 0|4 --shots-train <split>/tier1/train.jsonl] [--cache-prompt on|off] [--threads N] \
        [--ngl 0|99 --tegrastats /usr/bin/tegrastats] [--ctx 4096] [--warmup 3] [--allow-unpinned] \
        [--reading first-token|after-reasoning [--reasoning-cap 2048]]
    # Task 2.2 results file (eval/analysis_run.py's h1_latency_results) from the saved result directories
    # (an after-reasoning arm: one --llm per selected seed and machine; SEED_RULE)
    python ladder-study/deploy/tier1-latency/latency.py ratios --analysis-manifest results/stage1/manifest.json \
        --inputs results/stage1/inputs.json \
        --gbt rpi4=<dir> --gbt jetson_8gb=<dir> --llm rpi4=<config id>=<dir> --llm jetson_8gb=<config id>=<dir> \
        [more --llm per arm] [--best-llm-list <best LLM per size.json>] --out results/stage2/tier1_latency.json
    # after the real-set freeze only (STUDY.lock real_set_* filled): latency and memory, nothing else written
    ... --items ladder-study/data/real/candidates.jsonl --real-set-run

Plan text (``small-models-review-ladder-plan.md``, frozen):

    Task 1.1: "Measure latency and memory on RPi4 and Jetson 8 GB"
    Task 2.2: "Build GBT and the best tier-1 LLM at each size (GGUF Q8_0) for RPi4 and Jetson 8 GB; measure median
               latency per decision over the real set"
    H1: "at >=100x lower median latency per decision on the same edge machine"
    Cost metric: "median latency per decision, peak resident memory"

Energy is out of scope (decision D-06: no power meter on the edge machines); nothing here estimates it. The
``prompting-constrained`` tier-1 variant is out of scope too: P-03 measures the text variants (zero-shot, 4-shot).

Latency per decision
--------------------
End-to-end wall clock (``time.perf_counter_ns``) from "tier-1 record in hand" to "P(causal) and orientation out",
measured the same way for both arms: the timed loop runs in a child process of its own (this module re-invoked with
``--child``), and the decision function returns the prediction and the harness's ``_prob`` (P(causal)) computed inside
the span. Feature extraction is inside the classical span; rendering and tokenisation are inside the LLM span (the
symmetric step: turning the record into the model's input).

* **classical** (``classical_decide``): ``classical.raw_features`` via the saved model's ``p`` on one row
  (``classical.load_saved``, the files and sha256s of the run's manifest; a mismatch is refused),
  ``metrics.apply_temperature(p, T_all)`` for a temperature run, ``classical.orientations`` (the orienter runs only on an
  undirected item), ``classical.prediction``, ``harness._prob``.
* **llm** (``llm_decide``): ``pilot/tier1_llm.LogprobsBackend`` itself builds the messages (system ``LOGPROBS_SYSTEM``,
  the text-v2 rendering + lettered options, the 4 shots as earlier turns) and makes the undirected item's second
  (orientation) call; its ``post`` is ``ServerPost.post``, which renders the messages with ``rollout.context_ids`` (the
  HF tokenizer's Qwen3 chat template, ``enable_thinking=False``, generation prompt; tokenizer loaded from a local path,
  offline), decodes those ids to the raw prompt string and POSTs ``/completion`` to a localhost ``llama-server`` over
  one kept-alive HTTP connection with ``n_predict: 1``, ``n_probs: 10``, ``temperature: 0``, ``cache_prompt``.
  ``tier1_llm.letter_probs`` is applied to the returned top 10 (trim " ).:\\n\\t", sum per letter, normalise; option
  mass = the summed letter probability; undirected: the minimum of the two calls), then
  ``prompting.tier1_prediction`` and ``harness._prob``. Each call's client-side render time is a secondary field.
  Response fields used, read from ``tools/server/server-task.cpp`` at b13761 (``to_json_non_oaicompat``,
  ``completion_token_output::probs_vector_to_json``) and checked against a live server:
  ``completion_probabilities[0].top_logprobs[*].token`` / ``.logprob`` (pre-sampling probabilities, since
  ``post_sampling_probs`` defaults to false; a probability 0 is sent as the lowest float, not null),
  ``content``, ``tokens_evaluated`` (prompt tokens; must equal the HF count), ``tokens_predicted``, ``tokens_cached``
  and ``timings`` (``cache_n``, ``prompt_n``, ``prompt_ms``, ``predicted_n``, ``predicted_ms``), secondary.
* **after-reasoning** (``--reading after-reasoning``, ``ReasoningServerPost``, ``AFTER_REASONING_RULE``): a tier-1
  distill-reasoning arm is scored after its own reasoning (D-19(ii), ``train/score_checkpoint.AfterReasoningBackend``),
  so its decision is measured the same way: thinking on, greedy generation until ``</think>`` (``--reasoning-cap``,
  default 2048 as scoring), then the letter at the position after ``</think>`` and the template's separator. Two
  ``/completion`` requests per call, both inside the span; a reasoning that hits the cap counts its full time and is
  counted (``reasoning``). ``ratios`` binds each arm's reading to its selected runs' ``config.reading``.
* **Prompt identity** (pre-pass, outside the span, server running): every prompt the run will send is rendered with the
  HF tokenizer, must survive decode -> encode, and must tokenise to the same ids on the server (``POST /tokenize`` with
  ``add_special`` and ``parse_special`` true, as ``/completion`` tokenises); a mismatch is refused.
* **Server cache**: ``--cache-ram 0`` (b13761's default keeps an 8 GiB host-RAM prompt cache across prompts that would
  make peak memory grow with the item count and restore earlier items' state) and ``--parallel 1``. So
  ``cache_prompt`` (default on) means only the single slot's reuse of the previous prompt's common prefix (the system
  prompt and shots): llama-server's favourable deployable setting, so a confirmed H1 latency ratio cannot come from a
  handicapped LLM.

Warm-up items come from a separate ``--warmup-file`` (a train or val tier-1 file, not the measured file, no shared
id): its first ``--warmup`` items (default 3) are run through the same loop first and excluded; every measured item
counts. Reported: n, median, p10, p90 (linear interpolation, numpy's default), mean, min and max in ms; every row
(warm-up rows flagged) goes to ``latency.jsonl``.

Peak memory
-----------
Every process on the decision path is a child of the harness; each one's peak RSS is ``VmHWM`` on Linux (read from
``/proc/<pid>/status`` just before it ends) and otherwise ``ru_maxrss`` from ``os.wait4`` on that child (normalised to
bytes: darwin bytes, Linux KiB). ``getrusage(RUSAGE_CHILDREN)`` is recorded as a secondary field only (it is a
maximum over every child ever waited for).

* ``decision_path_peak_rss_bytes`` (**primary**) = the sum over the processes on the decision path: classical, the
  timed child; llm, ``llama-server`` + the client child running the loop.
* Each arm has a **baseline child** that imports exactly what its loop imports and loads no model (classical:
  ``classical`` with scikit-learn, and lightgbm for an LGBM run; llm: the tokenizer stack ``transformers``,
  ``rollout``, ``prompting``, ``tier1_llm``) and parses the same items. ``increment_bytes``: classical, child minus
  baseline; llm, server + (client minus baseline). Secondary.
* The LLM client and its baseline run with ``torch`` blocked (``sys.modules["torch"] = None``): the decision path
  needs only the tokenizer, and ``train/loop.py`` imports torch eagerly only because it is the training module.
* **Jetson**: CUDA allocations do not show in RSS. With ``--tegrastats <binary>`` the primary figure of **both** arms
  is the ``tegrastats`` system-RAM peak minus its first sample (taken before the first measured process starts), so
  the two arms on one machine are compared under one definition; the per-process RSS figures stay as secondary
  fields. An LLM run with ``--ngl > 0`` without ``--tegrastats`` is not confirmatory.

Confirmatory
------------
``confirmatory: true`` needs all of: a llama-server reporting ``LLAMA_CPP.lock``'s commit; a verified build record
(``--build-record``: GGUF sha256 = its Q8_0 output, quant type Q8_0, its llama.cpp commit = the lock, the
``--tokenizer`` files' sha256s = the tokenizer files the build used, ``tokenizer_pinned`` true, and a build
``provenance`` that is confirmatory: a merged checkpoint whose merge.json says so, or the pinned base snapshot);
``--cache-prompt
on``; ``--warmup >= 1``; the default context (``--ctx`` 4096; a prompt that does not fit is refused); ``--ngl 0``, or
``--ngl > 0`` with ``--tegrastats``. A failed pin or build-record check is refused unless ``--allow-unpinned``; every
reason a run is not confirmatory is listed in ``confirmatory_reasons``.

Server settings: ``--threads`` (default the CPUs this process may use), ``--ngl`` (default 0; 99 on the Jetson),
``-c`` the context, ``--parallel 1``, ``--cache-ram 0``, the web UI off; it and ``tegrastats`` run in their own
process group, killed on exit, SIGTERM or SIGINT, and on Linux with ``PR_SET_PDEATHSIG=SIGKILL`` so that even a
SIGKILLed harness cannot orphan them (macOS has no equivalent). A measured child gets its payload on stdin and returns
its JSON result on a dedicated pipe (``--result-fd``); its stdout (fd 1) is redirected to stderr. Recorded: the argv, the binary's sha256, ``--version``, ``/props``
(``build_info``, ``total_slots``, ``default_generation_settings``), the GGUF sha256 and the build record (path, sha256
and the whole record, so ``ratios`` can follow the chain to the training run, ``CHAIN_RULE``), host facts.

Guards (house style of ``train/classical.py`` / ``train/prompting.py``)
---------------------------------------------------------------------
* Without ``--real-set-run`` the items file must be ``<split>/tier1/train.jsonl`` or ``.../val.jsonl``
  (``classical.check_path``: a test, held-out or real path is refused before it is opened) and every record passes
  ``classical.check_eligible``; the LLM arm also ``prompting.check_tier1_eligible`` (a text-v2 rendering). The warm-up
  file passes the same guards. 4-shot shots come from ``prompting.load_file(<train>, "train", 1)`` and
  ``prompting.select_shots`` (a val file, or a shot id among the measured items, is refused).
* ``--real-set-run``: STUDY.lock's freeze fields (``real_set_candidates_sha256``, ``real_set_frozen``) and the file name
  (``candidates.jsonl``) are checked before the file is opened; its sha256 must equal the frozen hash
  (``harness._verify_frozen_bytes``). Tier-1 items are the records not settled by tier 0 and not composition. The
  child computes each prediction inside the span and discards it; no prediction, server log or temporary file is
  written anywhere (child I/O goes through pipes); the outputs are ``summary.json``, ``latency.jsonl`` and
  ``manifest.json`` only.
* Everything is computed before ``--out`` is made; an existing ``--out`` is refused; a refusal exits 2 with a message.
  Without ``--real-set-run`` the outputs also hold ``predictions.jsonl`` (harness schema, deterministic, not a study
  result), ``harness_summary.json`` (``eval/harness.py`` in-process, bound with ``track.bind_summary``) and, for the LLM,
  ``server.log``.
"""

from __future__ import annotations

import argparse
import atexit
import hashlib
import http.client
import json
import math
import os
import platform
import re
import resource
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent.parent
for _d in (STUDY / "train", STUDY / "eval", STUDY / "track"):
    if str(_d) not in sys.path:
        sys.path.insert(0, str(_d))

import numpy as np  # noqa: E402

import harness as H  # noqa: E402
import metrics as M  # noqa: E402
import track as T  # noqa: E402

LOCK = HERE / "LLAMA_CPP.lock"
WARMUP = 3
DEFAULT_CTX = 4096
N_PROBS = 10  # tier1_llm / logprobs.go: top_logprobs 10
HEALTH_TIMEOUT_S = 300.0
STOP_TIMEOUT_S = 30.0
TIER = 1
# the tokenizer and chat-template files of an HF checkpoint (build_gguf.TOKENIZER_FILES is the same tuple)
TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt", "special_tokens_map.json",
                   "added_tokens.json", "chat_template.jinja", "chat_template.json", "tokenizer.model")


READINGS = ("first-token", "after-reasoning")  # the selected runs' config.reading (prompting / score_checkpoint)
READING_FIRST, READING_AFTER = READINGS
REASONING_CAP = 2048  # train/score_checkpoint.REASONING_CAP (test_latency checks they agree)
THINK_END = "</think>"
AFTER_REASONING_RULE = (
    "D-19(ii) as train/score_checkpoint.AFTER_REASONING_RULE scores it, on llama-server: the messages rendered with "
    "the chat template, enable_thinking=True and the generation prompt (token ids sent as the prompt); request 1 "
    "/completion greedy (temperature 0) with n_predict = the reasoning cap, stop [\"</think>\"] with </think> a "
    "preserved token (so it is rendered and matched) and return_tokens; a stop on the characters </think> written as "
    "ordinary tokens is not the end of the reasoning (scoring stops on the </think> token id only), so generation "
    "continues from the prompt + the generated ids with the rest of the cap until the </think> token, the cap or end "
    "of turn; request 2, only when the reasoning ended with "
    "</think>, /completion on the prompt + the generated ids + the chat template's separator ids with n_predict 1 and "
    "n_probs 10 -- tier1_llm.letter_probs on its top 10, as the first-token rule. No </think> within the cap, or end "
    "of turn first: no letter mass (the harness's low-mass rule scores 0.5), counted. Both requests take the run's "
    "cache_prompt, so request 2 reuses the slot's cache of request 1 and prefills only the separator. The span "
    "covers both requests of every call (and both calls of an undirected item)")


class Refused(RuntimeError):
    """The harness will not run on these inputs."""


def _C():
    """``train/classical.py``, imported only where needed (the LLM client child does not load scikit-learn)."""
    import classical  # noqa: PLC0415
    return classical


# --- process cleanup ------------------------------------------------------------------------

_LIVE: dict[int, bool] = {}  # pid -> True when it leads its own process group


def _register(pid: int, group: bool) -> None:
    _LIVE[pid] = group


def _unregister(pid: int) -> None:
    _LIVE.pop(pid, None)


def kill_live() -> None:
    """Kill every process this harness started that is still registered (servers and tegrastats by group)."""
    for pid, group in list(_LIVE.items()):
        try:
            if group:
                os.killpg(pid, signal.SIGKILL)
            else:
                os.kill(pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
        _LIVE.pop(pid, None)


def _on_signal(signum, _frame):
    kill_live()
    raise SystemExit(128 + signum)


PR_SET_PDEATHSIG = 1  # <linux/prctl.h>


def _linux_pdeathsig() -> None:
    """In the forked child, before exec: the kernel sends SIGKILL when the harness dies, even by SIGKILL."""
    import ctypes  # noqa: PLC0415
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(PR_SET_PDEATHSIG, signal.SIGKILL, 0, 0, 0) != 0:
        raise OSError(ctypes.get_errno(), "prctl(PR_SET_PDEATHSIG) failed")


def edge_popen_kwargs(platform_name: str | None = None) -> dict:
    """Popen arguments for llama-server and tegrastats: their own process group (killed by group on exit, SIGTERM
    or SIGINT) and, on Linux (the edge machines), PR_SET_PDEATHSIG=SIGKILL so a SIGKILLed harness cannot orphan
    them. macOS has no equivalent."""
    kw = {"start_new_session": True}
    if (platform_name or sys.platform).startswith("linux"):
        kw["preexec_fn"] = _linux_pdeathsig
    return kw


_INSTALLED = []


def install_cleanup() -> None:
    if _INSTALLED:
        return
    _INSTALLED.append(True)
    atexit.register(kill_live)
    for s in (signal.SIGTERM, signal.SIGINT):
        signal.signal(s, _on_signal)


# --- small pure helpers (unit-tested) ---------------------------------------------------

def read_flat_lock(path: str | os.PathLike = LOCK) -> dict[str, str]:
    out = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line or line.startswith("#") or ":" not in line:
            continue
        k, v = line.split(":", 1)
        out[k.strip()] = v.strip()
    if not re.fullmatch(r"[0-9a-f]{40}", out.get("commit", "")):
        raise Refused(f"{path} has no 40-hex commit")
    return out


def stats_ms(latencies_ns: list[int]) -> dict:
    """n, median, p10, p90 (linear interpolation), mean, min, max in milliseconds."""
    if not latencies_ns:
        raise Refused("no measured items")
    a = np.asarray(latencies_ns, dtype=float) / 1e6
    return {"n": int(a.size), "median_ms": float(np.median(a)), "p10_ms": float(np.percentile(a, 10)),
            "p90_ms": float(np.percentile(a, 90)), "mean_ms": float(a.mean()), "min_ms": float(a.min()),
            "max_ms": float(a.max()), "percentile_method": "numpy linear interpolation"}


def measured_rows(rows: list[dict]) -> list[dict]:
    """The rows that count: every measured item, no warm-up row."""
    return [r for r in rows if not r["warmup"]]


def maxrss_bytes(ru_maxrss: int, system: str | None = None) -> int:
    """``ru_maxrss`` in bytes: macOS reports bytes, Linux (and the BSDs) KiB."""
    system = system or platform.system()
    return int(ru_maxrss) if system == "Darwin" else int(ru_maxrss) * 1024


def parse_vmhwm(status_text: str) -> int | None:
    """``VmHWM`` (peak resident set) of a ``/proc/<pid>/status`` text, in bytes."""
    m = re.search(r"^VmHWM:\s*(\d+)\s*kB\s*$", status_text, re.M)
    return int(m.group(1)) * 1024 if m else None


_TEGRA_RAM = re.compile(r"\bRAM (\d+)/(\d+)MB\b")


def parse_tegrastats(line: str) -> tuple[int, int] | None:
    """(used, total) system RAM in MiB of one ``tegrastats`` line, or None."""
    m = _TEGRA_RAM.search(line)
    return (int(m.group(1)), int(m.group(2))) if m else None


def tegra_peak(lines: list[str]) -> dict:
    """Peak system RAM minus the first sample (the pre-run baseline), in bytes."""
    samples = [s for s in (parse_tegrastats(x) for x in lines) if s]
    if not samples:
        raise Refused("tegrastats gave no 'RAM used/totalMB' sample")
    base, peak = samples[0][0], max(s[0] for s in samples)
    return {"baseline_used_mib": base, "peak_used_mib": peak, "total_mib": samples[0][1],
            "peak_minus_baseline_bytes": (peak - base) * 1024 * 1024, "n_samples": len(samples)}


def check_ctx(prompt_lengths: list[int], ctx: int) -> int:
    """The longest prompt; refused unless it and its one predicted token fit ``ctx``."""
    if not prompt_lengths:
        raise Refused("no prompts")
    longest = max(prompt_lengths)
    if longest + 1 > ctx:
        raise Refused(f"context {ctx} does not fit the longest prompt ({longest} tokens + 1 predicted)")
    return longest


def version_commit(text: str) -> str | None:
    m = re.search(r"commit ([0-9a-f]{7,40})", text)
    return m.group(1) if m else None


def check_pinned(version_text: str, lock: dict, allow_unpinned: bool) -> bool:
    """True when the binary reports the lock's commit; otherwise refused, or False with ``allow_unpinned``."""
    c = version_commit(version_text)
    ok = c is not None and lock["commit"].startswith(c)
    if not ok and not allow_unpinned:
        raise Refused(f"llama-server reports commit {c!r}, not LLAMA_CPP.lock's {lock['commit']} (tag "
                      f"{lock.get('tag')}); rebuild at the pin, or pass --allow-unpinned (confirmatory: false)")
    return ok


def file_sha256(path: str | os.PathLike) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def tokenizer_files(d: str | os.PathLike) -> dict[str, str]:
    """{file name: sha256} of the tokenizer and chat-template files present in ``d``."""
    d = Path(d)
    return {n: file_sha256(d / n) for n in TOKENIZER_FILES if (d / n).is_file()}


def check_build_record(record: dict, gguf_sha: str, tokenizer_dir: str, lock: dict) -> list[str]:
    """Every way the GGUF and tokenizer are not the ones ``build_gguf.py`` built at the pin (empty: verified)."""
    problems = []
    q = (record.get("outputs") or {}).get("q8_0") or {}
    if record.get("quant_type") != "Q8_0":
        problems.append(f"build record quant type {record.get('quant_type')!r} is not Q8_0")
    if q.get("sha256") != gguf_sha:
        problems.append(f"the GGUF's sha256 {gguf_sha} is not the build record's Q8_0 output {q.get('sha256')}")
    if record.get("llama_cpp_head") != lock["commit"]:
        problems.append(f"the build record's llama.cpp commit {record.get('llama_cpp_head')} is not "
                        f"LLAMA_CPP.lock's {lock['commit']}")
    want, have = record.get("tokenizer_files") or {}, tokenizer_files(tokenizer_dir)
    if not want or want != have:
        diff = sorted(n for n in set(want) | set(have) if want.get(n) != have.get(n))
        problems.append(f"--tokenizer files differ from the tokenizer files the build used: {diff or 'none recorded'}")
    return problems


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def nproc() -> int:
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:  # macOS
        return os.cpu_count() or 1


def host_facts() -> dict:
    u = platform.uname()
    cpu = mem = governor = throttled = dt_model = None
    try:
        if u.system == "Darwin":
            cpu = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True).stdout.strip()
            mem = int(subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True).stdout.strip())
        elif u.system == "Linux":
            info = Path("/proc/cpuinfo").read_text()
            m = re.search(r"^(model name|Model|Hardware)\s*:\s*(.+)$", info, re.M)
            cpu = m.group(2).strip() if m else None
            m = re.search(r"^MemTotal:\s*(\d+)\s*kB", Path("/proc/meminfo").read_text(), re.M)
            mem = int(m.group(1)) * 1024 if m else None
            g = Path("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor")
            governor = g.read_text().strip() if g.is_file() else None
            dt = Path("/proc/device-tree/model")
            if dt.is_file():
                dt_model = dt.read_bytes().rstrip(b"\x00").decode("utf-8", "replace").strip() or None
            if shutil.which("vcgencmd"):
                throttled = subprocess.run(["vcgencmd", "get_throttled"], capture_output=True, text=True,
                                           timeout=10).stdout.strip()
    except (OSError, ValueError, subprocess.SubprocessError):
        pass
    return {"uname": {"system": u.system, "node": u.node, "release": u.release, "version": u.version,
                      "machine": u.machine}, "cpu_model": cpu or u.processor or None, "total_memory_bytes": mem,
            "nproc": nproc(), "cpu_count": os.cpu_count(), "cpufreq_governor": governor,
            "vcgencmd_get_throttled": throttled, "device_tree_model": dt_model, "python": platform.python_version()}


# --- items ------------------------------------------------------------------------------

def check_freeze_fields(path: str) -> dict:
    """``--real-set-run``, before the file is opened: STUDY.lock's freeze fields filled and the file named
    ``candidates.jsonl``."""
    import config  # noqa: PLC0415  (train/config.py)
    lock = config.read_lock()
    missing = [k for k in ("real_set_candidates_sha256", "real_set_frozen") if not lock.get(k)]
    if missing:
        raise Refused(f"--real-set-run: the real set is not frozen (STUDY.lock {missing} empty; realset/README.md "
                      "'Freeze procedure')")
    if Path(path).name != "candidates.jsonl":
        raise Refused(f"--real-set-run: {path} is not the frozen candidates.jsonl")
    return {k: lock[k] for k in ("real_set_candidates_sha256", "real_set_frozen")}


def real_tier1(rec: dict) -> bool:
    """A real candidate the tier-1 decider would see: not settled by tier 0, not a composition candidate."""
    if H._tier0(rec) is not None:
        return False
    return M.candidate_label(rec["label"], rec.get("label_reverse"), bool(rec["undirected"])) != M.COMPOSITION


def load_items(path: str, arm: str, real_set_run: bool) -> dict:
    """An item list: records in file order, the file's sha256, the freeze record (real) and skipped counts."""
    C = _C()
    freeze, skipped = None, 0
    if real_set_run:
        freeze = check_freeze_fields(path)  # before the file is opened
        data = Path(path).read_bytes()
        try:
            H._verify_frozen_bytes(path, data)
        except H.HeldOutError as e:
            raise Refused(f"--real-set-run: {e}") from e
    else:
        role = Path(path).stem
        if T.is_heldout_path(path) or H.is_real_file(path):
            raise Refused(f"items file {path} is a test, held-out or real path; only <split>/tier1/train.jsonl or "
                          "val.jsonl before the freeze (the real set needs --real-set-run after it)")
        if role not in ("train", "val"):
            raise Refused(f"items file {path} is not <split>/tier1/train.jsonl or <split>/tier1/val.jsonl")
        try:
            C.check_path(path, role)
        except C.Refused as e:
            raise Refused(str(e)) from e
        data = Path(path).read_bytes()
    recs = []
    for n, line in enumerate(data.decode("utf-8").splitlines(), 1):
        if not line.strip():
            continue
        rec = json.loads(line)
        where = f"{path}:{n}"
        if real_set_run:
            try:
                keep = real_tier1(rec)
            except (KeyError, ValueError, H.DataError) as e:
                raise Refused(f"{where}: record {rec.get('id')!r} is not a labelled candidate: {e}") from e
            if not keep:
                skipped += 1
                continue
            if arm == "llm" and (rec.get("renderer") != "text-v2" or not rec.get("rendering")):
                raise Refused(f"{where}: record {rec.get('id')!r} has no text-v2 rendering")
        else:
            try:
                C.check_eligible(rec, where)
            except C.Refused as e:
                raise Refused(str(e)) from e
            if arm == "llm":
                import prompting as PR  # noqa: PLC0415
                try:
                    PR.check_tier1_eligible(rec, where)
                except PR.Refused as e:
                    raise Refused(str(e)) from e
        recs.append(rec)
    if not recs:
        raise Refused(f"items file {path} holds no tier-1 items")
    ids = [r["id"] for r in recs]
    if len(set(ids)) != len(ids):
        raise Refused(f"items file {path} repeats an id")
    return {"records": recs, "sha256": hashlib.sha256(data).hexdigest(), "path": str(Path(path).resolve()),
            "ids": ids, "freeze": freeze, "n_skipped_not_tier1": skipped}


def load_warmup(path: str | None, n: int, arm: str, items: dict) -> dict:
    """The first ``n`` items of the warm-up file: a train/val tier-1 file other than the measured one."""
    if not path:
        raise Refused("--warmup-file is required: warm-up items come from a file other than the measured one")
    if isinstance(n, bool) or not isinstance(n, int) or n < 0:
        raise Refused(f"--warmup must be an integer >= 0, got {n!r}")
    w = load_items(path, arm, False)
    if w["path"] == items["path"] or w["sha256"] == items["sha256"]:
        raise Refused(f"--warmup-file {path} is the measured items file; warm up on another file (every measured "
                      "item counts)")
    if len(w["ids"]) < n:
        raise Refused(f"--warmup-file {path} holds {len(w['ids'])} item(s), --warmup {n}")
    shared = set(w["ids"][:n]) & set(items["ids"])
    if shared:
        raise Refused(f"warm-up item(s) {sorted(shared)[:3]} are measured items")
    return {"records": w["records"][:n], "ids": w["ids"][:n], "path": w["path"], "sha256": w["sha256"]}


# --- decisions (inside the span) ----------------------------------------------------------------

def classical_decide(saved: dict, rec: dict):
    """One decision: P(causal) (temperature-scaled for a temperature run), orientation, the prediction, ``_prob``."""
    C = _C()
    p = float(saved["model"].p([rec])[0])
    if saved["technique"] == C.TECH_TEMP:
        p = float(M.apply_temperature(np.array([p]), saved["T_all"])[0])
    orient = C.orientations(saved["orienter"], [rec])[0]
    pred = C.prediction(rec, saved["model_id"], saved["seed"], saved["technique"], p, orient)
    return pred, H._prob(pred, bool(rec["undirected"]))


def llm_decide(be, rec: dict, model_id: str, technique: str):
    """One decision through ``LogprobsBackend.decide`` (one or two server calls), the prediction, ``_prob``."""
    import prompting as PR  # noqa: PLC0415  (already imported by the caller; a dictionary lookup)
    pred = PR.tier1_prediction(rec, model_id, technique, be.decide(rec))
    return pred, H._prob(pred, bool(rec["undirected"]))


def timed_loop(decide, warm: list[dict], recs: list[dict], keep_predictions: bool, calls=None):
    """Warm-up rows, then measured rows; predictions of the measured items (or None)."""
    rows, preds = [], ([] if keep_predictions else None)
    for phase, lst in (("warmup", warm), ("measured", recs)):
        for i, rec in enumerate(lst):
            n0 = len(calls) if calls is not None else 0
            t0 = time.perf_counter_ns()
            pred, pc = decide(rec)
            dt = time.perf_counter_ns() - t0
            row = {"phase": phase, "index": i, "item_id": rec["id"], "warmup": phase == "warmup",
                   "latency_ns": dt, "latency_ms": dt / 1e6, "p_causal_computed": pc is not None}
            if calls is not None:
                row["server"] = calls[n0:]
                row["n_calls"] = len(calls) - n0
            else:
                row["n_calls"] = 1
            rows.append(row)
            if keep_predictions and phase == "measured":
                preds.append(pred)
            del pred, pc
    return rows, preds


# --- classical ----------------------------------------------------------------------------

def load_classical(run_dir: str | os.PathLike) -> dict:
    """The saved model and orienter of a raw or temperature Task 1.1 run, hashes checked against its manifest."""
    C = _C()
    rd = Path(run_dir)
    mpath = rd / "manifest.json"
    if not mpath.is_file():
        raise Refused(f"{rd} has no manifest.json; give a run directory written by train/classical.py")
    man = json.loads(mpath.read_text(encoding="utf-8"))
    cfg = man["config"]
    if cfg.get("technique") not in (C.TECH_RAW, C.TECH_TEMP):
        raise Refused(f"{rd} is a {cfg.get('technique')!r} run; only {C.TECH_RAW!r} and {C.TECH_TEMP!r} runs are "
                      "deployable (an exploratory Platt run is not)")
    loaded, art = {}, {}
    for role in ("model", "orienter"):
        f = rd / cfg["artifacts"][role]["path"]
        sha = hashlib.sha256(f.read_bytes()).hexdigest()
        if sha != cfg["artifacts"][role]["sha256"]:
            raise Refused(f"{f} does not match the sha256 its manifest records; refused")
        loaded[role] = C.load_saved(f, cfg["model"], C.CAUSAL if role == "model" else C.ORIENT)
        art[role] = {"path": str(f.resolve()), "sha256": sha}
    return {"model": loaded["model"], "orienter": loaded["orienter"], "kind": cfg["model"],
            "technique": cfg["technique"], "model_id": man["model_id"], "seed": man["seed"],
            "T_all": cfg["calibration"]["T_all"], "artifacts": art, "manifest_sha256": file_sha256(mpath),
            "run_id": man["run_id"]}


# --- children -------------------------------------------------------------------------------------

def _read_checked(path: str, sha: str) -> list[dict]:
    data = Path(path).read_bytes()
    if hashlib.sha256(data).hexdigest() != sha:
        raise Refused(f"{path} changed since the parent read it")
    return [json.loads(x) for x in data.decode("utf-8").splitlines() if x.strip()]


def _select(path: str, sha: str, ids: list[str]) -> list[dict]:
    by_id = {r.get("id"): r for r in _read_checked(path, sha)}
    return [by_id[i] for i in ids]


def _self_peak() -> dict:
    out = {"ru_maxrss_bytes": maxrss_bytes(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)}
    try:
        out["vmhwm_bytes"] = parse_vmhwm(Path("/proc/self/status").read_text())
    except OSError:
        out["vmhwm_bytes"] = None
    return out


CHILD_MODULES = ("classical", "sklearn", "lightgbm", "jinja2", "prompting", "rollout", "tier1_llm", "tokenizers",
                 "transformers")  # recorded per child: which of the decision path's libraries it holds


def _block_torch() -> None:
    sys.modules.setdefault("torch", None)  # the client needs the tokenizer only (module docstring)


def child_main(kind: str, payload: dict) -> dict:
    """A measured child. ``classical``/``llm`` time the loop; ``*-baseline`` import the same modules, parse the same
    items and load no model."""
    recs = _select(payload["items"], payload["items_sha256"], payload["ids"])
    warm = _select(payload["warmup"], payload["warmup_sha256"], payload["warmup_ids"]) if payload["warmup_ids"] else []
    keep = not payload["real_set_run"]
    res = {"kind": kind, "n": len(recs)}
    if kind in ("classical", "classical-baseline"):
        C = _C()
        if payload["model_kind"] == "lgbm":
            C.import_lightgbm()
        if kind == "classical":
            saved = load_classical(payload["run_dir"])
            res["rows"], res["predictions"] = timed_loop(lambda r: classical_decide(saved, r), warm, recs, keep)
    elif kind in ("llm", "llm-baseline"):
        _block_torch()
        import jinja2  # noqa: F401,PLC0415  (the chat template)
        import prompting  # noqa: F401,PLC0415
        import rollout  # noqa: F401,PLC0415
        import tier1_llm  # noqa: F401,PLC0415
        import tokenizers  # noqa: F401,PLC0415
        import transformers  # noqa: F401,PLC0415
        from transformers import AutoTokenizer, PreTrainedTokenizerFast  # noqa: F401,PLC0415
        if kind == "llm":
            tok = load_tokenizer(payload["tokenizer"])
            conn = ServerConn(payload["port"])
            post = make_post(tok, conn, payload["cache_prompt"], payload["reading"], payload["reasoning_cap"])
            shots = [tuple(s) for s in payload["shots"]] if payload["shots"] else None
            be = llm_backend(post.post, payload["model_id"], shots)
            res["rows"], res["predictions"] = timed_loop(
                lambda r: llm_decide(be, r, payload["model_id"], payload["technique"]), warm, recs, keep,
                calls=post.calls)
            conn.close()
    else:
        raise Refused(f"unknown child {kind!r}")
    res["torch_loaded"] = sys.modules.get("torch") is not None
    res["modules"] = sorted(m for m in CHILD_MODULES if sys.modules.get(m) is not None)
    res["self_peak"] = _self_peak()
    return res


def memory_record(wait4_maxrss: int, vmhwm: int | None) -> dict:
    """One process's peak: VmHWM when read (Linux), else its own ``os.wait4`` ru_maxrss."""
    return {"peak_rss_bytes": vmhwm if vmhwm is not None else wait4_maxrss,
            "source": "vmhwm" if vmhwm is not None else "wait4_ru_maxrss",
            "vmhwm_bytes": vmhwm, "wait4_ru_maxrss_bytes": wait4_maxrss,
            "rusage_children_ru_maxrss_bytes_secondary": maxrss_bytes(
                resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)}


def _read_all(fd: int) -> bytes:
    chunks = []
    while True:
        b = os.read(fd, 1 << 16)
        if not b:
            return b"".join(chunks)
        chunks.append(b)


def run_child(kind: str, payload: dict) -> tuple[dict, dict]:
    """Run a measured child over pipes (no file): the payload on its stdin, its JSON result on a dedicated pipe fd
    (``--result-fd``; stdout is not read, so nothing a library prints can corrupt it); wait for it with ``os.wait4``.
    Returns (its result, its memory record); a child that fails or dies early is ``Refused``."""
    r_fd, w_fd = os.pipe()
    try:
        proc = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), "--child", kind,
                                 "--result-fd", str(w_fd)], stdin=subprocess.PIPE, pass_fds=(w_fd,))
    except BaseException:
        os.close(r_fd)
        os.close(w_fd)
        raise
    os.close(w_fd)
    _register(proc.pid, False)
    out, broken = b"", None
    try:
        reader = threading.Thread(target=lambda: setattr(reader, "data", _read_all(r_fd)), daemon=True)
        reader.start()
        try:
            proc.stdin.write(json.dumps(payload).encode("utf-8"))
            proc.stdin.close()
        except (BrokenPipeError, ConnectionResetError) as e:
            broken = e
            try:
                proc.stdin.close()
            except OSError:
                pass
        reader.join()
        out = getattr(reader, "data", b"")
        _, status, ru = os.wait4(proc.pid, 0)
        proc.returncode = os.waitstatus_to_exitcode(status)
    finally:
        _unregister(proc.pid)
        os.close(r_fd)
    if proc.returncode != 0 or broken is not None:
        raise Refused(f"the measured child {kind!r} exited {proc.returncode}"
                      f"{' before reading its payload' if broken is not None else ''}; see its message above")
    try:
        res = json.loads(out)
    except json.JSONDecodeError as e:
        raise Refused(f"the measured child {kind!r} returned no valid result ({len(out)} bytes): {e}") from e
    mem = memory_record(maxrss_bytes(ru.ru_maxrss), res["self_peak"].get("vmhwm_bytes"))
    mem["child_self_ru_maxrss_bytes"] = res["self_peak"]["ru_maxrss_bytes"]
    mem["torch_loaded"] = res.get("torch_loaded")
    mem["modules"] = res.get("modules")
    return res, mem


class TegraSampler:
    """``tegrastats`` running during a measured span, in its own process group; the first sample is taken before the
    measured processes start (the baseline)."""

    def __init__(self, binary: str, interval_ms: int = 100):
        self.lines: list[str] = []
        self.proc = subprocess.Popen([binary, "--interval", str(interval_ms)], stdout=subprocess.PIPE, text=True,
                                     **edge_popen_kwargs())
        _register(self.proc.pid, True)
        self._t = threading.Thread(target=self._read, daemon=True)
        self._t.start()
        deadline = time.monotonic() + 10
        while not any(parse_tegrastats(x) for x in self.lines):
            if time.monotonic() > deadline or self.proc.poll() is not None:
                self.kill()
                raise Refused(f"{binary} gave no RAM sample within 10 s")
            time.sleep(0.05)

    def _read(self):
        for line in self.proc.stdout:
            self.lines.append(line)

    def kill(self) -> None:
        try:
            os.killpg(self.proc.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
        self.proc.wait()
        _unregister(self.proc.pid)

    def stop(self) -> dict:
        self.kill()
        self._t.join(5)
        return tegra_peak(self.lines)


def payload_for(items: dict, warm: dict, real: bool, **extra) -> dict:
    return {"items": items["path"], "items_sha256": items["sha256"], "ids": items["ids"],
            "warmup": warm["path"], "warmup_sha256": warm["sha256"], "warmup_ids": warm["ids"],
            "real_set_run": real, **extra}


def measure_classical(a, items: dict, warm: dict) -> dict:
    C = _C()
    saved = load_classical(a.run_dir)  # refuse a sha mismatch before any child runs
    pl = payload_for(items, warm, a.real_set_run, run_dir=str(Path(a.run_dir).resolve()), model_kind=saved["kind"])
    sampler = TegraSampler(a.tegrastats) if a.tegrastats else None
    try:
        _, base_mem = run_child("classical-baseline", pl)
        res, mem = run_child("classical", pl)
    finally:
        tegra = sampler.stop() if sampler else None
    memory = {"decision_path_peak_rss_bytes": mem["peak_rss_bytes"],
              "increment_bytes": mem["peak_rss_bytes"] - base_mem["peak_rss_bytes"],
              "processes": {"classical": mem, "classical_baseline": base_mem}}
    if tegra is not None:  # the same definition as the LLM arm on the same machine
        memory.update(primary="tegrastats_peak_minus_baseline", primary_bytes=tegra["peak_minus_baseline_bytes"],
                      tegrastats=tegra)
    else:
        memory.update(primary="decision_path_peak_rss", primary_bytes=mem["peak_rss_bytes"])
    return {"rows": res["rows"], "predictions": res["predictions"], "memory": memory,
            "model_id": saved["model_id"], "technique": saved["technique"], "seed": saved["seed"], "reasons": [],
            "arm_config": {"run_dir": str(Path(a.run_dir).resolve()), "run_id": saved["run_id"],
                           "run_manifest_sha256": saved["manifest_sha256"], "model": saved["kind"],
                           "artifacts": saved["artifacts"], "T_all": saved["T_all"],
                           "temperature_applied": saved["technique"] == C.TECH_TEMP,
                           "versions": C.versions([saved["kind"]])}}


# --- LLM ------------------------------------------------------------------------------------

class ServerPost:
    """The ``post`` of ``tier1_llm.LogprobsBackend``: answers its OpenAI-shaped request from llama-server's
    ``/completion`` (module docstring). ``calls`` collects each call's secondary fields."""

    def __init__(self, tokenizer, conn, cache_prompt: bool, n_probs: int = N_PROBS):
        import rollout as RO  # noqa: PLC0415
        self.RO, self.tok, self.conn, self.cache, self.n_probs = RO, tokenizer, conn, cache_prompt, n_probs
        self.calls: list[dict] = []

    def prompt(self, messages) -> tuple[str, list[int]]:
        ids = self.RO.context_ids(self.tok, messages)  # Qwen3 chat template, thinking off, generation prompt
        return self.tok.decode(ids, skip_special_tokens=False), ids

    def body(self, text: str) -> dict:
        return {"prompt": text, "n_predict": 1, "n_probs": self.n_probs, "temperature": 0,
                "cache_prompt": self.cache, "stream": False}

    def post(self, path: str, body: dict) -> dict:
        if path != "/v1/chat/completions" or body.get("max_tokens") != 1 or body.get("temperature") != 0:
            raise Refused(f"server post: unexpected request {path} {sorted(body)}")
        if body.get("reasoning_effort") != "none":
            raise Refused("server post: the decision tier runs with reasoning_effort none (thinking off)")
        if body.get("top_logprobs") != self.n_probs:
            raise Refused(f"server post: top_logprobs {body.get('top_logprobs')} != {self.n_probs}")
        r0 = time.perf_counter_ns()
        text, ids = self.prompt(body["messages"])
        render_ns = time.perf_counter_ns() - r0
        resp = self.conn.completion(self.body(text))
        if resp.get("tokens_evaluated") != len(ids):
            raise Refused(f"llama-server evaluated {resp.get('tokens_evaluated')} prompt tokens, the HF tokenizer "
                          f"rendered {len(ids)}: the server did not see the rendered prompt")
        cp = resp.get("completion_probabilities") or []
        if not cp:
            raise Refused("llama-server returned no completion_probabilities (n_probs ignored?)")
        top = [{"token": t["token"], "logprob": float(t["logprob"])} for t in cp[0].get("top_logprobs") or []]
        self.calls.append({"timings": resp.get("timings"), "tokens_cached": resp.get("tokens_cached"),
                           "tokens_evaluated": resp.get("tokens_evaluated"), "client_render_ns": render_ns})
        return {"choices": [{"message": {"role": "assistant", "content": resp.get("content", "")},
                             "logprobs": {"content": [{"token": cp[0].get("token"), "logprob": cp[0].get("logprob"),
                                                       "top_logprobs": top}]}}],
                "usage": {"prompt_tokens": resp.get("tokens_evaluated"),
                          "completion_tokens": resp.get("tokens_predicted")}}


def reader_setup(tokenizer) -> tuple[int, list, str]:
    """``train/score_checkpoint.reader_setup`` without its torch-side imports (test_latency checks they agree): the
    ``</think>`` id, the separator ids and text the chat template renders between ``</think>`` and a final
    assistant turn's content."""
    import prompting as PR  # noqa: PLC0415
    import prompts as P  # noqa: PLC0415
    ids = list(tokenizer(THINK_END, add_special_tokens=False)["input_ids"])
    if len(ids) != 1 or tokenizer.decode(ids, skip_special_tokens=False) != THINK_END:
        raise Refused(f"{THINK_END!r} is not one token of this tokenizer ({ids}); the after-reasoning reading needs it")
    sentinel = "LETTERSENTINEL"
    text = tokenizer.apply_chat_template(
        [{"role": "user", "content": "u"}, {"role": "assistant", "content": sentinel, "reasoning_content": "r"}],
        tokenize=False, add_generation_prompt=False, enable_thinking=True)
    i = text.rfind(THINK_END)
    j = text.find(sentinel, i + len(THINK_END)) if i >= 0 else -1
    if j < 0:
        raise Refused(f"the chat template does not render a final assistant turn with reasoning as {THINK_END!r} "
                      "followed by its content; the after-reasoning position is undefined")
    sep = text[i + len(THINK_END):j]
    enc = (lambda t: list(tokenizer(t, add_special_tokens=False)["input_ids"]) if t else [])
    sep_ids = enc(sep)
    for letter in P.LETTERS[:PR.N_LETTERS]:
        if enc(sep + letter) != sep_ids + enc(letter):
            raise Refused(f"the separator {sep!r} after {THINK_END!r} merges with option letter {letter!r}")
    return ids[0], sep_ids, sep


class ReasoningServerPost(ServerPost):
    """``ServerPost`` for an after-reasoning arm (``AFTER_REASONING_RULE``): the backend's thinking-off letter request
    is answered after the model's own greedy reasoning, as the arm was scored. Two requests, not one: llama-server
    cannot switch from generating to reading the next-token distribution after injected tokens (the separator) inside
    one request; the second request reuses the first's slot cache (cache_prompt as the run's), so it prefills only
    the separator."""

    def __init__(self, tokenizer, conn, cache_prompt: bool, cap: int, n_probs: int = N_PROBS):
        super().__init__(tokenizer, conn, cache_prompt, n_probs)
        if isinstance(cap, bool) or not isinstance(cap, int) or cap < 1:
            raise Refused(f"--reasoning-cap must be an integer >= 1, got {cap!r}")
        self.cap = cap
        self.end_id, self.sep_ids, self.sep = reader_setup(tokenizer)

    def prompt(self, messages) -> tuple[str, list[int]]:
        text = self.tok.apply_chat_template(list(messages), tokenize=False, add_generation_prompt=True,
                                            enable_thinking=True)
        return text, list(self.tok(text, add_special_tokens=False)["input_ids"])

    def generation_body(self, ids: list[int], n: int) -> dict:
        return {"prompt": ids, "n_predict": n, "temperature": 0, "cache_prompt": self.cache, "stream": False,
                "return_tokens": True, "stop": [THINK_END], "preserved_tokens": [THINK_END]}

    def read_body(self, ids: list[int]) -> dict:
        return {"prompt": ids, "n_predict": 1, "n_probs": self.n_probs, "temperature": 0, "cache_prompt": self.cache,
                "stream": False}

    def step(self, resp: dict, gen: list[int]) -> str:
        """One generation response, its tokens already appended to ``gen``: ``"ended"`` (the ``</think>`` token
        closed the reasoning), ``"done"`` (the cap or an end of turn: no letter), or ``"more"`` (the server stopped
        on the characters ``</think>`` written as ordinary tokens: scoring stops on the ``</think>`` token id only,
        so generation continues). Anything else is refused (its time would not be the scored decision's)."""
        new = resp.get("tokens")
        stop = resp.get("stop_type")
        if self.end_id in gen:
            if gen[-1] == self.end_id and gen.count(self.end_id) == 1 and stop == "word" \
                    and resp.get("stopping_word") == THINK_END:
                return "ended"
        elif stop == "word" and resp.get("stopping_word") == THINK_END and new:
            return "done" if len(gen) >= self.cap else "more"
        elif (stop == "limit" and len(gen) == self.cap) or stop == "eos":
            return "done"
        raise Refused(f"llama-server's reasoning stopped as {stop!r} (word {resp.get('stopping_word')!r}) after "
                      f"{len(gen)} tokens, {'with' if self.end_id in gen else 'without'} the </think> token: not a "
                      f"reasoning ended at </think>, at the cap {self.cap} or at end of turn")

    def generate(self, ids: list[int]) -> tuple[list[int], bool, list]:
        """(the generated ids, whether the ``</think>`` token ended them, each request's timings): greedy reasoning
        until the ``</think>`` token, the cap or end of turn, over as many requests as plain-text ``</think>`` stops
        take (each continues from the prompt + what was generated; the slot cache makes that a short prefill)."""
        gen, timings = [], []
        while True:
            prompt = ids + gen
            g = self.conn.completion(self.generation_body(prompt, self.cap - len(gen)))
            if g.get("tokens_evaluated") != len(prompt):
                raise Refused(f"llama-server evaluated {g.get('tokens_evaluated')} prompt tokens, the HF tokenizer "
                              f"rendered {len(prompt)}")
            new = g.get("tokens")
            if not isinstance(new, list) or not all(isinstance(t, int) for t in new):
                raise Refused("llama-server returned no generated token ids (return_tokens ignored?)")
            gen += new
            timings.append({"timings": g.get("timings"), "stop_type": g.get("stop_type"), "n_tokens": len(new),
                            "tokens_cached": g.get("tokens_cached")})
            state = self.step(g, gen)
            if state != "more":
                return gen, state == "ended", timings

    def post(self, path: str, body: dict) -> dict:
        if path != "/v1/chat/completions" or body.get("max_tokens") != 1 or body.get("temperature") != 0:
            raise Refused(f"server post: unexpected request {path} {sorted(body)}")
        if body.get("top_logprobs") != self.n_probs:
            raise Refused(f"server post: top_logprobs {body.get('top_logprobs')} != {self.n_probs}")
        r0 = time.perf_counter_ns()
        _, ids = self.prompt(body["messages"])
        render_ns = time.perf_counter_ns() - r0
        gen, ended, steps = self.generate(ids)
        top, rd, first = [], None, {"token": "", "logprob": None}
        if ended:
            full = ids + gen + self.sep_ids
            rd = self.conn.completion(self.read_body(full))
            if rd.get("tokens_evaluated") != len(full):
                raise Refused(f"llama-server evaluated {rd.get('tokens_evaluated')} tokens at the decision position, "
                              f"expected {len(full)}")
            cp = rd.get("completion_probabilities") or []
            if not cp:
                raise Refused("llama-server returned no completion_probabilities (n_probs ignored?)")
            top = [{"token": t["token"], "logprob": float(t["logprob"])} for t in cp[0].get("top_logprobs") or []]
            first = {"token": cp[0].get("token"), "logprob": cp[0].get("logprob")}
        # "timings" is the first generation request's (the server_timings_secondary medians use it); the
        # continuations after a plain-text </think> are in generation_requests, the decision read in timings_read
        self.calls.append({"timings": steps[0]["timings"], "generation_requests": steps,
                           "timings_read": rd.get("timings") if rd else None,
                           "tokens_cached": steps[0]["tokens_cached"], "tokens_evaluated": len(ids),
                           "reasoning_tokens": len(gen), "reasoning_ended": ended, "stop_type": steps[-1]["stop_type"],
                           "client_render_ns": render_ns})
        return {"choices": [{"message": {"role": "assistant", "content": (rd or {}).get("content", "")},
                             "logprobs": {"content": [{**first, "top_logprobs": top}]}}],
                "usage": {"prompt_tokens": len(ids), "completion_tokens": len(gen)}}


def reasoning_counts(rows: list[dict], cap: int) -> dict:
    """What the after-reasoning reading saw over the measured rows' calls."""
    calls = [c for r in rows for c in r.get("server") or []]
    return {"n_calls": len(calls), "n_calls_no_end": sum(not c["reasoning_ended"] for c in calls),
            "n_calls_at_cap": sum(c["reasoning_tokens"] >= cap for c in calls),
            "n_items_no_letter": sum(any(not c["reasoning_ended"] for c in r.get("server") or []) for r in rows),
            "max_tokens": max((c["reasoning_tokens"] for c in calls), default=0), "cap": cap}


def make_post(tok, conn, cache: bool, reading: str, cap: int):
    if reading == READING_AFTER:
        return ReasoningServerPost(tok, conn, cache, cap)
    if reading != READING_FIRST:
        raise Refused(f"--reading must be one of {READINGS}, got {reading!r}")
    return ServerPost(tok, conn, cache)


class ServerConn:
    """One kept-alive HTTP connection to the local llama-server; transport errors are ``Refused``."""

    def __init__(self, port: int):
        self.port = port
        self.c = http.client.HTTPConnection("127.0.0.1", port, timeout=600)

    def request(self, method: str, path: str, body: dict | None = None) -> tuple[int, dict | None]:
        data = json.dumps(body).encode("utf-8") if body is not None else None
        for attempt in (0, 1):
            try:
                self.c.request(method, path, body=data, headers={"Content-Type": "application/json"} if data else {})
                r = self.c.getresponse()
                raw = r.read()
                break
            except (http.client.RemoteDisconnected, BrokenPipeError, ConnectionResetError) as e:
                self.c.close()  # the server closed the kept-alive connection; reconnect once
                if attempt:
                    raise Refused(f"llama-server connection failed: {type(e).__name__}: {e}") from e
        try:
            return r.status, json.loads(raw) if raw else None
        except json.JSONDecodeError:
            return r.status, None

    def completion(self, body: dict) -> dict:
        status, resp = self.request("POST", "/completion", body)
        if status != 200 or not isinstance(resp, dict):
            raise Refused(f"llama-server /completion answered {status}: {str(resp)[:300]}")
        return resp

    def tokenize(self, text: str) -> list[int]:
        status, resp = self.request("POST", "/tokenize", {"content": text, "add_special": True, "parse_special": True})
        if status != 200 or not isinstance(resp, dict):
            raise Refused(f"llama-server /tokenize answered {status}: {str(resp)[:300]}")
        return list(resp["tokens"])

    def close(self):
        self.c.close()


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def server_argv(binary: str, gguf: str, port: int, ctx: int, threads: int, ngl: int) -> list[str]:
    return [binary, "-m", gguf, "--host", "127.0.0.1", "--port", str(port), "-c", str(ctx), "--parallel", "1",
            "--cache-ram", "0", "-t", str(threads), "-ngl", str(ngl), "--no-webui"]


class Server:
    """llama-server in its own process group; output to ``log_path`` (or nowhere)."""

    def __init__(self, argv: list[str], port: int, log_path: Path | None):
        self.argv, self.port, self.log_path = argv, port, log_path
        self.log = open(log_path, "wb") if log_path else None
        self.proc = subprocess.Popen(argv, stdout=self.log or subprocess.DEVNULL, stderr=subprocess.STDOUT,
                                     **edge_popen_kwargs())
        _register(self.proc.pid, True)
        self.stopped = False

    def wait_healthy(self) -> None:
        deadline = time.monotonic() + HEALTH_TIMEOUT_S
        while time.monotonic() < deadline:
            if self.proc.poll() is not None:
                raise Refused(f"llama-server exited {self.proc.returncode} before it was healthy: {self.log_tail()}")
            try:
                c = ServerConn(self.port)
                status, _ = c.request("GET", "/health")
                c.close()
                if status == 200:
                    return
            except (OSError, Refused):
                pass
            time.sleep(0.1)
        raise Refused(f"llama-server not healthy after {HEALTH_TIMEOUT_S} s: {self.log_tail()}")

    def log_tail(self, n: int = 2000) -> str:
        if not self.log:
            return "(no log in a real-set run)"
        self.log.flush()
        return self.log_path.read_bytes()[-n:].decode("utf-8", "replace")

    def stop(self) -> dict:
        """VmHWM (Linux) just before stopping, then SIGTERM and ``os.wait4``: the memory record."""
        vmhwm = None
        try:
            vmhwm = parse_vmhwm(Path(f"/proc/{self.proc.pid}/status").read_text())
        except OSError:
            pass
        self.proc.send_signal(signal.SIGTERM)
        deadline = time.monotonic() + STOP_TIMEOUT_S
        killed, ru = False, None
        while ru is None:
            pid, status, r = os.wait4(self.proc.pid, os.WNOHANG)
            if pid:
                ru, self.proc.returncode = r, os.waitstatus_to_exitcode(status)
                break
            if time.monotonic() > deadline and not killed:
                os.killpg(self.proc.pid, signal.SIGKILL)
                killed = True
            time.sleep(0.05)
        self.stopped = True
        _unregister(self.proc.pid)
        if self.log:
            self.log.close()
        rec = memory_record(maxrss_bytes(ru.ru_maxrss), vmhwm)
        rec["exit_code"] = self.proc.returncode
        rec["killed_after_timeout"] = killed
        return rec

    def kill(self) -> None:
        if not self.stopped:
            try:
                os.killpg(self.proc.pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass
            self.proc.wait()
            self.stopped = True
            _unregister(self.proc.pid)
        if self.log and not self.log.closed:
            self.log.close()


def load_tokenizer(path: str):
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    if not Path(path).is_dir():
        raise Refused(f"--tokenizer {path} is not a local directory (the tokenizer files the build used)")
    from transformers import AutoTokenizer  # noqa: PLC0415
    return AutoTokenizer.from_pretrained(path, local_files_only=True)


def llm_backend(post, model_id: str, shots):
    import tier1_llm as T1  # noqa: PLC0415  (pilot)
    return T1.LogprobsBackend(model_id, post=post, keep_alive=None, shots=shots, top_logprobs=N_PROBS)


def llm_prompts(be, post: ServerPost, recs: list[dict]) -> list[tuple[str, list[int]]]:
    """Every prompt the records send (the action question; the orientation question of an undirected item) as
    (text, ids); each must survive decode -> encode unchanged (the server tokenises the decoded string)."""
    import prompts as P  # noqa: PLC0415  (pilot)
    out = []
    for r in recs:
        qs = [(P.ACTION_QUESTION, P.ACTION_OPTIONS)]
        if r["undirected"]:
            qs.append((P.ORIENTATION_QUESTION, P.orientation_options(r["from"], r["to"])))
        for q, opts in qs:
            text, ids = post.prompt(be._messages(P.letter_prompt(r["rendering"], q, opts)))
            if list(post.tok(text, add_special_tokens=False)["input_ids"]) != ids:
                raise Refused(f"item {r['id']}: the rendered prompt does not survive decode -> encode")
            out.append((text, ids))
    return out


def check_server_tokens(conn, prompts: list[tuple[str, list[int]]]) -> int:
    """The server tokenises every prompt to the HF ids; refused otherwise. Returns the count checked."""
    for i, (text, ids) in enumerate(prompts):
        got = conn.tokenize(text)
        if got != ids:
            raise Refused(f"prompt {i}: llama-server tokenises it to {len(got)} ids that differ from the HF "
                          f"tokenizer's {len(ids)} (first difference at "
                          f"{next((k for k, (x, y) in enumerate(zip(got, ids)) if x != y), min(len(got), len(ids)))})")
    return len(prompts)


def binary_version(binary: str) -> str:
    try:
        p = subprocess.run([binary, "--version"], capture_output=True, text=True, timeout=60)
    except OSError as e:
        raise Refused(f"cannot run {binary} --version: {e}") from e
    return (p.stdout + p.stderr).strip()


def llm_reasons(a, pinned: bool, problems: list[str], record: dict) -> list[str]:
    """Why an LLM run is not confirmatory (empty: it is); module docstring 'Confirmatory'."""
    reasons = []
    if not pinned:
        reasons.append("llama-server is not at LLAMA_CPP.lock's commit (--allow-unpinned)")
    reasons += problems
    if record.get("tokenizer_pinned") is not True:
        reasons.append("the build's tokenizer files are not a pinned Hub snapshot (tokenizer_pinned false)")
    prov = record.get("provenance")
    if not isinstance(prov, dict):
        reasons.append("the build record has no checkpoint provenance (built before build_gguf.py recorded it)")
    elif prov.get("confirmatory") is not True:
        reasons.append(f"the build's checkpoint provenance ({prov.get('kind')!r}) is not confirmatory: "
                       + ("; ".join(prov.get("not_confirmatory_because") or []) or "no reason recorded"))
    if a.cache_prompt != "on":
        reasons.append("--cache-prompt off")
    ctx = DEFAULT_CTX if a.ctx is None else a.ctx
    if ctx != DEFAULT_CTX:
        reasons.append(f"--ctx {ctx} is not the default {DEFAULT_CTX}")
    if a.ngl > 0 and not a.tegrastats:
        reasons.append("--ngl > 0 without --tegrastats: GPU memory is not measured")
    return reasons


def measure_llm(a, items: dict, warm: dict, tmp: Path | None) -> dict:
    import prompting as PR  # noqa: PLC0415
    lock = read_flat_lock()
    version = binary_version(a.llama_server)
    pinned = check_pinned(version, lock, a.allow_unpinned)
    if not Path(a.gguf).is_file():
        raise Refused(f"--gguf {a.gguf} is not a file")
    if not a.build_record or not Path(a.build_record).is_file():
        raise Refused("--build-record <build.json written by build_gguf.py> is required")
    record = json.loads(Path(a.build_record).read_text(encoding="utf-8"))
    gguf_sha = file_sha256(a.gguf)
    problems = check_build_record(record, gguf_sha, a.tokenizer, lock)
    if problems and not a.allow_unpinned:
        raise Refused("the GGUF/tokenizer are not the build record's: " + "; ".join(problems) +
                      " (--allow-unpinned runs it with confirmatory: false)")
    reasons = llm_reasons(a, pinned, problems, record)
    shots = shot_ids = None
    if a.shots == 4:
        if not a.shots_train:
            raise Refused("--shots 4 needs --shots-train <split>/tier1/train.jsonl")
        try:
            train, _ = PR.load_file(a.shots_train, "train", 1)
            shots, shot_ids = PR.select_shots(train, items["records"])
        except PR.Refused as e:
            raise Refused(str(e)) from e
    cache = a.cache_prompt == "on"
    ctx = DEFAULT_CTX if a.ctx is None else a.ctx
    tok = load_tokenizer(a.tokenizer)
    model_id = f"gguf:{Path(a.gguf).name}"
    technique = f"gguf-{'4shot' if a.shots == 4 else 'zeroshot'}"
    reading, cap = a.reading, a.reasoning_cap
    probe = make_post(tok, None, cache, reading, cap)
    probe_be = llm_backend(probe.post, model_id, shots)
    prompts = llm_prompts(probe_be, probe, warm["records"] + items["records"])
    extra = cap + len(probe.sep_ids) + 1 if reading == READING_AFTER else 0  # the reasoning and the decision fit too
    longest = check_ctx([len(ids) + extra for _, ids in prompts], ctx) - extra
    threads = a.threads or nproc()
    pl = payload_for(items, warm, a.real_set_run, tokenizer=str(Path(a.tokenizer).resolve()), cache_prompt=cache,
                     shots=[list(s) for s in shots] if shots else None, model_id=model_id, technique=technique,
                     reading=reading, reasoning_cap=cap)
    _, base_mem = run_child("llm-baseline", pl)
    port = free_port()
    gguf_path = str(Path(a.gguf).resolve())  # the file hashed is the file served: no symlink retargeting in between
    argv = server_argv(a.llama_server, gguf_path, port, ctx, threads, a.ngl)
    sampler = TegraSampler(a.tegrastats) if a.tegrastats else None
    srv = conn = None
    tegra = None
    try:
        srv = Server(argv, port, (tmp / "server.log") if tmp is not None else None)
        srv.wait_healthy()
        conn = ServerConn(port)
        _, props = conn.request("GET", "/props")
        props = props or {}
        n_checked = check_server_tokens(conn, prompts)
        conn.close()
        conn = None
        res, client_mem = run_child("llm", {**pl, "port": port})
        srv_mem = srv.stop()
        if file_sha256(gguf_path) != gguf_sha:
            raise Refused(f"{gguf_path} changed while it was served; the measured model is not the hashed GGUF")
    finally:
        if conn is not None:
            conn.close()
        if srv is not None:
            srv.kill()
        if sampler is not None:
            tegra = sampler.stop()
    path_peak = srv_mem["peak_rss_bytes"] + client_mem["peak_rss_bytes"]
    memory = {"decision_path_peak_rss_bytes": path_peak,
              "increment_bytes": srv_mem["peak_rss_bytes"] + client_mem["peak_rss_bytes"] - base_mem["peak_rss_bytes"],
              "server_peak_rss_bytes": srv_mem["peak_rss_bytes"],
              "processes": {"server": srv_mem, "client": client_mem, "client_baseline": base_mem}}
    if tegra is not None:  # the same definition as the classical arm on the same machine
        memory.update(primary="tegrastats_peak_minus_baseline", primary_bytes=tegra["peak_minus_baseline_bytes"],
                      tegrastats=tegra)
    else:
        memory.update(primary="decision_path_peak_rss", primary_bytes=path_peak)
    import tokenizers  # noqa: PLC0415
    import transformers  # noqa: PLC0415
    return {"rows": res["rows"], "predictions": res["predictions"], "memory": memory, "model_id": model_id,
            "technique": technique, "seed": 0, "reasons": reasons,
            "arm_config": {"gguf": gguf_path, "gguf_sha256": gguf_sha, "reading": reading,
                           "reasoning_cap": cap if reading == READING_AFTER else None,
                           "after_reasoning_rule": AFTER_REASONING_RULE if reading == READING_AFTER else None,
                           "separator": ({"text": probe.sep, "token_ids": probe.sep_ids, "think_end_id": probe.end_id}
                                         if reading == READING_AFTER else None),
                           "build_record": {"path": str(Path(a.build_record).resolve()),
                                            "sha256": file_sha256(a.build_record), "problems": problems,
                                            "tokenizer_pinned": record.get("tokenizer_pinned"),
                                            "record": record},
                           "tokenizer": str(Path(a.tokenizer).resolve()),
                           "tokenizer_files": tokenizer_files(a.tokenizer),
                           "chat_template": PR.template_record(tok, False), "shots": a.shots, "shot_ids": shot_ids,
                           "shots_train": str(Path(a.shots_train).resolve()) if a.shots_train else None,
                           "cache_prompt": cache, "cache_ram": 0, "parallel": 1, "n_probs": N_PROBS, "n_predict": 1,
                           "temperature": 0,
                           "letter_rule": "tier1_llm.letter_probs on /completion completion_probabilities[0]."
                                          "top_logprobs (token, logprob); undirected: orientation call, option "
                                          "mass = min of the two",
                           "prompt_sha256": hashlib.sha256(PR.tier1_prompt_text("zeroshot" if a.shots == 0 else
                                                                                "4shot", shots).encode()).hexdigest(),
                           "prompts_tokenize_checked": n_checked, "ctx": ctx, "longest_prompt_tokens": longest,
                           "threads": threads, "ngl": a.ngl, "server_argv": argv,
                           "server_binary_sha256": file_sha256(a.llama_server), "server_version": version,
                           "props": {k: props.get(k) for k in ("build_info", "total_slots",
                                                               "default_generation_settings")},
                           "llama_cpp_lock": lock, "pinned": pinned, "client_torch_blocked": True,
                           "versions": {"transformers": transformers.__version__,
                                        "tokenizers": tokenizers.__version__}},
            "server_log": (tmp / "server.log") if tmp is not None else None}


# --- run ------------------------------------------------------------------------------------

def run(a) -> dict:
    out = Path(a.out)
    if out.exists():
        raise Refused(f"{out} exists; choose another --out")
    items = load_items(a.items, a.arm, a.real_set_run)
    warm = load_warmup(a.warmup_file, a.warmup, a.arm, items)
    started, t0 = _now(), time.perf_counter()
    tmp = None if a.real_set_run else Path(tempfile.mkdtemp(prefix="latency-"))  # real set: nothing on disk
    try:
        res = measure_classical(a, items, warm) if a.arm == "classical" else measure_llm(a, items, warm, tmp)
        wall = time.perf_counter() - t0
        rows = res["rows"]
        reasons = list(res["reasons"])
        if a.warmup < 1:
            reasons.append("--warmup 0: no warm-up")
        timed = measured_rows(rows)
        if len(timed) != len(items["ids"]):
            raise Refused(f"{len(timed)} measured rows for {len(items['ids'])} items")
        summary = {
            "task": "P-03 (plan Tasks 1.1, 2.2)", "arm": a.arm, "model_id": res["model_id"],
            "technique": res["technique"], "real_set_run": a.real_set_run,
            "confirmatory": not reasons, "confirmatory_reasons": reasons,
            "latency": {**stats_ms([r["latency_ns"] for r in timed]),
                        "definition": "end-to-end wall clock (time.perf_counter_ns), tier-1 record in hand to "
                                      "P(causal) and orientation out"},
            "warmup": {"n": a.warmup, "file": warm["path"], "sha256": warm["sha256"], "ids": warm["ids"]},
            "items": {"path": items["path"], "sha256": items["sha256"], "n": len(items["ids"]), "ids": items["ids"],
                      "n_skipped_not_tier1": items["n_skipped_not_tier1"], "freeze": items["freeze"]},
            "memory": res["memory"], "arm_config": res["arm_config"], "host": host_facts(),
            "energy": "out of scope (D-06: no power meter)", "argv": list(a.argv)}
        if a.arm == "llm":
            t = [c["timings"] for r in timed for c in r["server"] if c.get("timings")]
            summary["server_timings_secondary"] = {
                "n_calls": len(t), "median_prompt_ms": float(np.median([x["prompt_ms"] for x in t])) if t else None,
                "median_predicted_ms": float(np.median([x["predicted_ms"] for x in t])) if t else None,
                "median_client_render_ms": float(np.median([c["client_render_ns"] for r in timed
                                                            for c in r["server"]])) / 1e6}
            if res["arm_config"]["reading"] == READING_AFTER:
                summary["reasoning"] = reasoning_counts(timed, res["arm_config"]["reasoning_cap"])
        preds = None
        if not a.real_set_run:
            preds = res["predictions"]
            hs, _ = H.evaluate(H.load_dataset([a.items]), [dict(p) for p in preds])
            if len(hs["groups"]) != 1 or hs["groups"][0]["n"] != len(preds):
                raise Refused(f"the harness scored {[g.get('n') for g in hs['groups']]}, expected {len(preds)}")
        elif res["predictions"] is not None:
            raise Refused("a real-set child returned predictions")
        run_id = f"tier1-latency-{a.arm}-{res['technique']}"
        manifest = T.create_manifest(
            run_id=run_id, repo_dir=STUDY.parent, dataset_paths=[a.items, a.warmup_file], config=summary,
            seed=int(res["seed"]), technique=res["technique"], tier=TIER, model_id=res["model_id"],
            student_checkpoint_id=None, student_checkpoint_revision=None, wall_time_seconds=wall, gpu_hours=0.0,
            started_at=started, ended_at=_now(), status="finished")
        read = {items["path"]: items["sha256"], warm["path"]: warm["sha256"]}
        for row in manifest["datasets"]:
            if row["sha256"] != read[row["path"]]:
                raise Refused(f"{row['path']} changed while the harness read it")
        if not a.real_set_run:
            T.validate_heldout(manifest)
        lat_bytes = "".join(json.dumps(r, sort_keys=True) + "\n" for r in rows).encode("utf-8")
        pred_bytes = _C().predictions_bytes(preds) if preds is not None else None
        # ---- write ----
        made = False
        try:
            out.mkdir(parents=True)
            made = True
            (out / "latency.jsonl").write_bytes(lat_bytes)
            (out / "summary.json").write_text(json.dumps(summary, indent=1, sort_keys=True), encoding="utf-8")
            if pred_bytes is not None:
                pf, sf = out / "predictions.jsonl", out / "harness_summary.json"
                pf.write_bytes(pred_bytes)
                if H.main(["--dataset", a.items, "--dataset", a.warmup_file, "--predictions", str(pf),
                           "--out", str(sf)]) != 0:
                    raise Refused(f"harness refused {pf}")
                T.bind_summary(manifest, json.loads(sf.read_text(encoding="utf-8")), pf)
                manifest["harness_summary"] = {"path": str(sf.resolve()), "sha256": file_sha256(sf)}
                manifest["predictions_sha256"] = hashlib.sha256(pred_bytes).hexdigest()
                if a.arm == "llm":
                    shutil.copyfile(res["server_log"], out / "server.log")
            manifest["latency_jsonl_sha256"] = hashlib.sha256(lat_bytes).hexdigest()
            T.write_manifest(out / "manifest.json", manifest)
        except BaseException as e:
            if made:
                shutil.rmtree(out, ignore_errors=True)
            if isinstance(e, (ValueError, T.TrackingError, OSError)):
                raise Refused(f"writing failed, nothing kept: {type(e).__name__}: {e}") from e
            raise
        return summary
    finally:
        if tmp is not None:
            shutil.rmtree(tmp, ignore_errors=True)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("arm", nargs="?", choices=["classical", "llm"])
    ap.add_argument("--items")
    ap.add_argument("--out")
    ap.add_argument("--warmup-file", help="a train/val tier-1 file other than --items; its first --warmup items")
    ap.add_argument("--warmup", type=int, default=WARMUP)
    ap.add_argument("--real-set-run", action="store_true",
                    help="after the freeze only: the frozen candidates.jsonl; latency and memory, no predictions")
    ap.add_argument("--tegrastats", help="Jetson: path of the tegrastats binary to sample during the run")
    ap.add_argument("--run-dir", help="classical: a raw or temperature run directory of train/classical.py")
    ap.add_argument("--gguf", help="llm: the GGUF Q8_0 file (build_gguf.py)")
    ap.add_argument("--build-record", help="llm: the build.json build_gguf.py wrote for --gguf")
    ap.add_argument("--tokenizer", help="llm: the local directory of the tokenizer files the build used")
    ap.add_argument("--llama-server", help="llm: the llama-server binary built at LLAMA_CPP.lock")
    ap.add_argument("--shots", type=int, choices=[0, 4], default=0)
    ap.add_argument("--reading", choices=READINGS, default=READING_FIRST,
                    help="llm: first-token (thinking off, one token), or after-reasoning (D-19(ii): thinking on, "
                         "greedy reasoning until </think>, then the letter); must be the selected runs' reading")
    ap.add_argument("--reasoning-cap", type=int, default=REASONING_CAP,
                    help=f"llm --reading after-reasoning: most reasoning tokens (default {REASONING_CAP}, "
                         "score_checkpoint's)")
    ap.add_argument("--shots-train", help="llm --shots 4: <split>/tier1/train.jsonl")
    ap.add_argument("--cache-prompt", choices=["on", "off"], default="on")
    ap.add_argument("--threads", type=int, default=None, help="default: the CPUs this process may use")
    ap.add_argument("--ngl", type=int, default=0, help="layers on the GPU (99 on the Jetson)")
    ap.add_argument("--ctx", type=int, default=None, help=f"context size (default {DEFAULT_CTX}; another value is "
                                                          "not confirmatory)")
    ap.add_argument("--allow-unpinned", action="store_true",
                    help="accept another llama.cpp commit or an unverified build record (confirmatory: false)")
    ap.add_argument("--child", choices=["classical", "classical-baseline", "llm", "llm-baseline"],
                    help=argparse.SUPPRESS)
    ap.add_argument("--result-fd", type=int, help=argparse.SUPPRESS)
    return ap


# --- Task 2.2 results file (P-07b) ----------------------------------------------------------

TASK22_MACHINES = ("rpi4", "jetson_8gb")  # eval/stats.H1_MACHINES, the keys eval/analysis_run.load_latency checks
TASK22_RATIO = ("per LLM arm and machine: that arm's median latency per decision / GBT's median latency per decision, "
                "both measured on that machine; ratios[machine] = the minimum over the measured arms (H1 row: 'for "
                "every X ... latency ratio >= 100 on both machines'; stats.h1_verdict takes the minimum)")
TASK22_PLAN = ("Task 2.2: \"Build GBT and the best tier-1 LLM at each size (GGUF Q8_0) for RPi4 and Jetson 8 GB; "
               "measure median latency per decision over the real set\"; H1 row: \"For every tier-1 LLM arm X of "
               "Stages 1-2 ... latency ratio on RPi4 and Jetson 8 GB (Task 2.2)\"")
TASK22_CONFIRMATORY = ("true only when every result is confirmatory under this harness's rules (confirmatory_reasons "
                       "empty), each is a --real-set-run (Task 2.2: 'over the real set'), and GBT is the "
                       "classical-temperature run (train/classical.CONFIRMATORY_RULE)")
TASK22_MACHINE_RULE = ("rpi4: uname machine aarch64 and a device-tree (or cpu) model starting 'Raspberry Pi 4'; "
                       "jetson_8gb: uname machine aarch64, a device-tree model containing 'Jetson' and total memory "
                       "between 6 and 9 GiB")
GIB = 1 << 30


def machine_problem(machine: str, summary: dict):
    """Why a result's own host record is not ``machine`` (None when it is; ``TASK22_MACHINE_RULE``)."""
    h = summary.get("host") or {}
    u = h.get("uname") or {}
    dt, cpu, mem = h.get("device_tree_model") or "", h.get("cpu_model") or "", h.get("total_memory_bytes")
    if u.get("machine") != "aarch64":
        return f"uname machine {u.get('machine')!r} is not aarch64"
    if machine == "rpi4":
        if not (dt.startswith("Raspberry Pi 4") or cpu.startswith("Raspberry Pi 4")):
            return f"model {dt or cpu!r} is not a Raspberry Pi 4"
    elif "Jetson" not in dt:
        return f"device-tree model {dt!r} is not a Jetson"
    elif not (isinstance(mem, int) and 6 * GIB <= mem <= 9 * GIB):
        return f"total memory {mem!r} is not an 8 GB Jetson's"
    return None


def load_result(d: str | os.PathLike, role: str) -> dict:
    """One saved ``run`` output directory: ``summary.json`` equal to its manifest's config, ``latency.jsonl`` hashing
    to the manifest's ``latency_jsonl_sha256`` and giving the summary's median again. Returns the summary and the
    input digests. Anything malformed is ``Refused``."""
    rd = Path(d)
    try:
        sb, mb, lb = ((rd / n).read_bytes() for n in ("summary.json", "manifest.json", "latency.jsonl"))
        summary, man = json.loads(sb), json.loads(mb)
        T.validate_manifest(man)
        if man["config"] != summary:
            raise Refused(f"ratios: {role}: {rd}/summary.json is not its manifest's config")
        if man.get("latency_jsonl_sha256") != hashlib.sha256(lb).hexdigest():
            raise Refused(f"ratios: {role}: {rd}/latency.jsonl does not hash to its manifest's latency_jsonl_sha256")
        rows = [json.loads(x) for x in lb.decode("utf-8").splitlines() if x.strip()]
        again = stats_ms([r["latency_ns"] for r in measured_rows(rows)])["median_ms"]
        median = summary["latency"]["median_ms"]
        items = summary["items"]["sha256"]
    except Refused:
        raise
    except (OSError, ValueError, TypeError, KeyError, AttributeError, T.TrackingError) as e:
        raise Refused(f"ratios: {role}: {rd} is not a latency.py result directory ({type(e).__name__}: {e})") from e
    if again != median:
        raise Refused(f"ratios: {role}: the median of {rd}/latency.jsonl ({again}) is not the summary's {median}")
    if isinstance(median, bool) or not isinstance(median, (int, float)) or not math.isfinite(median) or median <= 0:
        raise Refused(f"ratios: {role}: median {median!r} is not a positive finite number")
    return {"summary": summary, "dir": str(rd.resolve()), "median_ms": float(median), "items_sha256": items,
            "sha256": {"summary.json": hashlib.sha256(sb).hexdigest(), "manifest.json": hashlib.sha256(mb).hexdigest(),
                       "latency.jsonl": hashlib.sha256(lb).hexdigest()}}


def _host(summary: dict) -> tuple:
    h = summary.get("host") or {}
    u = h.get("uname") or {}
    return (u.get("node"), u.get("machine"), h.get("cpu_model"), h.get("device_tree_model"))


def _selection(analysis_manifest: str, inputs: str, best_llms: str | None) -> dict:
    """The configurations results are bound to: the analysis manifest's ``selected_configs``
    (``eval/analysis_run.load_analysis_manifest``) and the analysis inputs spec that names each configuration's tier,
    model class and validation runs -- each run's manifest re-hashed to its selected ``manifest_sha256`` and of the
    spec's tier, so the tier-1 LLM configurations (the H1 arms) and the GBT configuration come from the analysis run,
    not from the operator. ``best_llms`` (a JSON list or object of config ids, its sha256 recorded) may only name
    tier-1 LLM configurations of that run."""
    if str(STUDY / "eval") not in sys.path:
        sys.path.insert(0, str(STUDY / "eval"))
    import analysis_run as AR  # noqa: PLC0415
    try:
        _, msha, sel = AR.load_analysis_manifest(analysis_manifest)
    except AR.Refused as e:
        raise Refused(f"ratios: {e}") from e
    try:
        spec = json.loads(Path(inputs).read_bytes())
        configs, gbt_config = spec["configs"], spec["gbt_config"]
        tiers, run_manifests = {}, {}
        for cid, c in configs.items():
            if cid not in sel:
                raise Refused(f"ratios: --inputs configuration {cid!r} is not a selected configuration")
            listed = [int(r["seed"]) for r in c["runs"]]
            chosen = sorted(int(sd) for sd in sel[cid]["runs"])
            if sorted(listed) != chosen:  # as analysis_run.check_spec: every selected run, each once, nothing else
                missing = sorted(set(chosen) - set(listed))
                extra = sorted(set(listed) - set(chosen))
                twice = sorted({sd for sd in listed if listed.count(sd) > 1})
                raise Refused(f"ratios: --inputs configuration {cid!r} seeds {sorted(listed)} are not the selected "
                              f"runs' seeds {chosen} (missing {missing}, not selected {extra}, listed twice {twice})")
            for r in c["runs"]:
                mb = (Path(r["run_dir"]) / "manifest.json").read_bytes()
                if hashlib.sha256(mb).hexdigest() != sel[cid]["runs"][str(r["seed"])]["manifest_sha256"] \
                        or str(json.loads(mb).get("tier")) != str(c["tier"]):
                    raise Refused(f"ratios: --inputs configuration {cid!r} seed {r['seed']}: its run {r['run_dir']} is "
                                  "not the selected run, or not of the configuration's tier")
                run_manifests.setdefault(cid, {})[str(r["seed"])] = json.loads(mb)
            tiers[cid] = (int(c["tier"]), c["model_class"])
    except Refused:
        raise
    except (OSError, ValueError, TypeError, KeyError, AttributeError) as e:
        raise Refused(f"ratios: --inputs {inputs} is not the analysis inputs spec for this manifest "
                      f"({type(e).__name__}: {e})") from e
    tier1_llm = sorted(c for c, (t, mc) in tiers.items() if t == 1 and mc == "llm")
    if gbt_config not in tiers or tiers[gbt_config] != (1, "classical"):
        raise Refused(f"ratios: --inputs gbt_config {gbt_config!r} is not a tier-1 classical configuration")
    out = {"analysis_manifest": {"path": str(Path(analysis_manifest).resolve()), "sha256": msha},
           "inputs": {"path": str(Path(inputs).resolve()), "sha256": file_sha256(inputs)}, "selected": sel,
           "tier1_llm": tier1_llm, "gbt_config": gbt_config, "arms": tier1_llm, "best_llms_file": None,
           "run_manifests": run_manifests}
    if best_llms:
        try:
            data = Path(best_llms).read_bytes()
            bl = json.loads(data)
        except (OSError, ValueError) as e:
            raise Refused(f"ratios: --best-llm-list {best_llms}: not readable JSON ({e})") from e
        if not isinstance(bl, (dict, list)) or not bl or not all(isinstance(c, str) for c in bl):
            raise Refused(f"ratios: --best-llm-list {best_llms} must be a non-empty list (or object) of config ids")
        bad = sorted(c for c in bl if c not in tier1_llm)
        if bad:
            raise Refused(f"ratios: --best-llm-list names {bad}, which are not tier-1 LLM configurations of this analysis "
                          f"run ({tier1_llm})")
        out["arms"] = sorted(bl)
        out["best_llms_file"] = {"path": str(Path(best_llms).resolve()), "sha256": hashlib.sha256(data).hexdigest()}
    return out


def _bind_gbt(sel: dict, summary: dict, where: str) -> tuple:
    """(config id, technique) of the analysis run's GBT configuration, whose selected run the result measured."""
    ac = summary.get("arm_config") or {}
    if summary.get("arm") != "classical" or ac.get("model") != "lgbm":
        raise Refused(f"ratios: {where}: a {summary.get('arm')!r} result of model {ac.get('model')!r}; GBT is the "
                      "LightGBM classical arm")
    cid = sel["gbt_config"]
    if not any(r.get("run_id") == ac.get("run_id") and r.get("manifest_sha256") == ac.get("run_manifest_sha256")
               for r in sel["selected"][cid]["runs"].values()):
        raise Refused(f"ratios: {where}: run {ac.get('run_id')!r} (manifest {str(ac.get('run_manifest_sha256'))[:12]}) "
                      f"is not a run of the analysis run's GBT configuration {cid!r}")
    return cid, sel["selected"][cid]["technique"]


PROMPTING_TIER1 = ("prompting-zeroshot", "prompting-4shot")  # train/prompting.TECHNIQUE's text variants measured here
TRAINED_TIER1 = ("sft", "distill-answer", "distill-reasoning", "dpo", "grpo")  # eval/analysis_run.TRAINED_TECHNIQUES
ARM_RULE = ("a configuration is a trained arm when its technique is one of TRAINED_TIER1 and every selected run is a "
            "scored checkpoint (config.lineage, train/score_checkpoint.py); a prompting arm when its technique is one "
            "of PROMPTING_TIER1 and no selected run has a lineage; every selected run's manifest technique is the "
            "configuration's; anything else (an unknown technique, a mix) is refused. Its reading is the selected "
            "runs' config.reading (one value, first-token or after-reasoning), and an after-reasoning arm's cap is "
            "their config.decoding.reasoning_cap. The --inputs spec lists every selected run of each configuration, "
            "each once and nothing else (as eval/analysis_run.check_spec), so every selected run is checked. What a "
            "measurement must reproduce from the selected runs: for both readings their one "
            "config.chat_template.chat_template_sha256 (every run records one 64-hex sha256, all the same); "
            "after-reasoning also their one config.separator; first-token also their one prompt_sha256 (64-hex), the sha256 "
            "of prompting.tier1_prompt_text, which train/prompting.py and train/score_checkpoint.py record for a "
            "first-token run as latency.py llm does (a scored checkpoint's training prompt hash is "
            "config.training_prompt_sha256, not compared here); an after-reasoning run's prompt_sha256 hashes the "
            "after-reasoning rule and cap as well, which a latency result does not record, so it is not compared")
SEED_RULE = ("first-token arms: one result per machine, built from any selected seed (one forward pass of a fixed "
             "shape: latency does not depend on the weights' values), the seed recorded; after-reasoning arms: one "
             "result per selected seed and machine (the reasoning length depends on the weights), every selected seed "
             "required, and the arm's ratio on a machine is the minimum over its seeds (the reading hardest for H1 "
             "to hold)")


def _bind_llm(sel: dict, cid: str, summary: dict, where: str) -> dict:
    """The configuration ``cid`` an LLM result is bound to: a tier-1 LLM configuration of the analysis run, its
    prompt variant the result's shots."""
    if summary.get("arm") != "llm":
        raise Refused(f"ratios: {where}: a {summary.get('arm')!r} result, not the llm arm")
    if cid not in sel["tier1_llm"]:
        raise Refused(f"ratios: {where}: configuration {cid!r} is not a tier-1 LLM configuration of this analysis run "
                      f"({sel['tier1_llm']}); a tier-2, classical or unselected configuration is never a latency arm")
    entry = sel["selected"][cid]
    shots = (summary.get("arm_config") or {}).get("shots")
    variant = "4shot" if shots == 4 else "zeroshot"
    if (entry.get("prompt_variant") or "zeroshot") != variant:
        raise Refused(f"ratios: {where}: configuration {cid!r} is prompt variant {entry.get('prompt_variant')!r}, the "
                      f"result was measured {variant}")
    return entry


SHA256_RE = re.compile(r"[0-9a-f]{64}")


def _str_or_none(v):
    """``v`` when it is a string, else None: what a run records, as a set element (a list or dict is unhashable)."""
    return v if isinstance(v, str) else None


def _sha_or_none(v):
    """``v`` when it is a lowercase 64-hex sha256, else None (an empty, short, non-hex or non-string value)."""
    return v if isinstance(v, str) and SHA256_RE.fullmatch(v) else None


def _arm(sel: dict, cid: str) -> dict:
    """{kind: trained|prompting, reading, cap, seeds, chat_template_sha256, and separator (after-reasoning) or
    prompt_sha256 (first-token)} of configuration ``cid`` from its selected runs (``ARM_RULE``). A malformed run
    manifest is ``Refused``, never a traceback."""
    try:
        return _arm_of(sel, cid)
    except Refused:
        raise
    except (TypeError, AttributeError, KeyError, ValueError) as e:
        raise Refused(f"ratios: configuration {cid!r}: a selected run manifest is malformed "
                      f"({type(e).__name__}: {e})") from e


def _arm_of(sel: dict, cid: str) -> dict:
    entry, runs = sel["selected"][cid], sel["run_manifests"].get(cid) or {}
    tech = entry["technique"]
    if not runs:
        raise Refused(f"ratios: configuration {cid!r}: no selected run in --inputs; its arm cannot be classified")
    techs = {str(m.get("technique")) for m in runs.values()}
    if techs != {tech}:
        raise Refused(f"ratios: configuration {cid!r}: its selected runs' techniques {sorted(techs)} are not the "
                      f"configuration's {tech!r}")
    lineage = [isinstance((m.get("config") or {}).get("lineage"), dict) for m in runs.values()]
    if tech in TRAINED_TIER1 and all(lineage):
        kind = "trained"
    elif tech in PROMPTING_TIER1 and not any(lineage):
        kind = "prompting"
    else:
        raise Refused(f"ratios: configuration {cid!r}: technique {tech!r} with {sum(lineage)} of {len(lineage)} "
                      f"selected runs a scored checkpoint is neither a trained nor a prompting arm ({ARM_RULE})")
    readings = {(m.get("config") or {}).get("reading") for m in runs.values()}
    caps = {((m.get("config") or {}).get("decoding") or {}).get("reasoning_cap") for m in runs.values()}
    if len(readings) != 1 or next(iter(readings)) not in READINGS:
        raise Refused(f"ratios: configuration {cid!r}: its selected runs' readings {sorted(map(str, readings))} are "
                      f"not one of {READINGS}")
    reading = next(iter(readings))
    cap = next(iter(caps)) if reading == READING_AFTER else None
    if reading == READING_AFTER and (len(caps) != 1 or not isinstance(cap, int) or isinstance(cap, bool)):
        raise Refused(f"ratios: configuration {cid!r}: its after-reasoning runs record reasoning caps {sorted(map(str, caps))}")
    out = {"kind": kind, "reading": reading, "cap": cap, "seeds": sorted(int(k) for k in runs)}
    # what the measurement must reproduce (ARM_RULE): the template, both readings
    tpls = {_str_or_none(((m.get("config") or {}).get("chat_template") or {}).get("chat_template_sha256"))
            for m in runs.values()}
    if len(tpls) != 1 or _sha_or_none(next(iter(tpls))) is None:
        raise Refused(f"ratios: configuration {cid!r}: its {reading} runs do not record one chat template sha256 "
                      f"(config.chat_template.chat_template_sha256; recorded: {sorted(map(str, tpls))})")
    out["chat_template_sha256"] = next(iter(tpls))
    if reading == READING_AFTER:  # the decision position
        seps = {json.dumps((m.get("config") or {}).get("separator"), sort_keys=True) for m in runs.values()}
        if len(seps) != 1 or json.loads(next(iter(seps))) is None:
            raise Refused(f"ratios: configuration {cid!r}: its after-reasoning runs do not record one separator "
                          "(config.separator)")
        out["separator"] = json.loads(next(iter(seps)))
    else:  # the prompt: prompting.tier1_prompt_text's sha256, as latency.py llm records it
        pshas = {_str_or_none(m.get("prompt_sha256")) for m in runs.values()}
        if len(pshas) != 1 or _sha_or_none(next(iter(pshas))) is None:
            raise Refused(f"ratios: configuration {cid!r}: its first-token runs do not record one prompt_sha256 "
                          f"(recorded: {sorted(map(str, pshas))})")
        out["prompt_sha256"] = next(iter(pshas))
    return out


CHAIN_RULE = ("each LLM result's build record is embedded in its summary and reproduces the recorded build record "
              "sha256 (canonical JSON, as build_gguf.py writes it); its Q8_0 output is the measured GGUF; its "
              "build.json, the GGUF and merge.json are re-hashed from their recorded paths when those exist on this "
              "machine (none is required: the result directories may be read elsewhere; the results file says which "
              "were); for a trained configuration its provenance is a merged checkpoint whose merge.json (embedded, "
              "reproducing its sha256) names the training run_id, training manifest sha256 and adapter sha256 of one "
              "of the configuration's selected validation runs (config.lineage, train/score_checkpoint.py) and that "
              "run's base, and whose files are the build's checkpoint files (checkpoint_sha256 without the tokenizer "
              "files and merge.json); for a prompting configuration its provenance is the pinned base snapshot of the "
              "configuration's base, the base of every selected run; the result's reading (and cap) are the "
              "configuration's")


def _canon_sha(obj) -> str:
    return hashlib.sha256(json.dumps(obj, indent=1, sort_keys=True).encode("utf-8")).hexdigest()


def _disk(path, want: str, what: str, where: str) -> bool:
    """True when ``path`` exists here and hashes to ``want`` (refused when it exists and does not); False when it is
    not on this machine."""
    if not isinstance(path, str) or not Path(path).is_file():
        return False
    if file_sha256(path) != want:
        raise Refused(f"ratios: {where}: {what} {path} on this machine does not hash to the recorded {str(want)[:12]}")
    return True


def _disk_record(disk: dict) -> dict:
    return {"verified_from_disk": disk, "rehashed_from_disk": sorted(k for k, v in disk.items() if v),
            "embedded_copies_only": sorted(k for k, v in disk.items() if not v)}


def _bind_chain(sel: dict, cid: str, arm: dict, summary: dict, where: str) -> tuple[dict, list]:
    """(the chain record, reasons the result is not confirmatory re-derived from its embedded build record): GGUF ->
    build record -> merge.json -> the selected validation run (``CHAIN_RULE``). Anything broken is ``Refused``."""
    try:
        return _chain(sel, cid, arm, summary, where)
    except Refused:
        raise
    except (TypeError, AttributeError, KeyError, ValueError) as e:
        raise Refused(f"ratios: {where}: malformed build record or provenance ({type(e).__name__}: {e})") from e


def _chain(sel: dict, cid: str, arm: dict, summary: dict, where: str) -> tuple[dict, list]:
    import build_gguf as BG  # noqa: PLC0415  (same directory; standard library only)
    ac = summary.get("arm_config") or {}
    br = ac.get("build_record") or {}
    rec = br.get("record")
    if not isinstance(rec, dict) or not isinstance(br.get("sha256"), str) or _canon_sha(rec) != br["sha256"]:
        raise Refused(f"ratios: {where}: the result carries no build record reproducing its build record sha256 "
                      f"{str(br.get('sha256'))[:12]}; the GGUF cannot be traced to its checkpoint ({CHAIN_RULE})")
    q8 = ((rec.get("outputs") or {}).get("q8_0") or {}).get("sha256")
    if rec.get("quant_type") != "Q8_0" or q8 != ac.get("gguf_sha256"):
        raise Refused(f"ratios: {where}: the measured GGUF {str(ac.get('gguf_sha256'))[:12]} is not the build record's "
                      f"Q8_0 output {str(q8)[:12]}")
    if ac.get("reading") != arm["reading"]:
        raise Refused(f"ratios: {where}: measured with reading {ac.get('reading')!r}; configuration {cid!r} was scored "
                      f"{arm['reading']!r} (latency.py --reading)")
    if arm["reading"] == READING_AFTER and ac.get("reasoning_cap") != arm["cap"]:
        raise Refused(f"ratios: {where}: reasoning cap {ac.get('reasoning_cap')!r}, the configuration's runs were "
                      f"scored with {arm['cap']!r}")
    if arm["reading"] == READING_AFTER and ac.get("separator") != arm["separator"]:
        raise Refused(f"ratios: {where}: separator {ac.get('separator')!r} at the decision position, the "
                      f"configuration's runs were scored with {arm['separator']!r}")
    tpl = ac.get("chat_template")
    tpl = tpl.get("chat_template_sha256") if isinstance(tpl, dict) else tpl  # a malformed record is named as it is
    if tpl != arm["chat_template_sha256"]:
        raise Refused(f"ratios: {where}: chat template sha256 {tpl!r} is not the scored runs' "
                      f"{arm['chat_template_sha256']!r}")
    if arm["reading"] == READING_FIRST and ac.get("prompt_sha256") != arm["prompt_sha256"]:
        raise Refused(f"ratios: {where}: prompt_sha256 {ac.get('prompt_sha256')!r} is not the scored runs' "
                      f"{arm['prompt_sha256']!r} (prompting.tier1_prompt_text: the prompt variant's text and shots)")
    prov = rec.get("provenance")
    if not isinstance(prov, dict):
        raise Refused(f"ratios: {where}: the build record has no provenance object")
    disk = {"build_record": _disk(br.get("path"), br["sha256"], "build.json", where),
            "gguf": _disk(ac.get("gguf"), ac.get("gguf_sha256"), "the GGUF", where)}
    why = []
    if prov.get("confirmatory") is not True:
        why.append(f"build provenance {prov.get('kind')!r} not confirmatory: "
                   + ("; ".join(prov.get("not_confirmatory_because") or []) or "no reason recorded"))
    if rec.get("tokenizer_pinned") is not True:
        why.append(f"the build's tokenizer is not pinned ({rec.get('tokenizer_not_pinned_because')})")
    if br.get("problems"):
        why.append("the GGUF/tokenizer were not the build record's: " + "; ".join(map(str, br["problems"])))
    if ac.get("pinned") is not True:
        why.append("llama-server was not at LLAMA_CPP.lock's commit")
    entry = sel["selected"][cid]
    runs = sel["run_manifests"].get(cid) or {}
    built = {n: h for n, h in (rec.get("checkpoint_sha256") or {}).items()
             if n not in TOKENIZER_FILES and n != BG.MERGE_NAME}
    if arm["kind"] == "trained":
        merge = prov.get("merge")
        if prov.get("kind") != "merged" or not isinstance(merge, dict):
            raise Refused(f"ratios: {where}: configuration {cid!r} is a trained arm ({entry['technique']}) but its GGUF "
                          f"was built from a {prov.get('kind')!r} checkpoint, not a merged one (merge.json)")
        if _canon_sha(merge) != prov.get("merge_json_sha256"):
            raise Refused(f"ratios: {where}: the build record's merge.json copy does not reproduce its "
                          "merge_json_sha256")
        if built != merge.get("files"):
            raise Refused(f"ratios: {where}: the build's checkpoint files are not merge.json's files; the merge record "
                          "is not the checkpoint that was converted")
        disk["merge_json"] = _disk(str(Path(rec.get("checkpoint") or "") / BG.MERGE_NAME) if rec.get("checkpoint")
                                   else None, prov["merge_json_sha256"], "merge.json", where)
        if merge.get("confirmatory") is not True:
            why.append("the merge is not confirmatory: " + ("; ".join(merge.get("not_confirmatory_because") or [])
                                                             or "no reason recorded"))
        if (merge.get("base") or {}).get("injected") is not False:
            why.append(f"the merge's base was injected ({(merge.get('base') or {}).get('injected')!r}), not the pin")
        if ((merge.get("base") or {}).get("files_check") or {}).get("pinned") is not True:
            why.append("the merge's base snapshot was not checked against PINNED_SNAPSHOTS.json (base.files_check "
                       f"{(merge.get('base') or {}).get('files_check')!r})")
        t, b = merge.get("training") or {}, merge.get("base") or {}
        mine = (t.get("run_id"), t.get("manifest_sha256"), t.get("adapter_sha256"))
        base = f"{b.get('repo')}@{b.get('revision')}"
        for seed, m in sorted(runs.items()):
            lin = (m.get("config") or {}).get("lineage") or {}
            if (lin.get("run_id"), lin.get("manifest_sha256"), lin.get("adapter_sha256")) == mine:
                if base != entry.get("base"):
                    raise Refused(f"ratios: {where}: the merge's base {base} is not configuration {cid!r}'s base "
                                  f"{entry.get('base')}")
                if f"{lin.get('student_checkpoint_id')}@{lin.get('student_checkpoint_revision')}" != base:
                    raise Refused(f"ratios: {where}: the merge's base {base} is not its validation run's base "
                                  f"{lin.get('student_checkpoint_id')}@{lin.get('student_checkpoint_revision')}")
                return ({"kind": "merged", "seed": int(seed), "training_run_id": mine[0],
                         "training_manifest_sha256": mine[1], "adapter_sha256": mine[2],
                         "merge_json_sha256": prov["merge_json_sha256"], "base": base, **_disk_record(disk)}, why)
        raise Refused(f"ratios: {where}: the GGUF's merged checkpoint (training run {mine[0]!r}, adapter "
                      f"{str(mine[2])[:12]}) is not the checkpoint of any selected validation run of configuration "
                      f"{cid!r}")
    base = f"{prov.get('repo')}@{prov.get('revision')}"
    if prov.get("kind") != "base":
        raise Refused(f"ratios: {where}: configuration {cid!r} is a prompting arm ({entry['technique']}) but its GGUF "
                      f"was built from a {prov.get('kind')!r} checkpoint, not the pinned base snapshot")
    if base != entry.get("base"):
        raise Refused(f"ratios: {where}: the GGUF's base snapshot {base} is not configuration {cid!r}'s base "
                      f"{entry.get('base')}")
    bad = sorted(s for s, m in runs.items()
                 if f"{m.get('student_checkpoint_id')}@{m.get('student_checkpoint_revision')}" != base)
    if bad:
        raise Refused(f"ratios: {where}: configuration {cid!r}'s selected run(s) of seed {bad} are not on the GGUF's "
                      f"base {base}")
    pinned = BG.pinned_files(prov.get("repo"), prov.get("revision"))
    if pinned is not None and BG.model_files(built) != BG.model_files(pinned):
        raise Refused(f"ratios: {where}: the build's checkpoint files are not the pinned snapshot's "
                      "(PINNED_SNAPSHOTS.json)")
    return {"kind": "base", "base": base, **_disk_record(disk)}, why


def task22(gbt: dict, llms: dict, analysis_manifest: str, inputs: str, best_llms: str | None = None) -> dict:
    """``gbt`` = {machine: dir}, ``llms`` = {machine: {config_id: [dir, ...]}} for both ``TASK22_MACHINES`` → the
    Task 2.2 file: per-arm ratios (LLM median / GBT median, same machine; an after-reasoning arm's is the minimum over
    its seeds, ``SEED_RULE``), ``ratios[machine]`` = their minimum."""
    if set(gbt) != set(TASK22_MACHINES) or set(llms) != set(TASK22_MACHINES):
        raise Refused(f"ratios: give GBT and LLM results for exactly {list(TASK22_MACHINES)}, got GBT {sorted(gbt)}, "
                      f"LLM {sorted(llms)}")
    llms = {m: {c: ([d] if isinstance(d, (str, os.PathLike)) else list(d)) for c, d in v.items()}
            for m, v in llms.items()}
    arms = {m: sorted(llms[m]) for m in TASK22_MACHINES}
    if not arms["rpi4"] or arms["rpi4"] != arms["jetson_8gb"]:
        raise Refused(f"ratios: the same LLM configurations must be measured on both machines, got {arms}")
    sel = _selection(analysis_manifest, inputs, best_llms)
    if arms["rpi4"] != sel["arms"]:
        raise Refused(f"ratios: measured LLM arms {arms['rpi4']}, required {sel['arms']} (every tier-1 LLM arm of the "
                      "analysis run, H1 row \"for every X\"; or exactly --best-llm-list)")
    kinds = {cid: _arm(sel, cid) for cid in arms["rpi4"]}
    by_arm, ratios, machines, why, items, gguf = {}, {}, {}, [], set(), {}
    gbt_cfg = set()
    for mach in TASK22_MACHINES:
        g = load_result(gbt[mach], f"{mach} gbt")
        cid_g, tech_g = _bind_gbt(sel, g["summary"], f"{mach} gbt")
        gbt_cfg.add(cid_g)
        rows = {"gbt": {"dir": g["dir"], "config_id": cid_g, "technique": tech_g, "median_ms": g["median_ms"],
                        "sha256": g["sha256"]}, "llm": {}}
        results = [("gbt", g)]
        if tech_g != "classical-temperature":
            why.append(f"{mach} gbt: technique {tech_g!r} is not the confirmatory classical-temperature run")
        by_arm[mach] = {}
        for cid in arms[mach]:
            arm = kinds[cid]
            dirs = llms[mach][cid]
            if len(set(map(str, dirs))) != len(dirs):
                raise Refused(f"ratios: {mach} llm {cid}: one result directory given twice")
            if arm["reading"] == READING_FIRST and len(dirs) != 1:
                raise Refused(f"ratios: {mach} llm {cid}: a first-token arm takes one result per machine, got "
                              f"{len(dirs)} ({SEED_RULE})")
            per_seed = {}
            for d in dirs:
                w = f"{mach} llm {cid}" + (f" ({Path(d).name})" if len(dirs) > 1 else "")
                ll = load_result(d, w)
                _bind_llm(sel, cid, ll["summary"], w)
                chain, cwhy = _bind_chain(sel, cid, arm, ll["summary"], w)
                why += [f"{w}: {r}" for r in cwhy]
                seed = chain.get("seed")
                if arm["reading"] == READING_AFTER and seed in per_seed:
                    raise Refused(f"ratios: {w}: two results of seed {seed}; one per selected seed ({SEED_RULE})")
                key = (cid, seed if arm["reading"] == READING_AFTER else None)
                sha = (ll["summary"].get("arm_config") or {}).get("gguf_sha256")
                if gguf.setdefault(key, sha) != sha or not sha:
                    raise Refused(f"ratios: configuration {cid!r}: the two machines measured different GGUFs "
                                  f"({gguf[key]} vs {sha}); one build per configuration (and seed)")
                if _host(g["summary"]) != _host(ll["summary"]):
                    raise Refused(f"ratios: {mach}: the GBT and {cid} results come from different hosts "
                                  f"({_host(g['summary'])} vs {_host(ll['summary'])}); the ratio is taken on one machine")
                per_seed[seed] = {"dir": ll["dir"], "model_id": ll["summary"].get("model_id"), "gguf_sha256": sha,
                                  "build_record": {k: v for k, v in ((ll["summary"].get("arm_config") or {})
                                                                     .get("build_record") or {}).items() if k != "record"},
                                  "chain": chain, "median_ms": ll["median_ms"],
                                  "ratio": ll["median_ms"] / g["median_ms"], "sha256": ll["sha256"]}
                results.append((f"llm {cid}" + (f" seed {seed}" if arm["reading"] == READING_AFTER else ""), ll))
            if arm["reading"] == READING_AFTER:
                if sorted(per_seed) != arm["seeds"]:
                    raise Refused(f"ratios: {mach} llm {cid}: an after-reasoning arm is measured at every selected seed "
                                  f"{arm['seeds']}, got {sorted(per_seed, key=str)} ({SEED_RULE})")
                by_arm[mach][cid] = min(r["ratio"] for r in per_seed.values())
                rows["llm"][cid] = {"reading": arm["reading"], "ratio": by_arm[mach][cid],
                                    "min_seed": min(per_seed, key=lambda s: (per_seed[s]["ratio"], s)),
                                    "seeds": {str(s): r for s, r in sorted(per_seed.items())}}
            else:
                (r,) = per_seed.values()
                by_arm[mach][cid] = r["ratio"]
                rows["llm"][cid] = {"reading": arm["reading"], **r}
        bad = machine_problem(mach, g["summary"])
        if bad:
            raise Refused(f"ratios: {mach}: the results' own host record is not this machine ({bad}; "
                          f"{TASK22_MACHINE_RULE})")
        for k, r in results:
            items.add(r["items_sha256"])
            s = r["summary"]
            if s.get("confirmatory") is not True:
                why.append(f"{mach} {k}: not confirmatory "
                           f"({'; '.join(s.get('confirmatory_reasons') or []) or 'no reason recorded'})")
            if s.get("real_set_run") is not True:
                why.append(f"{mach} {k}: not a --real-set-run (Task 2.2 measures over the real set)")
        ratios[mach] = min(by_arm[mach].values())
        rows["host"] = _host(g["summary"])
        rows["min_arm"] = min(by_arm[mach], key=lambda c: (by_arm[mach][c], c))
        machines[mach] = rows
    if len(set(gguf.values())) != len(gguf):
        raise Refused("ratios: two configurations (or seeds) name one GGUF; each is its own build")
    if len(gbt_cfg) != 1:
        raise Refused(f"ratios: the GBT results measured different configurations {sorted(gbt_cfg)}")
    if machines["rpi4"]["host"] == machines["jetson_8gb"]["host"]:
        raise Refused(f"ratios: the rpi4 and jetson_8gb results come from one host {machines['rpi4']['host']}")
    if len(items) != 1:
        raise Refused(f"ratios: the results measured different items files {sorted(items)}; Task 2.2 measures one "
                      "set (the real set) on both machines")
    return {"task": "2.2", "ratios": ratios, "ratios_by_arm": by_arm, "ratio_definition": TASK22_RATIO,
            "plan": TASK22_PLAN, "confirmatory": not why, "not_confirmatory_because": why,
            "confirmatory_rule": TASK22_CONFIRMATORY, "machine_rule": TASK22_MACHINE_RULE, "chain_rule": CHAIN_RULE,
            "arm_rule": ARM_RULE, "seed_rule": SEED_RULE,
            "arms": {c: {k: v for k, v in kinds[c].items()} for c in sorted(kinds)},
            "analysis_manifest": sel["analysis_manifest"], "inputs": sel["inputs"],
            "best_llm_list": sel["best_llms_file"], "arms_complete": sel["arms"] == sel["tier1_llm"],
            "gbt_config": next(iter(gbt_cfg)), "items_sha256": next(iter(items)), "machines": machines,
            "written_at": _now()}


def _machine_arg(v: str, with_config: bool) -> tuple:
    parts = v.split("=", 2 if with_config else 1)
    if len(parts) != (3 if with_config else 2) or parts[0] not in TASK22_MACHINES or not all(parts):
        raise Refused(f"ratios: {v!r} is not {'MACHINE=CONFIG_ID=DIR' if with_config else 'MACHINE=DIR'} with MACHINE "
                      f"one of {list(TASK22_MACHINES)}")
    return tuple(parts)


def ratios_main(argv) -> int:
    ap = argparse.ArgumentParser(prog="latency.py ratios",
                                 description="Task 2.2 results file for eval/analysis_run.py's h1_latency_results")
    ap.add_argument("--analysis-manifest", required=True,
                    help="the analysis run's manifest: GBT and LLM results are bound to its selected configurations")
    ap.add_argument("--inputs", required=True,
                    help="the analysis inputs spec (configs with tier, model_class and runs; gbt_config)")
    ap.add_argument("--best-llm-list", help="JSON list of config ids: a subset of the analysis run's tier-1 LLM "
                                            "configurations (the analysis run itself needs every one)")
    ap.add_argument("--gbt", action="append", default=[], help="MACHINE=DIR, once per machine")
    ap.add_argument("--llm", action="append", default=[],
                    help="MACHINE=CONFIG_ID=DIR, per LLM arm and machine (an after-reasoning arm: once per selected "
                         "seed)")
    ap.add_argument("--out", required=True, help="the results file (results/stage2/tier1_latency.json); must not exist")
    a = ap.parse_args(argv)
    try:
        gbt, llms = {}, {m: {} for m in TASK22_MACHINES}
        for v in a.gbt:
            m, d = _machine_arg(v, False)
            if m in gbt:
                raise Refused(f"ratios: --gbt {m} given twice")
            gbt[m] = d
        for v in a.llm:
            m, cid, d = _machine_arg(v, True)
            if d in llms[m].get(cid, []):
                raise Refused(f"ratios: --llm {m}={cid}={d} given twice")
            llms[m].setdefault(cid, []).append(d)
        rec = task22(gbt, llms, a.analysis_manifest, a.inputs, a.best_llm_list)
        try:
            fd = os.open(a.out, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
        except OSError as e:
            raise Refused(f"ratios: cannot create {a.out} ({e}); an existing results file is never overwritten") from e
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(rec, f, indent=1, sort_keys=True)
    except Refused as e:
        print(f"latency: {e}", file=sys.stderr)
        return 2
    print(json.dumps({"ratios": rec["ratios"], "confirmatory": rec["confirmatory"]}, sort_keys=True))
    return 0


def main(argv=None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if args[:1] == ["ratios"]:
        return ratios_main(args[1:])
    ap = build_parser()
    a = ap.parse_args(argv)
    a.argv = list(sys.argv[1:] if argv is None else argv)
    if a.child:  # the measured child: payload on stdin, result on --result-fd, everything else on stderr
        if a.result_fd is None:
            ap.error("--child needs --result-fd")
        out = os.fdopen(a.result_fd, "wb")
        os.dup2(2, 1)  # native writes to fd 1 go to stderr too
        sys.stdout = sys.stderr
        try:
            res = child_main(a.child, json.loads(sys.stdin.buffer.read()))
        except Refused as e:
            print(f"latency child: {e}", file=sys.stderr)
            return 2
        out.write(json.dumps(res).encode("utf-8"))
        out.close()
        return 0
    install_cleanup()
    try:
        if not (a.arm and a.items and a.out):
            ap.error("give the arm (classical|llm), --items and --out")
        if a.arm == "classical" and not a.run_dir:
            ap.error("classical needs --run-dir")
        if a.arm == "llm" and not (a.gguf and a.tokenizer and a.llama_server):
            ap.error("llm needs --gguf, --build-record, --tokenizer and --llama-server")
        summary = run(a)
    except Refused as e:
        print(f"latency: {e}", file=sys.stderr)
        return 2
    finally:
        kill_live()
    lat = summary["latency"]
    print(json.dumps({"arm": summary["arm"], "n": lat["n"], "median_ms": lat["median_ms"],
                      "memory_primary": summary["memory"]["primary"],
                      "memory_primary_bytes": summary["memory"]["primary_bytes"],
                      "confirmatory": summary["confirmatory"]}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
