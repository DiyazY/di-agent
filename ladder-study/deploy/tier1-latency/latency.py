"""Tier-1 edge latency and memory harness (backlog P-03): median latency per decision and peak resident memory
of one tier-1 arm on one machine.

    # classical arm: a saved Task 1.1 run (train/classical.py), raw or temperature variant
    python ladder-study/deploy/tier1-latency/latency.py classical --run-dir <results/stage1/classical/<run>> \
        --items <split>/tier1/val.jsonl --out <dir> [--warmup 3] [--tegrastats /usr/bin/tegrastats]
    # LLM arm: a GGUF Q8_0 (build_gguf.py) served by the pinned llama-server (LLAMA_CPP.lock)
    python ladder-study/deploy/tier1-latency/latency.py llm --gguf <model-Q8_0.gguf> --tokenizer <hf checkpoint dir> \
        --llama-server <llama.cpp>/build/bin/llama-server --items <split>/tier1/val.jsonl --out <dir> \
        [--shots 0|4 --shots-train <split>/tier1/train.jsonl] [--cache-prompt on|off] [--threads N] [--ngl 0|99] \
        [--ctx N] [--warmup 3] [--allow-unpinned] [--tegrastats /usr/bin/tegrastats]
    # after the real-set freeze only (STUDY.lock real_set_* filled): latency and memory, no predictions
    ... --items ladder-study/data/real/candidates.jsonl --real-set-run

Plan text (``small-models-review-ladder-plan.md``, frozen):

    Task 1.1: "Measure latency and memory on RPi4 and Jetson 8 GB"
    Task 2.2: "Build GBT and the best tier-1 LLM at each size (GGUF Q8_0) for RPi4 and Jetson 8 GB; measure median
               latency per decision over the real set"
    H1: "at >=100x lower median latency per decision on the same edge machine"
    Cost metric: "median latency per decision, peak resident memory"

Energy is out of scope (decision D-06: no power meter on the edge machines); nothing here estimates it.

Latency per decision
--------------------
End-to-end wall clock (``time.perf_counter_ns``) from "tier-1 record in hand" to "P(causal) and orientation out",
measured the same way for both arms; the harness's ``_prob`` (P(causal) from the prediction) is inside the span.

* **classical**: ``classical.raw_features`` via the saved model's ``p`` on one row (``classical.load_saved``, the files
  and sha256s of the run's manifest; a mismatch is refused), ``metrics.apply_temperature(p, T_all)`` for a
  temperature run, ``classical.orientations`` (the orienter runs only on an undirected item),
  ``classical.prediction``. The loop runs in a child process (this module re-invoked with ``--child classical``).
* **llm**: ``pilot/tier1_llm.LogprobsBackend`` itself builds the messages (system ``LOGPROBS_SYSTEM``, the text-v2
  rendering + lettered options, the 4 shots as earlier turns) and makes the undirected item's second (orientation)
  call; its ``post`` is ``ServerPost.post``, which renders the messages with ``rollout.context_ids`` (the HF
  tokenizer's Qwen3 chat template, ``enable_thinking=False``, generation prompt; tokenizer loaded from a local path,
  offline), decodes those ids to the raw prompt string, and POSTs ``/completion`` to a localhost ``llama-server``
  over one kept-alive HTTP connection with ``n_predict: 1``, ``n_probs: 10``, ``temperature: 0`` and
  ``cache_prompt``. ``tier1_llm.letter_probs`` is applied to the returned top 10 (trim " ).:\\n\\t", sum per letter,
  normalise; option mass = the summed letter probability; undirected: the minimum of the two calls), then
  ``prompting.tier1_prediction``. Everything from rendering to P(causal) is inside the span.
  Response fields used, read from ``tools/server/server-task.cpp`` at b13761 (``to_json_non_oaicompat``,
  ``completion_token_output::probs_vector_to_json``) and checked against a live server:
  ``completion_probabilities[0].top_logprobs[*].token`` / ``.logprob`` (pre-sampling probabilities, since
  ``post_sampling_probs`` defaults to false; a probability 0 is sent as the lowest float, not null),
  ``content``, ``tokens_evaluated`` (prompt tokens; must equal the HF tokenizer's count, otherwise the server saw a
  different prompt and the run is refused), ``tokens_predicted``, ``tokens_cached`` and ``timings``
  (``cache_n``, ``prompt_n``, ``prompt_ms``, ``predicted_n``, ``predicted_ms``). Server-side timings are a
  secondary field per call, never the reported latency.

The items are one tier-1 JSONL in file order (path, sha256 and ordered ids recorded). The first ``--warmup`` items
(default 3) are run and excluded from the statistics (their ids recorded). Reported: n, median, p10, p90 (linear
interpolation, numpy's default), mean, min and max in ms; every item's latency goes to ``latency.jsonl``.
``--cache-prompt`` defaults to on: llama-server's prefix cache is the LLM's favourable deployable setting, so a
confirmed H1 latency ratio cannot come from a handicapped LLM.

Peak memory
-----------
* **llm**: ``llama-server`` is a child process. On Linux ``VmHWM`` is read from ``/proc/<pid>/status`` just before it
  is stopped. On every OS ``ru_maxrss`` of that child is taken from ``os.wait4`` when it exits (the per-child form of
  ``getrusage(RUSAGE_CHILDREN)``, which is also recorded but is a maximum over every child this process has waited
  for), normalised to bytes (darwin reports bytes, Linux KiB). Primary = VmHWM on Linux, ru_maxrss elsewhere;
  ``memory.primary`` says which.
* **classical**: the timed loop runs in a child process, measured the same way (its own VmHWM on Linux, read before it
  exits; its ``wait4`` ru_maxrss everywhere). A **baseline child** imports the same modules, parses the same items
  and loads no model; both are reported and the model's increment is the difference.
* **Jetson**: CUDA allocations do not show in RSS. ``--tegrastats <binary>`` samples ``tegrastats`` during the run and
  records peak system RAM ("RAM used/totalMB") minus the first sample before the measured process started.

Server settings: ``--threads`` (default ``os.cpu_count()``), ``--ngl`` (default 0; 99 on the Jetson), ``--ctx`` (default:
the longest prompt of the item list + 1 predicted token + ``CTX_MARGIN``, rounded up to 256; a given ``--ctx`` that a
prompt does not fit is refused), one slot (``-np 1``), the web UI off. Recorded: the full argv, the binary's sha256,
its ``--version`` output, ``/props`` ``build_info``, the GGUF sha256, host facts (uname, CPU model, total memory,
``os.cpu_count``). A reported llama.cpp commit other than ``LLAMA_CPP.lock``'s is refused unless ``--allow-unpinned``,
which sets ``confirmatory: false``.

Guards (house style of ``train/classical.py`` / ``train/prompting.py``)
---------------------------------------------------------------------
* Without ``--real-set-run`` the items file must be ``<split>/tier1/train.jsonl`` or ``.../val.jsonl``
  (``classical.check_path``: a test, held-out or real path is refused before it is opened) and every record passes
  ``classical.check_eligible`` (training families, no real record, a labelled tier-1 review item, not tier-0
  settled, not composition); the LLM arm also ``prompting.check_tier1_eligible`` (a text-v2 rendering). 4-shot shots
  come from ``prompting.load_file(<train>, "train", 1)`` and ``prompting.select_shots`` (a val file or a shot id
  among the items is refused).
* ``--real-set-run`` requires STUDY.lock's freeze fields (``real_set_candidates_sha256``, ``real_set_frozen``) to be
  filled and the items file to be the frozen ``candidates.jsonl`` (``harness._verify_frozen_bytes``); its tier-1
  items are the records not settled by tier 0 and not composition. It writes **no predictions** (latency and
  memory only; the real set is scored once, in P-07) and no server log.
* Everything is computed before ``--out`` is made; an existing ``--out`` is refused; a refusal exits 2 with a
  message. Outputs: ``summary.json``, ``latency.jsonl``, ``manifest.json`` (``track.create_manifest``), and without
  ``--real-set-run`` also ``predictions.jsonl`` (harness schema, deterministic: no timing fields; not a study
  result), ``harness_summary.json`` (``eval/harness.py`` in-process, bound with ``track.bind_summary``) and, for the
  LLM arm, ``server.log``.
"""

from __future__ import annotations

import argparse
import hashlib
import http.client
import json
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
for _d in (STUDY / "train",):
    if str(_d) not in sys.path:
        sys.path.insert(0, str(_d))

import numpy as np  # noqa: E402

import classical as C  # noqa: E402  (train/classical.py; puts eval/, track/ and pilot/ on sys.path)
import harness as H  # noqa: E402
import metrics as M  # noqa: E402
import track as T  # noqa: E402

LOCK = HERE / "LLAMA_CPP.lock"
WARMUP = 3
CTX_MARGIN = 64
CTX_ROUND = 256
N_PROBS = 10  # tier1_llm / logprobs.go: top_logprobs 10
HEALTH_TIMEOUT_S = 300.0
STOP_TIMEOUT_S = 30.0
TIER = 1


class Refused(RuntimeError):
    """The harness will not run on these inputs."""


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
        raise Refused("no timed items after the warm-up; give more items or a smaller --warmup")
    a = np.asarray(latencies_ns, dtype=float) / 1e6
    return {"n": int(a.size), "median_ms": float(np.median(a)), "p10_ms": float(np.percentile(a, 10)),
            "p90_ms": float(np.percentile(a, 90)), "mean_ms": float(a.mean()), "min_ms": float(a.min()),
            "max_ms": float(a.max()), "percentile_method": "numpy linear interpolation"}


def split_warmup(rows: list[dict], warmup: int) -> tuple[list[dict], list[dict]]:
    if isinstance(warmup, bool) or not isinstance(warmup, int) or warmup < 0:
        raise Refused(f"--warmup must be an integer >= 0, got {warmup!r}")
    return rows[:warmup], rows[warmup:]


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


def ctx_for(prompt_lengths: list[int], ctx: int | None) -> tuple[int, int]:
    """(context size, longest prompt). ``ctx`` None: longest + 1 + margin rounded up to ``CTX_ROUND``; a given
    ``ctx`` the longest prompt (plus its one predicted token) does not fit is refused."""
    if not prompt_lengths:
        raise Refused("no prompts")
    need = max(prompt_lengths) + 1
    if ctx is None:
        return -(-(need + CTX_MARGIN) // CTX_ROUND) * CTX_ROUND, max(prompt_lengths)
    if ctx < need:
        raise Refused(f"--ctx {ctx} does not fit the longest prompt ({max(prompt_lengths)} tokens + 1 predicted)")
    return ctx, max(prompt_lengths)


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


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def host_facts() -> dict:
    u = platform.uname()
    cpu = mem = None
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
    except (OSError, ValueError):
        pass
    return {"uname": {"system": u.system, "node": u.node, "release": u.release, "version": u.version,
                      "machine": u.machine}, "cpu_model": cpu or u.processor or None, "total_memory_bytes": mem,
            "nproc": os.cpu_count(), "python": platform.python_version()}


# --- items ------------------------------------------------------------------------------

def check_freeze(path: str, data: bytes) -> dict:
    """``--real-set-run``: STUDY.lock's freeze fields filled and ``data`` the frozen candidates file."""
    import config  # noqa: PLC0415  (train/config.py)
    lock = config.read_lock()
    missing = [k for k in ("real_set_candidates_sha256", "real_set_frozen") if not lock.get(k)]
    if missing:
        raise Refused(f"--real-set-run: the real set is not frozen (STUDY.lock {missing} empty; realset/README.md "
                      "'Freeze procedure')")
    try:
        H._verify_frozen_bytes(path, data)
    except H.HeldOutError as e:
        raise Refused(f"--real-set-run: {e}") from e
    return {k: lock[k] for k in ("real_set_candidates_sha256", "real_set_frozen")}


def real_tier1(rec: dict) -> bool:
    """A real candidate the tier-1 decider would see: not settled by tier 0, not a composition candidate."""
    if H._tier0(rec) is not None:
        return False
    return M.candidate_label(rec["label"], rec.get("label_reverse"), bool(rec["undirected"])) != M.COMPOSITION


def load_items(path: str, arm: str, real_set_run: bool) -> dict:
    """The item list: records in file order, the file's sha256, the freeze record (real) and skipped counts."""
    freeze, skipped = None, 0
    if real_set_run:
        data = Path(path).read_bytes()
        freeze = check_freeze(path, data)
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


# --- classical ----------------------------------------------------------------------------

def load_classical(run_dir: str | os.PathLike) -> dict:
    """The saved model and orienter of a raw or temperature Task 1.1 run, hashes checked against its manifest."""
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
        data = f.read_bytes()
        sha = hashlib.sha256(data).hexdigest()
        if sha != cfg["artifacts"][role]["sha256"]:
            raise Refused(f"{f} does not match the sha256 its manifest records; refused")
        loaded[role] = C.load_saved(f, cfg["model"], C.CAUSAL if role == "model" else C.ORIENT)
        art[role] = {"path": str(f.resolve()), "sha256": sha}
    return {"model": loaded["model"], "orienter": loaded["orienter"], "kind": cfg["model"],
            "technique": cfg["technique"], "model_id": man["model_id"], "seed": man["seed"],
            "T_all": cfg["calibration"]["T_all"], "artifacts": art, "manifest_sha256": file_sha256(mpath),
            "run_id": man["run_id"]}


def classical_decide(saved: dict, rec: dict) -> tuple[dict, M.CausalProb]:
    """One decision: P(causal) (temperature-scaled for a temperature run), orientation, the prediction."""
    p = float(saved["model"].p([rec])[0])
    if saved["technique"] == C.TECH_TEMP:
        p = float(M.apply_temperature(np.array([p]), saved["T_all"])[0])
    orient = C.orientations(saved["orienter"], [rec])[0]
    pred = C.prediction(rec, saved["model_id"], saved["seed"], saved["technique"], p, orient)
    return pred, H._prob(pred, bool(rec["undirected"]))


def _read_items_checked(items: str, sha: str) -> list[dict]:
    data = Path(items).read_bytes()
    if hashlib.sha256(data).hexdigest() != sha:
        raise Refused(f"{items} changed since the parent read it")
    return [json.loads(x) for x in data.decode("utf-8").splitlines() if x.strip()]


def _self_peak() -> dict:
    out = {"ru_maxrss_bytes": maxrss_bytes(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)}
    try:
        out["vmhwm_bytes"] = parse_vmhwm(Path("/proc/self/status").read_text())
    except OSError:
        out["vmhwm_bytes"] = None
    return out


def child_main(kind: str, run_dir: str | None, items: str, sha: str, ids: list[str], out: str) -> int:
    """The measured child: ``classical`` times every item; ``baseline`` imports the same modules (this module, so
    the same ``classical``/``harness``/``metrics``/``track``), parses the same items and loads no model."""
    by_id = {r["id"]: r for r in _read_items_checked(items, sha)}
    recs = [by_id[i] for i in ids]
    res = {"kind": kind, "n": len(recs)}
    if kind == "classical":
        saved = load_classical(run_dir)
        rows, preds = [], []
        for i, rec in enumerate(recs):
            t0 = time.perf_counter_ns()
            pred, _pc = classical_decide(saved, rec)
            dt = time.perf_counter_ns() - t0
            rows.append({"index": i, "item_id": rec["id"], "latency_ns": dt, "n_calls": 1})
            preds.append(pred)
        res.update(rows=rows, predictions=preds)
    res["self_peak"] = _self_peak()
    Path(out).write_text(json.dumps(res), encoding="utf-8")
    return 0


def run_child(argv: list[str], tegrastats: str | None) -> tuple[dict, dict]:
    """Run a child, wait for it with ``os.wait4``; (its JSON result, its memory record)."""
    fd, out = tempfile.mkstemp(prefix="latency-child-", suffix=".json")
    os.close(fd)
    try:
        sampler = TegraSampler(tegrastats) if tegrastats else None
        proc = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), *argv, "--child-out", out])
        _, status, ru = os.wait4(proc.pid, 0)
        proc.returncode = os.waitstatus_to_exitcode(status)
        tegra = sampler.stop() if sampler else None
        if proc.returncode != 0:
            raise Refused(f"the measured child {argv[:2]} exited {proc.returncode}; see its message above")
        res = json.loads(Path(out).read_text(encoding="utf-8"))
    finally:
        Path(out).unlink(missing_ok=True)
    mem = memory_record(maxrss_bytes(ru.ru_maxrss), res["self_peak"].get("vmhwm_bytes"), tegra)
    mem["child_self_ru_maxrss_bytes"] = res["self_peak"]["ru_maxrss_bytes"]
    return res, mem


def memory_record(wait4_maxrss: int, vmhwm: int | None, tegra: dict | None) -> dict:
    primary = "vmhwm" if vmhwm is not None else "ru_maxrss"
    rec = {"primary": primary, "peak_rss_bytes": vmhwm if vmhwm is not None else wait4_maxrss,
           "vmhwm_bytes": vmhwm, "ru_maxrss_bytes": wait4_maxrss, "ru_maxrss_source": "os.wait4 of this child",
           "rusage_children_ru_maxrss_bytes": maxrss_bytes(resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss),
           "units_note": "ru_maxrss normalised to bytes (darwin bytes, linux KiB)"}
    if tegra is not None:
        rec["tegrastats"] = tegra
    return rec


class TegraSampler:
    """``tegrastats`` running during a measured span; lines kept for ``tegra_peak``. The first sample is taken
    before the measured process starts (the baseline)."""

    def __init__(self, binary: str, interval_ms: int = 100):
        self.lines: list[str] = []
        self.proc = subprocess.Popen([binary, "--interval", str(interval_ms)], stdout=subprocess.PIPE, text=True)
        self._t = threading.Thread(target=self._read, daemon=True)
        self._t.start()
        deadline = time.monotonic() + 10
        while not any(parse_tegrastats(x) for x in self.lines):
            if time.monotonic() > deadline or self.proc.poll() is not None:
                self.proc.kill()
                raise Refused(f"{binary} gave no RAM sample within 10 s")
            time.sleep(0.05)

    def _read(self):
        for line in self.proc.stdout:
            self.lines.append(line)

    def stop(self) -> dict:
        self.proc.terminate()
        try:
            self.proc.wait(5)
        except subprocess.TimeoutExpired:
            self.proc.kill()
        self._t.join(5)
        return tegra_peak(self.lines)


def measure_classical(a, items: dict) -> dict:
    saved = load_classical(a.run_dir)  # refuse a sha mismatch before any child runs
    fd, ids_file = tempfile.mkstemp(prefix="latency-ids-", suffix=".json")
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump(items["ids"], f)
    try:
        common = ["--items", items["path"], "--items-sha256", items["sha256"], "--ids-file", ids_file]
        base, base_mem = run_child(["--child", "baseline", *common], a.tegrastats)
        res, mem = run_child(["--child", "classical", "--run-dir", str(a.run_dir), *common], a.tegrastats)
    finally:
        Path(ids_file).unlink(missing_ok=True)
    for r in res["rows"]:
        r["latency_ms"] = r["latency_ns"] / 1e6
    return {"rows": res["rows"], "predictions": res["predictions"],
            "memory": {**mem, "baseline": base_mem,
                       "model_increment_bytes": mem["peak_rss_bytes"] - base_mem["peak_rss_bytes"]},
            "model_id": saved["model_id"], "technique": saved["technique"], "seed": saved["seed"],
            "arm_config": {"run_dir": str(Path(a.run_dir).resolve()), "run_id": saved["run_id"],
                           "run_manifest_sha256": saved["manifest_sha256"], "model": saved["kind"],
                           "artifacts": saved["artifacts"], "T_all": saved["T_all"],
                           "temperature_applied": saved["technique"] == C.TECH_TEMP,
                           "versions": C.versions([saved["kind"]])},
            "confirmatory": True}


# --- LLM ------------------------------------------------------------------------------------

class ServerPost:
    """The ``post`` of ``tier1_llm.LogprobsBackend``: answers its OpenAI-shaped request from llama-server's
    ``/completion`` (module docstring). ``calls`` collects each call's server-side timings."""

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
        text, ids = self.prompt(body["messages"])
        resp = self.conn.completion(self.body(text))
        if resp.get("tokens_evaluated") != len(ids):
            raise Refused(f"llama-server evaluated {resp.get('tokens_evaluated')} prompt tokens, the HF tokenizer "
                          f"rendered {len(ids)}: the server did not see the rendered prompt")
        cp = resp.get("completion_probabilities") or []
        if not cp:
            raise Refused("llama-server returned no completion_probabilities (n_probs ignored?)")
        top = [{"token": t["token"], "logprob": float(t["logprob"])} for t in cp[0].get("top_logprobs") or []]
        self.calls.append({"timings": resp.get("timings"), "tokens_cached": resp.get("tokens_cached"),
                           "tokens_evaluated": resp.get("tokens_evaluated")})
        return {"choices": [{"message": {"role": "assistant", "content": resp.get("content", "")},
                             "logprobs": {"content": [{"token": cp[0].get("token"), "logprob": cp[0].get("logprob"),
                                                       "top_logprobs": top}]}}],
                "usage": {"prompt_tokens": resp.get("tokens_evaluated"),
                          "completion_tokens": resp.get("tokens_predicted")}}


class ServerConn:
    """One kept-alive HTTP connection to the local llama-server."""

    def __init__(self, port: int):
        self.port = port
        self.c = http.client.HTTPConnection("127.0.0.1", port, timeout=600)

    def request(self, method: str, path: str, body: dict | None = None) -> tuple[int, dict | None]:
        data = json.dumps(body).encode("utf-8") if body is not None else None
        self.c.request(method, path, body=data, headers={"Content-Type": "application/json"} if data else {})
        r = self.c.getresponse()
        raw = r.read()
        try:
            return r.status, json.loads(raw) if raw else None
        except json.JSONDecodeError:
            return r.status, None

    def completion(self, body: dict) -> dict:
        status, resp = self.request("POST", "/completion", body)
        if status != 200 or not isinstance(resp, dict):
            raise Refused(f"llama-server /completion answered {status}: {str(resp)[:300]}")
        return resp

    def close(self):
        self.c.close()


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def server_argv(binary: str, gguf: str, port: int, ctx: int, threads: int, ngl: int) -> list[str]:
    return [binary, "-m", gguf, "--host", "127.0.0.1", "--port", str(port), "-c", str(ctx), "-np", "1",
            "-t", str(threads), "-ngl", str(ngl), "--no-webui"]


class Server:
    def __init__(self, argv: list[str], port: int, log_path: Path, tegrastats: str | None):
        self.argv, self.port, self.log_path = argv, port, log_path
        self.sampler = TegraSampler(tegrastats) if tegrastats else None
        self.log = open(log_path, "wb")
        self.proc = subprocess.Popen(argv, stdout=self.log, stderr=subprocess.STDOUT)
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
            except OSError:
                pass
            time.sleep(0.1)
        raise Refused(f"llama-server not healthy after {HEALTH_TIMEOUT_S} s: {self.log_tail()}")

    def log_tail(self, n: int = 2000) -> str:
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
        ru = None
        while ru is None:
            pid, status, r = os.wait4(self.proc.pid, os.WNOHANG)
            if pid:
                ru, self.proc.returncode = r, os.waitstatus_to_exitcode(status)
            elif time.monotonic() > deadline:
                self.proc.kill()
            else:
                time.sleep(0.05)
        self.stopped = True
        self.log.close()
        tegra = self.sampler.stop() if self.sampler else None
        rec = memory_record(maxrss_bytes(ru.ru_maxrss), vmhwm, tegra)
        rec["exit_code"] = self.proc.returncode
        return rec

    def kill(self) -> None:
        if not self.stopped and self.proc.poll() is None:
            self.proc.kill()
            self.proc.wait()
        if self.sampler:
            try:
                self.sampler.proc.kill()
            except OSError:
                pass
        self.log.close()


def load_tokenizer(path: str):
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    if not Path(path).is_dir():
        raise Refused(f"--tokenizer {path} is not a local directory (the HF checkpoint the GGUF was built from)")
    from transformers import AutoTokenizer  # noqa: PLC0415
    return AutoTokenizer.from_pretrained(path, local_files_only=True)


def llm_backend(post, model_id: str, shots):
    import tier1_llm as T1  # noqa: PLC0415  (pilot)
    return T1.LogprobsBackend(model_id, post=post, keep_alive=None, shots=shots, top_logprobs=N_PROBS)


def llm_prompts(be, post: ServerPost, recs: list[dict]) -> list[list[int]]:
    """Every prompt the item list sends (the action question; the orientation question of an undirected item), as
    token ids. Each must survive decode -> encode unchanged (the server tokenizes the decoded string)."""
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
            out.append(ids)
    return out


def binary_version(binary: str) -> str:
    try:
        p = subprocess.run([binary, "--version"], capture_output=True, text=True, timeout=60)
    except OSError as e:
        raise Refused(f"cannot run {binary} --version: {e}") from e
    return (p.stdout + p.stderr).strip()


def measure_llm(a, items: dict, tmp: Path) -> dict:
    import prompting as PR  # noqa: PLC0415
    lock = read_flat_lock()
    version = binary_version(a.llama_server)
    pinned = check_pinned(version, lock, a.allow_unpinned)
    if not Path(a.gguf).is_file():
        raise Refused(f"--gguf {a.gguf} is not a file")
    gguf_sha = file_sha256(a.gguf)
    shots = shot_ids = None
    if a.shots == 4:
        if not a.shots_train:
            raise Refused("--shots 4 needs --shots-train <split>/tier1/train.jsonl")
        try:
            train, _ = PR.load_file(a.shots_train, "train", 1)
            shots, shot_ids = PR.select_shots(train, items["records"])
        except PR.Refused as e:
            raise Refused(str(e)) from e
    tok = load_tokenizer(a.tokenizer)
    model_id = f"gguf:{Path(a.gguf).name}"
    technique = f"gguf-{'4shot' if a.shots == 4 else 'zeroshot'}"
    cache = a.cache_prompt == "on"
    probe = ServerPost(tok, None, cache)
    lengths = [len(x) for x in llm_prompts(llm_backend(probe.post, model_id, shots), probe, items["records"])]
    ctx, longest = ctx_for(lengths, a.ctx)
    threads = a.threads or os.cpu_count()
    port = free_port()
    argv = server_argv(a.llama_server, a.gguf, port, ctx, threads, a.ngl)
    log_path = tmp / "server.log"
    srv = Server(argv, port, log_path, a.tegrastats)
    conn = None
    try:
        srv.wait_healthy()
        conn = ServerConn(port)
        _, props = conn.request("GET", "/props")
        build_info = (props or {}).get("build_info")
        post = ServerPost(tok, conn, cache)
        be = llm_backend(post.post, model_id, shots)
        rows, preds = [], []
        for i, rec in enumerate(items["records"]):
            n0 = len(post.calls)
            t0 = time.perf_counter_ns()
            pred = PR.tier1_prediction(rec, model_id, technique, be.decide(rec))
            H._prob(pred, bool(rec["undirected"]))
            dt = time.perf_counter_ns() - t0
            rows.append({"index": i, "item_id": rec["id"], "latency_ns": dt, "latency_ms": dt / 1e6,
                         "n_calls": len(post.calls) - n0, "server": post.calls[n0:]})
            preds.append(pred)
        conn.close()
        conn = None
        mem = srv.stop()
    finally:
        if conn is not None:
            conn.close()
        srv.kill()
    import tokenizers  # noqa: PLC0415
    import transformers  # noqa: PLC0415
    return {"rows": rows, "predictions": preds, "memory": mem, "model_id": model_id, "technique": technique,
            "seed": 0, "confirmatory": bool(pinned),
            "arm_config": {"gguf": str(Path(a.gguf).resolve()), "gguf_sha256": gguf_sha,
                           "tokenizer": str(Path(a.tokenizer).resolve()),
                           "chat_template": PR.template_record(tok, False), "shots": a.shots, "shot_ids": shot_ids,
                           "shots_train": str(Path(a.shots_train).resolve()) if a.shots_train else None,
                           "cache_prompt": cache, "n_probs": N_PROBS, "n_predict": 1, "temperature": 0,
                           "letter_rule": "tier1_llm.letter_probs on /completion completion_probabilities[0]."
                                          "top_logprobs (token, logprob); undirected: orientation call, option "
                                          "mass = min of the two",
                           "prompt_sha256": hashlib.sha256(PR.tier1_prompt_text("zeroshot" if a.shots == 0 else
                                                                                "4shot", shots).encode()).hexdigest(),
                           "ctx": ctx, "ctx_requested": a.ctx, "longest_prompt_tokens": longest,
                           "threads": threads, "ngl": a.ngl, "server_argv": argv,
                           "server_binary_sha256": file_sha256(a.llama_server), "server_version": version,
                           "props_build_info": build_info, "llama_cpp_lock": lock, "pinned": pinned,
                           "versions": {"transformers": transformers.__version__,
                                        "tokenizers": tokenizers.__version__}},
            "server_log": log_path}


# --- run ------------------------------------------------------------------------------------

def run(a) -> dict:
    out = Path(a.out)
    if out.exists():
        raise Refused(f"{out} exists; choose another --out")
    items = load_items(a.items, a.arm, a.real_set_run)
    warm, timed = split_warmup(items["ids"], a.warmup)
    if not timed:
        raise Refused(f"{len(items['ids'])} item(s) and --warmup {a.warmup}: nothing left to time")
    started, t0 = _now(), time.perf_counter()
    tmp = Path(tempfile.mkdtemp(prefix="latency-"))
    try:
        res = measure_classical(a, items) if a.arm == "classical" else measure_llm(a, items, tmp)
        wall = time.perf_counter() - t0
        rows = res["rows"]
        for r in rows:
            r["warmup"] = r["index"] < a.warmup
        _, timed_rows = split_warmup(rows, a.warmup)
        summary = {
            "task": "P-03 (plan Tasks 1.1, 2.2)", "arm": a.arm, "model_id": res["model_id"],
            "technique": res["technique"], "real_set_run": a.real_set_run,
            "confirmatory": res["confirmatory"],
            "latency": {**stats_ms([r["latency_ns"] for r in timed_rows]),
                        "definition": "end-to-end wall clock (time.perf_counter_ns), tier-1 record in hand to "
                                      "P(causal) and orientation out"},
            "warmup": {"n": a.warmup, "ids": warm},
            "items": {"path": items["path"], "sha256": items["sha256"], "n": len(items["ids"]), "ids": items["ids"],
                      "n_skipped_not_tier1": items["n_skipped_not_tier1"], "freeze": items["freeze"]},
            "memory": res["memory"], "arm_config": res["arm_config"], "host": host_facts(),
            "energy": "out of scope (D-06: no power meter)",
            "argv": list(a.argv)}
        if a.arm == "llm":
            t = [c["timings"] for r in timed_rows for c in r["server"] if c.get("timings")]
            summary["server_timings_secondary"] = {
                "n_calls": len(t), "median_prompt_ms": float(np.median([x["prompt_ms"] for x in t])) if t else None,
                "median_predicted_ms": float(np.median([x["predicted_ms"] for x in t])) if t else None}
        preds = None
        if not a.real_set_run:
            preds = res["predictions"]
            hs, _ = H.evaluate(H.load_dataset([a.items]), [dict(p) for p in preds])
            if len(hs["groups"]) != 1 or hs["groups"][0]["n"] != len(preds):
                raise Refused(f"the harness scored {[g.get('n') for g in hs['groups']]}, expected {len(preds)}")
        run_id = f"tier1-latency-{a.arm}-{res['technique']}"
        manifest = T.create_manifest(
            run_id=run_id, repo_dir=STUDY.parent, dataset_paths=[a.items], config=summary, seed=int(res["seed"]),
            technique=res["technique"], tier=TIER, model_id=res["model_id"], student_checkpoint_id=None,
            student_checkpoint_revision=None, wall_time_seconds=wall, gpu_hours=0.0, started_at=started,
            ended_at=_now(), status="finished")
        if manifest["datasets"][0]["sha256"] != items["sha256"]:
            raise Refused(f"{a.items} changed while the harness read it")
        if not a.real_set_run:
            T.validate_heldout(manifest)
        lat_bytes = "".join(json.dumps(r, sort_keys=True) + "\n" for r in rows).encode("utf-8")
        pred_bytes = C.predictions_bytes(preds) if preds is not None else None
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
                if H.main(["--dataset", a.items, "--predictions", str(pf), "--out", str(sf)]) != 0:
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
        shutil.rmtree(tmp, ignore_errors=True)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("arm", nargs="?", choices=["classical", "llm"])
    ap.add_argument("--items")
    ap.add_argument("--out")
    ap.add_argument("--warmup", type=int, default=WARMUP)
    ap.add_argument("--real-set-run", action="store_true",
                    help="after the freeze only: the frozen candidates.jsonl; latency and memory, no predictions")
    ap.add_argument("--tegrastats", help="Jetson: path of the tegrastats binary to sample during the run")
    ap.add_argument("--run-dir", help="classical: a raw or temperature run directory of train/classical.py")
    ap.add_argument("--gguf", help="llm: the GGUF Q8_0 file (build_gguf.py)")
    ap.add_argument("--tokenizer", help="llm: local HF checkpoint directory holding the tokenizer and chat template")
    ap.add_argument("--llama-server", help="llm: the llama-server binary built at LLAMA_CPP.lock")
    ap.add_argument("--shots", type=int, choices=[0, 4], default=0)
    ap.add_argument("--shots-train", help="llm --shots 4: <split>/tier1/train.jsonl")
    ap.add_argument("--cache-prompt", choices=["on", "off"], default="on")
    ap.add_argument("--threads", type=int, default=None, help="default os.cpu_count()")
    ap.add_argument("--ngl", type=int, default=0, help="layers on the GPU (99 on the Jetson)")
    ap.add_argument("--ctx", type=int, default=None, help="default: sized to the longest prompt")
    ap.add_argument("--allow-unpinned", action="store_true", help="accept another llama.cpp commit (confirmatory: false)")
    # internal: the measured child
    ap.add_argument("--child", choices=["classical", "baseline"], help=argparse.SUPPRESS)
    ap.add_argument("--child-out", help=argparse.SUPPRESS)
    ap.add_argument("--items-sha256", help=argparse.SUPPRESS)
    ap.add_argument("--ids-file", help=argparse.SUPPRESS)
    return ap


def main(argv=None) -> int:
    ap = build_parser()
    a = ap.parse_args(argv)
    a.argv = list(sys.argv[1:] if argv is None else argv)
    try:
        if a.child:
            return child_main(a.child, a.run_dir, a.items, a.items_sha256, json.loads(Path(a.ids_file).read_text(encoding="utf-8")),
                              a.child_out)
        if not (a.arm and a.items and a.out):
            ap.error("give the arm (classical|llm), --items and --out")
        if a.arm == "classical" and not a.run_dir:
            ap.error("classical needs --run-dir")
        if a.arm == "llm" and not (a.gguf and a.tokenizer and a.llama_server):
            ap.error("llm needs --gguf, --tokenizer and --llama-server")
        summary = run(a)
    except Refused as e:
        print(f"latency: {e}", file=sys.stderr)
        return 2
    lat = summary["latency"]
    print(json.dumps({"arm": summary["arm"], "n": lat["n"], "median_ms": lat["median_ms"],
                      "peak_rss_bytes": summary["memory"]["peak_rss_bytes"], "confirmatory": summary["confirmatory"]},
                     sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
