"""Stage-1 training configs, the pinned student checkpoints, and seeding.

Plan, Stage 1 (``small-models-review-ladder-plan.md``): Tasks 1.5–1.8 train LoRA SFT,
distillation, DPO and GRPO on both tiers, 5 seeds each (lines 232–252); "All arms
draw from the same 20 000 tier-1 / 5 000 tier-2 training items" (line 81); the
students are pinned in ``STUDY.lock`` (Task 0.4). The backlog guardrail for training
is that no val/test evaluation code path is exercised, so a config names existing
**train** splits of its own tier only: ``<split>/tier1/train.jsonl`` (``gen/split.py``)
for tier 1, ``<out>/tier2/train.jsonl`` (``gen/tier2_tasks.py``) for tier 2. Anything the
held-out guard of ``track/track.py`` flags, any path under a ``val`` or ``test``
directory, any ``real*`` path and a file named twice are refused. DPO and GRPO must
name their warm start's GPU-hours (> 0) and the run directory of that warm start
(``warm_start_adapter``: the Task 1.5 SFT run whose adapter they continue; its manifest
is checked by ``loop.check_warm_start`` before any model work); SFT and distillation
must name neither. A distillation config also names its variant (``answer`` |
``reasoning``) and its teacher-traces file, which must not sit under a val or test
directory; other techniques may not name them. A DPO config names its preference
samples file (``preference_samples``, schema in ``train/dpo.py``; the same path rules as
the teacher traces) and may set ``dpo_beta`` (default ``DPO_BETA_DEFAULT``, a choice the
plan does not fix); other techniques may not name either. A GRPO config may set
``grpo_group_size`` (G completions per prompt), ``grpo_temperature`` (sampling
temperature), ``grpo_kl_coef`` (the KL coefficient to the frozen SFT reference) and
``max_new_tokens`` (per generated turn); their defaults (``GRPO_DEFAULTS``) are choices the
plan does not fix, and other techniques may not name them. At tier 1 ``max_new_tokens``
defaults to, and may not exceed, ``TIER1_MAX_NEW_TOKENS`` (16: the decider reads one
letter, as the tier-1 rollouts of ``train/sample.py`` are capped). ``sample.py`` reads a DPO
config whose ``preference_samples`` names the file it is about to write
(``load_config(..., sampling=True)``: same path rules, but the file must not exist yet).
Every config may set ``device`` (``DEVICES``: ``auto`` by default = CUDA if available, else
CPU, never ``mps``; ``resolve_device`` refuses an explicit device this machine lacks).

A config is a JSON object with exactly the keys of ``TrainConfig``; unknown and
duplicate keys are errors, so a typo cannot silently fall back to a default.
"""

from __future__ import annotations

import json
import math
import os
import random
import re
import sys
from dataclasses import MISSING, asdict, dataclass, field
from pathlib import Path

import numpy as np

LADDER_STUDY = Path(__file__).resolve().parent.parent
STUDY_LOCK = LADDER_STUDY / "STUDY.lock"
_TRACK = str(LADDER_STUDY / "track")
if _TRACK not in sys.path:
    sys.path.insert(0, _TRACK)

import track as T  # noqa: E402

TECHNIQUES = ("sft", "distill", "dpo", "grpo")
WARM_STARTED = ("dpo", "grpo")  # plan line 81: DPO and RL start from the SFT checkpoint
DISTILL_VARIANTS = ("answer", "reasoning")  # plan Task 1.6: answer-only and with reasoning
DPO_BETA_DEFAULT = 0.1  # not fixed by the plan: the common default of the DPO paper's experiments
# GRPO hyperparameters, none fixed by the plan (unregistered; recorded in every manifest's config):
# G = 8 completions per prompt (a common GRPO group size), temperature 1.0 (the policy's own
# distribution), KL coefficient 0.04 (DeepSeekMath's GRPO), at most 1024 new tokens per turn.
GRPO_DEFAULTS = {"grpo_group_size": 8, "grpo_temperature": 1.0, "grpo_kl_coef": 0.04, "max_new_tokens": 1024}
TIER1_MAX_NEW_TOKENS = 16  # the tier-1 decider reads one letter; the sampler's tier-1 cap (train/sample.py)
TIERS = (1, 2)
# The torch device a run trains on (``device`` config key). ``auto`` = CUDA when available,
# else CPU -- never Apple ``mps``, which must be asked for, so the default reads as before.
DEVICES = ("auto", "cuda", "mps", "cpu")
STUDENT_KEYS = ("student_0_6b", "student_1_7b", "student_4b", "student_8b")
TRAIN_FILE = "train.jsonl"
TRAIN_DIRS = ("tier1", "tier2")  # gen/split.py and gen/tier2_tasks.py output directories
# Directory names that hold evaluation or held-out data, compared case-insensitively;
# a training or teacher-traces path under any of them is refused.
HELDOUT_DIRS = ("val", "validation", "test", "dev", "heldout", "held-out", "held_out")
_HELDOUT_STEM = re.compile(r"^(?:" + "|".join(re.escape(d) for d in HELDOUT_DIRS) + r")(?:[^a-z]|$)")


def _heldout_dir(p: Path) -> str | None:
    """The first held-out directory name on ``p`` (its directories, not the file), or None."""
    return next((part for part in p.parts[:-1] if part.lower() in HELDOUT_DIRS), None)


class ConfigError(ValueError):
    """A training config that is malformed or points at data training must not see."""


class DeviceError(ConfigError):
    """A ``device`` that is not one of ``DEVICES`` or not available on this machine."""


# --- STUDY.lock -------------------------------------------------------------------

_COMMENT = re.compile(r"\s+#.*$")
_KEY = re.compile(r"[A-Za-z0-9_]+")
# A student pin: an exact Hub repo and a full 40-hex commit, nothing around them.
_PIN = re.compile(r"^([A-Za-z0-9._-]+/[A-Za-z0-9._-]+)@([0-9a-f]{40})$")


def read_lock(path: str | os.PathLike = STUDY_LOCK) -> dict[str, str]:
    """STUDY.lock's flat ``key: value`` lines. Only column-0 keys count (an indented
    line belongs to no top-level key and is skipped); a ``# comment`` is stripped only
    when whitespace precedes it, so a ``#`` inside a value is kept; a key given twice
    is an error, not "the later wins"."""
    out: dict[str, str] = {}
    with open(path, encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            line = line.rstrip("\n")
            if not line or line[0].isspace() or line.startswith("#"):
                continue
            line = _COMMENT.sub("", line)
            if ":" not in line:
                continue
            k, v = line.split(":", 1)
            if not _KEY.fullmatch(k):
                continue  # "key : value" or other non-flat lines are not keys
            if k in out:
                raise ConfigError(f"{path}:{n}: duplicate key {k!r}")
            out[k] = v.strip()
    return out


@dataclass(frozen=True)
class Student:
    key: str
    repo: str
    revision: str


def resolve_student(key: str, lock_path: str | os.PathLike = STUDY_LOCK) -> Student:
    """A ``student_*`` key to its pinned ``repo@revision``."""
    if key not in STUDENT_KEYS:
        raise ConfigError(f"unknown student {key!r}; expected one of {STUDENT_KEYS}")
    lock = read_lock(lock_path)
    pin = lock.get(key)
    m = _PIN.match(pin or "")
    if not m:
        raise ConfigError(f"{lock_path}: {key} is not pinned as <org>/<repo>@<40-hex commit> (got {pin!r})")
    return Student(key, m.group(1), m.group(2))


# --- training data -----------------------------------------------------------------

def check_train_path(path: str | os.PathLike, tier: int) -> str:
    """Return ``path`` if it is an existing ``tier<tier>/train.jsonl`` file, else raise.
    Checked on the path as written and as resolved, so a symlink cannot point a train
    name at a val, test or real file; a ``HELDOUT_DIRS`` directory (val, validation, test,
    dev, heldout; case-insensitive) anywhere on the path is
    refused as track's held-out guard refuses ``test``. Names only: a hard link or a
    copy of a val file is not caught here (the manifest's hashes record identity)."""
    if tier not in TIERS or type(tier) is not int:
        raise ConfigError(f"tier must be one of {TIERS}, got {tier!r}")
    want = f"tier{tier}"
    raw = Path(path)
    if T.is_heldout_path(raw):
        raise ConfigError(f"{path}: held-out path (real set or test split); training never reads it")
    for p in (raw, raw.resolve()):
        d = _heldout_dir(p)
        if d:
            raise ConfigError(f"{path}: under a {d!r} directory; that is evaluation or held-out data")
        if p.name != TRAIN_FILE or p.parent.name != want:
            raise ConfigError(f"{path}: not the tier-{tier} train split; a tier-{tier} config reads only "
                              f"{want}/{TRAIN_FILE} (val/test are evaluation data)")
    if not raw.resolve().is_file():
        raise ConfigError(f"{path}: not an existing file")
    return str(path)


def check_traces_path(path: str | os.PathLike, what: str = "teacher traces", exists: bool = True) -> str:
    """Teacher traces (and DPO preference samples) are generated on the train split, so
    their file must not sit where
    evaluation data sits: no held-out path (track's guard), no ``HELDOUT_DIRS`` directory
    (case-insensitive) on the path as written or resolved, no file named after one
    (``val.jsonl``, ``validation_traces.jsonl``, ``dev-1.jsonl`` …); it must be an existing file
    (``exists=False``, for the sampler that writes it: it must not exist yet)."""
    raw = Path(path)
    if T.is_heldout_path(raw):
        raise ConfigError(f"{path}: held-out path (real set or test split); training never reads it")
    for p in (raw, raw.resolve()):
        d = _heldout_dir(p)
        if d or _HELDOUT_STEM.match(p.stem.lower()):
            raise ConfigError(f"{path}: under a held-out directory ({d!r}) or named like one ({p.name!r}); "
                              f"{what} are train-split data (refused: {', '.join(HELDOUT_DIRS)})")
    if not exists:
        if raw.exists() or raw.is_symlink():
            raise ConfigError(f"{path}: exists already; {what} are never overwritten")
        return str(path)
    if not raw.resolve().is_file():
        raise ConfigError(f"{path}: not an existing file")
    return str(path)


def check_input_path(path: str | os.PathLike, what: str, is_dir: bool = False) -> str:
    """Another input a training run reads (the tier-2 snapshots directory, the filled
    explain-v2 prompt): the same held-out refusal as the data paths -- track's held-out
    guard, no ``HELDOUT_DIRS`` directory on the path as written or resolved (for a
    directory, its own name included), no file named after one -- and it must exist."""
    raw = Path(path)
    if T.is_heldout_path(raw):
        raise ConfigError(f"{path}: held-out path (real set or test split); training never reads it")
    for p in (raw, raw.resolve()):
        parts = p.parts if is_dir else p.parts[:-1]
        d = next((part for part in parts if part.lower() in HELDOUT_DIRS), None)
        if d or (not is_dir and _HELDOUT_STEM.match(p.stem.lower())):
            raise ConfigError(f"{path}: {what} under a held-out directory ({d!r}) or named like one ({p.name!r}); "
                              f"refused: {', '.join(HELDOUT_DIRS)}")
    if not (raw.resolve().is_dir() if is_dir else raw.resolve().is_file()):
        raise ConfigError(f"{path}: {what} is not an existing {'directory' if is_dir else 'file'}")
    return str(path)


# --- config ------------------------------------------------------------------------

def _int(x, name: str, lo: int) -> int:
    if isinstance(x, bool) or not isinstance(x, int) or x < lo:
        raise ConfigError(f"{name} must be an integer >= {lo}, got {x!r}")
    return x


def _pos(x, name: str, allow_zero: bool = False) -> float:
    if (isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x)
            or x < 0 or (x == 0 and not allow_zero)):
        raise ConfigError(f"{name} must be a finite number {'>=' if allow_zero else '>'} 0, got {x!r}")
    return float(x)


@dataclass(frozen=True)
class TrainConfig:
    technique: str
    tier: int
    student: str
    seed: int
    lr: float
    batch: int
    lora_r: int
    lora_alpha: float
    max_steps: int
    cap_gpu_hours: float
    train_data: tuple[str, ...]
    n_gpus: int = 1
    warm_start_gpu_hours: float = 0.0
    sample_dump_every: int = 50  # plan line 252: "Every 50 steps: dump 20 samples"
    sample_dump_n: int = 20
    # Distillation only (required there, refused elsewhere): which Task 1.6 variant this
    # arm trains, and the teacher-traces JSONL it reads (schema: train/distill.py).
    distill_variant: str | None = None
    teacher_traces: str | None = None
    # DPO and GRPO only (required there, refused elsewhere): the output directory of the
    # Task 1.5 SFT run they continue (its manifest.json and adapter/).
    warm_start_adapter: str | None = None
    # DPO only: the preference samples JSONL (schema: train/dpo.py) and the DPO beta.
    preference_samples: str | None = None
    dpo_beta: float | None = None
    # GRPO only (defaults GRPO_DEFAULTS there, refused elsewhere).
    grpo_group_size: int | None = None
    grpo_temperature: float | None = None
    grpo_kl_coef: float | None = None
    max_new_tokens: int | None = None
    # The torch device (``DEVICES``; ``resolve_device``): every technique, default auto.
    device: str = "auto"
    # Resolved from STUDY.lock, not read from the file.
    student_pin: Student = field(default=None, compare=False)  # type: ignore[assignment]

    def to_dict(self) -> dict:
        """The config as written to the manifest: the file's keys plus the resolved pin."""
        d = asdict(self)
        d["train_data"] = list(self.train_data)
        return d


_FILE_KEYS = tuple(f for f in TrainConfig.__dataclass_fields__ if f != "student_pin")


def make_config(raw: dict, lock_path: str | os.PathLike = STUDY_LOCK, *, sampling: bool = False) -> TrainConfig:
    """``sampling``: the config is ``sample.py``'s, a DPO config whose ``preference_samples``
    names the file the sampler writes (it must not exist yet)."""
    if not isinstance(raw, dict):
        raise ConfigError("a training config is a JSON object")
    unknown = sorted(set(raw) - set(_FILE_KEYS))
    if unknown:
        raise ConfigError(f"unknown config keys {unknown}; allowed: {list(_FILE_KEYS)}")
    required = [k for k in _FILE_KEYS if TrainConfig.__dataclass_fields__[k].default is MISSING]
    missing = [k for k in required if k not in raw]
    if missing:
        raise ConfigError(f"config lacks {missing}")
    if raw["technique"] not in TECHNIQUES:
        raise ConfigError(f"technique must be one of {TECHNIQUES}, got {raw['technique']!r}")
    if type(raw["tier"]) is not int or raw["tier"] not in TIERS:  # 1.0 and True are not tiers
        raise ConfigError(f"tier must be one of {TIERS}, got {raw['tier']!r}")
    data = raw["train_data"]
    if isinstance(data, str):
        data = [data]
    if not isinstance(data, list) or not data or not all(isinstance(p, str) and p for p in data):
        raise ConfigError("train_data must be a non-empty list of paths")
    warm = _pos(raw.get("warm_start_gpu_hours", 0.0), "warm_start_gpu_hours", allow_zero=True)
    # Plan, Matched budget: DPO and RL start from the Task 1.5 SFT checkpoint and get
    # cap − its hours; SFT and distillation start from the base student.
    if raw["technique"] in WARM_STARTED and not warm:
        raise ConfigError(f"{raw['technique']} starts from the SFT checkpoint: warm_start_gpu_hours must be > 0 "
                          "(the warm start's hours count against the cap)")
    if warm and raw["technique"] not in WARM_STARTED:
        raise ConfigError(f"only {WARM_STARTED} arms are warm-started (plan, Matched budget); "
                          f"{raw['technique']} has no warm start to charge")
    paths = tuple(check_train_path(p, raw["tier"]) for p in data)
    ids = [(st.st_dev, st.st_ino) for st in (os.stat(p) for p in paths)]  # catches hard links too
    if len(set(ids)) != len(ids):
        raise ConfigError("train_data names one file more than once")
    variant, traces = raw.get("distill_variant"), raw.get("teacher_traces")
    if raw["technique"] == "distill":
        if variant not in DISTILL_VARIANTS:
            raise ConfigError(f"distill_variant must be one of {DISTILL_VARIANTS}, got {variant!r}")
        if not isinstance(traces, str) or not traces:
            raise ConfigError("a distill config names its teacher_traces file")
        traces = check_traces_path(traces)
        st = os.stat(traces)
        if (st.st_dev, st.st_ino) in ids:
            raise ConfigError("teacher_traces names a train_data file; traces are their own file")
    elif variant is not None or traces is not None:
        raise ConfigError(f"distill_variant and teacher_traces belong to distill configs, not {raw['technique']}")
    adapter = raw.get("warm_start_adapter")
    if raw["technique"] in WARM_STARTED:
        if not isinstance(adapter, str) or not adapter:
            raise ConfigError(f"{raw['technique']} continues a Task 1.5 SFT run: name its run directory in "
                              "warm_start_adapter")
        if not Path(adapter).is_dir():
            raise ConfigError(f"warm_start_adapter {adapter}: not an existing run directory")
    elif adapter is not None:
        raise ConfigError(f"warm_start_adapter belongs to {WARM_STARTED} configs, not {raw['technique']}")
    samples, beta = raw.get("preference_samples"), raw.get("dpo_beta")
    if raw["technique"] == "dpo":
        if not isinstance(samples, str) or not samples:
            raise ConfigError("a dpo config names its preference_samples file")
        samples = check_traces_path(samples, "preference samples", exists=not sampling)
        if not sampling:
            st = os.stat(samples)
            if (st.st_dev, st.st_ino) in ids:
                raise ConfigError("preference_samples names a train_data file; samples are their own file")
        beta = _pos(DPO_BETA_DEFAULT if beta is None else beta, "dpo_beta")
    elif samples is not None or beta is not None:
        raise ConfigError(f"preference_samples and dpo_beta belong to dpo configs, not {raw['technique']}")
    elif sampling:
        raise ConfigError(f"the sampler draws a dpo config's preference samples, not a {raw['technique']} config's")
    grpo = {k: raw.get(k) for k in GRPO_DEFAULTS}
    if raw["technique"] == "grpo":
        if raw["tier"] == 1 and grpo["max_new_tokens"] is None:
            grpo["max_new_tokens"] = TIER1_MAX_NEW_TOKENS
        grpo = {k: GRPO_DEFAULTS[k] if v is None else v for k, v in grpo.items()}
        grpo["grpo_group_size"] = _int(grpo["grpo_group_size"], "grpo_group_size", 2)
        grpo["grpo_temperature"] = _pos(grpo["grpo_temperature"], "grpo_temperature")
        grpo["grpo_kl_coef"] = _pos(grpo["grpo_kl_coef"], "grpo_kl_coef", allow_zero=True)
        grpo["max_new_tokens"] = _int(grpo["max_new_tokens"], "max_new_tokens", 1)
        if raw["tier"] == 1 and grpo["max_new_tokens"] > TIER1_MAX_NEW_TOKENS:
            raise ConfigError(f"tier-1 max_new_tokens is at most {TIER1_MAX_NEW_TOKENS} (the decider reads one "
                              f"letter), got {grpo['max_new_tokens']}")
    elif any(v is not None for v in grpo.values()):
        raise ConfigError(f"{sorted(GRPO_DEFAULTS)} belong to grpo configs, not {raw['technique']}")
    device = raw.get("device", "auto")
    if not isinstance(device, str) or device not in DEVICES:
        raise DeviceError(f"device must be one of {DEVICES}, got {device!r}")
    cap = _pos(raw["cap_gpu_hours"], "cap_gpu_hours")
    if warm >= cap:
        raise ConfigError(f"warm start ({warm} GPU-h) leaves nothing of the cap ({cap} GPU-h)")
    return TrainConfig(
        technique=raw["technique"], tier=raw["tier"], student=raw["student"],
        seed=_int(raw["seed"], "seed", 0), lr=_pos(raw["lr"], "lr"), batch=_int(raw["batch"], "batch", 1),
        lora_r=_int(raw["lora_r"], "lora_r", 1), lora_alpha=_pos(raw["lora_alpha"], "lora_alpha"),
        max_steps=_int(raw["max_steps"], "max_steps", 1), cap_gpu_hours=cap,
        train_data=paths,
        n_gpus=_int(raw.get("n_gpus", 1), "n_gpus", 1), warm_start_gpu_hours=warm,
        sample_dump_every=_int(raw.get("sample_dump_every", 50), "sample_dump_every", 1),
        sample_dump_n=_int(raw.get("sample_dump_n", 20), "sample_dump_n", 1),
        distill_variant=variant, teacher_traces=traces,
        warm_start_adapter=adapter, preference_samples=samples, dpo_beta=beta, **grpo, device=device,
        student_pin=resolve_student(raw["student"], lock_path),
    )


def _no_duplicate_keys(pairs: list) -> dict:
    keys = [k for k, _ in pairs]
    dup = sorted({k for k in keys if keys.count(k) > 1})
    if dup:
        raise ConfigError(f"duplicate config keys {dup}")
    return dict(pairs)


def load_config(path: str | os.PathLike, lock_path: str | os.PathLike = STUDY_LOCK, *,
                sampling: bool = False) -> TrainConfig:
    try:
        with open(path, encoding="utf-8") as f:
            raw = json.load(f, object_pairs_hook=_no_duplicate_keys)
    except (OSError, json.JSONDecodeError) as e:
        raise ConfigError(f"{path}: not a readable JSON config: {e}") from e
    return make_config(raw, lock_path, sampling=sampling)


# --- device ----------------------------------------------------------------------------

def _import_torch():
    try:
        import torch  # type: ignore[import-not-found]
    except ImportError:
        return None
    return torch


def _mps_available(torch) -> bool:
    mps = getattr(getattr(torch, "backends", None), "mps", None)
    return bool(mps is not None and mps.is_available())


def resolve_device(requested: str, torch=None) -> str:
    """The device a run with ``device=requested`` trains on: ``cuda``, ``mps`` or ``cpu``.
    ``auto`` is CUDA when available, else CPU -- never ``mps`` (it must be asked for). An
    explicit device that is not available is refused (``DeviceError``), as is an unknown
    value; without torch only ``auto`` (→ cpu) and ``cpu`` resolve. ``torch`` is injectable
    for tests."""
    if not isinstance(requested, str) or requested not in DEVICES:
        raise DeviceError(f"device must be one of {DEVICES}, got {requested!r}")
    torch = torch if torch is not None else _import_torch()
    cuda = bool(torch is not None and torch.cuda.is_available())
    if requested == "auto":
        return "cuda" if cuda else "cpu"
    if requested == "cuda" and not cuda:
        raise DeviceError("device 'cuda' requested, but CUDA is not available on this machine"
                          + ("" if torch is not None else " (torch is not installed)"))
    if requested == "mps" and not (torch is not None and _mps_available(torch)):
        raise DeviceError("device 'mps' requested, but Apple MPS is not available on this machine"
                          + ("" if torch is not None else " (torch is not installed)"))
    return requested


def device_class(resolved: str | None) -> str:
    """What a warm start must share: ``mps`` or ``cuda-or-cpu`` (a manifest without a
    ``device`` record, written before the key existed, is ``cuda-or-cpu``)."""
    return "mps" if resolved == "mps" else "cuda-or-cpu"


# --- seeds ---------------------------------------------------------------------------

def seed_everything(seed: int) -> None:
    """Seed ``random``, numpy's global generator and, when installed, torch (CPU, every
    CUDA device and, when available, Apple MPS). ``PYTHONHASHSEED`` must be set before the interpreter starts
    and is not touched here."""
    _int(seed, "seed", 0)
    random.seed(seed)
    np.random.seed(seed % 2**32)
    try:
        import torch  # type: ignore[import-not-found]
    except ImportError:
        return
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if _mps_available(torch):
        torch.mps.manual_seed(seed)
