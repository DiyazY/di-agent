"""Stage-1 training configs, the pinned student checkpoints, and seeding.

Plan, Stage 1 (``small-models-review-ladder-plan.md``): Tasks 1.5–1.8 train LoRA SFT,
distillation, DPO and GRPO on both tiers, 5 seeds each (lines 232–252); "All arms
draw from the same 20 000 tier-1 / 5 000 tier-2 training items" (line 81); the
students are pinned in ``STUDY.lock`` (Task 0.4). The backlog guardrail for training
is that no val/test evaluation code path is exercised, so a config names **train**
splits only: ``<split>/tier1/train.jsonl`` (``gen/split.py``) and
``<out>/tier2/train.jsonl`` (``gen/tier2_tasks.py``). Anything the held-out guard of
``track/track.py`` flags, any ``val``/``test`` file and any ``real*`` path is refused.

A config is a JSON object with exactly the keys of ``TrainConfig``; unknown keys are
an error, so a typo cannot silently fall back to a default.
"""

from __future__ import annotations

import json
import math
import os
import random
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
TIERS = (1, 2)
STUDENT_KEYS = ("student_0_6b", "student_1_7b", "student_4b", "student_8b")
TRAIN_FILE = "train.jsonl"
TRAIN_DIRS = ("tier1", "tier2")  # gen/split.py and gen/tier2_tasks.py output directories


class ConfigError(ValueError):
    """A training config that is malformed or points at data training must not see."""


# --- STUDY.lock -------------------------------------------------------------------

def read_lock(path: str | os.PathLike = STUDY_LOCK) -> dict[str, str]:
    """STUDY.lock's flat ``key: value`` lines, trailing ``# comments`` stripped."""
    out: dict[str, str] = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.split("#", 1)[0].strip()
            if not line or ":" not in line:
                continue
            k, v = line.split(":", 1)
            out[k.strip()] = v.strip()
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
    if not pin or pin.count("@") != 1:
        raise ConfigError(f"{lock_path}: {key} is not pinned as repo@revision (got {pin!r})")
    repo, rev = pin.split("@")
    if not repo or not rev:
        raise ConfigError(f"{lock_path}: {key} is not pinned as repo@revision (got {pin!r})")
    return Student(key, repo, rev)


# --- training data -----------------------------------------------------------------

def check_train_path(path: str | os.PathLike) -> str:
    """Return ``path`` if it is a tier-1 or tier-2 train split, else raise. Checked on
    the path as written and as resolved, so a symlink cannot point a train name at
    a val, test or real file."""
    raw = Path(path)
    if T.is_heldout_path(raw):
        raise ConfigError(f"{path}: held-out path (real set or test split); training never reads it")
    for p in (raw, raw.resolve()):
        if p.name != TRAIN_FILE or p.parent.name not in TRAIN_DIRS:
            raise ConfigError(f"{path}: not a train split; training reads only "
                              f"{{{','.join(TRAIN_DIRS)}}}/{TRAIN_FILE} (val/test are evaluation data)")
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
    # Resolved from STUDY.lock, not read from the file.
    student_pin: Student = field(default=None, compare=False)  # type: ignore[assignment]

    def to_dict(self) -> dict:
        """The config as written to the manifest: the file's keys plus the resolved pin."""
        d = asdict(self)
        d["train_data"] = list(self.train_data)
        return d


_FILE_KEYS = tuple(f for f in TrainConfig.__dataclass_fields__ if f != "student_pin")


def make_config(raw: dict, lock_path: str | os.PathLike = STUDY_LOCK) -> TrainConfig:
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
    if isinstance(raw["tier"], bool) or raw["tier"] not in TIERS:
        raise ConfigError(f"tier must be one of {TIERS}, got {raw['tier']!r}")
    data = raw["train_data"]
    if isinstance(data, str):
        data = [data]
    if not isinstance(data, list) or not data or not all(isinstance(p, str) and p for p in data):
        raise ConfigError("train_data must be a non-empty list of paths")
    warm = _pos(raw.get("warm_start_gpu_hours", 0.0), "warm_start_gpu_hours", allow_zero=True)
    if warm and raw["technique"] not in WARM_STARTED:
        raise ConfigError(f"only {WARM_STARTED} arms are warm-started (plan, Matched budget); "
                          f"{raw['technique']} has no warm start to charge")
    cap = _pos(raw["cap_gpu_hours"], "cap_gpu_hours")
    if warm >= cap:
        raise ConfigError(f"warm start ({warm} GPU-h) leaves nothing of the cap ({cap} GPU-h)")
    return TrainConfig(
        technique=raw["technique"], tier=raw["tier"], student=raw["student"],
        seed=_int(raw["seed"], "seed", 0), lr=_pos(raw["lr"], "lr"), batch=_int(raw["batch"], "batch", 1),
        lora_r=_int(raw["lora_r"], "lora_r", 1), lora_alpha=_pos(raw["lora_alpha"], "lora_alpha"),
        max_steps=_int(raw["max_steps"], "max_steps", 1), cap_gpu_hours=cap,
        train_data=tuple(check_train_path(p) for p in data),
        n_gpus=_int(raw.get("n_gpus", 1), "n_gpus", 1), warm_start_gpu_hours=warm,
        sample_dump_every=_int(raw.get("sample_dump_every", 50), "sample_dump_every", 1),
        sample_dump_n=_int(raw.get("sample_dump_n", 20), "sample_dump_n", 1),
        student_pin=resolve_student(raw["student"], lock_path),
    )


def load_config(path: str | os.PathLike, lock_path: str | os.PathLike = STUDY_LOCK) -> TrainConfig:
    try:
        with open(path, encoding="utf-8") as f:
            raw = json.load(f)
    except (OSError, json.JSONDecodeError) as e:
        raise ConfigError(f"{path}: not a readable JSON config: {e}") from e
    return make_config(raw, lock_path)


# --- seeds ---------------------------------------------------------------------------

def seed_everything(seed: int) -> None:
    """Seed ``random``, numpy's global generator and, when installed, torch (CPU and
    every CUDA device). ``PYTHONHASHSEED`` must be set before the interpreter starts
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
