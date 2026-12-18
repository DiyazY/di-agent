"""The run manifest of one training run, written through ``track/track.py``.

Plan, Stage 1 (``small-models-review-ladder-plan.md`` lines 229–252) asks every arm to
record its GPU-hours against the matched cap; ``track/track.py`` (Task 0.4's tracking)
defines the manifest every run writes. This module only maps a ``TrainConfig`` and a
``GpuBudget`` onto ``track.create_manifest``: model_id and checkpoint are the pinned
student, ``gpu_hours`` what the budget charged, and the held-out guard
(``track.validate_heldout``) runs before anything is written. The budget must be the
one the config sets (``GpuBudget.from_config``); its cap, warm start, the run's
remaining cap and whether the run overran are recorded under a top-level ``budget``
key (``track.validate_manifest`` allows extra fields). An overrun is recorded and warned
about, never dropped. A distillation run's teacher-traces file is hashed with the
training data, and its teacher version is required (and refused for any other technique);
a DPO run's preference samples are hashed likewise.
``read_hashes`` (the sha256 of the bytes the run parsed, keyed by resolved path) replace
track's manifest-time hashes; a file changed since it was read is flagged, not hidden.
"""

from __future__ import annotations

import os
import re
import sys
import warnings
from pathlib import Path
from typing import Optional

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from budget import GpuBudget  # noqa: E402
from config import LADDER_STUDY, T, TrainConfig  # noqa: E402

MANIFEST_NAME = "manifest.json"


def build_manifest(cfg: TrainConfig, *, run_id: str, budget: GpuBudget, started_at: str, ended_at: str,
                   status: str, repo_dir: str | os.PathLike = LADDER_STUDY.parent,
                   prompt_text: Optional[str] = None, teacher_version_id: Optional[str] = None,
                   read_hashes: Optional[dict] = None) -> dict:
    """``started_at`` / ``ended_at`` are ISO-8601 with a timezone; ``status`` is
    ``finished`` or ``failed``. ``teacher_version_id`` is for distillation arms."""
    got = (budget.cap_gpu_hours, budget.n_gpus, budget.warm_start_hours)
    want = (cfg.cap_gpu_hours, cfg.n_gpus, cfg.warm_start_gpu_hours)
    if got != want:
        raise ValueError(f"budget (cap, n_gpus, warm start) {got} is not the config's {want}; "
                         "build it with GpuBudget.from_config")
    if (teacher_version_id is not None) != (cfg.technique == "distill"):
        raise ValueError("teacher_version_id is recorded for distillation runs, and only for them")
    pin = cfg.student_pin
    datasets = dataset_paths(cfg)
    m = T.create_manifest(
        run_id=run_id, repo_dir=repo_dir, dataset_paths=datasets, config=cfg.to_dict(),
        seed=cfg.seed, technique=cfg.technique, tier=cfg.tier, model_id=pin.repo,
        student_checkpoint_id=pin.repo, student_checkpoint_revision=pin.revision,
        wall_time_seconds=budget.wall_seconds, gpu_hours=budget.elapsed_gpu_hours,
        started_at=started_at, ended_at=ended_at, status=status, prompt_text=prompt_text,
        teacher_version_id=teacher_version_id,
    )
    if read_hashes is not None:
        check_read_hashes(cfg, read_hashes)
        _record_read_hashes(m, read_hashes, run_id)
    m["budget"] = {"cap_gpu_hours": budget.cap_gpu_hours, "warm_start_gpu_hours": budget.warm_start_hours,
                   "run_cap_gpu_hours": budget.run_cap_gpu_hours, "overran": budget.overran}
    if budget.overran:
        warnings.warn(f"run {run_id} overran its cap: {budget.elapsed_gpu_hours:.4f} GPU-h of "
                      f"{budget.run_cap_gpu_hours:.4f}", RuntimeWarning, stacklevel=2)
    T.validate_heldout(m)
    return m


_SHA256 = re.compile(r"[0-9a-f]{64}")


def dataset_key(path: str | os.PathLike) -> str:
    """How ``read_hashes`` is keyed: the resolved path, as track records datasets."""
    return str(Path(path).expanduser().resolve())


def dataset_paths(cfg: TrainConfig) -> list[str]:
    """Every file a run of ``cfg`` reads: its train data and, for distillation, the
    traces; for DPO, the preference samples."""
    return (list(cfg.train_data) + ([cfg.teacher_traces] if cfg.teacher_traces else [])
            + ([cfg.preference_samples] if cfg.preference_samples else []))


def check_read_hashes(cfg: TrainConfig, read_hashes) -> None:
    """``read_hashes`` must map exactly the config's dataset files (``dataset_key``) to
    sha256 hex digests. Called before a run starts, so a bad map refuses the run before
    any GPU time is spent rather than after training."""
    if not isinstance(read_hashes, dict):
        raise ValueError("read_hashes must be a dict {resolved path: sha256}")
    want = {dataset_key(p) for p in dataset_paths(cfg)}
    if set(read_hashes) != want:
        raise ValueError(f"read hashes cover {sorted(read_hashes)}, the config's datasets are {sorted(want)}")
    bad = [k for k, v in read_hashes.items() if not isinstance(v, str) or not _SHA256.fullmatch(v)]
    if bad:
        raise ValueError(f"read hashes for {bad} are not sha256 hex digests")


def _record_read_hashes(m: dict, read_hashes: dict, run_id: str) -> None:
    """Make each dataset row's ``sha256`` the hash of the bytes the run parsed. track
    hashes the files again when the manifest is built; a file whose bytes changed
    since it was read keeps both (``sha256`` = read, ``sha256_at_manifest`` = now),
    is listed under ``datasets_changed_since_read`` and warned about -- never silently
    recorded with its new hash."""
    rows = {row["path"]: row for row in m["datasets"]}
    if set(read_hashes) != set(rows):
        raise ValueError(f"read hashes cover {sorted(read_hashes)}, the manifest's datasets are {sorted(rows)}")
    changed = []
    for path, sha in read_hashes.items():
        row = rows[path]
        if row["sha256"] != sha:
            row["sha256_at_manifest"] = row["sha256"]
            row["sha256"] = sha
            changed.append(path)
        row["hashed_at"] = "read"
    m["datasets_changed_since_read"] = changed
    if changed:
        warnings.warn(f"run {run_id}: dataset files changed after they were read: {changed}", RuntimeWarning,
                      stacklevel=3)


def write_run_manifest(out_dir: str | os.PathLike, manifest: dict) -> Path:
    """Validate (complete, no held-out data) and write ``<out_dir>/manifest.json``."""
    T.validate_heldout(manifest)
    return T.write_manifest(Path(out_dir) / MANIFEST_NAME, manifest)
