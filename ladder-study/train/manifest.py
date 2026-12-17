"""The run manifest of one training run, written through ``track/track.py``.

Plan, Stage 1 (``small-models-review-ladder-plan.md`` lines 229–252) asks every arm to
record its GPU-hours against the matched cap; ``track/track.py`` (Task 0.4's tracking)
defines the manifest every run writes. This module only maps a ``TrainConfig`` and a
``GpuBudget`` onto ``track.create_manifest``: model_id and checkpoint are the pinned
student, ``gpu_hours`` what the budget charged (the warm start is in the config), and
the held-out guard (``track.validate_heldout``) runs before anything is written.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Optional

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from budget import GpuBudget  # noqa: E402
from config import LADDER_STUDY, T, TrainConfig  # noqa: E402

MANIFEST_NAME = "manifest.json"


def build_manifest(cfg: TrainConfig, *, run_id: str, budget: GpuBudget, started_at: str, ended_at: str,
                   status: str, repo_dir: str | os.PathLike = LADDER_STUDY.parent,
                   prompt_text: Optional[str] = None, teacher_version_id: Optional[str] = None) -> dict:
    """``started_at`` / ``ended_at`` are ISO-8601 with a timezone; ``status`` is
    ``finished`` or ``failed``. ``teacher_version_id`` is for distillation arms."""
    pin = cfg.student_pin
    m = T.create_manifest(
        run_id=run_id, repo_dir=repo_dir, dataset_paths=list(cfg.train_data), config=cfg.to_dict(),
        seed=cfg.seed, technique=cfg.technique, tier=cfg.tier, model_id=pin.repo,
        student_checkpoint_id=pin.repo, student_checkpoint_revision=pin.revision,
        wall_time_seconds=budget.wall_seconds, gpu_hours=budget.elapsed_gpu_hours,
        started_at=started_at, ended_at=ended_at, status=status, prompt_text=prompt_text,
        teacher_version_id=teacher_version_id,
    )
    T.validate_heldout(m)
    return m


def write_run_manifest(out_dir: str | os.PathLike, manifest: dict) -> Path:
    """Validate (complete, no held-out data) and write ``<out_dir>/manifest.json``."""
    T.validate_heldout(manifest)
    return T.write_manifest(Path(out_dir) / MANIFEST_NAME, manifest)
