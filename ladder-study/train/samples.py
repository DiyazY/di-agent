"""RL sample dumps for inspecting reward gaming.

Plan, Task 1.8 (``small-models-review-ladder-plan.md`` line 252): "Every 50 steps: dump
20 samples to ``results/stage1/rl_samples/``; inspect for reward gaming (always-defer,
trivial citations); log findings." Line 107 puts RL sample dumps in the private
repository, so ``out`` should be under ``mega-research/ladder-study/results/``.

Dumps go to ``<out>/rl_samples/<run_id>/step_<N>.jsonl`` -- one directory per run, so
seeds and techniques never share a file -- and an existing step file is never
overwritten (a rerun needs a new run id). A dump line holds exactly run id, seed, step,
prompt id, completion text and reward.
``RlSample`` has no other field, and nothing else is written, so the gate's
violations -- which must never reach a model or its logs (``eval/gate.py``) -- cannot
end up in a dump. Which samples are dumped is a deterministic function of the run's
seed and the step.
"""

from __future__ import annotations

import json
import math
import os
import random
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence

SAMPLES_DIR = "rl_samples"
RUN_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")  # track.create_manifest's run_id rule


@dataclass(frozen=True)
class RlSample:
    prompt_id: str
    completion: str
    reward: float

    def __post_init__(self) -> None:
        if not isinstance(self.prompt_id, str) or not self.prompt_id:
            raise ValueError(f"prompt_id must be a non-empty string, got {self.prompt_id!r}")
        if not isinstance(self.completion, str):
            raise ValueError("completion must be a string")
        r = self.reward
        if isinstance(r, bool) or not isinstance(r, (int, float)) or not math.isfinite(r):
            raise ValueError(f"reward must be a finite number, got {r!r}")


@dataclass(frozen=True)
class SampleDumper:
    out: str
    run_id: str
    seed: int
    every: int = 50
    n: int = 20

    def __post_init__(self) -> None:
        if not isinstance(self.run_id, str) or not RUN_ID.fullmatch(self.run_id) or self.run_id in (".", ".."):
            raise ValueError(f"invalid run_id {self.run_id!r}")
        for name in ("seed", "every", "n"):
            v = getattr(self, name)
            lo = 0 if name == "seed" else 1
            if isinstance(v, bool) or not isinstance(v, int) or v < lo:
                raise ValueError(f"{name} must be an integer >= {lo}, got {v!r}")

    def due(self, step: int) -> bool:
        """Steps every, 2·every, …; never step 0."""
        return step > 0 and step % self.every == 0

    def path(self, step: int) -> Path:
        return Path(self.out) / SAMPLES_DIR / self.run_id / f"step_{step}.jsonl"

    def choose(self, step: int, k: int) -> list[int]:
        """``min(n, k)`` of the ``k`` sample indices, sorted, fixed by (seed, step)."""
        rng = random.Random(f"rl-samples:{self.seed}:{step}")
        return sorted(rng.sample(range(k), min(self.n, k)))

    def maybe_dump(self, step: int, samples: Sequence[RlSample]) -> Optional[Path]:
        """At a due step, write the chosen samples and return the file; else None.
        Raises on an empty batch (nothing to inspect is a bug upstream) and when the
        step's file exists already."""
        if isinstance(step, bool) or not isinstance(step, int):
            raise ValueError(f"step must be an integer, got {step!r}")
        if not self.due(step):
            return None
        if not samples:
            raise ValueError(f"step {step}: no samples to dump")
        if not all(isinstance(s, RlSample) for s in samples):
            raise TypeError("samples must be RlSample (prompt id, completion, reward) -- nothing else is dumped")
        dest = self.path(step)
        if dest.exists():
            raise FileExistsError(f"{dest} exists; a dump is never overwritten (use a new run_id)")
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(".jsonl.tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            for i in self.choose(step, len(samples)):
                s = samples[i]
                f.write(json.dumps({"run_id": self.run_id, "seed": self.seed, "step": step,
                                    "prompt_id": s.prompt_id, "completion": s.completion,
                                    "reward": float(s.reward)}, sort_keys=True) + "\n")
        try:
            os.link(tmp, dest)  # fails if dest appeared meanwhile: no overwrite, even racing
        finally:
            os.unlink(tmp)
        return dest
