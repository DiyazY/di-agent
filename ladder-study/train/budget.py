"""GPU-hour cap accounting that stops a training run at its cap.

Plan, "Matched budget" (``small-models-review-ladder-plan.md`` line 81): "every
Stage-1 LLM arm gets the same **total** GPU-hour cap … Warm starts count against the
cap: DPO and RL start from the Task 1.5 gold-label SFT checkpoint …, and their cap =
cap − the warm start's hours." Task 1.4 (line 230) sets and freezes the cap.

GPU-hours are wall time × the number of GPUs the run holds, whether or not they are
busy. A run stops *before* a step whose estimated length would take it past the cap,
so it never exceeds the cap on the estimate; the estimate is the longest step seen so
far (conservative while steps do not grow), and a single step longer than every one
before it can still overrun by the difference -- ``overran`` reports that.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Callable, Optional

SECONDS_PER_HOUR = 3600.0


def _positive_finite(x, name: str) -> float:
    if isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x) or x <= 0:
        raise ValueError(f"{name} must be a finite number > 0, got {x!r}")
    return float(x)


@dataclass
class GpuBudget:
    """The ledger of one run. ``cap_gpu_hours`` is the arm's total cap; a warm-started
    arm (DPO, RL) passes the warm start's hours, and this run gets the remainder."""
    cap_gpu_hours: float
    n_gpus: int
    clock: Callable[[], float] = time.monotonic
    warm_start_hours: float = 0.0
    _started: Optional[float] = field(default=None, init=False, repr=False)
    _last: Optional[float] = field(default=None, init=False, repr=False)
    _wall_s: float = field(default=0.0, init=False, repr=False)
    pre_charged_hours: float = field(default=0.0, init=False)

    def __post_init__(self) -> None:
        self.cap_gpu_hours = _positive_finite(self.cap_gpu_hours, "cap_gpu_hours")
        if isinstance(self.n_gpus, bool) or not isinstance(self.n_gpus, int) or self.n_gpus < 1:
            raise ValueError(f"n_gpus must be an integer >= 1, got {self.n_gpus!r}")
        w = self.warm_start_hours
        if isinstance(w, bool) or not isinstance(w, (int, float)) or not math.isfinite(w) or w < 0:
            raise ValueError(f"warm_start_hours must be a finite number >= 0, got {w!r}")
        if w >= self.cap_gpu_hours:
            # Nothing left to train with: the arm cannot run within the matched budget.
            raise ValueError(f"warm start ({w} GPU-h) leaves nothing of the cap ({self.cap_gpu_hours} GPU-h)")
        self.warm_start_hours = float(w)

    @property
    def run_cap_gpu_hours(self) -> float:
        """What this run may spend: the cap less the warm start."""
        return self.cap_gpu_hours - self.warm_start_hours

    @classmethod
    def from_config(cls, cfg, clock: Callable[[], float] = time.monotonic) -> "GpuBudget":
        """The budget a ``config.TrainConfig`` sets: its cap, GPUs and warm start."""
        return cls(cfg.cap_gpu_hours, cfg.n_gpus, clock=clock, warm_start_hours=cfg.warm_start_gpu_hours)

    def _now(self) -> float:
        t = self.clock()
        if isinstance(t, bool) or not isinstance(t, (int, float)) or not math.isfinite(t):
            # A NaN or inf reading would make every comparison false: the run would never stop.
            raise ValueError(f"clock returned a non-finite reading {t!r}")
        return float(t)

    def start(self) -> None:
        """Start the clock (idempotent: a second call keeps the first start)."""
        if self._started is None:
            self._started = self._last = self._now()

    def charge(self) -> float:
        """Account the wall time since the last charge; return GPU-hours spent so far."""
        if self._started is None:
            raise ValueError("budget not started")
        now = self._now()
        if now < self._last:
            raise ValueError("clock went backwards")
        self._wall_s += now - self._last
        self._last = now
        return self.elapsed_gpu_hours

    @property
    def wall_seconds(self) -> float:
        """Wall time charged so far."""
        return self._wall_s

    def pre_charge(self, gpu_hours: float) -> None:
        """Charge GPU-hours this run's arm spent before the run's own clock: a DPO arm's
        preference sampling (``train/sample.py``), charged to the DPO arm's budget. Counted
        in ``elapsed_gpu_hours`` (so in the cap and the manifest's ``gpu_hours``), not in
        ``wall_seconds``. Only before the run's first step."""
        if isinstance(gpu_hours, bool) or not isinstance(gpu_hours, (int, float)) or not math.isfinite(gpu_hours) \
                or gpu_hours < 0:
            raise ValueError(f"pre-charged GPU-hours must be a finite number >= 0, got {gpu_hours!r}")
        if self._wall_s or self.pre_charged_hours:
            raise ValueError("pre_charge once, before the run's clock has charged anything")
        self.pre_charged_hours = float(gpu_hours)

    @property
    def elapsed_gpu_hours(self) -> float:
        """GPU-hours charged so far (wall time × n_gpus, plus anything pre-charged), excluding
        the warm start."""
        return self._wall_s * self.n_gpus / SECONDS_PER_HOUR + self.pre_charged_hours

    @property
    def overran(self) -> bool:
        return self.elapsed_gpu_hours > self.run_cap_gpu_hours

    def should_stop(self, next_step_estimate_s: float) -> bool:
        """True when one more step of the estimated wall length would take the run past
        its cap. Landing exactly on the cap is allowed."""
        if (isinstance(next_step_estimate_s, bool) or not isinstance(next_step_estimate_s, (int, float))
                or not math.isfinite(next_step_estimate_s) or next_step_estimate_s < 0):
            raise ValueError(f"next_step_estimate_s must be a finite number >= 0, got {next_step_estimate_s!r}")
        spent = self.charge()
        return spent + next_step_estimate_s * self.n_gpus / SECONDS_PER_HOUR > self.run_cap_gpu_hours


def run_steps(step_fn: Callable[[int], object], budget: GpuBudget, max_steps: int,
              first_step_estimate_s: float = 0.0) -> tuple[int, str]:
    """Call ``step_fn(step)`` for step = 1, 2, … until ``max_steps`` or until the next
    step would pass the cap. Returns ``(steps_done, stopped_by)``, ``stopped_by`` one
    of ``"cap"`` / ``"max_steps"``. The first step's length is unknown; it is
    ``first_step_estimate_s`` (0: always run one step), later ones the longest seen."""
    if isinstance(max_steps, bool) or not isinstance(max_steps, int) or max_steps < 1:
        raise ValueError(f"max_steps must be an integer >= 1, got {max_steps!r}")
    budget.start()
    estimate = first_step_estimate_s
    done = 0
    while done < max_steps:
        if budget.should_stop(estimate):
            return done, "cap"
        t0 = budget._now()
        try:
            step_fn(done + 1)
        finally:
            # A step that raises (OOM, interrupt) still spent its GPU time.
            budget.charge()
        done += 1
        estimate = max(estimate, budget._now() - t0)
    budget.charge()
    return done, "max_steps"
