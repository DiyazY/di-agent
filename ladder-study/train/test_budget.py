"""GPU-hour cap accounting with an injected clock; stop steps computed by hand."""

from __future__ import annotations

import math
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import budget as B  # noqa: E402


class FakeClock:
    def __init__(self, t: float = 1000.0):
        self.t = t

    def __call__(self) -> float:
        return self.t


class TestGpuBudget(unittest.TestCase):
    def test_refuses_bad_input(self):
        for cap in (0, -1, math.inf, math.nan, True, "1"):
            with self.subTest(cap=cap), self.assertRaises(ValueError):
                B.GpuBudget(cap, 1)
        for n in (0, -2, 1.5, True):
            with self.subTest(n=n), self.assertRaises(ValueError):
                B.GpuBudget(1.0, n)
        for w in (1.0, 2.0, -0.1, math.nan):  # a warm start >= cap leaves nothing
            with self.subTest(w=w), self.assertRaises(ValueError):
                B.GpuBudget(1.0, 1, warm_start_hours=w)

    def test_accounting(self):
        c = FakeClock()
        b = B.GpuBudget(4.0, 2, clock=c)
        with self.assertRaises(ValueError):
            b.charge()
        b.start()
        c.t += 1800  # half an hour on 2 GPUs = 1 GPU-hour
        self.assertEqual(b.charge(), 1.0)
        self.assertEqual(b.wall_seconds, 1800)
        # 1 GPU-h spent of 4: 5400 s more wall (3 GPU-h) lands exactly on the cap: allowed
        self.assertFalse(b.should_stop(5400))
        self.assertTrue(b.should_stop(5401))

    def test_run_stops_at_hand_computed_step(self):
        # cap 1 GPU-h on 2 GPUs = 1800 s wall; steps of 100 s. After k steps 100k s
        # are spent; step k+1 is refused when 100k + 100 > 1800, i.e. k = 18.
        c = FakeClock()
        b = B.GpuBudget(1.0, 2, clock=c)
        seen = []

        def step(i):
            seen.append(i)
            c.t += 100

        self.assertEqual(B.run_steps(step, b, max_steps=1000), (18, "cap"))
        self.assertEqual(seen, list(range(1, 19)))
        self.assertEqual(b.elapsed_gpu_hours, 1.0)
        self.assertFalse(b.overran)

    def test_warm_start_reduces_the_run_exactly(self):
        # cap 1 GPU-h less a 0.25 GPU-h warm start = 0.75 GPU-h = 1350 s on 2 GPUs.
        # Step k+1 is refused when 100k + 100 > 1350: k = 13 (1400 > 1350), not 12.
        c = FakeClock()
        b = B.GpuBudget(1.0, 2, clock=c, warm_start_hours=0.25)
        self.assertEqual(b.run_cap_gpu_hours, 0.75)

        def step(_):
            c.t += 100

        self.assertEqual(B.run_steps(step, b, max_steps=1000), (13, "cap"))
        self.assertAlmostEqual(b.elapsed_gpu_hours, 1300 * 2 / 3600)

    def test_pre_charge_counts_against_the_cap(self):
        # cap 2 GPU-h, warm start 0.5, sampling pre-charged 0.7: 0.8 GPU-h left for 0.2-h steps -> 4 steps
        c = FakeClock()
        b = B.GpuBudget(2.0, 1, clock=c, warm_start_hours=0.5)
        b.start()
        b.pre_charge(0.7)
        self.assertEqual((b.elapsed_gpu_hours, b.wall_seconds), (0.7, 0.0))

        def step(_):
            c.t += 0.2 * 3600
        self.assertEqual(B.run_steps(step, b, 100), (4, "cap"))
        self.assertAlmostEqual(b.elapsed_gpu_hours, 1.5)
        self.assertAlmostEqual(b.wall_seconds, 0.8 * 3600)
        self.assertFalse(b.overran)
        with self.assertRaises(ValueError):  # once, before anything is charged
            b.pre_charge(0.1)
        for h in (-0.1, math.nan, math.inf, True, "1"):
            b2 = B.GpuBudget(2.0, 1, clock=c)
            with self.subTest(h=h), self.assertRaises(ValueError):
                b2.pre_charge(h)

    def test_max_steps(self):
        c = FakeClock()
        b = B.GpuBudget(1.0, 1, clock=c)

        def step(_):
            c.t += 10

        self.assertEqual(B.run_steps(step, b, max_steps=5), (5, "max_steps"))
        self.assertEqual(b.wall_seconds, 50)
        with self.assertRaises(ValueError):
            B.run_steps(step, b, max_steps=0)

    def test_first_step_estimate_and_growing_steps(self):
        # A first-step estimate past the cap runs nothing.
        c = FakeClock()
        b = B.GpuBudget(1.0, 1, clock=c)
        self.assertEqual(B.run_steps(lambda _: None, b, 10, first_step_estimate_s=3601), (0, "cap"))
        # Steps of 1000, 1000, 2000 s against 3600 s: after two (2000 s) the estimate is
        # 1000 so the third runs and overruns (4000 s) -- reported, then the run stops.
        c = FakeClock()
        b = B.GpuBudget(1.0, 1, clock=c)
        lengths = iter([1000, 1000, 2000, 1])

        def step(_):
            c.t += next(lengths)

        self.assertEqual(B.run_steps(step, b, 10), (3, "cap"))
        self.assertTrue(b.overran)

    def test_a_step_that_raises_is_charged(self):
        # 5 h per step on 4 GPUs; step 2 crashes after spending its time: 10 h wall, 40 GPU-h.
        c = FakeClock()
        b = B.GpuBudget(100.0, 4, clock=c)

        def step(i):
            c.t += 5 * 3600
            if i == 2:
                raise RuntimeError("OOM")

        with self.assertRaises(RuntimeError):
            B.run_steps(step, b, 5)
        self.assertEqual(b.wall_seconds, 36000)
        self.assertEqual(b.elapsed_gpu_hours, 40.0)

    def test_non_finite_clock_raises(self):
        for bad in (float("nan"), float("inf")):
            with self.subTest(at="start", bad=bad), self.assertRaises(ValueError):
                B.run_steps(lambda _: None, B.GpuBudget(1.0, 1, clock=lambda: bad), 5)
            c = FakeClock()
            b = B.GpuBudget(10.0, 1, clock=c)

            def step(i):
                c.t = bad if i == 2 else c.t + 3600

            with self.subTest(at="mid-run", bad=bad), self.assertRaises(ValueError):
                B.run_steps(step, b, 1000)

    def test_from_config(self):
        class Cfg:
            cap_gpu_hours, n_gpus, warm_start_gpu_hours = 6.0, 2, 1.5
        b = B.GpuBudget.from_config(Cfg, clock=FakeClock())
        self.assertEqual((b.cap_gpu_hours, b.n_gpus, b.warm_start_hours, b.run_cap_gpu_hours), (6.0, 2, 1.5, 4.5))


if __name__ == "__main__":
    unittest.main()
