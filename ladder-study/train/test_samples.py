"""RL sample dumps: cadence, count, determinism, and nothing beyond the four fields."""

from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import samples as S  # noqa: E402


def batch(step, k=64):
    return [S.RlSample(f"p{step}-{i}", f"completion {i}", -0.3 if i % 2 else 1.0) for i in range(k)]


class TestSampleDumper(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.out = self.tmp.name

    def tearDown(self):
        self.tmp.cleanup()

    def test_cadence_and_count(self):
        d = S.SampleDumper(self.out, seed=1)  # every 50, n 20
        written = [step for step in range(0, 201) if d.maybe_dump(step, batch(step))]
        self.assertEqual(written, [50, 100, 150, 200])
        self.assertEqual(sorted(os.listdir(os.path.join(self.out, "rl_samples"))),
                         ["step_100.jsonl", "step_150.jsonl", "step_200.jsonl", "step_50.jsonl"])
        with open(os.path.join(self.out, "rl_samples", "step_50.jsonl")) as f:
            rows = [json.loads(line) for line in f]
        self.assertEqual(len(rows), 20)
        self.assertEqual({tuple(sorted(r)) for r in rows}, {("completion", "prompt_id", "reward", "step")})
        self.assertTrue(all(r["step"] == 50 and r["prompt_id"].startswith("p50-") for r in rows))
        # fewer samples than n: all of them
        self.assertEqual(len(S.SampleDumper(self.out, seed=1, every=5, n=20).choose(5, 7)), 7)

    def test_deterministic_by_seed(self):
        a, b, c = S.SampleDumper(self.out, 1), S.SampleDumper(self.out, 1), S.SampleDumper(self.out, 2)
        self.assertEqual(a.choose(50, 64), b.choose(50, 64))
        self.assertNotEqual(a.choose(50, 64), c.choose(50, 64))
        self.assertNotEqual(a.choose(50, 64), a.choose(100, 64))

    def test_no_violations_in_a_dump(self):
        d = S.SampleDumper(self.out, seed=0, every=1, n=2)
        with self.assertRaises(TypeError):  # a dict carrying the gate's violations is refused
            d.maybe_dump(1, [{"prompt_id": "p", "completion": "c", "reward": -1.0, "violations": ["x=0.42"]}])
        with self.assertRaises(TypeError):
            S.RlSample("p", "c", -1.0, ["x=0.42"])  # no fourth field
        with self.assertRaises(ValueError):
            S.RlSample("p", "c", float("nan"))
        with self.assertRaises(ValueError):
            S.SampleDumper(self.out, seed=0, every=0)


if __name__ == "__main__":
    unittest.main()
