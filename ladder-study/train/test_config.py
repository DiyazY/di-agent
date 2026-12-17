"""Training configs (train splits only, pinned students), seeding, and the run manifest."""

from __future__ import annotations

import json
import os
import random
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import budget as B  # noqa: E402
import config as C  # noqa: E402
import manifest as MF  # noqa: E402


class TestLock(unittest.TestCase):
    def test_pinned_students(self):
        # Hand-copied from STUDY.lock.
        s = C.resolve_student("student_1_7b")
        self.assertEqual((s.repo, s.revision), ("Qwen/Qwen3-1.7B", "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"))
        s = C.resolve_student("student_8b")
        self.assertEqual((s.repo, s.revision), ("Qwen/Qwen3-8B", "b968826d9c46dd6066d109eabc6255188de91218"))
        for k in ("student_2b", "teacher", "Qwen/Qwen3-1.7B"):
            with self.subTest(k=k), self.assertRaises(C.ConfigError):
                C.resolve_student(k)

    def test_comments_stripped(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "STUDY.lock")
            with open(p, "w") as f:
                f.write("# header\nstudent_0_6b: org/m@abc   # trailing comment\nstudent_4b: org/m\n")
            self.assertEqual(C.read_lock(p), {"student_0_6b": "org/m@abc", "student_4b": "org/m"})
            self.assertEqual(C.resolve_student("student_0_6b", p), C.Student("student_0_6b", "org/m", "abc"))
            with self.assertRaises(C.ConfigError):  # no revision
                C.resolve_student("student_4b", p)


class TestConfig(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="train-cfg-")
        self.root = Path(self.tmp.name)
        for rel in ("split/tier1/train.jsonl", "split/tier1/val.jsonl", "split/tier1/test.jsonl",
                    "split/tier0/train.jsonl", "tier2/train.jsonl", "tier2/val.jsonl",
                    "realset/tier2/train.jsonl", "test/tier1/train.jsonl", "other/train.jsonl"):
            p = self.root / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text('{"id": "x"}\n', encoding="utf-8")
        self.t1 = str(self.root / "split/tier1/train.jsonl")
        self.t2 = str(self.root / "tier2/train.jsonl")

    def tearDown(self):
        self.tmp.cleanup()

    def raw(self, **kw):
        r = {"technique": "sft", "tier": 1, "student": "student_1_7b", "seed": 3, "lr": 2e-4, "batch": 16,
             "lora_r": 16, "lora_alpha": 32, "max_steps": 500, "cap_gpu_hours": 6.0, "train_data": [self.t1]}
        r.update(kw)
        return r

    def test_valid_and_defaults(self):
        cfg = C.make_config(self.raw(train_data=[self.t1, self.t2]))
        self.assertEqual(cfg.sample_dump_every, 50)
        self.assertEqual(cfg.sample_dump_n, 20)
        self.assertEqual(cfg.n_gpus, 1)
        self.assertEqual(cfg.student_pin.repo, "Qwen/Qwen3-1.7B")
        self.assertEqual(cfg.to_dict()["train_data"], [self.t1, self.t2])
        p = self.root / "cfg.json"
        p.write_text(json.dumps(self.raw()), encoding="utf-8")
        self.assertEqual(C.load_config(p).seed, 3)

    def test_refuses_bad_configs(self):
        bad = [
            dict(technique="ppo"), dict(tier=3), dict(tier=True), dict(student="student_2b"), dict(seed=-1),
            dict(lr=0), dict(lr=float("nan")), dict(batch=0), dict(lora_r=1.5), dict(max_steps=0),
            dict(cap_gpu_hours=0), dict(train_data=[]), dict(n_gpus=0), dict(sample_dump_every=0),
            dict(lr_schedule="cosine"),                                   # unknown key
            dict(warm_start_gpu_hours=1.0),                               # sft has no warm start
            dict(technique="dpo", warm_start_gpu_hours=6.0),              # warm start >= cap
        ]
        for kw in bad:
            with self.subTest(kw=kw), self.assertRaises(C.ConfigError):
                C.make_config(self.raw(**kw))
        r = self.raw()
        del r["seed"]
        with self.assertRaises(C.ConfigError):
            C.make_config(r)
        self.assertEqual(C.make_config(self.raw(technique="grpo", warm_start_gpu_hours=1.5)).warm_start_gpu_hours,
                         1.5)

    def test_train_splits_only(self):
        for rel in ("split/tier1/val.jsonl", "split/tier1/test.jsonl", "tier2/val.jsonl",
                    "realset/tier2/train.jsonl", "test/tier1/train.jsonl", "split/tier0/train.jsonl",
                    "other/train.jsonl"):
            with self.subTest(rel=rel), self.assertRaises(C.ConfigError):
                C.make_config(self.raw(train_data=[self.t1, str(self.root / rel)]))
        # a symlink named like a train split that points at val is refused too
        link = self.root / "linked/tier1/train.jsonl"
        link.parent.mkdir(parents=True)
        link.symlink_to(self.root / "split/tier1/val.jsonl")
        with self.assertRaises(C.ConfigError):
            C.check_train_path(link)
        self.assertEqual(C.check_train_path(self.t2), self.t2)

    def test_seed_everything(self):
        C.seed_everything(7)
        a = (random.random(), np.random.rand())
        C.seed_everything(7)
        self.assertEqual((random.random(), np.random.rand()), a)
        with self.assertRaises(C.ConfigError):
            C.seed_everything(-1)


class TestManifest(unittest.TestCase):
    def test_written_and_valid(self):
        with tempfile.TemporaryDirectory(prefix="train-mf-") as d:
            root = Path(d)
            data = root / "split/tier1/train.jsonl"
            data.parent.mkdir(parents=True)
            data.write_text('{"id": "x"}\n', encoding="utf-8")
            cfg = C.make_config({"technique": "dpo", "tier": 1, "student": "student_1_7b", "seed": 2, "lr": 1e-5,
                                 "batch": 8, "lora_r": 8, "lora_alpha": 16, "max_steps": 10, "cap_gpu_hours": 2.0,
                                 "n_gpus": 2, "warm_start_gpu_hours": 0.5, "train_data": [str(data)]})
            clock = [0.0]
            b = B.GpuBudget(cfg.cap_gpu_hours, cfg.n_gpus, clock=lambda: clock[0],
                            warm_start_hours=cfg.warm_start_gpu_hours)
            b.start()
            clock[0] = 900.0
            b.charge()
            m = MF.build_manifest(cfg, run_id="dpo-1.7b-t1-s2", budget=b, started_at="2026-12-17T10:00:00+00:00",
                                  ended_at="2026-12-17T10:15:00+00:00", status="finished")
            path = MF.write_run_manifest(root / "runs" / "dpo-1.7b-t1-s2", m)
            got = json.loads(path.read_text(encoding="utf-8"))
            C.T.validate_manifest(got)
            self.assertEqual(got["model_id"], "Qwen/Qwen3-1.7B")
            self.assertEqual(got["student_checkpoint_revision"], "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e")
            self.assertEqual((got["technique"], got["tier"], got["seed"]), ("dpo", 1, 2))
            self.assertEqual(got["gpu_hours"], 0.5)  # 900 s x 2 GPUs
            self.assertEqual(got["wall_time_seconds"], 900.0)
            self.assertEqual(got["config"]["warm_start_gpu_hours"], 0.5)
            self.assertEqual(got["datasets"][0]["path"], str(data.resolve()))
            # a held-out dataset slipped into a manifest is refused before writing
            bad = dict(m, datasets=[{"path": str(root / "test" / "train.jsonl"), "sha256": "abc"}])
            with self.assertRaises(C.T.TrackingError):
                MF.write_run_manifest(root / "runs" / "x", bad)


if __name__ == "__main__":
    unittest.main()
