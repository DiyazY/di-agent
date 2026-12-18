"""Training configs (train splits only, pinned students), seeding, and the run manifest."""

from __future__ import annotations

import json
import os
import random
import sys
import tempfile
import unittest
import warnings
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import budget as B  # noqa: E402
import config as C  # noqa: E402
import manifest as MF  # noqa: E402

SHA_A = "1cfa9a7208912126459214e8b04321603b3df60c"
SHA_B = "b968826d9c46dd6066d109eabc6255188de91218"


class TestLock(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()

    def tearDown(self):
        self.tmp.cleanup()

    def lock(self, text):
        p = os.path.join(self.tmp.name, "STUDY.lock")
        with open(p, "w") as f:
            f.write(text)
        return p

    def test_pinned_students(self):
        # Hand-copied from STUDY.lock.
        s = C.resolve_student("student_1_7b")
        self.assertEqual((s.repo, s.revision), ("Qwen/Qwen3-1.7B", "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"))
        s = C.resolve_student("student_8b")
        self.assertEqual((s.repo, s.revision), ("Qwen/Qwen3-8B", SHA_B))
        for k in ("student_2b", "teacher", "Qwen/Qwen3-1.7B"):
            with self.subTest(k=k), self.assertRaises(C.ConfigError):
                C.resolve_student(k)

    def test_comments_stripped_only_after_whitespace(self):
        p = self.lock(f"# header\nstudent_0_6b: org/m@{SHA_A}   # trailing comment\nnote: a#b\n")
        self.assertEqual(C.read_lock(p), {"student_0_6b": f"org/m@{SHA_A}", "note": "a#b"})
        self.assertEqual(C.resolve_student("student_0_6b", p), C.Student("student_0_6b", "org/m", SHA_A))

    def test_refused_pins(self):
        bad = {
            "branch": "student_4b: Qwen/Qwen3-4B@main\n",
            "short revision": "student_4b: Qwen/Qwen3-4B@1cfa9a72\n",
            "no revision": "student_4b: Qwen/Qwen3-4B\n",
            "spaces around @": f"student_4b: Qwen/Qwen3-4B @ {SHA_A}\n",
            "uppercase hex": f"student_4b: Qwen/Qwen3-4B@{SHA_A.upper()}\n",
            "no org": f"student_4b: Qwen3-4B@{SHA_A}\n",
            "# inside the revision": "student_4b: Qwen/Qwen3-4B@1cfa9a72#08912126459214e8b04321603b3df60c\n",
            "indented, under a block": f"realset:\n  student_4b: Other/Repo@{SHA_A}\n",
            "space before colon": f"student_4b : Qwen/Qwen3-4B@{SHA_A}\n",
        }
        for label, text in bad.items():
            with self.subTest(label), self.assertRaises(C.ConfigError):
                C.resolve_student("student_4b", self.lock(text))

    def test_duplicate_key_refused(self):
        p = self.lock(f"student_4b: Qwen/Qwen3-4B@{SHA_A}\nstudent_4b: Qwen/Qwen3-8B@{SHA_B}\n")
        with self.assertRaises(C.ConfigError):
            C.read_lock(p)


class TestConfig(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="train-cfg-")
        self.root = Path(self.tmp.name)
        for rel in ("split/tier1/train.jsonl", "split/tier1/val.jsonl", "split/tier1/test.jsonl",
                    "split/tier0/train.jsonl", "tier2/train.jsonl", "tier2/val.jsonl", "b/tier1/train.jsonl",
                    "realset/tier2/train.jsonl", "test/tier1/train.jsonl", "other/train.jsonl",
                    "val/tier1/train.jsonl", "x/VAL/tier1/train.jsonl"):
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
        cfg = C.make_config(self.raw(train_data=[self.t1, str(self.root / "b/tier1/train.jsonl")]))
        self.assertEqual(cfg.sample_dump_every, 50)
        self.assertEqual(cfg.sample_dump_n, 20)
        self.assertEqual(cfg.n_gpus, 1)
        self.assertEqual(cfg.student_pin.repo, "Qwen/Qwen3-1.7B")
        self.assertEqual(cfg.to_dict()["train_data"], [self.t1, str(self.root / "b/tier1/train.jsonl")])
        self.assertEqual(C.make_config(self.raw(tier=2, train_data=[self.t2])).tier, 2)
        p = self.root / "cfg.json"
        p.write_text(json.dumps(self.raw()), encoding="utf-8")
        self.assertEqual(C.load_config(p).seed, 3)

    def test_refuses_bad_configs(self):
        bad = [
            dict(technique="ppo"), dict(tier=3), dict(tier=True), dict(tier=1.0), dict(tier="1"),
            dict(student="student_2b"), dict(seed=-1),
            dict(lr=0), dict(lr=float("nan")), dict(batch=0), dict(lora_r=1.5), dict(max_steps=0),
            dict(cap_gpu_hours=0), dict(train_data=[]), dict(n_gpus=0), dict(sample_dump_every=0),
            dict(lr_schedule="cosine"),                                   # unknown key
            dict(warm_start_gpu_hours=1.0),                               # sft has no warm start
            dict(technique="distill", warm_start_gpu_hours=1.0),
            dict(technique="dpo", warm_start_gpu_hours=6.0),              # warm start >= cap
            dict(technique="dpo"),                                        # dpo/grpo need a warm start
            dict(technique="grpo", warm_start_gpu_hours=0),
        ]
        for kw in bad:
            with self.subTest(kw=kw), self.assertRaises(C.ConfigError):
                C.make_config(self.raw(**kw))
        r = self.raw()
        del r["seed"]
        with self.assertRaises(C.ConfigError):
            C.make_config(r)
        warm_dir = self.root / "sft-run"
        warm_dir.mkdir()
        self.assertEqual(C.make_config(self.raw(technique="grpo", warm_start_gpu_hours=1.5,
                                                warm_start_adapter=str(warm_dir))).warm_start_gpu_hours, 1.5)

    def test_duplicate_json_keys_refused(self):
        p = self.root / "dup.json"
        p.write_text(json.dumps(self.raw())[:-1] + ', "seed": 7}', encoding="utf-8")
        with self.assertRaises(C.ConfigError):
            C.load_config(p)

    def test_train_splits_of_the_own_tier_only(self):
        for rel in ("split/tier1/val.jsonl", "split/tier1/test.jsonl", "tier2/val.jsonl",
                    "realset/tier2/train.jsonl", "test/tier1/train.jsonl", "split/tier0/train.jsonl",
                    "other/train.jsonl", "tier2/train.jsonl",                 # tier-2 data in a tier-1 config
                    "val/tier1/train.jsonl", "x/VAL/tier1/train.jsonl",       # under a val directory
                    "nope/tier1/train.jsonl"):                                # does not exist
            with self.subTest(rel=rel), self.assertRaises(C.ConfigError):
                C.make_config(self.raw(train_data=[self.t1, str(self.root / rel)]))
        with self.assertRaises(C.ConfigError):  # tier-1 data in a tier-2 config
            C.make_config(self.raw(tier=2, train_data=[self.t1]))
        # a directory named train.jsonl is not a file
        (self.root / "d/tier1/train.jsonl").mkdir(parents=True)
        with self.assertRaises(C.ConfigError):
            C.check_train_path(self.root / "d/tier1/train.jsonl", 1)
        # a symlink named like a train split that points at val is refused too
        link = self.root / "linked/tier1/train.jsonl"
        link.parent.mkdir(parents=True)
        link.symlink_to(self.root / "split/tier1/val.jsonl")
        with self.assertRaises(C.ConfigError):
            C.check_train_path(link, 1)
        self.assertEqual(C.check_train_path(self.t2, 2), self.t2)

    def test_duplicate_paths_refused(self):
        alias = self.root / "split/tier1/../tier1/train.jsonl"
        link = self.root / "copy/tier1/train.jsonl"
        link.parent.mkdir(parents=True)
        os.link(self.t1, link)
        for data in ([self.t1, self.t1], [self.t1, str(alias)], [self.t1, str(link)]):
            with self.subTest(data=data), self.assertRaises(C.ConfigError):
                C.make_config(self.raw(train_data=data))

    def test_seed_everything(self):
        C.seed_everything(7)
        a = (random.random(), np.random.rand())
        C.seed_everything(7)
        self.assertEqual((random.random(), np.random.rand()), a)
        with self.assertRaises(C.ConfigError):
            C.seed_everything(-1)


class TestManifest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="train-mf-")
        self.root = Path(self.tmp.name)
        data = self.root / "split/tier1/train.jsonl"
        data.parent.mkdir(parents=True)
        data.write_text('{"id": "x"}\n', encoding="utf-8")
        self.data = data
        (self.root / "sft-run").mkdir()
        self.cfg = C.make_config({"technique": "grpo", "tier": 1, "student": "student_1_7b", "seed": 2, "lr": 1e-5,
                                  "batch": 8, "lora_r": 8, "lora_alpha": 16, "max_steps": 10, "cap_gpu_hours": 2.0,
                                  "n_gpus": 2, "warm_start_gpu_hours": 0.5, "train_data": [str(data)],
                                  "warm_start_adapter": str(self.root / "sft-run")})
        self.clock = [0.0]

    def tearDown(self):
        self.tmp.cleanup()

    def budget_after(self, wall_s, **kw):
        b = (B.GpuBudget(clock=lambda: self.clock[0], **kw) if kw
             else B.GpuBudget.from_config(self.cfg, clock=lambda: self.clock[0]))
        b.start()
        self.clock[0] += wall_s
        b.charge()
        return b

    def build(self, b):
        return MF.build_manifest(self.cfg, run_id="grpo-1.7b-t1-s2", budget=b,
                                 started_at="2026-12-17T10:00:00+00:00", ended_at="2026-12-17T10:15:00+00:00",
                                 status="finished")

    def test_written_and_valid(self):
        m = self.build(self.budget_after(900.0))
        path = MF.write_run_manifest(self.root / "runs" / "grpo-1.7b-t1-s2", m)
        got = json.loads(path.read_text(encoding="utf-8"))
        C.T.validate_manifest(got)
        self.assertEqual(got["model_id"], "Qwen/Qwen3-1.7B")
        self.assertEqual(got["student_checkpoint_revision"], "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e")
        self.assertEqual((got["technique"], got["tier"], got["seed"]), ("grpo", 1, 2))
        self.assertEqual(got["gpu_hours"], 0.5)  # 900 s x 2 GPUs
        self.assertEqual(got["wall_time_seconds"], 900.0)
        self.assertEqual(got["budget"], {"cap_gpu_hours": 2.0, "warm_start_gpu_hours": 0.5,
                                         "run_cap_gpu_hours": 1.5, "overran": False})
        self.assertEqual(got["datasets"][0]["path"], str(self.data.resolve()))
        # a held-out dataset slipped into a manifest is refused before writing
        bad = dict(m, datasets=[{"path": str(self.root / "test" / "train.jsonl"), "sha256": "abc"}])
        with self.assertRaises(C.T.TrackingError):
            MF.write_run_manifest(self.root / "runs" / "x", bad)

    def test_budget_must_be_the_configs(self):
        for kw in (dict(cap_gpu_hours=100.0, n_gpus=2, warm_start_hours=0.5),
                   dict(cap_gpu_hours=2.0, n_gpus=1, warm_start_hours=0.5),
                   dict(cap_gpu_hours=2.0, n_gpus=2)):
            with self.subTest(kw=kw), self.assertRaises(ValueError):
                self.build(self.budget_after(900.0, **kw))

    def test_overrun_recorded_and_warned(self):
        # 3600 s on 2 GPUs = 2 GPU-h against a run cap of 1.5
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            m = self.build(self.budget_after(3600.0))
        self.assertTrue(m["budget"]["overran"])
        self.assertEqual(m["gpu_hours"], 2.0)
        self.assertTrue(any(issubclass(x.category, RuntimeWarning) and "overran" in str(x.message) for x in w))


if __name__ == "__main__":
    unittest.main()
