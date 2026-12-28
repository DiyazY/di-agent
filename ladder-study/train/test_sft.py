"""SFT (Task 1.5), tier 1: gold letters, prompts equal to evaluation, refusals, a 5-step run.
Tier 2 (D-19(i) gold trajectories) is tested in ``test_gold.py``.

Records are hand-made fixtures with the tier-1 record's fields (gen/split.py); no
dataset file is read.
"""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import config as C  # noqa: E402
import loop as L  # noqa: E402
import sft  # noqa: E402
from tiny_lm import SKIP_REASON, TRAIN_STACK, corpus, tiny  # noqa: E402

import common  # noqa: E402  (pilot, on sys.path via sft)
import prompts as P  # noqa: E402
import tier1_llm  # noqa: E402


def t1(i, label, rev=None, undirected=False, **kw):
    r = {"id": f"s-{i:04d}/m{i}->n{i}", "source": "sim", "family": "linear", "scenario": f"s-{i:04d}",
         "from": f"m{i}", "to": f"n{i}", "undirected": undirected, "label": label,
         "label_reverse": rev if undirected else label, "renderer": "text-v2", "tier0": {"settled": False},
         "rendering": f"A candidate relationship between m{i} and n{i} r=0.9 n=40"}
    r.update(kw)
    return r


def t2_review(rec):
    return dict(rec, id=rec["id"] + "/review", tier1_id=rec["id"], tier=2, task="review", registry="review",
                gate_require=[{"kind": "property", "id": rec["from"]}, {"kind": "property", "id": rec["to"]}],
                snapshot_id=rec["scenario"] + ".t000300")


def write_jsonl(path: Path, rows) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return str(path)


RECORDS = [t1(1, "causal"), t1(2, "confounded"), t1(3, "spurious", "causal", True), t1(4, "confounded", "confounded", True),
           t1(5, "causal", "spurious", True), t1(6, "causal", tier0={"settled": True})]


class Fixture(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="train-sft-")
        self.root = Path(self.tmp.name)
        self.t1_path = write_jsonl(self.root / "split/tier1/train.jsonl", RECORDS)
        self.t2_path = write_jsonl(self.root / "tier2/train.jsonl", [t2_review(r) for r in RECORDS[:3]])

    def tearDown(self):
        self.tmp.cleanup()

    def raw(self, **kw):
        r = {"technique": "sft", "tier": 1, "student": "student_0_6b", "seed": 4, "lr": 1e-2, "batch": 2,
             "lora_r": 4, "lora_alpha": 8, "max_steps": 5, "cap_gpu_hours": 2.0, "train_data": [self.t1_path]}
        r.update(kw)
        return r

    def config_file(self, **kw) -> str:
        p = self.root / f"cfg-{len(list(self.root.glob('cfg-*')))}.json"
        p.write_text(json.dumps(self.raw(**kw)), encoding="utf-8")
        return str(p)


class TestGold(Fixture):
    def test_letters(self):
        convs = {c.item_id: c for c in sft.build(C.make_config(self.raw()))}
        got = {k: c.messages[-1]["content"] for k, c in convs.items()}
        r = RECORDS
        self.assertEqual(got, {
            f"{r[0]['id']}#action": "A",                                   # causal
            f"{r[1]['id']}#action": "B",                                   # confounded: reject, never defer
            f"{r[2]['id']}#action": "A", f"{r[2]['id']}#orientation": "B",  # causal to->from
            f"{r[3]['id']}#action": "B", f"{r[3]['id']}#orientation": "C",  # neither order: unclear
            f"{r[4]['id']}#action": "A", f"{r[4]['id']}#orientation": "A",  # causal from->to
        })  # r[5] is settled by tier 0: never reaches tier 1
        for c in convs.values():
            self.assertEqual(c.template_kwargs, {"enable_thinking": False})

    def test_prompts_equal_the_evaluation_prompts(self):
        rec = RECORDS[2]
        be = tier1_llm.LogprobsBackend("m")
        convs = {c.item_id: c for c in sft.tier1_conversations([rec])}
        want_action = be._messages(P.letter_prompt(rec["rendering"], P.ACTION_QUESTION, P.ACTION_OPTIONS))
        want_orient = be._messages(P.letter_prompt(rec["rendering"], P.ORIENTATION_QUESTION,
                                                   P.orientation_options(rec["from"], rec["to"])))
        self.assertEqual(list(convs[rec["id"] + "#action"].messages[:-1]), want_action)
        self.assertEqual(list(convs[rec["id"] + "#orientation"].messages[:-1]), want_orient)

    def test_refused_records(self):
        bad = {"held-out family": t1(9, "causal", family="twin"), "real": t1(9, "causal", source="real"),
               "other renderer": t1(9, "causal", renderer="text-v1"),
               "composition not settled": t1(9, "composition")}
        for name, rec in bad.items():
            with self.subTest(name), self.assertRaises((ValueError, common.HeldOutRefused)):
                sft.tier1_conversations([rec])
        with self.assertRaises(ValueError):  # both orders causal: no single orientation
            sft.tier1_conversations([t1(9, "causal", "causal", True)])

    def test_tier2_needs_the_gate_for_its_gold_trajectories(self):
        cfg = C.make_config(self.raw(tier=2, train_data=[self.t2_path]))
        with self.assertRaises(sft.GoldTrajectoryUnavailable) as cm:
            sft.build(cfg)  # D-19(i) trajectories are built and verified with the pinned labelgen (test_gold.py)
        msg = str(cm.exception)
        self.assertIn("D-19(i)", msg)
        self.assertIn("--labelgen", msg)
        self.assertNotIn("teacher", msg)

    def test_val_path_refused_before_model_work(self):
        val = write_jsonl(self.root / "split/tier1/val.jsonl", RECORDS)
        cfg = self.config_file(train_data=[val])

        class Untouchable:
            def __getattr__(self, name):
                raise AssertionError("the model was touched")
        with self.assertRaises(C.ConfigError):
            sft.main(["--config", cfg, "--out", str(self.root / "run")], model=Untouchable(), tokenizer=Untouchable())
        self.assertFalse((self.root / "run").exists())


@unittest.skipUnless(TRAIN_STACK, SKIP_REASON)
class TestRun(Fixture):
    def test_five_steps_and_manifest(self):
        data = sft.build(C.make_config(self.raw()))
        model, tok = tiny(corpus(data))
        out = self.root / "run"
        with contextlib.redirect_stdout(io.StringIO()):
            rc = sft.main(["--config", self.config_file(), "--out", str(out), "--run-id", "sft-test-1"],
                          model=model, tokenizer=tok)
        self.assertEqual(rc, 0)
        man = json.loads((out / "manifest.json").read_text())
        self.assertEqual([(d["hashed_at"], d["sha256"]) for d in man["datasets"]],
                         [("read", hashlib.sha256(Path(self.t1_path).read_bytes()).hexdigest())])
        self.assertEqual((man["run_id"], man["technique"], man["tier"], man["status"]), ("sft-test-1", "sft", 1, "finished"))
        self.assertEqual(man["training"]["steps"], 5)
        self.assertTrue(math.isfinite(man["training"]["final_loss"]))
        self.assertEqual(set(man["budget"]), {"cap_gpu_hours", "warm_start_gpu_hours", "run_cap_gpu_hours", "overran",
                                              "pre_charged_gpu_hours"})
        self.assertEqual(man["budget"]["pre_charged_gpu_hours"], 0.0)
        self.assertEqual(man["run_dir"], str(out.resolve()))  # a warm start checks where it is read from
        self.assertIsNone(man["teacher_version_id"])
        self.assertIsNotNone(man["prompt_sha256"])
        # every target is the gold letter and the end of turn; the prompt is masked
        for c in data:
            ex = L.encode(tok, c)
            target = tok.decode([t for t, lab in zip(ex.input_ids, ex.labels) if lab != L.IGNORE_INDEX])
            self.assertEqual(target, c.messages[-1]["content"] + " <|im_end|>")


if __name__ == "__main__":
    unittest.main()
