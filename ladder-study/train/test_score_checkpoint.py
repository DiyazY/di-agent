"""Tests for train/score_checkpoint.py (P-09) on synthetic data only.

    cd ladder-study && .venv-train/bin/python -m unittest discover -s train -p 'test_score_checkpoint.py' -v

Tier 1: hand-made synthetic tier-1 records (``t1``; labelgen's fields, training family ``linear``) in a temporary
``split/tier1/{train,val}.jsonl``, scenario-disjoint; a toy SFT checkpoint is trained on the train file with
``sft.main`` and the ``tiny_lm`` model (as ``test_sft`` / ``test_dpo`` train one), then scored on the val file with the
same random base re-created; ``eval/calibrate.py`` (P-06) must accept the scored run. Tier 2:
a toy tier-2 SFT checkpoint on D-19(i) gold trajectories of the fixture's tier-2 train tasks of one scenario (as
``test_gold`` trains one), scored on one review and one Explain task of another scenario written to a temporary
``tier2/val.jsonl``, with labelgen built from this checkout (skipped without Go).
"""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import shutil
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from tiny_lm import SKIP_REASON, TRAIN_STACK, tiny  # noqa: E402
import tiny_lm  # noqa: E402
import score_checkpoint as SC  # noqa: E402
import prompting as PR  # noqa: E402
import config as C  # noqa: E402
import harness as H  # noqa: E402
import loop as L  # noqa: E402
import prompts as P  # noqa: E402
import sft  # noqa: E402
from test_prompting import corpus, read_lines, write_jsonl  # noqa: E402

TRAIN_SEED = 4
LM_HEAD_SCALE = 50.0


def t1(s: int, i: int, signal: str, label: str) -> dict:
    """A synthetic directed tier-1 record (labelgen's fields, training family) whose rendering carries a word the toy
    model can learn the label from."""
    sc, a, b = f"s-{s:04d}", f"m{s}x{i}", f"n{s}x{i}"
    return {"id": f"{sc}/{a}->{b}", "candidate_id": f"{a}->{b}", "source": "sim", "family": "linear", "scenario": sc,
            "seed": s, "from": a, "to": b, "undirected": False, "label": label, "label_reverse": label,
            "renderer": "text-v2", "tier0": {"settled": False},
            "rendering": f"candidate {a} to {b} evidence {signal} r=0.9"}


# train: 12 scenarios, the signal word always right; val: 6 other scenarios, each with both classes and one item per
# signal against it, so the scored probabilities are informative but not separating (P-06's folds stay non-degenerate)
TRAIN_RECS = [t1(s, i, sig, "causal" if sig == "strong" else "confounded")
              for s in range(1, 13) for i, sig in enumerate(["strong", "weak"] * 3)]
VAL_PATTERN = [("strong", "causal"), ("strong", "causal"), ("strong", "confounded"), ("weak", "confounded"),
               ("weak", "confounded"), ("weak", "causal")]
VAL_RECS = [t1(s, i, sig, lab) for s in range(101, 107) for i, (sig, lab) in enumerate(VAL_PATTERN)]


class Untouchable:
    def __getattr__(self, name):
        raise AssertionError("the model was touched")


def edit_manifest(run: Path, **kw) -> None:
    p = run / "manifest.json"
    m = json.loads(p.read_text())
    m.update(kw)
    p.write_text(json.dumps(m, indent=1, sort_keys=True))


class Tier1Fixture(unittest.TestCase):
    STEPS = 100

    def setUp(self):
        self._td = tempfile.TemporaryDirectory(prefix="score-ckpt-")
        self.root = Path(self._td.name)
        self.train_recs, self.val_recs = list(TRAIN_RECS), list(VAL_RECS)
        self.train = write_jsonl(self.root / "split" / "tier1" / "train.jsonl", self.train_recs)
        self.val = write_jsonl(self.root / "split" / "tier1" / "val.jsonl", self.val_recs)
        self.texts = corpus(self.train_recs + self.val_recs)

    def tearDown(self):
        self._td.cleanup()

    def base(self):
        """The same random base and tokenizer every call. ``tiny``'s output layer (std 0.02, not a LoRA target)
        caps any logit near 0.6, so no fine-tuning can put option mass on a letter; scaled by 50 the toy SFT
        learns the letters and P-06 has non-degenerate probabilities to fit."""
        model, tok = tiny(self.texts)
        model.lm_head.weight.data.mul_(LM_HEAD_SCALE)
        return model, tok

    def train_sft(self, name="run") -> Path:
        cfg = {"technique": "sft", "tier": 1, "student": "student_0_6b", "seed": TRAIN_SEED, "lr": 1e-2,
               "batch": 4, "lora_r": 4, "lora_alpha": 8, "max_steps": self.STEPS, "cap_gpu_hours": 2.0,
               "train_data": [self.train]}
        cp = self.root / f"cfg-{name}.json"
        cp.write_text(json.dumps(cfg), encoding="utf-8")
        out = self.root / name
        model, tok = self.base()
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(sft.main(["--config", str(cp), "--out", str(out)], model=model, tokenizer=tok), 0)
        return out

    def score(self, run, out="scored", **kw):
        if "model" not in kw:
            kw["model"], kw["tokenizer"] = self.base()
        kw.setdefault("val", self.val)
        return SC.score(str(run), str(self.root / out), **kw)

    def assertRefused(self, fn, text):
        with self.assertRaises(PR.Refused) as cm:
            fn()
        self.assertIn(text, str(cm.exception))
        return cm.exception


@unittest.skipUnless(TRAIN_STACK, SKIP_REASON)
class TestTier1(Tier1Fixture):
    def test_end_to_end_and_p06_accepts(self):
        run = self.train_sft()
        tm = json.loads((run / "manifest.json").read_text())
        index = self.score(run)
        (row,) = index["runs"]
        rd = Path(row["dir"])
        self.assertEqual(rd.name, tm["run_id"] + "-val")
        self.assertTrue((self.root / "scored" / SC.index_name(rd.name)).is_file())
        preds = read_lines(rd / "predictions.jsonl")
        self.assertEqual([p["item_id"] for p in preds], [r["id"] for r in self.val_recs])
        for p in preds:
            self.assertEqual((p["tier"], p["seed"], p["technique"], p["model_id"]),
                             (1, TRAIN_SEED, "sft", "injected:model"))
            self.assertNotIn("latency_ms", p)
        # the predictions validate through the harness CLI; the summary binds to the manifest
        self.assertEqual(H.main(["--dataset", self.val, "--predictions", str(rd / "predictions.jsonl"),
                                 "--out", str(rd / "again.json")]), 0)
        (rd / "again.json").unlink()
        m = json.loads((rd / "manifest.json").read_text())
        summary = json.loads((rd / "summary.json").read_text())
        SC.T.validate_manifest(m)
        SC.T.bind_summary(m, summary, rd / "predictions.jsonl")
        self.assertEqual((m["technique"], m["seed"], m["tier"]), ("sft", TRAIN_SEED, 1))
        cfg = m["config"]
        self.assertEqual(cfg["calibration"], "none")
        self.assertEqual(cfg["predictions_sha256"], hashlib.sha256((rd / "predictions.jsonl").read_bytes()).hexdigest())
        self.assertEqual(cfg["chat_template"]["kwargs"], {"enable_thinking": False})
        self.assertFalse(cfg["confirmatory"])
        self.assertIn("injected", " ".join(cfg["not_confirmatory_because"]))
        lin = cfg["lineage"]
        self.assertEqual((lin["run_id"], lin["run_dir"], lin["adapter_sha256"], lin["manifest_sha256"]),
                         (tm["run_id"], str(run.resolve()), tm["training"]["adapter_sha256"],
                          hashlib.sha256((run / "manifest.json").read_bytes()).hexdigest()))
        self.assertIsNone(lin["warm_start"])
        self.assertEqual(cfg["training_prompt_sha256"], tm["prompt_sha256"])
        self.assertFalse(cfg["adapter"]["trainable"])
        self.assertEqual(m["prompt_sha256"], hashlib.sha256(PR.tier1_prompt_text("zeroshot", None).encode()).hexdigest())
        self.assertEqual([d["path"] for d in m["datasets"]], [str(Path(self.val).resolve())])
        # the adapter changed the model: the scored predictions are not the base model's
        base, tok = self.base()
        pr = PR.run_tier1(self.train, self.val, str(self.root / "base"), ["zeroshot"], model=base, tokenizer=tok)
        self.assertNotEqual([(p["p_confirm"], p["p_reject"]) for p in preds],
                            [(p["p_confirm"], p["p_reject"])
                             for p in read_lines(Path(pr["runs"][0]["dir"]) / "predictions.jsonl")])
        # the done-test: P-06 accepts the scored run
        import calibrate as CAL
        cal_out = self.root / "calibration"
        with contextlib.redirect_stdout(io.StringIO()):
            rc = CAL.main(["--val", self.val, "--run", str(rd), "--out", str(cal_out)])
        self.assertEqual(rc, 0)
        res = json.loads((cal_out / "calibrated.json").read_text())
        (crow,) = res["rows"]
        self.assertEqual((crow["technique"], crow["seed"]), ("sft", TRAIN_SEED))

    def test_deterministic(self):
        run = self.train_sft()
        a = self.score(run, "a")
        b = self.score(run, "b")
        self.assertEqual((Path(a["runs"][0]["dir"]) / "predictions.jsonl").read_bytes(),
                         (Path(b["runs"][0]["dir"]) / "predictions.jsonl").read_bytes())

    def test_cli(self):
        run = self.train_sft()
        model, tok = self.base()
        with contextlib.redirect_stdout(io.StringIO()) as out:
            rc = SC.main(["--run", str(run), "--val", self.val, "--out", str(self.root / "cli")], model=model,
                         tokenizer=tok)
        self.assertEqual(rc, 0)
        self.assertEqual(json.loads(out.getvalue())["runs"][0]["technique"], "sft")
        with contextlib.redirect_stderr(io.StringIO()) as err:  # the same out again: refused, exit 2
            rc = SC.main(["--run", str(run), "--val", self.val, "--out", str(self.root / "cli")],
                         model=Untouchable(), tokenizer=Untouchable())
        self.assertEqual(rc, 2)
        self.assertIn("exists", err.getvalue())

    def test_adapter_is_loaded_non_trainable_and_rehashed(self):
        run = self.train_sft()
        tr = SC.verify_training_run(run)
        base, _ = self.base()
        model = SC.load_adapter(base, tr)
        self.assertFalse(model.training)
        self.assertFalse(any(p.requires_grad for p in model.parameters()))
        self.assertTrue(any("lora_B" in n for n, _ in model.named_parameters()))
        f = next(p for p in (run / L.ADAPTER_DIR).iterdir() if p.is_file())
        f.write_bytes(f.read_bytes() + b"\n")  # changed between verification and loading
        self.assertRefused(lambda: SC.load_adapter(self.base()[0], tr), "changed after it was verified")

    def test_mps_trained_run_is_scored_as_smoke(self):
        run = self.train_sft()
        edit_manifest(run, device={"requested": "mps", "resolved": "mps", "class": "mps", "dtype": "float32",
                                   "chip": "Apple M-test"})
        index = self.score(run)
        m = json.loads((Path(index["runs"][0]["dir"]) / "manifest.json").read_text())
        self.assertFalse(m["config"]["confirmatory"])
        self.assertTrue(any("mps" in w for w in m["config"]["not_confirmatory_because"]))

    def test_distill_arms_are_named_by_variant(self):
        self.assertEqual(SC.arm_technique({"technique": "distill", "config": {"distill_variant": "reasoning"}}),
                         "distill-reasoning")
        self.assertEqual(SC.arm_technique({"technique": "dpo", "config": {"distill_variant": None}}), "dpo")


@unittest.skipUnless(TRAIN_STACK, SKIP_REASON)
class TestTier1Refusals(Tier1Fixture):
    STEPS = 2

    def setUp(self):
        super().setUp()
        self.run = self.train_sft()

    def refused(self, text, run=None, **kw):
        kw.setdefault("model", Untouchable())
        kw.setdefault("tokenizer", Untouchable())
        e = self.assertRefused(lambda: self.score(run or self.run, **kw), text)
        self.assertFalse((self.root / "scored").exists())
        return e

    def test_unfinished_run(self):
        edit_manifest(self.run, status="failed")
        self.refused("status 'failed'")

    def test_adapter_hash_mismatch(self):
        f = next(p for p in (self.run / L.ADAPTER_DIR).iterdir() if p.is_file())
        f.write_bytes(f.read_bytes() + b"\n")
        self.refused("do not hash to the manifest's training.adapter_sha256")

    def test_copied_or_moved_run(self):
        moved = self.root / "moved"
        shutil.copytree(self.run, moved)
        self.refused("copied or moved", run=moved)

    def test_student_revision_not_the_pin(self):
        edit_manifest(self.run, student_checkpoint_revision="0" * 40)
        self.refused("STUDY.lock pins")
        edit_manifest(self.run, student_checkpoint_revision=C.resolve_student("student_0_6b").revision,
                      student_checkpoint_id="Qwen/Qwen3-1.7B")
        self.refused("STUDY.lock pins")

    def test_mlx_run(self):
        edit_manifest(self.run, backend="mlx")
        self.refused("'mlx' run")

    def test_prompt_mismatch(self):
        edit_manifest(self.run, prompt_sha256="0" * 64)
        self.refused("scored as it was trained")

    def test_test_heldout_and_real_paths(self):
        for name in ("test.jsonl", "heldout.jsonl"):
            p = write_jsonl(self.root / "split" / "tier1" / name, self.val_recs)
            with self.subTest(name):
                self.refused("", val=p)  # a held-out name, or not val.jsonl: refused either way
        p = write_jsonl(self.root / "test" / "tier1" / "val.jsonl", self.val_recs)
        self.refused("test, held-out or real path", val=p)
        real = write_jsonl(self.root / "realset" / "tier1" / "val.jsonl", self.val_recs)
        self.refused("test, held-out or real path", val=real)

    def test_heldout_and_real_records(self):
        bad = dict(self.val_recs[0], family="twin")
        p = write_jsonl(self.root / "s2" / "tier1" / "val.jsonl", [bad] + self.val_recs[1:])
        self.refused("", val=p)
        real = dict(self.val_recs[0], source="real")
        p = write_jsonl(self.root / "s3" / "tier1" / "val.jsonl", [real] + self.val_recs[1:])
        self.refused("real", val=p)

    def test_existing_output(self):
        (self.root / "scored" / (json.loads((self.run / "manifest.json").read_text())["run_id"] + "-val")).mkdir(
            parents=True)
        e = self.assertRefused(lambda: self.score(self.run, model=Untouchable(), tokenizer=Untouchable()), "exists")
        self.assertIn("choose another --out", str(e))

    def test_tier_mismatch(self):
        t2 = write_jsonl(self.root / "split" / "tier2" / "val.jsonl", self.val_recs)
        self.refused("tier mismatch", val=t2)
        self.refused("tier mismatch", val=None, tasks=t2)

    def test_scenario_overlap_with_the_training_data(self):
        p = write_jsonl(self.root / "s4" / "tier1" / "val.jsonl", self.val_recs + self.train_recs[:1])
        self.refused("share scenario", val=p)

    def test_training_data_changed_since_training(self):
        Path(self.train).write_text(Path(self.train).read_text() + "\n")
        self.refused("no longer hashes")

    def test_require_confirmatory(self):
        e = self.refused("would not be confirmatory", require_confirmatory=True)
        self.assertIn("injected", str(e))

    def test_adapter_changed_while_scoring(self):
        f = next(p for p in (self.run / L.ADAPTER_DIR).iterdir() if p.is_file())
        real = PR.tier1_prediction

        def touch_then(*a, **kw):
            if not f.read_bytes().endswith(b"\n\n"):
                f.write_bytes(f.read_bytes() + b"\n\n")
            return real(*a, **kw)

        with mock.patch.object(PR, "tier1_prediction", side_effect=touch_then):
            self.assertRefused(lambda: self.score(self.run), "changed while the run was scored")
        self.assertFalse((self.root / "scored").exists())


class TestConfirmatoryRule(unittest.TestCase):
    def run_(self, **kw):
        m = {"technique": "sft", "tier": 1, "seed": 0, "run_id": "r", "config": {"student": "student_1_7b"},
             "device": {"requested": "cuda", "resolved": "cuda", "class": "cuda-or-cpu", "dtype": "bfloat16"},
             "datasets_changed_since_read": []}
        m.update(kw)
        return SC.TrainedRun("/r", "/r/adapter", m, "0" * 64, "1" * 64, C.resolve_student("student_1_7b"))

    def test_conditions(self):
        self.assertEqual(SC.confirmatory_status(self.run_(), False, None), (True, []))
        self.assertEqual(SC.confirmatory_status(self.run_(), False, True), (True, []))
        cases = {"injected": (self.run_(), True, None),
                 "student": (self.run_(config={"student": "student_0_6b"}), False, None),
                 "mps": (self.run_(device={"resolved": "mps"}), False, None),
                 "warm_start": (self.run_(technique="dpo"), False, None),
                 "changed since read": (self.run_(datasets_changed_since_read=["x"]), False, None),
                 "unpinned labelgen": (self.run_(data={"gate_pinned": False}), False, None),
                 "scoring gate": (self.run_(), False, False)}
        for text, args in cases.items():
            with self.subTest(text):
                ok, why = SC.confirmatory_status(*args)
                self.assertFalse(ok)
                self.assertEqual(len(why), 1)
                self.assertIn(text, why[0])
        ok, _ = SC.confirmatory_status(self.run_(technique="grpo", warm_start={"run_id": "s"}), False, None)
        self.assertTrue(ok)


# --- tier 2 ----------------------------------------------------------------------------

EXPLAIN = "You answer one question about a machine's state model."
TRAIN_SCENARIO, VAL_SCENARIO = "s-07bc4f28fb", "s-4230de4bfa"


@unittest.skipUnless(TRAIN_STACK, SKIP_REASON)
class TestTier2(unittest.TestCase):
    def setUp(self):
        import test_grpo as tg
        self.tg = tg
        self.bin = tg.labelgen_bin()  # SkipTest without Go
        self._td = tempfile.TemporaryDirectory(prefix="score-ckpt-t2-")
        self.root = Path(self._td.name)
        ts = tg.train_tasks()

        def pick(scen, kind, n):
            return [t for t in ts if t["scenario"] == scen and (t.get("template") or t["task"]) == kind][:n]

        train = pick(TRAIN_SCENARIO, "review", 2) + pick(TRAIN_SCENARIO, "relationship_strength", 1) + \
            pick(TRAIN_SCENARIO, "subject_count", 1)
        self.val_recs = pick(VAL_SCENARIO, "review", 1) + [t for t in ts if t["scenario"] == VAL_SCENARIO
                                                           and t["task"] == "explain" and t["registry"] == "explain"][:1]
        self.assertEqual([t["task"] for t in self.val_recs], ["review", "explain"])
        self.t2_train = write_jsonl(self.root / "tier2" / "train.jsonl", train)
        self.tasks = write_jsonl(self.root / "split" / "tier2" / "val.jsonl", self.val_recs)
        self.explain = self.root / "explain-v2.filled.md"
        self.explain.write_text(EXPLAIN, encoding="utf-8")
        cfg = {"technique": "sft", "tier": 2, "student": "student_0_6b", "seed": TRAIN_SEED, "lr": 1e-2, "batch": 2,
               "lora_r": 4, "lora_alpha": 8, "max_steps": 3, "cap_gpu_hours": 2.0, "train_data": [self.t2_train]}
        self.cfg_path = self.root / "cfg.json"
        self.cfg_path.write_text(json.dumps(cfg), encoding="utf-8")
        with contextlib.redirect_stderr(io.StringIO()):
            data = sft.build(C.make_config(cfg), labelgen=self.bin, snapshots=tg.SNAPSHOTS, explain_prompt=EXPLAIN,
                             allow_unpinned_gate=True)
        texts = tiny_lm.corpus(data) + [P.REASON_SYSTEM + P.REVIEW_CITE_ADDENDUM, EXPLAIN + P.EXPLAIN_VALUE_ADDENDUM,
                                        P.NO_MORE_CALLS, '{"suggested_action": "reject"}']
        for t in self.val_recs:
            texts += [t.get("rendering") or "", t.get("question") or ""]
        self.texts = texts
        self.run = self.root / "run"
        model, tok = self.base()
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            rc = sft.main(["--config", str(self.cfg_path), "--out", str(self.run), "--labelgen", self.bin,
                           "--snapshots", tg.SNAPSHOTS, "--explain-prompt", str(self.explain)],
                          model=model, tokenizer=tok, allow_unpinned_gate=True)
        self.assertEqual(rc, 0)

    def tearDown(self):
        self._td.cleanup()

    def base(self):
        return tiny(self.texts)

    def score(self, out="scored", **kw):
        if "model" not in kw:
            kw["model"], kw["tokenizer"] = self.base()
        kw.setdefault("tasks", self.tasks)
        kw.setdefault("snapshots", self.tg.SNAPSHOTS)
        kw.setdefault("labelgen", self.bin)
        kw.setdefault("explain_prompt", str(self.explain))
        kw.setdefault("max_new_tokens", 6)
        return SC.score(str(self.run), str(self.root / out), **kw)

    def test_review_and_explain_end_to_end(self):
        index = self.score(allow_unpinned_gate=True)
        rd = Path(index["runs"][0]["dir"])
        preds = read_lines(rd / "predictions.jsonl")
        self.assertEqual([p["item_id"] for p in preds], [t["id"] for t in self.val_recs])
        for p in preds:
            self.assertEqual((p["tier"], p["technique"], p["seed"]), (2, "sft", TRAIN_SEED))
            self.assertIn("answer", p)
            self.assertIsInstance(p["transcript"], list)
        summary = json.loads((rd / "summary.json").read_text())
        g = summary["groups"][0]
        self.assertEqual((g["tier2_review"]["n"], g["tier2_explain"]["n"]), (1, 1))
        m = json.loads((rd / "manifest.json").read_text())
        SC.T.validate_manifest(m)
        SC.T.bind_summary(m, summary, rd / "predictions.jsonl")
        cfg = m["config"]
        self.assertEqual(cfg["calibration"], "none")
        self.assertFalse(cfg["gate_pinned"])
        self.assertFalse(cfg["confirmatory"])
        why = " ".join(cfg["not_confirmatory_because"])
        self.assertIn("scoring gate", why)
        self.assertIn("unpinned labelgen", why)  # the training trajectories' gate
        self.assertEqual(cfg["chat_template"]["kwargs"], {"enable_thinking": False})
        self.assertEqual(sorted(cfg["registries"]), ["explain", "review"])
        self.assertEqual(H.main(["--dataset", self.tasks, "--predictions", str(rd / "predictions.jsonl"), "--out",
                                 str(rd / "again.json"), "--snapshots", self.tg.SNAPSHOTS, "--gate-bin", self.bin]), 0)
        # deterministic
        again = self.score("b", allow_unpinned_gate=True)
        self.assertEqual((rd / "predictions.jsonl").read_bytes(),
                         (Path(again["runs"][0]["dir"]) / "predictions.jsonl").read_bytes())

    def assertRefused(self, fn, text):
        with self.assertRaises(PR.Refused) as cm:
            fn()
        self.assertIn(text, str(cm.exception))

    def test_unpinned_gate_refused_without_the_test_hatch(self):
        self.assertRefused(lambda: self.score(model=Untouchable(), tokenizer=Untouchable()), "")
        self.assertFalse((self.root / "scored").exists())

    def test_explain_prompt_must_be_the_trained_one(self):
        other = self.root / "other.md"
        other.write_text("Another prompt.", encoding="utf-8")
        self.assertRefused(lambda: self.score(explain_prompt=str(other), allow_unpinned_gate=True,
                                              model=Untouchable(), tokenizer=Untouchable()), "scored as it was trained")

    def test_tier_mismatch(self):
        t1 = write_jsonl(self.root / "split" / "tier1" / "val.jsonl", self.val_recs)
        self.assertRefused(lambda: self.score(tasks=t1, allow_unpinned_gate=True, model=Untouchable(),
                                              tokenizer=Untouchable()), "tier mismatch")
        self.assertRefused(lambda: self.score(tasks=None, val=self.tasks, model=Untouchable(),
                                              tokenizer=Untouchable()), "tier mismatch")


if __name__ == "__main__":
    unittest.main()
