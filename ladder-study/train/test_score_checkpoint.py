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
        want_id = f"injected:model+{tm['run_id']}@{tm['training']['adapter_sha256'][:12]}"
        for p in preds:
            self.assertEqual((p["tier"], p["seed"], p["technique"], p["model_id"]),
                             (1, TRAIN_SEED, "sft", want_id))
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
        why = " ".join(cfg["not_confirmatory_because"])
        self.assertIn("the base model was injected (tests)", why)
        self.assertIn("trained an injected base model", why)  # the training run's own base record
        self.assertEqual(tm["base"], {"injected": True, "name_or_path": None})
        self.assertEqual((cfg["checkpoint_id"], m["model_id"]),
                         (f"{tm['run_id']}@{tm['training']['adapter_sha256']}", want_id))
        self.assertEqual(cfg["reading"], "first-token")
        self.assertEqual(cfg["sent_vs_trained"]["compared"], {"prompt_sha256": "equal (refused otherwise)"})
        self.assertTrue(cfg["sent_vs_trained"]["not_compared"])
        lin = cfg["lineage"]
        self.assertEqual((lin["git_commit"], lin["scoring_git_commit"]), (tm["git_commit"], m["git_commit"]))
        self.assertEqual(lin["base"], tm["base"])
        self.assertIsNone(lin["generation"])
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
        self.assertEqual((crow["model_id"], crow["technique"], crow["seed"]), (want_id, "sft", TRAIN_SEED))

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
        for name, text in (("test.jsonl", "test, held-out or real path"), ("heldout.jsonl", "is not <split>/tier1/val.jsonl")):
            p = write_jsonl(self.root / "split" / "tier1" / name, self.val_recs)
            with self.subTest(name):
                self.refused(text, val=p)
        p = write_jsonl(self.root / "test" / "tier1" / "val.jsonl", self.val_recs)
        self.refused("test, held-out or real path", val=p)
        real = write_jsonl(self.root / "realset" / "tier1" / "val.jsonl", self.val_recs)
        self.refused("test, held-out or real path", val=real)

    def test_heldout_and_real_records(self):
        bad = dict(self.val_recs[0], family="twin")
        p = write_jsonl(self.root / "s2" / "tier1" / "val.jsonl", [bad] + self.val_recs[1:])
        self.refused("family 'twin' is not a training family", val=p)
        real = dict(self.val_recs[0], source="real")
        p = write_jsonl(self.root / "s3" / "tier1" / "val.jsonl", [real] + self.val_recs[1:])
        self.refused("real records are held out", val=p)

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
        self.assertIn("the base model was injected (tests)", str(e))
        self.assertIn("trained an injected base model", str(e))

    def test_training_run_without_base_record_or_dirty_or_overran(self):
        m = json.loads((self.run / "manifest.json").read_text())
        del m["base"]
        m["git_dirty"] = True
        m["budget"] = dict(m["budget"], overran=True)
        (self.run / "manifest.json").write_text(json.dumps(m))
        e = self.refused("would not be confirmatory", require_confirmatory=True)
        for text in ("has no base record", "git tree was dirty", "budget overran"):
            self.assertIn(text, str(e))

    def test_training_manifest_invalid(self):
        m = json.loads((self.run / "manifest.json").read_text())
        del m["seed"]
        (self.run / "manifest.json").write_text(json.dumps(m))
        self.refused("missing required fields: seed")

    def test_training_manifest_with_a_heldout_dataset(self):
        m = json.loads((self.run / "manifest.json").read_text())
        m["datasets"].append({"path": str(self.root / "test" / "tier1" / "traces.jsonl"), "sha256": "0" * 64})
        (self.run / "manifest.json").write_text(json.dumps(m))
        self.refused("held-out dataset paths refused before analysis-run")

    def warm_child(self, **ws):
        """A second toy SFT run relabelled as a DPO run warm-started from ``self.run`` (prompt hashes equal:
        every technique records distill.prompt_text)."""
        child = self.train_sft("child")
        pm = json.loads((self.run / "manifest.json").read_text())
        rec = {"run_id": pm["run_id"], "run_dir": str(self.run.resolve()), "technique": "sft",
               "adapter_sha256": pm["training"]["adapter_sha256"], "gpu_hours": pm["gpu_hours"]}
        rec.update(ws)
        edit_manifest(child, technique="dpo", warm_start=rec)
        return child

    def test_warm_start_parent_is_read_and_its_record_applied(self):
        child = self.warm_child()
        edit_manifest(self.run, git_dirty=True)
        rd = Path(self.score(child, model=self.base()[0], tokenizer=self.base()[1])["runs"][0]["dir"])
        cfg = json.loads((rd / "manifest.json").read_text())["config"]
        why = " ".join(cfg["not_confirmatory_because"])
        pid = json.loads((self.run / "manifest.json").read_text())["run_id"]
        self.assertIn(f"warm-start parent {pid} trained an injected base model", why)
        self.assertIn(f"warm-start parent {pid}'s git tree was dirty", why)
        par = cfg["lineage"]["warm_start_parent"]
        self.assertEqual((par["run_id"], par["run_dir"], par["git_dirty"], par["base"]["injected"]),
                         (pid, str(self.run.resolve()), True, True))
        self.assertEqual(par["manifest_sha256"], hashlib.sha256((self.run / "manifest.json").read_bytes()).hexdigest())
        self.assertEqual(len(par["not_confirmatory_because"]), 2)
        pm = json.loads((self.run / "manifest.json").read_text())
        self.assertEqual(par["device"], pm["device"])
        self.assertIsInstance(par["device"], dict)
        self.assertIs(par["budget_overran"], False)
        self.assertIn("gate_pinned", par)
        self.assertIsNone(par["gate_pinned"])  # a tier-1 sft run records no gate

    def test_warm_start_parent_lineage_fields_follow_its_manifest(self):  # P-09b (L-d)
        child = self.warm_child()
        m = json.loads((self.run / "manifest.json").read_text())
        m["budget"]["overran"] = True
        m["data"] = dict(m.get("data") or {}, gate_pinned=True)
        (self.run / "manifest.json").write_text(json.dumps(m))
        rd = Path(self.score(child)["runs"][0]["dir"])
        par = json.loads((rd / "manifest.json").read_text())["config"]["lineage"]["warm_start_parent"]
        self.assertEqual((par["budget_overran"], par["gate_pinned"], par["device"]), (True, True, m["device"]))

    def test_warm_start_parent_refusals(self):
        self.refused("do not hash to the warm-start record's adapter_sha256", run=self.warm_child(adapter_sha256="0" * 64))
        shutil.rmtree(self.root / "child")
        self.refused("names no run_dir and adapter_sha256", run=self.warm_child(run_dir=None))
        shutil.rmtree(self.root / "child")
        self.refused("not a readable run manifest", run=self.warm_child(run_dir=str(self.root / "nowhere")))
        shutil.rmtree(self.root / "child")
        child = self.warm_child()
        edit_manifest(self.run, technique="distill")
        self.refused("a warm start is a finished sft run", run=child)
        edit_manifest(self.run, technique="sft", run_dir="/elsewhere")
        self.refused("a copied or moved run is refused", run=child)

    def test_warm_start_parent_identity_and_record_refusals(self):  # P-09b (L-a, L-b, L-d)
        good = json.loads((self.run / "manifest.json").read_text())

        def parent(**kw):
            (self.run / "manifest.json").write_text(json.dumps({**good, **kw}))

        child = self.warm_child(run_id="another-run")  # L-a: the record names another run
        self.refused("is not the warm-start record's run_id 'another-run'", run=child)
        shutil.rmtree(self.root / "child")
        child = self.warm_child()
        self.score(child, out="ok")  # the unedited parent is accepted
        # L-a: the parent's own training record disagrees with the warm-start record (its files still hash to the
        # record, so only this check sees it)
        parent(training={**good["training"], "adapter_sha256": "0" * 64})
        self.refused("its manifest's training.adapter_sha256 '" + "0" * 64, run=child)
        # L-b: a malformed device record is refused cleanly
        parent(device="mps")
        self.refused("its manifest's device record 'mps' is malformed: not an object", run=child)
        parent(device={"resolved": "mps"})
        self.refused("device record {'resolved': 'mps'} is malformed", run=child)
        # L-d: a failed sft run (technique unchanged) and a parent with a held-out dataset
        parent(status="failed")
        self.refused("a failed 'sft' run; a warm start is a finished sft run", run=child)
        parent(datasets=good["datasets"] + [{"path": str(self.root / "test" / "tier1" / "traces.jsonl"),
                                             "sha256": "0" * 64}])
        self.refused("not a readable run manifest without held-out data", run=child)
        # the CLI: exit 2 and a message, no traceback
        parent(device="mps")
        with contextlib.redirect_stderr(io.StringIO()) as err:
            rc = SC.main(["--run", str(child), "--val", self.val, "--out", str(self.root / "cli")],
                         model=Untouchable(), tokenizer=Untouchable())
        self.assertEqual(rc, 2)
        self.assertIn("device record 'mps' is malformed", err.getvalue())
        self.assertNotIn("Traceback", err.getvalue())

    def test_unknown_technique(self):
        edit_manifest(self.run, technique="lora")
        self.refused("not a Stage-1 training technique")

    def test_malformed_device_record(self):
        edit_manifest(self.run, device={"resolved": "mps"})
        self.refused("device record {'resolved': 'mps'} is malformed")

    def test_train_data_on_a_heldout_path(self):
        m = json.loads((self.run / "manifest.json").read_text())
        m["config"]["train_data"] = [str(self.root / "test" / "tier1" / "train.jsonl")]
        (self.run / "manifest.json").write_text(json.dumps(m))
        self.refused("is a test, held-out or real path")

    def test_tier2_arguments_on_a_tier1_run(self):
        for kw in ({"snapshots": "s"}, {"labelgen": "l"}, {"explain_prompt": "e"}):
            with self.subTest(kw):
                self.refused("are tier-2 arguments; this run is tier 1", **kw)

    def test_unknown_device(self):
        self.refused("device must be one of", device="tpu")
        # refused before the training run is even read
        self.refused("device must be one of", run=self.root / "no-such-run", device="tpu")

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


class TestBaseRecord(unittest.TestCase):
    def test_loop_base_record(self):
        cfg = types.SimpleNamespace(student_pin=C.resolve_student("student_1_7b"))
        pin = cfg.student_pin
        self.assertEqual(L.base_record(cfg), {"injected": False, "repo": pin.repo, "revision": pin.revision})
        named = types.SimpleNamespace(config=types.SimpleNamespace(_name_or_path="/local/qwen"))
        self.assertEqual(L.base_record(cfg, named), {"injected": True, "name_or_path": "/local/qwen"})
        self.assertEqual(L.base_record(cfg, object()), {"injected": True, "name_or_path": None})


class TestConfirmatoryRule(unittest.TestCase):
    def run_(self, **kw):
        m = {"technique": "sft", "tier": 1, "seed": 0, "run_id": "r", "config": {"student": "student_1_7b"},
             "device": {"requested": "cuda", "resolved": "cuda", "class": "cuda-or-cpu", "dtype": "bfloat16"},
             "datasets_changed_since_read": [], "base": {"injected": False, "repo": "Qwen/Qwen3-1.7B", "revision": "x"},
             "git_dirty": False, "budget": {"overran": False}}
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
                 "gate_pinned False": (self.run_(tier=2, data={"gate_pinned": False}), False, True),
                 "gate_pinned None": (self.run_(tier=2, data={}), False, True),
                 "grpo gate_pinned None": (self.run_(tier=2, technique="grpo", warm_start={}), False, True),
                 "scoring gate": (self.run_(), False, False),
                 "no base record": (self.run_(base=None), False, None),
                 "base.injected missing": (self.run_(base={}), False, None),
                 "trained an injected base": (self.run_(base={"injected": True}), False, None),
                 "git tree was dirty": (self.run_(git_dirty=True), False, None),
                 "git_dirty None": (self.run_(git_dirty=None), False, None),
                 "budget overran": (self.run_(budget={"overran": True}), False, None),
                 "budget.overran None": (self.run_(budget={}), False, None),
                 "trace gate provenance not recorded": (self.run_(tier=2, technique="distill", config={
                     "student": "student_1_7b", "distill_variant": "answer"}), False, True),
                 "base 'false'": (self.run_(base={"injected": "false"}), False, None),
                 "base None": (self.run_(base={"injected": None}), False, None),
                 "base 0": (self.run_(base={"injected": 0}), False, None)}
        texts = {"gate_pinned False": "data.gate_pinned False", "gate_pinned None": "data.gate_pinned None",
                 "grpo gate_pinned None": "data.gate_pinned None", "no base record": "has no base record",
                 "base.injected missing": "has no base record", "git_dirty None": "git_dirty None",
                 "budget.overran None": "budget.overran None", "base 'false'": "base.injected 'false'",
                 "base None": "base.injected None", "base 0": "base.injected 0"}
        for name, args in cases.items():
            with self.subTest(name):
                ok, why = SC.confirmatory_status(*args)
                self.assertFalse(ok)
                self.assertEqual(len(why), 1, why)
                self.assertIn(texts.get(name, name), why[0])
        ok, _ = SC.confirmatory_status(self.run_(technique="grpo", warm_start={"run_id": "s"}), False, None)
        self.assertTrue(ok)
        # tier-2 runs that record the pinned gate are confirmatory (sft, grpo and, since P-09b, dpo, which refuses
        # unpinned samples at load and records the field)
        self.assertEqual(SC.confirmatory_status(self.run_(tier=2, data={"gate_pinned": True}), False, True), (True, []))
        self.assertEqual(SC.confirmatory_status(self.run_(tier=2, technique="dpo", warm_start={},
                                                          data={"gate_pinned": True}), False, True), (True, []))
        # the decided D-19(ii) reading: a tier-1 distill-reasoning run that records its target rule follows the
        # normal rule
        self.assertEqual(SC.confirmatory_status(self.run_(technique="distill", config={
            "student": "student_1_7b", "distill_variant": "reasoning"}, data={"tier1_reasoning_target": "letter"}),
            False, None), (True, []))
        self.assertEqual(SC.TIER1_REASONING_TARGET, SC.distill.TIER1_REASONING_TARGET)

    def test_dpo_tier2_gate_record(self):  # P-09b
        for data, text in (({}, "data.gate_pinned None"), ({"gate_pinned": False}, "data.gate_pinned False"),
                           (None, "data.gate_pinned None")):
            with self.subTest(data):
                ok, why = SC.confirmatory_status(self.run_(tier=2, technique="dpo", warm_start={}, data=data),
                                                 False, True)
                self.assertFalse(ok)
                self.assertEqual(len(why), 1, why)
                self.assertIn(text, why[0])
        # tier 1 has no gate: a tier-1 dpo run needs no gate_pinned
        self.assertEqual(SC.confirmatory_status(self.run_(technique="dpo", warm_start={}), False, None), (True, []))

    def test_tier1_distill_reasoning_needs_the_target_rule_marker(self):  # P-09b (L-e)
        cfg = {"student": "student_1_7b", "distill_variant": "reasoning"}
        for data in ({}, None, {"tier1_reasoning_target": "completion"}, {"tier1_reasoning_target": None},
                     {"kept": 3}):
            with self.subTest(data):
                ok, why = SC.confirmatory_status(self.run_(technique="distill", config=cfg, data=data), False, None)
                self.assertFalse(ok)
                self.assertEqual(len(why), 1, why)
                self.assertIn("does not record the reasoning-arm target rule", why[0])
        ok, why = SC.confirmatory_status(self.run_(technique="distill", config=cfg), False, None)  # no data at all
        self.assertFalse(ok)
        # the answer arm, and a tier-2 reasoning run (not confirmatory for its own reasons), are not asked for it
        self.assertEqual(SC.confirmatory_status(self.run_(technique="distill", config={
            "student": "student_1_7b", "distill_variant": "answer"}), False, None), (True, []))
        ok, why = SC.confirmatory_status(self.run_(tier=2, technique="distill", config=cfg), False, True)
        self.assertFalse(any("target rule" in w for w in why))

    def test_tier2_distill_reasoning_has_both_reasons(self):
        ok, why = SC.confirmatory_status(self.run_(tier=2, technique="distill", config={
            "student": "student_1_7b", "distill_variant": "reasoning"}), False, True)
        self.assertFalse(ok)
        self.assertEqual(len(why), 2)
        self.assertIn("trace gate provenance not recorded", why[0])
        self.assertIn("D-19(ii) decides the tier-1 reading only", why[1])

    def test_warm_start_parent_conditions(self):
        good_parent = {"technique": "sft", "tier": 1, "base": {"injected": False}, "git_dirty": False,
                       "budget": {"overran": False}, "device": {"resolved": "cuda"}, "datasets_changed_since_read": []}

        def child(**pkw):
            r = self.run_(technique="dpo", warm_start={"run_id": "p"})
            return SC.TrainedRun(r.run_dir, r.adapter_dir, r.manifest, r.manifest_sha256, r.adapter_sha256, r.pin,
                                 {"run_id": "p", "manifest": {**good_parent, **pkw}})

        self.assertEqual(SC.confirmatory_status(child(), False, None), (True, []))
        cases = {"trained an injected base": {"base": {"injected": True}}, "has no base record": {"base": None},
                 "git tree was dirty": {"git_dirty": True}, "budget overran": {"budget": {"overran": True}},
                 "trained on mps": {"device": {"resolved": "mps"}},
                 "data.gate_pinned None": {"tier": 2, "data": {}}}
        for text, pkw in cases.items():
            with self.subTest(text):
                ok, why = SC.confirmatory_status(child(**pkw), False, None)
                self.assertFalse(ok)
                self.assertEqual(len(why), 1, why)
                self.assertIn("warm-start parent p", why[0])
                self.assertIn(text, why[0])

    def test_reasoning_counts(self):
        def call(ended, mass, answered="A", n=5):
            return {"reasoning_ended": ended, "mass": mass, "answered": answered, "completion_tokens": n}
        decided = [{"calls": [call(True, 0.9, n=3)]}, {"calls": [call(False, 0.0, "", n=8)]},
                   {"calls": [call(True, 0.0, "**"), call(True, 0.2, "The", n=6)]},
                   {"calls": [call(True, 0.95), call(False, 0.0, "", n=4)]}]
        self.assertEqual(SC.reasoning_counts(decided), {
            "n_calls": 6, "n_calls_no_end": 2, "n_calls_ended_no_letter": 1, "n_calls_ended_low_mass": 2,
            "min_option_mass": 0.5, "top1_ended_low_mass": {"**": 1, "The": 1}, "n_items_no_letter": 2,
            "max_tokens": 8})

    def test_lineage_records_grpo_generation(self):
        r = self.run_(technique="grpo", config={"student": "student_1_7b", "max_new_tokens": 512, "grpo_group_size": 8,
                                                "grpo_temperature": 1.0, "distill_variant": None},
                      git_commit="c", datasets=[], gpu_hours=0.0, prompt_sha256="p", teacher_version_id=None,
                      student_checkpoint_id="Qwen/Qwen3-1.7B", student_checkpoint_revision="x")
        self.assertEqual(SC.lineage(r)["generation"], {"max_new_tokens": 512, "grpo_group_size": 8,
                                                       "grpo_temperature": 1.0})


# --- D-19(ii): the tier-1 distill-reasoning reading --------------------------------------

class Markov:
    """A model whose next-token logits depend on the last input token only (``chain[last][next]``, else ``rest``)."""

    def __init__(self, n_vocab: int, chain: dict, rest: float = -8.0):
        import torch
        w = torch.full((n_vocab, n_vocab), rest)
        for a, row in chain.items():
            for b, v in row.items():
                w[a, b] = v
        self.w = torch.nn.Parameter(w)
        self.training = False

    def parameters(self):
        return iter([self.w])

    def eval(self):
        self.training = False
        return self

    def train(self, mode=True):
        self.training = mode
        return self

    def __call__(self, input_ids, **kw):
        return types.SimpleNamespace(logits=self.w.detach()[input_ids], cache=None)


@unittest.skipUnless(TRAIN_STACK, SKIP_REASON)
class TestAfterReasoningReader(unittest.TestCase):
    def setUp(self):
        self.tok = tiny_lm.tokenizer_for(["A B C weigh"] + corpus(VAL_RECS[:1]))
        self.id = self.tok.convert_tokens_to_ids

    def backend(self, chain, cap=6):
        model = Markov(len(self.tok), {self.id(a): {self.id(b): v for b, v in row.items()} for a, row in chain.items()})
        return SC.AfterReasoningBackend(PR.LocalModel(model, self.tok), "m", cap)

    def ask(self, be):
        return be.ask(VAL_RECS[0]["rendering"], P.ACTION_QUESTION, P.ACTION_OPTIONS)

    def test_separator_of_the_template(self):
        end, sep_ids, sep = SC.reader_setup(self.tok)
        self.assertEqual((end, sep_ids, sep.strip()), (self.id("</think>"), [], ""))

    def test_letter_read_right_after_the_reasoning_ends(self):
        import math
        be = self.backend({"assistant": {"<think>": 5.0}, "<think>": {"weigh": 5.0}, "weigh": {"</think>": 5.0},
                           "</think>": {"A": 3.0, "B": 1.0, "weigh": 2.0}})
        got = self.ask(be)
        self.assertTrue(got["reasoning_ended"])
        self.assertEqual((got["answered"], got["completion_tokens"]), ("A", 3))  # <think> weigh </think>
        self.assertAlmostEqual(got["probs"]["confirm"] / got["probs"]["reject"], math.exp(2.0), places=4)
        self.assertEqual(got["probs"]["defer"], 0.0)
        self.assertGreater(got["mass"], 0.5)
        self.assertEqual(got, {**self.ask(be), "seconds": got["seconds"]})  # deterministic

    def test_separator_tokens_come_before_the_letter(self):
        import math
        tok = tiny_lm.tokenizer_for(["A B C weigh SEP"] + corpus(VAL_RECS[:1]))
        tok.chat_template = tiny_lm.CHAT_TEMPLATE.replace("</think> {% endif %}{{ m.content }}",
                                                          "</think> SEP {% endif %}{{ m.content }}")
        self.assertEqual(tok.chat_template.count("</think> SEP"), 1)
        end, sep_ids, sep = SC.reader_setup(tok)
        self.assertEqual((sep.strip(), sep_ids), ("SEP", [tok.convert_tokens_to_ids("SEP")]))
        i = tok.convert_tokens_to_ids
        chain = {"assistant": {"<think>": 5.0}, "<think>": {"weigh": 5.0}, "weigh": {"</think>": 5.0},
                 "</think>": {"SEP": 5.0, "A": -20.0, "B": -20.0, "C": -20.0}, "SEP": {"A": 3.0, "B": 1.0}}
        model = Markov(len(tok), {i(a): {i(b): v for b, v in row.items()} for a, row in chain.items()})
        got = SC.AfterReasoningBackend(PR.LocalModel(model, tok), "m", 6).ask(
            VAL_RECS[0]["rendering"], P.ACTION_QUESTION, P.ACTION_OPTIONS)
        self.assertEqual(got["answered"], "A")  # read after </think> SEP, not at SEP's position
        self.assertAlmostEqual(got["probs"]["confirm"] / got["probs"]["reject"], math.exp(2.0), places=4)

    def test_no_end_within_the_cap_or_end_of_turn_first_has_no_mass(self):
        for name, chain in (("cap", {"assistant": {"<think>": 5.0}, "<think>": {"weigh": 5.0}, "weigh": {"weigh": 5.0},
                                     "</think>": {"A": 9.0}}),
                            ("end of turn", {"assistant": {"<think>": 5.0}, "<think>": {"weigh": 5.0},
                                             "weigh": {"<|im_end|>": 5.0}, "</think>": {"A": 9.0}})):
            with self.subTest(name):
                got = self.ask(self.backend(chain, cap=4))
                self.assertFalse(got["reasoning_ended"])
                self.assertEqual((got["mass"], got["probs"]["confirm"], got["answered"]), (0.0, 0.0, ""))
                pred = PR.tier1_prediction(VAL_RECS[0], "m", "distill-reasoning", {
                    "actions": got["probs"], "option_mass": got["mass"], "calls": [got]})
                self.assertEqual(pred["option_mass"], 1e-12)  # the harness's low-mass rule scores it 0.5

    def test_undirected_second_call_is_read_after_its_reasoning(self):
        import math
        chain = {"assistant": {"<think>": 5.0}, "<think>": {"weigh": 5.0}, "weigh": {"</think>": 5.0},
                 "</think>": {"A": 3.0, "B": 1.0, "weigh": 2.0}}
        rec = dict(VAL_RECS[0], undirected=True, label_reverse="spurious")
        d = self.backend(chain).decide(rec)
        self.assertEqual(len(d["calls"]), 2)
        self.assertTrue(all(c["reasoning_ended"] for c in d["calls"]))
        o = d["orientation"]
        self.assertAlmostEqual(o[rec["from"]] / o[rec["to"]], math.exp(2.0), places=4)  # A = from, B = to
        self.assertEqual(d["option_mass"], min(c["mass"] for c in d["calls"]))
        # the orientation call without an end: no orientation mass, and the item's option mass is that minimum
        chain2 = dict(chain)
        be = self.backend(chain2)
        real = be.ask
        n = []

        def second_has_no_end(state, question, opts):
            n.append(question)
            if question == P.ORIENTATION_QUESTION:
                be.policy.stop = frozenset(be.policy.stop - {be.end_id})
            return real(state, question, opts)
        be.ask = second_has_no_end
        d = be.decide(rec)
        self.assertEqual(n, [P.ACTION_QUESTION, P.ORIENTATION_QUESTION])
        self.assertEqual((d["calls"][1]["reasoning_ended"], d["option_mass"]), (False, 0.0))

    def test_separator_that_merges_with_a_letter_is_refused(self):
        class Tok:
            def __call__(self, text, add_special_tokens=False):
                table = {"</think>": [1], "\n": [2], "A": [3], "B": [4], "C": [5], "\nA": [6]}
                return {"input_ids": table.get(text, [9])}

            def decode(self, ids, skip_special_tokens=False):
                return "</think>" if ids == [1] else "?"

            def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=False, **kw):
                return "<think> r </think>\n" + msgs[-1]["content"]
        with self.assertRaises(PR.Refused) as cm:
            SC.reader_setup(Tok())
        self.assertIn("merges with option letter 'A'", str(cm.exception))

    def test_think_end_must_decode_to_itself(self):
        class Tok:
            def __call__(self, text, add_special_tokens=False):
                return {"input_ids": [1]}

            def decode(self, ids, skip_special_tokens=False):
                return "<unk>"
        with self.assertRaises(PR.Refused) as cm:
            SC.reader_setup(Tok())
        self.assertIn("is not one token", str(cm.exception))

    def test_cap_must_be_a_positive_integer(self):
        with self.assertRaises(PR.RO.RolloutError) as cm:
            self.backend({}, cap=0)
        self.assertIn("max_new_tokens must be an integer >= 1", str(cm.exception))

    def test_think_end_must_be_one_token(self):
        class Tok:
            def __call__(self, text, add_special_tokens=False):
                return {"input_ids": [1, 2]}
        with self.assertRaises(PR.Refused) as cm:
            SC.reader_setup(Tok())
        self.assertIn("is not one token", str(cm.exception))

    def test_qwen3_separator(self):
        pin = C.resolve_student("student_0_6b")
        try:
            from transformers import AutoTokenizer
            tok = AutoTokenizer.from_pretrained(pin.repo, revision=pin.revision, local_files_only=True)
        except Exception as e:  # noqa: BLE001
            self.skipTest(f"cached {pin.repo}@{pin.revision} tokenizer not available offline: {type(e).__name__}")
        end, sep_ids, sep = SC.reader_setup(tok)
        self.assertEqual((tok.decode([end]), sep, len(sep_ids)), ("</think>", "\n\n", 1))


TEACHER = C.read_lock()["teacher_version_id"]


@unittest.skipUnless(TRAIN_STACK, SKIP_REASON)
class TestAfterReasoningRun(Tier1Fixture):
    """A toy distill-reasoning checkpoint (traces: reasoning "evidence <signal>", answer the gold letter), scored with
    D-19(ii)'s reading end to end; P-06 accepts it."""
    STEPS = 150

    def train_distill(self) -> Path:
        # free-text completions, as a teacher writes them: the arm trains the letter parse_letter reads (distill.py)
        traces = [{"item_id": r["id"], "tier": 1, "variant": "reasoning", "question": "action",
                   "completion": "The answer is A" if r["label"] == "causal" else "**B**",
                   "reasoning": "evidence " + ("strong" if r["label"] == "causal" else "weak"), "gate_passed": None,
                   "decision_correct": True, "teacher_version_id": TEACHER} for r in self.train_recs]
        tp = write_jsonl(self.root / "teacher" / "traces.jsonl", traces)
        cfg = {"technique": "distill", "distill_variant": "reasoning", "teacher_traces": tp, "tier": 1,
               "student": "student_0_6b", "seed": TRAIN_SEED, "lr": 1e-2, "batch": 4, "lora_r": 4, "lora_alpha": 8,
               "max_steps": self.STEPS, "cap_gpu_hours": 2.0, "train_data": [self.train]}
        cp = self.root / "cfg-distill.json"
        cp.write_text(json.dumps(cfg), encoding="utf-8")
        out = self.root / "distill"
        model, tok = self.base()
        import distill as D
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(D.main(["--config", str(cp), "--out", str(out)], model=model, tokenizer=tok), 0)
        return out

    def test_end_to_end_deterministic_and_p06_accepts(self):
        run = self.train_distill()
        a = self.score(run, "a", reasoning_cap=8)
        rd = Path(a["runs"][0]["dir"])
        m = json.loads((rd / "manifest.json").read_text())
        cfg = m["config"]
        self.assertEqual((m["technique"], cfg["reading"], cfg["decision"]), ("distill-reasoning", "after-reasoning",
                                                                             "D-19(ii)"))
        self.assertEqual(cfg["chat_template"]["kwargs"], {"enable_thinking": True})
        self.assertEqual(cfg["decoding"]["reasoning_cap"], 8)
        self.assertEqual(cfg["letter_rule"], SC.AFTER_REASONING_RULE)
        self.assertEqual(cfg["reasoning"]["n_calls"], len(self.val_recs))
        rc = cfg["reasoning"]
        self.assertEqual((rc["n_calls_no_end"], rc["n_items_no_letter"], rc["n_calls_ended_low_mass"]), (0, 0, 0))
        preds_ = read_lines(rd / "predictions.jsonl")
        self.assertEqual(rc["max_tokens"], max(p["completion_tokens"] for p in preds_))
        self.assertGreater(rc["max_tokens"], 1)
        self.assertTrue(all(p["option_mass"] >= 0.5 for p in preds_))  # the letter is read right after </think>
        self.assertEqual(json.loads((run / "manifest.json").read_text())["data"]["kept"], len(self.train_recs))
        self.assertNotIn("thinking_note", cfg)
        self.assertFalse(any("distill" in w for w in cfg["not_confirmatory_because"]))  # the decided reading
        preds = read_lines(rd / "predictions.jsonl")
        self.assertEqual({p["technique"] for p in preds}, {"distill-reasoning"})
        self.assertEqual(H.main(["--dataset", self.val, "--predictions", str(rd / "predictions.jsonl"),
                                 "--out", str(self.root / "again.json")]), 0)
        b = self.score(run, "b", reasoning_cap=8)
        self.assertEqual((rd / "predictions.jsonl").read_bytes(),
                         (Path(b["runs"][0]["dir"]) / "predictions.jsonl").read_bytes())
        import calibrate as CAL
        with contextlib.redirect_stdout(io.StringIO()):
            rc = CAL.main(["--val", self.val, "--run", str(rd), "--out", str(self.root / "calibration")])
        self.assertEqual(rc, 0)

    def test_reasoning_cut_by_the_cap_is_counted(self):
        run = self.train_distill()
        rd = Path(self.score(run, "cut", reasoning_cap=1)["runs"][0]["dir"])
        rc = json.loads((rd / "manifest.json").read_text())["config"]["reasoning"]
        n = len(self.val_recs)
        self.assertEqual((rc["n_calls"], rc["n_calls_no_end"], rc["n_items_no_letter"], rc["max_tokens"]), (n, n, n, 1))
        self.assertTrue(all(p["option_mass"] == 1e-12 for p in read_lines(rd / "predictions.jsonl")))

    def test_reasoning_cap_must_be_a_positive_integer(self):
        run = self.train_distill()
        for bad in (0, True, 2.0):
            with self.subTest(bad):
                self.assertRefused(lambda: self.score(run, reasoning_cap=bad, model=Untouchable(),
                                                      tokenizer=Untouchable()), "reasoning_cap must be an integer")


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
        tools = cfg["sent_vs_trained"]["compared"]["tools"]
        self.assertEqual((tools["tool_names"], tools["registries_compared"], tools["labelgen_same_as_training"]),
                         ("equal", ["explain", "review"], True))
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
        self.assertRefused(lambda: self.score(model=Untouchable(), tokenizer=Untouchable()),
                           "is not a clean build of STUDY.lock's di_agent_commit")
        self.assertFalse((self.root / "scored").exists())

    def test_tools_differ_from_training(self):
        m = json.loads((self.run / "manifest.json").read_text())
        m["data"]["registries"]["review"] = ["get_state"]
        (self.run / "manifest.json").write_text(json.dumps(m))
        self.assertRefused(lambda: self.score(allow_unpinned_gate=True, model=Untouchable(), tokenizer=Untouchable()),
                           "registry 'review' offered tools ['get_state'] in training")

    def test_max_new_tokens_and_needed_arguments(self):
        for bad in (0, -1, True, 1.5):
            with self.subTest(bad):
                self.assertRefused(lambda: self.score(max_new_tokens=bad, allow_unpinned_gate=True, model=Untouchable(),
                                                      tokenizer=Untouchable()), "max_new_tokens must be an integer")
        for kw in ({"labelgen": ""}, {"snapshots": ""}):
            with self.subTest(kw):
                self.assertRefused(lambda: self.score(allow_unpinned_gate=True, model=Untouchable(),
                                                      tokenizer=Untouchable(), **kw), "needs --snapshots and --labelgen")

    def during(self, action, where="episodes", **kw):
        """Score with ``action`` run right after the episodes (``where="episodes"``) or after the harness CLI scored
        the written predictions (``where="scoring"``); returns the harness CLI calls seen."""
        calls = []
        real_preds, real_main = PR.tier2_predictions, H.main

        def preds(*a, **k):
            out = real_preds(*a, **k)
            if where == "episodes":
                action()
            return out

        def main(argv):
            calls.append(argv)
            rc = real_main(argv)
            if where == "scoring":
                action()
            return rc

        with mock.patch.object(PR, "tier2_predictions", side_effect=preds), \
                mock.patch.object(H, "main", side_effect=main):
            self.assertRefused(lambda: self.score(allow_unpinned_gate=True, **kw), self._text)
        self.assertFalse((self.root / "scored").exists())
        return calls

    def labelgen_copy(self):
        lg = self.root / "labelgen-copy"
        shutil.copy2(self.bin, lg)
        return lg

    def snapshots_copy(self):
        snaps = self.root / "snaps"
        shutil.copytree(self.tg.SNAPSHOTS, snaps)
        return snaps

    def touch(self, f):
        return lambda: Path(f).write_bytes(Path(f).read_bytes() + b"\n")

    def test_labelgen_changed_during_the_episodes(self):
        lg = self.labelgen_copy()
        self._text = "changed during the run"
        calls = self.during(self.touch(lg), labelgen=str(lg))
        self.assertEqual(calls, [])  # refused before anything was written or scored by the CLI

    def test_snapshots_changed_during_the_episodes(self):
        snaps = self.snapshots_copy()
        self._text = "snapshots under"
        calls = self.during(self.touch(snaps / (self.val_recs[0]["snapshot_id"] + ".json")), snapshots=str(snaps))
        self.assertEqual(calls, [])

    def test_labelgen_changed_while_scoring(self):
        lg = self.labelgen_copy()
        self._text = "changed during the run"
        calls = self.during(self.touch(lg), "scoring", labelgen=str(lg))
        self.assertEqual(len(calls), 1)

    def test_snapshots_changed_while_scoring(self):
        snaps = self.snapshots_copy()
        self._text = "snapshots under"
        calls = self.during(self.touch(snaps / (self.val_recs[0]["snapshot_id"] + ".json")), "scoring",
                            snapshots=str(snaps))
        self.assertEqual(len(calls), 1)

    def test_adapter_changed_during_the_episodes(self):
        f = next(p for p in (self.run / L.ADAPTER_DIR).iterdir() if p.is_file())
        self._text = "changed while the run was scored"
        self.assertEqual(self.during(self.touch(f)), [])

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


# --- held-out mode (P-07b) -------------------------------------------------------------

HELDOUT_RECS = [t1(s, i, sig, lab) for s in range(201, 204) for i, (sig, lab) in enumerate(VAL_PATTERN)]


@unittest.skipUnless(TRAIN_STACK, SKIP_REASON)
class TestHeldoutMode(Tier1Fixture):
    """score_checkpoint.score_heldout: a P-09 scored run's checkpoint and configuration on a held-out file."""

    def setUp(self):
        super().setUp()
        import test_classical as TC
        self.TC = TC
        lock = TC.lock_patch(self.root)
        lock.start()
        self.addCleanup(lock.stop)
        self.test = write_jsonl(self.root / "heldout" / "test" / "tier1" / "test.jsonl", HELDOUT_RECS)
        self.run = self.train_sft()
        with mock.patch.object(SC.T, "_git_info", return_value=TC.FAKE_GIT):
            (row,) = self.score(self.run)["runs"]
        self.vdir = row["dir"]

    @property
    def analysis(self):
        return self.TC.analysis_fixture(self.root, {"t1-sft": [self.vdir]}, [self.test])

    def base(self):
        model, tok = super().base()
        model.config._name_or_path = "tiny-test"  # a named injected base, so the analysis run sees a base (student pin)
        return model, tok

    def heldout(self, analysis=None, path=None, split="test_sim", out="held", **kw):
        if "model" not in kw:
            kw["model"], kw["tokenizer"] = self.base()
        with mock.patch.object(SC.T, "_git_info", return_value=self.TC.FAKE_GIT):
            return SC.score_heldout(self.vdir, analysis or self.analysis, path or self.test, split,
                                    str(self.root / out), **kw)

    def forge(self, edit, name):
        mp = Path(self.vdir) / "manifest.json"
        m = json.loads(mp.read_text())
        edit(m)
        mp.write_text(json.dumps(m))
        return self.TC.analysis_fixture(self.root, {"t1-sft": [self.vdir]}, [self.test], name=name)

    def test_end_to_end_meets_the_analysis_runs_contract(self):
        res = self.heldout()
        preds = read_lines(res["predictions"])
        vm = json.loads((Path(self.vdir) / "manifest.json").read_text())
        self.assertEqual([p["item_id"] for p in preds], [r["id"] for r in HELDOUT_RECS])
        self.assertEqual({(p["model_id"], p["technique"], p["seed"]) for p in preds},
                         {(vm["model_id"], "sft", TRAIN_SEED)})
        cfg = self.TC.check_with_analysis_run(self, res["manifest"], res["predictions"], self.vdir, self.test, 1, "llm")
        self.assertEqual(cfg["adapter"]["sha256"], vm["config"]["adapter"]["sha256"])
        self.assertIs(cfg["confirmatory"], False)
        self.assertIn("the base model was injected", cfg["not_confirmatory_because"][0])

    def test_not_a_score_checkpoint_run(self):
        a = self.forge(lambda m: m["config"].update(task="1.2"), "a2")
        self.assertRefused(lambda: self.heldout(analysis=a, model=Untouchable(), tokenizer=Untouchable()),
                           "is not a train/score_checkpoint.py (P-09) run")

    def test_adapter_must_be_the_scored_one(self):
        a = self.forge(lambda m: m["config"]["adapter"].update(sha256="0" * 64), "a3")
        self.assertRefused(lambda: self.heldout(analysis=a, model=Untouchable(), tokenizer=Untouchable()),
                           "the training run or its adapter is not the one the validation run scored")

    def test_reading_must_be_the_validation_runs(self):
        a = self.forge(lambda m: m["config"].update(reading="after-reasoning"), "a4")
        self.assertRefused(lambda: self.heldout(analysis=a), "configuration: ['reading']")

    def test_heldout_shares_no_scenario_with_the_training_data(self):
        p = write_jsonl(self.root / "heldout2" / "test" / "tier1" / "test.jsonl", TRAIN_RECS[:6])
        a = self.TC.analysis_fixture(self.root, {"t1-sft": [self.vdir]}, [p], name="a5")
        self.assertRefused(lambda: self.heldout(path=p, analysis=a, model=Untouchable(), tokenizer=Untouchable()),
                           "share scenario")

    def test_adapter_changed_while_scoring(self):
        f = next(p for p in (self.run / L.ADAPTER_DIR).iterdir() if p.is_file())
        real = PR.tier1_prediction

        def touch_then(*a, **kw):
            if not f.read_bytes().endswith(b"\n\n"):
                f.write_bytes(f.read_bytes() + b"\n\n")
            return real(*a, **kw)
        with mock.patch.object(PR, "tier1_prediction", side_effect=touch_then):
            self.assertRefused(lambda: self.heldout(), "changed while the run was scored")
        self.assertFalse((self.root / "held").exists())

    def test_validation_tier_must_be_the_training_runs(self):
        a = self.forge(lambda m: m.update(tier=2), "a6")
        self.assertRefused(lambda: self.heldout(analysis=a, model=Untouchable(), tokenizer=Untouchable()),
                           "tier 2, its training run tier 1")

    def test_generation_identity(self):
        self.assertRefused(lambda: self.heldout(device="cpu", model=Untouchable(), tokenizer=Untouchable()),
                           "generation: --device cpu is not the validation run's requested device")
        a = self.forge(lambda m: m["config"]["versions"].update(peft="0.0.1"), "a7")
        self.assertRefused(lambda: self.heldout(analysis=a, model=Untouchable(), tokenizer=Untouchable()),
                           "generation: versions of ['peft']")

    def test_cli(self):
        model, tok = self.base()
        argv = ["--validation-run", self.vdir, "--analysis-manifest", self.analysis, "--heldout", self.test,
                "--heldout-split", "test_sim", "--out", str(self.root / "cli")]
        with contextlib.redirect_stdout(io.StringIO()), mock.patch.object(SC.T, "_git_info",
                                                                          return_value=self.TC.FAKE_GIT):
            self.assertEqual(SC.main(argv, model=model, tokenizer=tok), 0)
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            SC.main(argv + ["--run", str(self.run)], model=model, tokenizer=tok)


if __name__ == "__main__":
    unittest.main()
