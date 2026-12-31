"""Tests for train/merge_adapter.py (P-03b) on synthetic data only.

    cd ladder-study && HF_HUB_OFFLINE=1 .venv-train/bin/python -m unittest discover -s train -p 'test_merge_adapter.py' -v

A toy tier-1 SFT run is trained with ``sft.main`` on the ``tiny_lm`` base (``test_score_checkpoint.Tier1Fixture``),
then merged with the same random base re-created and injected (no download).
"""

from __future__ import annotations

import contextlib
import io
import json
import sys
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from tiny_lm import SKIP_REASON, TRAIN_STACK  # noqa: E402
from test_score_checkpoint import Tier1Fixture, edit_manifest  # noqa: E402
import merge_adapter as MA  # noqa: E402
import loop as L  # noqa: E402
import prompting as PR  # noqa: E402


@unittest.skipUnless(TRAIN_STACK, SKIP_REASON)
class TestMerge(Tier1Fixture):
    STEPS = 20

    @classmethod
    def setUpClass(cls):
        cls._run_cache = {}

    def run_dir(self):
        return self.train_sft()

    def merge(self, run, out="merged", **kw):
        kw.setdefault("model", self.base()[0])
        return MA.merge(str(run), str(self.root / out), **kw)

    def test_merge_record_and_checkpoint(self):
        import torch
        from transformers import AutoModelForCausalLM
        run = self.run_dir()
        tm = json.loads((run / "manifest.json").read_text())
        rec = self.merge(run)
        out = self.root / "merged"
        raw = (out / MA.MERGE_NAME).read_bytes()
        self.assertEqual(raw, MA.canonical_bytes(json.loads(raw)))  # canonical: an embedded copy reproduces it
        self.assertEqual(json.loads(raw), rec)
        t = rec["training"]
        self.assertEqual((t["run_id"], t["adapter_sha256"], t["adapter_sha256_after_merge"]),
                         (tm["run_id"], tm["training"]["adapter_sha256"], tm["training"]["adapter_sha256"]))
        self.assertEqual(t["manifest_sha256"], L.hashlib.sha256((run / "manifest.json").read_bytes()).hexdigest())
        self.assertEqual((rec["base"]["repo"], rec["base"]["revision"], rec["base"]["injected"]),
                         (tm["student_checkpoint_id"], tm["student_checkpoint_revision"], True))
        self.assertEqual(rec["dtype"], "bfloat16")
        self.assertEqual(rec["files"], MA.file_hashes(out))
        self.assertIn("model.safetensors", rec["files"])
        self.assertNotIn(MA.MERGE_NAME, rec["files"])
        self.assertLessEqual(rec["check"]["max_abs_logit_diff"], MA.MERGE_ATOL)
        self.assertGreater(rec["check"]["adapter_effect_max_abs_logit_diff"], 100 * MA.MERGE_ATOL)  # not vacuous
        self.assertFalse(rec["confirmatory"])
        self.assertTrue(any("injected" in r for r in rec["not_confirmatory_because"]))
        for k in ("torch", "transformers", "peft"):
            self.assertTrue(rec["versions"][k])
        self.assertRegex(rec["git_commit"], r"^[0-9a-f]{40}$")
        m = AutoModelForCausalLM.from_pretrained(str(out))
        self.assertEqual(next(m.parameters()).dtype, torch.bfloat16)
        self.assertFalse(any(p.name.startswith(".merge-") for p in self.root.iterdir()))

    def test_refuses_what_score_checkpoint_refuses(self):
        run = self.run_dir()
        edit_manifest(run, status="failed")
        self.assertRefused(lambda: self.merge(run), "only a finished run has a checkpoint")
        self.assertFalse((self.root / "merged").exists())

    def test_adapter_hash_checked(self):
        run = self.run_dir()
        (run / "adapter" / "extra.txt").write_text("x")
        self.assertRefused(lambda: self.merge(run), "do not hash to the manifest's training.adapter_sha256")

    def test_existing_out_refused(self):
        run = self.run_dir()
        (self.root / "merged").mkdir()
        self.assertRefused(lambda: self.merge(run), "exists; choose another --out")

    def test_require_confirmatory(self):
        run = self.run_dir()
        self.assertRefused(lambda: self.merge(run, require_confirmatory=True), "would not be confirmatory")
        self.assertFalse((self.root / "merged").exists())

    def test_numerical_check_refuses_a_wrong_merge(self):
        run = self.run_dir()
        real = MA.logits
        calls = []

        def skewed(model, ids):
            out = real(model, ids)
            calls.append(1)
            return out + 1e-2 if len(calls) == 3 else out  # the third call is the merged model's
        with mock.patch.object(MA, "logits", side_effect=skewed):
            self.assertRefused(lambda: self.merge(run), "the merged model's logits differ")
        self.assertFalse((self.root / "merged").exists())

    def test_saved_checkpoint_must_reload_equal(self):
        run = self.run_dir()
        import torch
        from transformers import AutoModelForCausalLM
        real = AutoModelForCausalLM.from_pretrained

        def perturbed(*a, **k):
            m = real(*a, **k)
            with torch.no_grad():
                next(m.parameters()).add_(1.0)
            return m
        with mock.patch.object(AutoModelForCausalLM, "from_pretrained", side_effect=perturbed):
            self.assertRefused(lambda: self.merge(run), "the saved checkpoint reloaded is not the merged model")
        self.assertFalse((self.root / "merged").exists())

    def test_adapter_rehashed_after_merging(self):
        run = self.run_dir()
        real = MA.logits
        calls = []

        def tamper(model, ids):  # the run's adapter changes while the merged model is computed
            calls.append(1)
            if len(calls) == 3:
                (run / "adapter" / "late.txt").write_text("x")
            return real(model, ids)
        with mock.patch.object(MA, "logits", side_effect=tamper):
            self.assertRefused(lambda: self.merge(run), "the adapter changed while it was merged")
        self.assertFalse((self.root / "merged").exists())

    def test_the_loaded_copy_rehashed_after_merging(self):
        run = self.run_dir()
        made, real_mkdtemp, real_logits = [], MA.tempfile.mkdtemp, MA.logits

        def mkdtemp(*a, **k):
            made.append(real_mkdtemp(*a, **k))
            return made[-1]
        calls = []

        def tamper(model, ids):  # the copy peft loaded changes while the merged model is computed
            calls.append(1)
            if len(calls) == 3:
                (Path(made[0]) / "adapter" / "late.txt").write_text("x")
            return real_logits(model, ids)
        with mock.patch.object(MA.tempfile, "mkdtemp", side_effect=mkdtemp), \
                mock.patch.object(MA, "logits", side_effect=tamper):
            self.assertRefused(lambda: self.merge(run), "the adapter changed while it was merged")

    def test_peft_loads_the_hashed_copy_not_the_run(self):  # review 68 L2
        import peft
        run = self.run_dir()
        real, seen = peft.PeftModel.from_pretrained, []

        def spy(model, path, *a, **k):
            seen.append(Path(path).resolve())
            return real(model, path, *a, **k)
        with mock.patch.object(peft.PeftModel, "from_pretrained", side_effect=spy):
            self.merge(run)
        self.assertEqual(len(seen), 1)
        self.assertNotEqual(seen[0], (run / "adapter").resolve())
        self.assertTrue(seen[0].name == "adapter" and seen[0].parent.name.startswith("merge-adapter-"), seen)

    def test_adapter_rehashed_before_merge_json_is_written(self):  # review 68 M6
        run = self.run_dir()
        real = MA.file_hashes

        def tamper(d):
            (run / "adapter" / "late.txt").write_text("x")
            return real(d)
        with mock.patch.object(MA, "file_hashes", side_effect=tamper):
            self.assertRefused(lambda: self.merge(run), "the adapter changed while the merged checkpoint was saved")
        self.assertFalse((self.root / "merged").exists())

    def test_the_merged_adapter_is_the_hashed_copy(self):  # review 68 L2: hash what is opened
        run = self.run_dir()
        real = MA.shutil.copytree

        def tampered_copy(src, dst, *a, **k):
            out = real(src, dst, *a, **k)
            (Path(dst) / "swapped.txt").write_text("x")
            return out
        with mock.patch.object(MA.shutil, "copytree", side_effect=tampered_copy):
            self.assertRefused(lambda: self.merge(run), "the adapter copied for the merge does not hash")

    def test_dirty_tree_is_not_confirmatory(self):  # review 68 M8
        run = self.run_dir()
        with mock.patch.object(MA.T, "_git_info", return_value=("0" * 40, True)):
            rec = self.merge(run)
        self.assertTrue(rec["git_dirty"])
        self.assertIn("this checkout's git tree is dirty: the merge code is not a commit", rec["not_confirmatory_because"])
        with mock.patch.object(MA.SC, "confirmatory_status", return_value=(True, [])):
            ok, why = MA.merge_status(None, False, True)
        self.assertEqual((ok, why), (False, ["this checkout's git tree is dirty: the merge code is not a commit"]))

    def test_unreadable_run_exits_2_not_a_traceback(self):  # review 68 L1
        err = io.StringIO()
        with contextlib.redirect_stderr(err), mock.patch.object(MA, "merge", side_effect=OSError("disk gone")):
            rc = MA.main(["--run", "x", "--out", str(self.root / "m")])
        self.assertEqual(rc, 2)
        self.assertIn("merge_adapter: OSError: disk gone", err.getvalue())

    def pinned_file(self, entry):
        self._pins = getattr(self, "_pins", 0) + 1
        p = self.root / f"pinned-{self._pins}.json"
        p.write_text(json.dumps({} if entry is None else {"o/m@" + "a" * 40: {"files": entry}}))
        return p

    def snapshot(self):
        d = self.root / "snap"
        d.mkdir(exist_ok=True)
        (d / "config.json").write_text("{}")
        (d / "model.safetensors").write_bytes(b"w")
        (d / "tokenizer.json").write_text("{}")  # tokenizer files are build_gguf's tokenizer pin, not compared here
        return d

    def test_base_files_check(self):  # review 72 M-1: the files a load reads
        d = self.snapshot()
        want = {n: L.hashlib.sha256((d / n).read_bytes()).hexdigest() for n in ("config.json", "model.safetensors")}
        docs = {"LICENSE": "1" * 64, "README.md": "2" * 64}
        pinned = self.pinned_file({**want, **docs, "tokenizer.json": "0" * 64})
        # a cache filled by from_pretrained: no LICENSE/README.md
        ok = MA.base_files_check("o/m", "a" * 40, d, pinned)
        self.assertEqual(ok, {"pinned": True, "files": want, "compared": ["config.json", "model.safetensors"]})
        (d / "LICENSE").write_text("another licence text")  # documentation present, whatever its bytes
        self.assertTrue(MA.base_files_check("o/m", "a" * 40, d, pinned)["pinned"])
        cases = [({**want, **docs, "model.safetensors": "0" * 64}, "other sha256 ['model.safetensors']"),
                 ({**want, "generation_config.json": "0" * 64}, "missing ['generation_config.json']")]
        for entry, text in cases:
            self.assertRefused(lambda: MA.base_files_check("o/m", "a" * 40, d, self.pinned_file(entry)), text)
        (d / "model-00002-of-00002.safetensors").write_bytes(b"extra shard")
        self.assertRefused(lambda: MA.base_files_check("o/m", "a" * 40, d, pinned),
                           "not pinned ['model-00002-of-00002.safetensors']")
        (d / "model-00002-of-00002.safetensors").unlink()
        (d / "model.safetensors").unlink()
        self.assertRefused(lambda: MA.base_files_check("o/m", "a" * 40, d, pinned), "missing ['model.safetensors']")
        un = MA.base_files_check("o/m", "a" * 40, d, self.pinned_file(None))
        self.assertFalse(un["pinned"])
        self.assertIn("has no file hashes for o/m@", un["why"])
        self.assertTrue(MA.PINNED_SNAPSHOTS.is_file())
        import importlib.util
        spec = importlib.util.spec_from_file_location("bg_for_test", MA.PINNED_SNAPSHOTS.parent / "build_gguf.py")
        bg = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(bg)
        self.assertEqual(MA.TOKENIZER_FILES, bg.TOKENIZER_FILES)  # one rule for both sides
        for n in ("LICENSE", "LICENSE.txt", "README.md", "NOTICE.md", "config.json", "model.safetensors", "x.mdx"):
            self.assertEqual(MA.is_documentation(n), bg.is_documentation(n), n)

    def test_a_from_pretrained_cache_of_the_pinned_student_passes(self):  # review 72 M-1, the real 0.6B entry
        snap = Path.home() / ".cache/huggingface/hub/models--Qwen--Qwen3-0.6B/snapshots" / \
            "c1899de289a04d12100db370d81485cdf75e47ca"
        if not (snap / "model.safetensors").is_file():
            self.skipTest("the cached Qwen3-0.6B snapshot is needed")
        d = self.root / "fp-cache"
        d.mkdir()
        for n in ("config.json", "generation_config.json", "model.safetensors", "tokenizer.json",
                  "tokenizer_config.json", "vocab.json", "merges.txt"):  # what from_pretrained downloads
            (d / n).symlink_to((snap / n).resolve())
        ok = MA.base_files_check("Qwen/Qwen3-0.6B", "c1899de289a04d12100db370d81485cdf75e47ca", d)
        self.assertEqual((ok["pinned"], ok["compared"]),
                         (True, ["config.json", "generation_config.json", "model.safetensors"]))

    def test_an_unpinned_base_alone_makes_the_merge_not_confirmatory(self):  # review 72 L-1 (MX2)
        run = self.run_dir()
        d = self.snapshot()
        common = [mock.patch.object(MA, "load_base", return_value=self.base()[0]),
                  mock.patch.object(MA, "base_snapshot_dir", return_value=d),
                  mock.patch.object(MA, "merge_status", side_effect=lambda *a: (True, [])),  # otherwise confirmatory
                  mock.patch.object(MA, "PINNED_SNAPSHOTS", self.pinned_file(None))]
        with contextlib.ExitStack() as st:
            for c in common:
                st.enter_context(c)
            rec = self.merge(run, model=None)
            self.assertRefused(lambda: self.merge(run, out="m-req", model=None, require_confirmatory=True),
                               "--require-confirmatory: this merge would not be confirmatory: PINNED_SNAPSHOTS.json "
                               "has no file hashes")
        self.assertFalse(rec["confirmatory"])
        self.assertEqual(len(rec["not_confirmatory_because"]), 1)
        self.assertIn("PINNED_SNAPSHOTS.json has no file hashes", rec["not_confirmatory_because"][0])
        self.assertFalse((self.root / "m-req").exists())

    def test_a_loaded_base_is_checked_and_an_unpinned_one_is_not_confirmatory(self):
        run = self.run_dir()
        d = self.snapshot()
        with mock.patch.object(MA, "load_base", return_value=self.base()[0]), \
                mock.patch.object(MA, "base_snapshot_dir", return_value=d):
            # the toy run's base (Qwen3-0.6B) has a PINNED_SNAPSHOTS.json entry: a snapshot that differs is refused
            self.assertRefused(lambda: self.merge(run, out="m0", model=None),
                               "does not match PINNED_SNAPSHOTS.json's files")
            with mock.patch.object(MA, "PINNED_SNAPSHOTS", self.pinned_file(None)):  # a size with no entry
                rec = self.merge(run, model=None)
        self.assertFalse(rec["base"]["injected"])
        self.assertFalse(rec["base"]["files_check"]["pinned"])
        self.assertFalse(rec["confirmatory"])
        self.assertTrue(any("PINNED_SNAPSHOTS.json has no file hashes" in r for r in rec["not_confirmatory_because"]))
        with mock.patch.object(MA, "load_base", return_value=self.base()[0]), \
                mock.patch.object(MA, "base_snapshot_dir", return_value=d), \
                mock.patch.object(MA, "base_files_check", side_effect=PR.Refused("files differ")):
            self.assertRefused(lambda: self.merge(run, out="m2", model=None), "files differ")
        self.assertFalse((self.root / "m0").exists() or (self.root / "m2").exists())

    def test_cli_refusal_exit_2(self):
        run = self.run_dir()
        edit_manifest(run, status="failed")
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            rc = MA.main(["--run", str(run), "--out", str(self.root / "m")], model=self.base()[0])
        self.assertEqual(rc, 2)
        self.assertIn("merge_adapter:", err.getvalue())


if __name__ == "__main__":
    unittest.main()
