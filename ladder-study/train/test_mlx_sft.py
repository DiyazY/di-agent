"""The MLX SFT path (T-03): same configs, conversations and labels as sft.py, the budget,
the manifest, refusals. A tiny random Qwen3 built in MLX and the offline tokenizer of
``tiny_lm``; no download. The MLX tests skip without mlx / mlx-lm (run them in .venv-mlx);
the warm-start refusal of an MLX run runs everywhere.
"""

from __future__ import annotations

import contextlib
import hashlib
import importlib.util
import io
import json
import math
import os
import shutil
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import budget as B  # noqa: E402
import config as C  # noqa: E402
import loop as L  # noqa: E402
import manifest as MF  # noqa: E402
import mlx_sft  # noqa: E402
import sft  # noqa: E402
from test_sft import RECORDS, Fixture, write_jsonl  # noqa: E402
from tiny_lm import corpus, tokenizer_for  # noqa: E402

MLX_STACK = all(importlib.util.find_spec(m) is not None for m in ("mlx", "mlx_lm", "transformers", "tokenizers"))
MLX_SKIP = "mlx / mlx-lm not installed in this interpreter; run in ladder-study/.venv-mlx (requirements-mlx.txt)"
TORCH = all(importlib.util.find_spec(m) is not None for m in ("torch", "transformers", "tokenizers"))
TORCH_SKIP = "torch not installed in this interpreter; this comparison runs in ladder-study/.venv-train"


def tiny_mlx(texts, seed: int = 0):
    """A 2-layer random MLX Qwen3 (tiny_lm's sizes) and tiny_lm's offline tokenizer."""
    import mlx.core as mx
    from mlx_lm.models import qwen3
    tok = tokenizer_for(texts)
    mx.random.seed(seed)
    args = qwen3.ModelArgs(model_type="qwen3", hidden_size=32, num_hidden_layers=2, intermediate_size=64,
                           num_attention_heads=4, rms_norm_eps=1e-6, vocab_size=len(tok), num_key_value_heads=2,
                           max_position_embeddings=2048, head_dim=8, tie_word_embeddings=False, rope_theta=10000.0)
    return qwen3.Model(args), tok


class MlxFixture(Fixture):
    def mlx_run(self, out_name="run", **kw):
        data = sft.build(C.make_config(self.raw()))
        model, tok = tiny_mlx(corpus(data))
        out = self.root / out_name
        with contextlib.redirect_stdout(io.StringIO()):
            rc = mlx_sft.main(["--config", self.config_file(**kw), "--out", str(out), "--run-id", f"mlx-{out_name}"],
                              model=model, tokenizer=tok)
        self.assertEqual(rc, 0)
        return out, json.loads((out / MF.MANIFEST_NAME).read_text())


class TestRefusals(Fixture):
    def test_tier2_refused_before_model_work(self):
        cfg = self.config_file(tier=2, train_data=[self.t2_path])

        class Untouchable:
            def __getattr__(self, name):
                raise AssertionError("the model was touched")
        with self.assertRaises(sft.GoldTrajectoryUnavailable) as cm:
            mlx_sft.main(["--config", cfg, "--out", str(self.root / "run")], model=Untouchable(),
                         tokenizer=Untouchable())
        self.assertIn("D-19", str(cm.exception))
        self.assertFalse((self.root / "run").exists())

    def test_other_techniques_refused(self):
        traces = write_jsonl(self.root / "traces/traces.jsonl", [{}])
        cfg = self.config_file(technique="distill", distill_variant="answer", teacher_traces=traces)
        with self.assertRaises(C.ConfigError):
            mlx_sft.main(["--config", cfg, "--out", str(self.root / "run")])
        self.assertFalse((self.root / "run").exists())

    def test_mlx_run_refused_as_a_torch_warm_start(self):
        """A finished SFT run that matches a DPO config in everything but its backend is refused for
        that backend alone: the same manifest without ``backend`` is accepted."""
        run = self.root / "mlx-sft"
        cfg = C.make_config(self.raw())
        clock = [0.0]
        b = B.GpuBudget.from_config(cfg, clock=lambda: clock[0])
        b.start()
        clock[0] = 0.25 * 3600
        b.charge()
        m = MF.build_manifest(cfg, run_id="mlx-sft", budget=b, started_at="2026-12-18T10:00:00+00:00",
                              ended_at="2026-12-18T10:15:00+00:00", status="finished",
                              read_hashes={L.hash_key(self.t1_path): hashlib.sha256(
                                  Path(self.t1_path).read_bytes()).hexdigest()})
        (run / L.ADAPTER_DIR).mkdir(parents=True)
        (run / L.ADAPTER_DIR / mlx_sft.ADAPTER_WEIGHTS).write_bytes(b"mlx weights")
        m["training"] = {"adapter_sha256": L.adapter_sha256(run / L.ADAPTER_DIR)}
        m["run_dir"] = str(run.resolve())
        m["backend"] = mlx_sft.BACKEND
        MF.write_run_manifest(run, m)
        samples = write_jsonl(self.root / "samples/samples.jsonl", [{}])
        dpo = C.make_config(self.raw(technique="dpo", warm_start_gpu_hours=m["gpu_hours"],
                                     warm_start_adapter=str(run), preference_samples=samples))
        hashes: dict = {}
        sft.read_records(dpo, hashes)
        with self.assertRaises(L.WarmStartError) as cm:
            L.check_warm_start(dpo, hashes)
        self.assertIn("'mlx'", str(cm.exception))
        del m["backend"]
        (run / MF.MANIFEST_NAME).write_text(json.dumps(m), encoding="utf-8")
        self.assertEqual(L.check_warm_start(dpo, hashes).run_id, "mlx-sft")  # backend was the only refusal


@unittest.skipUnless(TORCH, TORCH_SKIP)
class TestBatchesEqualTorch(Fixture):
    """Runs where torch is (.venv-train) and mlx is not: ``pad_batch`` -- what ``collate`` turns into
    MLX arrays, checked against it in TestSameData -- equals ``loop.collate``'s ids and labels."""

    def test_pad_batch_is_loop_collate(self):
        cfg = C.make_config(self.raw(batch=3))
        data = sft.build(cfg)
        tok = tokenizer_for(corpus(data))
        examples = [L.encode(tok, c) for c in data]
        order = L.batch_order(len(examples), cfg.batch, cfg.seed)
        for _ in range(6):
            batch = [examples[i] for i in next(order)]
            tb = L.collate(batch, tok.pad_token_id)
            self.assertEqual(mlx_sft.pad_batch(batch, tok.pad_token_id),
                             (tb["input_ids"].tolist(), tb["labels"].tolist()))
            self.assertEqual(tb["attention_mask"].tolist(),  # right padding: the mask MLX does without
                             [[1] * len(e.input_ids) + [0] * (len(tb["input_ids"][0]) - len(e.input_ids))
                              for e in batch])


@unittest.skipUnless(MLX_STACK, MLX_SKIP)
class TestSameData(Fixture):
    def test_conversations_are_sft_builds(self):
        seen = {}

        def capture(cfg, out, data, **kw):
            seen["data"] = data
            return L.RunResult(0, "max_steps", (), Path(out), Path(out) / "m.json")
        orig = mlx_sft.run
        mlx_sft.run = capture
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                mlx_sft.main(["--config", self.config_file(), "--out", str(self.root / "run")])
        finally:
            mlx_sft.run = orig
        self.assertEqual(seen["data"], sft.tier1_conversations(RECORDS))
        self.assertEqual(seen["data"], sft.build(C.make_config(self.raw())))

    def test_batches_and_labels_are_the_encoded_conversations(self):
        cfg = C.make_config(self.raw())
        data = sft.build(cfg)
        tok = tokenizer_for(corpus(data))
        examples = [L.encode(tok, c) for c in data]
        for ex, c in zip(examples, data):  # assistant tokens only: the gold letter and the end of turn
            target = tok.decode([t for t, lab in zip(ex.input_ids, ex.labels) if lab != L.IGNORE_INDEX])
            self.assertEqual(target, c.messages[-1]["content"] + " <|im_end|>")
        order = L.batch_order(len(examples), cfg.batch, cfg.seed)
        for _ in range(6):
            idx = next(order)
            ids, labels = mlx_sft.collate([examples[i] for i in idx], tok.pad_token_id)
            width = max(len(examples[i].input_ids) for i in idx)
            want_ids = [list(examples[i].input_ids) + [tok.pad_token_id] * (width - len(examples[i].input_ids))
                        for i in idx]
            want_labels = [list(examples[i].labels) + [L.IGNORE_INDEX] * (width - len(examples[i].labels))
                           for i in idx]
            self.assertEqual((ids.tolist(), labels.tolist()), (want_ids, want_labels))
            self.assertEqual(mlx_sft.pad_batch([examples[i] for i in idx], tok.pad_token_id), (want_ids, want_labels))

    def test_loss_is_the_masked_token_mean(self):
        import mlx.core as mx
        cfg = C.make_config(self.raw())
        data = sft.build(cfg)
        model, tok = tiny_mlx(corpus(data))
        exs = [L.encode(tok, c) for c in data[:3]]
        ids, labels = mlx_sft.collate(exs, tok.pad_token_id)
        got = mlx_sft.loss_fn(model, ids, labels).item()
        logits = model(ids[:, :-1]).astype(mx.float32)
        logp = (logits - mx.logsumexp(logits, axis=-1, keepdims=True)).tolist()
        tot, n = 0.0, 0
        for b, row in enumerate(labels.tolist()):
            for t in range(1, len(row)):
                if row[t] != L.IGNORE_INDEX:
                    tot -= logp[b][t - 1][row[t]]
                    n += 1
        self.assertAlmostEqual(got, tot / n, places=4)


@unittest.skipUnless(MLX_STACK, MLX_SKIP)
class TestRun(MlxFixture):
    def test_five_steps_and_manifest(self):
        out, man = self.mlx_run()
        self.assertEqual((man["run_id"], man["technique"], man["tier"], man["status"]), ("mlx-run", "sft", 1, "finished"))
        self.assertEqual(man["backend"], "mlx")
        self.assertEqual(man["training"]["steps"], 5)
        tr = man["training"]  # tier 1: one example per conversation; n_examples the older name of n_data_items
        self.assertEqual(tr["n_data_items"], tr["n_examples"])
        self.assertEqual(tr["n_turn_examples"], tr["n_data_items"])
        self.assertEqual(man["training"]["stopped_by"], "max_steps")
        self.assertTrue(math.isfinite(man["training"]["final_loss"]))
        self.assertEqual(man["training"]["lora_scale"], 2.0)  # alpha 8 / r 4, as peft scales
        self.assertGreater(man["training"]["peak_memory_bytes"], 0)
        self.assertEqual(man["training"]["adapter_sha256"], L.adapter_sha256(out / L.ADAPTER_DIR))
        self.assertEqual(sorted(p.name for p in (out / L.ADAPTER_DIR).iterdir()),
                         [mlx_sft.ADAPTER_CONFIG, mlx_sft.ADAPTER_WEIGHTS])
        self.assertTrue(man["hardware"]["chip"])
        self.assertEqual(man["hardware"]["gpu_name"], man["hardware"]["mlx_device_info"]["device_name"])
        self.assertNotIn("unavailable", man["hardware"])
        self.assertTrue(man["versions"]["mlx"])
        self.assertIsNone(man["student_snapshot"])  # injected model
        self.assertEqual([(d["hashed_at"], d["sha256"]) for d in man["datasets"]],
                         [("read", hashlib.sha256(Path(self.t1_path).read_bytes()).hexdigest())])
        self.assertEqual(man["run_dir"], str(out.resolve()))
        self.assertIn("not comparable", man["budget"]["note"])
        log = [json.loads(x) for x in (out / L.TRAIN_LOG).read_text().splitlines()]
        self.assertEqual([x["step"] for x in log], [1, 2, 3, 4, 5])
        self.assertEqual(log[-1]["loss"], man["training"]["final_loss"])
        # only the LoRA matrices were trained, on every linear layer of both blocks (7 per block)
        import mlx.core as mx
        w = mx.load(str(out / L.ADAPTER_DIR / mlx_sft.ADAPTER_WEIGHTS))
        self.assertEqual(len(w), 2 * 7 * 2)
        self.assertTrue(all(k.rsplit(".", 1)[-1] in ("lora_a", "lora_b") for k in w))
        self.assertTrue(any(float(abs(v).max()) > 0 for k, v in w.items() if k.endswith("lora_b")))  # it moved

    def test_same_seed_same_losses(self):
        _, a = self.mlx_run("a")
        _, b = self.mlx_run("b")
        self.assertEqual(a["training"]["final_loss"], b["training"]["final_loss"])

    def test_run_never_overwritten(self):
        self.mlx_run()
        with self.assertRaises(FileExistsError):
            self.mlx_run()

    def test_cap_stops_the_run_early(self):
        cfg = C.make_config(self.raw(cap_gpu_hours=1.0))
        data = sft.build(cfg, hashes := {})
        model, tok = tiny_mlx(corpus(data))
        clock = [0.0]

        def make_step(*a):
            inner = mlx_sft.supervised_step(*a)

            def step(n):
                clock[0] += 0.4 * 3600  # each step takes 0.4 GPU-h on the fake clock
                return inner(n)
            return step
        out = self.root / "run"
        res = mlx_sft.run(cfg, out, data, make_step=make_step, model=model, tokenizer=tok, clock=lambda: clock[0],
                          read_hashes=hashes)
        self.assertEqual((res.steps, res.stopped_by), (2, "cap"))  # a third step would pass 1.0 GPU-h
        man = json.loads((out / MF.MANIFEST_NAME).read_text())
        self.assertEqual((man["status"], man["training"]["stopped_by"], man["training"]["steps"]), ("finished", "cap", 2))
        self.assertAlmostEqual(man["gpu_hours"], 0.8)
        self.assertFalse(man["budget"]["overran"])

    def test_failed_run_writes_a_failed_manifest(self):
        cfg = C.make_config(self.raw())
        data = sft.build(cfg, hashes := {})
        model, tok = tiny_mlx(corpus(data))

        def make_step(*a):
            def step(n):
                if n == 3:
                    raise RuntimeError("boom")
                return 1.0
            return step
        out = self.root / "run"
        with self.assertRaises(RuntimeError):
            mlx_sft.run(cfg, out, data, make_step=make_step, model=model, tokenizer=tok, read_hashes=hashes)
        man = json.loads((out / MF.MANIFEST_NAME).read_text())
        self.assertEqual((man["status"], man["training"]["steps"], man["backend"]), ("failed", 2, "mlx"))
        self.assertIsNone(man["training"]["adapter_sha256"])
        self.assertFalse((out / L.ADAPTER_DIR).exists())


PIN = C.resolve_student("student_0_6b")


def git_blob_id(data: bytes) -> str:
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def tiny_snapshot_files(texts) -> dict:
    """The files of a loadable tiny Qwen3 snapshot: config.json, model.safetensors (MLX
    weights of ``tiny_mlx``) and the tokenizer's files."""
    import tempfile as tf
    import mlx.core as mx
    from mlx.utils import tree_flatten
    model, tok = tiny_mlx(texts)
    files = {"config.json": json.dumps({
        "model_type": "qwen3", "architectures": ["Qwen3ForCausalLM"], "hidden_size": 32, "num_hidden_layers": 2,
        "intermediate_size": 64, "num_attention_heads": 4, "rms_norm_eps": 1e-6, "vocab_size": len(tok),
        "num_key_value_heads": 2, "max_position_embeddings": 2048, "head_dim": 8, "tie_word_embeddings": False,
        "rope_theta": 10000.0}).encode()}
    with tf.TemporaryDirectory() as d:
        mx.save_safetensors(str(Path(d) / "model.safetensors"), dict(tree_flatten(model.parameters())))
        tok.save_pretrained(str(Path(d) / "tok"))
        files["model.safetensors"] = (Path(d) / "model.safetensors").read_bytes()
        for p in (Path(d) / "tok").iterdir():
            files[p.name] = p.read_bytes()
    return files


LFS = ("model.safetensors", "tokenizer.json")


def fake_hub_cache(root: Path, files: dict, revision: str = PIN.revision) -> tuple[Path, Path]:
    """A huggingface_hub cache holding ``files`` as the pinned student's snapshot, laid out as
    the hub lays it out: blobs named by sha256 (LFS files) or git blob id, snapshot entries
    relative symlinks into blobs/. Returns (cache_dir, snapshot dir)."""
    repo = root / ("models--" + PIN.repo.replace("/", "--"))
    blobs, snap = repo / "blobs", repo / "snapshots" / revision
    blobs.mkdir(parents=True, exist_ok=True)
    snap.mkdir(parents=True, exist_ok=True)
    for name, data in files.items():
        blob = hashlib.sha256(data).hexdigest() if name in LFS else git_blob_id(data)
        (blobs / blob).write_bytes(data)
        (snap / name).symlink_to(f"../../blobs/{blob}")
    return root, snap


@unittest.skipUnless(MLX_STACK, MLX_SKIP)
class TestStudentSnapshot(Fixture):
    """download_student / load_student / the snapshot check on an offline fake hub cache."""

    def setUp(self):
        super().setUp()
        self.files = tiny_snapshot_files(corpus(sft.build(C.make_config(self.raw()))))
        self.cache, self.snap = fake_hub_cache(self.root / "hf", self.files)
        self.dl = {"cache_dir": str(self.cache), "local_files_only": True}

    def blob(self, name):
        return self.snap.parent.parent / "blobs" / os.readlink(self.snap / name).rsplit("/", 1)[-1]

    def test_verified_cache_is_loaded_and_recorded(self):
        cfg = C.make_config(self.raw())
        model, tok, rec = mlx_sft.load_student(cfg, **self.dl)
        self.assertEqual((rec["repo"], rec["revision"]), (PIN.repo, PIN.revision))
        self.assertEqual(Path(rec["snapshot_path"]).resolve(), self.snap.resolve())
        self.assertEqual(rec["files_sha256"], {k: hashlib.sha256(v).hexdigest() for k, v in self.files.items()})
        self.assertEqual(len(tok), len(tokenizer_for(corpus(sft.build(cfg)))))
        import mlx.core as mx
        self.assertEqual(model(mx.array([[1, 2, 3]])).shape, (1, 3, len(tok)))

    def test_run_from_the_cache_records_the_snapshot(self):
        cfg = C.make_config(self.raw())
        data = sft.build(cfg, hashes := {})
        out = self.root / "run"
        res = mlx_sft.run(cfg, out, data, student_download=self.dl, read_hashes=hashes)
        man = json.loads((out / MF.MANIFEST_NAME).read_text())
        self.assertEqual((man["status"], res.steps), ("finished", 5))
        self.assertEqual(man["student_snapshot"]["files_sha256"]["model.safetensors"],
                         hashlib.sha256(self.files["model.safetensors"]).hexdigest())

    def test_the_real_cache_layout_passes(self):
        """huggingface_hub with xet: an LFS blob of the repo links on into hub/blobs/<xx>/<hash>."""
        blob = self.blob("model.safetensors")
        shared = self.cache / "blobs" / "ab" / ("ab" + "0" * 62)
        shared.parent.mkdir(parents=True)
        shutil.move(blob, shared)
        blob.symlink_to(os.path.relpath(shared, blob.parent))
        self.assertIn("model.safetensors", mlx_sft.verify_snapshot(self.snap))

    def refused(self, why):
        cfg = C.make_config(self.raw())
        with self.subTest(why), self.assertRaises(mlx_sft.SnapshotError):
            mlx_sft.fetch_student(cfg, **self.dl)

    def test_copied_files_are_refused(self):
        """The review's repro: another model's files copied into the pinned revision's folder."""
        for name, data in self.files.items():
            (self.snap / name).unlink()
            (self.snap / name).write_bytes(data)
        self.refused("regular files")
        cfg = C.make_config(self.raw())
        data = sft.build(cfg, hashes := {})
        out = self.root / "run"
        with self.assertRaises(mlx_sft.SnapshotError):
            mlx_sft.run(cfg, out, data, student_download=self.dl, read_hashes=hashes)
        man = json.loads((out / MF.MANIFEST_NAME).read_text())
        self.assertEqual((man["status"], man["training"]["steps"]), ("failed", 0))

    def test_changed_lfs_blob_is_refused(self):
        b = self.blob("model.safetensors")
        b.write_bytes(b.read_bytes()[:-8])  # truncated
        self.refused("truncated LFS blob")

    def test_changed_git_blob_is_refused(self):
        b = self.blob("config.json")
        b.write_bytes(b.read_bytes().replace(b'"hidden_size": 32', b'"hidden_size": 64'))
        self.refused("edited git blob")

    def test_link_outside_blobs_is_refused(self):
        elsewhere = self.root / "elsewhere"
        elsewhere.mkdir()
        target = elsewhere / git_blob_id(self.files["config.json"])
        target.write_bytes(self.files["config.json"])
        (self.snap / "config.json").unlink()
        (self.snap / "config.json").symlink_to(target)
        self.refused("link outside blobs/")

    def test_blob_not_named_by_a_hash_is_refused(self):
        blobs = self.snap.parent.parent / "blobs"
        (blobs / "config").write_bytes(self.files["config.json"])
        (self.snap / "config.json").unlink()
        (self.snap / "config.json").symlink_to("../../blobs/config")
        self.refused("blob name not a hash")

    def test_failed_load_keeps_the_snapshot_record(self):
        """L1: the snapshot verified, then loading failed -- the failed manifest names the files."""
        bad = b'{"model_type": "no-such-architecture"}'
        (self.snap / "config.json").unlink()
        (self.snap.parent.parent / "blobs" / git_blob_id(bad)).write_bytes(bad)
        (self.snap / "config.json").symlink_to(f"../../blobs/{git_blob_id(bad)}")
        cfg = C.make_config(self.raw())
        data = sft.build(cfg, hashes := {})
        out = self.root / "run"
        with self.assertRaises(Exception) as cm:
            mlx_sft.run(cfg, out, data, student_download=self.dl, read_hashes=hashes)
        self.assertNotIsInstance(cm.exception, mlx_sft.SnapshotError)
        man = json.loads((out / MF.MANIFEST_NAME).read_text())
        self.assertEqual(man["status"], "failed")
        self.assertEqual(man["student_snapshot"]["files_sha256"]["config.json"], hashlib.sha256(bad).hexdigest())


@unittest.skipUnless(MLX_STACK, MLX_SKIP)
class TestInitAndProvenance(Fixture):
    def lora_a(self, model):
        from mlx.utils import tree_flatten
        return {k: v.tolist() for k, v in tree_flatten(model.trainable_parameters()) if k.endswith("lora_a")}

    def test_lora_init_depends_on_the_seed_only(self):
        """L2: the A init is the same whatever building the model drew before it."""
        import mlx.core as mx
        cfg = C.make_config(self.raw())
        texts = corpus(sft.build(cfg))
        m1, _ = tiny_mlx(texts, seed=0)
        m2, _ = tiny_mlx(texts, seed=1)
        mx.random.uniform(shape=(17,))  # extra draws between the build and the LoRA wrap
        a1 = self.lora_a(mlx_sft.init_lora(m1, cfg))
        a2 = self.lora_a(mlx_sft.init_lora(m2, cfg))
        self.assertEqual(a1, a2)
        m3, _ = tiny_mlx(texts, seed=0)
        self.assertNotEqual(self.lora_a(mlx_sft.init_lora(m3, C.make_config(self.raw(seed=5)))), a1)

    def test_unreadable_hardware_is_recorded_with_its_reason(self):
        """L3: a field that cannot be read is null and ``unavailable`` says why."""
        import mlx.core as mx
        orig_sysctl, orig_info = mlx_sft._sysctl, mx.device_info

        def broken():
            raise RuntimeError("no metal")
        mlx_sft._sysctl = lambda name: (None, f"sysctl -n {name}: exit 1: denied")
        mx.device_info = broken
        try:
            hw = mlx_sft.hardware()
        finally:
            mlx_sft._sysctl, mx.device_info = orig_sysctl, orig_info
        self.assertEqual((hw["chip"], hw["memory_bytes"], hw["mlx_device_info"], hw["gpu_name"]), (None,) * 4)
        self.assertEqual(set(hw["unavailable"]), {"chip", "memory_bytes", "mlx_device_info"})
        self.assertIn("no metal", hw["unavailable"]["mlx_device_info"])
        self.assertIn("denied", hw["unavailable"]["chip"])

    def test_missing_package_version_is_recorded_with_its_reason(self):
        orig = mlx_sft.VERSIONED
        mlx_sft.VERSIONED = orig + ("no-such-package-t03",)
        try:
            v = mlx_sft.versions()
        finally:
            mlx_sft.VERSIONED = orig
        self.assertIsNone(v["no-such-package-t03"])
        self.assertEqual(list(v["unavailable"]), ["no-such-package-t03"])
        self.assertTrue(v["mlx"])

    def test_run_refuses_tier2_itself(self):
        """L5: ``run`` holds the tier-2 refusal at its API, not only through ``main``."""
        cfg2 = C.make_config(self.raw(tier=2, train_data=[self.t2_path]))
        convs = sft.tier1_conversations(RECORDS[:1])
        with self.assertRaises(sft.GoldTrajectoryUnavailable):
            mlx_sft.run(cfg2, self.root / "run", convs, read_hashes={L.hash_key(self.t2_path): "0" * 64})
        self.assertFalse((self.root / "run").exists())


if __name__ == "__main__":
    unittest.main()
