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
TORCH = importlib.util.find_spec("torch") is not None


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

    def test_batches_and_labels_equal_the_torch_paths(self):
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
            if TORCH:  # the torch collate of the same batch, when torch is installed alongside
                tb = L.collate([examples[i] for i in idx], tok.pad_token_id)
                self.assertEqual((tb["input_ids"].tolist(), tb["labels"].tolist()), (want_ids, want_labels))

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
        self.assertEqual(man["training"]["stopped_by"], "max_steps")
        self.assertTrue(math.isfinite(man["training"]["final_loss"]))
        self.assertEqual(man["training"]["lora_scale"], 2.0)  # alpha 8 / r 4, as peft scales
        self.assertGreater(man["training"]["peak_memory_bytes"], 0)
        self.assertEqual(man["training"]["adapter_sha256"], L.adapter_sha256(out / L.ADAPTER_DIR))
        self.assertEqual(sorted(p.name for p in (out / L.ADAPTER_DIR).iterdir()),
                         [mlx_sft.ADAPTER_CONFIG, mlx_sft.ADAPTER_WEIGHTS])
        self.assertTrue(man["hardware"]["chip"])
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


if __name__ == "__main__":
    unittest.main()
