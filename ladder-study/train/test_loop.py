"""The shared trainer loop: label masking, batching, the budget stop, the manifest."""

from __future__ import annotations

import hashlib
import json
import math
import sys
import tempfile
import unittest
import warnings
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import config as C  # noqa: E402
import loop as L  # noqa: E402
from tiny_lm import SKIP_REASON, TRAIN_STACK, tiny  # noqa: E402

SYSTEM = "decide one question"
USER = "state cpu rises with load Question: record it? A) yes B) no C) later Answer with the letter only."


def conv(item="i1", answer="B", **kw):
    msgs = ({"role": "system", "content": SYSTEM}, {"role": "user", "content": USER},
            {"role": "assistant", "content": answer})
    return L.Conversation(item, msgs, template_kwargs=kw or {"enable_thinking": False})


class TestPure(unittest.TestCase):
    def test_batch_order_is_seeded_and_covers_each_epoch(self):
        a, b = L.batch_order(5, 2, 7), L.batch_order(5, 2, 7)
        first = [next(a) for _ in range(5)]
        self.assertEqual(first, [next(b) for _ in range(5)])
        flat = [i for bt in first for i in bt]
        self.assertEqual(sorted(flat[:5]), list(range(5)))  # epoch 0 is a permutation
        self.assertNotEqual(first, [next(L.batch_order(5, 2, 8)) for _ in range(5)])
        with self.assertRaises(ValueError):
            next(L.batch_order(0, 2, 1))

    def test_conversation_needs_an_assistant_target(self):
        with self.assertRaises(ValueError):
            L.Conversation("x", ({"role": "user", "content": "q"},))
        with self.assertRaises(ValueError):
            L.Conversation("x", ({"role": "assistant", "content": "a"}, {"role": "user", "content": "q"}))


@unittest.skipUnless(TRAIN_STACK, SKIP_REASON)
class TestEncode(unittest.TestCase):
    def setUp(self):
        self.model, self.tok = tiny([SYSTEM, USER, "A B C"])

    def test_prompt_tokens_are_masked(self):
        ex = L.encode(self.tok, conv())
        target = [t for t, lab in zip(ex.input_ids, ex.labels) if lab != L.IGNORE_INDEX]
        self.assertEqual(self.tok.decode(target), "B <|im_end|>")
        # everything before the answer -- system, user, the assistant header and the
        # empty think block the generation prompt supplies -- is -100
        first = next(i for i, lab in enumerate(ex.labels) if lab != L.IGNORE_INDEX)
        self.assertTrue(all(lab == L.IGNORE_INDEX for lab in ex.labels[:first]))
        prompt = self.tok.apply_chat_template(list(conv().messages[:2]), tokenize=False, add_generation_prompt=False)
        self.assertGreaterEqual(first, len(self.tok(prompt, add_special_tokens=False)["input_ids"]))
        self.assertEqual(ex.n_target, 2)

    def test_template_that_rewrites_earlier_turns_is_refused(self):
        self.tok.chat_template = ("{{ messages|length }} {% for m in messages %}{{ m.role }} {{ m.content }} "
                                  "{% endfor %}{% if add_generation_prompt %}assistant {% endif %}")
        with self.assertRaises(L.ChatTemplateError):
            L.encode(self.tok, conv())

    def test_span_boundary_inside_a_token_is_refused(self):
        self.tok.chat_template = ("{% for m in messages %}{{ m.role }}:{{ m.content }}|{% endfor %}"
                                  "{% if add_generation_prompt %}assistant:{% endif %}")
        with self.assertRaises(L.ChatTemplateError):
            L.encode(self.tok, conv())


@unittest.skipUnless(TRAIN_STACK, SKIP_REASON)
class TestRun(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="train-loop-")
        self.root = Path(self.tmp.name)
        data = self.root / "split/tier1/train.jsonl"
        data.parent.mkdir(parents=True)
        data.write_text('{"id": "x"}\n', encoding="utf-8")
        self.data = str(data)
        self.convs = [conv("i1", "A"), conv("i2", "B"), conv("i3", "C")]

    def tearDown(self):
        self.tmp.cleanup()

    def cfg(self, **kw):
        raw = {"technique": "sft", "tier": 1, "student": "student_0_6b", "seed": 1, "lr": 1e-2, "batch": 2,
               "lora_r": 4, "lora_alpha": 8, "max_steps": 5, "cap_gpu_hours": 1.0, "train_data": [self.data]}
        raw.update(kw)
        return C.make_config(raw)

    def model(self):
        return tiny([SYSTEM, USER, "A B C"])

    def hashes(self):
        return {L.hash_key(self.data): hashlib.sha256(Path(self.data).read_bytes()).hexdigest()}

    def run_(self, cfg, out, convs=None, **kw):
        kw.setdefault("read_hashes", self.hashes())
        return L.run(cfg, self.root / out, self.convs if convs is None else convs, **kw)

    def test_five_steps_finite_loss_adapter_and_manifest(self):
        m, t = self.model()
        res = self.run_(self.cfg(), "run", model=m, tokenizer=t)
        self.assertEqual((res.steps, res.stopped_by), (5, "max_steps"))
        self.assertEqual(len(res.losses), 5)
        self.assertTrue(all(math.isfinite(x) for x in res.losses))
        self.assertTrue((self.root / "run" / L.ADAPTER_DIR / "adapter_config.json").is_file())
        man = json.loads(res.manifest_path.read_text())
        self.assertEqual(man["status"], "finished")
        self.assertEqual(man["budget"]["cap_gpu_hours"], 1.0)
        self.assertFalse(man["budget"]["overran"])
        self.assertEqual(man["training"]["steps"], 5)
        self.assertEqual(man["student_checkpoint_revision"], "c1899de289a04d12100db370d81485cdf75e47ca")
        log = [json.loads(x) for x in (self.root / "run" / L.TRAIN_LOG).read_text().splitlines()]
        self.assertEqual([r["step"] for r in log], [1, 2, 3, 4, 5])
        with self.assertRaises(FileExistsError):  # never overwrite a run
            self.run_(self.cfg(), "run", model=m, tokenizer=t)

    def test_cap_stops_the_run_early(self):
        clock = [0.0]

        def make_step(model, tok, data, cfg):
            inner = L.supervised_step(model, tok, data, cfg)

            def step(n):
                clock[0] += 0.4 * 3600  # each step takes 0.4 GPU-h on the fake clock
                return inner(n)
            return step

        m, t = self.model()
        res = self.run_(self.cfg(max_steps=50), "run", model=m, tokenizer=t, make_step=make_step,
                        clock=lambda: clock[0])
        self.assertEqual((res.steps, res.stopped_by), (2, "cap"))  # a third step would pass 1.0 GPU-h
        man = json.loads(res.manifest_path.read_text())
        self.assertEqual(man["training"]["stopped_by"], "cap")
        self.assertAlmostEqual(man["gpu_hours"], 0.8)
        self.assertFalse(man["budget"]["overran"])

    def test_a_failing_run_writes_a_failed_manifest(self):
        def make_step(model, tok, data, cfg):
            def step(n):
                raise RuntimeError("out of memory")
            return step

        m, t = self.model()
        with self.assertRaises(RuntimeError):
            self.run_(self.cfg(), "run", model=m, tokenizer=t, make_step=make_step)
        man = json.loads((self.root / "run" / "manifest.json").read_text())
        self.assertEqual(man["status"], "failed")
        self.assertFalse((self.root / "run" / L.ADAPTER_DIR).exists())

    def test_refusals_before_model_work(self):
        m, t = self.model()
        with self.assertRaises(ValueError):
            self.run_(self.cfg(n_gpus=2), "a", model=m, tokenizer=t)
        with self.assertRaises(ValueError):
            self.run_(self.cfg(), "b", model=m)
        with self.assertRaises(ValueError):
            self.run_(self.cfg(), "c", [], model=m, tokenizer=t)
        for d in ("a", "b", "c"):
            self.assertFalse((self.root / d / "manifest.json").exists())


    # --- review round 1 -----------------------------------------------------------

    def clocked(self, setup_h, step_h, clock):
        def make_step(model, tok, data, cfg):
            clock[0] += setup_h * 3600  # model load, LoRA wrap and encoding before the first step
            inner = L.supervised_step(model, tok, data, cfg)

            def step(n):
                clock[0] += step_h * 3600
                return inner(n)
            return step
        return make_step

    def test_setup_is_charged_against_the_cap(self):
        clock = [0.0]
        m, t = self.model()
        with warnings.catch_warnings(record=True):
            warnings.simplefilter("always")
            res = self.run_(self.cfg(max_steps=50), "run", model=m, tokenizer=t,
                            make_step=self.clocked(0.9, 0.3, clock), clock=lambda: clock[0])
        man = json.loads(res.manifest_path.read_text())
        # 0.9 h of setup leaves room for one step (the first step's length is unknown), which overruns
        self.assertEqual((res.steps, res.stopped_by), (1, "cap"))
        self.assertAlmostEqual(man["gpu_hours"], 1.2)
        self.assertTrue(man["budget"]["overran"])

    def test_setup_past_the_cap_leaves_zero_steps(self):
        clock = [0.0]
        m, t = self.model()
        with warnings.catch_warnings(record=True):
            warnings.simplefilter("always")
            with self.assertRaises(L.NoStepsError):  # a run without a step is failed, never finished
                self.run_(self.cfg(max_steps=50), "run", model=m, tokenizer=t,
                          make_step=self.clocked(1.1, 0.3, clock), clock=lambda: clock[0])
        man = json.loads((self.root / "run" / "manifest.json").read_text())
        self.assertEqual((man["status"], man["training"]["stopped_by"], man["training"]["steps"]), ("failed", "cap", 0))
        self.assertIsNone(man["training"]["adapter_sha256"])
        self.assertAlmostEqual(man["gpu_hours"], 1.1)
        self.assertTrue(man["budget"]["overran"])

    def test_failed_run_records_the_steps_it_completed(self):
        def make_step(model, tok, data, cfg):
            inner = L.supervised_step(model, tok, data, cfg)

            def step(n):
                if n == 4:
                    raise RuntimeError("out of memory at step 4")
                return inner(n)
            return step

        m, t = self.model()
        with self.assertRaises(RuntimeError):
            self.run_(self.cfg(), "run", model=m, tokenizer=t, make_step=make_step)
        man = json.loads((self.root / "run" / "manifest.json").read_text())
        log = (self.root / "run" / L.TRAIN_LOG).read_text().splitlines()
        self.assertEqual((man["status"], man["training"]["steps"], len(log)), ("failed", 3, 3))

    def test_manifest_records_the_hash_of_the_bytes_read(self):
        read = self.hashes()

        def make_step(model, tok, data, cfg):
            inner = L.supervised_step(model, tok, data, cfg)

            def step(n):
                if n == 1:
                    Path(self.data).write_text('{"id": "SWAPPED"}\n', encoding="utf-8")
                return inner(n)
            return step

        m, t = self.model()
        with self.assertWarns(RuntimeWarning):
            res = self.run_(self.cfg(), "run", model=m, tokenizer=t, make_step=make_step, read_hashes=read)
        man = json.loads(res.manifest_path.read_text())
        (row,) = man["datasets"]
        self.assertEqual(row["sha256"], read[L.hash_key(self.data)])
        self.assertEqual(row["sha256_at_manifest"], hashlib.sha256(Path(self.data).read_bytes()).hexdigest())
        self.assertEqual(man["datasets_changed_since_read"], [L.hash_key(self.data)])

    def test_read_hashes_must_cover_the_datasets(self):
        m, t = self.model()
        sha = "0" * 64
        for bad in ({}, {"/nope": sha}, {L.hash_key(self.data): "x"}, {L.hash_key(self.data): sha, "/extra": sha}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                self.run_(self.cfg(), "run", model=m, tokenizer=t, read_hashes=bad)
            # refused before any work: no step, no adapter, no manifest, nothing in the out dir
            self.assertFalse((self.root / "run").exists())
        with self.assertRaises(TypeError):  # required: a run always says what it read
            L.run(self.cfg(), self.root / "run2", self.convs, model=m, tokenizer=t)


    def test_manifest_failure_never_masks_the_run_error(self):
        def make_step(model, tok, data, cfg):
            def step(n):
                raise RuntimeError("out of memory at step 1")
            return step

        m, t = self.model()
        real = L.MF.build_manifest

        def broken(*a, **kw):
            raise OSError("disk full")
        L.MF.build_manifest = broken
        try:
            with self.assertRaises(RuntimeError) as cm:
                self.run_(self.cfg(), "run", model=m, tokenizer=t, make_step=make_step)
        finally:
            L.MF.build_manifest = real
        self.assertIn("out of memory", str(cm.exception))
        self.assertTrue(any("disk full" in n for n in getattr(cm.exception, "__notes__", [])))

    def test_a_manifest_failure_after_success_is_raised(self):
        m, t = self.model()
        real = L.MF.build_manifest

        def broken(*a, **kw):
            raise OSError("disk full")
        L.MF.build_manifest = broken
        try:
            with self.assertRaises(OSError):
                self.run_(self.cfg(), "run", model=m, tokenizer=t)
        finally:
            L.MF.build_manifest = real


if __name__ == "__main__":
    unittest.main()
