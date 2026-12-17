"""The shared trainer loop: label masking, batching, the budget stop, the manifest."""

from __future__ import annotations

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

    def test_five_steps_finite_loss_adapter_and_manifest(self):
        m, t = self.model()
        res = L.run(self.cfg(), self.root / "run", self.convs, model=m, tokenizer=t)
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
            L.run(self.cfg(), self.root / "run", self.convs, model=m, tokenizer=t)

    def test_cap_stops_the_run_early(self):
        clock = [0.0]

        def make_step(model, tok, data, cfg):
            inner = L.supervised_step(model, tok, data, cfg)

            def step(n):
                clock[0] += 0.4 * 3600  # each step takes 0.4 GPU-h on the fake clock
                return inner(n)
            return step

        m, t = self.model()
        res = L.run(self.cfg(max_steps=50), self.root / "run", self.convs, model=m, tokenizer=t,
                    make_step=make_step, clock=lambda: clock[0])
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
            L.run(self.cfg(), self.root / "run", self.convs, model=m, tokenizer=t, make_step=make_step)
        man = json.loads((self.root / "run" / "manifest.json").read_text())
        self.assertEqual(man["status"], "failed")
        self.assertFalse((self.root / "run" / L.ADAPTER_DIR).exists())

    def test_refusals_before_model_work(self):
        m, t = self.model()
        with self.assertRaises(ValueError):
            L.run(self.cfg(n_gpus=2), self.root / "a", self.convs, model=m, tokenizer=t)
        with self.assertRaises(ValueError):
            L.run(self.cfg(), self.root / "b", self.convs, model=m)
        with self.assertRaises(ValueError):
            L.run(self.cfg(), self.root / "c", [], model=m, tokenizer=t)
        for d in ("a", "b", "c"):
            self.assertFalse((self.root / d / "manifest.json").exists())


if __name__ == "__main__":
    unittest.main()
