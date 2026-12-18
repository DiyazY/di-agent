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


TOOLS = ({"type": "function", "function": {"name": "get_property", "parameters": {"type": "object"}}},)


def tier2(variant, reasoning_on_call=False):
    """A tier-2 episode: tool call -> tool result -> answer. The reasoning variant has
    reasoning on the answer and, unless ``reasoning_on_call``, none on the call."""
    call = {"role": "assistant", "content": "",
            "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "get_property",
                                                                         "arguments": '{"id":"m1"}'}}]}
    answer = {"role": "assistant", "content": '{"suggested_action":"confirm"}'}
    if variant == "reasoning":
        answer["reasoning_content"] = "it drives it"
        if reasoning_on_call:
            call["reasoning_content"] = "look up both ends"
    msgs = ({"role": "system", "content": SYSTEM}, {"role": "user", "content": USER}, call,
            {"role": "tool", "content": '{"value":0.5}', "tool_call_id": "c1"}, answer)
    return L.Conversation("t2", msgs, tools=TOOLS, template_kwargs={"enable_thinking": variant == "reasoning"})


def targets(tok, exs):
    return [tok.decode([t for t, lab in zip(ex.input_ids, ex.labels) if lab != L.IGNORE_INDEX]) for ex in exs]


def check_turns_as_inference(case, tok, conv, exs):
    """Each example is (generation-prompt context, masked) + (the turn as the final message);
    the context's earlier assistant turns carry no reasoning, as pilot/tier2_llm.py sends them back."""
    turns = [k for k, m in enumerate(conv.messages) if m["role"] == "assistant"]
    case.assertEqual(len(exs), len(turns))
    for k, ex in zip(turns, exs):
        n_ctx = ex.labels.index(next(x for x in ex.labels if x != L.IGNORE_INDEX))
        for j in turns[:turns.index(k)]:  # no earlier turn's reasoning in this turn's context
            r = conv.messages[j].get("reasoning_content")
            if r:
                case.assertNotIn(r, tok.decode(ex.input_ids[:n_ctx]))
        kw = dict(tools=list(conv.tools) if conv.tools else None, tokenize=False, **conv.template_kwargs)
        before = [{a: b for a, b in m.items() if a != "reasoning_content"} if m["role"] == "assistant" else m
                  for m in conv.messages[:k]]
        context = tok.apply_chat_template(before, add_generation_prompt=True, **kw)
        whole = tok.apply_chat_template(before + [conv.messages[k]], add_generation_prompt=False, **kw)
        n = len(tok(context, add_special_tokens=False)["input_ids"])
        case.assertEqual(list(ex.input_ids), tok(whole, add_special_tokens=False)["input_ids"])
        case.assertEqual(list(ex.input_ids[:n]), tok(context, add_special_tokens=False)["input_ids"])
        case.assertTrue(all(lab == L.IGNORE_INDEX for lab in ex.labels[:n]))
        case.assertEqual(list(ex.labels[n:]), list(ex.input_ids[n:]))


@unittest.skipUnless(TRAIN_STACK, SKIP_REASON)
class TestEncodeTurns(unittest.TestCase):  # final review of #115: train exactly what inference renders
    def setUp(self):
        self.model, self.tok = tiny([SYSTEM, USER, "A B C", "get_property", '{"id":"m1"}', '{"value":0.5}',
                                     '{"suggested_action":"confirm"}', "it drives it", "look up both ends"])

    def test_the_test_template_renders_the_final_turn_like_qwen3(self):
        conv_ = tier2("answer")
        full = self.tok.apply_chat_template(list(conv_.messages), tools=list(TOOLS), tokenize=False,
                                            enable_thinking=False)
        upto_call = self.tok.apply_chat_template(list(conv_.messages[:3]), tools=list(TOOLS), tokenize=False,
                                                 enable_thinking=False)
        self.assertIn("assistant <think> </think> ", upto_call)  # final: an empty think block
        self.assertNotIn("<think>", full.split("<|im_start|> tool")[0])  # earlier, no reasoning: bare
        self.assertFalse(full.startswith(upto_call))  # so one sequence for the whole chat cannot be prefix-built

    def test_tier2_answer_variant_one_example_per_turn(self):
        conv_ = tier2("answer")
        exs = L.encode_turns(self.tok, conv_)
        check_turns_as_inference(self, self.tok, conv_, exs)
        self.assertEqual(targets(self.tok, exs), ['<tool_call> get_property {"id":"m1"} </tool_call> <|im_end|>',
                                                  '{"suggested_action":"confirm"} <|im_end|>'])
        self.assertIn('{"value":0.5}', self.tok.decode(exs[1].input_ids))  # the tool result is context

    def test_tier2_reasoning_variant_with_reasoning_missing_on_an_earlier_turn(self):
        for on_call in (False, True):
            conv_ = tier2("reasoning", reasoning_on_call=on_call)
            exs = L.encode_turns(self.tok, conv_)
            check_turns_as_inference(self, self.tok, conv_, exs)
            first = "<think> look up both ends </think>" if on_call else "<think> </think>"
            self.assertEqual(targets(self.tok, exs),
                             [first + ' <tool_call> get_property {"id":"m1"} </tool_call> <|im_end|>',
                              '<think> it drives it </think> {"suggested_action":"confirm"} <|im_end|>'])

    def test_earlier_reasoning_is_never_in_a_later_context(self):  # re-review of #115
        conv_ = tier2("reasoning", reasoning_on_call=True)
        call, answer = L.encode_turns(self.tok, conv_)
        self.assertIn("look up both ends", targets(self.tok, [call])[0])  # the call's own reasoning: its target
        n = answer.labels.index(next(x for x in answer.labels if x != L.IGNORE_INDEX))
        ctx = self.tok.decode(answer.input_ids[:n])
        self.assertNotIn("look up both ends", ctx)
        self.assertNotIn("<think> look", ctx)
        self.assertIn("<tool_call> get_property", ctx)  # the call itself is context

    def test_tier1_is_one_example_the_whole_chat(self):
        ex = L.encode(self.tok, conv())
        self.assertEqual(L.encode_turns(self.tok, conv()), (ex,))
        whole = self.tok.apply_chat_template(list(conv().messages), tokenize=False, enable_thinking=False)
        self.assertEqual(list(ex.input_ids), self.tok(whole, add_special_tokens=False)["input_ids"])

    def test_encode_refuses_a_multi_turn_chat(self):
        with self.assertRaises(L.ChatTemplateError):
            L.encode(self.tok, tier2("answer"))

    def test_a_turn_that_does_not_extend_its_generation_prompt_is_refused(self):
        # a generation prompt with an empty think block the final turn is not rendered with
        self.tok.chat_template = self.tok.chat_template.replace(
            "(loop.last or m.reasoning_content)", "m.reasoning_content")
        with self.assertRaises(L.ChatTemplateError):
            L.encode_turns(self.tok, tier2("answer"))


QWEN3 = ("Qwen/Qwen3-0.6B", "c1899de289a04d12100db370d81485cdf75e47ca")  # STUDY.lock's student_0_6b


def real_qwen3_tokenizer():
    if not TRAIN_STACK:
        return None
    from transformers import AutoTokenizer
    try:
        return AutoTokenizer.from_pretrained(QWEN3[0], revision=QWEN3[1], local_files_only=True)
    except (OSError, ValueError):
        return None


@unittest.skipUnless(TRAIN_STACK, SKIP_REASON)
class TestRealQwen3Tokenizer(unittest.TestCase):
    """The pinned student's own tokenizer and chat template, from the local HF cache only."""

    def setUp(self):
        self.tok = real_qwen3_tokenizer()
        if self.tok is None:
            self.skipTest(f"{QWEN3[0]}@{QWEN3[1][:8]} is not in the local Hugging Face cache")

    def test_the_pin_is_study_locks(self):
        self.assertEqual(C.read_lock()["student_0_6b"], "@".join(QWEN3))

    def test_tier2_answer_variant(self):
        conv_ = tier2("answer")
        exs = L.encode_turns(self.tok, conv_)
        check_turns_as_inference(self, self.tok, conv_, exs)
        self.assertEqual(targets(self.tok, exs),
                         ['<tool_call>\n{"name": "get_property", "arguments": {"id":"m1"}}\n</tool_call><|im_end|>\n',
                          '{"suggested_action":"confirm"}<|im_end|>\n'])
        ctx = self.tok.decode(exs[1].input_ids[:exs[1].labels.index(next(x for x in exs[1].labels if x != -100))])
        self.assertTrue(ctx.endswith("<tool_response>\n{\"value\":0.5}\n</tool_response><|im_end|>\n"
                                     "<|im_start|>assistant\n<think>\n\n</think>\n\n"), ctx[-200:])

    def test_tier2_reasoning_variant_with_reasoning_missing_on_an_earlier_turn(self):
        conv_ = tier2("reasoning")
        exs = L.encode_turns(self.tok, conv_)
        check_turns_as_inference(self, self.tok, conv_, exs)
        self.assertEqual(targets(self.tok, exs),
                         ['<think>\n\n</think>\n\n<tool_call>\n{"name": "get_property", "arguments": {"id":"m1"}}\n'
                          '</tool_call><|im_end|>\n',
                          '<think>\nit drives it\n</think>\n\n{"suggested_action":"confirm"}<|im_end|>\n'])

    def test_tier2_reasoning_of_an_earlier_turn_is_not_in_the_answers_context(self):  # re-review of #115
        conv_ = tier2("reasoning", reasoning_on_call=True)
        call, answer = L.encode_turns(self.tok, conv_)
        check_turns_as_inference(self, self.tok, conv_, (call, answer))
        self.assertTrue(targets(self.tok, [call])[0].startswith("<think>\nlook up both ends\n</think>\n\n<tool_call>"))
        n = answer.labels.index(next(x for x in answer.labels if x != L.IGNORE_INDEX))
        ctx = self.tok.decode(answer.input_ids[:n])
        self.assertNotIn("look up both ends", ctx)
        self.assertEqual(ctx.count("<think>"), 0)  # the earlier turn bare, as tier2_llm.py sends it back
        self.assertIn("<|im_start|>assistant\n<tool_call>", ctx)

    def test_tier1_target_is_the_letter_and_the_sequence_the_whole_chat(self):
        ex = L.encode(self.tok, conv(answer="A"))
        self.assertEqual(targets(self.tok, [ex]), ["A<|im_end|>\n"])
        whole = self.tok.apply_chat_template(list(conv(answer="A").messages), tokenize=False, enable_thinking=False)
        self.assertEqual(list(ex.input_ids), self.tok(whole, add_special_tokens=False)["input_ids"])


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
        self.assertEqual((man["training"]["n_data_items"], man["training"]["n_turn_examples"],
                          man["training"]["n_examples"]), (3, 3, 3))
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


    def test_a_template_refusal_comes_before_any_model_work(self):  # final review of #115
        m, t = self.model()
        t.chat_template = ("{% for m in messages %}{{ m.role }}:{{ m.content }}|{% endfor %}"
                           "{% if add_generation_prompt %}assistant:{% endif %}")
        clock = [0.0]

        def make_step(*a):
            raise AssertionError("make_step reached: the model was set up before the encoding was checked")
        with self.assertRaises(L.ChatTemplateError):
            self.run_(self.cfg(), "run", model=m, tokenizer=t, make_step=make_step, clock=lambda: clock[0])
        self.assertFalse((self.root / "run").exists())  # no out dir, no manifest, no clock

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
