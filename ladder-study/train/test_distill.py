"""Distillation (Task 1.6): the trace schema, the rejection rule, the two variants, a run."""

from __future__ import annotations

import contextlib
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
import manifest as MF  # noqa: E402
import distill as D  # noqa: E402
import loop as L  # noqa: E402
from test_sft import RECORDS, Fixture, t2_review, write_jsonl  # noqa: E402
from tiny_lm import SKIP_REASON, TRAIN_STACK, corpus, tiny  # noqa: E402

import prompts as P  # noqa: E402

TEACHER = C.read_lock()["teacher_version_id"]
R = RECORDS


def tr1(rec, question, completion, correct, variant="answer", reasoning="the source drives the target", **kw):
    t = {"item_id": rec["id"], "tier": 1, "variant": variant, "question": question, "completion": completion,
         "reasoning": reasoning, "gate_passed": None, "decision_correct": correct, "teacher_version_id": TEACHER}
    t.update(kw)
    return t


def tool(name):
    return {"type": "function", "function": {"name": name, "parameters": {"type": "object"}}}


TOOLS = [tool(n) for n in D.registry_tool_names("review")]           # STUDY.lock tier2_tools
EXPLAIN_TOOLS = [tool(n) for n in D.registry_tool_names("explain")]  # STUDY.lock explain_served_from_snapshots


def tr2(task, gate, correct, variant="answer", **kw):
    msgs = [{"role": "assistant", "content": "", "reasoning": "look up both ends",
             "tool_calls": [{"id": "c1", "type": "function",
                             "function": {"name": "get_property", "arguments": '{"id":"m1"}'}}]},
            {"role": "tool", "content": '{"value":0.5}', "tool_call_id": "c1"},
            {"role": "assistant", "content": '{"suggested_action":"confirm"}', "reasoning": "it drives it"}]
    t = {"item_id": task["id"], "tier": 2, "variant": variant, "messages": msgs, "tools": TOOLS,
         "gate_passed": gate, "decision_correct": correct, "teacher_version_id": TEACHER}
    t.update(kw)
    return t


# R[0] causal directed (gold A), R[1] confounded (gold B), R[2] undirected spurious/causal (A; orientation B)
GOOD = [tr1(R[0], "action", "A", True), tr1(R[1], "action", "B", True), tr1(R[2], "orientation", "B", True),
        tr1(R[1], "action", "A", False, variant="reasoning"),     # wrong: dropped
        tr1(R[0], "action", "A", True, variant="reasoning"), tr1(R[2], "action", "A", True, variant="reasoning"),
        tr1(R[4], "action", "B", False)]                          # wrong: dropped


class DistillFixture(Fixture):
    def traces(self, rows, name="traces.jsonl"):
        return write_jsonl(self.root / "teacher" / name, rows)

    def dcfg(self, rows=GOOD, variant="answer", tier=1, **kw):
        data = [self.t1_path] if tier == 1 else [self.t2_path]
        return C.make_config(self.raw(technique="distill", distill_variant=variant, teacher_traces=self.traces(rows),
                                      tier=tier, train_data=data, **kw))


class TestConfig(DistillFixture):
    def test_distill_keys(self):
        tp = self.traces(GOOD)
        bad = [dict(technique="distill"),                                         # no variant, no traces
               dict(technique="distill", distill_variant="answer"),               # no traces
               dict(technique="distill", distill_variant="cot", teacher_traces=tp),
               dict(distill_variant="answer"), dict(teacher_traces=tp),          # sft has neither
               dict(technique="distill", distill_variant="answer", teacher_traces=self.t1_path),
               dict(technique="distill", distill_variant="answer",
                    teacher_traces=write_jsonl(self.root / "val/traces.jsonl", GOOD)),
               dict(technique="distill", distill_variant="answer",
                    teacher_traces=write_jsonl(self.root / "teacher/test_traces.jsonl", GOOD)),
               dict(technique="distill", distill_variant="answer", teacher_traces=str(self.root / "missing.jsonl"))]
        for rel in ("validation/traces.jsonl", "Validation/traces.jsonl", "DEV/traces.jsonl", "heldout/traces.jsonl",
                    "Held_Out/traces.jsonl", "teacher/validation_traces.jsonl", "teacher/dev-1.jsonl",
                    "teacher/VAL.jsonl", "TEST/traces.jsonl"):
            bad.append(dict(technique="distill", distill_variant="answer",
                            teacher_traces=write_jsonl(self.root / rel, GOOD)))
        for kw in bad:
            with self.subTest(kw=kw), self.assertRaises(C.ConfigError):
                C.make_config(self.raw(**kw))
        cfg = self.dcfg()
        self.assertEqual((cfg.distill_variant, cfg.to_dict()["teacher_traces"]), ("answer", tp))
        # names that merely start like a held-out word are fine
        ok = write_jsonl(self.root / "devices/developer_traces.jsonl", GOOD)
        self.assertEqual(C.make_config(self.raw(technique="distill", distill_variant="answer", teacher_traces=ok))
                         .teacher_traces, ok)

    def test_train_path_under_any_heldout_directory_refused(self):
        for d in ("validation", "Validation", "DEV", "heldout", "held-out"):
            p = write_jsonl(self.root / d / "tier1/train.jsonl", RECORDS)
            with self.subTest(d), self.assertRaises(C.ConfigError):
                C.make_config(self.raw(train_data=[p]))

    def test_manifest_teacher_and_traces(self):
        cfg, sft_cfg = self.dcfg(), C.make_config(self.raw())
        kw = dict(run_id="r1", started_at="2026-12-17T10:00:00+00:00", ended_at="2026-12-17T10:00:01+00:00",
                  status="finished")
        for c, teacher in ((cfg, None), (sft_cfg, TEACHER)):
            b = B.GpuBudget.from_config(c)
            b.start()
            with self.subTest(technique=c.technique), self.assertRaises(ValueError):
                MF.build_manifest(c, budget=b, teacher_version_id=teacher, **kw)
        b = B.GpuBudget.from_config(cfg)
        b.start()
        m = MF.build_manifest(cfg, budget=b, teacher_version_id=TEACHER, **kw)
        self.assertEqual([Path(d["path"]).name for d in m["datasets"]], ["train.jsonl", "traces.jsonl"])


class TestRejection(DistillFixture):
    def test_rule_keeps_only_gate_passed_and_correct(self):
        convs, rep, teacher = D.build(self.dcfg(variant="answer"))
        self.assertEqual(teacher, TEACHER)
        self.assertEqual(rep, {"traces": 7, "other_variant": 3, "gate_failed": 0, "wrong": 1, "unreadable": 0,
                               "kept": 3})
        self.assertEqual(sorted(c.item_id for c in convs),
                         sorted([R[0]["id"] + "#action", R[1]["id"] + "#action", R[2]["id"] + "#orientation"]))
        _, rep, _ = D.build(self.dcfg(variant="reasoning"))
        # the tier-1 reasoning arm records the rule that built its target (P-09b); the answer arm records none
        self.assertEqual(rep, {"traces": 7, "other_variant": 4, "gate_failed": 0, "wrong": 1, "unreadable": 0,
                               "kept": 2, "tier1_reasoning_target": "letter"})
        self.assertEqual(D.TIER1_REASONING_TARGET, "letter")

    def test_tier2_gate_failed_and_wrong_dropped(self):
        tasks = [t2_review(r) for r in R[:3]]
        rows = [tr2(tasks[0], True, True), tr2(tasks[1], False, True), tr2(tasks[2], True, False)]
        convs, rep, _ = D.build(self.dcfg(rows, tier=2))
        self.assertEqual(rep, {"traces": 3, "other_variant": 0, "gate_failed": 1, "wrong": 1, "unreadable": 0,
                               "kept": 1})
        self.assertEqual([c.item_id for c in convs], [tasks[0]["id"]])

    def test_whole_file_refused(self):
        task = t2_review(R[0])
        bad1 = {
            "unknown item": tr1(dict(R[0], id="s-9999/x->y"), "action", "A", True),
            "settled item": tr1(R[5], "action", "A", True),
            "other teacher": tr1(R[0], "action", "A", True, teacher_version_id="someone-else"),
            "tier-1 gate": tr1(R[0], "action", "A", True, gate_passed=True),
            "extra key": dict(tr1(R[0], "action", "A", True), score=1),
            "missing key": {k: v for k, v in tr1(R[0], "action", "A", True).items() if k != "reasoning"},
            "think tag": tr1(R[0], "action", "<think>hm</think>A", True),
            "claims correct, letter wrong": tr1(R[0], "action", "B", True),
            "claims wrong, letter right": tr1(R[0], "action", "A", False),
            "orientation of a directed candidate": tr1(R[0], "orientation", "A", True),
            "tier 2 trace in a tier-1 config": tr2(task, True, True),
            "bad variant": tr1(R[0], "action", "A", True, variant="cot"),
        }
        for name, row in bad1.items():
            with self.subTest(name), self.assertRaises(D.TraceError):
                D.build(self.dcfg(GOOD[:2] + [row]))
        with self.assertRaises(D.TraceError):  # the same (item, question, variant) twice
            D.build(self.dcfg(GOOD[:2] + [GOOD[0]]))
        with self.assertRaises(D.TraceError):  # nothing survives
            D.build(self.dcfg([GOOD[3]], variant="reasoning"))
        bad2 = {"no final answer": dict(tr2(task, True, True), messages=tr2(task, True, True)["messages"][:2]),
                "user turn inside": dict(tr2(task, True, True),
                                         messages=[{"role": "user", "content": "x"}] + tr2(task, True, True)["messages"]),
                "gate null": tr2(task, None, True), "no tools": tr2(task, True, True, tools=[])}

        def with_msgs(edit):
            row = tr2(task, True, True)
            msgs = json.loads(json.dumps(row["messages"]))
            edit(msgs)
            return dict(row, messages=msgs)

        def setcall(key, value):
            return lambda m: m[0]["tool_calls"][0].__setitem__(key, value)
        protocol = {  # the tool-call protocol (review of #115): each row alone, refused for its tool calls
            "tool_calls not a list": with_msgs(lambda m: m[0].__setitem__("tool_calls", "not-a-list")),
            "tool_calls empty": with_msgs(lambda m: m[0].__setitem__("tool_calls", [])),
            "call not an object": with_msgs(lambda m: m[0].__setitem__("tool_calls", ["get_property"])),
            "numeric call id": with_msgs(setcall("id", 7)),
            "type not function": with_msgs(setcall("type", "code")),
            "no function name": with_msgs(setcall("function", {"arguments": "{}"})),
            "arguments not text": with_msgs(setcall("function", {"name": "get_property", "arguments": {"id": "m1"}})),
            "extra call field": with_msgs(setcall("extra", 1)),
            "numeric tool_call_id": with_msgs(lambda m: m[1].__setitem__("tool_call_id", 1)),
            "tool_call_id of another call": with_msgs(lambda m: m[1].__setitem__("tool_call_id", "c9")),
            "call left unanswered": with_msgs(lambda m: m.pop(1)),
            "orphan tool turn": with_msgs(lambda m: m.insert(2, {"role": "tool", "content": "{}", "tool_call_id": "c1"})),
        }
        D.build(self.dcfg([tr2(task, True, True)], tier=2))  # the well-formed row alone is kept
        for name, row in protocol.items():
            with self.subTest(name), self.assertRaisesRegex(D.TraceError, "tool|call"):
                D.build(self.dcfg([row], tier=2))
        for name, row in bad2.items():
            with self.subTest(name), self.assertRaises(D.TraceError):
                D.build(self.dcfg([tr2(task, True, True), row], tier=2))


class TestTier2Tools(DistillFixture):  # final review of #115: the offered tools are the registry's
    def test_tools_must_be_the_registrys_and_one_per_item(self):
        task = t2_review(R[0])
        good = [tr2(task, True, True), tr2(task, True, True, variant="reasoning")]
        self.assertEqual(D.build(self.dcfg(good, tier=2))[1]["kept"], 1)
        bad = {"other tools": [dict(good[0], tools=[tool("drop_everything")])],
               "a subset of the registry": [dict(good[0], tools=TOOLS[:1])],
               "the registry plus one": [dict(good[0], tools=TOOLS + [tool("drop_everything")])],
               "the explain registry on a review item": [dict(good[0], tools=EXPLAIN_TOOLS)],
               "same names, other schema on one trace of the item": [good[0], dict(good[1], tools=[dict(TOOLS[0], x=1)]
                                                                                 + TOOLS[1:])],
               "a malformed tool entry": [dict(good[0], tools=[{"type": "function", "function": "get_state"}]
                                               + TOOLS[1:])],
               "a tool entry that is not an object": [dict(good[0], tools=["get_state"] + TOOLS[1:])]}
        for name, rows in bad.items():
            with self.subTest(name), self.assertRaises(D.TraceError):
                D.build(self.dcfg(rows, tier=2))

    def test_explain_item_takes_the_explain_registry(self):
        ex = dict(t2_review(R[0]), id=R[0]["scenario"] + ".t000300/explain/property_value", task="explain",
                  registry="explain", question="What is the current value of the property m1?")
        write_jsonl(Path(self.t2_path), [t2_review(R[0]), ex])
        (c,), _, _ = D.build(self.dcfg([tr2(ex, True, True, tools=EXPLAIN_TOOLS)], tier=2), explain_prompt="E")
        self.assertEqual(c.tools, tuple(EXPLAIN_TOOLS))
        with self.assertRaisesRegex(D.TraceError, "registry"):
            D.build(self.dcfg([tr2(ex, True, True)], tier=2), explain_prompt="E")  # the review tools


class TestVariants(DistillFixture):
    def test_answer_strips_reasoning_reasoning_keeps_it(self):
        ans = {c.item_id: c for c in D.build(self.dcfg(variant="answer"))[0]}
        rea = {c.item_id: c for c in D.build(self.dcfg(variant="reasoning"))[0]}
        k = R[0]["id"] + "#action"
        self.assertEqual(ans[k].messages[-1], {"role": "assistant", "content": "A"})
        self.assertEqual(rea[k].messages[-1], {"role": "assistant", "content": "A",
                                               "reasoning_content": "the source drives the target"})
        self.assertEqual((ans[k].template_kwargs, rea[k].template_kwargs),
                         ({"enable_thinking": False}, {"enable_thinking": True}))
        self.assertEqual(ans[k].messages[:-1], rea[k].messages[:-1])  # same evaluation prompt
        with self.assertRaises(D.TraceError):  # a reasoning arm needs reasoning
            D.build(self.dcfg([tr1(R[0], "action", "A", True, variant="reasoning", reasoning=None)], variant="reasoning"))

    def test_tier2_prompt_and_turns(self):
        task = t2_review(R[0])
        for variant in ("answer", "reasoning"):
            (c,), rep, _ = D.build(self.dcfg([tr2(task, True, True, variant=variant)], variant=variant, tier=2))
            self.assertNotIn("tier1_reasoning_target", rep)  # the marker names the tier-1 rule only
            self.assertEqual(c.messages[0], {"role": "system", "content": P.REASON_SYSTEM + P.REVIEW_CITE_ADDENDUM})
            self.assertEqual(c.messages[1], {"role": "user", "content": task["rendering"]})
            self.assertEqual(c.tools, tuple(TOOLS))
            has = [("reasoning_content" in m) for m in c.messages if m["role"] == "assistant"]
            self.assertEqual(has, [variant == "reasoning"] * 2)
            self.assertFalse(any("reasoning" in m for m in c.messages))

    def test_explain_needs_the_explain_prompt(self):
        ex = dict(t2_review(R[0]), id=R[0]["scenario"] + ".t000300/explain/property_value", task="explain",
                  registry="explain", question="What is the current value of the property m1?")
        write_jsonl(Path(self.t2_path), [t2_review(R[0]), ex])
        cfg = self.dcfg([tr2(ex, True, True, tools=EXPLAIN_TOOLS)], tier=2)
        with self.assertRaises(D.TraceError):
            D.build(cfg)
        (c,), _, _ = D.build(cfg, explain_prompt="EXPLAIN PROMPT")
        self.assertEqual(c.messages[0]["content"], "EXPLAIN PROMPT" + P.EXPLAIN_VALUE_ADDENDUM)
        self.assertEqual(c.messages[1]["content"], ex["question"])


class TestAnswerVariantIsTheLetter(DistillFixture):
    PROSE = "Because the source leads the target by two samples and no confounder is visible, the answer is A"

    def test_prose_completion_is_unreadable_not_guessed(self):
        rows = [tr1(R[0], "action", self.PROSE, True), tr1(R[1], "action", "B", True)]
        convs, rep, _ = D.build(self.dcfg(rows, variant="answer"))
        self.assertEqual((rep["unreadable"], rep["kept"]), (1, 1))
        self.assertEqual([c.messages[-1]["content"] for c in convs], ["B"])

    def test_answer_target_is_exactly_the_letter(self):
        rows = [tr1(R[0], "action", "A) Record it: the source drives the target.", True),
                tr1(R[2], "orientation", "b.\n", True),
                tr1(R[1], "action", " B", True)]   # leading whitespace: the first token has no letter
        convs, rep, _ = D.build(self.dcfg(rows, variant="answer"))
        convs = {c.item_id: c for c in convs}
        self.assertEqual(convs[R[0]["id"] + "#action"].messages[-1], {"role": "assistant", "content": "A"})
        self.assertEqual(convs[R[2]["id"] + "#orientation"].messages[-1], {"role": "assistant", "content": "B"})
        self.assertEqual((rep["unreadable"], rep["kept"]), (1, 2))

    def test_reasoning_variant_trains_the_letter_after_the_reasoning(self):
        # lead decision (P-09 round 3): content = the letter parse_letter reads, the reasoning kept
        for completion in (self.PROSE, "**A**", "The answer is A", "Answer: A"):
            with self.subTest(completion):
                rows = [tr1(R[0], "action", completion, True, variant="reasoning")]
                (c,), rep, _ = D.build(self.dcfg(rows, variant="reasoning"))
                self.assertEqual(c.messages[-1], {"role": "assistant", "content": "A",
                                                  "reasoning_content": "the source drives the target"})
                self.assertEqual(rep["unreadable"], 0)
        rows = [tr1(R[1], "action", "**B**", True, variant="reasoning")]
        (c,), _, _ = D.build(self.dcfg(rows, variant="reasoning"))
        self.assertEqual(c.messages[-1]["content"], "B")
        with self.assertRaises(D.TraceError):  # a direct call on an unreadable completion
            D.tier1_conversation(tr1(R[0], "action", "no idea", False, variant="reasoning"), R[0], "reasoning")

    def test_reasoning_target_is_parse_letters_not_the_first_word(self):
        # P-09b (L-d): a completion opening with the article "a" -- the first-word reader (strict_letter) would read
        # A; the reasoning arm's target is the letter parse_letter reads, B (the gold here)
        rows = [tr1(R[1], "action", "a causal effect is unlikely; the answer is **B**", True, variant="reasoning")]
        (c,), rep, _ = D.build(self.dcfg(rows, variant="reasoning"))
        self.assertEqual(c.messages[-1]["content"], "B")
        self.assertEqual(rep["kept"], 1)

    def test_strict_letter_is_the_decider_rule(self):
        for text, want in (("A", "A"), ("b", "B"), ("C)", "C"), ("B.", "B"), (" A\n", None), ("\nA", None), ("(B)", None),
                           ("A,", None), ("D", None), ("Answer: A", None), ("", None)):
            with self.subTest(text=text):
                self.assertEqual(D.strict_letter(text, 3), want)
        for tok, want in (("A", "A"), (" A", "A"), ("\n", None), ("A,", None), ("A.", "A"), ("<|im_end|>", None)):
            with self.subTest(token=tok):
                self.assertEqual(D.token_letter(tok, 3), want)

    def test_first_token_disagreeing_with_decision_correct_refuses_the_file(self):
        # the first word "B" is the decider's letter, whatever the prose after it says
        rows = [tr1(R[1], "action", "B", True), tr1(R[0], "action", "B answer: A", True)]
        with self.assertRaises(D.TraceError):
            D.build(self.dcfg(rows, variant="answer"))


    def test_d18_unreadable_is_the_gate_step_counted_before_wrong(self):
        # D-18: tier 1's gate step is a readable letter, so an unreadable wrong trace is a gate
        # failure ("unreadable"), not "wrong" -- as tier 2 counts gate_failed before wrong
        prose_b = "Looking at the lag, the answer is B"   # no first-word letter; parse_letter says B (wrong)
        rows = [tr1(R[0], "action", prose_b, False), tr1(R[1], "action", "B", True), tr1(R[4], "action", "B", False)]
        _, rep, _ = D.build(self.dcfg(rows, variant="answer"))
        self.assertEqual((rep["unreadable"], rep["wrong"], rep["kept"]), (1, 1, 1))
        # the reasoning arm reads with parse_letter: a completion naming no letter is unreadable
        rows = [tr1(R[0], "action", "I cannot tell from this evidence.", False, variant="reasoning"),
                tr1(R[1], "action", "A", False, variant="reasoning"), tr1(R[2], "action", "A", True, variant="reasoning")]
        _, rep, _ = D.build(self.dcfg(rows, variant="reasoning"))
        self.assertEqual((rep["unreadable"], rep["wrong"], rep["kept"]), (1, 1, 1))
        self.assertEqual(rep["traces"], rep["other_variant"] + rep["gate_failed"] + rep["unreadable"] + rep["wrong"]
                         + rep["kept"])

    def test_reasoning_variant_checked_with_the_sampled_reader(self):
        # "a careful look ..." opens with the article "a": the first-token reader would read A
        # (the gold here); the reasoning arm is read like a sampled answer, which says B (wrong)
        prose = "a careful look shows the answer is B"
        rows = [tr1(R[0], "action", prose, False, variant="reasoning"), tr1(R[1], "action", "B", True, variant="reasoning")]
        _, rep, _ = D.build(self.dcfg(rows, variant="reasoning"))
        self.assertEqual((rep["wrong"], rep["kept"]), (1, 1))
        # the answer arm still reads the first token: the same text claims A there
        with self.assertRaises(D.TraceError):
            D.build(self.dcfg([tr1(R[0], "action", prose, False), tr1(R[1], "action", "B", True)]))


@unittest.skipUnless(TRAIN_STACK, SKIP_REASON)
class TestRun(DistillFixture):
    def run_main(self, cfg_kw, rows, out):
        cfg_path = self.config_file(technique="distill", teacher_traces=self.traces(rows), **cfg_kw)
        data = D.build(C.load_config(cfg_path))[0]
        model, tok = tiny(corpus(data))
        with contextlib.redirect_stdout(io.StringIO()):
            D.main(["--config", cfg_path, "--out", str(out)], model=model, tokenizer=tok)
        return data, tok, json.loads((out / "manifest.json").read_text())

    def test_reasoning_variant_five_steps(self):
        data, tok, man = self.run_main({"distill_variant": "reasoning"}, GOOD, self.root / "run")
        self.assertEqual((man["status"], man["training"]["steps"]), ("finished", 5))
        self.assertTrue(math.isfinite(man["training"]["final_loss"]))
        self.assertEqual(man["teacher_version_id"], TEACHER)
        self.assertEqual(man["data"]["kept"], 2)
        self.assertIn("budget", man)
        self.assertEqual(man["config"]["distill_variant"], "reasoning")
        self.assertEqual(len(man["datasets"]), 2)  # train split and the teacher traces, both hashed at read
        self.assertEqual({d["hashed_at"] for d in man["datasets"]}, {"read"})
        self.assertEqual(man["datasets_changed_since_read"], [])
        # the reasoning is a target; the prompt is not
        ex = L.encode(tok, data[0])
        target = tok.decode([t for t, lab in zip(ex.input_ids, ex.labels) if lab != L.IGNORE_INDEX])
        self.assertTrue(target.startswith("<think> the source drives the target </think>"), target)

    def test_tier2_answer_variant_masks_tool_results(self):
        task = t2_review(R[0])
        data, tok, man = self.run_main({"distill_variant": "answer", "tier": 2, "train_data": [self.t2_path]},
                                       [tr2(task, True, True)], self.root / "run2")
        self.assertEqual(man["training"]["steps"], 5)
        # one conversation, two assistant turns: two training examples
        self.assertEqual((man["training"]["n_data_items"], man["training"]["n_turn_examples"]), (1, 2))
        call, answer = L.encode_turns(tok, data[0])  # one example per assistant turn
        targets = [tok.decode([t for t, lab in zip(ex.input_ids, ex.labels) if lab != L.IGNORE_INDEX])
                   for ex in (call, answer)]
        self.assertIn("get_property", targets[0])                 # the tool call is a target
        self.assertIn('{"suggested_action":"confirm"}', targets[1])  # and the answer
        self.assertNotIn('{"suggested_action":"confirm"}', targets[0])
        self.assertTrue(all('{"value":0.5}' not in t for t in targets))       # the tool result is not
        self.assertIn('{"value":0.5}', tok.decode(answer.input_ids))          # it is the answer's context
        self.assertTrue(all("look up both ends" not in tok.decode(ex.input_ids) for ex in (call, answer)))
        with self.assertRaises(L.ChatTemplateError):  # encode is the single-turn (tier-1) example only
            L.encode(tok, data[0])


if __name__ == "__main__":
    unittest.main()
