"""Tier-2 gold trajectories (D-19(i), ``train/gold.py``) and tier-2 SFT on them.

The labelgen binary is built from this checkout's ``semantic-map/go`` into a temporary
directory (``test_grpo.labelgen_bin``, as ``eval/test_labelgen_integration.py`` does); the
tests skip, with the reason, when Go is not installed. A worktree build carries no VCS
stamp, so it is not the pinned release: the gate-pin refusal is tested, and the builds opt
out with the injected ``allow_unpinned_gate`` (recorded as ``gate_pinned: false``). Records
are the train split of the labelgen fixture (``eval/testdata/labelgen``) as
``gen/tier2_tasks.py`` builds them, in memory or written to a temporary
``tier2/train.jsonl``; no dataset, val, test or real file is opened.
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
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import config as C  # noqa: E402
import dpo as D  # noqa: E402
import gold  # noqa: E402
import loop as L  # noqa: E402
import rollout as RO  # noqa: E402
import sft  # noqa: E402
from test_grpo import SNAPSHOTS, labelgen_bin, tool_lines, train_tasks, write_jsonl  # noqa: E402
from test_loop import real_qwen3_tokenizer, targets  # noqa: E402
from tiny_lm import SKIP_REASON, TRAIN_STACK, corpus, tiny  # noqa: E402

import gate as G  # noqa: E402  (eval, on sys.path via rollout)
import prompts as P  # noqa: E402
import tier2_llm as T2  # noqa: E402

EXPLAIN = "You answer one question about a machine's state model."


def tasks(kind: str) -> list:
    """The fixture's train tasks of one kind: ``review`` or an Explain template."""
    return [t for t in train_tasks() if (t.get("template") or t["task"]) == kind]


def unreachable(rec):
    """A review record asking for a property its snapshot does not have (refused ``unreachable``)."""
    return dict(rec, id=rec["id"] + "-unreachable",
                gate_require=rec["gate_require"] + [{"kind": "property", "id": "no_such_metric"}])


def msgs_tool(g):
    return [m["content"] for m in g.conversation.messages if m["role"] == "tool"]


class Base(unittest.TestCase):
    def setUp(self):
        self.bin = labelgen_bin()
        self.gate = G.LabelgenGate(self.bin)
        self.review = tasks("review")[0]
        self.explain = tasks("relationship_strength")[0]

    def build(self, rec, gate=None):
        return gold.build_one(rec, EXPLAIN, self.bin, SNAPSHOTS, gate or self.gate)

    def assertRefused(self, rec, reason, gate=None):
        with self.assertRaises(gold.GoldRefused) as cm:
            self.build(rec, gate)
        self.assertEqual(cm.exception.reason, reason)
        return cm.exception


class TestTrajectory(Base):
    def check(self, rec, registry):
        g = self.build(rec)
        msgs = g.conversation.messages
        system, user, budget = T2.task_prompts(rec, "cite", EXPLAIN)
        self.assertEqual(msgs[:2], ({"role": "system", "content": system}, {"role": "user", "content": user}))
        self.assertEqual([m["role"] for m in msgs[2:]], ["assistant"] + ["tool"] * len(g.calls) + ["assistant"])
        self.assertLessEqual(len(g.calls), budget)
        self.assertEqual(sorted(t["function"]["name"] for t in g.conversation.tools), sorted(D.registry_tool_names(registry)))
        self.assertEqual(g.conversation.template_kwargs, {"enable_thinking": False})
        # the tool messages are a fresh labelgen tools session's answer lines, byte for byte
        lines = tool_lines(self.bin, rec["snapshot_id"], [{"tool": n, "args": a} for n, a in g.calls], registry)
        self.assertEqual([m["content"] for m in msgs if m["role"] == "tool"], lines)
        self.assertEqual([r["response"] for r in g.prediction["transcript"]], lines)
        # the tool-call turn reads back through the rollout's parser as the calls made
        call_turn = msgs[2]
        text = " ".join("<tool_call>" + json.dumps({"name": tc["function"]["name"],
                                                    "arguments": json.loads(tc["function"]["arguments"])},
                                                   ensure_ascii=False) + "</tool_call>"
                        for tc in call_turn["tool_calls"])
        self.assertEqual(RO.parse_tool_calls(text, 0)[1], list(call_turn["tool_calls"]))
        # an independent scoring: the gate passes it and score_item scores it correct
        self.assertEqual(g.prediction["answer"], msgs[-1]["content"])
        self.assertEqual(RO.score_tier2(g.prediction, rec, G.LabelgenGate(self.bin), SNAPSHOTS), (True, "correct"))
        ans = json.loads(msgs[-1]["content"])
        self.assertEqual(len(ans["citations"]), len(rec["gate_require"]) or 1)  # none required: one, extension (b)
        return g, ans

    def test_review(self):
        g, ans = self.check(self.review, "review")
        self.assertEqual(g.calls, (("get_property", json.dumps({"property": self.review["from"]})),
                                   ("get_property", json.dumps({"property": self.review["to"]}))))
        self.assertEqual(set(ans), {"analysis", "suggested_action", "from", "citations"})
        self.assertEqual([c["id"] for c in ans["citations"]], [self.review["from"], self.review["to"]])

    def test_review_gold_decisions(self):
        r = {"from": "a", "to": "b"}
        for label, rev, und, want in (("causal", "causal", False, ("confirm", "a")),
                                      ("confounded", "confounded", False, ("reject", "")),
                                      ("spurious", "causal", True, ("confirm", "b")),
                                      ("causal", "spurious", True, ("confirm", "a")),
                                      ("confounded", "spurious", True, ("reject", ""))):
            with self.subTest(label=label, rev=rev):
                self.assertEqual(gold.gold_review_decision(dict(r, id="x", label=label, label_reverse=rev,
                                                                undirected=und)), want)
        for rec in tasks("review"):  # every fixture review builds and scores correct
            with self.subTest(rec["id"]):
                self.assertEqual(RO.score_tier2(self.build(rec).prediction, rec, self.gate, SNAPSHOTS),
                                 (True, "correct"))

    def test_explain(self):
        g, ans = self.check(self.explain, "explain")
        el = self.explain["gate_require"][0]
        self.assertEqual(g.calls, (("get_edges", json.dumps({"from": el["from"], "to": el["to"]})),))
        self.assertEqual(set(ans), {"answer", "value", "citations"})
        self.assertEqual(ans["value"], self.explain["explain_truth"])
        self.assertEqual(ans["citations"][0]["effective"], self.explain["explain_truth"])
        self.assertTrue(gold.truth_shown(self.explain, msgs_tool(g)[0]))
        g2, _ = self.check(tasks("property_value")[0], "explain")
        self.assertEqual([n for n, _ in g2.calls], ["get_state"])  # get_edges and get_peers show no property

    def test_neighbour_max_r_reads_the_answer(self):
        rec = tasks("neighbour_max_r")[0]
        g, ans = self.check(rec, "review")
        ends = [e["id"] for e in rec["gate_require"]]
        self.assertEqual([n for n, _ in g.calls], ["get_property", "get_property", "get_candidates"])
        self.assertEqual(json.loads(g.calls[2][1])["property"], ends[0])  # the first end's candidates show it
        self.assertEqual(ans["value"], rec["explain_truth"])
        self.assertTrue(gold.truth_shown(rec, msgs_tool(g)[2]))
        self.assertFalse(any(gold.truth_shown(rec, t) for t in msgs_tool(g)[:2]))

    def test_subject_count_reads_and_cites(self):
        for rec in tasks("subject_count"):
            with self.subTest(rec["id"]):
                self.assertEqual(rec["gate_require"], [])
                g, ans = self.check(rec, "explain")
                self.assertEqual(g.calls, (("get_state", "{}"),))
                self.assertEqual(json.loads(msgs_tool(g)[0])["counts"]["subjects"], rec["explain_truth"])
                self.assertEqual(ans["citations"], [gold.first_citable(msgs_tool(g))])
                self.assertEqual(ans["citations"][0]["kind"], "property")

    def test_every_fixture_record_is_emitted(self):
        convs, rep = gold.build(train_tasks(), EXPLAIN, self.bin, SNAPSHOTS, self.gate, log=lambda s: None)
        self.assertEqual((rep["records"], rep["built"], rep["refused"]), (52, 52, {}))

    def test_deterministic(self):
        def dump(g):
            c = g.conversation
            return json.dumps([c.item_id, c.messages, c.tools, c.template_kwargs], ensure_ascii=False).encode()
        for rec in (self.review, self.explain, tasks("neighbour_max_r")[0], tasks("subject_count")[0]):
            with self.subTest(rec["id"]):
                self.assertEqual(dump(self.build(rec)), dump(self.build(rec)))


class TestRefusals(Base):
    def test_unreachable_element(self):
        rec = dict(self.review, gate_require=self.review["gate_require"] + [{"kind": "property", "id": "no_such_metric"}])
        e = self.assertRefused(rec, "unreachable")
        self.assertIn("no_such_metric", str(e))
        edge = dict(self.explain, gate_require=[dict(self.explain["gate_require"][0], id="P99")])
        self.assertRefused(edge, "unreachable")

    def test_answer_unreachable(self):
        nm = tasks("neighbour_max_r")[0]
        self.assertRefused(dict(nm, explain_truth="no<->such"), "answer_unreachable")
        pv = tasks("property_value")[0]
        self.assertRefused(dict(pv, explain_truth=pv["explain_truth"] + 12345.0), "answer_unreachable")
        with mock.patch.object(P, "EXPLAIN_MAX_CALLS", 3):  # the ends fit; with the answer's call: at the budget
            e = self.assertRefused(nm, "over_budget")
        self.assertIn("the call that shows the answer", str(e))
        with mock.patch.object(P, "EXPLAIN_MAX_CALLS", 4):  # three calls, under the budget: built
            self.assertEqual(len(self.build(nm).calls), 3)

    def test_only_the_truth_field_qualifies(self):
        sc = tasks("subject_count")[0]
        state = json.loads(tool_lines(self.bin, sc["snapshot_id"], [{"tool": "get_state", "args": "{}"}], "explain")[0])
        other = state["counts"]["properties_total"]  # an unrelated count of the same response
        self.assertNotEqual(other, state["counts"]["subjects"])
        self.assertRefused(dict(sc, explain_truth=other), "answer_unreachable")  # never selected for that number
        pv = tasks("property_value")[0]
        self.assertRefused(dict(pv, template="no_such_template"), "answer_unreachable")  # no entry: no fallback

    def test_no_citable_element(self):
        with mock.patch.object(gold, "first_citable", lambda responses: None):
            self.assertRefused(tasks("subject_count")[0], "no_citable_element")

    def test_value_and_citable_readers(self):
        sc = {"template": "subject_count", "explain_truth": 6, "explain_tolerance": 0}
        state = {"counts": {"subjects": 5, "discovered": 6}, "properties": [{"id": "m", "value": 6}]}
        self.assertFalse(gold.truth_shown(sc, json.dumps(state)))  # an equal number elsewhere does not count
        state["counts"]["subjects"] = 6
        self.assertTrue(gold.truth_shown(sc, json.dumps(state)))
        self.assertFalse(gold.truth_shown(dict(sc, explain_truth=1), json.dumps({"counts": {"subjects": True}})))  # a boolean is no count
        nm = {"template": "neighbour_max_r", "explain_truth": "a<->b"}
        self.assertFalse(gold.truth_shown(nm, json.dumps({"property": "a<->b", "candidates": [{"candidate": "a->c"}]})))
        self.assertTrue(gold.truth_shown(nm, json.dumps({"candidates": [{"candidate": "a->c"}, {"candidate": "a<->b"}]})))
        pv = {"template": "property_value", "explain_truth": 0.5, "explain_tolerance": 1e-3,
              "gate_require": [{"kind": "property", "id": "m"}]}
        self.assertTrue(gold.truth_shown(pv, json.dumps([{"id": "n", "value": 0.2}, {"id": "m", "value": 0.5004}])))
        self.assertFalse(gold.truth_shown(pv, json.dumps([{"id": "n", "value": 0.5}, {"id": "m", "value": 0.2}])))
        rs = {"template": "relationship_sign", "explain_truth": "+",
              "gate_require": [{"kind": "edge", "id": "P1", "from": "a", "to": "b"}]}
        self.assertTrue(gold.truth_shown(rs, json.dumps([{"proposition_id": "P1", "from": "b", "to": "a", "direction": "+"}])))
        self.assertFalse(gold.truth_shown(rs, json.dumps([{"proposition_id": "P1", "from": "a", "to": "c", "direction": "+"}])))
        self.assertFalse(gold.truth_shown(dict(pv, template="no_such_template"), json.dumps([{"id": "m", "value": 0.5}])))
        self.assertFalse(gold.truth_shown(pv, "not json"))
        resp = [json.dumps({"peers": [{"id": "p1", "trust": 0.5}]}),
                json.dumps([{"from": "a", "to": "b", "proposition_id": "P1", "confidence": 0.2},
                            {"id": "m", "value": 0.3}])]
        self.assertEqual(gold.first_citable(resp), {"kind": "edge", "id": "P1", "from": "a", "to": "b", "confidence": 0.2})
        self.assertIsNone(gold.first_citable(resp[:1]))

    def test_unknown_element(self):
        self.assertRefused(dict(self.review, gate_require=[{"kind": "event", "id": "e1"}]), "unknown_element")

    def test_over_budget(self):
        """The gold stays strictly under the budget: at it, run_episode would send the answer turn after an extra
        NO_MORE_CALLS user message and without tools, a context the template does not build."""
        state = json.loads(tool_lines(self.bin, self.review["snapshot_id"], [{"tool": "get_state", "args": "{}"}])[0])
        ids = [p["id"] for p in state["properties"]][:P.REASON_MAX_CALLS + 1]
        self.assertEqual(len(ids), P.REASON_MAX_CALLS + 1)
        req = [{"kind": "property", "id": i} for i in ids]
        for n in (P.REASON_MAX_CALLS + 1, P.REASON_MAX_CALLS):  # past the budget, and exactly at it
            with self.subTest(calls=n):
                self.assertRefused(dict(self.review, gate_require=req[:n]), "over_budget")
        ok = dict(self.review, gate_require=req[:P.REASON_MAX_CALLS - 1])  # one under the budget: selected
        prompt = RO.tier2_prompt(ok, EXPLAIN, self.bin, SNAPSHOTS)
        probe = gold.Probe(self.bin, prompt)
        try:
            self.assertEqual(len(gold.select_calls(ok, prompt, probe)), P.REASON_MAX_CALLS - 1)
        finally:
            probe.close()

    def test_gate_failure_is_never_emitted(self):
        failing = G.FakeGate(lambda a, s: False)
        self.assertRefused(self.review, "gate_failed", gate=failing)
        self.assertEqual(len(failing.calls), 1)
        with self.assertRaises(ValueError):  # nothing built: no trajectory leaves gold.build
            gold.build([self.review, self.explain], EXPLAIN, self.bin, SNAPSHOTS, failing, log=lambda s: None)

    def test_wrong_decision_is_never_emitted(self):
        def wrong(rec):
            action, _ = REAL_DECISION(rec)
            return ("reject", "") if action == "confirm" else ("confirm", rec["from"])
        with mock.patch.object(gold, "gold_review_decision", wrong):
            self.assertRefused(self.review, "not_correct")
        off = self.explain["explain_truth"] + 1.0  # a wrong value: the gate passes it, score_item does not
        with mock.patch.object(gold, "answer_text",
                               lambda rec, c: json.dumps({"answer": "x", "value": off, "citations": c})):
            self.assertRefused(self.explain, "not_correct")

    def test_episode_must_match_the_probe(self):
        real = gold.Probe.__call__

        def drifting(self_, name, args):
            return real(self_, name, args) + " "
        with mock.patch.object(gold.Probe, "__call__", drifting):
            self.assertRefused(self.review, "episode_mismatch")

    def test_loop_must_end_with_the_answer(self):
        with mock.patch.object(RO, "drive_episode", lambda prompt, lg, chat: ({"text": None, "error": "no answer"}, [])):
            self.assertRefused(self.review, "episode_mismatch")

    def test_report_counts(self):
        sc = tasks("subject_count")[0]
        recs = [self.review, self.explain, sc, unreachable(self.review)]
        convs, rep = gold.build(recs, EXPLAIN, self.bin, SNAPSHOTS, self.gate, log=lambda s: None)
        self.assertEqual([c.item_id for c in convs], [self.review["id"], self.explain["id"], sc["id"]])
        self.assertEqual((rep["records"], rep["built"], rep["refused"]), (4, 3, {"unreachable": 1}))
        self.assertEqual(rep["refused_by_kind"], {"review:unreachable": 1})
        self.assertNotIn("explain_value_not_in_responses", rep)
        # provenance of the snapshots the built trajectories used (the refused record's is the review's own)
        sids = sorted({self.review["snapshot_id"], self.explain["snapshot_id"], sc["snapshot_id"]})
        lines = sorted(f"{sid}.json\t{hashlib.sha256(Path(SNAPSHOTS, sid + '.json').read_bytes()).hexdigest()}\n"
                       for sid in sids)
        self.assertEqual(rep["snapshots_used"], len(sids))
        self.assertEqual(rep["snapshots_sha256"], hashlib.sha256("".join(lines).encode()).hexdigest())
        other = next(t for t in tasks("review") if t["snapshot_id"] not in sids)
        _, rep2 = gold.build([self.review, other], EXPLAIN, self.bin, SNAPSHOTS, self.gate, log=lambda s: None)
        self.assertEqual(rep2["snapshots_used"], len(set(sids) | {other["snapshot_id"]}))
        self.assertNotEqual(rep2["snapshots_sha256"], rep["snapshots_sha256"])
        self.assertEqual((rep["template"], rep["rule"]), (gold.TEMPLATE, gold.RULE))
        self.assertIn("D-19(i)", rep["decision"])

    def test_snapshot_contents_change_the_digest(self):
        with tempfile.TemporaryDirectory() as td:
            name = self.review["snapshot_id"] + ".json"
            Path(td, name).write_bytes(Path(SNAPSHOTS, name).read_bytes())
            a = gold.snapshots_digest(td, [self.review["snapshot_id"]])
            Path(td, name).write_bytes(Path(SNAPSHOTS, name).read_bytes() + b"\n")
            b = gold.snapshots_digest(td, [self.review["snapshot_id"]])
        self.assertEqual((a["snapshots_used"], b["snapshots_used"]), (1, 1))
        self.assertNotEqual(a["snapshots_sha256"], b["snapshots_sha256"])


REAL_DECISION = gold.gold_review_decision


class Tier2SftFixture(Base):
    def setUp(self):
        super().setUp()
        self.tmp = tempfile.TemporaryDirectory(prefix="train-gold-")
        self.root = Path(self.tmp.name)
        self.recs = tasks("review")[:2] + [self.explain, tasks("subject_count")[0], unreachable(self.review)]
        self.t2_path = write_jsonl(self.root / "tier2" / "train.jsonl", self.recs)
        self.explain_path = self.root / "explain-v2.filled.md"
        self.explain_path.write_text(EXPLAIN, encoding="utf-8")

    def tearDown(self):
        self.tmp.cleanup()

    def config_file(self, **kw) -> str:
        r = {"technique": "sft", "tier": 2, "student": "student_0_6b", "seed": 4, "lr": 1e-2, "batch": 2,
             "lora_r": 4, "lora_alpha": 8, "max_steps": 5, "cap_gpu_hours": 2.0, "train_data": [self.t2_path]}
        r.update(kw)
        p = self.root / f"cfg-{len(list(self.root.glob('cfg-*')))}.json"
        p.write_text(json.dumps(r), encoding="utf-8")
        return str(p)

    def args(self, out):
        return ["--config", self.config_file(), "--out", str(out), "--labelgen", self.bin, "--snapshots", SNAPSHOTS,
                "--explain-prompt", str(self.explain_path)]


class Untouchable:
    def __getattr__(self, name):
        raise AssertionError("the model was touched")


class TestTier2SftRefusals(Tier2SftFixture):
    def test_needs_the_gate(self):
        with self.assertRaises(sft.GoldTrajectoryUnavailable) as cm:
            sft.main(["--config", self.config_file(), "--out", str(self.root / "run")], model=Untouchable(),
                     tokenizer=Untouchable())
        self.assertIn("D-19(i)", str(cm.exception))
        self.assertFalse((self.root / "run").exists())

    def test_unpinned_gate_refused_before_model_work(self):
        with self.assertRaises(RO.GateNotPinned):
            sft.main(self.args(self.root / "run"), model=Untouchable(), tokenizer=Untouchable())
        self.assertFalse((self.root / "run").exists())

    def test_labelgen_reverified_after_the_build(self):
        cfg = C.make_config(json.loads(Path(self.config_file()).read_text()))
        boom = RO.RolloutError("changed during the run")
        with mock.patch.object(RO, "verify_labelgen", side_effect=boom) as v, \
                contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(RO.RolloutError):
                sft.build(cfg, labelgen=self.bin, snapshots=SNAPSHOTS, explain_prompt=EXPLAIN, allow_unpinned_gate=True)
        self.assertEqual(v.call_args[0][1], ["explain", "review"])

    def test_tier1_takes_no_gate(self):
        t1 = write_jsonl(self.root / "split/tier1/train.jsonl", [])
        cfg = C.make_config({"technique": "sft", "tier": 1, "student": "student_0_6b", "seed": 4, "lr": 1e-2,
                             "batch": 2, "lora_r": 4, "lora_alpha": 8, "max_steps": 5, "cap_gpu_hours": 2.0,
                             "train_data": [t1]})
        with self.assertRaises(C.ConfigError):
            sft.build(cfg, labelgen=self.bin, snapshots=SNAPSHOTS)


@unittest.skipUnless(TRAIN_STACK, SKIP_REASON)
class TestTier2SftRun(Tier2SftFixture):
    def test_five_steps_and_manifest(self):
        rep: dict = {}
        cfg = C.make_config(json.loads(Path(self.config_file()).read_text()))
        with contextlib.redirect_stderr(io.StringIO()):  # the refusal log line
            data = sft.build(cfg, labelgen=self.bin, snapshots=SNAPSHOTS, explain_prompt=EXPLAIN,
                             allow_unpinned_gate=True, report=rep)
        self.assertEqual(len(data), 4)
        model, tok = tiny(corpus(data))
        out = self.root / "run"
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            rc = sft.main(self.args(out) + ["--run-id", "sft-t2-test"], model=model, tokenizer=tok,
                          allow_unpinned_gate=True)
        self.assertEqual(rc, 0)
        man = json.loads((out / "manifest.json").read_text())
        self.assertEqual((man["technique"], man["tier"], man["status"]), ("sft", 2, "finished"))
        self.assertEqual(man["training"]["steps"], 5)
        self.assertTrue(math.isfinite(man["training"]["final_loss"]))
        self.assertEqual(man["training"]["n_turn_examples"], 8)  # a tool-call turn and an answer per trajectory
        d = man["data"]
        self.assertEqual((d["template"], d["rule"]), (gold.TEMPLATE, gold.RULE))
        self.assertIn("D-19(i)", d["decision"])
        lg = RO.labelgen_info(self.bin)
        self.assertEqual((d["labelgen"]["path"], d["labelgen"]["sha256"]), (lg["path"], lg["sha256"]))
        self.assertIn("vcs_revision", d["labelgen"])
        self.assertFalse(d["gate_pinned"])
        self.assertEqual((d["records"], d["built"], d["refused"]), (5, 4, {"unreachable": 1}))
        built_sids = {r["snapshot_id"] for r in self.recs[:4]}
        self.assertEqual(d["snapshots_used"], len(built_sids))
        self.assertEqual(d["snapshots_sha256"], gold.snapshots_digest(SNAPSHOTS, built_sids)["snapshots_sha256"])
        self.assertEqual(d["registries"], {"explain": sorted(D.registry_tool_names("explain")),
                                           "review": sorted(D.registry_tool_names("review"))})
        # the targets are the assistant turns only: tool messages are context
        for c in data:
            tool_texts = [m["content"] for m in c.messages if m["role"] == "tool"]
            for ex in L.encode_turns(tok, c):
                tgt = targets(tok, [ex])[0]
                self.assertFalse(any(t in tgt for t in tool_texts))


@unittest.skipUnless(TRAIN_STACK, SKIP_REASON)
class TestRealQwen3Encoding(Base):
    def test_encode_turns_on_a_gold_trajectory(self):
        tok = real_qwen3_tokenizer()
        if tok is None:
            self.skipTest("Qwen/Qwen3-0.6B@c1899de2 is not in the local Hugging Face cache")
        for rec in (self.review, self.explain):
            with self.subTest(rec["id"]):
                g = self.build(rec)
                exs = L.encode_turns(tok, g.conversation)
                call, answer = targets(tok, exs)
                self.assertTrue(call.endswith("<|im_end|>\n"))
                self.assertEqual(RO.parse_tool_calls(call[:-len("<|im_end|>\n")], 0),
                                 ("", list(g.conversation.messages[2]["tool_calls"])))
                self.assertEqual(answer, g.conversation.messages[-1]["content"] + "<|im_end|>\n")
                for m in g.conversation.messages:
                    if m["role"] == "tool":
                        self.assertNotIn(m["content"], call + answer)


if __name__ == "__main__":
    unittest.main()
