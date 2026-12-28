"""Light tests for the pilot runners, with fake backends (no Ollama needed).

    ladder-study/.venv/bin/python -m unittest discover ladder-study/pilot
"""

from __future__ import annotations

import json
import math
import os
import re
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

import common
import prompts as P
import tier1_llm as T1
import tier2_llm as T2
import ollama_client as oc

ROOT = Path(__file__).resolve().parents[2]
AUTONOMY = ROOT / "semantic-map" / "go" / "pkg" / "autonomy"
TESTDATA = ROOT / "ladder-study" / "eval" / "testdata" / "labelgen"


def go_literals(path: Path) -> list[str]:
    """Go string literals of a file, with "a" + "b" concatenations joined."""
    src = path.read_text()
    out = [m.group(1) for m in re.finditer(r"`([^`]*)`", src)]
    # interpreted strings, then join chains  "x" +\n "y"
    chain = re.compile(r'"((?:[^"\\]|\\.)*)"(?:\s*\+\s*"((?:[^"\\]|\\.)*)")*')
    for m in re.finditer(r'"(?:[^"\\]|\\.)*"(?:\s*\+\s*"(?:[^"\\]|\\.)*")*', src):
        parts = re.findall(r'"((?:[^"\\]|\\.)*)"', m.group(0))
        out.append(json.loads('"' + "".join(parts) + '"'))
    return out


class PromptsMatchGo(unittest.TestCase):
    """Every prompt constant is the one di-agent sends; a change in Go fails here."""

    def test_decider_strings(self):
        lits = go_literals(AUTONOMY / "decider.go")
        for s in [P.ACTION_QUESTION, P.ORIENTATION_QUESTION, P.DECIDE_PROMPT,
                  "Neither can be said to drive the other from this evidence.", " drives "]:
            self.assertIn(s, lits)
        for _, text in P.ACTION_OPTIONS:
            self.assertIn(text, lits)

    def test_logprobs_and_reasoner(self):
        self.assertIn(P.LOGPROBS_SYSTEM, go_literals(AUTONOMY / "logprobs.go"))
        self.assertIn('letters = "ABCDEFGH"', (AUTONOMY / "logprobs.go").read_text())
        lits = go_literals(AUTONOMY / "reasoner.go")
        self.assertIn(P.REASON_SYSTEM, lits)
        self.assertIn(P.NO_MORE_CALLS, lits)
        self.assertIn(P.REASON_PROMPT, lits)
        self.assertIn("maxCalls = 6", (AUTONOMY / "reasoner.go").read_text())

    def test_letter_prompt_layout(self):
        s = P.letter_prompt("STATE", "Q?", [("a", "one"), ("b", "two")])
        self.assertEqual(s, "STATE\nQuestion: Q?\nA) one\nB) two\nAnswer with the letter only.")


class LetterProbs(unittest.TestCase):
    def test_trim_and_sum(self):
        top = [{"token": "A", "logprob": math.log(0.5)}, {"token": " A", "logprob": math.log(0.1)},
               {"token": "b)", "logprob": math.log(0.2)}, {"token": "AB", "logprob": math.log(0.1)},
               {"token": "D", "logprob": math.log(0.05)}]
        raw, mass = T1.letter_probs(top, 3)
        self.assertAlmostEqual(raw[0], 0.6)
        self.assertAlmostEqual(raw[1], 0.2)
        self.assertAlmostEqual(raw[2], 0.0)
        self.assertAlmostEqual(mass, 0.8)


def fake_logprobs_post(answers, seen):
    """answers: list of {letter: prob} per call, in order."""
    it = iter(answers)

    def post(path, body, timeout=600, base=None):
        seen.append((path, body))
        probs = next(it)
        top = [{"token": k, "logprob": math.log(v)} for k, v in probs.items()]
        return {"choices": [{"message": {"content": max(probs, key=probs.get)},
                             "logprobs": {"content": [{"token": "A", "logprob": 0, "top_logprobs": top}]}}],
                "usage": {"prompt_tokens": 100, "completion_tokens": 1}}
    return post


REC_U = {"id": "s/x<->y", "from": "x", "to": "y", "undirected": True, "rendering": "STATE",
         "family": "linear", "label": "causal", "label_reverse": "spurious"}
REC_D = dict(REC_U, id="s/x->y", undirected=False)


class LogprobsBackendTest(unittest.TestCase):
    def test_request_and_undirected(self):
        seen = []
        be = T1.LogprobsBackend("m", post=fake_logprobs_post([{"A": 0.6, "B": 0.2, "C": 0.1},
                                                              {"A": 0.3, "B": 0.1, "C": 0.1}], seen))
        d = be.decide(REC_U)
        path, body = seen[0]
        self.assertEqual(path, "/v1/chat/completions")
        self.assertEqual(body["max_tokens"], 1)
        self.assertTrue(body["logprobs"])
        self.assertEqual(body["top_logprobs"], 10)
        self.assertEqual(body["temperature"], 0)
        self.assertEqual(body["reasoning_effort"], "none")
        self.assertEqual(body["messages"][0], {"role": "system", "content": P.LOGPROBS_SYSTEM})
        self.assertTrue(body["messages"][1]["content"].startswith("STATE\nQuestion: " + P.ACTION_QUESTION))
        self.assertAlmostEqual(d["actions"]["confirm"], 0.6 / 0.9)
        self.assertAlmostEqual(d["option_mass"], 0.5)  # min(0.9, 0.5)
        self.assertAlmostEqual(d["orientation"]["x"], 0.6)
        self.assertAlmostEqual(d["orientation"]["y"], 0.2)
        self.assertIn("x drives y.", seen[1][1]["messages"][1]["content"])

    def test_reasoning_effort_refused_is_dropped(self):
        seen = []
        inner = fake_logprobs_post([{"A": 1.0}], seen)
        calls = []

        def post(path, body, timeout=600, base=None):
            calls.append(dict(body))
            if "reasoning_effort" in body:
                raise oc.HTTPError(400, "unknown field reasoning_effort")
            return inner(path, body)
        be = T1.LogprobsBackend("m", post=post)
        be.decide(REC_D)
        self.assertEqual(len(calls), 2)
        self.assertTrue(be.no_effort)

    def test_no_letter_mass_scores_low(self):
        be = T1.LogprobsBackend("m", post=fake_logprobs_post([{"Z": 0.9}], []))
        p = T1.prediction(REC_D, "m", "logprobs-zeroshot", be.decide(REC_D))
        self.assertGreater(p["option_mass"], 0)
        self.assertLess(p["option_mass"], 0.5)


class SystemOneTest(unittest.TestCase):
    def test_request_and_mapping(self):
        seen = []

        def post(path, body, timeout=600, base=None):
            seen.append((path, body))
            return {"answers": {"action": {"probabilities": {"confirm": 0.7, "reject": 0.2, "defer": 0.1}},
                                "orientation": {"probabilities": {P.ORIENT_FIRST: 0.1, P.ORIENT_SECOND: 0.8,
                                                                  P.ORIENT_UNCLEAR: 0.1}}},
                    "usage": {"input_tokens": 50}}
        d = T1.SystemOneBackend("tev", post=post).decide(REC_U)
        path, body = seen[0]
        self.assertEqual(path, "/v1/systemone")
        self.assertEqual(body["state"], "STATE")
        self.assertEqual(body["questions"]["action"]["instructions"], P.ACTION_QUESTION)
        self.assertEqual(set(body["questions"]["action"]["criteria"]), {"confirm", "reject", "defer"})
        self.assertEqual(d["option_mass"], 0.0)
        self.assertEqual(d["orientation"]["y"], 0.8)
        p = T1.prediction(REC_U, "tev", "systemone-zeroshot", d)
        self.assertEqual(p["option_mass"], 0.0)


def tiny_split(td: str) -> str:
    sp = os.path.join(td, "split")
    os.makedirs(os.path.join(sp, "tier1"))
    for name, fams in (("train", ["churn", "confounded"]), ("val", ["linear", "lagged"])):
        with open(os.path.join(sp, "tier1", name + ".jsonl"), "w") as out:
            for f in fams:
                out.write((TESTDATA / "tier1" / f"{f}.jsonl").read_text())
    return sp


class Tier1RunResume(unittest.TestCase):
    def test_run_twice_resumes(self):
        n_calls = []

        def post(path, body, timeout=600, base=None):
            n_calls.append(1)
            return fake_logprobs_post([{"A": 0.5, "B": 0.4, "C": 0.1}], [])(path, body)
        with tempfile.TemporaryDirectory() as td:
            sp = tiny_split(td)
            out = os.path.join(td, "out")
            path = T1.run(sp, out, "m", "logprobs", post=post, unload=False, log=lambda *_: None)
            n_val = len(common.read_jsonl(os.path.join(sp, "tier1", "val.jsonl")))
            self.assertEqual(len(common.read_jsonl(path, check=False)), n_val)
            first = len(n_calls)
            with open(path, "a") as f:
                f.write('{"item_id": "torn')  # an interrupted write
            T1.run(sp, out, "m", "logprobs", post=post, unload=False, log=lambda *_: None)
            self.assertEqual(len(n_calls), first)  # nothing redone
            self.assertEqual(len(common.read_jsonl(path, check=False)), n_val)

    def test_heldout_refused(self):
        with self.assertRaises(common.HeldOutRefused):
            common.check_record({"family": "twin"}, "x.jsonl")
        with self.assertRaises(common.HeldOutRefused):
            common.check_record({"family": "linear", "source": "real"}, "x.jsonl")
        with self.assertRaises(common.HeldOutRefused):
            common.check_record({"family": "linear"}, "data/real/x.jsonl")


def scripted_chat(replies):
    it = iter(replies)
    log = []

    def chat(msgs, tools):
        log.append((list(msgs), tools))
        return next(it)
    return chat, log


def tool_reply(*names):
    return {"choices": [{"message": {"content": "", "tool_calls": [
        {"id": f"c{i}", "type": "function", "function": {"name": n, "arguments": "{}"}} for i, n in enumerate(names)]}}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 5}}


def text_reply(t):
    return {"choices": [{"message": {"content": t}}], "usage": {"prompt_tokens": 10, "completion_tokens": 5}}


class EpisodeLoop(unittest.TestCase):
    def test_tools_then_answer(self):
        chat, log = scripted_chat([tool_reply("get_property"), text_reply('{"analysis": "a"}')])
        called = []
        ep = T2.run_episode("SYS", "USER", ["schema"], lambda n, a: called.append(n) or '{"ok":1}', chat, 6)
        self.assertEqual(ep["text"], '{"analysis": "a"}')
        self.assertEqual((ep["turns"], ep["tool_calls"]), (2, 1))
        msgs = log[1][0]
        self.assertEqual(msgs[-1], {"role": "tool", "content": '{"ok":1}', "tool_call_id": "c0"})

    def test_budget_then_forced_answer(self):
        chat, log = scripted_chat([tool_reply("a", "b", "c"), text_reply("done")])
        ep = T2.run_episode("S", "U", ["schema"], lambda n, a: "{}", chat, 2)
        # the third call in one turn is answered with an error, not run
        self.assertEqual(ep["tool_calls"], 2)
        self.assertIn('{"error": "no more tool calls"}', [m["content"] for m in log[1][0] if m["role"] == "tool"])
        self.assertIsNone(log[1][1])  # no tools offered on the forced turn
        self.assertEqual(log[1][0][-1], {"role": "user", "content": P.NO_MORE_CALLS})
        self.assertEqual(ep["text"], "done")

    def test_keeps_calling_tools(self):
        chat, _ = scripted_chat([tool_reply("a"), tool_reply("a")])
        ep = T2.run_episode("S", "U", ["schema"], lambda n, a: "{}", chat, 1)
        self.assertIsNone(ep["text"])
        self.assertIn("kept calling", ep["error"])

    def test_prompts(self):
        rec = {"task": "review", "rendering": "R"}
        s, u, m = T2.task_prompts(rec, "verbatim", "")
        self.assertEqual((s, u, m), (P.REASON_SYSTEM, "R", 6))
        s, _, _ = T2.task_prompts(rec, "cite", "")
        self.assertTrue(s.startswith(P.REASON_SYSTEM) and "citations" in s)
        s, u, m = T2.task_prompts({"task": "explain", "question": "Q"}, "cite", "EXPLAIN")
        self.assertTrue(s.startswith("EXPLAIN") and '"value"' in s)
        self.assertEqual((u, m), ("Q", 10))


LABELGEN = os.environ.get("LABELGEN") or shutil.which("labelgen")


@unittest.skipUnless(LABELGEN, "set LABELGEN to a labelgen binary")
class ToolServerReal(unittest.TestCase):
    def test_transcript(self):
        snap = sorted((TESTDATA / "snapshots").glob("*.json"))[0]
        with tempfile.TemporaryDirectory() as td:
            tr = os.path.join(td, "ep.jsonl")
            ts = T2.ToolServer(LABELGEN, str(snap), "review", tr)
            out = ts.call("get_state", "{}")
            bad = ts.call("no_such_tool", "{}")
            ts.close()
            self.assertTrue(out.startswith("{") or out.startswith("["))
            self.assertIn("error", bad)
            recs = common.read_jsonl(tr, check=False)
            self.assertEqual([r["tool"] for r in recs], ["get_state", "no_such_tool"])
            self.assertEqual(recs[0]["response"], out)


class Classical(unittest.TestCase):
    def test_rule_and_cells(self):
        import classical as C
        self.assertEqual(C.two_feature_rule({"h1_stratum": "pod_node_same"}), 1)
        self.assertEqual(C.two_feature_rule({"h1_stratum": "pod_pod_same"}), 0)
        tr = [{"from": "a@pod:1", "to": "b@pod:2", "undirected": True, "label": "spurious",
               "label_reverse": "causal", "scenario": "s1"}] * 3
        cm = C.CellMajority().fit(tr)
        rec = {"from": "a@pod:9", "to": "b@pod:8", "undirected": True}
        self.assertEqual(cm.orient(rec), "b@pod:8")
        self.assertGreater(cm.p(rec), 0.5)
        f1, c1 = C.calib_split([{"scenario": f"s{i}"} for i in range(10)])
        f2, c2 = C.calib_split([{"scenario": f"s{i}"} for i in reversed(range(10))])
        self.assertEqual(sorted(r["scenario"] for r in c1), sorted(r["scenario"] for r in c2))
        self.assertEqual(len(c1), 2)


if __name__ == "__main__":
    unittest.main()


class ReportReproducesPilot(unittest.TestCase):
    """pilot/report.py reads the pre-rule P(causal) (``p_causal_raw``), so its ECE/Brier equal what the harness
    reported before eval 5337cd3 (renormalised P(causal) even below MinOptionMass), the frozen pilot figures."""

    OLD_COMMIT = "666b20f"

    def setUp(self):
        import report as R
        self.R = R
        self._td = tempfile.TemporaryDirectory()
        self.root = Path(self._td.name)
        recs = []
        for f in sorted((TESTDATA / "tier1").glob("*.jsonl")):
            recs += [json.loads(x) for x in f.read_text().splitlines() if x.strip()]
        self.recs = recs
        self.val = self.root / "split" / "tier1" / "val.jsonl"
        self.val.parent.mkdir(parents=True)
        self.val.write_text("".join(json.dumps(r) + "\n" for r in recs))
        preds = []
        for i, r in enumerate(recs):
            pc = (i * 37 % 100) / 100 * 0.9 + 0.05
            mass = 0.3 if i % 4 == 0 else 0.9  # every fourth item below MinOptionMass
            p = {"item_id": r["id"], "model_id": "m", "seed": 0, "technique": "zero-shot",
                 "p_confirm": 0.9 * pc, "p_reject": 0.9 * (1 - pc), "p_defer": 0.1, "option_mass": mass}
            if r["undirected"]:
                p["orientation"] = {r["from"]: 0.6, r["to"]: 0.3, "unclear": 0.1}
            preds.append(p)
        self.preds = preds
        self.pf = self.root / "p.jsonl"
        self.pf.write_text("".join(json.dumps(p) + "\n" for p in preds))

    def tearDown(self):
        self._td.cleanup()

    def _score(self, harness_py: str, tag: str):
        out, items = self.root / f"{tag}.json", self.root / f"{tag}.items.jsonl"
        r = subprocess.run([os.sys.executable, harness_py, "--dataset", str(self.val), "--predictions", str(self.pf),
                            "--out", str(out), "--items-out", str(items)], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)
        return (json.loads(out.read_text())["groups"][0]["tier1"],
                [json.loads(x) for x in items.read_text().splitlines() if x.strip()])

    def test_pre_rule_values_from_new_harness(self):
        t1, rows = self._score(self.R.HARNESS, "new")
        got = self.R.tier1_calibration(rows)
        by = {r["id"]: r for r in self.recs}
        p = [__import__("metrics").p_causal(x["p_confirm"], x["p_reject"], x["p_defer"],
                                            option_mass=x["option_mass"]).p_causal for x in self.preds]
        y = [r["y_true"] for r in rows]
        import metrics as M
        self.assertEqual(got, {"ece": M.ece(p, y), "brier": M.brier(p, y)})
        self.assertNotEqual(got["brier"], t1["brier"])  # the new summary follows the plan's 0.5 rule
        self.assertTrue(any(r["low_mass"] for r in rows) and by)

    def test_equals_harness_before_5337cd3(self):
        old = self.root / "old"
        old.mkdir()
        r = subprocess.run(["git", "-C", str(ROOT), "archive", "--format=tar", self.OLD_COMMIT,
                            "ladder-study/eval", "ladder-study/gen"], capture_output=True)
        if r.returncode != 0:
            self.skipTest(f"commit {self.OLD_COMMIT} not available: {r.stderr.decode()[:200]}")
        subprocess.run(["tar", "-x", "-C", str(old)], input=r.stdout, check=True)
        t1_old, _ = self._score(str(old / "ladder-study" / "eval" / "harness.py"), "old")
        _, rows = self._score(self.R.HARNESS, "new")
        got = self.R.tier1_calibration(rows)
        self.assertEqual(got["brier"], t1_old["brier"])
        self.assertEqual(got["ece"], t1_old["ece_15_equal_mass"])

    def test_ladder_refuses_calibrated_record(self):
        pred = dict(self.preds[1], calibrated={"method": "T_all", "T": 2.0})
        with self.assertRaises(ValueError):
            self.R.ladder_tier1(pred, self.recs[1])
