"""Integration with the real labelgen binary: the gate (`labelgen gate`), the tool
server (`labelgen tools`) and the tier-2 task set, on the labelgen fixture in
testdata/labelgen (training families only).

The binary is built from this checkout into a temporary directory, so nothing is
left in the tree. Every test is skipped when Go is not installed."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "gen"))

import gate as G  # noqa: E402
import harness as H  # noqa: E402
import tier2_tasks as T  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
FIXTURE = os.path.join(HERE, "testdata", "labelgen")
GO_MODULE = os.path.join(HERE, "..", "..", "semantic-map", "go")


def setUpModule():
    global BIN, TMP
    if shutil.which("go") is None:
        raise unittest.SkipTest("Go is not installed; the labelgen integration tests need it")
    TMP = tempfile.mkdtemp(prefix="labelgen-it-")
    BIN = os.path.join(TMP, "labelgen")
    proc = subprocess.run(["go", "build", "-o", BIN, "./cmd/labelgen"], cwd=GO_MODULE,
                          capture_output=True, text=True, timeout=600)
    if proc.returncode != 0:
        raise RuntimeError(f"go build ./cmd/labelgen failed:\n{proc.stderr}")


def tearDownModule():
    shutil.rmtree(TMP, ignore_errors=True)


def snapshot_path(sid: str) -> str:
    return os.path.join(FIXTURE, "snapshots", sid + ".json")


def load_snapshot(sid: str) -> dict:
    with open(snapshot_path(sid), encoding="utf-8") as f:
        return json.load(f)


def tools(sid: str, calls: list, registry: str = "review") -> list:
    """One `labelgen tools` session: the content of every answer, parsed."""
    lines = "".join(json.dumps(c) + "\n" for c in calls)
    proc = subprocess.run([BIN, "tools", "-snapshot", snapshot_path(sid), "-registry", registry],
                          input=lines, capture_output=True, text=True, timeout=120)
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr)
    out = proc.stdout.splitlines()
    assert len(out) == len(calls), (len(out), len(calls))
    return [json.loads(line) for line in out]


class TestGateBinary(unittest.TestCase):
    def setUp(self):
        self.records = [r for f in sorted(os.listdir(os.path.join(FIXTURE, "tier1")))
                        for r in H.read_jsonl(os.path.join(FIXTURE, "tier1", f))]
        self.rec = self.records[0]
        self.snap = load_snapshot(self.rec["snapshot_id"])
        self.prop = next(p for p in self.snap["state"]["properties"]
                         if p["status"] == "active" and p["id"] == self.rec["from"])
        self.gate = G.LabelgenGate(BIN)

    def test_passing_answer(self):
        answer = {"analysis": f"{self.prop['id']} reads {self.prop['value']:.4f}.", "suggested_action": "reject",
                  "from": "", "citations": [{"kind": "property", "id": self.prop["id"], "value": self.prop["value"]}]}
        r = self.gate(answer, snapshot_path(self.rec["snapshot_id"]))
        self.assertEqual(r, G.GateResult(True, []))
        # the raw model text, fenced, passes too
        r = self.gate("```json\n" + json.dumps(answer) + "\n```", snapshot_path(self.rec["snapshot_id"]))
        self.assertTrue(r.passed)

    def test_failing_answers(self):
        path = snapshot_path(self.rec["snapshot_id"])
        fabricated = {"answer": "x", "value": 1,
                      "citations": [{"kind": "property", "id": "cpu_utilization@pod:nobody", "value": 0.4}]}
        r = self.gate(fabricated, path)
        self.assertFalse(r.passed)
        self.assertTrue(any("no property with this ID is in the map" in v for v in r.violations), r.violations)
        wrong = {"answer": "x", "value": 1,
                 "citations": [{"kind": "property", "id": self.prop["id"], "value": self.prop["value"] + 0.01}]}
        r = self.gate(wrong, path)
        self.assertFalse(r.passed)
        self.assertTrue(any("cited value" in v for v in r.violations), r.violations)
        r = self.gate({"answer": "nothing cited", "value": 1, "citations": []}, path)
        self.assertFalse(r.passed)
        self.assertTrue(any(v.startswith("gate: no property or relationship citation") for v in r.violations))

    def test_gate_check_helper(self):
        path = snapshot_path(self.rec["snapshot_id"])
        cite = {"kind": "property", "id": self.prop["id"], "value": self.prop["value"]}
        r = G.gate_check({"answer": "x", "value": 1, "citations": [cite]}, path, binary=BIN)
        self.assertTrue(r.passed)
        # a citation naming the property and stating nothing is not grounding
        r = G.gate_check({"answer": "x", "value": 1, "citations": [{"kind": "property", "id": self.prop["id"]}]},
                         path, binary=BIN)
        self.assertFalse(r.passed)

    def test_review_task_flags(self):
        """-task review with the candidate: both ends with their values, a decision, and
        -- with a transcript -- tools that showed them; -redact hides the live value."""
        path = snapshot_path(self.rec["snapshot_id"])
        snap_props = {p["id"]: p for p in self.snap["state"]["properties"]}
        ends = [snap_props[self.rec["from"]], snap_props[self.rec["to"]]]
        cites = [{"kind": "property", "id": p["id"], "value": p["value"]} for p in ends]
        kw = dict(task="review", candidate=self.rec["candidate_id"], redact=True)
        action = {"analysis": "read", "suggested_action": "reject", "citations": cites}
        self.assertTrue(self.gate(action, path, **kw).passed)
        self.assertFalse(self.gate(dict(action, citations=cites[:1]), path, **kw).passed)
        self.assertFalse(self.gate(dict(action, suggested_action="banana"), path, **kw).passed)
        calls = [{"tool": "get_property", "args": {"property": p["id"]}} for p in ends]
        self.assertTrue(self.gate(action, path, transcript=calls, **kw).passed)
        r = self.gate(action, path, transcript=calls[:1], **kw)
        self.assertFalse(r.passed)
        self.assertTrue(any("no tool response in this episode" in v for v in r.violations), r.violations)
        # a transcript as labelgen tools -transcript writes it, by path
        tmp = tempfile.mkdtemp()
        try:
            tr = os.path.join(tmp, "episode.jsonl")
            subprocess.run([BIN, "tools", "-snapshot", path, "-transcript", tr],
                           input="".join(json.dumps(c) + "\n" for c in calls), capture_output=True, text=True,
                           check=True)
            self.assertTrue(self.gate(action, path, transcript=tr, **kw).passed)
        finally:
            shutil.rmtree(tmp)
        wrong = dict(action, citations=[dict(cites[0], value=cites[0]["value"] + 0.3), cites[1]])
        r = self.gate(wrong, path, **kw)
        self.assertFalse(r.passed)
        self.assertFalse(any(f"{ends[0]['value']:.4f}" in v for v in r.violations), r.violations)


class TestTier2EndToEnd(unittest.TestCase):
    """Tier-2 tasks from the fixture, answered from the tool server's output,
    scored by the harness through the real gate."""

    @classmethod
    def setUpClass(cls):
        out, _ = T.build(FIXTURE, seed=0)
        cls.tasks = [t for sp in out.values() for t in sp]

    def test_explain_truths_are_readable_through_the_tools(self):
        # Every question's answer is in what the named registry's tools return.
        by_snap = {}
        for t in self.tasks:
            if t["task"] == "explain":
                by_snap.setdefault(t["snapshot_id"], []).append(t)
        checked = 0
        for sid, ts in sorted(by_snap.items()):
            explain_state, = tools(sid, [{"tool": "get_state", "args": {"status": ""}}], registry="explain")
            edges, = tools(sid, [{"tool": "get_edges", "args": {}}], registry="explain")
            for t in ts:
                q, truth = t["question"], t["explain_truth"]
                if t["template"] in ("property_value", "property_status"):
                    pid = q.split("the property ")[1].split(" ")[0]
                    p = next(p for p in explain_state["properties"] if p["id"] == pid)
                    self.assertEqual(p["value"] if t["template"] == "property_value" else p["status"], truth)
                elif t["template"] == "subject_count":
                    self.assertEqual(explain_state["counts"]["subjects"], truth)
                elif t["template"] in ("relationship_sign", "relationship_strength"):
                    (req,) = t["gate_require"]
                    e = next(e for e in edges if (e["from"], e["to"], e["proposition_id"]) ==
                             (req["from"], req["to"], req["id"]))
                    self.assertEqual(e["direction"] if t["template"] == "relationship_sign" else e["effective"], truth)
                elif t["template"] == "neighbour_max_r":
                    got = tools(sid, [{"tool": "get_candidates", "args": {"property": t["from"]}},
                                      {"tool": "get_candidates", "args": {"property": t["to"]}}])
                    rows = {c["candidate"]: c["abs_r"] for g in got for c in (g["candidates"] or [])
                            if c["candidate"] != t["candidate_id"]}
                    self.assertEqual(max(rows, key=rows.get), truth)
                checked += 1
        self.assertGreater(checked, 50)

    def test_harness_scores_through_the_gate(self):
        """Honest, tool-using answers (citations built from `labelgen tools` responses,
        the calls passed as the transcript) pass the real gate through the harness; the
        same answers without a transcript, a constant tool-free policy and fabrication
        do not."""
        review = next(t for t in self.tasks if t["task"] == "review" and t["undirected"])
        explains = [t for t in self.tasks if t["task"] == "explain"]
        positive = review["label"] == "causal" or review["label_reverse"] == "causal"
        end = review["from"] if review["label"] == "causal" else review["to"]
        sid = review["snapshot_id"]
        calls = [{"tool": "get_property", "args": {"property": p}} for p in (review["from"], review["to"])]
        props = [r["property"] for r in tools(sid, calls)]
        review_answer = {"analysis": "read both ends", "suggested_action": "confirm" if positive else "reject",
                         "from": end if positive else "",
                         "citations": [{"kind": "property", "id": p["id"], "value": p["value"]} for p in props]}
        preds = [{"item_id": review["id"], "model_id": "m", "technique": "t", "seed": 0, "tier": 2,
                  "answer": review_answer, "transcript": calls}]
        for t in explains:
            preds.append({"item_id": t["id"], "model_id": "m", "technique": "t", "seed": 0, "tier": 2,
                          **self.honest_explain(t)})
        tmp = tempfile.mkdtemp()
        try:
            ds_path = os.path.join(tmp, "tier2", "val.jsonl")
            os.makedirs(os.path.dirname(ds_path))
            with open(ds_path, "w", encoding="utf-8") as f:
                for t in [review] + explains:
                    f.write(json.dumps(t) + "\n")
            ds = H.load_dataset([ds_path])
            snaps = os.path.join(FIXTURE, "snapshots")
            gate = G.LabelgenGate(BIN)
            summary, items = H.evaluate(ds, preds, gate, snapshots=snaps)
            bad = [r["item_id"] for r in items if not (r["gate_passed"] and r["grounded_correct"])]
            self.assertEqual(bad, [], "honest tool-using answers that failed")
            g = summary["groups"][0]
            self.assertEqual(g["tier2_review"]["grounded_correct_rate"], 1.0)
            self.assertEqual(g["tier2_explain"]["grounded_correct_rate"], 1.0)
            # the same answers without their transcripts fail: the values are in the prompt
            bare = [{k: v for k, v in p.items() if k != "transcript"} for p in preds]
            _, items = H.evaluate(ds, bare, gate, snapshots=snaps)
            self.assertFalse(any(r["gate_passed"] for r in items))
            # unless the transcript rule is switched off
            _, items = H.evaluate(ds, bare, gate, snapshots=snaps, require_transcript=False)
            self.assertTrue(all(r["gate_passed"] for r in items))
            # a constant tool-free policy (cite a property by name, constant answers) fails everywhere
            const = [{"item_id": p["item_id"], "model_id": "c", "seed": 0, "tier": 2,
                      "answer": ({"analysis": "", "suggested_action": "reject",
                                  "citations": [{"kind": "property", "id": "cpu_utilization"}]}
                                 if p["item_id"] == review["id"] else
                                 {"answer": "", "value": 0, "citations": [{"kind": "property", "id": "cpu_utilization"}]})}
                     for p in preds]
            for rt in (True, False):
                _, items = H.evaluate(ds, const, gate, snapshots=snaps, require_transcript=rt)
                self.assertFalse(any(r["gate_passed"] for r in items))
            # a fabricated citation fails the gate, so the item is not grounded-correct
            fab = json.loads(json.dumps(preds))
            fab[1]["answer"]["citations"][0]["id"] = "no_such_property"
            _, items = H.evaluate(ds, fab, gate, snapshots=snaps)
            ex = next(r for r in items if r["item_id"] == fab[1]["item_id"])
            self.assertFalse(ex["gate_passed"])
            self.assertFalse(ex["grounded_correct"])
        finally:
            shutil.rmtree(tmp)

    @staticmethod
    def honest_explain(t: dict) -> dict:
        """An Explain answer a model reading the tools would give: the calls it makes,
        and citations copied from their responses."""
        sid, req = t["snapshot_id"], t["gate_require"]
        if t["template"] in ("relationship_sign", "relationship_strength"):
            (e,) = req
            calls = [{"tool": "get_edges", "args": {"from": e["from"], "to": e["to"]}, "registry": "explain"}]
            (edges,) = tools(sid, calls)
            edge = next(x for x in edges if x["proposition_id"] == e["id"])
            cite = {"kind": "edge", "id": e["id"], "from": e["from"], "to": e["to"], "confidence": edge["confidence"]}
            value = edge["direction"] if t["template"] == "relationship_sign" else edge["effective"]
            return {"answer": {"answer": "read", "value": value, "citations": [cite]}, "transcript": calls}
        calls = [{"tool": "get_state", "args": {"status": ""}, "registry": "explain"}]
        (state,) = tools(sid, calls)
        props = {p["id"]: p for p in state["properties"]}
        cites = [{"kind": "property", "id": r["id"], "value": props[r["id"]]["value"]} for r in req]
        if t["template"] == "property_value":
            value = props[req[0]["id"]]["value"]
        elif t["template"] == "property_status":
            value = props[req[0]["id"]]["status"]
        elif t["template"] == "subject_count":
            value = state["counts"]["subjects"]
            p = next(p for p in state["properties"] if p["status"] == "active" and p.get("value"))
            cites = [{"kind": "property", "id": p["id"], "value": p["value"]}]
        elif t["template"] == "neighbour_max_r":
            more = [{"tool": "get_candidates", "args": {"property": t["from"]}},
                    {"tool": "get_candidates", "args": {"property": t["to"]}}]
            got = tools(sid, more)
            rows = {c["candidate"]: c["abs_r"] for g in got for c in (g["candidates"] or [])
                    if c["candidate"] != t["candidate_id"]}
            value = max(rows, key=rows.get)
            calls = calls + more
        else:
            raise AssertionError(t["template"])
        return {"answer": {"answer": "read", "value": value, "citations": cites}, "transcript": calls}


class TestToolsBinary(unittest.TestCase):
    def test_schemas_and_protocol(self):
        proc = subprocess.run([BIN, "tools", "-schemas", "-registry", "explain"], capture_output=True, text=True)
        names = [s["function"]["name"] for s in json.loads(proc.stdout)]
        self.assertNotIn("get_cost", names)
        self.assertIn("explain_property", names)
        sid = sorted(os.listdir(os.path.join(FIXTURE, "snapshots")))[0][:-len(".json")]
        out = tools(sid, [{"tool": "get_state"}, {"tool": "get_property", "args": "{\"property\": \"nope\"}"},
                          {"tool": "get_graph", "registry": "explain"}])
        self.assertIn("properties", out[0])
        self.assertIn("error", out[1])
        self.assertIn("propositions", out[2])
        # the snapshot's study metadata is not in any answer
        snap = load_snapshot(sid)
        text = json.dumps(out)
        for secret in (snap["family"], snap["scenario"], snap["snapshot_id"]):
            self.assertNotIn(secret, text)


if __name__ == "__main__":
    unittest.main()
