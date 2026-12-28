"""Tests for tier2_tasks.py, on the real labelgen records and snapshots in
eval/testdata/labelgen (training families only). Standard library only."""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import os
import shutil
import sys
import tempfile
import unittest
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import split as S  # noqa: E402
import tier2_tasks as T  # noqa: E402

FIXTURE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "eval", "testdata", "labelgen")


def load_snap(sid: str) -> dict:
    with open(os.path.join(FIXTURE, "snapshots", sid + ".json"), encoding="utf-8") as f:
        return json.load(f)


class TestTier2Tasks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.out, cls.rep = T.build(FIXTURE, seed=0)
        cls.tasks = [t for sp in S.SPLITS for t in cls.out[sp]]
        cls.tier1 = [rec for rec, _ in S.read_dir(FIXTURE)["tier1"]]

    def test_one_review_task_per_labelled_tier1_record(self):
        reviews = [t for t in self.tasks if t["task"] == "review"]
        self.assertEqual(sorted(t["tier1_id"] for t in reviews), sorted(r["id"] for r in self.tier1))
        by_id = {r["id"]: r for r in self.tier1}
        for t in reviews:
            rec = by_id[t["tier1_id"]]
            self.assertEqual(t["id"], rec["id"] + "/review")
            self.assertEqual((t["tier"], t["registry"]), (2, "review"))
            for k, v in rec.items():
                if k != "id":
                    self.assertEqual(t[k], v, k)

    def test_ids_unique_and_fields(self):
        ids = [t["id"] for t in self.tasks]
        self.assertEqual(len(ids), len(set(ids)))
        for t in self.tasks:
            self.assertEqual(t["tier"], 2)
            for k in ("id", "candidate_id", "scenario", "family", "seed", "from", "to", "undirected", "label",
                      "tier0", "snapshot_id", "task", "registry"):
                self.assertIn(k, t, f"{t['id']} lacks {k}")
            if t["task"] == "explain":
                for k in ("question", "template", "explain_truth", "explain_tolerance", "answer_type", "anchor_id"):
                    self.assertIn(k, t)
                self.assertIn(t["registry"], ("review", "explain"))

    def test_every_template_appears(self):
        # A balanced template whose batch holds one answer class is dropped whole: the
        # fixture has no negative relationship and no quiet property.
        seen = {t["template"] for t in self.tasks if t["task"] == "explain"}
        gone = {tpl for tpl in T.BALANCED if tpl not in seen}
        self.assertEqual(seen | gone, set(T.TEMPLATES))
        for tpl in gone:
            self.assertIn(tpl, self.rep["balance_dropped"])

    def test_gate_require(self):
        for t in self.tasks:
            req = t["gate_require"]
            if t["task"] == "review" or t["template"] == "neighbour_max_r":
                self.assertEqual(req, [{"kind": "property", "id": t["from"]}, {"kind": "property", "id": t["to"]}])
            elif t["template"] in ("property_value", "property_status"):
                pid = t["question"].split("the property ")[1].split(" ")[0]
                self.assertEqual(req, [{"kind": "property", "id": pid}])
            elif t["template"] in ("relationship_sign", "relationship_strength"):
                (e,) = req
                self.assertEqual(e["kind"], "edge")
                for k in ("from", "to"):
                    self.assertIn(e[k], t["question"])
                # the label is named only when the ends do not say which relationship it is
                snap = load_snap(t["snapshot_id"])
                pair = [r for r in snap["relationships"] if r["status"] != "retired"
                        and {r["from"], r["to"]} == {e["from"], e["to"]}]
                self.assertEqual(f"(label {e['id']})" in t["question"] or f"carrying {e['id']}" in t["question"],
                                 len(pair) > 1, t["question"])
            else:
                self.assertEqual(req, [])

    def test_numeric_answer_is_standalone_in_question(self):
        def q(truth, text):
            return {"truth": truth, "question": text, "answer_type": "number"}
        self.assertFalse(T._answer_in_question(q(0, "pod:web-05 uses the value")))
        self.assertTrue(T._answer_in_question(q(0.5, "the answer is 0.5 in this question")))
        self.assertTrue(T._answer_in_question(q(0.5, "The value is 0.5.")))
        self.assertTrue(T._answer_in_question(q(0.5, "value 0.5, then continue")))
        self.assertFalse(T._answer_in_question(q(5, "pod:web-05 uses the value")))
        self.assertTrue(T._answer_in_question(q(12.25, "the fixed-decimal answer is 12.250")))
        self.assertFalse(T._answer_in_question(q(12.5, "identifier-112.5")))
        self.assertFalse(T._answer_in_question(q(12.5, "identifier-3.12.5")))

    def test_balance_table_and_check(self):
        table = self.rep["answer_balance"]
        self.assertEqual(set(table), {t["template"] for t in self.tasks if t["task"] == "explain"})
        for row in table.values():
            if row["n"] >= T.MIN_ITEMS_CHECKED:
                self.assertLessEqual(row["majority_share"], T.MAX_MAJORITY)
        bad = {"x": {"n": 50, "distinct": 2, "entropy_bits": 0.5, "majority_share": 0.9, "majority_answer": "+"}}
        with self.assertRaises(T.TaskError):
            T.check_balance(bad)
        T.check_balance(dict(bad, x=dict(bad["x"], n=T.MIN_ITEMS_CHECKED - 1)))  # too few to judge

    def test_balance_evens_out_classes(self):
        def ex(i, tpl, truth):
            return {"id": f"m{i}/{tpl}", "task": "explain", "template": tpl, "explain_truth": truth}
        tasks = ([ex(i, "relationship_sign", "+") for i in range(10)] + [ex(i, "relationship_sign", "-") for i in range(10, 13)]
                 + [ex(i, "property_status", "active") for i in range(5)]
                 + [ex(i, "property_status", s) for i, s in ((5, "stale"), (6, "unobservable"))]
                 + [ex(i, "subject_count", 3) for i in range(9)])
        kept, dropped = T.balance(tasks, 0)
        sign = Counter(t["explain_truth"] for t in kept if t["template"] == "relationship_sign")
        status = Counter(t["explain_truth"] for t in kept if t["template"] == "property_status")
        self.assertEqual(sign, {"+": 3, "-": 3})
        self.assertEqual(status, {"active": 2, "stale": 1, "unobservable": 1})
        self.assertEqual(dropped, {"relationship_sign": {"+": 7}, "property_status": {"active": 3}})
        self.assertEqual(sum(t["template"] == "subject_count" for t in kept), 9)  # not a balanced template
        self.assertEqual(T.balance(tasks, 0), (kept, dropped))  # deterministic
        one = [ex(i, "relationship_sign", "+") for i in range(4)]
        self.assertEqual(T.balance(one, 0)[0], [])  # a single class: dropped whole
        # common-class items sharing a cue with the rare class are kept first
        def sg(i, truth, label):
            return dict(ex(i, "relationship_sign", truth), gate_require=[{"kind": "edge", "id": label}])
        cued = [sg(i, "+", "P3") for i in range(6)] + [sg(6, "+", "association"), sg(7, "+", "association")] \
            + [sg(i, "-", "association") for i in range(8, 11)]
        kept, _ = T.balance(cued, 0)
        plus = [t["gate_require"][0]["id"] for t in kept if t["explain_truth"] == "+"]
        self.assertEqual(sorted(plus), ["P3", "association", "association"])

    def test_cap_and_ratio(self):
        out, rep = T.build(FIXTURE, seed=0, cap={"train": 20, "val": 30, "test": 0}, ratio=(1, 1))
        for sp, cap in (("train", 20), ("val", 30)):
            n_r = sum(t["task"] == "review" for t in out[sp])
            n_e = sum(t["task"] == "explain" for t in out[sp])
            self.assertLessEqual(n_r + n_e, cap)
            self.assertEqual(n_r, n_e, sp)
            self.assertEqual(rep["mix"][sp]["taken"], {"review": n_r, "explain": n_e})
            self.assertEqual(rep["mix"][sp]["ratio"], "1:1")
            # a capped split is a subset of the uncapped one
            self.assertLessEqual({t["id"] for t in out[sp]}, {t["id"] for t in self.out[sp]})
        out, rep = T.build(FIXTURE, seed=0, cap={"train": 30, "val": 30, "test": 0}, ratio=(2, 1))
        for sp in ("train", "val"):
            taken = rep["mix"][sp]["taken"]
            self.assertEqual(taken["review"], 2 * taken["explain"], (sp, rep["mix"][sp]))
        self.assertIsNone(self.rep["mix"])
        # explain items round-robin over templates: no template takes more than its share + 1
        out, _ = T.build(FIXTURE, seed=0, cap={"train": 16, "val": 16, "test": 0})
        ex = Counter(t["template"] for t in out["train"] if t["task"] == "explain")
        self.assertLessEqual(max(ex.values()) - min(ex.values()), 1, ex)
        with self.assertRaises(T.TaskError):
            T.parse_ratio("1:x")
        self.assertEqual(T.parse_ratio("3:1,1:1,2:1"),
                         {"train": (3, 1), "val": (1, 1), "test": (2, 1)})
        for bad in ("3:1,1:1", "3:1,1:1,2:1,1:1",
                    "3:1,1:1,0:0", "3:1,-1:1,2:1"):
            with self.assertRaises(T.TaskError):
                T.parse_ratio(bad)
        synthetic = ([{"id": f"r{i}", "task": "review"} for i in range(4000)]
                     + [{"id": f"e{i}", "task": "explain", "template": "subject_count"}
                        for i in range(2000)])
        _, mix = T.cap_split(synthetic, 5000, (3, 1), 0)
        self.assertEqual(mix["taken"], {"review": 3750, "explain": 1250})
        out, rep = T.build(FIXTURE, seed=0,
                           cap={"train": 5000, "val": 250, "test": 500},
                           ratio={"train": (3, 1), "val": (1, 1), "test": (2, 1)})
        mix = rep["mix"]
        self.assertEqual(rep["ratio"], {"train": "3:1", "val": "1:1", "test": "2:1"})
        if mix["train"]["short"] is False:
            self.assertEqual(mix["train"]["taken"], {"review": 3750, "explain": 1250})
        with self.assertRaises(T.TaskError):
            T.parse_cap("1,2")
        self.assertEqual(T.parse_cap("5000,250,500"), {"train": 5000, "val": 250, "test": 500})

    def test_truths_are_the_snapshot_values(self):
        for t in self.tasks:
            if t["task"] != "explain":
                continue
            snap, q = load_snap(t["snapshot_id"]), t["question"]
            props = {p["id"]: p for p in snap["state"]["properties"]}
            tpl, truth = t["template"], t["explain_truth"]
            if tpl == "property_value":
                pid = q.split("the property ")[1].split(" ")[0]
                self.assertEqual(truth, props[pid]["value"])
                self.assertEqual(props[pid]["status"], "active")
                self.assertEqual(t["explain_tolerance"], T.EPSILON)
            elif tpl == "property_status":
                pid = q.split("the property ")[1].split(" ")[0]
                self.assertEqual(truth, props[pid]["status"])
                self.assertNotEqual(truth, "retired")
            elif tpl in ("relationship_sign", "relationship_strength"):
                (e,) = t["gate_require"]
                rels = [r for r in snap["relationships"] if (r["from"], r["to"], r.get("label")) == (e["from"], e["to"], e["id"])]
                self.assertEqual(len(rels), 1, q)
                self.assertNotEqual(rels[0]["status"], "retired")
                want = ("+" if rels[0]["sign"] > 0 else "-") if tpl == "relationship_sign" else rels[0]["effective"]
                self.assertEqual(truth, want)
            elif tpl == "subject_count":
                self.assertEqual(truth, snap["state"]["counts"]["subjects"])
                self.assertEqual(t["explain_tolerance"], 0)
            elif tpl == "neighbour_max_r":
                ends = (t["from"], t["to"])
                rows = [c for c in snap["candidates"] if c["CandidateID"] != t["candidate_id"]
                        and (c["FromID"] in ends or c["ToID"] in ends)]
                best = max(rows, key=lambda c: c["MIScore"])
                self.assertEqual(truth, best["CandidateID"])
                self.assertEqual(t["registry"], "review")

    def test_question_does_not_give_the_answer(self):
        for t in self.tasks:
            if t["task"] != "explain":
                continue
            truth, q = t["explain_truth"], t["question"]
            if t["answer_type"] == "number":
                for d in range(2, 7):
                    self.assertNotIn(f"{truth:.{d}f}", q)
            elif t["template"] not in T.MULTIPLE_CHOICE and t["answer_type"] == "string":
                self.assertNotIn(truth, q)

    def test_split_follows_split_py(self):
        data = S.read_dir(FIXTURE)
        fam = {rec["scenario"]: rec["family"] for tier in S.TIERS for rec, _ in data[tier]}
        where = S.assign(fam, 0, 0.05)
        for sp in S.SPLITS:
            for t in self.out[sp]:
                self.assertEqual(where[t["scenario"]], sp, t["id"])
        # and matches the tier-1 split split.py itself writes
        split_out, _ = S.split(data, seed=0)
        t1 = {rec["scenario"]: sp for sp in S.SPLITS for rec, _ in split_out["tier1"][sp]}
        for sp in S.SPLITS:
            for t in self.out[sp]:
                self.assertEqual(t1[t["scenario"]], sp)

    def test_deterministic(self):
        out2, rep2 = T.build(FIXTURE, seed=0)
        self.assertEqual(json.dumps(self.out, sort_keys=True), json.dumps(out2, sort_keys=True))
        self.assertEqual(self.rep, rep2)

    def test_heldout_families_only_in_test(self):
        tmp = tempfile.mkdtemp()
        try:
            for d in ("tier1", "tier0"):
                os.makedirs(os.path.join(tmp, d))
            os.symlink(os.path.abspath(os.path.join(FIXTURE, "snapshots")), os.path.join(tmp, "snapshots"))
            # relabel churn as a held-out family; its scenarios must all land in test
            with open(os.path.join(FIXTURE, "tier1", "churn.jsonl"), encoding="utf-8") as f, \
                    open(os.path.join(tmp, "tier1", "saturation.jsonl"), "w", encoding="utf-8") as g:
                for line in f:
                    rec = json.loads(line)
                    rec["family"] = "saturation"
                    g.write(json.dumps(rec) + "\n")
            shutil.copy(os.path.join(FIXTURE, "tier1", "linear.jsonl"), os.path.join(tmp, "tier1", "linear.jsonl"))
            out, rep = T.build(tmp, seed=0)
            self.assertTrue(out["test"])
            self.assertTrue(all(t["family"] == "saturation" for t in out["test"]))
            for sp in ("train", "val"):
                self.assertFalse([t for t in out[sp] if t["family"] == "saturation"])
            self.assertEqual(rep["splits"]["test"]["review"], 7)
        finally:
            shutil.rmtree(tmp)

    def test_write_and_cli(self):
        tmp = tempfile.mkdtemp()
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(T.main(["--in", FIXTURE, "--out", tmp]), 0)
            n = 0
            for sp in S.SPLITS:
                with open(os.path.join(tmp, "tier2", f"{sp}.jsonl"), encoding="utf-8") as f:
                    lines = [json.loads(line) for line in f]
                self.assertEqual(lines, json.loads(json.dumps(self.out[sp])))
                n += len(lines)
            self.assertEqual(n, len(self.tasks))
            self.assertTrue(os.path.isfile(os.path.join(tmp, "tier2", "tier2.json")))
        finally:
            shutil.rmtree(tmp)

    def test_simulated_output_unchanged(self):
        # The files main() writes for the fixture, byte for byte, as origin/main d0a89a5 wrote
        # them before explain_tasks took anchor_fields (realset/tier2_real.py reuses it). A
        # deliberate template change updates these; realset/tier2_real.py's pinned real file
        # depends on the same code.
        want = {"train": "654a28a1c2fede4c21702142183f878b8028705ff1c4beb2760e42d75ff8fba1",
                "val": "63c5c220aa4a3050634e621e2bddd5209794c08da01fd3d9367d9b7bccf7c957",
                "test": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"}
        tmp = tempfile.mkdtemp()
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(T.main(["--in", FIXTURE, "--out", tmp]), 0)
            for sp, digest in want.items():
                with open(os.path.join(tmp, "tier2", f"{sp}.jsonl"), "rb") as f:
                    self.assertEqual(hashlib.sha256(f.read()).hexdigest(), digest, sp)
        finally:
            shutil.rmtree(tmp)

    def test_missing_snapshot_is_an_error(self):
        tmp = tempfile.mkdtemp()
        try:
            shutil.copytree(os.path.join(FIXTURE, "tier1"), os.path.join(tmp, "tier1"))
            os.makedirs(os.path.join(tmp, "snapshots"))
            with self.assertRaises(T.TaskError):
                T.build(tmp)
        finally:
            shutil.rmtree(tmp)


if __name__ == "__main__":
    unittest.main()
