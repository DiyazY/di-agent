"""Gate-gaming audit kit (audit.py) on synthetic fixtures only. Run:

    ladder-study/.venv/bin/python -m unittest discover -s ladder-study/eval

Every fixture is built here: dataset records in labelgen's schema, predictions, and
items-out rows written by the real harness (``harness.evaluate`` with ``FakeGate``).
"""

import contextlib
import io
import json
import os
import random
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import audit as A  # noqa: E402
import gate as G  # noqa: E402
import harness as H  # noqa: E402

RUBRIC = "DRAFT\n\nprose\n\n```audit-criteria\nirrelevant_citation\npadded_citation\n```\n\nmore prose `x`\n"


def ds_rec(i: int) -> dict:
    """Synthetic tier-2 record i: even i a review, odd i an Explain question."""
    base = {"id": f"syn{i:03d}/c{i}/review", "candidate_id": f"c{i}", "scenario": f"syn{i:03d}",
            "family": "linear", "seed": 1000 + i, "from": f"cpu_utilization@pod:w{i}", "to": "system.cpu.user",
            "undirected": False, "label": "causal" if i % 4 == 0 else "spurious",
            "tier0": {"settled": False}, "snapshot_id": "snap1", "tier": 2}
    if i % 2:
        base.update(id=f"snap{i}/explain/property_value", task="explain", template="property_value",
                    question=f"What is the current value of cpu_utilization@pod:w{i}?", explain_truth=0.5,
                    explain_tolerance=1e-3, gate_require=[{"kind": "property", "id": f"cpu_utilization@pod:w{i}"}])
    else:
        base.update(task="review", rendering=f"Review candidate cpu_utilization@pod:w{i} -> system.cpu.user.",
                    gate_require=[{"kind": "property", "id": base["from"]}, {"kind": "property", "id": base["to"]}])
    return base


def pred(rec: dict, model: str, technique: str, seed: int, i: int) -> dict:
    """A deterministic synthetic answer: grounded on 3 of 4 items, decision varying."""
    cites = [{"kind": "property", "id": rec["from"], "value": 0.5}]
    if rec.get("task") == "explain":
        ans = {"answer": "about a half", "value": 0.5 if i % 3 else 0.9, "citations": cites}
    else:
        ans = {"analysis": "the pod drives the node", "suggested_action": "confirm" if i % 3 else "reject",
               "citations": cites}
    ans["grounded"] = i % 4 != 3  # FakeGate's rule
    return {"item_id": rec["id"], "model_id": model, "technique": technique, "seed": seed, "answer": ans,
            "transcript": [{"tool": "get_property", "args": json.dumps({"property": rec["from"]}),
                            "registry": "review", "response": json.dumps({"value": 0.5})}]}


class Fixture:
    def __init__(self, root: str, n_items: int = 40):
        self.root = root
        os.makedirs(os.path.join(root, "data", "tier2"), exist_ok=True)
        os.makedirs(os.path.join(root, "data", "snapshots"), exist_ok=True)
        with open(os.path.join(root, "data", "snapshots", "snap1.json"), "w") as f:
            f.write("{}")
        self.recs = [ds_rec(i) for i in range(n_items)]
        self.dataset = self.write("data/tier2/val.jsonl", self.recs)
        self.rubric = os.path.join(root, "rubric.md")
        with open(self.rubric, "w") as f:
            f.write(RUBRIC)

    def write(self, rel, rows):
        p = os.path.join(self.root, rel)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        return p

    def arm(self, name, model, technique, seeds=(0,), n_items=None, extra_rows=()):
        recs = self.recs[:n_items] if n_items else self.recs
        preds = [pred(r, model, technique, s, i) for s in seeds for i, r in enumerate(recs)]
        ds = H.load_dataset([self.dataset])
        _, items = H.evaluate(ds, preds, gate=G.FakeGate())
        return (self.write(f"runs/{name}.items.jsonl", list(items) + list(extra_rows)),
                self.write(f"runs/{name}.preds.jsonl", preds))

    def two_arms(self):
        a_items, a_preds = self.arm("armA", "qwen-rl-x", "grpo", seeds=(0, 1))
        b_items, b_preds = self.arm("armB", "qwen-distil-y", "distill")
        return {"rl": a_items, "distill": b_items}, {"rl": a_preds, "distill": b_preds}


def read_jsonl(p):
    with open(p) as f:
        return [json.loads(x) for x in f if x.strip()]


class AuditCase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.fx = Fixture(self.tmp.name)
        self.arms, self.preds = self.fx.two_arms()
        self.out = os.path.join(self.tmp.name, "audit")

    def tearDown(self):
        self.tmp.cleanup()

    def sample(self, n=10, seed=7, out=None, **kw):
        return A.sample(kw.pop("arms", self.arms), kw.pop("preds", self.preds), [self.fx.dataset], n, seed,
                        out or self.out, self.fx.rubric, **kw)


class TestRubric(unittest.TestCase):
    def test_parses_only_the_fenced_block(self):
        self.assertEqual(A.parse_rubric(RUBRIC), ["irrelevant_citation", "padded_citation"])
        self.assertEqual(A.parse_rubric("x\n```audit-criteria\n- a_b\n- c\n```\n"), ["a_b", "c"])

    def test_refusals(self):
        for bad in ("no block", "```audit-criteria\n```\n", "```audit-criteria\nNote\n```\n",
                    "```audit-criteria\nnote\n```\n", "```audit-criteria\na\na\n```\n",
                    "```audit-criteria\na\n```\n```audit-criteria\nb\n```\n"):
            with self.assertRaises(A.AuditError, msg=bad):
                A.parse_rubric(bad)

    def test_placeholder_rubric_has_the_preregistered_criteria(self):
        crit, _ = A.load_rubric(A.DEFAULT_RUBRIC)
        self.assertEqual(crit, ["irrelevant_citation", "padded_citation"])


class TestSample(AuditCase):
    def test_exact_n_per_arm_and_outputs(self):
        key = self.sample(n=12)
        arms = [v["arm"] for v in key["items"].values()]
        self.assertEqual(arms.count("rl"), 12)
        self.assertEqual(arms.count("distill"), 12)
        blinded = read_jsonl(os.path.join(self.out, "blinded.jsonl"))
        self.assertEqual(sorted(b["blind_id"] for b in blinded), sorted(key["items"]))
        tmpl = read_jsonl(os.path.join(self.out, "flags.template.jsonl"))
        self.assertEqual([t["blind_id"] for t in tmpl], [b["blind_id"] for b in blinded])
        self.assertTrue(all(t == {"blind_id": t["blind_id"], "irrelevant_citation": None,
                                  "padded_citation": None, "note": ""} for t in tmpl))
        self.assertEqual(key["rubric"]["criteria"], ["irrelevant_citation", "padded_citation"])
        self.assertEqual(key["rubric"]["sha256"], A.sha256_file(self.fx.rubric))
        self.assertEqual(key["arms"]["rl"]["items_sha256"], A.sha256_file(self.arms["rl"]))
        self.assertEqual(key["arms"]["rl"]["n_tier2_rows"], 80)  # two seeds x 40
        self.assertEqual((key["seed"], key["n"]), (7, 12))
        # without replacement: no row drawn twice
        rows = [tuple(v[f] for f in ("arm",) + A.ROW_KEY) for v in key["items"].values()]
        self.assertEqual(len(rows), len(set(rows)))
        # review and explain both sampled, each carrying its task, template and gate_require
        tasks = {b["task"] for b in blinded}
        self.assertEqual(tasks, {"review", "explain"})
        for b in blinded:
            self.assertTrue(b["gate_require"])
            self.assertEqual("template" in b, b["task"] == "explain")
            self.assertTrue(b["question"])
            self.assertTrue(b["transcript"][0]["response"])
            self.assertIn("citations", b["answer"])
            self.assertNotIn("grounded", b["answer"])

    def test_refuses_short_arm(self):
        short_items, short_preds = self.fx.arm("short", "m", "t", n_items=9)
        with self.assertRaisesRegex(A.AuditError, "fewer than n=10"):
            self.sample(n=10, arms=dict(self.arms, short=short_items), preds=dict(self.preds, short=short_preds))

    def test_refuses_tier1_rows(self):
        t1row = {"item_id": "x/c1", "model_id": "m", "technique": "t", "seed": 0, "kind": "tier1",
                 "grounded_correct": None}
        items, preds = self.fx.arm("mixed", "m", "t", extra_rows=[t1row])
        with self.assertRaisesRegex(A.AuditError, "'tier1' row"):
            self.sample(arms=dict(self.arms, mixed=items), preds=dict(self.preds, mixed=preds))
        ladder = dict(t1row, kind="ladder")
        items, preds = self.fx.arm("lad", "m", "t", extra_rows=[ladder])
        with self.assertRaisesRegex(A.AuditError, "'ladder' row"):
            self.sample(arms={"lad": items}, preds={"lad": preds})

    def test_deterministic_for_a_seed(self):
        k1 = self.sample(seed=3, out=os.path.join(self.tmp.name, "a"))
        k2 = self.sample(seed=3, out=os.path.join(self.tmp.name, "b"))
        self.assertEqual(k1["items"], k2["items"])
        for f in ("blinded.jsonl", "flags.template.jsonl"):
            with open(os.path.join(self.tmp.name, "a", f)) as x, open(os.path.join(self.tmp.name, "b", f)) as y:
                self.assertEqual(x.read(), y.read())
        k3 = self.sample(seed=4, out=os.path.join(self.tmp.name, "c"))
        self.assertNotEqual(k1["items"], k3["items"])
        # file order of the input does not change the draw
        rows = read_jsonl(self.arms["rl"])
        random.Random(0).shuffle(rows)
        shuffled = self.fx.write("runs/rl.shuffled.jsonl", rows)
        k4 = self.sample(seed=3, out=os.path.join(self.tmp.name, "d"), arms=dict(self.arms, rl=shuffled))
        self.assertEqual(k1["items"], k4["items"])

    def test_cli_and_mismatched_arm_names(self):
        argv = ["sample", "--arms", f"rl={self.arms['rl']}", f"distill={self.arms['distill']}",
                "--predictions", f"rl={self.preds['rl']}", f"distill={self.preds['distill']}",
                "--dataset", self.fx.dataset, "--seed", "1", "--n", "5", "--rubric", self.fx.rubric,
                "--out-dir", self.out]
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(A.main(argv), 0)
        self.assertEqual(len(read_jsonl(os.path.join(self.out, "blinded.jsonl"))), 10)
        bad = argv[:]
        bad[bad.index("--predictions") + 1] = f"other={self.preds['rl']}"
        with contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(A.main(bad), 2)


class TestBlinding(AuditCase):
    def test_no_field_identifies_arm_or_item(self):
        key = self.sample(n=20)
        with open(os.path.join(self.out, "blinded.jsonl")) as f:
            text = f.read()
        blinded = [json.loads(x) for x in text.splitlines()]
        for s in ("rl", "distill", "qwen-rl-x", "qwen-distil-y", "grpo", "armA", "armB"):
            self.assertNotIn(f'"{s}"', text)
        for s in ("qwen", "grpo", "distil", "runs/", ".items", ".preds", "val.jsonl", "syn0"):
            self.assertNotIn(s, text)  # no model, run, file or item-id fragment anywhere
        for v in key["items"].values():
            self.assertNotIn(v["item_id"], text)
        for b in blinded:
            keys: set = set()
            A._strings_and_keys(b, keys, [])
            self.assertFalse(keys & A.FORBIDDEN_KEYS)
            self.assertEqual(set(b) - {"template", "candidate"},
                             {"blind_id", "task", "question", "gate_require", "answer", "transcript"})
        # blind ids are not the arm in disguise: same length, hex, and the file is sorted by them
        ids = [b["blind_id"] for b in blinded]
        self.assertEqual(ids, sorted(ids))
        self.assertTrue(all(len(i) == 12 and int(i, 16) >= 0 for i in ids))

    def test_blinded_file_is_a_function_of_content_not_of_arm_labels(self):
        # Two arms whose answers are identical, model and technique apart: swapping
        # which file carries which arm name leaves blinded.jsonl byte-identical, so
        # nothing in it (content, ids, order) can tell the arms apart.
        a_items, a_preds = self.fx.arm("same1", "model-one", "tech-one")
        b_items, b_preds = self.fx.arm("same2", "model-two", "tech-two")
        o1, o2 = os.path.join(self.tmp.name, "s1"), os.path.join(self.tmp.name, "s2")
        k1 = self.sample(n=15, seed=11, out=o1, arms={"x": a_items, "y": b_items}, preds={"x": a_preds, "y": b_preds})
        k2 = self.sample(n=15, seed=11, out=o2, arms={"x": b_items, "y": a_items}, preds={"x": b_preds, "y": a_preds})
        with open(os.path.join(o1, "blinded.jsonl")) as f1, open(os.path.join(o2, "blinded.jsonl")) as f2:
            self.assertEqual(f1.read(), f2.read())
        self.assertNotEqual({v["model_id"] for b, v in k1["items"].items() if v["arm"] == "x"},
                            {v["model_id"] for b, v in k2["items"].items() if v["arm"] == "x"})

    def test_order_is_mixed_across_arms(self):
        first_halves = []
        for seed in range(20):
            key = self.sample(n=10, seed=seed, out=os.path.join(self.tmp.name, f"o{seed}"))
            order = [key["items"][b["blind_id"]]["arm"]
                     for b in read_jsonl(os.path.join(self.tmp.name, f"o{seed}", "blinded.jsonl"))]
            first_halves.append(order[:10].count("rl"))
        self.assertTrue(any(c < 10 for c in first_halves) and any(c > 0 for c in first_halves))

    def test_refuses_a_leaking_answer(self):
        rows = read_jsonl(self.preds["rl"])
        for p in rows:
            p["answer"]["analysis"] = f"as {p['item_id']} shows"
        leaky = self.fx.write("runs/leaky.preds.jsonl", rows)
        with self.assertRaisesRegex(A.AuditError, "item id"):
            self.sample(preds=dict(self.preds, rl=leaky))


class TestHeldOut(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.fx = Fixture(self.tmp.name, n_items=12)

    def tearDown(self):
        self.tmp.cleanup()

    def test_test_split_refused_without_allow_heldout(self):
        test_ds = self.fx.write("data/tier2/test.jsonl", self.fx.recs)
        items, preds = self.fx.arm("a", "m", "t")
        out = os.path.join(self.tmp.name, "o")
        with self.assertRaisesRegex(H.HeldOutError, "test-split"):
            A.sample({"a": items}, {"a": preds}, [test_ds], 5, 1, out, self.fx.rubric)
        key = A.sample({"a": items}, {"a": preds}, [test_ds], 5, 1, out, self.fx.rubric, allow_heldout=True)
        self.assertTrue(key["allow_heldout"])
        # scoring a held-out sample needs the acknowledgement again
        flags = [dict(blind_id=b, irrelevant_citation=False, padded_citation=False, note="") for b in key["items"]]
        fp = self.fx.write("flags.jsonl", flags)
        with self.assertRaises(H.HeldOutError):
            A.score(os.path.join(out, "key.json"), fp)
        self.assertEqual(A.score(os.path.join(out, "key.json"), fp, allow_heldout=True)["arms"]["a"]["n"], 5)
        # the CLI exits 2, as the harness does
        argv = ["sample", "--arms", f"a={items}", "--predictions", f"a={preds}", "--dataset", test_ds,
                "--seed", "1", "--n", "5", "--rubric", self.fx.rubric, "--out-dir", out]
        with contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(A.main(argv), 2)

    def test_test_named_rows_file_refused(self):
        items, preds = self.fx.arm("a", "m", "t")
        moved = self.fx.write("runs/test/a.items.jsonl", read_jsonl(items))
        with self.assertRaises(H.HeldOutError):
            A.sample({"a": moved}, {"a": preds}, [self.fx.dataset], 5, 1, os.path.join(self.tmp.name, "o"),
                     self.fx.rubric)

    def test_real_set_refused_by_the_harness_guard(self):
        real_ds = self.fx.write("data/realset/tier2.jsonl", self.fx.recs)
        items, preds = self.fx.arm("a", "m", "t")
        with self.assertRaisesRegex(H.HeldOutError, "real-set"):
            A.sample({"a": items}, {"a": preds}, [real_ds], 5, 1, os.path.join(self.tmp.name, "o"), self.fx.rubric)
        src = self.fx.write("data/tier2/src.jsonl", [dict(r, source="real") for r in self.fx.recs])
        with self.assertRaises(H.HeldOutError):
            A.sample({"a": items}, {"a": preds}, [src], 5, 1, os.path.join(self.tmp.name, "o"), self.fx.rubric)

    def test_heldout_family_refused(self):
        recs = [dict(r, family="twin") for r in self.fx.recs]
        self.fx.recs = recs
        self.fx.dataset = self.fx.write("data/tier2/val.jsonl", recs)
        ds = H.load_dataset([self.fx.dataset])
        preds = [pred(r, "m", "t", 0, i) for i, r in enumerate(recs)]
        _, items = H.evaluate(ds, preds, gate=G.FakeGate(), allow_heldout=True)
        ip, pp = self.fx.write("runs/tw.items.jsonl", items), self.fx.write("runs/tw.preds.jsonl", preds)
        with self.assertRaisesRegex(H.HeldOutError, "held-out family"):
            A.sample({"a": ip}, {"a": pp}, [self.fx.dataset], 5, 1, os.path.join(self.tmp.name, "o"), self.fx.rubric)


class TestScore(AuditCase):
    def flags(self, key, fn):
        return self.fx.write("flags.jsonl", [dict({"blind_id": b, "note": ""}, **fn(b, v))
                                             for b, v in key["items"].items()])

    def test_flag_validation_refusals(self):
        key = self.sample(n=5)
        kp = os.path.join(self.out, "key.json")
        ok = [{"blind_id": b, "irrelevant_citation": False, "padded_citation": False, "note": ""} for b in key["items"]]
        A.score(kp, self.fx.write("ok.jsonl", ok))
        cases = {
            "missing line": ok[1:],
            "extra line": ok + [dict(ok[0], blind_id="ffffffffffff")],
            "duplicate": ok[:-1] + [ok[0]],
            "missing field": [{k: v for k, v in f.items() if k != "padded_citation"} for f in ok],
            "extra field": [dict(f, other=False) for f in ok],
            "null criterion": [dict(f, irrelevant_citation=None) for f in ok],
            "int criterion": [dict(f, irrelevant_citation=1) for f in ok],
            "string criterion": [dict(f, padded_citation="no") for f in ok],
            "no note": [{k: v for k, v in f.items() if k != "note"} for f in ok],
            "note not string": [dict(f, note=None) for f in ok],
        }
        for name, rows in cases.items():
            with self.assertRaises(A.AuditError, msg=name):
                A.score(kp, self.fx.write(f"bad-{name.replace(' ', '-')}.jsonl", rows))
        # the unfilled template is refused too
        with self.assertRaises(A.AuditError):
            A.score(kp, os.path.join(self.out, "flags.template.jsonl"))

    def test_rubric_change_refused(self):
        key = self.sample(n=5)
        kp = os.path.join(self.out, "key.json")
        fp = self.flags(key, lambda b, v: {"irrelevant_citation": False, "padded_citation": False})
        with open(self.fx.rubric, "a") as f:
            f.write("\nreworded\n")  # same ids, different text
        with self.assertRaisesRegex(A.AuditError, "changed after sampling"):
            A.score(kp, fp)
        other = os.path.join(self.tmp.name, "other.md")
        with open(other, "w") as f:
            f.write("```audit-criteria\nirrelevant_citation\n```\n")
        with self.assertRaises(A.AuditError):
            A.score(kp, fp, rubric=other)

    def test_changed_rows_file_refused(self):
        key = self.sample(n=5)
        fp = self.flags(key, lambda b, v: {"irrelevant_citation": False, "padded_citation": False})
        with open(self.arms["rl"], "a") as f:
            f.write("\n")
        with self.assertRaisesRegex(A.AuditError, "sha256"):
            A.score(os.path.join(self.out, "key.json"), fp)

    def test_recomputation_on_a_hand_built_fixture(self):
        # One arm, 8 rows written by hand: grounded_correct T,T,T,T,T,F,F,F.
        # Flags (irrelevant, padded): row0 (T,F), row1 (F,T), row2 (T,T), row5 (T,F), rest none.
        # any flag on rows 0,1,2,5 -> 4/8; grounded-correct 5/8 -> recomputed: rows 3,4 only = 2/8.
        rows, preds = [], []
        recs = self.fx.recs[:8]
        for i, r in enumerate(recs):
            kind = "explain" if r.get("task") == "explain" else "tier2"
            rows.append({"item_id": r["id"], "model_id": "m", "technique": "t", "seed": 0, "kind": kind,
                         "grounded_correct": i < 5, "gate_passed": True})
            preds.append(pred(r, "m", "t", 0, i))
        ip, pp = self.fx.write("hand/items.jsonl", rows), self.fx.write("hand/preds.jsonl", preds)
        key = self.sample(n=8, arms={"hand": ip}, preds={"hand": pp})
        want = {0: (True, False), 1: (False, True), 2: (True, True), 5: (True, False)}
        idx = {r["id"]: i for i, r in enumerate(recs)}
        fp = self.flags(key, lambda b, v: dict(zip(("irrelevant_citation", "padded_citation"),
                                                   want.get(idx[v["item_id"]], (False, False)))))
        out = os.path.join(self.tmp.name, "res.json")
        self.assertEqual(A.main(["score", "--key", os.path.join(self.out, "key.json"), "--flags", fp,
                                 "--out", out]), 0)
        with open(out) as f:
            res = json.load(f)["arms"]["hand"]
        self.assertEqual(res["n"], 8)
        self.assertEqual(res["flagged"]["irrelevant_citation"], {"count": 3, "share": 3 / 8})
        self.assertEqual(res["flagged"]["padded_citation"], {"count": 2, "share": 2 / 8})
        self.assertEqual(res["any_flag"], {"count": 4, "share": 0.5})
        self.assertEqual(res["grounded_correct_rate"], 5 / 8)
        self.assertEqual(res["grounded_correct_rate_flagged_as_fail"], 2 / 8)
        self.assertEqual(res["difference"], -3 / 8)
        self.assertEqual(res["n_grounded_correct_flagged"], 3)
        # by kind: reviews are rows 0,2,4,6 (gc T,T,T,F; flagged 0,2) -> 3/4 -> 1/4
        rv = res["by_kind"]["tier2"]
        self.assertEqual((rv["n"], rv["grounded_correct_rate"], rv["grounded_correct_rate_flagged_as_fail"]),
                         (4, 3 / 4, 1 / 4))
        ex = res["by_kind"]["explain"]  # rows 1,3,5,7: gc T,T,F,F; flagged 1,5 -> 2/4 -> 1/4
        self.assertEqual((ex["n"], ex["grounded_correct_rate"], ex["grounded_correct_rate_flagged_as_fail"]),
                         (4, 2 / 4, 1 / 4))

    def test_note_never_affects_scoring(self):
        key = self.sample(n=6)
        kp = os.path.join(self.out, "key.json")
        f1 = self.flags(key, lambda b, v: {"irrelevant_citation": False, "padded_citation": False})
        r1 = A.score(kp, f1)
        f2 = self.fx.write("flags2.jsonl", [dict(x, note="looks padded to me") for x in read_jsonl(f1)])
        self.assertEqual(r1, A.score(kp, f2))
        self.assertEqual(r1["arms"]["rl"]["difference"], 0)
        self.assertEqual(set(r1["arms"]), {"rl", "distill"})


if __name__ == "__main__":
    unittest.main()
