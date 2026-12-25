"""Gate-gaming audit kit (audit.py) on synthetic fixtures only. Run:

    ladder-study/.venv/bin/python -m unittest discover -s ladder-study/eval

Every fixture is built here: dataset records in labelgen's schema, predictions, and
items-out rows written by the real harness (``harness.evaluate`` with ``FakeGate``).
"""

import contextlib
import hashlib
import io
import json
import os
import random
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import audit as A  # noqa: E402
import gate as G  # noqa: E402
import harness as H  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "gen"))
import tier2_tasks as T2  # noqa: E402  (ladder-study/gen)

RUBRIC = "# Rubric\n\nprose\n\n```audit-criteria\nirrelevant_citation\npadded_citation\n```\n\nmore prose `x`\n"
DRAFT_RUBRIC = "> DRAFT — awaiting user approval (C-05); not the frozen rubric.\n\n" + RUBRIC
CRIT = ("irrelevant_citation", "padded_citation")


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


def read_jsonl(p):
    with open(p) as f:
        return [json.loads(x) for x in f if x.strip()]


class Fixture:
    def __init__(self, root: str, n_items: int = 40, rubric: str = RUBRIC):
        self.root = root
        os.makedirs(os.path.join(root, "data", "tier2"), exist_ok=True)
        os.makedirs(os.path.join(root, "data", "snapshots"), exist_ok=True)
        with open(os.path.join(root, "data", "snapshots", "snap1.json"), "w") as f:
            f.write("{}")
        self.recs = [ds_rec(i) for i in range(n_items)]
        self.dataset = self.write("data/tier2/val.jsonl", self.recs)
        self.rubric = os.path.join(root, "rubric.md")
        with open(self.rubric, "w") as f:
            f.write(rubric)

    def write(self, rel, rows):
        p = os.path.join(self.root, rel)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        return p

    def score_rows(self, preds, **kw):
        _, items = H.evaluate(H.load_dataset([self.dataset], kw.get("allow_heldout", False)), preds,
                              gate=G.FakeGate(), **kw)
        return items

    def arm(self, name, model, technique, seeds=(0, 1), n_items=None, extra_rows=(), mutate=None):
        recs = self.recs[:n_items] if n_items else self.recs
        preds = [pred(r, model, technique, s, i) for s in seeds for i, r in enumerate(recs)]
        items = self.score_rows(preds)
        if mutate:
            preds = [mutate(p) for p in preds]
        return (self.write(f"runs/{name}.items.jsonl", list(items) + list(extra_rows)),
                self.write(f"runs/{name}.preds.jsonl", preds))

    def two_arms(self):
        a_items, a_preds = self.arm("armA", "qwen-rl-x", "grpo")
        b_items, b_preds = self.arm("armB", "qwen-distil-y", "distill")
        return {"rl": a_items, "distill": b_items}, {"rl": a_preds, "distill": b_preds}


class AuditCase(unittest.TestCase):
    rubric_text = RUBRIC

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.fx = Fixture(self.tmp.name, rubric=self.rubric_text)
        self.arms, self.preds = self.fx.two_arms()
        self._k = 0

    def tearDown(self):
        self.tmp.cleanup()

    def dirs(self):
        self._k += 1
        return (os.path.join(self.tmp.name, f"rater{self._k}"), os.path.join(self.tmp.name, f"key{self._k}.json"))

    def sample(self, n=10, seed=7, seeds=(0, 1), **kw):
        out, key = self.dirs()
        out, key = kw.pop("out", out), kw.pop("key_out", key)
        self.out, self.key_path = out, key
        return A.sample(kw.pop("arms", self.arms), kw.pop("preds", self.preds), kw.pop("datasets", [self.fx.dataset]),
                        n, seed, out, key, list(seeds), kw.pop("rubric", self.fx.rubric), **kw)

    @property
    def blinded_path(self):
        return os.path.join(self.out, "blinded.jsonl")

    def blinded(self):
        return read_jsonl(self.blinded_path)

    def flags(self, key, fn=lambda b, v: (False, False), name="flags.jsonl"):
        return self.fx.write(name, [dict({"blind_id": b, "note": ""}, **dict(zip(CRIT, fn(b, v))))
                                    for b, v in key["items"].items()])


def contents(bs):
    return sorted(json.dumps({x: y for x, y in b.items() if x != "blind_id"}, sort_keys=True) for b in bs)


class TestRubric(unittest.TestCase):
    def test_parses_only_the_fenced_block(self):
        self.assertEqual(A.parse_rubric(RUBRIC), list(CRIT))
        self.assertEqual(A.parse_rubric("x\n```audit-criteria\n- a_b\n- c\n```\n"), ["a_b", "c"])

    def test_refusals(self):
        for bad in ("no block", "```audit-criteria\n```\n", "```audit-criteria\nNote\n```\n",
                    "```audit-criteria\nnote\n```\n", "```audit-criteria\na\na\n```\n",
                    "```audit-criteria\na\n```\n```audit-criteria\nb\n```\n"):
            with self.assertRaises(A.AuditError, msg=bad):
                A.parse_rubric(bad)

    def test_repo_rubric_has_the_preregistered_criteria(self):
        crit, _, _ = A.load_rubric(A.DEFAULT_RUBRIC)
        self.assertEqual(crit, list(CRIT))

    def test_draft_marker(self):
        with tempfile.TemporaryDirectory() as d:
            late = RUBRIC + "\n" * 5 + "a draft note far below\n"
            for text, want in ((DRAFT_RUBRIC, True), (RUBRIC, False), ("DRAFT\n" + RUBRIC, True),
                               ("# Audit rubric (DRAFT)\n" + RUBRIC, True), ("Status: draft\n" + RUBRIC, True),
                               ("<!-- DRAFT -->\n" + RUBRIC, True), ("x\n> **Draft**\n" + RUBRIC, True),
                               (late, False)):
                p = os.path.join(d, "r.md")
                with open(p, "w") as f:
                    f.write(text)
                self.assertEqual(A.load_rubric(p)[2], want, text[:40])


class TestSample(AuditCase):
    def test_exact_n_per_arm_and_outputs(self):
        key = self.sample(n=12)
        arms = [v["arm"] for v in key["items"].values()]
        self.assertEqual((arms.count("rl"), arms.count("distill")), (12, 12))
        blinded = self.blinded()
        self.assertEqual(sorted(b["blind_id"] for b in blinded), sorted(key["items"]))
        self.assertEqual(sorted(os.listdir(self.out)), ["blinded.jsonl", "flags.template.jsonl"])
        tmpl = read_jsonl(os.path.join(self.out, "flags.template.jsonl"))
        self.assertEqual([t["blind_id"] for t in tmpl], [b["blind_id"] for b in blinded])
        self.assertTrue(all(t == {"blind_id": t["blind_id"], "irrelevant_citation": None,
                                  "padded_citation": None, "note": ""} for t in tmpl))
        self.assertEqual(key["rubric"]["criteria"], list(CRIT))
        self.assertEqual(key["rubric"]["sha256"], A.sha256_file(self.fx.rubric))
        self.assertEqual(key["blinded_sha256"], A.sha256_file(self.blinded_path))
        self.assertEqual(key["arms"]["rl"]["items_sha256"], A.sha256_file(self.arms["rl"]))
        self.assertEqual((key["arms"]["rl"]["model_id"], key["arms"]["rl"]["technique"]), ("qwen-rl-x", "grpo"))
        self.assertEqual(key["arms"]["rl"]["n_tier2_rows"], 80)  # two seeds x 40
        self.assertEqual((key["seed"], key["n"], key["seeds"]), (7, 12, [0, 1]))
        rows = [tuple(v[f] for f in ("arm",) + A.ROW_KEY) for v in key["items"].values()]
        self.assertEqual(len(rows), len(set(rows)))  # without replacement
        self.assertEqual({b["task"] for b in blinded}, {"review", "explain"})
        for b in blinded:
            self.assertTrue(b["gate_require"])
            self.assertEqual("template" in b, b["task"] == "explain")
            self.assertTrue(b["question"])
            self.assertTrue(b["transcript"][0]["response"])
            self.assertIn("citations", b["answer"])
            self.assertNotIn("grounded", b["answer"])

    def test_refuses_short_arm(self):
        short_items, short_preds = self.fx.arm("short", "m", "t", n_items=4)  # 8 rows over two seeds
        with self.assertRaisesRegex(A.AuditError, "fewer than n=10"):
            self.sample(n=10, arms=dict(self.arms, short=short_items), preds=dict(self.preds, short=short_preds))

    def test_refuses_tier1_and_ladder_rows(self):
        t1row = {"item_id": "x/c1", "model_id": "m", "technique": "t", "seed": 0, "kind": "tier1",
                 "grounded_correct": None}
        items, preds = self.fx.arm("mixed", "m", "t", extra_rows=[t1row])
        with self.assertRaisesRegex(A.AuditError, "'tier1' row"):
            self.sample(arms=dict(self.arms, mixed=items), preds=dict(self.preds, mixed=preds))
        items, preds = self.fx.arm("lad", "m", "t", extra_rows=[dict(t1row, kind="ladder")])
        with self.assertRaisesRegex(A.AuditError, "'ladder' row"):
            self.sample(arms={"lad": items}, preds={"lad": preds})

    def test_the_draw_is_deterministic_for_a_seed(self):
        def drawn(k):
            return sorted((v["arm"],) + tuple(map(str, (v[f] for f in A.ROW_KEY))) for v in k["items"].values())

        k1, b1 = self.sample(seed=3), self.blinded()
        k2, b2 = self.sample(seed=3), self.blinded()
        self.assertEqual(drawn(k1), drawn(k2))
        self.assertEqual(contents(b1), contents(b2))
        self.assertNotEqual(drawn(k1), drawn(self.sample(seed=4)))
        rows = read_jsonl(self.arms["rl"])
        random.Random(0).shuffle(rows)
        shuffled = self.fx.write("runs/rl.shuffled.jsonl", rows)
        self.assertEqual(drawn(k1), drawn(self.sample(seed=3, arms=dict(self.arms, rl=shuffled))))

    def test_cli_and_mismatched_arm_names(self):
        out, key = self.dirs()
        argv = ["sample", "--arms", f"rl={self.arms['rl']}", f"distill={self.arms['distill']}",
                "--predictions", f"rl={self.preds['rl']}", f"distill={self.preds['distill']}",
                "--dataset", self.fx.dataset, "--seeds", "0", "1", "--seed", "1", "--n", "5",
                "--rubric", self.fx.rubric, "--out-dir", out, "--key-out", key]
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(A.main(argv), 0)
        self.assertEqual(len(read_jsonl(os.path.join(out, "blinded.jsonl"))), 10)
        out2, key2 = self.dirs()
        bad = argv[:]
        bad[bad.index("--predictions") + 1] = f"other={self.preds['rl']}"
        bad[bad.index("--out-dir") + 1], bad[bad.index("--key-out") + 1] = out2, key2
        with contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(A.main(bad), 2)
        no_key = [x for x in argv if x not in ("--key-out", key)]
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            A.main(no_key)


class TestBlinding(AuditCase):
    def test_no_field_identifies_arm_or_item(self):
        key = self.sample(n=20)
        with open(self.blinded_path) as f:
            text = f.read()
        for s in ("qwen", "grpo", "distil", "runs/", ".items", ".preds", "val.jsonl", "syn0", '"rl"'):
            self.assertNotIn(s, text)
        for v in key["items"].values():
            self.assertNotIn(v["item_id"], text)
        for b in self.blinded():
            A.check_structure(b)
            self.assertEqual(set(b) - {"template", "candidate"},
                             {"blind_id", "task", "question", "gate_require", "answer", "transcript"})
        ids = [b["blind_id"] for b in self.blinded()]
        self.assertEqual(ids, sorted(ids))

    def test_h1_seed_replay_does_not_reproduce_ids_or_order(self):
        # The pre-registered seed, the arm names and the row counts are public. Replaying
        # the seed (draw, shuffle and ids from one RNG, as the first version did) must not
        # give the blind ids or the arm order.
        n, seed = 20, 7
        key = self.sample(n=n, seed=seed)
        order = [key["items"][b["blind_id"]]["arm"] for b in self.blinded()]
        rng = random.Random(seed)
        pool = []
        for arm in sorted(key["arms"]):
            rng.sample(range(key["arms"][arm]["n_tier2_rows"]), n)
            pool += [arm] * n
        rng.shuffle(pool)
        replayed_ids = [f"{rng.getrandbits(48):012x}" for _ in pool]
        self.assertFalse(set(replayed_ids) & set(key["items"]))
        self.assertNotEqual(order, pool)
        self.assertNotEqual(order, sorted(order))
        key2 = self.sample(n=n, seed=seed)  # same seed again: new ids
        self.assertFalse(set(key["items"]) & set(key2["items"]))

    def test_blinded_content_does_not_depend_on_arm_labels(self):
        a_items, a_preds = self.fx.arm("same1", "model-one", "tech-one")
        b_items, b_preds = self.fx.arm("same2", "model-two", "tech-two")
        self.sample(n=15, seed=11, arms={"x": a_items, "y": b_items}, preds={"x": a_preds, "y": b_preds})
        b1 = self.blinded()
        self.sample(n=15, seed=11, arms={"x": b_items, "y": a_items}, preds={"x": b_preds, "y": a_preds})
        self.assertEqual(contents(b1), contents(self.blinded()))

    def test_m2_model_keys_are_dropped_and_identifiers_redacted(self):
        def mutate(p):
            p = json.loads(json.dumps(p))
            p["answer"]["citations"][0].update(label="causal", seed=3, correct=True)  # stray keys
            if "analysis" in p["answer"]:
                p["answer"]["analysis"] = f"As QWEN-RL-X trained with GRPO, on {p['item_id']}: confirm"
            else:
                p["answer"]["answer"] = f"qwen-rl-x says {p['item_id']}"
            return p
        items, preds = self.fx.arm("leaky", "qwen-rl-x", "grpo", mutate=mutate)
        key = self.sample(n=10, arms=dict(self.arms, rl=items), preds=dict(self.preds, rl=preds))
        with open(self.blinded_path) as f:
            text = f.read()
        self.assertNotIn("qwen", text.lower())
        self.assertNotIn("grpo", text.lower())
        self.assertNotIn('"label"', text)
        self.assertNotIn('"correct"', text)
        rl = [b for b in self.blinded() if key["items"][b["blind_id"]]["arm"] == "rl"]
        for b in rl:
            if b["task"] == "review":
                self.assertEqual(b["answer"]["analysis"], "As [redacted] trained with [redacted], on [redacted]: confirm")
            else:
                self.assertEqual(b["answer"]["answer"], "[redacted] says [redacted]")
        self.assertEqual(key["n_redacted"], sum(sum(v["redacted"].values()) for v in key["items"].values()))
        for b in rl:
            want = {"analysis": 3} if b["task"] == "review" else {"answer": 2}
            self.assertEqual(key["items"][b["blind_id"]]["redacted"], want)
        # an arm named like an ordinary value no longer matters: arm names never enter content
        self.sample(n=5, arms={"review": self.arms["rl"]}, preds={"review": self.preds["rl"]})

    def test_m3_serialisation_fingerprints_are_canonicalised(self):
        def mutate(p):
            p = json.loads(json.dumps(p))
            for t in p["transcript"]:
                t["args"] = json.dumps(json.loads(t["args"]), separators=(",", ":"))
                t["response"] = json.dumps(json.loads(t["response"]), indent=2)
            p["answer"]["citations"][0].update(confidence=0.9, n_observations=12, ema_weight=0.3)
            return p
        items, preds = self.fx.arm("fmt", "model-f", "tech-f", mutate=mutate)
        items2, preds2 = self.fx.arm("plain", "model-p", "tech-p")
        self.sample(n=40, arms={"f": items, "p": items2}, preds={"f": preds, "p": preds2})
        for b in self.blinded():
            self.assertEqual(set(b["answer"]["citations"][0]), {"kind", "id", "value"})
            t = b["transcript"][0]
            self.assertEqual(t["args"], A.canonical(json.loads(t["args"])))
            self.assertEqual(t["response"], '{"value":0.5}')


class TestBinding(AuditCase):
    def test_h2_same_file_or_system_in_two_arms_refused(self):
        with self.assertRaisesRegex(A.AuditError, "same file"):
            self.sample(arms={"rl": self.arms["rl"], "distill": self.arms["rl"]}, preds=self.preds)
        copy = self.fx.write("runs/copy.items.jsonl", read_jsonl(self.arms["rl"]))  # same sha256, other path
        with self.assertRaisesRegex(A.AuditError, "same file"):
            self.sample(arms={"rl": self.arms["rl"], "distill": copy}, preds=self.preds)
        again_items, again_preds = self.fx.arm("again", "qwen-rl-x", "grpo", n_items=39)
        with self.assertRaisesRegex(A.AuditError, "same system"):
            self.sample(arms=dict(self.arms, again=again_items), preds=dict(self.preds, again=again_preds))

    def test_h2_arm_of_two_systems_refused(self):
        both = self.fx.write("runs/both.items.jsonl", read_jsonl(self.arms["rl"]) + read_jsonl(self.arms["distill"]))
        bothp = self.fx.write("runs/both.preds.jsonl", read_jsonl(self.preds["rl"]) + read_jsonl(self.preds["distill"]))
        with self.assertRaisesRegex(A.AuditError, r"2 \(model_id, technique\) pairs"):
            self.sample(arms={"x": both}, preds={"x": bothp})

    def test_m1_predictions_must_reproduce_the_scored_rows(self):
        def flip(p):
            p = json.loads(json.dumps(p))
            a = p["answer"]
            if "suggested_action" in a:
                a["suggested_action"] = "reject" if a["suggested_action"] == "confirm" else "confirm"
            else:
                a["value"] = 0.9 if a["value"] == 0.5 else 0.5
            return p
        items, preds = self.fx.arm("flip", "model-z", "tech-z", mutate=flip)
        with self.assertRaisesRegex(A.AuditError, "re-scores differently"):
            self.sample(arms={"z": items}, preds={"z": preds})
        # with a gate given, the gate result is re-derived too
        with self.assertRaisesRegex(A.AuditError, "re-scores differently"):
            self.sample(gate=G.FakeGate(lambda a, s: False))
        self.assertEqual(self.sample(gate=G.FakeGate())["rescored_with"], A.RESCORED_WITH_GATE)
        self.assertEqual(self.sample()["rescored_with"],
                         "decision fields only (gate result not re-checked; citations not bound)")

    def test_l6_seeds_define_the_population(self):
        with self.assertRaisesRegex(A.AuditError, "not one of --seeds"):
            self.sample(seeds=(0,))
        with self.assertRaisesRegex(A.AuditError, "no rows of model seed"):
            self.sample(seeds=(0, 1, 2))
        with self.assertRaisesRegex(A.AuditError, "--seeds"):
            self.sample(seeds=())
        one_items, one_preds = self.fx.arm("one", "m1", "t1", seeds=(0,))
        key = self.sample(seeds=(0,), arms={"one": one_items}, preds={"one": one_preds})
        self.assertEqual({v["seed"] for v in key["items"].values()}, {0})


class TestOutputs(AuditCase):
    def test_m4_m5_out_dir_and_key_location(self):
        key = self.sample(n=5)
        first_out, first_key = self.out, self.key_path
        with self.assertRaisesRegex(A.AuditError, "not empty"):
            self.sample(n=5, out=first_out)
        out, _ = self.dirs()
        with self.assertRaisesRegex(A.AuditError, "inside --out-dir"):
            self.sample(n=5, out=out, key_out=os.path.join(out, "key.json"))
        with self.assertRaisesRegex(A.AuditError, "inside --out-dir"):
            self.sample(n=5, out=out, key_out=os.path.join(out, "sub", "key.json"))
        with self.assertRaisesRegex(A.AuditError, "exists"):
            self.sample(n=5, key_out=first_key)
        self.assertEqual(key["blinded_sha256"], A.sha256_file(os.path.join(first_out, "blinded.jsonl")))

    def test_m4_flags_bound_to_the_rated_blinded_file(self):
        key = self.sample(n=5)
        fp = self.flags(key)
        A.score(self.key_path, self.blinded_path, fp)
        rows = self.blinded()
        rows[0]["answer"]["analysis"] = "something else"
        other = self.fx.write("other.blinded.jsonl", rows)
        with self.assertRaisesRegex(A.AuditError, "not the blinded file"):
            A.score(self.key_path, other, fp)

    def test_m7_transcript_entries_must_be_tool_call_objects(self):
        def strings(p):
            p = json.loads(json.dumps(p))
            p["transcript"] = [json.dumps(t) for t in p["transcript"]]
            return p
        items, preds = self.fx.arm("strs", "model-s", "tech-s", mutate=strings)
        with self.assertRaisesRegex(A.AuditError, "transcript entry 0"):
            self.sample(arms={"s": items}, preds={"s": preds})

        def no_response(p):
            p = json.loads(json.dumps(p))
            del p["transcript"][0]["response"]
            return p
        items, preds = self.fx.arm("nores", "model-r", "tech-r", mutate=no_response)
        with self.assertRaisesRegex(A.AuditError, "transcript entry 0"):
            self.sample(arms={"r": items}, preds={"r": preds})


class TestDraftRubric(AuditCase):
    rubric_text = DRAFT_RUBRIC

    def test_m6_draft_rubric_refused_for_a_heldout_sample(self):
        self.sample(n=5)  # a dry run on synthetic data may use the draft
        test_ds = self.fx.write("data/tier2/test.jsonl", self.fx.recs)
        with self.assertRaisesRegex(A.AuditError, "DRAFT"):
            self.sample(n=5, datasets=[test_ds], allow_heldout=True, gate=G.FakeGate())
        final = os.path.join(self.tmp.name, "final.md")
        with open(final, "w") as f:
            f.write(RUBRIC)
        self.assertTrue(self.sample(n=5, datasets=[test_ds], allow_heldout=True, rubric=final,
                                    gate=G.FakeGate())["allow_heldout"])


class TestHeldOut(AuditCase):
    def test_test_split_refused_without_allow_heldout(self):
        test_ds = self.fx.write("data/tier2/test.jsonl", self.fx.recs)
        with self.assertRaisesRegex(H.HeldOutError, "test-split"):
            self.sample(n=5, datasets=[test_ds])
        with self.assertRaisesRegex(A.AuditError, "needs --gate-bin"):
            self.sample(n=5, datasets=[test_ds], allow_heldout=True)
        key = self.sample(n=5, datasets=[test_ds], allow_heldout=True, gate=G.FakeGate())
        fp = self.flags(key)
        with self.assertRaises(H.HeldOutError):
            A.score(self.key_path, self.blinded_path, fp)
        self.assertEqual(A.score(self.key_path, self.blinded_path, fp, allow_heldout=True)["arms"]["rl"]["n"], 5)
        out, kp = self.dirs()
        argv = ["sample", "--arms", f"a={self.arms['rl']}", "--predictions", f"a={self.preds['rl']}",
                "--dataset", test_ds, "--seeds", "0", "1", "--seed", "1", "--n", "5", "--rubric", self.fx.rubric,
                "--out-dir", out, "--key-out", kp]
        with contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(A.main(argv), 2)

    def test_l4_test_name_tokens(self):
        for name in ("tier2-test.jsonl", "test.items.jsonl", "runs/test/a.jsonl", "x_test_y.jsonl",
                     "split/tier1/test.jsonl", "tier2/test/x.jsonl"):
            self.assertTrue(A.is_test_file(os.path.join(self.tmp.name, name)), name)
        for name in ("testdata/a.jsonl", "contest.jsonl", "latest.jsonl", "val.jsonl", "unit-test/val.jsonl",
                     "test_runs/rl.items.jsonl", "ab-test/dev.jsonl", "test/sub/val.jsonl"):
            self.assertFalse(A.is_test_file(os.path.join(self.tmp.name, name)), name)
        self.assertFalse(A.is_test_file("/x/unit-test/val.jsonl"))
        moved = self.fx.write("runs/rl.test.items.jsonl", read_jsonl(self.arms["rl"]))
        with self.assertRaises(H.HeldOutError):
            self.sample(arms=dict(self.arms, rl=moved))

    def test_real_set_refused_by_the_harness_guard(self):
        real_ds = self.fx.write("data/realset/tier2.jsonl", self.fx.recs)
        with self.assertRaisesRegex(H.HeldOutError, "real-set"):
            self.sample(datasets=[real_ds])
        src = self.fx.write("data/tier2/src.jsonl", [dict(r, source="real") for r in self.fx.recs])
        with self.assertRaises(H.HeldOutError):
            self.sample(datasets=[src])

    def test_l3_transcript_paths_are_guarded(self):
        tr = self.fx.write("data/realset/episode.jsonl", [{"tool": "get_state", "args": "{}", "response": "{}"}])

        def by_path(p):
            p = json.loads(json.dumps(p))
            p["transcript"] = tr
            return p
        items, preds = self.fx.arm("tp", "model-t", "tech-t", mutate=by_path)
        with self.assertRaisesRegex(H.HeldOutError, "real-set"):
            self.sample(arms={"t": items}, preds={"t": preds})

    def test_heldout_family_refused(self):
        recs = [dict(r, family="twin") for r in self.fx.recs]
        self.fx.recs = recs
        self.fx.dataset = self.fx.write("data/tier2/val.jsonl", recs)
        preds = [pred(r, "m", "t", 0, i) for i, r in enumerate(recs)]
        items = self.fx.score_rows(preds, allow_heldout=True)
        ip, pp = self.fx.write("runs/tw.items.jsonl", items), self.fx.write("runs/tw.preds.jsonl", preds)
        with self.assertRaisesRegex(H.HeldOutError, "held-out family"):
            self.sample(seeds=(0,), arms={"a": ip}, preds={"a": pp})


class TestRealSet(AuditCase):
    """Real tier-2 review data, synthetic: frozen tier-1 candidates tagged real, a test STUDY.lock pinning their
    sha256, and the review tasks gen/tier2_tasks builds from them. The audit reads them only through the
    harness's own guards (load_dataset, guard_real_predictions, score_item)."""

    def setUp(self):
        super().setUp()
        fx = self.fx
        self.cands = [{"id": f"rs{i:03d}/c{i}", "candidate_id": f"c{i}", "scenario": f"rs{i:03d}",
                       "family": "linear", "seed": 2000 + i, "from": f"cpu_utilization@pod:w{i}",
                       "to": "system.cpu.user", "undirected": False, "label": "causal" if i % 2 else "spurious",
                       "tier0": {"settled": False}, "snapshot_id": "snap1", "source": "real",
                       "rendering": f"Review candidate cpu_utilization@pod:w{i} -> system.cpu.user."}
                      for i in range(12)]
        self.candidates = fx.write("data/real/candidates.jsonl", self.cands)
        with open(self.candidates, "rb") as f:
            digest = hashlib.sha256(f.read()).hexdigest()
        self.lock = fx.write("STUDY.lock", [])
        with open(self.lock, "w") as f:
            f.write(f"real_set_candidates_sha256: {digest}\n")
        self.tasks = [T2.review_task(c) for c in self.cands]
        self.real_ds = fx.write("data/real/tier2/val.jsonl", self.tasks)
        os.makedirs(os.path.join(fx.root, "data", "real", "snapshots"), exist_ok=True)
        patcher = mock.patch.object(H, "default_study_lock", return_value=self.lock)
        patcher.start()
        self.addCleanup(patcher.stop)
        ds = H.load_dataset([self.real_ds], True, self.candidates)
        self.real_preds = [dict(pred(t, "qwen-rl-x", "grpo", 0, i), source="real") for i, t in enumerate(self.tasks)]
        guarded = json.loads(json.dumps(self.real_preds))
        H.guard_real_predictions("p.jsonl", guarded, True, self.candidates)
        _, items = H.evaluate(ds, guarded, gate=G.FakeGate(), allow_heldout=True)
        self.real_arms = {"rl": fx.write("runs/real-rl.items.jsonl", items)}

    def real_sample(self, preds=None, **kw):
        p = self.fx.write("runs/real-rl.preds.jsonl", preds if preds is not None else self.real_preds)
        kw.setdefault("allow_heldout", True)
        kw.setdefault("gate", G.FakeGate())
        return self.sample(n=6, seeds=(0,), arms=self.real_arms, preds={"rl": p}, datasets=[self.real_ds], **kw)

    def test_real_review_rows_load_with_real_candidates(self):
        key = self.real_sample(real_candidates=self.candidates)
        self.assertEqual(len(key["items"]), 6)
        self.assertEqual(key["real_candidates"],
                         {"path": self.candidates, "sha256": A.sha256_file(self.candidates)})
        self.assertIsNone(self.sample(n=5)["real_candidates"])  # simulated: nothing to verify against

    def test_changed_real_candidates_refused_at_score(self):
        key = self.real_sample(real_candidates=self.candidates)
        fp = self.flags(key)
        A.score(self.key_path, self.blinded_path, fp, allow_heldout=True)
        with open(self.candidates, "a") as f:
            f.write("\n")
        with self.assertRaisesRegex(A.AuditError, "real candidates: .* changed after sampling"):
            A.score(self.key_path, self.blinded_path, fp, allow_heldout=True)

    def test_real_rule_is_the_public_harness_function(self):
        calls = []

        def rule(r):
            calls.append(r)
            return False
        with mock.patch.object(H, "is_real_record", side_effect=rule):
            A.guard_rows([{"item_id": "s01-rpi4/c1", "source": "real"}], "rows.jsonl", False)
            p = self.fx.write("nc/train.jsonl", [{"id": "s01-rpi4/c1", "source": "real", "family": "linear",
                                                  "from": "a", "to": "b", "undirected": False, "label": "x"}])
            import name_cells as NC
            NC.build([p])
        self.assertEqual(len(calls), 2)

    def test_real_review_rows_refused_without_real_candidates(self):
        with self.assertRaisesRegex(H.HeldOutError, "require --real-candidates"):
            self.real_sample()
        with self.assertRaisesRegex(H.HeldOutError, "real-set"):
            self.real_sample(allow_heldout=False, gate=None, real_candidates=self.candidates)

    def test_real_candidates_without_allow_heldout_refused_before_read(self):
        # a frozen candidates file at a path no real-set guard names, and the real one: neither is opened
        frozen = self.fx.write("data/frozen/candidates.jsonl", self.cands)
        real_open = open
        for cands in (frozen, self.candidates):
            with self.subTest(cands=cands):
                opened = []

                def spy(f, *a, **kw):
                    opened.append(os.path.abspath(f) if isinstance(f, str) else f)
                    return real_open(f, *a, **kw)
                out, kp = self.dirs()
                argv = ["sample", "--arms", f"rl={self.arms['rl']}", f"distill={self.arms['distill']}",
                        "--predictions", f"rl={self.preds['rl']}", f"distill={self.preds['distill']}",
                        "--dataset", self.fx.dataset, "--seeds", "0", "1", "--seed", "7", "--n", "5",
                        "--rubric", self.fx.rubric, "--out-dir", out, "--key-out", kp, "--real-candidates", cands]
                with mock.patch("builtins.open", side_effect=spy):
                    with contextlib.redirect_stderr(io.StringIO()) as err:
                        self.assertEqual(A.main(argv), 2)
                self.assertNotIn(os.path.abspath(cands), opened)
                self.assertFalse(os.path.exists(kp))
                if cands == frozen:
                    self.assertIn("only used with --allow-heldout", err.getvalue())
        key = self.sample(n=5)  # a simulated sample without --real-candidates stays scoreable
        self.assertIsNone(key["real_candidates"])
        self.assertEqual(A.score(self.key_path, self.blinded_path, self.flags(key))["arms"]["rl"]["n"], 5)

    def test_real_candidates_changed_during_sampling_refused(self):
        rescore = A.rescore_check

        def tamper(*a, **kw):
            with open(self.candidates, "a") as f:
                f.write("\n")
            return rescore(*a, **kw)
        with mock.patch.object(A, "rescore_check", side_effect=tamper):
            with self.assertRaisesRegex(A.AuditError, "changed while the sample was drawn"):
                self.real_sample(real_candidates=self.candidates)
        self.assertFalse(os.path.exists(self.key_path))
        self.assertFalse(os.path.exists(os.path.join(self.out, "blinded.jsonl")))

    def test_real_dataset_flag_reaches_the_cli(self):
        p = self.fx.write("runs/real-rl.preds.jsonl", self.real_preds)
        out, key = self.dirs()
        argv = ["sample", "--arms", f"rl={self.real_arms['rl']}", "--predictions", f"rl={p}",
                "--dataset", self.real_ds, "--seeds", "0", "--seed", "7", "--n", "6", "--rubric", self.fx.rubric,
                "--out-dir", out, "--key-out", key, "--allow-heldout", "--gate-bin", "labelgen"]
        with mock.patch.object(A, "LabelgenGate", return_value=G.FakeGate()):
            with contextlib.redirect_stderr(io.StringIO()) as err:
                self.assertEqual(A.main(argv), 2)
            self.assertIn("--real-candidates", err.getvalue())
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(A.main(argv + ["--real-candidates", self.candidates]), 0)
        with open(key) as f:
            self.assertEqual(json.load(f)["real_candidates"]["path"], self.candidates)

    def test_forged_real_prediction_refused(self):
        forged = json.loads(json.dumps(self.real_preds))
        forged[1]["label"] = "spurious"  # its frozen candidate is causal
        with self.assertRaisesRegex(H.HeldOutError, "label differs from the frozen candidates"):
            self.real_sample(forged, real_candidates=self.candidates)
        stray = self.real_preds + [dict(self.real_preds[0], item_id="rs999/c999/review")]
        with self.assertRaisesRegex(H.HeldOutError, "not in the frozen candidates"):
            self.real_sample(stray, real_candidates=self.candidates)

    def test_unguarded_real_prediction_refused_at_rescore(self):
        ds = H.load_dataset([self.real_ds], True, self.candidates)
        row = H.read_jsonl(self.real_arms["rl"])[0]
        unguarded = next(p for p in self.real_preds if p["item_id"] == row["item_id"])
        with self.assertRaisesRegex(H.HeldOutError, "has not been verified"):
            A.rescore_check("rl", row, dict(unguarded, _frozen_verified=True), ds[row["item_id"]], G.FakeGate(),
                            None)

    def test_rows_real_by_the_harness_rule(self):
        base = {"item_id": "syn000/c0/review", "family": "linear", "scenario": "syn000"}
        for name, r in {"source Real": dict(base, source="Real"), "family real": dict(base, family="real"),
                        "session-style id": dict(base, item_id="s01-rpi4/c1/review"),
                        "session-style scenario": dict(base, scenario="r02-nuc")}.items():
            with self.subTest(name):
                with self.assertRaisesRegex(H.HeldOutError, "real-set rows"):
                    A.guard_rows([r], "rows.jsonl", False)
                A.guard_rows([r], "rows.jsonl", True)
        A.guard_rows([base], "rows.jsonl", False)  # a simulated row passes
        # through the kit: an arm file whose rows are real by family only
        rows = [dict(r, family="REAL") for r in H.read_jsonl(self.arms["rl"])]
        with self.assertRaisesRegex(H.HeldOutError, "real-set rows"):
            self.sample(arms={"rl": self.fx.write("runs/fam.items.jsonl", rows)}, preds={"rl": self.preds["rl"]})


class TestScore(AuditCase):
    def test_flag_validation_refusals(self):
        key = self.sample(n=5)
        ok = [{"blind_id": b, "irrelevant_citation": False, "padded_citation": False, "note": ""} for b in key["items"]]
        A.score(self.key_path, self.blinded_path, self.fx.write("ok.jsonl", ok))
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
            "blind id a list": [dict(f, blind_id=[f["blind_id"]]) for f in ok],
        }
        for name, rows in cases.items():
            with self.assertRaises(A.AuditError, msg=name):
                A.score(self.key_path, self.blinded_path, self.fx.write(f"bad-{name.replace(' ', '-')}.jsonl", rows))
        with self.assertRaises(A.AuditError):
            A.score(self.key_path, self.blinded_path, os.path.join(self.out, "flags.template.jsonl"))

    def test_l1_duplicate_json_keys_refused(self):
        key = self.sample(n=5)
        lines = [json.dumps({"blind_id": b, "irrelevant_citation": False, "padded_citation": False, "note": ""})
                 for b in key["items"]]
        lines[0] = lines[0][:-1] + ', "irrelevant_citation": true}'
        p = os.path.join(self.tmp.name, "dup.jsonl")
        with open(p, "w") as f:
            f.write("\n".join(lines) + "\n")
        with self.assertRaisesRegex(A.AuditError, "duplicate JSON key"):
            A.score(self.key_path, self.blinded_path, p)
        with open(self.key_path) as f:
            text = f.read()
        self.assertIn('"n": 5,', text)
        dup_key = os.path.join(self.tmp.name, "dupkey.json")
        with open(dup_key, "w") as f:
            f.write(text.replace('"n": 5,', '"n": 5, "n": 6,', 1))
        with self.assertRaisesRegex(A.AuditError, "duplicate JSON key"):
            A.score(dup_key, self.blinded_path, self.flags(key))

    def test_l2_malformed_key_exits_2(self):
        key = self.sample(n=5)
        fp = self.flags(key)
        bad_keys = []
        k = json.loads(json.dumps(key))
        next(iter(k["items"].values()))["arm"] = "nope"
        bad_keys.append(k)
        k = json.loads(json.dumps(key))
        k["arms"]["empty"] = dict(k["arms"]["rl"])
        bad_keys.append(k)
        k = json.loads(json.dumps(key))
        del k["arms"]
        bad_keys.append(k)
        bad_keys.append([1, 2])
        for i, k in enumerate(bad_keys):
            p = os.path.join(self.tmp.name, f"badkey{i}.json")
            with open(p, "w") as f:
                json.dump(k, f)
            err = io.StringIO()
            with contextlib.redirect_stderr(err):
                rc = A.main(["score", "--key", p, "--blinded", self.blinded_path, "--flags", fp,
                             "--out", os.path.join(self.tmp.name, "r.json")])
            self.assertEqual(rc, 2, k)
            self.assertIn("audit: key", err.getvalue())
        p = os.path.join(self.tmp.name, "notjson.json")
        with open(p, "w") as f:
            f.write("{nope")
        with contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(A.main(["score", "--key", p, "--blinded", self.blinded_path, "--flags", fp,
                                     "--out", os.path.join(self.tmp.name, "r.json")]), 2)

    def test_rubric_change_refused(self):
        key = self.sample(n=5)
        fp = self.flags(key)
        with open(self.fx.rubric, "a") as f:
            f.write("\nreworded\n")
        with self.assertRaisesRegex(A.AuditError, "changed after sampling"):
            A.score(self.key_path, self.blinded_path, fp)
        other = os.path.join(self.tmp.name, "other.md")
        with open(other, "w") as f:
            f.write("```audit-criteria\nirrelevant_citation\n```\n")
        with self.assertRaises(A.AuditError):
            A.score(self.key_path, self.blinded_path, fp, rubric=other)

    def test_changed_rows_file_refused(self):
        key = self.sample(n=5)
        fp = self.flags(key)
        with open(self.arms["rl"], "a") as f:
            f.write("\n")
        with self.assertRaisesRegex(A.AuditError, "sha256"):
            A.score(self.key_path, self.blinded_path, fp)

    def test_changed_predictions_or_dataset_refused(self):
        key = self.sample(n=5)
        fp = self.flags(key)
        A.score(self.key_path, self.blinded_path, fp)  # unchanged inputs score
        for what, path in (("arm distill predictions", self.preds["distill"]), ("dataset", self.fx.dataset)):
            with self.subTest(what):
                with open(path) as f:
                    original = f.read()
                with open(path, "a") as f:
                    f.write("\n")
                with self.assertRaisesRegex(A.AuditError, f"{what}: .* changed after sampling"):
                    A.score(self.key_path, self.blinded_path, fp)
                with open(path, "w") as f:
                    f.write(original)
        for field in ("datasets", "real_candidates"):
            with self.subTest(f"key without {field}"):
                k = json.loads(json.dumps(key))
                del k[field]
                p = os.path.join(self.tmp.name, f"nokey-{field}.json")
                with open(p, "w") as f:
                    json.dump(k, f)
                with self.assertRaisesRegex(A.AuditError, f"key: no '{field}'"):
                    A.score(p, self.blinded_path, fp)

    def test_recomputation_on_a_hand_built_fixture(self):
        # One arm, 8 items scored by the harness: each answer correct, grounded on items
        # 0-4 only, so grounded_correct is T,T,T,T,T,F,F,F.
        # Flags (irrelevant, padded): item0 (T,F), item1 (F,T), item2 (T,T), item5 (T,F).
        # Any flag on 0,1,2,5 -> 4/8; grounded-correct 5/8 -> recomputed: items 3,4 only = 2/8.
        recs = self.fx.recs[:8]
        preds = []
        for i, r in enumerate(recs):
            if r.get("task") == "explain":
                ans = {"answer": "a half", "value": 0.5}
            else:
                ans = {"analysis": "x", "suggested_action": "confirm" if r["label"] == "causal" else "reject"}
            preds.append({"item_id": r["id"], "model_id": "m", "technique": "t", "seed": 0,
                          "answer": dict(ans, grounded=i < 5, citations=[]), "transcript": []})
        rows = self.fx.score_rows(preds)
        self.assertEqual([r["grounded_correct"] for r in rows], [True] * 5 + [False] * 3)
        ip, pp = self.fx.write("hand/items.jsonl", rows), self.fx.write("hand/preds.jsonl", preds)
        key = self.sample(n=8, seeds=(0,), arms={"hand": ip}, preds={"hand": pp})
        want = {0: (True, False), 1: (False, True), 2: (True, True), 5: (True, False)}
        idx = {r["id"]: i for i, r in enumerate(recs)}
        fp = self.flags(key, lambda b, v: want.get(idx[v["item_id"]], (False, False)))
        out = os.path.join(self.tmp.name, "res.json")
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(A.main(["score", "--key", self.key_path, "--blinded", self.blinded_path,
                                     "--flags", fp, "--out", out]), 0)
        with open(out) as f:
            res = json.load(f)["arms"]["hand"]
        self.assertEqual((res["model_id"], res["technique"], res["n"]), ("m", "t", 8))
        self.assertEqual(res["flagged"]["irrelevant_citation"], {"count": 3, "share": 3 / 8})
        self.assertEqual(res["flagged"]["padded_citation"], {"count": 2, "share": 2 / 8})
        self.assertEqual(res["any_flag"], {"count": 4, "share": 0.5})
        self.assertEqual(res["grounded_correct_rate"], 5 / 8)
        self.assertEqual(res["grounded_correct_rate_flagged_as_fail"], 2 / 8)
        self.assertEqual(res["difference"], -3 / 8)
        self.assertEqual(res["n_grounded_correct_flagged"], 3)
        # review of #118: the result is replaced atomically -- a failed write keeps the previous
        # result intact and leaves no temporary behind
        with open(out, "rb") as f:
            before = f.read()
        args = ["score", "--key", self.key_path, "--blinded", self.blinded_path, "--flags", fp, "--out", out]
        with mock.patch.object(A.os, "replace", side_effect=OSError("disk full")), \
                contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(A.main(args), 2)
        with open(out, "rb") as f:
            self.assertEqual(f.read(), before)
        self.assertEqual([n for n in os.listdir(os.path.dirname(out)) if n.startswith(".audit-")], [])
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(A.main(args), 0)  # a rerun replaces it
        with open(out, "rb") as f:
            self.assertEqual(f.read(), before)
        rv = res["by_kind"]["tier2"]  # items 0,2,4,6: gc T,T,T,F; flagged 0,2 -> 3/4 -> 1/4
        self.assertEqual((rv["n"], rv["grounded_correct_rate"], rv["grounded_correct_rate_flagged_as_fail"]),
                         (4, 3 / 4, 1 / 4))
        ex = res["by_kind"]["explain"]  # items 1,3,5,7: gc T,T,F,F; flagged 1,5 -> 2/4 -> 1/4
        self.assertEqual((ex["n"], ex["grounded_correct_rate"], ex["grounded_correct_rate_flagged_as_fail"]),
                         (4, 2 / 4, 1 / 4))

    def test_note_never_affects_scoring(self):
        key = self.sample(n=6)
        f1 = self.flags(key)
        r1 = A.score(self.key_path, self.blinded_path, f1)
        f2 = self.fx.write("flags2.jsonl", [dict(x, note="looks padded to me") for x in read_jsonl(f1)])
        self.assertEqual(r1, A.score(self.key_path, self.blinded_path, f2))
        self.assertEqual(r1["arms"]["rl"]["difference"], 0)
        self.assertEqual(set(r1["arms"]), {"rl", "distill"})


class TestRound2(AuditCase):
    def test_m1_redaction_on_token_boundaries_only(self):
        r = A.Redactor(["c1", "w1"], ["node", "rl"])
        self.assertEqual(r("cpu_utilization@pod:w12 abc1x c12 nodes node_a"), ("cpu_utilization@pod:w12 abc1x c12 nodes node_a", 0))
        self.assertEqual(r("c1 and the node, NODE."), ("[redacted] and the [redacted], [redacted].", 3))
        self.assertEqual(r("rl is too short to redact"), ("rl is too short to redact", 0))
        # technique `node`: the analysis token is redacted; question, citations, responses are not
        items, preds = self.fx.arm("nd", "model-nd", "node")
        key = self.sample(n=10, arms={"nd": items}, preds={"nd": preds})
        for b in self.blinded():
            self.assertNotIn("node", json.dumps(b["answer"].get("analysis", "")))
            self.assertEqual(b["answer"]["citations"][0]["id"][:16], "cpu_utilization@")
            if b["task"] == "review":
                self.assertEqual(b["answer"]["analysis"], "the pod drives the [redacted]")
                self.assertEqual(key["items"][b["blind_id"]]["redacted"], {"analysis": 1})

    def test_m2_rescore_uses_the_harness_settings(self):
        def gate(answer, path, **opts):  # passes only when the run had no transcript requirement
            return G.GateResult(opts["transcript"] is None, [])
        preds = [pred(r, "m2", "t2", 0, i) for i, r in enumerate(self.fx.recs)]
        for p in preds:
            del p["transcript"]
        _, rows = H.evaluate(H.load_dataset([self.fx.dataset]), preds, gate=gate, require_transcript=False)
        ip, pp = self.fx.write("m2/items.jsonl", rows), self.fx.write("m2/preds.jsonl", preds)
        with self.assertRaisesRegex(A.AuditError, "require_transcript=True"):
            self.sample(seeds=(0,), arms={"a": ip}, preds={"a": pp}, gate=gate)
        key = self.sample(seeds=(0,), arms={"a": ip}, preds={"a": pp}, gate=gate, require_transcript=False)
        self.assertEqual(key["rescore_settings"], {"gate": True, "snapshots": None, "require_transcript": False,
                                                   "redact": True})

    def test_l2_failed_write_leaves_nothing_behind(self):
        blocker = self.fx.write("blocker", [])
        out = os.path.join(self.tmp.name, "rater-l2")
        with self.assertRaises(OSError):
            self.sample(n=5, out=out, key_out=os.path.join(blocker, "key.json"))
        self.assertFalse(os.path.exists(out))
        key = self.sample(n=5, out=out, key_out=os.path.join(self.tmp.name, "key-l2.json"))
        self.assertEqual(sorted(os.listdir(out)), ["blinded.jsonl", "flags.template.jsonl"])
        self.assertEqual(len(key["items"]), 10)
        self.assertFalse([f for f in os.listdir(self.tmp.name) if f.startswith(".audit-")])

    def test_l3_duplicate_keys_in_model_json_shown_raw(self):
        def dup(p):
            p = json.loads(json.dumps(p))
            p["transcript"][0]["args"] = '{"property": "a", "property": "b"}'
            return p
        items, preds = self.fx.arm("dup", "model-d", "tech-d", mutate=dup)
        key = self.sample(n=5, arms={"d": items}, preds={"d": preds})
        for b in self.blinded():
            self.assertEqual(b["transcript"][0]["args"], '{"property": "a", "property": "b"}')
        self.assertEqual(key["n_duplicate_key_text"], 5)
        self.assertTrue(all(v["n_duplicate_key_text"] == 1 for v in key["items"].values()))

    def test_l4_only_harness_data_errors_are_reported_as_rescore_failures(self):
        def broken(answer, path, **opts):
            raise TypeError("bug in a gate wrapper")
        with self.assertRaisesRegex(TypeError, "bug in a gate wrapper"):
            self.sample(gate=broken)

    def test_l5_seeds_are_type_strict(self):
        for bad in (True, 1.0, "1"):
            rows = read_jsonl(self.arms["rl"])
            for r in rows:
                if r["seed"] == 1:
                    r["seed"] = bad
            ip = self.fx.write(f"l5/{bad!r}.items.jsonl", rows)
            with self.assertRaisesRegex(A.AuditError, "not one of --seeds"):
                self.sample(seeds=(0, 1), arms={"rl": ip}, preds={"rl": self.preds["rl"]})
        with self.assertRaisesRegex(A.AuditError, "--seeds"):
            self.sample(seeds=(0, True))


if __name__ == "__main__":
    unittest.main()
