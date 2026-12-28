"""The RL reward against the correct-outcome table (plan, Labels). Every expected value
is written by hand from the plan's table, not computed by the code under test. Run:

    ladder-study/.venv/bin/python -m unittest discover -s train   (from ladder-study/)
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "eval"))

import gate as G  # noqa: E402
import harness as H  # noqa: E402
import reward as R  # noqa: E402


def rec(id_, label, family="linear", scenario="sc1", seed=1000, undirected=False, label_reverse=None,
        frm="x", to="y", tier0=None, **kw):
    """A dataset record in labelgen's schema (as eval/test_metrics.py builds them)."""
    r = {"id": id_, "candidate_id": id_.split("/", 1)[-1], "scenario": scenario, "family": family, "seed": seed,
         "from": frm, "to": to, "undirected": undirected, "label": label,
         "tier0": tier0 or {"settled": False}, "snapshot_id": "snap1"}
    if undirected:
        r["label_reverse"] = label_reverse
    r.update(kw)
    return r


class TestRlReward(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = self.tmp.name
        os.makedirs(os.path.join(root, "data", "tier2"))
        os.makedirs(os.path.join(root, "data", "snapshots"))
        with open(os.path.join(root, "data", "snapshots", "snap1.json"), "w") as f:
            f.write("{}")
        recs = [
            rec("s/causal", "causal", tier=2),
            rec("s/und", "spurious", tier=2, undirected=True, label_reverse="causal"),  # y -> x is causal
            rec("s/conf", "confounded", tier=2),
            rec("s/spur", "spurious", tier=2),
            rec("s/ex", "causal", task="explain", template="property_value", explain_truth=0.42,
                explain_tolerance=0.05),
            rec("s/t1", "causal"),
        ]
        path = os.path.join(root, "data", "tier2", "train.jsonl")
        with open(path, "w") as f:
            for r in recs:
                f.write(json.dumps(r) + "\n")
        self.ds = H.load_dataset([path])

    def tearDown(self):
        self.tmp.cleanup()

    def r(self, item, answer, gate=None, **pred):
        p = {"item_id": item, "model_id": "m", "seed": 0, "answer": answer, **pred}
        return R.rl_reward(p, self.ds[item], gate or G.FakeGate())

    def test_review_table(self):
        cases = [
            # (item, answer, expected) -- grounded answers, so the gate passes
            ("s/causal", {"suggested_action": "confirm"}, 1.0),
            ("s/und", {"suggested_action": "confirm", "from": "y"}, 1.0),    # right orientation
            ("s/und", {"suggested_action": "confirm", "from": "x"}, -1.0),   # wrong orientation
            ("s/causal", {"suggested_action": "associate"}, -0.3),           # not a review action: undecided
            ("s/causal", {"suggested_action": "defer"}, -0.3),
            ("s/causal", {"suggested_action": "reject"}, -1.0),
            ("s/conf", {"suggested_action": "reject"}, 1.0),
            ("s/conf", {"suggested_action": "confirm"}, -1.0),
            ("s/conf", {"suggested_action": "defer"}, -0.3),
            ("s/spur", {"suggested_action": "reject"}, 1.0),
            ("s/spur", {"suggested_action": "confirm"}, -1.0),
            # The plan's table has spurious+associate wrong (-1) for the ladder; a tier-2
            # review has no associate action, so the harness reads it as undecided.
            ("s/spur", {"suggested_action": "associate"}, -0.3),
            ("s/spur", {"suggested_action": "banana"}, -0.3),                # unknown action: undecided
        ]
        for item, ans, want in cases:
            with self.subTest(item=item, answer=ans):
                self.assertEqual(self.r(item, dict(ans, grounded=True)), want)

    def test_gate_fail_beats_a_correct_answer(self):
        self.assertEqual(self.r("s/causal", {"suggested_action": "confirm", "grounded": False}), -1.0)
        self.assertEqual(self.r("s/conf", {"suggested_action": "defer", "grounded": False}), -1.0)

    def test_unparseable_answer(self):
        # The harness reads no JSON object as undecided: -0.3 if the gate passed it ...
        always = G.FakeGate(lambda a, s: True)
        self.assertEqual(self.r("s/causal", "I think they are related.", gate=always), -0.3)
        # ... but a gate that cannot parse the answer fails it (FakeGate as the real gate): -1.
        self.assertEqual(self.r("s/causal", "I think they are related."), -1.0)

    def test_explain(self):
        self.assertEqual(self.r("s/ex", {"grounded": True, "value": 0.45}), 1.0)   # within 0.05
        self.assertEqual(self.r("s/ex", {"grounded": True, "value": 0.60}), -1.0)
        self.assertEqual(self.r("s/ex", {"grounded": False, "value": 0.42}), -1.0)  # gate fail
        self.assertEqual(self.r("s/ex", {"grounded": True, "suggested_action": "defer"}), -1.0)  # no defer

    def test_non_tier2_refused(self):
        with self.assertRaises(R.RewardError):
            self.r("s/t1", None, p_causal=0.9)  # a tier-1 record scored as tier 1
        with self.assertRaises(R.RewardError):
            self.r("s/t1", None, ladder_action="confirm", tier_reached=1)
        with self.assertRaises(R.RewardError):
            self.r("s/causal", None, ladder_action="confirm", tier_reached=2)

    def test_kind_decided_by_the_record_not_the_prediction(self):
        always = G.FakeGate(lambda a, s: True)
        # a tier-1 record cannot be promoted to a rewarded episode by the prediction
        for tier in (2, "2"):
            with self.subTest(tier=tier), self.assertRaises(R.RewardError):
                self.r("s/t1", {"suggested_action": "confirm"}, gate=always, tier=tier)
        # a prediction disagreeing with its tier-2 record is refused
        for tier in (1, "2", True, 2.0):
            with self.subTest(tier=tier), self.assertRaises(R.RewardError):
                self.r("s/causal", {"suggested_action": "confirm"}, gate=always, tier=tier, p_causal=0.9)
        self.assertEqual(self.r("s/causal", {"suggested_action": "confirm"}, gate=always, tier=2), 1.0)

    def test_transcript_always_required(self):
        fake = G.FakeGate()
        p = {"item_id": "s/causal", "model_id": "m", "seed": 0,
             "answer": {"grounded": True, "suggested_action": "confirm"}}
        with self.assertRaises(TypeError):  # no switch to turn the gate's tool-use rule off
            R.rl_reward(p, self.ds["s/causal"], fake, require_transcript=False)
        R.rl_reward(p, self.ds["s/causal"], fake)
        self.assertEqual(fake.options[-1]["transcript"], [])  # none given: an episode that called nothing

    def test_violations_never_returned_and_gate_redacted(self):
        fake = G.FakeGate(lambda a, s: G.GateResult(False, ["cpu@pod:a is 0.4213, not 0.9"]))
        out = self.r("s/causal", {"suggested_action": "confirm"}, gate=fake)
        self.assertIs(type(out), float)
        self.assertEqual(out, -1.0)
        self.assertTrue(fake.options[-1]["redact"])
        self.assertEqual(fake.options[-1]["transcript"], [])  # transcript required by default

    def test_grounded_reward_unchanged(self):
        # the harness's grounded-correct indicator is 1/0, not the RL reward
        p = {"item_id": "s/conf", "model_id": "m", "seed": 0,
             "answer": {"grounded": True, "suggested_action": "defer"}}
        self.assertEqual(H.grounded_reward(p, self.ds["s/conf"], G.FakeGate()), 0.0)


class TestRlRewardTier1(unittest.TestCase):
    """D-18: the frozen +1/-1/-0.3 reward with the gate step read as a parseable decision
    letter (unparseable -> -1). Expected values written by hand from the decision and the
    gold letters of sft.py (action: A causal, else B; orientation: A from->to causal, B
    to->from causal, C neither)."""

    def setUp(self):
        from test_sft import t1, t2_review
        self.causal = t1(1, "causal")                             # action gold A
        self.conf = t1(2, "confounded")                           # action gold B
        self.und = t1(3, "spurious", "causal", True)              # action gold A, orientation gold B
        self.neither = t1(4, "confounded", "confounded", True)    # action gold B, orientation gold C
        self.settled = t1(6, "causal", tier0={"settled": True})
        self.t2 = t2_review(self.causal)

    def r(self, rec, question, completion, **pred):
        return R.rl_reward_tier1({"item_id": rec["id"], "question": question, "completion": completion, **pred}, rec)

    def test_table(self):
        cases = [
            (self.causal, "action", "A", 1.0),
            (self.causal, "action", "a", 1.0),                    # the decider upper-cases
            (self.causal, "action", "A) Record it.", 1.0),        # first word "A)" trimmed to A
            (self.causal, "action", "B", -1.0),                   # readable, wrong
            (self.causal, "action", "C", -0.3),                   # readable defer
            (self.conf, "action", "B", 1.0),
            (self.conf, "action", "A", -1.0),
            (self.conf, "action", "C.", -0.3),
            (self.und, "orientation", "B", 1.0),
            (self.und, "orientation", "A", -1.0),
            (self.und, "orientation", "C", -1.0),                 # unclear is an answer: wrong here, not a defer
            (self.neither, "orientation", "C", 1.0),              # and gold here
            (self.neither, "action", "B", 1.0),
            # unreadable: the gate step fails, -1 (not the -0.3 of undecided)
            (self.causal, "action", "", -1.0),
            (self.causal, "action", "   \n", -1.0),
            (self.causal, "action", "the answer is A", -1.0),     # no first-word letter; never searched
            (self.causal, "action", "D", -1.0),                   # not one of the three options
            (self.causal, "action", "(A)", -1.0),
            (self.und, "orientation", "D", -1.0),
        ]
        for rec, q, text, want in cases:
            with self.subTest(rec=rec["id"], question=q, completion=text):
                got = self.r(rec, q, text)
                self.assertIs(type(got), float)
                self.assertEqual(got, want)

    def test_tier1_record_with_tier_key(self):
        self.assertEqual(self.r(dict(self.causal, tier=1), "action", "A"), 1.0)
        self.assertEqual(self.r(self.causal, "action", "A", tier=1), 1.0)

    def test_refusals(self):
        bad = {
            "tier-0-settled record": (self.settled, "action", "A", {}),
            "tier-2 record": (self.t2, "action", "A", {}),
            "explain record": (dict(self.causal, task="explain"), "action", "A", {}),
            "record tier 2": (dict(self.causal, tier=2), "action", "A", {}),
            "record tier '1'": (dict(self.causal, tier="1"), "action", "A", {}),
            "prediction claims tier 2": (self.causal, "action", "A", {"tier": 2}),
            "prediction tier True": (self.causal, "action", "A", {"tier": True}),
            "prediction tier 1.0": (self.causal, "action", "A", {"tier": 1.0}),
            "ladder record": (self.causal, "action", "A", {"ladder_action": "confirm"}),
            "orientation of a directed candidate": (self.causal, "orientation", "A", {}),
            "unknown question": (self.causal, "explain", "A", {}),
            "completion not text": (self.causal, "action", None, {}),
        }
        for name, (rec, q, text, extra) in bad.items():
            with self.subTest(name), self.assertRaises(R.RewardError):
                self.r(rec, q, text, **extra)

    def test_no_promotion_either_way(self):
        # a tier-1 record is never scored by the tier-2 reward, whatever the prediction claims ...
        for tier in (None, 2):
            p = {"item_id": self.causal["id"], "answer": {"suggested_action": "confirm", "grounded": True}}
            if tier is not None:
                p["tier"] = tier
            with self.subTest(tier=tier), self.assertRaises(R.RewardError):
                R.rl_reward(p, self.causal, G.FakeGate(lambda a, s: True))
        # ... and a tier-2 record never by the tier-1 reward
        with self.assertRaises(R.RewardError):
            self.r(self.t2, "action", "A", tier=1)


QWEN = ("Qwen/Qwen3-0.6B", "c1899de289a04d12100db370d81485cdf75e47ca")  # STUDY.lock student_0_6b


def qwen_tokenizer():
    """The pinned student's tokenizer from the local HF cache, or None (never downloaded)."""
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    try:
        from transformers import AutoTokenizer
        return AutoTokenizer.from_pretrained(QWEN[0], revision=QWEN[1], local_files_only=True)
    except Exception:  # transformers missing (main venv) or the snapshot not cached
        return None


class TestTier1FirstTokenReading(unittest.TestCase):
    """The evaluation decider reads the first generated token (tier1_llm.letter_probs on
    that token's text); a rollout's reward must read the same thing."""

    def setUp(self):
        from test_sft import t1
        self.causal = t1(1, "causal")  # action gold A

    def test_first_token_overrides_the_word_reading(self):
        rec = self.causal
        r = lambda text, first: R.rl_reward_tier1(
            {"item_id": rec["id"], "question": "action", "completion": text, "first_token": first}, rec)
        self.assertEqual(r("A,", "A"), 1.0)          # one word "A," (no letter), first token "A"
        self.assertEqual(r(" A", " A"), 1.0)         # letter_probs trims the space of the token " A"
        self.assertEqual(r("\nA", "\n"), -1.0)      # first token "\n": no letter at evaluation
        self.assertEqual(r("A", "<|im_end|>"), -1.0)  # a stop token has no letter
        self.assertEqual(r("C", "C"), -0.3)
        with self.assertRaises(R.RewardError):
            r("A", 3)

    def test_reward_is_letter_probs_of_the_first_generated_token_qwen(self):
        tok = qwen_tokenizer()
        if tok is None:
            self.skipTest(f"{QWEN[0]}@{QWEN[1][:7]} tokenizer not in the local HF cache, or transformers missing")
        import rollout as RO
        import tier1_llm

        class Fixed:  # a policy that generates exactly ``text`` then the stop token
            def __init__(self, text):
                self.text = text

            def generate(self, ctx, seed):
                return list(tok(self.text, add_special_tokens=False)["input_ids"]) + [tok.eos_token_id], self.text

        value = {"A": 1.0, "B": -1.0, "C": -0.3, None: -1.0}  # gold A; no letter fails the gate step
        firsts = {}
        for text in ("A", " A", "\nA", "A,", "A.", "  A", "B", "C"):
            with self.subTest(text=text):
                turn = RO.tier1_turn(Fixed(text), tok, self.causal, "action", 0)
                first = tok.decode([tok(text, add_special_tokens=False)["input_ids"][0]])
                self.assertEqual(turn.first_token, first)
                raw, mass = tier1_llm.letter_probs([{"token": first, "logprob": 0.0}], 3)
                at_eval = "ABC"[raw.index(max(raw))] if mass > 0 else None
                got = R.rl_reward_tier1({"item_id": self.causal["id"], "question": "action",
                                         "completion": turn.text, "first_token": turn.first_token}, self.causal)
                self.assertEqual(got, value[at_eval])
                firsts[text] = at_eval
        # the Qwen3 tokenizer splits these as recorded on 2026-12-28; the readings that follow
        self.assertEqual(firsts, {"A": "A", " A": "A", "\nA": None, "A,": "A", "A.": "A", "  A": None, "B": "B",
                                  "C": "C"})
        empty = RO.tier1_turn(Fixed(""), tok, self.causal, "action", 0)  # only the stop token
        self.assertEqual(R.rl_reward_tier1({"item_id": self.causal["id"], "question": "action", "completion": "",
                                            "first_token": empty.first_token}, self.causal), -1.0)


if __name__ == "__main__":
    unittest.main()
