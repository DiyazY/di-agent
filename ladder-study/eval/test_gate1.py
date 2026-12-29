"""Gate 1: H2 (RL − distillation grounded-correct, crossed seeds x scenarios) and the Holm decision over
{H2, H4}. Synthetic rows only; expected values computed by hand. Run:

    ladder-study/.venv/bin/python -m unittest discover -s ladder-study/eval
"""

import dataclasses
import json
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import gate1 as G  # noqa: E402
import h4  # noqa: E402
import stats as S  # noqa: E402

SEEDS = [0, 1, 2, 3, 4]
FAMILIES = ("saturation", "twin")
N_SCEN = 3   # scenarios per family
N_ITEMS = 10  # items per scenario
QUICK = 400  # resamples for tests that do not go through gate1
SHA = "a" * 64          # the frozen held-out file's digest in these tests
SHA_SENS = "b" * 64     # the --hidden-exact-p 0 set's


def row(technique, seed, family, scen, item, gate=True, correct=True, kind="tier2", action=None, model=None):
    r = {"item_id": f"{family}-{scen}/c{item}/review", "model_id": model or f"m-{technique}-{seed}",
         "technique": technique, "seed": seed, "family": family, "scenario": f"{family}-{scen}",
         "session": None, "config": None, "kind": kind,
         "gate_passed": gate, "correct": correct, "grounded_correct": gate and correct}
    if kind == "tier2":
        r["action"] = action or ("confirm" if correct else "reject")
        r["constant_correct"] = {"reject": item % 4 == 0, "confirm_from": item % 2 == 1, "confirm_to": False}
    else:
        r["item_id"] = f"{family}-{scen}/explain/t{item}"
        r["template"] = f"t{item % 2}"
        r["answer_key"] = item % 3
    return r


def arm(technique, rate_of, seeds=SEEDS, kind="tier2"):
    """Every seed answers every item; item i of a scenario is grounded-correct iff i < rate_of(seed, family, s)."""
    return [row(technique, s, f, c, i, correct=i < rate_of(s, f, c), kind=kind)
            for s in seeds for f in FAMILIES for c in range(N_SCEN) for i in range(N_ITEMS)]


def rl_good(s, f, c):
    return 8 + (s + c) % 2       # 8 or 9 of 10


def distill_mid(s, f, c):
    return 4 + (s + c) % 2       # 4 or 5 of 10


RL_ROWS = arm("grpo", rl_good)
D_ROWS = arm("distill-answer", distill_mid)


def h2(rl=None, d=None, **kw):
    kw.setdefault("distill_technique", "distill-answer")
    kw.setdefault("heldout_sha256", SHA)
    kw.setdefault("n_resamples", QUICK)
    return G.h2_test(RL_ROWS if rl is None else rl, D_ROWS if d is None else d, **kw)


def h4s(p1, p2, tau1=0.8, tau2=0.8):
    """Planted (tau, p) per tier for the private decision rule ``G._decide``."""
    return {1: (tau1, p1), 2: (tau2, p2)}


CONFIGS = [f"c{i}" for i in range(6)]


def t1_rows(errors):
    """10 tier-1 rows of one stratum, 5 positive, the first ``errors`` predictions flipped."""
    return [{"y_true": j % 2, "y_pred": (j % 2) ^ int(j < errors), "p_causal": float((j % 2) ^ int(j < errors)),
             "h1_stratum": "s1"} for j in range(10)]


def real_h4(agree1=True, agree2=True):
    """Real h4.h4_tier results on 6 configurations: same ranking on both sides (tau 1, exact p = 1/720) or the
    real ranking reversed (p = 1)."""
    def order(i, agree):
        return i if agree else 5 - i
    t1 = h4.h4_tier({c: {0: t1_rows(i)} for i, c in enumerate(CONFIGS)},
                    {c: {0: t1_rows(order(i, agree1))} for i, c in enumerate(CONFIGS)}, tier=1, target={"s1": 1.0})
    t2 = h4.h4_tier({c: {0: [{"grounded_correct": j < i} for j in range(6)]} for i, c in enumerate(CONFIGS)},
                    {c: {0: [{"grounded_correct": j < order(i, agree2)} for j in range(6)]}
                     for i, c in enumerate(CONFIGS)}, tier=2)
    return {1: t1, 2: t2}


ITEMS = sorted({r["item_id"] for r in RL_ROWS})
ITEMSET = G.expected_item_set_sha256(ITEMS)


def gate(h2r, h4r=None, **kw):
    kw.setdefault("distill_technique", h2r.distill_technique if isinstance(h2r, G.H2Result) else "distill-answer")
    kw.setdefault("expected_heldout_sha256", SHA)
    kw.setdefault("expected_item_set_sha256", ITEMSET)
    return G.gate1(h2r, real_h4() if h4r is None else h4r, **kw)


class TestH2Statistic(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.full = h2(n_resamples=S.N_RESAMPLES)

    def test_planted_advantage_hand_values(self):
        r = self.full
        # per family, (s + c) is odd in 7 of the 15 (seed, scenario) cells (c = 0: s = 1, 3; c = 1: s = 0, 2, 4;
        # c = 2: s = 1, 3): RL (8 * 8 + 9 * 7) / 150, distillation (4 * 8 + 5 * 7) / 150
        self.assertAlmostEqual(r.rl_rate, 127 / 150, places=12)
        self.assertAlmostEqual(r.distill_rate, 67 / 150, places=12)
        self.assertAlmostEqual(r.observed, 0.40, places=12)
        self.assertGreater(r.ci_low, 0)
        self.assertTrue(r.unadjusted_holds)
        self.assertEqual(r.n_items, 2 * N_SCEN * N_ITEMS)
        self.assertEqual(r.n_scenarios, 2 * N_SCEN)
        self.assertEqual(r.families, {"saturation": 30, "twin": 30})
        self.assertEqual(r.seeds_rl, SEEDS)
        self.assertEqual(r.per_seed_rate["rl"][0], (8 + 9 + 8 + 8 + 9 + 8) / 60)
        self.assertEqual(r.rule, G.H2_RULE)

    def test_zero_effect_refuted(self):
        r = h2(d=arm("distill-answer", rl_good))
        self.assertEqual(r.observed, 0.0)
        self.assertLessEqual(r.ci_low, 0)
        self.assertGreaterEqual(r.ci_high, 0)
        self.assertFalse(r.unadjusted_holds)

    def test_ties_at_zero_count_against_h2(self):
        # discrete rates: under a zero effect many resamples are exactly 0; they count on the null side (<= 0)
        r = h2(d=arm("distill-answer", rl_good), n_resamples=2000)
        s = r.bootstrap.samples
        self.assertGreater(int(np.sum(s == 0)), 100)
        self.assertEqual(r.p_greater, (1 + np.sum(s <= 0)) / (1 + s.size))
        self.assertGreater(r.p_greater, (1 + np.sum(s < 0)) / (1 + s.size))

    def test_negative_effect_refuted(self):
        r = h2(rl=arm("grpo", distill_mid), d=arm("distill-answer", rl_good))
        self.assertAlmostEqual(r.observed, -0.40, places=12)
        self.assertLess(r.ci_high, 0)
        self.assertFalse(r.unadjusted_holds)
        self.assertGreater(r.p_greater, 0.5)
        self.assertEqual(r.p_value, 1.0)  # min(1, 2 p_greater): capped

    def test_p_is_inversion_of_two_sided_interval(self):
        b = self.full.bootstrap
        s = b.samples
        self.assertEqual(self.full.p_greater, (1 + np.sum(s <= 0)) / (1 + s.size))
        self.assertEqual(self.full.p_value, min(1.0, 2 * self.full.p_greater))
        # a weak effect: p and the bound must agree at every level (p is the stricter by the +1)
        weak = h2(rl=arm("grpo", lambda s_, f, c: 5 + (s_ + c) % 2 + (c == 0)), d=arm("distill-answer", distill_mid),
                  n_resamples=2000)
        for r in (self.full, weak):
            for a in (0.001, 0.01, 0.025, 0.05, 0.1, 0.2, 0.5):
                if r.p_value < a:
                    self.assertGreater(r.bootstrap.lower_bound(1 - a / 2), 0, (r.p_value, a))
                if r.bootstrap.lower_bound(1 - a / 2) <= 0:
                    self.assertGreaterEqual(r.p_value, a)
        self.assertTrue(0.0005 < weak.p_value < 0.9, weak.p_value)

    def test_deterministic(self):
        a, b = h2(seed=7), h2(seed=7)
        np.testing.assert_array_equal(a.bootstrap.samples, b.bootstrap.samples)
        self.assertEqual((a.ci_low, a.ci_high, a.p_value), (b.ci_low, b.ci_high, b.p_value))
        c = h2(seed=8)
        self.assertFalse(np.array_equal(a.bootstrap.samples, c.bootstrap.samples))

    def test_matched_pairing(self):
        r = h2(pairing="matched")
        self.assertAlmostEqual(r.observed, 0.40, places=12)
        self.assertEqual(r.pairing, "matched")

    def test_arm_stratified_design_draws_each_arms_seeds(self):
        # both arms get exactly n_seeds seed draws crossed with the same scenario draw, so equal row counts;
        # pooling (arm, seed) keys in a plain HierarchicalDesign would not
        arms = ["rl"] * 5 * 4 + ["d"] * 3 * 4
        seeds = [s for s in range(5) for _ in range(4)] + [s for s in range(3) for _ in range(4)]
        scen = [f"sc{i % 4}" for i in range(20)] + [f"sc{i % 4}" for i in range(12)]
        des = G.ArmStratifiedDesign(arms, seeds, scen)
        rng = np.random.default_rng(0)
        repeated = 0
        for _ in range(200):
            idx = des.sample(rng)
            repeated += len({seeds[i] for i in idx if arms[i] == "rl"}) < 5  # seeds drawn with replacement
            n_rl = sum(arms[i] == "rl" for i in idx)
            self.assertEqual(n_rl, 5 * 4)
            self.assertEqual(len(idx) - n_rl, 3 * 4)
            self.assertEqual(sorted(scen[i] for i in idx if arms[i] == "rl")[::5],
                             sorted(scen[i] for i in idx if arms[i] == "d")[::3])
        self.assertGreater(repeated, 150)
        pooled = S.HierarchicalDesign(list(zip(arms, seeds)), scen)
        counts = {sum(arms[i] == "rl" for i in pooled.sample(rng)) for _ in range(200)}
        self.assertGreater(len(counts), 1)


class TestGate1Holm(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.base = h2(n_resamples=S.N_RESAMPLES)

    def g(self, p_h2, p1, p2, tau1=0.8, tau2=0.8, rule="d13", boot=None):
        out = G._decide(p_h2, boot or self.base.bootstrap, h4s(p1, p2, tau1, tau2), h4_rule=rule)
        self.assertEqual([out.p_adjusted["H2"], out.p_adjusted["H4"]], S.holm([p_h2, max(p1, p2)]))
        return out

    def test_both_pass(self):
        out = self.g(0.001, 0.01, 0.02)
        self.assertEqual((out.h2["verdict"], out.h4["verdict"]), ("holds", "holds"))
        self.assertTrue(out.real_testbed_scope)
        self.assertEqual(out.h2["alpha_effective"], 0.025)
        self.assertEqual(out.h4["tiers"][2]["alpha_compared"], 0.025)

    def test_h2_alone(self):
        out = self.g(0.001, 0.3, 0.4)
        self.assertEqual((out.h2["verdict"], out.h4["verdict"]), ("holds", "refuted"))
        self.assertFalse(out.real_testbed_scope)
        self.assertAlmostEqual(out.p_adjusted["H2"], 0.002)

    def test_h4_alone(self):
        out = self.g(0.5, 0.001, 0.002)
        self.assertEqual((out.h2["verdict"], out.h4["verdict"]), ("refuted", "holds"))
        self.assertTrue(out.real_testbed_scope)
        self.assertEqual(out.h2["alpha_effective"], 0.05)  # H4 rejected first -> H2 tested at alpha

    def test_neither(self):
        out = self.g(0.5, 0.3, 0.4)
        self.assertEqual((out.h2["verdict"], out.h4["verdict"]), ("refuted", "refuted"))
        self.assertIsNone(out.h2["alpha_effective"])
        self.assertIsNone(out.h2["lower_bound"])

    def test_holm_step_two_rescues_h2(self):
        # p_H4 = 0.02 rejected at alpha/2; H2 (0.04) then tested at alpha: holds under Holm, not under Bonferroni
        out = self.g(0.04, 0.01, 0.02)
        self.assertEqual(out.h2["verdict"], "holds")
        self.assertEqual(out.h2["alpha_effective"], 0.05)
        self.assertAlmostEqual(out.p_adjusted["H2"], 0.04)

    def test_holm_stops(self):
        out = self.g(0.04, 0.03, 0.03)
        self.assertEqual(out.h2["verdict"], "refuted")
        self.assertIsNone(out.h2["alpha_effective"])
        self.assertAlmostEqual(out.p_adjusted["H2"], 0.06)

    def test_h4_intersection_union_uses_the_larger_tier_p(self):
        out = self.g(0.04, 0.001, 0.03)  # tier 2 p = 0.03 is H4's member p
        self.assertEqual(out.p_raw["H4"], 0.03)
        self.assertEqual(out.h4["tiers"][1]["verdict"], "holds")
        self.assertEqual(out.h4["tiers"][2]["verdict"], "refuted")
        self.assertEqual(out.h4["verdict"], "refuted")

    def test_rules_differ_only_in_the_d13_zone(self):
        # H2 rejected first; tier p in [alpha/2, alpha): Holm step 2 holds, D-13 "refuted at alpha/2" refutes
        d13, holm = self.g(0.001, 0.03, 0.03, rule="d13"), self.g(0.001, 0.03, 0.03, rule="holm")
        self.assertEqual(d13.h4["verdict"], "refuted")
        self.assertEqual(holm.h4["verdict"], "holds")
        self.assertEqual(d13.h4_verdict_by_rule, {"d13": "refuted", "holm": "holds"})
        self.assertFalse(d13.real_testbed_scope)
        self.assertTrue(holm.real_testbed_scope)
        self.assertTrue(d13.h4["holm_holds"])
        # elsewhere they agree
        for args in [(0.001, 0.01, 0.02), (0.5, 0.001, 0.002), (0.5, 0.3, 0.4), (0.04, 0.03, 0.03)]:
            a, b = self.g(*args, rule="d13"), self.g(*args, rule="holm")
            self.assertEqual(a.h4["verdict"], b.h4["verdict"], args)

    def test_d13_hold_implies_holm_hold(self):
        for p_h2 in (0.0001, 0.01, 0.03, 0.2, 0.9):
            for p in (0.001, 0.01, 0.024):
                out = self.g(p_h2, p, p)
                self.assertEqual(out.h4["verdict"], "holds")
                self.assertTrue(out.h4["holm_holds"], (p_h2, p))

    def test_partial_and_scope_follow_tier_two(self):
        out = self.g(0.001, 0.001, 0.001, tau1=0.8, tau2=0.5)
        self.assertEqual(out.h4["tiers"][2]["verdict"], "partial")
        self.assertEqual(out.h4["verdict"], "partial")
        self.assertFalse(out.real_testbed_scope)
        out = self.g(0.001, 0.3, 0.001)  # tier 1 refuted, tier 2 holds: H4 refuted, H2's scope still extends
        self.assertEqual(out.h4["verdict"], "refuted")
        self.assertTrue(out.real_testbed_scope)

    def test_boundaries_are_strict(self):
        # H2 alone at exactly alpha/2 at step 1: adjusted p = alpha, not < alpha
        out = self.g(0.025, 0.3, 0.3)
        self.assertEqual(out.p_adjusted["H2"], 0.05)
        self.assertEqual(out.h2["verdict"], "refuted")
        # H2 at exactly alpha at step 2
        out = self.g(0.05, 0.01, 0.01)
        self.assertEqual(out.h2["alpha_effective"], 0.05)
        self.assertEqual(out.h2["verdict"], "refuted")
        # H4 at exactly alpha/2: Holm does not reject it at step 1, so H2 is never tested at alpha
        out = self.g(0.03, 0.025, 0.025)
        self.assertIsNone(out.h2["alpha_effective"])
        self.assertEqual(out.h2["verdict"], "refuted")
        self.assertEqual(out.h4["tiers"][1]["verdict"], "refuted")  # d13: p >= alpha/2 refutes

    def test_tie_goes_to_h2_first(self):
        out = self.g(0.02, 0.02, 0.02)
        self.assertEqual(out.h2["alpha_effective"], 0.025)
        self.assertEqual(out.h2["verdict"], "holds")

    def test_reported_bound_is_the_holm_level_quantile(self):
        s = np.random.default_rng(3).normal(0.1, 0.05, 10_000)  # continuous, so neighbouring quantiles differ
        boot = S.BootstrapResult(0.1, s, *np.quantile(s, [0.025, 0.975]), 0.05)
        for args, a_eff in (((0.001, 0.3, 0.3), 0.025), ((0.04, 0.001, 0.001), 0.05)):
            out = self.g(*args, boot=boot)
            self.assertEqual(out.h2["alpha_effective"], a_eff)
            self.assertAlmostEqual(out.h2["lower_bound"], float(np.quantile(s, a_eff / 2)), places=12)
            self.assertNotAlmostEqual(out.h2["lower_bound"], float(np.quantile(s, a_eff)), places=6)
            self.assertAlmostEqual(out.h2["holds_level"], 1 - a_eff)
            # favours_distillation reads the unadjusted two-sided 95% interval's upper end
            self.assertAlmostEqual(out.h2["upper_bound_95"], float(np.quantile(s, 0.975)), places=12)
            self.assertNotAlmostEqual(out.h2["upper_bound_95"], float(np.quantile(s, 0.95)), places=6)

    def test_bound_agrees_reports_disagreement(self):
        neg = h2(rl=arm("grpo", distill_mid), d=arm("distill-answer", rl_good))
        out = self.g(0.001, 0.3, 0.3, boot=neg.bootstrap)  # a planted p that its samples do not support
        self.assertEqual(out.h2["verdict"], "holds")
        self.assertFalse(out.h2["bound_holds"])
        self.assertFalse(out.h2["bound_agrees"])

    def test_real_computation_bound_agrees(self):
        out = gate(self.base)
        self.assertEqual(out.h2["verdict"], "holds")
        self.assertEqual(out.h4["verdict"], "holds")
        self.assertTrue(out.real_testbed_scope)
        self.assertEqual(out.h4["tiers"][2]["p_raw"], 1 / 720)
        self.assertTrue(out.h2["bound_agrees"])
        self.assertGreater(out.h2["lower_bound"], 0)
        self.assertFalse(out.h2["favours_distillation"])
        self.assertIn("H4: α/2", out.rules["multiplicity"])
        neg = h2(rl=arm("grpo", distill_mid), d=arm("distill-answer", rl_good), n_resamples=S.N_RESAMPLES)
        out = gate(neg)
        self.assertEqual(out.h2["verdict"], "refuted")
        self.assertTrue(out.h2["favours_distillation"])
        self.assertTrue(out.h2["bound_agrees"])


class TestRefusals(unittest.TestCase):
    def refused(self, msg, rl=None, d=None, **kw):
        with self.assertRaises(G.Gate1Error) as cm:
            h2(rl, d, **kw)
        self.assertIn(msg, str(cm.exception))
        return cm.exception

    def edited(self, i, **changes):
        rows = [dict(r) for r in RL_ROWS]
        rows[i].update(changes)
        return rows

    def test_empty(self):
        self.refused("RL: no rows", rl=[])

    def test_missing_field(self):
        rows = [dict(r) for r in RL_ROWS]
        del rows[3]["grounded_correct"]
        self.refused("missing field(s) ['grounded_correct']", rl=rows)
        rows = [dict(r) for r in RL_ROWS]
        del rows[3]["constant_correct"]
        self.refused("missing field(s) ['constant_correct']", rl=rows)

    def test_wrong_kind(self):
        self.refused("kind 'explain', expected 'tier2'", rl=self.edited(0, kind="explain"))

    def test_wrong_technique(self):
        self.refused("technique 'distill-answer', expected 'grpo'", rl=self.edited(0, technique="distill-answer"))
        self.refused("technique 'distill-answer', expected 'distill-reasoning'", distill_technique="distill-reasoning")

    def test_non_heldout_family(self):
        self.refused("family 'linear' is not a held-out simulated family", rl=self.edited(0, family="linear"))

    def test_real_keys(self):
        self.refused("carries real-set keys", rl=self.edited(0, session="s1"))

    def test_seed_not_int(self):
        self.refused("model seed '0' is not an integer", rl=self.edited(0, seed="0"))

    def test_non_bool(self):
        self.refused("`gate_passed` must be a bool", rl=self.edited(0, gate_passed=1))

    def test_inconsistent_grounded_correct(self):
        self.refused("grounded_correct != gate_passed and correct", rl=self.edited(0, gate_passed=False))

    def test_two_checkpoints_one_seed(self):
        self.refused("seed 0 has two checkpoints", rl=self.edited(1, model_id="other"))

    def test_one_checkpoint_for_two_seeds(self):
        rows = [dict(r, model_id="m-grpo-0") if r["seed"] == 1 else r for r in RL_ROWS]
        self.refused("is scored under seeds 0 and 1", rl=rows)

    def test_one_checkpoint_in_both_arms(self):
        d = [dict(r, model_id=f"m-grpo-{r['seed']}") for r in D_ROWS]
        self.refused("appear in both arms", d=d)

    def test_one_adapter_for_two_seeds(self):
        rows = [dict(r, model_id=f"qwen+run{r['seed']}@deadbeef0000") for r in RL_ROWS]
        self.refused("adapter 'deadbeef0000' (model_id suffix after '@') is scored under seeds 0 and 1", rl=rows)
        ok = [dict(r, model_id=f"qwen+run{r['seed']}@{r['seed']:012x}") for r in RL_ROWS]
        self.assertEqual(h2(rl=ok).seeds_rl, SEEDS)
        d = [dict(r, model_id=f"qwen+d{r['seed']}@{r['seed']:012x}") for r in D_ROWS]
        self.refused("adapter(s) ['000000000000', '000000000001', '000000000002', '000000000003', '000000000004'] "
                     "appear in both arms", rl=ok, d=d)
        # a repo@revision pin is not P-09's suffix: distinct checkpoints with one revision name pass
        rl_pin = [dict(r, model_id=f"org/rl-s{r['seed']}@main") for r in RL_ROWS]
        d_pin = [dict(r, model_id=f"org/d-s{r['seed']}@main") for r in D_ROWS]
        self.assertEqual(h2(rl=rl_pin, d=d_pin).seeds_rl, SEEDS)
        self.assertIsNone(G._adapter("qwen+run0@DEADBEEF0000"))
        self.assertIsNone(G._adapter("qwen@deadbeef0000"))

    def test_heldout_sha256_required(self):
        self.refused("heldout_sha256 must be a lowercase hex sha256", heldout_sha256="abc")

    def test_item_two_scenarios(self):
        rows = [dict(r) for r in RL_ROWS]
        j = next(k for k, r in enumerate(rows) if r["seed"] == 1 and r["item_id"] == rows[0]["item_id"])
        rows[j]["scenario"] = "twin-0"
        self.refused("has two scenarios/families", rl=rows)

    def test_duplicate_row(self):
        self.refused("duplicate row for item", rl=RL_ROWS + [dict(RL_ROWS[0])])

    def test_too_few_seeds(self):
        self.refused("4 seed(s) [0, 1, 2, 3]; at least 5 needed", rl=[r for r in RL_ROWS if r["seed"] != 4])
        self.assertEqual(h2(rl=[r for r in RL_ROWS if r["seed"] != 4], min_seeds=4).seeds_rl, [0, 1, 2, 3])

    def test_seed_item_set_mismatch(self):
        rows = [r for r in RL_ROWS if not (r["seed"] == 2 and r["item_id"] == RL_ROWS[0]["item_id"])]
        self.refused("seed 2 covers a different item set", rl=rows)

    def test_arm_item_set_mismatch(self):
        drop = RL_ROWS[0]["item_id"]
        self.refused("the arms answer different item sets", rl=[r for r in RL_ROWS if r["item_id"] != drop])

    def test_arm_scenario_mismatch(self):
        rows = [dict(r, scenario="saturation-9") if r["item_id"] == RL_ROWS[0]["item_id"] else r for r in RL_ROWS]
        self.refused("has different scenario/family in the two arms", rl=rows)

    def test_matched_needs_equal_seeds(self):
        d = [dict(r, seed=r["seed"] + 10, model_id=r["model_id"] + "x") for r in D_ROWS]
        self.refused("pairing='matched' needs the same seed ids", d=d, pairing="matched")
        self.assertEqual(h2(d=d).seeds_distill, [10, 11, 12, 13, 14])

    def test_missing_family(self):
        rl = [r for r in RL_ROWS if r["family"] == "twin"]
        d = [r for r in D_ROWS if r["family"] == "twin"]
        self.refused("not every held-out family", rl=rl, d=d)
        self.assertEqual(h2(rl=rl, d=d, require_all_families=False).families, {"twin": 30})

    def test_bad_arguments(self):
        self.refused("distill_technique must be one of", distill_technique="distill")
        self.refused("pairing must be one of", pairing="paired")
        self.refused("analysis must be one of", analysis="other")
        self.refused("min_seeds must be an integer >= 2", min_seeds=1)
        self.refused("alpha must be in (0, 1)", alpha=1.0)

    def test_explain_guards(self):
        ex = arm("grpo", rl_good, kind="explain")
        self.refused("give Explain rows for both arms or for neither", rl_explain_rows=ex)
        dex = arm("distill-answer", distill_mid, kind="explain")
        self.refused("kind 'tier2', expected 'explain'", rl_explain_rows=[dict(r, kind="tier2") for r in ex],
                     distill_explain_rows=dex)
        self.refused("missing field(s) ['template', 'answer_key']", rl_explain_rows=RL_ROWS, distill_explain_rows=dex)
        dex3 = [dict(r, seed=r["seed"] + 10, model_id=r["model_id"] + "x") for r in dex]
        self.refused("Explain rows come from different seeds", rl_explain_rows=ex, distill_explain_rows=dex3)

    def test_audit_guards(self):
        self.refused("give `audit` together with `audit_arms`", audit=AUDIT)
        self.refused("audit_arms must map exactly", audit=AUDIT, audit_arms={"rl": "rl"})
        self.refused("arm 'x' (rl) is not in the audit result", audit=AUDIT, audit_arms={"rl": "x", "distill": "d"})
        bad = {**AUDIT, "arms": {**AUDIT["arms"], "rl": {**AUDIT["arms"]["rl"], "technique": "sft"}}}
        self.refused("has technique 'sft', the rl arm is 'grpo'", audit=bad, audit_arms={"rl": "rl", "distill": "d"})
        self.refused("not an audit.score result", audit={}, audit_arms={"rl": "rl", "distill": "d"})
        none = {**AUDIT, "arms": {**AUDIT["arms"], "d": {k: v for k, v in AUDIT["arms"]["d"].items() if k != "technique"}}}
        self.refused("records no technique", audit=none, audit_arms={"rl": "rl", "distill": "d"})


class TestGate1Refusals(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.base = h2(n_resamples=S.N_RESAMPLES)
        cls.h4 = real_h4()

    def refused(self, msg, h2r=None, h4r=None, **kw):
        with self.assertRaises(G.Gate1Error) as cm:
            gate(self.base if h2r is None else h2r, self.h4 if h4r is None else h4r, **kw)
        self.assertIn(msg, str(cm.exception))
        return str(cm.exception)

    def test_base_is_confirmatory(self):
        self.assertTrue(self.base.confirmatory)
        self.assertEqual(self.base.not_confirmatory_because, [])
        self.assertEqual(self.base.seed, G.BOOTSTRAP_SEED)
        self.assertEqual((self.base.min_seeds, self.base.require_all_families, self.base.heldout_sha256),
                         (5, True, SHA))

    def knob(self, msg, **kw):
        kw.setdefault("n_resamples", S.N_RESAMPLES)
        r = h2(**kw)
        self.assertFalse(r.confirmatory)
        self.assertTrue(any(msg in w for w in r.not_confirmatory_because), r.not_confirmatory_because)
        e = self.refused(msg, h2r=r)
        self.assertIn("not the registered (confirmatory) configuration", e)

    def test_each_registered_knob(self):
        self.knob("analysis 'sensitivity_hidden_exact_p0' is exploratory", analysis=G.SENSITIVITY)
        self.knob("rl_technique 'dpo' is not 'grpo'", rl=[dict(r, technique="dpo") for r in RL_ROWS],
                  rl_technique="dpo")
        self.knob("pairing 'matched' is a sensitivity design", pairing="matched")
        self.knob("RL arm has 4 seeds", rl=[r for r in RL_ROWS if r["seed"] != 4], min_seeds=4)
        self.knob("distillation arm has 4 seeds", d=[r for r in D_ROWS if r["seed"] != 4], min_seeds=4)
        self.knob("min_seeds 4 < 5", min_seeds=4)
        self.knob("require_all_families=False", require_all_families=False)
        self.knob("are not every held-out family", rl=[r for r in RL_ROWS if r["family"] == "twin"],
                  d=[r for r in D_ROWS if r["family"] == "twin"], require_all_families=False)
        self.knob("alpha 0.1 is not 0.05", alpha=0.1)
        self.knob("400 resamples; the plan registers 10000", n_resamples=QUICK)
        self.knob("bootstrap seed 1 is not the module's fixed BOOTSTRAP_SEED", seed=1)

    def test_comparator_must_be_the_declared_one(self):
        self.refused("compares against 'distill-answer'; the declared comparator is 'distill-reasoning'",
                     distill_technique="distill-reasoning")
        self.refused("distill_technique must be one of", distill_technique="distill")

    def test_d24_note_on_distill_reasoning(self):
        r = h2(d=[dict(x, technique="distill-reasoning") for x in D_ROWS], distill_technique="distill-reasoning",
               n_resamples=S.N_RESAMPLES)
        self.assertEqual(gate(r).notes, [G.D24_NOTE])
        self.assertEqual(gate(self.base).notes, [])

    def test_heldout_digest(self):
        self.refused("not the frozen held-out file " + SHA_SENS, expected_heldout_sha256=SHA_SENS)
        sens = h2(heldout_sha256=SHA_SENS, n_resamples=S.N_RESAMPLES)  # sensitivity rows labelled primary
        self.assertTrue(sens.confirmatory)
        self.refused("computed on held-out file " + SHA_SENS, h2r=sens)
        self.refused("expected_heldout_sha256 must be a lowercase hex sha256", expected_heldout_sha256="A" * 64)

    def test_exactly_five_seeds(self):
        seven = list(range(7))
        self.knob("RL arm has 7 seeds; Tasks 1.6/1.8 register exactly \"5 seeds\"", rl=arm("grpo", rl_good, seven))
        self.knob("distillation arm has 7 seeds", d=arm("distill-answer", distill_mid, seven))

    def test_item_set_bound(self):
        drop = [r for r in RL_ROWS if not r["scenario"].endswith("-2")], [r for r in D_ROWS if not r["scenario"].endswith("-2")]
        sub = h2(rl=drop[0], d=drop[1], n_resamples=S.N_RESAMPLES)
        self.assertTrue(sub.confirmatory)  # a uniform subset passes every row guard
        self.assertEqual(sub.n_items, 40)
        self.refused("item set (40 items", h2r=sub)
        # the --hidden-exact-p 0 set: the same scenario keys, overlapping item ids, but some scenarios with other
        # candidates (here scenario *-1's), labelled with the primary file's digest
        def sens(r):
            return dict(r, item_id=r["item_id"].replace("/c", "/k")) if r["scenario"].endswith("-1") else r
        sens_rows = [sens(r) for r in RL_ROWS], [sens(r) for r in D_ROWS]
        self.assertEqual({r["scenario"] for r in sens_rows[0]}, {r["scenario"] for r in RL_ROWS})
        self.assertTrue({r["item_id"] for r in sens_rows[0]} & set(ITEMS))
        sens = h2(rl=sens_rows[0], d=sens_rows[1], heldout_sha256=SHA, n_resamples=S.N_RESAMPLES)
        self.assertTrue(sens.confirmatory)
        self.refused("is not the frozen held-out review item set", h2r=sens)
        self.refused("expected_item_set_sha256 must be a lowercase hex sha256", expected_item_set_sha256="x")
        self.assertEqual(self.base.item_set_sha256, ITEMSET)

    def test_descriptive_fields_are_digested(self):
        self.refused("digest does not match", h2r=dataclasses.replace(self.base, rl_rate=0.99))
        self.refused("digest does not match", h2r=dataclasses.replace(self.base, confirmatory=False))
        sec = json.loads(json.dumps(self.base.secondaries))
        sec["review"]["rl"]["decision_accuracy"] = 0.123
        self.refused("digest does not match", h2r=dataclasses.replace(self.base, secondaries=sec))

    def test_to_dict_round_trip(self):
        d = json.loads(json.dumps(self.base.to_dict()))
        back = G.H2Result.from_dict(d)
        self.assertEqual(back.digest, self.base.digest)
        self.assertEqual(G._digest(back), self.base.digest)
        out = gate(back)
        self.assertEqual(out.h2["verdict"], "holds")
        g = json.loads(json.dumps(out.to_dict()))
        self.assertEqual(g["h4"]["tiers"]["2"]["verdict"], "holds")
        self.assertEqual(g["p_adjusted"], out.p_adjusted)
        d["p_value"] = 0.0001
        self.refused("p_value = 0.0001 does not follow", h2r=G.H2Result.from_dict(d))
        for broken in ({k: v for k, v in d.items() if k != "bootstrap"}, {**d, "extra": 1},
                       {**d, "bootstrap": {"observed": 0.1}}):
            with self.assertRaises(G.Gate1Error) as cm:
                G.H2Result.from_dict(broken)
            self.assertIn("not an H2Result.to_dict() record", str(cm.exception))

    def test_stored_numbers_are_recomputed(self):
        for f, v in (("p_value", 0.0001), ("p_greater", 0.00005), ("ci_low", 0.5), ("ci_high", 0.9)):
            self.refused(f"h2_result.{f} = {v!r} does not follow from its bootstrap samples",
                         h2r=dataclasses.replace(self.base, **{f: v}))
        self.refused("h2_result.observed = 0.9 differs", h2r=dataclasses.replace(self.base, observed=0.9))
        self.refused("is not a stats.BootstrapResult", h2r=dataclasses.replace(self.base, bootstrap=None))
        short = dataclasses.replace(self.base.bootstrap, samples=self.base.bootstrap.samples[:100])
        self.refused("holds 100 samples, not 10000", h2r=dataclasses.replace(self.base, bootstrap=short))

    def test_digest_binds_everything_else(self):
        self.refused("digest does not match", h2r=dataclasses.replace(self.base, n_items=1))
        # a forged sample set with its numbers recomputed consistently still fails the digest
        b = self.base.bootstrap
        s = b.samples + 0.5
        forged_b = dataclasses.replace(b, samples=s)
        pg = S.p_value_greater(s, 0.0)
        lo, hi = (float(v) for v in np.quantile(s, [0.025, 0.975]))
        forged = dataclasses.replace(self.base, bootstrap=forged_b, p_greater=pg, p_value=min(1.0, 2 * pg),
                                     ci_low=lo, ci_high=hi)
        self.refused("digest does not match", h2r=forged)
        # the samples themselves are digested: a reordered sample set leaves every recomputed number unchanged
        perm = dataclasses.replace(self.base, bootstrap=dataclasses.replace(b, samples=b.samples[::-1].copy()))
        self.refused("digest does not match", h2r=perm)

    def test_not_h2result(self):
        self.refused("must be an H2Result", h2r={"p_value": 0.01})

    def test_expected_item_set_helper(self):
        recs = [{"id": i, "family": i.split("-")[0], "scenario": i.split("/")[0], "tier": 2, "task": "review"}
                for i in ITEMS]
        self.assertEqual(G.expected_item_set_sha256(recs), ITEMSET)
        self.assertEqual(G.expected_item_set_sha256(list(reversed(ITEMS))), ITEMSET)

        def bad(msg, rs):
            with self.assertRaises(G.Gate1Error) as cm:
                G.expected_item_set_sha256(rs)
            self.assertIn(msg, str(cm.exception))
        bad("is not a held-out family", [dict(recs[0], family="linear")] + recs[1:])
        bad("is a real-set record", [dict(recs[0], source="real")] + recs[1:])
        bad("H2's items are tier-2 review tasks", [dict(recs[0], task="explain")] + recs[1:])
        bad("H2's items are tier-2 review tasks", [dict(recs[0], tier=1)] + recs[1:])
        for t in (None, "x", "2", True, 2.0):
            bad("H2's items are tier-2 review tasks", [dict(recs[0], tier=t)] + recs[1:])
        bad("is not a tier-2 review id", ["saturation-0/explain/t1"])
        bad("is not a tier-2 review id", ["saturation-0/c1"])
        bad("duplicate review ids", ITEMS + ITEMS[:1])
        bad("the item set is empty", [])
        bad("expected a dataset record or an id string", [3])

    def test_h4_tiers(self):
        t1, t2 = self.h4[1], self.h4[2]
        self.refused("must map tiers 1 and 2", h4r={2: t2})
        self.refused("is not the tier-1 h4.H4TierResult", h4r={1: t2, 2: t2})
        self.refused("ranks by 'brier'; the registered tier-1 metric is 'macro_f1' (D-17)",
                     h4r={1: dataclasses.replace(t1, metric="brier"), 2: t2})
        self.refused("ranks by 'm'; the registered tier-2 metric", h4r={1: t1, 2: dataclasses.replace(t2, metric="m")})
        self.refused("has no reweighting target", h4r={1: dataclasses.replace(t1, target=None), 2: t2})
        self.refused("carries a reweighting target", h4r={1: t1, 2: dataclasses.replace(t2, target={"s1": 1.0})})
        self.refused("has no exact permutation result", h4r={1: t1, 2: dataclasses.replace(t2, exact=None)})
        self.refused("are not a valid p and tau", h4r={1: dataclasses.replace(t1, p_value=float("nan")), 2: t2})
        self.refused("p/tau differ from its exact test's", h4r={1: t1, 2: dataclasses.replace(t2, p_value=0.0001)})
        self.refused("p/tau differ from its exact test's", h4r={1: t1, 2: dataclasses.replace(t2, tau=0.5)})
        self.refused("configs ['c0'] are not the sorted", h4r={1: t1, 2: dataclasses.replace(t2, configs=["c0"])})

    def test_h4_numbers_recomputed_from_scores(self):
        rev = real_h4(agree2=False)
        self.assertEqual(gate(self.base, rev).h4["verdict"], "refuted")
        t2 = rev[2]
        forged = dataclasses.replace(t2, tau=1.0, p_value=1 / 720, exact=dataclasses.replace(t2.exact, tau=1.0,
                                                                                              p_value=1 / 720))
        self.refused("do not follow from its sim/real scores", h4r={1: rev[1], 2: forged})
        forged_tau = dataclasses.replace(t2, tau=0.9, exact=dataclasses.replace(t2.exact, tau=0.9))
        self.refused("stored tau=0.9", h4r={1: rev[1], 2: forged_tau})

    def test_bad_h4_rule(self):
        self.refused("h4_rule must be one of", h4_rule="bonferroni")


# --- secondaries on a tiny hand-checked example --------------------------------------------------------------------

def tiny_review(technique, spec):
    """spec: {seed: [(family, scenario, item, gate, correct, action), ...]}"""
    return [row(technique, s, f, c, i, gate=g, correct=k, action=a) for s, items in spec.items()
            for (f, c, i, g, k, a) in items]


# Two seeds x 4 items: saturation-0 items 0, 1; twin-0 items 2, 3. constant_correct: reject on item 0 only
# (item % 4 == 0), confirm_from on odd items.
TINY_RL = tiny_review("grpo", {
    0: [("saturation", 0, 0, True, True, "reject"), ("saturation", 0, 1, False, True, "confirm"),
        ("twin", 0, 2, True, False, "defer"), ("twin", 0, 3, True, True, "confirm")],
    1: [("saturation", 0, 0, True, True, "reject"), ("saturation", 0, 1, True, True, "confirm"),
        ("twin", 0, 2, True, False, "confirm"), ("twin", 0, 3, False, False, "defer")]})
TINY_D = tiny_review("distill-reasoning", {
    0: [("saturation", 0, 0, True, False, "defer"), ("saturation", 0, 1, True, True, "confirm"),
        ("twin", 0, 2, False, False, "undecided"), ("twin", 0, 3, True, False, "reject")],
    1: [("saturation", 0, 0, True, True, "reject"), ("saturation", 0, 1, False, False, "defer"),
        ("twin", 0, 2, True, True, "confirm"), ("twin", 0, 3, True, False, "reject")]})

AUDIT = {"seed": 7, "n": 100, "criteria": ["padded", "irrelevant"], "rubric_sha256": "ab",
         "arms": {"rl": {"model_id": "m", "technique": "grpo", "n": 100, "grounded_correct_rate": 0.6,
                         "grounded_correct_rate_flagged_as_fail": 0.5, "difference": -0.1,
                         "any_flag": {"count": 12, "share": 0.12},
                         "by_kind": {"tier2": {"n": 70, "grounded_correct_rate": 0.7,
                                               "grounded_correct_rate_flagged_as_fail": 0.6, "difference": -0.1}}},
                  "d": {"model_id": "m2", "technique": "distill-reasoning", "n": 100, "grounded_correct_rate": 0.4,
                        "grounded_correct_rate_flagged_as_fail": 0.38, "difference": -0.02,
                        "any_flag": {"count": 3, "share": 0.03},
                        "by_kind": {"tier2": {"n": 65, "grounded_correct_rate": 0.45,
                                              "grounded_correct_rate_flagged_as_fail": 0.4, "difference": -0.05}}}}}


class TestSecondaries(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        ex_rl = [row("grpo", s, f, 0, i, gate=True, correct=(i + s) % 2 == 0, kind="explain")
                 for s in (0, 1) for f in FAMILIES for i in range(2)]
        ex_d = [row("distill-reasoning", s, f, 0, i, gate=i == 0, correct=True, kind="explain")
                for s in (0, 1) for f in FAMILIES for i in range(2)]
        cls.r = G.h2_test(TINY_RL, TINY_D, distill_technique="distill-reasoning", heldout_sha256=SHA, min_seeds=2,
                          n_resamples=200,
                          rl_explain_rows=ex_rl, distill_explain_rows=ex_d,
                          audit=AUDIT, audit_arms={"rl": "rl", "distill": "d"})

    def test_review_rates_by_hand(self):
        rl, d = self.r.secondaries["review"]["rl"], self.r.secondaries["review"]["distill"]
        # RL grounded-correct: seed 0 items 0, 3; seed 1 items 0, 1 -> 4 / 8
        self.assertEqual(self.r.rl_rate, 0.5)
        self.assertEqual(rl["grounded_correct_rate"], 0.5)
        self.assertEqual(rl["gate_pass_rate"], 6 / 8)
        self.assertEqual(rl["decision_accuracy"], 5 / 8)
        self.assertEqual(rl["defer_rate"], 2 / 8)
        self.assertEqual(rl["undecided_rate"], 0.0)
        self.assertEqual(rl["actions"], {"confirm": 4, "defer": 2, "reject": 2})
        # constant reject correct on item 0: 2 of 8 rows; confirm_from on odd items: 4 of 8 (the majority decision)
        self.assertEqual(rl["constant_reject_accuracy"], 0.25)
        self.assertEqual(rl["majority_baseline"]["accuracy"], 0.5)
        self.assertEqual(rl["majority_baseline"]["decision"], "confirm_from")
        # distillation grounded-correct: seed 0 item 1; seed 1 items 0, 2 -> 3 / 8
        self.assertEqual(self.r.distill_rate, 0.375)
        self.assertEqual(d["gate_pass_rate"], 6 / 8)
        self.assertEqual(d["decision_accuracy"], 3 / 8)
        self.assertEqual(d["defer_rate"], 2 / 8)
        self.assertEqual(d["undecided_rate"], 1 / 8)
        self.assertEqual(self.r.observed, 0.125)
        self.assertEqual(self.r.per_seed_rate, {"rl": {0: 0.5, 1: 0.5}, "distill": {0: 0.25, 1: 0.5}})

    def test_per_family_by_hand(self):
        pf = self.r.secondaries["review"]["per_family"]
        self.assertEqual(sorted(pf), ["saturation", "twin"])
        # saturation: RL gc rows: s0 i0, s1 i0, s1 i1 -> 3/4; distill: s0 i1, s1 i0 -> 2/4
        self.assertEqual(pf["saturation"]["rl"]["grounded_correct_rate"], 0.75)
        self.assertEqual(pf["saturation"]["distill"]["grounded_correct_rate"], 0.5)
        self.assertEqual(pf["saturation"]["difference"]["observed"], 0.25)
        # twin: RL s0 i3 -> 1/4; distill s1 i2 -> 1/4: difference 0, unlike saturation's 0.25 and the overall 0.125
        self.assertEqual(pf["twin"]["rl"]["grounded_correct_rate"], 0.25)
        self.assertEqual(pf["twin"]["distill"]["grounded_correct_rate"], 0.25)
        self.assertEqual(pf["twin"]["difference"]["observed"], 0.0)
        self.assertEqual(pf["twin"]["rl"]["defer_rate"], 0.5)
        self.assertEqual(pf["twin"]["distill"]["gate_pass_rate"], 0.75)

    def test_explain_by_hand(self):
        ex = self.r.secondaries["explain"]
        # RL: correct iff (i + s) even -> 4 of 8, gate always passes; distill: gate iff i == 0 -> 4 of 8
        self.assertEqual(ex["rl"]["grounded_correct_rate"], 0.5)
        self.assertEqual(ex["distill"]["grounded_correct_rate"], 0.5)
        self.assertEqual(ex["distill"]["gate_pass_rate"], 0.5)
        self.assertEqual(ex["difference"]["observed"], 0.0)
        self.assertEqual(ex["per_family"]["twin"]["rl"]["n"], 4)

    def test_audit_next_to_h2(self):
        a = self.r.audit
        self.assertEqual(a["arms"]["rl"]["grounded_correct_rate_flagged_as_fail"], 0.5)
        self.assertEqual(a["arms"]["distill"]["review"]["grounded_correct_rate_flagged_as_fail"], 0.4)
        self.assertAlmostEqual(a["rl_minus_distill_flagged_as_fail"], 0.12)
        self.assertAlmostEqual(a["rl_minus_distill_flagged_as_fail_review"], 0.2)
        self.assertEqual(a["arms"]["rl"]["any_flag_share"], 0.12)
        self.assertEqual(a["rule"], G.AUDIT_RULE)


if __name__ == "__main__":
    unittest.main()
