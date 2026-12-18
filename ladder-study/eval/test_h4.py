"""H4: reweighted simulated ranking vs real with the exact Kendall p. Synthetic
rows only, every expected value computed by hand. Run:

    ladder-study/.venv/bin/python -m unittest discover -s ladder-study/eval
"""

import math
import os
import sys
import unittest
from fractions import Fraction

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import h4  # noqa: E402
import metrics as M  # noqa: E402
import stats as S  # noqa: E402

TOL = 1e-12


def row(y, yp, s="s1", p=None):
    """A scored tier-1 row; p_causal defaults to the prediction."""
    return {"y_true": y, "y_pred": yp, "p_causal": float(yp) if p is None else p, "h1_stratum": s}


def stratum(s, tp=0, fn=0, tn=0, fp=0):
    return ([row(1, 1, s)] * tp + [row(1, 0, s)] * fn + [row(0, 0, s)] * tn + [row(0, 1, s)] * fp)


def t2(rate_num, n=4):
    """n tier-2 rows, rate_num of them grounded-correct."""
    return [{"grounded_correct": i < rate_num} for i in range(n)]


# Toy flip. Each stratum holds 4 rows, 2 positive and 2 negative.
#   A: s1 perfect (tp 2, tn 2);           s2 one miss (tp 1, fn 1, tn 2)
#   B: s1 two errors (tp 1, fn 1, tn 1, fp 1); s2 perfect
# A beats B on s1, B beats A on s2.
A_ROWS = stratum("s1", tp=2, tn=2) + stratum("s2", tp=1, fn=1, tn=2)
B_ROWS = stratum("s1", tp=1, fn=1, tn=1, fp=1) + stratum("s2", tp=2, tn=2)

# Generated mix is 50/50 (4 + 4 rows), so the unweighted score is the 50/50 one.
#   A: tp 3, fn 1, tn 4, fp 0. F1+ = 6/(6+0+1) = 6/7; F1- = 8/(8+1+0) = 8/9;
#      macro = (6/7 + 8/9)/2 = 55/63.
#   B: tp 3, fn 1, tn 3, fp 1. F1+ = 6/8; F1- = 6/8; macro = 3/4.
A_5050, B_5050 = 55 / 63, 3 / 4
# Target {s1: 0.2, s2: 0.8}: each s1 row weighs 0.2/4 = 0.05, each s2 row 0.8/4 = 0.2.
#   A: tp = 2(.05) + 1(.2) = .3, fn = .2, tn = 2(.05) + 2(.2) = .5, fp = 0.
#      F1+ = .6/(.6+.2) = 3/4; F1- = 1/(1+.2) = 5/6; macro = (3/4 + 5/6)/2 = 19/24.
#   B: tp = .05 + .4 = .45, fn = .05, tn = .45, fp = .05.
#      F1+ = .9/(.9+.1) = 9/10; F1- = 9/10; macro = 9/10.
A_2080, B_2080 = 19 / 24, 9 / 10
FLIP = {"s1": 0.2, "s2": 0.8}
EVEN = {"s1": 0.5, "s2": 0.5}


def at_2080(rows):
    """The same rows at a 20/80 s1:s2 mix (each s2 row four times): unweighted, they score
    as the FLIP-weighted rows (A_2080, B_2080). A target must be the real runs' own mix."""
    return [r for r in rows if r["h1_stratum"] == "s1"] + [r for r in rows if r["h1_stratum"] == "s2"] * 4


A_REAL_2080, B_REAL_2080 = at_2080(A_ROWS), at_2080(B_ROWS)


class TestTier1Score(unittest.TestCase):
    def test_toy_flip_hand_values(self):
        self.assertAlmostEqual(h4.tier1_score(A_ROWS), A_5050, delta=TOL)
        self.assertAlmostEqual(h4.tier1_score(B_ROWS), B_5050, delta=TOL)
        self.assertAlmostEqual(h4.tier1_score(A_ROWS, target=EVEN), A_5050, delta=TOL)
        self.assertAlmostEqual(h4.tier1_score(B_ROWS, target=EVEN), B_5050, delta=TOL)
        self.assertAlmostEqual(h4.tier1_score(A_ROWS, target=FLIP), A_2080, delta=TOL)
        self.assertAlmostEqual(h4.tier1_score(B_ROWS, target=FLIP), B_2080, delta=TOL)
        self.assertGreater(A_5050, B_5050)
        self.assertLess(A_2080, B_2080)  # the order flips

    def test_matches_stratum_weights_semantics(self):
        w, rep = M.stratum_weights([r["h1_stratum"] for r in A_ROWS], FLIP)
        self.assertEqual(list(w), [0.05] * 4 + [0.2] * 4)
        self.assertEqual(rep, {"shares": {"s1": 0.2, "s2": 0.8}, "missing": [], "excluded": []})
        self.assertAlmostEqual(h4.tier1_score(A_ROWS, target=FLIP),
                               M.weighted_macro_f1([r["y_true"] for r in A_ROWS],
                                                   [r["y_pred"] for r in A_ROWS], w), delta=TOL)

    def test_brier_weighted(self):
        rows = [row(1, 1, "s1", p=0.9), row(0, 0, "s1", p=0.3), row(1, 1, "s2", p=0.6), row(0, 0, "s2", p=0.0)]
        # unweighted: (.01 + .09 + .16 + 0)/4 = .065
        self.assertAlmostEqual(h4.tier1_score(rows, "brier"), 0.065, delta=TOL)
        # s1 rows weigh .1 each, s2 rows .4 each: .1(.01 + .09) + .4(.16 + 0) = .074
        self.assertAlmostEqual(h4.tier1_score(rows, "brier", FLIP), 0.074, delta=TOL)

    def test_refusals(self):
        with self.assertRaisesRegex(ValueError, "unknown tier-1 metric"):
            h4.tier1_score(A_ROWS, "accuracy")
        with self.assertRaisesRegex(ValueError, "no tier-1 rows"):
            h4.tier1_score([])
        bad = A_ROWS[:3] + [{"y_true": 0, "y_pred": 0, "p_causal": 0.0}]
        with self.assertRaisesRegex(ValueError, "h1_stratum"):
            h4.tier1_score(bad, target=FLIP)
        self.assertAlmostEqual(h4.tier1_score(bad), 1.0, delta=TOL)  # unweighted needs no stratum

    def test_single_class_is_nan(self):
        self.assertTrue(math.isnan(h4.tier1_score(stratum("s1", tp=2, fn=1))))


class TestSeedAveraged(unittest.TestCase):
    def test_mean_per_config(self):
        out = h4.seed_averaged({"A": {0: 1.0, 1: 0.75, 2: 1.0}, "B": {0: 0.5, 1: 0.25}})
        self.assertAlmostEqual(out["A"], 11 / 12, delta=TOL)
        self.assertAlmostEqual(out["B"], 3 / 8, delta=TOL)

    def test_refuses_nan_none_and_no_seeds(self):
        for bad in (float("nan"), None, float("inf")):
            with self.assertRaisesRegex(ValueError, "'B' seed 1"):
                h4.seed_averaged({"A": {0: 1.0}, "B": {0: 0.5, 1: bad}})
        with self.assertRaisesRegex(ValueError, "no seeds"):
            h4.seed_averaged({"A": {}})


class TestH4Tier(unittest.TestCase):
    def test_toy_flip_through_h4_tier(self):
        # Real ranks A above B (the same rows, unweighted: 55/63 vs 3/4).
        sim = {"A": {0: A_ROWS}, "B": {0: B_ROWS}}
        real = {"A": {0: A_ROWS}, "B": {0: B_ROWS}}
        even = h4.h4_tier(sim, real, tier=1, target=EVEN)
        self.assertAlmostEqual(even.sim["A"], A_5050, delta=TOL)
        self.assertAlmostEqual(even.sim["B"], B_5050, delta=TOL)
        self.assertEqual(even.tau, 1.0)
        self.assertEqual(even.exact.p_exact, Fraction(1, 2))  # n = 2: S >= 1 in 1 of 2 orders
        # A real set at 50/50 with a 20/80 target: the target is not the real mix (final review of #111).
        with self.assertRaisesRegex(ValueError, "not the real h1_stratum mix.*has shares"):
            h4.h4_tier(sim, real, tier=1, target=FLIP)
        # The real set at 20/80 (target = its mix): reweighting flips the simulated ranking to
        # match the real one -- B above A on both sides.
        real_flip = {"A": {0: A_REAL_2080}, "B": {0: B_REAL_2080}}
        flip = h4.h4_tier(sim, real_flip, tier=1, target=FLIP)
        self.assertAlmostEqual(flip.sim["A"], A_2080, delta=TOL)
        self.assertAlmostEqual(flip.sim["B"], B_2080, delta=TOL)
        self.assertAlmostEqual(flip.real["A"], A_2080, delta=TOL)  # real is never reweighted
        self.assertAlmostEqual(flip.real["B"], B_2080, delta=TOL)
        self.assertEqual(flip.tau, 1.0)
        self.assertEqual(flip.exact.p_exact, Fraction(1, 2))
        # Without reweighting the simulated side would rank A above B: tau -1 against that real set.
        self.assertAlmostEqual(h4.tier1_score(A_ROWS), A_5050, delta=TOL)
        # A target equal to the real mix up to normalisation is accepted.
        self.assertEqual(h4.h4_tier(sim, real_flip, tier=1, target={"s1": 1, "s2": 4}).tau, 1.0)
        self.assertEqual(flip.reweighting["A"][0]["shares"], {"s1": 0.2, "s2": 0.8})
        self.assertEqual((flip.missing, flip.excluded), ([], []))

    def test_four_configs_tier2_seed_averaged(self):
        # Rates per seed (4 rows each), hand means:
        #   sim  A [1, 3/4, 1] = 11/12; B [1/2, 3/4, 1/2] = 7/12; C [1/4, 1/4, 1/2] = 1/3; D [0, 1/4, 0] = 1/12
        #   real A [3/4, 3/4, 3/4] = 3/4; B [1/4, 1/2, 1/4] = 1/3; C [1/2, 1/2, 1/2] = 1/2; D [0, 1/4, 0] = 1/12
        # (the same seeds on both sides: a configuration's average is over the same models)
        sim_k = {"A": (4, 3, 4), "B": (2, 3, 2), "C": (1, 1, 2), "D": (0, 1, 0)}
        real_k = {"A": (3, 3, 3), "B": (1, 2, 1), "C": (2, 2, 2), "D": (0, 1, 0)}
        sim = {c: {s: t2(k) for s, k in enumerate(ks)} for c, ks in sim_k.items()}
        real = {c: {s: t2(k) for s, k in enumerate(ks)} for c, ks in real_k.items()}
        res = h4.h4_tier(sim, real, tier=2)
        sim_v, real_v = [11 / 12, 7 / 12, 1 / 3, 1 / 12], [3 / 4, 1 / 3, 1 / 2, 1 / 12]
        self.assertEqual(res.configs, ["A", "B", "C", "D"])
        for c, sv, rv in zip(res.configs, sim_v, real_v):
            self.assertAlmostEqual(res.sim[c], sv, delta=TOL)
            self.assertAlmostEqual(res.real[c], rv, delta=TOL)
        # One discordant pair (B, C) of 6: S = 5 - 1 = 4, tau = 4/6. Under the null S >= 4
        # means at most one inversion: 1 + 3 of 4! = 24 orders, p = 1/6.
        self.assertAlmostEqual(res.tau, 2 / 3, delta=TOL)
        self.assertEqual(res.exact.p_exact, Fraction(1, 6))
        ref = S.kendall_exact_test(sim_v, real_v)
        self.assertEqual((res.tau, res.p_value, res.exact.p_exact), (ref.tau, ref.p_value, ref.p_exact))
        self.assertEqual(res.metric, "grounded_correct_rate")
        self.assertIsNone(res.target)
        self.assertEqual(res.reweighting, {})

    def test_brier_same_ranking_gives_plus_one(self):
        # Brier is ranked as is (not negated): the same order on both sides gives tau = +1.
        def run(p):  # one positive row with p_causal p: Brier (1 - p)^2
            return [row(1, 1, "s1", p=p), row(0, 0, "s1", p=0.0)]
        sim = {"A": {0: run(0.9)}, "B": {0: run(0.8)}, "C": {0: run(0.7)}}   # .005, .02, .045
        real = {"A": {0: run(0.95)}, "B": {0: run(0.6)}, "C": {0: run(0.5)}}  # .00125, .08, .125
        res = h4.h4_tier(sim, real, tier=1, target={"s1": 1.0}, metric="brier")
        self.assertAlmostEqual(res.sim["B"], 0.02, delta=TOL)
        self.assertEqual(res.tau, 1.0)
        self.assertEqual(res.exact.p_exact, Fraction(1, 6))
        rev = h4.h4_tier(sim, {"A": real["C"], "B": real["B"], "C": real["A"]}, tier=1,
                         target={"s1": 1.0}, metric="brier")
        self.assertEqual(rev.tau, -1.0)

    def test_tier_target_rules(self):
        sim = {"A": {0: A_ROWS}, "B": {0: B_ROWS}}
        with self.assertRaisesRegex(ValueError, "tier 1 needs `target`"):
            h4.h4_tier(sim, sim, tier=1)
        s2 = {"A": {0: t2(3)}, "B": {0: t2(1)}}
        with self.assertRaisesRegex(ValueError, "tier 2 is never reweighted"):
            h4.h4_tier(s2, s2, tier=2, target=EVEN)
        with self.assertRaisesRegex(ValueError, "tier must be 1 or 2"):
            h4.h4_tier(s2, s2, tier=3)
        self.assertEqual(h4.h4_tier(s2, s2, tier=2).tau, 1.0)

    def test_refusals(self):
        sim = {"A": {0: A_ROWS}, "B": {0: B_ROWS}}
        with self.assertRaisesRegex(ValueError, r"only simulated \['B'\], only real \['C'\]"):
            h4.h4_tier(sim, {"A": {0: A_ROWS}, "C": {0: B_ROWS}}, tier=1, target=EVEN)
        with self.assertRaisesRegex(ValueError, "at least 2 configurations"):
            h4.h4_tier({"A": {0: A_ROWS}}, {"A": {0: A_ROWS}}, tier=1, target=EVEN)
        nostratum = {"A": {0: A_ROWS + [{"y_true": 1, "y_pred": 1, "p_causal": 1.0}]}, "B": {0: B_ROWS}}
        with self.assertRaisesRegex(ValueError, "h1_stratum"):
            h4.h4_tier(nostratum, sim, tier=1, target=EVEN)
        # B's seed 1 is single-class in the simulated set: NaN macro-F1 must not drop out.
        nan_sim = {"A": {0: A_ROWS}, "B": {0: B_ROWS, 1: stratum("s1", tp=2) + stratum("s2", tp=1, fn=1)}}
        nan_real = {"A": {0: A_ROWS}, "B": {0: B_ROWS, 1: B_ROWS}}
        with self.assertRaisesRegex(ValueError, "'B' seed 1.*NaN"):
            h4.h4_tier(nan_sim, nan_real, tier=1, target=EVEN)
        # Different seeds on the two sides of one configuration.
        with self.assertRaisesRegex(ValueError, "'B': simulated seeds"):
            h4.h4_tier({"A": {0: A_ROWS}, "B": {1: B_ROWS}}, sim, tier=1, target=EVEN)
        # Labels and forced choices must be 0/1; grounded_correct must be a bool.
        with self.assertRaisesRegex(ValueError, "`y_pred` must be 0 or 1"):
            h4.tier1_score(A_ROWS + [{"y_true": 1, "y_pred": 0.9, "p_causal": 0.9, "h1_stratum": "s1"}])
        with self.assertRaisesRegex(ValueError, "`y_true` must be 0 or 1"):
            h4.tier1_score(A_ROWS + [{"y_true": 2, "y_pred": 1, "p_causal": 0.9, "h1_stratum": "s1"}])
        with self.assertRaisesRegex(ValueError, "must be a bool"):
            h4.tier2_score([{"grounded_correct": "False"}])
        with self.assertRaisesRegex(ValueError, "unknown tier-1 metric"):
            h4.h4_tier(sim, sim, tier=1, target=EVEN, metric="ece")

    def test_missing_refused_excluded_surface(self):
        # Config B's run also holds s4, which the target omits (excluded, weight 0): allowed
        # and reported; shares stay .2/.8 in every run.
        b = B_ROWS + stratum("s4", tp=1, tn=1)
        sim = {"A": {0: A_ROWS}, "B": {0: b}}
        real = {"A": {0: A_REAL_2080}, "B": {0: B_REAL_2080}}
        # A target stratum a run lacks (missing) cannot be reweighted to: refused, naming the run.
        with self.assertRaisesRegex(ValueError, r"lack target strata.*'A', 0, \['s3'\]"):
            h4.h4_tier(sim, real, tier=1, target={"s1": 0.2, "s2": 0.8, "s3": 0.5})
        # One configuration lacking a stratum the others hold would score it on a different
        # population (the review's case): refused too.
        with self.assertRaisesRegex(ValueError, r"lack target strata.*'B', 0, \['s1'\]"):
            h4.h4_tier({"A": {0: A_ROWS}, "B": {0: [r for r in B_ROWS if r["h1_stratum"] != "s1"]}},
                       real, tier=1, target=FLIP)
        # The target must be the real mix: a real run holding a stratum the target omits
        # (here s4, which the simulated side would weigh 0) is refused, as is a misspelt one.
        with self.assertRaisesRegex(ValueError, "not the real h1_stratum mix.*'B' seed 0"):
            h4.h4_tier(sim, {"A": {0: A_REAL_2080}, "B": {0: B_REAL_2080 + stratum("s4", tp=1, tn=1)}}, tier=1, target=FLIP)
        with self.assertRaisesRegex(ValueError, "lack target strata"):
            h4.h4_tier(sim, real, tier=1, target={"s1": 0.2, "S2": 0.8})
        with self.assertRaisesRegex(ValueError, "`p_causal` must be a probability"):
            h4.tier1_score(A_ROWS + [{"y_true": 1, "y_pred": 1, "p_causal": 1.7, "h1_stratum": "s1"}],
                           metric="brier")
        res = h4.h4_tier(sim, real, tier=1, target={"s1": 0.2, "s2": 0.8})
        self.assertEqual(res.missing, [])
        self.assertEqual(res.excluded, ["s4"])
        self.assertEqual(res.reweighting["A"][0]["excluded"], [])
        self.assertEqual(res.reweighting["B"][0]["excluded"], ["s4"])
        self.assertEqual(res.reweighting["B"][0]["shares"], {"s1": 0.2, "s2": 0.8})
        self.assertAlmostEqual(res.sim["B"], B_2080, delta=TOL)  # s4 rows weigh 0


class TestVerdicts(unittest.TestCase):
    def test_tier_table(self):
        self.assertEqual(h4.h4_tier_verdict(0.7, 0.01), "holds")
        self.assertEqual(h4.h4_tier_verdict(0.5, 0.03), "partial")
        self.assertEqual(h4.h4_tier_verdict(0.9, 0.06), "refuted")
        self.assertEqual(h4.h4_tier_verdict(0.6, 0.0499), "holds")   # tau boundary inclusive
        self.assertEqual(h4.h4_tier_verdict(0.9, 0.05), "refuted")   # p boundary refutes
        self.assertEqual(h4.h4_tier_verdict(0.7, 0.03, alpha=0.025), "refuted")
        with self.assertRaises(ValueError):
            h4.h4_tier_verdict(float("nan"), 0.01)

    def test_combine(self):
        H, P, R = "holds", "partial", "refuted"
        expect = {(H, H): H, (H, P): P, (P, H): P, (P, P): P,
                  (H, R): R, (R, H): R, (P, R): R, (R, P): R, (R, R): R}
        for (a, b), v in expect.items():
            self.assertEqual(h4.h4_verdict(a, b), v, (a, b))
        with self.assertRaises(ValueError):
            h4.h4_verdict("holds", "maybe")


if __name__ == "__main__":
    unittest.main()
