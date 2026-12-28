"""Hand-computed toy cases for every metric, the utility table, the gate
interface and the harness. Run:

    ladder-study/.venv/bin/python -m unittest discover ladder-study/eval
"""

import contextlib
import hashlib
import io
import json
import math
import os
import stat
import sys
import tempfile
import unittest
from fractions import Fraction
from pathlib import Path
from unittest import mock

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import gate as G  # noqa: E402
import harness as H  # noqa: E402
import metrics as M  # noqa: E402
import name_cells as NC  # noqa: E402
import split as SP  # noqa: E402  (ladder-study/gen, put on the path by name_cells)
import stats as S  # noqa: E402
import tier2_tasks as T2  # noqa: E402  (ladder-study/gen)


class TestCausalProb(unittest.TestCase):
    def test_raw_letters_renormalise(self):
        r = M.p_causal(0.3, 0.1, 0.1)
        self.assertAlmostEqual(r.p_causal, 0.75)
        self.assertAlmostEqual(r.option_mass, 0.5)
        self.assertAlmostEqual(r.decision_share, 0.8)
        self.assertFalse(r.low_mass)  # 0.5 is not below MinOptionMass
        self.assertTrue(r.valid)

    def test_raw_letters_low_mass(self):
        r = M.p_causal(0.2, 0.1, 0.1)
        self.assertAlmostEqual(r.option_mass, 0.4)
        self.assertTrue(r.low_mass)

    def test_raw_zero_mass_is_dis_agent_error(self):
        r = M.p_causal(0.0, 0.0, 0.0)
        self.assertTrue(r.low_mass)
        self.assertFalse(r.defined)

    def test_orientation_mass_takes_min(self):
        r = M.p_causal(0.5, 0.3, 0.1, orientation_mass=0.4)
        self.assertAlmostEqual(r.option_mass, 0.4)
        self.assertTrue(r.low_mass)

    def test_verdict_mode(self):
        r = M.p_causal(0.6, 0.2, 0.2, option_mass=0.45)
        self.assertAlmostEqual(r.p_causal, 0.75)
        self.assertTrue(r.low_mass)
        r = M.p_causal(0.6, 0.2, 0.2, option_mass=0.0)  # by construction: no check
        self.assertFalse(r.low_mass)
        self.assertEqual(r.option_mass, 1.0)
        with self.assertRaises(ValueError):
            M.p_causal(0.6, 0.2, 0.2, option_mass=0.9, orientation_mass=0.9)

    def test_all_defer_is_undefined(self):
        r = M.p_causal(0.0, 0.0, 0.9)
        self.assertFalse(r.defined)
        self.assertEqual(r.p_causal, 0.5)
        self.assertEqual(r.decision_share, 0.0)
        self.assertFalse(M.forced_choice(r, M.SPURIOUS).correct)

    def test_rejects_bad_input(self):
        with self.assertRaises(ValueError):
            M.p_causal(-0.1, 0.5, 0.5)


class TestForcedChoice(unittest.TestCase):
    def test_directed(self):
        fc = M.forced_choice(0.7, M.CAUSAL)
        self.assertEqual((fc.correct, fc.y_true, fc.y_pred), (True, 1, 1))
        fc = M.forced_choice(0.7, M.SPURIOUS)
        self.assertEqual((fc.correct, fc.y_true, fc.y_pred), (False, 0, 1))
        fc = M.forced_choice(0.3, M.CAUSAL)
        self.assertEqual((fc.correct, fc.y_pred), (False, 0))
        fc = M.forced_choice(0.5, M.CONFOUNDED)  # 0.5 is a confirm
        self.assertTrue(fc.confirm)
        self.assertFalse(fc.correct)

    def test_low_mass_counts_wrong(self):
        p = M.p_causal(0.1, 0.3, 0.0)  # P(causal)=0.25 -> reject, would be right on spurious
        self.assertTrue(p.low_mass)
        fc = M.forced_choice(p, M.SPURIOUS)
        self.assertFalse(fc.correct)
        self.assertEqual(fc.y_pred, 1)  # lands opposite the truth

    def test_orientation(self):
        kw = dict(undirected=True, from_id="a", to_id="b")
        right = M.forced_choice(0.9, M.CAUSAL, M.SPURIOUS, orientation={"a": 0.7, "b": 0.2, "unclear": 0.1}, **kw)
        self.assertTrue(right.correct)
        self.assertEqual(right.end, "a")
        wrong = M.forced_choice(0.9, M.CAUSAL, M.SPURIOUS, orientation={"a": 0.2, "b": 0.7, "unclear": 0.1}, **kw)
        self.assertFalse(wrong.correct)
        self.assertEqual((wrong.y_true, wrong.y_pred), (1, 0))  # a false negative
        unclear = M.forced_choice(0.9, M.CAUSAL, M.SPURIOUS, orientation={"a": 0.2, "b": 0.2, "unclear": 0.6}, **kw)
        self.assertFalse(unclear.correct)
        missing = M.forced_choice(0.9, M.CAUSAL, M.SPURIOUS, orientation=None, **kw)
        self.assertFalse(missing.correct)
        reverse = M.forced_choice(0.9, M.SPURIOUS, M.CAUSAL, orientation={"a": 0.1, "b": 0.8, "unclear": 0.1}, **kw)
        self.assertTrue(reverse.correct)
        # a reject on an undirected pair causal in either direction is wrong
        self.assertFalse(M.forced_choice(0.2, M.SPURIOUS, M.CAUSAL, **kw).correct)
        self.assertTrue(M.forced_choice(0.2, M.CONFOUNDED, M.CONFOUNDED, **kw).correct)

    def test_orientation_tie_follows_di_agent_argmax(self):
        # keys sorted, first strict maximum: "a" < "b" < "unclear"
        self.assertEqual(M.argmax({"b": 0.4, "a": 0.4, "unclear": 0.2}), ("a", 0.4))
        fc = M.forced_choice(0.9, M.CAUSAL, M.SPURIOUS, True, {"a": 0.4, "b": 0.4, "unclear": 0.2}, "a", "b")
        self.assertTrue(fc.correct)
        self.assertEqual(M.argmax({}), ("", 0.0))

    def test_composition_not_binary(self):
        with self.assertRaises(ValueError):
            M.forced_choice(0.9, M.COMPOSITION)

    def test_candidate_label_precedence(self):
        self.assertEqual(M.candidate_label(M.CONFOUNDED, M.CAUSAL, True), M.CAUSAL)
        self.assertEqual(M.candidate_label(M.COMPOSITION, M.SPURIOUS, True), M.COMPOSITION)
        self.assertEqual(M.candidate_label(M.CONFOUNDED, M.CAUSAL, False), M.CONFOUNDED)
        with self.assertRaises(ValueError):
            M.candidate_label(M.CAUSAL, None, True)
        with self.assertRaises(ValueError):
            M.candidate_label("bogus", None, False)


class TestTier1(unittest.TestCase):
    def test_macro_f1(self):
        # class 1: tp=2 fp=1 fn=1 -> 4/6; class 0: tp=1 fp=1 fn=1 -> 2/4
        self.assertAlmostEqual(M.macro_f1([1, 1, 0, 0, 1], [1, 0, 0, 1, 1]), (4 / 6 + 0.5) / 2)
        self.assertEqual(M.macro_f1([1, 0], [1, 0]), 1.0)
        self.assertTrue(np.isnan(M.macro_f1([1, 1], [1, 1])))  # one class in y_true -> undefined
        self.assertTrue(np.isnan(M.macro_f1([0, 0, 0], [1, 0, 0])))
        self.assertAlmostEqual(M.macro_f1([1, 0, 1], [1, 1, 1]), (2 * 2 / 5 + 0) / 2)  # class 0 never predicted

    def test_equal_mass_bins(self):
        sizes = [b.size for b in M.equal_mass_bins(np.linspace(0, 1, 31), 15)]
        self.assertEqual(sizes, [3] + [2] * 14)
        self.assertEqual(len(M.equal_mass_bins(np.arange(4) / 4, 15)), 4)  # empty bins dropped
        # ties are never split: all equal values form one bin
        self.assertEqual([b.tolist() for b in M.equal_mass_bins([0.5, 0.5, 0.5, 0.5], 2)], [[0, 1, 2, 3]])
        # a tie straddling a quantile edge goes wholly into the lower bin
        bins = M.equal_mass_bins([0.1, 0.5, 0.5, 0.5, 0.9, 0.9], 2)
        self.assertEqual([b.tolist() for b in bins], [[0, 1, 2, 3], [4, 5]])
        # edges are value quantiles, so bins depend on values, not on input order
        bins = M.equal_mass_bins([0.9, 0.5, 0.1, 0.5, 0.9, 0.5], 2)
        self.assertEqual([b.tolist() for b in bins], [[1, 2, 3, 5], [0, 4]])

    def test_ece_ties_order_invariant(self):
        # the reviewer's case: all p = 0.5, half positive -> ECE 0 in any order
        y = np.array([1] * 15 + [0] * 15)
        self.assertAlmostEqual(M.ece([0.5] * 30, y), 0.0)
        self.assertAlmostEqual(M.ece([0.5] * 30, np.sort(y)), 0.0)
        rng = np.random.default_rng(11)
        cases = [
            (rng.choice([0.2, 0.5, 0.8], 200), rng.integers(0, 2, 200)),          # heavy ties
            (np.round(rng.random(150), 1), rng.integers(0, 2, 150)),                # 11 distinct values
            (rng.random(97), rng.integers(0, 2, 97)),                               # no ties
            (np.r_[np.full(40, 0.7), rng.random(20)], rng.integers(0, 2, 60)),      # one big tie block
        ]
        for p, yy in cases:
            ref = M.ece(p, yy)
            for _ in range(20):
                perm = rng.permutation(p.size)
                self.assertAlmostEqual(M.ece(p[perm], yy[perm]), ref, places=12)
            for nb in (2, 7, 15, 40):
                bins = M.equal_mass_bins(p, nb)
                self.assertEqual(sorted(np.concatenate(bins).tolist()), list(range(p.size)))
                vals = [set(p[b].tolist()) for b in bins]
                for i in range(len(vals)):
                    for j in range(i + 1, len(vals)):
                        self.assertFalse(vals[i] & vals[j])  # no value in two bins

    def test_ece(self):
        p = [0.1, 0.2, 0.3, 0.4, 0.9, 0.8]
        y = [0, 0, 1, 0, 1, 1]
        # bins {0.1,0.2}:|0-.15|, {0.3,0.4}:|.5-.35|, {0.8,0.9}:|1-.85| -> each 0.15
        self.assertAlmostEqual(M.ece(p, y, n_bins=3), 0.15)
        self.assertAlmostEqual(M.ece([1.0, 0.0], [1, 0]), 0.0)
        # equal-mass, not equal-width: all mass in [0.6, 0.7]
        p2 = [0.6, 0.6, 0.7, 0.7]
        self.assertAlmostEqual(M.ece(p2, [0, 1, 1, 1], n_bins=2), 0.5 * abs(0.5 - 0.6) + 0.5 * abs(1 - 0.7))

    def test_brier(self):
        self.assertAlmostEqual(M.brier([0.8, 0.3], [1, 0]), (0.04 + 0.09) / 2)


class TestCalibration(unittest.TestCase):
    """Temperature scaling and bias-corrected ECE, on synthetic data only."""

    @staticmethod
    def calibrated(n=20000, n_clusters=200, seed=7):
        rng = np.random.default_rng(seed)
        p = rng.random(n)
        y = (rng.random(n) < p).astype(int)  # y ~ Bernoulli(p): perfectly calibrated
        cluster = [f"scn-{i % n_clusters}" for i in range(n)]
        return p, y, cluster

    def test_bias_corrected_ece_near_zero_when_calibrated(self):
        p, y, cl = self.calibrated()
        r = M.ece_bias_corrected(p, y, cl, n_boot=200, seed=3)
        self.assertAlmostEqual(r.ece, M.ece(p, y))  # raw ECE is the existing ece
        self.assertGreater(r.bias, 0)
        self.assertLess(r.value, r.ece)
        self.assertLess(abs(r.value), 0.01)
        self.assertAlmostEqual(r.value, 2 * r.ece - (r.bias + r.ece))

    def test_bias_corrected_ece_deterministic(self):
        p, y, cl = self.calibrated(n=2000, n_clusters=40)
        a = M.ece_bias_corrected(p, y, cl, n_boot=50, seed=11)
        self.assertEqual(a, M.ece_bias_corrected(p, y, cl, n_boot=50, seed=11))
        perm = np.random.default_rng(0).permutation(p.size)  # item order does not matter
        b = M.ece_bias_corrected(p[perm], y[perm], [cl[i] for i in perm], n_boot=50, seed=11)
        self.assertAlmostEqual(a.value, b.value, places=12)
        self.assertNotEqual(a.value, M.ece_bias_corrected(p, y, cl, n_boot=50, seed=12).value)
        with self.assertRaises(ValueError):
            M.ece_bias_corrected(p, y, cl[:-1])

    def test_fit_temperature_direction(self):
        p, y, _ = self.calibrated()
        self.assertAlmostEqual(M.fit_temperature(p, y), 1.0, delta=0.1)
        over = M.apply_temperature(p, 0.5)   # logits doubled: overconfident
        under = M.apply_temperature(p, 2.0)  # logits halved: underconfident
        t_over, t_under = M.fit_temperature(over, y), M.fit_temperature(under, y)
        self.assertGreater(t_over, 1.0)
        self.assertLess(t_under, 1.0)
        self.assertAlmostEqual(t_over, 2.0, delta=0.3)
        self.assertAlmostEqual(t_under, 0.5, delta=0.1)
        self.assertLess(M.brier(M.apply_temperature(over, t_over), y), M.brier(over, y))
        self.assertEqual(M.fit_temperature(over, y), M.fit_temperature(over, y))  # deterministic
        # exact 0/1 probabilities are clipped (logit +-13.8), not fatal
        self.assertTrue(math.isfinite(M.fit_temperature([0.0, 1.0, 0.3, 0.8], [0, 1, 1, 0])))

    def test_fit_temperature_refuses_degenerate_input(self):
        with self.assertRaisesRegex(ValueError, "single class"):
            M.fit_temperature([0.2, 0.7, 0.9], [1, 1, 1])
        with self.assertRaisesRegex(ValueError, "optimiser bound.*perfectly separated"):
            M.fit_temperature([0.1, 0.3, 0.6, 0.8], [0, 0, 1, 1])  # separated: loss falls as T -> 0
        with self.assertRaisesRegex(ValueError, "optimiser bound"):
            M.fit_temperature([0.9, 0.8, 0.2, 0.1], [0, 0, 1, 1])  # anti-separated: T -> inf
        with self.assertRaisesRegex(ValueError, "0.5"):
            M.fit_temperature([0.5] * 6, [0, 1, 0, 1, 1, 0])

    def test_apply_temperature_refuses_malformed_p(self):
        for bad in ([0.2, float("nan")], [0.2, float("inf")], [0.2, 1.5], [-0.1, 0.5], []):
            with self.assertRaisesRegex(ValueError, "p must be"):
                M.apply_temperature(bad, 1.0)
        with self.assertRaisesRegex(ValueError, "1-D"):
            M.apply_temperature([[0.2, 0.7]], 1.0)
        with self.assertRaisesRegex(ValueError, "temperature"):
            M.apply_temperature([0.2], 0.0)
        np.testing.assert_allclose(M.apply_temperature([0.0, 0.5, 1.0], 1.0), [1e-6, 0.5, 1 - 1e-6])

    def test_crossfit_propagates_fold_failure(self):
        sc = ["a", "a", "b", "b", "c", "c", "d", "d"]  # folds: a, c -> 0; b, d -> 1
        p = [0.2, 0.7, 0.3, 0.6, 0.4, 0.9, 0.8, 0.1]
        with self.assertRaisesRegex(ValueError, "fold 1: .*single class"):
            M.crossfit_temperature(p, [0, 1, 1, 1, 1, 1, 1, 1], sc)  # fold 1 one-class, fold 0 fits
        with self.assertRaisesRegex(ValueError, "fold 0: .*optimiser bound"):
            M.crossfit_temperature(p, [0, 1, 1, 0, 0, 1, 1, 0], sc)  # fold 0 perfectly separated
        with self.assertRaisesRegex(ValueError, "fold 0: .*0.5"):
            M.crossfit_temperature([0.5, 0.5, 0.3, 0.6, 0.5, 0.5, 0.8, 0.1],
                                   [0, 1, 1, 0, 0, 1, 1, 0], sc)  # fold 0 all 0.5

    def test_scenario_folds_sorted_alternating(self):
        self.assertEqual(M.scenario_folds(["c", "a", "b", "a"]), {"a": 0, "b": 1, "c": 0})
        folds = M.scenario_folds([f"scn-{i}" for i in range(7)])
        self.assertLessEqual(abs(sum(folds.values()) - (len(folds) - sum(folds.values()))), 1)  # balanced

    def test_crossfit_never_uses_own_fold(self):
        p, y, cl = self.calibrated(n=6000, n_clusters=60)
        over = M.apply_temperature(p, 0.5)
        r = M.crossfit_temperature(over, y, cl)
        folds = M.scenario_folds(cl)
        np.testing.assert_array_equal(r.fold, [folds[str(s)] for s in cl])
        f0, f1 = r.fold == 0, r.fold == 1
        self.assertTrue(f0.any() and f1.any())
        np.testing.assert_allclose(r.q[f1], M.apply_temperature(over[f1], r.temperatures[0]))
        np.testing.assert_allclose(r.q[f0], M.apply_temperature(over[f0], r.temperatures[1]))
        self.assertGreater(min(r.temperatures), 1.0)
        # flipping labels in fold 0 (a random 30%; flipping all would push T to the
        # bound) changes T fitted on fold 0, so only fold 1's scaled probabilities
        # move; fold 0's are untouched by its own labels
        y2 = y.copy()
        flip = f0 & (np.random.default_rng(5).random(y.size) < 0.3)
        y2[flip] = 1 - y2[flip]
        r2 = M.crossfit_temperature(over, y2, cl)
        self.assertNotAlmostEqual(r2.temperatures[0], r.temperatures[0], places=3)
        self.assertEqual(r2.temperatures[1], r.temperatures[1])
        np.testing.assert_array_equal(r2.q[f0], r.q[f0])
        self.assertFalse(np.allclose(r2.q[f1], r.q[f1]))
        # deterministic
        r3 = M.crossfit_temperature(over, y, cl)
        np.testing.assert_array_equal(r3.q, r.q)
        self.assertEqual(r3.temperatures, r.temperatures)

    def test_crossfit_empty_fold_raises(self):
        with self.assertRaisesRegex(ValueError, "fold 1 is empty"):
            M.crossfit_temperature([0.2, 0.7], [0, 1], ["one", "one"])


class TestTier2(unittest.TestCase):
    def test_grounded_correct(self):
        self.assertTrue(M.grounded_correct(True, True))
        self.assertFalse(M.grounded_correct(False, True))
        self.assertFalse(M.grounded_correct(True, False))
        self.assertAlmostEqual(M.grounded_correct_rate([True, True, False, True], [True, False, True, True]), 0.5)

    def test_explain(self):
        self.assertTrue(M.explain_correct(3.05, 3.0, 0.1))
        self.assertTrue(M.explain_correct(3.1, 3.0, 0.1))  # boundary inclusive
        self.assertFalse(M.explain_correct(3.05, 3.0, 0.01))
        self.assertFalse(M.explain_correct(None, 3.0, 1))
        self.assertFalse(M.explain_correct("3.0", 3.0, 1))
        self.assertFalse(M.explain_correct(True, 1, 1))
        self.assertTrue(M.explain_correct("cpu@pod:a", "cpu@pod:a"))
        self.assertFalse(M.explain_correct("cpu@pod:b", "cpu@pod:a"))


class TestUtilityTable(unittest.TestCase):
    EXPECTED = {  # plan: +1 correct, -1 wrong, -0.3 undecided/defer
        M.COMPOSITION: {"confirm": 1, "associate": -1, "reject": -1, "defer": -0.3, "undecided": -0.3},
        M.CAUSAL: {"confirm": 1, "associate": -1, "reject": -1, "defer": -0.3, "undecided": -0.3},
        M.CONFOUNDED: {"confirm": -1, "associate": 1, "reject": 1, "defer": -0.3, "undecided": -0.3},
        M.SPURIOUS: {"confirm": -1, "associate": -1, "reject": 1, "defer": -0.3, "undecided": -0.3},
    }

    def test_every_cell(self):
        self.assertEqual(set(M.OUTCOME_TABLE), set(M.LABELS))
        for label, row in self.EXPECTED.items():
            self.assertEqual(set(M.OUTCOME_TABLE[label]), set(M.ACTIONS))
            for action, v in row.items():
                with self.subTest(label=label, action=action):
                    self.assertAlmostEqual(M.utility(label, None, False, action), v)

    def test_orientation_in_ladder(self):
        kw = dict(from_id="a", to_id="b")
        self.assertEqual(M.utility(M.CAUSAL, M.SPURIOUS, True, "confirm", "a", **kw), 1)
        self.assertEqual(M.utility(M.CAUSAL, M.SPURIOUS, True, "confirm", "b", **kw), -1)
        self.assertEqual(M.utility(M.CAUSAL, M.CONFOUNDED, True, "confirm", "b", **kw), -1)
        self.assertEqual(M.utility(M.CAUSAL, M.SPURIOUS, True, "confirm", None, **kw), -1)
        self.assertEqual(M.utility(M.SPURIOUS, M.CAUSAL, True, "reject", None, **kw), -1)
        self.assertEqual(M.utility(M.CONFOUNDED, M.CONFOUNDED, True, "associate", None, **kw), 1)
        self.assertAlmostEqual(M.utility(M.CAUSAL, M.SPURIOUS, True, "defer", None, **kw), -0.3)
        with self.assertRaises(ValueError):
            M.utility(M.CAUSAL, None, False, "approve")

    def test_escalation(self):
        self.assertEqual(M.escalation_rate([0, 1, 2, 2]), 0.5)
        with self.assertRaises(ValueError):
            M.escalation_rate([])


class TestChooseMirror(unittest.TestCase):
    def test_thresholds(self):
        self.assertEqual(M.choose({"confirm": 0.9, "reject": 0.05, "defer": 0.05}), ("confirm", None))
        self.assertEqual(M.choose({"confirm": 0.8, "reject": 0.1, "defer": 0.1}), ("undecided", None))
        self.assertEqual(M.choose({"confirm": 0.02, "reject": 0.96, "defer": 0.02}), ("reject", None))
        self.assertEqual(M.choose({"confirm": 0.04, "reject": 0.94, "defer": 0.02}), ("undecided", None))
        self.assertEqual(M.choose({"confirm": 0.1, "reject": 0.2, "defer": 0.7}), ("defer", None))
        self.assertEqual(M.choose({"confirm": 0.9, "reject": 0.05, "defer": 0.05}, option_mass=0.3),
                         ("undecided", None))
        self.assertEqual(M.choose({}), ("undecided", None))

    def test_undirected(self):
        a = {"confirm": 0.9, "reject": 0.05, "defer": 0.05}
        kw = dict(undirected=True, from_id="a", to_id="b")
        self.assertEqual(M.choose(a, orientation={"a": 0.9, "b": 0.05, "unclear": 0.05}, **kw), ("confirm", "a"))
        self.assertEqual(M.choose(a, orientation={"a": 0.8, "b": 0.1, "unclear": 0.1}, **kw), ("undecided", None))
        self.assertEqual(M.choose(a, orientation={"a": 0.05, "b": 0.05, "unclear": 0.9}, **kw), ("undecided", None))

    def test_levels(self):
        self.assertEqual(M.effective_action("full", 1, "reject"), "reject")
        self.assertEqual(M.effective_action("bounded", 1, "reject"), "undecided")
        self.assertEqual(M.effective_action("bounded", 0, "reject"), "reject")
        self.assertEqual(M.effective_action("bounded", 2, "confirm"), "confirm")
        self.assertEqual(M.effective_action("rules", 1, "confirm"), "undecided")
        self.assertEqual(M.effective_action("rules", 0, "associate"), "associate")
        self.assertEqual(M.effective_action("suggest", 0, "confirm"), "undecided")


class TestBootstrap(unittest.TestCase):
    def test_reproducible(self):
        x = np.arange(20, dtype=float)
        a = S.bootstrap(lambda i: x[i].mean(), S.IIDDesign(20), n_resamples=500, seed=7)
        b = S.bootstrap(lambda i: x[i].mean(), S.IIDDesign(20), n_resamples=500, seed=7)
        c = S.bootstrap(lambda i: x[i].mean(), S.IIDDesign(20), n_resamples=500, seed=8)
        np.testing.assert_array_equal(a.samples, b.samples)
        self.assertFalse(np.array_equal(a.samples, c.samples))
        self.assertEqual(a.observed, 9.5)
        self.assertLess(a.ci_low, 9.5)
        self.assertGreater(a.ci_high, 9.5)
        self.assertEqual(S.N_RESAMPLES, 10_000)

    def test_paired_identical_arms_is_zero(self):
        a = np.array([1, 0, 1, 1, 0])
        r = S.paired_bootstrap(np.mean, a, a.copy(), n_resamples=200)
        self.assertTrue(np.all(r.samples == 0))
        r2 = S.paired_bootstrap(np.mean, np.ones(5), np.zeros(5), n_resamples=200)
        self.assertTrue(np.all(r2.samples == 1))
        with self.assertRaises(ValueError):
            S.paired_bootstrap(np.mean, np.ones(5), np.zeros(4))

    def test_clustered_keeps_whole_clusters(self):
        sessions = ["s1", "s1", "s1", "s1", "s2", "s2"]
        configs = ["c1", "c1", "c2", "c2", "c3", "c3"]
        d = S.ClusteredDesign(sessions, configs)
        rng = np.random.default_rng(0)
        for _ in range(200):
            counts = np.bincount(d.sample(rng), minlength=6)
            self.assertEqual(counts[0], counts[1])
            self.assertEqual(counts[2], counts[3])
            self.assertEqual(counts[4], counts[5])
            # within session s1 two configuration draws are made per session draw
            self.assertEqual((counts[0] + counts[2]) % 2, 0)

    def test_hierarchical_is_crossed(self):
        seeds = [s for s in range(3) for _ in range(4)]
        scen = [c for _ in range(3) for c in range(4)]
        d = S.HierarchicalDesign(seeds, scen)
        rng = np.random.default_rng(1)
        for _ in range(100):
            counts = np.bincount(d.sample(rng), minlength=12).reshape(3, 4)
            self.assertLessEqual(np.linalg.matrix_rank(counts), 1)  # outer(seed draws, scenario draws)
            self.assertEqual(counts.sum(), 12)

    def test_p_values(self):
        s = [0.1, 0.2, 0.3, 0.4]
        self.assertAlmostEqual(S.p_value_greater(s, 0.25), 3 / 5)
        self.assertAlmostEqual(S.p_value_less(s, 0.25), 3 / 5)
        self.assertAlmostEqual(S.p_value_greater(s, 0.0), 1 / 5)
        self.assertAlmostEqual(S.noninferiority_p([-0.03, -0.01, 0.0, 0.05], 0.02), 2 / 5)

    def test_nan_guard(self):
        x = np.array([np.nan] * 5)
        with self.assertRaises(ValueError):
            S.bootstrap(lambda i: x[i].mean(), S.IIDDesign(5), n_resamples=50)


class TestStatsOptions(unittest.TestCase):
    def test_designs_accept_numpy(self):
        d = S.ClusteredDesign(np.array(["s1", "s1", "s2"]), np.array([1, 2, 1]))
        self.assertEqual(d.sample(np.random.default_rng(0)).dtype.kind, "i")
        h = S.HierarchicalDesign(np.array([0, 0, 1, 1]), np.array(["a", "b", "a", "b"]))
        self.assertEqual(len(h.seeds), 2)
        with self.assertRaises(ValueError):
            S.HierarchicalDesign(np.array([]), np.array([]))
        with self.assertRaises(ValueError):
            S.ClusteredDesign(np.array([]), np.array([]))

    def test_nan_resamples_dropped_and_counted(self):
        y = np.array([1, 0] + [1] * 6)
        yp = y.copy()
        both = np.c_[y, yp]
        r = S.bootstrap(lambda i: M.macro_f1(both[i, 0], both[i, 1]), S.IIDDesign(8), n_resamples=400,
                        max_nan_fraction=0.5)
        self.assertGreater(r.n_nan_dropped, 0)  # draws without the single 0 are single-class
        self.assertEqual(r.samples.size + r.n_nan_dropped, 400)
        self.assertFalse(np.isnan(r.samples).any())
        with self.assertRaises(ValueError):
            S.bootstrap(lambda i: M.macro_f1(both[i, 0], both[i, 1]), S.IIDDesign(8), n_resamples=400)

    def test_one_sided_bounds_match_tests(self):
        rng = np.random.default_rng(5)
        x = rng.normal(0.05, 0.1, 300)
        r = S.bootstrap(lambda i: x[i].mean(), S.IIDDesign(300), n_resamples=2000)
        for m in np.linspace(0.0, 0.1, 21):
            self.assertEqual(r.lower_bound(0.95) > m, r.p_greater(m) <= 0.05 + 1 / 2001, msg=m)
            self.assertEqual(r.upper_bound(0.95) < m, r.p_less(m) <= 0.05 + 1 / 2001, msg=m)
        self.assertLess(r.lower_bound(0.95), r.observed)
        self.assertGreater(r.lower_bound(0.95), r.ci_low)  # one-sided 95% is tighter than two-sided 95%
        # basic bounds <-> re-centred p-values, the same way
        for m in np.linspace(0.0, 0.1, 21):
            self.assertEqual(r.basic_lower_bound(0.95) > m, r.p_greater(m, "recentred") <= 0.05 + 1 / 2001, msg=m)
            self.assertEqual(r.basic_upper_bound(0.95) < m, r.p_less(m, "recentred") <= 0.05 + 1 / 2001, msg=m)
        self.assertAlmostEqual(r.bias, np.mean(r.samples) - r.observed)

    def test_recentred_p_value(self):
        s = np.array([0.1, 0.2, 0.3, 0.4])  # observed 0.25
        # shifted onto margin 0: [-0.15, -0.05, 0.05, 0.15]; #>=0.25 is 0
        self.assertAlmostEqual(S.p_value_greater(s, 0.0, "recentred", 0.25), 1 / 5)
        # margin 0.2: shifted [0.05, .15, .25, .35]; #>=0.25 -> 2
        self.assertAlmostEqual(S.p_value_greater(s, 0.2, "recentred", 0.25), 3 / 5)
        self.assertAlmostEqual(S.p_value_less(s, 0.3, "recentred", 0.25), 3 / 5)  # [.15,.25,.35,.45] <= .25
        self.assertAlmostEqual(S.noninferiority_p(s, 0.02, "recentred", 0.25),
                               S.p_value_greater(s, -0.02, "recentred", 0.25))
        with self.assertRaises(ValueError):
            S.p_value_greater(s, 0.0, "recentred")
        with self.assertRaises(ValueError):
            S.p_value_greater(s, 0.0, "bogus")
        r = S.bootstrap(lambda i: s[i].mean(), S.IIDDesign(4), n_resamples=200)
        self.assertEqual(r.p_greater(0.0, method="recentred"),
                         S.p_value_greater(r.samples, 0.0, "recentred", r.observed))

    def test_seed_t_interval_hand(self):
        # per-seed differences 0.1, 0.2, 0.3 -> mean 0.2, sd 0.1, se 0.1/sqrt(3), t_{.975,2} = 4.302653
        seeds = np.repeat([0, 1, 2], 4)
        a = np.repeat([0.1, 0.2, 0.3], 4)
        b = np.zeros(12)
        r = S.seed_t_interval(np.mean, a, b, seeds, within_resamples=50)
        self.assertAlmostEqual(r.observed, 0.2)
        self.assertEqual((r.n_seeds, r.df), (3, 2))
        h = 4.302652729911275 * 0.1 / np.sqrt(3)
        self.assertAlmostEqual(r.ci_low, 0.2 - h)
        self.assertAlmostEqual(r.ci_high, 0.2 + h)
        self.assertAlmostEqual(r.between_seed_var, 0.01)
        self.assertAlmostEqual(r.within_seed_var, 0.0)  # items within a seed are identical
        self.assertAlmostEqual(r.seed_component_var, 0.01)
        self.assertAlmostEqual(r.lower_bound(0.95), 0.2 - 2.919985580355516 * 0.1 / np.sqrt(3))
        self.assertLess(r.p_greater(0.0), 0.05)
        self.assertAlmostEqual(r.p_greater(0.2), 0.5)
        self.assertAlmostEqual(r.p_greater(0.0) + r.p_less(0.0), 1.0)
        with self.assertRaises(ValueError):
            S.seed_t_interval(np.mean, a, b, np.zeros(12))

    def test_seed_t_interval_coverage_seed_dominated(self):
        """Seed variance dominates: the t-interval over seeds keeps ~95% coverage
        (the crossed bootstrap under-covers here: 0.85 at 5 seeds, 0.73 at 3)."""
        rng = np.random.default_rng(2026)
        delta, sd_seed, sd_item = 0.05, 0.04, 0.05
        n_items = 120
        for n_seeds in (3, 5):
            hits, n_sims = 0, 200
            for _ in range(n_sims):
                u = rng.normal(0, sd_seed, n_seeds)
                seeds = np.repeat(np.arange(n_seeds), n_items)
                a = delta + u[seeds] + rng.normal(0, sd_item, seeds.size)
                b = np.zeros(seeds.size)
                r = S.seed_t_interval(np.mean, a, b, seeds, within_resamples=0)
                hits += r.ci_low <= delta <= r.ci_high
            cov = hits / n_sims
            with self.subTest(n_seeds=n_seeds):
                self.assertGreaterEqual(cov, 0.90)
                self.assertLessEqual(cov, 0.99)
        # the components see that seeds dominate
        seeds = np.repeat(np.arange(5), n_items)
        u = np.array([-0.06, -0.02, 0.0, 0.03, 0.05])
        a = delta + u[seeds] + rng.normal(0, sd_item, seeds.size)
        r = S.seed_t_interval(np.mean, a, np.zeros(seeds.size), seeds, within_resamples=100)
        self.assertGreater(r.between_seed_var, 5 * r.within_seed_var)


class TestBestModelSelection(unittest.TestCase):
    def test_select_best_deterministic(self):
        self.assertEqual(S.select_best(["b", "a"], {"a": 1.0, "b": 1.0}.__getitem__), "a")
        self.assertEqual(S.select_best(["a", "b"], {"a": 0.2, "b": 0.1}.__getitem__, maximize=False), "b")
        self.assertEqual(S.select_best(["a", "b"], {"a": float("nan"), "b": 0.1}.__getitem__), "b")
        with self.assertRaises(ValueError):
            S.select_best(["a"], lambda c: float("nan"))

    def test_argmax_inside_resample_carries_selection(self):
        # Five candidates, all truly equal to the reference (accuracy 0.7), so the
        # best model's true advantage is 0. Picking the observed winner and then
        # bootstrapping it ignores the selection; redoing the argmax per resample
        # exposes it as an upward bias, which the basic bound subtracts and the
        # percentile bound would add.
        rng = np.random.default_rng(9)
        n, n_sims, B = 200, 100, 300
        fp_naive = fp_pct = fp_basic = 0
        naive_lb, basic_lb, biases = [], [], []
        for sim in range(n_sims):
            ref = (rng.random(n) < 0.7).astype(float)
            cands = {f"m{k}": (rng.random(n) < 0.7).astype(float) for k in range(5)}
            r = S.best_vs_reference(np.mean, cands, ref, n_resamples=B, seed=sim)
            winner = S.select_best(list(cands), lambda c: cands[c].mean())
            naive = S.paired_bootstrap(np.mean, cands[winner], ref, n_resamples=B, seed=sim)
            self.assertAlmostEqual(r.observed, naive.observed)
            self.assertEqual(sum(r.selection_counts.values()) + r.n_nan_dropped, B)
            fp_naive += naive.lower_bound(0.95) > 0
            fp_pct += r.lower_bound(0.95) > 0
            fp_basic += r.basic_lower_bound(0.95) > 0
            naive_lb.append(naive.lower_bound(0.95))
            basic_lb.append(r.basic_lower_bound(0.95))
            biases.append(r.bias)
        self.assertGreater(np.mean(biases), 0)                 # the argmax inflates resamples
        self.assertLess(np.mean(basic_lb), np.mean(naive_lb))  # basic bound removes it
        self.assertLess(fp_basic, fp_pct)                      # percentile-on-reselected is worst
        self.assertLessEqual(fp_basic, fp_naive + 3)

    def test_select_metric_and_minimise(self):
        # ECE of the model chosen on accuracy
        ref = np.array([1, 0, 1, 0], dtype=float)
        cands = {"good": np.array([1, 0, 1, 0], dtype=float), "bad": np.array([0, 1, 0, 1], dtype=float)}
        r = S.best_vs_reference(lambda x: -x.mean(), cands, ref, select_metric=lambda x: (x == ref[:len(x)]).mean()
                                if len(x) == 4 else x.mean(), n_resamples=20)
        self.assertEqual(r.observed, 0.0)
        r2 = S.best_vs_reference(np.mean, cands, ref, maximize=False, n_resamples=20)
        self.assertEqual(set(r2.selection_counts), {"bad", "good"})

    def test_validated_selection(self):
        rng = np.random.default_rng(1)
        val = {"a": rng.random(50) < 0.6, "b": rng.random(50) < 0.9}
        test = {"a": (rng.random(80) < 0.6).astype(float), "b": (rng.random(80) < 0.6).astype(float)}
        ref = (rng.random(80) < 0.6).astype(float)
        v = S.best_vs_reference_validated(np.mean, val, test, ref, n_resamples=200)
        self.assertEqual(v.selected, "b")  # chosen on validation, whatever test says
        fixed = S.paired_bootstrap(np.mean, test["b"], ref, n_resamples=200)
        np.testing.assert_array_equal(v.result.samples, fixed.samples)
        with self.assertRaises(ValueError):
            S.best_vs_reference_validated(np.mean, {"c": np.ones(3)}, test, ref, n_resamples=10)

    def test_h3_style_two_argmaxes(self):
        # H3: (drop of best tier-2) - (drop of best tier-1), both argmaxes redone per resample
        rng = np.random.default_rng(4)
        n = 100
        t2 = {m: (rng.random((n, 2)) < [0.8, 0.6]).astype(float) for m in ("x", "y")}  # cols: base, compressed
        t1 = {m: (rng.random((n, 2)) < [0.8, 0.75]).astype(float) for m in ("u", "v")}

        def rel_drop(arr, idx):
            base = arr[idx, 0].mean()
            return (base - arr[idx, 1].mean()) / base

        def stat(idx):
            b2 = S.select_best(list(t2), lambda m: t2[m][idx, 0].mean())
            b1 = S.select_best(list(t1), lambda m: t1[m][idx, 0].mean())
            return rel_drop(t2[b2], idx) - rel_drop(t1[b1], idx)

        r = S.bootstrap(stat, S.IIDDesign(n), n_resamples=300)
        self.assertGreater(r.observed, 0)
        self.assertGreater(r.lower_bound(0.95), -1)


class TestKendallHolm(unittest.TestCase):
    def test_tau_b_hand(self):
        self.assertAlmostEqual(S.kendall_tau_b([1, 2, 3, 4], [1, 3, 2, 4]), 4 / 6)
        self.assertAlmostEqual(S.kendall_tau_b([1, 1, 2, 3], [1, 2, 2, 3]), 0.8)
        self.assertTrue(np.isnan(S.kendall_tau_b([1, 1, 1], [1, 2, 3])))

    def test_tau_b_scipy(self):
        try:
            from scipy.stats import kendalltau
        except ImportError:
            self.skipTest("scipy not installed")
        rng = np.random.default_rng(3)
        for _ in range(20):
            x, y = rng.integers(0, 5, 12), rng.integers(0, 5, 12)
            self.assertAlmostEqual(S.kendall_tau_b(x, y), kendalltau(x, y, variant="b").statistic)

    def test_permutation(self):
        r = S.kendall_permutation_test(range(6), range(6), n_permutations=2000, seed=0)
        self.assertEqual(r.tau, 1.0)
        self.assertLess(r.p_value, 0.01)  # exact one-sided p = 1/720
        r2 = S.kendall_permutation_test(range(6), range(6), n_permutations=2000, seed=0)
        self.assertEqual(r.p_value, r2.p_value)
        r3 = S.kendall_permutation_test(range(6), list(reversed(range(6))), n_permutations=500)
        self.assertAlmostEqual(r3.p_value, 1.0)

    def test_holm(self):
        np.testing.assert_allclose(S.holm([0.01, 0.04, 0.03, 0.005]), [0.03, 0.06, 0.06, 0.02])
        np.testing.assert_allclose(S.holm([0.5, 0.9]), [1.0, 1.0])


def _brute_force_exact(x, y):
    """(#perms with S* >= S_obs, n!) over every labelled permutation of y."""
    import itertools
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    i, j = np.triu_indices(x.size, k=1)
    sx = np.sign(x[i] - x[j]).astype(np.int64)
    perms = y[np.array(list(itertools.permutations(range(y.size))))]
    s = (np.sign(perms[:, i] - perms[:, j]).astype(np.int64) * sx).sum(axis=1)
    s_obs = int((np.sign(y[i] - y[j]).astype(np.int64) * sx).sum())
    return int((s >= s_obs).sum()), len(perms)


class TestKendallExact(unittest.TestCase):
    def test_hand_untied(self):
        # x = [1,2,3,4], y = [1,3,2,4]: one discordant pair, S_obs = 5 - 1 = 4.
        # S = 6 - 2 * inversions, so S >= 4 iff inversions <= 1: the identity and
        # the 3 adjacent swaps of the 24 permutations -> p = 4/24.
        r = S.kendall_exact_test([1, 2, 3, 4], [1, 3, 2, 4])
        self.assertEqual((r.s_observed, r.n_at_least, r.n_permutations_total, r.n), (4, 4, 24, 4))
        self.assertEqual(r.p_exact, Fraction(4, 24))
        self.assertEqual(r.p_value, 4 / 24)
        self.assertAlmostEqual(r.tau, 4 / 6)
        # y identical to x: only the identity reaches S = 6 -> p = 1/24.
        r = S.kendall_exact_test([1, 2, 3, 4], [1, 2, 3, 4])
        self.assertEqual((r.s_observed, r.n_at_least, r.p_exact), (6, 1, Fraction(1, 24)))

    def test_hand_ties_both(self):
        # x = [1,1,2,3], y = [1,2,2,3]: S_obs = 4 (pairs (0,1) tied in x and (1,2)
        # tied in y add 0; the other four are concordant). Labelled y items
        # {1, 2a, 2b, 3}; positions: block {p0,p1} (x=1), p2 (x=2), p3 (x=3).
        # S counts block-p2 (2 pairs), block-p3 (2), p2-p3 (1); max 5 would need
        # both block values < y(p2) < y(p3), impossible with the two 2s.
        # S = 4 only for block = {1, one 2}, p2 = the other 2, p3 = 3:
        # 2 (which 2) x 2 (order in block) = 4 permutations -> p = 4/24.
        r = S.kendall_exact_test([1, 1, 2, 3], [1, 2, 2, 3])
        self.assertEqual((r.s_observed, r.n_at_least, r.n_permutations_total), (4, 4, 24))
        self.assertEqual(r.p_exact, Fraction(1, 6))
        self.assertAlmostEqual(r.tau, 0.8)

    def test_brute_force(self):
        rng = np.random.default_rng(20261217)
        kinds = {"none": 0, "x": 0, "y": 0, "both": 0}
        for case in range(80):
            n = int(rng.integers(2, 9))
            kind = list(kinds)[case % 4]
            x = rng.permutation(n).astype(float)
            y = rng.permutation(n).astype(float)
            if kind in ("x", "both"):
                x = rng.integers(0, max(2, n // 2), n).astype(float)
            if kind in ("y", "both"):
                y = rng.integers(0, max(2, n // 2), n).astype(float)
            if len(set(x)) < 2 or len(set(y)) < 2:
                continue
            ge, total = _brute_force_exact(x, y)
            r = S.kendall_exact_test(x, y)
            self.assertEqual((r.n_at_least, r.n_permutations_total), (ge, total), (x, y))
            self.assertEqual(r.p_exact, Fraction(ge, total))
            kinds[kind] += 1
        self.assertTrue(all(v >= 12 for v in kinds.values()), kinds)
        self.assertGreaterEqual(sum(kinds.values()), 50)

    def test_dp_matches_closed_form(self):
        # one side untied takes the q-multinomial path; the general DP must agree
        for blocks in ([1] * 12, [2, 1, 3, 1, 1], [4, 4], [1, 2, 3, 4, 2]):
            n = sum(blocks)
            self.assertEqual(S._s_distribution_dp(blocks, [1] * n), S._s_distribution_one_side_untied(blocks))
            self.assertEqual(S._s_distribution_dp([1] * n, blocks), S._s_distribution_one_side_untied(blocks))

    def test_scipy_untied(self):
        try:
            from scipy.stats import kendalltau
        except ImportError:
            self.skipTest("scipy not installed")
        rng = np.random.default_rng(7)
        for n in range(3, 11):
            for _ in range(5):
                x, y = rng.permutation(n), rng.permutation(n)
                ref = kendalltau(x, y, alternative="greater", method="exact").pvalue
                self.assertTrue(math.isclose(S.kendall_exact_test(x, y).p_value, ref, rel_tol=1e-12, abs_tol=0),
                                (x, y))

    def test_timing(self):
        import time
        rng = np.random.default_rng(11)
        cases = {
            "n12 untied": (np.arange(12), rng.permutation(12)),
            "n12 ties": (np.arange(12) // 2, rng.permutation(12) // 3),
            "n16 untied": (np.arange(16), rng.permutation(16)),
            "n16 ties": (np.arange(16) // 2, rng.permutation(16) // 3),
            # near the DP's worst case: one tie pair on each side, ~3 * 2^14 states
            "n16 one tie pair each": (list(range(15)) + [14], list(rng.permutation(15)) + [3]),
        }
        for name, (x, y) in cases.items():
            t0 = time.perf_counter()
            r = S.kendall_exact_test(x, y)
            self.assertLess(time.perf_counter() - t0, 60, name)
            self.assertEqual(r.n_permutations_total, math.factorial(len(x)))
            self.assertTrue(0 < r.p_value <= 1)
        # identity at n = 12 and n = 16: only the identity reaches S = max -> 1/n!
        self.assertEqual(S.kendall_exact_test(range(12), range(12)).p_exact, Fraction(1, math.factorial(12)))
        self.assertEqual(S.kendall_exact_test(range(16), range(16)).p_exact, Fraction(1, math.factorial(16)))

    def test_refusals(self):
        bad = [
            ([1, 2, 3], [1, 2]),                     # unequal lengths
            ([1], [1]),                              # n < 2
            ([], []),
            ([1, float("nan"), 3], [1, 2, 3]),       # NaN
            ([1, 2, 3], [1, float("inf"), 3]),       # inf
            ([2, 2, 2], [1, 2, 3]),                  # constant x
            ([1, 2, 3], [5, 5, 5]),                  # constant y
            (list(range(S.KENDALL_EXACT_MAX_N + 1)), list(range(S.KENDALL_EXACT_MAX_N + 1))),  # above the cap
        ]
        for x, y in bad:
            with self.assertRaises(ValueError, msg=(x, y)):
                S.kendall_exact_test(x, y)
def _lin(lo, hi):
    """1001 evenly spaced resamples: numpy's linear quantile q is lo + q (hi - lo)."""
    obs = (lo + hi) / 2
    return obs, np.linspace(lo, hi, 1001)


GOOD_ARM = {"delta_f1": _lin(-0.05, 0.02), "delta_brier": _lin(-0.02, 0.01)}
FAST = {"rpi4": 250.0, "jetson_8gb": 120.0}


class TestH1Verdict(unittest.TestCase):
    def test_k1_holds(self):
        v = S.h1_verdict({"qwen": GOOD_ARM}, FAST)
        self.assertEqual(v["verdict"], S.HOLDS)
        self.assertEqual((v["k"], v["failed"], v["refuted_by"]), (1, [], []))
        self.assertAlmostEqual(v["alpha_refute"], 0.05 / 3)
        f1 = v["per_arm"]["qwen"]["delta_f1"]
        # holds: two-sided, the 0.975 quantile = -0.05 + 0.975 * 0.07 = 0.01825 < 0.03
        self.assertAlmostEqual(f1["upper_bound_holds"], 0.01825)
        self.assertAlmostEqual(f1["holds_level"], 0.975)
        self.assertAlmostEqual(v["holds_level"], 0.975)
        # refute: two-sided at 0.05/3, the 0.05/6 quantile = -0.05 + 0.07 / 120
        self.assertAlmostEqual(f1["lower_bound_refute"], -0.05 + 0.07 / 120)
        self.assertAlmostEqual(f1["refute_level"], 1 - 0.05 / 6)
        self.assertAlmostEqual(v["refute_level"], 1 - 0.05 / 6)
        self.assertAlmostEqual(f1["observed"], -0.015)
        br = v["per_arm"]["qwen"]["delta_brier"]
        self.assertAlmostEqual(br["upper_bound_holds"], -0.02 + 0.975 * 0.03)  # 0.00925 < 0.015
        self.assertLess(br["p_holds"], 0.025)
        self.assertTrue(v["latency"]["holds"])
        self.assertIsNone(v["latency"]["interval"])

    def test_k3_one_arm_breaks_conjunction(self):
        # arm c: ΔF1 0.975 quantile = 0.029 + 0.975 * 0.04 = 0.068 >= 0.03 -> holds fails.
        # At one-sided alpha = 0.05 its lower bound would refute (0.05 quantile 0.031 > 0.03), but
        # the refutation bound is two-sided at 0.05/7: the 0.05/14 quantile is 0.029 + 0.002/14.
        arms = {"a": GOOD_ARM, "b": GOOD_ARM,
                "c": {"delta_f1": _lin(0.029, 0.069), "delta_brier": _lin(-0.02, 0.01)}}
        v = S.h1_verdict(arms, FAST)
        self.assertAlmostEqual(v["alpha_refute"], 0.05 / 7)
        self.assertEqual(v["k"], 3)
        self.assertEqual(v["verdict"], S.INCONCLUSIVE)
        self.assertEqual(v["failed"], ["c.delta_f1"])
        self.assertEqual(v["refuted_by"], [])
        c = v["per_arm"]["c"]["delta_f1"]
        self.assertAlmostEqual(c["upper_bound_holds"], 0.068)
        self.assertAlmostEqual(c["lower_bound_refute"], 0.029 + 0.002 / 14)
        self.assertAlmostEqual(c["refute_level"], 1 - 0.05 / 14)
        self.assertFalse(c["refuted"])
        self.assertTrue(v["per_arm"]["a"]["holds"])
        self.assertFalse(v["per_arm"]["c"]["holds"])
        # shift arm c up: 0.05/14 quantile = 0.035 + 0.045 * 0.05/14 > 0.03 -> refuted
        arms["c"] = {"delta_f1": _lin(0.035, 0.08), "delta_brier": _lin(-0.02, 0.01)}
        v = S.h1_verdict(arms, FAST)
        self.assertEqual(v["verdict"], S.REFUTED)
        self.assertEqual(v["refuted_by"], ["c.delta_f1"])
        self.assertAlmostEqual(v["per_arm"]["c"]["delta_f1"]["lower_bound_refute"], 0.035 + 0.045 * 0.05 / 14)

    def test_refuted_by_brier_lower_bound_only(self):
        # arm b: ΔF1 fine; ΔBrier (0.01/2) quantile = 0.02 + 0.02 * 0.005 = 0.0201 > 0.015
        arms = {"a": GOOD_ARM, "b": {"delta_f1": _lin(-0.05, 0.02), "delta_brier": _lin(0.02, 0.04)}}
        v = S.h1_verdict(arms, FAST)
        self.assertAlmostEqual(v["alpha_refute"], 0.01)
        self.assertEqual(v["verdict"], S.REFUTED)
        self.assertEqual(v["refuted_by"], ["b.delta_brier"])
        b = v["per_arm"]["b"]
        self.assertAlmostEqual(b["delta_brier"]["lower_bound_refute"], 0.0201)
        self.assertFalse(b["delta_f1"]["refuted"])
        self.assertTrue(b["delta_f1"]["holds_ok"])
        self.assertLess(b["delta_brier"]["p_refute"], 0.005)
        self.assertFalse(v["latency"]["refuted"])

    def test_refuted_by_latency_on_one_machine(self):
        v = S.h1_verdict({"qwen": GOOD_ARM}, {"rpi4": 150.0, "jetson_8gb": 99.9})
        self.assertEqual(v["verdict"], S.REFUTED)
        self.assertEqual(v["refuted_by"], ["latency.jetson_8gb"])
        self.assertEqual(v["latency"]["failed"], ["jetson_8gb"])
        self.assertFalse(v["per_arm"]["qwen"]["refuted"])
        # exactly 100 is enough
        self.assertEqual(S.h1_verdict({"qwen": GOOD_ARM}, {"rpi4": 100.0, "jetson_8gb": 100.0})["verdict"],
                         S.HOLDS)

    def test_two_sided_levels_pinned(self):
        """Samples where the one-sided reading would give a different verdict."""
        # holds side: 0.95 quantile = -0.07 + 0.95 * 0.103 = 0.02785 < 0.03, but the
        # 0.975 quantile = -0.07 + 0.975 * 0.103 = 0.030425 >= 0.03 -> not holds
        arm = {"delta_f1": _lin(-0.07, 0.033), "delta_brier": _lin(-0.02, 0.01)}
        v = S.h1_verdict({"a": arm}, FAST)
        self.assertEqual(v["verdict"], S.INCONCLUSIVE)
        self.assertEqual(v["failed"], ["a.delta_f1"])
        self.assertAlmostEqual(v["per_arm"]["a"]["delta_f1"]["upper_bound_holds"], 0.030425)
        self.assertLess(np.quantile(arm["delta_f1"][1], 0.95), 0.03)
        # refutation side, K = 1, alpha_refute = 0.05/3: the one-sided 0.05/3 quantile
        # 0.0293 + 0.06/60 = 0.0303 > 0.03 would refute; the two-sided 0.05/6 quantile
        # 0.0293 + 0.06/120 = 0.0298 does not
        arm = {"delta_f1": _lin(0.0293, 0.0893), "delta_brier": _lin(-0.02, 0.01)}
        v = S.h1_verdict({"a": arm}, FAST)
        self.assertEqual(v["verdict"], S.INCONCLUSIVE)
        self.assertEqual(v["refuted_by"], [])
        self.assertAlmostEqual(v["per_arm"]["a"]["delta_f1"]["lower_bound_refute"], 0.0298)
        self.assertGreater(np.quantile(arm["delta_f1"][1], 0.05 / 3), 0.03)

    def test_latency_per_arm_mapping_uses_minimum(self):
        arms = {"a": GOOD_ARM, "b": GOOD_ARM}
        v = S.h1_verdict(arms, {"rpi4": {"a": 300.0, "b": 99.0}, "jetson_8gb": 150.0})
        self.assertEqual(v["verdict"], S.REFUTED)
        self.assertEqual(v["refuted_by"], ["latency.rpi4"])
        self.assertEqual(v["latency"]["ratios"], {"rpi4": 99.0, "jetson_8gb": 150.0})
        self.assertEqual(v["latency"]["given"]["rpi4"], {"a": 300.0, "b": 99.0})
        v = S.h1_verdict(arms, {"rpi4": {"a": 300.0, "b": 101.0}, "jetson_8gb": {"a": 120.0, "b": 500.0}})
        self.assertEqual(v["verdict"], S.HOLDS)
        self.assertEqual(v["latency"]["ratios"], {"rpi4": 101.0, "jetson_8gb": 120.0})
        with self.assertRaises(ValueError):  # keys must equal the arms
            S.h1_verdict(arms, {"rpi4": {"a": 300.0}, "jetson_8gb": 150.0})
        with self.assertRaises(ValueError):
            S.h1_verdict(arms, {"rpi4": {"a": 300.0, "b": 200.0, "c": 200.0}, "jetson_8gb": 150.0})

    def test_alpha_refute_k3(self):
        v = S.h1_verdict({"a": GOOD_ARM, "b": GOOD_ARM, "c": GOOD_ARM}, FAST)
        self.assertEqual(v["alpha_refute"], 0.05 / 7)
        self.assertEqual(v["verdict"], S.HOLDS)

    def test_bootstrap_results_and_basic_bounds(self):
        rng = np.random.default_rng(11)
        sessions = np.repeat(np.arange(6), 10)
        configs = np.tile(np.repeat([0, 1], 5), 6)
        d = S.ClusteredDesign(sessions, configs)
        x, g = rng.normal(0.0, 0.05, 60), rng.normal(0.0, 0.05, 60)
        r = S.paired_bootstrap(np.mean, x, g, n_resamples=500, design=d)
        v = S.h1_verdict({"x": {"delta_f1": r, "delta_brier": r}}, FAST)
        self.assertAlmostEqual(v["per_arm"]["x"]["delta_f1"]["upper_bound_holds"], r.upper_bound(0.975))
        self.assertAlmostEqual(v["per_arm"]["x"]["delta_f1"]["lower_bound_refute"], r.lower_bound(1 - 0.05 / 6))
        self.assertEqual(v["per_arm"]["x"]["delta_f1"]["p_holds"], r.p_less(0.03))
        vb = S.h1_verdict({"x": {"delta_f1": r, "delta_brier": r}}, FAST, bounds="basic")
        self.assertAlmostEqual(vb["per_arm"]["x"]["delta_f1"]["upper_bound_holds"], r.basic_upper_bound(0.975))
        self.assertEqual(vb["per_arm"]["x"]["delta_f1"]["p_holds"], r.p_less(0.03, "recentred"))

    def test_rejects_bad_input(self):
        with self.assertRaises(ValueError):
            S.h1_verdict({}, FAST)
        with self.assertRaises(ValueError):
            S.h1_verdict({"a": GOOD_ARM}, {"rpi4": 200.0})
        with self.assertRaises(ValueError):
            S.h1_verdict({"a": GOOD_ARM}, {"rpi4": 200.0, "jetson_8gb": float("nan")})
        with self.assertRaises(ValueError):
            S.h1_verdict({"a": {"delta_f1": GOOD_ARM["delta_f1"]}}, FAST)
        with self.assertRaises(ValueError):
            S.h1_verdict({"a": {"delta_f1": [0.1, 0.2, 0.3], "delta_brier": GOOD_ARM["delta_brier"]}}, FAST)
        with self.assertRaises(ValueError):
            S.h1_verdict({"a": GOOD_ARM}, FAST, bounds="bogus")


class TestGate(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.snap = os.path.join(self.tmp.name, "s.json")
        with open(self.snap, "w") as f:
            f.write("{}")

    def tearDown(self):
        self.tmp.cleanup()

    def _script(self, body):
        p = os.path.join(self.tmp.name, "labelgen")
        with open(p, "w") as f:
            f.write("#!/bin/sh\n" + body)
        os.chmod(p, os.stat(p).st_mode | stat.S_IEXEC)
        return p

    def test_missing_binary(self):
        with self.assertRaises(G.GateUnavailable):
            G.gate_check({"a": 1}, self.snap, binary=os.path.join(self.tmp.name, "nope"))
        self.assertTrue(issubclass(G.GateUnavailable, NotImplementedError))

    def test_missing_subcommand(self):
        b = self._script('echo "flag provided but not defined: -snapshot" >&2; exit 2\n')
        with self.assertRaises(G.GateUnavailable):
            G.gate_check({}, self.snap, binary=b)

    def test_protocol(self):
        b = self._script('[ "$1" = gate ] && [ "$2" = -snapshot ] || exit 3\n'
                         'cat >/dev/null; echo \'{"passed": false, "violations": ["cites x"]}\'\n')
        r = G.gate_check({"answer": 1}, self.snap, binary=b)
        self.assertEqual(r, G.GateResult(False, ["cites x"]))
        bad = self._script("echo not-json\n")
        with self.assertRaises(G.GateError):
            G.gate_check({}, self.snap, binary=bad)

    def test_flags(self):
        b = self._script('printf "%s\\n" "$@" > "$(dirname "$0")/args"; '
                         'for a in "$@"; do case "$prev" in -transcript) cp "$a" "$(dirname "$0")/tr";; esac; prev="$a"; done; '
                         'cat >/dev/null; echo \'{"passed": true, "violations": []}\'\n')
        G.gate_check({}, self.snap, binary=b, task="review", candidate="a->b",
                     require=[{"kind": "property", "id": "a"}, {"kind": "edge", "id": "discovered", "from": "a",
                                                               "to": "b"}],
                     transcript=[{"tool": "get_state"}], redact=True)
        with open(os.path.join(os.path.dirname(b), "args")) as f:
            args = f.read().split("\n")
        for flag, val in (("-task", "review"), ("-candidate", "a->b"), ("-require", "a"),
                          ("-require-edge", "a|b|discovered")):
            self.assertEqual(args[args.index(flag) + 1], val)
        self.assertIn("-redact", args)
        with open(os.path.join(os.path.dirname(b), "tr")) as f:
            self.assertEqual([json.loads(line) for line in f], [{"tool": "get_state"}])
        self.assertFalse(os.path.exists(args[args.index("-transcript") + 1]))  # the temp file is removed

    def test_fake(self):
        f = G.FakeGate()
        self.assertTrue(f({"grounded": True}, "x").passed)
        self.assertFalse(f('{"grounded": false}', "x").passed)
        self.assertEqual(len(f.calls), 2)


def rec(id_, label, family="linear", scenario="sc1", seed=1000, undirected=False, label_reverse=None,
        frm="x", to="y", tier0=None, **kw):
    """A dataset record in labelgen's schema (SCHEMA.md)."""
    r = {"id": id_, "candidate_id": id_.split("/", 1)[-1], "scenario": scenario, "family": family, "seed": seed,
         "from": frm, "to": to, "undirected": undirected, "label": label,
         "tier0": tier0 or {"settled": False}, "snapshot_id": "snap1"}
    if undirected:
        r["label_reverse"] = label_reverse
    r.update(kw)
    return r


class TestHarness(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = self.tmp.name
        os.makedirs(os.path.join(self.root, "data", "tier1"))
        os.makedirs(os.path.join(self.root, "data", "tier2"))
        os.makedirs(os.path.join(self.root, "data", "snapshots"))
        for s in ("snap1",):
            with open(os.path.join(self.root, "data", "snapshots", s + ".json"), "w") as f:
                f.write("{}")

    def tearDown(self):
        self.tmp.cleanup()

    def write(self, rel, rows):
        p = os.path.join(self.root, rel)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        return p

    def write_lock(self, candidate_path, digest=None):
        if digest is None:
            with open(candidate_path, "rb") as f:
                digest = hashlib.sha256(f.read()).hexdigest()
        p = os.path.join(self.root, "STUDY.lock")
        with open(p, "w") as f:
            f.write(f"real_set_candidates_sha256: {digest}\n")
        return p

    def tier1_dataset(self, family="linear"):
        return [
            rec("s1/c1", "causal", family, scenario="s1"),
            rec("s1/c2", "spurious", family, scenario="s1"),
            rec("s2/c3", "causal", family, scenario="s2", seed=1001, undirected=True, label_reverse="spurious",
                frm="a", to="b"),
            rec("s2/c4", "confounded", family, scenario="s2", seed=1001),
        ]

    def preds(self):
        base = {"model_id": "m", "seed": 1, "technique": "zero-shot"}
        return [
            dict(base, item_id="s1/c1", p_confirm=0.6, p_reject=0.2, p_defer=0.1, latency_ms=10),  # confirm, right
            dict(base, item_id="s1/c2", p_confirm=0.1, p_reject=0.7, p_defer=0.1, latency_ms=30),  # reject, right
            dict(base, item_id="s2/c3", p_confirm=0.7, p_reject=0.2, p_defer=0.0, latency_ms=20,  # wrong end -> FN
                 orientation={"a": 0.1, "b": 0.8, "unclear": 0.1}),
            dict(base, item_id="s2/c4", p_confirm=0.2, p_reject=0.1, p_defer=0.1),  # mass 0.4 -> wrong -> FP
            {"model_id": "gbt", "seed": 0, "technique": "gbt", "item_id": "s1/c1", "p_causal": 0.9},
        ]

    def test_tier1_end_to_end(self):
        ds = self.write("data/tier1/val.jsonl", self.tier1_dataset())
        pr = self.write("p.jsonl", self.preds())
        out = os.path.join(self.root, "out.json")
        items = os.path.join(self.root, "items.jsonl")
        self.assertEqual(H.main(["--dataset", ds, "--predictions", pr, "--out", out, "--items-out", items]), 0)
        with open(out) as f:
            s = json.load(f)
        g = {x["model_id"]: x for x in s["groups"]}
        t1 = g["m"]["tier1"]
        # y_true [1,0,1,0], y_pred [1,0,0,1]: class1 tp1 fp1 fn1 -> .5; class0 tp1 fp1 fn1 -> .5
        self.assertAlmostEqual(t1["macro_f1"], 0.5)
        self.assertEqual(t1["n_low_option_mass"], 1)
        self.assertEqual(t1["n_wrong_orientation"], 1)
        self.assertEqual(t1["accuracy"], 0.5)
        # s2/c4 is below MinOptionMass: scored at P(causal) = 0.5 (plan), its renormalised 2/3 kept as raw
        p = [0.75, 0.125, 0.7 / 0.9, 0.5]
        self.assertAlmostEqual(t1["brier"], M.brier(p, [1, 0, 1, 0]))
        self.assertAlmostEqual(t1["ece_15_equal_mass"], M.ece(p, [1, 0, 1, 0]))
        self.assertEqual(g["m"]["cost"]["median_latency_ms"], 20)
        self.assertEqual(g["m"]["n_scenarios"], 2)
        self.assertIsNone(g["gbt"]["tier1"]["macro_f1"])  # one item, one class: undefined -> null
        with open(items) as f:
            rows = [json.loads(x) for x in f]
        self.assertEqual(len(rows), 5)
        r3 = next(r for r in rows if r["item_id"] == "s2/c3")
        self.assertEqual((r3["scenario"], r3["scenario_seed"], r3["seed"]), ("s2", 1001, 1))
        r4 = next(r for r in rows if r["item_id"] == "s2/c4")
        self.assertEqual(r4["p_causal"], 0.5)
        self.assertAlmostEqual(r4["p_causal_raw"], 2 / 3)
        self.assertEqual(r3["p_causal"], r3["p_causal_raw"])

    def test_invalid_item_scored_at_half(self):
        """Plan: "An item below `MinOptionMass` gets P(causal) = 0.5" -- its Brier contribution is (0.5 - y)^2,
        and an undefined P(causal) likewise; valid items keep their P(causal)."""
        ds = {r["id"]: r for r in [rec("s/a", "causal"), rec("s/b", "spurious"), rec("s/c", "causal"),
                                   rec("s/d", "spurious")]}
        base = {"model_id": "m", "seed": 0}
        preds = [dict(base, item_id="s/a", p_confirm=0.1, p_reject=0.8, p_defer=0.1, option_mass=0.3),  # low, y=1
                 dict(base, item_id="s/b", p_confirm=0.9, p_reject=0.05, p_defer=0.05, option_mass=0.2),  # low, y=0
                 dict(base, item_id="s/c", p_confirm=0.0, p_reject=0.0, p_defer=1.0, option_mass=0.9),  # undefined
                 dict(base, item_id="s/d", p_confirm=0.2, p_reject=0.6, p_defer=0.2, option_mass=0.9)]  # valid
        s, items = H.evaluate(ds, preds)
        by = {r["item_id"]: r for r in items}
        self.assertEqual((by["s/a"]["p_causal"], by["s/b"]["p_causal"], by["s/c"]["p_causal"]), (0.5, 0.5, 0.5))
        self.assertAlmostEqual(by["s/a"]["p_causal_raw"], 0.1 / 0.9)
        self.assertAlmostEqual(by["s/b"]["p_causal_raw"], 0.9 / 0.95)
        self.assertEqual(by["s/d"]["p_causal"], 0.25)
        t1 = s["groups"][0]["tier1"]
        self.assertAlmostEqual(t1["brier"], ((0.5 - 1) ** 2 + (0.5 - 0) ** 2 + (0.5 - 1) ** 2 + 0.25 ** 2) / 4)
        self.assertAlmostEqual(t1["ece_15_equal_mass"], M.ece([0.5, 0.5, 0.5, 0.25], [1, 0, 1, 0]))

    def test_tier2_probabilities_scored_at_half_below_min_mass(self):
        ds = {"s/a/review": rec("s/a/review", "causal", tier=2), "s/b/review": rec("s/b/review", "spurious", tier=2)}
        base = {"model_id": "m", "seed": 0, "tier": 2, "answer": {"suggested_action": "reject"}}
        preds = [dict(base, item_id="s/a/review", p_confirm=0.1, p_reject=0.8, p_defer=0.1, option_mass=0.3),
                 dict(base, item_id="s/b/review", p_confirm=0.3, p_reject=0.6, p_defer=0.1, option_mass=0.9)]
        always = lambda *a, **k: H.GateResult(True, [])  # noqa: E731
        s, items = H.evaluate(ds, preds, gate=always, snapshots="/nonexistent", require_transcript=False)
        by = {r["item_id"]: r for r in items}
        self.assertEqual(by["s/a/review"]["p_causal"], 0.5)
        self.assertAlmostEqual(by["s/a/review"]["p_causal_raw"], 0.1 / 0.9)
        self.assertAlmostEqual(s["groups"][0]["tier2_review"]["brier"], ((0.5 - 1) ** 2 + (1 / 3) ** 2) / 2)

    def test_cli_records_input_identity(self):
        ds = self.write("data/tier1/val.jsonl", self.tier1_dataset())
        pr = self.write("p.jsonl", self.preds())
        out = os.path.join(self.root, "out.json")
        self.assertEqual(H.main(["--dataset", ds, "--predictions", pr, "--out", out]), 0)
        with open(out) as f:
            s = json.load(f)
        sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()  # noqa: E731
        ds_abs, pr_abs = str(Path(ds).resolve()), str(Path(pr).resolve())
        self.assertEqual(s["dataset"], [ds])
        self.assertEqual(s["dataset_resolved"], [ds_abs])
        self.assertEqual(s["dataset_sha256"], {ds_abs: sha(ds)})
        self.assertEqual((s["predictions_resolved"], s["predictions_sha256"]), (pr_abs, sha(pr)))
        self.assertIs(s["allow_heldout"], False)

    def test_cli_refuses_input_changed_between_hash_and_read(self):
        # The file changes after the harness hashed it but before it is parsed: the summary would carry the
        # first hash with metrics from the new bytes. The post-scoring re-check must refuse it.
        ds = self.write("data/tier1/val.jsonl", self.tier1_dataset())
        pr = self.write("p.jsonl", self.preds())
        out = os.path.join(self.root, "changed.json")
        real_load = H.load_dataset

        def load_after_edit(paths, *args, **kwargs):
            with open(ds, "a") as f:
                f.write("\n")  # same records, different bytes
            return real_load(paths, *args, **kwargs)

        with mock.patch.object(H, "load_dataset", side_effect=load_after_edit):
            with contextlib.redirect_stderr(io.StringIO()) as err:
                self.assertEqual(H.main(["--dataset", ds, "--predictions", pr, "--out", out]), 2)
        self.assertIn("changed while being scored", err.getvalue())
        self.assertFalse(os.path.exists(out))
        with contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(H.main(["--dataset", os.path.join(self.root, "missing.jsonl"),
                                     "--predictions", pr, "--out", out]), 2)  # unreadable input: refused, no traceback

    def test_cli_gate_faults_exit_2_without_traceback(self):
        """C-10: a gate that breaks its protocol (GateError) or a missing snapshot (FileNotFoundError)
        ends with a message and exit 2, and no summary is written."""
        ds = self.write("data/tier1/val.jsonl", self.tier1_dataset())
        pr = self.write("p.jsonl", self.preds())
        for exc in (G.GateError("labelgen gate: not JSON"), FileNotFoundError("snapshot /x/s.json does not exist")):
            out = os.path.join(self.root, f"gate-fault-{type(exc).__name__}.json")
            with self.subTest(exc=type(exc).__name__), mock.patch.object(H, "evaluate", side_effect=exc), \
                    contextlib.redirect_stderr(io.StringIO()) as err:
                self.assertEqual(H.main(["--dataset", ds, "--predictions", pr, "--out", out]), 2)
            self.assertIn(str(exc), err.getvalue())
            self.assertFalse(os.path.exists(out))

    def test_join_on_id_not_candidate_id(self):
        # the same candidate in two scenarios with different labels
        ds = H.load_dataset([self.write("data/tier1/val.jsonl", [
            rec("s1/p", "causal", scenario="s1"), rec("s2/p", "spurious", scenario="s2", seed=1001)])])
        base = {"model_id": "m", "seed": 0, "p_causal": 0.9}
        _, items = H.evaluate(ds, [dict(base, item_id="s1/p"), dict(base, item_id="s2/p")])
        self.assertEqual([r["correct"] for r in items], [True, False])
        with self.assertRaises(H.DataError):
            H.evaluate(ds, [dict(base, item_id="p")])  # a bare candidate_id is not a key

    def test_schema_errors(self):
        with self.assertRaises(H.DataError):  # no id
            H.load_dataset([self.write("data/tier1/a.jsonl", [{"candidate_id": "c", "label": "causal"}])])
        r = rec("s/c", "causal")
        del r["tier0"]
        with self.assertRaises(H.DataError):
            H.load_dataset([self.write("data/tier1/b.jsonl", [r])])
        r = rec("s/c", "causal", undirected=True)
        del r["label_reverse"]
        with self.assertRaises(H.DataError):
            H.load_dataset([self.write("data/tier1/c.jsonl", [r])])
        ds = H.load_dataset([self.write("data/tier1/d.jsonl", [rec("s/u", "unlabelled")])])
        with self.assertRaises(H.DataError):
            H.evaluate(ds, [{"item_id": "s/u", "model_id": "m", "seed": 0, "p_causal": 0.5}])
        # extra fields the Go side may add are tolerated
        H.load_dataset([self.write("data/tier1/e.jsonl",
                                   [rec("s/c", "causal", source="sim", domain_sha256="ab" * 32)])])

    def test_classical_orientation(self):
        ds = H.load_dataset([self.write("data/tier1/val.jsonl", self.tier1_dataset())])
        base = {"model_id": "lr", "seed": 0, "item_id": "s2/c3", "p_causal": 0.8}
        _, it = H.evaluate(ds, [base])
        self.assertFalse(it[0]["correct"])  # no orientation: an undirected confirm is wrong
        self.assertTrue(it[0]["no_orientation"])
        _, it = H.evaluate(ds, [dict(base, orientation="a")])  # deterministic end id
        self.assertTrue(it[0]["correct"])
        _, it = H.evaluate(ds, [dict(base, orientation="b")])
        self.assertFalse(it[0]["correct"])
        self.assertTrue(it[0]["wrong_orientation"])

    def test_refuses_heldout_family(self):
        for fam in ("saturation", "twin"):
            ds = H.load_dataset([self.write(f"data/tier1/{fam}.jsonl", self.tier1_dataset(fam))])
            with self.assertRaises(H.HeldOutError):
                H.evaluate(ds, self.preds())
            summary, _ = H.evaluate(ds, self.preds(), allow_heldout=True)
            self.assertTrue(summary["allow_heldout"])

    def test_refuses_heldout_cli(self):
        ds = self.write("data/tier1/test.jsonl", self.tier1_dataset("twin"))
        pr = self.write("p.jsonl", self.preds())
        out = os.path.join(self.root, "o.json")
        with contextlib.redirect_stderr(io.StringIO()) as err:
            self.assertEqual(H.main(["--dataset", ds, "--predictions", pr, "--out", out]), 2)
        self.assertIn("held-out", err.getvalue())
        self.assertFalse(os.path.exists(out))

    def test_refuses_real_set(self):
        real = self.write("data/real/candidates.jsonl", self.tier1_dataset())
        with self.assertRaises(H.HeldOutError):
            H.load_dataset([real])
        no_hash_lock = os.path.join(self.root, "no-hash.lock")
        with open(no_hash_lock, "w") as f:
            f.write("study: test\n")
        hand_lock = self.write_lock(real)
        with mock.patch.object(H, "default_study_lock", return_value=no_hash_lock):
            with self.assertRaisesRegex(H.HeldOutError, "no real_set_candidates_sha256"):
                H.load_dataset([real], allow_heldout=True)
            with self.assertRaises(SystemExit) as exc:
                H.main(["--dataset", real, "--predictions", self.write("p.jsonl", self.preds()),
                        "--out", os.path.join(self.root, "hand-lock.json"), "--allow-heldout",
                        "--study-lock", hand_lock])
            self.assertEqual(exc.exception.code, 2)
        real2 = self.write("data/realset-2027/tier1/x.jsonl", self.tier1_dataset())
        with self.assertRaises(H.HeldOutError):
            H.load_dataset([real2])
        tagged = self.write("data/tier1/x.jsonl", [dict(self.tier1_dataset()[0], source="real")])
        with self.assertRaises(H.HeldOutError):
            H.load_dataset([tagged])
        H.load_dataset([self.write("data/tier1/y.jsonl", [dict(self.tier1_dataset()[0], source="sim")])])
        candidate_file = self.write("data/real/candidates.jsonl",
                                    [dict(r, source="real") for r in self.tier1_dataset()])  # as frozen: tagged real
        lock = self.write_lock(candidate_file)
        with mock.patch.object(H, "default_study_lock", return_value=lock):
            tagged_ds = H.load_dataset([tagged], allow_heldout=True, real_candidates=candidate_file)
            tagged_preds = [dict(self.preds()[0], item_id="s1/c1")]
            # unmarked, but its item_id is a frozen candidate's: guarded as a real prediction
            H.guard_real_predictions(os.path.join(self.root, "p.jsonl"), tagged_preds, True, candidate_file)
        H.evaluate(tagged_ds, tagged_preds, allow_heldout=True)  # in the frozen file

    def test_real_guard_hardening(self):
        # An id or scenario shaped like a real session marks a record real even with every other marker removed.
        real_by_id = dict(self.tier1_dataset()[0], id="s01-rpi4/c1", scenario="s01-rpi4", family="synthetic")
        real_by_id.pop("source", None)
        with self.assertRaises(H.HeldOutError):
            H.load_dataset([self.write("data/tier1/ids.jsonl", [real_by_id])], allow_heldout=True)
        # A caller writing _frozen_verified=True cannot unlock scoring; only load_dataset's private marker can.
        forged = dict(self.tier1_dataset()[0], source="real", _frozen_verified=True)
        with self.assertRaises(H.HeldOutError):
            H.score_item(self.preds()[0], forged, None, None, "full")
        with self.assertRaises(H.HeldOutError):
            H.evaluate({forged["id"]: forged}, [self.preds()[0]], allow_heldout=True)
        # After the freeze, a record with the frozen id and labels but another field changed is refused.
        candidates = self.write("data/real/candidates.jsonl", self.tier1_dataset())
        lock = self.write_lock(candidates)
        changed = [dict(r) for r in self.tier1_dataset()]
        changed[2]["from"], changed[2]["to"] = changed[2]["to"], changed[2]["from"]
        changed_file = self.write("data/real/sessions/s.jsonl", changed)
        retyped = [dict(r) for r in self.tier1_dataset()]
        retyped[0]["seed"] = float(retyped[0]["seed"])  # 1000 -> 1000.0: equal in Python, not in JSON
        retyped_file = self.write("data/real/sessions/t.jsonl", retyped)
        with mock.patch.object(H, "default_study_lock", return_value=lock):
            with self.assertRaisesRegex(H.HeldOutError, "differs from the frozen candidates"):
                H.load_dataset([changed_file], allow_heldout=True, real_candidates=candidates)
            with self.assertRaisesRegex(H.HeldOutError, "differs from the frozen candidates"):
                H.load_dataset([retyped_file], allow_heldout=True, real_candidates=candidates)
            ok = H.load_dataset([candidates], allow_heldout=True)
            ok_preds = [self.preds()[0]]
            H.guard_real_predictions(os.path.join(self.root, "p.jsonl"), ok_preds, True, candidates)
        H.score_item(ok_preds[0], ok["s1/c1"], None, None, "full")  # both verified (load and guard): allowed

    def test_real_record_detection_and_frozen_membership(self):
        base = self.tier1_dataset()
        marked = [  # each record real by a different marker; the frozen file holds the same records
            dict(base[0], source="Real"),
            dict(base[1], family="REAL"),
            dict(base[2], session="r01-session-a"),
            dict(base[3], session="s12-session-b"),
        ]
        candidates = self.write("data/real/candidates.jsonl", marked)
        lock = self.write_lock(candidates)
        tagged = self.write("data/tier1/tagged-real.jsonl", marked)
        with mock.patch.object(H, "default_study_lock", return_value=lock):
            ds = H.load_dataset([tagged], allow_heldout=True, real_candidates=candidates)
        self.assertTrue(all(rec["_frozen_verified"] for rec in ds.values()))

        unknown = self.write("data/tier1/unknown-real.jsonl", [
            dict(rec("new/item", "causal", source="real"))
        ])
        changed_label = self.write("data/tier1/changed-real.jsonl", [
            dict(base[0], source="real", label="spurious")
        ])
        changed_reverse = self.write("data/tier1/changed-reverse.jsonl", [
            dict(base[2], source="real", label_reverse="causal")
        ])
        with mock.patch.object(H, "default_study_lock", return_value=lock):
            with self.assertRaisesRegex(H.HeldOutError, "real record new/item is not in the frozen candidates"):
                H.load_dataset([unknown], allow_heldout=True, real_candidates=candidates)
            with self.assertRaisesRegex(H.HeldOutError, "real record s1/c1 label differs"):
                H.load_dataset([changed_label], allow_heldout=True, real_candidates=candidates)
            with self.assertRaisesRegex(H.HeldOutError, "real record s2/c3 label differs"):
                H.load_dataset([changed_reverse], allow_heldout=True, real_candidates=candidates)

    def test_real_library_entry_points_require_verified_records(self):
        rec_real = rec("s1/c1", "causal", source="real")
        pred = dict(self.preds()[0], item_id="s1/c1")
        with self.assertRaisesRegex(H.HeldOutError, "not been verified"):
            H.score_item(pred, rec_real, None, None, "full")
        with self.assertRaisesRegex(H.HeldOutError, "not been verified"):
            H.grounded_reward(pred, rec_real, G.FakeGate())
        with self.assertRaisesRegex(H.HeldOutError, "not been verified"):
            H.evaluate({"s1/c1": rec_real}, [pred], allow_heldout=True)

    def test_real_set_requires_matching_frozen_hash(self):
        real = self.write("data/real/candidates.jsonl", self.tier1_dataset())
        wrong_lock = self.write_lock(real, "0" * 64)
        refused_out = os.path.join(self.root, "mismatch.json")
        pr = self.write("p.jsonl", self.preds())
        with mock.patch.object(H, "default_study_lock", return_value=wrong_lock):
            with self.assertRaisesRegex(H.HeldOutError, "does not match the frozen hash"):
                H.load_dataset([real], allow_heldout=True)
            with contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(H.main(["--dataset", real, "--predictions", pr, "--out", refused_out,
                                         "--allow-heldout"]), 2)
        self.assertFalse(os.path.exists(refused_out))

        lock = self.write_lock(real)
        with mock.patch.object(H, "default_study_lock", return_value=lock):
            ds = H.load_dataset([real], allow_heldout=True)
        out = os.path.join(self.root, "out.json")
        with mock.patch.object(H, "default_study_lock", return_value=lock):
            # unmarked predictions of frozen ids are real predictions: without the frozen file they are not guarded
            with contextlib.redirect_stderr(io.StringIO()) as err:
                self.assertEqual(H.main(["--dataset", real, "--predictions", pr, "--out", out,
                                         "--allow-heldout"]), 2)
            self.assertIn("has not been verified", err.getvalue())
            self.assertFalse(os.path.exists(out))
            self.assertEqual(H.main(["--dataset", real, "--predictions", pr, "--out", out,
                                     "--allow-heldout", "--real-candidates", real]), 0)
        self.assertTrue(os.path.exists(out))
        self.assertEqual(set(ds), {r["id"] for r in self.tier1_dataset()})

    def test_real_predictions_require_frozen_candidates_argument(self):
        ds = self.write("data/tier1/val.jsonl", self.tier1_dataset())
        real_predictions = self.write("data/real/predictions.jsonl",
                                      [dict(p, source="real") for p in self.preds()])
        out = os.path.join(self.root, "refused.json")
        with contextlib.redirect_stderr(io.StringIO()) as err:
            self.assertEqual(H.main(["--dataset", ds, "--predictions", real_predictions,
                                     "--out", out, "--allow-heldout"]), 2)
        self.assertIn("--real-candidates", err.getvalue())
        self.assertFalse(os.path.exists(out))

        candidates = self.write("data/real/candidates.jsonl", self.tier1_dataset())
        lock = self.write_lock(candidates)
        with mock.patch.object(H, "default_study_lock", return_value=lock):
            # real predictions scored against a simulated dataset: refused (they belong to the frozen set)
            self.assertEqual(H.main(["--dataset", ds, "--predictions", real_predictions,
                                     "--out", out, "--allow-heldout",
                                     "--real-candidates", candidates]), 2)
            self.assertFalse(os.path.exists(out))
            # against the frozen candidates themselves: allowed
            self.assertEqual(H.main(["--dataset", candidates, "--predictions", real_predictions,
                                     "--out", out, "--allow-heldout",
                                     "--real-candidates", candidates]), 0)
        self.assertTrue(os.path.exists(out))

        tagged_predictions = self.write("data/tier1/tagged-predictions.jsonl",
                                        [dict(p, source="real") for p in self.preds()])
        tagged_out = os.path.join(self.root, "tagged-refused.json")
        with contextlib.redirect_stderr(io.StringIO()) as err:
            self.assertEqual(H.main(["--dataset", ds, "--predictions", tagged_predictions,
                                     "--out", tagged_out, "--allow-heldout"]), 2)
        self.assertIn("--real-candidates", err.getvalue())
        self.assertFalse(os.path.exists(tagged_out))

    def test_frozen_hash_parses_the_bytes_it_checked(self):
        candidates = self.write("data/real/candidates.jsonl", self.tier1_dataset())
        lock = self.write_lock(candidates)
        original_read = H._read_jsonl_bytes

        def read_then_replace(path):
            data = original_read(path)
            changed = [dict(r, label="spurious") if r["id"] == "s1/c1" else r
                       for r in self.tier1_dataset()]
            with open(path, "wb") as f:
                f.write("".join(json.dumps(r) + "\n" for r in changed).encode("utf-8"))
            return data

        with mock.patch.object(H, "default_study_lock", return_value=lock):
            with mock.patch.object(H, "_read_jsonl_bytes", side_effect=read_then_replace) as read:
                frozen = H._load_frozen_candidates(candidates)
        read.assert_called_once_with(candidates)
        self.assertEqual(frozen[0]["label"], "causal")

    def frozen_real(self):
        """Synthetic frozen candidates tagged real, and a lock pinning them."""
        cands = [dict(r, source="real") for r in self.tier1_dataset()]
        path = self.write("data/real/candidates.jsonl", cands)
        return cands, path, self.write_lock(path)

    @staticmethod
    def explain_item(anchor, template="subject_count"):
        """An Explain question as gen/tier2_tasks.explain_tasks builds it, with a synthetic question and truth."""
        task = {k: anchor[k] for k in T2.ANCHOR_FIELDS if k in anchor}
        task.update(id=f"{anchor['snapshot_id']}/explain/{template}", anchor_id=anchor["id"], tier=2,
                    task="explain", registry="explain", template=template, question="how many subjects?",
                    answer_type="integer", explain_truth=3, explain_tolerance=0, gate_require=[])
        return task

    def test_real_review_tasks_verified_through_frozen_parent(self):
        cands, candidates, lock = self.frozen_real()
        review = T2.review_task(cands[2])
        ok = self.write("data/real/tier2/val.jsonl", [review])
        path = os.path.join(self.root, "p.jsonl")
        with mock.patch.object(H, "default_study_lock", return_value=lock):
            ds = H.load_dataset([ok], allow_heldout=True, real_candidates=candidates)
            self.assertIs(ds[review["id"]]["_frozen_verified"], H._VERIFIED)
            preds = [{"item_id": review["id"], "model_id": "m", "seed": 1, "source": "real"}]
            H.guard_real_predictions(path, preds, True, candidates)  # accepted by the same parent
            self.assertIs(preds[0]["_frozen_verified"], H._VERIFIED)

            refused = {
                "copied field changed": (dict(review, label="spurious"), "differs from the review task"),
                "copied field retyped": (dict(review, seed=float(review["seed"])), "differs from the review task"),
                "parent not frozen": (T2.review_task(rec("s9/c9", "causal", source="real")),
                                      "tier1_id 's9/c9' is not in the frozen candidates"),
                "forged tier": (dict(review, tier=1), "differs from the review task"),
                "bool tier": (dict(review, tier=True), "differs from the review task"),
                "forged gate_require": (dict(review, gate_require=[]), "differs from the review task"),
            }
            for n, (name, (bad, msg)) in enumerate(refused.items()):
                with self.subTest(name):
                    bad_path = self.write(f"data/real/tier2/bad-{n}.jsonl", [bad])
                    with self.assertRaisesRegex(H.HeldOutError, msg):
                        H.load_dataset([bad_path], allow_heldout=True, real_candidates=candidates)
            with self.assertRaisesRegex(H.HeldOutError, "not in the frozen candidates"):
                H.guard_real_predictions(path, [{"item_id": "s9/c9/review", "model_id": "m", "seed": 1,
                                                 "source": "real"}], True, candidates)

    def test_real_explain_items_refused_until_pinned(self):
        cands, candidates, lock = self.frozen_real()
        explain = self.explain_item(cands[0])  # anchored exactly as the generator anchors it
        variants = {
            "anchor_id": explain,
            "explain id only": {k: v for k, v in explain.items() if k not in ("anchor_id", "task")},
            "task explain only": dict({k: v for k, v in explain.items() if k != "anchor_id"}, id="s1/c1/q"),
            "with tier1_id too": dict(explain, tier1_id=cands[0]["id"]),
        }
        path = os.path.join(self.root, "p.jsonl")
        with mock.patch.object(H, "default_study_lock", return_value=lock):
            for n, (name, item) in enumerate(variants.items()):
                with self.subTest(name):
                    f = self.write(f"data/real/tier2/explain-{n}.jsonl", [item])
                    with self.assertRaisesRegex(H.HeldOutError, "Explain items need a STUDY.lock pin"):
                        H.load_dataset([f], allow_heldout=True, real_candidates=candidates)
            # its prediction too, although a frozen candidate carries that snapshot
            pred = {"item_id": explain["id"], "model_id": "m", "seed": 1, "source": "real", "answer": {}}
            with self.assertRaisesRegex(H.HeldOutError, "Explain items need a STUDY.lock pin"):
                H.guard_real_predictions(path, [pred], True, candidates)
            self.assertNotIn("_frozen_verified", pred)

    def test_real_prediction_cannot_retask_its_record(self):
        cands, candidates, lock = self.frozen_real()
        review = T2.review_task(cands[0])
        with mock.patch.object(H, "default_study_lock", return_value=lock):
            ds = H.load_dataset([candidates, self.write("data/real/tier2/r.jsonl", [review])],
                                allow_heldout=True, real_candidates=candidates)
            path = os.path.join(self.root, "p.jsonl")
            # tier 2 on a frozen tier-1 record: would score a gated review of a tier-1 item
            up = [dict(self.preds()[0], source="real", tier=2)]
            # tier 1 on a frozen tier-2 review record: would score the forced choice with no gate
            down = [dict(self.preds()[0], item_id=review["id"], source="real", tier=1)]
            for preds in (up, down):
                H.guard_real_predictions(path, preds, True, candidates)
        for preds, msg in ((up, "has tier 2, but its frozen record is tier 1"),
                           (down, "has tier 1, but its frozen record is tier 2")):
            with self.subTest(msg):
                with self.assertRaisesRegex(H.HeldOutError, msg):
                    H.evaluate(ds, preds, G.FakeGate(), allow_heldout=True)
                with mock.patch.object(H, "score_item") as scored:  # refused at the join, before any scoring
                    with self.assertRaisesRegex(H.HeldOutError, msg):
                        H.evaluate(ds, preds, G.FakeGate(), allow_heldout=True)
                scored.assert_not_called()
                with self.assertRaisesRegex(H.HeldOutError, msg):  # a library caller scoring one item
                    H.score_item(preds[0], ds[str(preds[0]["item_id"])], G.FakeGate(), None, "full")
        # agreeing (or absent) tier is scored as before
        same = [dict(self.preds()[0], source="real", tier=1)]
        with mock.patch.object(H, "default_study_lock", return_value=lock):
            H.guard_real_predictions(os.path.join(self.root, "p.jsonl"), same, True, candidates)
        H.evaluate({"s1/c1": ds["s1/c1"]}, same, allow_heldout=True)

    def test_evaluate_refuses_unverified_real_prediction(self):
        ds = H.load_dataset([self.write("data/tier1/val.jsonl", self.tier1_dataset())])  # simulated, verified-free
        pred = dict(self.preds()[0], source="real")  # marked real, never through guard_real_predictions
        with self.assertRaisesRegex(H.HeldOutError, "real record s1/c1 has not been verified"):
            H.evaluate(ds, [pred], allow_heldout=True)
        s01 = dict(self.preds()[0], item_id="s1/c1", scenario="s01-rpi4")  # real by an id-shaped field only
        with self.assertRaisesRegex(H.HeldOutError, "has not been verified"):
            H.evaluate(ds, [s01], allow_heldout=True)

    def test_score_item_refuses_unguarded_real_prediction(self):
        # A verified real record does not make an unguarded real prediction scorable: score_item and
        # grounded_reward (the library entry points, used by train/reward.py and audit.py) check the prediction.
        cands, candidates, lock = self.frozen_real()
        review = T2.review_task(cands[0])
        with mock.patch.object(H, "default_study_lock", return_value=lock):
            ds = H.load_dataset([self.write("data/real/tier2/r.jsonl", [review])],
                                allow_heldout=True, real_candidates=candidates)
        rec_ = ds[review["id"]]
        self.assertIs(rec_["_frozen_verified"], H._VERIFIED)
        base = {"item_id": review["id"], "model_id": "m", "seed": 1, "transcript": [],
                "answer": {"suggested_action": "confirm", "grounded": True}}
        unguarded = {
            "source real": dict(base, source="real"),
            "session-style id only": dict(base, scenario="s01-rpi4"),
            "forged marker": dict(base, source="real", _frozen_verified=True),
        }
        for name, pred in unguarded.items():
            with self.subTest(name):
                with self.assertRaisesRegex(H.HeldOutError, "has not been verified"):
                    H.score_item(pred, rec_, G.FakeGate(), None, "full")
                with self.assertRaisesRegex(H.HeldOutError, "has not been verified"):
                    H.grounded_reward(pred, rec_, G.FakeGate())
        guarded = [dict(base, source="real")]
        with mock.patch.object(H, "default_study_lock", return_value=lock):
            H.guard_real_predictions(os.path.join(self.root, "p.jsonl"), guarded, True, candidates)
        row = H.score_item(guarded[0], rec_, G.FakeGate(), None, "full")
        self.assertEqual((row["kind"], row["grounded_correct"]), ("tier2", True))
        self.assertEqual(H.grounded_reward(guarded[0], rec_, G.FakeGate()), 1.0)
        # a simulated prediction on a simulated record is unaffected
        sim = H.load_dataset([self.write("data/tier2/val.jsonl", [rec("s/t2", "causal", tier=2)])])
        self.assertEqual(H.grounded_reward(dict(base, item_id="s/t2"), sim["s/t2"], G.FakeGate()), 1.0)

    def test_score_item_ties_prediction_to_its_verified_record(self):
        cands, candidates, lock = self.frozen_real()
        review = T2.review_task(cands[0])
        with mock.patch.object(H, "default_study_lock", return_value=lock):
            ds = H.load_dataset([self.write("data/real/tier2/r.jsonl", [review])],
                                allow_heldout=True, real_candidates=candidates)
        rec_ = ds[review["id"]]
        base = {"item_id": review["id"], "model_id": "m", "seed": 1, "transcript": [],
                "answer": {"suggested_action": "confirm", "grounded": True}}
        # no real marker of its own (the id s1/c1/review is not session-shaped), never guarded
        for name, pred in {"unmarked, same id": dict(base), "another id": dict(base, item_id="sim/whatever"),
                           "no item_id": {k: v for k, v in base.items() if k != "item_id"}}.items():
            with self.subTest(name):
                self.assertFalse(H.is_real_record(pred))
                with self.assertRaisesRegex(H.HeldOutError, "has not been verified"):
                    H.score_item(pred, rec_, G.FakeGate(), None, "full")
                with self.assertRaisesRegex(H.HeldOutError, "has not been verified"):
                    H.grounded_reward(pred, rec_, G.FakeGate())
        with self.assertRaisesRegex(H.HeldOutError, "has not been verified"):
            H.evaluate({rec_["id"]: rec_}, [dict(base)], G.FakeGate(), allow_heldout=True)
        # a guarded prediction of another frozen item is not scored against this record
        other = [dict(base, item_id=cands[1]["id"] + "/review")]
        with mock.patch.object(H, "default_study_lock", return_value=lock):
            H.guard_real_predictions(os.path.join(self.root, "p.jsonl"), other, True, candidates)
        with self.assertRaisesRegex(H.HeldOutError, "scored only against its own item"):
            H.score_item(other[0], rec_, G.FakeGate(), None, "full")
        # a guarded prediction against an unverified (simulated, relabelled) copy of its record
        own = [dict(base)]
        with mock.patch.object(H, "default_study_lock", return_value=lock):
            H.guard_real_predictions(os.path.join(self.root, "p.jsonl"), own, True, candidates)
        sim = H.load_dataset([self.write("data/tier2/copy.jsonl", [dict(review, source="sim", label="spurious")])])
        with self.assertRaisesRegex(H.HeldOutError, "does not join a verified frozen record"):
            H.score_item(own[0], sim[review["id"]], G.FakeGate(), None, "full")
        self.assertEqual(H.score_item(own[0], rec_, G.FakeGate(), None, "full")["grounded_correct"], True)

    def test_guard_marks_unmarked_predictions_of_frozen_ids(self):
        _, candidates, lock = self.frozen_real()
        path = os.path.join(self.root, "p.jsonl")
        preds = [{"item_id": "s1/c1", "model_id": "m", "seed": 1},           # a frozen id
                 {"item_id": "s2/c3/review", "model_id": "m", "seed": 1},    # its /review parent is frozen
                 {"item_id": "sim/x", "model_id": "m", "seed": 1}]           # not frozen: simulated
        self.assertFalse(any(H.is_real_record(p) for p in preds))
        H.guard_real_predictions(path, preds, False, candidates)  # before the freeze nothing real is read
        self.assertFalse(any("_frozen_verified" in p for p in preds))
        H.guard_real_predictions(path, preds, True, None)  # no frozen file to compare with: left alone
        self.assertFalse(any("_frozen_verified" in p for p in preds))
        with mock.patch.object(H, "default_study_lock", return_value=lock):
            H.guard_real_predictions(path, preds, True, candidates)
            self.assertEqual([p.get("_frozen_verified") is H._VERIFIED for p in preds], [True, True, False])
            relabelled = [{"item_id": "s1/c1", "model_id": "m", "seed": 1, "label": "spurious"}]
            with self.assertRaisesRegex(H.HeldOutError, "real record s1/c1 label differs"):
                H.guard_real_predictions(path, relabelled, True, candidates)
            # mixed with a marked prediction, an unmarked frozen-id one is verified too
            mixed = [{"item_id": "s1/c2", "model_id": "m", "seed": 1, "source": "real"},
                     {"item_id": "s1/c1", "model_id": "m", "seed": 1}]
            H.guard_real_predictions(path, mixed, True, candidates)
            self.assertTrue(all(p.get("_frozen_verified") is H._VERIFIED for p in mixed))

    def test_real_session_ids_beyond_99(self):
        for rid in ("s100-rpi4/c1", "r123-nuc/c2/review", "s01-rpi4/c1"):
            self.assertTrue(H.is_real_record({"id": rid}), rid)
        for rid in ("s1-rpi4/c1", "s1/c1", "sx01-a/c1", "S01-rpi4/c1"):
            self.assertFalse(H.is_real_record({"id": rid}), rid)

    def test_guard_real_predictions_membership_and_labels(self):
        _, candidates, lock = self.frozen_real()
        path = os.path.join(self.root, "p.jsonl")
        with mock.patch.object(H, "default_study_lock", return_value=lock):
            unknown = [{"item_id": "new/item", "model_id": "m", "seed": 1, "source": "real"}]  # no label
            with self.assertRaisesRegex(H.HeldOutError, "real record new/item is not in the frozen candidates"):
                H.guard_real_predictions(path, unknown, True, candidates)
            self.assertNotIn("_frozen_verified", unknown[0])
            relabelled = [dict(self.preds()[0], source="real", label="spurious")]
            with self.assertRaisesRegex(H.HeldOutError, "real record s1/c1 label differs"):
                H.guard_real_predictions(path, relabelled, True, candidates)
            reversed_ = [dict(self.preds()[2], source="real", label="causal", label_reverse="causal")]
            with self.assertRaisesRegex(H.HeldOutError, "real record s2/c3 label differs"):
                H.guard_real_predictions(path, reversed_, True, candidates)
            same = [dict(self.preds()[0], source="real", label="causal")]
            H.guard_real_predictions(path, same, True, candidates)
            self.assertIs(same[0]["_frozen_verified"], H._VERIFIED)

    def test_lock_with_two_different_hashes_refused(self):
        _, candidates, lock = self.frozen_real()
        with open(lock, "a") as f:
            f.write("real_set_candidates_sha256: " + "0" * 64 + "\n")
        with mock.patch.object(H, "default_study_lock", return_value=lock):
            with self.assertRaisesRegex(H.HeldOutError, "ambiguous real_set_candidates_sha256"):
                H.load_dataset([candidates], allow_heldout=True)
        # the same hash twice is not ambiguous
        _, candidates, lock = self.frozen_real()
        with open(lock) as f:
            line = f.read()
        with open(lock, "a") as f:
            f.write(line)
        with mock.patch.object(H, "default_study_lock", return_value=lock):
            H.load_dataset([candidates], allow_heldout=True)

    def test_join_errors(self):
        ds = H.load_dataset([self.write("data/tier1/val.jsonl", self.tier1_dataset())])
        with self.assertRaises(H.DataError):
            H.evaluate(ds, [{"item_id": "zz", "model_id": "m", "seed": 1, "p_causal": 0.5}])
        p = self.preds()[0]
        with self.assertRaises(H.DataError):
            H.evaluate(ds, [p, dict(p)])

    def test_tier0_settled_not_tier1(self):
        ds = H.load_dataset([self.write("data/tier0/val.jsonl", [
            rec("s/k", "composition", tier0={"settled": True, "rule": "composition", "action": "confirm",
                                             "why": "..."})])])
        with self.assertRaises(H.DataError):
            H.evaluate(ds, [{"item_id": "s/k", "model_id": "m", "seed": 0, "p_causal": 0.9}])

    def test_tier2_and_explain_with_fake_gate(self):
        ds = H.load_dataset([self.write("data/tier2/val.jsonl", [
            rec("s/t1", "causal", tier=2, gate_require=[{"kind": "property", "id": "x"}]),
            rec("s/t2", "spurious", tier=2),
            rec("s/e1", "causal", task="explain", template="property_value", explain_truth=0.42,
                explain_tolerance=0.05, gate_require=[{"kind": "property", "id": "x"}]),
        ])])
        base = {"model_id": "m", "seed": 0, "technique": "rl"}
        preds = [
            dict(base, item_id="s/t1", p_confirm=0.9, p_reject=0.1, p_defer=0.0,
                 answer={"grounded": True, "suggested_action": "confirm"}, transcript=[{"tool": "get_state"}]),
            dict(base, item_id="s/t2", answer={"grounded": False, "suggested_action": "reject"}),
            dict(base, item_id="s/e1", answer={"grounded": True, "value": 0.45}),
        ]
        fake = G.FakeGate()
        s, items = H.evaluate(ds, preds, gate=fake)
        g = s["groups"][0]
        self.assertEqual(g["tier2_review"]["grounded_correct_rate"], 0.5)  # t2 correct but ungrounded
        self.assertEqual(g["tier2_review"]["decision_accuracy"], 1.0)
        self.assertEqual(g["tier2_review"]["actions"], {"confirm": 1, "reject": 1})
        self.assertEqual(g["tier2_review"]["n_with_probabilities"], 1)
        self.assertEqual(g["tier2_explain"]["grounded_correct_rate"], 1.0)
        self.assertEqual(g["tier2_pooled"]["weights"], H.TIER2_POOL_WEIGHTS)
        self.assertAlmostEqual(g["tier2_pooled"]["grounded_correct_rate"], 0.75)  # fixed 1:1, not 2/3
        self.assertTrue(all(c[1].endswith(os.path.join("snapshots", "snap1.json")) for c in fake.calls))
        # the gate is called with the task's form, candidate, requirements, the
        # transcript (an empty one when the prediction has none) and redaction
        opts = {c[0].get("suggested_action", "explain"): o for c, o in zip(fake.calls, fake.options)}
        self.assertEqual(opts["confirm"], {"task": "review", "candidate": "t1", "require": [{"kind": "property",
                         "id": "x"}], "transcript": [{"tool": "get_state"}], "redact": True})
        self.assertEqual(opts["reject"]["transcript"], [])
        self.assertEqual((opts["explain"]["task"], opts["explain"]["candidate"]), ("explain", None))
        fake2 = G.FakeGate()
        H.evaluate(ds, preds, gate=fake2, require_transcript=False, redact=False)
        self.assertIsNone(fake2.options[1]["transcript"])
        self.assertFalse(fake2.options[1]["redact"])
        # a prediction can mark itself tier 2 on an ordinary candidate record; the
        # decision is the answer's, whatever the probabilities say
        ds1 = H.load_dataset([self.write("data/tier1/val.jsonl", [rec("s/c", "causal")])])
        s, _ = H.evaluate(ds1, [dict(base, item_id="s/c", tier=2, p_causal=0.9,
                                     answer={"grounded": True, "suggested_action": "reject"})],
                          gate=fake, snapshots=os.path.join(self.root, "data", "snapshots"))
        self.assertEqual(s["groups"][0]["tier2_review"]["grounded_correct_rate"], 0.0)

    def test_tier2_review_decision_from_the_answer(self):
        ds = H.load_dataset([self.write("data/tier2/val.jsonl", [
            rec("s/u1", "spurious", tier=2, undirected=True, label_reverse="causal"),
            rec("s/u2", "spurious", tier=2, undirected=True, label_reverse="causal"),
            rec("s/u3", "spurious", tier=2, undirected=True, label_reverse="causal"),
            rec("s/d1", "causal", tier=2),
            rec("s/d2", "confounded", tier=2),
            rec("s/d3", "confounded", tier=2),
            rec("s/d4", "causal", tier=2),
        ])])
        base = {"model_id": "m", "seed": 0}
        ans = {"s/u1": {"suggested_action": "confirm", "from": "y"},   # y -> x is causal: correct
               "s/u2": {"suggested_action": "confirm", "from": "x"},   # x -> y is spurious: wrong
               "s/u3": {"suggested_action": "confirm"},                # no end: wrong
               "s/d1": "```json\n{\"suggested_action\": \"confirm\", \"grounded\": true}\n```",  # fenced text
               "s/d2": {"suggested_action": "reject"},                 # correct
               "s/d3": {"suggested_action": "defer"},                  # never correct
               "s/d4": {"suggested_action": "banana"}}                 # undecided: wrong
        preds = [dict(base, item_id=k, answer=dict(v, grounded=True) if isinstance(v, dict) else v)
                 for k, v in ans.items()]
        s, items = H.evaluate(ds, preds, gate=G.FakeGate())
        got = {r["item_id"]: r["correct"] for r in items}
        self.assertEqual(got, {"s/u1": True, "s/u2": False, "s/u3": False, "s/d1": True, "s/d2": True,
                               "s/d3": False, "s/d4": False})
        rv = s["groups"][0]["tier2_review"]
        self.assertEqual(rv["actions"], {"confirm": 4, "defer": 1, "reject": 1, "undecided": 1})
        # majority baseline: the undirected candidates are causal one way round, so a
        # constant reject is right on d2 and d3 only; a constant confirm from the "to"
        # end on the three undirected ones and, from the only end there is, on d1 and d4
        self.assertEqual(rv["majority_baseline"]["by_decision"]["reject"], 2 / 7)
        self.assertEqual(rv["majority_baseline"]["by_decision"]["confirm_from"], 2 / 7)
        self.assertEqual(rv["majority_baseline"]["by_decision"]["confirm_to"], 5 / 7)
        self.assertEqual(rv["majority_baseline"]["decision"], "confirm_to")

    def test_explain_majority_baseline(self):
        recs = [rec(f"s/e{i}", "causal", task="explain", template="subject_count", explain_truth=t,
                    explain_tolerance=0) for i, t in enumerate([4, 4, 4, 5])]
        recs += [rec(f"s/v{i}", "causal", task="explain", template="property_value", explain_truth=t,
                     explain_tolerance=0.001) for i, t in enumerate([0.1, 0.2])]
        ds = H.load_dataset([self.write("data/tier2/val.jsonl", recs)])
        preds = [{"item_id": r["id"], "model_id": "m", "seed": 0, "answer": {"grounded": True, "value": 4}}
                 for r in recs]
        s, _ = H.evaluate(ds, preds, gate=G.FakeGate())
        ex = s["groups"][0]["tier2_explain"]
        self.assertEqual(ex["by_template"]["subject_count"]["majority_baseline"], {"accuracy": 0.75, "answer": 4})
        self.assertEqual(ex["by_template"]["property_value"]["majority_baseline"]["accuracy"], 0.5)
        self.assertAlmostEqual(ex["majority_baseline"]["accuracy"], (3 + 1) / 6)
        self.assertEqual(ex["grounded_correct_rate"], 0.5)

    def test_grounded_reward(self):
        ds = H.load_dataset([self.write("data/tier2/val.jsonl", [rec("s/t1", "causal", tier=2)])])
        r = ds["s/t1"]
        p = {"item_id": "s/t1", "model_id": "m", "seed": 0, "answer": {"grounded": True, "suggested_action": "confirm"}}
        fake = G.FakeGate()
        self.assertEqual(H.grounded_reward(p, r, fake), 1.0)
        self.assertEqual(fake.options[-1]["transcript"], [])
        self.assertTrue(fake.options[-1]["redact"])
        self.assertEqual(H.grounded_reward(dict(p, answer={"grounded": False, "suggested_action": "confirm"}), r,
                                           fake), 0.0)

    def test_ladder(self):
        ds = H.load_dataset([self.write("data/ladder/val.jsonl", [
            rec("s/k1", "composition", tier0={"settled": True, "rule": "composition", "action": "confirm"}),
            rec("s/k2", "confounded", tier0={"settled": True, "rule": "persistent-correlation",
                                             "action": "associate"}),
            rec("s/k3", "causal", undirected=True, label_reverse="spurious", frm="a", to="b"),
            rec("s/k4", "spurious"),
        ])])
        base = {"model_id": "ladder", "seed": 0, "technique": "tuned"}
        preds = [
            dict(base, item_id="s/k1", ladder_action="confirm", tier_reached=0),
            dict(base, item_id="s/k2", ladder_action="associate", tier_reached=0),
            dict(base, item_id="s/k3", ladder_action="confirm", ladder_from="b", tier_reached=2),
            dict(base, item_id="s/k4", ladder_action="reject", tier_reached=1),
        ]
        s, _ = H.evaluate(ds, preds)
        ld = s["groups"][0]["ladder"]
        self.assertAlmostEqual(ld["utility_mean"], (1 + 1 - 1 + 1) / 4)
        self.assertEqual(ld["escalation_rate"], 0.25)
        s, _ = H.evaluate(ds, preds, level="bounded")  # tier-1 reject becomes undecided
        self.assertAlmostEqual(s["groups"][0]["ladder"]["utility_mean"], (1 + 1 - 1 - 0.3) / 4)
        bad = [dict(preds[1], ladder_action="reject")]
        with self.assertRaises(H.DataError):
            H.evaluate(ds, bad)


class TestStrata(unittest.TestCase):
    """Per-stratum metrics and --reweight."""

    def _ds(self):
        # plain: 4 items, the model right on all; hidden_exact: 2 items, wrong on both
        recs = [rec("s/p%d" % i, "causal" if i % 2 else "spurious", stratum="plain") for i in range(4)]
        recs += [rec("s/h0", "confounded", stratum="hidden_exact"), rec("s/h1", "causal", stratum="hidden_exact")]
        ds = {r["id"]: r for r in recs}
        right = lambda r: (r["label"] == "causal")
        preds = []
        for r in recs:
            pos = right(r) if r["stratum"] == "plain" else not right(r)
            preds.append({"item_id": r["id"], "model_id": "m", "seed": 0, "p_causal": 0.9 if pos else 0.1})
        return ds, preds

    def test_per_stratum_and_items(self):
        ds, preds = self._ds()
        summary, items = H.evaluate(ds, preds)
        st = summary["groups"][0]["strata"]
        self.assertEqual(set(st), {"plain", "hidden_exact"})
        self.assertEqual(st["plain"]["tier1"]["accuracy"], 1.0)
        self.assertEqual(st["hidden_exact"]["tier1"]["accuracy"], 0.0)
        self.assertEqual(st["hidden_exact"]["labels"], {"causal": 1, "confounded": 1})
        self.assertEqual({r["item_id"]: r["stratum"] for r in items}, {k: r["stratum"] for k, r in ds.items()})
        self.assertNotIn("reweighted", summary["groups"][0])

    def test_reweight(self):
        ds, preds = self._ds()
        # the generated mix (2:1) reproduces the unweighted metrics
        s, _ = H.evaluate(ds, preds, reweight={"plain": 2, "hidden_exact": 1}, reweight_by="stratum")
        g = s["groups"][0]
        self.assertAlmostEqual(g["reweighted"]["tier1"]["accuracy"], g["tier1"]["accuracy"])
        self.assertAlmostEqual(g["reweighted"]["tier1"]["macro_f1"], g["tier1"]["macro_f1"])
        self.assertAlmostEqual(g["reweighted"]["tier1"]["brier"], g["tier1"]["brier"])
        # a 9:1 mix weighs the hard stratum down
        s, _ = H.evaluate(ds, preds, reweight={"plain": 0.9, "hidden_exact": 0.1, "pod_pod": 0.5},
                         reweight_by="stratum")
        rw = s["groups"][0]["reweighted"]["tier1"]
        self.assertAlmostEqual(rw["accuracy"], 0.9 / 1.0)
        self.assertEqual(rw["missing"], ["pod_pod"])
        self.assertAlmostEqual(rw["shares"]["plain"], 0.9)
        self.assertEqual(s["reweight_target"], {"hidden_exact": 0.1, "plain": 0.9, "pod_pod": 0.5})
        # a stratum without target weight is excluded
        s, _ = H.evaluate(ds, preds, reweight={"plain": 1}, reweight_by="stratum")
        rw = s["groups"][0]["reweighted"]["tier1"]
        self.assertEqual((rw["accuracy"], rw["excluded"]), (1.0, ["hidden_exact"]))
        # records without a stratum cannot be reweighted
        bare = {k: {f: v for f, v in r.items() if f != "stratum"} for k, r in ds.items()}
        with self.assertRaises(H.DataError):
            H.evaluate(bare, preds, reweight={"plain": 1}, reweight_by="stratum")
        s, _ = H.evaluate(bare, preds)
        self.assertEqual(set(s["groups"][0]["strata"]), {H.NO_STRATUM})

    def test_weighted_metrics(self):
        y, yp = [1, 0, 1, 0], [1, 0, 0, 1]
        self.assertAlmostEqual(M.weighted_macro_f1(y, yp, [1, 1, 1, 1]), M.macro_f1(y, yp))
        self.assertAlmostEqual(M.weighted_macro_f1(y, yp, [2, 2, 0, 0]), 1.0)
        self.assertTrue(math.isnan(M.weighted_macro_f1(y, yp, [1, 0, 1, 0])))
        self.assertAlmostEqual(M.weighted_brier([0.5, 1.0], [1, 1], [1, 3]), 0.25 / 4)
        with self.assertRaises(ValueError):
            M.weighted_mean([1, 2], [0, 0])
        w, rep = M.stratum_weights(["a", "a", "b"], {"a": 1, "b": 1, "c": 2})
        self.assertEqual(list(w), [0.25, 0.25, 0.5])
        self.assertEqual(rep["missing"], ["c"])

    def test_cli_reweight(self):
        with tempfile.TemporaryDirectory() as d:
            ds, preds = self._ds()
            dsp, pp, out = os.path.join(d, "ds.jsonl"), os.path.join(d, "p.jsonl"), os.path.join(d, "o.json")
            for path, rows in ((dsp, ds.values()), (pp, preds)):
                with open(path, "w") as f:
                    f.writelines(json.dumps(r) + "\n" for r in rows)
            wp = os.path.join(d, "w.json")
            with open(wp, "w") as f:
                json.dump({"plain": 1, "hidden_exact": 1}, f)
            for arg in (wp, '{"plain": 1, "hidden_exact": 1}'):
                self.assertEqual(H.main(["--dataset", dsp, "--predictions", pp, "--out", out, "--reweight", arg,
                                         "--reweight-by", "stratum"]), 0)
                with open(out) as f:
                    self.assertAlmostEqual(json.load(f)["groups"][0]["reweighted"]["tier1"]["accuracy"], 0.5)
            for bad in ('{"plain": -1}', "[1]", "{}", "not json"):
                self.assertEqual(H.main(["--dataset", dsp, "--predictions", pp, "--out", out, "--reweight", bad]), 2)


class TestH1Strata(unittest.TestCase):
    """Structural (h1_stratum) reporting, the single-class flag, --reweight by h1_stratum
    and the mixed-name-cell subset."""

    def _ds(self):
        # pod_node_same: 4 items, both classes, the model right on all;
        # pod_pod_cross: 2 items, all spurious (single class), wrong on both
        recs = [rec("s/p%d" % i, "causal" if i % 2 else "spurious", frm="cpu_utilization@pod:a%d" % i,
                    to="cpu_pressure_ratio", h1_stratum="pod_node_same", stratum="plain") for i in range(4)]
        recs += [rec("s/x%d" % i, "spurious", frm="cpu_utilization@pod:b%d" % i, to="memory_utilization@pod:c",
                     h1_stratum="pod_pod_cross", stratum="pod_pod") for i in range(2)]
        ds = {r["id"]: r for r in recs}
        preds = []
        for r in recs:
            right = r["h1_stratum"] == "pod_node_same"
            pos = (r["label"] == "causal") == right
            preds.append({"item_id": r["id"], "model_id": "m", "seed": 0, "p_causal": 0.9 if pos else 0.1})
        return ds, preds

    def test_per_h1_stratum_and_single_class(self):
        ds, preds = self._ds()
        s, items = H.evaluate(ds, preds)
        g = s["groups"][0]
        h1 = g["h1_strata"]
        self.assertEqual(set(h1), {"pod_node_same", "pod_pod_cross"})
        self.assertFalse(h1["pod_node_same"]["tier1"]["single_class"])
        self.assertEqual(h1["pod_node_same"]["tier1"]["macro_f1"], 1.0)
        self.assertTrue(h1["pod_pod_cross"]["tier1"]["single_class"])
        self.assertIsNone(h1["pod_pod_cross"]["tier1"]["macro_f1"])
        self.assertEqual(set(g["strata"]), {"plain", "pod_pod"})        # the descriptive strata stay
        self.assertEqual({r["item_id"]: r["h1_stratum"] for r in items}, {k: r["h1_stratum"] for k, r in ds.items()})
        self.assertNotIn("name_cells", g)

    def test_reweight_by_h1_stratum(self):
        ds, preds = self._ds()
        s, _ = H.evaluate(ds, preds, reweight={"pod_node_same": 0.9, "pod_pod_cross": 0.1})
        rw = s["groups"][0]["reweighted"]["tier1"]
        self.assertEqual((rw["by"], s["reweight_by"]), ("h1_stratum", "h1_stratum"))
        self.assertAlmostEqual(rw["accuracy"], 0.9)
        bare = {k: {f: v for f, v in r.items() if f != "h1_stratum"} for k, r in ds.items()}
        with self.assertRaises(H.DataError):
            H.evaluate(bare, preds, reweight={"pod_node_same": 1})
        with self.assertRaises(H.DataError):
            H.evaluate(ds, preds, reweight={"pod_node_same": 1}, reweight_by="label")

    def test_name_cells_refuse_real_records_by_the_harness_rule(self):
        base = rec("t/a", "causal", frm="cpu_utilization@pod:q", to="cpu_pressure_ratio")
        with tempfile.TemporaryDirectory() as d:
            for name, r in {"source Real": dict(base, source="Real"), "family real": dict(base, family="real"),
                            "session-style id": dict(base, id="s01-rpi4/c1"),
                            "session-style scenario": dict(base, scenario="r02-nuc")}.items():
                with self.subTest(name):
                    p = os.path.join(d, "train.jsonl")
                    with open(p, "w") as f:
                        f.write(json.dumps(r) + "\n")
                    with self.assertRaisesRegex(SystemExit, "not training data"):
                        NC.build([p])
            with open(p, "w") as f:
                f.write(json.dumps(base) + "\n")
            self.assertEqual(NC.build([p])["n_records"], 1)  # a simulated record is counted

    def test_name_cells_from_training_only(self):
        ds, preds = self._ds()
        train = [rec("t/a", "causal", frm="cpu_utilization@pod:q", to="cpu_pressure_ratio"),
                 rec("t/b", "spurious", frm="cpu_utilization@pod:r", to="cpu_pressure_ratio"),
                 rec("t/c", "spurious", frm="cpu_utilization@pod:q", to="memory_utilization@pod:z"),
                 rec("t/d", "causal", frm="x", to="y", tier0={"settled": True, "action": "confirm"})]
        with tempfile.TemporaryDirectory() as d:
            # a labelgen output with four linear scenarios, split by gen/split.py (one to val)
            src, sdir = os.path.join(d, "lg"), os.path.join(d, "split")
            os.makedirs(os.path.join(src, "tier1"))
            with open(os.path.join(src, "tier1", "linear.jsonl"), "w") as f:
                f.writelines(json.dumps(rec(f"{sc}/r", "causal", scenario=sc)) + "\n"
                             for sc in ("sc1", "sc2", "sc3", "sc4"))
            out, rep = SP.split(SP.read_dir(src), seed=0, val_fraction=0.25)
            SP.write(out, rep, src, sdir, link_snapshots=False)
            report = os.path.join(sdir, "split.json")
            where = SP.assign({sc: "linear" for sc in ("sc1", "sc2", "sc3", "sc4")}, 0, 0.25)
            tr_sc = sorted(sc for sc, w in where.items() if w == "train")[0]
            val_sc = [sc for sc, w in where.items() if w == "val"][0]
            train = [dict(r, scenario=tr_sc) for r in train]
            tp, cp = os.path.join(d, "train.jsonl"), os.path.join(d, "cells.json")
            with open(tp, "w") as f:
                f.writelines(json.dumps(r) + "\n" for r in train)
            guard = ["--split", "train", "--split-report", report]
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(NC.main(["--train", tp, "--out", cp] + guard), 0)
            with open(cp) as f:
                built = json.load(f)
            self.assertEqual(built["mixed"], ["cpu_utilization@pod -> cpu_pressure_ratio"])
            self.assertEqual(built["n_records"], 3)                       # tier 0 left out
            self.assertEqual(built["min_minority"], 1)
            cells = NC.load(cp)
            # the guard: --split and --split-report are required; train is the only split
            with contextlib.redirect_stderr(io.StringIO()):
                for argv in (["--train", tp, "--out", cp], ["--train", tp, "--out", cp, "--split", "val",
                                                             "--split-report", report]):
                    with self.assertRaises(SystemExit):
                        NC.main(argv)
            # a validation scenario's record is refused, as is a held-out family's
            for bad in (rec("t/v", "causal", scenario=val_sc), rec("t/e", "causal", family="twin")):
                held = os.path.join(d, "held.jsonl")
                with open(held, "w") as f:
                    f.write(json.dumps(bad) + "\n")
                with self.assertRaises(SystemExit):
                    NC.main(["--train", held, "--out", cp] + guard)
            # --min-minority 2: a cell with one record of its minority class is not mixed
            with contextlib.redirect_stdout(io.StringIO()):
                NC.main(["--train", tp, "--out", os.path.join(d, "c2.json"), "--min-minority", "2"] + guard)
            with open(os.path.join(d, "c2.json")) as f:
                self.assertEqual(json.load(f)["mixed"], [])
        s, items = H.evaluate(ds, preds, name_cells=cells)
        nc = s["groups"][0]["name_cells"]
        self.assertEqual((nc["mixed"]["n"], nc["unmixed"]["n"], nc["n_unseen_in_training"]), (4, 2, 0))
        self.assertEqual(nc["mixed"]["accuracy"], 1.0)
        self.assertTrue(nc["unmixed"]["single_class"])
        self.assertEqual(s["name_cells"], {"n_mixed_in_training": 1, "n_cells_in_training": 2})
        by = {r["item_id"]: r for r in items}
        self.assertTrue(by["s/p0"]["name_cell_mixed"])
        self.assertEqual(by["s/x0"]["name_cell"], "cpu_utilization@pod -> memory_utilization@pod")
        self.assertEqual(NC.name_cell("b@pod:1", "a", True), "a <-> b@pod")


FIXTURE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "testdata", "labelgen")


class TestLabelgenFixture(unittest.TestCase):
    """Integration: real labelgen output (28 tier-1 + 3 tier-0 records from the
    training families, with their snapshots), synthetic predictions."""

    def setUp(self):
        self.t1 = sorted(os.path.join(FIXTURE, "tier1", f) for f in os.listdir(os.path.join(FIXTURE, "tier1")))
        self.t0 = sorted(os.path.join(FIXTURE, "tier0", f) for f in os.listdir(os.path.join(FIXTURE, "tier0")))
        self.raw = [r for p in self.t1 for r in H.read_jsonl(p)]

    def test_fixture_shape(self):
        self.assertGreaterEqual(len(self.raw), 20)
        self.assertTrue(any(r["undirected"] for r in self.raw))
        self.assertTrue(any(r["undirected"] and M.CAUSAL in (r["label"], r["label_reverse"]) for r in self.raw))
        cids = [r["candidate_id"] for r in self.raw]
        self.assertLess(len(set(cids)), len(cids))  # candidate_id repeats across scenarios
        self.assertFalse({r["family"] for r in self.raw} & H.HELDOUT_FAMILIES)
        self.assertTrue(all(r.get("stratum") for r in self.raw))
        self.assertGreaterEqual(len({r["stratum"] for r in self.raw}), 5)
        self.assertGreaterEqual(len({r["h1_stratum"] for r in self.raw}), 4)   # every record carries one

    def test_per_stratum_on_real_records(self):
        ds = H.load_dataset(self.t1)
        summary, items = H.evaluate(ds, self._preds(oracle=True),
                                    reweight={"plain": 0.5, "hidden_exact": 0.25, "pod_pod": 0.25},
                                    reweight_by="stratum")
        g = summary["groups"][0]
        self.assertEqual(sum(b["n"] for b in g["strata"].values()), len(self.raw))
        self.assertEqual(g["reweighted"]["tier1"]["accuracy"], 1.0)
        self.assertEqual({r["stratum"] for r in items}, {r["stratum"] for r in self.raw})
        self.assertEqual(sum(b["n"] for b in g["h1_strata"].values()), len(self.raw))
        self.assertNotIn("none", g["h1_strata"])

    def _preds(self, oracle: bool):
        """oracle=True: P(causal) and orientation from the truth; False: the reverse."""
        out = []
        for i, r in enumerate(self.raw):
            und = r["undirected"]
            truth = M.candidate_label(r["label"], r.get("label_reverse"), und)
            pos = (truth == M.CAUSAL) == oracle
            p = {"item_id": r["id"], "model_id": "llm", "seed": 3, "technique": "zero-shot",
                 "p_confirm": 0.8 if pos else 0.1, "p_reject": 0.1 if pos else 0.8, "p_defer": 0.1}
            if und:
                end = r["from"] if r["label"] == M.CAUSAL else r["to"]
                if not oracle:
                    end = r["to"] if end == r["from"] else r["from"]
                other = r["to"] if end == r["from"] else r["from"]
                p["orientation"] = {end: 0.8, other: 0.1, "unclear": 0.1}
            out.append(p)
        return out

    def test_evaluate_real_records(self):
        ds = H.load_dataset(self.t1)
        self.assertEqual(set(ds), {r["id"] for r in self.raw})
        summary, items = H.evaluate(ds, self._preds(oracle=True))
        g = summary["groups"][0]
        self.assertEqual(g["tier1"]["n"], len(self.raw))
        self.assertEqual(g["tier1"]["accuracy"], 1.0)
        self.assertEqual(g["tier1"]["macro_f1"], 1.0)
        self.assertEqual(g["tier1"]["n_wrong_orientation"], 0)
        self.assertEqual(g["n_scenarios"], len({r["scenario"] for r in self.raw}))
        for row in items:
            src = ds[row["item_id"]]
            self.assertEqual(row["scenario"], src["scenario"])
            self.assertEqual(row["scenario_seed"], src["seed"])
            self.assertEqual(row["seed"], 3)  # the model seed, kept apart from the scenario seed
            self.assertEqual(row["family"], src["family"])
        # orientation is scored against the real property ids
        und_causal = [r for r in items if r["undirected"] and r["label"] == M.CAUSAL]
        self.assertTrue(und_causal)
        for row in und_causal:
            src = ds[row["item_id"]]
            self.assertEqual(row["end"], src["from"] if src["label"] == M.CAUSAL else src["to"])
        # flipped orientation on the same records: every undirected causal confirm is wrong
        flipped = []
        for p in self._preds(oracle=True):
            r = ds[p["item_id"]]
            if r["undirected"]:
                p = dict(p, orientation={r["to"] if k == r["from"] else r["from"] if k == r["to"] else k: v
                                         for k, v in p["orientation"].items()})
            flipped.append(p)
        s2, _ = H.evaluate(ds, flipped)
        self.assertEqual(s2["groups"][0]["tier1"]["n_wrong_orientation"], len(und_causal))
        s3, _ = H.evaluate(ds, self._preds(oracle=False))
        self.assertEqual(s3["groups"][0]["tier1"]["accuracy"], 0.0)

    def test_scenario_keys_drive_hierarchical_bootstrap(self):
        ds = H.load_dataset(self.t1)
        _, items = H.evaluate(ds, self._preds(oracle=True))
        d = S.HierarchicalDesign([r["seed"] for r in items], [r["scenario"] for r in items])
        self.assertEqual(len(d.scenarios), len({r["scenario"] for r in self.raw}))
        correct = np.array([r["correct"] for r in items], dtype=float)
        b = S.bootstrap(lambda i: correct[i].mean(), d, n_resamples=50)
        self.assertEqual(b.observed, 1.0)

    def test_tier0_records_and_snapshots(self):
        ds = H.load_dataset(self.t0)
        self.assertTrue(all(r["tier0"]["settled"] for r in ds.values()))
        with self.assertRaises(H.DataError):
            H.evaluate(ds, [{"item_id": k, "model_id": "m", "seed": 0, "p_causal": 0.9} for k in ds])
        ladder = [{"item_id": k, "model_id": "lad", "seed": 0, "ladder_action": r["tier0"]["action"],
                   "tier_reached": 0} for k, r in ds.items()]
        s, _ = H.evaluate(ds, ladder)
        self.assertEqual(s["groups"][0]["ladder"]["n"], len(ds))
        # every record's snapshot is present where the harness looks by default
        for p in self.t1 + self.t0:
            for r in H.read_jsonl(p):
                self.assertTrue(os.path.isfile(os.path.join(FIXTURE, "snapshots", r["snapshot_id"] + ".json")))
        # tier-2 review on a real record resolves the snapshot next to tier1/
        fake = G.FakeGate(lambda a, path: os.path.isfile(path))
        ds1 = H.load_dataset(self.t1)
        k = next(iter(ds1))
        s, _ = H.evaluate(ds1, [{"item_id": k, "model_id": "m", "seed": 0, "tier": 2, "p_causal": 0.5,
                                 "answer": {}}], gate=fake)
        self.assertEqual(s["groups"][0]["tier2_review"]["actions"], {"undecided": 1})
        self.assertEqual(s["groups"][0]["tier2_review"]["gate_pass_rate"], 1.0)


if __name__ == "__main__":
    unittest.main()
