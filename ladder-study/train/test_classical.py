"""Tests for train/classical.py (Task 1.1 runner) on a synthetic 200-record tier-1 split.

    cd ladder-study && .venv/bin/python -m unittest discover -s train -p 'test_classical.py'

The toy split is learnable on purpose (the label depends on |r|; an undirected causal pair runs from the
end with the larger value), so the tests can assert skill, correct orientation and no leakage, not only
shape. The LightGBM tests skip, with the reason (not installed / libomp missing), when ``import
lightgbm`` fails; the refusal tests do not need lightgbm.
"""

from __future__ import annotations

import contextlib
import copy
import io
import json
import os
import random
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import classical as C  # noqa: E402

TESTDATA = C.STUDY / "eval" / "testdata" / "labelgen"


def _lightgbm_status() -> str | None:
    try:
        C.import_lightgbm()
        return None
    except C.LightGBMUnavailable as e:
        return e.reason


LGBM_SKIP = _lightgbm_status()
HAVE_LGBM = LGBM_SKIP is None
SKIP_MSG = f"lightgbm unavailable here: {LGBM_SKIP}"


def _templates(tier: str = "tier1") -> list[dict]:
    out = []
    for f in sorted((TESTDATA / tier).glob("*.jsonl")):
        out += [json.loads(line) for line in f.read_text().splitlines() if line.strip()]
    for r in out:
        r.pop("rendering", None)
    return out


def toy_records(n: int, scenarios: list[str], seed: int) -> list[dict]:
    """n tier-1 records over ``scenarios`` (round-robin), cloned from the labelgen fixture records with fresh
    evidence. Causal with probability sigmoid(8(|r| - 0.65)); an undirected causal pair runs from the end
    with the larger current value (a planted, learnable orientation)."""
    rng = random.Random(seed)
    tpl = _templates()
    recs = []
    for i in range(n):
        r = copy.deepcopy(tpl[i % len(tpl)])
        sc = scenarios[i % len(scenarios)]
        cid = f"{r['candidate_id']}#{i}"
        abs_r = rng.uniform(0.3, 0.99)
        causal = rng.random() < 1 / (1 + np.exp(-8 * (abs_r - 0.65)))
        r.update(id=f"{sc}/{cid}", candidate_id=cid, scenario=sc, tier0={"settled": False},
                 abs_r=abs_r, p_value=rng.uniform(1e-6, 0.01), p_bar=0.005,
                 n_observations=rng.randint(40, 200), direction=rng.choice(["positive", "negative"]),
                 persistent_windows=rng.randint(0, 5), persistence_pairs=rng.randint(0, 12),
                 cycle=rng.randint(1, 20), review_at_seconds=rng.randint(60, 1200))
        r["from_property"]["value"] = rng.random()
        r["to_property"]["value"] = rng.random()
        for nb in r.get("neighbours") or []:
            nb["abs_r"] = rng.uniform(0.3, 0.99)
        if r["undirected"]:
            fwd = r["from_property"]["value"] > r["to_property"]["value"]
            r["label"] = "causal" if causal and fwd else "spurious"
            r["label_reverse"] = "causal" if causal and not fwd else "spurious"
        else:
            r["label"] = "causal" if causal else rng.choice(["spurious", "confounded"])
            r.pop("label_reverse", None)
        recs.append(r)
    return recs


def write_jsonl(path: Path, recs: list[dict]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in recs))
    return str(path)


def toy_split(root: Path, n_train_scen: int = 10) -> tuple[str, str]:
    """200 records: train 140 over 10 scenarios, val 60 over 4 (two per calibration fold)."""
    tr = toy_records(140, [f"toy-tr{k:02d}" for k in range(n_train_scen)], seed=1)
    va = toy_records(60, [f"toy-va{k:02d}" for k in range(4)], seed=2)
    return (write_jsonl(root / "split" / "tier1" / "train.jsonl", tr),
            write_jsonl(root / "split" / "tier1" / "val.jsonl", va))


def read_lines(path) -> list[dict]:
    return [json.loads(x) for x in Path(path).read_text().splitlines() if x.strip()]


def source_end(r: dict) -> str | None:
    """The causal end of an undirected record causal in exactly one order."""
    if not r["undirected"] or (r["label"] == "causal") == (r["label_reverse"] == "causal"):
        return None
    return r["from"] if r["label"] == "causal" else r["to"]


class ToySplit(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.root = Path(self._td.name)
        self.train, self.val = toy_split(self.root)

    def tearDown(self):
        self._td.cleanup()

    def _run(self, models, out="out", seed=0, **kw):
        return C.run(self.train, self.val, str(self.root / out), seed=seed, models=models, **kw)


class ToySplitShape(ToySplit):
    def test_toy_split_shape(self):
        tr, va = read_lines(self.train), read_lines(self.val)
        self.assertEqual(len(tr) + len(va), 200)
        self.assertGreaterEqual(len({r["scenario"] for r in va}), 2)
        self.assertGreater(sum(source_end(r) is not None for r in va), 5)

    def test_features_are_the_pilots(self):
        tr, va = read_lines(self.train), read_lines(self.val)
        f = C.fit("lr", C.LR_GRID[0], 0, tr)
        pilot = C.PC.Featuriser("evidence", scale=True).fit(tr)
        np.testing.assert_array_equal(f.X(va), pilot.transform(va))
        np.testing.assert_array_equal(C.raw_features(va, C.CAUSAL), C.PC.Featuriser("evidence", False).transform(va))


class Units(ToySplit):
    def test_model_has_skill(self):
        """Direct, so a flipped probability column fails here and not only by a calibration refusal."""
        from sklearn.metrics import roc_auc_score
        tr, va = read_lines(self.train), read_lines(self.val)
        y = [C.common.is_causal(r) for r in va]
        for kind in ("lr",) + (("lgbm",) if HAVE_LGBM else ()):
            self.assertGreater(roc_auc_score(y, C.fit(kind, C.grid_for(kind)[0], 0, tr).p(va)), 0.7, kind)

    def test_cv_folds_scenario_disjoint(self):
        tr = read_lines(self.train)
        folds = C.cv_folds(tr, "train")
        self.assertEqual(len(folds), 5)
        for tri, tei in folds:
            self.assertFalse({tr[i]["scenario"] for i in tri} & {tr[i]["scenario"] for i in tei})

    def test_single_class_refused(self):
        tr = [dict(r, label="spurious", label_reverse="spurious") if r["undirected"] else dict(r, label="spurious")
              for r in read_lines(self.train)]
        with self.assertRaises(C.Refused) as cm:
            C.cv_select("lr", tr, 0)
        self.assertIn("single class", str(cm.exception))

    def test_check_scored(self):
        va = read_lines(self.val)
        with self.assertRaises(C.Refused):
            C.check_scored({"groups": [{"n": len(va) - 1}]}, va, "x")
        with self.assertRaises(C.Refused):
            C.check_scored({"groups": [{"n": len(va)}, {"n": 1}]}, va, "x")
        self.assertEqual(C.check_scored({"groups": [{"n": len(va)}]}, va, "x"), {"n": len(va)})


class EndToEnd(ToySplit):
    def _check_runs(self, index, model_id, min_orient_acc):
        val = read_lines(self.val)
        train = read_lines(self.train)
        runs = {r["technique"]: r for r in index["runs"] if r["model_id"] == model_id}
        self.assertEqual(set(runs), {C.TECH_RAW, C.TECH_TEMP})
        preds = {}
        for tech, row in runs.items():
            rd = Path(row["dir"])
            ps = read_lines(rd / "predictions.jsonl")
            preds[tech] = ps
            ds = C.H.load_dataset([self.val])  # the harness schema: it loads and scores them
            summary, items = C.H.evaluate(ds, ps)
            self.assertEqual(len(items), len(val))
            g = summary["groups"][0]
            self.assertEqual((g["model_id"], g["technique"], g["seed"]), (model_id, tech, 0))
            self.assertEqual(g["tier1"]["n_undirected_confirm_without_orientation"], 0)
            self.assertEqual(row["val_n_wrong_orientation"], g["tier1"]["n_wrong_orientation"])
            self.assertEqual(row["val_macro_f1"], g["tier1"]["macro_f1"])
            for p in ps:
                self.assertEqual(p["tier"], 1)
                self.assertTrue(0 <= p["p_causal"] <= 1)
            self.assertEqual(sum("orientation" in p for p in ps), sum(bool(r["undirected"]) for r in val))
            m = json.loads((rd / "manifest.json").read_text())
            C.T.validate_manifest(m)
            C.T.validate_heldout(m)
            C.T.bind_summary(m, json.loads((rd / "summary.json").read_text()), rd / "predictions.jsonl")
            self.assertEqual((m["technique"], m["tier"], m["model_id"], m["seed"]), (tech, 1, model_id, 0))
            self.assertEqual({Path(d["path"]).name for d in m["datasets"]}, {"train.jsonl", "val.jsonl"})
            cfg = m["config"]
            self.assertEqual(cfg["feature_set"], "evidence")
            for block, items_ in ((cfg["cv"], train), (cfg["orienter"]["cv"], C.orient_subset(train))):
                self.assertEqual(block["n_splits"], 5)
                self.assertEqual(len(block["scores"]), len(cfg["grid"]))
                self.assertIn(block["chosen"], cfg["grid"])
                # folds are scenario-disjoint: every scenario is held out in exactly one fold
                held = [s for fold in block["fold_eval_scenarios"] for s in fold]
                self.assertEqual(sorted(held), sorted({r["scenario"] for r in items_}))
            self.assertEqual(cfg["orienter"]["estimator"], cfg["estimator"])
            for k in ("T_0", "T_1", "T_all"):
                self.assertGreater(cfg["calibration"][k], 0)
            for a in cfg["artifacts"].values():
                self.assertTrue((rd / a["path"]).is_file())
        raw = np.array([p["p_causal"] for p in preds[C.TECH_RAW]])
        q = [p["p_causal"] for p in preds[C.TECH_TEMP]]
        y = np.array([C.common.is_causal(r) for r in val])
        # skill: the learnable toy label is learnt (a flipped probability column fails this)
        base = float(np.mean([C.common.is_causal(r) for r in train]))
        self.assertLess(float(np.mean((raw - y) ** 2)), float(np.mean((base - y) ** 2)))
        from sklearn.metrics import roc_auc_score
        self.assertGreater(roc_auc_score(y, raw), 0.7)
        # confirmatory val predictions are the cross-fit q
        self.assertNotEqual(raw.tolist(), q)
        cf = C.M.crossfit_temperature(raw, y, [r["scenario"] for r in val])
        for a, b in zip(q, cf.q):
            self.assertAlmostEqual(a, float(b), places=12)
        m = json.loads((Path(runs[C.TECH_TEMP]["dir"]) / "manifest.json").read_text())
        cal = m["config"]["calibration"]
        self.assertAlmostEqual(cal["T_0"], cf.temperatures[0], places=9)
        self.assertAlmostEqual(cal["T_1"], cf.temperatures[1], places=9)
        self.assertAlmostEqual(cal["T_all"], C.M.fit_temperature(raw, y), places=9)
        # orientation: the planted source end is found
        ors = {p["item_id"]: p.get("orientation") for p in preds[C.TECH_RAW]}
        planted = [(ors[r["id"]], source_end(r)) for r in val if source_end(r) is not None]
        acc = sum(a == b for a, b in planted) / len(planted)
        self.assertGreaterEqual(acc, min_orient_acc, planted)
        self.assertEqual([p.get("orientation") for p in preds[C.TECH_RAW]],
                         [p.get("orientation") for p in preds[C.TECH_TEMP]])
        # the saved model and orienter reproduce val
        for row in runs.values():
            got = C.score_saved(row["dir"], val)
            mf = json.loads((Path(row["dir"]) / "manifest.json").read_text())
            self.assertEqual(C.vector_sha256(got["p_raw"]), mf["config"]["val_p_raw_sha256"])
            self.assertEqual(got["orientation"], [p.get("orientation") for p in preds[C.TECH_RAW]])
            np.testing.assert_allclose(got["p_temperature"], C.M.apply_temperature(raw, cal["T_all"]))

    def test_lr_end_to_end(self):
        index = self._run(["lr"])
        self._check_runs(index, "lr-evidence", 0.8)
        self.assertTrue((self.root / "out" / "classical-lr-seed0.json").is_file())

    @unittest.skipUnless(HAVE_LGBM, SKIP_MSG)
    def test_lgbm_end_to_end(self):
        index = self._run(["lgbm"])
        self._check_runs(index, "lgbm-evidence", 0.6)  # ~35 orienter items, min_child_samples 20
        m = json.loads((Path(index["runs"][0]["dir"]) / "manifest.json").read_text())
        self.assertEqual(m["config"]["estimator"], "lightgbm.LGBMClassifier")
        self.assertEqual(m["config"]["orienter"]["estimator"], "lightgbm.LGBMClassifier")
        self.assertIn("lightgbm", m["config"]["versions"])

    def _spy_run(self, models):
        """Run with every estimator fit recorded: (task, item ids, y)."""
        calls, cur = [], {}
        orig_fit, orig_make = C.fit, C.make_model

        def spy_fit(kind, hp, seed, rs, task=C.CAUSAL):
            cur.update(rs=rs, task=task)
            return orig_fit(kind, hp, seed, rs, task)

        def spy_make(kind, hp, seed):
            est = orig_make(kind, hp, seed)
            real = est.fit

            def rec(X, y, *a, **k):
                est.__dict__.pop("fit")
                calls.append((cur["task"], [r["id"] for r in cur["rs"]], [int(v) for v in y], X.shape[0]))
                return real(X, y, *a, **k)
            est.fit = rec
            return est
        with mock.patch.object(C, "fit", spy_fit), mock.patch.object(C, "make_model", spy_make):
            self._run(models, exploratory_platt=True)
        return calls

    def _check_spy(self, calls):
        val_ids = {r["id"] for r in read_lines(self.val)}
        by_id = {r["id"]: r for r in read_lines(self.train)}
        tasks = {c[0] for c in calls}
        self.assertEqual(tasks, {C.CAUSAL, C.ORIENT})
        for task, ids, y, n in calls:
            self.assertEqual(n, len(ids))
            self.assertFalse(val_ids & set(ids), f"a val item reached a {task} fit")
            want = [C.common.is_causal(by_id[i]) for i in ids] if task == C.CAUSAL \
                else [int(by_id[i]["label"] == "causal") for i in ids]
            self.assertEqual(y, want, f"{task} fit trained on the wrong target")
            if task == C.ORIENT:
                self.assertTrue(all(source_end(by_id[i]) is not None for i in ids))
        # the target the causal model trains on counts the reverse order (is_causal), not label == causal
        self.assertTrue(any(by_id[i]["label"] != "causal" and yy == 1
                            for task, ids, y, _ in calls if task == C.CAUSAL for i, yy in zip(ids, y)))

    def test_no_val_reaches_a_fit_and_targets_right(self):
        self._check_spy(self._spy_run(["lr"]))

    @unittest.skipUnless(HAVE_LGBM, SKIP_MSG)
    def test_no_val_reaches_a_fit_lgbm(self):
        self._check_spy(self._spy_run(["lgbm"]))

    def test_tampered_saved_model_refused(self):
        index = self._run(["lr"])
        rd = Path(index["runs"][0]["dir"])
        art = json.loads((rd / "manifest.json").read_text())["config"]["artifacts"]["model"]
        f = rd / art["path"]
        f.write_bytes(f.read_bytes() + b"\0")
        with self.assertRaises(C.Refused):
            C.score_saved(rd, read_lines(self.val))

    def test_exploratory_platt_is_labelled(self):
        index = self._run(["lr"], exploratory_platt=True)
        techs = {r["technique"]: r for r in index["runs"]}
        self.assertIn("classical-platt-exploratory", techs)
        self.assertFalse(techs["classical-platt-exploratory"]["confirmatory"])
        self.assertEqual([r["technique"] for r in index["runs"] if r["confirmatory"]], [C.TECH_TEMP])
        m = json.loads((Path(techs[C.TECH_PLATT]["dir"]) / "manifest.json").read_text())
        self.assertIn("platt", m["config"]["artifacts"])

    def test_no_platt_without_flag(self):
        index = self._run(["lr"])
        self.assertNotIn(C.TECH_PLATT, {r["technique"] for r in index["runs"]})

    def _bytes(self, out, models):
        index = self._run(models, out=out)
        return {r["run_id"]: (Path(r["dir"]) / "predictions.jsonl").read_bytes() for r in index["runs"]}

    def test_deterministic(self):
        self.assertEqual(self._bytes("a", ["lr"]), self._bytes("b", ["lr"]))

    @unittest.skipUnless(HAVE_LGBM, SKIP_MSG)
    def test_deterministic_lgbm(self):
        self.assertEqual(self._bytes("a", ["lgbm"]), self._bytes("b", ["lgbm"]))

    def test_existing_run_refused(self):
        self._run(["lr"])
        (self.root / "out" / "classical-lr-seed0.json").unlink()  # only the run directories remain
        before = {p: p.read_bytes() for p in (self.root / "out").rglob("*") if p.is_file()}
        with self.assertRaises(C.Refused) as cm:
            self._run(["lr"])
        self.assertIn("choose another --out", str(cm.exception))  # refused in phase 1, not by a failed mkdir
        self.assertEqual({p: p.read_bytes() for p in (self.root / "out").rglob("*") if p.is_file()}, before)

    def test_harness_checks_run_before_any_output(self):
        out = self.root / "out"
        seen = []
        orig = C.H.evaluate

        def short(ds, preds, *a, **k):  # a harness that scores one item fewer than val
            seen.append(out.exists())
            return orig(ds, preds[:-1], *a, **k)
        with mock.patch.object(C.H, "evaluate", short), self.assertRaises(C.Refused) as cm:
            self._run(["lr"])
        self.assertIn("harness scored", str(cm.exception))
        self.assertEqual(seen[0], False)
        self.assertFalse(out.exists())

    def test_index_per_invocation_never_overwritten(self):
        self._run(["lr"], seed=0)
        first = (self.root / "out" / "classical-lr-seed0.json").read_bytes()
        self._run(["lr"], seed=1)
        self.assertEqual((self.root / "out" / "classical-lr-seed0.json").read_bytes(), first)
        self.assertEqual(json.loads((self.root / "out" / "classical-lr-seed1.json").read_text())["seed"], 1)

    def _p_and_orient(self, index):
        out = {}
        for r in index["runs"]:
            ps = read_lines(Path(r["dir"]) / "predictions.jsonl")
            out[r["technique"]] = [(p["item_id"], p["p_causal"], p.get("orientation")) for p in ps]
        return out

    def _check_seed_invariant(self, models):
        a, b = self._run(models, out="s0", seed=0), self._run(models, out="s1", seed=1)
        self.assertEqual(self._p_and_orient(a), self._p_and_orient(b))  # seed replicates are identical copies
        m = json.loads((Path(a["runs"][0]["dir"]) / "manifest.json").read_text())
        self.assertEqual(m["config"]["seed_dependence"], C.SEED_DEPENDENCE)
        self.assertTrue(C.SEED_DEPENDENCE.startswith("none"))

    def test_seed_invariant(self):
        self._check_seed_invariant(["lr"])

    @unittest.skipUnless(HAVE_LGBM, SKIP_MSG)
    def test_seed_invariant_lgbm(self):
        self._check_seed_invariant(["lgbm"])

    def test_score_saved_refuses_platt_run(self):
        index = self._run(["lr"], exploratory_platt=True)
        rd = next(r["dir"] for r in index["runs"] if r["technique"] == C.TECH_PLATT)
        with self.assertRaises(C.Refused) as cm:
            C.score_saved(rd, read_lines(self.val))
        self.assertIn("exploratory", str(cm.exception))

    def test_write_failure_into_existing_out_keeps_only_foreign_files(self):
        out = self.root / "out"
        out.mkdir()
        (out / "keep.txt").write_text("not ours")
        orig = C.run_harness
        n = []

        def flaky(*a, **k):
            n.append(1)
            if len(n) == 2:
                raise C.Refused("injected")
            return orig(*a, **k)
        with mock.patch.object(C, "run_harness", flaky), self.assertRaises(C.Refused):
            self._run(["lr"])
        self.assertEqual(sorted(p.name for p in out.iterdir()), ["keep.txt"])

    def test_existing_index_refused(self):
        out = self.root / "out"
        out.mkdir()
        (out / "classical-lr-seed0.json").write_text("{}")
        with self.assertRaises(C.Refused):
            self._run(["lr"])
        self.assertEqual(sorted(p.name for p in out.iterdir()), ["classical-lr-seed0.json"])

    def test_write_failure_leaves_nothing(self):
        orig = C.run_harness
        n = []

        def flaky(*a, **k):
            n.append(1)
            if len(n) == 2:
                raise C.Refused("injected")
            return orig(*a, **k)
        with mock.patch.object(C, "run_harness", flaky), self.assertRaises(C.Refused):
            self._run(["lr"])
        self.assertFalse((self.root / "out").exists())


class Refusals(ToySplit):
    def _copy(self, rel: str, src: str, edit=None) -> str:
        recs = read_lines(src)
        if edit:
            edit(recs)
        return write_jsonl(self.root / rel, recs)

    def _refused(self, train=None, val=None, models=("lr",), **kw):
        out = self.root / "out-refused"
        with self.assertRaises(C.Refused) as cm:
            C.run(train or self.train, val or self.val, str(out), models=models, **kw)
        self.assertFalse(out.exists(), "a refused run must not write output")
        return str(cm.exception)

    def test_test_file_refused(self):
        self.assertIn("test", self._refused(val=self._copy("split/tier1/test.jsonl", self.val)))

    def test_test_directory_refused(self):
        self._refused(val=self._copy("test/tier1/val.jsonl", self.val))

    def test_real_path_refused(self):
        self._refused(val=self._copy("realset/tier1/val.jsonl", self.val))

    def test_tier0_file_refused(self):
        self.assertIn("tier-0 file", self._refused(train=self._copy("s2/tier0/train.jsonl", self.train)))

    def test_swapped_roles_refused(self):
        tr = self._copy("s3/tier1/val.jsonl", self.train)
        va = self._copy("s3/tier1/train.jsonl", self.val)
        self.assertIn("swapped", self._refused(train=tr, val=va))

    def test_heldout_family_refused(self):
        def edit(rs):
            rs[3]["family"] = "twin"
        self._refused(val=self._copy("v2/tier1/val.jsonl", self.val, edit))

    def test_real_record_refused(self):
        def edit(rs):  # a real-set session-id scenario; caught by the harness's is_real_record only
            rs[0]["scenario"] = "s01-abc"
            rs[0]["id"] = "s01-abc/" + rs[0]["candidate_id"]
        self.assertIn("real-set record", self._refused(val=self._copy("v3/tier1/val.jsonl", self.val, edit)))

    def test_tier0_settled_record_refused(self):
        settled = [r for r in _templates("tier0") if r["tier0"].get("settled")]
        self.assertTrue(settled)

        def edit(rs):  # a settled record with a non-composition label: only the tier-0 rule refuses it
            r = copy.deepcopy(settled[0])
            r["label"] = "causal"
            r["scenario"] = "toy-tr00"
            r["id"] = "toy-tr00/" + r["candidate_id"]
            rs.append(r)
        self.assertIn("tier 0", self._refused(train=self._copy("t1/tier1/train.jsonl", self.train, edit)))

    def test_composition_record_refused(self):
        def edit(rs):
            d = next(r for r in rs if not r["undirected"])
            d["label"] = "composition"
        self.assertIn("composition", self._refused(train=self._copy("t2/tier1/train.jsonl", self.train, edit)))

    def test_tier2_record_refused(self):
        def edit(rs):
            rs[0]["tier"] = 2
        self.assertIn("not a tier-1", self._refused(train=self._copy("t3/tier1/train.jsonl", self.train, edit)))

    def test_explain_record_refused(self):
        def edit(rs):
            rs[0]["task"] = "explain"
        self.assertIn("not a tier-1", self._refused(train=self._copy("t4/tier1/train.jsonl", self.train, edit)))

    def test_scenario_overlap_refused(self):
        self.assertIn("share scenario", self._refused(val=self._copy("v4/tier1/val.jsonl", self.train)))

    def test_too_few_train_scenarios_refused(self):
        tr, _ = toy_split(self.root / "few", n_train_scen=4)
        self.assertIn("scenario-grouped CV", self._refused(train=tr))

    def test_degenerate_calibration_fold_exits_2_without_output(self):
        def edit(rs):  # val folds: toy-va00, toy-va02 -> fold 0; make fold 0 all negative
            for r in rs:
                if r["scenario"] in ("toy-va00", "toy-va02"):
                    r["label"] = "spurious"
                    if r["undirected"]:
                        r["label_reverse"] = "spurious"
        va = self._copy("v5/tier1/val.jsonl", self.val, edit)
        out = self.root / "out-cal"
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            rc = C.main(["--train", self.train, "--val", va, "--out", str(out), "--models", "lr"])
        self.assertEqual(rc, 2)
        self.assertIn("single class", err.getvalue())
        self.assertNotIn("Traceback", err.getvalue())
        self.assertFalse(out.exists())

    def test_tracking_error_refused_without_output(self):
        with tempfile.TemporaryDirectory() as not_git:
            msg = self._refused(repo_dir=not_git)
        self.assertIn("TrackingError", msg)

    def test_lightgbm_not_installed_refused(self):
        with mock.patch.dict(sys.modules, {"lightgbm": None}):  # import lightgbm -> ImportError
            msg = self._refused(models=("lr", "lgbm"))
        self.assertIn("not installed", msg)
        with mock.patch.dict(sys.modules, {"lightgbm": None}):
            with self.assertRaises(C.LightGBMUnavailable) as cm:
                C.import_lightgbm()
        self.assertEqual(cm.exception.reason, "lightgbm not installed")

    def test_lightgbm_libomp_missing_refused(self):
        import builtins
        real_import = builtins.__import__

        def fake(name, *a, **k):
            if name == "lightgbm":
                raise OSError("dlopen(lib_lightgbm.dylib): Library not loaded: @rpath/libomp.dylib")
            return real_import(name, *a, **k)
        with mock.patch.dict(sys.modules), mock.patch("builtins.__import__", fake):
            sys.modules.pop("lightgbm", None)
            with self.assertRaises(C.LightGBMUnavailable) as cm:
                C.import_lightgbm()
            msg = self._refused(models=("lgbm",))
        self.assertEqual(cm.exception.reason, "libomp missing")
        self.assertIn("libomp", msg)

    def test_cli_refusal_exit_code(self):
        bad = self._copy("split/tier1/test.jsonl", self.val)
        with contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(C.main(["--train", self.train, "--val", bad, "--out", str(self.root / "o"),
                                     "--models", "lr"]), 2)


if __name__ == "__main__":
    unittest.main()


# --- held-out mode (P-07b) ---------------------------------------------------------------

FAKE_GIT = ("0" * 40, False)


def sha256_file(p) -> str:
    import hashlib
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def analysis_fixture(root: Path, runs: dict, datasets: list, name: str = "analysis", edit_selected=None,
                     analysis_run: bool = True) -> str:
    """An analysis-run manifest under ``root/name`` whose selected_configs binds ``runs`` ({config id: [validation run
    dirs]}) by run_id and manifest sha256, and whose datasets are ``datasets`` (the held-out files)."""
    import track as T
    sel = {}
    for cid, dirs in runs.items():
        ms = [(json.loads((Path(d) / "manifest.json").read_text()), sha256_file(Path(d) / "manifest.json")) for d in dirs]
        m0 = ms[0][0]
        base = (f"{m0['student_checkpoint_id']}@{m0['student_checkpoint_revision']}"
                if m0.get("student_checkpoint_id") else None)
        sel[cid] = {"technique": m0["technique"], "prompt_variant": (m0.get("config") or {}).get("variant"),
                    "base": base, "runs": {str(m["seed"]): {"run_id": m["run_id"], "manifest_sha256": s}
                                           for m, s in ms}}
    if edit_selected:
        edit_selected(sel)
    d = root / "results" / "stage1"  # the study's analysis manifest (STUDY.lock patched to root, lock_patch); rewritten
    d.mkdir(parents=True, exist_ok=True)
    sp = d / f"selected-configs-{name}.json"
    sp.write_text(json.dumps(sel, sort_keys=True))
    with mock.patch.object(T, "_git_info", return_value=FAKE_GIT):
        m = T.create_manifest(run_id="stage1-analysis", repo_dir=C.STUDY.parent, dataset_paths=datasets,
                              config={"task": "1.10", "audit": {"draw_seed": 7, "model_seed": 0,
                                                                  "rubric_sha256": "0" * 64}}, seed=0, technique="analysis", tier="both", model_id="analysis",
                              student_checkpoint_id=None, student_checkpoint_revision=None, wall_time_seconds=0.0,
                              gpu_hours=0.0, started_at="2026-01-01T00:00:00+00:00",
                              ended_at="2026-01-01T00:00:01+00:00", status="finished", analysis_run=analysis_run,
                              selected_configs_path=str(sp) if analysis_run else None)
    if not analysis_run:
        m["selected_configs"] = sel  # invalid on purpose only through analysis_run False + no selection
        m["selected_configs"] = None
    mp = d / "manifest.json"
    T.write_manifest(mp, m)
    return str(mp)


def lock_patch(root: Path):
    """The harness's STUDY.lock at ``root`` (so the study's results dir is ``root/results/stage1``)."""
    return mock.patch.object(C.H, "default_study_lock", return_value=str(Path(root) / "STUDY.lock"))


def check_with_analysis_run(test, hm_path: str, pred_path: str, val_dir: str, dataset: str, tier: int,
                            model_class: str) -> dict:
    """``eval/analysis_run.check_heldout_manifest`` (the consumer's own check) on a runner's held-out output."""
    import analysis_run as AR
    hm = json.loads(Path(hm_path).read_text())
    vm = json.loads((Path(val_dir) / "manifest.json").read_text())
    run = {"manifest": vm, "manifest_sha256": sha256_file(Path(val_dir) / "manifest.json")}
    am_path = hm["config"]["analysis_manifest"]["path"]
    am = json.loads(Path(am_path).read_text())
    analysis = {"sha256": sha256_file(am_path), "selected_configs_sha256": am["selected_configs_file"]["sha256"]}
    return AR.check_heldout_manifest(hm, "test", run, sha256_file(pred_path), sha256_file(dataset), tier, model_class,
                                     vm["technique"], analysis=analysis)


class HeldoutMode(unittest.TestCase):
    """classical.run_heldout and the shared train/heldout.py guards (torch-free)."""

    @classmethod
    def setUpClass(cls):
        cls._td = tempfile.TemporaryDirectory()
        cls.root = Path(cls._td.name)
        cls.train, cls.val = toy_split(cls.root)
        with contextlib.redirect_stdout(io.StringIO()), mock.patch.object(C.T, "_git_info", return_value=FAKE_GIT):
            C.run(cls.train, cls.val, str(cls.root / "out"), models=("lr",), exploratory_platt=True)
        cls.temp = str(cls.root / "out" / "lr-evidence-temperature-seed0")
        cls.raw = str(cls.root / "out" / "lr-evidence-raw-seed0")
        cls.platt = str(cls.root / "out" / "lr-evidence-platt-exploratory-seed0")
        recs = toy_records(30, [f"toy-te{k:02d}" for k in range(3)], seed=3)
        recs[0]["tier0"] = {"settled": True, "rule": "composition", "action": "confirm"}  # not scored
        cls.test_recs = recs
        cls.test = write_jsonl(cls.root / "heldout" / "test" / "tier1" / "test.jsonl", recs)
        cls._lock = lock_patch(cls.root)
        cls._lock.start()

    @property
    def analysis(self):
        """The default analysis manifest, rewritten at the study path on each use (other tests rewrite it)."""
        return analysis_fixture(self.root, {"t1-gbt": [self.temp], "t1-raw": [self.raw]}, [self.test])

    @classmethod
    def tearDownClass(cls):
        cls._lock.stop()
        cls._td.cleanup()

    def setUp(self):
        self.n = getattr(self, "n", 0)

    def out(self):
        HeldoutMode._k = getattr(HeldoutMode, "_k", 0) + 1
        return str(self.root / f"held-{HeldoutMode._k}")

    def heldout(self, run=None, analysis=None, path=None, split="test_sim", **kw):
        with mock.patch.object(C.T, "_git_info", return_value=FAKE_GIT):
            return C.run_heldout(run or self.temp, self.analysis if analysis is None else analysis, path or self.test,
                                 split, self.out(), **kw)

    def refused(self, text, **kw):
        with self.assertRaises(C.Refused) as cm:
            self.heldout(**kw)
        self.assertIn(text, str(cm.exception))
        return str(cm.exception)

    def test_validation_runs_record_confirmatory(self):
        for d, want in ((self.temp, True), (self.raw, False), (self.platt, False)):
            cfg = json.loads((Path(d) / "manifest.json").read_text())["config"]
            self.assertIs(cfg["confirmatory"], want, d)
            self.assertEqual(cfg["confirmatory_rule"], C.CONFIRMATORY_RULE)

    def test_end_to_end_meets_the_analysis_runs_contract(self):
        res = self.heldout()
        preds = read_lines(res["predictions"])
        scored = [r for r in self.test_recs if not r["tier0"]["settled"]]
        self.assertEqual([p["item_id"] for p in preds], [r["id"] for r in scored])
        want = C.score_saved(self.temp, scored)
        self.assertEqual([p["p_causal"] for p in preds], [float(min(1.0, max(0.0, x))) for x in want["p_raw"]])
        self.assertEqual({p["technique"] for p in preds}, {"classical-temperature"})
        cfg = check_with_analysis_run(self, res["manifest"], res["predictions"], self.temp, self.test, 1, "classical")
        self.assertIs(cfg["confirmatory"], True)
        self.assertTrue(cfg["calibration"].startswith("none"))
        self.assertEqual(sorted(p.name for p in Path(res["dir"]).iterdir()), ["manifest.json", "predictions.jsonl"])

    def test_raw_run_is_not_confirmatory(self):
        res = self.heldout(run=self.raw)
        cfg = json.loads(Path(res["manifest"]).read_text())["config"]
        self.assertIs(cfg["confirmatory"], False)
        self.assertIn("not the confirmatory variant", cfg["not_confirmatory_because"][0])

    def test_cli(self):
        out = self.out()
        with contextlib.redirect_stdout(io.StringIO()), mock.patch.object(C.T, "_git_info", return_value=FAKE_GIT):
            rc = C.main(["--validation-run", self.temp, "--analysis-manifest", self.analysis, "--heldout", self.test,
                         "--heldout-split", "test_sim", "--out", out])
        self.assertEqual(rc, 0)
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            C.main(["--validation-run", self.temp, "--analysis-manifest", self.analysis, "--heldout", self.test,
                    "--heldout-split", "test_sim", "--out", out, "--models", "lgbm"])
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            C.main(["--validation-run", self.temp, "--analysis-manifest", self.analysis, "--heldout", self.test,
                    "--heldout-split", "test_sim", "--out", out, "--seed", "3"])

    # the guards (train/heldout.py and classical-specific), one refusal each
    def test_needs_the_analysis_manifest(self):
        self.refused("analysis manifest: held-out mode needs --analysis-manifest", analysis="")

    def test_analysis_manifest_must_be_an_analysis_run(self):
        p = analysis_fixture(self.root, {"t1-gbt": [self.temp]}, [self.val], name="not-analysis", analysis_run=False)
        self.refused("analysis manifest: analysis manifest", analysis=p)
        self.refused("analysis_run is not true", analysis=p)

    def test_analysis_manifest_must_be_in_the_study_results_dir(self):
        p = analysis_fixture(self.root / "elsewhere", {"t1-gbt": [self.temp]}, [self.test], name="throwaway")
        self.refused("is not under the study's results directory", analysis=p)

    def test_one_analysis_manifest_per_study(self):  # round 3, M1 (review 63's probe)
        import shutil
        a = self.analysis
        other = Path(a).parent / "other" / "manifest.json"
        other.parent.mkdir()
        shutil.copy(a, other)
        try:
            self.refused("the results directory holds other analysis manifests", analysis=a)
            self.refused("is not the study's analysis manifest", run=self.raw, analysis=str(other))
        finally:
            shutil.rmtree(other.parent)

    def test_heldout_manifest_lands_under_results_but_is_no_analysis_manifest(self):
        out = Path(self.analysis).parent / "held"
        with mock.patch.object(C.T, "_git_info", return_value=FAKE_GIT):
            C.run_heldout(self.temp, self.analysis, self.test, "test_sim", str(out))
            C.run_heldout(self.raw, self.analysis, self.test, "test_sim", str(out))  # still one analysis manifest
        import shutil
        shutil.rmtree(out)

    def test_dirty_validation_run_is_not_confirmatory(self):  # round 3, M3 (review 63's probe)
        d, a = self.forged_temp(lambda m: m.update(git_dirty=True), "dirty-val")
        with mock.patch.object(C.T, "_git_info", return_value=FAKE_GIT):
            res = C.run_heldout(d, a, self.test, "test_sim", self.out())
        cfg = json.loads(Path(res["manifest"]).read_text())["config"]
        self.assertIs(cfg["confirmatory"], False)
        self.assertIn("the validation run's git tree was dirty or unrecorded (git_dirty True)",
                      cfg["not_confirmatory_because"][-1])

    def test_no_generation_after_phase_1_started(self):
        p = analysis_fixture(self.root, {"t1-gbt": [self.temp]}, [self.test], name="ledger")
        led = self.root / "results" / "stage1" / "analysis-ledger.jsonl"
        led.write_text("")
        try:
            self.refused("phase 1 has started", analysis=p)
        finally:
            led.unlink()

    def test_malformed_selected_entry_exits_2(self):
        p = analysis_fixture(self.root, {"t1-gbt": [self.temp]}, [self.test], name="malformed",
                             edit_selected=lambda s: s["t1-gbt"]["runs"].update({"0": "oops"}))
        self.refused("must be {run_id, manifest_sha256}", analysis=p)
        out = self.out()
        err = io.StringIO()
        with contextlib.redirect_stderr(err), mock.patch.object(C.T, "_git_info", return_value=FAKE_GIT):
            rc = C.main(["--validation-run", self.temp, "--analysis-manifest", p, "--heldout", self.test,
                         "--heldout-split", "test_sim", "--out", out])
        self.assertEqual(rc, 2)
        self.assertIn("classical: held-out mode: analysis manifest", err.getvalue())

    def test_git_commit_must_be_the_validation_runs(self):
        with mock.patch.object(C.T, "_git_info", return_value=("1" * 40, False)), self.assertRaises(C.Refused) as cm:
            C.run_heldout(self.temp, self.analysis, self.test, "test_sim", self.out())
        self.assertIn("generation: this checkout is at git commit 1111", str(cm.exception))

    def test_dirty_tree_is_not_confirmatory(self):
        with mock.patch.object(C.T, "_git_info", return_value=("0" * 40, True)):
            res = C.run_heldout(self.temp, self.analysis, self.test, "test_sim", self.out())
        cfg = json.loads(Path(res["manifest"]).read_text())["config"]
        self.assertIs(cfg["confirmatory"], False)
        self.assertIn("git tree is dirty", cfg["not_confirmatory_because"][-1])

    def test_library_versions_must_be_the_validation_runs(self):
        v = dict(C.versions(["lr"]), **{"scikit-learn": "0.0.1"})
        with mock.patch.object(C, "versions", return_value=v):
            self.refused("generation: versions of ['scikit-learn']")

    def test_saved_model_is_the_bound_manifests(self):
        # score_saved checks the artefacts against the config already read and bound, not a second read
        seen = []
        orig = C.score_saved

        def spy(rd, recs, cfg=None):
            seen.append(cfg)
            return orig(rd, recs, cfg)
        with mock.patch.object(C, "score_saved", side_effect=spy):
            self.heldout()
        self.assertEqual(seen, [json.loads((Path(self.temp) / "manifest.json").read_text())["config"]])

    def test_validation_manifest_changed_while_scoring(self):
        mp = Path(self.temp) / "manifest.json"
        orig_bytes, orig = mp.read_bytes(), C.score_saved

        def touch(rd, recs, cfg=None):
            mp.write_bytes(orig_bytes + b" ")
            return orig(rd, recs, cfg)
        try:
            with mock.patch.object(C, "score_saved", side_effect=touch):
                self.refused("its manifest.json changed while the run scored")
        finally:
            mp.write_bytes(orig_bytes)

    def forged_temp(self, edit, name):
        import shutil
        d = self.root / name
        shutil.copytree(self.temp, d)
        mp = d / "manifest.json"
        m = json.loads(mp.read_text())
        edit(m)
        mp.write_text(json.dumps(m))
        return str(d), analysis_fixture(self.root, {"t1-gbt": [str(d)]}, [self.test], name=f"a-{name}")

    def test_validation_run_must_not_be_an_analysis_run(self):
        d, a = self.forged_temp(lambda m: m.update(analysis_run=True, selected_configs=["x"]), "as-analysis")
        self.refused("analysis_run True; the configuration comes from a finished validation run", run=d, analysis=a)

    def test_classical_model_id_bound(self):
        d, a = self.forged_temp(lambda m: m.update(model_id="lr-names"), "model-id")
        self.refused("model 'lr' / model_id 'lr-names'", run=d, analysis=a)

    def test_validation_runs_own_confirmatory_field(self):
        d, a = self.forged_temp(lambda m: m["config"].update(confirmatory=False), "conf-false")
        with mock.patch.object(C.T, "_git_info", return_value=FAKE_GIT):
            res = C.run_heldout(d, a, self.test, "test_sim", self.out())
        why = json.loads(Path(res["manifest"]).read_text())["config"]["not_confirmatory_because"]
        self.assertEqual(why, ["the validation run records confirmatory False"])

    def test_validation_run_versions_recorded(self):
        d, a = self.forged_temp(lambda m: m["config"]["versions"].pop("scipy"), "no-scipy")
        self.refused("generation: the validation run records no version of ['scipy']", run=d, analysis=a)

    def test_heldout_file_changed_while_scoring(self):
        p = write_jsonl(self.root / "heldout6" / "test" / "tier1" / "test.jsonl", self.test_recs)
        a = analysis_fixture(self.root, {"t1-gbt": [self.temp]}, [p], name="changed-scoring")
        orig = C.score_saved

        def touch(rd, recs, cfg=None):
            Path(p).write_text(Path(p).read_text() + "\n")
            return orig(rd, recs, cfg)
        with mock.patch.object(C, "score_saved", side_effect=touch):
            self.refused("changed while the run read it", path=p, analysis=a)

    def test_predictions_must_answer_every_item_once(self):
        import heldout as HO
        held = {"path": self.test, "real": False, "real_candidates": None, "records": [{"id": "a"}, {"id": "b"}]}
        for preds in ([{"item_id": "a"}], [{"item_id": "a"}, {"item_id": "a"}], [{"item_id": "a"}, {"item_id": "c"}]):
            with self.assertRaises(HO.HeldoutRefused) as cm:
                HO.guard_predictions(held, preds)
            self.assertIn("do not answer every scored item exactly once", str(cm.exception))
        HO.guard_predictions(held, [{"item_id": "b"}, {"item_id": "a"}])

    def test_output_directory_never_replaced(self):
        import heldout as HO
        rd = Path(self.out())
        rd.mkdir()
        with self.assertRaises(HO.HeldoutRefused) as cm:
            HO.write(rd, b"", {"run_id": "x", "config": {"confirmatory": False}})
        self.assertIn("cannot be created", str(cm.exception))

    def test_selected_configs_file_bound(self):
        p = analysis_fixture(self.root, {"t1-gbt": [self.temp]}, [self.test], name="sel-changed")
        (Path(p).parent / "selected-configs-sel-changed.json").write_text("{}")
        self.refused("no longer hashes to the recorded sha256", analysis=p)

    def test_validation_run_must_be_selected(self):
        p = analysis_fixture(self.root, {"t1-raw": [self.raw]}, [self.test], name="other-selected")
        self.refused("is not one of the analysis manifest's selected runs", analysis=p)

    def test_validation_run_sha_bound(self):
        p = analysis_fixture(self.root, {"t1-gbt": [self.temp]}, [self.test], name="sha-bound",
                             edit_selected=lambda s: s["t1-gbt"]["runs"]["0"].update(manifest_sha256="0" * 64))
        self.refused("is not one of the analysis manifest's selected runs", analysis=p)

    def test_validation_run_technique_bound(self):
        p = analysis_fixture(self.root, {"t1-gbt": [self.temp]}, [self.test], name="tech-bound",
                             edit_selected=lambda s: s["t1-gbt"].update(technique="classical-raw"))
        self.refused("selected_configs.t1-gbt says 'classical-raw'", analysis=p)

    def test_platt_run_refused(self):
        p = analysis_fixture(self.root, {"t1-platt": [self.platt]}, [self.test], name="platt")
        self.refused("is not a raw or temperature train/classical.py", run=self.platt, analysis=p)

    def test_heldout_file_must_be_an_analysis_dataset(self):
        other = write_jsonl(self.root / "heldout2" / "test" / "tier1" / "test.jsonl", self.test_recs[:10])
        self.refused("is not one of the analysis manifest's datasets", path=other)

    def test_heldout_file_changed(self):
        p = write_jsonl(self.root / "heldout3" / "test" / "tier1" / "test.jsonl", self.test_recs)
        a = analysis_fixture(self.root, {"t1-gbt": [self.temp]}, [p], name="changed")
        write_jsonl(Path(p), self.test_recs[:5])
        self.refused("is not one of the analysis manifest's datasets with this sha256", path=p, analysis=a)

    def test_heldout_path_required(self):
        a = analysis_fixture(self.root, {"t1-gbt": [self.temp]}, [self.val], name="val-as-heldout")
        self.refused("is not a held-out (test or real) path", path=self.val, analysis=a)

    def test_split_label(self):
        self.refused("--heldout-split real but", split="real")
        self.refused("--heldout-split must be one of", split="val")

    def test_existing_output(self):
        out = self.out()
        with mock.patch.object(C.T, "_git_info", return_value=FAKE_GIT):
            C.run_heldout(self.temp, self.analysis, self.test, "test_sim", out)
            with self.assertRaises(C.Refused) as cm:
                C.run_heldout(self.temp, self.analysis, self.test, "test_sim", out)
        self.assertIn("exists; choose another --out", str(cm.exception))

    def test_records_need_evidence_features(self):
        recs = copy.deepcopy(self.test_recs)
        del recs[3]["abs_r"]
        p = write_jsonl(self.root / "heldout4" / "test" / "tier1" / "test.jsonl", recs)
        a = analysis_fixture(self.root, {"t1-gbt": [self.temp]}, [p], name="no-features")
        self.refused("lacks the evidence features", path=p, analysis=a)

    def real_set(self, tag, frozen_ok=True):
        recs = copy.deepcopy(self.test_recs)
        for r in recs:
            r.update(source="real")
        p = write_jsonl(self.root / tag / "real" / "candidates.jsonl", recs)
        a = analysis_fixture(self.root, {"t1-gbt": [self.temp]}, [p], name=f"a-{tag}")
        lock = sha256_file(p) if frozen_ok else "0" * 64
        return p, a, mock.patch.object(C.H, "_frozen_candidates_hash", return_value=lock)

    def test_real_set_verified_against_the_freeze_and_predictions_guarded(self):
        p, a, lock = self.real_set("real-ok")
        calls = []
        orig = C.H.guard_real_predictions

        def spy(path, preds, allow, cands):
            calls.append((path, len(preds), allow, cands))
            return orig(path, preds, allow, cands)
        with lock, mock.patch.object(C.H, "guard_real_predictions", side_effect=spy):
            res = self.heldout(path=p, analysis=a, split="real")
        self.assertEqual(calls, [(p, len(self.test_recs) - 1, True, p)])  # C-09: the predictions pass the guard
        self.assertEqual(sorted(x.name for x in Path(res["dir"]).iterdir()), ["manifest.json", "predictions.jsonl"])
        self.assertEqual(json.loads(Path(res["manifest"]).read_text())["datasets"][0]["sha256"], sha256_file(p))

    def test_real_set_not_frozen_refused(self):
        p, a, lock = self.real_set("real-bad", frozen_ok=False)
        with lock, mock.patch.object(C, "score_saved", side_effect=AssertionError("scored before the freeze check")):
            self.refused("real set: real-set file", path=p, analysis=a, split="real")

    def test_validation_run_selected_twice_refused(self):
        p = analysis_fixture(self.root, {"t1-gbt": [self.temp], "t1-gbt2": [self.temp]}, [self.test], name="twice")
        self.refused("is more than one of the analysis manifest's selected runs", analysis=p)

    def test_validation_run_must_be_finished(self):
        d = self.root / "failed-run"
        import shutil
        shutil.copytree(self.temp, d)
        mp = d / "manifest.json"
        m = json.loads(mp.read_text())
        m["status"] = "failed"
        mp.write_text(json.dumps(m))
        p = analysis_fixture(self.root, {"t1-gbt": [str(d)]}, [self.test], name="failed")
        self.refused("has status 'failed', analysis_run False", run=str(d), analysis=p)

    def test_real_tier2_review_tasks_only(self):
        # heldout.load_heldout_file at tier 2 on the real set: the Explain item is not scored (the harness refuses real
        # Explain items until they are pinned); review tasks are verified against their frozen candidates
        sys.path.insert(0, str(C.STUDY / "gen"))
        import heldout as HO
        import tier2_tasks as T2
        cands = copy.deepcopy(self.test_recs[1:6])
        for r in cands:
            r.update(source="real")
        cp = write_jsonl(self.root / "rt2" / "real" / "candidates.jsonl", cands)
        tasks = [T2.review_task(r) for r in cands] + [{"id": f"{cands[0]['scenario']}/explain/q", "task": "explain",
                                                       "anchor_id": cands[0]["id"], "source": "real"}]
        tp = write_jsonl(self.root / "rt2" / "real-tier2" / "tasks.jsonl", tasks)
        a = analysis_fixture(self.root, {"t1-gbt": [self.temp]}, [cp, tp], name="rt2")
        with mock.patch.object(C.H, "_frozen_candidates_hash", return_value=sha256_file(cp)):
            got = HO.load_heldout_file(tp, "real", 2, HO.load_analysis(a), cp)
        self.assertEqual([r["id"] for r in got["records"]], [t["id"] for t in tasks[:-1]])
        self.assertTrue(got["real"])
        bad = copy.deepcopy(tasks)
        bad[0]["label"] = "causal" if bad[0]["label"] != "causal" else "spurious"
        tp2 = write_jsonl(self.root / "rt2b" / "real-tier2" / "tasks.jsonl", bad)
        a2 = analysis_fixture(self.root, {"t1-gbt": [self.temp]}, [cp, tp2], name="rt2b")
        with mock.patch.object(C.H, "_frozen_candidates_hash", return_value=sha256_file(cp)), \
                self.assertRaises(HO.HeldoutRefused) as cm:
            HO.load_heldout_file(tp2, "real", 2, HO.load_analysis(a2), cp)
        self.assertIn("real set: real record", str(cm.exception))

    def test_real_records_need_the_real_split(self):
        recs = copy.deepcopy(self.test_recs)
        recs[2]["source"] = "real"
        p = write_jsonl(self.root / "heldout5" / "test" / "tier1" / "test.jsonl", recs)
        a = analysis_fixture(self.root, {"t1-gbt": [self.temp]}, [p], name="real-in-sim")
        self.refused("holds real-set records but --heldout-split is test_sim", path=p, analysis=a)
