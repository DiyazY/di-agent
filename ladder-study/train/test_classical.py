"""Tests for train/classical.py (Task 1.1 runner) on a synthetic 200-record tier-1 split.

    cd ladder-study && .venv/bin/python -m unittest discover -s train -p 'test_classical.py'

The LightGBM run is skipped when ``import lightgbm`` fails (macOS without libomp); the refusal
test does not need lightgbm.
"""

from __future__ import annotations

import copy
import json
import os
import random
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import classical as C  # noqa: E402

TESTDATA = C.STUDY / "eval" / "testdata" / "labelgen" / "tier1"


def _lightgbm_importable() -> bool:
    try:
        C.import_lightgbm()
        return True
    except C.LightGBMUnavailable:
        return False


HAVE_LGBM = _lightgbm_importable()


def _templates() -> list[dict]:
    out = []
    for f in sorted(TESTDATA.glob("*.jsonl")):
        out += [json.loads(line) for line in f.read_text().splitlines() if line.strip()]
    for r in out:
        r.pop("rendering", None)
    return out


def toy_records(n: int, scenarios: list[str], seed: int) -> list[dict]:
    """n tier-1 records over ``scenarios`` (round-robin), cloned from the labelgen fixture
    records with fresh evidence and a noisy label that depends on |r|."""
    rng = random.Random(seed)
    tpl = _templates()
    recs = []
    for i in range(n):
        r = copy.deepcopy(tpl[i % len(tpl)])
        sc = scenarios[i % len(scenarios)]
        cid = f"{r['candidate_id']}#{i}"
        abs_r = rng.uniform(0.3, 0.99)
        p_true = 1 / (1 + pow(2.718281828, -8 * (abs_r - 0.65)))
        causal = rng.random() < p_true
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
            fwd = rng.random() < 0.5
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


def toy_split(root: Path) -> tuple[str, str]:
    """200 records: train 140 over 10 scenarios, val 60 over 4 (two per calibration fold)."""
    tr = toy_records(140, [f"toy-tr{k:02d}" for k in range(10)], seed=1)
    va = toy_records(60, [f"toy-va{k:02d}" for k in range(4)], seed=2)
    return (write_jsonl(root / "split" / "tier1" / "train.jsonl", tr),
            write_jsonl(root / "split" / "tier1" / "val.jsonl", va))


def read_lines(path) -> list[dict]:
    return [json.loads(x) for x in Path(path).read_text().splitlines() if x.strip()]


class ToySplit(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.root = Path(self._td.name)
        self.train, self.val = toy_split(self.root)

    def tearDown(self):
        self._td.cleanup()


class ToySplitShape(ToySplit):
    def test_toy_split_shape(self):
        self.assertEqual(len(read_lines(self.train)) + len(read_lines(self.val)), 200)
        self.assertGreaterEqual(len({r["scenario"] for r in read_lines(self.val)}), 2)


class EndToEnd(ToySplit):
    def _run(self, models, out="out", **kw):
        return C.run(self.train, self.val, str(self.root / out), seed=0, models=models, **kw)

    def _check_runs(self, index, model_id):
        val = read_lines(self.val)
        runs = {r["technique"]: r for r in index["runs"] if r["model_id"] == model_id}
        self.assertEqual(set(runs), {C.TECH_RAW, C.TECH_TEMP})
        sys.path.insert(0, str(C.STUDY / "track"))
        import track as T
        preds = {}
        for tech, row in runs.items():
            rd = Path(row["dir"])
            ps = read_lines(rd / "predictions.jsonl")
            preds[tech] = ps
            # harness schema: the harness itself loads and scores them (in-process, and again here)
            ds = C.H.load_dataset([self.val])
            summary, items = C.H.evaluate(ds, ps)
            self.assertEqual(len(items), len(val))
            g = summary["groups"][0]
            self.assertEqual((g["model_id"], g["technique"], g["seed"]), (model_id, tech, 0))
            self.assertEqual(g["tier1"]["n_undirected_confirm_without_orientation"], 0)
            for p in ps:
                self.assertEqual(p["tier"], 1)
                self.assertTrue(0 <= p["p_causal"] <= 1)
            und = [p for p in ps if "orientation" in p]
            self.assertEqual(len(und), sum(bool(r["undirected"]) for r in val))
            self.assertGreater(len(und), 0)
            # manifest validates and binds its summary
            m = json.loads((rd / "manifest.json").read_text())
            T.validate_manifest(m)
            T.validate_heldout(m)
            T.bind_summary(m, json.loads((rd / "summary.json").read_text()), rd / "predictions.jsonl")
            self.assertEqual((m["technique"], m["tier"], m["model_id"], m["seed"]), (tech, 1, model_id, 0))
            self.assertEqual({Path(d["path"]).name for d in m["datasets"]}, {"train.jsonl", "val.jsonl"})
            cfg = m["config"]
            self.assertEqual(cfg["feature_set"], "evidence")
            self.assertEqual(cfg["cv"]["n_splits"], 5)
            self.assertEqual(len(cfg["cv"]["scores"]), len(cfg["grid"]))
            self.assertIn(cfg["cv"]["chosen"], cfg["grid"])
            for k in ("T_0", "T_1", "T_all"):
                self.assertGreater(cfg["calibration"][k], 0)
        # confirmatory val predictions are the cross-fit q: differ from raw, equal crossfit_temperature
        raw = [p["p_causal"] for p in preds[C.TECH_RAW]]
        q = [p["p_causal"] for p in preds[C.TECH_TEMP]]
        self.assertNotEqual(raw, q)
        y = [C.common.is_causal(r) for r in val]
        cf = C.M.crossfit_temperature(raw, y, [r["scenario"] for r in val])
        for a, b in zip(q, cf.q):
            self.assertAlmostEqual(a, float(b), places=12)
        cal = json.loads((Path(runs[C.TECH_TEMP]["dir"]) / "manifest.json").read_text())["config"]["calibration"]
        self.assertAlmostEqual(cal["T_0"], cf.temperatures[0], places=9)
        self.assertAlmostEqual(cal["T_1"], cf.temperatures[1], places=9)
        self.assertAlmostEqual(cal["T_all"], C.M.fit_temperature(raw, y), places=9)
        self.assertEqual([p["orientation"] for p in preds[C.TECH_RAW] if "orientation" in p],
                         [p["orientation"] for p in preds[C.TECH_TEMP] if "orientation" in p])

    def test_lr_end_to_end(self):
        index = self._run(["lr"])
        self._check_runs(index, "lr-evidence")
        self.assertTrue((self.root / "out" / "classical.json").is_file())

    def test_exploratory_platt_is_labelled(self):
        index = self._run(["lr"], exploratory_platt=True)
        techs = {r["technique"]: r for r in index["runs"]}
        self.assertIn("classical-platt-exploratory", techs)
        self.assertFalse(techs["classical-platt-exploratory"]["confirmatory"])
        self.assertEqual([r["technique"] for r in index["runs"] if r["confirmatory"]], [C.TECH_TEMP])

    def test_no_platt_without_flag(self):
        index = self._run(["lr"])
        self.assertNotIn(C.TECH_PLATT, {r["technique"] for r in index["runs"]})

    @unittest.skipUnless(HAVE_LGBM, "lightgbm not importable here (macOS needs libomp)")
    def test_lgbm_end_to_end(self):
        index = self._run(["lgbm"])
        self._check_runs(index, "lgbm-evidence")
        m = json.loads((Path(index["runs"][0]["dir"]) / "manifest.json").read_text())
        self.assertEqual(m["config"]["estimator"], "lightgbm.LGBMClassifier")
        self.assertIn("lightgbm", m["config"]["versions"])

    def _bytes(self, out, models):
        index = self._run(models, out=out)
        return {r["run_id"]: (Path(r["dir"]) / "predictions.jsonl").read_bytes() for r in index["runs"]}

    def test_deterministic(self):
        self.assertEqual(self._bytes("a", ["lr"]), self._bytes("b", ["lr"]))

    @unittest.skipUnless(HAVE_LGBM, "lightgbm not importable here (macOS needs libomp)")
    def test_deterministic_lgbm(self):
        self.assertEqual(self._bytes("a", ["lgbm"]), self._bytes("b", ["lgbm"]))

    def test_existing_run_refused(self):
        self._run(["lr"])
        with self.assertRaises(C.Refused):
            self._run(["lr"])


class Refusals(ToySplit):
    def _copy(self, rel: str, src: str, edit=None) -> str:
        recs = read_lines(src)
        if edit:
            edit(recs)
        return write_jsonl(self.root / rel, recs)

    def _refused(self, train=None, val=None, models=("lr",)):
        out = self.root / "out-refused"
        with self.assertRaises(C.Refused) as cm:
            C.run(train or self.train, val or self.val, str(out), models=models)
        self.assertFalse(out.exists(), "a refused run must not write output")
        return str(cm.exception)

    def test_test_file_refused(self):
        self.assertIn("test", self._refused(val=self._copy("split/tier1/test.jsonl", self.val)))

    def test_test_directory_refused(self):
        self._refused(val=self._copy("test/tier1/val.jsonl", self.val))

    def test_real_path_refused(self):
        self._refused(val=self._copy("realset/tier1/val.jsonl", self.val))

    def test_heldout_family_refused(self):
        def edit(rs):
            rs[3]["family"] = "twin"
        self._refused(val=self._copy("v2/tier1/val.jsonl", self.val, edit))

    def test_real_record_refused(self):
        def edit(rs):  # a real-set session-id scenario; caught by the harness's is_real_record only
            rs[0]["scenario"] = "s01-abc"
            rs[0]["id"] = "s01-abc/" + rs[0]["candidate_id"]
        self.assertIn("real-set record", self._refused(val=self._copy("v3/tier1/val.jsonl", self.val, edit)))

    def test_scenario_overlap_refused(self):
        self.assertIn("share scenario", self._refused(val=self._copy("v4/tier1/val.jsonl", self.train)))

    def test_lightgbm_missing_refused(self):
        with mock.patch.dict(sys.modules, {"lightgbm": None}):  # import lightgbm -> ImportError
            msg = self._refused(models=("lr", "lgbm"))
        self.assertIn("libomp", msg)

    def test_lightgbm_dlopen_failure_refused(self):
        import builtins
        real_import = builtins.__import__

        def fake(name, *a, **k):
            if name == "lightgbm":
                raise OSError("dlopen(lib_lightgbm.dylib): Library not loaded: @rpath/libomp.dylib")
            return real_import(name, *a, **k)
        with mock.patch.dict(sys.modules), mock.patch("builtins.__import__", fake):
            sys.modules.pop("lightgbm", None)
            with self.assertRaises(C.LightGBMUnavailable):
                C.import_lightgbm()

    def test_cli_refusal_exit_code(self):
        bad = self._copy("split/tier1/test.jsonl", self.val)
        self.assertEqual(C.main(["--train", self.train, "--val", bad, "--out", str(self.root / "o"),
                                 "--models", "lr"]), 2)


if __name__ == "__main__":
    unittest.main()
