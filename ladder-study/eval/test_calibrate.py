"""Tests for eval/calibrate.py (Task 1.9, P-06) on synthetic predictions only.

    cd ladder-study && .venv/bin/python -m unittest discover -s eval -p 'test_calibrate.py'

The val file is cloned from the labelgen fixture records (eval/testdata/labelgen/tier1) with a planted truth:
each item has a latent P(causal) and its label is drawn from it. A synthetic "LLM" run reports an over- (or under-)
confident version of that latent probability in the harness prediction schema, with a track manifest and a bound
harness summary, the way train/prompting.py writes its runs. The classical consistency test runs
train/classical.py (LogisticRegression only; skipped without scikit-learn) on train/test_classical.py's toy split.
"""

from __future__ import annotations

import contextlib
import copy
import hashlib
import io
import json
import math
import os
import random
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import calibrate as CAL  # noqa: E402
import harness as H  # noqa: E402
import metrics as M  # noqa: E402
import track as T  # noqa: E402

TESTDATA = HERE / "testdata" / "labelgen"
PIN_BEFORE_BC = 0.09373024369903449  # bias-corrected ECE of the overconfident fixture run, seed 0
PIN_AFTER_BC = 0.11380173805446278
REPO = CAL.STUDY.parent


def _templates() -> list[dict]:
    out = []
    for f in sorted((TESTDATA / "tier1").glob("*.jsonl")):
        out += [json.loads(line) for line in f.read_text().splitlines() if line.strip()]
    for r in out:
        r.pop("rendering", None)
    return out


def _sigmoid(z: float) -> float:
    return 1.0 / (1.0 + math.exp(-z))


def _logit(p: float) -> float:
    return math.log(p) - math.log1p(-p)


def toy_val(n: int = 120, n_scen: int = 6, seed: int = 7) -> tuple[list[dict], dict]:
    """n tier-1 val records over n_scen scenarios, and each item's latent P(causal)."""
    rng = random.Random(seed)
    tpl = _templates()
    recs, latent = [], {}
    for i in range(n):
        r = copy.deepcopy(tpl[i % len(tpl)])
        sc = f"toy-va{i % n_scen:02d}"
        cid = f"{r['candidate_id']}#{i}"
        p = rng.uniform(0.05, 0.95)
        causal = rng.random() < p
        r.update(id=f"{sc}/{cid}", candidate_id=cid, scenario=sc, tier0={"settled": False})
        if r["undirected"]:
            r["label"], r["label_reverse"] = ("causal" if causal else "spurious"), "spurious"
        else:
            r["label"] = "causal" if causal else rng.choice(["spurious", "confounded"])
            r.pop("label_reverse", None)
        recs.append(r)
        latent[r["id"]] = p
    return recs, latent


def write_jsonl(path: Path, recs: list[dict]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in recs))
    return str(path)


def read_lines(path) -> list[dict]:
    return [json.loads(x) for x in Path(path).read_text().splitlines() if x.strip()]


def sha(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def llm_pred(rec: dict, p: float, model_id: str, technique: str, seed: int, mass: float = 0.9,
             raw_letters: bool = False) -> dict:
    """A tier-1 LLM prediction reporting P(causal) = p: Verdict.Actions form with option_mass, or raw letters."""
    if raw_letters:
        out = {"p_confirm": mass * 0.9 * p, "p_reject": mass * 0.9 * (1 - p), "p_defer": mass * 0.1}
        if rec["undirected"]:
            out["orientation_mass"] = 0.95
    else:
        out = {"p_confirm": 0.9 * p, "p_reject": 0.9 * (1 - p), "p_defer": 0.1, "option_mass": mass}
    out.update(item_id=rec["id"], model_id=model_id, technique=technique, seed=seed, tier=1)
    if rec["undirected"]:
        out["orientation"] = {rec["from"]: 0.8, rec["to"]: 0.1, "unclear": 0.1}
    return out


def make_run(root: Path, name: str, val_path: str, preds: list[dict], *, calibration="none: raw letter probabilities",
             technique=None, tier=1, extra_datasets=()) -> str:
    """A tier-1 run directory as train/prompting.py writes one: predictions, harness summary, bound manifest."""
    rd = root / "runs" / name
    rd.mkdir(parents=True)
    pf, sf = rd / "predictions.jsonl", rd / "summary.json"
    pf.write_bytes(CAL.predictions_bytes(preds))
    datasets = [*extra_datasets, val_path]
    argv = [x for d in datasets for x in ("--dataset", d)] + ["--predictions", str(pf), "--out", str(sf)]
    assert H.main(argv) == 0
    cfg = {"predictions_sha256": sha(pf)}
    if calibration is not None:
        cfg["calibration"] = calibration
    m = T.create_manifest(run_id=name, repo_dir=REPO, dataset_paths=datasets, config=cfg, seed=preds[0]["seed"],
                          technique=technique or preds[0]["technique"], tier=tier, model_id=preds[0]["model_id"],
                          student_checkpoint_id=None, student_checkpoint_revision=None, wall_time_seconds=1.0,
                          gpu_hours=0.0, started_at="2026-01-01T00:00:00+00:00",
                          ended_at="2026-01-01T00:00:01+00:00", status="finished", prompt_text="prompt")
    summary = json.loads(sf.read_text())
    T.bind_summary(m, summary, pf)
    m["harness_summary"] = {"path": str(sf.resolve()), "sha256": sha(sf)}
    T.write_manifest(rd / "manifest.json", m)
    return str(rd)


def forge(run_dir: str, edit_preds=None, edit_manifest=None, edit_summary=None) -> None:
    """Tamper with a run but keep every hash consistent, so only the guard under test can catch it."""
    rd = Path(run_dir)
    pf, sf, mf = rd / "predictions.jsonl", rd / "summary.json", rd / "manifest.json"
    m, s = json.loads(mf.read_text()), json.loads(sf.read_text())
    if edit_preds is not None:
        preds = read_lines(pf)
        preds = edit_preds(preds) or preds
        pf.write_bytes(CAL.predictions_bytes(preds))
        m["config"]["predictions_sha256"] = s["predictions_sha256"] = sha(pf)
    if edit_summary is not None:
        edit_summary(s)
    sf.write_text(json.dumps(s, indent=2, sort_keys=True))
    m["harness_summary"]["sha256"] = sha(sf)
    if edit_manifest is not None:
        edit_manifest(m)
    mf.write_text(json.dumps(m, indent=2, sort_keys=True))


class Base(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.root = Path(self._td.name)
        self.recs, self.latent = toy_val()
        self.val = write_jsonl(self.root / "split" / "tier1" / "val.jsonl", self.recs)
        self.low_ids = {r["id"] for r in self.recs[::10]}  # 12 items below MinOptionMass

    def tearDown(self):
        self._td.cleanup()

    def reported(self, rid: str, sharpen: float) -> float:
        return _sigmoid(sharpen * _logit(self.latent[rid]))

    def llm_run(self, name="llm-a", sharpen=3.0, model_id="toy-llm", technique="prompting-zeroshot", seed=0,
                raw_letters=False, low=True, recs=None, val=None, **kw) -> str:
        recs = recs or self.recs
        preds = [llm_pred(r, self.reported(r["id"], sharpen), model_id, technique, seed,
                          mass=0.3 if low and r["id"] in self.low_ids else 0.9, raw_letters=raw_letters)
                 for r in recs]
        return make_run(self.root, name, val or self.val, preds, **kw)

    def calibrate(self, runs, out="cal", val=None):
        return CAL.run(runs, val or self.val, str(self.root / out))

    def refused(self, runs, out="cal", val=None, contains=None) -> str:
        with self.assertRaises(CAL.Refused) as cm:
            self.calibrate(runs, out, val)
        self.assertFalse((self.root / out).exists(), "a refusal must write nothing")
        msg = str(cm.exception)
        if contains is not None:
            self.assertIn(contains, msg)
        return msg

    def raw_p(self, run_dir: str) -> tuple[list[float], list[int], list[str], list[str]]:
        """Independent recomputation of the calibration inputs, in val-file order."""
        order = {r["id"]: i for i, r in enumerate(self.recs)}
        preds = sorted(read_lines(Path(run_dir) / "predictions.jsonl"), key=lambda p: order[p["item_id"]])
        by = {r["id"]: r for r in self.recs}
        p, y, sc, ids = [], [], [], []
        for pr in preds:
            r = by[pr["item_id"]]
            prob = H._prob(pr, r["undirected"])
            p.append(0.5 if prob.low_mass or not prob.defined else pr["p_confirm"] / (pr["p_confirm"] + pr["p_reject"]))
            y.append(int(r["label"] == "causal" or r.get("label_reverse") == "causal"))
            sc.append(r["scenario"])
            ids.append(pr["item_id"])
        return p, y, sc, ids


class Calibration(Base):
    def test_overconfident_model_gets_T_above_one_and_lower_brier(self):
        table = self.calibrate([self.llm_run()])
        (row,) = table["rows"]
        for k in ("T_0", "T_1", "T_all"):
            self.assertGreater(row[k], 1.5, k)
        self.assertLess(row["after"]["brier"], row["before"]["brier"])
        self.assertEqual(row["n"], 120)
        self.assertEqual(sum(row["folds"]["n_items"]), 120)
        self.assertEqual(row["folds"]["n_scenarios"], [3, 3])
        bc = row["after"]["ece_bias_corrected"]
        self.assertEqual((bc["n_boot"], bc["seed"], bc["cluster"]), (CAL.ECE_N_BOOT, CAL.ECE_SEED, "scenario"))
        # pinned (synthetic fixture, seed 0, 2000 resamples): a changed seed or estimator moves these
        self.assertAlmostEqual(row["before"]["ece_bias_corrected"]["value"], PIN_BEFORE_BC, places=12)
        self.assertAlmostEqual(bc["value"], PIN_AFTER_BC, places=12)

    def test_underconfident_model_gets_T_below_one(self):
        (row,) = self.calibrate([self.llm_run(sharpen=0.4)])["rows"]
        self.assertLess(row["T_all"], 1.0)
        self.assertLess(row["after"]["brier"], row["before"]["brier"])

    def test_temperatures_match_metrics_on_independent_inputs(self):
        rd = self.llm_run()
        (row,) = self.calibrate([rd])["rows"]
        p, y, sc, _ = self.raw_p(rd)
        cf = M.crossfit_temperature(p, y, sc)
        self.assertEqual((row["T_0"], row["T_1"]), cf.temperatures)
        self.assertEqual(row["T_all"], M.fit_temperature(p, y))
        self.assertEqual(row["before"]["brier"], M.brier(p, y))
        self.assertEqual(row["after"]["brier"], M.brier(cf.q, y))
        for k, pp in (("before", p), ("after", cf.q)):
            self.assertEqual(row[k]["ece_bias_corrected"]["value"], M.ece_bias_corrected(pp, y, sc, 2000, 0).value)
            self.assertNotEqual(row[k]["ece_bias_corrected"]["value"],
                                M.ece_bias_corrected(pp, y, sc, 2000, 1).value)

    def test_marker_and_raw_letters(self):
        rd = self.llm_run()
        (row,) = self.calibrate([rd])["rows"]
        out = read_lines(self.root / "cal" / row["calibrated"]["dir"] / "predictions.jsonl")
        src = {x["item_id"]: x for x in read_lines(Path(rd) / "predictions.jsonl")}
        p, y, sc, ids = self.raw_p(rd)
        fold = dict(zip(ids, M.crossfit_temperature(p, y, sc).fold))
        temps = (row["T_0"], row["T_1"])
        for o in out:
            mk = o["calibrated"]
            self.assertEqual(mk["method"], "crossfit")
            self.assertEqual(mk["fold"], fold[o["item_id"]])
            self.assertEqual(mk["T"], temps[1 - mk["fold"]])
            self.assertEqual((mk["source_run_id"], mk["source_technique"]), ("llm-a", "prompting-zeroshot"))
            self.assertEqual((o["p_confirm_raw"], o["p_reject_raw"]),
                             (src[o["item_id"]]["p_confirm"], src[o["item_id"]]["p_reject"]))

    def test_harness_refuses_calibrated_ladder_record(self):
        rd = self.llm_run()
        (row,) = self.calibrate([rd])["rows"]
        out = read_lines(self.root / "cal" / row["calibrated"]["dir"] / "predictions.jsonl")
        ds = H.load_dataset([self.val])
        H.evaluate(ds, out)  # tier-1 scoring of calibrated records is what they are for
        lad = dict(out[0], ladder_action="reject", tier_reached=1)
        with self.assertRaises(H.DataError) as cm:
            H.evaluate(ds, [lad])
        self.assertIn("cannot be scored as a ladder record", str(cm.exception))
        raw = dict(read_lines(Path(rd) / "predictions.jsonl")[0], ladder_action="reject", tier_reached=1)
        H.evaluate(ds, [raw])  # a raw ladder record is still scored

    def test_before_brier_equals_harness_summary(self):
        rd = self.llm_run()
        (row,) = self.calibrate([rd])["rows"]
        t1 = json.loads((Path(rd) / "summary.json").read_text())["groups"][0]["tier1"]
        self.assertEqual(row["before"]["brier"], t1["brier"])
        self.assertEqual(row["before"]["ece_15_equal_mass"], t1["ece_15_equal_mass"])
        self.assertEqual(row["n_below_min_mass"], t1["n_low_option_mass"])

    def test_before_brier_matches_summary_in_any_file_order(self):
        rd = self.llm_run()
        forge(rd, edit_preds=lambda ps: list(reversed(ps)))
        assert H.main(["--dataset", self.val, "--predictions", str(Path(rd) / "predictions.jsonl"), "--out",
                       str(self.root / "s.json")]) == 0
        t1 = json.loads((self.root / "s.json").read_text())["groups"][0]["tier1"]
        (row,) = self.calibrate([rd])["rows"]
        self.assertAlmostEqual(row["before"]["brier"], t1["brier"], delta=1e-15)

    def test_results_path(self):
        rd = self.llm_run()
        res = self.root / "results" / "stage1" / "calibrated.json"
        table = CAL.run([rd], self.val, str(self.root / "cal"), results=str(res))
        self.assertEqual(json.loads(res.read_text())["rows"], table["rows"])
        self.assertFalse((self.root / "cal" / "calibrated.json").exists())
        self.assertEqual(sorted(p.name for p in res.parent.iterdir()), ["calibrated.json"])

    def test_results_cli_flag(self):
        rd = self.llm_run()
        res = self.root / "r" / "calibrated.json"
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(CAL.main(["--val", self.val, "--run", rd, "--out", str(self.root / "c"),
                                       "--results", str(res)]), 0)
        self.assertTrue(res.is_file())

    def test_min_option_mass_items_stay_half(self):
        rd = self.llm_run()
        table = self.calibrate([rd])
        (row,) = table["rows"]
        self.assertEqual(row["n_below_min_mass"], len(self.low_ids))
        self.assertEqual(row["n_undefined"], 0)
        out = read_lines(self.root / "cal" / row["calibrated"]["dir"] / "predictions.jsonl")
        _, items = H.evaluate(H.load_dataset([self.val]), out)
        src = {x["item_id"]: x for x in read_lines(Path(rd) / "predictions.jsonl")}
        outs = {o["item_id"]: o for o in out}
        for it in items:
            if it["item_id"] in self.low_ids:
                self.assertEqual(it["p_causal"], 0.5)
                self.assertTrue(it["low_mass"])
                self.assertFalse(it["correct"])
                o, s0 = outs[it["item_id"]], src[it["item_id"]]
                self.assertEqual((o["p_confirm"], o["p_reject"]), (s0["p_confirm"], s0["p_reject"]))  # untouched
                self.assertEqual(it["p_causal_raw"], H._prob(s0, False).p_causal)
        # They do not move the temperature: the same run without them fits the same T_all.
        p, y, _, ids = self.raw_p(rd)
        keep = [i for i, rid in enumerate(ids) if rid not in self.low_ids]
        self.assertAlmostEqual(M.fit_temperature([p[i] for i in keep], [y[i] for i in keep]), row["T_all"],
                               places=5)

    def _check_rescore(self, rd):
        table = self.calibrate([rd])
        (row,) = table["rows"]
        cdir = self.root / "cal" / row["calibrated"]["dir"]
        out = read_lines(cdir / "predictions.jsonl")
        p, y, sc, ids = self.raw_p(rd)
        q = dict(zip(ids, M.crossfit_temperature(p, y, sc).q))
        _, items = H.evaluate(H.load_dataset([self.val]), out)
        self.assertEqual(len(items), 120)
        self.assertLessEqual(max(abs(it["p_causal"] - q[it["item_id"]]) for it in items), 1e-12)
        summary = json.loads((cdir / "summary.json").read_text())
        self.assertAlmostEqual(summary["groups"][0]["tier1"]["brier"], row["after"]["brier"], places=12)
        src = {x["item_id"]: x for x in read_lines(Path(rd) / "predictions.jsonl")}
        for o in out:
            s = src[o["item_id"]]
            self.assertEqual(o["technique"], s["technique"] + "-temperature")
            for k in ("p_defer", "option_mass", "orientation_mass", "orientation", "model_id", "seed", "tier"):
                self.assertEqual(o.get(k), s.get(k), k)
            self.assertAlmostEqual(o["p_confirm"] + o["p_reject"], s["p_confirm"] + s["p_reject"], places=14)
        return table, cdir

    def test_harness_rescore_equals_q_actions_form(self):
        _, cdir = self._check_rescore(self.llm_run())
        m = json.loads((cdir / "manifest.json").read_text())
        self.assertEqual(m["technique"], "prompting-zeroshot-temperature")
        self.assertEqual(m["tier"], 1)
        self.assertEqual([d["sha256"] for d in m["datasets"]], [sha(self.val)])
        self.assertEqual(m["config"]["source"]["predictions_sha256"],
                         sha(self.root / "runs" / "llm-a" / "predictions.jsonl"))
        self.assertEqual(m["config"]["source"]["manifest_sha256"],
                         sha(self.root / "runs" / "llm-a" / "manifest.json"))
        T.bind_summary(m, json.loads((cdir / "summary.json").read_text()), cdir / "predictions.jsonl")

    def test_harness_rescore_equals_q_raw_letters(self):
        self._check_rescore(self.llm_run(raw_letters=True))

    def test_calibrated_output_cannot_be_calibrated_again(self):
        table = self.calibrate([self.llm_run()])
        cdir = str(self.root / "cal" / table["rows"][0]["calibrated"]["dir"])
        self.refused([cdir], out="cal2", contains="not a raw run")

    def test_deterministic(self):
        rd = self.llm_run()
        rd2 = self.llm_run(name="llm-b", seed=1)
        self.calibrate([rd, rd2], out="one")
        self.calibrate([rd2, rd], out="two")
        a, b = self.root / "one", self.root / "two"
        self.assertEqual((a / "calibrated.json").read_bytes(), (b / "calibrated.json").read_bytes())
        for d in ("llm-a-calibrated", "llm-b-calibrated"):
            self.assertEqual((a / d / "predictions.jsonl").read_bytes(), (b / d / "predictions.jsonl").read_bytes())
        self.assertNotIn(str(a), (a / "calibrated.json").read_text())

    def test_prediction_file_order_does_not_matter(self):
        rd = self.llm_run()
        rd2 = self.llm_run(name="llm-b")
        forge(rd2, edit_preds=lambda ps: list(reversed(ps)), edit_manifest=lambda m: m.update(model_id="toy-llm-b"))
        forge(rd2, edit_preds=lambda ps: [dict(p, model_id="toy-llm-b") for p in ps])
        a, b = self.calibrate([rd, rd2])["rows"]
        for k in ("T_0", "T_1", "T_all", "before", "after"):
            self.assertEqual(a[k], b[k], k)

    def test_seeds_are_separate_rows(self):
        table = self.calibrate([self.llm_run(seed=0), self.llm_run(name="llm-b", seed=1, sharpen=2.0)])
        self.assertEqual([(r["model_id"], r["seed"]) for r in table["rows"]], [("toy-llm", 0), ("toy-llm", 1)])
        self.assertNotEqual(table["rows"][0]["T_all"], table["rows"][1]["T_all"])
        self.assertEqual(json.loads((self.root / "cal" / "calibrated.json").read_text())["rows"], table["rows"])

    def test_cli_runs_file(self):
        rd = self.llm_run()
        rf = self.root / "runs.txt"
        rf.write_text(f"# tier-1 runs\n\n{rd}\n")
        with contextlib.redirect_stdout(io.StringIO()) as so:
            self.assertEqual(CAL.main(["--val", self.val, "--runs-file", str(rf), "--out", str(self.root / "c")]), 0)
        self.assertIn("T_all", so.getvalue())
        self.assertTrue((self.root / "c" / "calibrated.json").is_file())

    def test_cli_refusal_exits_2_without_output(self):
        rd = self.llm_run()
        with contextlib.redirect_stderr(io.StringIO()) as se:
            rc = CAL.main(["--val", self.val, "--run", rd, "--run", rd, "--out", str(self.root / "c")])
        self.assertEqual(rc, 2)
        self.assertIn("calibrate:", se.getvalue())
        self.assertFalse((self.root / "c").exists())


class ApplyTAll(unittest.TestCase):
    def setUp(self):
        self.recs = [
            {"item_id": "a", "model_id": "m", "seed": 0, "technique": "classical-raw", "tier": 1, "p_causal": 0.8},
            {"item_id": "b", "model_id": "m", "seed": 0, "technique": "t", "p_confirm": 0.6, "p_reject": 0.3,
             "p_defer": 0.1, "option_mass": 0.9, "orientation": {"x": 0.7, "y": 0.2, "unclear": 0.1}},
            {"item_id": "c", "model_id": "m", "seed": 0, "technique": "t", "p_confirm": 0.5, "p_reject": 0.2,
             "p_defer": 0.1},  # raw letters, mass 0.8
            {"item_id": "d", "model_id": "m", "seed": 0, "technique": "t", "p_confirm": 0.6, "p_reject": 0.2,
             "p_defer": 0.2, "option_mass": 0.3},  # below MinOptionMass
            {"item_id": "e", "model_id": "m", "seed": 0, "technique": "t", "p_confirm": 0.0, "p_reject": 0.0,
             "p_defer": 1.0, "option_mass": 0.9},  # undefined
            {"item_id": "f", "model_id": "m", "seed": 0, "technique": "t", "p_confirm": 0.45, "p_reject": 0.15,
             "p_defer": 0.0, "orientation_mass": 0.4},  # raw letters 0.6; undirected: min(0.6, 0.4) < 0.5
        ]

    UND = {"a": False, "b": True, "c": False, "d": False, "e": False, "f": True}

    def harness_p(self, rec, undirected=False) -> float:
        return H.scored_p_causal(H._prob(rec, undirected))

    def test_rescaled_and_mapped(self):
        before = copy.deepcopy(self.recs)
        t = 2.5
        out = CAL.apply_T_all(self.recs, t, self.UND)
        self.assertEqual(self.recs, before, "apply_T_all must not mutate its input")
        expect = {"a": 0.8, "b": 0.6 / 0.9, "c": 0.5 / 0.7}
        for o in out:
            self.assertEqual(o["technique"], dict((r["item_id"], r["technique"]) for r in before)[o["item_id"]]
                             + "-temperature")
            if o["item_id"] in expect:
                want = float(M.apply_temperature([expect[o["item_id"]]], t)[0])
                self.assertAlmostEqual(self.harness_p(o), want, places=12)
                self.assertNotAlmostEqual(want, expect[o["item_id"]], places=3)
        by = {o["item_id"]: o for o in out}
        self.assertEqual(self.harness_p(by["d"]), 0.5)            # below MinOptionMass -> 0.5
        self.assertTrue(H._prob(by["d"], False).low_mass)
        self.assertEqual((by["e"]["p_confirm"], by["e"]["p_reject"]), (0.0, 0.0))  # undefined left as is
        self.assertEqual(self.harness_p(by["f"], True), 0.5)      # orientation mass applied
        self.assertEqual((by["f"]["p_confirm"], by["f"]["p_reject"]), (0.45, 0.15))  # not valid: letters kept
        for o in out:
            self.assertEqual(o["calibrated"], {"method": "T_all", "T": t,
                                               "source_technique": before[0 if o["item_id"] == "a" else 1]["technique"]})
        self.assertEqual(by["a"]["p_causal_raw"], 0.8)
        self.assertEqual((by["b"]["p_confirm_raw"], by["b"]["p_reject_raw"]), (0.6, 0.3))
        self.assertEqual(by["b"]["p_defer"], 0.1)
        self.assertEqual(by["b"]["option_mass"], 0.9)
        self.assertEqual(by["b"]["orientation"], before[1]["orientation"])

    def test_undirected_map_controls_orientation_mass(self):
        f = self.recs[5]
        out_dir = CAL.apply_T_all([f], 2.0, undirected={"f": False})[0]
        self.assertAlmostEqual(self.harness_p(out_dir), float(M.apply_temperature([0.75], 2.0)[0]), places=12)

    def test_p_causal_alongside_letters_is_updated(self):
        r = dict(self.recs[1], p_causal=0.1)
        o = CAL.apply_T_all([r], 3.0, {"b": True})[0]
        self.assertAlmostEqual(o["p_causal"], self.harness_p(o), places=12)

    def test_empty(self):
        self.assertEqual(CAL.apply_T_all([], 2.0, {}), [])

    def test_undirected_is_required(self):
        with self.assertRaises(TypeError):
            CAL.apply_T_all(self.recs, 2.0)  # noqa
        with self.assertRaises(ValueError) as cm:
            CAL.apply_T_all(self.recs, 2.0, {"a": False})
        self.assertIn("undirected has no entry", str(cm.exception))

    def _refused(self, rec, exc=ValueError, contains=""):
        with self.assertRaises(exc) as cm:
            CAL.apply_T_all([rec], 2.0, {rec["item_id"]: False})
        self.assertIn(contains, str(cm.exception))

    def test_refuses_tier2(self):
        self._refused(dict(self.recs[1], tier=2), contains="not a tier-1 prediction")

    def test_refuses_ladder(self):
        self._refused(dict(self.recs[1], ladder_action="confirm"), contains="not a tier-1 prediction")

    def test_refuses_unverified_real(self):
        self._refused(dict(self.recs[1], source="real"), H.HeldOutError, "not been verified")

    def test_refuses_already_calibrated(self):
        once = CAL.apply_T_all([self.recs[1]], 2.0, {"b": True})[0]
        self._refused(once, contains="already calibrated")

    def test_min_option_mass_boundary(self):
        """Raw letters summing to exactly MIN_OPTION_MASS: the un-nudged mapping (q*s, s - q*s) loses an ulp and
        turns the item low-mass; map_q keeps the harness's flags (and P(causal) = q)."""
        r = {"item_id": "z", "model_id": "m", "seed": 0, "technique": "t",
             "p_confirm": 0.22643422175161262, "p_reject": 0.2235657782483874, "p_defer": 0.05}
        q = 0.23904620604884697
        self.assertTrue(H._prob(r, False).valid)
        s = r["p_confirm"] + r["p_reject"]
        self.assertFalse(H._prob(dict(r, p_confirm=q * s, p_reject=s - q * s), False).valid)  # the hazard
        o = CAL.map_q(r, q, False, {"method": "test"})
        prob = H._prob(o, False)
        self.assertTrue(prob.valid)
        self.assertAlmostEqual(prob.p_causal, q, delta=1e-12)


class Guards(Base):
    # -- val file --
    def test_val_test_path_refused(self):
        rd = self.llm_run()
        v = write_jsonl(self.root / "test" / "tier1" / "val.jsonl", self.recs)
        self.refused([rd], val=v, contains="test, held-out or real path")

    def test_val_test_stem_refused(self):
        rd = self.llm_run()
        v = write_jsonl(self.root / "split" / "tier1" / "test.jsonl", self.recs)
        self.refused([rd], val=v, contains="test, held-out or real path")

    def test_val_real_path_refused(self):
        rd = self.llm_run()
        v = write_jsonl(self.root / "realset" / "tier1" / "val.jsonl", self.recs)
        self.refused([rd], val=v, contains="test, held-out or real path")

    def test_val_tier0_refused(self):
        rd = self.llm_run()
        v = write_jsonl(self.root / "split" / "tier0" / "val.jsonl", self.recs)
        self.refused([rd], val=v, contains="tier-0 file")

    def test_val_renamed_refused(self):
        rd = self.llm_run()
        v = write_jsonl(self.root / "split" / "tier1" / "train.jsonl", self.recs)
        self.refused([rd], val=v, contains="is not <split>/tier1/val.jsonl")

    def _bad_val(self, edit, contains):
        rd = self.llm_run()
        recs = copy.deepcopy(self.recs)
        edit(recs[3])
        Path(self.val).write_text("".join(json.dumps(r) + "\n" for r in recs))
        self.refused([rd], contains=contains)

    def test_val_heldout_family_refused(self):
        self._bad_val(lambda r: r.update(family="saturation"), "not a training family")

    def test_val_real_record_refused(self):
        self._bad_val(lambda r: r.update(session="s01-x"), "real-set record")

    def test_val_tier2_record_refused(self):
        self._bad_val(lambda r: r.update(tier=2), "not a tier-1 review record")

    def test_val_explain_record_refused(self):
        self._bad_val(lambda r: r.update(task="explain"), "not a tier-1 review record")

    def test_val_tier0_settled_refused(self):
        self._bad_val(lambda r: r.update(tier0={"settled": True, "action": "confirm"}), "settled by tier 0")

    def test_val_composition_refused(self):
        self._bad_val(lambda r: r.update(label="composition"), "composition candidate")

    def test_val_unlabelled_refused(self):
        self._bad_val(lambda r: r.update(label="unlabelled"), "not a labelled tier-1 record")

    def test_val_duplicate_id_refused(self):
        self._bad_val(lambda r: r.update(id=self.recs[4]["id"]), "repeats an item id")

    # -- run binding --
    def test_different_val_file_refused(self):
        rd = self.llm_run()
        recs = copy.deepcopy(self.recs)
        recs[0]["review_at_seconds"] = 12345
        v2 = write_jsonl(self.root / "other" / "tier1" / "val.jsonl", recs)
        self.refused([rd], val=v2, contains="different val file")

    def test_prediction_hash_mismatch_refused(self):
        rd = self.llm_run()
        pf = Path(rd) / "predictions.jsonl"
        preds = read_lines(pf)
        preds[0]["p_confirm"] = 0.5
        pf.write_bytes(CAL.predictions_bytes(preds))
        self.refused([rd], contains="config.predictions_sha256")

    def test_summary_hash_mismatch_refused(self):
        rd = self.llm_run()
        sf = Path(rd) / "summary.json"
        sf.write_text(sf.read_text() + " ")
        self.refused([rd], contains="harness_summary record")

    def test_summary_of_other_predictions_refused(self):
        rd = self.llm_run()
        forge(rd, edit_summary=lambda s: s.update(predictions_sha256="0" * 64))
        self.refused([rd], contains="another predictions file")

    def test_summary_other_datasets_refused(self):
        rd = self.llm_run()
        forge(rd, edit_summary=lambda s: s.update(dataset_sha256={"/x/val.jsonl": sha(self.val), "/x/y": "1" * 64}))
        self.refused([rd], contains="summary's datasets differ")

    def test_summary_allow_heldout_refused(self):
        rd = self.llm_run()
        forge(rd, edit_summary=lambda s: s.update(allow_heldout=True))
        self.refused([rd], contains="allow_heldout")

    def test_not_tier1_refused(self):
        self.refused([self.llm_run(tier=2)], contains="tier-1 models only")

    def test_failed_run_refused(self):
        rd = self.llm_run()
        forge(rd, edit_manifest=lambda m: m.update(status="failed"))
        self.refused([rd], contains="only finished runs")

    def test_analysis_run_refused(self):
        rd = self.llm_run()
        forge(rd, edit_manifest=lambda m: m.update(analysis_run=True, selected_configs={"x": 1}))
        self.refused([rd], contains="an analysis run")

    def test_invalid_manifest_refused(self):
        rd = self.llm_run()
        forge(rd, edit_manifest=lambda m: m.pop("seed"))
        self.refused([rd], contains="not a valid track manifest")

    def test_heldout_manifest_dataset_refused(self):
        rd = self.llm_run()
        t = write_jsonl(self.root / "split" / "tier1" / "test.jsonl", self.recs[:3])
        forge(rd, edit_manifest=lambda m: m["datasets"].insert(0, {"path": t, "sha256": sha(t)}))
        self.refused([rd], contains="datasets include test, held-out or real paths")

    def test_run_dir_under_test_refused(self):
        rd = Path(self.llm_run())
        moved = self.root / "test" / rd.name
        moved.parent.mkdir()
        shutil.move(str(rd), str(moved))
        self.refused([str(moved)], contains="validation predictions only")

    def test_temperature_technique_refused(self):
        self.refused([self.llm_run(technique="classical-temperature")], contains="names 'temperature'")

    def test_platt_technique_refused(self):
        self.refused([self.llm_run(technique="classical-platt-exploratory")], contains="names 'platt'")

    def test_calibration_method_refused(self):
        self.refused([self.llm_run(calibration={"method": "metrics.crossfit_temperature on val"})],
                     contains="config.calibration says")

    def test_missing_calibration_field_refused(self):
        self.refused([self.llm_run(calibration=None)], contains="config.calibration is missing")

    def test_classical_dict_calibration_none_is_raw(self):
        (row,) = self.calibrate([self.llm_run(calibration={"method": "none (raw model probabilities)"})])["rows"]
        self.assertGreater(row["T_all"], 1.0)

    def test_tier2_prediction_refused(self):
        rd = self.llm_run()
        forge(rd, edit_preds=lambda ps: ps[2].update(tier=2))
        self.refused([rd], contains="not a tier-1 prediction")

    def test_ladder_prediction_refused(self):
        rd = self.llm_run()
        forge(rd, edit_preds=lambda ps: ps[2].update(ladder_action="confirm"))
        self.refused([rd], contains="not a tier-1 prediction")

    def test_real_prediction_refused(self):
        rd = self.llm_run()
        forge(rd, edit_preds=lambda ps: ps[2].update(source="real"))
        self.refused([rd], contains="real-set prediction")

    def test_prediction_model_mismatch_refused(self):
        rd = self.llm_run()
        forge(rd, edit_preds=lambda ps: ps[2].update(model_id="other"))
        self.refused([rd], contains="differs from the manifest's")

    def test_prediction_twice_refused(self):
        rd = self.llm_run()
        forge(rd, edit_preds=lambda ps: ps.append(dict(ps[0])))
        self.refused([rd], contains="predicted twice")

    def test_missing_item_refused(self):
        rd = self.llm_run()
        forge(rd, edit_preds=lambda ps: ps[:-1])
        self.refused([rd], contains="differ from the val items")

    # -- invocation --
    def test_existing_out_refused(self):
        rd = self.llm_run()
        (self.root / "cal").mkdir()
        (self.root / "cal" / "keep.txt").write_text("x")
        with self.assertRaises(CAL.Refused) as cm:
            self.calibrate([rd])
        self.assertIn("exists", str(cm.exception))
        self.assertEqual([p.name for p in (self.root / "cal").iterdir()], ["keep.txt"])

    def test_existing_results_refused(self):
        rd = self.llm_run()
        res = self.root / "results" / "calibrated.json"
        res.parent.mkdir()
        res.write_text("keep")
        with self.assertRaises(CAL.Refused) as cm:
            CAL.run([rd], self.val, str(self.root / "cal"), results=str(res))
        self.assertIn("choose another --results", str(cm.exception))
        self.assertEqual(res.read_text(), "keep")
        self.assertFalse((self.root / "cal").exists())

    def _fail_results_replace(self, res):
        real = os.replace

        def replace(src, dst):
            if Path(dst) == res:
                raise OSError("disk full")
            return real(src, dst)
        return mock.patch.object(CAL.os, "replace", replace)

    def test_results_failure_leaves_nothing(self):
        rd = self.llm_run()
        res = self.root / "results" / "calibrated.json"
        with self._fail_results_replace(res):
            with self.assertRaises(CAL.Refused) as cm:
                CAL.run([rd], self.val, str(self.root / "cal"), results=str(res))
        self.assertIn("nothing kept", str(cm.exception))
        self.assertFalse(res.exists())
        self.assertFalse((self.root / "results").exists(), "a parent directory it created must be removed")
        self.assertFalse((self.root / "cal").exists())

    def test_results_failure_keeps_existing_parent(self):
        rd = self.llm_run()
        (self.root / "results").mkdir()
        (self.root / "results" / "other.txt").write_text("x")
        res = self.root / "results" / "stage1" / "calibrated.json"
        with self._fail_results_replace(res):
            with self.assertRaises(CAL.Refused):
                CAL.run([rd], self.val, str(self.root / "cal"), results=str(res))
        self.assertEqual(sorted(p.name for p in (self.root / "results").iterdir()), ["other.txt"])

    def test_calibrated_source_record_refused(self):
        rd = self.llm_run()
        forge(rd, edit_preds=lambda ps: ps[2].update(calibrated={"method": "x"}))
        self.refused([rd], contains="a calibrated record")

    def test_no_runs_refused(self):
        self.refused([], contains="no run directories")

    def test_same_dir_twice_refused(self):
        rd = self.llm_run()
        self.refused([rd, rd], contains="run directory is listed twice")

    def test_same_run_id_twice_refused(self):
        rd = self.llm_run()
        copy_dir = self.root / "elsewhere" / "llm-a"
        shutil.copytree(rd, copy_dir)
        self.refused([rd, str(copy_dir)], contains="listed twice: run_id")

    def test_same_model_seed_twice_refused(self):
        rd = self.llm_run()
        copy_dir = self.root / "elsewhere" / "llm-a2"
        shutil.copytree(rd, copy_dir)
        forge(str(copy_dir), edit_manifest=lambda m: m.update(run_id="llm-a2"))
        self.refused([rd, str(copy_dir)], contains="listed twice: (model_id, technique, seed)")

    def test_degenerate_fold_refused(self):
        preds = [llm_pred(r, 0.5, "flat", "prompting-zeroshot", 0) for r in self.recs]
        rd = make_run(self.root, "flat", self.val, preds)
        self.refused([rd], contains="run flat (")
        self.refused([rd], contains="calibration refused")

    def test_one_bad_run_refuses_all(self):
        good = self.llm_run()
        bad = self.llm_run(name="llm-b", seed=1, tier=2)
        self.refused([good, bad], contains="tier-1 models only")

    def test_mapped_q_mismatch_refused(self):
        rd = self.llm_run()
        real_map = CAL.map_q

        def off(pred, q, *a):
            out = real_map(pred, q, *a)
            out["p_confirm"] = out["p_confirm"] * (1 + 1e-6)
            return out
        with mock.patch.object(CAL, "map_q", off):
            self.refused([rd], contains="differs from q")

    def test_mapped_brier_mismatch_refused(self):
        rd = self.llm_run()
        real = CAL.calibrate_run

        def shifted(run, val_by_id, ds):
            cal = real(run, val_by_id, ds)
            cal["after"] = dict(cal["after"], brier=cal["after"]["brier"] + 1e-6)
            return cal
        with mock.patch.object(CAL, "calibrate_run", shifted):
            self.refused([rd], contains="differs from the after-Brier")

    def test_harness_group_count_checked(self):
        rd = self.llm_run()
        real = H.evaluate

        def short(ds, preds, *a, **k):  # short only on the calibrated (mapped) predictions
            if preds[0]["technique"].endswith("-temperature"):
                preds = preds[:-1]
            return real(ds, preds, *a, **k)
        with mock.patch.object(H, "evaluate", short):
            self.refused([rd], contains="expected 120")

    def test_harness_source_rows_checked(self):
        rd = self.llm_run()
        real = H.evaluate

        def short(ds, preds, *a, **k):  # short only on the source predictions
            if not preds[0]["technique"].endswith("-temperature"):
                preds = preds[:-1]
            return real(ds, preds, *a, **k)
        with mock.patch.object(H, "evaluate", short):
            self.refused([rd], contains="did not score every prediction")

    def test_harness_source_kind_checked(self):
        rd = self.llm_run()
        real = H.evaluate

        def ladder(ds, preds, *a, **k):
            summary, items = real(ds, preds, *a, **k)
            if not preds[0]["technique"].endswith("-temperature"):
                items[0] = dict(items[0], kind="ladder")
            return summary, items
        with mock.patch.object(H, "evaluate", ladder):
            self.refused([rd], contains="as tier 1")

    def test_harness_refusal_of_source_names_run(self):
        rd = self.llm_run()
        forge(rd, edit_preds=lambda ps: ps[0].update(p_confirm=-1.0))
        self.refused([rd], contains="run llm-a (")

    def test_val_changed_while_read_refused(self):
        rd = self.llm_run()
        real = T.create_manifest

        def changed(**kw):
            m = real(**kw)
            m["datasets"][0]["sha256"] = "f" * 64
            return m
        with mock.patch.object(T, "create_manifest", changed):
            self.refused([rd], contains="changed while it was read")

    def test_empty_val_refused(self):
        rd = self.llm_run()
        Path(self.val).write_text("\n")
        self.refused([rd], contains="holds no records")

    def test_write_failure_leaves_nothing(self):
        rd = self.llm_run()
        with mock.patch.object(T, "write_manifest", side_effect=OSError("disk full")):
            self.refused([rd], contains="nothing kept")

    def test_write_failure_with_external_results_leaves_nothing(self):
        rd = self.llm_run()
        res = self.root / "calibrated.json"  # parent exists: only the --out cleanup can remove --out
        with mock.patch.object(T, "write_manifest", side_effect=OSError("disk full")):
            with self.assertRaises(CAL.Refused):
                CAL.run([rd], self.val, str(self.root / "cal"), results=str(res))
        self.assertFalse((self.root / "cal").exists())
        self.assertFalse(res.exists())

    def test_harness_refusal_while_writing_leaves_nothing(self):
        rd = self.llm_run()
        with mock.patch.object(H, "main", return_value=2):
            self.refused([rd], contains="harness refused")


def _classical():
    train_dir = str(CAL.STUDY / "train")
    if train_dir not in sys.path:
        sys.path.insert(0, train_dir)
    try:
        import classical as C
        import test_classical as TC
    except ImportError as e:  # scikit-learn missing in this venv
        return None, None, str(e)
    return C, TC, None


C_MOD, TC_MOD, C_SKIP = _classical()


@unittest.skipIf(C_MOD is None, f"train/classical.py unavailable here: {C_SKIP}")
class ClassicalConsistency(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.root = Path(self._td.name)
        self.train, self.val = TC_MOD.toy_split(self.root)
        self.index = C_MOD.run(self.train, self.val, str(self.root / "classical"), seed=0, models=("lr",))
        self.runs = {r["technique"]: r for r in self.index["runs"]}

    def tearDown(self):
        self._td.cleanup()

    def test_temperatures_equal_classical(self):
        raw = self.runs[C_MOD.TECH_RAW]
        table = CAL.run([raw["dir"]], self.val, str(self.root / "cal"))
        (row,) = table["rows"]
        for k in ("T_0", "T_1", "T_all"):
            self.assertAlmostEqual(row[k], raw["calibration"][k], delta=1e-12, msg=k)
        self.assertEqual(row["n_below_min_mass"], 0)
        out = read_lines(self.root / "cal" / row["calibrated"]["dir"] / "predictions.jsonl")
        temp = {p["item_id"]: p for p in read_lines(Path(self.runs[C_MOD.TECH_TEMP]["dir"]) / "predictions.jsonl")}
        self.assertEqual(len(out), len(temp))
        for o in out:
            self.assertAlmostEqual(o["p_causal"], temp[o["item_id"]]["p_causal"], delta=1e-12)
            self.assertEqual(o.get("orientation"), temp[o["item_id"]].get("orientation"))
            self.assertEqual(o["technique"], "classical-raw-temperature")
        g = json.loads((Path(self.runs[C_MOD.TECH_TEMP]["dir"]) / "summary.json").read_text())["groups"][0]
        self.assertAlmostEqual(row["after"]["brier"], g["tier1"]["brier"], delta=1e-12)

    def test_classical_temperature_run_refused(self):
        with self.assertRaises(CAL.Refused) as cm:
            CAL.run([self.runs[C_MOD.TECH_TEMP]["dir"]], self.val, str(self.root / "cal"))
        self.assertIn("not a raw run", str(cm.exception))
        self.assertFalse((self.root / "cal").exists())


if __name__ == "__main__":
    unittest.main()
