"""Tests for eval/analysis_run.py (P-07a, plan Task 1.10) on a tiny synthetic study only.

    ladder-study/.venv/bin/python -m unittest discover -s ladder-study/eval -p 'test_analysis_run.py'

Every fixture is built here, in a temporary directory: held-out simulated tier-1/tier-2 test files, a
``--hidden-exact-p 0`` sensitivity set, real candidates (tagged real, session ``s01-``) with their tier-2 review
tasks and one Explain item, a toy STUDY.lock pinning all six files (patched in as the harness's lock), validation
runs written the way train/prompting.py and train/score_checkpoint.py write them (predictions, a bound harness
summary, a track manifest), a calibrated.json, an audit.score result and an analysis-run manifest. Tier-2 items are
gated with ``FakeGate``. Two tier-1 LLM configurations (SFT, 5 seeds; zero-shot prompting, 1 seed) and the GBT
reference (1 seed), and tier-2 GRPO and answer-only distillation (5 seeds each).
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
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import analysis_run as AR  # noqa: E402
import gate as G  # noqa: E402
import gate1 as G1  # noqa: E402
import harness as H  # noqa: E402
import track as T  # noqa: E402

sys.path.insert(0, str(HERE.parent / "gen"))
import tier2_tasks as T2  # noqa: E402

REPO = AR.STUDY.parent
FAMILIES = ("saturation", "twin")
STRATA = ("pod_node_same", "pod_pod_same", "node_node", "pod_node_cross", "identity")
SEEDS5 = [0, 1, 2, 3, 4]
COMPARATOR = "distill-answer"


def _u(*key) -> float:
    """A deterministic uniform number in [0, 1) from a key."""
    return int(hashlib.sha256(repr(key).encode()).hexdigest()[:12], 16) / 16 ** 12


def _sig(z: float) -> float:
    return 1 / (1 + math.exp(-z))


def write_jsonl(path: Path, recs: list) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"".join(json.dumps(r, sort_keys=True).encode() + b"\n" for r in recs))
    return str(path)


def sha(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def t1rec(prefix: str, family: str, s: int, j: int, real: bool = False, settled: bool = False) -> dict:
    scen = f"s01-rpi4" if real else f"{prefix}{family}-{s:02d}"
    cid = f"{prefix}c{s}-{j}"
    label = "causal" if _u(prefix, family, s, j) < 0.4 else ("confounded" if j % 2 else "spurious")
    rec = {"id": f"{scen}/{cid}", "candidate_id": cid, "scenario": scen, "family": "real" if real else family,
           "seed": 1000 + s, "from": f"cpu@pod:{cid}", "to": f"node.cpu.{j}", "undirected": False, "label": label,
           "tier0": {"settled": settled, **({"rule": "composition", "action": "confirm"} if settled else {})},
           "stratum": "linear_causal", "h1_stratum": STRATA[(s + j) % len(STRATA)], "snapshot_id": f"{scen}-snap{s}",
           "rendering": f"Review {cid}"}
    if real:
        rec.update(source="real", session="s01-rpi4", config=f"cfg{s % 2}")
    return rec


def explain_rec(anchor: dict) -> dict:
    task = {k: anchor[k] for k in T2.ANCHOR_FIELDS if k in anchor}
    task.update(id=f"{anchor['snapshot_id']}/explain/property_value", anchor_id=anchor["id"], tier=2, task="explain",
                registry="explain", template="property_value", question=f"value of {anchor['from']}?",
                answer_type="number", explain_truth=0.5, explain_tolerance=1e-3,
                gate_require=[{"kind": "property", "id": anchor["from"]}])
    return task


def tier1_pred(rec: dict, model: str, technique: str, seed: int, quality: float, classical: bool) -> dict:
    y = rec["label"] == "causal"
    z = (1 if y else -1) * quality + (_u(model, seed, rec["id"]) - 0.5) * 3.0
    p = _sig(z)
    out = {"item_id": rec["id"], "model_id": model, "technique": technique, "seed": seed}
    if classical:
        out["p_causal"] = p
    else:
        out.update(p_confirm=0.9 * p, p_reject=0.9 * (1 - p), p_defer=0.1)
    return out


def tier2_pred(rec: dict, model: str, technique: str, seed: int, acc: float, grounded: float) -> dict:
    ok = _u("acc", model, seed, rec["id"]) < acc
    g = _u("gnd", model, seed, rec["id"]) < grounded
    cites = [{"kind": "property", "id": rec["from"], "value": 0.5}]
    if rec.get("task") == "explain":
        ans = {"answer": "x", "value": 0.5 if ok else 1.5, "citations": cites, "grounded": g}
    else:
        causal = rec["label"] == "causal"
        action = ("confirm" if causal else "reject") if ok else ("reject" if causal else "confirm")
        ans = {"analysis": "a", "suggested_action": action, "citations": cites, "grounded": g}
    return {"item_id": rec["id"], "model_id": model, "technique": technique, "seed": seed, "answer": ans,
            "transcript": []}


# The configurations: (tier, technique, model_class, seeds, quality on sim test, quality on real)
CONFIGS = {
    "t1-gbt": (1, "classical-raw", "classical", [0], 1.5, 1.4),
    "t1-sft": (1, "sft", "llm", SEEDS5, 2.5, 2.2),
    "t1-zeroshot": (1, "prompting-zeroshot", "llm", [0], 0.6, 0.5),
    "t2-grpo": (2, "grpo", "llm", SEEDS5, 0.85, 0.8),
    "t2-distill": (2, "distill-answer", "llm", SEEDS5, 0.55, 0.5),
}


class Study:
    """The synthetic study on disk; ``build()`` writes everything, ``spec`` and paths are editable before a run."""

    def __init__(self, root: Path):
        self.root = root
        self.gate = G.FakeGate()

    # -- datasets --
    def build(self):
        r = self.root
        self.sim1 = [t1rec("p", f, s, j) for f in FAMILIES for s in range(4) for j in range(5)]
        self.sens1 = [t1rec("k", f, s, j) for f in FAMILIES for s in range(4) for j in range(5)]
        self.real1 = [t1rec("r", "real", s, j, real=True, settled=(j == 4 and s == 0)) for s in range(6)
                      for j in range(5)]
        self.sim2 = [T2.review_task(x) for x in self.sim1[::2]] + [explain_rec(x) for x in self.sim1[::10]]
        self.sens2 = [T2.review_task(x) for x in self.sens1[::2]] + [explain_rec(x) for x in self.sens1[::10]]
        self.real2 = [T2.review_task(x) for x in self.real1 if not x["tier0"]["settled"]] + [explain_rec(self.real1[1])]
        self.paths = {
            ("test_sim", 1): write_jsonl(r / "sim" / "tier1" / "test.jsonl", self.sim1),
            ("test_sim", 2): write_jsonl(r / "sim" / "tier2" / "test.jsonl", self.sim2),
            ("sensitivity", 1): write_jsonl(r / "sens" / "tier1" / "test.jsonl", self.sens1),
            ("sensitivity", 2): write_jsonl(r / "sens" / "tier2" / "test.jsonl", self.sens2),
            ("real", 1): write_jsonl(r / "data" / "real" / "candidates.jsonl", self.real1),
            ("real", 2): write_jsonl(r / "data" / "real-tier2.jsonl", self.real2),
        }
        for d, recs in (("sim/snapshots", self.sim2), ("sens/snapshots", self.sens2),
                        ("data/real/snapshots", self.real2)):
            (r / d).mkdir(parents=True, exist_ok=True)
            for x in recs:
                (r / d / f"{x['snapshot_id']}.json").write_text("{}")
        self.write_lock()
        self.val1 = [t1rec("v", "linear", s, j) for s in range(4) for j in range(5)]
        self.val2 = [T2.review_task(x) for x in self.val1[::2]]
        self.val1_path = write_jsonl(r / "split" / "tier1" / "val.jsonl", self.val1)
        self.val2_path = write_jsonl(r / "split" / "tier2" / "val.jsonl", self.val2)
        self.build_runs()
        self.build_predictions()
        self.write_calibration()
        self.write_audit()
        self.write_manifest()
        self.write_spec()
        return self

    def write_lock(self, **override):
        lines = [f"{AR.LOCK_KEYS[k]}: {sha(p)}" for k, p in self.paths.items()]
        for k, v in override.items():
            lines = [ln for ln in lines if not ln.startswith(k + ":")] + ([f"{k}: {v}"] if v is not None else [])
        self.lock = self.root / "STUDY.lock"
        self.lock.write_text("# toy lock\npinned: 2026-12-04\n" + "\n".join(lines) + "\n")

    # -- validation runs --
    def model_id(self, cid, seed):
        return f"Qwen/Qwen3-1.7B+{cid}-s{seed}@{hashlib.sha256(f'{cid}{seed}'.encode()).hexdigest()[:12]}"

    def build_runs(self):
        self.runs = {}
        for cid, (tier, tech, cls, seeds, q, _) in CONFIGS.items():
            for seed in seeds:
                self.runs[(cid, seed)] = self.make_run(cid, tier, tech, cls, seed, q)

    def make_run(self, cid, tier, tech, cls, seed, q):
        rd = self.root / "runs" / f"{cid}-s{seed}-val"
        rd.mkdir(parents=True)
        mid = self.model_id(cid, seed)
        if tier == 1:
            val, path = self.val1, self.val1_path
            preds = [tier1_pred(x, mid, tech, seed, q, cls == "classical") for x in val]
        else:
            val, path = self.val2, self.val2_path
            preds = [tier2_pred(x, mid, tech, seed, q, 0.9) for x in val]
        pf, sf = rd / "predictions.jsonl", rd / "summary.json"
        write_jsonl(pf, preds)
        summary, _ = H.evaluate(H.load_dataset([path]), H.read_jsonl(str(pf)), gate=self.gate)
        rp = str(Path(path).resolve())
        summary.update(dataset=[path], predictions=str(pf), dataset_resolved=[rp], dataset_sha256={rp: sha(path)},
                       predictions_resolved=str(pf.resolve()), predictions_sha256=sha(pf))
        sf.write_text(json.dumps(summary, indent=2, sort_keys=True))
        cfg = {"predictions_sha256": sha(pf), "calibration": "none: raw", "confirmatory": True,
               "not_confirmatory_because": []}
        if tech in AR.TRAINED_TECHNIQUES:
            cfg["lineage"] = {"budget": {"cap_gpu_hours": 12.0, "overran": False},
                              "warm_start": ({"technique": "sft", "run_id": f"sft-s{seed}"} if tech == "grpo" else None)}
        m = T.create_manifest(run_id=f"{cid}-s{seed}-val", repo_dir=REPO, dataset_paths=[path], config=cfg, seed=seed,
                              technique=tech, tier=tier, model_id=mid, student_checkpoint_id=None,
                              student_checkpoint_revision=None, wall_time_seconds=1.0, gpu_hours=0.0,
                              started_at="2026-01-01T00:00:00+00:00", ended_at="2026-01-01T00:00:01+00:00",
                              status="finished", prompt_text="p")
        T.bind_summary(m, summary, str(pf))
        m["harness_summary"] = {"path": str(sf.resolve()), "sha256": sha(sf)}
        T.write_manifest(rd / "manifest.json", m)
        return str(rd)

    # -- held-out predictions --
    def build_predictions(self):
        self.preds = {}
        for cid, (tier, tech, cls, seeds, q, qreal) in CONFIGS.items():
            for seed in seeds:
                mid = self.model_id(cid, seed)
                for split, recs, qq in (("test_sim", self.sim1 if tier == 1 else self.sim2, q),
                                        ("sensitivity", self.sens1 if tier == 1 else self.sens2, q * 0.9),
                                        ("real", self.real1 if tier == 1 else self.real2, qreal)):
                    if tier == 1:
                        recs = [x for x in recs if not x["tier0"]["settled"]]
                        ps = [tier1_pred(x, mid, tech, seed, qq, cls == "classical") for x in recs]
                    else:
                        if split == "real":
                            recs = [x for x in recs if x.get("task") != "explain"]
                        ps = [tier2_pred(x, mid, tech, seed, qq, 0.9) for x in recs]
                    d = "real-preds" if split == "real" else f"preds-{split}"
                    self.preds[(cid, seed, split)] = write_jsonl(self.root / d / f"{cid}-s{seed}.jsonl", ps)

    def write_calibration(self):
        rows = []
        for (cid, seed), rd in self.runs.items():
            if CONFIGS[cid][0] != 1:
                continue
            m = json.loads((Path(rd) / "manifest.json").read_text())
            rows.append({"model_id": m["model_id"], "technique": m["technique"], "seed": seed,
                         "source": {"dir": rd, "run_id": m["run_id"], "manifest_sha256": sha(Path(rd) / "manifest.json"),
                                    "predictions_sha256": m["config"]["predictions_sha256"]},
                         "T_0": 1.2, "T_1": 1.4, "T_all": 1.3 + 0.1 * seed})
        self.calibrated = self.root / "results" / "calibrated.json"
        self.calibrated.parent.mkdir(parents=True, exist_ok=True)
        self.calibrated.write_text(json.dumps({"task": "1.9", "rows": rows}, sort_keys=True))

    def write_audit(self):
        def arm(cid, tech, rate, flagged):
            blk = {"n": 100, "grounded_correct_rate": rate, "grounded_correct_rate_flagged_as_fail": flagged,
                   "difference": flagged - rate, "any_flag": {"count": 5, "share": 0.05}}
            return {"model_id": self.model_id(cid, 0), "technique": tech, **blk, "by_kind": {"tier2": dict(blk)}}
        self.audit = self.root / "audit" / "result.json"
        self.audit.parent.mkdir(parents=True)
        self.audit.write_text(json.dumps({"seed": 7, "n": 100, "criteria": ["padded"], "rubric_sha256": "ab",
                                          "arms": {"rl": arm("t2-grpo", "grpo", 0.7, 0.65),
                                                   "d": arm("t2-distill", COMPARATOR, 0.5, 0.48)}}))

    def write_manifest(self, comparator=COMPARATOR, selected=None, datasets=None):
        sel = self.root / "results" / "selected-configs.json"
        sel.write_text(json.dumps(selected if selected is not None else sorted(CONFIGS)))
        self.manifest = self.root / "results" / "analysis" / "manifest.json"
        if self.manifest.exists():
            self.manifest.unlink()
        cfg = {"task": "1.10"} if comparator is None else {"task": "1.10", "h2_comparator": comparator}
        m = T.create_manifest(run_id="stage1-analysis", repo_dir=REPO,
                              dataset_paths=datasets if datasets is not None else list(self.paths.values()),
                              config=cfg, seed=0, technique="analysis", tier="both", model_id="analysis",
                              student_checkpoint_id=None, student_checkpoint_revision=None, wall_time_seconds=0.0,
                              gpu_hours=0.0, started_at="2026-01-01T00:00:00+00:00",
                              ended_at="2026-01-01T00:00:01+00:00", status="finished", analysis_run=True,
                              selected_configs_path=str(sel))
        T.write_manifest(self.manifest, m)

    def write_spec(self):
        configs = {}
        for cid, (tier, tech, cls, seeds, _, _) in CONFIGS.items():
            configs[cid] = {"tier": tier, "technique": tech, "model_class": cls, "prompt_variant": "zeroshot",
                            "runs": [{"seed": s, "run_dir": self.runs[(cid, s)],
                                      **{sp: self.preds[(cid, s, sp)] for sp in AR.SPLITS}} for s in seeds]}
        self.spec = {
            "h2_comparator": COMPARATOR, "h2_arms": {"rl": "t2-grpo", "distill": "t2-distill"}, "gbt_config": "t1-gbt",
            "datasets": {"test_sim": {"tier1": self.paths[("test_sim", 1)], "tier2": self.paths[("test_sim", 2)],
                                      "snapshots": str(self.root / "sim/snapshots")},
                         "real": {"candidates": self.paths[("real", 1)], "tier2": self.paths[("real", 2)],
                                  "snapshots": str(self.root / "data/real/snapshots")},
                         "sensitivity": {"tier1": self.paths[("sensitivity", 1)],
                                         "tier2": self.paths[("sensitivity", 2)],
                                         "snapshots": str(self.root / "sens/snapshots")}},
            "calibrated": str(self.calibrated),
            "audit": {"path": str(self.audit), "arms": {"rl": "rl", "distill": "d"}},
            "h1_latency_ratios": None, "configs": configs}
        self.save_spec()

    def save_spec(self):
        self.inputs = self.root / "results" / "analysis" / "inputs.json"
        self.inputs.write_text(json.dumps(self.spec, indent=1, sort_keys=True))

    def run(self, **kw):
        out = kw.pop("out", str(self.root / "results" / "stage1" / "analysis.json"))
        with mock.patch.object(H, "default_study_lock", return_value=str(self.lock)):
            return AR.run(str(self.manifest), str(self.lock), str(self.inputs), out, gate=kw.pop("gate", self.gate),
                          repo_dir=str(REPO), **kw)


def forge_run(run_dir: str, edit_manifest=None, edit_summary=None) -> None:
    """Edit a validation run's manifest and summary, keeping the summary's binding hash consistent, so only the
    guard under test can catch it."""
    rd = Path(run_dir)
    mf, sf = rd / "manifest.json", rd / "summary.json"
    m, s = json.loads(mf.read_text()), json.loads(sf.read_text())
    if edit_summary is not None:
        edit_summary(s)
    sf.write_text(json.dumps(s, indent=2, sort_keys=True))
    m["harness_summary"]["sha256"] = sha(sf)
    if edit_manifest is not None:
        edit_manifest(m)
    mf.write_text(json.dumps(m, indent=2, sort_keys=True))


class StudyCase(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.st = Study(Path(self._td.name)).build()

    def tearDown(self):
        self._td.cleanup()

    def refused(self, contains: str, **kw):
        with self.assertRaises(AR.Refused) as cm:
            self.st.run(**kw)
        self.assertIn(contains, str(cm.exception))
        return str(cm.exception)

    def run_cfg(self, cid, seed=0):
        return self.st.spec["configs"][cid]["runs"][[r["seed"] for r in self.st.spec["configs"][cid]["runs"]].index(seed)]


class TestEndToEnd(unittest.TestCase):
    """One full run on the synthetic study: the record, its tests and the report."""

    @classmethod
    def setUpClass(cls):
        cls._td = tempfile.TemporaryDirectory()
        cls.st = Study(Path(cls._td.name)).build()
        cls.out = Path(cls._td.name) / "results" / "stage1" / "analysis.json"
        cls.rec = cls.st.run(out=str(cls.out))
        cls.disk = json.loads(cls.out.read_text())
        cls.report = (cls.out.parent / "report.md").read_text()

    @classmethod
    def tearDownClass(cls):
        cls._td.cleanup()

    def test_record_written_with_stable_keys(self):
        self.assertEqual(self.disk, json.loads(json.dumps(self.rec)))
        text = self.out.read_text()
        self.assertEqual(text, json.dumps(self.disk, indent=1, sort_keys=True, ensure_ascii=False) + "\n")

    def test_gate1_ran_on_registered_configuration(self):
        h2, g = self.disk["h2"], self.disk["gate1"]
        self.assertTrue(h2["confirmatory"], h2["not_confirmatory_because"])
        self.assertEqual(h2["distill_technique"], COMPARATOR)
        self.assertEqual(h2["heldout_sha256"], sha(self.st.paths[("test_sim", 2)]))
        self.assertEqual(h2["n_resamples"], 10_000)
        self.assertIn(g["h2"]["verdict"], ("holds", "refuted"))
        self.assertEqual(g["h4_rule"], "d13")
        self.assertGreater(h2["observed"], 0)  # the fixture's RL arm is the better one
        self.assertIsNotNone(h2["audit"])
        self.assertIn("explain", h2["secondaries"])

    def test_h4_both_tiers(self):
        h4 = self.disk["h4"]
        self.assertEqual(h4["tier1"]["configs"], ["t1-gbt", "t1-sft", "t1-zeroshot"])
        self.assertEqual(h4["tier1"]["metric"], "macro_f1")
        self.assertEqual(h4["tier2"]["configs"], ["t2-distill", "t2-grpo"])
        self.assertEqual(h4["tier1_brier_descriptive"]["metric"], "brier")
        self.assertEqual(set(h4["target_real_h1_stratum_counts"]), set(STRATA))
        self.assertEqual(sum(h4["target_real_h1_stratum_counts"].values()), 29)  # 30 real tier-1 records, 1 settled

    def test_sensitivity_is_exploratory_and_separate(self):
        s = self.disk["sensitivity"]
        self.assertEqual(s["h2"]["analysis"], G1.SENSITIVITY)
        self.assertFalse(s["h2"]["confirmatory"])
        self.assertEqual(s["h2"]["heldout_sha256"], sha(self.st.paths[("sensitivity", 2)]))
        self.assertIn("never fed to gate1", s["label"])
        self.assertEqual(s["tier1"]["best_llm"], "t1-sft")
        self.assertNotEqual(self.disk["frozen"]["expected_item_set_sha256"]["test_sim"],
                            self.disk["frozen"]["expected_item_set_sha256"]["sensitivity"])

    def test_preliminary_h1(self):
        h1 = self.disk["preliminary_h1"]
        self.assertEqual(h1["label"], "preliminary, not the H1 test (Gate 2)")
        self.assertEqual(h1["arms"], ["t1-sft", "t1-zeroshot"])
        self.assertIsNone(h1["verdict"])  # no latency ratios measured at Stage 1
        self.assertIn(h1["accuracy_calibration_verdict"], ("holds", "refuted", "inconclusive"))
        self.assertNotIn("latency", h1["h1_verdict_without_latency"])

    def test_selection_on_validation(self):
        sel = self.disk["selection"]
        self.assertEqual(sel["tier1"]["best_llm"], "t1-sft")
        self.assertEqual(sel["tier2"]["best_llm"], "t2-grpo")
        self.assertEqual(sel["tier1"]["top_techniques"], ["sft", "prompting-zeroshot"])
        self.assertEqual(sel["data"], "validation (each run's bound validation summary)")

    def test_calibration_applied_and_forced_choice_kept(self):
        run = self.disk["configs"]["t1-sft"]["runs"]["2"]["test_sim"]
        self.assertAlmostEqual(run["T_all"], 1.5)
        self.assertEqual(run["n_forced_choice_changed_by_T_all"], 0)
        raw, cal = run["summary"][0]["tier1"], run["calibrated_summary"][0]["tier1"]
        self.assertEqual(raw["macro_f1"], cal["macro_f1"])
        self.assertNotEqual(raw["brier"], cal["brier"])
        self.assertTrue(run["calibrated_summary"][0]["technique"].endswith("-temperature"))

    def test_inputs_digests_recorded(self):
        inp = self.disk["inputs"]
        for k in ("analysis_manifest", "study_lock", "inputs_spec", "calibrated", "audit",
                  "dataset.real.tier2", "predictions.t2-grpo.seed3.real", "run.t1-gbt.seed0.manifest"):
            self.assertIn(k, inp)
            self.assertEqual(inp[k]["sha256"], sha(inp[k]["path"]))
        self.assertEqual(self.disk["frozen"]["real_explain_items_not_scored"], 1)

    def test_spec_checklist_and_plan(self):
        tests = [c["test"] for c in self.disk["spec_checklist"]]
        for t in ("H2", "Gate 1 (Holm over {H2, H4})", "preliminary H1 view", "top 2–3 techniques per tier"):
            self.assertIn(t, tests)
        self.assertEqual(self.disk["plan"]["H2"], G1.H2_RULE)
        self.assertRegex(self.disk["git_commit"], "^[0-9a-f]{40}$")

    def test_report_numbers_from_record(self):
        self.assertIn("# Stage 1 analysis (Task 1.10)", self.report)
        self.assertIn(f"observed {self.disk['h2']['observed']:.3f}", self.report)
        self.assertIn("best LLM `t1-sft`", self.report)

    def test_rerun_refused_write_once(self):
        with self.assertRaisesRegex(AR.Refused, "once only: .* exists"):
            self.st.run(out=str(self.out))


class TestGuards(StudyCase):
    """Every guard, one test each (README *Analysis run* lists them)."""

    # 1. analysis manifest
    def test_not_analysis_run(self):
        m = json.loads(self.st.manifest.read_text())
        m["analysis_run"], m["selected_configs"] = False, None
        m["datasets"] = [{"path": self.st.val1_path, "sha256": sha(self.st.val1_path)}]
        self.st.manifest.write_text(json.dumps(m))
        self.refused("analysis_run is not true")

    def test_dataset_not_in_manifest(self):
        self.st.write_manifest(datasets=[p for k, p in self.st.paths.items() if k != ("real", 2)])
        self.refused("analysis manifest: real tier-2 file")

    # 2. selection on validation only
    def test_extra_config_refused(self):
        self.st.write_manifest(selected=sorted(set(CONFIGS) - {"t1-zeroshot"}))
        self.refused("extra ['t1-zeroshot'], missing []")

    def test_missing_config_refused(self):
        self.st.write_manifest(selected=sorted(CONFIGS) + ["t1-dpo"])
        self.refused("extra [], missing ['t1-dpo']")

    def test_trained_arm_needs_five_seeds(self):
        self.st.spec["configs"]["t1-sft"]["runs"].pop()
        self.st.save_spec()
        self.refused("has 4 seeds; the plan registers exactly 5")

    def test_val_run_must_be_validation(self):
        rd = Path(self.st.runs[("t1-gbt", 0)])
        m = json.loads((rd / "manifest.json").read_text())
        m["datasets"].append({"path": self.st.paths[("test_sim", 1)], "sha256": sha(self.st.paths[("test_sim", 1)])})
        m["analysis_run"], m["selected_configs"] = True, ["x"]
        (rd / "manifest.json").write_text(json.dumps(m))
        self.refused("analysis_run True; the selection evidence is a finished validation run")

    def test_val_summary_bound(self):
        rd = Path(self.st.runs[("t1-gbt", 0)])
        s = json.loads((rd / "summary.json").read_text())
        s["groups"][0]["tier1"]["macro_f1"] = 0.99
        (rd / "summary.json").write_text(json.dumps(s))
        self.refused("summary.json is not the summary its manifest bound")

    def test_prediction_identity_must_match_run(self):
        p = self.run_cfg("t1-gbt")["test_sim"]
        preds = H.read_jsonl(p)
        preds[0]["model_id"] = "other"
        write_jsonl(Path(p), preds)
        self.refused("is not its validation run's")

    # 3. once only
    def test_predictions_listed_twice(self):
        self.run_cfg("t1-zeroshot")["real"] = self.run_cfg("t1-zeroshot")["test_sim"]
        self.st.save_spec()
        self.refused("once only: predictions")

    def test_out_exists(self):
        out = self.st.root / "o.json"
        out.write_text("{}")
        self.refused("exists; the analysis record is write-once", out=str(out))

    def test_report_exists(self):
        rep = self.st.root / "r.md"
        rep.write_text("x")
        self.refused("exists; the analysis record is write-once", report_path=str(rep))
        self.assertFalse((self.st.root / "results" / "stage1" / "analysis.json").exists())

    def test_input_changed_while_read(self):
        target = self.run_cfg("t1-gbt")["real"]
        orig = AR.score_file

        def touch(*a, **kw):
            out = orig(*a, **kw)
            with open(target, "a") as f:
                f.write("\n")
            return out
        with mock.patch.object(AR, "score_file", side_effect=touch):
            self.refused("once only: input(s) changed while the run read them")

    # 4. frozen digests
    def test_lock_must_be_harness_lock(self):
        other = self.st.root / "other.lock"
        other.write_text(self.st.lock.read_text())
        with mock.patch.object(H, "default_study_lock", return_value=str(other)):
            with self.assertRaisesRegex(AR.Refused, "not the one the harness verifies"):
                AR.run(str(self.st.manifest), str(self.st.lock), str(self.st.inputs), str(self.st.root / "o.json"),
                       gate=self.st.gate)

    def test_sim_test_digest(self):
        self.st.write_lock(sim_test_tier2_sha256="0" * 64)
        self.refused("frozen digest: test_sim tier-2 file")

    def test_sim_lock_key_missing(self):
        self.st.write_lock(sim_test_tier1_sha256=None)
        self.refused("no sim_test_tier1_sha256")

    def test_real_tier2_digest(self):
        self.st.write_lock(real_set_tier2_tasks_sha256="1" * 64)
        self.refused("frozen digest: real tier-2 file")

    def test_sensitivity_digest(self):
        self.st.write_lock(sens_test_tier2_sha256="2" * 64)
        self.refused("frozen digest: sensitivity tier-2 file")

    def test_primary_and_sensitivity_item_sets_differ(self):
        p = Path(self.st.paths[("sensitivity", 2)])
        p.write_bytes(Path(self.st.paths[("test_sim", 2)]).read_bytes() + b"\n")  # same items, other bytes
        self.st.write_lock()
        self.st.write_manifest()
        self.refused("expected item-set digests are equal")

    # 5. calibration
    def test_tier1_run_without_calibration(self):
        t = json.loads(self.st.calibrated.read_text())
        t["rows"] = [r for r in t["rows"] if not (r["technique"] == "sft" and r["seed"] == 3)]
        self.st.calibrated.write_text(json.dumps(t))
        self.refused("calibration: configuration 't1-sft' seed 3")

    def test_calibration_row_for_other_manifest(self):
        t = json.loads(self.st.calibrated.read_text())
        t["rows"][0]["source"]["manifest_sha256"] = "f" * 64
        self.st.calibrated.write_text(json.dumps(t))
        self.refused("0 rows in")

    def test_T_all_applied(self):
        calls = []
        orig = AR.CAL.apply_T_all

        def spy(recs, t, und):
            calls.append((recs[0]["model_id"], t))
            return orig(recs, t, und)
        with mock.patch.object(AR.CAL, "apply_T_all", side_effect=spy):
            with mock.patch.object(AR.G1, "h2_test", side_effect=AR.Refused("stop after scoring")):
                self.refused("stop after scoring")
        got = {(m, t) for m, t in calls}
        self.assertIn((self.st.model_id("t1-sft", 4), 1.3 + 0.4), got)
        self.assertEqual(len(calls), (1 + 5 + 1) * 3)  # every tier-1 run x test_sim, real, sensitivity

    # comparator, lineage, D-24
    def test_comparator_required(self):
        del self.st.spec["h2_comparator"]
        self.st.save_spec()
        self.refused("has no `h2_comparator`")

    def test_comparator_must_match_manifest(self):
        self.st.write_manifest(comparator=None)
        self.refused("is not the analysis manifest's config.h2_comparator None")

    def test_rl_arm_must_be_sft_warm_started(self):
        for s in SEEDS5:
            rd = Path(self.st.runs[("t2-grpo", s)])
            m = json.loads((rd / "manifest.json").read_text())
            m["config"]["lineage"]["warm_start"] = {"technique": "distill-answer"}
            (rd / "manifest.json").write_text(json.dumps(m))
        self.refused("H2 RL arm: configuration 't2-grpo' seed 0")

    def test_matched_budget(self):
        rd = Path(self.st.runs[("t2-distill", 2)])
        m = json.loads((rd / "manifest.json").read_text())
        m["config"]["lineage"]["budget"]["cap_gpu_hours"] = 20.0
        (rd / "manifest.json").write_text(json.dumps(m))
        self.refused("matched budget: the trained LLM arms record different total caps")

    def test_d24_required_for_tier2_distill_reasoning(self):
        self.st.spec["configs"]["t2-distill"]["technique"] = "distill-reasoning"
        self.st.spec["h2_comparator"] = "distill-reasoning"
        self.st.save_spec()
        self.st.write_manifest(comparator="distill-reasoning")
        self.refused("D-24: a tier-2 distill-reasoning configuration is selected")

    def test_d19ii_tier1_distill_reasoning_read_after_reasoning(self):
        self.st.spec["configs"]["t1-sft"]["technique"] = "distill-reasoning"
        self.st.save_spec()
        for s in SEEDS5:
            def tech(x):
                x["technique"] = "distill-reasoning"
            forge_run(self.st.runs[("t1-sft", s)], lambda m: (tech(m), m["config"].update(reading="first-token")),
                      lambda sm: [tech(g) for g in sm["groups"]])
        self.refused("D-19(ii): configuration 't1-sft' seed 0")

    def test_audit_arm_must_be_h2_checkpoint(self):
        a = json.loads(self.st.audit.read_text())
        a["arms"]["d"]["model_id"] = "someone-else"
        self.st.audit.write_text(json.dumps(a))
        self.refused("audit: arm 'd' (distill) has model_id 'someone-else'")

    def test_run_technique_must_match_config(self):
        self.st.spec["configs"]["t1-zeroshot"]["technique"] = "prompting-4shot"
        self.st.save_spec()
        self.refused("manifest technique 'prompting-zeroshot', the configuration says 'prompting-4shot'")

    def test_real_target_needs_h1_stratum(self):
        recs = [dict(r) for r in self.st.real1]
        del recs[0]["h1_stratum"]
        write_jsonl(Path(self.st.paths[("real", 1)]), recs)
        tasks = [T2.review_task(x) for x in recs if not x["tier0"]["settled"]] + [explain_rec(recs[1])]
        write_jsonl(Path(self.st.paths[("real", 2)]), tasks)
        self.st.write_lock()
        self.st.write_manifest()
        with mock.patch.object(AR.G1, "h2_test", side_effect=lambda *a, **k: None):  # skip H2's bootstrap
            self.refused("H4 tier 1: a real tier-1 record has no h1_stratum")

    # real data
    def test_real_explain_predictions_refused(self):
        p = self.run_cfg("t2-grpo")["real"]
        preds = H.read_jsonl(p)
        ex = explain_rec(self.st.real1[1])
        preds.append(tier2_pred(ex, preds[0]["model_id"], "grpo", 0, 0.8, 0.9))
        write_jsonl(Path(p), preds)
        self.refused("real Explain items are refused by the harness")

    def test_incomplete_predictions_refused(self):
        p = self.run_cfg("t1-sft", 1)["test_sim"]
        write_jsonl(Path(p), H.read_jsonl(p)[:-1])
        self.refused("every model answers every item once")

    def test_sensitivity_needed_for_h2_arms(self):
        self.run_cfg("t2-distill", 2)["sensitivity"] = None
        self.st.save_spec()
        self.refused("sensitivity: configuration 't2-distill' seed 2")


class TestCLI(StudyCase):
    def test_refusal_exit_2_no_traceback(self):
        self.st.write_lock(sim_test_tier2_sha256="0" * 64)
        err = io.StringIO()
        with mock.patch.object(H, "default_study_lock", return_value=str(self.st.lock)), \
                contextlib.redirect_stderr(err):
            rc = AR.main(["--manifest", str(self.st.manifest), "--study-lock", str(self.st.lock),
                          "--inputs", str(self.st.inputs), "--out", str(self.st.root / "o.json")])
        self.assertEqual(rc, 2)
        self.assertIn("analysis_run: frozen digest", err.getvalue())
        self.assertNotIn("Traceback", err.getvalue())
        self.assertFalse((self.st.root / "o.json").exists())

    def test_gate_unavailable_exit_2(self):
        err = io.StringIO()
        with mock.patch.object(H, "default_study_lock", return_value=str(self.st.lock)), \
                contextlib.redirect_stderr(err):
            rc = AR.main(["--manifest", str(self.st.manifest), "--study-lock", str(self.st.lock),
                          "--inputs", str(self.st.inputs), "--out", str(self.st.root / "o.json"),
                          "--gate-bin", str(self.st.root / "no-labelgen")])
        self.assertEqual(rc, 2)
        self.assertIn("labelgen binary", err.getvalue())


if __name__ == "__main__":
    unittest.main()
