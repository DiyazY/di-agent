"""P-07b end-to-end: analysis_run.py fed by the runners' own output (held-out mode), phase 1 and phase 2.

    HF_HUB_OFFLINE=1 ladder-study/.venv-train/bin/python -m unittest discover -s ladder-study/eval \
        -p 'test_analysis_run_runners.py'

Needs torch/transformers (``train/tiny_lm.py``'s tiny random model for the prompting arm), so it runs in
``.venv-train`` and skips in the main ``.venv``. The synthetic study is ``test_analysis_run.Study`` with its tier-1
records given what the runners read (a text-v2 rendering and the evidence features) and two configurations produced
by the runners, validation run AND every held-out file (test_sim, real, sensitivity):

* ``t1-gbt``: ``train/classical.py`` (the LR arm's ``classical-temperature`` run: lightgbm is not installed in either
  venv here; the analysis run treats any selected tier-1 classical configuration as GBT), held-out via
  ``classical.run_heldout``;
* ``t1-zeroshot``: ``train/prompting.py`` tier 1 zero-shot with an injected tiny model, held-out via
  ``prompting.run_heldout``.

The other configurations (tier-1 SFT, tier-2 GRPO and distill-answer, 5 seeds each) stay ``test_analysis_run``'s
fixtures. The checkpoint arm's held-out output is checked against ``analysis_run.check_heldout_manifest`` in
``train/test_score_checkpoint.py`` (TestHeldoutMode) instead: a tier-2 runner arm needs Go labelgen and real
snapshots, and five tier-1 SFT trainings here would only repeat that check. Tier-1 validation runs therefore mix
[train, val] (classical, prompting) and [val] (the SFT fixture) dataset lists, which ``VALIDATION_FILE_RULE`` accepts.
"""

from __future__ import annotations

import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "train"))

import test_analysis_run as TAR  # noqa: E402
from tiny_lm import SKIP_REASON, TRAIN_STACK  # noqa: E402

AR, T, H = TAR.AR, TAR.T, TAR.H
RUNNER_CONFIGS = {
    "t1-gbt": (1, "classical-temperature", "classical", [0], None, 0, 0, 0),
    "t1-zeroshot": (1, "prompting-zeroshot", "llm", [0], "zeroshot", 0, 0, 0),
}
_orig_t1rec = TAR.t1rec


def rich_t1rec(prefix, family, s, j, real=False, settled=False):
    """``test_analysis_run.t1rec`` plus what the runners read: a text-v2 rendering and the evidence features, the
    label readable from |r| (so the classical arm has skill)."""
    r = _orig_t1rec(prefix, family, s, j, real, settled)
    u = TAR._u("ev", prefix, family, s, j)
    causal = r["label"] == "causal"
    abs_r = 0.75 + 0.2 * u if causal else 0.35 + 0.3 * u
    r.update(renderer="text-v2", rendering=f"candidate {r['candidate_id']} evidence r {abs_r:.2f}",
             abs_r=abs_r, p_value=1e-4 + 1e-3 * u, p_bar=5e-3, n_observations=50 + j, direction="positive",
             from_property={"value": u, "n_observations": 40 + s}, to_property={"value": 1 - u, "n_observations": 41})
    return r


def train_rec(s, j):
    """A train record for the runners (classical's orienter needs undirected items causal in exactly one order)."""
    r = rich_t1rec("tr", "linear", s, j)
    if j < 2:
        fwd = j == 0
        r.update(undirected=True, label="causal" if fwd else "spurious", label_reverse="spurious" if fwd else "causal")
        r["from_property"]["value"], r["to_property"]["value"] = (0.9, 0.1) if fwd else (0.1, 0.9)
    return r


class RunnerStudy(TAR.Study):
    """``Study`` with ``RUNNER_CONFIGS`` produced by the runners."""

    runner_cids = tuple(RUNNER_CONFIGS)

    def __init__(self, root: Path):
        super().__init__(root, configs=RUNNER_CONFIGS)

    def build(self):
        import prompting as PR  # noqa: F401  (puts train/, pilot/ on sys.path)
        from tiny_lm import tiny
        self.train1 = [train_rec(s, j) for s in range(8) for j in range(6)]
        self.texts = ["A B C D E"] + [x for r in self.train1 for x in (r["rendering"],)]
        self.tiny = tiny
        with mock.patch.object(TAR, "t1rec", rich_t1rec):
            return super().build()

    def tiny_model(self):
        import prompting as PR
        import sft
        recs = self.train1 + self.val1 + self.sim1 + self.sens1 + self.real1
        texts = ["A B C D E"] + [m["content"] for r in recs for m in sft.decide_messages(r, "action")]
        model, tok = self.tiny(texts)
        model.config._name_or_path = "tiny-test"
        return model, tok

    def build_runs(self):
        import classical as CL
        import prompting as PR
        self.train1_path = TAR.write_jsonl(self.root / "split" / "tier1" / "train.jsonl", self.train1)
        self.runs = {}
        for cid, (tier, tech, cls, seeds, variant, qv, _, _) in self.configs.items():
            if cid in RUNNER_CONFIGS:
                continue
            for seed in seeds:
                self.runs[(cid, seed)] = self.make_run(cid, tier, tech, cls, seed, variant, qv)
        out = self.root / "runner-runs"
        CL.run(self.train1_path, self.val1_path, str(out / "classical"), models=("lr",), repo_dir=TAR.REPO)
        self.runs[("t1-gbt", 0)] = str(out / "classical" / "lr-evidence-temperature-seed0")
        model, tok = self.tiny_model()
        PR.run_tier1(self.train1_path, self.val1_path, str(out / "prompting"), ("zeroshot",), model=model,
                     tokenizer=tok, repo_dir=TAR.REPO)
        self.runs[("t1-zeroshot", 0)] = str(out / "prompting" / PR.run_id_for("prompting-zeroshot", 1,
                                                                              PR.DEFAULT_STUDENT))

    def write_selected(self, edit=None):
        sel = {}
        for cid, (tier, tech, cls, seeds, variant, *_r) in self.configs.items():
            ms = {s: json.loads((Path(self.runs[(cid, s)]) / "manifest.json").read_text()) for s in seeds}
            m0 = ms[seeds[0]]
            sel[cid] = {"technique": tech, "prompt_variant": variant,
                        "base": (f"{m0['student_checkpoint_id']}@{m0['student_checkpoint_revision']}"
                                 if m0.get("student_checkpoint_id") else None),
                        "runs": {str(s): {"run_id": ms[s]["run_id"],
                                          "manifest_sha256": TAR.sha(Path(self.runs[(cid, s)]) / "manifest.json")}
                                 for s in seeds}}
        if edit:
            edit(sel)
        self.selected = sel
        self.sel_path = self.root / "results" / "selected-configs.json"
        self.sel_path.parent.mkdir(parents=True, exist_ok=True)
        self.sel_path.write_text(json.dumps(sel, sort_keys=True))

    def build_predictions(self):
        import classical as CL
        import prompting as PR
        fixtures = {k: v for k, v in self.configs.items() if k not in RUNNER_CONFIGS}
        all_configs, self.configs = self.configs, fixtures
        try:
            super().build_predictions()
        finally:
            self.configs = all_configs
        self.write_manifest()  # held-out mode needs the analysis manifest (selected_configs) first
        model, tok = self.tiny_model()
        self.runner_outputs = {}
        with self.lock_patch():
            for split in AR.SPLITS:
                path = self.paths[(split, 1)]
                out = str(self.root / "runner-heldout" / split)
                res = CL.run_heldout(self.runs[("t1-gbt", 0)], str(self.manifest), path, split, out,
                                     repo_dir=TAR.REPO)
                self.preds[("t1-gbt", 0, split)], self.hms[("t1-gbt", 0, split)] = res["predictions"], res["manifest"]
                self.runner_outputs[("t1-gbt", split)] = res
                res = PR.run_heldout(self.runs[("t1-zeroshot", 0)], str(self.manifest), path, split, out,
                                     model=model, tokenizer=tok, repo_dir=TAR.REPO)
                self.preds[("t1-zeroshot", 0, split)] = res["predictions"]
                self.hms[("t1-zeroshot", 0, split)] = res["manifest"]
                self.runner_outputs[("t1-zeroshot", split)] = res


@unittest.skipUnless(TRAIN_STACK, SKIP_REASON)
class TestRunnersFeedTheAnalysisRun(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._td = tempfile.TemporaryDirectory()
        cls.st = RunnerStudy(Path(cls._td.name)).build()
        cls.p1 = cls.st.score()
        cls.aud = cls.st.draw_audit()
        cls.p2 = cls.st.audit(cls.aud)
        cls.disk1 = json.loads((cls.st.mdir / AR.PHASE1_RECORD).read_text())
        cls.disk2 = json.loads((cls.st.mdir / AR.FINAL_RECORD).read_text())

    @classmethod
    def tearDownClass(cls):
        cls._td.cleanup()

    def test_phase1_and_phase2_complete(self):
        self.assertEqual(self.disk1["status"], "audit-pending")
        self.assertEqual(self.disk2["status"], "final")
        events = [(e["event"], e["phase"], e.get("state")) for e in self.st.ledger()]
        self.assertEqual(events, [("start", 1, None), ("end", 1, "completed"), ("start", 2, None),
                                  ("end", 2, "completed")])

    def test_the_runner_files_were_the_ones_scored(self):
        inputs = self.disk1["context"]["inputs"] if "context" in self.disk1 else self.disk1["inputs"]
        for (cid, split), res in self.st.runner_outputs.items():
            self.assertEqual(inputs[f"predictions.{cid}.seed0.{split}"]["sha256"], TAR.sha(res["predictions"]))
            self.assertEqual(inputs[f"heldout_manifest.{cid}.seed0.{split}"]["sha256"], TAR.sha(res["manifest"]))
            hm = json.loads(Path(res["manifest"]).read_text())
            self.assertEqual(hm["config"]["validation_run"]["manifest_sha256"],
                             TAR.sha(Path(self.st.runs[(cid, 0)]) / "manifest.json"))

    def test_runner_runs_are_validation_runs_of_mixed_dataset_lists(self):
        # classical/prompting list [train, val]; the SFT fixture lists [val]: one validation file by VALIDATION_FILE_RULE
        n = {cid: len(json.loads((Path(self.st.runs[(cid, 0)]) / "manifest.json").read_text())["datasets"])
             for cid in ("t1-gbt", "t1-zeroshot", "t1-sft")}
        self.assertEqual(n, {"t1-gbt": 2, "t1-zeroshot": 2, "t1-sft": 1})

    def test_confirmatory_status_from_the_runners(self):
        gbt = json.loads(Path(self.st.runner_outputs[("t1-gbt", "test_sim")]["manifest"]).read_text())["config"]
        zs = json.loads(Path(self.st.runner_outputs[("t1-zeroshot", "test_sim")]["manifest"]).read_text())["config"]
        self.assertIs(gbt["confirmatory"], True)  # classical-temperature
        self.assertIs(zs["confirmatory"], False)  # an injected model
        reasons = json.dumps(self.disk2)
        self.assertIn("t1-zeroshot: seed 0 validation run confirmatory False", reasons)

class ThrowawayStudy(RunnerStudy):
    """The adversarial review's exploit (61, H1; scratchpad test_adv_binding.py): held-out predictions generated
    under a throwaway analysis manifest whose selection differs, then the real analysis manifest written."""

    def __init__(self, root: Path, where: str):
        super().__init__(root)
        self.where = where

    def build_predictions(self):
        import classical as CL
        fixtures = {k: v for k, v in self.configs.items() if k not in RUNNER_CONFIGS}
        allc, self.configs = self.configs, fixtures
        try:
            TAR.Study.build_predictions(self)
        finally:
            self.configs = allc
        real_sel = self.sel_path
        throw_sel = self.root / "scratch-sel" / "sel.json"
        throw_sel.parent.mkdir(parents=True, exist_ok=True)
        throw_sel.write_text(json.dumps({k: v for k, v in self.selected.items() if k in RUNNER_CONFIGS}))
        self.sel_path = throw_sel
        self.write_manifest(where=str(self.root / self.where))
        throw_manifest = self.manifest
        self.sel_path = real_sel
        self.runner_outputs = {}
        with self.lock_patch():
            for split in AR.SPLITS:
                res = CL.run_heldout(self.runs[("t1-gbt", 0)], str(throw_manifest), self.paths[(split, 1)], split,
                                     str(self.root / "runner-heldout" / split), repo_dir=TAR.REPO)
                self.preds[("t1-gbt", 0, split)], self.hms[("t1-gbt", 0, split)] = res["predictions"], res["manifest"]
                self.runner_outputs[("t1-gbt", split)] = res
        self.write_manifest()  # the real one
        model, tok = self.tiny_model()
        import prompting as PR
        with self.lock_patch():
            for split in AR.SPLITS:
                res = PR.run_heldout(self.runs[("t1-zeroshot", 0)], str(self.manifest), self.paths[(split, 1)],
                                     split, str(self.root / "runner-heldout-zs" / split), model=model, tokenizer=tok,
                                     repo_dir=TAR.REPO)
                self.preds[("t1-zeroshot", 0, split)] = res["predictions"]
                self.hms[("t1-zeroshot", 0, split)] = res["manifest"]


@unittest.skipUnless(TRAIN_STACK, SKIP_REASON)
class TestThrowawayAnalysisManifest(unittest.TestCase):
    def test_outside_the_results_dir_the_runner_refuses(self):
        import classical as CL
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(CL.Refused) as cm:
                ThrowawayStudy(Path(td), "scratch/manifest.json").build()
        self.assertIn("is not under the study's results directory", str(cm.exception))

    def test_a_second_analysis_manifest_in_the_results_dir_the_runner_refuses(self):  # round 3, M1
        import classical as CL
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(CL.Refused) as cm:
                ThrowawayStudy(Path(td), "results/stage1/scratch/manifest.json").build()
        self.assertIn("is not the study's analysis manifest", str(cm.exception))

    def test_manifest_rewritten_after_generation_the_analysis_run_refuses(self):
        # generated under the study's manifest path with another selection, then that manifest replaced
        with tempfile.TemporaryDirectory() as td:
            st = ThrowawayStudy(Path(td), "results/stage1/manifest.json").build()
            hm = json.loads(Path(st.hms[("t1-gbt", 0, "test_sim")]).read_text())
            self.assertNotEqual(hm["config"]["analysis_manifest"]["sha256"], TAR.sha(st.manifest))
            with self.assertRaises(AR.Refused) as cm:
                st.score()
        self.assertIn("are not this analysis run's", str(cm.exception))


if __name__ == "__main__":
    unittest.main()
