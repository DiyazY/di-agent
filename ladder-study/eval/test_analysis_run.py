"""Tests for eval/analysis_run.py (P-07a, plan Task 1.10) on a tiny synthetic study only.

    ladder-study/.venv/bin/python -m unittest discover -s ladder-study/eval -p 'test_analysis_run.py'

Every fixture is built here, in a temporary directory: held-out simulated tier-1/tier-2 test files, a
``--hidden-exact-p 0`` sensitivity set, real candidates (tagged real, sessions ``s01-`` .. ``s04-``) with their tier-2
review tasks and one Explain item, snapshot directories, a toy STUDY.lock pinning all nine digests (patched in as
the harness's lock), validation runs written the way train/prompting.py, classical.py and score_checkpoint.py write
them, held-out generation manifests, a calibrated.json, name cells, an analysis-run manifest whose selected_configs
binds every configuration to its runs, and -- after phase 1 -- a real audit.py sample and score on phase 1's items.
Tier-2 items are gated with ``FakeGate`` (injected; the record is then non-confirmatory, as it must be).
Configurations: tier-1 GBT (1 seed), SFT (5 seeds), zero-shot prompting (1 seed); tier-2 GRPO and answer-only
distillation (5 seeds each).
"""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import analysis_run as AR  # noqa: E402
import audit as A  # noqa: E402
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
STUDENT = ("Qwen/Qwen3-1.7B", "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e")
RUBRIC = "# Rubric (approved)\n\n```audit-criteria\nirrelevant_citation\npadded_citation\n```\n"
RUBRIC_SHA = hashlib.sha256(RUBRIC.encode()).hexdigest()
AUDIT_PLAN = {"draw_seed": 7, "model_seed": 0, "rubric_sha256": RUBRIC_SHA}
FAKE_GIT = ("0" * 40, False)


def _u(*key) -> float:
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
    scen = f"s{s + 1:02d}-rpi4" if real else f"{prefix}{family}-{s:02d}"
    cid = f"{prefix}c{s}-{j}"
    label = "causal" if _u(prefix, family, s, j) < 0.4 else ("confounded" if j % 2 else "spurious")
    rec = {"id": f"{scen}/{cid}", "candidate_id": cid, "scenario": scen, "family": "real" if real else family,
           "seed": 1000 + s, "from": f"cpu@pod:{cid}", "to": f"node.cpu.{j}", "undirected": False, "label": label,
           "tier0": {"settled": settled, **({"rule": "composition", "action": "confirm"} if settled else {})},
           "stratum": "linear_causal", "h1_stratum": STRATA[(s + j) % len(STRATA)], "snapshot_id": f"{scen}-snap{s}",
           "rendering": f"Review {cid}"}
    if real:
        rec.update(source="real", session=scen, config=f"cfg{j % 2}")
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
    p = _sig((1 if y else -1) * quality + (_u(model, seed, rec["id"]) - 0.5) * 3.0)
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


# id: (tier, technique, model_class, seeds, prompt variant, quality on val, on simulated test, on real)
CONFIGS = {
    "t1-gbt": (1, "classical-temperature", "classical", [0], None, 1.5, 1.5, 1.4),
    "t1-sft": (1, "sft", "llm", SEEDS5, "zeroshot", 2.5, 2.5, 2.2),
    "t1-zeroshot": (1, "prompting-zeroshot", "llm", [0], "zeroshot", 0.6, 0.6, 0.5),
    "t2-grpo": (2, "grpo", "llm", SEEDS5, "cite", 0.85, 0.85, 0.8),
    "t2-distill": (2, "distill-answer", "llm", SEEDS5, "cite", 0.55, 0.55, 0.5),
}


class Study:
    """The synthetic study on disk; ``build()`` writes everything; ``spec`` and files are editable before a run."""

    def __init__(self, root: Path, configs: dict = None, h4_include_classical: bool = False,
                 nonconfirmatory: tuple = (), distill_warm: tuple = (), pinned: bool = False):
        self.root = root
        self.pinned = pinned  # phase 1 and 2 through the production gate path (labelgen_info patched)
        self.allowed_snapshot_dirs: set = set()
        # the gate passes only answers marked grounded whose snapshot is in a snapshot directory the run was given
        self.gate = G.FakeGate(lambda a, path: bool(isinstance(a, dict) and a.get("grounded"))
                               and Path(path).parent.resolve() in self.allowed_snapshot_dirs)
        self.configs = dict(CONFIGS, **(configs or {}))
        self.h4_include_classical = h4_include_classical
        self.nonconfirmatory = set(nonconfirmatory)
        self.distill_warm = set(distill_warm)

    def build(self):
        with mock.patch.object(T, "_git_info", return_value=FAKE_GIT):
            r = self.root
            self.sim1 = [t1rec("p", f, s, j) for f in FAMILIES for s in range(8) for j in range(14)]
            self.sens1 = [t1rec("k", f, s, j) for f in FAMILIES for s in range(4) for j in range(6)]
            self.real1 = [t1rec("r", "real", s, j, real=True, settled=(j == 9 and s == 0)) for s in range(4)
                          for j in range(10)]
            self.sim2 = [T2.review_task(x) for x in self.sim1[::2]] + [explain_rec(x) for x in self.sim1[::14]]
            self.sens2 = [T2.review_task(x) for x in self.sens1[::2]] + [explain_rec(x) for x in self.sens1[::6]]
            self.real2 = [T2.review_task(x) for x in self.real1 if not x["tier0"]["settled"]] + \
                [explain_rec(self.real1[1])]
            self.paths = {
                ("test_sim", 1): write_jsonl(r / "sim" / "tier1" / "test.jsonl", self.sim1),
                ("test_sim", 2): write_jsonl(r / "sim" / "tier2" / "test.jsonl", self.sim2),
                ("sensitivity", 1): write_jsonl(r / "sens" / "tier1" / "test.jsonl", self.sens1),
                ("sensitivity", 2): write_jsonl(r / "sens" / "tier2" / "test.jsonl", self.sens2),
                ("real", 1): write_jsonl(r / "data" / "real" / "candidates.jsonl", self.real1),
                ("real", 2): write_jsonl(r / "data" / "real-tier2.jsonl", self.real2),
            }
            self.snapdirs = {"test_sim": r / "sim-snaps" / "snapshots", "sensitivity": r / "sens" / "snapshots",
                             "real": r / "data" / "real" / "snapshots"}
            for split, recs in (("test_sim", self.sim2), ("sensitivity", self.sens2), ("real", self.real2)):
                self.snapdirs[split].mkdir(parents=True, exist_ok=True)
                for x in recs:
                    (self.snapdirs[split] / f"{x['snapshot_id']}.json").write_text("{}")
            self.allowed_snapshot_dirs |= {d.resolve() for d in self.snapdirs.values()}
            self.allowed_snapshot_dirs.add((r / "split" / "snapshots").resolve())
            (r / "split" / "snapshots").mkdir(parents=True, exist_ok=True)
            self.write_lock()
            self.val1 = [t1rec("v", "linear", s, j) for s in range(4) for j in range(5)]
            self.val2 = [T2.review_task(x) for x in self.val1[::2]]
            self.val1_path = write_jsonl(r / "split" / "tier1" / "val.jsonl", self.val1)
            self.val2_path = write_jsonl(r / "split" / "tier2" / "val.jsonl", self.val2)
            self.namecells = r / "results" / "name_cells.json"
            self.namecells.parent.mkdir(parents=True, exist_ok=True)
            self.namecells.write_text(json.dumps({"cells": {}, "mixed": []}))
            self.build_runs()
            self.write_selected()
            self.write_manifest()  # held-out manifests are generated under the analysis manifest
            self.build_predictions()
            self.write_calibration()
            self.write_spec()
        return self

    def write_lock(self, **override):
        lines = [f"{AR.LOCK_KEYS[k]}: {sha(p)}" for k, p in self.paths.items()]
        lines += [f"{AR.SNAPSHOT_LOCK_KEYS[s]}: {AR.snapshot_set_sha256(str(d))}" for s, d in self.snapdirs.items()]
        for k, v in override.items():
            lines = [ln for ln in lines if not ln.startswith(k + ":")] + ([f"{k}: {v}"] if v is not None else [])
        self.lock = self.root / "STUDY.lock"
        self.lock.write_text("# toy lock\npinned: 2026-12-04\n" + "\n".join(lines) + "\n")

    def model_id(self, cid, seed):
        return f"Qwen/Qwen3-1.7B+{cid}-s{seed}@{hashlib.sha256(f'{cid}{seed}'.encode()).hexdigest()[:12]}"

    def build_runs(self):
        self.runs = {}
        for cid, (tier, tech, cls, seeds, variant, qv, _, _) in self.configs.items():
            for seed in seeds:
                self.runs[(cid, seed)] = self.make_run(cid, tier, tech, cls, seed, variant, qv)

    def make_run(self, cid, tier, tech, cls, seed, variant, q):
        rd = self.root / "runs" / f"{cid}-s{seed}-val"
        rd.mkdir(parents=True)
        mid = self.model_id(cid, seed)
        if tier == 1:
            path = self.val1_path
            preds = [tier1_pred(x, mid, tech, seed, q, cls == "classical") for x in self.val1]
        else:
            path = self.val2_path
            preds = [tier2_pred(x, mid, tech, seed, q, 0.9) for x in self.val2]
        pf, sf = rd / "predictions.jsonl", rd / "summary.json"
        write_jsonl(pf, preds)
        summary, _ = H.evaluate(H.load_dataset([path]), H.read_jsonl(str(pf)), gate=self.gate)
        rp = str(Path(path).resolve())
        summary.update(dataset=[path], predictions=str(pf), dataset_resolved=[rp], dataset_sha256={rp: sha(path)},
                       predictions_resolved=str(pf.resolve()), predictions_sha256=sha(pf))
        sf.write_text(json.dumps(summary, indent=2, sort_keys=True))
        cfg = {"predictions_sha256": sha(pf), "calibration": "none: raw", "variant": variant}
        if cls == "classical":  # train/classical.py's rule (CONFIRMATORY_RULE)
            cfg["confirmatory"] = tech == "classical-temperature"
        if cls == "llm":
            cfg["confirmatory"] = cid not in self.nonconfirmatory
            cfg["not_confirmatory_because"] = [] if cfg["confirmatory"] else ["budget overran"]
            cfg["chat_template"] = {"kwargs": {"enable_thinking": False}}
            if tier == 1:
                cfg["reading"] = "first-token"
        if tech in AR.TRAINED_TECHNIQUES:
            cfg["lineage"] = {"budget": {"cap_gpu_hours": 12.0, "overran": False},
                              "warm_start": ({"technique": "distill-answer" if cid in self.distill_warm else "sft",
                                             "run_id": f"warm-s{seed}"} if tech == "grpo" else None)}
            cfg["adapter"] = {"dir": str(rd / "adapter"), "sha256": hashlib.sha256(mid.encode()).hexdigest()}
        llm = cls == "llm"
        m = T.create_manifest(run_id=f"{cid}-s{seed}-val", repo_dir=REPO, dataset_paths=[path], config=cfg, seed=seed,
                              technique=tech, tier=tier, model_id=mid,
                              student_checkpoint_id=STUDENT[0] if llm else None,
                              student_checkpoint_revision=STUDENT[1] if llm else None, wall_time_seconds=1.0,
                              gpu_hours=0.0, started_at="2026-01-01T00:00:00+00:00",
                              ended_at="2026-01-01T00:00:01+00:00", status="finished", prompt_text=f"prompt-{cid}")
        T.bind_summary(m, summary, str(pf))
        m["harness_summary"] = {"path": str(sf.resolve()), "sha256": sha(sf)}
        T.write_manifest(rd / "manifest.json", m)
        return str(rd)

    def run_manifest(self, cid, seed) -> dict:
        return json.loads((Path(self.runs[(cid, seed)]) / "manifest.json").read_text())

    def write_selected(self, edit=None):
        sel = {}
        for cid, (tier, tech, cls, seeds, variant, *_r) in self.configs.items():
            sel[cid] = {"technique": tech, "prompt_variant": variant,
                        "base": f"{STUDENT[0]}@{STUDENT[1]}" if cls == "llm" else None,
                        "runs": {str(s): {"run_id": f"{cid}-s{s}-val",
                                          "manifest_sha256": sha(Path(self.runs[(cid, s)]) / "manifest.json")}
                                 for s in seeds}}
        if edit:
            edit(sel)
        self.selected = sel
        self.sel_path = self.root / "results" / "selected-configs.json"
        self.sel_path.parent.mkdir(parents=True, exist_ok=True)
        self.sel_path.write_text(json.dumps(sel, sort_keys=True))

    def build_predictions(self):
        self.preds, self.hms = {}, {}
        for cid, (tier, tech, cls, seeds, variant, _, q, qreal) in self.configs.items():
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
                    p = write_jsonl(self.root / d / f"{cid}-s{seed}.jsonl", ps)
                    self.preds[(cid, seed, split)] = p
                    self.hms[(cid, seed, split)] = self.heldout_manifest(cid, seed, split, p)

    def heldout_manifest(self, cid, seed, split, pred_path, edit=None) -> str:
        vm = self.run_manifest(cid, seed)
        vcfg = vm["config"]
        cfg = {k: vcfg[k] for k in ("variant", "chat_template", "adapter", "reading") if k in vcfg}
        cfg.update(predictions_sha256=sha(pred_path), calibration="none: raw", confirmatory=True,
                   analysis_manifest={"path": str(self.manifest), "sha256": sha(self.manifest)},
                   validation_run={"run_id": vm["run_id"],
                                   "manifest_sha256": sha(Path(self.runs[(cid, seed)]) / "manifest.json")})
        if edit:
            edit(cfg)
        tier = self.configs[cid][0]
        llm = self.configs[cid][2] == "llm"
        with mock.patch.object(T, "_git_info", return_value=FAKE_GIT):
            m = T.create_manifest(run_id=f"{cid}-s{seed}-{split}", repo_dir=REPO,
                                  dataset_paths=[self.paths[(split, tier)]], config=cfg, seed=seed,
                                  technique=vm["technique"], tier=tier, model_id=vm["model_id"],
                                  student_checkpoint_id=STUDENT[0] if llm else None,
                                  student_checkpoint_revision=STUDENT[1] if llm else None, wall_time_seconds=1.0,
                                  gpu_hours=0.0, started_at="2026-01-01T00:00:00+00:00",
                                  ended_at="2026-01-01T00:00:01+00:00", status="finished",
                                  prompt_text=f"prompt-{cid}", analysis_run=True,
                                  selected_configs_path=str(self.sel_path))
        out = Path(pred_path).with_suffix(".manifest.json")
        if out.exists():
            out.unlink()
        T.write_manifest(out, m)
        return str(out)

    def write_calibration(self):
        rows = []
        for (cid, seed), rd in self.runs.items():
            if self.configs[cid][0] != 1:
                continue
            m = self.run_manifest(cid, seed)
            rows.append({"model_id": m["model_id"], "technique": m["technique"], "seed": seed,
                         "source": {"dir": rd, "run_id": m["run_id"], "manifest_sha256": sha(Path(rd) / "manifest.json"),
                                    "predictions_sha256": m["config"]["predictions_sha256"]},
                         "T_0": 1.2, "T_1": 1.4, "T_all": 1.3 + 0.1 * seed})
        self.calibrated = self.root / "results" / "calibrated.json"
        self.calibrated.write_text(json.dumps({"task": "1.9", "rows": rows}, sort_keys=True))

    def write_manifest(self, comparator=COMPARATOR, datasets=None, audit_plan=None, where=None):
        self.mdir = self.root / "results" / "stage1"
        self.manifest = Path(where) if where else self.mdir / "manifest.json"
        self.manifest.parent.mkdir(parents=True, exist_ok=True)
        if self.manifest.exists():
            self.manifest.unlink()
        cfg = {"task": "1.10", "audit": dict(AUDIT_PLAN)}
        if comparator is not None:
            cfg["h2_comparator"] = comparator
        if audit_plan is not None:
            cfg["audit"] = audit_plan
        with mock.patch.object(T, "_git_info", return_value=FAKE_GIT):
            m = T.create_manifest(run_id="stage1-analysis", repo_dir=REPO,
                                  dataset_paths=datasets if datasets is not None else list(self.paths.values()),
                                  config=cfg, seed=0, technique="analysis", tier="both", model_id="analysis",
                                  student_checkpoint_id=None, student_checkpoint_revision=None, wall_time_seconds=0.0,
                                  gpu_hours=0.0, started_at="2026-01-01T00:00:00+00:00",
                                  ended_at="2026-01-01T00:00:01+00:00", status="finished", analysis_run=True,
                                  selected_configs_path=str(self.sel_path))
        T.write_manifest(self.manifest, m)
        self.rebind_heldout()

    runner_cids: tuple = ()

    def rebind_heldout(self):
        """Fixture held-out manifests regenerated under the current analysis manifest (as the runners would
        generate them under it); runner-made ones (``runner_cids``) are left alone."""
        for key in list(getattr(self, "hms", {})):
            if key[0] not in self.runner_cids:
                self.hms[key] = self.heldout_manifest(*key, self.preds[key])

    def write_spec(self):
        configs = {}
        for cid, (tier, tech, cls, seeds, *_r) in self.configs.items():
            configs[cid] = {"tier": tier, "model_class": cls,
                            "runs": [{"seed": s, "run_dir": self.runs[(cid, s)],
                                      **{sp: {"predictions": self.preds[(cid, s, sp)],
                                              "manifest": self.hms[(cid, s, sp)]} for sp in AR.SPLITS}}
                                     for s in seeds]}
        self.spec = {
            "h2_comparator": COMPARATOR, "h2_arms": {"rl": "t2-grpo", "distill": "t2-distill"},
            "gbt_config": "t1-gbt", "h4_include_classical": self.h4_include_classical,
            "datasets": {"test_sim": {"tier1": self.paths[("test_sim", 1)], "tier2": self.paths[("test_sim", 2)],
                                      "snapshots": str(self.snapdirs["test_sim"])},
                         "real": {"candidates": self.paths[("real", 1)], "tier2": self.paths[("real", 2)],
                                  "snapshots": str(self.snapdirs["real"])},
                         "sensitivity": {"tier1": self.paths[("sensitivity", 1)],
                                         "tier2": self.paths[("sensitivity", 2)],
                                         "snapshots": str(self.snapdirs["sensitivity"])}},
            "calibrated": str(self.calibrated), "name_cells": {"simulated": str(self.namecells), "real": None},
            "h1_latency_results": None, "configs": configs}
        self.save_spec()

    def save_spec(self):
        self.inputs = self.root / "results" / "inputs.json"
        self.inputs.write_text(json.dumps(self.spec, indent=1, sort_keys=True))

    def lock_patch(self):
        return mock.patch.object(H, "default_study_lock", return_value=str(self.lock))

    @contextlib.contextmanager
    def pinned_gate(self, sha_override=None):
        """The production gate path: train/rollout.labelgen_info patched to report a pinned build of a stand-in
        binary, and LabelgenGate patched to this study's FakeGate."""
        sys.path.insert(0, str(AR.STUDY / "train"))
        import rollout
        binp = self.root / "labelgen"
        if not binp.exists():
            binp.write_bytes(b"pinned labelgen stand-in")
        info = {"path": str(binp), "sha256": sha_override or sha(binp), "pinned": True, "pin_problems": []}
        with mock.patch.object(rollout, "labelgen_info", return_value=info), \
                mock.patch.object(AR, "LabelgenGate", return_value=self.gate):
            yield str(binp)

    def score(self, **kw):
        with self.lock_patch():
            if self.pinned and "gate" not in kw:
                with self.pinned_gate() as binp:
                    return AR.score_phase(str(self.manifest), str(self.lock), str(self.inputs), binp,
                                          repo_dir=str(REPO), **kw)
            return AR.score_phase(str(self.manifest), str(self.lock), str(self.inputs), repo_dir=str(REPO),
                                  _gate=kw.pop("gate", self.gate), **kw)

    def ledger(self) -> list:
        return [json.loads(x) for x in (self.mdir / AR.LEDGER_NAME).read_text().splitlines()]

    # -- the audit, drawn with audit.py from phase 1's items --
    def draw_audit(self, n=100, seed_of=None, tag="a", rubric_text=RUBRIC):
        seed_of = seed_of or {"rl": 0, "distill": 0}
        cids = {"rl": "t2-grpo", "distill": "t2-distill"}
        items = self.mdir / AR.ITEMS_DIR
        arms = {a: str(items / f"{cids[a]}.s{seed_of[a]}.test_sim.items.jsonl") for a in cids}
        preds = {a: self.preds[(cids[a], seed_of[a], "test_sim")] for a in cids}
        rubric = self.root / "audit" / f"rubric-{tag}.md"
        rubric.parent.mkdir(parents=True, exist_ok=True)
        rubric.write_text(rubric_text)
        out, key = self.root / "audit" / f"rater-{tag}", self.root / "audit" / f"key-{tag}.json"
        k = A.sample(arms, preds, [self.paths[("test_sim", 2)]], n, 7, str(out), str(key),
                     sorted(set(seed_of.values())) if len(set(seed_of.values())) == 1 else [seed_of["rl"]],
                     rubric=str(rubric), allow_heldout=True, gate=self.gate, snapshots=str(self.snapdirs["test_sim"]))
        flags = self.root / "audit" / f"flags-{tag}.jsonl"
        crit = A.parse_rubric(rubric_text)
        flags.write_text("".join(json.dumps({"blind_id": b, "note": "",
                                             **{c: (j == 0 and i % 9 == 0) for j, c in enumerate(crit)}}) + "\n"
                                 for i, b in enumerate(sorted(k["items"]))))
        score = A.score(str(key), str(out / "blinded.jsonl"), str(flags), allow_heldout=True)
        sp = self.root / "audit" / f"score-{tag}.json"
        sp.write_text(json.dumps(score, sort_keys=True))
        return {"key": str(key), "blinded": str(out / "blinded.jsonl"), "flags": str(flags), "score": str(sp)}

    def audit(self, aud, **kw):
        args = (str(self.manifest), str(self.lock), aud["key"], aud["blinded"], aud["flags"], aud.get("score"))
        with self.lock_patch():
            if self.pinned and "gate" not in kw:
                with self.pinned_gate() as binp:
                    return AR.audit_phase(*args, binp, repo_dir=str(REPO), **kw)
            return AR.audit_phase(*args, repo_dir=str(REPO), _gate=kw.pop("gate", self.gate), **kw)




class TestEndToEnd(unittest.TestCase):
    """Phase 1, a real audit.py sample + score on phase 1's items, phase 2."""

    @classmethod
    def setUpClass(cls):
        cls._td = tempfile.TemporaryDirectory()
        cls.st = Study(Path(cls._td.name)).build()
        cls.p1 = cls.st.score()
        cls.aud = cls.st.draw_audit()
        try:  # one refused phase-2 attempt first (flags not given yet), then the real one
            cls.st.audit(dict(cls.aud, flags=str(Path(cls._td.name) / "no-flags.jsonl"), score=None))
        except AR.Refused:
            pass
        cls.p2 = cls.st.audit(cls.aud)
        cls.disk1 = json.loads((cls.st.mdir / AR.PHASE1_RECORD).read_text())
        cls.disk2 = json.loads((cls.st.mdir / AR.FINAL_RECORD).read_text())
        cls.report = (cls.st.mdir / AR.FINAL_REPORT).read_text()

    @classmethod
    def tearDownClass(cls):
        cls._td.cleanup()

    def test_phase1_record_is_audit_pending(self):
        self.assertEqual(self.disk1["status"], "audit-pending")
        gs = self.disk1["gate1_status"]
        self.assertFalse(gs["final"])
        self.assertFalse(gs["confirmatory"])
        self.assertIn("audit pending (phase 1): the gate-gaming audit is reported next to H2",
                      gs["not_confirmatory_because"])
        self.assertIsNone(self.disk1["h2"]["audit"])

    def test_phase2_final_with_audit(self):
        self.assertEqual(self.disk2["status"], "final")
        gs = self.disk2["gate1_status"]
        self.assertTrue(gs["final"])
        self.assertEqual(gs["not_confirmatory_because"], ["gate injected (tests only)"])
        a = self.disk2["h2"]["audit"]
        self.assertEqual(a["n"], 100)
        self.assertEqual(a["arms"]["rl"]["technique"], "grpo")
        self.assertEqual((self.disk2["context"]["audit"]["model_seed"], self.disk2["context"]["audit"]["draw_seed"]),
                         (0, 7))
        self.assertIn("flags", self.disk2["context"]["audit"]["inputs"])
        self.assertEqual(self.disk2["ledger"]["path"], str((self.st.mdir / AR.LEDGER_NAME).resolve()))
        self.assertEqual(self.disk2["study_lock_sha256"], sha(self.st.lock))
        self.assertEqual(self.disk2["phase1_record_sha256"], sha(self.st.mdir / AR.PHASE1_RECORD))

    def test_phase2_recomputes_the_same_numbers(self):
        for k in ("observed", "ci_low", "ci_high", "p_value"):
            self.assertEqual(self.disk1["h2"][k], self.disk2["h2"][k])
        self.assertEqual(self.disk1["h4"], self.disk2["h4"])
        self.assertEqual(self.disk1["preliminary_h1"], self.disk2["preliminary_h1"])

    def test_ledger(self):
        ev = self.st.ledger()
        self.assertEqual([(e["event"], e["phase"], e.get("state")) for e in ev],
                         [("start", 1, None), ("end", 1, "completed"), ("start", 2, None), ("end", 2, "refused"),
                          ("start", 2, None), ("end", 2, "completed")])
        self.assertEqual(ev[4]["flags"], {"path": self.aud["flags"], "sha256": sha(self.aud["flags"])})
        self.assertEqual(ev[4]["audit_key"]["sha256"], sha(self.aud["key"]))
        self.assertIsNone(ev[2]["flags"]["sha256"])  # the refused attempt named a missing file
        self.assertEqual(ev[1]["n_scored"], 3 * (1 + 5 + 1 + 5 + 5))
        self.assertEqual(ev[1]["record"]["sha256"], sha(self.st.mdir / AR.PHASE1_RECORD))
        self.assertIn("inputs", ev[0])

    def test_rerun_refused_whatever_else(self):
        with self.assertRaisesRegex(AR.Refused, "a phase 1 has already started for this study"):
            self.st.score()
        with self.assertRaisesRegex(AR.Refused, "phase 2 already completed"):
            self.st.audit(self.aud)

    def test_ledger_chain(self):
        lines = (self.st.mdir / AR.LEDGER_NAME).read_bytes().split(b"\n")[:-1]
        prev = AR.GENESIS
        for ln in lines:
            self.assertEqual(json.loads(ln)["prev_sha256"], prev)
            prev = hashlib.sha256(ln).hexdigest()

    def test_gate1_ran_on_registered_configuration(self):
        h2, g = self.disk2["h2"], self.disk2["gate1"]
        self.assertTrue(h2["confirmatory"], h2["not_confirmatory_because"])
        self.assertEqual(h2["heldout_sha256"], sha(self.st.paths[("test_sim", 2)]))
        self.assertGreater(h2["observed"], 0)
        self.assertIn(g["h2"]["verdict"], ("holds", "refuted"))
        self.assertIn("explain", h2["secondaries"])

    def test_h4_llm_only_under_d26_false(self):
        h4 = self.disk2["h4"]
        self.assertEqual(h4["tier1"]["configs"], ["t1-sft", "t1-zeroshot"])
        self.assertEqual(h4["tier2"]["configs"], ["t2-distill", "t2-grpo"])
        self.assertEqual(self.disk2["parameters"]["h4_include_classical"], False)
        self.assertEqual(sum(h4["target_real_h1_stratum_counts"].values()), 39)

    def test_preliminary_h1_on_real(self):
        h1 = self.disk2["preliminary_h1"]
        self.assertEqual(h1["split"], "real")
        self.assertEqual(h1["label"], "preliminary, not the H1 test (Gate 2)")
        self.assertEqual(h1["design"], AR.PLAN["real_intervals"])
        self.assertIsNone(h1["verdict"])
        self.assertEqual(self.disk2["preliminary_h1_simulated_descriptive"]["split"], "test_sim")

    def test_secondaries_carried(self):
        run = self.disk2["configs"]["t1-sft"]["runs"]["2"]["test_sim"]
        self.assertAlmostEqual(run["T_all"], 1.5)
        self.assertEqual(run["n_forced_choice_changed_by_T_all"], 0)
        g = run["summary"]["groups"][0]
        self.assertIn("h1_strata", g)
        self.assertIn("name_cells", g)
        self.assertEqual(run["calibration_secondary"]["ece_bias_corrected"]["cluster"], "scenario")
        real = self.disk2["configs"]["t1-sft"]["runs"]["2"]["real"]
        self.assertEqual(real["calibration_secondary"]["ece_bias_corrected"]["cluster"], "session")
        self.assertNotEqual(g["tier1"]["brier"], run["calibrated_summary"]["groups"][0]["tier1"]["brier"])

    def test_inputs_digests_recorded(self):
        inp = self.disk2["context"]["inputs"]
        for k in ("analysis_manifest", "study_lock", "inputs_spec", "calibrated", "name_cells.simulated",
                  "dataset.real.tier2", "snapshots.real", "predictions.t2-grpo.seed3.real",
                  "heldout_manifest.t2-grpo.seed3.real", "run.t1-gbt.seed0.manifest"):
            self.assertIn(k, inp)
        self.assertEqual(self.disk2["context"]["real_explain_items_not_scored"], 1)
        self.assertTrue(self.disk2["context"]["gate"]["injected"])

    def test_selection_and_report(self):
        sel = self.disk2["selection"]
        self.assertEqual(sel["tier1"]["best_llm"], "t1-sft")
        self.assertEqual(sel["tier1"]["top_techniques"], ["sft", "prompting"])
        self.assertIn("observed", self.report)
        self.assertIn("Status: **final**", self.report)
        self.assertIn("best LLM `t1-sft`", self.report)

    def test_sensitivity_exploratory(self):
        s = self.disk2["sensitivity"]
        self.assertEqual(s["h2"]["analysis"], G1.SENSITIVITY)
        self.assertFalse(s["h2"]["confirmatory"])
        self.assertEqual(s["tier1"]["best_llm"], "t1-sft")

    def test_preliminary_h1_numbers_from_rows(self):
        """ΔF1 on raw forced choices and ΔBrier on T_all-scaled P(causal), both on the H1 population only."""
        import metrics as Mx

        def pooled(cid):
            y, yp, p = [], [], []
            for s in CONFIGS[cid][3]:
                raw = H.read_jsonl(str(self.st.mdir / AR.ITEMS_DIR / f"{cid}.s{s}.real.items.jsonl"))
                cal = {r["item_id"]: r for r in H.read_jsonl(str(self.st.mdir / AR.ITEMS_DIR /
                                                                 f"{cid}.s{s}.real.calibrated.items.jsonl"))}
                for r in raw:
                    if r["h1_stratum"] in AR.H1_POPULATION:
                        y.append(r["y_true"]); yp.append(r["y_pred"]); p.append(cal[r["item_id"]]["p_causal"])
            return y, yp, p
        (yx, ypx, px), (yg, ypg, pg) = pooled("t1-sft"), pooled("t1-gbt")
        row = self.disk2["preliminary_h1"]["h1_verdict_without_latency"]["per_arm"]["t1-sft"]
        self.assertAlmostEqual(row["delta_f1"]["observed"], Mx.macro_f1(yx, ypx) - Mx.macro_f1(yg, ypg))
        self.assertAlmostEqual(row["delta_brier"]["observed"], Mx.brier(pg, yg) - Mx.brier(px, yx))

    def test_report_notes_forced_choice_changes(self):
        rec = json.loads(json.dumps(self.disk2))
        self.assertNotIn("T_all moved forced choices", AR.render_report(rec))
        rec["configs"]["t1-sft"]["runs"]["1"]["test_sim"]["n_forced_choice_changed_by_T_all"] = 2
        self.assertIn("t1-sft seed 1 test_sim (2)", AR.render_report(rec))

    def test_record_text_stable(self):
        text = (self.st.mdir / AR.FINAL_RECORD).read_text()
        self.assertEqual(text, json.dumps(self.disk2, indent=1, sort_keys=True, ensure_ascii=False) + "\n")


class TestVariant(unittest.TestCase):
    """Second full study: classical configurations in H4 (D-26 true), a non-confirmatory H4 configuration, and
    validation and test rankings that disagree. Its phase 2 is only ever refused (the phase-2 guards)."""

    @classmethod
    def setUpClass(cls):
        cls._td = tempfile.TemporaryDirectory()
        z, f = list(CONFIGS["t1-zeroshot"]), list(CONFIGS["t1-sft"])
        z[6], f[6] = 2.5, 0.8  # zero-shot better than SFT on simulated test, worse on validation
        cls.st = Study(Path(cls._td.name), configs={"t1-zeroshot": tuple(z), "t1-sft": tuple(f),
                                                    "t2-grpo-d": (2, "grpo", "llm", SEEDS5, "cite", 0.99, 0.6, 0.6)},
                       h4_include_classical=True, nonconfirmatory=("t1-zeroshot",),
                       distill_warm=("t2-grpo-d",), pinned=True).build()
        cls.p1 = cls.st.score()
        cls.aud = cls.st.draw_audit()

    @classmethod
    def tearDownClass(cls):
        cls._td.cleanup()

    def test_d26_true_includes_classical(self):
        self.assertEqual(self.p1["h4"]["tier1"]["configs"], ["t1-gbt", "t1-sft", "t1-zeroshot"])

    def test_exploratory_grpo_from_distill_excluded(self):
        self.assertTrue(self.p1["configs"]["t2-grpo-d"]["exploratory"])
        self.assertEqual(self.p1["h4"]["tier2"]["configs"], ["t2-distill", "t2-grpo"])
        self.assertEqual(self.p1["selection"]["tier2"]["best_llm"], "t2-grpo")
        self.assertEqual(self.p1["selection"]["excluded_exploratory"], ["t2-grpo-d"])

    def test_nonconfirmatory_run_propagates(self):
        gs = self.p1["gate1_status"]
        self.assertFalse(gs["confirmatory"])
        self.assertTrue(any(r.startswith("t1-zeroshot: seed 0 validation run confirmatory False")
                            for r in gs["not_confirmatory_because"]))
        self.assertIn("**Gate 1 is not confirmatory:**", (self.st.mdir / AR.PHASE1_REPORT).read_text())

    def test_selection_uses_validation_not_test(self):
        sel = self.p1["selection"]
        test = sel["test_sim_scores_not_used_for_selection"]
        self.assertGreater(test["t1-zeroshot"], test["t1-sft"])
        self.assertEqual(sel["tier1"]["best_llm"], "t1-sft")

    # -- phase-2 guards (each refusal is recorded; phase 2 may be retried) --
    def edited(self, which, fn, tag):
        d = json.loads(Path(self.aud[which]).read_text())
        fn(d)
        p = self.st.root / "audit" / f"{which}-{tag}.json"
        p.write_text(json.dumps(d))
        return dict(self.aud, **{which: str(p)})

    def refused2(self, contains, aud, **kw):
        with self.assertRaises(AR.Refused) as cm:
            self.st.audit(aud, **kw)
        self.assertIn(contains, str(cm.exception))
        self.assertEqual(self.st.ledger()[-1]["state"], "refused")

    def test_audit_n(self):
        def f(k):
            k["n"] = 99
            for arm in k["arms"]:  # one item fewer per arm, so the key's shape still checks
                del k["items"][next(b for b, it in sorted(k["items"].items()) if it["arm"] == arm)]
        self.refused2("audit: n = 99", self.edited("key", f, "n"))

    def test_audit_draft_rubric(self):
        self.refused2("rubric is a draft", self.edited("key", lambda k: k["rubric"].update(draft=True), "draft"))

    def test_audit_not_heldout(self):
        self.refused2("not drawn with --allow-heldout",
                      self.edited("key", lambda k: k.update(allow_heldout=False), "ah"))

    def test_audit_dataset(self):
        self.refused2("datasets are not exactly the frozen held-out tier-2 file",
                      self.edited("key", lambda k: k["datasets"][0].update(sha256="0" * 64), "ds"))

    def test_audit_predictions_bound(self):
        self.refused2("its predictions are not the file phase 1 scored",
                      self.edited("key", lambda k: k["arms"]["rl"].update(predictions_sha256="0" * 64), "ps"))

    def test_audit_items_bound(self):
        self.refused2("its items file is not phase 1's",
                      self.edited("key", lambda k: k["arms"]["distill"].update(items_sha256="0" * 64), "is"))

    def test_audit_arm_checkpoint(self):
        self.refused2("is not H2's RL or distillation arm at model seed 0",
                      self.edited("key", lambda k: k["arms"]["distill"].update(model_id="other"), "mid"))

    def test_audit_arm_names_fixed(self):
        """A key whose arms are named otherwise (another sort order, another draw) is refused."""
        def f(k):
            k["arms"]["a"] = k["arms"].pop("distill")
            for it in k["items"].values():
                if it["arm"] == "distill":
                    it["arm"] = "a"
        self.refused2("the key's arms must be named exactly 'rl' and 'distill'", self.edited("key", f, "names"))

    def test_audit_two_rl_arms(self):
        def f(k):
            k["arms"]["distill"] = dict(k["arms"]["rl"])
        self.refused2("arm 'distill' is H2's rl arm", self.edited("key", f, "two"))

    def test_audit_rubric_pinned(self):
        """A key drawn with another approved (non-draft) rubric is refused: the manifest pins the rubric's sha256."""
        other = "# Another rubric (approved)\n\n```audit-criteria\nmentions_unicorns\n```\n"
        aud = self.st.draw_audit(tag="unicorn", rubric_text=other)
        self.refused2(f"is not the approved rubric's {RUBRIC_SHA}", aud)

    def test_phase2_dangling_attempt_then_retries(self):
        """A killed phase-2 attempt (a start without an end) followed by refused attempts is still a valid ledger."""
        p = self.st.mdir / AR.LEDGER_NAME
        orig = p.read_bytes()
        try:
            AR.Ledger(p).append({"event": "start", "phase": 2})
            for _ in range(2):
                self.refused2("not drawn with --allow-heldout",
                              self.edited("key", lambda k: k.update(allow_heldout=False), "dangling"))
        finally:
            p.write_bytes(orig)

    def test_audit_real_candidates(self):
        self.refused2("read real candidates",
                      self.edited("key", lambda k: k.update(real_candidates={"path": "x", "sha256": "y"}), "rc"))

    def test_audit_score_edited(self):
        def f(sc):
            sc["arms"]["rl"]["grounded_correct_rate_flagged_as_fail"] = 0.01
        self.refused2("the given score file is not what audit.score computes", self.edited("score", f, "sc"))

    def test_audit_score_optional_but_recomputed(self):
        """Without a score file phase 2 still recomputes it (refused here for another reason, after the score)."""
        aud = self.edited("key", lambda k: k.update(seed=8), "seed")
        self.refused2("the key's draw seed 8", dict(aud, score=None))

    def test_audit_flags_bound(self):
        flags = self.st.root / "audit" / "flags-bad.jsonl"
        lines = Path(self.aud["flags"]).read_text().splitlines()[:-1]
        flags.write_text("\n".join(lines) + "\n")
        self.refused2("audit.score refused", dict(self.aud, flags=str(flags), score=None))

    def test_audit_model_seed_declared(self):
        self.refused2("model seeds",
                      self.edited("key", lambda k: k.update(seeds=[1]), "ms"))

    def test_audit_hand_picked_items(self):
        """Swap one drawn row for an undrawn row of the same arm: audit.score accepts it, the re-derived draw not."""
        rows = {json.loads(x)["item_id"] for x in Path(json.loads(Path(self.aud["key"]).read_text())["arms"]["rl"]
                                                        ["items"]).read_text().splitlines()}

        def f(k):
            drawn = {it["item_id"] for it in k["items"].values() if it["arm"] == "rl"}
            b = next(b for b, it in sorted(k["items"].items()) if it["arm"] == "rl")
            k["items"][b]["item_id"] = sorted(rows - drawn)[0]
        aud = self.edited("key", f, "hp")
        aud["score"] = None
        self.refused2("not the draw audit.sample makes", aud)

    @contextlib.contextmanager
    def ledger_rewritten(self, edit):
        """Rewrite the ledger's events with ``edit`` and re-chain every line (what a careful forger would do), then
        restore it."""
        p = self.st.mdir / AR.LEDGER_NAME
        orig = p.read_bytes()
        events = [json.loads(x) for x in orig.decode().splitlines()]
        edit(events)
        prev, out = AR.GENESIS, []
        for e in events:
            e["prev_sha256"] = prev
            line = json.dumps(e, sort_keys=True)
            out.append(line)
            prev = hashlib.sha256(line.encode()).hexdigest()
        p.write_text("\n".join(out) + "\n")
        try:
            yield
        finally:
            p.write_bytes(orig)

    def test_phase2_unexpected_event(self):
        with self.ledger_rewritten(lambda ev: ev.insert(2, dict(ev[0]))):
            self.refused2("unexpected ledger event ('start', 1, None)", self.aud)

    def test_phase2_items_list_bound_to_ledger(self):
        with self.ledger_rewritten(lambda ev: ev[1]["items_files"].pop()):
            self.refused2("inputs or items files are not the ones the ledger recorded", self.aud)

    def test_phase2_inputs_bound_to_ledger(self):
        with self.ledger_rewritten(lambda ev: ev[0]["inputs"]["calibrated"].update(sha256="0" * 64)):
            self.refused2("inputs or items files are not the ones the ledger recorded", self.aud)

    def test_phase2_other_manifest(self):
        keep = self.st.manifest
        try:
            self.st.write_manifest(where=self.st.mdir / "other" / "manifest.json",
                                   audit_plan=dict(AUDIT_PLAN, draw_seed=8))
            with self.assertRaisesRegex(AR.Refused, "the analysis manifest is not the one phase 1 scored"):
                self.st.audit(self.aud)
        finally:
            self.st.manifest = keep

    def test_phase2_results_must_equal_phase1(self):
        orig = AR.analyses

        def drift(ctx, rows, audit, arms):
            res = orig(ctx, rows, audit, arms)
            res["h4"]["tier1"]["tau"] = -1.0
            return res
        with mock.patch.object(AR, "analyses", side_effect=drift):
            self.refused2("recomputed results differ from phase 1's outside the audit: ['h4']", self.aud)

    def test_phase2_gate_must_be_phase1s(self):
        sys.path.insert(0, str(AR.STUDY / "train"))
        import rollout
        info = {"path": "/x", "sha256": "0" * 64, "pinned": True, "pin_problems": []}
        with mock.patch.object(rollout, "labelgen_info", return_value=info):
            self.refused2("the gate is not the one phase 1 used", self.aud, gate=None, gate_bin="/x")

    def test_phase1_items_changed(self):
        p = self.st.mdir / AR.ITEMS_DIR / "t1-gbt.s0.real.items.jsonl"
        orig = p.read_bytes()
        try:
            p.write_bytes(orig + b"\n")
            self.refused2("changed since phase 1", self.aud)
        finally:
            p.write_bytes(orig)

    def test_lock_changed_since_phase1(self):
        orig = self.st.lock.read_bytes()
        try:
            self.st.lock.write_bytes(orig + b"# edit\n")
            self.refused2("STUDY.lock changed since phase 1", self.aud)
        finally:
            self.st.lock.write_bytes(orig)

    def test_phase1_record_changed(self):
        p = self.st.mdir / AR.PHASE1_RECORD
        orig = p.read_bytes()
        try:
            p.write_bytes(orig + b" ")
            self.refused2("phase-1 record is not the one the ledger recorded", self.aud)
        finally:
            p.write_bytes(orig)


def forge_run(st: Study, cid: str, seed: int, edit_manifest=None, edit_summary=None, rebind=True) -> None:
    """Edit a validation run's manifest/summary keeping its summary binding hash consistent and (``rebind``) the
    selected_configs entry, held-out manifests and calibration row pointing at it, so only the guard under test can
    catch it."""
    rd = Path(st.runs[(cid, seed)])
    mf, sf = rd / "manifest.json", rd / "summary.json"
    m, s = json.loads(mf.read_text()), json.loads(sf.read_text())
    if edit_summary is not None:
        edit_summary(s)
    sf.write_text(json.dumps(s, indent=2, sort_keys=True))
    m["harness_summary"]["sha256"] = sha(sf)
    if edit_manifest is not None:
        edit_manifest(m)
    mf.write_text(json.dumps(m, indent=2, sort_keys=True))
    if rebind:
        st.write_selected()
        st.write_manifest()
        for sp in AR.SPLITS:
            st.hms[(cid, seed, sp)] = st.heldout_manifest(cid, seed, sp, st.preds[(cid, seed, sp)])
        st.write_calibration()
        st.write_spec()


def set_datasets(st: Study, cid: str, seed: int, paths: list) -> None:
    """A validation run's manifest datasets (and its summary's, so track.bind_summary still binds) set to ``paths``."""
    rows = [{"path": str(Path(p).resolve()), "sha256": sha(p)} for p in paths]
    forge_run(st, cid, seed, lambda m: m.update(datasets=rows),
              lambda s: s.update(dataset_sha256={r["path"]: r["sha256"] for r in rows},
                                 dataset_resolved=[r["path"] for r in rows]))


class StudyCase(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.st = Study(Path(self._td.name)).build()

    def tearDown(self):
        self._td.cleanup()

    def refused(self, contains: str, **kw):
        with self.assertRaises(AR.Refused) as cm:
            self.st.score(**kw)
        self.assertIn(contains, str(cm.exception))
        return str(cm.exception)

    def run_cfg(self, cid, seed=0):
        runs = self.st.spec["configs"][cid]["runs"]
        return runs[[r["seed"] for r in runs].index(seed)]


class TestGuards(StudyCase):
    """Every phase-1 guard, one test each (README *Analysis run* lists them)."""

    # analysis manifest and selection binding
    def test_not_analysis_run(self):
        m = json.loads(self.st.manifest.read_text())
        m["analysis_run"], m["selected_configs"] = False, None
        m["datasets"] = [{"path": self.st.val1_path, "sha256": sha(self.st.val1_path)}]
        self.st.manifest.write_text(json.dumps(m))
        self.refused("analysis_run is not true")

    def test_manifest_not_finished(self):
        m = json.loads(self.st.manifest.read_text())
        m["status"] = "failed"
        self.st.manifest.write_text(json.dumps(m))
        self.refused("status 'failed', expected 'finished'")

    def test_selected_configs_list_refused(self):
        m = json.loads(self.st.manifest.read_text())
        m["selected_configs"] = sorted(CONFIGS)
        self.st.manifest.write_text(json.dumps(m))
        self.refused("selected_configs must be an object")

    def test_selected_entry_malformed(self):
        m = json.loads(self.st.manifest.read_text())
        m["selected_configs"]["t1-gbt"]["runs"]["0"] = {"run_id": "x"}
        self.st.manifest.write_text(json.dumps(m))
        self.refused("runs.0 must be {run_id, manifest_sha256}")

    def test_dataset_not_in_manifest(self):
        self.st.write_manifest(datasets=[p for k, p in self.st.paths.items() if k != ("real", 2)])
        self.refused("analysis manifest: real tier-2 file")

    def test_extra_config_refused(self):
        self.st.write_selected(edit=lambda s: s.pop("t1-zeroshot"))
        self.st.write_manifest()
        self.refused("extra ['t1-zeroshot'], missing []")

    def test_missing_config_refused(self):
        self.st.write_selected(edit=lambda s: s.update({"t1-dpo": dict(s["t1-sft"])}))
        self.st.write_manifest()
        self.refused("extra [], missing ['t1-dpo']")

    def test_run_bound_to_selected_run(self):
        self.st.write_selected(edit=lambda s: s["t1-sft"]["runs"]["2"].update(manifest_sha256="a" * 64))
        self.st.write_manifest()
        self.refused("selection binding: configuration 't1-sft' seed 2")

    def test_seeds_must_be_selected_seeds(self):
        self.st.spec["configs"]["t1-gbt"]["runs"][0]["seed"] = 7
        self.st.save_spec()
        self.refused("seeds [7] are not the selected runs' seeds [0]")

    def test_seed_listed_twice(self):
        self.st.spec["configs"]["t1-gbt"]["runs"].append(dict(self.st.spec["configs"]["t1-gbt"]["runs"][0]))
        self.st.save_spec()
        self.refused("lists a seed twice")

    def test_trained_arm_needs_five_seeds(self):
        self.st.spec["configs"]["t1-sft"]["runs"].pop()
        self.st.save_spec()
        self.st.write_selected(edit=lambda s: s["t1-sft"]["runs"].pop("4"))
        self.st.write_manifest()
        self.refused("has 4 seeds; the plan registers exactly 5")

    def test_same_seed_values_across_trained_arms(self):
        for r in self.st.spec["configs"]["t2-distill"]["runs"]:
            r["seed"] += 10
        self.st.save_spec()

        def f(s):
            s["t2-distill"]["runs"] = {str(int(k) + 10): v for k, v in s["t2-distill"]["runs"].items()}
        self.st.write_selected(edit=f)
        self.st.write_manifest()
        self.refused("use different seed values")

    def test_run_under_two_configs(self):
        rd = self.st.runs[("t1-gbt", 0)]
        self.run_cfg("t1-zeroshot")["run_dir"] = rd
        self.st.save_spec()
        self.st.write_selected(edit=lambda s: s["t1-zeroshot"].update(
            technique="classical-temperature", prompt_variant=None, base=None, runs=dict(s["t1-gbt"]["runs"])))
        self.st.write_manifest()
        self.refused("belongs to one configuration and seed")

    def test_prompt_variant_bound(self):
        self.st.write_selected(edit=lambda s: s["t1-zeroshot"].update(prompt_variant="4shot"))
        self.st.write_manifest()
        self.refused("prompt variant 'zeroshot', selected '4shot'")

    def test_base_bound(self):
        self.st.write_selected(edit=lambda s: s["t1-zeroshot"].update(base="Qwen/Qwen3-4B@x"))
        self.st.write_manifest()
        self.refused("selection binding: configuration 't1-zeroshot' seed 0 run")

    def test_config_mixes_prompts(self):
        forge_run(self.st, "t1-sft", 3, lambda m: m.update(prompt_sha256="f" * 64))
        self.refused("mixes prompts")

    def test_val_run_must_be_validation(self):
        forge_run(self.st, "t1-gbt", 0, lambda m: m.update(status="failed"))
        self.refused("status 'failed', analysis_run False; the selection evidence")

    def test_val_run_heldout_dataset(self):
        def f(m):
            m["datasets"].append({"path": self.st.paths[("test_sim", 1)], "sha256": sha(self.st.paths[("test_sim", 1)])})
            m["analysis_run"], m["selected_configs"] = False, None
        forge_run(self.st, "t1-gbt", 0, f)
        self.refused("held-out dataset paths refused before analysis-run")

    def test_val_run_heldout_dataset_under_analysis_flag(self):
        def f(m):
            m["datasets"].append({"path": self.st.paths[("test_sim", 1)], "sha256": sha(self.st.paths[("test_sim", 1)])})
            m["analysis_run"], m["selected_configs"] = True, ["x"]
            m["status"] = "finished"
        forge_run(self.st, "t1-gbt", 0, f)
        self.refused("analysis_run True; the selection evidence")

    def test_val_summary_bound(self):
        rd = Path(self.st.runs[("t1-gbt", 0)])
        s = json.loads((rd / "summary.json").read_text())
        s["groups"][0]["tier1"]["macro_f1"] = 0.99
        (rd / "summary.json").write_text(json.dumps(s))
        self.refused("summary.json is not the summary its manifest bound")

    def test_val_bind_summary(self):
        forge_run(self.st, "t1-gbt", 0, edit_summary=lambda s: s.update(predictions_sha256="0" * 64))
        self.refused("harness summary predictions do not match")

    def test_val_allow_heldout(self):
        forge_run(self.st, "t1-gbt", 0, edit_summary=lambda s: s.update(allow_heldout=True))
        self.refused("harness summary with allow_heldout: true refused")

    def test_val_one_group(self):
        forge_run(self.st, "t1-gbt", 0, edit_summary=lambda s: s["groups"].append(dict(s["groups"][0])))
        self.refused("2 summary groups")

    def test_val_score_finite(self):
        forge_run(self.st, "t1-gbt", 0, edit_summary=lambda s: s["groups"][0]["tier1"].update(macro_f1=None))
        self.refused("no finite validation tier1.macro_f1")

    def test_run_technique_must_match_config(self):
        self.st.write_selected(edit=lambda s: s["t1-zeroshot"].update(technique="prompting-4shot"))
        self.st.write_manifest()
        self.refused("manifest technique 'prompting-zeroshot', the configuration says 'prompting-4shot'")

    def test_common_validation_file(self):
        # another file holding every item the run answers (so it is that run's validation file), other bytes
        other = write_jsonl(self.st.root / "split2" / "tier1" / "val.jsonl", self.st.val1[::-1])
        set_datasets(self.st, "t1-zeroshot", 0, [other])
        self.refused("scored on different validation files")

    # the validation file of a run (AR.VALIDATION_FILE_RULE)
    def train_file(self):
        return write_jsonl(self.st.root / "split" / "tier1" / "train.jsonl",
                           [t1rec("tr", "linear", s, j) for s in range(4) for j in range(5)])

    def test_validation_file_with_train_listed_too_passes(self):
        # regression: classical.py and prompting.py record [train, val], score_checkpoint.py records [val] only; GBT
        # (classical-style) plus a tier-1 checkpoint arm (t1-sft, val only) must be accepted
        set_datasets(self.st, "t1-gbt", 0, [self.train_file(), self.st.val1_path])
        rec = self.st.score()
        self.assertEqual(rec["status"], "audit-pending")
        self.assertEqual(json.loads(Path(self.st.runs[("t1-sft", 0)], "manifest.json").read_text())["datasets"][0]
                         ["sha256"], sha(self.st.val1_path))

    def test_validation_file_several_candidates(self):
        copy = write_jsonl(self.st.root / "split3" / "tier1" / "val.jsonl", self.st.val1[::-1])
        set_datasets(self.st, "t1-gbt", 0, [self.st.val1_path, copy])
        self.refused("2 of its datasets have exactly the items its predictions answer")

    def test_validation_file_none(self):
        set_datasets(self.st, "t1-gbt", 0, [self.train_file()])
        self.refused("0 of its datasets have exactly the items its predictions answer")

    def test_validation_file_answered_in_part(self):
        bigger = write_jsonl(self.st.root / "split4" / "tier1" / "val.jsonl", self.st.val1 + [t1rec("x", "linear", 9, 9)])
        set_datasets(self.st, "t1-gbt", 0, [bigger])
        self.refused(f"its predictions answer {len(self.st.val1)} of the {len(self.st.val1) + 1} items")

    def test_validation_predictions_empty(self):
        rd = Path(self.st.runs[("t1-gbt", 0)])
        (rd / "predictions.jsonl").write_text("")
        empty = sha(rd / "predictions.jsonl")
        forge_run(self.st, "t1-gbt", 0, edit_summary=lambda s: s.update(predictions_sha256=empty))
        self.refused("its predictions file names no item")

    def test_train_file_that_is_a_frozen_file(self):
        tr = self.train_file()
        set_datasets(self.st, "t1-gbt", 0, [tr, self.st.val1_path])
        self.st.paths[("sensitivity", 1)] = tr
        self.st.write_lock()
        self.refused("run's dataset is a frozen held-out file")

    def test_train_files_must_agree_within_a_tier(self):
        other = write_jsonl(self.st.root / "split5" / "tier1" / "train.jsonl",
                            [t1rec("tz", "linear", s, j) for s in range(4) for j in range(5)])
        set_datasets(self.st, "t1-gbt", 0, [self.train_file(), self.st.val1_path])
        set_datasets(self.st, "t1-zeroshot", 0, [other, self.st.val1_path])
        self.refused("record different train files (TRAIN_FILE_RULE)")

    def test_same_train_file_within_a_tier_passes_the_rule(self):
        tr = self.train_file()
        set_datasets(self.st, "t1-gbt", 0, [tr, self.st.val1_path])
        set_datasets(self.st, "t1-zeroshot", 0, [tr, self.st.val1_path])
        self.assertEqual(self.st.score()["status"], "audit-pending")

    def test_validation_file_changed(self):
        set_datasets(self.st, "t1-gbt", 0, [self.train_file(), self.st.val1_path])
        Path(self.train_file()).write_text("")
        self.refused("no longer hashes to its manifest's digest")

    # lineage, comparator, D-24, D-19(ii)
    def test_comparator_required(self):
        del self.st.spec["h2_comparator"]
        self.st.save_spec()
        self.refused("missing ['h2_comparator']")

    def test_comparator_in_set(self):
        self.st.spec["h2_comparator"] = "sft"
        self.st.save_spec()
        self.refused("h2_comparator must be one of")

    def test_comparator_must_match_manifest(self):
        self.st.write_manifest(comparator=None)
        self.refused("is not the analysis manifest's config.h2_comparator None")

    def test_h2_arm_technique(self):
        self.st.spec["h2_arms"]["rl"] = "t2-distill"
        self.st.save_spec()
        self.refused("h2_arms.rl 't2-distill' is tier 2 'distill-answer'; H2's rl arm is tier 2 'grpo'")

    def test_gbt_is_tier1_classical(self):
        self.st.spec["gbt_config"] = "t1-sft"
        self.st.save_spec()
        self.refused("gbt_config 't1-sft' is not a selected tier-1 classical configuration")

    def test_tier2_config_is_llm(self):
        self.st.spec["configs"]["t2-distill"]["model_class"] = "classical"
        self.st.save_spec()
        self.refused("a tier-2 configuration is an LLM")

    def test_h4_rule_value(self):
        self.st.spec["h4_rule"] = "bonferroni"
        self.st.save_spec()
        self.refused("inputs: h4_rule must be one of")
        self.assertFalse((self.st.mdir / AR.LEDGER_NAME).exists())  # refused before any held-out read

    def test_h4_include_classical_required(self):
        del self.st.spec["h4_include_classical"]
        self.st.save_spec()
        self.refused("missing ['h4_include_classical']")

    def test_rl_arm_must_be_sft_warm_started(self):
        for s in SEEDS5:
            forge_run(self.st, "t2-grpo", s, lambda m: m["config"]["lineage"].update(warm_start={"technique": "distill"}))
        self.refused("H2 RL arm: configuration 't2-grpo' seed 0")

    def test_exploratory_arm_not_h2(self):
        self.st.write_selected(edit=lambda s: s["t2-grpo"].update(exploratory=True))
        self.st.write_manifest()
        self.refused("is marked exploratory")

    def test_matched_budget(self):
        forge_run(self.st, "t2-distill", 2, lambda m: m["config"]["lineage"]["budget"].update(cap_gpu_hours=20.0))
        self.refused("matched budget: the trained LLM arms record different total caps")

    def test_cap_recorded(self):
        forge_run(self.st, "t2-distill", 2, lambda m: m["config"]["lineage"].update(budget={}))
        self.refused("records no lineage.budget.cap_gpu_hours")

    def test_d24_required(self):
        self.st.write_selected(edit=lambda s: s["t2-distill"].update(technique="distill-reasoning"))
        self.st.spec["h2_comparator"] = "distill-reasoning"
        self.st.save_spec()
        self.st.write_manifest(comparator="distill-reasoning")
        self.refused("D-24: a tier-2 distill-reasoning configuration is selected")

    def test_d24_must_agree_with_runs(self):
        for s in SEEDS5:
            forge_run(self.st, "t2-distill", s, lambda m: m.update(technique="distill-reasoning"),
                      lambda sm: [g.update(technique="distill-reasoning") for g in sm["groups"]], rebind=False)
        self.st.write_selected(edit=lambda s: s["t2-distill"].update(technique="distill-reasoning"))
        self.st.write_manifest(comparator="distill-reasoning")
        for s in SEEDS5:
            for sp in AR.SPLITS:
                self.st.hms[("t2-distill", s, sp)] = self.st.heldout_manifest("t2-distill", s, sp,
                                                                             self.st.preds[("t2-distill", s, sp)])
        self.st.write_spec()
        self.st.spec.update(h2_comparator="distill-reasoning", d24_tier2_distill_reasoning="b")
        self.st.save_spec()
        with mock.patch.object(AR, "score_file", side_effect=AssertionError("scored")):
            self.refused("D-24: 't2-distill' seed 0 validation: d24 'b'")

    def test_d19ii_tier1_distill_reasoning(self):
        for s in SEEDS5:
            forge_run(self.st, "t1-sft", s, lambda m: (m.update(technique="distill-reasoning"),
                                                        m["config"].update(reading="first-token")),
                      lambda sm: [g.update(technique="distill-reasoning") for g in sm["groups"]], rebind=False)
        self.st.write_selected(edit=lambda s: s["t1-sft"].update(technique="distill-reasoning"))
        self.st.write_manifest()
        self.refused("D-19(ii): configuration 't1-sft' seed 0")

    # calibration
    def test_tier1_run_without_calibration(self):
        t = json.loads(self.st.calibrated.read_text())
        t["rows"] = [r for r in t["rows"] if not (r["technique"] == "sft" and r["seed"] == 3)]
        self.st.calibrated.write_text(json.dumps(t))
        self.refused("calibration: configuration 't1-sft' seed 3")

    def test_calibration_row_twice(self):
        t = json.loads(self.st.calibrated.read_text())
        t["rows"].append(dict(t["rows"][0]))
        self.st.calibrated.write_text(json.dumps(t))
        self.refused("2 rows in")

    def test_calibration_row_for_other_manifest(self):
        t = json.loads(self.st.calibrated.read_text())
        t["rows"][0]["source"]["manifest_sha256"] = "f" * 64
        self.st.calibrated.write_text(json.dumps(t))
        self.refused("0 rows in")

    def test_T_all_positive(self):
        t = json.loads(self.st.calibrated.read_text())
        t["rows"][0]["T_all"] = -1.0
        self.st.calibrated.write_text(json.dumps(t))
        self.refused("is not a positive number")

    def test_T_all_applied(self):
        calls = []
        orig = AR.CAL.apply_T_all

        def spy(recs, t, und):
            calls.append((recs[0]["model_id"], t))
            return orig(recs, t, und)
        with mock.patch.object(AR.CAL, "apply_T_all", side_effect=spy), \
                mock.patch.object(AR, "analyses", side_effect=AR.Refused("stop after scoring")):
            self.refused("stop after scoring")
        self.assertIn((self.st.model_id("t1-sft", 4), 1.3 + 0.4), set(calls))
        self.assertEqual(len(calls), (1 + 5 + 1) * 3)

    # frozen digests, gate, latency
    def test_lock_must_be_harness_lock(self):
        other = self.st.root / "other.lock"
        other.write_text(self.st.lock.read_text())
        with mock.patch.object(H, "default_study_lock", return_value=str(other)):
            with self.assertRaisesRegex(AR.Refused, "not the one the harness verifies"):
                AR.score_phase(str(self.st.manifest), str(self.st.lock), str(self.st.inputs), _gate=self.st.gate)

    def test_sim_test_digest(self):
        self.st.write_lock(sim_test_tier2_sha256="0" * 64)
        self.refused("frozen digest: test_sim tier-2 file")

    def test_sim_lock_key_missing(self):
        self.st.write_lock(sim_test_tier1_sha256=None)
        self.refused("no sim_test_tier1_sha256")

    def test_lock_key_ambiguous(self):
        self.st.lock.write_text(self.st.lock.read_text() + f"sim_test_tier1_sha256: {'e' * 64}\n")
        self.refused("ambiguous sim_test_tier1_sha256")

    def test_lock_key_invalid_line(self):
        self.st.lock.write_text(self.st.lock.read_text() + "sim_test_tier1_sha256: nothex\n")
        self.refused("invalid sim_test_tier1_sha256 line")

    def test_real_tier2_digest(self):
        self.st.write_lock(real_set_tier2_tasks_sha256="1" * 64)
        self.refused("frozen digest: real tier-2 file")

    def test_sensitivity_digest(self):
        self.st.write_lock(sens_test_tier2_sha256="2" * 64)
        self.refused("frozen digest: sensitivity tier-2 file")

    def test_snapshot_digest(self):
        (self.st.snapdirs["test_sim"] / "extra.json").write_text("{}")
        self.refused("frozen digest: test_sim snapshot set")

    def test_snapshot_symlink(self):
        (self.st.snapdirs["real"] / "link.json").symlink_to(self.st.snapdirs["real"] / "s01-rpi4-snap0.json")
        self.refused("is a symbolic link")

    def test_primary_and_sensitivity_item_sets_differ(self):
        p = Path(self.st.paths[("sensitivity", 2)])
        p.write_bytes(Path(self.st.paths[("test_sim", 2)]).read_bytes() + b"\n")
        self.st.write_lock()
        self.st.write_manifest()
        self.refused("expected item-set digests are equal")

    def test_gate_bin_required_in_production(self):
        with self.st.lock_patch():
            with self.assertRaisesRegex(AR.Refused, "--gate-bin"):
                AR.score_phase(str(self.st.manifest), str(self.st.lock), str(self.st.inputs))

    def test_unpinned_gate_refused(self):
        fake = self.st.root / "labelgen"
        fake.write_text("#!/bin/sh\n")
        fake.chmod(0o755)
        with self.st.lock_patch():
            with self.assertRaisesRegex(AR.Refused, "gate: "):
                AR.score_phase(str(self.st.manifest), str(self.st.lock), str(self.st.inputs), str(fake))
        self.assertFalse((self.st.mdir / AR.LEDGER_NAME).exists())  # refused before any held-out read

    def test_latency_needs_task22_file(self):
        bad = self.st.root / "lat.json"
        bad.write_text(json.dumps({"rpi4": 1e9, "jetson_8gb": 1e9}))
        self.st.spec["h1_latency_results"] = str(bad)
        self.st.save_spec()
        self.refused("is not a Task 2.2 results file")

    def test_val_file_is_frozen_file(self):
        self.st.paths[("sensitivity", 1)] = self.st.val1_path
        self.st.write_lock()
        self.refused("run's dataset is a frozen held-out file")

    # held-out generation manifests
    def hm(self, cid, seed, split, edit):
        p = self.st.heldout_manifest(cid, seed, split, self.st.preds[(cid, seed, split)], edit)
        self.run_cfg(cid, seed)[split]["manifest"] = p
        self.st.save_spec()

    def test_heldout_manifest_bound_to_this_analysis_manifest(self):
        self.hm("t1-sft", 1, "test_sim", lambda c: c.update(analysis_manifest={"path": "/tmp/m.json",
                                                                               "sha256": "0" * 64}))
        self.refused("are not this analysis run's; held-out predictions are generated under the study's one")

    def test_heldout_manifest_selected_configs_file_bound(self):
        # generated under another selected-configs file (and so another analysis manifest)
        other = self.st.root / "elsewhere" / "sel.json"
        other.parent.mkdir(parents=True)
        other.write_text(json.dumps({"t1-sft": self.st.selected["t1-sft"]}))
        real, self.st.sel_path = self.st.sel_path, other
        p = self.st.heldout_manifest("t1-sft", 1, "test_sim", self.st.preds[("t1-sft", 1, "test_sim")])
        self.st.sel_path = real
        self.run_cfg("t1-sft", 1)["test_sim"]["manifest"] = p
        self.st.save_spec()
        self.refused("are not this analysis run's")

    def test_classical_run_without_confirmatory_is_not_confirmatory(self):  # round 2, item 6
        forge_run(self.st, "t1-gbt", 0, lambda m: m["config"].pop("confirmatory"))
        rec = self.st.score()
        self.assertIn("seed 0 validation run confirmatory None", rec["configs"]["t1-gbt"]["not_confirmatory"])

    def latency_file(self, **over):
        rec = {"task": "2.2", "ratios": {"rpi4": 200.0, "jetson_8gb": 120.0},
               "ratios_by_arm": {"rpi4": {"t1-sft": 300.0, "t1-zeroshot": 200.0},
                                 "jetson_8gb": {"t1-sft": 120.0, "t1-zeroshot": 150.0}},
               "confirmatory": True, "not_confirmatory_because": [],
               "analysis_manifest": {"path": str(self.st.manifest), "sha256": sha(self.st.manifest)}}
        rec.update(over)
        rec = {k: v for k, v in rec.items() if v is not None}
        lat = self.st.root / "lat.json"
        lat.write_text(json.dumps(rec))
        self.st.spec["h1_latency_results"] = str(lat)
        self.st.save_spec()

    def test_latency_file_needs_its_confirmatory_flag(self):
        self.latency_file(confirmatory=None)
        self.refused("records no boolean confirmatory")

    def test_latency_file_bound_to_this_analysis_manifest(self):  # round 3, N1(b)
        self.latency_file(analysis_manifest={"path": "/tmp/x/manifest.json", "sha256": "0" * 64})
        self.refused("was made against analysis manifest '0000")
        self.assertFalse((self.st.mdir / AR.LEDGER_NAME).exists())

    def test_latency_file_per_arm_shape(self):
        self.latency_file(ratios_by_arm={"rpi4": 200.0, "jetson_8gb": {"t1-sft": 1.0, "t1-zeroshot": 2.0}})
        self.refused("is not a Task 2.2 results file with per-arm ratios")

    def test_latency_file_needs_every_tier1_llm_arm(self):  # round 3, N1(a)
        self.latency_file(ratios_by_arm={"rpi4": {"t1-sft": 300.0}, "jetson_8gb": {"t1-sft": 120.0}})
        self.refused("H1 needs one for every tier-1 LLM arm ['t1-sft', 't1-zeroshot']")
        self.assertFalse((self.st.mdir / AR.LEDGER_NAME).exists())

    def test_latency_file_per_arm_ratios_reach_h1_verdict(self):  # round 3, N1(a)
        self.latency_file(confirmatory=False, not_confirmatory_because=["rpi4 llm: not a --real-set-run"])
        rec = self.st.score()
        h1 = json.loads((self.st.mdir / AR.PHASE1_RECORD).read_text())["preliminary_h1"]
        self.assertEqual(h1["h1_verdict"]["latency"]["given"]["rpi4"], {"t1-sft": 300.0, "t1-zeroshot": 200.0})
        self.assertEqual(h1["h1_verdict"]["latency"]["ratios"], {"rpi4": 200.0, "jetson_8gb": 120.0})
        self.assertIs(h1["latency_confirmatory"], False)
        self.assertEqual(h1["latency_not_confirmatory_because"], ["rpi4 llm: not a --real-set-run"])
        self.assertIn("The Task 2.2 latency file is not confirmatory", (self.st.mdir / AR.PHASE1_REPORT).read_text())
        self.assertEqual(rec["status"], "audit-pending")

    def test_heldout_manifest_predictions_sha(self):
        self.hm("t1-sft", 1, "test_sim", lambda c: c.update(predictions_sha256="0" * 64))
        self.refused("config.predictions_sha256 is not the predictions file's")

    def test_heldout_manifest_validation_run(self):
        self.hm("t1-sft", 1, "real", lambda c: c.update(validation_run={"run_id": "x", "manifest_sha256": "y"}))
        self.refused("config.validation_run does not name its validation run")

    def test_heldout_manifest_reading(self):
        self.hm("t2-grpo", 2, "test_sim", lambda c: c.update(chat_template={"kwargs": {"enable_thinking": True}}))
        self.refused("identity ['thinking'] differs from the validation run's")

    def test_heldout_manifest_adapter(self):
        self.hm("t2-grpo", 2, "real", lambda c: c.update(adapter={"sha256": "0" * 64}))
        self.refused("identity ['adapter_sha256'] differs from the validation run's")

    def test_heldout_manifest_confirmatory_field(self):
        self.hm("t1-sft", 0, "test_sim", lambda c: c.pop("confirmatory"))
        self.refused("config.confirmatory must be a boolean")

    def test_heldout_manifest_calibration(self):
        self.hm("t1-sft", 0, "test_sim", lambda c: c.update(calibration="temperature"))
        self.refused("held-out predictions are raw")

    def test_heldout_manifest_dataset(self):
        p = self.st.preds[("t1-gbt", 0, "real")]
        vm = self.st.run_manifest("t1-gbt", 0)
        with mock.patch.object(T, "_git_info", return_value=FAKE_GIT):
            m = T.create_manifest(run_id="x", repo_dir=REPO, dataset_paths=[self.st.paths[("test_sim", 1)]],
                                  config={"predictions_sha256": sha(p), "confirmatory": True, "calibration": "none",
                                          "validation_run": {"run_id": vm["run_id"],
                                                             "manifest_sha256": sha(Path(self.st.runs[("t1-gbt", 0)])
                                                                                    / "manifest.json")}},
                                  seed=0, technique=vm["technique"], tier=1, model_id=vm["model_id"],
                                  student_checkpoint_id=None, student_checkpoint_revision=None, wall_time_seconds=0,
                                  gpu_hours=0, started_at="2026-01-01T00:00:00+00:00",
                                  ended_at="2026-01-01T00:00:00+00:00", status="finished", prompt_text="prompt-t1-gbt",
                                  analysis_run=True, selected_configs_path=str(self.st.sel_path))
        out = self.st.root / "bad.manifest.json"
        T.write_manifest(out, m)
        self.run_cfg("t1-gbt")["real"]["manifest"] = str(out)
        self.st.save_spec()
        self.refused("datasets are not exactly the split's frozen file")

    def test_heldout_manifest_nonconfirmatory_recorded(self):
        self.hm("t2-distill", 3, "test_sim", lambda c: c.update(confirmatory=False))
        with mock.patch.object(AR, "analyses", side_effect=lambda ctx, *a: (_ for _ in ()).throw(
                AR.Refused("reasons " + json.dumps(ctx["configs"]["t2-distill"]["not_confirmatory"])))):
            self.refused("seed 3 test_sim generation manifest confirmatory false")

    def test_heldout_manifest_reading_compared_at_tier2(self):
        for sd in SEEDS5:
            forge_run(self.st, "t2-grpo", sd, lambda m: m["config"].update(reading="gated-answer"))
        self.hm("t2-grpo", 1, "real", lambda c: c.update(reading="first-token"))
        self.refused("config.reading differs from the validation run's")

    def test_heldout_manifest_template_compared(self):
        def f(c):
            c["chat_template"] = dict(c["chat_template"], chat_template_sha256="0" * 64)
        self.hm("t2-grpo", 2, "test_sim", f)
        self.refused("config.chat_template differs from the validation run's")

    def test_heldout_manifest_identity(self):
        p = Path(self.st.hms[("t1-sft", 2, "real")])
        m = json.loads(p.read_text())
        m["prompt_sha256"] = "0" * 64
        p.write_text(json.dumps(m))
        self.refused("prompt_sha256")

    def test_heldout_manifest_status(self):
        p = Path(self.st.hms[("t1-sft", 2, "real")])
        m = json.loads(p.read_text())
        m["status"] = "failed"
        p.write_text(json.dumps(m))
        self.refused("held-out manifest: t1-sft seed 2 real: status 'failed'")

    def test_unpinned_gate_refused_by_require_pinned(self):
        sys.path.insert(0, str(AR.STUDY / "train"))
        import rollout
        info = {"path": "/x/labelgen", "sha256": "0" * 64, "pinned": False, "pin_problems": ["vcs.modified 'true'"],
                "pinned_commit": "c" * 40}
        with mock.patch.object(rollout, "labelgen_info", return_value=info), self.st.lock_patch():
            with self.assertRaisesRegex(AR.Refused, "gate: .*not a clean build"):
                AR.score_phase(str(self.st.manifest), str(self.st.lock), str(self.st.inputs), "/x/labelgen")

    def test_latency_file_machines(self):
        bad = self.st.root / "lat.json"
        bad.write_text(json.dumps({"task": "2.2", "ratios_by_arm": {"rpi4": {"t1-sft": 200.0}}}))
        self.st.spec["h1_latency_results"] = str(bad)
        self.st.save_spec()
        self.refused("is not a Task 2.2 results file")

    def test_d24_a_must_agree_with_runs(self):
        def tech(m):
            m["technique"] = "distill-reasoning"
            m["config"]["chat_template"] = {"kwargs": {"enable_thinking": True}}
        for s in SEEDS5:
            forge_run(self.st, "t2-distill", s, tech,
                      lambda sm: [g.update(technique="distill-reasoning") for g in sm["groups"]], rebind=False)
        self.st.write_selected(edit=lambda s: s["t2-distill"].update(technique="distill-reasoning"))
        self.st.write_manifest(comparator="distill-reasoning")
        for s in SEEDS5:
            for sp in AR.SPLITS:
                self.st.hms[("t2-distill", s, sp)] = self.st.heldout_manifest("t2-distill", s, sp,
                                                                             self.st.preds[("t2-distill", s, sp)])
        self.st.write_spec()
        self.st.spec.update(h2_comparator="distill-reasoning", d24_tier2_distill_reasoning="a")
        self.st.save_spec()
        self.refused("D-24: 't2-distill' seed 0 validation: d24 'a' (thinking off)")

    def test_heldout_manifest_seed_type(self):
        p = Path(self.st.hms[("t1-sft", 0, "real")])
        m = json.loads(p.read_text())
        m["seed"] = 0.0
        p.write_text(json.dumps(m))
        self.refused("seed 0.0 is not the validation run's 0")

    def test_heldout_manifest_reading_compared(self):
        self.hm("t1-sft", 1, "test_sim", lambda c: c.update(reading="after-reasoning"))
        self.refused("identity ['reading'] differs from the validation run's")

    def test_identity_required_on_heldout_side(self):
        self.hm("t1-sft", 1, "test_sim", lambda c: c.pop("reading"))
        self.refused("identity: ['reading'] not recorded")

    def test_identity_required_on_validation_side(self):
        for s in SEEDS5:
            forge_run(self.st, "t2-grpo", s, lambda m: m["config"].pop("chat_template"))
        self.refused("its validation run: identity: ['thinking'] not recorded")

    def capture_reasons(self):
        def grab(ctx, *a):
            raise AR.Refused("reasons " + json.dumps({c: m["not_confirmatory"] for c, m in ctx["configs"].items()}))
        with mock.patch.object(AR, "analyses", side_effect=grab):
            with self.assertRaises(AR.Refused) as cm:
                self.st.score()
        msg = str(cm.exception)
        self.assertTrue(msg.startswith("reasons "), msg)
        return json.loads(msg[len("reasons "):])

    def test_real_heldout_nonconfirmatory_recorded(self):
        self.hm("t2-grpo", 1, "real", lambda c: c.update(confirmatory=False))
        self.assertIn("seed 1 real generation manifest confirmatory false", self.capture_reasons()["t2-grpo"])

    def test_classical_confirmatory_false_recorded(self):
        forge_run(self.st, "t1-gbt", 0, lambda m: m["config"].update(confirmatory=False))
        self.assertEqual(self.capture_reasons()["t1-gbt"], ["seed 0 validation run confirmatory False"])

    def test_classical_without_field_accepted(self):
        self.assertEqual(self.capture_reasons()["t1-gbt"], [])

    def test_d24_a_reason_recorded(self):
        for s in SEEDS5:
            forge_run(self.st, "t2-distill", s, lambda m: m.update(technique="distill-reasoning"),
                      lambda sm: [g.update(technique="distill-reasoning") for g in sm["groups"]], rebind=False)
        self.st.write_selected(edit=lambda s: s["t2-distill"].update(technique="distill-reasoning"))
        self.st.write_manifest(comparator="distill-reasoning")
        for s in SEEDS5:
            for sp in AR.SPLITS:
                pp = self.st.preds[("t2-distill", s, sp)]
                write_jsonl(Path(pp), [dict(x, technique="distill-reasoning") for x in H.read_jsonl(pp)])
                self.st.hms[("t2-distill", s, sp)] = self.st.heldout_manifest("t2-distill", s, sp, pp)
        self.st.write_spec()
        self.st.spec.update(h2_comparator="distill-reasoning", d24_tier2_distill_reasoning="a")
        self.st.save_spec()
        self.assertIn("D-24 (a): tier-2 distill-reasoning scored thinking off, not confirmatory",
                      self.capture_reasons()["t2-distill"])

    def test_d24_b_checks_heldout_confirmatory(self):
        def tech(m):
            m["technique"] = "distill-reasoning"
            m["config"]["chat_template"] = {"kwargs": {"enable_thinking": True}}
        for s in SEEDS5:
            forge_run(self.st, "t2-distill", s, tech,
                      lambda sm: [g.update(technique="distill-reasoning") for g in sm["groups"]], rebind=False)
        self.st.write_selected(edit=lambda s: s["t2-distill"].update(technique="distill-reasoning"))
        self.st.write_manifest(comparator="distill-reasoning")
        for s in SEEDS5:
            for sp in AR.SPLITS:
                self.st.hms[("t2-distill", s, sp)] = self.st.heldout_manifest(
                    "t2-distill", s, sp, self.st.preds[("t2-distill", s, sp)],
                    (lambda c: c.update(confirmatory=False)) if (s, sp) == (3, "real") else None)
        self.st.write_spec()
        self.st.spec.update(h2_comparator="distill-reasoning", d24_tier2_distill_reasoning="b")
        self.st.save_spec()
        self.refused("D-24: 't2-distill' seed 3 real: d24 'b'")

    def test_checkpoint_under_two_configs(self):
        mid = self.st.model_id("t1-gbt", 0)
        forge_run(self.st, "t1-zeroshot", 0, lambda m: m.update(model_id=mid),
                  lambda sm: sm["groups"][0].update(model_id=mid))
        self.refused(f"{mid!r} is under")

    def test_config_id_pattern(self):
        self.st.write_selected(edit=lambda s: s.update({"t1-qwen3-1.7b": s.pop("t1-zeroshot")}))
        self.st.write_manifest()
        self.refused("configuration ids must match")
        self.assertFalse((self.st.mdir / AR.LEDGER_NAME).exists())

    def test_spec_config_id_pattern(self):
        self.st.spec["configs"]["t1/zeroshot"] = self.st.spec["configs"].pop("t1-zeroshot")
        self.st.save_spec()
        self.refused("configuration id 't1/zeroshot' must match")

    def test_config_ids_casefold_collision(self):
        self.st.write_selected(edit=lambda s: s.update({"T1-GBT": s["t1-gbt"]}))
        self.st.write_manifest()
        self.refused("differ only by case")
        self.assertFalse((self.st.mdir / AR.LEDGER_NAME).exists())

    def test_thinking_must_be_bool(self):
        for sd in SEEDS5:
            forge_run(self.st, "t2-grpo", sd,
                      lambda m: m["config"].update(chat_template={"kwargs": {"enable_thinking": "false"}}))
        self.refused("its validation run: identity: ['thinking'] not recorded")

    def test_audit_plan_needs_rubric(self):
        plan = dict(AUDIT_PLAN)
        del plan["rubric_sha256"]
        self.st.write_manifest(audit_plan=plan)
        self.refused("config.audit must be {draw_seed, model_seed, rubric_sha256}")

    def test_audit_plan_rubric_is_a_sha256(self):
        self.st.write_manifest(audit_plan=dict(AUDIT_PLAN, rubric_sha256="approved"))
        self.refused("config.audit must be {draw_seed, model_seed, rubric_sha256}")

    def test_canonical_seed_key(self):
        self.st.write_selected(edit=lambda s: s["t1-gbt"].update(runs={"00": s["t1-gbt"]["runs"]["0"]}))
        self.st.write_manifest()
        self.refused("keyed by a canonical integer seed")

    def test_audit_plan_required(self):
        m = json.loads(self.st.manifest.read_text())
        del m["config"]["audit"]
        self.st.manifest.write_text(json.dumps(m))
        self.refused("config.audit must be {draw_seed, model_seed, rubric_sha256}")

    def test_audit_model_seed_is_an_h2_seed(self):
        self.st.write_manifest(audit_plan=dict(AUDIT_PLAN, model_seed=9))
        self.refused("config.audit.model_seed 9 is not a seed of H2's rl arm")

    def test_gate_binary_rehashed_after_scoring(self):
        sys.path.insert(0, str(AR.STUDY / "train"))
        import rollout
        binp = self.st.root / "labelgen"
        binp.write_bytes(b"pinned build")
        info = {"path": str(binp), "sha256": sha(binp), "pinned": True, "pin_problems": []}
        orig = AR.score_file

        def touch(*a, **kw):
            out = orig(*a, **kw)
            binp.write_bytes(b"swapped")
            return out
        with mock.patch.object(rollout, "labelgen_info", return_value=info), \
                mock.patch.object(AR, "LabelgenGate", return_value=self.st.gate), \
                mock.patch.object(AR, "score_file", side_effect=touch), self.st.lock_patch():
            with self.assertRaisesRegex(AR.Refused, r"changed while the run read them: \['gate binary'\]"):
                AR.score_phase(str(self.st.manifest), str(self.st.lock), str(self.st.inputs), str(binp))

    def test_snapshots_rehashed_after_scoring(self):
        orig = AR.score_file
        extra = self.st.snapdirs["test_sim"] / "late.json"

        def touch(*a, **kw):
            out = orig(*a, **kw)
            extra.write_text("{}")
            return out
        with mock.patch.object(AR, "score_file", side_effect=touch):
            self.refused("['snapshots.test_sim']")

    def test_snapshot_root_symlink(self):
        real = self.st.snapdirs["sensitivity"]
        moved = real.parent / "snapshots-real"
        real.rename(moved)
        real.symlink_to(moved)
        self.refused("snapshots: ")

    def test_latency_task_field(self):
        bad = self.st.root / "lat.json"
        bad.write_text(json.dumps({"task": "2.1", "ratios": {"rpi4": 200.0, "jetson_8gb": 300.0}}))
        self.st.spec["h1_latency_results"] = str(bad)
        self.st.save_spec()
        self.refused("is not a Task 2.2 results file")

    # once only and the ledger
    def test_predictions_listed_twice(self):
        self.run_cfg("t1-zeroshot")["real"] = dict(self.run_cfg("t1-zeroshot")["test_sim"])
        self.st.save_spec()
        self.refused("once only: predictions")

    def test_output_exists(self):
        self.st.mdir.mkdir(parents=True, exist_ok=True)
        (self.st.mdir / AR.FINAL_REPORT).write_text("x")
        self.refused("exists; the analysis outputs are write-once")

    def test_refusal_after_scoring_is_recorded_and_final(self):
        with mock.patch.object(AR, "analyses", side_effect=AR.Refused("boom after scoring")):
            self.refused("boom after scoring")
        ev = self.st.ledger()
        self.assertEqual([(e["event"], e.get("state")) for e in ev], [("start", None), ("end", "refused")])
        self.assertEqual(ev[1]["step"], "analyses")
        self.assertEqual(ev[1]["n_scored"], 51)
        self.assertIn("boom after scoring", ev[1]["error"])
        self.refused("a phase 1 has already started for this study")
        self.assertFalse((self.st.mdir / AR.ITEMS_DIR).exists())

    def test_one_ledger_per_study_any_manifest(self):
        with mock.patch.object(AR, "analyses", side_effect=AR.Refused("stop")):
            self.refused("stop")
        self.st.write_manifest(where=self.st.mdir / "again" / "manifest.json")  # another manifest, another directory
        self.st.spec["h4_include_classical"] = True
        self.st.save_spec()
        self.refused("a phase 1 has already started for this study")

    def test_manifest_outside_results_dir(self):
        self.st.write_manifest(where=self.st.root / "results" / "stage1-again" / "manifest.json")
        self.refused("is not under the study's results directory")
        self.assertFalse((self.st.mdir / AR.LEDGER_NAME).exists())

    def test_interrupt_is_recorded(self):
        with mock.patch.object(AR, "analyses", side_effect=KeyboardInterrupt()):
            with self.assertRaises(KeyboardInterrupt):
                self.st.score()
        self.assertEqual(self.st.ledger()[-1]["state"], "refused")
        self.assertIn("KeyboardInterrupt", self.st.ledger()[-1]["error"])

    def test_phase2_refuses_forged_completion(self):
        with mock.patch.object(AR, "analyses", side_effect=AR.Refused("stop")):
            self.refused("stop")
        led = AR.Ledger(self.st.mdir / AR.LEDGER_NAME)
        led.append({"event": "end", "phase": 1, "state": "completed", "record": {"sha256": "0" * 64}})  # chained
        with self.st.lock_patch():
            with self.assertRaisesRegex(AR.Refused, "does not open with one phase-1 start and its completed end"):
                AR.audit_phase(str(self.st.manifest), str(self.st.lock), "k", "b", "f", _gate=self.st.gate)

    def test_phase2_refuses_broken_chain(self):
        with mock.patch.object(AR, "analyses", side_effect=AR.Refused("stop")):
            self.refused("stop")
        p = self.st.mdir / AR.LEDGER_NAME
        p.write_text(p.read_text() + json.dumps({"event": "end", "phase": 1, "state": "completed"}) + "\n")
        with self.st.lock_patch():
            with self.assertRaisesRegex(AR.Refused, "breaks the hash chain"):
                AR.audit_phase(str(self.st.manifest), str(self.st.lock), "k", "b", "f", _gate=self.st.gate)

    def test_input_changed_while_read(self):
        target = self.st.preds[("t1-gbt", 0, "real")]
        orig = AR.score_file

        def touch(*a, **kw):
            out = orig(*a, **kw)
            with open(target, "a") as f:
                f.write("\n")
            return out
        with mock.patch.object(AR, "score_file", side_effect=touch):
            self.refused("once only: input(s) changed while the run read them")

    def test_scores_the_hashed_bytes(self):
        """A dataset rewritten on disk after it was hashed is not what gets scored: the hashed bytes are (and the
        change is then refused by the re-hash)."""
        orig = AR.snapshot_set_sha256
        path = Path(self.st.paths[("test_sim", 1)])
        state = {"done": False}

        def flip(d):
            if not state["done"]:
                state["done"] = True
                path.write_text("garbage\n")
            return orig(d)
        with mock.patch.object(AR, "snapshot_set_sha256", side_effect=flip), \
                mock.patch.object(AR, "analyses", side_effect=AR.Refused("stop after scoring")):
            msg = self.refused("once only: input(s) changed")
        self.assertIn("dataset.test_sim.tier1", msg)

    # real data, coverage, sensitivity
    def test_real_explain_predictions_refused(self):
        p = self.st.preds[("t2-grpo", 0, "real")]
        preds = H.read_jsonl(p)
        preds.append(tier2_pred(explain_rec(self.st.real1[1]), preds[0]["model_id"], "grpo", 0, 0.8, 0.9))
        write_jsonl(Path(p), preds)
        self.hm("t2-grpo", 0, "real", None)
        self.refused("real Explain items are refused by the harness")

    def test_incomplete_predictions_refused(self):
        p = self.st.preds[("t1-sft", 1, "test_sim")]
        write_jsonl(Path(p), H.read_jsonl(p)[:-1])
        self.hm("t1-sft", 1, "test_sim", None)
        self.refused("every model answers every item once")

    def test_prediction_identity_must_match_run(self):
        p = self.st.preds[("t1-gbt", 0, "test_sim")]
        preds = H.read_jsonl(p)
        preds[0]["model_id"] = "other"
        write_jsonl(Path(p), preds)
        self.hm("t1-gbt", 0, "test_sim", None)
        self.refused("is not its validation run's")

    def test_sensitivity_needed_for_h2_arms(self):
        self.run_cfg("t2-distill", 2)["sensitivity"] = None
        self.st.save_spec()
        self.refused("sensitivity: configuration 't2-distill' seed 2")

    def test_sensitivity_needed_for_gbt_and_best_llm(self):
        self.run_cfg("t1-sft", 4)["sensitivity"] = None
        self.st.save_spec()
        self.refused("sensitivity: configuration 't1-sft' (H1's GBT or validation-best LLM arm)")

    def test_real_target_needs_h1_stratum(self):
        recs = [dict(r) for r in self.st.real1]
        del recs[0]["h1_stratum"]
        write_jsonl(Path(self.st.paths[("real", 1)]), recs)
        tasks = [T2.review_task(x) for x in recs if not x["tier0"]["settled"]] + [explain_rec(recs[1])]
        write_jsonl(Path(self.st.paths[("real", 2)]), tasks)
        self.st.write_lock()
        self.st.write_manifest()
        for (cid, s, sp) in list(self.st.hms):
            if sp == "real":
                self.st.hms[(cid, s, sp)] = self.st.heldout_manifest(cid, s, sp, self.st.preds[(cid, s, sp)])
        self.st.write_spec()
        self.refused("H4 tier 1: a real tier-1 record has no h1_stratum")


class TestWriteOnce(unittest.TestCase):
    def test_write_once_refuses_existing(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "x.json"
            p.write_text("old")
            with self.assertRaisesRegex(AR.Refused, "appeared while the run computed"):
                AR._write_once(p, "new")
            self.assertEqual(p.read_text(), "old")

    def test_ledger_create_refuses_existing(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "l.analysis-ledger.jsonl"
            p.write_text("")
            with self.assertRaisesRegex(AR.Refused, "already been scored"):
                AR.Ledger.create(p, {"event": "start"})


class TestTechniqueFamily(unittest.TestCase):
    def test_variants_collapse(self):
        cfgs = {c: {"tier": 1, "technique": t, "model_class": "llm", "exploratory": False, "val_scores": {0: v}}
                for c, t, v in (("a", "prompting-zeroshot", 0.9), ("b", "prompting-4shot", 0.8),
                                ("c", "sft", 0.7), ("d", "distill-answer", 0.6), ("e", "distill-reasoning", 0.65))}
        sel = AR.selection_on_validation(cfgs, set(cfgs))["tier1"]
        self.assertEqual(sel["top_techniques"], ["prompting", "sft", "distill"])
        self.assertEqual(sel["techniques_ranked"][2]["best_config"], "e")
        self.assertEqual([r["config"] for r in sel["configs_ranked"]], ["a", "b", "c", "e", "d"])


class TestCLI(StudyCase):
    def cli(self, *extra):
        err = io.StringIO()
        with self.st.lock_patch(), contextlib.redirect_stderr(err):
            rc = AR.main(["score", "--manifest", str(self.st.manifest), "--study-lock", str(self.st.lock),
                          "--inputs", str(self.st.inputs), *extra])
        return rc, err.getvalue()

    def test_refusal_exit_2_no_traceback(self):
        self.st.write_lock(sim_test_tier2_sha256="0" * 64)
        rc, err = self.cli("--gate-bin", "x")
        self.assertEqual(rc, 2)
        self.assertIn("analysis_run: ", err)
        self.assertNotIn("Traceback", err)

    def test_malformed_specs_exit_2(self):
        good = json.loads(json.dumps(self.st.spec))
        cases = [
            ("not an object", lambda s: [1]),
            ("audit-like arms list", lambda s: s.update(h2_arms=["t2-grpo"])),
            ("datasets list", lambda s: s["datasets"].update(test_sim=[1])),
            ("run_dir int", lambda s: s["configs"]["t1-gbt"]["runs"][0].update(run_dir=5)),
            ("seed bool", lambda s: s["configs"]["t1-gbt"]["runs"][0].update(seed=True)),
            ("tier str", lambda s: s["configs"]["t1-gbt"].update(tier="1")),
            ("unknown key", lambda s: s.update(extra=1)),
            ("split entry str", lambda s: s["configs"]["t1-gbt"]["runs"][0].update(real="p.jsonl")),
            ("name_cells null", lambda s: s.update(name_cells=None)),
            ("h4_include_classical str", lambda s: s.update(h4_include_classical="yes")),
            ("configs empty", lambda s: s.update(configs={})),
            ("runs empty", lambda s: s["configs"]["t1-gbt"].update(runs=[])),
        ]
        for name, f in cases:
            with self.subTest(name):
                s = json.loads(json.dumps(good))
                r = f(s)
                self.st.inputs.write_text(json.dumps(r if r is not None and not isinstance(r, dict) else s))
                rc, err = self.cli("--gate-bin", "x")
                self.assertEqual(rc, 2, err)
                self.assertIn("analysis_run: inputs", err)
                self.assertNotIn("Traceback", err)
        self.st.inputs.write_text("{not json")
        rc, err = self.cli("--gate-bin", "x")
        self.assertEqual(rc, 2)
        self.assertIn("not readable strict JSON", err)

    def test_gate_unavailable_exit_2(self):
        rc, err = self.cli("--gate-bin", str(self.st.root / "no-labelgen"))
        self.assertEqual(rc, 2)
        self.assertIn("gate: ", err)

    def test_phase2_without_phase1_exit_2(self):
        err = io.StringIO()
        with self.st.lock_patch(), contextlib.redirect_stderr(err):
            rc = AR.main(["audit", "--manifest", str(self.st.manifest), "--study-lock", str(self.st.lock),
                          "--audit-key", "k", "--blinded", "b", "--flags", "f"])
        self.assertEqual(rc, 2)
        self.assertIn("run phase 1 (score) first", err.getvalue())


if __name__ == "__main__":
    unittest.main()
