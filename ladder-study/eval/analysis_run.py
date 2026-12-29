"""P-07a: the Stage-1 analysis run (plan Task 1.10) -- one entry point, one write-once record.

    python ladder-study/eval/analysis_run.py --manifest results/stage1/analysis/manifest.json \
        --study-lock ladder-study/STUDY.lock --inputs results/stage1/analysis/inputs.json \
        --out results/stage1/analysis.json [--report results/stage1/report.md] [--gate-bin labelgen] \
        [--h4-rule d13|holm]

Given the validation-selected configurations (an analysis-run ``track`` manifest) and their already-produced
held-out simulated test, real and sensitivity prediction files, it scores every file once through the harness and
runs every Task 1.10 test by calling the existing modules (``harness``, ``calibrate.apply_T_all``, ``gate1``,
``h4``, ``stats``, ``track``). It computes nothing those modules compute; it wires them and refuses inputs that
would make the wiring wrong. Library: ``run(...)``; CLI exit 2 on a refusal, with a message and no traceback.

Frozen plan text implemented (``small-models-review-ladder-plan.md``, frozen 2026-12-04; quoted in ``PLAN``):

* Task 1.10: "Evaluate all models on simulated held-out families and on the frozen real set"; "Test H2 and H4
  exactly as pre-registered (H4 on the Stage-1 configurations, simulated held-out vs real)"; "Report the Stage-1
  tier-1 comparison against GBT as a preliminary H1 view (H1 itself is tested at Gate 2)"; "Record the best tier-1
  LLM and the best tier-2 LLM (these go to Stage 3 for H3 regardless of Gate 2)"; "Identify the top 2–3 techniques
  per tier".
* Gate 1: "H2 and H4 outcomes recorded in `knowledge/_meta/log.md`; decide (with supervisor) which techniques go to
  Stage 2" -- this module writes the record; the log entry and the decision stay with the lead and supervisor.
* §Falsification thresholds, rows H2 and H4 (``gate1.H2_RULE``, ``PLAN["H4"]``), H1 (``PLAN["H1"]``).
* §Multiplicity: "Gate 1 = {H2, H4}, Holm at α = 0.05 ... **Selection:** H3's and H5's "best" model is chosen on
  simulated validation data (training families) and then tested once ... **Scope:** H2's claim extends to the real
  testbed only if H4 holds for tier 2."
* §Pre-registered secondary analyses: the gate-gaming audit ("reported next to H2") and "Generator sensitivity
  (exploratory): H1's GBT and best-LLM arms and H2's two arms on the `--hidden-exact-p 0` held-out set."
* §Budgets: "Seeds: 5 in Stage 1"; "Matched budget: every Stage-1 LLM arm gets the same **total** GPU-hour cap";
  Task 1.8: "GRPO from the Task 1.5 gold-label SFT checkpoint of the same seed" (H2's RL arm).
* Task 0.x tracking rule: "test predictions are scored once, for the configurations selected on validation, in a
  separate analysis run that names them".

Decisions applied (backlog §2): D-13 (Holm at Gate 1; ``gate1``), D-15 (two-sided bounds; ``gate1``,
``stats.h1_verdict``), D-16 (each tier-1 run's own ``T_all`` from validation, ``calibrate.apply_T_all``), D-17
(H4 tier 1 ranked by macro-F1; Brier rank descriptive), D-19(ii) (a tier-1 distill-reasoning run must have been
scored after the reasoning), D-20 (the real tier-2 task file is checked against ``real_set_tier2_tasks_sha256``).
Open decisions are parameters with no silent default: D-25(a) the H2 comparator (``h2_comparator``, required, and
equal to the analysis manifest's ``config.h2_comparator``, so it was recorded before scoring); D-25(b) ``h4_rule``
(default ``"d13"``, as ``gate1`` has it); D-24 (``d24_tier2_distill_reasoning``, required when a tier-2
distill-reasoning configuration is selected).

Guards (each refusal is ``Refused`` naming the guard; ``README.md`` *Analysis run* lists them with their tests):

1. the analysis manifest is a valid analysis run (``analysis_run: true``, non-empty ``selected_configs``,
   ``track.validate_heldout``); every held-out dataset file used is one of its datasets, same sha256;
2. selection on validation only: the configurations scored are exactly ``selected_configs`` (no extra, none
   missing); each run is bound to a finished validation run (``track`` manifest, not an analysis run, no held-out
   dataset, its summary bound by ``track.bind_summary``); every trained LLM arm has exactly 5 seeds;
3. once only: ``--out`` and ``--report`` must not exist; a predictions file (by path or content) may appear once;
   every input is re-hashed after scoring and a change is refused;
4. frozen digests: the held-out simulated tier-1/tier-2 test files, the real candidates and real tier-2 task file,
   and the sensitivity files match ``STUDY.lock``; the STUDY.lock given is the one the harness verifies real data
   against; the primary and ``--hidden-exact-p 0`` expected item-set digests differ;
5. tier-1 calibration: every tier-1 run needs its ``calibrated.json`` row (same model, technique, seed and source
   manifest sha256); test/real/sensitivity predictions are rescaled with its ``T_all`` before the P(causal)
   metrics; forced-choice metrics use the raw rows (temperature scaling keeps the forced choice, calibrate.py's
   docstring; the record counts any item where it did not).

STUDY.lock keys read (``LOCK_KEYS``): ``real_set_candidates_sha256`` and ``real_set_tier2_tasks_sha256``
(``realset/README.md``, *Freeze procedure*), and four keys for the simulated sets that STUDY.lock does not hold yet
(``sim_test_tier1_sha256``, ``sim_test_tier2_sha256``, ``sens_test_tier1_sha256``, ``sens_test_tier2_sha256``):
until they are added (a lock-only commit), every run is refused.

Real Explain items are not scored: the harness refuses them until it checks them against
``real_set_tier2_tasks_sha256`` (``eval/README.md``, *Explain refused until a pin*), so the real tier-2 task file is
hashed against the lock and only its review tasks are scored (H4 tier 2 and H2 use review grounded-correct).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sys
import tempfile
from collections import Counter
from pathlib import Path
from typing import Callable, Mapping, Optional

import numpy as np

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
for _d in (HERE, STUDY / "track"):
    if str(_d) not in sys.path:
        sys.path.insert(0, str(_d))
if str(STUDY / "pilot") not in sys.path:
    sys.path.append(str(STUDY / "pilot"))

import audit as A  # noqa: E402
import calibrate as CAL  # noqa: E402
import gate1 as G1  # noqa: E402
import h4 as H4  # noqa: E402
import harness as H  # noqa: E402
import metrics as M  # noqa: E402
import stats as S  # noqa: E402
import track as T  # noqa: E402
from gate import GateError, GateUnavailable, LabelgenGate  # noqa: E402

TASK = "1.10"
SPLITS = ("test_sim", "real", "sensitivity")
TRAINED_TECHNIQUES = frozenset({"sft", "distill-answer", "distill-reasoning", "dpo", "grpo"})
REGISTERED_SEEDS = G1.REGISTERED_SEEDS  # §Budgets "Seeds: 5 in Stage 1"; Tasks 1.5-1.8 "5 seeds"
MODEL_CLASSES = ("llm", "classical")
H1_POPULATION = ("pod_pod_same", "pod_node_same", "pod_node_cross", "node_node")  # plan H1 row
D24_OPTIONS = {"a": "thinking off, not confirmatory (P-09's current setting)",
               "b": "thinking on, confirmatory"}
LOCK_KEYS = {
    ("test_sim", 1): "sim_test_tier1_sha256",
    ("test_sim", 2): "sim_test_tier2_sha256",
    ("sensitivity", 1): "sens_test_tier1_sha256",
    ("sensitivity", 2): "sens_test_tier2_sha256",
    ("real", 1): "real_set_candidates_sha256",
    ("real", 2): "real_set_tier2_tasks_sha256",
}
SHA256 = re.compile(r"[0-9a-f]{64}")

PLAN = {
    "task_1_10": ["Evaluate all models on simulated held-out families and on the frozen real set",
                  "Test H2 and H4 exactly as pre-registered (H4 on the Stage-1 configurations, simulated held-out "
                  "vs real)",
                  "Report the Stage-1 tier-1 comparison against GBT as a preliminary H1 view (H1 itself is tested "
                  "at Gate 2)",
                  "Record the best tier-1 LLM and the best tier-2 LLM (these go to Stage 3 for H3 regardless of "
                  "Gate 2)",
                  "Identify the top 2–3 techniques per tier"],
    "gate_1": "H2 and H4 outcomes recorded in `knowledge/_meta/log.md`; decide (with supervisor) which techniques "
              "go to Stage 2 and whether the headline-paper draft starts",
    "H2": G1.H2_RULE,
    "H4": "H4 | Kendall τ-b between rankings (seed-averaged scores) of the same Stage-1 configurations (technique × "
          "prompt variant) on simulated held-out vs real, per tier; tier 1's simulated scores reweighted to the "
          "real `h1_stratum` mix, tier 2 unweighted; exact one-sided permutation p | for both tiers: τ-b ≥ 0.6 "
          "**and** p < 0.05 (Holm within Gate 1 with H2) | for either tier: p ≥ 0.05 ... Otherwise ... H4 is "
          "**partial**",
    "H1": "H1 | For **every** tier-1 LLM arm X of Stages 1–2 (intersection-union, no selection step): ΔF1 = F1(X) − "
          "F1(GBT) and ΔBrier = Brier(GBT) − Brier(X) on the real H1 population (`pod_pod_same`, `pod_node_same`, "
          "`pod_node_cross`, `node_node`); latency ratio on RPi4 and Jetson 8 GB (Task 2.2)",
    "multiplicity": G1.MULTIPLICITY_RULE,
    "selection": "**Selection:** H3's and H5's \"best\" model is chosen on simulated validation data (training "
                 "families) and then tested once with a fixed paired test; H1 has no selection step.",
    "scope": G1.SCOPE_RULE,
    "interval": G1.INTERVAL_RULE,
    "audit": G1.AUDIT_RULE,
    "sensitivity": "Generator sensitivity (exploratory): H1's GBT and best-LLM arms and H2's two arms on the "
                   "`--hidden-exact-p 0` held-out set.",
    "seeds": "Seeds: 5 in Stage 1",
    "matched_budget": "Matched budget: every Stage-1 LLM arm gets the same **total** GPU-hour cap ... DPO and RL "
                      "start from the Task 1.5 gold-label SFT checkpoint (never from the distilled model)",
    "tier1_primary": "Tier 1: macro-F1 of the forced binary choice and the **Brier score** of P(causal) ... "
                     "Forced choice = P(causal) ≥ 0.5 ... **Brier score** (after 2-fold scenario-disjoint "
                     "temperature scaling on validation) is H1's calibration criterion",
    "once": "test predictions are scored once, for the configurations selected on validation, in a separate "
            "analysis run that names them",
}
DECISIONS = {
    "D-13": G1.D13_RULE,
    "D-15": "H1's CI bounds are two-sided (hold at the 0.975 quantile, refutation at 1 − α/(2(2K+1))).",
    "D-16": "one temperature per model refitted on all validation, applied to its test/real predictions "
            "(calibrate.apply_T_all).",
    "D-17": "H4 tier-1 ranking by macro-F1; the Brier rank is secondary/descriptive.",
    "D-19(ii)": "the reasoning-distilled tier-1 model is evaluated with thinking on, the letter read after the "
                "reasoning ends, reported as its own condition.",
    "D-20": "at A-12 the real tier-2 task file is hashed into STUDY.lock (real_set_tier2_tasks_sha256).",
}
OPEN_DECISIONS = {
    "D-25(a)": "H2's distillation comparator: taken as the required `h2_comparator` input (no default).",
    "D-25(b)": "H4 overlap reading: `h4_rule`, default 'd13' as gate1 has it; both verdicts are reported.",
    "D-24": "tier-2 distill-reasoning scoring: required `d24_tier2_distill_reasoning` when such a configuration "
            "is selected.",
    "top_techniques_rule": "The plan does not say on which data the top 2–3 techniques are identified; this run "
                           "ranks them on validation scores (no selection on test), technique score = the best "
                           "seed-averaged validation score of its configurations; whether 2 or 3 go to Stage 2 is "
                           "the Gate-1 decision.",
    "best_llm_metric": "Best LLM on validation by the tier's primary ranking metric: tier 1 macro-F1 (D-17's "
                       "reading), tier 2 tier2_review grounded-correct (H2's endpoint).",
    "h4_configurations": "H4's 'Stage-1 configurations' are taken to be the selected configurations of the tier, "
                         "classical ones included (the selected_configs list is the authority).",
    "h1_preliminary_population": "The preliminary H1 view uses the simulated held-out test rows of the four H1 "
                                 "strata (H1's own population is real; H1 is tested at Gate 2).",
    "simulated_lock_keys": "STUDY.lock has no keys for the simulated test and sensitivity files; this run reads "
                           "sim_test_tier{1,2}_sha256 and sens_test_tier{1,2}_sha256, to be added in a lock-only "
                           "commit before the run.",
}


class Refused(RuntimeError):
    """An input the analysis run refuses; the message names the guard."""


# --- small helpers --------------------------------------------------------------------------------------------------

def _sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _read(path: str, what: str) -> bytes:
    try:
        return Path(path).read_bytes()
    except OSError as e:
        raise Refused(f"cannot read {what} {path}: {e}") from e


def _json(path: str, what: str):
    try:
        return A.strict_json(path)
    except (OSError, A.AuditError, UnicodeDecodeError) as e:
        raise Refused(f"{what} {path}: not readable strict JSON ({e})") from e


def _jsonl(path: str, data: bytes) -> list:
    try:
        return H._parse_jsonl_bytes(path, data)
    except H.DataError as e:
        raise Refused(str(e)) from e


def _resolved(path: str) -> str:
    return str(Path(path).resolve())


def lock_sha256(lock_path: str, key: str) -> str:
    """The sha256 a STUDY.lock line ``<key>: <64 hex>`` pins, by the harness's rule for
    ``real_set_candidates_sha256``: every line starting with the key must be well formed, repeated lines must agree,
    at least one must exist."""
    pat = re.compile(rf"^\s*{re.escape(key)}:\s*([0-9a-fA-F]{{64}})\s*$")
    values = []
    try:
        with open(lock_path, encoding="utf-8") as f:
            for line in f:
                if line.lstrip().startswith(key + ":"):
                    m = pat.fullmatch(line.rstrip("\n"))
                    if not m:
                        raise Refused(f"frozen digest: invalid {key} line in {lock_path}")
                    values.append(m.group(1).lower())
    except OSError as e:
        raise Refused(f"frozen digest: cannot read STUDY.lock {lock_path}: {e}") from e
    if not values:
        raise Refused(f"frozen digest: no {key} in {lock_path} (the file is not frozen in STUDY.lock)")
    if len(set(values)) != 1:
        raise Refused(f"frozen digest: ambiguous {key} in {lock_path}")
    return values[0]


def _clean(x):
    """JSON-safe: gate1's _jsonable, then non-finite floats as null."""
    x = G1._jsonable(x)
    if isinstance(x, float) and not math.isfinite(x):
        return None
    if isinstance(x, dict):
        return {k: _clean(v) for k, v in x.items()}
    if isinstance(x, list):
        return [_clean(v) for v in x]
    return x


# --- inputs ---------------------------------------------------------------------------------------------------------

def load_analysis_manifest(path: str) -> tuple[dict, str, list]:
    """The analysis-run manifest: valid, an analysis run with non-empty selected configs; returns (manifest, sha256,
    the selected configuration ids)."""
    data = _read(path, "analysis manifest")
    try:
        m = json.loads(data.decode("utf-8"))
        T.validate_heldout(m)
    except (UnicodeDecodeError, json.JSONDecodeError, T.TrackingError) as e:
        raise Refused(f"analysis manifest {path}: not a valid track manifest ({e})") from e
    if m.get("analysis_run") is not True:
        raise Refused(f"analysis manifest {path}: analysis_run is not true; test predictions are scored only in an "
                      "analysis run that names the validation-selected configurations")
    sel = m.get("selected_configs")
    if isinstance(sel, dict):
        ids = list(sel)
    elif isinstance(sel, list):
        ids = sel
    else:
        ids = []
    if not ids:
        raise Refused(f"analysis manifest {path}: selected_configs is empty or missing")
    if any(not isinstance(i, str) or not i for i in ids):
        raise Refused(f"analysis manifest {path}: selected_configs must be configuration ids (strings), or an "
                      "object keyed by them")
    if len(set(ids)) != len(ids):
        raise Refused(f"analysis manifest {path}: selected_configs lists a configuration twice")
    if m.get("status") != "finished":
        raise Refused(f"analysis manifest {path}: status {m.get('status')!r}, expected 'finished'")
    return m, _sha256_bytes(data), sorted(ids)


def _need(d: Mapping, key: str, where: str):
    if not isinstance(d, Mapping) or key not in d:
        raise Refused(f"inputs: {where} has no `{key}`")
    return d[key]


def check_spec(spec: dict, selected: list, manifest: dict) -> None:
    """Shape of the inputs spec, the selection guard, the comparator and the seed counts."""
    if not isinstance(spec, dict):
        raise Refused("inputs: not a JSON object")
    configs = _need(spec, "configs", "the spec")
    if not isinstance(configs, dict) or not configs:
        raise Refused("inputs: `configs` must be a non-empty object keyed by configuration id")
    extra, missing = sorted(set(configs) - set(selected)), sorted(set(selected) - set(configs))
    if extra or missing:
        raise Refused(f"selection on validation only: the configurations scored must be exactly the manifest's "
                      f"selected_configs; extra {extra}, missing {missing}")
    for cid, c in configs.items():
        for k in ("tier", "technique", "model_class", "runs"):
            _need(c, k, f"configuration {cid!r}")
        if c["tier"] not in (1, 2) or isinstance(c["tier"], bool):
            raise Refused(f"inputs: configuration {cid!r}: tier must be 1 or 2")
        if c["model_class"] not in MODEL_CLASSES:
            raise Refused(f"inputs: configuration {cid!r}: model_class must be one of {MODEL_CLASSES}")
        if c["tier"] == 2 and c["model_class"] != "llm":
            raise Refused(f"inputs: configuration {cid!r}: a tier-2 configuration is an LLM")
        runs = c["runs"]
        if not isinstance(runs, list) or not runs:
            raise Refused(f"inputs: configuration {cid!r}: `runs` must be a non-empty list")
        seeds = []
        for r in runs:
            for k in ("seed", "run_dir", "test_sim", "real"):
                _need(r, k, f"configuration {cid!r} run")
            if not G1._is_seed(r["seed"]):
                raise Refused(f"inputs: configuration {cid!r}: seed {r['seed']!r} is not an integer")
            seeds.append(r["seed"])
        if len(set(seeds)) != len(seeds):
            raise Refused(f"inputs: configuration {cid!r} lists a seed twice")
        if c["technique"] in TRAINED_TECHNIQUES and len(seeds) != REGISTERED_SEEDS:
            raise Refused(f"seeds: configuration {cid!r} ({c['technique']}) has {len(seeds)} seeds; the plan "
                          f"registers exactly {REGISTERED_SEEDS} (\"Seeds: 5 in Stage 1\"; Tasks 1.5-1.8 \"5 seeds\")")
    comp = _need(spec, "h2_comparator", "the spec")
    if comp not in G1.DISTILL_TECHNIQUES:
        raise Refused(f"comparator: h2_comparator must be one of {G1.DISTILL_TECHNIQUES} (D-25(a), no default), "
                      f"got {comp!r}")
    declared = (manifest.get("config") or {}).get("h2_comparator")
    if declared != comp:
        raise Refused(f"comparator: h2_comparator {comp!r} is not the analysis manifest's config.h2_comparator "
                      f"{declared!r}; the comparator is recorded in the manifest before the test set is scored")
    arms = _need(spec, "h2_arms", "the spec")
    if not isinstance(arms, dict) or set(arms) != {"rl", "distill"}:
        raise Refused("inputs: h2_arms must map exactly 'rl' and 'distill' to configuration ids")
    for role, tech in (("rl", G1.RL_TECHNIQUE), ("distill", comp)):
        c = configs.get(arms[role])
        if c is None:
            raise Refused(f"inputs: h2_arms.{role} {arms[role]!r} is not a selected configuration")
        if c["tier"] != 2 or c["technique"] != tech:
            raise Refused(f"comparator: h2_arms.{role} {arms[role]!r} is tier {c['tier']} {c['technique']!r}; "
                          f"H2's {role} arm is tier 2 {tech!r}")
    gbt = _need(spec, "gbt_config", "the spec")
    if gbt not in configs or configs[gbt]["tier"] != 1 or configs[gbt]["model_class"] != "classical":
        raise Refused(f"inputs: gbt_config {gbt!r} is not a selected tier-1 classical configuration")
    if any(c["tier"] == 2 and c["technique"] == "distill-reasoning" for c in configs.values()):
        if spec.get("d24_tier2_distill_reasoning") not in D24_OPTIONS:
            raise Refused(f"D-24: a tier-2 distill-reasoning configuration is selected; give "
                          f"d24_tier2_distill_reasoning as one of {sorted(D24_OPTIONS)} (open decision, no default)")
    if spec.get("h4_rule", "d13") not in G1.H4_RULES:
        raise Refused(f"inputs: h4_rule must be one of {G1.H4_RULES}")
    for k in ("datasets", "calibrated", "audit"):
        _need(spec, k, "the spec")


def check_lock_is_harness_lock(lock_path: str) -> None:
    if _resolved(lock_path) != _resolved(H.default_study_lock()):
        raise Refused(f"frozen digest: STUDY.lock {lock_path} is not the one the harness verifies real data against "
                      f"({H.default_study_lock()}); the two would disagree")


# --- validation runs ------------------------------------------------------------------------------------------------

def load_val_run(run_dir: str, cid: str, c: dict, seed: int) -> dict:
    """A finished validation run (the run the predictions came from): manifest, summary bound by content, the
    validation score the selection used."""
    rd = Path(run_dir)
    mf, sf, pf = rd / "manifest.json", rd / "summary.json", rd / "predictions.jsonl"
    where = f"configuration {cid!r} seed {seed} run {run_dir}"
    mbytes = _read(str(mf), "run manifest")
    try:
        m = json.loads(mbytes.decode("utf-8"))
        T.validate_heldout(m)
    except (UnicodeDecodeError, json.JSONDecodeError, T.TrackingError) as e:
        raise Refused(f"validation run: {where}: not a valid track manifest ({e})") from e
    if m["status"] != "finished" or m["analysis_run"]:
        raise Refused(f"validation run: {where}: status {m['status']!r}, analysis_run {m['analysis_run']!r}; the "
                      "selection evidence is a finished validation run")
    bad = [row["path"] for row in m["datasets"] if T.is_heldout_path(row["path"])]
    if bad:
        raise Refused(f"validation run: {where}: its datasets include held-out paths {bad}; selection is on "
                      "validation only")
    for f, want in (("tier", c["tier"]), ("technique", c["technique"]), ("seed", seed)):
        if str(m[f]) != str(want) or (f == "seed" and m[f] != want):
            raise Refused(f"validation run: {where}: manifest {f} {m[f]!r}, the configuration says {want!r}")
    sbytes = _read(str(sf), "run summary")
    if (m.get("harness_summary") or {}).get("sha256") != _sha256_bytes(sbytes):
        raise Refused(f"validation run: {where}: summary.json is not the summary its manifest bound")
    try:
        summary = json.loads(sbytes.decode("utf-8"))
        T.bind_summary(m, summary, str(pf))
    except (UnicodeDecodeError, json.JSONDecodeError, T.TrackingError) as e:
        raise Refused(f"validation run: {where}: {e}") from e
    if summary.get("allow_heldout") is not False:
        raise Refused(f"validation run: {where}: its summary was scored with allow_heldout")
    groups = [g for g in summary.get("groups", [])
              if g.get("model_id") == m["model_id"] and g.get("technique") == m["technique"] and g.get("seed") == seed]
    if len(groups) != 1:
        raise Refused(f"validation run: {where}: {len(groups)} summary groups for its model/technique/seed")
    g = groups[0]
    if c["tier"] == 1:
        val = (g.get("tier1") or {}).get("macro_f1")
        metric = "tier1.macro_f1"
    else:
        val = (g.get("tier2_review") or {}).get("grounded_correct_rate")
        metric = "tier2_review.grounded_correct_rate"
    if not isinstance(val, (int, float)) or isinstance(val, bool) or not math.isfinite(val):
        raise Refused(f"validation run: {where}: no finite validation {metric}")
    cfg = m.get("config") or {}
    return {"dir": run_dir, "manifest": m, "manifest_sha256": _sha256_bytes(mbytes),
            "summary_sha256": _sha256_bytes(sbytes), "val_metric": metric, "val_score": float(val),
            "model_id": m["model_id"], "confirmatory": cfg.get("confirmatory"),
            "not_confirmatory_because": cfg.get("not_confirmatory_because")}


def check_lineage(configs: dict, runs: dict, arms: dict) -> dict:
    """What the rows cannot carry and P-07 checks from the run manifests (gate1 docstring): H2's RL arm warm-started
    from the SFT checkpoint (not the exploratory GRPO-from-distill arm), equal total GPU-hour caps over the trained
    LLM arms, and D-19(ii)'s after-reasoning reading for tier-1 distill-reasoning."""
    caps = {}
    for cid, c in configs.items():
        for seed, run in runs[cid].items():
            cfg = run["manifest"].get("config") or {}
            lin = cfg.get("lineage") or {}
            where = f"configuration {cid!r} seed {seed}"
            if c["technique"] in TRAINED_TECHNIQUES:
                cap = (lin.get("budget") or {}).get("cap_gpu_hours")
                if not isinstance(cap, (int, float)) or isinstance(cap, bool):
                    raise Refused(f"matched budget: {where}: its run records no lineage.budget.cap_gpu_hours")
                caps[(cid, seed)] = float(cap)
            if c["tier"] == 1 and c["technique"] == "distill-reasoning" and cfg.get("reading") != "after-reasoning":
                raise Refused(f"D-19(ii): {where}: a tier-1 distill-reasoning run scored with reading "
                              f"{cfg.get('reading')!r}; it is read after the reasoning ends")
            if cid == arms["rl"]:
                ws = lin.get("warm_start")
                if not isinstance(ws, dict) or ws.get("technique") != "sft":
                    raise Refused(f"H2 RL arm: {where}: warm start {ws!r}; H2's RL arm is GRPO from the Task 1.5 "
                                  "gold-label SFT checkpoint (the GRPO-from-distill arm is exploratory)")
    if len(set(caps.values())) > 1:
        raise Refused(f"matched budget: the trained LLM arms record different total caps "
                      f"{sorted(set(caps.values()))}; every Stage-1 LLM arm gets the same total cap")
    return {"cap_gpu_hours": next(iter(caps.values())) if caps else None, "n_trained_runs": len(caps),
            "h2_rl_warm_start": "sft"}


def load_calibration(path: str, configs: dict, runs: dict) -> tuple[dict, dict]:
    """``calibrated.json`` (calibrate.py): each tier-1 run's ``T_all``, matched by model, technique, seed and the
    source manifest's sha256. A run without a row is refused."""
    data = _read(path, "calibrated.json")
    try:
        table = json.loads(data.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as e:
        raise Refused(f"calibration: {path}: not JSON ({e})") from e
    rows = table.get("rows") if isinstance(table, dict) else None
    if not isinstance(rows, list):
        raise Refused(f"calibration: {path}: not a calibrate.py calibrated.json (no rows)")
    out = {}
    for cid, c in configs.items():
        if c["tier"] != 1:
            continue
        for seed, run in runs[cid].items():
            m = run["manifest"]
            hit = [r for r in rows if r.get("model_id") == m["model_id"] and r.get("technique") == m["technique"]
                   and r.get("seed") == seed and (r.get("source") or {}).get("manifest_sha256") == run["manifest_sha256"]]
            if len(hit) != 1:
                raise Refused(f"calibration: configuration {cid!r} seed {seed} ({m['model_id']}): {len(hit)} rows in "
                              f"{path} for its validation run; every tier-1 run needs its own T_all (D-16)")
            t = hit[0].get("T_all")
            if not isinstance(t, (int, float)) or isinstance(t, bool) or not (math.isfinite(t) and t > 0):
                raise Refused(f"calibration: configuration {cid!r} seed {seed}: T_all {t!r} is not a positive number")
            out[(cid, seed)] = float(t)
    return out, {"path": path, "sha256": _sha256_bytes(data)}


# --- datasets -------------------------------------------------------------------------------------------------------

def _review_ids(records) -> list:
    return [r["id"] for r in records if r.get("task", "review") == "review" and "anchor_id" not in r
            and "/explain/" not in str(r.get("id"))]


def _tier1_ids(records) -> list:
    return [r["id"] for r in records if not (r.get("tier0") or {}).get("settled")
            and r.get("tier", 1) == 1 and r.get("task", "review") == "review"]


class Datasets:
    """The frozen held-out files, hashed against STUDY.lock and loaded through the harness."""

    def __init__(self, spec_ds: dict, lock_path: str, manifest: dict, tmp: str, sens_tier1: bool):
        self.inputs: dict = {}
        self.ds: dict = {}
        self.expected: dict = {}
        self.snapshots: dict = {}
        self.records: dict = {}
        mds = {_resolved(r["path"]): r["sha256"] for r in manifest["datasets"]}
        self.manifest_rows = {}
        paths = {}
        for split in SPLITS:
            d = _need(spec_ds, split, "datasets")
            for tier in (1, 2):
                key = "candidates" if (split, tier) == ("real", 1) else f"tier{tier}"
                p = d.get(key)
                if p is None and (split, tier) == ("sensitivity", 1) and not sens_tier1:
                    continue
                if p is None:
                    raise Refused(f"inputs: datasets.{split} has no `{key}`")
                paths[(split, tier)] = p
            self.snapshots[split] = _need(d, "snapshots", f"datasets.{split}")
        self.real_candidates = paths[("real", 1)]
        for (split, tier), p in paths.items():
            data = _read(p, f"{split} tier-{tier} dataset")
            sha = _sha256_bytes(data)
            want = lock_sha256(lock_path, LOCK_KEYS[(split, tier)])
            if sha != want:
                raise Refused(f"frozen digest: {split} tier-{tier} file {p} has sha256 {sha}, STUDY.lock "
                              f"{LOCK_KEYS[(split, tier)]} is {want}")
            if mds.get(_resolved(p)) != sha:
                raise Refused(f"analysis manifest: {split} tier-{tier} file {p} is not one of its datasets (with this "
                              "sha256); the analysis run names every held-out file it reads")
            self.manifest_rows[(split, tier)] = {"path": _resolved(p), "sha256": sha}
            self.inputs[f"dataset.{split}.tier{tier}"] = {"path": p, "sha256": sha}
            self.records[(split, tier)] = _jsonl(p, data)
        # P-10's note: the primary and the --hidden-exact-p 0 item sets must differ (asserted before any scoring).
        primary = G1.expected_item_set_sha256(
            [r for r in self.records[("test_sim", 2)] if r["id"] in set(_review_ids(self.records[("test_sim", 2)]))])
        sens = G1.expected_item_set_sha256(
            [r for r in self.records[("sensitivity", 2)]
             if r["id"] in set(_review_ids(self.records[("sensitivity", 2)]))])
        if primary == sens:
            raise Refused(f"frozen digest: the primary and the --hidden-exact-p 0 expected item-set digests are equal "
                          f"({primary}); the sensitivity set would be indistinguishable from the primary one")
        self.item_set = {"test_sim": primary, "sensitivity": sens}
        # load through the harness
        for (split, tier), p in paths.items():
            if (split, tier) == ("real", 2):
                # real Explain items are refused by the harness until it checks them against the pin; score the
                # review tasks of the frozen file, written to a real-named temporary file and verified again
                recs = [r for r in self.records[(split, tier)] if r["id"] in set(_review_ids(self.records[(split, tier)]))]
                sub = Path(tmp) / "real-tier2-review" / "tasks.jsonl"
                sub.parent.mkdir(parents=True)
                sub.write_bytes(b"".join(json.dumps(r, sort_keys=True).encode() + b"\n" for r in recs))
                self.ds[(split, tier)] = H.load_dataset([str(sub)], True, self.real_candidates)
                self.n_real_explain_not_scored = len(self.records[(split, tier)]) - len(recs)
                self.expected[(split, tier)] = set(_review_ids(recs))
                continue
            self.ds[(split, tier)] = H.load_dataset([p], True, self.real_candidates if split == "real" else None)
            recs = self.records[(split, tier)]
            self.expected[(split, tier)] = set(_tier1_ids(recs) if tier == 1 else (r["id"] for r in recs))
        if not hasattr(self, "n_real_explain_not_scored"):
            self.n_real_explain_not_scored = 0


# --- scoring --------------------------------------------------------------------------------------------------------

def score_file(path: str, data: bytes, ds: dict, expected: set, tier: int, run: dict, *, real: bool,
               real_candidates: str, gate, snapshots: Optional[str], T_all: Optional[float],
               bind: Callable[[str, str, dict], None]) -> dict:
    """One predictions file, once: parsed from the bytes hashed, guarded (real), checked against its validation
    run's identity and the split's item set, then ``harness.evaluate`` (tier 1: raw, and rescaled by ``T_all``)."""
    preds = _jsonl(path, data)
    m = run["manifest"]
    ids = [str(p.get("item_id")) for p in preds]
    for p in preds:
        for f in ("model_id", "technique", "seed"):
            if p.get(f) != m[f]:
                raise Refused(f"predictions {path}: {f} {p.get(f)!r} is not its validation run's {m[f]!r}")
    if len(set(ids)) != len(ids) or set(ids) != expected:
        if real and tier == 2 and any("/explain/" in i for i in ids):
            raise Refused(f"predictions {path}: real Explain items are refused by the harness until it checks them "
                          "against real_set_tier2_tasks_sha256; give the review predictions only")
        raise Refused(f"predictions {path}: covers {len(set(ids))} items ({len(ids)} rows), the split has "
                      f"{len(expected)}; every model answers every item once ({len(set(ids) - expected)} extra, "
                      f"{len(expected - set(ids))} missing)")
    H.guard_real_predictions(path, preds, True, real_candidates if real else None)
    out = {"path": path, "sha256": _sha256_bytes(data), "n": len(preds)}
    summary, items = H.evaluate(ds, preds, gate=gate if tier == 2 else None, snapshots=snapshots, allow_heldout=True)
    bind(path, out["sha256"], summary)
    out["summary"], out["items"] = summary["groups"], items
    if tier == 1:
        und = {k: bool(r["undirected"]) for k, r in ds.items()}
        try:
            cal = CAL.apply_T_all(preds, T_all, und)
        except ValueError as e:
            raise Refused(f"calibration: {path}: {e}") from e
        csum, citems = H.evaluate(ds, cal, allow_heldout=True)
        out["calibrated_summary"], out["calibrated_items"] = csum["groups"], citems
        raw_fc = {r["item_id"]: r["y_pred"] for r in items}
        out["n_forced_choice_changed_by_T_all"] = sum(raw_fc[r["item_id"]] != r["y_pred"] for r in citems)
        out["T_all"] = T_all
    return out


# --- analyses -------------------------------------------------------------------------------------------------------

def _rows(scored: dict, cid: str, split: str, kind: str, calibrated: bool = False) -> dict:
    """{seed: rows of kind} of one configuration on one split."""
    out = {}
    for seed, s in scored[cid].get(split, {}).items():
        items = s["calibrated_items"] if calibrated else s["items"]
        out[seed] = [r for r in items if r["kind"] == kind]
    return out


def _arm_t1(scored: dict, cid: str, split: str, population=None) -> list:
    """Tier-1 rows of a configuration for a contrast: raw forced choice, calibrated P(causal)."""
    out = []
    for seed, s in sorted(scored[cid][split].items()):
        cal = {r["item_id"]: r for r in s["calibrated_items"]}
        for r in s["items"]:
            if population is not None and r.get("h1_stratum") not in population:
                continue
            out.append({"seed": seed, "scenario": r["scenario"], "y": int(r["y_true"]), "yp": int(r["y_pred"]),
                        "p": float(cal[r["item_id"]]["p_causal"])})
    return out


def vs_gbt(x_rows: list, g_rows: list) -> dict:
    """ΔF1 = F1(X) − F1(GBT) (raw forced choice) and ΔBrier = Brier(GBT) − Brier(X) (T_all-scaled P(causal)), crossed
    seeds × scenarios with each arm's seeds drawn from its own (gate1.ArmStratifiedDesign), 10 000 resamples."""
    rows = x_rows + g_rows
    if not x_rows or not g_rows:
        raise Refused("preliminary H1: an arm has no rows in the H1 population")
    is_x = np.array([True] * len(x_rows) + [False] * len(g_rows))
    y = np.array([r["y"] for r in rows])
    yp = np.array([r["yp"] for r in rows])
    p = np.array([r["p"] for r in rows])
    design = G1.ArmStratifiedDesign(["x" if v else "gbt" for v in is_x], [r["seed"] for r in rows],
                                    [r["scenario"] for r in rows])

    def d_f1(idx):
        m = is_x[idx]
        if not m.any() or m.all():
            return float("nan")
        return M.macro_f1(y[idx][m], yp[idx][m]) - M.macro_f1(y[idx][~m], yp[idx][~m])

    def d_brier(idx):
        m = is_x[idx]
        if not m.any() or m.all():
            return float("nan")
        return M.brier(p[idx][~m], y[idx][~m]) - M.brier(p[idx][m], y[idx][m])

    try:
        return {"delta_f1": S.bootstrap(d_f1, design), "delta_brier": S.bootstrap(d_brier, design)}
    except ValueError as e:
        raise Refused(f"preliminary H1: bootstrap refused: {e}") from e


def preliminary_h1(scored: dict, llm_ids: list, gbt: str, split: str, latency) -> dict:
    """stats.h1_verdict on the simulated held-out test rows of the H1 population, every tier-1 LLM arm vs GBT, no
    selection step. Without measured latency ratios (Task 2.2) the latency conditions are not evaluated: h1_verdict
    needs a number, so it is given the threshold (100) only to compute the per-arm part, and the returned verdict
    and latency block are dropped; the record's verdict is the ΔF1/ΔBrier part alone."""
    g = _arm_t1(scored, gbt, split, H1_POPULATION)
    arms = {cid: vs_gbt(_arm_t1(scored, cid, split, H1_POPULATION), g) for cid in llm_ids}
    measured = latency is not None
    lat = latency if measured else {m: S.H1_MIN_LATENCY_RATIO for m in S.H1_MACHINES}
    try:
        v = S.h1_verdict(arms, lat)
    except ValueError as e:
        raise Refused(f"preliminary H1: {e}") from e
    out = {"label": "preliminary, not the H1 test (Gate 2)", "split": split, "population": list(H1_POPULATION),
           "rule": PLAN["H1"], "arms": sorted(arms), "reference": gbt}
    if measured:
        out.update(verdict=v["verdict"], h1_verdict=v)
    else:
        part = {k: v[k] for k in v if k not in ("verdict", "latency", "failed", "refuted_by")}
        failed = [f for f in v["failed"] if not f.startswith("latency.")]
        refuted = [f for f in v["refuted_by"] if not f.startswith("latency.")]
        out.update(verdict=None, latency="not measured (Task 2.2): latency conditions not evaluated; the 2K+1 "
                                         "Bonferroni denominator still counts latency as the rule says",
                   accuracy_calibration_verdict="refuted" if refuted else ("holds" if not failed else "inconclusive"),
                   h1_verdict_without_latency={**part, "failed": failed, "refuted_by": refuted})
    return out


def _seed_mean(by_seed: dict) -> float:
    return math.fsum(by_seed.values()) / len(by_seed)


def best_and_top(configs: dict, runs: dict) -> dict:
    """On validation only (§Multiplicity "Selection"): the best LLM per tier (stats.select_best on the seed-averaged
    validation score) and the techniques ranked by their best configuration."""
    out = {"rule": PLAN["selection"], "data": "validation (each run's bound validation summary)",
           "open_decisions": [OPEN_DECISIONS["best_llm_metric"], OPEN_DECISIONS["top_techniques_rule"]]}
    for tier in (1, 2):
        llm = sorted(c for c in configs if configs[c]["tier"] == tier and configs[c]["model_class"] == "llm")
        scores = {c: _seed_mean({s: r["val_score"] for s, r in runs[c].items()}) for c in llm}
        block = {"metric": "tier1.macro_f1" if tier == 1 else "tier2_review.grounded_correct_rate",
                 "val_scores": scores}
        if llm:
            block["best_llm"] = S.select_best(llm, scores.__getitem__)
            techs: dict = {}
            for c in llm:
                t = configs[c]["technique"]
                techs[t] = max(techs.get(t, -math.inf), scores[c])
            ranked = sorted(techs, key=lambda t: (-techs[t], t))
            block["techniques_ranked"] = [{"technique": t, "val_score": techs[t]} for t in ranked]
            block["top_techniques"] = ranked[:3]
        else:
            block["best_llm"] = None
        out[f"tier{tier}"] = block
    return out


def _h4(configs: dict, scored: dict, tier: int, target: Optional[dict], metric: str = "macro_f1",
        calibrated: bool = False):
    ids = sorted(c for c in configs if configs[c]["tier"] == tier)
    kind = "tier1" if tier == 1 else "tier2"
    sim = {c: _rows(scored, c, "test_sim", kind, calibrated) for c in ids}
    real = {c: _rows(scored, c, "real", kind, calibrated) for c in ids}
    try:
        return H4.h4_tier(sim, real, tier=tier, target=target, metric=metric)
    except ValueError as e:
        raise Refused(f"H4 tier {tier}: {e}") from e


def _h4_dict(r) -> dict:
    return _clean({"tier": r.tier, "metric": r.metric, "configs": r.configs, "sim": r.sim, "real": r.real,
                   "tau": r.tau, "p_value": r.p_value,
                   "exact": {"p_exact": str(r.exact.p_exact), "n": r.exact.n,
                             "n_permutations_total": r.exact.n_permutations_total, "n_at_least": r.exact.n_at_least},
                   "target": r.target, "excluded": r.excluded})


# --- the run --------------------------------------------------------------------------------------------------------

def run(manifest_path: str, lock_path: str, inputs_path: str, out_path: str, report_path: Optional[str] = None,
        gate=None, gate_bin: Optional[str] = None, h4_rule: Optional[str] = None,
        repo_dir: Optional[str] = None) -> dict:
    out_p = Path(out_path)
    rep_p = Path(report_path) if report_path else out_p.with_name("report.md")
    for p in (out_p, rep_p):
        if p.exists() or p.is_symlink():
            raise Refused(f"once only: {p} exists; the analysis record is write-once")
    if out_p.resolve() == rep_p.resolve():
        raise Refused("--out and --report are the same file")
    check_lock_is_harness_lock(lock_path)
    manifest, manifest_sha, selected = load_analysis_manifest(manifest_path)
    spec = _json(inputs_path, "inputs spec")
    check_spec(spec, selected, manifest)
    configs, arms = spec["configs"], spec["h2_arms"]
    if h4_rule is not None and spec.get("h4_rule") not in (None, h4_rule):
        raise Refused(f"inputs: h4_rule {spec.get('h4_rule')!r} differs from the argument {h4_rule!r}")
    rule = h4_rule or spec.get("h4_rule", "d13")
    if rule not in G1.H4_RULES:
        raise Refused(f"h4_rule must be one of {G1.H4_RULES}")
    inputs = {"analysis_manifest": {"path": manifest_path, "sha256": manifest_sha},
              "study_lock": {"path": lock_path, "sha256": _sha256_bytes(_read(lock_path, "STUDY.lock"))},
              "inputs_spec": {"path": inputs_path, "sha256": _sha256_bytes(_read(inputs_path, "inputs spec"))}}

    # validation runs, lineage, calibration
    runs = {cid: {r["seed"]: load_val_run(r["run_dir"], cid, c, r["seed"]) for r in c["runs"]}
            for cid, c in configs.items()}
    for cid in runs:
        for seed, r in runs[cid].items():
            inputs[f"run.{cid}.seed{seed}.manifest"] = {"path": str(Path(r["dir"]) / "manifest.json"),
                                                        "sha256": r["manifest_sha256"]}
    lineage = check_lineage(configs, runs, arms)
    t_all, cal_meta = load_calibration(spec["calibrated"], configs, runs)
    inputs["calibrated"] = cal_meta
    audit, audit_arms = None, None
    if spec["audit"] is not None:
        a = spec["audit"]
        audit = _json(_need(a, "path", "audit"), "audit score output")
        audit_arms = _need(a, "arms", "audit")
        inputs["audit"] = {"path": a["path"], "sha256": _sha256_bytes(_read(a["path"], "audit"))}
        for role in ("rl", "distill"):
            am = ((audit.get("arms") or {}).get(audit_arms.get(role)) or {}).get("model_id")
            if am not in {r["model_id"] for r in runs[arms[role]].values()}:
                raise Refused(f"audit: arm {audit_arms.get(role)!r} ({role}) has model_id {am!r}, not one of H2's "
                              f"{role} arm's checkpoints")

    # prediction files: present, once each
    pred_files = {}
    seen_path, seen_sha = {}, {}
    sens_tier1 = False
    for cid, c in configs.items():
        for r in c["runs"]:
            for split in SPLITS:
                p = r.get(split)
                if p is None:
                    if split == "sensitivity" and cid in arms.values():
                        raise Refused(f"sensitivity: configuration {cid!r} seed {r['seed']}: H2's arms need their "
                                      "--hidden-exact-p 0 predictions")
                    if split != "sensitivity":
                        raise Refused(f"inputs: configuration {cid!r} seed {r['seed']} has no {split} predictions")
                    continue
                data = _read(p, f"{split} predictions")
                sha = _sha256_bytes(data)
                rp = _resolved(p)
                if rp in seen_path or sha in seen_sha:
                    raise Refused(f"once only: predictions {p} are listed twice (as {seen_path.get(rp) or seen_sha[sha]})")
                seen_path[rp] = seen_sha[sha] = f"{cid}/seed{r['seed']}/{split}"
                pred_files[(cid, r["seed"], split)] = (p, data, sha)
                inputs[f"predictions.{cid}.seed{r['seed']}.{split}"] = {"path": p, "sha256": sha}
                if split == "sensitivity" and c["tier"] == 1:
                    sens_tier1 = True

    with tempfile.TemporaryDirectory(prefix="analysis-run-") as tmp:
        data = Datasets(spec["datasets"], lock_path, manifest, tmp, sens_tier1)
        inputs.update(data.inputs)
        gate = gate if gate is not None else LabelgenGate(gate_bin)

        def binder(split, tier):
            def bind(pred_path, pred_sha, summary):
                s = {"allow_heldout": summary["allow_heldout"],
                     "dataset_resolved": [data.manifest_rows[(split, tier)]["path"]],
                     "dataset_sha256": {data.manifest_rows[(split, tier)]["path"]:
                                        data.manifest_rows[(split, tier)]["sha256"]},
                     "predictions_resolved": _resolved(pred_path), "predictions_sha256": pred_sha}
                try:
                    T.bind_summary(dict(manifest, datasets=[data.manifest_rows[(split, tier)]]), s, pred_path)
                except T.TrackingError as e:
                    raise Refused(f"track binding: {pred_path}: {e}") from e
            return bind

        scored: dict = {cid: {} for cid in configs}
        for (cid, seed, split), (p, raw, sha) in sorted(pred_files.items(), key=lambda kv: tuple(map(str, kv[0]))):
            tier = configs[cid]["tier"]
            if (split, tier) not in data.ds:
                raise Refused(f"inputs: {split} tier-{tier} predictions given for {cid!r} but no {split} tier-{tier} "
                              "dataset")
            scored[cid].setdefault(split, {})[seed] = score_file(
                p, raw, data.ds[(split, tier)], data.expected[(split, tier)], tier, runs[cid][seed],
                real=split == "real", real_candidates=data.real_candidates, gate=gate,
                snapshots=data.snapshots[split], T_all=t_all.get((cid, seed)), bind=binder(split, tier))
        # every input unchanged after scoring
        changed = [k for k, v in inputs.items()
                   if not Path(v["path"]).is_file() or A.sha256_file(v["path"]) != v["sha256"]]
        if changed:
            raise Refused(f"once only: input(s) changed while the run read them: {changed}")
        n_real_explain = data.n_real_explain_not_scored

    # ---- H2 and Gate 1 ----
    def h2_rows(split, role, kind):
        return [r for rows in _rows(scored, arms[role], split, kind).values() for r in rows]

    def explain(split, role):
        rows = h2_rows(split, role, "explain")
        return rows or None

    comp = spec["h2_comparator"]
    rl_ex, d_ex = explain("test_sim", "rl"), explain("test_sim", "distill")
    if (rl_ex is None) != (d_ex is None):
        raise Refused("H2: Explain rows for one arm only")
    try:
        h2 = G1.h2_test(h2_rows("test_sim", "rl", "tier2"), h2_rows("test_sim", "distill", "tier2"),
                        distill_technique=comp, heldout_sha256=data.inputs["dataset.test_sim.tier2"]["sha256"],
                        rl_explain_rows=rl_ex, distill_explain_rows=d_ex, audit=audit, audit_arms=audit_arms)
    except G1.Gate1Error as e:
        raise Refused(f"H2: {e}") from e
    target = dict(Counter(data.ds[("real", 1)][i].get("h1_stratum") for i in data.expected[("real", 1)]))
    if None in target:
        raise Refused("H4 tier 1: a real tier-1 record has no h1_stratum; the reweighting target is the real mix")
    h4_1 = _h4(configs, scored, 1, target)
    h4_2 = _h4(configs, scored, 2, None)
    h4_1_brier = _h4(configs, scored, 1, target, metric="brier", calibrated=True)
    try:
        g1 = G1.gate1(h2, {1: h4_1, 2: h4_2}, distill_technique=comp,
                      expected_heldout_sha256=lock_sha256(lock_path, LOCK_KEYS[("test_sim", 2)]),
                      expected_item_set_sha256=data.item_set["test_sim"], h4_rule=rule)
    except G1.Gate1Error as e:
        raise Refused(f"Gate 1: {e}") from e

    # ---- generator sensitivity (exploratory; never fed to gate1) ----
    srl, sd = explain("sensitivity", "rl"), explain("sensitivity", "distill")
    try:
        h2_sens = G1.h2_test(h2_rows("sensitivity", "rl", "tier2"), h2_rows("sensitivity", "distill", "tier2"),
                             distill_technique=comp, heldout_sha256=data.inputs["dataset.sensitivity.tier2"]["sha256"],
                             rl_explain_rows=srl if sd is not None else None,
                             distill_explain_rows=sd if srl is not None else None, analysis=G1.SENSITIVITY)
    except G1.Gate1Error as e:
        raise Refused(f"sensitivity H2: {e}") from e
    if h2_sens.item_set_sha256 != data.item_set["sensitivity"]:
        raise Refused("sensitivity H2: its item set is not the frozen sensitivity file's review items")

    selection = best_and_top(configs, runs)
    gbt = spec["gbt_config"]
    llm1 = sorted(c for c in configs if configs[c]["tier"] == 1 and configs[c]["model_class"] == "llm")
    best1 = selection["tier1"]["best_llm"]
    sens_t1: dict = {"label": "exploratory", "rule": PLAN["sensitivity"]}
    if best1 and "sensitivity" in scored[gbt] and "sensitivity" in scored[best1] \
            and set(scored[gbt]["sensitivity"]) == {r["seed"] for r in configs[gbt]["runs"]} \
            and set(scored[best1]["sensitivity"]) == {r["seed"] for r in configs[best1]["runs"]}:
        c = vs_gbt(_arm_t1(scored, best1, "sensitivity"), _arm_t1(scored, gbt, "sensitivity"))
        sens_t1.update(best_llm=best1, reference=gbt,
                       contrasts={k: {"observed": b.observed, "ci_low": b.ci_low, "ci_high": b.ci_high}
                                  for k, b in c.items()})
    else:
        sens_t1["not_run"] = ("tier-1 sensitivity predictions for GBT and the validation-best tier-1 LLM (every "
                              "seed) were not supplied")
    h1 = preliminary_h1(scored, llm1, gbt, "test_sim", spec.get("h1_latency_ratios")) if llm1 else \
        {"label": "preliminary, not the H1 test (Gate 2)", "not_run": "no tier-1 LLM configuration selected"}

    # ---- the record ----
    commit, dirty = T._git_info(Path(repo_dir) if repo_dir else STUDY.parent)
    per_config = {}
    for cid, c in configs.items():
        per_config[cid] = {
            "tier": c["tier"], "technique": c["technique"], "model_class": c["model_class"],
            "prompt_variant": c.get("prompt_variant"),
            "d24": (D24_OPTIONS[spec["d24_tier2_distill_reasoning"]]
                    if c["tier"] == 2 and c["technique"] == "distill-reasoning" else None),
            "runs": {str(s): {"model_id": runs[cid][s]["model_id"], "val_score": runs[cid][s]["val_score"],
                              "val_metric": runs[cid][s]["val_metric"],
                              "confirmatory": runs[cid][s]["confirmatory"],
                              "not_confirmatory_because": runs[cid][s]["not_confirmatory_because"],
                              **{split: {k: v for k, v in scored[cid][split][s].items()
                                         if k not in ("items", "calibrated_items")}
                                 for split in SPLITS if s in scored[cid].get(split, {})}}
                     for s in sorted(runs[cid])}}
    checklist = spec_checklist(audit is not None, "not_run" not in sens_t1)
    record = {
        "task": TASK, "git_commit": commit, "git_dirty": dirty, "inputs": inputs, "plan": PLAN,
        "decisions": DECISIONS, "open_decisions": OPEN_DECISIONS,
        "parameters": {"h2_comparator": comp, "h2_arms": arms, "gbt_config": gbt, "h4_rule": rule,
                       "d24_tier2_distill_reasoning": spec.get("d24_tier2_distill_reasoning"),
                       "n_resamples": S.N_RESAMPLES, "bootstrap_seed": S.DEFAULT_SEED, "alpha": G1.ALPHA},
        "selected_configs": selected, "lineage": lineage,
        "frozen": {"lock_keys": {f"{s}.tier{t}": k for (s, t), k in LOCK_KEYS.items()},
                   "expected_item_set_sha256": data.item_set,
                   "real_explain_items_not_scored": n_real_explain},
        "configs": per_config,
        "h2": h2.to_dict(), "gate1": g1.to_dict(),
        "h4": {"tier1": _h4_dict(h4_1), "tier2": _h4_dict(h4_2),
               "tier1_brier_descriptive": _h4_dict(h4_1_brier), "target_real_h1_stratum_counts": target},
        "sensitivity": {"label": "exploratory; never fed to gate1", "rule": PLAN["sensitivity"],
                        "h2": h2_sens.to_dict(), "tier1": sens_t1},
        "preliminary_h1": h1,
        "selection": selection,
        "spec_checklist": checklist,
    }
    record = _clean(record)
    text = json.dumps(record, indent=1, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n"
    report = render_report(record)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    rep_p.parent.mkdir(parents=True, exist_ok=True)
    try:
        with open(out_p, "x", encoding="utf-8") as f:
            f.write(text)
    except FileExistsError as e:
        raise Refused(f"once only: {out_p} appeared while the run computed; nothing written") from e
    try:
        with open(rep_p, "x", encoding="utf-8") as f:
            f.write(report)
    except BaseException:
        out_p.unlink(missing_ok=True)
        raise
    return record


def spec_checklist(audit: bool, sens_t1: bool) -> list:
    """Each test this run carries out, mapped to its plan row, for the spec reviewer."""
    return [
        {"test": "evaluate every selected configuration on held-out simulated and real sets",
         "plan": "Task 1.10 bullet 1", "implemented_by": "harness.load_dataset/guard_real_predictions/evaluate",
         "record": "configs.<id>.runs.<seed>.{test_sim,real}"},
        {"test": "H2", "plan": "§Falsification thresholds row H2; §Multiplicity", "implemented_by": "gate1.h2_test",
         "record": "h2"},
        {"test": "Gate 1 (Holm over {H2, H4})", "plan": "§Multiplicity; D-13; Gate 1",
         "implemented_by": "gate1.gate1", "record": "gate1"},
        {"test": "gate-gaming audit next to H2", "plan": "§Pre-registered secondary analyses (audit)",
         "implemented_by": "gate1.audit_report via h2_test", "record": "h2.audit",
         "status": "included" if audit else "not supplied (audit: null)"},
        {"test": "H4 tier 1 (macro-F1, reweighted to the real h1_stratum mix)", "plan": "row H4; D-17",
         "implemented_by": "h4.h4_tier(tier=1)", "record": "h4.tier1"},
        {"test": "H4 tier 2 (grounded-correct, unweighted)", "plan": "row H4", "implemented_by": "h4.h4_tier(tier=2)",
         "record": "h4.tier2"},
        {"test": "generator sensitivity: H2's two arms (exploratory)", "plan": "§Pre-registered secondary analyses",
         "implemented_by": "gate1.h2_test(analysis='sensitivity_hidden_exact_p0')", "record": "sensitivity.h2"},
        {"test": "generator sensitivity: GBT vs best tier-1 LLM (exploratory)",
         "plan": "§Pre-registered secondary analyses", "implemented_by": "stats.bootstrap (ArmStratifiedDesign)",
         "record": "sensitivity.tier1", "status": "included" if sens_t1 else "not supplied"},
        {"test": "preliminary H1 view", "plan": "Task 1.10 bullet 3; row H1; D-15",
         "implemented_by": "stats.h1_verdict", "record": "preliminary_h1"},
        {"test": "best tier-1 and tier-2 LLM", "plan": "Task 1.10 bullet 4; §Multiplicity Selection",
         "implemented_by": "stats.select_best on validation scores", "record": "selection.tier{1,2}.best_llm"},
        {"test": "top 2–3 techniques per tier", "plan": "Task 1.10 bullet 5 (data unspecified: open decision)",
         "implemented_by": "validation ranking", "record": "selection.tier{1,2}.top_techniques"},
        {"test": "tier-1 calibration of test/real predictions", "plan": "§Primary metrics; D-16",
         "implemented_by": "calibrate.apply_T_all", "record": "configs.<id>.runs.<seed>.*.calibrated_summary"},
    ]


def _f(x, nd=3):
    return "n/a" if x is None else (f"{x:.{nd}f}" if isinstance(x, float) else str(x))


def render_report(r: dict) -> str:
    """A short report.md skeleton, every number taken from the record."""
    g, h2, h4 = r["gate1"], r["h2"], r["h4"]
    sel, h1 = r["selection"], r["preliminary_h1"]
    lines = [
        "# Stage 1 analysis (Task 1.10)", "",
        f"Record: written by `eval/analysis_run.py` at git {r['git_commit'][:12]}"
        f"{' (dirty tree)' if r['git_dirty'] else ''}. Comparator (D-25(a)): `{r['parameters']['h2_comparator']}`; "
        f"H4 rule (D-25(b)): `{r['parameters']['h4_rule']}`.", "",
        "## Gate 1", "",
        f"- H2 (RL − distillation grounded-correct, held-out simulated): observed {_f(h2['observed'])}, "
        f"95% CI [{_f(h2['ci_low'])}, {_f(h2['ci_high'])}], p {_f(h2['p_value'], 4)} → Holm-adjusted "
        f"{_f(g['p_adjusted']['H2'], 4)}: **{g['h2']['verdict']}**.",
        f"- H4 tier 1: τ-b {_f(h4['tier1']['tau'])}, p {_f(h4['tier1']['p_value'], 4)}; tier 2: τ-b "
        f"{_f(h4['tier2']['tau'])}, p {_f(h4['tier2']['p_value'], 4)}: **{g['h4']['verdict']}** "
        f"(by rule: {g['h4_verdict_by_rule']}).",
        f"- H2 real-testbed scope: {g['real_testbed_scope']}.",
    ]
    if h2.get("audit"):
        a = h2["audit"]
        lines.append(f"- Gate-gaming audit, RL − distillation grounded-correct with flagged items as fails: "
                     f"{_f(a['rl_minus_distill_flagged_as_fail'])}.")
    else:
        lines.append("- Gate-gaming audit: not supplied.")
    for n in g.get("notes") or []:
        lines.append(f"- Note: {n}")
    s = r["sensitivity"]["h2"]
    lines += ["", "## Generator sensitivity (exploratory)", "",
              f"- H2 arms on the `--hidden-exact-p 0` set: observed {_f(s['observed'])}, 95% CI "
              f"[{_f(s['ci_low'])}, {_f(s['ci_high'])}]."]
    t1 = r["sensitivity"]["tier1"]
    if "contrasts" in t1:
        lines.append(f"- GBT vs best tier-1 LLM `{t1['best_llm']}`: ΔF1 {_f(t1['contrasts']['delta_f1']['observed'])}, "
                     f"ΔBrier {_f(t1['contrasts']['delta_brier']['observed'])}.")
    else:
        lines.append(f"- Tier 1: {t1.get('not_run')}.")
    lines += ["", "## Preliminary H1 view (not the H1 test; Gate 2)", ""]
    if "not_run" in h1:
        lines.append(f"- {h1['not_run']}.")
    else:
        v = h1.get("h1_verdict") or h1.get("h1_verdict_without_latency")
        for arm, row in sorted(v["per_arm"].items()):
            lines.append(f"- `{arm}` vs GBT: ΔF1 {_f(row['delta_f1']['observed'])} (upper "
                         f"{_f(row['delta_f1']['upper_bound_holds'])}), ΔBrier {_f(row['delta_brier']['observed'])} "
                         f"(upper {_f(row['delta_brier']['upper_bound_holds'])}).")
        lines.append(f"- Verdict: {h1['verdict'] if h1['verdict'] else h1['accuracy_calibration_verdict'] + ' (ΔF1/ΔBrier only; latency not measured)'}.")
    lines += ["", "## Selection on validation (to Stage 3 / Gate-1 decision)", ""]
    for t in (1, 2):
        b = sel[f"tier{t}"]
        lines.append(f"- Tier {t}: best LLM `{b['best_llm']}` ({b['metric']}); top techniques "
                     f"{b.get('top_techniques')} (2 or 3 to Stage 2: Gate-1 decision).")
    lines += ["", "## Open decisions", ""] + [f"- {k}: {v}" for k, v in sorted(r["open_decisions"].items())]
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", required=True, help="the analysis-run track manifest (analysis_run: true)")
    ap.add_argument("--study-lock", required=True, help="ladder-study/STUDY.lock (the harness's own)")
    ap.add_argument("--inputs", required=True, help="the inputs spec (JSON; README *Analysis run*)")
    ap.add_argument("--out", required=True, help="the write-once results record (JSON)")
    ap.add_argument("--report", help="the write-once report.md skeleton (default: report.md next to --out)")
    ap.add_argument("--gate-bin", help="labelgen binary for the tier-2 gate (default: $LABELGEN or labelgen)")
    ap.add_argument("--h4-rule", choices=G1.H4_RULES, help="D-25(b); default the spec's, else 'd13'")
    a = ap.parse_args(argv)
    try:
        run(a.manifest, a.study_lock, a.inputs, a.out, a.report, gate_bin=a.gate_bin, h4_rule=a.h4_rule)
    except (Refused, H.HeldOutError, H.DataError, GateUnavailable, GateError, FileNotFoundError, G1.Gate1Error,
            T.TrackingError) as e:
        print(f"analysis_run: {e}", file=sys.stderr)
        return 2
    print(f"analysis_run: wrote {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
