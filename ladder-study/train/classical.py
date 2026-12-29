"""Task 1.1 (confirmatory): classical tier-1 baselines, logistic regression and LightGBM.

    python ladder-study/train/classical.py --split <split dir> --out <results/stage1/classical> \
        [--seed 0] [--models lr,lgbm] [--exploratory-platt]
    python ladder-study/train/classical.py --train <split>/tier1/train.jsonl --val <split>/tier1/val.jsonl --out <dir>

Plan text (``small-models-review-ladder-plan.md``, Task 1.1, frozen):

    "Logistic regression and LightGBM on the `Evidence` features; hyperparameters by 5-fold CV on train"
    "Temperature/Platt calibration on val"

Backlog P-01 (the binding reading): "the confirmatory calibration is C-02's 2-fold scenario-disjoint
temperature scaling on val (the pilot's Platt-on-a-train-split may be kept only as a labelled exploratory
output)". Decision D-16 (``eval/metrics.py::crossfit_temperature``): the cross-fit gives the reported
validation Brier only; test and real predictions are rescaled by ONE temperature refitted on all of the
run's validation predictions (``fit_temperature``).

What this runner does
---------------------
* **Inputs.** The tier-1 train and val files of a ``gen/split.py`` split only: ``<split>/tier1/train.jsonl``
  and ``<split>/tier1/val.jsonl`` (file name = role, parent directory ``tier1``; a ``tier0/`` file or a
  swapped pair is refused). A path ``track.is_heldout_path`` refuses (a ``test`` file stem or directory, any
  ``real*`` component) is refused before it is opened. Every record goes through the pilot's
  ``common.check_record`` (training families only, no ``source: real``), the harness's ``is_real_record``
  (session-id and ``real`` markers) and the tier-1 eligibility the harness scores by: not settled by tier 0
  (``harness._tier0``), not a ``composition`` candidate (``metrics.candidate_label``; tier 0 settles those),
  a labelled review record of tier 1 (no ``tier`` other than 1, no ``task`` other than ``review``). So the
  training target ``common.is_causal`` equals the harness's truth ``candidate_label == causal`` on every
  record used. Train and val must be scenario-disjoint. Scoring test happens only in P-07's analysis run.
* **Features: ``evidence``.** "The `Evidence` features" are the numeric evidence a candidate carries in
  the labelgen record, i.e. what di-agent's proposer computed and the reviewer is shown, never the
  ground truth (``label``, ``stratum``, ``h1_stratum``) and never the metric names: the 17 columns
  ``pilot/classical.py::EVIDENCE_NAMES`` (|r|, -log10 p, p over the BH bar, n, direction, persistence
  windows and pairs, neighbour count, max and mean neighbour |r|, |r| minus the max neighbour |r|,
  review time, cycle, each end's observation count and current value), computed by the pilot's
  ``evidence_num`` (imported unchanged; pilot code is frozen history). Standardised (scaler fitted on the
  training rows of each fit) for LR, raw for LightGBM -- the same matrix as the pilot's
  ``Featuriser("evidence")`` (tested). The pilot's ``names`` sets are not on the confirmatory path.
* **Models.** ``sklearn.linear_model.LogisticRegression`` (lbfgs) and ``lightgbm.LGBMClassifier`` itself
  (the plan names LightGBM; the pilot's HistGradientBoosting substitute is not used anywhere). If ``import
  lightgbm`` fails -- not installed, or on macOS the wheel's ``libomp.dylib`` missing (Homebrew ``libomp``)
  -- the runner refuses with ``LightGBMUnavailable`` before any input is read; it never falls back.
* **Hyper-parameters.** A fixed grid per model (``LR_GRID``, ``LGBM_GRID``; other parameters ``LR_FIXED``,
  ``LGBM_FIXED``), each point scored by 5-fold scenario-grouped CV (``GroupKFold`` on ``scenario``) over
  the WHOLE train file (no calibration hold-out: calibration is on val), selected by mean log-loss (ties:
  first grid point). The final model is refit on all of train. Grid, per-fold scores, each fold's held-out
  scenarios and the choice go to the manifest config.
* **Seeds (lead decision, review round 3): the classical arms do not depend on the seed.** LR (lbfgs) and
  LightGBM (``subsample`` and ``colsample_bytree`` 1.0, no bagging or feature subsampling, ``deterministic=True``,
  ``force_col_wise=True``, one thread) are deterministic given the data, and the CV folds are unshuffled
  ``GroupKFold``. Task 1.1 therefore needs ONE run per model; seed replicates are identical copies and
  meaningless as replicates (a test pins this). ``--seed`` is kept only as a recorded parameter (the
  prediction's ``seed``, LightGBM's ``random_state``, the run id), and every manifest config says so in
  ``seed_dependence`` (``SEED_DEPENDENCE``). The grids are unchanged.
* **Orientation** (lead decision, review round 1). Each arm has an orienter of its own kind: the LR arm a
  LogisticRegression, the LightGBM arm an LGBMClassifier, with the same grid and the same 5-fold
  scenario-grouped CV rule (log-loss); like the arms it does not depend on the seed. Training subset and features are the pilot
  orienter's: train's undirected items causal in exactly one order, target "``from`` is the source"
  (``label == causal``), features ``pilot/classical.py::orient_feats(r, "evidence")`` (each end's value
  and observation count, direction). It names the source end of each undirected val item (p >= 0.5:
  ``from``), the string form of the prediction's ``orientation`` (``eval/SCHEMA.md``); the same for every
  variant of an arm. The harness's ``n_wrong_orientation`` is reported next to macro-F1 in the index.
* **Calibration** of the raw val probabilities p:

  - ``classical-raw``: p itself.
  - ``classical-temperature`` (**confirmatory**): ``metrics.crossfit_temperature(p, y, scenario)`` --
    T_0 fitted on val fold 0 and applied to fold 1, T_1 the reverse (folds ``metrics.scenario_folds``);
    these q are the reported val predictions. ``T_all = metrics.fit_temperature(p, y)`` on all of val is
    recorded for test/real scoring (``metrics.apply_temperature(p_test, T_all)``, P-07); it is never
    applied to val.
  - ``classical-platt-exploratory`` (only with ``--exploratory-platt``): the pilot's procedure, the model
    (same hyper-parameters) refit on 80% of train's scenarios and Platt-scaled on the other 20%
    (``pilot/classical.py::calib_split``); exploratory, never the reported number.

* **All or nothing.** Every model, CV, calibration, an in-memory harness evaluation and the manifests are
  computed before the first directory is made; a failure (``ValueError`` of a degenerate calibration fold,
  ``TrackingError``, harness ``DataError``) is a ``Refused`` (CLI exit 2, no traceback) with nothing
  written. A failure while writing removes what this invocation wrote.
* **Outputs.** One run per (model, variant): ``<out>/<model_id>-<variant>-seed<seed>/`` with
  ``predictions.jsonl`` (harness prediction schema: ``item_id``, ``model_id``, ``seed`` (the model
  seed), ``technique``, ``tier: 1``, ``p_causal``, string ``orientation`` on undirected items; keys
  sorted, so equal seeds give equal bytes), ``summary.json`` (``eval/harness.py`` run in-process),
  ``manifest.json`` (``track.create_manifest``; datasets = the train and val files, hashed from the bytes
  this run parsed; config = features, grid, CV, choice, orienter, calibration temperatures, versions,
  artefact hashes, the sha256 of the raw val probability vector, the exact harness command) and
  ``model/`` (the fitted model and orienter: LR as a pickle of ``{"scaler", "model"}``, LightGBM as
  ``booster_.model_to_string()`` text; ``score_saved`` reloads them). The harness is given both the train
  and the val file so its ``dataset_sha256`` map equals the manifest's datasets and ``track.bind_summary``
  can bind it; it scores only the val predictions (checked: the summary's ``n`` equals the val count).
  ``<out>/classical-<models>-seed<seed>.json`` indexes one invocation; an existing run directory or index
  is refused. No latency is written into predictions (it would break byte determinism); RPi4/Jetson
  latency and memory are P-03.

* **Confirmatory and prompt (P-07b).** Every run records ``config.confirmatory`` (``CONFIRMATORY_RULE``: true only
  for ``classical-temperature``, the rule the index has always used) and a ``prompt_sha256`` of the feature
  definition (``feature_text``), both of which ``eval/analysis_run.py`` reads.
* **Held-out mode (P-07b, ``run_heldout``).** One frozen held-out tier-1 file scored with a selected raw or
  temperature run's saved model (``score_saved``), raw p (the analysis run applies T_all); guards and output shape
  in ``train/heldout.py``.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
import pickle
import platform
import shutil
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
for _d in (STUDY / "eval", STUDY / "track"):
    if str(_d) not in sys.path:
        sys.path.insert(0, str(_d))
if str(STUDY / "pilot") not in sys.path:
    sys.path.append(str(STUDY / "pilot"))  # after train/, so no pilot module shadows a train one

import harness as H  # noqa: E402
import metrics as M  # noqa: E402
import track as T  # noqa: E402
import common  # noqa: E402  (pilot/common.py)
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import heldout as HO  # noqa: E402  (P-07b held-out mode, train/heldout.py)

from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import log_loss  # noqa: E402
from sklearn.model_selection import GroupKFold  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402


def _load_pilot_classical():
    """``pilot/classical.py`` under another module name (this file is also ``classical``)."""
    name = "pilot_classical"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, STUDY / "pilot" / "classical.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


PC = _load_pilot_classical()

FEATURE_SET = "evidence"
EVIDENCE_NAMES = list(PC.EVIDENCE_NAMES)
ORIENT_NAMES = ["from_value", "to_value", "from_n_obs", "to_n_obs", "dir_negative"]  # PC.orient_feats order
CV_FOLDS = 5
MODELS = ("lr", "lgbm")
MODEL_IDS = {"lr": "lr-evidence", "lgbm": "lgbm-evidence"}
ESTIMATORS = {"lr": "sklearn.linear_model.LogisticRegression", "lgbm": "lightgbm.LGBMClassifier"}
TIER = 1
CAUSAL, ORIENT = "causal", "orient"

LR_GRID = [{"C": c} for c in (0.01, 0.1, 1.0, 10.0)]
LR_FIXED = {"max_iter": 5000, "solver": "lbfgs"}
LGBM_GRID = [{"num_leaves": nl, "learning_rate": lr, "n_estimators": 200}
             for nl in (7, 15) for lr in (0.03, 0.1)]
LGBM_FIXED = {"min_child_samples": 20, "reg_lambda": 1.0, "subsample": 1.0, "colsample_bytree": 1.0,
              "deterministic": True, "force_col_wise": True, "n_jobs": 1, "verbose": -1}

SEED_DEPENDENCE = ("none: LR (lbfgs) and LightGBM (no bagging or feature subsampling) are deterministic given "
                   "data; Task 1.1 needs one run per model, seed replicates are meaningless; --seed is a recorded "
                   "parameter only")

TECH_RAW = "classical-raw"
TECH_TEMP = "classical-temperature"
TECH_PLATT = "classical-platt-exploratory"
VARIANTS = {TECH_RAW: "raw", TECH_TEMP: "temperature", TECH_PLATT: "platt-exploratory"}
CONFIRMATORY_RULE = ("true only for classical-temperature: the confirmatory calibration is C-02's 2-fold "
                     "scenario-disjoint temperature scaling on val (backlog P-01, the binding reading of Task 1.1's "
                     "'Temperature/Platt calibration on val'); classical-raw is the uncalibrated reference and the "
                     "pilot Platt variant is exploratory; the index has said so since Task 1.1 ('confirmatory': "
                     "technique == classical-temperature)")


def feature_text() -> str:
    """What ``prompt_sha256`` hashes for a classical run (plan Task 0.12's "prompt" read for a model that is sent
    features, not text; ``eval/analysis_run`` requires a prompt_sha256 on every run): a canonical JSON of the
    feature set, the causal and orientation feature columns in order, and the estimators' feature transform."""
    return json.dumps({"feature_set": FEATURE_SET, "features": EVIDENCE_NAMES, "orient_features": ORIENT_NAMES,
                       "transform": "pilot/classical.py evidence_num / orient_feats; lr: StandardScaler fitted on the "
                                    "training rows; lgbm: raw"}, sort_keys=True, separators=(",", ":"))


def is_confirmatory(technique: str) -> bool:
    return technique == TECH_TEMP


class Refused(RuntimeError):
    """The runner will not run on these inputs."""


class LightGBMUnavailable(Refused):
    def __init__(self, message: str, reason: str):
        super().__init__(message)
        self.reason = reason  # "lightgbm not installed" | "libomp missing" | "lightgbm native library failed"


def import_lightgbm():
    """``lightgbm``, or ``LightGBMUnavailable`` saying which of the two usual causes it is."""
    try:
        import lightgbm
    except ImportError as e:
        raise LightGBMUnavailable(
            "lightgbm is not installed, so the confirmatory LightGBM run is refused (no fallback to another "
            f"GBT): `pip install -r ladder-study/requirements.txt` ({type(e).__name__}: {e})",
            "lightgbm not installed") from e
    except OSError as e:  # the wheel is there but its native library cannot load
        if "libomp" in str(e):
            raise LightGBMUnavailable(
                "lightgbm is installed but its OpenMP runtime libomp.dylib is missing, so the confirmatory "
                f"LightGBM run is refused (no fallback): `brew install libomp` on macOS ({e})",
                "libomp missing") from e
        raise LightGBMUnavailable(
            f"lightgbm is installed but its native library failed to load (Linux: libgomp); refused ({e})",
            "lightgbm native library failed") from e
    return lightgbm


# --- inputs ---------------------------------------------------------------------------

def check_path(path: str, role: str) -> None:
    if T.is_heldout_path(path) or H.is_real_file(path):
        raise Refused(f"{role} file {path} is a test, held-out or real path; Task 1.1 reads train and val "
                      "only (test is scored in the analysis run, P-07)")
    p = Path(path)
    if p.parent.name == "tier0":
        raise Refused(f"{role} file {path} is a tier-0 file; Task 1.1 trains and scores tier 1 only")
    if p.name != f"{role}.jsonl" or p.parent.name != "tier1":
        raise Refused(f"{role} file {path} is not <split>/tier1/{role}.jsonl (gen/split.py naming); "
                      "a renamed or swapped train/val pair is refused")


def check_eligible(rec: dict, where: str) -> None:
    """The record is a scorable tier-1 review item, by the harness's own rules."""
    try:
        common.check_record(rec, where.rsplit(":", 1)[0])
    except common.HeldOutRefused as e:
        raise Refused(f"{where}: {e}") from e
    rid = rec.get("id")
    if H.is_real_record(rec):
        raise Refused(f"{where}: record {rid!r} is a real-set record; refused")
    if rec.get("tier", TIER) != TIER or rec.get("task", "review") != "review":
        raise Refused(f"{where}: record {rid!r} is not a tier-1 review record "
                      f"(tier {rec.get('tier')!r}, task {rec.get('task')!r})")
    try:
        settled = H._tier0(rec)
        label = M.candidate_label(rec["label"], rec.get("label_reverse"), bool(rec["undirected"]))
    except (KeyError, ValueError, H.DataError) as e:
        raise Refused(f"{where}: record {rid!r} is not a labelled tier-1 record: {e}") from e
    if settled is not None:
        raise Refused(f"{where}: record {rid!r} was settled by tier 0 ({settled}); not a tier-1 item")
    if label == M.COMPOSITION:
        raise Refused(f"{where}: record {rid!r} is a composition candidate (settled by tier 0, not scored as a "
                      "binary choice)")


def load_split_file(path: str, role: str) -> tuple[list[dict], str]:
    """Records and the sha256 of the bytes parsed. Path guard first, then every record."""
    check_path(path, role)
    with open(path, "rb") as f:
        data = f.read()
    recs = []
    for n, line in enumerate(data.decode("utf-8").splitlines(), 1):
        if not line.strip():
            continue
        rec = json.loads(line)
        check_eligible(rec, f"{path}:{n}")
        recs.append(rec)
    if not recs:
        raise Refused(f"{role} file {path} holds no records")
    return recs, hashlib.sha256(data).hexdigest()


# --- features, targets, fits ----------------------------------------------------------

def raw_features(rs: list[dict], task: str) -> np.ndarray:
    if task == CAUSAL:
        return np.array([PC.evidence_num(r) for r in rs], dtype=float)
    return np.array([PC.orient_feats(r, FEATURE_SET)[1] for r in rs], dtype=float)


def targets(rs: list[dict], task: str) -> np.ndarray:
    if task == CAUSAL:
        return np.array([common.is_causal(r) for r in rs])
    return np.array([int(r["label"] == "causal") for r in rs])  # 1: `from` is the source


def orient_subset(rs: list[dict]) -> list[dict]:
    """The pilot orienter's training items: undirected, causal in exactly one order."""
    return [r for r in rs if r["undirected"] and (r["label"] == "causal") != (r.get("label_reverse") == "causal")]


def grid_for(kind: str) -> list[dict]:
    return LR_GRID if kind == "lr" else LGBM_GRID


def fixed_for(kind: str) -> dict:
    return LR_FIXED if kind == "lr" else LGBM_FIXED


def make_model(kind: str, hp: dict, seed: int):
    if kind == "lr":
        return LogisticRegression(**LR_FIXED, **hp)
    lgb = import_lightgbm()
    return lgb.LGBMClassifier(random_state=seed, **LGBM_FIXED, **hp)


class Fitted:
    """One estimator and its feature transform (LR: a scaler fitted on its training rows)."""

    def __init__(self, kind: str, task: str, scaler, model):
        self.kind, self.task, self.scaler, self.model = kind, task, scaler, model

    def X(self, rs: list[dict]) -> np.ndarray:
        x = raw_features(rs, self.task)
        return self.scaler.transform(x) if self.scaler is not None else x

    def p(self, rs: list[dict]) -> np.ndarray:
        return self.model.predict_proba(self.X(rs))[:, 1]

    def dump(self) -> tuple[str, bytes]:
        """(file name, bytes): LR pickle of {scaler, model}; LightGBM booster text."""
        if self.kind == "lr":
            return f"{self.task}-lr.pkl", pickle.dumps({"scaler": self.scaler, "model": self.model}, protocol=5)
        return f"{self.task}-lgbm.txt", self.model.booster_.model_to_string().encode("utf-8")


def fit(kind: str, hp: dict, seed: int, rs: list[dict], task: str = CAUSAL) -> Fitted:
    x, y = raw_features(rs, task), targets(rs, task)
    scaler = StandardScaler().fit(x) if kind == "lr" else None
    model = make_model(kind, hp, seed).fit(scaler.transform(x) if scaler is not None else x, y)
    return Fitted(kind, task, scaler, model)


class _Saved:
    def __init__(self, kind, task, scaler, booster, model):
        self.kind, self.task, self.scaler, self.booster, self.model = kind, task, scaler, booster, model

    def p(self, rs):
        x = raw_features(rs, self.task)
        if self.kind == "lr":
            return self.model.predict_proba(self.scaler.transform(x))[:, 1]
        return np.asarray(self.booster.predict(x), dtype=float)


def load_saved(path: str | os.PathLike, kind: str, task: str) -> _Saved:
    data = Path(path).read_bytes()
    if kind == "lr":
        obj = pickle.loads(data)
        return _Saved(kind, task, obj["scaler"], None, obj["model"])
    return _Saved(kind, task, None, import_lightgbm().Booster(model_str=data.decode("utf-8")), None)


def vector_sha256(p) -> str:
    """sha256 of a probability vector as little-endian float64 bytes."""
    return hashlib.sha256(np.asarray(p, dtype="<f8").tobytes()).hexdigest()


def score_saved(run_dir: str | os.PathLike, records: list[dict], cfg: dict | None = None) -> dict:
    """For P-07: reload a raw or temperature run's saved model and orienter (hashes checked against the
    manifest) and score ``records``: raw p, p rescaled by T_all, and orientations. Feeding it the val
    records must reproduce ``config.val_p_raw_sha256`` bit for bit on the same host and build; elsewhere
    compare with a tolerance against the raw run's saved ``p_causal`` (README). Platt runs are refused. It
    reads no file but the run's own; guarding test or real inputs is the caller's (the analysis run's) job.
    ``cfg``: the run's manifest config as the caller already read and bound it (held-out mode), so the artefacts are
    checked against those bytes, not a second read of manifest.json."""
    rd = Path(run_dir)
    if cfg is None:
        cfg = json.loads((rd / "manifest.json").read_text(encoding="utf-8"))["config"]
    if cfg.get("technique") not in (TECH_RAW, TECH_TEMP):
        raise Refused(f"{rd} is a {cfg.get('technique')!r} run; score_saved scores only {TECH_RAW!r} and "
                      f"{TECH_TEMP!r} runs (an exploratory Platt run is never used for test or real scoring)")
    art = cfg["artifacts"]
    loaded = {}
    for role in ("model", "orienter"):
        f = rd / art[role]["path"]
        if hashlib.sha256(f.read_bytes()).hexdigest() != art[role]["sha256"]:
            raise Refused(f"{f} does not match the sha256 its manifest records")
        loaded[role] = load_saved(f, cfg["model"], CAUSAL if role == "model" else ORIENT)
    p = loaded["model"].p(records)
    return {"p_raw": p, "p_temperature": M.apply_temperature(p, cfg["calibration"]["T_all"]),
            "orientation": orientations(loaded["orienter"], records), "T_all": cfg["calibration"]["T_all"]}


def cv_folds(rs: list[dict], what: str) -> list[tuple[np.ndarray, np.ndarray]]:
    groups = np.array([r["scenario"] for r in rs])
    if len(set(groups)) < CV_FOLDS:
        raise Refused(f"{what} has {len(set(groups))} scenario(s); {CV_FOLDS}-fold scenario-grouped CV needs "
                      f"at least {CV_FOLDS}")
    return list(GroupKFold(n_splits=CV_FOLDS).split(rs, groups=groups))


def cv_select(kind: str, rs: list[dict], seed: int, task: str = CAUSAL) -> tuple[dict, dict]:
    """5-fold scenario-grouped CV over ``rs``; the grid point with the lowest mean log-loss."""
    what = "train" if task == CAUSAL else "train's orientation subset"
    folds = cv_folds(rs, what)
    y = targets(rs, task)
    if len(set(y.tolist())) < 2:
        raise Refused(f"{what} holds a single class; nothing to fit")
    scores, best, best_ll = [], None, math.inf
    for hp in grid_for(kind):
        lls = []
        for tri, tei in folds:
            f = fit(kind, hp, seed, [rs[i] for i in tri], task)
            lls.append(float(log_loss(y[tei], f.p([rs[i] for i in tei]), labels=[0, 1])))
        mean = float(np.mean(lls))
        scores.append({"hp": hp, "fold_logloss": lls, "mean_logloss": mean})
        if mean < best_ll:
            best, best_ll = hp, mean
    cv = {"n_splits": CV_FOLDS, "split": f"sklearn GroupKFold by scenario, all of {what}",
          "selection": "mean log-loss, lowest (ties: first grid point)", "scores": scores, "chosen": best,
          "fold_eval_scenarios": [sorted({rs[i]["scenario"] for i in tei}) for _, tei in folds],
          "n_items": len(rs)}
    return best, cv


def orientations(orienter, rs: list[dict]) -> list:
    und = [r for r in rs if r["undirected"]]
    p = iter(orienter.p(und)) if und else iter(())
    return [(r["from"] if next(p) >= 0.5 else r["to"]) if r["undirected"] else None for r in rs]


# --- outputs --------------------------------------------------------------------------

def prediction(r: dict, model_id: str, seed: int, technique: str, p: float, orient) -> dict:
    out = {"item_id": r["id"], "model_id": model_id, "seed": seed, "technique": technique, "tier": TIER,
           "p_causal": float(min(1.0, max(0.0, p)))}
    if r["undirected"]:
        out["orientation"] = orient
    return out


def predictions_bytes(preds: list[dict]) -> bytes:
    return "".join(json.dumps(p, sort_keys=True) + "\n" for p in preds).encode("utf-8")


def harness_argv(train_path: str, val_path: str, predictions: Path, summary: Path) -> list[str]:
    return ["--dataset", train_path, "--dataset", val_path, "--predictions", str(predictions),
            "--out", str(summary)]


def check_scored(summary: dict, val: list[dict], what: str) -> dict:
    """The harness scored exactly the val items, in one group; returns that group."""
    groups = summary.get("groups") or []
    if len(groups) != 1 or groups[0].get("n") != len(val):
        raise Refused(f"{what}: the harness scored {[g.get('n') for g in groups]} item(s), expected one group "
                      f"of the {len(val)} val items")
    return groups[0]


def run_harness(train_path: str, val_path: str, predictions: Path, summary: Path) -> dict:
    """The harness CLI, in-process. Phase 1 already scored these exact predictions against the same
    dataset with ``H.evaluate`` and ``check_scored``."""
    rc = H.main(harness_argv(train_path, val_path, predictions, summary))
    if rc != 0:
        raise Refused(f"harness refused {predictions} (exit {rc}); see its message above")
    return json.loads(summary.read_text(encoding="utf-8"))


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def versions(kinds) -> dict:
    import scipy
    import sklearn
    v = {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
         "scikit-learn": sklearn.__version__}
    if "lgbm" in kinds:
        v["lightgbm"] = import_lightgbm().__version__
    return v


def index_name(models, seed: int) -> str:
    return f"classical-{'-'.join(models)}-seed{seed}.json"


def _arm(kind: str, seed: int, train: list[dict], val: list[dict], exploratory_platt: bool) -> dict:
    """Everything of one model, computed in memory."""
    t0 = time.perf_counter()
    y_val = targets(val, CAUSAL)
    scen_val = [r["scenario"] for r in val]
    hp, cv = cv_select(kind, train, seed, CAUSAL)
    model = fit(kind, hp, seed, train, CAUSAL)
    p_raw = model.p(val)
    osub = orient_subset(train)
    ohp, ocv = cv_select(kind, osub, seed, ORIENT)
    orienter = fit(kind, ohp, seed, osub, ORIENT)
    orients = orientations(orienter, val)
    cf = M.crossfit_temperature(p_raw, y_val, scen_val)
    t_all = M.fit_temperature(p_raw, y_val)
    folds = M.scenario_folds(scen_val)
    calib = {"T_0": cf.temperatures[0], "T_1": cf.temperatures[1], "T_all": t_all,
             "val_folds": {"n_scenarios": [sum(1 for f in folds.values() if f == k) for k in (0, 1)],
                           "n_items": [int(np.sum(cf.fold == k)) for k in (0, 1)],
                           "rule": "metrics.scenario_folds"}}
    model_cfg = {"model": kind, "estimator": ESTIMATORS[kind], "grid": grid_for(kind),
                 "fixed_params": fixed_for(kind), "cv": cv, "n_features": len(EVIDENCE_NAMES),
                 "orienter": {"estimator": ESTIMATORS[kind], "features": ORIENT_NAMES, "grid": grid_for(kind),
                              "fixed_params": fixed_for(kind), "cv": ocv, "chosen": ohp,
                              "training_subset": "train's undirected items causal in exactly one order "
                                                 "(pilot Orienter's); target label == causal (from is source)",
                              "n_train_items": len(osub), "seed": seed,
                              "seed_dependence": SEED_DEPENDENCE,
                              "n_val_undirected": int(sum(bool(r["undirected"]) for r in val))},
                 "val_p_raw_sha256": vector_sha256(p_raw)}
    variants = [(TECH_RAW, p_raw, {"method": "none (raw model probabilities)", **calib}, model),
                (TECH_TEMP, cf.q, {"method": "metrics.crossfit_temperature on val (2-fold, scenario-disjoint); "
                                             "confirmatory. Test/real: metrics.apply_temperature(p, T_all)",
                                   **calib}, model)]
    if exploratory_platt:
        fit_rs, cal_rs = PC.calib_split(train)
        m_p = fit(kind, hp, seed, fit_rs, CAUSAL)
        platt = PC.Platt().fit(m_p.p(cal_rs), targets(cal_rs, CAUSAL))
        variants.append((TECH_PLATT, platt(m_p.p(val)),
                         {"method": "EXPLORATORY: pilot Platt; model refit on 80% of train scenarios, Platt on "
                                    "the other 20% (pilot/classical.py::calib_split)",
                          "n_fit": len(fit_rs), "n_cal": len(cal_rs),
                          "platt_pickle": True}, (m_p, platt)))
    return {"kind": kind, "hp": hp, "model_cfg": model_cfg, "orienter": orienter, "orients": orients,
            "variants": variants, "seconds": time.perf_counter() - t0}


def run(train_path: str, val_path: str, out_dir: str, seed: int = 0, models=MODELS,
        exploratory_platt: bool = False, repo_dir: str | os.PathLike = STUDY.parent) -> dict:
    try:
        return _run(train_path, val_path, out_dir, seed, models, exploratory_platt, repo_dir)
    except Refused:
        raise
    except (ValueError, T.TrackingError, H.DataError, H.HeldOutError) as e:
        raise Refused(f"{type(e).__name__}: {e}") from e


def _run(train_path, val_path, out_dir, seed, models, exploratory_platt, repo_dir) -> dict:
    models = tuple(models)
    bad = [k for k in models if k not in MODELS]
    if bad or not models or len(set(models)) != len(models):
        raise Refused(f"model list {list(models)} is not a subset of {MODELS}")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise Refused("seed must be an integer")
    if "lgbm" in models:
        import_lightgbm()  # refuse before any input is read
    train, train_sha = load_split_file(train_path, "train")
    val, val_sha = load_split_file(val_path, "val")
    if Path(train_path).resolve() == Path(val_path).resolve():
        raise Refused("train and val are the same file")
    shared = {r["scenario"] for r in train} & {r["scenario"] for r in val}
    if shared:
        raise Refused(f"train and val share scenario(s) {sorted(shared)[:3]}; the split must be scenario-disjoint")
    read_hashes = {str(Path(train_path).resolve()): train_sha, str(Path(val_path).resolve()): val_sha}
    out = Path(out_dir)
    idx_path = out / index_name(models, seed)
    if idx_path.exists():
        raise Refused(f"{idx_path} exists; choose another --out or seed")

    # ---- phase 1: compute everything in memory; nothing is written ----
    y_val = targets(val, CAUSAL)
    ds = H.load_dataset([train_path, val_path])
    common_cfg = {
        "task": "1.1", "tier": TIER, "feature_set": FEATURE_SET, "features": EVIDENCE_NAMES,
        "n_train": len(train), "n_val": len(val), "n_train_scenarios": len({r["scenario"] for r in train}),
        "n_val_scenarios": len({r["scenario"] for r in val}),
        "train_pos_rate": float(np.mean(targets(train, CAUSAL))), "val_pos_rate": float(np.mean(y_val)),
        "versions": versions(models), "seed_dependence": SEED_DEPENDENCE}
    plans = []
    for kind in models:
        started = _now()
        arm = _arm(kind, seed, train, val, exploratory_platt)
        model_id = MODEL_IDS[kind]
        orient_name, orient_bytes = arm["orienter"].dump()
        for tech, p, cal_cfg, fitted in arm["variants"]:
            run_id = f"{model_id}-{VARIANTS[tech]}-seed{seed}"
            rd = out / run_id
            if rd.exists():
                raise Refused(f"{rd} exists; choose another --out")
            preds = [prediction(r, model_id, seed, tech, float(pi), o) for r, pi, o in zip(val, p, arm["orients"])]
            summary, _ = H.evaluate(ds, preds)  # the harness's checks, before anything is written
            check_scored(summary, val, run_id)
            files = {}
            if tech == TECH_PLATT:
                m_p, platt = fitted
                name, data = m_p.dump()
                files["model"] = (name, data)
                files["platt"] = ("platt.pkl", pickle.dumps(platt.m, protocol=5))
            else:
                files["model"] = fitted.dump()
            files["orienter"] = (orient_name, orient_bytes)
            artifacts = {role: {"path": f"model/{name}", "sha256": hashlib.sha256(data).hexdigest()}
                         for role, (name, data) in files.items()}
            pbytes = predictions_bytes(preds)
            pf, sf = (out / run_id / "predictions.jsonl"), (out / run_id / "summary.json")
            cfg = {**common_cfg, **arm["model_cfg"], "technique": tech, "calibration": cal_cfg,
                   "confirmatory": is_confirmatory(tech), "confirmatory_rule": CONFIRMATORY_RULE,
                   "predictions_sha256": hashlib.sha256(pbytes).hexdigest(), "artifacts": artifacts,
                   "harness_command": ["python", "ladder-study/eval/harness.py",
                                       *harness_argv(train_path, val_path, pf, sf)]}
            if tech == TECH_PLATT:
                cfg.pop("val_p_raw_sha256")  # that hash is of the main model's p, not this refit's
            m = T.create_manifest(
                run_id=run_id, repo_dir=repo_dir, dataset_paths=[train_path, val_path], config=cfg,
                seed=seed, technique=tech, tier=TIER, model_id=model_id, student_checkpoint_id=None,
                student_checkpoint_revision=None, wall_time_seconds=arm["seconds"], gpu_hours=0.0,
                started_at=started, ended_at=_now(), status="finished", prompt_text=feature_text())
            for row in m["datasets"]:  # the hash of the bytes this run parsed
                if row["sha256"] != read_hashes[row["path"]]:
                    raise Refused(f"{row['path']} changed while the run read it")
            T.validate_heldout(m)
            plans.append({"run_id": run_id, "dir": out / run_id, "manifest": m, "preds": pbytes, "files": files,
                          "model_id": model_id, "technique": tech, "hp": arm["hp"], "calibration": cal_cfg,
                          "orienter_hp": arm["model_cfg"]["orienter"]["chosen"]})
    index = {"task": "1.1", "seed": seed, "models": list(models), "datasets": read_hashes, "runs": []}

    # ---- phase 2: write; on failure remove what this invocation wrote ----
    made_out = not out.exists()
    made = []
    try:
        out.mkdir(parents=True, exist_ok=True)
        for pl in plans:
            rd = pl["dir"]
            rd.mkdir()
            made.append(rd)
            (rd / "model").mkdir()
            for name, data in pl["files"].values():
                (rd / "model" / name).write_bytes(data)
            pf, sf = rd / "predictions.jsonl", rd / "summary.json"
            pf.write_bytes(pl["preds"])
            summary = run_harness(train_path, val_path, pf, sf)
            m = pl["manifest"]
            T.bind_summary(m, summary, pf)
            m["harness_summary"] = {"path": str(sf.resolve()), "sha256": hashlib.sha256(sf.read_bytes()).hexdigest()}
            T.write_manifest(rd / "manifest.json", m)
            t1 = summary["groups"][0].get("tier1") or {}
            index["runs"].append({"run_id": pl["run_id"], "model_id": pl["model_id"], "technique": pl["technique"],
                                  "confirmatory": is_confirmatory(pl["technique"]), "hp": pl["hp"],
                                  "orienter_hp": pl["orienter_hp"], "calibration": pl["calibration"],
                                  "dir": str(rd), "val_macro_f1": t1.get("macro_f1"),
                                  "val_n_wrong_orientation": t1.get("n_wrong_orientation"),
                                  "val_brier": t1.get("brier"), "val_accuracy": t1.get("accuracy")})
        fd, tmp = tempfile.mkstemp(prefix=".index-", dir=out)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(index, f, indent=1, sort_keys=True)
        os.replace(tmp, idx_path)
    except BaseException as e:
        for rd in made:
            shutil.rmtree(rd, ignore_errors=True)
        for leftover in out.glob(".index-*"):
            leftover.unlink(missing_ok=True)
        if made_out:
            shutil.rmtree(out, ignore_errors=True)
        if isinstance(e, (ValueError, T.TrackingError, OSError)):
            raise Refused(f"writing the runs failed, nothing kept: {type(e).__name__}: {e}") from e
        raise
    return index


# --- held-out mode (P-07b) -------------------------------------------------------------

HELDOUT_VERSIONS = ("numpy", "scipy", "scikit-learn")  # what generates (heldout.check_versions); + lightgbm for lgbm
HELDOUT_INHERIT = ("technique", "tier", "model", "estimator", "feature_set", "features", "artifacts",
                   "val_p_raw_sha256", "seed_dependence", "confirmatory_rule")


def run_heldout(validation_run: str, analysis_manifest: str, heldout_path: str, split: str, out_dir: str, *,
                real_candidates: str | None = None, repo_dir: str | os.PathLike = STUDY.parent) -> dict:
    """P-07b: score one frozen held-out file with the saved model and orienter of ``validation_run`` (a raw or
    temperature Task 1.1 run that is one of ``analysis_manifest``'s selected runs; ``score_saved`` checks the artefact
    hashes). The predictions are the raw p (``config.calibration`` "none"): the analysis run applies T_all (D-16), so
    a temperature run's held-out predictions are its model's raw p too. Guards and output shape: ``train/heldout.py``.
    ``config.confirmatory`` is ``CONFIRMATORY_RULE`` on the run's technique AND the validation run's own field (a
    validation run written before the field existed is judged by the rule alone)."""
    try:
        return _heldout(validation_run, analysis_manifest, heldout_path, split, out_dir, real_candidates, repo_dir)
    except Refused:
        raise
    except HO.HeldoutRefused as e:
        raise Refused(f"held-out mode: {e}") from e
    except (ValueError, T.TrackingError, H.DataError, H.HeldOutError, OSError) as e:
        raise Refused(f"{type(e).__name__}: {e}") from e


def _heldout(validation_run, analysis_manifest, path, split, out_dir, real_candidates, repo_dir) -> dict:
    analysis = HO.load_analysis(analysis_manifest)
    val = HO.load_validation(validation_run, analysis)
    vm, vcfg = val["manifest"], val["config"]
    if vcfg.get("task") != "1.1" or vm["technique"] not in (TECH_RAW, TECH_TEMP):
        raise Refused(f"held-out mode: validation run: {vm['run_id']!r} is not a raw or temperature train/classical.py "
                      f"(Task 1.1) run (task {vcfg.get('task')!r}, technique {vm['technique']!r}); an exploratory "
                      "Platt run is never scored on held-out data")
    if vcfg.get("model") not in MODELS or vm["model_id"] != MODEL_IDS[vcfg["model"]]:
        raise Refused(f"held-out mode: validation run: model {vcfg.get('model')!r} / model_id {vm['model_id']!r}")
    if vcfg["model"] == "lgbm":
        import_lightgbm()
    heldout = HO.load_heldout_file(path, split, TIER, analysis, real_candidates)
    for r in heldout["records"]:
        try:
            raw_features([r], CAUSAL)
            if r["undirected"]:
                raw_features([r], ORIENT)
        except (KeyError, TypeError, AttributeError) as e:
            raise Refused(f"held-out mode: held-out file: record {r.get('id')!r} lacks the evidence features "
                          f"({type(e).__name__}: {e})") from e
    rd = HO.preflight(out_dir, val, split)
    HO.check_code(val, repo_dir)
    HO.check_versions(val, versions([vcfg["model"]]), HELDOUT_VERSIONS + (("lightgbm",) if vcfg["model"] == "lgbm" else ()))
    HO.check_configuration(val, {}, {"model_id": MODEL_IDS[vcfg["model"]], "student_checkpoint_id": None,
                                     "student_checkpoint_revision": None, "technique": vm["technique"],
                                     "seed": vm["seed"], "tier": TIER},
                           hashlib.sha256(feature_text().encode("utf-8")).hexdigest())
    started, t0 = _now(), time.perf_counter()
    scored = score_saved(val["dir"], heldout["records"], cfg=vcfg)
    if hashlib.sha256((Path(val["dir"]) / "manifest.json").read_bytes()).hexdigest() != val["sha256"]:
        raise Refused("held-out mode: validation run: its manifest.json changed while the run scored")
    preds = [prediction(r, vm["model_id"], vm["seed"], vm["technique"], float(p), o)
             for r, p, o in zip(heldout["records"], scored["p_raw"], scored["orientation"])]
    seconds = time.perf_counter() - t0
    HO.guard_predictions(heldout, preds)
    why = []
    if not is_confirmatory(vm["technique"]):
        why.append(f"{vm['technique']} is not the confirmatory variant ({CONFIRMATORY_RULE})")
    if vcfg.get("confirmatory", is_confirmatory(vm["technique"])) is not True:
        why.append(f"the validation run records confirmatory {vcfg.get('confirmatory')!r}")
    pbytes = predictions_bytes(preds)
    m = HO.build_manifest(val=val, analysis=analysis, heldout=heldout, preds_bytes=pbytes,
                          inherited={k: vcfg[k] for k in HELDOUT_INHERIT if k in vcfg}, confirmatory=not why,
                          not_confirmatory_because=why, prompt_text=feature_text(), repo_dir=repo_dir,
                          started=started, seconds=seconds, gpu_hours=0.0,
                          extra={"probabilities": "the saved model's raw p (classical.score_saved p_raw); the analysis "
                                                  "run applies T_all (D-16)",
                                 "validation_calibration": vcfg.get("calibration"), "versions": versions([vcfg["model"]])})
    return HO.write(rd, pbytes, m)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--split", help="split directory holding tier1/train.jsonl and tier1/val.jsonl")
    ap.add_argument("--train", help="<split>/tier1/train.jsonl (instead of --split)")
    ap.add_argument("--val", help="<split>/tier1/val.jsonl (instead of --split)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--models", default=",".join(MODELS), help=f"comma-separated subset of {MODELS}")
    ap.add_argument("--exploratory-platt", action="store_true",
                    help="also write the pilot's Platt-on-a-train-split variant, labelled exploratory")
    ap.add_argument("--validation-run", help="held-out mode (P-07b): the selected raw/temperature run directory")
    ap.add_argument("--analysis-manifest", help="held-out mode: the analysis run's manifest (selected_configs)")
    ap.add_argument("--heldout", help="held-out mode: the frozen held-out tier-1 file to score")
    ap.add_argument("--heldout-split", choices=HO.SPLITS, help="held-out mode: which split --heldout is")
    a = ap.parse_args(argv)
    if a.validation_run or a.analysis_manifest or a.heldout or a.heldout_split:
        if a.split or a.train or a.val or a.models != ",".join(MODELS) or a.exploratory_platt or a.seed != 0:
            ap.error("held-out mode takes its model, seed and data from --validation-run; give only --validation-run, "
                     "--analysis-manifest, --heldout, --heldout-split and --out")
        if not (a.validation_run and a.analysis_manifest and a.heldout and a.heldout_split):
            ap.error("held-out mode needs --validation-run, --analysis-manifest, --heldout and --heldout-split")
        try:
            res = run_heldout(a.validation_run, a.analysis_manifest, a.heldout, a.heldout_split, a.out)
        except Refused as e:
            print(f"classical: {e}", file=sys.stderr)
            return 2
        print(json.dumps(res, indent=1, sort_keys=True))
        return 0
    if a.split and (a.train or a.val) or not a.split and not (a.train and a.val):
        ap.error("give --split, or both --train and --val")
    train = a.train or os.path.join(a.split, "tier1", "train.jsonl")
    val = a.val or os.path.join(a.split, "tier1", "val.jsonl")
    try:
        index = run(train, val, a.out, a.seed, [m for m in a.models.split(",") if m], a.exploratory_platt)
    except Refused as e:
        print(f"classical: {e}", file=sys.stderr)
        return 2
    print(json.dumps(index, indent=1, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
