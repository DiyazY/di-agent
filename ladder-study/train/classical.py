"""Task 1.1 (confirmatory): classical tier-1 baselines, logistic regression and LightGBM.

    python ladder-study/train/classical.py --split <split dir> --out <results/stage1/classical> \
        [--seed 0] [--models lr,lgbm] [--exploratory-platt]
    python ladder-study/train/classical.py --train <tier1/train.jsonl> --val <tier1/val.jsonl> --out <dir>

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
* **Inputs.** Tier-1 train and val files only (``gen/split.py`` names: ``tier1/train.jsonl``,
  ``tier1/val.jsonl``). A path ``track.is_heldout_path`` refuses (a ``test`` file stem or directory, any
  ``real*`` component) is refused before it is opened; every record goes through the pilot's
  ``common.check_record`` (training families only, no ``source: real``) and the harness's
  ``is_real_record`` (session-id and ``real`` markers). Scoring test happens only in P-07's analysis run.
* **Features: ``evidence``.** "The `Evidence` features" are the numeric evidence a candidate carries in
  the labelgen record, i.e. what di-agent's proposer computed and the reviewer is shown, never the
  ground truth (``label``, ``stratum``, ``h1_stratum``) and never the metric names: the 17 columns
  ``pilot/classical.py::EVIDENCE_NAMES`` (|r|, -log10 p, p over the BH bar, n, direction, persistence
  windows and pairs, neighbour count, max and mean neighbour |r|, |r| minus the max neighbour |r|,
  review time, cycle, each end's observation count and current value), computed by the pilot's
  ``evidence_num`` / ``Featuriser("evidence")`` imported unchanged (pilot code is frozen history and is
  not modified). Standardised for LR, raw for LightGBM. The pilot's ``names`` and ``names+evidence``
  sets are not on the confirmatory path and this runner offers no flag for them.
* **Models.** ``sklearn.linear_model.LogisticRegression`` (lbfgs) and ``lightgbm.LGBMClassifier`` itself
  (the plan names LightGBM; the pilot's HistGradientBoosting substitute is not used). If ``import
  lightgbm`` fails -- on macOS the wheel needs ``libomp.dylib`` (Homebrew ``libomp``) -- the runner
  refuses with ``LightGBMUnavailable`` before any output; it never falls back.
* **Hyper-parameters.** A fixed grid per model (``LR_GRID``, ``LGBM_GRID``; LightGBM's other parameters
  ``LGBM_FIXED``), each point scored by 5-fold scenario-grouped CV (``GroupKFold`` on ``scenario``) over
  the WHOLE train file (no calibration hold-out: calibration is on val), selected by mean log-loss
  (ties: first grid point). The final model is refit on all of train. Grid, per-fold scores and the
  choice go to the manifest config. Seeds: LR is deterministic; LightGBM gets ``random_state=seed``,
  ``deterministic=True``, ``force_col_wise=True``, one thread.
* **Orientation.** Classical models have none, so the pilot's ``Orienter("evidence")`` (fit on train's
  undirected items causal in exactly one order) names the source end of each undirected val item, as
  the string form of the prediction's ``orientation`` (``eval/SCHEMA.md``). It is the same for every
  variant of a model.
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

* **Outputs.** One run per (model, variant): ``<out>/<model_id>-<variant>-seed<seed>/`` with
  ``predictions.jsonl`` (harness prediction schema: ``item_id``, ``model_id``, ``seed`` (the model
  seed), ``technique``, ``tier: 1``, ``p_causal``, string ``orientation`` on undirected items; keys
  sorted, so equal seeds give equal bytes), ``summary.json`` (``eval/harness.py`` run in-process on the
  predictions) and ``manifest.json`` (``track.create_manifest``; datasets = the train and val files,
  hashed from the bytes this run parsed; config = features, grid, CV scores, choice, calibration
  temperatures, versions, the exact harness command). The harness is given both the train and the val
  file so its ``dataset_sha256`` map equals the manifest's datasets and ``track.bind_summary`` can bind
  it; it scores only the val predictions (it scores predictions, not dataset records). ``<out>/
  classical.json`` indexes the runs. No latency is written into predictions (it would break byte
  determinism); RPi4/Jetson latency and memory are P-03.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
import platform
import sys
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

from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import log_loss  # noqa: E402
from sklearn.model_selection import GroupKFold  # noqa: E402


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
CV_FOLDS = 5
MODELS = ("lr", "lgbm")
MODEL_IDS = {"lr": "lr-evidence", "lgbm": "lgbm-evidence"}
TIER = 1

LR_GRID = [{"C": c} for c in (0.01, 0.1, 1.0, 10.0)]
LR_FIXED = {"max_iter": 5000, "solver": "lbfgs"}
LGBM_GRID = [{"num_leaves": nl, "learning_rate": lr, "n_estimators": 200}
             for nl in (7, 15) for lr in (0.03, 0.1)]
LGBM_FIXED = {"min_child_samples": 20, "reg_lambda": 1.0, "subsample": 1.0, "colsample_bytree": 1.0,
              "deterministic": True, "force_col_wise": True, "n_jobs": 1, "verbose": -1}

TECH_RAW = "classical-raw"
TECH_TEMP = "classical-temperature"
TECH_PLATT = "classical-platt-exploratory"
VARIANTS = {TECH_RAW: "raw", TECH_TEMP: "temperature", TECH_PLATT: "platt-exploratory"}

LIBOMP_MESSAGE = (
    "lightgbm cannot be imported, so the confirmatory LightGBM run is refused (no fallback to another "
    "GBT). Install the pinned wheel (`pip install -r ladder-study/requirements.txt`); on macOS it needs "
    "the OpenMP runtime libomp.dylib (`brew install libomp`); on Linux, libgomp")


class Refused(RuntimeError):
    """The runner will not run on these inputs."""


class LightGBMUnavailable(Refused):
    pass


def import_lightgbm():
    try:
        import lightgbm
    except (ImportError, OSError) as e:  # OSError: the macOS wheel's dlopen of libomp.dylib
        raise LightGBMUnavailable(f"{LIBOMP_MESSAGE} ({type(e).__name__}: {e})") from e
    return lightgbm


# --- inputs ---------------------------------------------------------------------------

def check_path(path: str, role: str) -> None:
    if T.is_heldout_path(path) or H.is_real_file(path):
        raise Refused(f"{role} file {path} is a test, held-out or real path; Task 1.1 reads train and val "
                      "only (test is scored in the analysis run, P-07)")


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
        try:
            common.check_record(rec, path)
        except common.HeldOutRefused as e:
            raise Refused(f"{path}:{n}: {e}") from e
        if H.is_real_record(rec):
            raise Refused(f"{path}:{n}: record {rec.get('id')!r} is a real-set record; refused")
        if rec.get("tier", TIER) != TIER:
            raise Refused(f"{path}:{n}: record {rec.get('id')!r} is not a tier-1 record")
        recs.append(rec)
    if not recs:
        raise Refused(f"{role} file {path} holds no records")
    return recs, hashlib.sha256(data).hexdigest()


# --- models ---------------------------------------------------------------------------

def grid_for(kind: str) -> list[dict]:
    return LR_GRID if kind == "lr" else LGBM_GRID


def make_model(kind: str, hp: dict, seed: int):
    if kind == "lr":
        return LogisticRegression(**LR_FIXED, **hp)
    lgb = import_lightgbm()
    return lgb.LGBMClassifier(random_state=seed, **LGBM_FIXED, **hp)


def featuriser(kind: str):
    return PC.Featuriser(FEATURE_SET, scale=(kind == "lr"))


def fit(kind: str, hp: dict, seed: int, rs: list[dict]):
    fz = featuriser(kind).fit(rs)
    y = np.array([common.is_causal(r) for r in rs])
    return fz, make_model(kind, hp, seed).fit(fz.transform(rs), y)


def predict(fz, model, rs: list[dict]) -> np.ndarray:
    return model.predict_proba(fz.transform(rs))[:, 1]


def cv_select(kind: str, train: list[dict], seed: int) -> tuple[dict, list[dict]]:
    """5-fold scenario-grouped CV on all of train; the grid point with the lowest mean log-loss."""
    y = np.array([common.is_causal(r) for r in train])
    groups = np.array([r["scenario"] for r in train])
    if len(set(groups)) < CV_FOLDS:
        raise Refused(f"train has {len(set(groups))} scenario(s); {CV_FOLDS}-fold scenario-grouped CV needs "
                      f"at least {CV_FOLDS}")
    folds = list(GroupKFold(n_splits=CV_FOLDS).split(train, y, groups))
    scores, best, best_ll = [], None, math.inf
    for hp in grid_for(kind):
        lls = []
        for tri, tei in folds:
            fz, m = fit(kind, hp, seed, [train[i] for i in tri])
            lls.append(float(log_loss(y[tei], predict(fz, m, [train[i] for i in tei]), labels=[0, 1])))
        mean = float(np.mean(lls))
        scores.append({"hp": hp, "fold_logloss": lls, "mean_logloss": mean})
        if mean < best_ll:
            best, best_ll = hp, mean
    return best, scores


# --- outputs --------------------------------------------------------------------------

def prediction(r: dict, model_id: str, seed: int, technique: str, p: float, orient: str) -> dict:
    out = {"item_id": r["id"], "model_id": model_id, "seed": seed, "technique": technique, "tier": TIER,
           "p_causal": float(min(1.0, max(0.0, p)))}
    if r["undirected"]:
        out["orientation"] = orient
    return out


def write_predictions(path: Path, preds: list[dict]) -> str:
    data = "".join(json.dumps(p, sort_keys=True) + "\n" for p in preds).encode("utf-8")
    path.write_bytes(data)
    return hashlib.sha256(data).hexdigest()


def harness_argv(train_path: str, val_path: str, predictions: Path, summary: Path) -> list[str]:
    return ["--dataset", train_path, "--dataset", val_path, "--predictions", str(predictions),
            "--out", str(summary)]


def run_harness(train_path: str, val_path: str, predictions: Path, summary: Path) -> dict:
    argv = harness_argv(train_path, val_path, predictions, summary)
    rc = H.main(argv)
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


def run(train_path: str, val_path: str, out_dir: str, seed: int = 0, models=MODELS,
        exploratory_platt: bool = False, repo_dir: str | os.PathLike = STUDY.parent) -> dict:
    models = tuple(models)
    bad = [k for k in models if k not in MODELS]
    if bad or not models:
        raise Refused(f"unknown model(s) {bad}; choose from {MODELS}")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise Refused("seed must be an integer")
    if "lgbm" in models:
        import_lightgbm()  # refuse before any input is read or output written
    train, train_sha = load_split_file(train_path, "train")
    val, val_sha = load_split_file(val_path, "val")
    if Path(train_path).resolve() == Path(val_path).resolve():
        raise Refused("train and val are the same file")
    shared = {r["scenario"] for r in train} & {r["scenario"] for r in val}
    if shared:
        raise Refused(f"train and val share scenario(s) {sorted(shared)[:3]}; the split must be scenario-disjoint")
    read_hashes = {str(Path(train_path).resolve()): train_sha, str(Path(val_path).resolve()): val_sha}

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    y_val = np.array([common.is_causal(r) for r in val])
    scen_val = [r["scenario"] for r in val]
    orienter = PC.Orienter(FEATURE_SET).fit(train)
    orients = orienter.orient(val)
    folds = M.scenario_folds(scen_val)
    common_cfg = {
        "task": "1.1", "tier": TIER, "feature_set": FEATURE_SET, "features": EVIDENCE_NAMES,
        "n_train": len(train), "n_val": len(val), "n_train_scenarios": len({r["scenario"] for r in train}),
        "n_val_scenarios": len(folds), "train_pos_rate": float(np.mean([common.is_causal(r) for r in train])),
        "val_pos_rate": float(np.mean(y_val)), "versions": versions(models),
        "orientation": {"method": "pilot/classical.py::Orienter('evidence') fit on train, string orientation",
                        "n_val_undirected": int(sum(bool(r["undirected"]) for r in val))},
    }
    index = {"task": "1.1", "seed": seed, "train": read_hashes, "runs": []}

    for kind in models:
        t0, started = time.perf_counter(), _now()
        model_id = MODEL_IDS[kind]
        hp, cv_scores = cv_select(kind, train, seed)
        fz, model = fit(kind, hp, seed, train)
        p_raw = predict(fz, model, val)
        cf = M.crossfit_temperature(p_raw, y_val, scen_val)
        t_all = M.fit_temperature(p_raw, y_val)
        calib = {"T_0": cf.temperatures[0], "T_1": cf.temperatures[1], "T_all": t_all,
                 "val_folds": {"n_scenarios": [sum(1 for f in folds.values() if f == k) for k in (0, 1)],
                               "n_items": [int(np.sum(cf.fold == k)) for k in (0, 1)],
                               "rule": "metrics.scenario_folds"}}
        model_cfg = {"model": kind, "estimator": ("sklearn.linear_model.LogisticRegression" if kind == "lr"
                                                  else "lightgbm.LGBMClassifier"),
                     "grid": grid_for(kind), "fixed_params": LR_FIXED if kind == "lr" else LGBM_FIXED,
                     "cv": {"n_splits": CV_FOLDS, "split": "sklearn GroupKFold by scenario, all of train",
                            "selection": "mean log-loss, lowest (ties: first grid point)",
                            "scores": cv_scores, "chosen": hp},
                     "n_features": len(EVIDENCE_NAMES)}
        variants = [(TECH_RAW, p_raw, {"method": "none (raw model probabilities)", **calib}),
                    (TECH_TEMP, cf.q, {"method": "metrics.crossfit_temperature on val (2-fold, scenario-"
                                                 "disjoint); confirmatory. Test/real: "
                                                 "metrics.apply_temperature(p, T_all)", **calib})]
        if exploratory_platt:
            fit_rs, cal_rs = PC.calib_split(train)
            fz_p, m_p = fit(kind, hp, seed, fit_rs)
            platt = PC.Platt().fit(predict(fz_p, m_p, cal_rs), np.array([common.is_causal(r) for r in cal_rs]))
            variants.append((TECH_PLATT, platt(predict(fz_p, m_p, val)),
                             {"method": "EXPLORATORY: pilot Platt; model refit on 80% of train scenarios, "
                                        "Platt on the other 20% (pilot/classical.py::calib_split)",
                              "n_fit": len(fit_rs), "n_cal": len(cal_rs)}))
        for tech, p, cal_cfg in variants:
            run_id = f"{model_id}-{VARIANTS[tech]}-seed{seed}"
            rd = out / run_id
            if (rd / "manifest.json").exists():
                raise Refused(f"{rd} already holds a run; choose another --out")
            rd.mkdir(parents=True, exist_ok=True)
            preds = [prediction(r, model_id, seed, tech, float(pi), o) for r, pi, o in zip(val, p, orients)]
            pf, sf = rd / "predictions.jsonl", rd / "summary.json"
            pred_sha = write_predictions(pf, preds)
            summary = run_harness(train_path, val_path, pf, sf)
            cfg = {**common_cfg, **model_cfg, "technique": tech, "calibration": cal_cfg,
                   "predictions_sha256": pred_sha,
                   "harness_command": ["python", "ladder-study/eval/harness.py",
                                       *harness_argv(train_path, val_path, pf, sf)]}
            wall = time.perf_counter() - t0
            m = T.create_manifest(
                run_id=run_id, repo_dir=repo_dir, dataset_paths=[train_path, val_path], config=cfg,
                seed=seed, technique=tech, tier=TIER, model_id=model_id, student_checkpoint_id=None,
                student_checkpoint_revision=None, wall_time_seconds=wall, gpu_hours=0.0,
                started_at=started, ended_at=_now(), status="finished")
            for row in m["datasets"]:  # the hash of the bytes this run parsed
                if row["sha256"] != read_hashes[row["path"]]:
                    raise Refused(f"{row['path']} changed while the run read it")
            T.bind_summary(m, summary, pf)
            m["harness_summary"] = {"path": str(sf.resolve()),
                                    "sha256": hashlib.sha256(sf.read_bytes()).hexdigest()}
            T.validate_heldout(m)
            T.write_manifest(rd / "manifest.json", m)
            t1 = summary["groups"][0].get("tier1") or {}
            index["runs"].append({"run_id": run_id, "model_id": model_id, "technique": tech,
                                  "confirmatory": tech == TECH_TEMP, "hp": hp, "calibration": cal_cfg,
                                  "dir": str(rd), "val_brier": t1.get("brier"), "val_macro_f1": t1.get("macro_f1")})
    with open(out / "classical.json", "w", encoding="utf-8") as f:
        json.dump(index, f, indent=1, sort_keys=True)
    return index


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--split", help="split directory holding tier1/train.jsonl and tier1/val.jsonl")
    ap.add_argument("--train", help="tier-1 train file (instead of --split)")
    ap.add_argument("--val", help="tier-1 val file (instead of --split)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--models", default=",".join(MODELS), help=f"comma-separated subset of {MODELS}")
    ap.add_argument("--exploratory-platt", action="store_true",
                    help="also write the pilot's Platt-on-a-train-split variant, labelled exploratory")
    a = ap.parse_args(argv)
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
