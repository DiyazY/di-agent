"""Task 1.1 preview (pilot): classical tier-1 models and the pre-registration baselines.

    python ladder-study/pilot/classical.py --split <split dir> --out <results/pilot/classical>

Trains on ``tier1/train.jsonl`` and scores ``tier1/val.jsonl`` (training families only).

* Feature sets: ``names`` (end metric names and kinds, candidate kind, undirected,
  same-metric), ``evidence`` (|r|, p, BH bar, n, direction, persistence, neighbours,
  timing, the ends' values and observation counts), ``names+evidence``.
* Models: logistic regression (one-hot names + standardised evidence) and a
  histogram gradient-boosted tree (scikit-learn ``HistGradientBoostingClassifier``,
  LightGBM's algorithm; LightGBM itself needs Homebrew libomp, not installed here).
* Hyper-parameters: small grid, 5-fold scenario-grouped CV on the fit part of train,
  selected by log-loss.
* Calibration: train is split by scenario into a fit part (80%) and a calibration part
  (20%); the model is fit on the first, Platt-scaled on the second. Both raw and
  Platt-scaled predictions are written (technique ``classical-raw`` /
  ``classical-platt``).
* Orientation: classical models have none of their own, so a separate classifier on
  the same feature set (trained on undirected training items causal in exactly one
  order) names the source end, passed as the string form of ``orientation``.
* Baselines: majority class; the two-feature rule ("pod<->pod negative; pod->node
  positive iff same resource", i.e. positive iff ``h1_stratum`` is ``pod_node_same`` or
  ``identity``); metric-name-pair majority (majority class per name cell in train,
  global majority for an unseen cell; orientation = the cell's majority source end).
* Latency: per decision, one record -> features -> predict_proba (-> Platt) on this
  machine, single item at a time; peak RSS of the process.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import resource
import statistics
import time
from collections import Counter, defaultdict

import numpy as np

import common
from common import is_causal, read_jsonl

import name_cells as NC

from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.metrics import log_loss
from sklearn.preprocessing import OneHotEncoder, StandardScaler


# --- features -------------------------------------------------------------------------

def end_class(pid: str) -> str:
    if "@" not in pid:
        return "node"
    kind = pid.split("@", 1)[1].split(":", 1)[0]
    if kind in ("pod", "container", "unit"):
        return "pod"
    if kind in ("disk", "net", "cpu"):
        return "device"
    return "subject"


def metric(pid: str) -> str:
    return pid.split("@", 1)[0]


def names_cat(r: dict) -> list[str]:
    return [NC.end_name(r["from"]), NC.end_name(r["to"]), end_class(r["from"]), end_class(r["to"]),
            r.get("kind") or "-", str(bool(r["undirected"])),
            "same" if metric(r["from"]) == metric(r["to"]) else "diff",
            NC.name_cell(r["from"], r["to"], bool(r["undirected"]))]


EVIDENCE_NAMES = ["abs_r", "neg_log10_p", "p_over_bar", "n_obs", "dir_negative", "persistent_windows",
                  "persistence_pairs", "n_neighbours", "nb_max_r", "nb_mean_r", "r_minus_nb_max",
                  "review_at_seconds", "cycle", "from_n_obs", "to_n_obs", "from_value", "to_value"]


def evidence_num(r: dict) -> list[float]:
    nb = [n["abs_r"] for n in r.get("neighbours") or []]
    pb = r.get("p_bar") or 0.0
    return [r["abs_r"], -math.log10(max(r["p_value"], 1e-300)), (r["p_value"] / pb) if pb else 0.0,
            r["n_observations"], 1.0 if r["direction"] == "negative" else 0.0,
            r.get("persistent_windows") or 0, r.get("persistence_pairs") or 0, len(nb),
            max(nb) if nb else 0.0, float(np.mean(nb)) if nb else 0.0, r["abs_r"] - (max(nb) if nb else 0.0),
            r.get("review_at_seconds") or 0, r.get("cycle") or 0,
            r["from_property"].get("n_observations") or 0, r["to_property"].get("n_observations") or 0,
            r["from_property"].get("value") or 0.0, r["to_property"].get("value") or 0.0]


FEATURE_SETS = ("names", "evidence", "names+evidence")


class Featuriser:
    """Fit on training records; transforms one record or many to a dense matrix."""

    def __init__(self, fset: str, scale: bool):
        self.fset, self.scale = fset, scale
        self.enc = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        self.sc = StandardScaler()

    def _parts(self, rs):
        cat = [names_cat(r) for r in rs] if "names" in self.fset else None
        num = np.array([evidence_num(r) for r in rs], dtype=float) if "evidence" in self.fset else None
        return cat, num

    def fit(self, rs):
        cat, num = self._parts(rs)
        if cat is not None:
            self.enc.fit(cat)
        if num is not None and self.scale:
            self.sc.fit(num)
        return self

    def transform(self, rs) -> np.ndarray:
        cat, num = self._parts(rs)
        cols = []
        if cat is not None:
            cols.append(self.enc.transform(cat))
        if num is not None:
            cols.append(self.sc.transform(num) if self.scale else num)
        return np.hstack(cols)


def orient_feats(r: dict, fset: str) -> tuple[list[str], list[float]]:
    """Ordered (from, to) features for the orientation classifier."""
    cat = [NC.end_name(r["from"]), NC.end_name(r["to"]), end_class(r["from"]), end_class(r["to"])] \
        if "names" in fset else []
    fp, tp = r["from_property"], r["to_property"]
    num = [fp.get("value") or 0.0, tp.get("value") or 0.0, fp.get("n_observations") or 0,
           tp.get("n_observations") or 0, 1.0 if r["direction"] == "negative" else 0.0] if "evidence" in fset else []
    return cat, num


class Orienter:
    """Which end of an undirected candidate is the source (string orientation)."""

    def __init__(self, fset: str):
        self.fset = fset
        self.enc = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        self.model = None
        self.const = 1

    def _X(self, rs, fit=False):
        cats = [orient_feats(r, self.fset)[0] for r in rs]
        nums = [orient_feats(r, self.fset)[1] for r in rs]
        cols = []
        if cats and cats[0]:
            if fit:
                self.enc.fit(cats)
            cols.append(self.enc.transform(cats))
        if nums and nums[0]:
            cols.append(np.array(nums, dtype=float))
        return np.hstack(cols)

    def fit(self, rs):
        tr = [r for r in rs if r["undirected"] and (r["label"] == "causal") != (r.get("label_reverse") == "causal")]
        y = np.array([int(r["label"] == "causal") for r in tr])
        if len(set(y)) < 2:
            self.const = int(y.mean() >= 0.5) if len(y) else 1
            return self
        self.model = HistGradientBoostingClassifier(max_iter=200, random_state=0).fit(self._X(tr, fit=True), y)
        return self

    def orient(self, rs) -> list[str]:
        if self.model is None:
            return [r["from"] if self.const else r["to"] for r in rs]
        p = self.model.predict_proba(self._X(rs))[:, 1]
        return [r["from"] if pi >= 0.5 else r["to"] for r, pi in zip(rs, p)]


# --- models ---------------------------------------------------------------------------

LR_GRID = [{"C": c} for c in (0.03, 0.3, 3.0)]
GBT_GRID = [{"learning_rate": lr, "max_leaf_nodes": ml, "max_iter": 300, "l2_regularization": 1.0}
            for lr in (0.05, 0.1) for ml in (15, 31)]


def make_model(kind: str, hp: dict):
    if kind == "lr":
        return LogisticRegression(max_iter=5000, **hp)
    return HistGradientBoostingClassifier(random_state=0, **hp)


def select_hp(kind, fset, rs, y, groups) -> tuple[dict, float]:
    grid = LR_GRID if kind == "lr" else GBT_GRID
    best, best_ll = None, math.inf
    for hp in grid:
        lls = []
        for tri, tei in GroupKFold(n_splits=5).split(rs, y, groups):
            tr = [rs[i] for i in tri]
            te = [rs[i] for i in tei]
            fz = Featuriser(fset, scale=(kind == "lr")).fit(tr)
            m = make_model(kind, hp).fit(fz.transform(tr), y[tri])
            lls.append(log_loss(y[tei], m.predict_proba(fz.transform(te))[:, 1], labels=[0, 1]))
        ll = float(np.mean(lls))
        if ll < best_ll:
            best, best_ll = hp, ll
    return best, best_ll


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


class Platt:
    def fit(self, p, y):
        self.m = LogisticRegression(C=1e6, max_iter=1000).fit(logit(np.asarray(p)).reshape(-1, 1), y)
        return self

    def __call__(self, p):
        return self.m.predict_proba(logit(np.asarray(p)).reshape(-1, 1))[:, 1]


def calib_split(rs: list[dict], frac: float = 0.2, seed: str = "pilot-calib"):
    """Scenario-grouped fit/calibration split of train, by hash (deterministic)."""
    scen = sorted({r["scenario"] for r in rs}, key=lambda s: hashlib.sha256(f"{seed}:{s}".encode()).hexdigest())
    cal = set(scen[:max(1, round(frac * len(scen)))])
    return [r for r in rs if r["scenario"] not in cal], [r for r in rs if r["scenario"] in cal]


# --- baselines --------------------------------------------------------------------------

def two_feature_rule(r: dict) -> int:
    return int(r.get("h1_stratum") in ("pod_node_same", "identity"))


class CellMajority:
    def fit(self, rs):
        self.cells = defaultdict(list)
        self.src = defaultdict(Counter)
        for r in rs:
            c = NC.record_cell(r)
            self.cells[c].append(is_causal(r))
            if r["undirected"]:
                if r["label"] == "causal":
                    self.src[c][NC.end_name(r["from"])] += 1
                if r.get("label_reverse") == "causal":
                    self.src[c][NC.end_name(r["to"])] += 1
        self.prior = float(np.mean([is_causal(r) for r in rs]))
        return self

    def p(self, r) -> float:
        ys = self.cells.get(NC.record_cell(r))
        if not ys:
            return self.prior
        return (sum(ys) + self.prior) / (len(ys) + 1)  # one pseudo-count at the prior

    def orient(self, r) -> str:
        cnt = self.src.get(NC.record_cell(r))
        if cnt:
            top = cnt.most_common(1)[0][0]
            if NC.end_name(r["to"]) == top and NC.end_name(r["from"]) != top:
                return r["to"]
        return r["from"]


# --- run ----------------------------------------------------------------------------------

def peak_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024)  # bytes on macOS


def pred(r, model_id, technique, p, orient=None, latency_ms=None):
    out = {"item_id": r["id"], "model_id": model_id, "seed": 0, "technique": technique, "tier": 1,
           "p_causal": float(min(1.0, max(0.0, p)))}
    if r["undirected"] and orient is not None:
        out["orientation"] = orient
    if latency_ms is not None:
        out["latency_ms"] = latency_ms
        out["peak_mem_mb"] = round(peak_mb(), 1)
    return out


def run(split_dir: str, out_dir: str) -> dict:
    os.makedirs(out_dir, exist_ok=True)
    train = read_jsonl(os.path.join(split_dir, "tier1", "train.jsonl"))
    val = read_jsonl(os.path.join(split_dir, "tier1", "val.jsonl"))
    fit_rs, cal_rs = calib_split(train)
    y_fit = np.array([is_causal(r) for r in fit_rs])
    y_cal = np.array([is_causal(r) for r in cal_rs])
    groups = np.array([r["scenario"] for r in fit_rs])
    info = {"n_train": len(train), "n_fit": len(fit_rs), "n_cal": len(cal_rs), "n_val": len(val),
            "train_pos_rate": float(np.mean([is_causal(r) for r in train])), "models": {}}
    preds = []

    for fset in FEATURE_SETS:
        orienter = Orienter(fset).fit(fit_rs)
        for kind in ("lr", "gbt"):
            t0 = time.perf_counter()
            hp, cv_ll = select_hp(kind, fset, fit_rs, y_fit, groups)
            fz = Featuriser(fset, scale=(kind == "lr")).fit(fit_rs)
            m = make_model(kind, hp).fit(fz.transform(fit_rs), y_fit)
            platt = Platt().fit(m.predict_proba(fz.transform(cal_rs))[:, 1], y_cal)
            train_s = time.perf_counter() - t0
            mid = f"{kind}-{fset}"
            # batch predictions
            p_raw = m.predict_proba(fz.transform(val))[:, 1]
            p_cal = platt(p_raw)
            ors = orienter.orient(val)
            # per-decision latency: one record at a time, end to end
            lat = []
            for r in val:
                s = time.perf_counter()
                pr = m.predict_proba(fz.transform([r]))[:, 1]
                platt(pr)
                if r["undirected"]:
                    orienter.orient([r])
                lat.append((time.perf_counter() - s) * 1000)
            for r, a, b, o, l in zip(val, p_raw, p_cal, ors, lat):
                preds.append(pred(r, mid, "classical-raw", a, o, l))
                preds.append(pred(r, mid, "classical-platt", b, o, l))
            info["models"][mid] = {"hp": hp, "cv_logloss": cv_ll, "train_seconds": round(train_s, 2),
                                   "median_latency_ms": statistics.median(lat),
                                   "p95_latency_ms": float(np.percentile(lat, 95)),
                                   "n_features": int(fz.transform(val[:1]).shape[1])}

    # baselines (no calibration: they are what they are)
    prior = info["train_pos_rate"]
    cm = CellMajority().fit(train)
    for r in val:
        preds.append(pred(r, "majority-class", "baseline", prior))
        preds.append(pred(r, "two-feature-rule", "baseline", float(two_feature_rule(r))))
        preds.append(pred(r, "name-pair-majority", "baseline", cm.p(r), cm.orient(r)))
    info["peak_rss_mb"] = round(peak_mb(), 1)
    with open(os.path.join(out_dir, "predictions.jsonl"), "w") as f:
        for p in preds:
            f.write(json.dumps(p) + "\n")
    with open(os.path.join(out_dir, "classical_info.json"), "w") as f:
        json.dump(info, f, indent=1)
    return info


def seed_noise(split_dir: str, out_dir: str, n_seeds: int = 5) -> dict:
    """Training-seed noise of the reference GBT (names+evidence): refit with the
    hyper-parameters chosen in ``run`` on n different fit/calibration splits of train and
    with feature subsampling (max_features 0.8) under a different random state; macro-F1 on val."""
    from sklearn.metrics import f1_score
    train = read_jsonl(os.path.join(split_dir, "tier1", "train.jsonl"))
    val = read_jsonl(os.path.join(split_dir, "tier1", "val.jsonl"))
    with open(os.path.join(out_dir, "classical_info.json")) as f:
        hp = json.load(f)["models"]["gbt-names+evidence"]["hp"]
    y_val = np.array([is_causal(r) for r in val])
    res = []
    for s in range(n_seeds):
        fit_rs, _ = calib_split(train, seed=f"pilot-calib-{s}")
        fz = Featuriser("names+evidence", scale=False).fit(fit_rs)
        m = make_model("gbt", hp).set_params(random_state=s, max_features=0.8).fit(fz.transform(fit_rs),
                                                                  np.array([is_causal(r) for r in fit_rs]))
        p = m.predict_proba(fz.transform(val))[:, 1]
        # forced choice with the orientation rule needs the harness; here the
        # action-level F1 (orientation ignored) is enough to size seed noise
        res.append(float(f1_score(y_val, (p >= 0.5).astype(int), average="macro")))
    out = {"model": "gbt-names+evidence", "hp": hp, "n_seeds": n_seeds, "macro_f1_action_level": res,
           "mean": float(np.mean(res)), "sd": float(np.std(res, ddof=1)), "range": float(max(res) - min(res))}
    with open(os.path.join(out_dir, "seed_noise.json"), "w") as f:
        json.dump(out, f, indent=1)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--split", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed-noise-only", action="store_true")
    a = ap.parse_args(argv)
    if a.seed_noise_only:
        print(json.dumps(seed_noise(a.split, a.out), indent=1))
        return 0
    info = run(a.split, a.out)
    seed_noise(a.split, a.out)
    print(json.dumps(info, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
