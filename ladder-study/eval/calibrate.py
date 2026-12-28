"""Task 1.9 (confirmatory): temperature-scale every tier-1 model on validation; before/after table.

    python ladder-study/eval/calibrate.py --val <split>/tier1/val.jsonl \
        --run <results/stage1/classical/lr-evidence-raw-seed0> --run <results/stage1/prompting/...> ... \
        [--runs-file runs.txt] --out <results/stage1/calibration> [--results results/stage1/calibrated.json]

Plan text (``small-models-review-ladder-plan.md``, frozen):

    Task 1.9: "Temperature-scale every tier-1 model on val; report before/after ECE"
    Primary metrics: "**Brier score** (after 2-fold scenario-disjoint temperature scaling on validation) is H1's
    calibration criterion; ECE with cluster-bootstrap bias correction is reported as secondary"
    "An item below `MinOptionMass` gets P(causal) = 0.5."

Decision D-16 (backlog section 2; ``metrics.fit_temperature``): one temperature per model run, refitted on all of
its validation predictions (``fit_temperature``), is what P-07 applies to the run's test and real predictions; the
2-fold scenario-disjoint cross-fit (``crossfit_temperature``) is what the validation Brier is reported on.

What it does
------------
* **Inputs.** The val split file (``<split>/tier1/val.jsonl``; a test, held-out or real path, a ``tier0`` file or a
  renamed file is refused before it is opened) and one or more tier-1 run directories, each holding
  ``predictions.jsonl`` (harness prediction schema), ``manifest.json`` (``track.create_manifest``) and
  ``summary.json`` (the harness run its manifest bound). ``--run`` is repeatable; ``--runs-file`` names a text
  file of run directories, one per line (``#`` comments and blank lines ignored).
* **Binding (by content, so a run directory copied from CSC still binds).** For each run: the manifest is a valid
  ``track`` manifest, ``status: finished``, tier 1, not an analysis run, and none of its datasets is a test,
  held-out or real path; the sha256 of ``predictions.jsonl`` equals the manifest's ``config.predictions_sha256``;
  the sha256 of ``summary.json`` equals the manifest's ``harness_summary.sha256``, and the summary scored that same
  predictions file (its ``predictions_sha256``), with ``allow_heldout: false``, on exactly the manifest's dataset
  contents (the set of ``dataset_sha256`` values equals the set of the manifest's dataset digests); the given val
  file's sha256 is one of the manifest's datasets (otherwise: "scored on a different val file"). Every prediction
  is a tier-1 record (``tier`` absent or 1, no ``ladder_action``, no real-record marker) carrying the manifest's
  ``model_id``, ``technique`` and ``seed``; the predicted items are exactly the val items, once each.
* **Already-calibrated runs are refused**, so nothing is scaled twice: a technique naming ``temperature``,
  ``platt`` or ``calibrat`` (``classical-temperature``, ``classical-platt-exploratory``, this script's own
  ``*-temperature`` outputs), or a manifest whose ``config.calibration`` (a string, or a dict's ``method``) does not
  start with ``none``. ``config.calibration`` is required: a raw run says so explicitly (``classical-raw``: a dict
  whose ``method`` is ``none (raw model probabilities)``; ``train/prompting.py``: ``none: raw letter
  probabilities; ...``); a manifest without it is refused. For the classical arms P-06 takes
  the ``classical-raw`` run.
* **Val records** pass the guards ``train/classical.py`` applies, through the same predicates: the pilot's
  ``common.check_record`` (training families only, no ``source: real``), ``harness.is_real_record``, not settled by
  tier 0 (``harness._tier0``), not composition (``metrics.candidate_label``), a tier-1 review record (no ``tier``
  other than 1, no ``task`` other than ``review``).
* **Per run (one row per run; several seeds of one model are calibrated separately, never pooled).** The harness
  scores the source predictions in memory (``harness.evaluate`` on the val dataset) and its rows' ``p_causal`` and
  ``y_true`` are calibrated: P(causal) is ``p_causal`` for a classical record, otherwise
  P(confirm)/(P(confirm)+P(reject)) with the option-mass bookkeeping, and an item whose option mass is below
  ``MIN_OPTION_MASS`` (or whose P(causal) is undefined) is scored at 0.5, the plan's rule
  (``harness.scored_p_causal``); the counts are reported (``n_below_min_mass``, ``n_undefined``). So the
  before-Brier is the harness summary's Brier (bit for bit when the prediction file is in val order, as the runners
  write it). Such an item contributes the constant log 2 to the temperature's log-loss, so it never moves a
  temperature, and rescaling 0.5 gives 0.5. Then ``crossfit_temperature(p, y, scenario)`` gives T_0, T_1 and the
  cross-fitted q, and ``T_all = fit_temperature(p, y)``. Before (p) and after (q): Brier, ECE (15 equal-mass bins)
  and ``ece_bias_corrected`` (scenario clusters, ``ECE_N_BOOT`` resamples, seed ``ECE_SEED``), with n, n_positive
  and the fold sizes. A degenerate fold (one class, all p = 0.5, optimum at a bound) refuses the whole invocation
  (house style); the message names the run (run id and directory).
* **Calibrated val predictions** (per run, ``<out>/<source run_id>-calibrated/``): the source records with q mapped
  back (``map_q``) and ``technique`` = source technique + ``-temperature``; ``p_defer``, ``option_mass``,
  ``orientation_mass``, ``orientation``, ids and seed are kept. The mapping, for an item with s = p_confirm + p_reject:

  - LLM record (``p_confirm/p_reject/p_defer``) that the harness scores as valid: ``p_confirm' = q*s``,
    ``p_reject' = s - p_confirm'``, ``p_defer`` kept, so the total, the option mass (raw-letter mode: the total;
    ``Verdict.Actions`` mode: ``option_mass``), ``decision_share`` and the harness's valid/low-mass/defined flags are
    unchanged (checked with the harness's own ``_prob``; a 1-ulp shortfall at the MinOptionMass boundary is closed by
    nudging ``p_reject'`` up), and the harness's P(causal) = q (checked to 1e-12 before anything is written). A
    record that also carries a ``p_causal`` (ignored by the harness when ``p_confirm`` is present) has it set to q.
  - LLM record the harness does not score as valid (below MinOptionMass, or s = 0): letters left as they are; the
    harness scores it at 0.5 (the plan's rule), and q = 0.5.
  - Classical record (``p_causal`` only): ``p_causal' = q``.

  Every mapped record keeps its original letters as ``p_confirm_raw``/``p_reject_raw`` (``p_causal_raw`` for a
  classical record) and carries the marker ``calibrated``: ``{"method": "crossfit", "T": <the other fold's T>,
  "fold": k, "source_run_id", "source_technique"}`` here, ``{"method": "T_all", "T": T_all, "source_technique"}``
  from ``apply_T_all``.
  **Calibrated records are for the tier-1 P(causal) metrics only (Brier, ECE, the H1 calibration criterion), never
  for the ladder or H5.** Rescaling the letters keeps P(causal) and the forced choice but changes di-agent's action
  (``metrics.choose``: the argmax over confirm/reject/defer and the 0.85/0.95/0.7 thresholds), so a ladder built from
  them would silently change escalation and utility. The harness refuses a ladder record carrying the marker.
  The harness CLI scores the written file against the val file (``summary.json``), bound to a new ``track``
  manifest (datasets: the val file; config: the source run's manifest id and sha256, its predictions sha256, the
  temperatures, the folds, the before/after metrics, the mapping) with ``track.bind_summary``. In phase 1 the
  in-memory harness evaluation must give P(causal) = q per item and a Brier equal to the after-Brier.
* **``calibrated.json``** (``--results``, default ``<out>/calibrated.json``; the plan's file is
  ``results/stage1/calibrated.json``, so pass ``--results results/stage1/calibrated.json``; an existing file is
  refused): the val file
  and its sha256, the ECE settings, and one row per run, sorted by (model_id, technique, seed): model_id,
  technique, seed, source (run directory as given, manifest run_id, manifest sha256, predictions sha256, git
  commit), T_0, T_1, T_all (for P-07), folds, n, n_positive, n_below_min_mass, n_undefined, before, after, and the
  calibrated run (relative directory, technique, predictions sha256). No timestamps or output paths: it and the
  calibrated predictions are byte-identical across invocations on the same inputs (the manifests carry times).
* **Test and real predictions are not read here.** ``apply_T_all(records, T_all, undirected)`` is the pure function
  P-07 calls inside its analysis run: P(causal) per record as the harness scores it, rescaled by ``T_all`` and mapped
  back with ``map_q``. ``undirected`` (item_id -> the dataset record's flag) is required. It refuses an already
  calibrated, tier-2 or ladder record, and a real record that ``harness.guard_real_predictions`` has not verified.
* **All or nothing** (house style of ``train/classical.py``): every input check, fit, metric, mapped prediction,
  in-memory harness evaluation and manifest is computed before ``--out`` is created; an existing ``--out`` is
  refused; a refusal is ``Refused`` (CLI exit 2, a message, nothing written); a failure while writing removes
  ``--out``, and any parent directory of ``--results`` this invocation created.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Mapping, Optional, Sequence

import numpy as np

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
for _d in (HERE, STUDY / "track"):
    if str(_d) not in sys.path:
        sys.path.insert(0, str(_d))
if str(STUDY / "pilot") not in sys.path:
    sys.path.append(str(STUDY / "pilot"))

import harness as H  # noqa: E402
import metrics as M  # noqa: E402
import track as T  # noqa: E402
import common  # noqa: E402  (pilot/common.py)

TASK = "1.9"
TIER = 1
N_BINS = 15
ECE_N_BOOT = 2000
ECE_SEED = 0
TECH_SUFFIX = "-temperature"
RUN_SUFFIX = "-calibrated"
Q_TOL = 1e-12          # harness P(causal) on a mapped record vs q
BRIER_TOL = 1e-9       # harness Brier on the mapped file vs the after-Brier
SCALED_MARKERS = ("temperature", "platt", "calibrat")
PLAN_QUOTE = {
    "task_1_9": "Temperature-scale every tier-1 model on val; report before/after ECE",
    "primary_metrics": "Brier score (after 2-fold scenario-disjoint temperature scaling on validation) is H1's "
                       "calibration criterion; ECE with cluster-bootstrap bias correction is reported as secondary",
    "min_option_mass": "An item below MinOptionMass gets P(causal) = 0.5.",
    "d16": "T_all = fit_temperature on all of the run's val predictions is applied to its test/real predictions; "
           "the 2-fold cross-fit gives the reported validation Brier",
}
MAPPING = ("LLM record scored valid: p_confirm' = q*s, p_reject' = s - p_confirm' with s = p_confirm + p_reject "
           "(1-ulp boundary nudge of p_reject' so the harness's option-mass flags are unchanged); p_defer, "
           "option_mass, orientation_mass and orientation kept (an existing p_causal is set to q). Not valid "
           "(below MinOptionMass or s = 0): letters kept, scored 0.5. Classical record: p_causal' = q. Original "
           "letters kept as p_confirm_raw/p_reject_raw (p_causal_raw); marker 'calibrated'; technique += "
           "'-temperature'. For tier-1 P(causal) metrics only: never for the ladder/H5 (metrics.choose changes).")


class Refused(RuntimeError):
    """calibrate will not run on these inputs."""


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


# --- inputs ---------------------------------------------------------------------------

def _heldout(path: str | os.PathLike) -> bool:
    return T.is_heldout_path(path) or H.is_real_file(str(path))


def check_val_path(path: str) -> None:
    if _heldout(path):
        raise Refused(f"val file {path} is a test, held-out or real path; Task 1.9 reads validation only "
                      "(test and real predictions are rescaled inside P-07's analysis run)")
    p = Path(path)
    if p.parent.name == "tier0":
        raise Refused(f"val file {path} is a tier-0 file; Task 1.9 calibrates tier 1 only")
    if p.name != "val.jsonl" or p.parent.name != "tier1":
        raise Refused(f"val file {path} is not <split>/tier1/val.jsonl (gen/split.py naming)")


def check_val_record(rec: dict, where: str) -> None:
    """A scorable tier-1 review item, by the predicates train/classical.py uses."""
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
        raise Refused(f"{where}: record {rid!r} is a composition candidate (settled by tier 0)")


def _parse_jsonl(path: str, data: bytes) -> list[dict]:
    try:
        return H._parse_jsonl_bytes(path, data)
    except H.DataError as e:
        raise Refused(str(e)) from e


def load_val(path: str) -> tuple[list[dict], str]:
    check_val_path(path)
    try:
        data = Path(path).read_bytes()
    except OSError as e:
        raise Refused(f"cannot read val file {path}: {e}") from e
    recs = _parse_jsonl(path, data)
    for n, rec in enumerate(recs, 1):
        check_val_record(rec, f"{path}:{n}")
    if not recs:
        raise Refused(f"val file {path} holds no records")
    ids = [str(r.get("id")) for r in recs]
    if len(set(ids)) != len(ids):
        raise Refused(f"val file {path} repeats an item id")
    return recs, _sha256(data)


def already_scaled(manifest: dict) -> Optional[str]:
    """Why this run's predictions are already calibrated, or None if they are raw."""
    tech = str(manifest.get("technique", ""))
    for mark in SCALED_MARKERS:
        if mark in tech.lower():
            return f"technique {tech!r} names {mark!r}"
    config = manifest.get("config") or {}
    if "calibration" not in config:
        return "config.calibration is missing (a raw run must say so explicitly, e.g. 'none: ...')"
    cal = config["calibration"]
    method = cal.get("method") if isinstance(cal, dict) else cal
    if not isinstance(method, str) or not method.strip().lower().startswith("none"):
        return f"config.calibration says {method!r}"
    return None


def _read(path: Path, what: str) -> bytes:
    try:
        return path.read_bytes()
    except OSError as e:
        raise Refused(f"cannot read {what} {path}: {e}") from e


def load_run(run_dir: str, val_sha: str, val_ids: set) -> dict:
    """One tier-1 run, bound to its manifest and to the val file by content."""
    rd = Path(run_dir)
    mf, pf, sf = rd / "manifest.json", rd / "predictions.jsonl", rd / "summary.json"
    for f in (mf, pf, sf):
        if _heldout(f):
            raise Refused(f"{f} is a test, held-out or real path; Task 1.9 reads validation predictions only")
    mbytes = _read(mf, "manifest")
    try:
        manifest = json.loads(mbytes.decode("utf-8"))
        T.validate_manifest(manifest)
    except (UnicodeDecodeError, json.JSONDecodeError, T.TrackingError) as e:
        raise Refused(f"{mf}: not a valid track manifest: {e}") from e
    if manifest["status"] != "finished":
        raise Refused(f"{mf}: status {manifest['status']!r}; only finished runs are calibrated")
    if str(manifest["tier"]) != str(TIER):
        raise Refused(f"{mf}: tier {manifest['tier']!r}; Task 1.9 calibrates tier-1 models only")
    if manifest["analysis_run"]:
        raise Refused(f"{mf}: an analysis run; Task 1.9 reads validation runs only")
    bad = [row["path"] for row in manifest["datasets"] if _heldout(row["path"])]
    if bad:
        raise Refused(f"{mf}: datasets include test, held-out or real paths {bad}")
    why = already_scaled(manifest)
    if why:
        raise Refused(f"{mf}: not a raw run ({why}); give the raw run so nothing is scaled twice")
    ds_shas = {row["sha256"] for row in manifest["datasets"]}
    if val_sha not in ds_shas:
        raise Refused(f"{mf}: the model was scored on a different val file (the given val file's sha256 "
                      f"{val_sha[:12]}... is not among the manifest's datasets)")
    pbytes = _read(pf, "predictions")
    psha = _sha256(pbytes)
    if (manifest.get("config") or {}).get("predictions_sha256") != psha:
        raise Refused(f"{pf}: sha256 {psha[:12]}... differs from the manifest's config.predictions_sha256")
    sbytes = _read(sf, "summary")
    if (manifest.get("harness_summary") or {}).get("sha256") != _sha256(sbytes):
        raise Refused(f"{sf}: sha256 differs from the manifest's harness_summary record")
    try:
        summary = json.loads(sbytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as e:
        raise Refused(f"{sf}: not JSON: {e}") from e
    if summary.get("allow_heldout") is not False:
        raise Refused(f"{sf}: allow_heldout is not false")
    if summary.get("predictions_sha256") != psha:
        raise Refused(f"{sf}: the summary scored another predictions file")
    shash = summary.get("dataset_sha256")
    if not isinstance(shash, dict) or set(shash.values()) != ds_shas:
        raise Refused(f"{sf}: the summary's datasets differ from the manifest's")
    preds = _parse_jsonl(str(pf), pbytes)
    seen = set()
    for n, p in enumerate(preds, 1):
        where = f"{pf}:{n}"
        if H.is_real_record(p):
            raise Refused(f"{where}: a real-set prediction; refused")
        if "ladder_action" in p or str(p.get("tier", TIER)) != str(TIER):
            raise Refused(f"{where}: not a tier-1 prediction (tier {p.get('tier')!r})")
        if MARKER in p:
            raise Refused(f"{where}: a calibrated record ({MARKER!r} present); give the raw run")
        for f in ("model_id", "technique", "seed"):
            if p.get(f) != manifest[f]:
                raise Refused(f"{where}: {f} {p.get(f)!r} differs from the manifest's {manifest[f]!r}")
        iid = str(p.get("item_id"))
        if iid in seen:
            raise Refused(f"{where}: item {iid!r} predicted twice")
        seen.add(iid)
    if seen != val_ids:
        missing, extra = sorted(val_ids - seen), sorted(seen - val_ids)
        raise Refused(f"{pf}: predicted items differ from the val items (missing {missing[:3]}, "
                      f"not in val {extra[:3]})")
    return {"dir": run_dir, "manifest": manifest, "manifest_sha256": _sha256(mbytes), "preds": preds,
            "predictions_sha256": psha}


# --- P(causal), the mapping, T_all ----------------------------------------------------

def raw_prob(pred: dict, undirected: bool) -> tuple[float, M.CausalProb]:
    """(P(causal) as the harness scores it, the harness's CausalProb): ``harness.scored_p_causal``, i.e. below
    MinOptionMass or undefined -> 0.5 (the plan's rule)."""
    prob = H._prob(pred, undirected)
    return H.scored_p_causal(prob), prob


MARKER = "calibrated"   # the field every mapped record carries; the harness refuses it as a ladder record
MAX_ULP_NUDGES = 8


def _flags(pred: dict, undirected: bool) -> tuple[bool, bool, bool]:
    prob = H._prob(pred, undirected)
    return prob.valid, prob.low_mass, prob.defined


def map_q(pred: dict, q: float, undirected: bool, marker: dict) -> dict:
    """A copy of ``pred`` whose harness P(causal) is q (module docstring, *Calibrated val predictions*), carrying
    ``marker`` as its ``calibrated`` field and the original letters as ``p_confirm_raw``/``p_reject_raw``
    (``p_causal_raw`` for a classical record). An item the harness does not score as valid (below MinOptionMass,
    or undefined) keeps its letters: the harness scores it at 0.5 = q. For a valid item, the harness's own flags
    (valid, low mass, defined) on the mapped record must equal the source's; a 1-ulp shortfall of the recomputed
    total at the MinOptionMass boundary is closed by nudging ``p_reject'`` up by ulps (q moves by ~1e-16)."""
    out = dict(pred)
    q = float(q)
    out[MARKER] = dict(marker, source_technique=pred.get("technique"))
    out["technique"] = f"{pred.get('technique')}{TECH_SUFFIX}"
    if "p_causal" in pred and pred.get("p_confirm") is None:
        out["p_causal_raw"] = pred["p_causal"]
        out["p_causal"] = q
        return out
    out["p_confirm_raw"], out["p_reject_raw"] = pred["p_confirm"], pred["p_reject"]
    flags = _flags(pred, undirected)
    if not flags[0]:
        return out
    s = float(pred["p_confirm"]) + float(pred["p_reject"])
    out["p_confirm"] = q * s
    out["p_reject"] = s - out["p_confirm"]
    if "p_causal" in pred:
        out["p_causal"] = q
    for _ in range(MAX_ULP_NUDGES):
        if _flags(out, undirected) == flags:
            return out
        out["p_reject"] = math.nextafter(out["p_reject"], math.inf)
    if _flags(out, undirected) != flags:
        raise ValueError(f"map_q: item {pred.get('item_id')!r}: the mapped record changes the harness's "
                         "option-mass flags")
    return out


def _check_record_for_T_all(r: dict) -> None:
    rid = r.get("item_id")
    if MARKER in r:
        raise ValueError(f"apply_T_all: record {rid!r} is already calibrated ({MARKER!r} present)")
    if "ladder_action" in r or str(r.get("tier", TIER)) != str(TIER):
        raise ValueError(f"apply_T_all: record {rid!r} is not a tier-1 prediction (tier {r.get('tier')!r})")
    H._require_verified_real_record(r)  # HeldOutError for a real record not verified by guard_real_predictions


def apply_T_all(records: Sequence[dict], T_all: float, undirected: Mapping[str, bool]) -> list[dict]:
    """P-07's step (D-16): each record's P(causal) as the harness scores it (below MinOptionMass -> 0.5) rescaled
    by ``T_all`` with ``metrics.apply_temperature`` and mapped back with ``map_q``; every output carries the
    ``calibrated`` marker ``{"method": "T_all", "T": T_all, ...}``. Pure: reads no file, returns new records.

    ``undirected`` (required) maps every item_id to its dataset record's ``undirected`` (the harness applies a
    raw-letter record's ``orientation_mass`` only to undirected items). Refused (``ValueError``): a record that is
    already calibrated, a tier-2 or ladder record; a real-set record not verified against the frozen candidates
    (``harness.guard_real_predictions``) raises ``harness.HeldOutError``. The output is for the tier-1 P(causal)
    metrics only, never for the ladder (module docstring)."""
    if not records:
        return []
    for r in records:
        _check_record_for_T_all(r)
    try:
        und = [bool(undirected[str(r["item_id"])]) for r in records]
    except KeyError as e:
        raise ValueError(f"apply_T_all: undirected has no entry for item {e}") from e
    p = [raw_prob(r, u)[0] for r, u in zip(records, und)]
    q = M.apply_temperature(p, T_all)
    marker = {"method": "T_all", "T": float(T_all)}
    return [map_q(r, qi, u, marker) for r, qi, u in zip(records, q, und)]


def metric_block(p: Sequence[float], y: Sequence[int], scenario: Sequence[str]) -> dict:
    bc = M.ece_bias_corrected(p, y, scenario, n_boot=ECE_N_BOOT, seed=ECE_SEED, n_bins=N_BINS)
    return {"brier": M.brier(p, y), "ece_15_equal_mass": M.ece(p, y, N_BINS),
            "ece_bias_corrected": {"value": bc.value, "ece": bc.ece, "bias": bc.bias, "n_boot": bc.n_boot,
                                   "seed": ECE_SEED, "cluster": "scenario"}}


def calibrate_run(run: dict, val_by_id: dict, ds: dict) -> dict:
    """The harness scores the source predictions in memory (``H.evaluate`` against the val dataset ``ds``); its
    rows' ``p_causal`` (below MinOptionMass or undefined -> 0.5, ``harness.scored_p_causal``) and ``y_true`` are
    what is calibrated, so the before-Brier is the harness summary's Brier. Items in val-file order (``val_by_id``
    keeps it): the order train/classical.py fits in, so the optimiser sums in the same order and the temperatures
    agree to the last bit, whatever the prediction file's order (the runners write val order, and then the
    before-Brier equals the source summary's bit for bit)."""
    run_id = run["manifest"]["run_id"]
    try:
        _, rows = H.evaluate(ds, run["preds"])
    except (H.DataError, H.HeldOutError, ValueError) as e:
        raise Refused(f"run {run_id} ({run['dir']}): the harness refused its predictions: {e}") from e
    order = {k: i for i, k in enumerate(val_by_id)}
    by_item = {str(r["item_id"]): r for r in rows}
    preds = sorted(run["preds"], key=lambda p: order[str(p["item_id"])])
    if set(by_item) != {str(p["item_id"]) for p in preds}:
        raise Refused(f"run {run_id} ({run['dir']}): the harness did not score every prediction")
    rows = [by_item[str(p["item_id"])] for p in preds]
    if any(r.get("kind") != "tier1" for r in rows):
        raise Refused(f"run {run_id} ({run['dir']}): the harness did not score every prediction as tier 1")
    recs = [val_by_id[str(p["item_id"])] for p in preds]
    p = [float(r["p_causal"]) for r in rows]
    y = [int(r["y_true"]) for r in rows]
    n_low = sum(bool(r["low_mass"]) for r in rows)
    n_undef = sum(not r["defined"] for r in rows)
    scen = [str(r["scenario"]) for r in recs]
    try:
        cf = M.crossfit_temperature(p, y, scen)
        t_all = M.fit_temperature(p, y)
    except ValueError as e:
        raise Refused(f"run {run_id} ({run['dir']}): calibration refused: {e}") from e
    folds = M.scenario_folds(scen)
    t_applied = [cf.temperatures[1 - int(k)] for k in cf.fold]  # fold k is rescaled by the other fold's T
    return {"preds": preds, "p": p, "q": [float(x) for x in cf.q], "y": y, "scenario": scen,
            "fold": [int(k) for k in cf.fold], "t_applied": t_applied,
            "undirected": [bool(r["undirected"]) for r in recs],
            "T_0": cf.temperatures[0], "T_1": cf.temperatures[1], "T_all": t_all,
            "folds": {"rule": "metrics.scenario_folds",
                      "n_scenarios": [sum(1 for f in folds.values() if f == k) for k in (0, 1)],
                      "n_items": [int(np.sum(cf.fold == k)) for k in (0, 1)]},
            "n": len(preds), "n_positive": int(sum(y)), "n_below_min_mass": int(n_low), "n_undefined": int(n_undef),
            "before": metric_block(p, y, scen), "after": metric_block(cf.q, y, scen)}


def predictions_bytes(preds: list[dict]) -> bytes:
    return "".join(json.dumps(p, sort_keys=True) + "\n" for p in preds).encode("utf-8")


def check_mapped(cal: dict, mapped: list[dict], ds: dict, what: str) -> None:
    """The harness, in memory, reads q back from the mapped records and gives the after-Brier."""
    try:
        summary, items = H.evaluate(ds, mapped)
    except (H.DataError, H.HeldOutError) as e:
        raise Refused(f"{what}: harness refused the calibrated predictions: {e}") from e
    groups = summary.get("groups") or []
    if len(groups) != 1 or groups[0].get("n") != cal["n"]:
        raise Refused(f"{what}: the harness scored {[g.get('n') for g in groups]} item(s), expected {cal['n']}")
    got = {str(r["item_id"]): r["p_causal"] for r in items}
    worst = max(abs(got[str(pr["item_id"])] - q) for pr, q in zip(cal["preds"], cal["q"]))
    if worst > Q_TOL:
        raise Refused(f"{what}: the harness's P(causal) on the mapped records differs from q by {worst:g}")
    if abs(groups[0]["tier1"]["brier"] - cal["after"]["brier"]) > BRIER_TOL:
        raise Refused(f"{what}: the harness's Brier on the mapped records differs from the after-Brier")


# --- run ------------------------------------------------------------------------------

def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def harness_argv(val_path: str, predictions: Path, summary: Path) -> list[str]:
    return ["--dataset", val_path, "--predictions", str(predictions), "--out", str(summary)]


def read_runs_file(path: str) -> list[str]:
    try:
        lines = Path(path).read_text(encoding="utf-8").splitlines()
    except OSError as e:
        raise Refused(f"cannot read --runs-file {path}: {e}") from e
    return [ln.strip() for ln in lines if ln.strip() and not ln.strip().startswith("#")]


def run(run_dirs: Sequence[str], val_path: str, out_dir: str,
        repo_dir: str | os.PathLike = STUDY.parent, results: Optional[str] = None) -> dict:
    try:
        return _run(list(run_dirs), val_path, out_dir, repo_dir, results)
    except Refused:
        raise
    except (ValueError, T.TrackingError, H.DataError, H.HeldOutError) as e:
        raise Refused(f"{type(e).__name__}: {e}") from e


def _run(run_dirs, val_path, out_dir, repo_dir, results) -> dict:
    t_start = time.perf_counter()
    if not run_dirs:
        raise Refused("no run directories given")
    out = Path(out_dir)
    if out.exists():
        raise Refused(f"{out} exists; choose another --out")
    res = Path(results) if results is not None else out / "calibrated.json"
    if res.exists() or res.is_symlink():
        raise Refused(f"{res} exists; choose another --results")
    if res.resolve().parent == res.resolve() or res.resolve() == out.resolve():
        raise Refused(f"--results {res} is not a file path")
    created_top = None  # the highest directory of --results' parent this invocation will create
    for anc in [res.parent, *res.parent.parents]:
        if anc.exists():
            break
        created_top = anc
    resolved = [str(Path(d).resolve()) for d in run_dirs]
    if len(set(resolved)) != len(resolved):
        raise Refused("a run directory is listed twice")
    val, val_sha = load_val(val_path)
    val_by_id = {str(r["id"]): r for r in val}
    runs = [load_run(d, val_sha, set(val_by_id)) for d in run_dirs]
    for key, what in ((lambda r: r["manifest"]["run_id"], "run_id"),
                      (lambda r: (r["manifest"]["model_id"], r["manifest"]["technique"], r["manifest"]["seed"]),
                       "(model_id, technique, seed)")):
        keys = [key(r) for r in runs]
        dup = sorted({str(k) for k in keys if keys.count(k) > 1})
        if dup:
            raise Refused(f"a model is listed twice: {what} {dup}")

    # ---- phase 1: compute everything in memory; nothing is written ----
    ds = H.load_dataset([val_path])
    plans, rows = [], []
    for r in runs:
        started = _now()
        t0 = time.perf_counter()
        m = r["manifest"]
        cal = calibrate_run(r, val_by_id, ds)
        mapped = [map_q(pr, q, u, {"method": "crossfit", "T": t, "fold": k, "source_run_id": m["run_id"]})
                  for pr, q, u, t, k in zip(cal["preds"], cal["q"], cal["undirected"], cal["t_applied"],
                                            cal["fold"])]
        run_id = f"{m['run_id']}{RUN_SUFFIX}"
        check_mapped(cal, mapped, ds, run_id)
        pbytes = predictions_bytes(mapped)
        tech = f"{m['technique']}{TECH_SUFFIX}"
        source = {"dir": r["dir"], "run_id": m["run_id"], "manifest_sha256": r["manifest_sha256"],
                  "predictions_sha256": r["predictions_sha256"], "git_commit": m["git_commit"],
                  "technique": m["technique"], "prompt_sha256": m["prompt_sha256"]}
        temps = {"T_0": cal["T_0"], "T_1": cal["T_1"], "T_all": cal["T_all"]}
        counts = {k: cal[k] for k in ("n", "n_positive", "n_below_min_mass", "n_undefined")}
        rd = out / run_id
        pf, sf = rd / "predictions.jsonl", rd / "summary.json"
        cfg = {"task": TASK, "tier": TIER, "technique": tech, "plan": PLAN_QUOTE, "source": source,
               "calibration": {"method": "eval/calibrate.py: metrics.crossfit_temperature on val (2-fold, "
                                         "scenario-disjoint); these are the cross-fitted q. Test/real: "
                                         "calibrate.apply_T_all(records, T_all) (P-07)",
                               **temps, "folds": cal["folds"]},
               "mapping": MAPPING, "min_option_mass": M.MIN_OPTION_MASS, **counts,
               "before": cal["before"], "after": cal["after"],
               "predictions_sha256": _sha256(pbytes),
               "harness_command": ["python", "ladder-study/eval/harness.py", *harness_argv(val_path, pf, sf)]}
        man = T.create_manifest(
            run_id=run_id, repo_dir=repo_dir, dataset_paths=[val_path], config=cfg, seed=m["seed"],
            technique=tech, tier=TIER, model_id=m["model_id"],
            student_checkpoint_id=m["student_checkpoint_id"],
            student_checkpoint_revision=m["student_checkpoint_revision"],
            teacher_version_id=m["teacher_version_id"], wall_time_seconds=time.perf_counter() - t0,
            gpu_hours=0.0, started_at=started, ended_at=_now(), status="finished")
        if man["datasets"][0]["sha256"] != val_sha:
            raise Refused(f"{val_path} changed while it was read")
        T.validate_heldout(man)
        plans.append({"run_id": run_id, "dir": rd, "manifest": man, "preds": pbytes})
        rows.append({"model_id": m["model_id"], "technique": m["technique"], "seed": m["seed"], "source": source,
                     **temps, "folds": cal["folds"], **counts, "before": cal["before"], "after": cal["after"],
                     "calibrated": {"dir": run_id, "technique": tech, "predictions_sha256": _sha256(pbytes)}})
    rows.sort(key=lambda row: (str(row["model_id"]), str(row["technique"]), str(row["seed"])))
    table = {"task": TASK, "plan": PLAN_QUOTE, "val": {"path": val_path, "sha256": val_sha, "n": len(val),
                                                        "n_scenarios": len({r["scenario"] for r in val})},
             "min_option_mass": M.MIN_OPTION_MASS, "mapping": MAPPING,
             "ece": {"n_bins": N_BINS, "binning": "metrics.equal_mass_bins", "n_boot": ECE_N_BOOT,
                     "seed": ECE_SEED, "cluster": "scenario"},
             "rows": rows}
    table_bytes = (json.dumps(table, indent=1, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")

    # ---- phase 2: write; on failure remove --out ----
    try:
        out.mkdir(parents=True)
        for pl in plans:
            rd = pl["dir"]
            rd.mkdir()
            pf, sf = rd / "predictions.jsonl", rd / "summary.json"
            pf.write_bytes(pl["preds"])
            rc = H.main(harness_argv(val_path, pf, sf))
            if rc != 0:
                raise Refused(f"harness refused {pf} (exit {rc}); see its message above")
            summary = json.loads(sf.read_text(encoding="utf-8"))
            man = pl["manifest"]
            T.bind_summary(man, summary, pf)
            man["harness_summary"] = {"path": str(sf.resolve()), "sha256": _sha256(sf.read_bytes())}
            T.write_manifest(rd / "manifest.json", man)
        res.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(prefix=".calibrated-", dir=res.parent)
        try:
            with os.fdopen(fd, "wb") as f:
                f.write(table_bytes)
            if res.exists():
                raise Refused(f"{res} appeared while writing; nothing kept")
            os.replace(tmp, res)
        finally:
            Path(tmp).unlink(missing_ok=True)
    except BaseException as e:
        shutil.rmtree(out, ignore_errors=True)
        if created_top is not None:
            shutil.rmtree(created_top, ignore_errors=True)
        if isinstance(e, (ValueError, T.TrackingError, OSError)):
            raise Refused(f"writing failed, nothing kept: {type(e).__name__}: {e}") from e
        raise
    table["seconds"] = time.perf_counter() - t_start
    return table


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--val", required=True, help="<split>/tier1/val.jsonl")
    ap.add_argument("--run", action="append", default=[], help="a tier-1 run directory (repeatable)")
    ap.add_argument("--runs-file", help="a text file of run directories, one per line")
    ap.add_argument("--out", required=True, help="output directory (must not exist)")
    ap.add_argument("--results", help="calibrated.json path (default <out>/calibrated.json; the plan's file is "
                                      "results/stage1/calibrated.json); must not exist")
    a = ap.parse_args(argv)
    try:
        dirs = list(a.run) + (read_runs_file(a.runs_file) if a.runs_file else [])
        table = run(dirs, a.val, a.out, results=a.results)
    except Refused as e:
        print(f"calibrate: {e}", file=sys.stderr)
        return 2
    for row in table["rows"]:
        print(f"{row['model_id']} {row['technique']} seed {row['seed']}: T_all {row['T_all']:.4f}, Brier "
              f"{row['before']['brier']:.4f} -> {row['after']['brier']:.4f}, ECE "
              f"{row['before']['ece_15_equal_mass']:.4f} -> {row['after']['ece_15_equal_mass']:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
