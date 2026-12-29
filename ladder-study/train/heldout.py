"""P-07b: the held-out mode shared by ``train/prompting.py``, ``train/score_checkpoint.py`` and ``train/classical.py``.

A runner in held-out mode scores one frozen held-out file (simulated test, real, or the ``--hidden-exact-p 0``
sensitivity set) with the configuration of one named validation run, for the analysis run (``eval/analysis_run.py``,
plan Task 1.10) to score once. Torch-free; every refusal is ``HeldoutRefused`` (a runner re-raises it as its own
``Refused``), its message starting with the guard's name.

Guards (in order, before any model work):

* ``analysis manifest``: ``--analysis-manifest`` is a valid finished track manifest with ``analysis_run: true`` and
  a non-empty ``selected_configs`` object (``eval/analysis_run.load_analysis_manifest``'s shape), its
  ``selected_configs_file`` still hashing to the recorded sha256 (the held-out manifest names the same file).
* ``validation run``: ``--validation-run <run_dir>`` holds a finished validation run (``analysis_run`` false, a valid
  track manifest without held-out data) whose ``run_id`` and manifest sha256 are one of the analysis manifest's
  selected runs (``selected_configs.<id>.runs.<seed>``, the run's own seed), of that entry's technique.
* ``held-out file``: the scored file is a held-out path (``track.is_heldout_path``) and exactly one of the analysis
  manifest's datasets (path and sha256 of the bytes read); ``--heldout-split`` (``test_sim`` | ``real`` |
  ``sensitivity``, a label recorded in the manifest) is ``real`` exactly when the file is a real-set file.
* ``real set``: real records are verified against the frozen candidates (``harness._load_frozen_candidates``: the
  candidates file's sha256 against STUDY.lock's ``real_set_candidates_sha256``; ``harness._verify_real_records``) from
  the bytes read, no copy written; real Explain items are not scored (the harness refuses them until they are
  pinned); the predictions pass ``harness.guard_real_predictions`` (C-09) before anything is written.
* ``configuration``: the runner computes what it would record for the configuration it is about to run and every key
  of ``COMPARED`` (``eval/analysis_run.COMPARED_CONFIG`` plus the adapter sha256 and the thinking flag) must equal the
  validation run's where that run records it; the identity (model_id, student checkpoint id and revision, technique,
  seed, tier, prompt_sha256) must equal it too. Nothing of the configuration comes from new flags.

Items scored: tier 1, ``eval/analysis_run``'s rule (not settled by tier 0, tier 1, task review); tier 2, every record,
on the real set its review tasks only. Outputs: ``<out>/<validation run_id>-<split>/{predictions.jsonl,
manifest.json}``, no harness summary: test predictions are scored once, in the analysis run. The manifest meets
``eval/analysis_run.HELDOUT_MANIFEST_FIELDS``: ``analysis_run`` true with the analysis manifest's selected-configs
file, datasets exactly the held-out file, ``config.predictions_sha256``, ``config.validation_run`` {run_id,
manifest_sha256}, ``config.calibration`` "none: ...", ``config.confirmatory`` (the validation run's AND this run's),
the compared keys copied from the validation run.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import shutil
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
for _d in (STUDY / "eval", STUDY / "track"):
    if str(_d) not in sys.path:
        sys.path.insert(0, str(_d))

import harness as H  # noqa: E402
import track as T  # noqa: E402

SPLITS = ("test_sim", "real", "sensitivity")
# eval/analysis_run.COMPARED_CONFIG (what the analysis run compares), plus what identity also needs equal
COMPARED = ("variant", "reading", "decoding", "chat_template", "checkpoint_id", "student", "letter_rule", "renderer",
            "prompt", "adapter_sha256", "thinking")
CALIBRATION = "none: raw predictions; the analysis run applies T_all (D-16) to tier 1"
IDENTITY = ("model_id", "student_checkpoint_id", "student_checkpoint_revision", "technique", "seed", "tier",
            "prompt_sha256")


class HeldoutRefused(ValueError):
    """Held-out mode will not run on these inputs."""


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _read(path, what: str) -> bytes:
    try:
        return Path(path).read_bytes()
    except (OSError, TypeError) as e:
        raise HeldoutRefused(f"{what}: cannot read {path}: {e}") from e


def _json(data: bytes, where: str):
    try:
        return json.loads(data.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as e:
        raise HeldoutRefused(f"{where}: not readable JSON ({e})") from e


# --- the guards -----------------------------------------------------------------------------------------------------

def load_analysis(path: str) -> dict:
    """The analysis-run manifest (``analysis manifest`` guard)."""
    if not path:
        raise HeldoutRefused("analysis manifest: held-out mode needs --analysis-manifest (the analysis run's manifest, "
                             "analysis_run true, selected_configs); test predictions exist only for its selected runs")
    data = _read(path, "analysis manifest")
    m = _json(data, f"analysis manifest {path}")
    try:
        T.validate_heldout(m)
    except T.TrackingError as e:
        raise HeldoutRefused(f"analysis manifest: {path} is not a valid track manifest ({e})") from e
    if m["analysis_run"] is not True or m["status"] != "finished":
        raise HeldoutRefused(f"analysis manifest: {path} has analysis_run {m['analysis_run']!r}, status "
                             f"{m['status']!r}; held-out mode needs a finished analysis run")
    sel = m.get("selected_configs")
    if not isinstance(sel, dict) or not sel:
        raise HeldoutRefused(f"analysis manifest: {path}: selected_configs must be an object config_id -> {{technique, "
                             "runs: {seed: {run_id, manifest_sha256}}}}")
    sf = m.get("selected_configs_file") or {}
    if not isinstance(sf.get("path"), str) or _sha(_read(sf["path"], "analysis manifest: selected-configs file")) \
            != sf.get("sha256"):
        raise HeldoutRefused(f"analysis manifest: {path}: its selected_configs_file {sf.get('path')!r} no longer hashes "
                             "to the recorded sha256")
    return {"path": str(Path(path).resolve()), "sha256": _sha(data), "manifest": m, "selected": sel,
            "selected_file": sf["path"]}


def load_validation(run_dir: str, analysis: dict) -> dict:
    """The validation run, bound to one of the analysis manifest's selected runs (``validation run`` guard)."""
    if not run_dir:
        raise HeldoutRefused("validation run: held-out mode needs --validation-run <run dir>")
    mf = Path(run_dir) / "manifest.json"
    data = _read(mf, "validation run")
    m = _json(data, f"validation run {mf}")
    try:
        T.validate_heldout(m)
    except T.TrackingError as e:
        raise HeldoutRefused(f"validation run: {mf} is not a valid validation manifest ({e})") from e
    if m["status"] != "finished" or m["analysis_run"]:
        raise HeldoutRefused(f"validation run: {mf} has status {m['status']!r}, analysis_run {m['analysis_run']!r}; "
                             "the configuration comes from a finished validation run")
    sha = _sha(data)
    hits = [cid for cid, e in analysis["selected"].items() if isinstance(e, dict) and isinstance(e.get("runs"), dict)
            and (e["runs"].get(str(m["seed"])) or {}).get("run_id") == m["run_id"]
            and (e["runs"].get(str(m["seed"])) or {}).get("manifest_sha256") == sha]
    if len(hits) != 1:
        raise HeldoutRefused(f"validation run: {m['run_id']!r} (manifest sha256 {sha[:12]}..., seed {m['seed']}) is "
                             f"{'not one' if not hits else 'more than one'} of the analysis manifest's selected runs")
    entry = analysis["selected"][hits[0]]
    if entry.get("technique") != m["technique"]:
        raise HeldoutRefused(f"validation run: {m['run_id']!r} is a {m['technique']!r} run; selected_configs."
                             f"{hits[0]} says {entry.get('technique')!r}")
    return {"dir": str(Path(run_dir).resolve()), "manifest": m, "sha256": sha, "config_id": hits[0],
            "config": m.get("config") or {}}


def load_heldout_file(path: str, split: str, tier: int, analysis: dict, real_candidates=None) -> dict:
    """The held-out file and the records to score (``held-out file`` and ``real set`` guards)."""
    if split not in SPLITS:
        raise HeldoutRefused(f"held-out file: --heldout-split must be one of {SPLITS}, got {split!r}")
    if not path or not T.is_heldout_path(path):
        raise HeldoutRefused(f"held-out file: {path!r} is not a held-out (test or real) path; validation files are "
                             "scored by the runner's normal mode")
    data = _read(path, "held-out file")
    sha = _sha(data)
    rows = [r for r in analysis["manifest"]["datasets"]
            if str(Path(r["path"]).resolve()) == str(Path(path).resolve())]
    if len(rows) != 1 or rows[0]["sha256"] != sha:
        raise HeldoutRefused(f"held-out file: {path} (sha256 {sha[:12]}...) is not one of the analysis manifest's "
                             "datasets with this sha256; the analysis run names every held-out file it reads")
    real_file = H.is_real_file(path)
    if (split == "real") != real_file:
        raise HeldoutRefused(f"held-out file: --heldout-split {split} but {path} is "
                             f"{'' if real_file else 'not '}a real-set file")
    try:
        recs = H._parse_jsonl_bytes(path, data)
    except H.DataError as e:
        raise HeldoutRefused(f"held-out file: {e}") from e
    if tier == 1:
        keep = [r for r in recs if not (r.get("tier0") or {}).get("settled") and r.get("tier", 1) == 1
                and r.get("task", "review") == "review"]
    else:
        keep = list(recs)
    real = real_file or any(H.is_real_record(r) for r in recs)
    if real:
        if split != "real":
            raise HeldoutRefused(f"real set: {path} holds real-set records but --heldout-split is {split}")
        if tier == 2:  # the harness refuses real Explain items until they are pinned; review tasks only
            keep = [r for r in keep if r.get("task", "review") == "review" and "anchor_id" not in r
                    and "/explain/" not in str(r.get("id"))]
        try:
            frozen = H._parse_jsonl_bytes(path, data) if tier == 1 and H._is_candidates_file(path) else \
                H._load_frozen_candidates(real_candidates)
            if tier == 1:
                H._verify_frozen_bytes(path, data)
            H._verify_real_records(keep, frozen)
        except (H.HeldOutError, H.DataError, OSError) as e:
            raise HeldoutRefused(f"real set: {e}") from e
    if not keep:
        raise HeldoutRefused(f"held-out file: {path} holds no tier-{tier} item to score")
    return {"path": path, "sha256": sha, "records": keep, "real": real, "split": split,
            "real_candidates": (path if tier == 1 and real else real_candidates)}


def check_configuration(val: dict, mine: dict, ident: dict, prompt_sha256) -> None:
    """``configuration`` guard: every ``COMPARED`` key the validation run records equals this run's, and the
    identity equals the validation run's."""
    vcfg = dict(val["config"])
    vcfg["adapter_sha256"] = (vcfg.get("adapter") or {}).get("sha256")
    vcfg["thinking"] = ((vcfg.get("chat_template") or {}).get("kwargs") or {}).get("enable_thinking")
    diff = sorted(k for k in COMPARED if vcfg.get(k) is not None and mine.get(k) != vcfg[k])
    if diff:
        raise HeldoutRefused(f"configuration: {diff} would differ from validation run {val['manifest']['run_id']!r}'s; "
                             "held-out predictions come from exactly the selected configuration")
    vm = val["manifest"]
    got = dict(ident, prompt_sha256=prompt_sha256)
    bad = sorted(k for k in IDENTITY if got.get(k) != vm.get(k) or type(got.get(k)) is not type(vm.get(k)))
    if bad:
        raise HeldoutRefused(f"configuration: identity {bad} ({[got.get(k) for k in bad]}) differs from validation run "
                             f"{vm['run_id']!r}'s ({[vm.get(k) for k in bad]})")


def guard_predictions(heldout: dict, preds: list) -> None:
    """C-09: real predictions pass ``harness.guard_real_predictions`` (on copies; it marks them in place)."""
    try:
        H.guard_real_predictions(heldout["path"], copy.deepcopy(preds), True,
                                 heldout["real_candidates"] if heldout["real"] else None)
    except (H.HeldOutError, H.DataError, OSError) as e:
        raise HeldoutRefused(f"real set: {e}") from e
    ids = [str(p.get("item_id")) for p in preds]
    if sorted(ids) != sorted(str(r["id"]) for r in heldout["records"]):
        raise HeldoutRefused("held-out file: the predictions do not answer every scored item exactly once")


# --- the outputs ----------------------------------------------------------------------------------------------------

def run_id_for(val: dict, split: str) -> str:
    return f"{val['manifest']['run_id']}-{split}"


def preflight(out_dir: str, val: dict, split: str) -> Path:
    rd = Path(out_dir) / run_id_for(val, split)
    if rd.exists():
        raise HeldoutRefused(f"output: {rd} exists; choose another --out")
    return rd


def predictions_bytes(preds: list) -> bytes:
    return "".join(json.dumps(p, sort_keys=True) + "\n" for p in preds).encode("utf-8")


def build_manifest(*, val: dict, analysis: dict, heldout: dict, preds_bytes: bytes, inherited: dict,
                   confirmatory: bool, not_confirmatory_because: list, prompt_text, repo_dir, started: str,
                   seconds: float, gpu_hours: float, extra: dict) -> dict:
    vm = val["manifest"]
    cfg = {**inherited, **extra, "task": "P-07b held-out", "heldout_split": heldout["split"],
           "predictions_sha256": _sha(preds_bytes), "calibration": CALIBRATION, "confirmatory": bool(confirmatory),
           "not_confirmatory_because": list(not_confirmatory_because),
           "validation_run": {"run_id": vm["run_id"], "manifest_sha256": val["sha256"]},
           "validation_run_dir": val["dir"], "config_id": val["config_id"],
           "analysis_manifest": {"path": analysis["path"], "sha256": analysis["sha256"]},
           "n_items": len(heldout["records"]), "summary": "none: scored once, in the analysis run (Task 1.10)"}
    m = T.create_manifest(
        run_id=run_id_for(val, heldout["split"]), repo_dir=repo_dir, dataset_paths=[heldout["path"]], config=cfg,
        seed=vm["seed"], technique=vm["technique"], tier=vm["tier"], model_id=vm["model_id"],
        student_checkpoint_id=vm["student_checkpoint_id"], student_checkpoint_revision=vm["student_checkpoint_revision"],
        wall_time_seconds=seconds, gpu_hours=gpu_hours, started_at=started,
        ended_at=datetime.now(timezone.utc).isoformat(), status="finished", prompt_text=prompt_text,
        teacher_version_id=vm.get("teacher_version_id"), analysis_run=True,
        selected_configs_path=analysis["selected_file"])
    if m["prompt_sha256"] != vm["prompt_sha256"]:
        raise HeldoutRefused("configuration: the prompt this run sent hashes differently from the validation run's "
                             "prompt_sha256")
    if [r["sha256"] for r in m["datasets"]] != [heldout["sha256"]]:
        raise HeldoutRefused(f"held-out file: {heldout['path']} changed while the run read it")
    T.validate_heldout(m)
    return m


def write(rd: Path, preds_bytes: bytes, manifest: dict) -> dict:
    """``predictions.jsonl`` and ``manifest.json`` in a new directory; removed again on failure."""
    made = False
    try:
        rd.parent.mkdir(parents=True, exist_ok=True)
        tmp = Path(tempfile.mkdtemp(prefix=f".{rd.name}-", dir=rd.parent))
        (tmp / "predictions.jsonl").write_bytes(preds_bytes)
        T.write_manifest(tmp / "manifest.json", manifest)
        os.rename(tmp, rd)  # refuses an existing non-empty directory
        made = True
    except BaseException as e:
        shutil.rmtree(tmp, ignore_errors=True) if "tmp" in locals() else None
        if isinstance(e, (OSError, T.TrackingError)):
            raise HeldoutRefused(f"output: writing {rd} failed, nothing kept: {type(e).__name__}: {e}") from e
        raise
    return {"run_id": manifest["run_id"], "dir": str(rd), "predictions": str(rd / "predictions.jsonl"),
            "manifest": str(rd / "manifest.json"), "confirmatory": manifest["config"]["confirmatory"],
            "written": made}
