#!/usr/bin/env python3
"""Write complete experiment manifests and mirror them to a local MLflow store."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import re
import socket
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlsplit


HERE = Path(__file__).resolve().parent
LADDER_STUDY = HERE.parent
DEFAULT_TRACKING_URI = (LADDER_STUDY / "mlruns").resolve().as_uri()
EXPERIMENT_NAME = "di-agent-ladder"
REQUIRED_FIELDS = (
    "run_id", "git_commit", "git_dirty", "datasets", "config", "seed", "technique", "tier",
    "model_id", "student_checkpoint_id", "student_checkpoint_revision", "prompt_sha256",
    "teacher_version_id", "wall_time_seconds", "gpu_hours", "hardware", "started_at",
    "ended_at", "status", "analysis_run", "selected_configs",
)


class TrackingError(ValueError):
    """Invalid or unsafe experiment tracking input."""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _git_info(repo_dir: Path) -> tuple[str, bool]:
    try:
        commit = subprocess.run(
            ["git", "-C", str(repo_dir), "rev-parse", "HEAD"],
            check=True, capture_output=True, text=True,
        ).stdout.strip()
        dirty = bool(subprocess.run(
            ["git", "-C", str(repo_dir), "status", "--porcelain", "--untracked-files=normal"],
            check=True, capture_output=True, text=True,
        ).stdout.strip())
    except (OSError, subprocess.CalledProcessError) as e:
        raise TrackingError(f"cannot read git commit/status for {repo_dir}: {e}") from e
    if not commit:
        raise TrackingError(f"git returned an empty commit for {repo_dir}")
    return commit, dirty


def _find_gpu_name() -> str | None:
    probes = (
        (["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], False),
        (["rocm-smi", "--showproductname", "--json"], True),
    )
    for command, parse_json in probes:
        try:
            result = subprocess.run(command, capture_output=True, text=True, timeout=5)
        except (OSError, subprocess.TimeoutExpired):
            continue
        if result.returncode != 0 or not result.stdout.strip():
            continue
        if parse_json:
            try:
                data = json.loads(result.stdout)
            except json.JSONDecodeError:
                continue
            names = []

            def visit(value):
                if isinstance(value, dict):
                    for key, child in value.items():
                        if any(word in key.lower() for word in ("product", "name", "series")):
                            if isinstance(child, str) and child.strip():
                                names.append(child.strip())
                        visit(child)
                elif isinstance(value, list):
                    for child in value:
                        visit(child)

            visit(data)
            if names:
                return names[0]
            continue
        return result.stdout.strip().splitlines()[0].strip() or None
    return None


def _hardware() -> dict:
    return {
        "hostname": socket.gethostname(),
        "platform": platform.platform(),
        "gpu_name": _find_gpu_name(),
    }


def _timestamp(value: str, field: str) -> str:
    if not isinstance(value, str) or not value:
        raise TrackingError(f"{field} must be a non-empty ISO-8601 timestamp")
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as e:
        raise TrackingError(f"{field} must be an ISO-8601 timestamp: {value!r}") from e
    if parsed.tzinfo is None:
        raise TrackingError(f"{field} must include a timezone")
    return parsed.astimezone(timezone.utc).isoformat()


def _load_selected_configs(path: str | os.PathLike) -> tuple[object, dict]:
    selected_path = Path(path).expanduser().resolve()
    if not selected_path.is_file():
        raise TrackingError(f"selected-configs file does not exist: {selected_path}")
    try:
        with selected_path.open(encoding="utf-8") as f:
            selected = json.load(f)
    except (OSError, json.JSONDecodeError) as e:
        raise TrackingError(f"selected-configs must be readable JSON: {e}") from e
    if not isinstance(selected, (dict, list)) or not selected:
        raise TrackingError("selected-configs must be a non-empty JSON object or array")
    return selected, {"path": str(selected_path), "sha256": _sha256(selected_path)}


def create_manifest(
    *,
    run_id: str,
    repo_dir: str | os.PathLike,
    dataset_paths: list[str | os.PathLike],
    config: dict,
    seed: int,
    technique: str,
    tier: int | str,
    model_id: str,
    student_checkpoint_id: str | None,
    student_checkpoint_revision: str | None,
    wall_time_seconds: int | float,
    gpu_hours: int | float,
    started_at: str,
    ended_at: str,
    status: str,
    prompt_text: str | None = None,
    teacher_version_id: str | None = None,
    analysis_run: bool = False,
    selected_configs_path: str | os.PathLike | None = None,
) -> dict:
    """Construct a manifest; required run metadata is explicit at the call site."""
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", run_id) or run_id in (".", ".."):
        raise TrackingError(f"invalid run_id {run_id!r}")
    if not isinstance(config, dict):
        raise TrackingError("config must be a dictionary")
    try:
        json.dumps(config, allow_nan=False)
    except (TypeError, ValueError) as e:
        raise TrackingError(f"config must be JSON-serializable without NaN or Infinity: {e}") from e
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TrackingError("seed must be an integer")
    for name, value in (("student_checkpoint_id", student_checkpoint_id),
                        ("student_checkpoint_revision", student_checkpoint_revision),
                        ("teacher_version_id", teacher_version_id)):
        if value is not None and (not isinstance(value, str) or not value):
            raise TrackingError(f"{name} must be a non-empty string or null")
    if not isinstance(analysis_run, bool):
        raise TrackingError("analysis_run must be a boolean")
    if not isinstance(technique, str) or not technique:
        raise TrackingError("technique must be a non-empty string")
    if isinstance(tier, bool) or not isinstance(tier, (str, int)) or not str(tier):
        raise TrackingError("tier must be a non-empty string or integer")
    if not isinstance(model_id, str) or not model_id:
        raise TrackingError("model_id must be a non-empty string")
    if status not in ("finished", "failed"):
        raise TrackingError("status must be 'finished' or 'failed'")
    for name, value in (("wall_time_seconds", wall_time_seconds), ("gpu_hours", gpu_hours)):
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
            raise TrackingError(f"{name} must be a finite non-negative number")
    if not dataset_paths:
        raise TrackingError("at least one dataset path is required")
    datasets = []
    for raw_path in dataset_paths:
        path = Path(raw_path).expanduser().resolve()
        if not path.is_file():
            raise TrackingError(f"dataset file does not exist: {path}")
        datasets.append({"path": str(path), "sha256": _sha256(path)})

    selected = None
    selected_meta = None
    if analysis_run != (selected_configs_path is not None):
        raise TrackingError("--analysis-run and --selected-configs must be provided together")
    if analysis_run:
        selected, selected_meta = _load_selected_configs(selected_configs_path)

    prompt_hash = hashlib.sha256(prompt_text.encode("utf-8")).hexdigest() if prompt_text is not None else None
    commit, dirty = _git_info(Path(repo_dir).expanduser().resolve())
    start = _timestamp(started_at, "started_at")
    end = _timestamp(ended_at, "ended_at")
    if datetime.fromisoformat(end) < datetime.fromisoformat(start):
        raise TrackingError("ended_at must not be earlier than started_at")
    return {
        "run_id": run_id,
        "git_commit": commit,
        "git_dirty": dirty,
        "datasets": datasets,
        "config": config,
        "seed": seed,
        "technique": technique,
        "tier": tier,
        "model_id": model_id,
        "student_checkpoint_id": student_checkpoint_id,
        "student_checkpoint_revision": student_checkpoint_revision,
        "prompt_sha256": prompt_hash,
        "teacher_version_id": teacher_version_id,
        "wall_time_seconds": float(wall_time_seconds),
        "gpu_hours": float(gpu_hours),
        "hardware": _hardware(),
        "started_at": start,
        "ended_at": end,
        "status": status,
        "analysis_run": bool(analysis_run),
        "selected_configs": selected,
        "selected_configs_file": selected_meta,
    }


def validate_manifest(manifest: dict) -> None:
    if not isinstance(manifest, dict):
        raise TrackingError("manifest must be a dictionary")
    missing = [field for field in REQUIRED_FIELDS if field not in manifest]
    if missing:
        raise TrackingError(f"manifest missing required fields: {', '.join(missing)}")
    if not manifest["datasets"] or any(
        not isinstance(row, dict) or not row.get("path") or not row.get("sha256")
        for row in manifest["datasets"]
    ):
        raise TrackingError("manifest datasets must contain path and sha256 for each file")
    if not isinstance(manifest["analysis_run"], bool):
        raise TrackingError("manifest analysis_run must be a boolean")
    if manifest["analysis_run"] != (manifest["selected_configs"] is not None):
        raise TrackingError("analysis_run requires selected_configs, and vice versa")
    if manifest["status"] not in ("finished", "failed"):
        raise TrackingError("manifest status must be 'finished' or 'failed'")
    try:
        json.dumps(manifest, allow_nan=False)
    except (TypeError, ValueError) as e:
        raise TrackingError(f"manifest must be JSON-serializable without NaN or Infinity: {e}") from e


def write_manifest(path: str | os.PathLike, manifest: dict) -> Path:
    validate_manifest(manifest)
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(prefix=".manifest-", suffix=".tmp", dir=destination.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2, sort_keys=True, allow_nan=False)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
        os.replace(temp_name, destination)
    except Exception:
        try:
            os.unlink(temp_name)
        except FileNotFoundError:
            pass
        raise
    return destination


def is_heldout_path(path: str | os.PathLike) -> bool:
    """Reuse the real-file guard and detect test files/directories precisely."""
    eval_dir = LADDER_STUDY / "eval"
    if str(eval_dir) not in sys.path:
        sys.path.insert(0, str(eval_dir))
    import harness

    raw = Path(path)
    resolved = raw.resolve()
    test_directory = any(
        part.lower() == "test"
        for part in (*raw.parts[:-1], *resolved.parts[:-1])
    )
    test_file = raw.stem.lower().startswith("test") or resolved.stem.lower().startswith("test")
    return harness.is_real_file(str(path)) or test_directory or test_file


def validate_heldout(manifest: dict) -> None:
    validate_manifest(manifest)
    heldout = [row["path"] for row in manifest["datasets"] if is_heldout_path(row["path"])]
    if heldout and not manifest["analysis_run"]:
        raise TrackingError("held-out dataset paths refused before analysis-run: " + ", ".join(heldout))
    if heldout and (not manifest["analysis_run"] or manifest["selected_configs"] is None):
        raise TrackingError("held-out paths require --analysis-run and --selected-configs")


def _is_sha256(value) -> bool:
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def bind_summary(manifest: dict, summary: dict, predictions: str | os.PathLike | None = None) -> None:
    """Refuse a harness summary not scored on exactly the manifest's files.

    The harness records ``dataset_resolved`` (absolute paths), ``dataset_sha256``
    ({resolved path: sha256}), ``predictions_resolved``, ``predictions_sha256`` and
    ``allow_heldout``. Content, not names, is compared: the summary's path->digest
    map must equal the manifest's, and the predictions file must be the one scored.
    """
    if not isinstance(summary, dict):
        raise TrackingError("harness summary must be a JSON object")
    allow = summary.get("allow_heldout")
    if not isinstance(allow, bool):
        raise TrackingError("harness summary must record allow_heldout as a boolean; "
                            "refusing a hand-edited or foreign summary")
    hashes = summary.get("dataset_sha256")
    if (not isinstance(hashes, dict) or not hashes
            or any(not isinstance(p, str) or not Path(p).is_absolute() or not _is_sha256(h)
                   for p, h in hashes.items())):
        raise TrackingError("summary has no dataset hashes; rerun the harness")
    resolved = summary.get("dataset_resolved")
    if (not isinstance(resolved, list) or any(not isinstance(p, str) for p in resolved)
            or set(resolved) != set(hashes)):
        raise TrackingError("harness summary dataset_resolved does not match its dataset_sha256 keys")
    expected = {str(Path(row["path"]).expanduser().resolve()): row["sha256"] for row in manifest["datasets"]}
    if hashes != expected:
        differ = sorted(p for p in set(hashes) | set(expected) if hashes.get(p) != expected.get(p))
        raise TrackingError(f"harness summary datasets do not match the manifest: {differ}")
    heldout = sorted(p for p in resolved if is_heldout_path(p))
    if (heldout or allow) and not (manifest["analysis_run"] and manifest["selected_configs"]):
        reason = f"held-out dataset paths {heldout}" if heldout else "allow_heldout: true"
        raise TrackingError(f"harness summary with {reason} refused: requires an analysis run "
                            "with non-empty selected configs")
    if predictions is not None:
        scored = (summary.get("predictions_resolved"), summary.get("predictions_sha256"))
        if not isinstance(scored[0], str) or not _is_sha256(scored[1]):
            raise TrackingError("summary has no predictions hash; rerun the harness")
        predictions = Path(predictions).expanduser().resolve()
        if not predictions.is_file():
            raise TrackingError(f"predictions file does not exist, cannot bind the summary: {predictions}")
        actual = (str(predictions), _sha256(predictions))
        if scored != actual:
            raise TrackingError(f"harness summary predictions do not match the logged predictions: "
                                f"summary {scored}, given {actual}")


def validate_tracking_uri(uri: str) -> str:
    parsed = urlsplit(uri)
    if parsed.scheme not in ("file", "sqlite"):
        raise TrackingError("tracking URI must be local-only (file: or sqlite:); remote tracking is refused")
    if parsed.netloc not in ("", "localhost"):
        raise TrackingError("tracking URI must not name a remote host")
    if not parsed.path:
        raise TrackingError("tracking URI must name a local file or directory")
    return uri


def _flatten_numeric(value, prefix: str, metrics: dict, skipped: list) -> None:
    if isinstance(value, dict):
        for key, child in value.items():
            _flatten_numeric(child, f"{prefix}.{key}" if prefix else str(key), metrics, skipped)
    elif isinstance(value, list):
        for index, child in enumerate(value):
            _flatten_numeric(child, f"{prefix}.{index}" if prefix else str(index), metrics, skipped)
    elif value is None:
        skipped.append(prefix)
    elif isinstance(value, bool):
        return
    elif isinstance(value, (int, float)):
        if not math.isfinite(value):
            skipped.append(prefix)
        else:
            metrics[prefix] = float(value)


def summary_metrics(summary: dict) -> tuple[dict[str, float], list[str]]:
    """Flatten numeric fields already calculated by the evaluation harness."""
    if not isinstance(summary, dict):
        raise TrackingError("harness summary must be a JSON object")
    groups = summary.get("groups")
    if not isinstance(groups, list) or not groups:
        raise TrackingError("harness summary must contain at least one group")
    metrics: dict[str, float] = {}
    skipped: list[str] = []
    multi = len(groups) > 1
    for index, group in enumerate(groups):
        if not isinstance(group, dict):
            raise TrackingError(f"harness summary group {index} is not an object")
        if multi:
            ident = ".".join(str(group.get(k, "unknown")) for k in ("model_id", "technique", "seed"))
            base = f"group.{ident}."
        else:
            base = ""
        for section, block in group.items():
            if section in ("model_id", "technique", "seed"):
                continue
            if section == "h1_strata":
                for stratum, values in block.items():
                    for key, child in values.items():
                        prefix = f"{base}h1_stratum.{stratum}"
                        if key == "tier1":
                            _flatten_numeric(child, prefix, metrics, skipped)
                        else:
                            _flatten_numeric(child, f"{prefix}.{key}", metrics, skipped)
                continue
            if section == "strata":
                for stratum, values in block.items():
                    for key, child in values.items():
                        prefix = f"{base}stratum.{stratum}"
                        if key == "tier1":
                            _flatten_numeric(child, prefix, metrics, skipped)
                        else:
                            _flatten_numeric(child, f"{prefix}.{key}", metrics, skipped)
                continue
            prefix = "overall" if section == "tier1" else f"overall.{section}"
            _flatten_numeric(block, base + prefix, metrics, skipped)
    return metrics, skipped


def _manifest_log_fields(manifest: dict) -> tuple[dict[str, str], dict[str, str]]:
    params: dict[str, str] = {}
    tags: dict[str, str] = {}

    def add(key, value):
        if isinstance(value, (dict, list)):
            text = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
        elif value is None:
            text = "null"
        else:
            text = str(value)
        if len(text) <= 500:
            params[key] = text
        elif len(text) <= 5000:
            tags[key] = text
        else:
            raise TrackingError(f"manifest value for {key} exceeds MLflow's parameter/tag size limits")

    for field in REQUIRED_FIELDS:
        add(field, manifest[field])
    for field, value in manifest.items():
        if field not in REQUIRED_FIELDS:
            add(field, value)
    return params, tags


def _log_skipped_tags(mlflow, skipped: list[str]) -> None:
    encoded = json.dumps(sorted(skipped), separators=(",", ":"))
    if len(encoded) <= 5000:
        mlflow.set_tag("skipped_metrics", encoded)
        return
    mlflow.set_tag("skipped_metrics", f"{len(skipped)} skipped metric values; see skipped_metrics.N tags")
    for index in range(0, len(skipped), 100):
        mlflow.set_tag(f"skipped_metrics.{index // 100:03d}",
                       json.dumps(sorted(skipped)[index:index + 100], separators=(",", ":")))


def log_run(
    manifest: dict,
    run_dir: str | os.PathLike,
    predictions_path: str | os.PathLike,
    summary_path: str | os.PathLike | None = None,
    tracking_uri: str | None = None,
    mlflow_enabled: bool = True,
) -> Path:
    """Write the local manifest, then optionally mirror it and harness outputs to MLflow."""
    validate_heldout(manifest)
    uri = validate_tracking_uri(tracking_uri or os.environ.get("MLFLOW_TRACKING_URI", DEFAULT_TRACKING_URI))
    run_directory = Path(run_dir).expanduser().resolve()
    if run_directory.name != manifest["run_id"] or run_directory.parent.name != "runs":
        raise TrackingError("run_dir must be ladder-study/runs/<run_id>")
    predictions = Path(predictions_path).expanduser().resolve()
    predictions_exist = predictions.is_file()
    if not predictions_exist and manifest["status"] != "failed":
        raise TrackingError(f"predictions file does not exist: {predictions}")
    if predictions.parent != run_directory:
        raise TrackingError("predictions must be in the run directory next to manifest.json")
    summary = None
    if mlflow_enabled:
        if summary_path is None and manifest["status"] != "failed":
            raise TrackingError("summary_path is required when MLflow logging is enabled")
        if summary_path is not None:
            summary = Path(summary_path).expanduser().resolve()
        if summary is not None and not summary.is_file() and manifest["status"] != "failed":
            raise TrackingError(f"harness summary file does not exist: {summary}")
        if summary is not None and not summary.is_file():
            summary = None

    manifest_file = write_manifest(run_directory / "manifest.json", manifest)
    if not mlflow_enabled:
        return manifest_file

    # Bind the summary to the manifest before anything reaches MLflow.
    if summary is None:
        metrics, skipped = {}, []
    else:
        try:
            summary_data = json.loads(summary.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as e:
            raise TrackingError(f"harness summary must be readable JSON: {e}") from e
        bind_summary(manifest, summary_data, predictions)
        metrics, skipped = summary_metrics(summary_data)
    params, extra_tags = _manifest_log_fields(manifest)

    os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
    try:
        import mlflow
    except ImportError as e:
        raise TrackingError("MLflow is not installed; install mlflow-skinny or pass --no-mlflow") from e

    if urlsplit(uri).scheme == "file":
        os.environ["MLFLOW_ALLOW_FILE_STORE"] = "true"
    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment(EXPERIMENT_NAME)
    with mlflow.start_run(run_name=manifest["run_id"]) as active:
        mlflow.log_params(params)
        tags = {
            "run_id": manifest["run_id"],
            "git_commit": manifest["git_commit"],
            "git_dirty": str(manifest["git_dirty"]).lower(),
            "status": manifest["status"],
            "predictions_missing": str(not predictions_exist).lower(),
            "summary_missing": str(summary is None).lower(),
        }
        tags.update(extra_tags)
        mlflow.set_tags(tags)
        for key, value in metrics.items():
            if len(key) > 250:
                raise TrackingError(f"flattened metric key exceeds MLflow limit: {key}")
            mlflow.log_metric(key, value)
        _log_skipped_tags(mlflow, skipped)
        mlflow.log_artifact(str(manifest_file), artifact_path="metadata")
        if predictions_exist:
            mlflow.log_artifact(str(predictions), artifact_path="predictions")
        if summary is not None:
            mlflow.log_artifact(str(summary), artifact_path="summary")
        mlflow.set_tag("mlflow_run_id", active.info.run_id)
        mlflow.end_run(status="FAILED" if manifest["status"] == "failed" else "FINISHED")
    return manifest_file


def _load_config(path: str) -> dict:
    try:
        value = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as e:
        raise TrackingError(f"config must be readable JSON: {e}") from e
    if not isinstance(value, dict):
        raise TrackingError("config JSON must contain an object")
    return value


def _nullable(value: str) -> str | None:
    return None if value.lower() == "null" else value


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--repo-dir", default=str(LADDER_STUDY.parent))
    parser.add_argument("--dataset", action="append", required=True)
    parser.add_argument("--config-json", required=True)
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--technique", required=True)
    parser.add_argument("--tier", required=True)
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--student-checkpoint-id", required=True)
    parser.add_argument("--student-checkpoint-revision", required=True)
    parser.add_argument("--prompt-file")
    parser.add_argument("--teacher-version-id")
    parser.add_argument("--wall-time-seconds", required=True, type=float)
    parser.add_argument("--gpu-hours", required=True, type=float)
    parser.add_argument("--started-at", required=True)
    parser.add_argument("--ended-at", required=True)
    parser.add_argument("--status", required=True, choices=("finished", "failed"))
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--summary")
    parser.add_argument("--run-dir")
    parser.add_argument("--tracking-uri")
    parser.add_argument("--analysis-run", action="store_true")
    parser.add_argument("--selected-configs")
    parser.add_argument("--no-mlflow", action="store_true")
    args = parser.parse_args(argv)
    try:
        prompt = None
        if args.prompt_file:
            prompt = Path(args.prompt_file).read_bytes().decode("utf-8")
        manifest = create_manifest(
            run_id=args.run_id,
            repo_dir=args.repo_dir,
            dataset_paths=args.dataset,
            config=_load_config(args.config_json),
            seed=args.seed,
            technique=args.technique,
            tier=args.tier,
            model_id=args.model_id,
            student_checkpoint_id=_nullable(args.student_checkpoint_id),
            student_checkpoint_revision=_nullable(args.student_checkpoint_revision),
            wall_time_seconds=args.wall_time_seconds,
            gpu_hours=args.gpu_hours,
            started_at=args.started_at,
            ended_at=args.ended_at,
            status=args.status,
            prompt_text=prompt,
            teacher_version_id=_nullable(args.teacher_version_id) if args.teacher_version_id else None,
            analysis_run=args.analysis_run,
            selected_configs_path=args.selected_configs,
        )
        run_dir = args.run_dir or str(LADDER_STUDY / "runs" / args.run_id)
        path = log_run(
            manifest, run_dir, args.predictions, args.summary, args.tracking_uri,
            mlflow_enabled=not args.no_mlflow,
        )
    except (TrackingError, OSError) as e:
        print(f"track: {e}", file=sys.stderr)
        return 2
    print(path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
