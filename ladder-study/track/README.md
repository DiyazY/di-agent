# Experiment tracking

`track.py` writes a durable `runs/<run_id>/manifest.json` beside the run's
predictions, then optionally mirrors that manifest, the predictions, and the
evaluation harness summary into a **local-only** MLflow store. `mlflow-skinny`
provides the tracking client; install full `mlflow` separately only if you need
its browser UI.

Install the tracking dependencies in the study environment with:

```sh
python3 -m venv ladder-study/.venv
ladder-study/.venv/bin/pip install -r ladder-study/requirements.txt
```

## Three rules

1. **The evaluation harness computes metrics.** Tracking only flattens numeric
   values already present in the harness summary; it does not score predictions.
2. **Files are the record.** The atomic manifest, predictions, and harness summary
   remain readable without MLflow; the manifest records dataset digests and run
   provenance.
3. **Validation only until the analysis run.** Paths with a file stem beginning
   `test` or a directory component exactly equal to `test` (case-insensitive)
   are refused, along with paths rejected by the harness's `real*` guard.
   `--analysis-run` requires
   `--selected-configs <json>` to document configurations selected using validation.
   Before logging to MLflow, the harness summary is bound to the manifest by
   content: its `dataset_sha256` map (resolved path to SHA-256 of the bytes the
   harness scored) must equal the manifest's datasets exactly, its
   `dataset_resolved` list must name the same paths, and its
   `predictions_resolved`/`predictions_sha256` must match the predictions file
   being logged; a summary without these hashes, or without a boolean
   `allow_heldout`, is refused (rerun the harness). A summary that records
   `allow_heldout: true` or scored a held-out path is refused unless the manifest
   is an analysis run with non-empty selected configs. A refused run leaves
   `manifest.json` in the run directory but creates no MLflow run. The hashes
   catch a summary from other data or a different working directory by accident;
   they do not authenticate the summary — someone who edits it by hand to copy the
   manifest's paths and hashes is not detected (the run manifests and git history
   are the audit trail).

## Example

Run the harness first, putting both output files in the run directory:

```sh
RUN=ladder-study/runs/gbt-seed0
mkdir -p "$RUN"
python ladder-study/eval/harness.py \
  --dataset ladder-study/data/split/tier1/val.jsonl \
  --predictions "$RUN/predictions.jsonl" \
  --out "$RUN/summary.json"
```

Then write the manifest and log to the default local store:

```sh
ladder-study/.venv/bin/python ladder-study/track/track.py \
  --run-id gbt-seed0 \
  --dataset ladder-study/data/split/tier1/val.jsonl \
  --config-json results/gbt/config.json \
  --seed 0 --technique classical --tier 1 --model-id gbt-names+evidence \
  --student-checkpoint-id null --student-checkpoint-revision null \
  --wall-time-seconds 1.7 --gpu-hours 0 \
  --started-at 2026-12-04T10:00:00+02:00 --ended-at 2026-12-04T10:00:02+02:00 \
  --status finished \
  --predictions "$RUN/predictions.jsonl" --summary "$RUN/summary.json"
```

`--prompt-file` hashes prompt text; `--teacher-version-id` records a teacher
version. Checkpoint values are explicit: pass `null` for a run without a student
checkpoint. For validation-selected analysis only:

```sh
... --analysis-run --selected-configs results/selected-configs.json
```

`--no-mlflow` writes only the manifest and does not import MLflow. Otherwise,
MLflow is required. The URI comes from `--tracking-uri`, then
`MLFLOW_TRACKING_URI`, then `ladder-study/mlruns/`; only `file:` and `sqlite:`
URIs with local paths are accepted. Failed runs may omit predictions and the
harness summary; MLflow tags explicitly note missing artifacts.

Open the UI locally after separately installing full `mlflow`:

```sh
MLFLOW_ALLOW_FILE_STORE=true mlflow ui --backend-store-uri ladder-study/mlruns
```

The UI listens locally by default. Do not configure a remote tracking server:
the intermediate research artifacts must stay on this machine.
