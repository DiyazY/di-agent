"""Tracking manifests, held-out guards, and the local MLflow mirror."""

from __future__ import annotations

import hashlib
import importlib.util
import io
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path

HERE = Path(__file__).resolve().parent
LADDER_STUDY = HERE.parent
REPO = LADDER_STUDY.parent
sys.path.insert(0, str(HERE))
import track as T  # noqa: E402

HAS_MLFLOW = importlib.util.find_spec("mlflow") is not None


class TestTracking(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="track-test-")
        self.root = Path(self.tmp.name)
        self.dataset = self.root / "train_data" / "train.jsonl"
        self.dataset.parent.mkdir()
        self.dataset.write_text('{"id":"fixture"}\n', encoding="utf-8")
        self.predictions_dir = self.root / "runs" / "run-1"
        self.predictions_dir.mkdir(parents=True)
        self.predictions = self.predictions_dir / "predictions.jsonl"
        self.predictions.write_text('{"item_id":"fixture"}\n', encoding="utf-8")
        self.manifest = self.make_manifest()

    def tearDown(self):
        self.tmp.cleanup()

    def make_manifest(self, **overrides):
        fields = dict(
            run_id="run-1",
            repo_dir=REPO,
            dataset_paths=[self.dataset],
            config={"learning_rate": 0.001, "optimizer": {"name": "adam"}},
            seed=12,
            technique="sft",
            tier=1,
            model_id="student-1",
            student_checkpoint_id="checkpoint-1",
            student_checkpoint_revision="rev-abc",
            wall_time_seconds=123.4,
            gpu_hours=0,
            started_at="2026-12-04T00:00:00+02:00",
            ended_at="2026-12-04T00:02:03+02:00",
            status="finished",
            prompt_text="A prompt variant",
        )
        fields.update(overrides)
        return T.create_manifest(**fields)

    def test_manifest_complete_and_missing_field_errors(self):
        manifest = self.manifest
        self.assertEqual(set(T.REQUIRED_FIELDS) - set(manifest), set())
        self.assertEqual(manifest["datasets"][0]["sha256"], T._sha256(self.dataset))
        self.assertEqual(manifest["prompt_sha256"], hashlib.sha256(b"A prompt variant").hexdigest())
        self.assertEqual(manifest["hardware"]["hostname"], socket.gethostname())
        incomplete = dict(manifest)
        del incomplete["technique"]
        with self.assertRaisesRegex(T.TrackingError, "technique"):
            T.validate_manifest(incomplete)

    def test_heldout_path_refusal_and_analysis_selection(self):
        for path in ("/tmp/test/train.jsonl", "/tmp/real-data/train.jsonl"):
            manifest = dict(self.manifest)
            manifest["datasets"] = [{"path": path, "sha256": "abc"}]
            with self.subTest(path=path), self.assertRaises(T.TrackingError):
                T.validate_heldout(manifest)

        selected_path = self.root / "selected.json"
        selected_path.write_text(json.dumps({"run-1": {"config": "best-on-validation"}}), encoding="utf-8")
        analysis = self.make_manifest(
            run_id="analysis-1",
            analysis_run=True,
            selected_configs_path=selected_path,
        )
        analysis["datasets"] = [{"path": "/tmp/test-split/tier1/test.jsonl", "sha256": "abc"}]
        T.validate_heldout(analysis)
        self.assertIn("run-1", analysis["selected_configs"])

    def test_test_path_detection_uses_filename_or_exact_directory(self):
        paths = {
            "/scratch/testproj/data/split/tier1/val.jsonl": False,
            str(LADDER_STUDY / "eval/testdata/labelgen/tier1/churn.jsonl"): False,
            "data/split/tier1/test.jsonl": True,
            "data/split/tier1/TEST-750.jsonl": True,
            "data/test/tier1/x.jsonl": True,
        }
        for path, expected in paths.items():
            with self.subTest(path=path):
                self.assertEqual(T.is_heldout_path(path), expected)

    def test_cli_heldout_refusal_returns_two(self):
        test_dataset = self.root / "test_split" / "test.jsonl"
        test_dataset.parent.mkdir()
        test_dataset.write_text('{"id":"held-out"}\n', encoding="utf-8")
        config = self.root / "config.json"
        config.write_text("{}", encoding="utf-8")
        args = [
            "--run-id", "run-1", "--repo-dir", str(REPO), "--dataset", str(test_dataset),
            "--config-json", str(config), "--seed", "0", "--technique", "test",
            "--tier", "1", "--model-id", "test", "--student-checkpoint-id", "null",
            "--student-checkpoint-revision", "null", "--wall-time-seconds", "1", "--gpu-hours", "0",
            "--started-at", "2026-12-04T00:00:00+00:00", "--ended-at", "2026-12-04T00:00:01+00:00",
            "--status", "finished", "--predictions", str(self.predictions),
            "--run-dir", str(self.predictions_dir), "--no-mlflow",
        ]
        stderr = io.StringIO()
        with redirect_stderr(stderr):
            self.assertEqual(T.main(args), 2)
        self.assertIn("held-out dataset paths refused", stderr.getvalue())

    def test_remote_tracking_uris_are_refused(self):
        for uri in ("https://mlflow.example", "http://localhost:5000", "databricks"):
            with self.subTest(uri=uri), self.assertRaisesRegex(T.TrackingError, "local-only"):
                T.validate_tracking_uri(uri)

    def test_no_mlflow_writes_only_manifest(self):
        path = T.log_run(
            self.manifest,
            self.predictions_dir,
            self.predictions,
            tracking_uri=(self.root / "mlruns").as_uri(),
            mlflow_enabled=False,
        )
        self.assertTrue(path.is_file())
        self.assertEqual(sorted(p.name for p in self.predictions_dir.iterdir()),
                         ["manifest.json", "predictions.jsonl"])

    def test_failed_run_can_write_manifest_without_predictions(self):
        failed_dir = self.root / "runs" / "failed-run"
        manifest = self.make_manifest(run_id="failed-run", status="failed")
        path = T.log_run(
            manifest,
            failed_dir,
            failed_dir / "predictions.jsonl",
            tracking_uri=(self.root / "unused-store").as_uri(),
            mlflow_enabled=False,
        )
        self.assertTrue(path.is_file())
        self.assertEqual(json.loads(path.read_text())["status"], "failed")

    FIXTURE = LADDER_STUDY / "eval" / "testdata" / "labelgen" / "tier1" / "churn.jsonl"

    def fixture_predictions(self, records):
        return [{"item_id": r["id"], "model_id": "tracking-test", "technique": "fixture", "seed": 0,
                 "p_causal": 0.8} for r in records]

    def run_harness(self, dataset_args, cwd, *extra, predictions=None):
        """Run the real harness CLI from `cwd`; return the summary path it wrote."""
        summary = self.predictions_dir / "summary.json"
        result = subprocess.run(
            [sys.executable, str(LADDER_STUDY / "eval" / "harness.py"),
             *[a for d in dataset_args for a in ("--dataset", str(d))],
             "--predictions", str(predictions or self.predictions), "--out", str(summary), *extra],
            cwd=cwd, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        return summary

    def prepare_run(self, dataset):
        """Copy the fixture to `dataset` and write matching predictions into the run directory."""
        dataset.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(self.FIXTURE, dataset)
        lines = self.FIXTURE.read_text(encoding="utf-8").splitlines()
        records = [json.loads(line) for line in lines if line.strip()]
        self.predictions.write_text(
            "".join(json.dumps(r) + "\n" for r in self.fixture_predictions(records)), encoding="utf-8")
        return records

    def log(self, manifest, summary_path):
        store = self.root / "mlruns"
        return T.log_run(manifest, self.predictions_dir, self.predictions, summary_path, store.as_uri())

    def assert_binding_refused(self, manifest, summary_path, pattern, manifest_written=True):
        store = self.root / "mlruns"
        with self.assertRaisesRegex(T.TrackingError, pattern):
            self.log(manifest, summary_path)
        self.assertEqual((self.predictions_dir / "manifest.json").is_file(), manifest_written)
        self.assertFalse(store.exists(), "nothing may reach MLflow when binding fails")

    def edit_summary(self, summary_path, **changes):
        data = json.loads(summary_path.read_text(encoding="utf-8"))
        for key, value in changes.items():
            if value is None:
                data.pop(key, None)
            else:
                data[key] = value
        summary_path.write_text(json.dumps(data), encoding="utf-8")

    def heldout_dataset(self):
        return self.root / "test_split" / "test.jsonl"

    def test_same_named_file_in_another_cwd_is_refused(self):
        cwd_a, cwd_b = self.root / "a", self.root / "b"
        self.prepare_run(cwd_a / "data.jsonl")
        summary = self.run_harness(["data.jsonl"], cwd_a)
        # cwd B holds a different file under the same relative name.
        self.prepare_run(cwd_b / "data.jsonl")
        with (cwd_b / "data.jsonl").open("a", encoding="utf-8") as f:
            f.write("\n")
        manifest = self.make_manifest(dataset_paths=[cwd_b / "data.jsonl"])
        previous = os.getcwd()
        os.chdir(cwd_b)
        try:
            self.assert_binding_refused(manifest, summary, "harness summary datasets do not match the manifest")
        finally:
            os.chdir(previous)

    def test_dataset_changed_after_harness_is_refused(self):
        dataset = self.root / "val_data" / "val.jsonl"
        self.prepare_run(dataset)
        summary = self.run_harness([dataset], self.root)
        with dataset.open("a", encoding="utf-8") as f:
            f.write("\n")
        manifest = self.make_manifest(dataset_paths=[dataset])
        self.assert_binding_refused(manifest, summary, "harness summary datasets do not match the manifest")

    def test_summary_without_hashes_refused(self):
        dataset = self.root / "val_data" / "val.jsonl"
        self.prepare_run(dataset)
        summary = self.run_harness([dataset], self.root)
        self.edit_summary(summary, dataset_sha256=None)
        manifest = self.make_manifest(dataset_paths=[dataset])
        self.assert_binding_refused(manifest, summary, "summary has no dataset hashes; rerun the harness")

    def test_summary_without_allow_heldout_refused(self):
        dataset = self.root / "val_data" / "val.jsonl"
        self.prepare_run(dataset)
        summary = self.run_harness([dataset], self.root)
        self.edit_summary(summary, allow_heldout=None)
        manifest = self.make_manifest(dataset_paths=[dataset])
        self.assert_binding_refused(manifest, summary, "allow_heldout")

    def test_predictions_mismatch_refused(self):
        dataset = self.root / "val_data" / "val.jsonl"
        self.prepare_run(dataset)
        summary = self.run_harness([dataset], self.root)
        with self.predictions.open("a", encoding="utf-8") as f:
            f.write("\n")
        manifest = self.make_manifest(dataset_paths=[dataset])
        self.assert_binding_refused(manifest, summary, "predictions do not match")

    def test_predictions_bound_by_path_not_only_content(self):
        dataset = self.root / "val_data" / "val.jsonl"
        self.prepare_run(dataset)
        elsewhere = self.root / "elsewhere" / "predictions.jsonl"
        elsewhere.parent.mkdir()
        shutil.copyfile(self.predictions, elsewhere)  # byte-identical, another path
        summary = self.run_harness([dataset], self.root, predictions=elsewhere)
        manifest = self.make_manifest(dataset_paths=[dataset])
        self.assert_binding_refused(manifest, summary, "predictions do not match")

    def test_summary_scoring_a_subset_of_the_manifest_datasets_refused(self):
        val = self.root / "val_data" / "val.jsonl"
        train = self.root / "train_data" / "train.jsonl"
        self.prepare_run(val)
        self.prepare_run(train)
        with train.open("a", encoding="utf-8") as f:
            f.write("\n")  # same records, another digest
        summary = self.run_harness([val], self.root)  # the harness scored val only
        manifest = self.make_manifest(dataset_paths=[train, val])
        self.assert_binding_refused(manifest, summary, "harness summary datasets do not match the manifest")

    def test_dataset_resolved_must_match_hash_keys(self):
        dataset = self.root / "val_data" / "val.jsonl"
        self.prepare_run(dataset)
        summary = self.run_harness([dataset], self.root)
        self.edit_summary(summary, dataset_resolved=[str(self.root / "other_data" / "other.jsonl")])
        manifest = self.make_manifest(dataset_paths=[dataset])
        self.assert_binding_refused(manifest, summary,
                                    "dataset_resolved does not match its dataset_sha256 keys")

    def test_summary_without_predictions_hash_refused(self):
        dataset = self.root / "val_data" / "val.jsonl"
        self.prepare_run(dataset)
        summary = self.run_harness([dataset], self.root)
        self.edit_summary(summary, predictions_sha256=None)
        manifest = self.make_manifest(dataset_paths=[dataset])
        self.assert_binding_refused(manifest, summary, "summary has no predictions hash; rerun the harness")

    def test_allow_heldout_summary_refused_outside_analysis_run(self):
        dataset = self.root / "val_data" / "val.jsonl"
        self.prepare_run(dataset)
        summary = self.run_harness([dataset], self.root, "--allow-heldout")
        manifest = self.make_manifest(dataset_paths=[dataset])
        self.assert_binding_refused(manifest, summary, "allow_heldout: true")

    def test_heldout_summary_refused_outside_analysis_run(self):
        heldout = self.heldout_dataset()
        self.prepare_run(heldout)
        summary = self.run_harness([heldout], self.root)
        manifest = self.make_manifest(dataset_paths=[heldout])
        # Through log_run the manifest's own guard refuses first; the binding refuses on its own too.
        self.assert_binding_refused(manifest, summary, "held-out", manifest_written=False)
        data = json.loads(summary.read_text(encoding="utf-8"))
        with self.assertRaisesRegex(T.TrackingError, "held-out dataset paths .* refused"):
            T.bind_summary(manifest, data)

    def test_heldout_summary_allowed_in_analysis_run(self):
        heldout = self.heldout_dataset()
        self.prepare_run(heldout)
        summary = self.run_harness([heldout], self.root, "--allow-heldout")
        selected_path = self.root / "selected.json"
        selected_path.write_text(json.dumps({"run-1": {"config": "best-on-validation"}}), encoding="utf-8")
        manifest = self.make_manifest(dataset_paths=[heldout], analysis_run=True,
                                      selected_configs_path=selected_path)
        data = json.loads(summary.read_text(encoding="utf-8"))
        with self.assertRaisesRegex(T.TrackingError, "selected configs"):
            T.bind_summary(dict(manifest, selected_configs={}), data)
        T.bind_summary(manifest, data, self.predictions)
        if HAS_MLFLOW:
            self.log(manifest, summary)
            self.assertTrue((self.root / "mlruns").exists())

    @unittest.skipUnless(HAS_MLFLOW, "mlflow-skinny is not installed")
    def test_logs_real_harness_summary_to_local_mlflow(self):
        dataset = self.root / "val_data" / "val.jsonl"
        self.prepare_run(dataset)
        summary_path = self.run_harness([dataset], self.root)
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        manifest = self.make_manifest(dataset_paths=[dataset])
        tracking_path = self.root / "mlruns"
        manifest_path = self.log(manifest, summary_path)
        self.assertTrue(manifest_path.is_file())

        from mlflow import MlflowClient

        client = MlflowClient(tracking_uri=tracking_path.as_uri())
        experiment = client.get_experiment_by_name(T.EXPERIMENT_NAME)
        self.assertIsNotNone(experiment)
        runs = client.search_runs([experiment.experiment_id], order_by=["attributes.start_time DESC"])
        self.assertTrue(runs)
        logged = runs[0].data.metrics["overall.brier"]
        expected = summary["groups"][0]["tier1"]["brier"]
        self.assertAlmostEqual(logged, expected)
        stratum = next(iter(summary["groups"][0]["h1_strata"]))
        expected_stratum = summary["groups"][0]["h1_strata"][stratum]["tier1"]["brier"]
        self.assertAlmostEqual(
            runs[0].data.metrics[f"h1_stratum.{stratum}.brier"], expected_stratum)
        self.assertIn(f"h1_stratum.{stratum}.n", runs[0].data.metrics)
        self.assertIn("skipped_metrics", runs[0].data.tags)
        self.assertTrue(client.list_artifacts(runs[0].info.run_id, "metadata"))
        self.assertTrue(client.list_artifacts(runs[0].info.run_id, "predictions"))


if __name__ == "__main__":
    unittest.main()
