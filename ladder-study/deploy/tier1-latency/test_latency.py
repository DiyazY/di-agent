"""Tests for deploy/tier1-latency (P-03): latency.py and build_gguf.py.

    HF_HUB_OFFLINE=1 LLAMA_CPP_DIR=<llama.cpp at LLAMA_CPP.lock, built> \
    LLAMA_CPP_PYTHON=<llama.cpp>/.venv-convert/bin/python \
        ladder-study/.venv-train/bin/python -m unittest discover -s ladder-study/deploy/tier1-latency -p 'test_latency.py'

Unit tests need only the main stack (numpy, scikit-learn); the LLM-arm tests need torch/transformers (``.venv-train``)
and skip otherwise. The llama.cpp integration tests need ``LLAMA_CPP_DIR`` and ``LLAMA_CPP_PYTHON`` (the converter
venv) and the cached Qwen3-0.6B snapshot, and skip cleanly without them; they open a localhost port. They build the
smallest Qwen3 checkpoint the converter takes (random weights; the train tests' ``tiny_lm`` fixture has a word-level
tokenizer, which ``convert_hf_to_gguf.py`` cannot convert), saved by this interpreter's transformers (as a fine-tuned
student would be) and converted with ``--tokenizer-from`` the pinned Qwen3-0.6B snapshot.
"""

from __future__ import annotations

import contextlib
import copy
import hashlib
import io
import json
import math
import os
import pickle
import shutil
import signal
import stat
import subprocess
import sys
import tempfile
import time
import types
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import latency as LT  # noqa: E402  (puts train/, eval/, track/ on sys.path)
import build_gguf as BG  # noqa: E402
import test_classical as TC  # noqa: E402  (train/: the toy tier-1 records)
import tiny_lm  # noqa: E402  (train/)

C, H = LT._C(), LT.H
TRAIN_STACK = tiny_lm.TRAIN_STACK
LLAMA_CPP_DIR = os.environ.get("LLAMA_CPP_DIR")
LLAMA_CPP_PYTHON = os.environ.get("LLAMA_CPP_PYTHON")
QWEN_REPO, QWEN_REV = "Qwen/Qwen3-0.6B", "c1899de289a04d12100db370d81485cdf75e47ca"
PINNED_VERSION = "version: 1.2.0-dev (build 13761, commit e87e6459b)\nbuilt with test"
LOCK_COMMIT = "e87e6459b5c1c7cb0e4262b47b70b84c98eb032c"


def rendered_records(n: int, scenarios: list[str], seed: int) -> list[dict]:
    """``test_classical.toy_records`` with each template's text-v2 rendering put back (same template order)."""
    tpl = []
    for f in sorted((TC.TESTDATA / "tier1").glob("*.jsonl")):
        tpl += [json.loads(x) for x in f.read_text().splitlines() if x.strip()]
    recs = TC.toy_records(n, scenarios, seed)
    for i, r in enumerate(recs):
        r["renderer"], r["rendering"] = tpl[i % len(tpl)]["renderer"], tpl[i % len(tpl)]["rendering"]
    return recs


def toy_split(root: Path, n_val: int = 60, n_val_scen: int = 4) -> tuple[str, str]:
    tr = rendered_records(140, [f"toy-tr{k:02d}" for k in range(10)], seed=1)
    va = rendered_records(n_val, [f"toy-va{k:02d}" for k in range(n_val_scen)], seed=2)
    return (TC.write_jsonl(root / "split" / "tier1" / "train.jsonl", tr),
            TC.write_jsonl(root / "split" / "tier1" / "val.jsonl", va))


def fake_binary(root: Path, version_text: str) -> str:
    p = root / "fake-llama-server"
    p.write_text("#!/bin/sh\ncat <<'EOF'\n" + version_text + "\nEOF\n")
    p.chmod(p.stat().st_mode | stat.S_IEXEC)
    return str(p)


def run_main(argv) -> tuple[int, str]:
    err = io.StringIO()
    with contextlib.redirect_stderr(err), contextlib.redirect_stdout(io.StringIO()):
        rc = LT.main(argv)
    return rc, err.getvalue()


def make_record(gguf: Path, tokdir: Path, **over) -> dict:
    rec = {"quant_type": "Q8_0", "llama_cpp_head": LOCK_COMMIT, "tokenizer_pinned": True,
           "outputs": {"q8_0": {"sha256": LT.file_sha256(gguf)}}, "tokenizer_files": LT.tokenizer_files(tokdir),
           "provenance": {"kind": "base", "repo": QWEN_REPO, "revision": QWEN_REV, "confirmatory": True,
                          "not_confirmatory_because": []}}
    rec.update(over)
    return rec


def fake_tegrastats(root: Path) -> str:
    """A stand-in for the Jetson's tegrastats: a 2000 MiB first sample, then 2600 MiB every 0.1 s."""
    fake = root / "tegrastats"
    fake.write_text("#!/bin/sh\necho 'RAM 2000/7620MB (lfb 1x4MB) CPU [1%@100]'\n"
                    "while true; do echo 'RAM 2600/7620MB (lfb 1x4MB) CPU [9%@100]'; sleep 0.1; done\n")
    fake.chmod(0o755)
    return str(fake)


def pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False


def only_in(out: Path, real):
    """A ``tempfile.mkstemp`` that allows only a file inside ``out`` (track.write_manifest's atomic write)."""
    def mkstemp(*a, **k):
        d = k.get("dir")
        if d is None or Path(d).resolve() != out.resolve():
            raise AssertionError(f"a real-set run made a temp file outside --out (dir={d})")
        return real(*a, **k)
    return mkstemp


class SlowModel:
    """A fitted scikit-learn model whose ``predict_proba`` takes at least ``delay`` seconds (pickled into a run dir)."""

    def __init__(self, inner, delay: float):
        self.inner, self.delay = inner, delay

    def predict_proba(self, x):
        time.sleep(self.delay)
        return self.inner.predict_proba(x)




class Tmp(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.root = Path(self._td.name)

    def tearDown(self):
        self._td.cleanup()


# --- pure helpers -------------------------------------------------------------------------

class Helpers(Tmp):
    def test_statistics_and_measured_rows(self):
        rows = [{"index": i, "latency_ns": ns, "warmup": i < 3}
                for i, ns in enumerate([9e9, 8e9, 7e9, 1e6, 2e6, 3e6, 4e6, 10e6])]
        timed = LT.measured_rows(rows)
        self.assertEqual([r["index"] for r in timed], [3, 4, 5, 6, 7])
        s = LT.stats_ms([r["latency_ns"] for r in timed])
        self.assertEqual(s["n"], 5)
        self.assertAlmostEqual(s["median_ms"], 3.0)
        self.assertAlmostEqual(s["mean_ms"], 4.0)
        self.assertAlmostEqual(s["min_ms"], 1.0)
        self.assertAlmostEqual(s["max_ms"], 10.0)
        self.assertAlmostEqual(s["p10_ms"], 1.4)  # linear: 1 + 0.4 * (2 - 1)
        self.assertAlmostEqual(s["p90_ms"], 7.6)  # 4 + 0.6 * (10 - 4)
        with self.assertRaises(LT.Refused):
            LT.stats_ms([])

    def test_rss_units(self):
        self.assertEqual(LT.maxrss_bytes(123456, "Darwin"), 123456)
        self.assertEqual(LT.maxrss_bytes(123456, "Linux"), 123456 * 1024)

    def test_primary_peak_is_wait4_not_rusage_children(self):
        class RU:
            ru_maxrss = 10 ** 12  # an earlier, bigger child
        with mock.patch.object(LT.resource, "getrusage", return_value=RU()):
            m = LT.memory_record(5_000_000, None)
        self.assertEqual(m["peak_rss_bytes"], 5_000_000)
        self.assertEqual(m["source"], "wait4_ru_maxrss")
        self.assertEqual(LT.memory_record(5_000_000, 7_000_000)["peak_rss_bytes"], 7_000_000)

    def test_vmhwm_parse(self):
        status = "Name:\tllama-server\nVmPeak:\t  900000 kB\nVmHWM:\t  654321 kB\nVmRSS:\t  600000 kB\n"
        self.assertEqual(LT.parse_vmhwm(status), 654321 * 1024)
        self.assertIsNone(LT.parse_vmhwm("Name:\tx\nVmRSS:\t 1 kB\n"))

    def test_tegrastats_parse(self):
        lines = [
            "12-28-2026 10:00:00 RAM 2100/7620MB (lfb 120x4MB) SWAP 0/3810MB (cached 0MB) CPU [3%@729,1%@729] "
            "GR3D_FREQ 0% cpu@45C",
            "garbage line",
            "12-28-2026 10:00:01 RAM 3350/7620MB (lfb 100x4MB) SWAP 0/3810MB CPU [90%@1510] GR3D_FREQ 99%",
            "12-28-2026 10:00:02 RAM 3000/7620MB (lfb 100x4MB) SWAP 0/3810MB CPU [10%@1510] GR3D_FREQ 0%",
        ]
        self.assertEqual(LT.parse_tegrastats(lines[0]), (2100, 7620))
        self.assertIsNone(LT.parse_tegrastats(lines[1]))
        p = LT.tegra_peak(lines)
        self.assertEqual((p["baseline_used_mib"], p["peak_used_mib"], p["total_mib"]), (2100, 3350, 7620))
        self.assertEqual(p["peak_minus_baseline_bytes"], 1250 * 1024 * 1024)
        with self.assertRaises(LT.Refused):
            LT.tegra_peak(["nothing"])

    def test_ctx_check(self):
        self.assertEqual(LT.check_ctx([100, 700, 300], 4096), 700)
        self.assertEqual(LT.check_ctx([700], 701), 700)
        with self.assertRaisesRegex(LT.Refused, "does not fit"):
            LT.check_ctx([700], 700)

    def test_pinned_commit(self):
        lock = LT.read_flat_lock()
        self.assertEqual(lock["tag"], "b13761")
        self.assertEqual(lock["commit"], LOCK_COMMIT)
        self.assertTrue(LT.check_pinned(PINNED_VERSION, lock, False))
        other = "version: 1.0 (build 9999, commit deadbeef1)"
        with self.assertRaisesRegex(LT.Refused, "not LLAMA_CPP.lock"):
            LT.check_pinned(other, lock, False)
        self.assertFalse(LT.check_pinned(other, lock, True))
        with self.assertRaises(LT.Refused):
            LT.check_pinned("no commit here", lock, False)

    def test_server_argv_disables_the_ram_cache_and_uses_one_slot(self):
        argv = LT.server_argv("srv", "m.gguf", 1234, 4096, 4, 0)
        self.assertEqual(argv[argv.index("--cache-ram") + 1], "0")
        self.assertEqual(argv[argv.index("--parallel") + 1], "1")
        self.assertEqual(argv[argv.index("-c") + 1], "4096")

    def test_build_record_checks(self):
        gguf, tokdir = self.root / "m.gguf", self.root / "tok"
        gguf.write_bytes(b"gguf")
        tokdir.mkdir()
        (tokdir / "tokenizer.json").write_text("{}")
        (tokdir / "tokenizer_config.json").write_text("{}")
        lock = LT.read_flat_lock()
        sha = LT.file_sha256(gguf)
        self.assertEqual(LT.check_build_record(make_record(gguf, tokdir), sha, str(tokdir), lock), [])
        cases = {
            "quant type": make_record(gguf, tokdir, quant_type="F16"),
            "not the build record's Q8_0": make_record(gguf, tokdir, outputs={"q8_0": {"sha256": "0" * 64}}),
            "llama.cpp commit": make_record(gguf, tokdir, llama_cpp_head="1" * 40),
            "--tokenizer files differ": make_record(gguf, tokdir, tokenizer_files={"tokenizer.json": "0" * 64}),
        }
        for text, rec in cases.items():
            probs = LT.check_build_record(rec, sha, str(tokdir), lock)
            self.assertTrue(any(text in p for p in probs), (text, probs))
        (tokdir / "chat_template.jinja").write_text("x")  # a tokenizer file the build did not use
        self.assertTrue(LT.check_build_record(make_record(gguf, self.root / "missing"), sha, str(tokdir), lock))

    def test_llm_confirmatory_reasons(self):
        import argparse
        ok = argparse.Namespace(cache_prompt="on", ctx=None, ngl=0, tegrastats=None)
        good = {"tokenizer_pinned": True, "provenance": {"kind": "base", "confirmatory": True}}
        self.assertEqual(LT.llm_reasons(ok, True, [], good), [])
        self.assertEqual(LT.llm_reasons(argparse.Namespace(cache_prompt="on", ctx=4096, ngl=0, tegrastats=None),
                                        True, [], good), [])
        self.assertEqual(LT.llm_reasons(argparse.Namespace(cache_prompt="on", ctx=None, ngl=99, tegrastats="t"),
                                        True, [], good), [])
        cases = [
            (ok, False, [], good, "not at LLAMA_CPP.lock's commit"),
            (ok, True, ["record problem"], good, "record problem"),
            (ok, True, [], {**good, "tokenizer_pinned": False}, "tokenizer_pinned false"),
            (ok, True, [], {"tokenizer_pinned": True}, "has no checkpoint provenance"),
            (ok, True, [], {"tokenizer_pinned": True, "provenance": {
                "kind": "unverified", "confirmatory": False, "not_confirmatory_because": [BG.UNVERIFIED_WHY]}},
             "provenance ('unverified') is not confirmatory: the checkpoint is neither"),
            (argparse.Namespace(cache_prompt="off", ctx=None, ngl=0, tegrastats=None), True, [], good,
             "--cache-prompt off"),
            (argparse.Namespace(cache_prompt="on", ctx=2048, ngl=0, tegrastats=None), True, [], good,
             "--ctx 2048 is not the default"),
            (argparse.Namespace(cache_prompt="on", ctx=None, ngl=99, tegrastats=None), True, [], good,
             "--ngl > 0 without --tegrastats"),
        ]
        for a, pinned, problems, rec, text in cases:
            r = LT.llm_reasons(a, pinned, problems, rec)
            self.assertEqual(len(r), 1, (text, r))
            self.assertIn(text, r[0])

    def test_nproc_uses_the_affinity_mask_where_available(self):
        if hasattr(os, "sched_getaffinity"):
            self.assertEqual(LT.nproc(), len(os.sched_getaffinity(0)))
        with mock.patch.object(LT.os, "sched_getaffinity", create=True, return_value={0, 1}):
            self.assertEqual(LT.nproc(), 2)


# --- item guards ----------------------------------------------------------------------------

class ItemGuards(Tmp):
    def setUp(self):
        super().setUp()
        self.train, self.val = toy_split(self.root)

    def refused(self, path, text, arm="classical", real=False):
        with self.assertRaisesRegex(LT.Refused, text):
            LT.load_items(str(path), arm, real)

    def test_loads_val_in_file_order(self):
        it = LT.load_items(self.val, "classical", False)
        self.assertEqual(it["ids"], [r["id"] for r in TC.read_lines(self.val)])
        self.assertEqual(it["sha256"], hashlib.sha256(Path(self.val).read_bytes()).hexdigest())

    def test_test_heldout_and_real_paths(self):
        recs = TC.read_lines(self.val)
        for rel in ("split/test/tier1/val.jsonl", "split/tier1/test.jsonl", "real/tier1/val.jsonl",
                    "realset/split/tier1/val.jsonl"):
            p = self.root / rel
            TC.write_jsonl(p, recs)
            self.refused(p, "test, held-out or real path")

    def test_not_a_split_tier1_file(self):
        p = self.root / "split" / "tier0" / "val.jsonl"
        TC.write_jsonl(p, TC.read_lines(self.val))
        self.refused(p, "tier-0")
        p = self.root / "split" / "tier1" / "items.jsonl"
        TC.write_jsonl(p, TC.read_lines(self.val))
        self.refused(p, "not <split>/tier1")

    def test_heldout_family_record(self):
        recs = TC.read_lines(self.val)
        recs[5]["family"] = "twin"
        TC.write_jsonl(Path(self.val), recs)
        self.refused(self.val, "not a training family")

    def test_real_record(self):
        recs = TC.read_lines(self.val)
        recs[2]["session"] = "s07-cpu"
        TC.write_jsonl(Path(self.val), recs)
        self.refused(self.val, "real-set record")
        recs = TC.read_lines(self.train)
        recs[3]["source"] = "real"
        TC.write_jsonl(Path(self.val), recs)
        self.refused(self.val, "real")

    def test_tier0_settled_record(self):
        recs = TC.read_lines(self.val)
        recs[0]["tier0"] = {"settled": True, "action": "confirm"}
        TC.write_jsonl(Path(self.val), recs)
        self.refused(self.val, "settled by tier 0")

    @unittest.skipUnless(TRAIN_STACK, tiny_lm.SKIP_REASON)
    def test_llm_arm_needs_a_text_v2_rendering(self):
        recs = TC.read_lines(self.val)
        recs[1]["renderer"] = "text-v1"
        TC.write_jsonl(Path(self.val), recs)
        LT.load_items(self.val, "classical", False)  # the classical arm does not read the rendering
        self.refused(self.val, "rendering", arm="llm")

    # warm-up file
    def test_warmup_file_required_distinct_and_long_enough(self):
        items = LT.load_items(self.val, "classical", False)
        with self.assertRaisesRegex(LT.Refused, "--warmup-file is required"):
            LT.load_warmup(None, 3, "classical", items)
        with self.assertRaisesRegex(LT.Refused, "is the measured items file"):
            LT.load_warmup(self.val, 3, "classical", items)
        with self.assertRaisesRegex(LT.Refused, "holds 140 item"):
            LT.load_warmup(self.train, 141, "classical", items)
        with self.assertRaisesRegex(LT.Refused, ">= 0"):
            LT.load_warmup(self.train, -1, "classical", items)
        w = LT.load_warmup(self.train, 3, "classical", items)
        self.assertEqual(w["ids"], [r["id"] for r in TC.read_lines(self.train)[:3]])

    def test_warmup_file_passes_the_item_guards(self):
        items = LT.load_items(self.val, "classical", False)
        p = self.root / "split" / "test" / "tier1" / "train.jsonl"
        TC.write_jsonl(p, TC.read_lines(self.train))
        with self.assertRaisesRegex(LT.Refused, "test, held-out or real path"):
            LT.load_warmup(str(p), 3, "classical", items)

    def test_warmup_ids_shared_with_items_refused(self):
        items = LT.load_items(self.val, "classical", False)
        recs = TC.read_lines(self.train)
        recs[0] = dict(TC.read_lines(self.val)[7])
        TC.write_jsonl(Path(self.train), recs)
        with self.assertRaisesRegex(LT.Refused, "are measured items"):
            LT.load_warmup(self.train, 3, "classical", items)

    # --real-set-run
    def candidates(self) -> Path:
        cand = self.root / "real" / "candidates.jsonl"
        TC.write_jsonl(cand, TC.read_lines(self.val))
        return cand

    def test_real_set_run_refused_while_not_frozen(self):
        """STUDY.lock's freeze fields are empty today: --real-set-run refuses (no real data is opened here: the
        candidates file is a synthetic copy of the toy val file)."""
        cand = self.candidates()
        rc, err = run_main(["classical", "--run-dir", str(self.root / "nope"), "--items", str(cand),
                            "--warmup-file", self.train, "--out", str(self.root / "o"), "--real-set-run"])
        self.assertEqual(rc, 2)
        self.assertIn("not frozen", err)
        self.assertFalse((self.root / "o").exists())

    def test_freeze_fields_checked_before_the_file_is_opened(self):
        cand = self.candidates()
        cand.chmod(0)  # unreadable: opening it would raise PermissionError, not the freeze refusal
        try:
            self.refused(cand, "not frozen", real=True)
        finally:
            cand.chmod(0o600)

    def test_sha_field_filled_frozen_field_empty(self):
        import config
        cand = self.candidates()
        sha = hashlib.sha256(cand.read_bytes()).hexdigest()
        filled = {"real_set_candidates_sha256": sha, "real_set_frozen": ""}
        with mock.patch.object(config, "read_lock", return_value=filled), \
                mock.patch.object(H, "_frozen_candidates_hash", return_value=sha):
            self.refused(cand, r"not frozen \(STUDY.lock \['real_set_frozen'\] empty", real=True)

    def test_frozen_field_empty_even_when_the_bytes_verify(self):
        import config
        cand = self.candidates()
        filled = {"real_set_candidates_sha256": "", "real_set_frozen": ""}
        with mock.patch.object(config, "read_lock", return_value=filled), \
                mock.patch.object(H, "_verify_frozen_bytes", return_value=None):
            self.refused(cand, "not frozen", real=True)

    def test_real_set_run_refuses_a_file_not_named_candidates(self):
        """Freeze fields filled; a correctly hashed file under another name is refused by name, before it is opened."""
        import config
        other = self.root / "real" / "other.jsonl"
        TC.write_jsonl(other, TC.read_lines(self.val))
        sha = hashlib.sha256(other.read_bytes()).hexdigest()
        other.chmod(0)
        filled = {"real_set_candidates_sha256": sha, "real_set_frozen": "2027-01-01"}
        try:
            with mock.patch.object(config, "read_lock", return_value=filled), \
                    mock.patch.object(H, "_frozen_candidates_hash", return_value=sha):
                self.refused(other, "is not the frozen candidates.jsonl", real=True)
        finally:
            other.chmod(0o600)

    def test_real_set_run_refuses_a_file_not_matching_the_frozen_hash(self):
        import config
        cand = self.candidates()
        filled = {"real_set_candidates_sha256": "0" * 64, "real_set_frozen": "2027-01-01"}
        with mock.patch.object(config, "read_lock", return_value=filled), \
                mock.patch.object(H, "_frozen_candidates_hash", return_value="0" * 64):
            self.refused(cand, "frozen hash", real=True)

    def test_without_real_set_run_a_real_path_is_refused(self):
        self.refused(self.candidates(), "real")


# --- classical arm -----------------------------------------------------------------------------

class ClassicalArm(Tmp):
    @classmethod
    def setUpClass(cls):
        cls._ctd = tempfile.TemporaryDirectory()
        root = Path(cls._ctd.name)
        cls.train, cls.val = toy_split(root)
        C.run(cls.train, cls.val, str(root / "runs"), models=("lr",))
        cls.run_dir = root / "runs" / "lr-evidence-temperature-seed0"
        cls.raw_dir = root / "runs" / "lr-evidence-raw-seed0"

    @classmethod
    def tearDownClass(cls):
        cls._ctd.cleanup()

    def latency(self, out, run_dir=None, items=None, extra=(), warmup_file=None):
        return run_main(["classical", "--run-dir", str(run_dir or self.run_dir), "--items", str(items or self.val),
                         "--warmup-file", str(warmup_file or self.train), "--out", str(out), *extra])

    def test_end_to_end_with_baseline_child(self):
        out = self.root / "o1"
        rc, err = self.latency(out)
        self.assertEqual(rc, 0, err)
        s = json.loads((out / "summary.json").read_text())
        n = len(TC.read_lines(self.val))
        self.assertEqual(s["latency"]["n"], n)  # every measured item counts
        self.assertEqual(s["warmup"]["ids"], [r["id"] for r in TC.read_lines(self.train)[:3]])
        self.assertEqual(s["items"]["ids"], [r["id"] for r in TC.read_lines(self.val)])
        self.assertTrue(s["confirmatory"], s["confirmatory_reasons"])
        rows = TC.read_lines(out / "latency.jsonl")
        self.assertEqual(len(rows), n + 3)
        self.assertEqual([r["warmup"] for r in rows[:4]], [True, True, True, False])
        self.assertEqual([r["item_id"] for r in rows[3:]], s["items"]["ids"])
        self.assertTrue(all(r["p_causal_computed"] for r in rows))
        mem = s["memory"]
        self.assertEqual(mem["primary"], "decision_path_peak_rss")
        child, base = mem["processes"]["classical"], mem["processes"]["classical_baseline"]
        self.assertEqual(child["source"], "vmhwm" if sys.platform.startswith("linux") else "wait4_ru_maxrss")
        self.assertEqual(mem["primary_bytes"], child["peak_rss_bytes"])
        self.assertEqual(mem["decision_path_peak_rss_bytes"], child["peak_rss_bytes"])
        self.assertGreater(base["peak_rss_bytes"], 10 * 2**20)
        self.assertEqual(mem["increment_bytes"], child["peak_rss_bytes"] - base["peak_rss_bytes"])
        self.assertTrue(s["arm_config"]["temperature_applied"])
        preds = TC.read_lines(out / "predictions.jsonl")
        ref = C.score_saved(self.run_dir, TC.read_lines(self.val))
        for p, q, o in zip(preds, ref["p_temperature"], ref["orientation"]):
            self.assertAlmostEqual(p["p_causal"], float(q), places=12)
            self.assertEqual(p.get("orientation"), o)
        m = json.loads((out / "manifest.json").read_text())
        self.assertEqual({d["sha256"] for d in m["datasets"]}, {s["items"]["sha256"], s["warmup"]["sha256"]})
        self.assertEqual(m["harness_summary"]["sha256"], LT.file_sha256(out / "harness_summary.json"))

    def test_predictions_deterministic(self):
        a, b = self.root / "a", self.root / "b"
        self.assertEqual(self.latency(a)[0], 0)
        self.assertEqual(self.latency(b, extra=("--warmup", "5"))[0], 0)
        self.assertEqual((a / "predictions.jsonl").read_bytes(), (b / "predictions.jsonl").read_bytes())

    def test_raw_run_and_warmup_zero_not_confirmatory(self):
        out = self.root / "raw"
        self.assertEqual(self.latency(out, run_dir=self.raw_dir, extra=("--warmup", "0"))[0], 0)
        s = json.loads((out / "summary.json").read_text())
        self.assertFalse(s["arm_config"]["temperature_applied"])
        self.assertFalse(s["confirmatory"])
        self.assertIn("--warmup 0: no warm-up", s["confirmatory_reasons"])

    def test_the_span_contains_the_model_call(self):
        """A model whose predict_proba sleeps 5 ms: every measured latency is at least 5 ms."""
        rd = self.root / "slow"
        shutil.copytree(self.run_dir, rd)
        f = next((rd / "model").glob("causal-*"))
        obj = pickle.loads(f.read_bytes())
        # the class as the child will import it (by the module name ``test_latency``), whatever name this file
        # was loaded under (deploy.tier1-latency.test_latency, test_latency, __main__)
        slow = __import__("importlib").import_module("test_latency").SlowModel
        obj["model"] = slow(obj["model"], 0.005)
        f.write_bytes(pickle.dumps(obj, protocol=5))
        man = json.loads((rd / "manifest.json").read_text())
        man["config"]["artifacts"]["model"]["sha256"] = LT.file_sha256(f)
        (rd / "manifest.json").write_text(json.dumps(man))
        out = self.root / "slow-out"
        rc, err = self.latency(out, run_dir=rd)
        self.assertEqual(rc, 0, err)
        s = json.loads((out / "summary.json").read_text())
        self.assertGreaterEqual(s["latency"]["min_ms"], 5.0)

    def test_existing_out_refused(self):
        out = self.root / "exists"
        out.mkdir()
        (out / "keep.txt").write_text("mine")
        rc, err = self.latency(out)
        self.assertEqual(rc, 2)
        self.assertIn("exists; choose another --out", err)
        self.assertEqual([p.name for p in out.iterdir()], ["keep.txt"])

    def test_saved_model_sha_mismatch_refused(self):
        rd = self.root / "tampered"
        shutil.copytree(self.run_dir, rd)
        f = next((rd / "model").glob("causal-*"))
        obj = pickle.loads(f.read_bytes())
        obj["model"].coef_ = obj["model"].coef_ * 2
        f.write_bytes(pickle.dumps(obj, protocol=5))
        rc, err = self.latency(self.root / "o", run_dir=rd)
        self.assertEqual(rc, 2)
        self.assertIn("does not match the sha256", err)
        self.assertFalse((self.root / "o").exists())

    def test_tegrastats_is_the_primary_figure_of_the_classical_arm_too(self):
        out = self.root / "tg"
        rc, err = self.latency(out, extra=("--tegrastats", fake_tegrastats(self.root)))
        self.assertEqual(rc, 0, err)
        mem = json.loads((out / "summary.json").read_text())["memory"]
        self.assertEqual(mem["primary"], "tegrastats_peak_minus_baseline")
        self.assertEqual(mem["primary_bytes"], 600 * 2**20)
        self.assertEqual(mem["decision_path_peak_rss_bytes"], mem["processes"]["classical"]["peak_rss_bytes"])

    def test_baseline_child_imports_lightgbm_for_an_lgbm_run(self):
        pl = {"items": self.val, "items_sha256": LT.file_sha256(self.val), "ids": [], "warmup": self.train,
              "warmup_sha256": LT.file_sha256(self.train), "warmup_ids": [], "real_set_run": False,
              "model_kind": "lgbm", "run_dir": None}
        with mock.patch.object(C, "import_lightgbm") as imp:
            LT.child_main("classical-baseline", pl)
        imp.assert_called_once()
        with mock.patch.object(C, "import_lightgbm") as imp:
            LT.child_main("classical-baseline", {**pl, "model_kind": "lr"})
        imp.assert_not_called()

    def test_real_set_run_writes_nothing_but_its_outputs(self):
        """Freeze fields mocked as filled, frozen hash = the synthetic file's: latency and memory only, no
        prediction anywhere, no temporary file (TMPDIR of parent and children is watched)."""
        cand = self.root / "real" / "candidates.jsonl"
        recs = TC.read_lines(self.val)
        recs[0]["tier0"] = {"settled": True, "action": "confirm"}  # a tier-0 record is skipped, not timed
        TC.write_jsonl(cand, recs)
        sha = hashlib.sha256(cand.read_bytes()).hexdigest()
        import config
        filled = {"real_set_candidates_sha256": sha, "real_set_frozen": "2027-01-01"}
        out = self.root / "real-out"
        watched = self.root / "tmpdir"
        watched.mkdir()
        with mock.patch.object(config, "read_lock", return_value=filled), \
                mock.patch.object(H, "_frozen_candidates_hash", return_value=sha), \
                mock.patch.object(tempfile, "tempdir", str(watched)), \
                mock.patch.object(tempfile, "mkdtemp", side_effect=AssertionError("a real-set run made a temp dir")), \
                mock.patch.object(tempfile, "mkstemp", side_effect=only_in(out, tempfile.mkstemp)), \
                mock.patch.dict(os.environ, {"TMPDIR": str(watched)}):
            rc, err = self.latency(out, items=cand, extra=("--real-set-run",))
        self.assertEqual(rc, 0, err)
        self.assertEqual(sorted(p.name for p in out.iterdir()), ["latency.jsonl", "manifest.json", "summary.json"])
        self.assertEqual(list(watched.iterdir()), [])
        s = json.loads((out / "summary.json").read_text())
        self.assertEqual(s["items"]["n_skipped_not_tier1"], 1)
        self.assertEqual(s["latency"]["n"], len(recs) - 1)
        self.assertTrue(s["real_set_run"])
        self.assertNotIn('"p_causal":', (out / "latency.jsonl").read_text())


# --- LLM arm (no server) ---------------------------------------------------------------------

CANNED = {  # the shape of a b13761 /completion answer (n_probs 10, post_sampling_probs false)
    "content": "A", "tokens_predicted": 1, "tokens_cached": 0, "stop": True,
    "timings": {"cache_n": 0, "prompt_n": 0, "prompt_ms": 1.5, "predicted_n": 1, "predicted_ms": 0.01},
    "completion_probabilities": [{"id": 32, "token": "A", "bytes": [65], "logprob": -0.4, "top_logprobs": [
        {"id": 32, "token": "A", "bytes": [65], "logprob": -0.4},
        {"id": 362, "token": " A", "bytes": [32, 65], "logprob": -1.9},
        {"id": 33, "token": "B", "bytes": [66], "logprob": -2.0},
        {"id": 7, "token": "(C)", "bytes": [40, 67, 41], "logprob": -3.1},
        {"id": 8, "token": "B.", "bytes": [66, 46], "logprob": -3.3},
        {"id": 9, "token": "\n", "bytes": [10], "logprob": -4.0},
        {"id": 10, "token": "D", "bytes": [68], "logprob": -4.2},
        {"id": 11, "token": "the", "bytes": [116, 104, 101], "logprob": -5.0},
        {"id": 12, "token": "c", "bytes": [99], "logprob": -5.5},
        {"id": 13, "token": "AB", "bytes": [65, 66], "logprob": -6.0}]}]}


class FakeConn:
    def __init__(self, evaluated=None, tokens=None):
        self.bodies, self.evaluated, self.tokens = [], evaluated, tokens

    def completion(self, body):
        self.bodies.append(body)
        r = copy.deepcopy(CANNED)
        r["tokens_evaluated"] = self.evaluated if self.evaluated is not None else self.n
        return r

    def tokenize(self, text):
        return self.tokens(text)


@unittest.skipUnless(TRAIN_STACK, tiny_lm.SKIP_REASON)
class ServerPostUnit(Tmp):
    def setUp(self):
        super().setUp()
        import prompts as P
        import tier1_llm as T1
        self.P, self.T1 = P, T1
        self.recs = rendered_records(4, ["toy-a"], seed=3)
        self.shot_text = "shot-question shot-answer"
        self.tok = tiny_lm.tokenizer_for([r["rendering"] for r in self.recs] + [P.LOGPROBS_SYSTEM, self.shot_text] +
                                         [P.letter_prompt("x", P.ACTION_QUESTION, P.ACTION_OPTIONS)])

    def post_for(self, conn, cache=True):
        sp = LT.ServerPost(self.tok, conn, cache)
        orig = sp.prompt

        def prompt(messages):  # the fake server "evaluates" exactly the rendered count
            text, ids = orig(messages)
            conn.n = len(ids)
            return text, ids
        sp.prompt = prompt
        return sp

    def test_letter_probs_equal_the_pilot_rule(self):
        conn = FakeConn()
        sp = self.post_for(conn)
        be = LT.llm_backend(sp.post, "gguf:x", None)
        a = be.ask(self.recs[0]["rendering"], self.P.ACTION_QUESTION, self.P.ACTION_OPTIONS)
        top = [{"token": t["token"], "logprob": t["logprob"]} for t in CANNED["completion_probabilities"][0]["top_logprobs"]]
        raw, mass = self.T1.letter_probs(top, len(self.P.ACTION_OPTIONS))
        self.assertAlmostEqual(a["mass"], mass, places=15)
        for i, (k, _) in enumerate(self.P.ACTION_OPTIONS):
            self.assertAlmostEqual(a["probs"][k], raw[i] / mass, places=15)
        # A: "A" + " A"; B: "B" + "B."; C: "c" (upper-cased); "(C)" keeps its "(" (not in the trim set); "D" is
        # not an option of a 3-option question
        self.assertAlmostEqual(mass, sum(math.exp(x) for x in (-0.4, -1.9, -2.0, -3.3, -5.5)), places=12)
        b = conn.bodies[0]
        self.assertEqual({k: b[k] for k in ("n_predict", "n_probs", "temperature", "cache_prompt")},
                         {"n_predict": 1, "n_probs": 10, "temperature": 0, "cache_prompt": True})
        self.assertEqual(sp.calls[0]["timings"]["prompt_ms"], 1.5)
        self.assertGreater(sp.calls[0]["client_render_ns"], 0)

    def test_the_prompt_is_the_pilot_rendering_with_system_prompt_and_shots(self):
        import rollout as RO
        conn = FakeConn()
        sp = self.post_for(conn)
        shots = [(self.shot_text, "A")]
        be = LT.llm_backend(sp.post, "gguf:x", shots)
        rec = self.recs[0]
        be.ask(rec["rendering"], self.P.ACTION_QUESTION, self.P.ACTION_OPTIONS)
        messages = [{"role": "system", "content": self.P.LOGPROBS_SYSTEM},
                    {"role": "user", "content": self.shot_text}, {"role": "assistant", "content": "A"},
                    {"role": "user", "content": self.P.letter_prompt(rec["rendering"], self.P.ACTION_QUESTION,
                                                                     self.P.ACTION_OPTIONS)}]
        want = self.tok.decode(RO.context_ids(self.tok, messages), skip_special_tokens=False)
        self.assertEqual(conn.bodies[0]["prompt"], want)
        self.assertIn("<think>", conn.bodies[0]["prompt"])  # enable_thinking=False renders an empty think block

    def test_undirected_makes_two_calls_and_cache_off(self):
        conn = FakeConn()
        sp = self.post_for(conn, cache=False)
        be = LT.llm_backend(sp.post, "gguf:x", None)
        rec = dict(self.recs[0], undirected=True, label_reverse="spurious")
        d = be.decide(rec)
        self.assertEqual(len(conn.bodies), 2)
        self.assertFalse(conn.bodies[0]["cache_prompt"])
        self.assertIn("orientation", d)

    def test_prompt_token_mismatch_refused(self):
        conn = FakeConn(evaluated=1)
        sp = LT.ServerPost(self.tok, conn, True)
        be = LT.llm_backend(sp.post, "gguf:x", None)
        with self.assertRaisesRegex(LT.Refused, "did not see the rendered prompt"):
            be.ask(self.recs[0]["rendering"], self.P.ACTION_QUESTION, self.P.ACTION_OPTIONS)

    def test_decode_encode_round_trip_refused(self):
        sp = LT.ServerPost(self.tok, None, True)
        be = LT.llm_backend(sp.post, "gguf:x", None)
        real = sp.tok

        class Lossy:
            def __getattr__(self, k):
                return getattr(real, k)

            def __call__(self, text, add_special_tokens=False):
                return {"input_ids": list(real(text, add_special_tokens=add_special_tokens)["input_ids"])[:-1]}
        sp.tok = Lossy()
        with self.assertRaisesRegex(LT.Refused, "does not survive decode -> encode"):
            LT.llm_prompts(be, sp, self.recs[:1])

    def test_server_tokenisation_mismatch_refused(self):
        sp = LT.ServerPost(self.tok, None, True)
        be = LT.llm_backend(sp.post, "gguf:x", None)
        prompts = LT.llm_prompts(be, sp, self.recs[:2])
        same = FakeConn(tokens=lambda text: list(self.tok(text, add_special_tokens=False)["input_ids"]))
        self.assertEqual(LT.check_server_tokens(same, prompts), len(prompts))
        swapped = FakeConn(tokens=lambda text: list(reversed(self.tok(text, add_special_tokens=False)["input_ids"])))
        with self.assertRaisesRegex(LT.Refused, "llama-server tokenises it"):
            LT.check_server_tokens(swapped, prompts)

    def test_llm_decide_returns_p_causal(self):
        conn = FakeConn()
        sp = self.post_for(conn)
        be = LT.llm_backend(sp.post, "gguf:x", None)
        pred, pc = LT.llm_decide(be, self.recs[0], "gguf:x", "gguf-zeroshot")
        self.assertEqual(pc, H._prob(pred, bool(self.recs[0]["undirected"])))


class ReasoningConn:
    """A fake llama-server for the after-reasoning reading: request 1 (``return_tokens``) answers ``gen`` with
    ``stop`` (and ``word``), request 2 the canned top 10; each request sleeps ``delay`` seconds."""

    def __init__(self, gen, stop="word", word="</think>", delay=0.0, read_evaluated=None, script=None,
                 gen_evaluated=None):
        self.gen, self.stop, self.word, self.delay, self.read_evaluated = gen, stop, word, delay, read_evaluated
        self.script, self.gen_evaluated = list(script or []), gen_evaluated  # script: [(tokens, stop), ...]
        self.bodies = []

    def completion(self, body):
        self.bodies.append(body)
        if len(self.bodies) > 50:  # a client that never stops re-requesting fails the test instead of hanging it
            raise AssertionError("more than 50 requests to the fake server")
        time.sleep(self.delay)
        if body.get("return_tokens"):
            if self.script:
                gen, stop = self.script.pop(0)
            else:
                gen, stop = (self.gen(body) if callable(self.gen) else list(self.gen)), self.stop
            return {"tokens": gen, "stop_type": stop, "stopping_word": self.word if stop == "word" else "",
                    "tokens_evaluated": self.gen_evaluated or len(body["prompt"]), "tokens_predicted": len(gen or []),
                    "tokens_cached": 0, "content": "reasoning", "timings": {"prompt_ms": 2.0, "predicted_ms": 3.0}}
        r = copy.deepcopy(CANNED)
        r["tokens_evaluated"] = self.read_evaluated if self.read_evaluated is not None else len(body["prompt"])
        return r


@unittest.skipUnless(TRAIN_STACK, tiny_lm.SKIP_REASON)
class ReasoningPostUnit(Tmp):
    """``ReasoningServerPost``: the after-reasoning reading (D-19(ii)) against a fake server."""

    def setUp(self):
        super().setUp()
        import prompts as P
        import tier1_llm as T1
        self.P, self.T1 = P, T1
        self.recs = rendered_records(4, ["toy-a"], seed=3)
        self.tok = tiny_lm.tokenizer_for([r["rendering"] for r in self.recs] + [P.LOGPROBS_SYSTEM] +
                                         [P.letter_prompt("x", P.ACTION_QUESTION, P.ACTION_OPTIONS)])

    def rpost(self, conn, cap=8, cache=True):
        return LT.ReasoningServerPost(self.tok, conn, cache, cap)

    def think_end(self):
        return self.tok.convert_tokens_to_ids("</think>")

    def ask(self, sp):
        be = LT.llm_backend(sp.post, "gguf:x", None)
        return be.ask(self.recs[0]["rendering"], self.P.ACTION_QUESTION, self.P.ACTION_OPTIONS)

    def test_ended_reasoning_reads_the_letter_after_the_separator(self):
        e = self.think_end()
        conn = ReasoningConn([20, 21, e])
        sp = self.rpost(conn)
        a = self.ask(sp)
        gen_body, read_body = conn.bodies
        msgs = LT.llm_backend(None, "m", None)._messages(
            self.P.letter_prompt(self.recs[0]["rendering"], self.P.ACTION_QUESTION, self.P.ACTION_OPTIONS))
        text = self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=True)
        ids = list(self.tok(text, add_special_tokens=False)["input_ids"])
        self.assertEqual(gen_body["prompt"], ids)  # thinking on, generation prompt, ids sent as the prompt
        self.assertEqual({k: gen_body[k] for k in ("n_predict", "temperature", "stop", "preserved_tokens",
                                                    "return_tokens", "cache_prompt")},
                         {"n_predict": 8, "temperature": 0, "stop": ["</think>"], "preserved_tokens": ["</think>"],
                          "return_tokens": True, "cache_prompt": True})
        self.assertEqual(read_body["prompt"], ids + [20, 21, e] + sp.sep_ids)
        self.assertEqual({k: read_body[k] for k in ("n_predict", "n_probs", "temperature", "cache_prompt")},
                         {"n_predict": 1, "n_probs": 10, "temperature": 0, "cache_prompt": True})
        top = [{"token": t["token"], "logprob": t["logprob"]} for t in CANNED["completion_probabilities"][0]["top_logprobs"]]
        raw, mass = self.T1.letter_probs(top, 3)
        self.assertAlmostEqual(a["mass"], mass, places=15)
        self.assertEqual(a["completion_tokens"], 3)
        self.assertEqual(sp.calls[0]["reasoning_tokens"], 3)
        self.assertTrue(sp.calls[0]["reasoning_ended"])

    def test_the_letter_is_read_after_the_separator(self):  # review 70 L51
        if SNAPSHOT is None:
            self.skipTest("the cached Qwen3-0.6B tokenizer is needed (a separator that is not empty)")
        tok = LT.load_tokenizer(str(SNAPSHOT))
        end = tok.convert_tokens_to_ids("</think>")
        conn = ReasoningConn([20, end])
        sp = LT.ReasoningServerPost(tok, conn, True, 8)
        self.assertEqual(sp.sep, "\n\n")
        self.assertTrue(sp.sep_ids)
        be = LT.llm_backend(sp.post, "gguf:x", None)
        be.ask(self.recs[0]["rendering"], self.P.ACTION_QUESTION, self.P.ACTION_OPTIONS)
        gen_body, read_body = conn.bodies
        self.assertEqual(read_body["prompt"], gen_body["prompt"] + [20, end] + sp.sep_ids)
        self.assertEqual(read_body["prompt"][-len(sp.sep_ids):], sp.sep_ids)

    def test_reader_setup_refusals(self):  # review 70 X6, X10
        class FakeTok:
            def __init__(self, think=(1,), text="u</think>XLETTERSENTINEL", merge=True):
                self.think, self.text, self.merge = list(think), text, merge

            def __call__(self, t, add_special_tokens=False):
                if t == "</think>":
                    return {"input_ids": self.think}
                if self.merge and t.endswith(("XA", "XB", "XC")):
                    return {"input_ids": [ord(c) for c in t[:-2]] + [999]}  # the separator merges with the letter
                return {"input_ids": [ord(c) for c in t]}

            def decode(self, ids, skip_special_tokens=False):
                return "</think>" if list(ids) == [1] else "?"

            def apply_chat_template(self, *a, **k):
                return self.text
        with self.assertRaisesRegex(LT.Refused, "is not one token of this tokenizer"):
            LT.reader_setup(FakeTok(think=(1, 2)))
        with self.assertRaisesRegex(LT.Refused, "is not one token of this tokenizer"):  # one id, another text (X10b)
            LT.reader_setup(FakeTok(think=(7,)))
        with self.assertRaisesRegex(LT.Refused, "merges with option letter 'A'"):
            LT.reader_setup(FakeTok())
        with self.assertRaisesRegex(LT.Refused, "does not render a final assistant turn with reasoning"):
            LT.reader_setup(FakeTok(text="no reasoning here"))
        self.assertEqual(LT.reader_setup(FakeTok(merge=False)), (1, [88], "X"))

    def test_reader_setup_matches_score_checkpoint(self):
        import score_checkpoint as SC
        self.assertEqual(LT.reader_setup(self.tok), SC.reader_setup(self.tok))
        self.assertEqual(LT.REASONING_CAP, SC.REASONING_CAP)
        self.assertEqual(LT.THINK_END, SC.THINK_END)

    def test_cap_or_end_of_turn_gives_no_letter_mass_and_no_read(self):
        for gen, stop in (([20] * 8, "limit"), ([20, 21], "eos")):
            conn = ReasoningConn(gen, stop=stop)
            sp = self.rpost(conn)
            a = self.ask(sp)
            self.assertEqual(len(conn.bodies), 1)  # no decision request
            self.assertEqual(a["mass"], 0.0)
            self.assertFalse(sp.calls[0]["reasoning_ended"])
            rows = [{"server": sp.calls}]
            self.assertEqual(LT.reasoning_counts(rows, 8)["n_calls_no_end"], 1)
        self.assertEqual(LT.reasoning_counts([{"server": [{"reasoning_ended": False, "reasoning_tokens": 8}]}],
                                             8)["n_calls_at_cap"], 1)

    def test_inconsistent_generation_refused(self):
        e = self.think_end()
        cases = [(lambda b: [20, e, 21], "word"),  # </think> not last
                 (lambda b: [20] * 3, "limit"),  # "limit" before the cap
                 (lambda b: [20, e], "eos"),  # </think> generated but not stopped on
                 (lambda b: [], "word"),  # a word stop with nothing generated
                 (lambda b: [e, 20, e], "word"),  # two </think> tokens in one response (review 72 L42b)
                 ]
        for gen, stop in cases:
            with self.assertRaisesRegex(LT.Refused, "not a reasoning ended at </think>"):
                self.ask(self.rpost(ReasoningConn(gen, stop=stop)))
        with self.assertRaisesRegex(LT.Refused, "evaluated 3 prompt tokens"):  # review 70 L46
            self.ask(self.rpost(ReasoningConn([20, e], gen_evaluated=3)))
        with self.assertRaisesRegex(LT.Refused, "no generated token ids"):
            self.ask(self.rpost(ReasoningConn(lambda b: None)))
        with self.assertRaisesRegex(LT.Refused, "at the decision position"):
            self.ask(self.rpost(ReasoningConn([e], read_evaluated=1)))

    def test_plain_text_think_end_continues_as_scoring_does(self):  # review 70 N1
        """The characters </think> written as ordinary tokens stop the server (a stop string) but not the reasoning
        (scoring stops on the </think> token id): generation continues from what was generated, with the rest of the
        cap, until the token, the cap or end of turn, all inside the call."""
        e = self.think_end()
        conn = ReasoningConn(None, script=[([20, 21], "word"), ([22, e], "word")])
        sp = self.rpost(conn, cap=8)
        a = self.ask(sp)
        g1, g2, rd = conn.bodies
        self.assertEqual(g2["prompt"], g1["prompt"] + [20, 21])
        self.assertEqual((g1["n_predict"], g2["n_predict"]), (8, 6))
        self.assertEqual(rd["prompt"], g1["prompt"] + [20, 21, 22, e] + sp.sep_ids)
        self.assertTrue(sp.calls[0]["reasoning_ended"])
        self.assertEqual((sp.calls[0]["reasoning_tokens"], len(sp.calls[0]["generation_requests"])), (4, 2))
        self.assertGreater(a["mass"], 0)
        for script, n_req in (([([20, 21], "word"), ([22], "eos")], 2),  # then end of turn: no letter
                              ([([20, 21], "word"), ([22] * 6, "limit")], 2),  # then the cap
                              ([([20] * 4, "word"), ([21] * 4, "word")], 2)):  # the textual stop at the cap itself
            conn = ReasoningConn(None, script=script)
            sp = self.rpost(conn, cap=8)
            self.assertEqual(self.ask(sp)["mass"], 0.0)
            self.assertEqual(len(conn.bodies), n_req)
            self.assertFalse(sp.calls[0]["reasoning_ended"])

    def test_cap_validated(self):
        with self.assertRaisesRegex(LT.Refused, "--reasoning-cap must be an integer >= 1"):
            LT.ReasoningServerPost(self.tok, None, True, 0)
        with self.assertRaisesRegex(LT.Refused, "--reading must be one of"):
            LT.make_post(self.tok, None, True, "sampled", 8)

    def test_the_span_covers_reasoning_and_decision(self):
        e = self.think_end()
        conn = ReasoningConn([20, e], delay=0.05)
        sp = self.rpost(conn)
        be = LT.llm_backend(sp.post, "gguf:x", None)
        rec = dict(self.recs[0], undirected=True, label_reverse="spurious")
        rows, _ = LT.timed_loop(lambda r: LT.llm_decide(be, r, "gguf:x", "gguf-zeroshot"), [], [rec], False,
                                calls=sp.calls)
        self.assertEqual(len(conn.bodies), 4)  # two calls (action, orientation), each reasoning + decision
        self.assertGreaterEqual(rows[0]["latency_ns"], 4 * 0.05e9)
        self.assertEqual(rows[0]["n_calls"], 2)


class ClassicalDecideUnit(unittest.TestCase):
    def test_classical_decide_returns_p_causal(self):
        class M_:
            def p(self, rs):
                return [0.7]
        saved = {"model": M_(), "orienter": M_(), "technique": C.TECH_RAW, "model_id": "m", "seed": 0, "T_all": 1.0}
        rec = {"id": "x/y", "undirected": False, "from": "a", "to": "b"}
        pred, pc = LT.classical_decide(saved, rec)
        self.assertEqual(pred["p_causal"], 0.7)
        self.assertEqual(pc, H._prob(pred, False))


@unittest.skipUnless(TRAIN_STACK, tiny_lm.SKIP_REASON)
class LlmGuards(Tmp):
    def setUp(self):
        super().setUp()
        self.train, self.val = toy_split(self.root, n_val=8, n_val_scen=2)
        self.gguf = self.root / "m.gguf"
        self.tokdir = self.root / "tok"
        self.tokdir.mkdir()
        (self.tokdir / "tokenizer.json").write_text("{}")

    def record(self, **over) -> str:
        if not self.gguf.exists():
            self.gguf.write_bytes(b"gguf")
        p = self.root / "build.json"
        p.write_text(json.dumps(make_record(self.gguf, self.tokdir, **over)))
        return str(p)

    def llm(self, binary, out="o", items=None, extra=(), record=True, warmup=None):
        argv = ["llm", "--gguf", str(self.gguf), "--tokenizer", str(self.tokdir), "--llama-server", binary,
                "--items", str(items or self.val), "--warmup-file", str(warmup or self.train),
                "--out", str(self.root / out), *extra]
        if record:
            argv += ["--build-record", self.record() if record is True else record]
        return run_main(argv)

    def test_unpinned_commit_refused(self):
        rc, err = self.llm(fake_binary(self.root, "version: 1.0 (build 9999, commit deadbeef1)"))
        self.assertEqual(rc, 2)
        self.assertIn("not LLAMA_CPP.lock", err)

    def test_allow_unpinned_gets_past_the_pin(self):
        rc, err = self.llm(fake_binary(self.root, "version: 1.0 (build 9999, commit deadbeef1)"),
                           extra=("--allow-unpinned",), record=False)
        self.assertEqual(rc, 2)
        self.assertIn("m.gguf is not a file", err)

    def test_build_record_required(self):
        self.gguf.write_bytes(b"gguf")
        rc, err = self.llm(fake_binary(self.root, PINNED_VERSION), record=False)
        self.assertEqual(rc, 2)
        self.assertIn("--build-record", err)

    def test_build_record_mismatch_refused_unless_allow_unpinned(self):
        bad = self.record(quant_type="F16")
        rc, err = self.llm(fake_binary(self.root, PINNED_VERSION), record=bad)
        self.assertEqual(rc, 2)
        self.assertIn("quant type 'F16' is not Q8_0", err)
        tok = tiny_lm.tokenizer_for(["x"])
        with mock.patch.object(LT, "load_tokenizer", return_value=tok), \
                mock.patch.object(LT, "llm_prompts", side_effect=LT.Refused("reached the prompts")):
            rc, err = self.llm(fake_binary(self.root, PINNED_VERSION), record=bad, extra=("--allow-unpinned",))
        self.assertIn("reached the prompts", err)

    def test_gguf_rehashed_after_it_was_served(self):  # review 68 L3: the served file is the hashed file
        gguf = self.gguf
        record = self.record()

        class FakeServer:
            def __init__(self, argv, port, log):
                self.argv = argv

            def wait_healthy(self):
                pass

            def stop(self):
                gguf.write_bytes(b"swapped while served")
                return {"peak_rss_bytes": 1}

            def kill(self):
                pass

        class FakeConn_:
            def __init__(self, port):
                pass

            def request(self, *a):
                return 200, {}

            def close(self):
                pass
        tok = tiny_lm.tokenizer_for(["x"])
        mem = {"peak_rss_bytes": 1}
        with mock.patch.object(LT, "load_tokenizer", return_value=tok), \
                mock.patch.object(LT, "llm_prompts", return_value=[("x", [1])]), \
                mock.patch.object(LT, "check_server_tokens", return_value=1), \
                mock.patch.object(LT, "run_child", return_value=({"rows": [], "predictions": []}, mem)), \
                mock.patch.object(LT, "Server", FakeServer), mock.patch.object(LT, "ServerConn", FakeConn_):
            rc, err = self.llm(fake_binary(self.root, PINNED_VERSION), record=record)
        self.assertEqual(rc, 2)
        self.assertIn("changed while it was served", err)

    def test_val_shots_refused(self):
        rc, err = self.llm(fake_binary(self.root, PINNED_VERSION), extra=("--shots", "4", "--shots-train", self.val))
        self.assertEqual(rc, 2)
        self.assertIn("not <split>/tier1/train.jsonl", err)

    def test_shot_among_the_items_refused(self):
        rc, err = self.llm(fake_binary(self.root, PINNED_VERSION), items=self.train, warmup=self.val,
                           extra=("--shots", "4", "--shots-train", self.train))
        self.assertEqual(rc, 2)
        self.assertIn("val item ids", err)

    def test_given_ctx_too_small_refused(self):
        tok = tiny_lm.tokenizer_for([r["rendering"] for r in TC.read_lines(self.val) + TC.read_lines(self.train)])
        with mock.patch.object(LT, "load_tokenizer", return_value=tok):
            rc, err = self.llm(fake_binary(self.root, PINNED_VERSION), extra=("--ctx", "16"))
        self.assertEqual(rc, 2)
        self.assertIn("does not fit the longest prompt", err)

    def test_ctx_margin_holds_the_separator_and_the_decision_token(self):  # review 72 L-3 (L49b): the boundary
        tok = tiny_lm.tokenizer_for([r["rendering"] for r in TC.read_lines(self.val) + TC.read_lines(self.train)])
        cap = 64
        sp = LT.ReasoningServerPost(tok, None, True, cap)
        recs = TC.read_lines(self.train)[:LT.WARMUP] + TC.read_lines(self.val)
        n = max(len(ids) for _, ids in LT.llm_prompts(LT.llm_backend(sp.post, "m", None), sp, recs))
        need = n + cap + len(sp.sep_ids) + 1  # prompt + reasoning + separator + the decision position
        for ctx, fits in ((need, False), (need + 1, True)):  # check_ctx adds its own predicted token
            with mock.patch.object(LT, "load_tokenizer", return_value=tok), \
                    mock.patch.object(LT, "run_child", side_effect=LT.Refused("past the context check")):
                rc, err = self.llm(fake_binary(self.root, PINNED_VERSION), out=f"o{ctx}",
                                   extra=("--reading", "after-reasoning", "--reasoning-cap", str(cap),
                                          "--ctx", str(ctx)))
            self.assertEqual(rc, 2)
            self.assertIn("past the context check" if fits else "does not fit the longest prompt", err)

    def test_ctx_must_hold_the_reasoning_and_the_decision(self):  # review 70 L49: refused before the server starts
        tok = tiny_lm.tokenizer_for([r["rendering"] for r in TC.read_lines(self.val) + TC.read_lines(self.train)])
        with mock.patch.object(LT, "load_tokenizer", return_value=tok), \
                mock.patch.object(LT, "run_child", side_effect=AssertionError("the run went past the context check")):
            rc, err = self.llm(fake_binary(self.root, PINNED_VERSION),
                               extra=("--reading", "after-reasoning", "--reasoning-cap", "4090"))
        self.assertEqual(rc, 2)
        self.assertIn("does not fit the longest prompt", err)


class ChildChannel(Tmp):
    """The child protocol: payload on stdin, result on --result-fd (stdout is never read)."""

    def fake_python(self, body: str) -> str:
        p = self.root / "fake-python"
        p.write_text("#!/bin/sh\n" + body)
        p.chmod(0o755)
        return str(p)

    def test_stdout_noise_does_not_reach_the_result(self):
        res = '{"self_peak": {"ru_maxrss_bytes": 1, "vmhwm_bytes": null}, "rows": []}'
        fake = self.fake_python("echo 'native noise on stdout'\ncat > /dev/null\n"
                                f"printf '%s' '{res}' >&\"$5\"\n")  # $5: the --result-fd number
        with mock.patch.object(LT.sys, "executable", fake):
            out, mem = LT.run_child("classical-baseline", {"x": 1})
        self.assertEqual(out["rows"], [])

    def test_a_child_that_dies_early_is_refused(self):
        fake = self.fake_python("exit 3\n")
        big = {"blob": "x" * (4 << 20)}  # far beyond the pipe buffer: writing it to a dead child breaks the pipe
        with mock.patch.object(LT.sys, "executable", fake):
            with self.assertRaisesRegex(LT.Refused, "exited 3"):
                LT.run_child("classical-baseline", big)

    def test_a_child_with_no_result_is_refused(self):
        fake = self.fake_python("cat > /dev/null\nexit 0\n")
        with mock.patch.object(LT.sys, "executable", fake):
            with self.assertRaisesRegex(LT.Refused, "returned no valid result"):
                LT.run_child("classical-baseline", {"x": 1})

    @unittest.skipUnless(TRAIN_STACK, tiny_lm.SKIP_REASON)
    def test_llm_baseline_imports_the_client_stack(self):
        train, val = toy_split(self.root, n_val=4, n_val_scen=2)
        pl = {"items": val, "items_sha256": LT.file_sha256(val), "ids": [], "warmup": train,
              "warmup_sha256": LT.file_sha256(train), "warmup_ids": [], "real_set_run": False}
        _, mem = LT.run_child("llm-baseline", pl)
        self.assertTrue({"prompting", "rollout", "tier1_llm", "transformers", "tokenizers", "jinja2"}
                        <= set(mem["modules"]), mem["modules"])
        self.assertFalse(mem["torch_loaded"])
        self.assertNotIn("classical", mem["modules"])  # the client stack does not load scikit-learn's arm


class EdgeProcesses(unittest.TestCase):
    def test_popen_kwargs(self):
        self.assertEqual(LT.edge_popen_kwargs("darwin"), {"start_new_session": True})
        kw = LT.edge_popen_kwargs("linux")
        self.assertTrue(kw["start_new_session"])
        self.assertIs(kw["preexec_fn"], LT._linux_pdeathsig)

    @unittest.skipUnless(sys.platform.startswith("linux"), "PR_SET_PDEATHSIG is Linux-only")
    def test_pdeathsig_kills_the_server_when_the_harness_is_sigkilled(self):
        code = ("import subprocess, sys, time; sys.path.insert(0, %r); import latency as LT; "
                "p = subprocess.Popen(['sleep', '60'], **LT.edge_popen_kwargs()); print(p.pid, flush=True); "
                "time.sleep(60)" % str(HERE))
        h = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, text=True)
        pid = int(h.stdout.readline())
        self.assertTrue(pid_alive(pid))
        h.kill()
        h.wait()
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline and pid_alive(pid):
            time.sleep(0.05)
        self.assertFalse(pid_alive(pid))


# --- build_gguf guards ---------------------------------------------------------------------------

class BuildGuards(Tmp):
    def ckpt(self):
        d = self.root / "ckpt"
        d.mkdir()
        (d / "config.json").write_text("{}")
        return d

    def git_repo(self):
        r = self.root / "lc"
        r.mkdir()
        for args in (["init", "-q"], ["-c", "user.email=t@t", "-c", "user.name=t", "commit", "-q", "--allow-empty",
                                      "-m", "x"]):
            subprocess.run(["git", "-C", str(r), *args], check=True)
        return r

    def test_head_not_the_pin_refused(self):
        with self.assertRaisesRegex(BG.Refused, "not LLAMA_CPP.lock"):
            BG.build(str(self.ckpt()), str(self.git_repo()), sys.executable, str(self.root / "out"))
        self.assertFalse((self.root / "out").exists())

    def test_existing_out_refused(self):
        (self.root / "out").mkdir()
        with self.assertRaisesRegex(BG.Refused, "exists"):
            BG.build(str(self.ckpt()), str(self.root), sys.executable, str(self.root / "out"))

    def test_missing_converter_dependency_refused(self):
        with self.assertRaisesRegex(BG.Refused, "lacks the converter's dependencies"):
            with mock.patch.object(BG, "CONVERTER_DEPS", ("numpy", "surely_not_a_module_p03")):
                BG.check_python(sys.executable)

    def test_pip_freeze_failure_refused(self):
        py = self.root / "py"
        py.write_text(f'#!/bin/sh\nif [ "$1" = "-c" ]; then exec "{sys.executable}" "$@"; fi\nexit 3\n')
        py.chmod(0o755)
        with mock.patch.object(BG, "CONVERTER_DEPS", ("json",)):
            with self.assertRaisesRegex(BG.Refused, "pip freeze` failed"):
                BG.check_python(str(py))

    def test_quantize_version_must_name_the_pin(self):
        lock = BG.read_lock()
        self.assertTrue(BG.quantize_version("version: 1.2.0-dev (build 13761, commit e87e6459b)\nx", lock))
        with self.assertRaisesRegex(BG.Refused, "not LLAMA_CPP.lock's commit"):
            BG.quantize_version("version: 1.0 (build 1, commit 0123abcd)\n", lock)
        with self.assertRaisesRegex(BG.Refused, "no version line"):
            BG.quantize_version("nothing\n", lock)

    def test_tokenizer_from_staging(self):
        ck, src = self.ckpt(), self.root / "snap"
        (ck / "model.safetensors").write_bytes(b"weights")
        (ck / "tokenizer_config.json").write_text('{"extra_special_tokens": []}')
        (ck / "chat_template.jinja").write_text("finetune template")
        src.mkdir()
        (src / "tokenizer.json").write_text('{"t": 1}')
        (src / "tokenizer_config.json").write_text('{"ok": true}')
        (src / "model.safetensors").write_bytes(b"other weights")  # not a tokenizer file: never copied
        stage = self.root / "stage"
        stage.mkdir()
        staged = BG.stage_checkpoint(ck, src, stage)
        self.assertEqual(sorted(p.name for p in staged.iterdir()),
                         ["config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json"])
        self.assertEqual((staged / "model.safetensors").read_bytes(), b"weights")
        self.assertTrue((staged / "model.safetensors").is_symlink())
        self.assertEqual((staged / "tokenizer_config.json").read_text(), '{"ok": true}')
        self.assertEqual(BG.tokenizer_files(staged), BG.tokenizer_files(src))
        with self.assertRaisesRegex(BG.Refused, "holds none of"):
            BG.stage_checkpoint(ck, self.root / "lc-missing", stage)

    def test_pinned_snapshot_rule(self):
        revs = BG.student_revisions()
        self.assertIn(QWEN_REV, revs)
        self.assertTrue(BG.is_pinned_snapshot(Path("/c/models--Qwen--Qwen3-0.6B/snapshots") / QWEN_REV, revs))
        self.assertFalse(BG.is_pinned_snapshot(Path("/c/snapshots") / ("0" * 40), revs))
        self.assertFalse(BG.is_pinned_snapshot(Path("/c/other") / QWEN_REV, revs))
        # the right revision under another repository's directory is not pinned
        self.assertFalse(BG.is_pinned_snapshot(Path("/c/models--Qwen--Qwen3-1.7B/snapshots") / QWEN_REV, revs))
        self.assertFalse(BG.is_pinned_snapshot(Path("/c/models--Other--Qwen3-0.6B/snapshots") / QWEN_REV, revs))

    def merged_ckpt(self, **over):
        d = self.ckpt()
        (d / "model.safetensors").write_bytes(b"merged weights")
        (d / "tokenizer.json").write_text("{}")  # tokenizer files are not part of the merge record
        rec = {"training": {"run_id": "sft-t1-s0", "manifest_sha256": "1" * 64, "adapter_sha256": "2" * 64},
               "base": {"repo": QWEN_REPO, "revision": QWEN_REV},
               "files": {n: h for n, h in BG.checkpoint_hashes(d).items() if n != "tokenizer.json"},
               "check": WEIGHT_CHECK_RECORD, "confirmatory": True, "not_confirmatory_because": []}
        rec.update(over)
        (d / "merge.json").write_bytes(BG.merge_canonical(rec))
        return d, rec

    def test_provenance_merged(self):
        d, rec = self.merged_ckpt()
        p = BG.provenance(d, BG.checkpoint_hashes(d), BG.student_revisions())
        self.assertEqual((p["kind"], p["confirmatory"], p["merge"]), ("merged", True, rec))
        self.assertEqual(p["merge_json_sha256"], LT.file_sha256(d / "merge.json"))

    def test_provenance_merged_needs_the_weight_check_record(self):  # P-03d review r2 L9
        pins = BG.student_revisions()
        bad = [None, {}, {"weights": None}, {"weights": {"rule": WEIGHT_CHECK_RECORD["weights"]["rule"]}},
               {"weights": {**WEIGHT_CHECK_RECORD["weights"], "modules_checked": 0}},
               {"weights": {**WEIGHT_CHECK_RECORD["weights"], "modules_checked": True}},
               {"weights": {**WEIGHT_CHECK_RECORD["weights"], "rule": "logits only"}}]
        for check in bad:
            with self.subTest(check=check):
                d, rec = self.merged_ckpt(check=check)
                if check is None:
                    rec.pop("check")
                    (d / "merge.json").write_bytes(BG.merge_canonical(rec))
                p = BG.provenance(d, BG.checkpoint_hashes(d), pins)
                self.assertEqual((p["kind"], p["confirmatory"], p["not_confirmatory_because"]),
                                 ("unverified", False, [BG.NO_WEIGHT_CHECK_WHY]))
                self.assertEqual(p["merge_json_sha256"], LT.file_sha256(d / "merge.json"))
                shutil.rmtree(d)

    def test_provenance_merged_files_must_match(self):
        d, _ = self.merged_ckpt()
        pins = BG.student_revisions()
        (d / "model.safetensors").write_bytes(b"other weights")
        with self.assertRaisesRegex(BG.Refused, "its files do not hash to merge.json's record: \\['model.safetensors'\\]"):
            BG.provenance(d, BG.checkpoint_hashes(d), pins)
        shutil.rmtree(d)
        d, _ = self.merged_ckpt()
        (d / "extra.safetensors").write_bytes(b"x")
        with self.assertRaisesRegex(BG.Refused, "extra.safetensors"):
            BG.provenance(d, BG.checkpoint_hashes(d), pins)

    def test_provenance_merge_record_guards(self):
        pins = BG.student_revisions()
        d, rec = self.merged_ckpt()
        (d / "merge.json").write_text(json.dumps(rec))  # not canonical
        with self.assertRaisesRegex(BG.Refused, "not the canonical JSON"):
            BG.provenance(d, BG.checkpoint_hashes(d), pins)
        shutil.rmtree(d)
        d, _ = self.merged_ckpt(base={"repo": QWEN_REPO, "revision": "0" * 40})
        with self.assertRaisesRegex(BG.Refused, "is not a STUDY.lock student pin"):
            BG.provenance(d, BG.checkpoint_hashes(d), pins)
        shutil.rmtree(d)
        d, _ = self.merged_ckpt(training={"run_id": "x"})
        with self.assertRaisesRegex(BG.Refused, "lacks \\['training.manifest_sha256', 'training.adapter_sha256'\\]"):
            BG.provenance(d, BG.checkpoint_hashes(d), pins)
        shutil.rmtree(d)
        d, _ = self.merged_ckpt(confirmatory=False, not_confirmatory_because=["the base model was injected"])
        p = BG.provenance(d, BG.checkpoint_hashes(d), pins)
        self.assertFalse(p["confirmatory"])
        self.assertEqual(p["not_confirmatory_because"], ["the merge is not confirmatory: the base model was injected"])

    def pins_without(self, repo):
        """A copy of PINNED_SNAPSHOTS.json without ``repo``'s entry (the fail-closed path of a size with no entry)."""
        data = json.loads(BG.PINNED_SNAPSHOTS.read_text(encoding="utf-8"))
        out = self.root / f"pins-without-{repo.replace('/', '--')}.json"
        out.write_text(json.dumps({k: v for k, v in data.items() if not k.startswith(repo + "@")}), encoding="utf-8")
        return out

    def fake_snapshot(self, repo=QWEN_REPO, rev=QWEN_REV, weights=b"arbitrary weights"):
        snap = self.root / ("models--" + repo.replace("/", "--")) / "snapshots" / rev
        snap.mkdir(parents=True)
        (snap / "config.json").write_text("{}")
        (snap / "model.safetensors").write_bytes(weights)
        return snap

    def test_provenance_base_needs_the_pinned_files(self):  # review 68 M6 / probe P5
        pins = BG.student_revisions()
        snap = self.fake_snapshot()
        with self.assertRaisesRegex(BG.Refused, "is shaped like the pinned snapshot Qwen/Qwen3-0.6B@c1899de2.* do not "
                                                "hash to PINNED_SNAPSHOTS.json's"):
            BG.provenance(snap, BG.checkpoint_hashes(snap), pins)
        rev17 = next(r for r, repos in pins.items() if "Qwen/Qwen3-1.7B" in repos)
        snap17 = self.fake_snapshot("Qwen/Qwen3-1.7B", rev17)
        with self.assertRaisesRegex(BG.Refused, "Qwen/Qwen3-1.7B@.* do not hash to PINNED_SNAPSHOTS.json's"):
            BG.provenance(snap17, BG.checkpoint_hashes(snap17), pins)  # pinned since P-03c
        with mock.patch.object(BG, "PINNED_SNAPSHOTS", self.pins_without("Qwen/Qwen3-1.7B")):  # no entry: path only
            p = BG.provenance(snap17, BG.checkpoint_hashes(snap17), pins)
        self.assertEqual((p["kind"], p["confirmatory"]), ("base", False))
        self.assertIn("has no file hashes for Qwen/Qwen3-1.7B", p["not_confirmatory_because"][0])
        d = self.ckpt()
        p = BG.provenance(d, BG.checkpoint_hashes(d), pins)
        self.assertEqual((p["kind"], p["confirmatory"], p["not_confirmatory_because"]),
                         ("unverified", False, [BG.UNVERIFIED_WHY]))

    def test_provenance_base_of_the_real_pinned_snapshot(self):
        if SNAPSHOT is None:
            self.skipTest("the cached Qwen3-0.6B snapshot (and transformers) are needed")
        p = BG.provenance(SNAPSHOT, BG.checkpoint_hashes(SNAPSHOT), BG.student_revisions())
        self.assertEqual((p["kind"], p["repo"], p["revision"], p["confirmatory"]), ("base", QWEN_REPO, QWEN_REV, True))
        self.assertIn("model.safetensors", p["pinned_files_checked"])

    def test_provenance_base_of_a_from_pretrained_cache(self):  # review 72 M-1: no LICENSE/README.md
        if SNAPSHOT is None:
            self.skipTest("the cached Qwen3-0.6B snapshot (and transformers) are needed")
        pins = BG.student_revisions()
        snap = self.root / "models--Qwen--Qwen3-0.6B" / "snapshots" / QWEN_REV
        snap.mkdir(parents=True)
        for n in ("config.json", "generation_config.json", "model.safetensors", "tokenizer.json",
                  "tokenizer_config.json", "vocab.json", "merges.txt"):
            (snap / n).symlink_to((SNAPSHOT / n).resolve())
        p = BG.provenance(snap, BG.checkpoint_hashes(snap), pins)
        self.assertEqual((p["kind"], p["confirmatory"], p["pinned_files_checked"]),
                         ("base", True, ["config.json", "generation_config.json", "model.safetensors"]))
        (snap / "model-00002-of-00002.safetensors").write_bytes(b"extra shard")
        with self.assertRaisesRegex(BG.Refused, "model-00002-of-00002.safetensors"):
            BG.provenance(snap, BG.checkpoint_hashes(snap), pins)
        (snap / "model-00002-of-00002.safetensors").unlink()
        (snap / "generation_config.json").unlink()
        with self.assertRaisesRegex(BG.Refused, "generation_config.json"):
            BG.provenance(snap, BG.checkpoint_hashes(snap), pins)

    def test_malformed_merge_json_refused_not_a_traceback(self):  # probe P8
        d = self.ckpt()
        rec = {"training": "x", "base": {"repo": "a/b", "revision": "0" * 40}, "files": {"config.json": "0"}}
        (d / "merge.json").write_bytes(BG.merge_canonical(rec))
        with self.assertRaisesRegex(BG.Refused, "lacks \\['training.run_id'"):
            BG.provenance(d, BG.checkpoint_hashes(d), BG.student_revisions())
        (d / "merge.json").write_text("[]")
        with self.assertRaisesRegex(BG.Refused, "not the canonical JSON"):
            BG.provenance(d, BG.checkpoint_hashes(d), BG.student_revisions())
        err = io.StringIO()
        with contextlib.redirect_stderr(err), mock.patch.object(BG, "build", side_effect=OSError("gone")):
            self.assertEqual(BG.main(["--checkpoint", "c", "--llama-cpp", "l", "--python", "p", "--out", "o"]), 2)
        self.assertIn("build_gguf: OSError: gone", err.getvalue())

    def test_tokenizer_pin_rule(self):  # review 68 L4 and M6 (content, not path)
        pins = BG.student_revisions()
        tok = {"tokenizer.json": "0" * 64}
        self.assertEqual(BG.tokenizer_pin(self.root, tok, None, pins),
                         (False, "the tokenizer files are not from a STUDY.lock student's Hub snapshot"))
        snap = Path("/c/models--Qwen--Qwen3-0.6B/snapshots") / QWEN_REV
        ok, why = BG.tokenizer_pin(snap, tok, ("Qwen/Qwen3-1.7B", "1" * 40), pins)
        self.assertFalse(ok)
        self.assertIn("is not the checkpoint's base Qwen/Qwen3-1.7B", why)
        ok, why = BG.tokenizer_pin(snap, tok, (QWEN_REPO, QWEN_REV), pins)
        self.assertFalse(ok)
        self.assertIn("do not hash to the pinned snapshot's files", why)
        good = {n: h for n, h in BG.pinned_files(QWEN_REPO, QWEN_REV).items() if n in BG.TOKENIZER_FILES}
        self.assertEqual(BG.tokenizer_pin(snap, good, (QWEN_REPO, QWEN_REV), pins), (True, None))
        self.assertEqual(BG.tokenizer_pin(snap, good, None, pins), (True, None))
        rev17 = next(r for r, repos in pins.items() if "Qwen/Qwen3-1.7B" in repos)
        snap17 = Path("/c/models--Qwen--Qwen3-1.7B/snapshots") / rev17
        ok, why = BG.tokenizer_pin(snap17, tok, None, pins)  # pinned since P-03c: wrong hashes refuse
        self.assertFalse(ok)
        self.assertIn("do not hash to the pinned snapshot's files", why)
        with mock.patch.object(BG, "PINNED_SNAPSHOTS", self.pins_without("Qwen/Qwen3-1.7B")):
            ok, why = BG.tokenizer_pin(snap17, good, None, pins)
        self.assertFalse(ok)
        self.assertIn("has no file hashes", why)

    def mocked_build(self, ck, swap=None, lock_extra=None, tokenizer_from=None):
        """build() with the checkout, interpreter and both commands mocked: the 'converter' copies
        model.safetensors into the f16 file (after ``swap`` ran), the 'quantizer' copies f16 to Q8_0."""
        def fake_run(argv, log, env=None):
            log.write_text("version: 1 (commit %s)\n" % BG.read_lock()["commit"][:9])
            if "--outtype" in argv:
                if swap:
                    swap()
                Path(argv[argv.index("--outfile") + 1]).write_bytes((ck / "model.safetensors").read_bytes())
            else:
                Path(argv[2]).write_bytes(Path(argv[1]).read_bytes())
            return 0
        q = self.root / "quantize-bin"
        q.write_text("x")
        lock = {**BG.read_lock(), **(lock_extra or {})}
        real_lock = BG.read_lock
        with mock.patch.object(BG, "check_checkout", return_value=lock["commit"]), \
                mock.patch.object(BG, "check_python", return_value={"path": sys.executable}), \
                mock.patch.object(BG, "run_cmd", side_effect=fake_run), \
                mock.patch.object(BG, "read_lock", side_effect=lambda path=BG.LOCK: lock if path == BG.LOCK
                                  else real_lock(path)):
            return BG.build(str(ck), str(self.root), sys.executable, str(self.root / "out"), quantize=str(q),
                            tokenizer_from=tokenizer_from)

    def test_mocked_build_records_provenance_and_tokenizer_pin(self):
        d, rec = self.merged_ckpt()
        r = self.mocked_build(d)
        self.assertEqual((r["provenance"]["kind"], r["provenance"]["merge"]), ("merged", rec))
        self.assertFalse(r["tokenizer_pinned"])
        self.assertIn("not from a STUDY.lock student's Hub snapshot", r["tokenizer_not_pinned_because"])
        self.assertFalse(r["llama_quantize"]["sha256_pinned"])
        self.assertEqual(json.loads((self.root / "out" / "build.json").read_text()), r)

    def test_checkpoint_changed_during_conversion_refused(self):  # review 68 M5 (TOCTOU probe)
        d, _ = self.merged_ckpt()
        with self.assertRaisesRegex(BG.Refused, "checkpoint files changed while they were converted: "
                                                "\\['model.safetensors'\\]"):
            self.mocked_build(d, swap=lambda: (d / "model.safetensors").write_bytes(b"OTHER weights"))
        self.assertFalse((self.root / "out").exists())

    def test_quantize_binary_pinned_by_the_lock_when_it_carries_a_hash(self):  # review 68 L9
        d, _ = self.merged_ckpt()
        with self.assertRaisesRegex(BG.Refused, "not LLAMA_CPP.lock's llama_quantize_sha256"):
            self.mocked_build(d, lock_extra={"llama_quantize_sha256": "0" * 64})
        shutil.rmtree(self.root / "out", ignore_errors=True)
        q = self.root / "quantize-bin"
        q.write_text("x")
        r = self.mocked_build(d, lock_extra={"llama_quantize_sha256": LT.file_sha256(q)})
        self.assertTrue(r["llama_quantize"]["sha256_pinned"])

    @unittest.skipUnless(LLAMA_CPP_DIR, "LLAMA_CPP_DIR not set")
    def test_pinned_checkout_accepted(self):
        self.assertEqual(BG.check_checkout(Path(LLAMA_CPP_DIR), BG.read_lock()), BG.read_lock()["commit"])


# --- llama.cpp integration ---------------------------------------------------------------------------

def qwen_snapshot() -> Path | None:
    if not TRAIN_STACK:
        return None
    try:
        from huggingface_hub import try_to_load_from_cache
        p = try_to_load_from_cache(QWEN_REPO, "tokenizer.json", revision=QWEN_REV)
    except Exception:  # noqa: BLE001
        return None
    return Path(p).parent if isinstance(p, str) else None


SNAPSHOT = qwen_snapshot()
INTEGRATION = bool(LLAMA_CPP_DIR and LLAMA_CPP_PYTHON) and SNAPSHOT is not None
INTEGRATION_SKIP = ("needs LLAMA_CPP_DIR (llama.cpp at LLAMA_CPP.lock, built), LLAMA_CPP_PYTHON (the converter venv), "
                    "torch/transformers and the cached Qwen3-0.6B snapshot")
LETTERS_BOOST = (("A", 14.0), ("B", 13.5), ("C", 13.0), (" A", 12.0), (" B", 11.5), (" C", 11.0))


def tiny_qwen3_checkpoint(path: Path, peaked: bool = False) -> None:
    """The smallest Qwen3 checkpoint the converter takes: random weights, saved by this interpreter's transformers
    (its tokenizer_config.json is the one the converter venv cannot read; builds use --tokenizer-from the snapshot).
    ``peaked``: untied output whose letter tokens get logits of about 11-14 after the generation prompt, so the
    top 10 holds the option letters (for the f16 equivalence test)."""
    import torch
    from transformers import AutoTokenizer, Qwen3Config, Qwen3ForCausalLM
    import rollout as RO
    tok = AutoTokenizer.from_pretrained(str(SNAPSHOT), local_files_only=True)
    torch.manual_seed(0)
    cfg = Qwen3Config(vocab_size=len(tok), hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, head_dim=16, max_position_embeddings=4096,
                      eos_token_id=tok.eos_token_id, bos_token_id=None, tie_word_embeddings=not peaked)
    model = Qwen3ForCausalLM(cfg)
    if peaked:
        last = RO.context_ids(tok, [{"role": "user", "content": "x"}])[-1]  # the generation prompt's last token
        with torch.no_grad():
            model.model.embed_tokens.weight[last] = 0
            model.model.embed_tokens.weight[last, 0] = 10.0
            for text, logit in LETTERS_BOOST:
                ids = tok(text, add_special_tokens=False)["input_ids"]
                assert len(ids) == 1, text
                model.lm_head.weight[ids[0]] = 0
                model.lm_head.weight[ids[0], 0] = logit / 8.0  # RMS-normalised dim 0 is about sqrt(64) = 8
    model.save_pretrained(path)
    tok.save_pretrained(path)


WEIGHT_CHECK_RECORD = {"weights": {"rule": BG.WEIGHT_RULE_PREFIX + ", merged one layer at a time: ...",
                                  "modules_checked": 196}}


def write_merge_record(ckpt: Path, **over) -> dict:
    """A merge.json for ``ckpt`` in train/merge_adapter.py's shape (the checkpoint is random, not a real merge: the
    record is what build_gguf.py and latency.py check), confirmatory, base the pinned Qwen3-0.6B."""
    rec = {"training": {"run_id": "sft-t1-s0", "manifest_sha256": "1" * 64, "adapter_sha256": "2" * 64},
           "base": {"repo": QWEN_REPO, "revision": QWEN_REV},
           "files": {n: h for n, h in BG.checkpoint_hashes(ckpt).items() if n not in BG.TOKENIZER_FILES},
           "check": WEIGHT_CHECK_RECORD, "confirmatory": True, "not_confirmatory_because": []}
    rec.update(over)
    (ckpt / BG.MERGE_NAME).write_bytes(BG.merge_canonical(rec))
    return rec


def chain_checkpoint(path: Path, chain: dict) -> None:
    """A Qwen3 checkpoint whose greedy next token is a function of the current token (``chain``: id -> next id),
    saved with the pinned Qwen3-0.6B tokenizer (review 70's real-server probe): attention and MLP outputs zeroed,
    each chained token's embedding a unit vector the output layer maps to its successor."""
    import torch
    from transformers import AutoTokenizer, Qwen3Config, Qwen3ForCausalLM
    tok = AutoTokenizer.from_pretrained(str(SNAPSHOT), local_files_only=True)
    torch.manual_seed(0)
    cfg = Qwen3Config(vocab_size=len(tok), hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, head_dim=16, max_position_embeddings=4096,
                      eos_token_id=tok.eos_token_id, bos_token_id=None, tie_word_embeddings=False)
    m = Qwen3ForCausalLM(cfg)
    with torch.no_grad():
        for layer in m.model.layers:
            layer.self_attn.o_proj.weight.zero_()
            layer.mlp.down_proj.weight.zero_()
        m.model.norm.weight.fill_(1.0)
        m.lm_head.weight.zero_()
        m.model.embed_tokens.weight.mul_(0.01)
        for k, (a, b) in enumerate(chain.items()):
            m.model.embed_tokens.weight[a] = 0
            m.model.embed_tokens.weight[a, k] = 1.0
            m.lm_head.weight[b, k] = 2.0
    m.save_pretrained(path)
    tok.save_pretrained(path)


NL, SEP2, THINK_END_ID, IM_END = 198, 271, 151668, 151645  # Qwen3: "\n", "\n\n", </think>, <|im_end|>
CHAINS = {
    # after the generation prompt's "\n": "Hmm" " ok" </think>; after the separator "\n\n": "A"
    "ended": {NL: 80022, 80022: 5394, 5394: THINK_END_ID, SEP2: 32},
    # "Hmm" then the characters </think> as the plain tokens "</" "think" ">", then end of turn
    "textual": {NL: 80022, 80022: 522, 522: 26865, 26865: 29, 29: IM_END},
}


@unittest.skipUnless(INTEGRATION, INTEGRATION_SKIP)
class ReasoningOnTheRealServer(unittest.TestCase):
    """--reading after-reasoning against llama-server at the pin with deterministic checkpoints (review 70 N1, L51)."""

    def run_chain(self, name):
        root = Path(self._td.name) / name
        ck = root / "ck"
        chain_checkpoint(ck, CHAINS[name])
        write_merge_record(ck)
        BG.build(str(ck), LLAMA_CPP_DIR, LLAMA_CPP_PYTHON, str(root / "g"), tokenizer_from=str(SNAPSHOT))
        train, val = toy_split(root, n_val=4, n_val_scen=2)
        rc, err = run_main(["llm", "--gguf", str(root / "g" / "model-Q8_0.gguf"),
                            "--build-record", str(root / "g" / "build.json"), "--tokenizer", str(SNAPSHOT),
                            "--llama-server", str(Path(LLAMA_CPP_DIR) / "build" / "bin" / "llama-server"),
                            "--items", val, "--warmup-file", train, "--out", str(root / "o"), "--threads", "2",
                            "--reading", "after-reasoning", "--reasoning-cap", "16"])
        self.assertEqual(rc, 0, err)
        rows = [r for r in TC.read_lines(root / "o" / "latency.jsonl") if not r["warmup"]]
        return json.loads((root / "o" / "summary.json").read_text()), rows, TC.read_lines(root / "o" / "predictions.jsonl")

    def setUp(self):
        self._td = tempfile.TemporaryDirectory()

    def tearDown(self):
        self._td.cleanup()

    def test_ended_reasoning_reads_the_letter_after_the_separator(self):
        s, rows, preds = self.run_chain("ended")
        self.assertEqual(s["reasoning"]["n_calls_no_end"], 0)
        for row in rows:
            for c in row["server"]:
                self.assertEqual((c["reasoning_tokens"], c["reasoning_ended"], c["stop_type"]), (3, True, "word"))
                self.assertEqual(c["timings_read"]["prompt_n"], 2)  # the cache: only </think> and "\n\n" prefilled
        for p in preds:  # "A" after "\n\n" only: read at the scored position, the letter carries the mass
            self.assertGreater(p["option_mass"], 0.5)

    def test_plain_text_think_end_does_not_end_the_reasoning(self):
        s, rows, preds = self.run_chain("textual")
        self.assertEqual(s["reasoning"]["n_calls_no_end"], s["reasoning"]["n_calls"])
        for row in rows:
            for c in row["server"]:
                self.assertFalse(c["reasoning_ended"])
                self.assertEqual(c["stop_type"], "eos")  # continued past the text stop to the end of turn
                self.assertEqual([g["stop_type"] for g in c["generation_requests"]], ["word", "eos"])
                self.assertEqual(c["reasoning_tokens"], 5)
                self.assertIsNone(c["timings_read"])
        self.assertTrue(all(p["option_mass"] <= 1e-6 for p in preds))


@unittest.skipUnless(INTEGRATION, INTEGRATION_SKIP)
class LlamaCppIntegration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._td = tempfile.TemporaryDirectory()
        cls.root = Path(cls._td.name)
        cls.ckpt = cls.root / "ckpt"
        tiny_qwen3_checkpoint(cls.ckpt)
        cls.merge = write_merge_record(cls.ckpt)
        cls.build = BG.build(str(cls.ckpt), LLAMA_CPP_DIR, LLAMA_CPP_PYTHON, str(cls.root / "gguf"),
                             tokenizer_from=str(SNAPSHOT))
        cls.gguf = cls.root / "gguf" / "model-Q8_0.gguf"
        cls.record = cls.root / "gguf" / "build.json"
        cls.server = str(Path(LLAMA_CPP_DIR) / "build" / "bin" / "llama-server")
        cls.train, cls.val = toy_split(cls.root, n_val=6, n_val_scen=2)

    @classmethod
    def tearDownClass(cls):
        cls._td.cleanup()

    def argv(self, out, extra=()):
        return ["llm", "--gguf", str(self.gguf), "--build-record", str(self.record), "--tokenizer", str(SNAPSHOT),
                "--llama-server", self.server, "--items", self.val, "--warmup-file", self.train,
                "--out", str(self.root / out), "--threads", "2", *extra]

    def llm(self, out, extra=()):
        return run_main(self.argv(out, extra))

    def test_build_record(self):
        b = json.loads(self.record.read_text())
        self.assertEqual(b["llama_cpp_head"], LT.read_flat_lock()["commit"])
        self.assertEqual(b["quant_type"], "Q8_0")
        self.assertEqual(b["outputs"]["q8_0"]["sha256"], LT.file_sha256(self.gguf))
        self.assertIn("model.safetensors", b["checkpoint_sha256"])
        self.assertEqual(b["commands"]["quantize"]["argv"][-1], "Q8_0")
        self.assertIn("commit e87e6459b", b["llama_quantize"]["version"])
        self.assertRegex(b["converter_python"]["pip_freeze_sha256"], r"^[0-9a-f]{64}$")
        self.assertEqual(b["tokenizer_from"], str(SNAPSHOT))
        self.assertTrue(b["tokenizer_pinned"])
        self.assertEqual(b["tokenizer_files"], LT.tokenizer_files(SNAPSHOT))
        self.assertEqual((b["provenance"]["kind"], b["provenance"]["merge"]), ("merged", self.merge))
        self.assertEqual(b["provenance"]["merge_json_sha256"], LT.file_sha256(self.ckpt / "merge.json"))

    def test_the_train_venv_tokenizer_files_do_not_convert(self):
        """Why --tokenizer-from exists: the checkpoint as saved here does not convert."""
        with self.assertRaisesRegex(BG.Refused, "convert_hf_to_gguf.py exited"):
            BG.build(str(self.ckpt), LLAMA_CPP_DIR, LLAMA_CPP_PYTHON, str(self.root / "gguf-own"))

    def test_end_to_end_twice_deterministic(self):
        rc, err = self.llm("r1")
        self.assertEqual(rc, 0, err)
        rc, err = self.llm("r2")
        self.assertEqual(rc, 0, err)
        o1, o2 = self.root / "r1", self.root / "r2"
        self.assertEqual((o1 / "predictions.jsonl").read_bytes(), (o2 / "predictions.jsonl").read_bytes())
        s = json.loads((o1 / "summary.json").read_text())
        self.assertEqual(s["latency"]["n"], 6)
        self.assertTrue(s["confirmatory"], s["confirmatory_reasons"])
        ac = s["arm_config"]
        self.assertTrue(ac["cache_prompt"])
        self.assertEqual(ac["gguf_sha256"], LT.file_sha256(self.gguf))
        self.assertEqual(ac["build_record"]["problems"], [])
        self.assertEqual(LT._canon_sha(ac["build_record"]["record"]), LT.file_sha256(self.record))
        self.assertTrue(ac["props"]["build_info"].startswith("b13761-e87e6459b"))
        self.assertEqual(ac["props"]["total_slots"], 1)
        argv = ac["server_argv"]
        self.assertEqual(argv[argv.index("--cache-ram") + 1], "0")
        self.assertEqual(argv[argv.index("--parallel") + 1], "1")
        self.assertEqual(ac["ctx"], 4096)
        self.assertGreater(ac["prompts_tokenize_checked"], 6)
        mem = s["memory"]
        srv, cli, base = (mem["processes"][k] for k in ("server", "client", "client_baseline"))
        self.assertEqual(srv["exit_code"], 0)  # the server was stopped by SIGTERM and exited cleanly
        self.assertEqual(mem["primary"], "decision_path_peak_rss")
        self.assertEqual(mem["decision_path_peak_rss_bytes"], srv["peak_rss_bytes"] + cli["peak_rss_bytes"])
        self.assertEqual(mem["increment_bytes"],
                         srv["peak_rss_bytes"] + cli["peak_rss_bytes"] - base["peak_rss_bytes"])
        self.assertFalse(cli["torch_loaded"])
        self.assertTrue({"prompting", "rollout", "tier1_llm", "transformers", "tokenizers", "jinja2"}
                        <= set(base["modules"]))
        self.assertFalse(base["torch_loaded"])
        rows = TC.read_lines(o1 / "latency.jsonl")
        self.assertEqual(len(rows), 9)
        measured = [r for r in rows if not r["warmup"]]
        for r, rec in zip(measured, TC.read_lines(self.val)):
            self.assertEqual(r["item_id"], rec["id"])
            self.assertEqual(r["n_calls"], 2 if rec["undirected"] else 1)
            self.assertEqual(len(r["server"]), r["n_calls"])
            server_ms = sum(c["timings"]["prompt_ms"] + c["timings"]["predicted_ms"] for c in r["server"])
            self.assertGreaterEqual(r["latency_ms"], server_ms)  # the server calls are inside the span
        m = json.loads((o1 / "manifest.json").read_text())
        hs = json.loads((o1 / "harness_summary.json").read_text())
        self.assertEqual(hs["groups"][0]["n"], 6)
        self.assertEqual(m["harness_summary"]["sha256"], LT.file_sha256(o1 / "harness_summary.json"))
        self.assertTrue((o1 / "server.log").stat().st_size > 0)

    def test_after_reasoning_reading_on_the_real_server(self):
        """--reading after-reasoning against llama-server at the pin: the generation request is accepted (stop at
        </think> as a preserved token, return_tokens), every call is recorded with its reasoning, and the span covers
        it. The random checkpoint rarely closes its reasoning within the cap, so most calls end at the cap or end of
        turn (no letter mass, counted)."""
        rc, err = self.llm("rr", extra=("--reading", "after-reasoning", "--reasoning-cap", "8"))
        self.assertEqual(rc, 0, err)
        s = json.loads((self.root / "rr" / "summary.json").read_text())
        ac = s["arm_config"]
        self.assertEqual((ac["reading"], ac["reasoning_cap"]), ("after-reasoning", 8))
        self.assertEqual(ac["separator"]["think_end_id"], LT.load_tokenizer(str(SNAPSHOT)).convert_tokens_to_ids("</think>"))
        r = s["reasoning"]
        self.assertGreaterEqual(r["n_calls"], 6)
        self.assertLessEqual(r["max_tokens"], 8)
        rows = [x for x in TC.read_lines(self.root / "rr" / "latency.jsonl") if not x["warmup"]]
        for row in rows:
            for c in row["server"]:
                self.assertIn(c["stop_type"], ("word", "limit", "eos"))
                self.assertEqual(c["reasoning_ended"], c["stop_type"] == "word")
                gen_ms = c["timings"]["prompt_ms"] + c["timings"]["predicted_ms"]
                self.assertGreaterEqual(row["latency_ms"], gen_ms)

    def test_4shot_and_cache_off(self):
        rc, err = self.llm("r4", extra=("--shots", "4", "--shots-train", self.train, "--cache-prompt", "off"))
        self.assertEqual(rc, 0, err)
        s = json.loads((self.root / "r4" / "summary.json").read_text())
        self.assertEqual(len(s["arm_config"]["shot_ids"]), 4)
        self.assertFalse(s["arm_config"]["cache_prompt"])
        self.assertFalse(s["confirmatory"])
        self.assertIn("--cache-prompt off", s["confirmatory_reasons"])
        rows = TC.read_lines(self.root / "r4" / "latency.jsonl")
        self.assertTrue(all(c["timings"]["cache_n"] == 0 for r in rows for c in r["server"]))

    def test_gpu_layers_ctx_and_tegrastats(self):
        """--ngl 99 (Metal here) with a non-default --ctx and no tegrastats: not confirmatory, both reasons; with a
        fake tegrastats (canned RAM lines), the primary memory figure is its peak minus its first sample."""
        rc, err = self.llm("rg", extra=("--ngl", "99", "--ctx", "2048"))
        self.assertEqual(rc, 0, err)
        s = json.loads((self.root / "rg" / "summary.json").read_text())
        self.assertFalse(s["confirmatory"])
        self.assertTrue(any("--ctx 2048" in r for r in s["confirmatory_reasons"]))
        self.assertTrue(any("without --tegrastats" in r for r in s["confirmatory_reasons"]))
        self.assertEqual(s["memory"]["primary"], "decision_path_peak_rss")
        fake = fake_tegrastats(self.root)
        for out, ngl in (("rt2", "99"), ("rt3", "0")):  # with --tegrastats the delta is primary on CPU too
            rc, err = self.llm(out, extra=("--ngl", ngl, "--tegrastats", fake))
            self.assertEqual(rc, 0, err)
            s = json.loads((self.root / out / "summary.json").read_text())
            self.assertTrue(s["confirmatory"], s["confirmatory_reasons"])
            self.assertEqual(s["memory"]["primary"], "tegrastats_peak_minus_baseline")
            self.assertEqual(s["memory"]["primary_bytes"], 600 * 2**20)
            self.assertIn("server", s["memory"]["processes"])

    def test_tokenizer_not_the_builds_refused(self):
        tok = self.root / "tok-other"
        shutil.copytree(SNAPSHOT, tok, ignore=shutil.ignore_patterns("*.safetensors"))
        (tok / "chat_template.jinja").write_text("{{ messages }}")
        argv = self.argv("rt")
        argv[argv.index("--tokenizer") + 1] = str(tok)
        rc, err = run_main(argv)
        self.assertEqual(rc, 2)
        self.assertIn("--tokenizer files differ", err)

    def test_server_killed_when_the_run_fails(self):
        started = []
        real_server, real_child = LT.Server, LT.run_child

        class Spy(real_server):
            def __init__(self, *a, **k):
                super().__init__(*a, **k)
                started.append(self.proc.pid)

        def child(kind, payload):
            if kind == "llm":
                raise LT.Refused("injected failure after the server is healthy")
            return real_child(kind, payload)
        with mock.patch.object(LT, "Server", Spy), mock.patch.object(LT, "run_child", child):
            rc, err = self.llm("rf")
        self.assertEqual(rc, 2)
        self.assertIn("injected failure", err)
        self.assertEqual(len(started), 1)
        self.assertFalse(pid_alive(started[0]))

    def test_terminated_harness_leaves_no_server(self):
        env = dict(os.environ, HF_HUB_OFFLINE="1")
        h = subprocess.Popen([sys.executable, str(HERE / "latency.py"), *self.argv("rk")], env=env,
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

        def servers():
            out = subprocess.run(["pgrep", "-f", str(self.gguf)], capture_output=True, text=True).stdout.split()
            return [int(p) for p in out if int(p) != h.pid]
        deadline, seen = time.monotonic() + 120, []
        while time.monotonic() < deadline and not seen and h.poll() is None:
            seen = servers()
            time.sleep(0.05)
        self.assertTrue(seen, "the harness never started llama-server")
        h.send_signal(signal.SIGTERM)
        self.assertEqual(h.wait(60), 128 + signal.SIGTERM)
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline and any(pid_alive(p) for p in seen):
            time.sleep(0.1)
        self.assertFalse(any(pid_alive(p) for p in seen), f"llama-server {seen} outlived the harness")


@unittest.skipUnless(INTEGRATION, INTEGRATION_SKIP)
class F16Equivalence(unittest.TestCase):
    """The llama-server path and ``prompting.LocalModel`` (HF, fp32) give the same letter probabilities on the same
    checkpoint (f16 GGUF, so only f16 rounding separates them) and the same items. Tolerance: 2e-3 absolute on
    every normalised letter probability and on the option mass."""
    TOL = 2e-3

    def test_letter_probabilities_agree(self):
        import prompting as PR
        from transformers import AutoModelForCausalLM, AutoTokenizer
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ckpt = root / "ckpt"
            tiny_qwen3_checkpoint(ckpt, peaked=True)
            BG.build(str(ckpt), LLAMA_CPP_DIR, LLAMA_CPP_PYTHON, str(root / "gguf"), tokenizer_from=str(SNAPSHOT),
                     outtype="f16")
            gguf = root / "gguf" / "model-f16.gguf"
            tok = AutoTokenizer.from_pretrained(str(SNAPSHOT), local_files_only=True)
            model = AutoModelForCausalLM.from_pretrained(str(ckpt), dtype="float32")
            recs = rendered_records(6, ["toy-eq"], seed=5)
            port = LT.free_port()
            srv = LT.Server(LT.server_argv(str(Path(LLAMA_CPP_DIR) / "build" / "bin" / "llama-server"), str(gguf),
                                           port, 4096, 2, 0), port, root / "server.log")
            try:
                srv.wait_healthy()
                conn = LT.ServerConn(port)
                server_be = LT.llm_backend(LT.ServerPost(tok, conn, True).post, "m", None)
                local_be = LT.llm_backend(PR.LocalModel(model, tok).post, "m", None)
                n_letter_mass = 0
                for r in recs:
                    a, b = server_be.decide(r), local_be.decide(r)
                    self.assertAlmostEqual(a["option_mass"], b["option_mass"], delta=self.TOL)
                    n_letter_mass += b["option_mass"] > 0.5
                    for k in b["actions"]:
                        self.assertAlmostEqual(a["actions"][k], b["actions"][k], delta=self.TOL, msg=(r["id"], k))
                    if "orientation" in b:
                        for k in b["orientation"]:
                            self.assertAlmostEqual(a["orientation"][k], b["orientation"][k], delta=self.TOL)
                conn.close()
                self.assertEqual(n_letter_mass, len(recs))  # the letters are in the top 10: a non-trivial comparison
            finally:
                srv.kill()


# --- Task 2.2 results file (P-07b) ---------------------------------------------------------

HOSTS = {"rpi4": {"node": "pi", "machine": "aarch64", "cpu": "Cortex-A72", "dt": "Raspberry Pi 4 Model B Rev 1.4",
                  "mem": 8 * 10 ** 9},
         "jetson_8gb": {"node": "orin", "machine": "aarch64", "cpu": "ARMv8 Processor rev 1 (v8l)",
                        "dt": "NVIDIA Jetson Orin Nano Developer Kit", "mem": 7 * 2 ** 30 + 2 ** 29}}
GBT_RUN = {"run_id": "lgbm-evidence-temperature-seed0", "manifest_sha256": "a" * 64}


class Task22Ratios(Tmp):
    """``latency.py ratios`` on result directories written the way ``run`` writes them (summary = manifest config,
    latency.jsonl bound by its sha256), bound to an analysis manifest's selected configurations."""

    def setUp(self):
        super().setUp()
        self.items = self.root / "real" / "candidates.jsonl"
        self.items.parent.mkdir(parents=True)
        self.items.write_text('{"id": "x"}\n')
        self.hosts = {m: dict(h) for m, h in HOSTS.items()}
        self.analysis = self.analysis_manifest()

    def analysis_manifest(self, edit=None, name="a", spec_edit=None, run_edit=None):
        """(analysis manifest, inputs spec): the selected configurations bound to run manifests on disk (tier-1 GBT,
        SFT and zero-shot, a tier-2 GRPO), the spec naming their tiers, model classes and runs."""
        d = self.root / name
        d.mkdir()
        cfgs = {"t1-gbt": (1, "classical", "classical-temperature", None, [0]),
                "t1-sft": (1, "llm", "sft", "zeroshot", list(range(5))),
                "t1-zeroshot": (1, "llm", "prompting-zeroshot", "zeroshot", [0]),
                "t2-grpo": (2, "llm", "grpo", "cite", list(range(5)))}
        sel, spec = {}, {"gbt_config": "t1-gbt", "configs": {}}
        for cid, (tier, mc, tech, variant, seeds) in cfgs.items():
            runs, sruns = {}, []
            for sd in seeds:
                rd = d / "runs" / f"{cid}-s{sd}"
                rd.mkdir(parents=True)
                rid = GBT_RUN["run_id"] if cid == "t1-gbt" else f"{cid}-s{sd}-val"
                rm = {"run_id": rid, "tier": tier, "technique": tech}
                if mc == "llm":
                    rm.update(student_checkpoint_id="Qwen/Qwen3-1.7B", student_checkpoint_revision="b" * 40,
                              config={"reading": "first-token" if tier == 1 else None})
                    if tier == 1:  # what prompting.py / score_checkpoint.py record for a first-token run
                        rm["config"]["chat_template"] = {"chat_template_sha256": self.TPL, "kwargs": {}}
                        rm["prompt_sha256"] = self.PROMPT
                if tech == "sft":  # a scored checkpoint run (train/score_checkpoint.py): its lineage
                    rm["config"]["lineage"] = {"run_id": f"{cid}-s{sd}", "manifest_sha256": f"{sd}" * 64,
                                                "adapter_sha256": f"{sd + 5}" * 64,
                                                "student_checkpoint_id": "Qwen/Qwen3-1.7B",
                                                "student_checkpoint_revision": "b" * 40}
                if run_edit:
                    run_edit(cid, sd, rm)
                (rd / "manifest.json").write_text(json.dumps(rm))
                runs[str(sd)] = {"run_id": rid, "manifest_sha256": LT.file_sha256(rd / "manifest.json")}
                sruns.append({"seed": sd, "run_dir": str(rd)})
            sel[cid] = {"technique": tech, "prompt_variant": variant,
                        "base": None if mc == "classical" else "Qwen/Qwen3-1.7B@" + "b" * 40, "runs": runs}
            spec["configs"][cid] = {"tier": tier, "model_class": mc, "runs": sruns}
        self.gbt_sha = sel["t1-gbt"]["runs"]["0"]["manifest_sha256"]
        if edit:
            edit(sel)
        if spec_edit:
            spec_edit(spec)
        (d / "sel.json").write_text(json.dumps(sel))
        (d / "inputs.json").write_text(json.dumps(spec))
        with mock.patch.object(LT.T, "_git_info", return_value=("0" * 40, False)):
            m = LT.T.create_manifest(run_id="stage1-analysis", repo_dir=LT.STUDY.parent, dataset_paths=[self.items],
                                     config={"task": "1.10", "audit": {"draw_seed": 1, "model_seed": 0,
                                                                       "rubric_sha256": "e" * 64}},
                                     seed=0, technique="analysis", tier="both", model_id="analysis",
                                     student_checkpoint_id=None, student_checkpoint_revision=None,
                                     wall_time_seconds=0.0, gpu_hours=0.0, started_at="2026-01-01T00:00:00+00:00",
                                     ended_at="2026-01-01T00:00:01+00:00", status="finished", analysis_run=True,
                                     selected_configs_path=str(d / "sel.json"))
        LT.T.write_manifest(d / "manifest.json", m)
        return str(d / "manifest.json"), str(d / "inputs.json")

    def result(self, name, arm, medians_ms, host, confirmatory=True, real=True, items=None, edit=None, gguf="f" * 64,
               shots=0, model="lgbm", technique="classical-temperature", chain=None, reading="first-token", cap=None,
               record_edit=None):
        self.n = getattr(self, "n", 0) + 1
        rd = self.root / f"{name}-{self.n}"
        rd.mkdir()
        rows = [{"index": 0, "latency_ns": 1, "warmup": True}] + \
            [{"index": i, "latency_ns": int(ms * 1e6), "warmup": False} for i, ms in enumerate(medians_ms)]
        lat = "".join(json.dumps(r, sort_keys=True) + "\n" for r in rows).encode()
        items = items or self.items
        h = self.hosts[host] if isinstance(host, str) else host
        summary = {"arm": arm, "model_id": "lgbm-evidence" if arm == "classical" else f"gguf:{gguf[:6]}.gguf",
                   "technique": technique if arm == "classical" else f"gguf-{'4shot' if shots == 4 else 'zeroshot'}",
                   "real_set_run": real, "confirmatory": confirmatory,
                   "confirmatory_reasons": [] if confirmatory else ["--cache-prompt off"],
                   "latency": LT.stats_ms([r["latency_ns"] for r in rows if not r["warmup"]]) if medians_ms else
                   {"median_ms": 1.0},
                   "items": {"path": str(items), "sha256": LT.file_sha256(items)},
                   "arm_config": ({"model": model, "run_id": GBT_RUN["run_id"], "run_manifest_sha256": self.gbt_sha}
                                  if arm == "classical" else self.llm_config(gguf, shots, chain, reading, cap,
                                                                             record_edit)),
                   "host": {"uname": {"node": h["node"], "machine": h["machine"]}, "cpu_model": h["cpu"],
                            "device_tree_model": h["dt"], "total_memory_bytes": h["mem"]}}
        if edit:
            edit(summary)
        with mock.patch.object(LT.T, "_git_info", return_value=("0" * 40, False)):
            man = LT.T.create_manifest(run_id=f"tier1-latency-{arm}", repo_dir=LT.STUDY.parent, dataset_paths=[items],
                                       config=summary, seed=0, technique=summary["technique"], tier=1,
                                       model_id=summary["model_id"], student_checkpoint_id=None,
                                       student_checkpoint_revision=None, wall_time_seconds=1.0, gpu_hours=0.0,
                                       started_at="2026-01-01T00:00:00+00:00", ended_at="2026-01-01T00:00:01+00:00",
                                       status="finished")
        man["latency_jsonl_sha256"] = hashlib.sha256(lat).hexdigest()
        (rd / "latency.jsonl").write_bytes(lat)
        (rd / "summary.json").write_text(json.dumps(summary, indent=1, sort_keys=True))
        LT.T.write_manifest(rd / "manifest.json", man)
        return str(rd)

    def llm_config(self, gguf, shots, chain=None, reading="first-token", cap=None, record_edit=None):
        """An LLM result's arm_config with its build record embedded: ``chain`` is the build record's provenance
        (default: the merge of t1-sft seed 0 for the t1-sft GGUF, the pinned base otherwise)."""
        if chain is None:
            chain = self.merged_prov(0) if gguf == self.GGUF["t1-sft"] else self.base_prov()
        files = dict((chain.get("merge") or {}).get("files") or {"model.safetensors": "e" * 64})
        rec = {"quant_type": "Q8_0", "outputs": {"q8_0": {"sha256": gguf}}, "provenance": chain,
               "tokenizer_pinned": True, "checkpoint_sha256": {**files, "tokenizer.json": "f" * 64,
                                                               "merge.json": "0" * 64}}
        if record_edit:
            record_edit(rec)
        return {"gguf_sha256": gguf, "shots": shots, "reading": reading, "reasoning_cap": cap, "pinned": True,
                "chat_template": {"chat_template_sha256": self.TPL}, "prompt_sha256": self.PROMPT,
                "build_record": {"path": "/b/build.json", "sha256": LT._canon_sha(rec), "record": rec,
                                 "problems": []}}

    @staticmethod
    def merged_prov(seed, **over):
        merge = {"training": {"run_id": f"t1-sft-s{seed}", "manifest_sha256": f"{seed}" * 64,
                              "adapter_sha256": f"{seed + 5}" * 64},
                 "base": {"repo": "Qwen/Qwen3-1.7B", "revision": "b" * 40, "injected": False,
                          "files_check": {"pinned": True}},
                 "files": {"model.safetensors": "c" * 64}, "confirmatory": True, "not_confirmatory_because": []}
        for k, v in over.items():
            merge[k] = {**merge[k], **v} if isinstance(merge.get(k), dict) and isinstance(v, dict) else v
        return {"kind": "merged", "merge": merge, "merge_json_sha256": LT._canon_sha(merge), "confirmatory": True}

    @staticmethod
    def base_prov(repo="Qwen/Qwen3-1.7B", rev="b" * 40):
        return {"kind": "base", "repo": repo, "revision": rev, "confirmatory": True}

    TPL, PROMPT = "7" * 64, "6" * 64  # the scored runs' chat template sha256 and first-token prompt_sha256

    MEDIANS = {"rpi4": ([1.0, 2.0, 3.0], {"t1-sft": [400.0, 500.0, 600.0], "t1-zeroshot": [300.0]}),
               "jetson_8gb": ([0.5, 0.5, 0.5], {"t1-sft": [40.0, 50.0, 60.0], "t1-zeroshot": [80.0]})}
    GGUF = {"t1-sft": "1" * 64, "t1-zeroshot": "2" * 64}

    def inputs(self, arms=("t1-sft", "t1-zeroshot"), **over):
        gbt, llm = {}, {}
        for m, (g, ll) in self.MEDIANS.items():
            gbt[m] = over.get(f"{m}_gbt") or self.result(f"{m}-gbt", "classical", g, m)
            llm[m] = {c: over.get(f"{m}_{c}") or self.result(f"{m}-{c}", "llm", ll[c], m, gguf=self.GGUF[c])
                      for c in arms}
        return gbt, llm

    def task22(self, inputs, analysis=None, **kw):
        return LT.task22(*inputs, *(analysis or self.analysis), **kw)

    def refused(self, text, inputs, analysis=None, **kw):
        with self.assertRaises(LT.Refused) as cm:
            self.task22(inputs, analysis, **kw)
        self.assertIn(text, str(cm.exception))

    def test_every_tier1_llm_arm_in_load_latencys_shape(self):
        rec = self.task22(self.inputs())
        self.assertEqual(rec["task"], "2.2")
        self.assertEqual(rec["ratios_by_arm"], {"rpi4": {"t1-sft": 250.0, "t1-zeroshot": 150.0},
                                                "jetson_8gb": {"t1-sft": 100.0, "t1-zeroshot": 160.0}})
        self.assertEqual(rec["ratios"], {"rpi4": 150.0, "jetson_8gb": 100.0})
        self.assertEqual((rec["machines"]["rpi4"]["min_arm"], rec["machines"]["jetson_8gb"]["min_arm"]),
                         ("t1-zeroshot", "t1-sft"))
        self.assertTrue(rec["confirmatory"], rec["not_confirmatory_because"])
        self.assertTrue(rec["arms_complete"])
        self.assertEqual(rec["gbt_config"], "t1-gbt")
        self.assertEqual(set(rec["machines"]["rpi4"]["gbt"]["sha256"]), {"summary.json", "manifest.json", "latency.jsonl"})
        sys.path.insert(0, str(LT.STUDY / "eval"))
        import analysis_run as AR  # the consumer's own check, bound to the same analysis manifest
        got = AR.load_latency(json.dumps(rec).encode(), "t.json", LT.file_sha256(self.analysis[0]))
        self.assertEqual((got["ratios"], got["confirmatory"]), (rec["ratios_by_arm"], True))
        with self.assertRaises(AR.Refused) as cm:  # review 63 N1(b): another analysis manifest's file
            AR.load_latency(json.dumps(rec).encode(), "t.json", "0" * 64)
        self.assertIn("was made against analysis manifest", str(cm.exception))

    def test_every_tier1_llm_arm_required(self):  # review 63 N1(a): a subset no longer stands for every arm
        self.refused("measured LLM arms ['t1-sft'], required ['t1-sft', 't1-zeroshot']", self.inputs(arms=("t1-sft",)))

    def test_best_llm_list_subset_of_the_tier1_llm_arms(self):  # review 63 M2(i)
        bl = self.root / "best.json"
        bl.write_text(json.dumps(["t1-sft"]))
        rec = self.task22(self.inputs(arms=("t1-sft",)), best_llms=str(bl))
        self.assertEqual(rec["ratios_by_arm"]["rpi4"], {"t1-sft": 250.0})
        self.assertFalse(rec["arms_complete"])
        self.assertEqual(rec["best_llm_list"]["sha256"], LT.file_sha256(bl))
        for bad in (["anything"], ["t2-grpo"], ["t1-gbt"]):
            bl.write_text(json.dumps(bad))
            self.refused("which are not tier-1 LLM configurations of this analysis run", self.inputs(arms=("t1-sft",)),
                         best_llms=str(bl))

    def test_tier2_or_unselected_config_never_an_arm(self):  # review 63 M2(ii)
        g, ll = self.inputs()
        ll = {m: dict(d, **{"t2-grpo": self.result(f"{m}-t2", "llm", [9000.0], m, gguf="7" * 64)}) for m, d in ll.items()}
        self.refused("measured LLM arms ['t1-sft', 't1-zeroshot', 't2-grpo'], required", (g, ll))
        sel = LT._selection(*self.analysis, None)
        for cid in ("t2-grpo", "t1-gbt", "invented"):
            with self.assertRaises(LT.Refused) as cm:
                LT._bind_llm(sel, cid, {"arm": "llm", "arm_config": {"shots": 0}}, "w")
            self.assertIn("is not a tier-1 LLM configuration of this analysis run", str(cm.exception))

    def test_inputs_bound_to_the_selected_runs(self):
        a = self.analysis_manifest(lambda s: s["t1-sft"]["runs"]["0"].update(manifest_sha256="9" * 64), name="a5")
        self.refused("is not the selected run, or not of the configuration's tier", self.inputs(), analysis=a)
        a = self.analysis_manifest(spec_edit=lambda sp: sp["configs"]["t1-zeroshot"].update(tier=2), name="a6")
        self.refused("is not the selected run, or not of the configuration's tier", self.inputs(), analysis=a)
        a = self.analysis_manifest(spec_edit=lambda sp: sp["configs"].update(x={"tier": 1, "model_class": "llm",
                                                                                "runs": []}), name="a7")
        self.refused("--inputs configuration 'x' is not a selected configuration", self.inputs(), analysis=a)
        a = self.analysis_manifest(spec_edit=lambda sp: sp.update(gbt_config="t1-sft"), name="a8")
        self.refused("is not a tier-1 classical configuration", self.inputs(), analysis=a)
        a = self.analysis_manifest(spec_edit=lambda sp: sp.pop("configs"), name="a9")
        self.refused("is not the analysis inputs spec for this manifest", self.inputs(), analysis=a)

    def test_cli_writes_once(self):
        g, ll = self.inputs()
        out = self.root / "tier1_latency.json"
        argv = ["ratios", "--analysis-manifest", self.analysis[0], "--inputs", self.analysis[1],
                "--gbt", f"rpi4={g['rpi4']}", "--gbt", f"jetson_8gb={g['jetson_8gb']}"]
        for m in ("rpi4", "jetson_8gb"):
            for c in ("t1-sft", "t1-zeroshot"):
                argv += ["--llm", f"{m}={c}={ll[m][c]}"]
        argv += ["--out", str(out)]
        self.assertEqual(run_main(argv)[0], 0)
        self.assertEqual(json.loads(out.read_text())["ratios"]["rpi4"], 150.0)
        rc, err = run_main(argv)
        self.assertEqual(rc, 2)
        self.assertIn("never overwritten", err)
        rc, err = run_main(argv[:-2] + ["--llm", "nuc=t1-sft=x", "--out", str(self.root / "o2.json")])
        self.assertEqual(rc, 2)
        self.assertIn("is not MACHINE=CONFIG_ID=DIR", err)

    def test_not_confirmatory_when_a_result_is_not_or_not_real(self):
        rec = self.task22(self.inputs(jetson_8gb_t1_sft=None, **{"jetson_8gb_t1-sft": self.result(
            "j", "llm", [50.0], "jetson_8gb", confirmatory=False, gguf=self.GGUF["t1-sft"])}))
        self.assertFalse(rec["confirmatory"])
        self.assertIn("jetson_8gb llm t1-sft: not confirmatory (--cache-prompt off)", rec["not_confirmatory_because"])
        rec = self.task22(self.inputs(rpi4_gbt=self.result("r-gbt", "classical", [2.0], "rpi4", real=False)))
        self.assertFalse(rec["confirmatory"])
        self.assertIn("rpi4 gbt: not a --real-set-run", rec["not_confirmatory_because"][0])

    def test_gbt_must_be_the_lgbm_classical_arm(self):
        self.refused("GBT is the LightGBM classical arm",
                     self.inputs(rpi4_gbt=self.result("r-gbt", "classical", [2.0], "rpi4", model="lr")))
        self.refused("GBT is the LightGBM classical arm", self.inputs(rpi4_gbt=self.result("r-gbt", "llm", [2.0], "rpi4")))

    def test_gbt_bound_to_the_analysis_runs_gbt_configuration(self):
        self.refused("is not a run of the analysis run's GBT configuration 't1-gbt'", self.inputs(
            rpi4_gbt=self.result("r", "classical", [2.0], "rpi4",
                                 edit=lambda s: s["arm_config"].update(run_manifest_sha256="9" * 64))))

    def test_gbt_raw_run_is_not_confirmatory(self):
        a = self.analysis_manifest(lambda s: s["t1-gbt"].update(technique="classical-raw"), name="a3")
        rec = self.task22(self.inputs(), analysis=a)
        self.assertFalse(rec["confirmatory"])
        self.assertIn("is not the confirmatory classical-temperature run", rec["not_confirmatory_because"][0])

    def test_llm_must_be_the_llm_arm(self):
        self.refused("not the llm arm", self.inputs(**{"rpi4_t1-sft": self.result("r", "classical", [2.0], "rpi4")}))

    def test_llm_prompt_variant_must_match(self):
        self.refused("the result was measured 4shot", self.inputs(**{"rpi4_t1-sft": self.result(
            "r", "llm", [500.0], "rpi4", shots=4, gguf=self.GGUF["t1-sft"])}))

    def chain_refused(self, text, **kw):
        self.refused(text, self.inputs(**{"rpi4_t1-sft": self.result("r", "llm", [500.0], "rpi4",
                                                                     gguf=self.GGUF["t1-sft"], **kw)}))

    def test_chain_recorded(self):
        rec = self.task22(self.inputs())
        c = rec["machines"]["rpi4"]["llm"]["t1-sft"]["chain"]
        self.assertEqual((c["kind"], c["seed"], c["training_run_id"], c["adapter_sha256"]),
                         ("merged", 0, "t1-sft-s0", "5" * 64))
        self.assertEqual(rec["machines"]["rpi4"]["llm"]["t1-zeroshot"]["chain"],
                         {"kind": "base", "base": "Qwen/Qwen3-1.7B@" + "b" * 40,
                          "verified_from_disk": {"build_record": False, "gguf": False}, "rehashed_from_disk": [],
                          "embedded_copies_only": ["build_record", "gguf"]})
        self.assertNotIn("record", rec["machines"]["rpi4"]["llm"]["t1-sft"]["build_record"])
        g, ll = self.inputs(**{f"{m}_t1-sft": self.result(f"{m}-s3", "llm", [50.0], m, gguf=self.GGUF["t1-sft"],
                                                          chain=self.merged_prov(3)) for m in ("rpi4", "jetson_8gb")})
        self.assertEqual(self.task22((g, ll))["machines"]["jetson_8gb"]["llm"]["t1-sft"]["chain"]["seed"], 3)

    def test_chain_build_record_must_be_embedded_and_reproduce_its_digest(self):
        self.chain_refused("carries no build record reproducing its build record sha256",
                           edit=lambda s: s["arm_config"]["build_record"].pop("record"))
        self.chain_refused("carries no build record reproducing its build record sha256",
                           edit=lambda s: s["arm_config"]["build_record"]["record"].update(quant_type="F16"))

    def test_chain_build_record_output_is_the_measured_gguf(self):
        def other(s):
            br = s["arm_config"]["build_record"]
            br["record"]["outputs"]["q8_0"]["sha256"] = "9" * 64
            br["sha256"] = LT._canon_sha(br["record"])
        self.chain_refused("is not the build record's Q8_0 output", edit=other)

    def test_chain_trained_arm_needs_a_merged_checkpoint(self):
        self.chain_refused("is a trained arm (sft) but its GGUF was built from a 'base' checkpoint",
                           chain=self.base_prov())
        self.chain_refused("is a trained arm (sft) but its GGUF was built from a 'unverified' checkpoint",
                           chain={"kind": "unverified", "confirmatory": False})
        # a valid merge record does not make an unverified build merged: the kind is checked, not only the record
        self.chain_refused("is a trained arm (sft) but its GGUF was built from a 'unverified' checkpoint",
                           chain={**self.merged_prov(0), "kind": "unverified"})

    def test_chain_merge_copy_reproduces_its_digest(self):
        prov = self.merged_prov(0)
        prov["merge_json_sha256"] = "0" * 64
        self.chain_refused("merge.json copy does not reproduce its merge_json_sha256", chain=prov)

    def test_chain_merge_must_be_a_selected_runs_checkpoint(self):
        for over in ({"training": {"run_id": "other"}}, {"training": {"adapter_sha256": "9" * 64}},
                     {"training": {"manifest_sha256": "9" * 64}}):
            self.chain_refused("is not the checkpoint of any selected validation run of configuration 't1-sft'",
                               chain=self.merged_prov(0, **over))

    def test_chain_merge_base_is_the_configurations(self):
        self.chain_refused("the merge's base Qwen/Qwen3-0.6B@" + "b" * 40 + " is not configuration 't1-sft'",
                           chain=self.merged_prov(0, base={"repo": "Qwen/Qwen3-0.6B"}))

    def test_chain_prompting_arm_needs_the_pinned_base(self):
        def z(**kw):
            return self.inputs(**{"rpi4_t1-zeroshot": self.result("z", "llm", [300.0], "rpi4",
                                                                  gguf=self.GGUF["t1-zeroshot"], **kw)})
        self.refused("is a prompting arm (prompting-zeroshot) but its GGUF was built from a 'merged' checkpoint",
                     z(chain=self.merged_prov(0)))
        self.refused("the GGUF's base snapshot Qwen/Qwen3-0.6B@" + "b" * 40 + " is not configuration 't1-zeroshot'",
                     z(chain=self.base_prov(repo="Qwen/Qwen3-0.6B")))
        a = self.analysis_manifest(lambda s: s["t1-zeroshot"].update(base="Qwen/Qwen3-0.6B@" + "b" * 40), name="a10")
        self.refused("is not configuration 't1-zeroshot'", self.inputs(), analysis=a)

    # --- review 68 survivors and Medium items, review 67 M1 ---------------------------------------

    def test_merged_base_must_be_the_configurations(self):  # L13: merge base == lineage base != entry base
        a = self.analysis_manifest(lambda s: s["t1-sft"].update(base="Qwen/Qwen3-0.6B@" + "b" * 40), name="l13",
                                   run_edit=lambda c, sd, m: m.update(student_checkpoint_id="Qwen/Qwen3-0.6B")
                                   if c == "t1-sft" else None)
        self.refused("the merge's base Qwen/Qwen3-1.7B@" + "b" * 40 + " is not configuration 't1-sft''s base "
                     "Qwen/Qwen3-0.6B@", self.inputs(), analysis=a)

    def test_merged_base_must_be_its_validation_runs(self):  # L14: merge base == entry base != lineage base
        def lin(c, sd, m):
            if c == "t1-sft" and sd == 0:
                m["config"]["lineage"]["student_checkpoint_id"] = "Qwen/Qwen3-0.6B"
        a = self.analysis_manifest(name="l14", run_edit=lin)
        self.refused("is not its validation run's base Qwen/Qwen3-0.6B@", self.inputs(), analysis=a)

    def test_prompting_runs_must_all_be_on_the_gguf_base(self):  # L15
        a = self.analysis_manifest(name="l15", run_edit=lambda c, sd, m: m.update(student_checkpoint_id="Other/X")
                                   if c == "t1-zeroshot" else None)
        self.refused("configuration 't1-zeroshot''s selected run(s) of seed ['0'] are not on the GGUF's base",
                     self.inputs(), analysis=a)

    def test_an_arm_without_selected_runs_refused(self):  # L17: "runs": [] in --inputs
        a = self.analysis_manifest(spec_edit=lambda sp: sp["configs"]["t1-zeroshot"].update(runs=[]), name="l17")
        self.refused("--inputs configuration 't1-zeroshot' seeds [] are not the selected runs' seeds [0] (missing [0]",
                     self.inputs(), analysis=a)

    def test_inputs_list_every_selected_seed(self):  # P-03e r2 item 1 (adversarial finding 1)
        drop4 = lambda sp: sp["configs"]["t1-sft"].update(runs=sp["configs"]["t1-sft"]["runs"][:4])  # noqa: E731
        # seed 4 scored with another template and left out of the spec: refused for the seed, not hidden
        a = self.analysis_manifest(spec_edit=drop4, name="s1", run_edit=lambda c, sd, m: m["config"].update(
            chat_template={"chat_template_sha256": "8" * 64}) if c == "t1-sft" and sd == 4 else None)
        self.refused("--inputs configuration 't1-sft' seeds [0, 1, 2, 3] are not the selected runs' seeds "
                     "[0, 1, 2, 3, 4] (missing [4], not selected [], listed twice [])", self.inputs(), analysis=a)
        # an after-reasoning arm whose spec covers 4 of its 5 seeds, measured at those 4
        b = self.reasoning_analysis("s2")
        spec = json.loads(Path(b[1]).read_text())
        drop4(spec)
        Path(b[1]).write_text(json.dumps(spec))
        self.refused("seeds [0, 1, 2, 3] are not the selected runs' seeds [0, 1, 2, 3, 4] (missing [4]",
                     self.reasoning_inputs(seeds=range(4)), analysis=b)

        def twice(sp):
            sp["configs"]["t1-sft"]["runs"][4] = dict(sp["configs"]["t1-sft"]["runs"][3])
        self.refused("seeds [0, 1, 2, 3, 3] are not the selected runs' seeds [0, 1, 2, 3, 4] (missing [4], not "
                     "selected [], listed twice [3])", self.inputs(),
                     analysis=self.analysis_manifest(spec_edit=twice, name="s3"))

        def again(sp):  # every selected seed listed, one of them twice
            sp["configs"]["t1-sft"]["runs"].append(dict(sp["configs"]["t1-sft"]["runs"][2]))
        self.refused("seeds [0, 1, 2, 2, 3, 4] are not the selected runs' seeds [0, 1, 2, 3, 4] (missing [], not "
                     "selected [], listed twice [2])", self.inputs(),
                     analysis=self.analysis_manifest(spec_edit=again, name="s5"))

        def extra(sp):
            sp["configs"]["t1-zeroshot"]["runs"].append({"seed": 7, "run_dir": sp["configs"]["t1-zeroshot"]["runs"][0]
                                                         ["run_dir"]})
        self.refused("--inputs configuration 't1-zeroshot' seeds [0, 7] are not the selected runs' seeds [0] "
                     "(missing [], not selected [7]", self.inputs(), analysis=self.analysis_manifest(spec_edit=extra,
                                                                                                    name="s4"))

    def test_arm_kind_from_the_selected_runs(self):  # review 68 M2 / probe P3
        a = self.analysis_manifest(lambda s: s["t1-sft"].update(technique="sft-lora"), name="m2a",
                                   run_edit=lambda c, sd, m: m.update(technique="sft-lora") if c == "t1-sft" else None)
        g, ll = self.inputs(**{f"{m}_t1-sft": self.result(f"{m}-b", "llm", [50.0], m, gguf=self.GGUF["t1-sft"],
                                                          chain=self.base_prov()) for m in ("rpi4", "jetson_8gb")})
        self.refused("technique 'sft-lora' with 5 of 5 selected runs a scored checkpoint is neither a trained nor a "
                     "prompting arm", (g, ll), analysis=a)
        a = self.analysis_manifest(lambda s: s["t1-sft"].update(technique="prompting-zeroshot"), name="m2b",
                                   run_edit=lambda c, sd, m: m.update(technique="prompting-zeroshot")
                                   if c == "t1-sft" else None)
        self.refused("technique 'prompting-zeroshot' with 5 of 5 selected runs a scored checkpoint", self.inputs(),
                     analysis=a)
        a = self.analysis_manifest(name="m2c", run_edit=lambda c, sd, m: m["config"].pop("lineage")
                                   if c == "t1-sft" and sd == 1 else None)
        self.refused("technique 'sft' with 4 of 5 selected runs a scored checkpoint", self.inputs(), analysis=a)
        a = self.analysis_manifest(name="m2d", run_edit=lambda c, sd, m: m.update(technique="dpo")
                                   if c == "t1-sft" and sd == 2 else None)
        self.refused("its selected runs' techniques ['dpo', 'sft'] are not the configuration's 'sft'", self.inputs(),
                     analysis=a)
        self.assertEqual(set(LT.TRAINED_TIER1), set(__import__("analysis_run").TRAINED_TECHNIQUES))
        a = self.analysis_manifest(lambda s: s["t1-zeroshot"].update(technique="prompting-constrained"), name="m2e",
                                   run_edit=lambda c, sd, m: m.update(technique="prompting-constrained")
                                   if c == "t1-zeroshot" else None)
        self.refused("technique 'prompting-constrained' with 0 of 1 selected runs a scored checkpoint is neither",
                     self.inputs(), analysis=a)  # an unregistered prompting variant (round-2 survivor L23b)

    def test_confirmatory_rederived_from_the_embedded_build(self):  # review 68 M3 / probe P2
        def sft(m, **kw):
            return self.result(f"{m}-c", "llm", [500.0 if m == "rpi4" else 50.0], m, gguf=self.GGUF["t1-sft"], **kw)
        cases = {
            "build provenance 'merged' not confirmatory": dict(chain={**self.merged_prov(0), "confirmatory": False}),
            "the merge is not confirmatory: x": dict(chain=self.merged_prov(
                0, confirmatory=False, not_confirmatory_because=["x"])),
            "the merge's base was injected (True)": dict(chain=self.merged_prov(0, base={"injected": True})),
            "the merge's base snapshot was not checked against PINNED_SNAPSHOTS.json": dict(
                chain=self.merged_prov(0, base={"files_check": {"pinned": False}})),
            "the build's tokenizer is not pinned": dict(record_edit=lambda r: r.update(tokenizer_pinned=False)),
            "the GGUF/tokenizer were not the build record's: p": dict(
                edit=lambda s: s["arm_config"]["build_record"].update(problems=["p"])),
            "llama-server was not at LLAMA_CPP.lock's commit": dict(edit=lambda s: s["arm_config"].update(pinned=False)),
        }
        for text, kw in cases.items():
            rec = self.task22(self.inputs(**{"rpi4_t1-sft": sft("rpi4", **kw)}))
            self.assertFalse(rec["confirmatory"], text)
            self.assertTrue(any(text in r for r in rec["not_confirmatory_because"]), (text, rec["not_confirmatory_because"]))

    def test_merge_files_are_the_built_checkpoint(self):  # review 68 M4(a) / probe P1
        self.chain_refused("the build's checkpoint files are not merge.json's files",
                           record_edit=lambda r: r["checkpoint_sha256"].update({"model.safetensors": "d" * 64}))
        with mock.patch.object(BG, "pinned_files", return_value={"model.safetensors": "9" * 64}):
            self.refused("the build's checkpoint files are not the pinned snapshot's", self.inputs())
        # documentation in the pin but not built (a cache filled by from_pretrained): compared on the loaded files
        with mock.patch.object(BG, "pinned_files", return_value={"model.safetensors": "e" * 64, "LICENSE": "1" * 64,
                                                                 "README.md": "2" * 64, "tokenizer.json": "3" * 64}):
            self.assertIn("t1-zeroshot", self.task22(self.inputs())["ratios_by_arm"]["rpi4"])

    def test_recorded_files_rehashed_from_disk_when_present(self):  # review 68 M4(b)
        bj, gg, ck = self.root / "build.json", self.root / "m.gguf", self.root / "merged"
        ck.mkdir()
        gg.write_bytes(b"gguf bytes")

        def at_paths(s, good=True):
            br = s["arm_config"]["build_record"]
            br["path"], s["arm_config"]["gguf"] = str(bj), str(gg)
            br["record"]["checkpoint"] = str(ck)
            br["record"]["outputs"]["q8_0"]["sha256"] = s["arm_config"]["gguf_sha256"] = LT.file_sha256(gg)
            br["sha256"] = LT._canon_sha(br["record"])
            bj.write_text(json.dumps(br["record"], indent=1, sort_keys=True) if good else "{}")
            (ck / "merge.json").write_bytes(BG.merge_canonical(br["record"]["provenance"]["merge"]) if good else b"{}")

        def sft(m, good=True):
            return self.result(f"{m}-d", "llm", [500.0 if m == "rpi4" else 50.0], m, gguf=self.GGUF["t1-sft"],
                               edit=lambda s: at_paths(s, good))
        g, ll = self.inputs(**{f"{m}_t1-sft": sft(m) for m in ("rpi4", "jetson_8gb")})
        rec = self.task22((g, ll))
        ch = rec["machines"]["rpi4"]["llm"]["t1-sft"]["chain"]
        self.assertEqual(ch["verified_from_disk"], {"build_record": True, "gguf": True, "merge_json": True})
        self.assertEqual((ch["rehashed_from_disk"], ch["embedded_copies_only"]),
                         (["build_record", "gguf", "merge_json"], []))
        gg.write_bytes(b"other")
        self.refused("the GGUF", (g, ll))
        gg.write_bytes(b"gguf bytes")
        good_merge = (ck / "merge.json").read_bytes()
        (ck / "merge.json").write_bytes(b"{}")
        self.refused("merge.json " + str(ck / "merge.json"), (g, ll))
        (ck / "merge.json").write_bytes(good_merge)
        self.refused("build.json", self.inputs(**{"rpi4_t1-sft": sft("rpi4", good=False)}))

    def test_malformed_provenance_refused_not_a_traceback(self):  # probe P9
        def bad(value):
            def ed(r):
                r["provenance"] = value
            return ed
        self.chain_refused("the build record has no provenance object", record_edit=bad("merged"))
        self.chain_refused("malformed build record or provenance (AttributeError",
                           record_edit=lambda r: r["provenance"].update(merge={**r["provenance"]["merge"], "base": "x"},
                                                                        merge_json_sha256=LT._canon_sha(
                                                                            {**r["provenance"]["merge"], "base": "x"})))

    def reasoning_analysis(self, name, cap=2048, edit=None, run_edit=None):
        def runs(c, sd, m):
            if c == "t1-sft":
                m["technique"] = "distill-reasoning"
                m["config"]["reading"] = "after-reasoning"
                m["config"]["decoding"] = {"reasoning_cap": cap}
                m["config"]["separator"] = dict(self.SEP)
                m["config"]["chat_template"] = {"chat_template_sha256": "7" * 64, "kwargs": {"enable_thinking": True}}
            if run_edit:
                run_edit(c, sd, m)

        def sel(s):
            s["t1-sft"]["technique"] = "distill-reasoning"
            if edit:
                edit(s)
        return self.analysis_manifest(sel, name=name, run_edit=runs)

    SEP = {"text": "\n\n", "token_ids": [271], "think_end_id": 151668}

    def reasoning_inputs(self, seeds=range(5), cap=2048, medians=None, edit=None, **over):
        def measured(s):
            s["arm_config"]["separator"] = dict(self.SEP)
            s["arm_config"]["chat_template"] = {"chat_template_sha256": "7" * 64}
            if edit:
                edit(s)
        llm_over = {}
        for m in ("rpi4", "jetson_8gb"):
            llm_over[f"{m}_t1-sft"] = [
                self.result(f"{m}-r{sd}", "llm", [(medians or {}).get((m, sd), 400.0 + sd)], m, gguf=f"{sd + 3}" * 64,
                            chain=self.merged_prov(sd), reading="after-reasoning", cap=cap, edit=measured)
                for sd in seeds]
        llm_over.update(over)
        return self.inputs(**llm_over)

    def test_after_reasoning_arm_measured_as_scored(self):  # review 67 M1 / 68 H1 / probe P4
        a = self.reasoning_analysis("r1")
        self.refused("measured with reading 'first-token'; configuration 't1-sft' was scored 'after-reasoning'",
                     self.inputs(), analysis=a)
        rec = self.task22(self.reasoning_inputs(medians={("rpi4", 3): 100.0, ("jetson_8gb", 1): 20.0}), analysis=a)
        self.assertEqual(rec["arms"]["t1-sft"], {"kind": "trained", "reading": "after-reasoning", "cap": 2048,
                                                 "seeds": [0, 1, 2, 3, 4], "separator": self.SEP,
                                                 "chat_template_sha256": "7" * 64})
        r = rec["machines"]["rpi4"]["llm"]["t1-sft"]
        self.assertEqual((r["reading"], r["min_seed"], r["ratio"]), ("after-reasoning", 3, 50.0))
        self.assertEqual(rec["ratios_by_arm"]["jetson_8gb"]["t1-sft"], 40.0)  # min over seeds: 20 ms / 0.5 ms
        self.assertEqual(sorted(r["seeds"]), ["0", "1", "2", "3", "4"])
        self.assertTrue(rec["confirmatory"], rec["not_confirmatory_because"])

    def test_after_reasoning_needs_every_seed_once_and_the_cap(self):  # lead decision 2
        a = self.reasoning_analysis("r2")
        self.refused("an after-reasoning arm is measured at every selected seed [0, 1, 2, 3, 4], got [0, 1, 2, 3]",
                     self.reasoning_inputs(seeds=range(4)), analysis=a)
        g, ll = self.reasoning_inputs()
        ll["rpi4"]["t1-sft"].append(self.result(
            "dup", "llm", [400.0], "rpi4", gguf="3" * 64, chain=self.merged_prov(0), reading="after-reasoning", cap=2048,
            edit=lambda s: s["arm_config"].update(separator=dict(self.SEP),
                                                  chat_template={"chat_template_sha256": "7" * 64})))
        self.refused("two results of seed 0", (g, ll), analysis=a)
        self.refused("reasoning cap 1024, the configuration's runs were scored with 2048",
                     self.reasoning_inputs(cap=1024), analysis=a)
        b = self.reasoning_analysis("r3", run_edit=lambda c, sd, m: m["config"].update(reading="first-token")
                                    if c == "t1-sft" and sd == 4 else None)
        self.refused("its selected runs' readings ['after-reasoning', 'first-token'] are not one of",
                     self.reasoning_inputs(), analysis=b)

    def test_after_reasoning_separator_and_template_are_the_scored_runs(self):  # review 70 P15
        a = self.reasoning_analysis("r5")
        self.refused("separator {'text': '\\n', 'think_end_id': 151668, 'token_ids': [198]} at the decision position",
                     self.reasoning_inputs(edit=lambda s: s["arm_config"].update(
                         separator={"text": "\n", "token_ids": [198], "think_end_id": 151668})), analysis=a)
        self.refused("chat template sha256 '" + "8" * 64 + "' is not the scored runs'",
                     self.reasoning_inputs(edit=lambda s: s["arm_config"].update(
                         chat_template={"chat_template_sha256": "8" * 64})), analysis=a)
        b = self.reasoning_analysis("r6", run_edit=lambda c, sd, m: m["config"].pop("separator")
                                    if c == "t1-sft" and sd == 2 else None)
        self.refused("its after-reasoning runs do not record one separator", self.reasoning_inputs(), analysis=b)
        # review 72 L-2 (A1/A2): runs that each record one, but not the same one (deterministic, no set order)
        b = self.reasoning_analysis("r7", run_edit=lambda c, sd, m: m["config"].update(
            separator={"text": "\n", "token_ids": [198], "think_end_id": 151668}) if c == "t1-sft" and sd == 2 else None)
        self.refused("its after-reasoning runs do not record one separator", self.reasoning_inputs(), analysis=b)
        b = self.reasoning_analysis("r8", run_edit=lambda c, sd, m: m["config"].update(
            chat_template={"chat_template_sha256": "8" * 64}) if c == "t1-sft" and sd == 2 else None)
        self.refused("its after-reasoning runs do not record one chat template sha256", self.reasoning_inputs(),
                     analysis=b)
        b = self.reasoning_analysis("r9", run_edit=lambda c, sd, m: m["config"].pop("chat_template")
                                    if c == "t1-sft" and sd == 2 else None)
        self.refused("its after-reasoning runs do not record one chat template sha256", self.reasoning_inputs(),
                     analysis=b)

    def test_after_reasoning_prompt_sha256_not_compared(self):  # P-03e item 3: not the same quantity
        a = self.reasoning_analysis("r10", run_edit=lambda c, sd, m: m.update(prompt_sha256="9" * 64)
                                    if c == "t1-sft" else None)
        rec = self.task22(self.reasoning_inputs(), analysis=a)
        self.assertNotIn("prompt_sha256", rec["arms"]["t1-sft"])
        self.assertEqual(rec["arms"]["t1-zeroshot"]["prompt_sha256"], self.PROMPT)

    def first_token_refused(self, text, cid, run_edit=None, result_edit=None, name="f"):
        """``cid``'s selected runs edited by ``run_edit(seed, manifest)``, or its results by ``result_edit(arm_config)``
        on every machine, is refused with ``text``."""
        a = self.analysis_manifest(name=name, run_edit=(lambda c, sd, m: run_edit(sd, m) if c == cid else None)
                                   if run_edit else None)
        over = {}
        if result_edit:
            for m, (_, ll) in self.MEDIANS.items():
                over[f"{m}_{cid}"] = self.result(f"{m}-{cid}-e", "llm", ll[cid], m, gguf=self.GGUF[cid],
                                                 edit=lambda s: result_edit(s["arm_config"]))
        self.refused(text, self.inputs(**over), analysis=a)

    def test_first_token_arm_measured_with_the_scored_template(self):  # P-03e item 2
        for cid in ("t1-sft", "t1-zeroshot"):  # trained and prompting
            self.first_token_refused("chat template sha256 '" + "8" * 64 + "' is not the scored runs' '" + self.TPL,
                                     cid, result_edit=lambda ac: ac.update(chat_template={"chat_template_sha256":
                                                                                          "8" * 64}), name=f"t{cid}")
            self.first_token_refused("chat template sha256 None is not the scored runs'", cid,
                                     result_edit=lambda ac: ac.pop("chat_template"), name=f"u{cid}")

    def test_first_token_runs_record_one_template(self):  # P-03e item 1
        self.first_token_refused("configuration 't1-sft': its first-token runs do not record one chat template sha256",
                                 "t1-sft", run_edit=lambda sd, m: m["config"].update(
                                     chat_template={"chat_template_sha256": "8" * 64}) if sd == 3 else None, name="d1")
        for cid in ("t1-sft", "t1-zeroshot"):  # a run without the record
            self.first_token_refused(f"configuration {cid!r}: its first-token runs do not record one chat template "
                                     "sha256", cid, run_edit=lambda sd, m: m["config"].pop("chat_template")
                                     if sd == 0 else None, name=f"d2{cid}")
        self.first_token_refused("its first-token runs do not record one chat template sha256 (config.chat_template."
                                 "chat_template_sha256; recorded: ['None'])", "t1-zeroshot",
                                 run_edit=lambda sd, m: m["config"]["chat_template"].pop("chat_template_sha256"),
                                 name="d3")

    def test_first_token_prompt_is_the_scored_runs(self):  # P-03e item 3
        for cid in ("t1-sft", "t1-zeroshot"):
            self.first_token_refused("prompt_sha256 '" + "9" * 64 + "' is not the scored runs' '" + self.PROMPT, cid,
                                     result_edit=lambda ac: ac.update(prompt_sha256="9" * 64), name=f"p1{cid}")
            self.first_token_refused("prompt_sha256 None is not the scored runs' '" + self.PROMPT, cid,  # r2 item 3
                                     result_edit=lambda ac: ac.pop("prompt_sha256"), name=f"p0{cid}")
            self.first_token_refused(f"configuration {cid!r}: its first-token runs do not record one prompt_sha256",
                                     cid, run_edit=lambda sd, m: m.pop("prompt_sha256") if sd == 0 else None,
                                     name=f"p2{cid}")
        self.first_token_refused("configuration 't1-sft': its first-token runs do not record one prompt_sha256",
                                 "t1-sft", run_edit=lambda sd, m: m.update(prompt_sha256="9" * 64) if sd == 4 else None,
                                 name="p3")

    def test_malformed_or_non_hex_records_refused(self):  # P-03e r2 item 2 (adversarial finding 2)
        tpl = lambda v: lambda sd, m: m["config"].update(chat_template=v) if sd == 0 else None  # noqa: E731
        for i, bad in enumerate(("x", ["a"], 5)):  # chat_template not a dict
            self.first_token_refused("configuration 't1-zeroshot': a selected run manifest is malformed", "t1-zeroshot",
                                     run_edit=tpl(bad), name=f"mt{i}")
        for i, bad in enumerate(("x", ["a"], 5)):  # config not a dict
            self.first_token_refused("configuration 't1-sft': a selected run manifest is malformed", "t1-sft",
                                     run_edit=lambda sd, m, bad=bad: m.update(config=bad) if sd == 0 else None,
                                     name=f"mc{i}")
        # a sha that is not 64 lowercase hex, on the run side (all runs agreeing, the result recording it too)
        for i, bad in enumerate(("", "7" * 63, "7" * 65, "G" * 64, "A" * 64, ["7" * 64], {"x": 1}, 7)):
            self.first_token_refused("its first-token runs do not record one chat template sha256", "t1-zeroshot",
                                     run_edit=lambda sd, m, bad=bad: m["config"].update(
                                         chat_template={"chat_template_sha256": bad}),
                                     result_edit=lambda ac, bad=bad: ac.update(chat_template={"chat_template_sha256":
                                                                                              bad}), name=f"ht{i}")
            self.first_token_refused("its first-token runs do not record one prompt_sha256", "t1-zeroshot",
                                     run_edit=lambda sd, m, bad=bad: m.update(prompt_sha256=bad),
                                     result_edit=lambda ac, bad=bad: ac.update(prompt_sha256=bad), name=f"hp{i}")
        # and on the result side: an empty or non-hex value is never the runs' (named in the refusal)
        for i, bad in enumerate(("", "7" * 63, ["7" * 64])):
            self.first_token_refused(f"chat template sha256 {bad!r} is not the scored runs'", "t1-sft",
                                     result_edit=lambda ac, bad=bad: ac.update(chat_template={"chat_template_sha256":
                                                                                              bad}), name=f"rt{i}")
            self.first_token_refused(f"prompt_sha256 {bad!r} is not the scored runs'", "t1-sft",
                                     result_edit=lambda ac, bad=bad: ac.update(prompt_sha256=bad), name=f"rp{i}")
        self.first_token_refused("chat template sha256 'x' is not the scored runs'", "t1-sft",  # not a dict
                                 result_edit=lambda ac: ac.update(chat_template="x"), name="rs")

    def test_first_token_arms_record_what_they_bind(self):  # P-03e: the honest first-token path
        rec = self.task22(self.inputs())
        self.assertEqual(rec["arms"]["t1-sft"], {"kind": "trained", "reading": "first-token", "cap": None,
                                                 "seeds": [0, 1, 2, 3, 4], "chat_template_sha256": self.TPL,
                                                 "prompt_sha256": self.PROMPT})
        self.assertEqual(rec["arms"]["t1-zeroshot"], {"kind": "prompting", "reading": "first-token", "cap": None,
                                                      "seeds": [0], "chat_template_sha256": self.TPL,
                                                      "prompt_sha256": self.PROMPT})
        self.assertTrue(rec["confirmatory"], rec["not_confirmatory_because"])

    def test_first_token_arm_takes_one_result_per_machine(self):  # lead decision 2
        g, ll = self.inputs()
        ll["rpi4"]["t1-sft"] = [ll["rpi4"]["t1-sft"], self.result("x", "llm", [500.0], "rpi4", gguf=self.GGUF["t1-sft"])]
        self.refused("a first-token arm takes one result per machine, got 2", (g, ll))
        g, ll = self.inputs()
        ll["rpi4"]["t1-sft"] = [ll["rpi4"]["t1-sft"]] * 2
        self.refused("one result directory given twice", (g, ll))
        g, ll = self.inputs()
        ll["rpi4"]["t1-sft"] = [ll["rpi4"]["t1-sft"]]  # a one-element list is the same input
        self.assertEqual(self.task22((g, ll))["ratios"], {"rpi4": 150.0, "jetson_8gb": 100.0})

    def test_cli_takes_one_llm_per_seed(self):
        a = self.reasoning_analysis("r4")
        g, ll = self.reasoning_inputs()
        argv = ["ratios", "--analysis-manifest", a[0], "--inputs", a[1],
                "--gbt", f"rpi4={g['rpi4']}", "--gbt", f"jetson_8gb={g['jetson_8gb']}"]
        for m in ("rpi4", "jetson_8gb"):
            argv += ["--llm", f"{m}=t1-zeroshot={ll[m]['t1-zeroshot']}"]
            for d in ll[m]["t1-sft"]:
                argv += ["--llm", f"{m}=t1-sft={d}"]
        rc, err = run_main(argv + ["--out", str(self.root / "r.json")])
        self.assertEqual(rc, 0, err)
        rc, err = run_main(argv + ["--llm", f"rpi4=t1-sft={ll['rpi4']['t1-sft'][0]}", "--out", str(self.root / "s.json")])
        self.assertEqual(rc, 2)
        self.assertIn("given twice", err)

    def test_one_gguf_per_configuration(self):
        self.refused("measured different GGUFs", self.inputs(**{"rpi4_t1-sft": self.result(
            "r", "llm", [500.0], "rpi4", gguf="7" * 64, chain=self.merged_prov(0))}))
        g, ll = self.inputs(arms=("t1-sft", "t1-zeroshot"),
                            **{f"{m}_t1-zeroshot": self.result(f"{m}-z", "llm", [80.0], m, gguf=self.GGUF["t1-sft"],
                                                                 chain=self.base_prov())
                               for m in ("rpi4", "jetson_8gb")})
        self.refused("two configurations (or seeds) name one GGUF", (g, ll))

    def test_same_arms_on_both_machines(self):
        g, ll = self.inputs(arms=("t1-sft", "t1-zeroshot"))
        del ll["jetson_8gb"]["t1-zeroshot"]
        self.refused("the same LLM configurations must be measured on both machines", (g, ll))

    def test_machine_identity_from_the_hardware_record(self):
        self.hosts["rpi4"] = {"node": "nuc", "machine": "x86_64", "cpu": "Intel i7-10710U", "dt": None, "mem": 64 * 2 ** 30}
        self.refused("is not aarch64", self.inputs())
        self.hosts = {"rpi4": dict(HOSTS["jetson_8gb"]), "jetson_8gb": dict(HOSTS["rpi4"])}  # swapped
        self.refused("is not a Raspberry Pi 4", self.inputs())
        self.hosts = {m: dict(h) for m, h in HOSTS.items()}
        self.hosts["jetson_8gb"]["mem"] = 16 * 2 ** 30
        self.refused("is not an 8 GB Jetson's", self.inputs())

    def test_jetson_identity(self):
        self.hosts["jetson_8gb"]["dt"] = "Some ARM Board"
        self.refused("is not a Jetson", self.inputs())

    def test_same_host_per_machine_and_two_hosts(self):
        self.refused("come from different hosts", self.inputs(**{"rpi4_t1-sft": self.result(
            "r", "llm", [500.0], dict(HOSTS["rpi4"], node="pi2"), gguf=self.GGUF["t1-sft"])}))

    def test_one_items_file(self):
        other = self.root / "real2" / "candidates.jsonl"
        other.parent.mkdir()
        other.write_text('{"id": "y"}\n')
        self.refused("measured different items files", self.inputs(**{"rpi4_t1-sft": self.result(
            "r", "llm", [500.0], "rpi4", items=other, gguf=self.GGUF["t1-sft"])}))

    def test_summary_bound_to_manifest_and_latency_rows(self):
        g, ll = self.inputs()
        sp = Path(g["rpi4"]) / "summary.json"
        s = json.loads(sp.read_text())
        s["latency"]["median_ms"] = 0.001
        sp.write_text(json.dumps(s))
        self.refused("is not its manifest's config", (g, ll))
        g, ll = self.inputs()
        (Path(g["rpi4"]) / "latency.jsonl").write_text("")
        self.refused("does not hash to its manifest's latency_jsonl_sha256", (g, ll))
        self.refused("is not the summary's", self.inputs(rpi4_gbt=self.result(
            "r3", "classical", [2.0], "rpi4", edit=lambda s: s["latency"].update(median_ms=0.001))))

    def test_malformed_results_refused_not_a_traceback(self):
        self.refused("is not a latency.py result directory (KeyError", self.inputs(**{"rpi4_t1-sft": self.result(
            "r", "llm", [500.0], "rpi4", edit=lambda s: s.pop("items"), gguf=self.GGUF["t1-sft"])}))
        self.refused("no measured items", self.inputs(**{"rpi4_t1-sft": self.result(
            "r2", "llm", [], "rpi4", gguf=self.GGUF["t1-sft"])}))

    def test_median_must_be_positive(self):
        self.refused("is not a positive finite number", self.inputs(rpi4_gbt=self.result(
            "z", "classical", [0.0, 0.0, 0.0], "rpi4")))

    def test_machines_exactly_two(self):
        g, ll = self.inputs()
        self.refused("give GBT and LLM results for exactly", ({"rpi4": g["rpi4"]}, ll))

class PinnedSnapshotsFile(unittest.TestCase):
    """PINNED_SNAPSHOTS.json covers exactly STUDY.lock's student pins, each with a complete set of model files."""

    def test_every_student_pin_has_an_entry_and_no_other_entry_exists(self):
        pins = {f"{repo}@{rev}" for rev, repos in BG.student_revisions().items() for repo in repos}
        data = json.loads(BG.PINNED_SNAPSHOTS.read_text(encoding="utf-8"))
        self.assertEqual(set(data) - {"_comment"}, pins)
        for pin in sorted(pins):
            repo, rev = pin.split("@")
            files = BG.pinned_files(repo, rev)
            self.assertIsNotNone(files, pin)
            for name, sha in files.items():
                self.assertRegex(sha, r"^[0-9a-f]{64}$", f"{pin} {name}")
            model = BG.model_files(files)
            self.assertIn("config.json", model, pin)
            shards = sorted(n for n in model if n.endswith(".safetensors"))
            if shards != ["model.safetensors"]:
                self.assertIn("model.safetensors.index.json", model, pin)
                total = {n.rsplit("-of-", 1)[1].split(".")[0] for n in shards}
                self.assertEqual(len(total), 1, f"{pin}: shards of different counts {shards}")
                n = int(total.pop())
                self.assertEqual(shards, [f"model-{i:05d}-of-{n:05d}.safetensors" for i in range(1, n + 1)], pin)
            for tok in ("tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt"):
                self.assertIn(tok, files, f"{pin}: tokenizer_pinned needs {tok}")


if __name__ == "__main__":
    unittest.main()
