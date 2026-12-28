"""Tests for deploy/tier1-latency (P-03): latency.py and build_gguf.py.

    HF_HUB_OFFLINE=1 LLAMA_CPP_DIR=<llama.cpp at LLAMA_CPP.lock, built> \
    LLAMA_CPP_PYTHON=<llama.cpp>/.venv-convert/bin/python \
        ladder-study/.venv-train/bin/python -m unittest discover -s ladder-study/deploy/tier1-latency -p 'test_latency.py'

Unit tests need only the main stack (numpy, scikit-learn); the LLM-arm tests need torch/transformers (``.venv-train``)
and skip otherwise. The llama.cpp integration test needs ``LLAMA_CPP_DIR`` and ``LLAMA_CPP_PYTHON`` (the converter
venv) and the cached Qwen3-0.6B tokenizer, and skips cleanly without them. It builds the smallest Qwen3 checkpoint
the converter takes (random weights, the cached Qwen3-0.6B tokenizer): the train tests' ``tiny_lm`` fixture has a
word-level tokenizer, which ``convert_hf_to_gguf.py`` cannot convert (it needs a known BPE pre-tokenizer).
"""

from __future__ import annotations

import contextlib
import copy
import hashlib
import io
import json
import os
import stat
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import latency as LT  # noqa: E402  (puts train/, eval/, track/, pilot/ on sys.path)
import build_gguf as BG  # noqa: E402
import test_classical as TC  # noqa: E402  (train/: the toy tier-1 records)
import tiny_lm  # noqa: E402  (train/)

C, H = LT.C, LT.H
TRAIN_STACK = tiny_lm.TRAIN_STACK
LLAMA_CPP_DIR = os.environ.get("LLAMA_CPP_DIR")
LLAMA_CPP_PYTHON = os.environ.get("LLAMA_CPP_PYTHON")
QWEN_REPO, QWEN_REV = "Qwen/Qwen3-0.6B", "c1899de289a04d12100db370d81485cdf75e47ca"
PINNED_VERSION = "version: 1.2.0-dev (build 13761, commit e87e6459b)\nbuilt with test"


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


class Tmp(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.root = Path(self._td.name)

    def tearDown(self):
        self._td.cleanup()


# --- pure helpers -------------------------------------------------------------------------

class Helpers(unittest.TestCase):
    def test_warmup_exclusion_and_statistics(self):
        rows = [{"index": i, "latency_ns": ns} for i, ns in enumerate([9e9, 8e9, 7e9, 1e6, 2e6, 3e6, 4e6, 10e6])]
        warm, timed = LT.split_warmup(rows, 3)
        self.assertEqual([r["index"] for r in warm], [0, 1, 2])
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
        with self.assertRaises(LT.Refused):
            LT.split_warmup(rows, -1)

    def test_rss_units(self):
        self.assertEqual(LT.maxrss_bytes(123456, "Darwin"), 123456)
        self.assertEqual(LT.maxrss_bytes(123456, "Linux"), 123456 * 1024)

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

    def test_ctx_sizing_and_refusal(self):
        self.assertEqual(LT.ctx_for([100, 700, 300], None), (768, 700))  # 701 + 64 = 765 -> 768
        self.assertEqual(LT.ctx_for([100], 2048), (2048, 100))
        self.assertEqual(LT.ctx_for([700], 701), (701, 700))
        with self.assertRaisesRegex(LT.Refused, "does not fit"):
            LT.ctx_for([700], 700)

    def test_pinned_commit(self):
        lock = LT.read_flat_lock()
        self.assertEqual(lock["tag"], "b13761")
        self.assertEqual(lock["commit"], "e87e6459b5c1c7cb0e4262b47b70b84c98eb032c")
        self.assertTrue(LT.check_pinned(PINNED_VERSION, lock, False))
        other = "version: 1.0 (build 9999, commit deadbeef1)"
        with self.assertRaisesRegex(LT.Refused, "not LLAMA_CPP.lock"):
            LT.check_pinned(other, lock, False)
        self.assertFalse(LT.check_pinned(other, lock, True))
        with self.assertRaises(LT.Refused):
            LT.check_pinned("no commit here", lock, False)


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

    def test_real_set_run_refused_while_not_frozen(self):
        """STUDY.lock's freeze fields are empty today: --real-set-run refuses (no real data is opened here: the
        candidates file is a synthetic copy of the toy val file)."""
        cand = self.root / "real" / "candidates.jsonl"
        TC.write_jsonl(cand, TC.read_lines(self.val))
        rc, err = run_main(["classical", "--run-dir", str(self.root / "nope"), "--items", str(cand),
                            "--out", str(self.root / "o"), "--real-set-run"])
        self.assertEqual(rc, 2)
        self.assertIn("not frozen", err)
        self.assertFalse((self.root / "o").exists())

    def test_real_set_run_refuses_a_file_not_matching_the_frozen_hash(self):
        cand = self.root / "real" / "candidates.jsonl"
        TC.write_jsonl(cand, TC.read_lines(self.val))
        filled = {"real_set_candidates_sha256": "0" * 64, "real_set_frozen": "2027-01-01"}
        import config
        with mock.patch.object(config, "read_lock", return_value=filled), \
                mock.patch.object(H, "_frozen_candidates_hash", return_value="0" * 64):
            self.refused(cand, "frozen hash", real=True)

    def test_without_real_set_run_a_real_path_is_refused(self):
        cand = self.root / "real" / "candidates.jsonl"
        TC.write_jsonl(cand, TC.read_lines(self.val))
        self.refused(cand, "real")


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

    def latency(self, out, run_dir=None, items=None, extra=()):
        return run_main(["classical", "--run-dir", str(run_dir or self.run_dir), "--items", str(items or self.val),
                         "--out", str(out), *extra])

    def test_end_to_end_with_baseline_child(self):
        out = self.root / "o1"
        rc, err = self.latency(out)
        self.assertEqual(rc, 0, err)
        s = json.loads((out / "summary.json").read_text())
        n = len(TC.read_lines(self.val))
        self.assertEqual(s["latency"]["n"], n - 3)
        self.assertEqual(len(s["warmup"]["ids"]), 3)
        self.assertEqual(s["items"]["ids"], [r["id"] for r in TC.read_lines(self.val)])
        rows = TC.read_lines(out / "latency.jsonl")
        self.assertEqual(len(rows), n)
        self.assertEqual([r["warmup"] for r in rows[:4]], [True, True, True, False])
        self.assertTrue(all(r["latency_ns"] > 0 for r in rows))
        mem = s["memory"]
        self.assertEqual(mem["primary"], "vmhwm" if sys.platform.startswith("linux") else "ru_maxrss")
        self.assertGreater(mem["peak_rss_bytes"], 10 * 2**20)
        self.assertGreater(mem["baseline"]["peak_rss_bytes"], 10 * 2**20)
        self.assertEqual(mem["model_increment_bytes"], mem["peak_rss_bytes"] - mem["baseline"]["peak_rss_bytes"])
        self.assertTrue(s["arm_config"]["temperature_applied"])
        # predictions: the saved model's own scoring (score_saved) on the same items
        preds = TC.read_lines(out / "predictions.jsonl")
        ref = C.score_saved(self.run_dir, TC.read_lines(self.val))
        for p, q, o in zip(preds, ref["p_temperature"], ref["orientation"]):
            self.assertAlmostEqual(p["p_causal"], float(q), places=12)
            self.assertEqual(p.get("orientation"), o)
        m = json.loads((out / "manifest.json").read_text())
        self.assertEqual(m["datasets"][0]["sha256"], s["items"]["sha256"])
        self.assertEqual(m["harness_summary"]["sha256"], LT.file_sha256(out / "harness_summary.json"))

    def test_predictions_deterministic(self):
        a, b = self.root / "a", self.root / "b"
        self.assertEqual(self.latency(a)[0], 0)
        self.assertEqual(self.latency(b, extra=("--warmup", "5"))[0], 0)
        self.assertEqual((a / "predictions.jsonl").read_bytes(), (b / "predictions.jsonl").read_bytes())

    def test_raw_run(self):
        out = self.root / "raw"
        self.assertEqual(self.latency(out, run_dir=self.raw_dir)[0], 0)
        self.assertFalse(json.loads((out / "summary.json").read_text())["arm_config"]["temperature_applied"])

    def test_existing_out_refused(self):
        out = self.root / "exists"
        out.mkdir()
        (out / "keep.txt").write_text("mine")
        rc, err = self.latency(out)
        self.assertEqual(rc, 2)
        self.assertIn("exists; choose another --out", err)
        self.assertEqual([p.name for p in out.iterdir()], ["keep.txt"])

    def test_saved_model_sha_mismatch_refused(self):
        import shutil
        rd = self.root / "tampered"
        shutil.copytree(self.run_dir, rd)
        f = next((rd / "model").glob("causal-*"))
        obj = __import__("pickle").loads(f.read_bytes())
        obj["model"].coef_ = obj["model"].coef_ * 2
        f.write_bytes(__import__("pickle").dumps(obj, protocol=5))
        rc, err = self.latency(self.root / "o", run_dir=rd)
        self.assertEqual(rc, 2)
        self.assertIn("does not match the sha256", err)
        self.assertFalse((self.root / "o").exists())

    def test_too_few_items_for_warmup(self):
        rc, err = self.latency(self.root / "o", extra=("--warmup", "1000"))
        self.assertEqual(rc, 2)
        self.assertIn("nothing left to time", err)

    def test_real_set_run_writes_no_predictions(self):
        """With the freeze fields mocked as filled and the frozen hash equal to the synthetic file's, the real-set
        run measures and writes latency and memory only."""
        cand = self.root / "real" / "candidates.jsonl"
        recs = TC.read_lines(self.val)
        recs[0]["tier0"] = {"settled": True, "action": "confirm"}  # a tier-0 record is skipped, not timed
        TC.write_jsonl(cand, recs)
        sha = hashlib.sha256(cand.read_bytes()).hexdigest()
        import config
        filled = {"real_set_candidates_sha256": sha, "real_set_frozen": "2027-01-01"}
        out = self.root / "real-out"
        with mock.patch.object(config, "read_lock", return_value=filled), \
                mock.patch.object(H, "_frozen_candidates_hash", return_value=sha):
            rc, err = self.latency(out, items=cand, extra=("--real-set-run",))
        self.assertEqual(rc, 0, err)
        self.assertEqual(sorted(p.name for p in out.iterdir()), ["latency.jsonl", "manifest.json", "summary.json"])
        s = json.loads((out / "summary.json").read_text())
        self.assertEqual(s["items"]["n_skipped_not_tier1"], 1)
        self.assertEqual(s["items"]["n"], len(recs) - 1)
        self.assertTrue(s["real_set_run"])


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
    def __init__(self, evaluated=None):
        self.bodies, self.evaluated = [], evaluated

    def completion(self, body):
        self.bodies.append(body)
        r = copy.deepcopy(CANNED)
        r["tokens_evaluated"] = self.evaluated if self.evaluated is not None else self.n
        return r


@unittest.skipUnless(TRAIN_STACK, tiny_lm.SKIP_REASON)
class ServerPostUnit(Tmp):
    def setUp(self):
        super().setUp()
        import prompts as P
        import tier1_llm as T1
        self.P, self.T1 = P, T1
        self.recs = rendered_records(4, ["toy-a"], seed=3)
        self.tok = tiny_lm.tokenizer_for([r["rendering"] for r in self.recs] + [P.LOGPROBS_SYSTEM] +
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
        import math
        self.assertAlmostEqual(mass, sum(math.exp(x) for x in (-0.4, -1.9, -2.0, -3.3, -5.5)), places=12)
        b = conn.bodies[0]
        self.assertEqual({k: b[k] for k in ("n_predict", "n_probs", "temperature", "cache_prompt")},
                         {"n_predict": 1, "n_probs": 10, "temperature": 0, "cache_prompt": True})
        self.assertIsInstance(b["prompt"], str)
        self.assertIn("<think>", b["prompt"])  # enable_thinking=False renders an empty think block
        self.assertEqual(sp.calls[0]["timings"]["prompt_ms"], 1.5)

    def test_undirected_makes_two_calls_and_cache_off(self):
        conn = FakeConn()
        sp = self.post_for(conn, cache=False)
        be = LT.llm_backend(sp.post, "gguf:x", None)
        rec = next(r for r in self.recs if r["undirected"]) if any(r["undirected"] for r in self.recs) else None
        if rec is None:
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


@unittest.skipUnless(TRAIN_STACK, tiny_lm.SKIP_REASON)
class LlmGuards(Tmp):
    def setUp(self):
        super().setUp()
        self.train, self.val = toy_split(self.root, n_val=8, n_val_scen=2)

    def llm(self, binary, out="o", items=None, extra=()):
        return run_main(["llm", "--gguf", str(self.root / "missing.gguf"), "--tokenizer", str(self.root),
                         "--llama-server", binary, "--items", str(items or self.val), "--out", str(self.root / out),
                         *extra])

    def test_unpinned_commit_refused(self):
        rc, err = self.llm(fake_binary(self.root, "version: 1.0 (build 9999, commit deadbeef1)"))
        self.assertEqual(rc, 2)
        self.assertIn("not LLAMA_CPP.lock", err)

    def test_allow_unpinned_gets_past_the_pin(self):
        rc, err = self.llm(fake_binary(self.root, "version: 1.0 (build 9999, commit deadbeef1)"),
                           extra=("--allow-unpinned",))
        self.assertEqual(rc, 2)
        self.assertIn("missing.gguf is not a file", err)

    def test_val_shots_refused(self):
        (self.root / "missing.gguf").write_bytes(b"x")
        rc, err = self.llm(fake_binary(self.root, PINNED_VERSION),
                           extra=("--shots", "4", "--shots-train", self.val))
        self.assertEqual(rc, 2)
        self.assertIn("not <split>/tier1/train.jsonl", err)

    def test_shot_among_the_items_refused(self):
        (self.root / "missing.gguf").write_bytes(b"x")
        rc, err = self.llm(fake_binary(self.root, PINNED_VERSION), items=self.train,
                           extra=("--shots", "4", "--shots-train", self.train))
        self.assertEqual(rc, 2)
        self.assertIn("val item ids", err)

    def test_given_ctx_too_small_refused(self):
        (self.root / "missing.gguf").write_bytes(b"x")
        tok = tiny_lm.tokenizer_for([r["rendering"] for r in TC.read_lines(self.val)])
        with mock.patch.object(LT, "load_tokenizer", return_value=tok):
            rc, err = self.llm(fake_binary(self.root, PINNED_VERSION), extra=("--ctx", "16"))
        self.assertEqual(rc, 2)
        self.assertIn("does not fit the longest prompt", err)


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

    @unittest.skipUnless(LLAMA_CPP_DIR, "LLAMA_CPP_DIR not set")
    def test_pinned_checkout_accepted(self):
        self.assertEqual(BG.check_checkout(Path(LLAMA_CPP_DIR), BG.read_lock()), BG.read_lock()["commit"])


# --- llama.cpp integration ---------------------------------------------------------------------------

def qwen_tokenizer_cached() -> bool:
    if not TRAIN_STACK:
        return False
    try:
        from transformers import AutoTokenizer
        AutoTokenizer.from_pretrained(QWEN_REPO, revision=QWEN_REV, local_files_only=True)
        return True
    except Exception:  # noqa: BLE001
        return False


INTEGRATION = bool(LLAMA_CPP_DIR and LLAMA_CPP_PYTHON) and qwen_tokenizer_cached()
INTEGRATION_SKIP = ("needs LLAMA_CPP_DIR (llama.cpp at LLAMA_CPP.lock, built), LLAMA_CPP_PYTHON (the converter venv), "
                    "torch/transformers and the cached Qwen3-0.6B tokenizer")


def tiny_qwen3_checkpoint(path: Path) -> None:
    """The smallest Qwen3 checkpoint the converter takes: random weights, the cached Qwen3-0.6B tokenizer."""
    import torch
    from transformers import AutoTokenizer, Qwen3Config, Qwen3ForCausalLM
    tok = AutoTokenizer.from_pretrained(QWEN_REPO, revision=QWEN_REV, local_files_only=True)
    torch.manual_seed(0)
    cfg = Qwen3Config(vocab_size=len(tok), hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, head_dim=16, max_position_embeddings=4096,
                      eos_token_id=tok.eos_token_id, bos_token_id=None, tie_word_embeddings=True)
    Qwen3ForCausalLM(cfg).save_pretrained(path)
    # the tokenizer files exactly as cached from the Hub (tok.save_pretrained under transformers 5 writes a
    # tokenizer_config.json the converter venv's transformers 4.x cannot read)
    from huggingface_hub import try_to_load_from_cache
    import shutil
    for name in ("tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt"):
        src = try_to_load_from_cache(QWEN_REPO, name, revision=QWEN_REV)
        if not isinstance(src, str):
            raise unittest.SkipTest(f"cached Qwen3-0.6B tokenizer file {name} not found")
        shutil.copyfile(src, path / name)


@unittest.skipUnless(INTEGRATION, INTEGRATION_SKIP)
class LlamaCppIntegration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._td = tempfile.TemporaryDirectory()
        cls.root = Path(cls._td.name)
        cls.ckpt = cls.root / "ckpt"
        tiny_qwen3_checkpoint(cls.ckpt)
        cls.build = BG.build(str(cls.ckpt), LLAMA_CPP_DIR, LLAMA_CPP_PYTHON, str(cls.root / "gguf"))
        cls.gguf = cls.root / "gguf" / "model-Q8_0.gguf"
        cls.server = str(Path(LLAMA_CPP_DIR) / "build" / "bin" / "llama-server")
        cls.train, cls.val = toy_split(cls.root, n_val=6, n_val_scen=2)

    @classmethod
    def tearDownClass(cls):
        cls._td.cleanup()

    def llm(self, out, extra=()):
        return run_main(["llm", "--gguf", str(self.gguf), "--tokenizer", str(self.ckpt), "--llama-server",
                         self.server, "--items", self.val, "--out", str(self.root / out), "--threads", "2", *extra])

    def test_build_record(self):
        b = json.loads((self.root / "gguf" / "build.json").read_text())
        self.assertEqual(b["llama_cpp_head"], LT.read_flat_lock()["commit"])
        self.assertEqual(b["outputs"]["q8_0"]["sha256"], LT.file_sha256(self.gguf))
        self.assertIn("model.safetensors", b["checkpoint_sha256"])
        self.assertEqual(b["commands"]["quantize"]["argv"][-1], "Q8_0")
        self.assertRegex(b["converter_python"]["pip_freeze_sha256"], r"^[0-9a-f]{64}$")

    def test_end_to_end_twice_deterministic(self):
        rc, err = self.llm("r1")
        self.assertEqual(rc, 0, err)
        rc, err = self.llm("r2")
        self.assertEqual(rc, 0, err)
        o1, o2 = self.root / "r1", self.root / "r2"
        self.assertEqual((o1 / "predictions.jsonl").read_bytes(), (o2 / "predictions.jsonl").read_bytes())
        s = json.loads((o1 / "summary.json").read_text())
        self.assertEqual(s["latency"]["n"], 3)
        self.assertTrue(s["confirmatory"])
        self.assertTrue(s["arm_config"]["cache_prompt"])
        self.assertEqual(s["arm_config"]["gguf_sha256"], LT.file_sha256(self.gguf))
        self.assertTrue(s["arm_config"]["props_build_info"].startswith("b13761-e87e6459b"))
        self.assertIn("-np", s["arm_config"]["server_argv"])
        mem = s["memory"]
        self.assertEqual(mem["exit_code"], 0)  # the server was stopped by SIGTERM and exited cleanly
        self.assertGreater(mem["peak_rss_bytes"], 5 * 2**20)
        rows = TC.read_lines(o1 / "latency.jsonl")
        self.assertEqual(len(rows), 6)
        for r, rec in zip(rows, TC.read_lines(self.val)):
            self.assertEqual(r["item_id"], rec["id"])
            self.assertEqual(r["n_calls"], 2 if rec["undirected"] else 1)
            self.assertTrue(all(c["timings"]["prompt_ms"] >= 0 for c in r["server"]))
        # predictions validate through the harness CLI and are bound to the manifest
        m = json.loads((o1 / "manifest.json").read_text())
        hs = json.loads((o1 / "harness_summary.json").read_text())
        self.assertEqual(hs["groups"][0]["n"], 6)
        self.assertEqual(m["harness_summary"]["sha256"], LT.file_sha256(o1 / "harness_summary.json"))
        self.assertTrue((o1 / "server.log").stat().st_size > 0)

    def test_4shot_and_cache_off(self):
        rc, err = self.llm("r4", extra=("--shots", "4", "--shots-train", self.train, "--cache-prompt", "off"))
        self.assertEqual(rc, 0, err)
        s = json.loads((self.root / "r4" / "summary.json").read_text())
        self.assertEqual(len(s["arm_config"]["shot_ids"]), 4)
        self.assertFalse(s["arm_config"]["cache_prompt"])
        rows = TC.read_lines(self.root / "r4" / "latency.jsonl")
        self.assertTrue(all(c["timings"]["cache_n"] == 0 for r in rows for c in r["server"]))


if __name__ == "__main__":
    unittest.main()
