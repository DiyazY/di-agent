"""The preference sampler (Task 1.7): draws from the SFT checkpoint that DPO reads, the
sampling record, and the sampling cost charged to the DPO arm."""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import time
import types
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import config as C  # noqa: E402
import dpo as D  # noqa: E402
import loop as L  # noqa: E402
import manifest as MF  # noqa: E402
import sample as SA  # noqa: E402
import sft  # noqa: E402
from test_dpo import DpoFixture, dead_pid, tier1_rows  # noqa: E402
from test_grpo import SNAPSHOTS, Scripted, Tier2Fixture, Untouchable, honest_review, labelgen_bin  # noqa: E402
from test_sft import RECORDS, write_jsonl  # noqa: E402
from tiny_lm import SKIP_REASON, TRAIN_STACK, corpus, tiny  # noqa: E402

import gate as G  # noqa: E402
import metrics as M  # noqa: E402
import prompts as P  # noqa: E402
import rollout as RO  # noqa: E402

SEED = 4


class TestTier1Outcome(unittest.TestCase):
    def test_read_as_the_decider_reads(self):
        causal, conf, und = RECORDS[0], RECORDS[1], RECORDS[3]  # gold: action A; action B; orientation C
        cases = [(causal, "action", "A", M.CORRECT), (causal, "action", "B", M.WRONG),
                 (causal, "action", "C", M.UNDECIDED_OUTCOME), (causal, "action", "the answer is A", M.UNDECIDED_OUTCOME),
                 (conf, "action", "B.", M.CORRECT), (conf, "action", "A", M.WRONG),
                 (und, "orientation", "C", M.CORRECT), (und, "orientation", "A", M.WRONG),
                 (und, "orientation", "", M.UNDECIDED_OUTCOME)]
        for rec, q, text, want in cases:
            with self.subTest(q=q, text=text):
                self.assertEqual(RO.tier1_outcome(rec, q, text), want)


class TestTier1RowReading(unittest.TestCase):
    def test_row_outcome_reads_the_first_generated_token(self):
        rec = RECORDS[0]  # action gold A
        real = RO.tier1_turn
        rows = {}
        for text, first in (("A", "A"), ("A", "<|im_end|>"), ("A,", "A"), ("\nA", "\n")):
            RO.tier1_turn = lambda policy, tok, r, q, seed, t=text, f=first: RO.Turn((1,), (2,), t, first_token=f)
            try:
                rows[(text, first)] = SA._tier1_row(None, None, rec, "action", 0, 0, {"dropped": {"think_tag": 0}})
            finally:
                RO.tier1_turn = real
        self.assertEqual({k: (r["first_token"], r["outcome"]) for k, r in rows.items()},
                         {("A", "A"): ("A", M.CORRECT), ("A", "<|im_end|>"): ("<|im_end|>", M.UNDECIDED_OUTCOME),
                          ("A,", "A"): ("A", M.CORRECT), ("\nA", "\n"): ("\n", M.UNDECIDED_OUTCOME)})


class TestDpoCharges(DpoFixture):
    """dpo.py's side: the sampling record must match the samples; the arm's ledger is charged in full."""

    def test_record_required_and_matched(self):
        run, _ = self.fake_sft_run()
        h = self.adapter(run)
        cfg = self.dcfg(run, tier1_rows(h))
        pairs, rep = D.build(cfg)
        self.assertEqual(rep["sampling"]["gpu_hours"], 0.0)
        side = D.sampling_record_path(cfg.preference_samples)
        good = json.loads(side.read_text())
        for name, edit in {"missing": None, "failed": {"status": "failed"},
                           "other bytes": {"samples_sha256": "0" * 64}, "other adapter": {"source_adapter_sha256": "f" * 64},
                           "other seed": {"seed": SEED + 1}, "other tier": {"tier": 2},
                           "negative hours": {"gpu_hours": -0.1}, "no hours": {"gpu_hours": None},
                           "a gate on tier 1": {"gate_pinned": True}, "no gate field": {"gate_pinned": "drop"}}.items():
            side.unlink(missing_ok=True)
            if edit is not None:
                rec = dict(good, **edit)
                if rec["gate_pinned"] == "drop":
                    del rec["gate_pinned"]
                D.write_sampling_record(cfg.preference_samples, rec)
            with self.subTest(name), self.assertRaises(D.SampleError):
                D.build(cfg)
        side.unlink(missing_ok=True)
        D.write_sampling_record(cfg.preference_samples, good)
        with self.assertRaises(FileExistsError):  # never overwritten
            D.write_sampling_record(cfg.preference_samples, good)

    def test_tier2_record_needs_the_pinned_gate(self):
        cfg = types.SimpleNamespace(tier=2, seed=SEED)
        path = self.samples([], name="t2.jsonl", gate_pinned=False)
        rec = json.loads(D.sampling_record_path(path).read_text())
        rec.update(tier=2, source_adapter_sha256="a" * 64)
        D.sampling_record_path(path).unlink()
        sha = hashlib.sha256(Path(path).read_bytes()).hexdigest()
        for pinned in (False, None, "yes"):
            D.sampling_record_path(path).unlink(missing_ok=True)
            D.write_sampling_record(path, dict(rec, gate_pinned=pinned))
            with self.subTest(pinned=pinned), self.assertRaises(D.SampleError):
                D.read_sampling_record(path, sha, "a" * 64, cfg)
        D.sampling_record_path(path).unlink()
        D.write_sampling_record(path, dict(rec, gate_pinned=True))
        D.read_sampling_record(path, sha, "a" * 64, cfg)

    def test_every_attempt_is_charged(self):
        run, _ = self.fake_sft_run()
        raw = self.draw(run, tier1_rows(self.adapter(run)))
        cfg = self.ledger(raw, gpu_hours=0.5, failed=(0.3, 0.2))
        _, rep = D.build(cfg)
        self.assertEqual((rep["sampling_ledger"]["attempts"], rep["sampling_ledger"]["failed"]), (3, 2))
        self.assertAlmostEqual(rep["sampling_ledger"]["gpu_hours"], 1.0)

    def test_unended_attempt_refused_until_recorded(self):
        run, _ = self.fake_sft_run()
        raw = self.draw(run, tier1_rows(self.adapter(run)))
        cfg = self.ledger(raw, gpu_hours=0.5, open_attempts=1)
        with self.assertRaises(D.SampleError) as cm:
            D.build(cfg)
        self.assertIn("--record-lost-attempt", str(cm.exception))
        with self.assertRaises(D.SampleError):  # the sampler cannot start a new attempt either
            D.begin_sampling(cfg, self.adapter(run), self.root / "samples" / "new.jsonl")
        with self.assertRaises(D.SampleError):  # only an unended attempt of this arm can be recorded
            D.record_lost_attempt(cfg, self.adapter(run), "fin", 0.1)
        D.record_lost_attempt(cfg, self.adapter(run), "open-0", 0.4)
        _, rep = D.build(cfg)
        self.assertAlmostEqual(rep["sampling_ledger"]["gpu_hours"], 0.9)

    def test_the_finished_attempt_names_these_samples(self):
        run, _ = self.fake_sft_run()
        raw = self.draw(run, tier1_rows(self.adapter(run)))
        cfg = self.ledger(raw)
        other = self.samples(tier1_rows(self.adapter(run)), name="other.jsonl")  # a second file, unaccounted
        with self.assertRaises(D.SampleError):
            D.build(C.make_config(dict(raw, preference_samples=other)))
        with self.assertRaises(D.SampleError):  # a second finished sampling is refused at the start
            D.begin_sampling(cfg, self.adapter(run), other)
        # two finished attempts in the ledger: refused
        lines = D.ledger_path(cfg).read_text().splitlines()
        D.ledger_path(cfg).write_text("\n".join(lines + [x.replace('"fin"', '"fin2"') for x in lines]) + "\n")
        with self.assertRaises(D.SampleError):
            D.build(cfg)
        # no ledger at all: refused
        D.ledger_path(cfg).unlink()
        with self.assertRaises(D.SampleError):
            D.build(cfg)

    def test_record_and_ledger_must_agree(self):
        run, _ = self.fake_sft_run()
        raw = self.draw(run, tier1_rows(self.adapter(run)))
        cfg = C.make_config(raw)
        D.build(cfg)
        led = D.ledger_path(cfg)
        good = led.read_text()
        for name, text in {"hours": good.replace('"gpu_hours": 0.0', '"gpu_hours": 0.5'),
                           "attempt": good.replace('"fin"', '"other"')}.items():
            led.write_text(text)
            with self.subTest(name), self.assertRaises(D.SampleError):
                D.build(cfg)
            rec = json.loads(D.sampling_record_path(cfg.preference_samples).read_text())
            with self.subTest(name + " (sampling_charge itself)"), self.assertRaises(D.SampleError):
                D.sampling_charge(cfg, self.adapter(run), cfg.preference_samples,
                                  hashlib.sha256(Path(cfg.preference_samples).read_bytes()).hexdigest(), rec)

    def test_a_corrupt_ledger_line_names_the_repair(self):
        run, _ = self.fake_sft_run()
        raw = self.draw(run, tier1_rows(self.adapter(run)))
        cfg = C.make_config(raw)
        led = D.ledger_path(cfg)
        led.write_text(led.read_text() + '{"event": "started", "attem')  # an interrupted write
        n = len(led.read_text().splitlines())
        for call in (lambda: D.build(cfg), lambda: D.begin_sampling(cfg, self.adapter(run), "x.jsonl")):
            with self.assertRaises(D.SampleError) as cm:
                call()
            self.assertIn(f"{led}:{n}", str(cm.exception))
            self.assertIn("repair it by hand from the sampling records", str(cm.exception))

    def test_the_ledger_is_locked_around_read_check_append(self):
        run, _ = self.fake_sft_run()
        raw = self.draw(run, tier1_rows(self.adapter(run)))
        cfg = C.make_config(raw)
        D.ledger_path(cfg).unlink()
        lock = D.ledger_path(cfg).with_name(D.LEDGER_NAME + ".lock")
        holder = subprocess.Popen([sys.executable, "-c", "import fcntl, sys, time\n"
                                   f"f = open({str(lock)!r}, 'a'); fcntl.flock(f, fcntl.LOCK_EX)\n"
                                   "print('locked', flush=True); time.sleep(1.0)"], stdout=subprocess.PIPE, text=True)
        self.assertEqual(holder.stdout.readline().strip(), "locked")
        t0 = time.monotonic()
        D.begin_sampling(cfg, self.adapter(run), cfg.preference_samples)
        waited = time.monotonic() - t0
        holder.wait()
        holder.stdout.close()
        self.assertGreater(waited, 0.5)  # it waited for the other holder before reading
        with self.assertRaises(D.SampleError):  # and a second sampler then sees the first one's started event
            D.begin_sampling(cfg, self.adapter(run), cfg.preference_samples)

    def test_a_copied_sft_run_is_refused(self):
        run, _ = self.fake_sft_run()
        copy = self.root / "sft-copy"
        shutil.copytree(run, copy)
        raw = self.draw(run, tier1_rows(self.adapter(run)))
        with self.assertRaises(L.WarmStartError) as cm:
            L.check_warm_start(C.make_config(dict(raw, warm_start_adapter=str(copy))))
        self.assertIn("copied or moved", str(cm.exception))
        L.check_warm_start(C.make_config(raw))

    def test_no_budget_left_refused_before_model_work(self):
        run, m = self.fake_sft_run()
        raw = self.draw(run, tier1_rows(self.adapter(run)))
        self.ledger(raw, gpu_hours=0.5, failed=(2.0 - m["gpu_hours"] - 0.5,))  # all of cap - warm
        p = self.root / "dpo-nobudget.json"
        p.write_text(json.dumps(raw), encoding="utf-8")
        with self.assertRaises(D.SampleError) as cm:
            D.main(["--config", str(p), "--out", str(self.root / "nobudget")], model=Untouchable(),
                   tokenizer=Untouchable())
        self.assertIn("no DPO step fits", str(cm.exception))
        self.assertFalse((self.root / "nobudget").exists())


@unittest.skipUnless(TRAIN_STACK, SKIP_REASON)
class TestTier1Sampler(DpoFixture):
    EXTRA = ["A", "B", "C", "A."]

    def setUp(self):
        super().setUp()
        self.one = write_jsonl(self.root / "one" / "tier1" / "train.jsonl", RECORDS[:1])  # one directed record

    def base(self):
        return tiny(corpus(sft.build(C.make_config(self.raw()))) + self.EXTRA)

    def sft_run(self, data):
        out = self.root / "sft"
        model, tok = self.base()
        with contextlib.redirect_stdout(io.StringIO()):
            sft.main(["--config", self.config_file(train_data=[data]), "--out", str(out)], model=model, tokenizer=tok)
        return out

    def sample_raw(self, run, data, name):
        m = json.loads((run / MF.MANIFEST_NAME).read_text())
        (self.root / "samples").mkdir(exist_ok=True)
        return self.raw(technique="dpo", train_data=[data], warm_start_adapter=str(run),
                        warm_start_gpu_hours=m["gpu_hours"], preference_samples=str(self.root / "samples" / name))

    def ledger_events(self, run):
        return [json.loads(x) for x in (run / D.LEDGER_NAME).read_text().splitlines()]

    def test_five_samples_dpo_accepts(self):
        run = self.sft_run(self.one)
        raw = self.sample_raw(run, self.one, "t1.jsonl")
        model, tok = self.base()
        p = self.root / "sample-cfg.json"
        p.write_text(json.dumps(raw), encoding="utf-8")
        with contextlib.redirect_stdout(io.StringIO()):
            SA.main(["--config", str(p), "--samples-per-prompt", "5", "--max-new-tokens", "3"], model=model,
                    tokenizer=tok)
        rec = json.loads(D.sampling_record_path(raw["preference_samples"]).read_text())
        cfg = C.make_config(raw)  # now the DPO arm's config: the file exists
        hashes = {}
        rows = D.read_samples(cfg.preference_samples, hashes)
        warm = L.check_warm_start(cfg, {L.hash_key(self.one): hashlib.sha256(Path(self.one).read_bytes()).hexdigest()})
        self.assertEqual((rec["counts"]["drawn"], rec["counts"]["written"], len(rows)), (5, 5, 5))  # nothing dropped
        records = {r["id"]: r for r in sft.read_records(cfg)}
        for i, row in enumerate(rows):
            D.check_sample(row, cfg, warm.adapter_sha256, records.get(row["item_id"]), f"row {i}")
        self.assertEqual([r["sample"] for r in rows], list(range(5)))
        self.assertEqual({r["source_adapter_sha256"] for r in rows}, {warm.adapter_sha256})
        for row in rows:  # the outcome is the decider's reading of the first generated token, as DPO recomputes it
            self.assertTrue(row["completion"].startswith(row["first_token"]) or row["first_token"] == tok.eos_token)
            self.assertEqual(row["outcome"], RO.tier1_outcome(records[row["item_id"]], row["question"],
                                                              row["completion"], row["first_token"]))
        sha = hashes[L.hash_key(cfg.preference_samples)]
        D.read_sampling_record(cfg.preference_samples, sha, warm.adapter_sha256, cfg)
        self.assertEqual((rec["status"], rec["samples_per_prompt"], rec["temperature"], rec["max_new_tokens"],
                          rec["stopped_by"], rec["items"], rec["items_done"], rec["gate_pinned"]),
                         ("finished", 5, 1.0, 3, "max_steps", 1, 1, None))
        self.assertGreater(rec["gpu_hours"], 0)
        self.assertEqual(rec["device"], {"requested": "auto", "resolved": C.resolve_device("auto"),
                                         "class": "cuda-or-cpu", "dtype": "float32"})
        ev = self.ledger_events(run)
        self.assertEqual([(e["event"], e.get("status")) for e in ev], [("started", None), ("ended", "finished")])
        self.assertEqual(D.sampling_charge(cfg, warm.adapter_sha256, cfg.preference_samples, sha, rec)["gpu_hours"],
                         rec["gpu_hours"])
        # a second sampling of the arm is refused, under any samples path (no best-of-N)
        raw2 = self.sample_raw(run, self.one, "t1-again.jsonl")
        model, tok = self.base()
        with self.assertRaises(D.SampleError):
            SA.draw(C.make_config(raw2, sampling=True), samples_per_prompt=5, max_new_tokens=3, model=model,
                    tokenizer=tok)
        self.assertFalse(Path(raw2["preference_samples"]).exists())
        with self.assertRaises(C.ConfigError):  # never overwritten
            C.make_config(raw, sampling=True)

    def test_policy_draws_are_deterministic(self):
        model, tok = self.base()
        pol = RO.HfPolicy(model, tok, 0.8, 6)
        ctx = RO.context_ids(tok, sft.decide_messages(RECORDS[0], "action"))
        a, b = pol.generate(ctx, 11), pol.generate(ctx, 11)
        self.assertEqual(a, b)
        self.assertNotEqual({tuple(pol.generate(ctx, s)[0]) for s in range(6)}, {tuple(a[0])})

    def test_failed_attempt_is_charged_with_the_rerun(self):
        run = self.sft_run(self.one)
        raw = self.sample_raw(run, self.one, "t1.jsonl")
        clock = [0.0]
        real = RO.tier1_turn
        calls = [0]

        def flaky(*a, **kw):
            calls[0] += 1
            clock[0] += 0.1 * 3600
            if calls[0] == 3:
                raise RuntimeError("out of memory")
            return real(*a, **kw)

        RO.tier1_turn = flaky
        try:
            model, tok = self.base()
            with self.assertRaises(RuntimeError):
                SA.draw(C.make_config(raw, sampling=True), samples_per_prompt=5, max_new_tokens=2, model=model,
                        tokenizer=tok, clock=lambda: clock[0])
            self.assertFalse(Path(raw["preference_samples"]).exists())
            ev = self.ledger_events(run)
            self.assertEqual([(e["event"], e.get("status")) for e in ev], [("started", None), ("ended", "failed")])
            self.assertAlmostEqual(ev[1]["gpu_hours"], 0.3)
            model, tok = self.base()
            rec = SA.draw(C.make_config(raw, sampling=True), samples_per_prompt=5, max_new_tokens=2, model=model,
                          tokenizer=tok, clock=lambda: clock[0])
        finally:
            RO.tier1_turn = real
        self.assertAlmostEqual(rec["gpu_hours"], 0.5)
        cfg = C.make_config(raw)
        sha = hashlib.sha256(Path(cfg.preference_samples).read_bytes()).hexdigest()
        charge = D.sampling_charge(cfg, json.loads((run / MF.MANIFEST_NAME).read_text())["training"]["adapter_sha256"],
                                   cfg.preference_samples, sha, rec)
        self.assertAlmostEqual(charge["gpu_hours"], 0.8)  # the failed 0.3 and the finished 0.5
        self.assertEqual((charge["attempts"], charge["failed"]), (2, 1))

    def test_a_crash_that_wrote_nothing_blocks_until_recorded(self):
        run = self.sft_run(self.one)
        raw = self.sample_raw(run, self.one, "t1.jsonl")
        cfg = C.make_config(raw, sampling=True)
        adapter = json.loads((run / MF.MANIFEST_NAME).read_text())["training"]["adapter_sha256"]
        attempt = D.begin_sampling(cfg, adapter, cfg.preference_samples)  # then the process died
        model, tok = self.base()
        with self.assertRaises(D.SampleError) as cm:
            SA.draw(cfg, samples_per_prompt=1, max_new_tokens=2, model=model, tokenizer=tok)
        self.assertIn(attempt, str(cm.exception))
        self.assertNotIn("remove", str(cm.exception))  # never advice to delete charged hours
        p = self.root / "cfg-lost.json"
        p.write_text(json.dumps(raw), encoding="utf-8")
        lost = ["--config", str(p), "--record-lost-attempt", attempt, "--gpu-hours"]
        with self.assertRaises(D.SampleError) as cm:  # its process (this one) is alive: not lost
            SA.main(lost + ["0.25"])
        self.assertIn("still running", str(cm.exception))
        led = run / D.LEDGER_NAME
        led.write_text(led.read_text().replace(f'"pid": {os.getpid()}', f'"pid": {dead_pid()}'))  # it died
        for h in ("0", "-1", "nan", "inf"):
            with self.subTest(gpu_hours=h), self.assertRaises(D.SampleError):
                SA.main(lost + [h])
        with contextlib.redirect_stdout(io.StringIO()):
            SA.main(lost + ["0.25"])
        with self.assertRaises(D.SampleError):  # recorded once: it has an end now
            SA.main(lost + ["0.25"])
        rec = SA.draw(cfg, samples_per_prompt=1, max_new_tokens=2, model=model, tokenizer=tok)
        sha = hashlib.sha256(Path(cfg.preference_samples).read_bytes()).hexdigest()
        charge = D.sampling_charge(C.make_config(raw), adapter, cfg.preference_samples, sha, rec)
        self.assertAlmostEqual(charge["gpu_hours"], 0.25 + rec["gpu_hours"])

    def test_a_dropped_draw_does_not_finish(self):
        run = self.sft_run(self.one)
        raw = self.sample_raw(run, self.one, "t1.jsonl")
        real = RO.tier1_turn

        def thinking(*a, **kw):
            t = real(*a, **kw)
            return RO.Turn(t.context_ids, t.gen_ids, "<think> hm </think> A", t.gen_logprobs)

        calls = []
        real_thinking = thinking

        def counted(*a, **kw):
            calls.append(1)
            return real_thinking(*a, **kw)

        RO.tier1_turn = counted
        try:
            model, tok = self.base()
            with self.assertRaises(D.SampleError) as cm:
                SA.draw(C.make_config(raw, sampling=True), samples_per_prompt=5, max_new_tokens=2, model=model,
                        tokenizer=tok)
            self.assertEqual(len(calls), 1)  # failed at the first such draw, not after the run
            self.assertIn("1 such draw(s) of 1 drawn", str(cm.exception))
            self.assertFalse(Path(raw["preference_samples"]).exists())
            self.assertEqual(self.ledger_events(run)[-1]["status"], "failed")  # charged all the same
        finally:
            RO.tier1_turn = real

    def test_nothing_drawn_is_failed(self):
        run = self.sft_run(self.one)
        raw = self.sample_raw(run, self.one, "t1.jsonl")
        clock = [0.0]
        real = SA.load_adapter

        def slow_load(model, warm):
            clock[0] += 3.0 * 3600  # loading took the whole cap: no item fits
            return real(model, warm)

        SA.load_adapter = slow_load
        try:
            model, tok = self.base()
            with self.assertRaises(D.SampleError):
                SA.draw(C.make_config(raw, sampling=True), samples_per_prompt=2, max_new_tokens=2, model=model,
                        tokenizer=tok, clock=lambda: clock[0])
        finally:
            SA.load_adapter = real
        self.assertFalse(Path(raw["preference_samples"]).exists())
        ev = self.ledger_events(run)[-1]
        self.assertEqual((ev["status"], ev["gpu_hours"]), ("failed", 3.0))  # charged, and the arm is not locked
        model, tok = self.base()
        rec = SA.draw(C.make_config(raw, sampling=True), samples_per_prompt=1, max_new_tokens=2, model=model,
                      tokenizer=tok, allow_drops=True)
        self.assertEqual(rec["status"], "finished")

    def test_cap_stops_sampling_and_dpo_is_charged(self):
        run = self.sft_run(self.t1_path)
        raw = self.sample_raw(run, self.t1_path, "capped.jsonl")
        model, tok = self.base()
        clock = [0.0]
        real = RO.tier1_turn

        def slow(*a, **kw):
            clock[0] += 0.15 * 3600  # two draws per item: 0.3 GPU-h an item
            return real(*a, **kw)

        RO.tier1_turn = slow
        try:
            rec = SA.draw(C.make_config(raw, sampling=True), samples_per_prompt=2, max_new_tokens=2, model=model,
                          tokenizer=tok, clock=lambda: clock[0], allow_drops=True)  # the random model may say <think>
        finally:
            RO.tier1_turn = real
        # cap 2.0 less a tiny warm start: six 0.3 GPU-h items fit (1.8); a seventh (2.1) would pass the cap
        self.assertEqual((rec["items"], rec["items_done"], rec["stopped_by"]), (8, 6, "cap"))
        self.assertAlmostEqual(rec["gpu_hours"], 1.8)
        self.assertEqual(rec["counts"]["drawn"], 12)
        rows = [json.loads(x) for x in Path(raw["preference_samples"]).read_text().splitlines()]
        h = rows[0]["source_adapter_sha256"]
        # the DPO arm is charged the 1.8 GPU-h before step 1. The first step's length is unknown
        # (budget.run_steps always takes it), so it runs and overruns; the overrun is recorded
        man = self.dpo_with_sampling(run, tier1_rows(h), sampling_gpu_hours=rec["gpu_hours"])
        self.assertEqual((man["training"]["steps"], man["training"]["stopped_by"], man["budget"]["overran"]),
                         (1, "cap", True))
        # sampling that spent the whole cap is refused before any model work
        with self.assertRaises(D.SampleError):
            self.dpo_with_sampling(run, tier1_rows(h), sampling_gpu_hours=2.0, out="dpo-all")
        self.assertFalse((self.root / "dpo-all").exists())
        man = self.dpo_with_sampling(run, tier1_rows(h), sampling_gpu_hours=0.8, out="dpo-08")
        # 0.8 pre-charged + 0.4 GPU-h steps within 2.0 − warm: two steps (1.6), a third (2.0) would pass
        self.assertEqual((man["training"]["steps"], man["training"]["stopped_by"]), (2, "cap"))
        self.assertAlmostEqual(man["gpu_hours"], 1.6)
        self.assertEqual(man["budget"]["pre_charged_gpu_hours"], 0.8)
        self.assertEqual(man["data"]["sampling_ledger"]["gpu_hours"], 0.8)

    def test_zero_steps_is_never_finished(self):
        run = self.sft_run(self.t1_path)
        h = json.loads((run / MF.MANIFEST_NAME).read_text())["training"]["adapter_sha256"]

        def setup_eats_the_cap(model_, tok_, data, cfg, clock):
            clock[0] += 2.0 * 3600  # model load and the reference pass took the whole cap
            return D.dpo_step(model_, tok_, data, cfg)

        with self.assertRaises(L.NoStepsError):
            self.dpo_with_sampling(run, tier1_rows(h), sampling_gpu_hours=0.1, out="dpo-zero",
                                   make_step=setup_eats_the_cap)
        man = json.loads((self.root / "dpo-zero" / MF.MANIFEST_NAME).read_text())
        self.assertEqual((man["status"], man["training"]["steps"]), ("failed", 0))

    def dpo_with_sampling(self, run, rows, sampling_gpu_hours, out="dpo", make_step=None):
        m = json.loads((run / MF.MANIFEST_NAME).read_text())
        name = f"samples-{out}.jsonl"
        path = self.samples(rows, name=name, sampling_gpu_hours=sampling_gpu_hours)
        raw = self.raw(technique="dpo", warm_start_adapter=str(run), warm_start_gpu_hours=m["gpu_hours"],
                       preference_samples=path, max_steps=50)
        self.ledger(raw)
        p = self.root / f"dpo-{out}.json"
        p.write_text(json.dumps(raw), encoding="utf-8")
        model, tok = self.base()
        clock = [0.0]

        def timed(model_, tok_, data, cfg):
            inner = make_step(model_, tok_, data, cfg, clock) if make_step else D.dpo_step(model_, tok_, data, cfg)

            def step(n):
                clock[0] += 0.4 * 3600
                return inner(n)
            return step

        with contextlib.redirect_stdout(io.StringIO()):
            D.main(["--config", str(p), "--out", str(self.root / out)], model=model, tokenizer=tok,
                   make_step=timed, clock=lambda: clock[0])
        return json.loads((self.root / out / MF.MANIFEST_NAME).read_text())

    def test_refusals_before_model_work(self):
        run = self.sft_run(self.one)
        raw = self.sample_raw(run, self.one, "x.jsonl")
        with self.assertRaises(C.ConfigError):  # a grpo config is not sampled for
            C.make_config(dict(raw, technique="grpo", preference_samples=None), sampling=True)
        bad = dict(raw, preference_samples=str(self.root / "val" / "x.jsonl"))
        p = self.root / "bad.json"
        p.write_text(json.dumps(bad), encoding="utf-8")
        with self.assertRaises(C.ConfigError):
            SA.main(["--config", str(p)], model=Untouchable(), tokenizer=Untouchable())
        for n in (0, -1):  # never replaced by the default
            with self.subTest(max_new_tokens=n), self.assertRaises(ValueError):
                SA.draw(C.make_config(raw, sampling=True), max_new_tokens=n, model=Untouchable(),
                        tokenizer=Untouchable())
        self.edit_manifest(run, technique="distill")
        with self.assertRaises(L.WarmStartError):
            SA.draw(C.make_config(raw, sampling=True), model=Untouchable(), tokenizer=Untouchable())
        self.assertFalse(Path(raw["preference_samples"]).exists())
        self.assertFalse((run / D.LEDGER_NAME).exists())  # nothing started


@unittest.skipUnless(TRAIN_STACK, SKIP_REASON)
class TestTier2Sampler(Tier2Fixture):
    n_review, n_explain = 1, 0

    def setUp(self):
        super().setUp()
        self.bin = labelgen_bin()

    def sample_raw(self, run, name):
        m = json.loads((run / MF.MANIFEST_NAME).read_text())
        (self.root / "samples").mkdir(exist_ok=True)
        return self.raw(technique="dpo", warm_start_adapter=str(run), warm_start_gpu_hours=m["gpu_hours"],
                        preference_samples=str(self.root / "samples" / name))

    def check_rows(self, raw, adapter):
        cfg = C.make_config(raw)
        records = {r["id"]: r for r in sft.read_records(cfg)}
        rows = D.read_samples(cfg.preference_samples)
        for i, row in enumerate(rows):
            D.check_sample(row, cfg, adapter, records.get(row["item_id"]), f"row {i}")
        return rows

    def test_five_samples_dpo_accepts(self):
        run, sft_man = self.sft_run()
        raw = self.sample_raw(run, "t2.jsonl")
        model, tok = self.base()
        rec = SA.draw(C.make_config(raw, sampling=True), samples_per_prompt=5, max_new_tokens=4, labelgen=self.bin,
                      snapshots=SNAPSHOTS, model=model, tokenizer=tok, allow_unpinned_gate=True)
        self.assertEqual((rec["counts"]["drawn"], rec["counts"]["written"]), (5, 5))
        rows = self.check_rows(raw, sft_man["training"]["adapter_sha256"])
        self.assertEqual(len(rows), 5)
        self.assertEqual(rec["labelgen"]["sha256"], hashlib.sha256(Path(self.bin).read_bytes()).hexdigest())
        self.assertEqual(rec["registries"], {"review": sorted(D.registry_tool_names("review"))})
        for row in rows:
            self.assertEqual(sorted(t["function"]["name"] for t in row["tools"]), sorted(D.registry_tool_names("review")))
            self.assertNotIn("violation", json.dumps(row))
        # the test opted out of the pinned gate: recorded, and DPO refuses such samples
        self.assertIs(rec["gate_pinned"], False)
        cfg = C.make_config(raw)
        with self.assertRaises(D.SampleError):
            D.read_sampling_record(cfg.preference_samples, rec["samples_sha256"],
                                   sft_man["training"]["adapter_sha256"], cfg)

    def test_unpinned_gate_and_held_out_inputs_refused_before_model_work(self):
        run, _ = self.sft_run()
        raw = self.sample_raw(run, "t2.jsonl")
        cfg = C.make_config(raw, sampling=True)
        with self.assertRaises(RO.GateNotPinned):
            SA.draw(cfg, labelgen=self.bin, snapshots=SNAPSHOTS, model=Untouchable(), tokenizer=Untouchable())
        held = self.root / "data" / "test" / "snapshots"
        held.mkdir(parents=True)
        with self.assertRaises(C.ConfigError):
            SA.draw(cfg, labelgen=self.bin, snapshots=str(held), model=Untouchable(), tokenizer=Untouchable(),
                    allow_unpinned_gate=True)
        val = self.root / "val" / "explain.md"
        val.parent.mkdir()
        val.write_text("x")
        p = self.root / "cfg-t2.json"
        p.write_text(json.dumps(raw), encoding="utf-8")
        with self.assertRaises(C.ConfigError):
            SA.main(["--config", str(p), "--labelgen", self.bin, "--snapshots", SNAPSHOTS, "--explain-prompt",
                     str(val)], model=Untouchable(), tokenizer=Untouchable(), allow_unpinned_gate=True)
        self.assertFalse((run / D.LEDGER_NAME).exists())

    def test_scripted_episode_rows(self):
        """Episodes as the loop ran them are rows DPO accepts: tool-using, budget-exhausted and no-answer ones."""
        run, sft_man = self.sft_run()
        h = sft_man["training"]["adapter_sha256"]
        raw = self.sample_raw(run, "scripted.jsonl")
        cfg = C.make_config(raw, sampling=True)
        _, tok = self.base()
        p = RO.tier2_prompt(self.tasks[0], None, self.bin, SNAPSHOTS)
        gate = G.LabelgenGate(self.bin)
        counts = {"dropped": {"think_tag": 0}}
        turns, _ = honest_review(self.bin, self.tasks[0])
        row = SA._tier2_row(Scripted(tok, turns), tok, p, 0, 1, self.bin, SNAPSHOTS, gate, cfg, counts)
        self.assertEqual((row["gate_passed"], row["outcome"]), (True, "correct"))
        defer, _ = honest_review(self.bin, self.tasks[0], "defer")
        row2 = SA._tier2_row(Scripted(tok, defer), tok, p, 1, 1, self.bin, SNAPSHOTS, gate, cfg, counts)
        self.assertEqual((row2["gate_passed"], row2["outcome"]), (True, "undecided"))
        # the budget used up on get_property of both ends and get_state, then the correct cited answer:
        # a gate-passing correct episode, kept (it is a chosen sample)
        honest, _ = honest_review(self.bin, self.tasks[0])
        get = '<tool_call>{"name": "get_state", "arguments": {}}</tool_call>'
        row3 = SA._tier2_row(Scripted(tok, [honest[0]] + [get] * 4 + [honest[1]]), tok, p, 2, 1, self.bin, SNAPSHOTS,
                             gate, cfg, counts)
        self.assertEqual(row3["messages"][-2], {"role": "user", "content": P.NO_MORE_CALLS})
        self.assertEqual((row3["gate_passed"], row3["outcome"]), (True, "correct"))
        # tools called again past the budget: no answer, the gate fails it (a rejected sample)
        row4 = SA._tier2_row(Scripted(tok, [get] * 7), tok, p, 3, 1, self.bin, SNAPSHOTS, gate, cfg, counts)
        self.assertEqual(row4["messages"][-1]["content"], D.OVER_BUDGET)
        self.assertFalse(row4["gate_passed"])
        # an empty answer: no answer, gate fails
        row5 = SA._tier2_row(Scripted(tok, [""]), tok, p, 4, 1, self.bin, SNAPSHOTS, gate, cfg, counts)
        self.assertFalse(row5["gate_passed"])
        self.assertEqual(counts["dropped"], {"think_tag": 0})
        rows = [dict(r, source_adapter_sha256=h, seed=SEED) for r in (row, row2, row3, row4, row5)]
        Path(cfg.preference_samples).write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        self.assertEqual(len(self.check_rows(raw, h)), 5)
        self.assertEqual([m["role"] for m in row["messages"]], ["assistant", "tool", "tool", "assistant"])
        # the schema holds the loop's turns exactly: anything else past the budget is refused
        dcfg = C.make_config(raw)
        rec = self.tasks[0]
        for name, msgs in {
            "other user text": row3["messages"][:-2] + [{"role": "user", "content": "please"}, row3["messages"][-1]],
            "budget turn too early": row["messages"][:3] + [{"role": "user", "content": P.NO_MORE_CALLS},
                                                            row["messages"][-1]],
            "two answers after it": row3["messages"] + [row3["messages"][-1]],
            "no budget turn": row3["messages"][:-2] + [row3["messages"][-1]],
            "a real tool answer past the budget": row4["messages"][:-1] + [dict(row4["messages"][-1],
                                                                                content='{"value": 1}')],
            # round 2: tool turns are tied to the calls they answer
            "tool results without a call": [m for m in row3["messages"] if m["role"] != "assistant"
                                            or not m.get("tool_calls")],
            "one call, six results": [row4["messages"][0]] + [dict(row4["messages"][1])] * 6
                                     + row4["messages"][12:14] + [row3["messages"][-1]],
            "tool_calls not a list": [dict(row["messages"][0], tool_calls="rm -rf")] + row["messages"][1:],
            "an empty tool_calls list": [dict(row["messages"][0], tool_calls=[])] + row["messages"][1:],
            "a malformed call": [dict(row["messages"][0], tool_calls=[{"function": "get_state"}] * 2)]
                                + row["messages"][1:],
            "the over-budget error within the budget": [row["messages"][0], dict(row["messages"][1],
                                                                                 content=D.OVER_BUDGET)]
                                                       + row["messages"][2:],
            "a free-text tool result": [row["messages"][0], dict(row["messages"][1], content="all good")]
                                       + row["messages"][2:],
            "a result answering another call id": [row["messages"][0], dict(row["messages"][1], tool_call_id="x")]
                                                  + row["messages"][2:],
            "results out of order": [row["messages"][0], row["messages"][2], row["messages"][1]]
                                    + row["messages"][3:],
            "ends in tool results": row["messages"][:3],
            "an answer in the middle": [row["messages"][-1]] + row["messages"],
        }.items():
            with self.subTest(name), self.assertRaises(D.SampleError):
                D.check_sample(dict(rows[2], messages=msgs), dcfg, h, rec, name)


if __name__ == "__main__":
    unittest.main()
