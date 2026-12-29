"""DPO (Task 1.7): the warm start, the samples schema, the pair rule, the loss, a run."""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import math
import random
import shutil
import socket
import subprocess
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import copy  # noqa: E402

import budget as B  # noqa: E402
import config as C  # noqa: E402
import dpo as D  # noqa: E402
import loop as L  # noqa: E402
import manifest as MF  # noqa: E402
import sft  # noqa: E402
from test_sft import RECORDS, Fixture, t2_review, write_jsonl  # noqa: E402
from tiny_lm import SKIP_REASON, TRAIN_STACK, corpus, tiny  # noqa: E402

R = RECORDS
SEED = 4  # Fixture.raw's seed
def tool(name):
    return {"type": "function", "function": {"name": name, "parameters": {"type": "object"}}}


TOOLS = [tool(n) for n in C.read_lock()["tier2_tools"].strip("[]").replace(" ", "").split(",")]  # registry "review"
OTHER = "f" * 64


def s1(rec, question, sample, completion, outcome, adapter, seed=SEED, **kw):
    """A tier-1 sample; ``first_token`` defaults to the completion's first word (the tiny
    word-level tokenizer's first token; the stop token for an empty completion)."""
    words = completion.split()
    s = {"item_id": rec["id"], "tier": 1, "question": question, "sample": sample, "completion": completion,
         "first_token": words[0] if words else "<|im_end|>", "gate_passed": None, "outcome": outcome,
         "source_adapter_sha256": adapter, "seed": seed}
    s.update(kw)
    return s


def s2(task, sample, gate, outcome, adapter, answer="confirm", seed=SEED, **kw):
    msgs = [{"role": "assistant", "content": "",
             "tool_calls": [{"id": "c1", "type": "function",
                             "function": {"name": "get_property", "arguments": '{"id":"m1"}'}}]},
            {"role": "tool", "content": '{"value":0.5}', "tool_call_id": "c1"},
            {"role": "assistant", "content": '{"suggested_action":"%s"}' % answer}]
    s = {"item_id": task["id"], "tier": 2, "sample": sample, "messages": msgs, "tools": TOOLS, "gate_passed": gate,
         "outcome": outcome, "source_adapter_sha256": adapter, "seed": seed}
    s.update(kw)
    return s


def dead_pid() -> int:
    """The pid of a process that has exited (and been reaped)."""
    proc = subprocess.Popen(["true"])
    proc.wait()
    return proc.pid


def tier1_rows(h, seed=SEED):
    """R0 action: chosen A (+ a duplicate), rejected B, a defer dropped; R1 action: one chosen,
    two rejected (one unpaired); R2 orientation: chosen only; R2 action: rejected only."""
    return [s1(R[0], "action", 0, "A", "correct", h, seed), s1(R[0], "action", 1, "B", "wrong", h, seed),
            s1(R[0], "action", 2, "A", "correct", h, seed), s1(R[0], "action", 3, "C", "undecided", h, seed),
            s1(R[1], "action", 0, "B", "correct", h, seed), s1(R[1], "action", 1, "A", "wrong", h, seed),
            s1(R[1], "action", 2, "A.", "wrong", h, seed),
            s1(R[2], "orientation", 0, "B", "correct", h, seed), s1(R[2], "action", 0, "B", "wrong", h, seed)]


class DpoFixture(Fixture):
    def setUp(self):
        super().setUp()
        self.n = 0

    def fake_sft_run(self, gpu_hours=0.25, tier=1, **kw):
        """A finished SFT run directory without torch: a real manifest, a stand-in adapter."""
        self.n += 1
        run = self.root / f"sft-run-{self.n}"
        data = self.t1_path if tier == 1 else self.t2_path
        cfg = C.make_config(self.raw(tier=tier, train_data=[data], **kw))
        clock = [0.0]
        b = B.GpuBudget.from_config(cfg, clock=lambda: clock[0])
        b.start()
        clock[0] = gpu_hours * 3600
        b.charge()
        m = MF.build_manifest(cfg, run_id=f"sft-{self.n}", budget=b, started_at="2026-12-17T10:00:00+00:00",
                              ended_at="2026-12-17T10:15:00+00:00", status="finished",
                              read_hashes={L.hash_key(data): hashlib.sha256(Path(data).read_bytes()).hexdigest()})
        (run / L.ADAPTER_DIR).mkdir(parents=True)
        (run / L.ADAPTER_DIR / "adapter_model.safetensors").write_bytes(b"weights %d" % self.n)
        m["training"] = {"adapter_sha256": L.adapter_sha256(run / L.ADAPTER_DIR)}
        m["run_dir"] = str(run.resolve())
        MF.write_run_manifest(run, m)
        return run, m

    def edit_manifest(self, run, **fields):
        p = run / MF.MANIFEST_NAME
        m = json.loads(p.read_text())
        m.update(fields)
        p.write_text(json.dumps(m))

    def samples(self, rows, name="samples.jsonl", sampling_gpu_hours=0.0, gate_pinned="auto"):
        """The samples file and the sampler's record next to it (as train/sample.py writes it)."""
        path = write_jsonl(self.root / "samples" / name, rows)
        first = rows[0] if rows else {}
        tier = first.get("tier", 1)
        D.sampling_record_path(path).unlink(missing_ok=True)
        D.write_sampling_record(path, {"status": "finished", "samples_sha256": hashlib.sha256(
            Path(path).read_bytes()).hexdigest(), "source_adapter_sha256": first.get("source_adapter_sha256", ""),
            "seed": first.get("seed", SEED), "tier": tier, "gpu_hours": sampling_gpu_hours,
            "gate_pinned": (None if tier == 1 else True) if gate_pinned == "auto" else gate_pinned, "attempt": "fin"})
        return path

    def ledger(self, raw, gpu_hours=None, failed=(), open_attempts=0):
        """The arm's sampling ledger in the SFT run, rewritten: ``failed`` attempts' hours, attempts that
        never ended, and one finished attempt naming the config's samples (hours: the record's)."""
        try:
            cfg = C.make_config(raw)
        except C.ConfigError:
            return None  # a config the test expects refused
        path = cfg.preference_samples
        adapter = json.loads((Path(cfg.warm_start_adapter) / MF.MANIFEST_NAME).read_text())["training"][
            "adapter_sha256"]
        side = D.sampling_record_path(path)
        rec = json.loads(side.read_text())
        if gpu_hours is None:
            gpu_hours = rec["gpu_hours"]
        elif gpu_hours != rec["gpu_hours"]:  # the record and the ledger agree on the finished attempt
            side.unlink()
            D.write_sampling_record(path, dict(rec, gpu_hours=gpu_hours))
        key = D.arm_key(cfg, adapter)
        lines = []
        for i, h in enumerate(failed):
            lines += [{"event": "started", "attempt": f"failed-{i}", "arm": key},
                      {"event": "ended", "attempt": f"failed-{i}", "arm": key, "status": "failed", "gpu_hours": h}]
        lines += [{"event": "started", "attempt": f"open-{i}", "arm": key, "pid": dead_pid(), "host": socket.gethostname()}
                  for i in range(open_attempts)]
        lines += [{"event": "started", "attempt": "fin", "arm": key},
                  {"event": "ended", "attempt": "fin", "arm": key, "status": "finished", "gpu_hours": gpu_hours,
                   "samples": str(Path(path).resolve()),
                   "samples_sha256": hashlib.sha256(Path(path).read_bytes()).hexdigest()}]
        D.ledger_path(cfg).write_text("".join(json.dumps(x) + "\n" for x in lines), encoding="utf-8")
        return cfg

    def draw(self, run, rows, tier=1, **kw):
        m = json.loads((run / MF.MANIFEST_NAME).read_text())
        kw.setdefault("warm_start_gpu_hours", m["gpu_hours"])
        kw.setdefault("train_data", [self.t1_path if tier == 1 else self.t2_path])
        raw = self.raw(technique="dpo", tier=tier, warm_start_adapter=str(run),
                       preference_samples=self.samples(rows), **kw)
        self.ledger(raw)
        return raw

    def dcfg(self, run, rows, **kw):
        return C.make_config(self.draw(run, rows, **kw))

    def adapter(self, run):
        return json.loads((run / MF.MANIFEST_NAME).read_text())["training"]["adapter_sha256"]


class TestConfig(DpoFixture):
    def test_keys(self):
        run, _ = self.fake_sft_run()
        sp = self.samples([])
        cfg = self.dcfg(run, [])
        self.assertEqual((cfg.dpo_beta, cfg.warm_start_adapter, cfg.preference_samples), (C.DPO_BETA_DEFAULT, str(run),
                                                                                        cfg.preference_samples))
        self.assertEqual(self.dcfg(run, [], dpo_beta=0.5).dpo_beta, 0.5)
        dpo = dict(technique="dpo", warm_start_gpu_hours=0.25)
        bad = [dict(dpo, preference_samples=sp),                                       # no warm start dir
               dict(dpo, warm_start_adapter=str(run)),                                 # no samples
               dict(dpo, warm_start_adapter=str(self.root / "nope"), preference_samples=sp),
               dict(dpo, warm_start_adapter=str(run), preference_samples=sp, dpo_beta=0),
               dict(dpo, warm_start_adapter=str(run), preference_samples=self.t1_path),
               dict(dpo, warm_start_adapter=str(run),
                    preference_samples=write_jsonl(self.root / "val/samples.jsonl", [])),
               dict(dpo, warm_start_adapter=str(run),
                    preference_samples=write_jsonl(self.root / "samples/test.jsonl", [])),
               dict(warm_start_adapter=str(run)),                                      # sft: no warm start
               dict(technique="distill", distill_variant="answer", teacher_traces=sp, warm_start_adapter=str(run)),
               dict(preference_samples=sp), dict(dpo_beta=0.1),                        # sft has neither
               dict(technique="grpo", warm_start_gpu_hours=0.25),                      # grpo needs the adapter too
               dict(technique="grpo", warm_start_gpu_hours=0.25, warm_start_adapter=str(run), preference_samples=sp),
               dict(technique="grpo", warm_start_gpu_hours=0.25, warm_start_adapter=str(run), dpo_beta=0.1)]
        for kw in bad:
            with self.subTest(kw=kw), self.assertRaises(C.ConfigError):
                C.make_config(self.raw(**kw))
        g = C.make_config(self.raw(technique="grpo", warm_start_gpu_hours=0.25, warm_start_adapter=str(run)))
        self.assertEqual((g.preference_samples, g.dpo_beta), (None, None))
        self.assertEqual(MF.dataset_paths(cfg), [self.t1_path, cfg.preference_samples])


class TestWarmStart(DpoFixture):
    def check(self, run, rows=(), **kw):
        cfg = self.dcfg(run, list(rows), **kw)
        hashes = {}
        sft.read_records(cfg, hashes)
        return L.check_warm_start(cfg, hashes)

    def test_accepted_and_recorded(self):
        run, m = self.fake_sft_run()
        w = self.check(run)
        self.assertEqual(w.record(), {"run_id": "sft-1", "run_dir": str(run.resolve()), "technique": "sft",
                                      "adapter_sha256": m["training"]["adapter_sha256"], "gpu_hours": 0.25})

    def test_refusals(self):
        cases = {
            "distill run": dict(technique="distill"),
            "grpo run": dict(technique="grpo"),
            "failed run": dict(status="failed"),
            "other student revision": dict(student_checkpoint_revision="0" * 40),
        }
        for name, fields in cases.items():
            run, _ = self.fake_sft_run()
            self.edit_manifest(run, **fields)
            with self.subTest(name), self.assertRaises(L.WarmStartError):
                self.check(run)
        run, m = self.fake_sft_run()
        for name, kw in {"other seed": dict(seed=SEED + 1), "other student": dict(student="student_1_7b"),
                         "other lora_r": dict(lora_r=8), "other cap": dict(cap_gpu_hours=3.0),
                         "gpu-hours mismatch": dict(warm_start_gpu_hours=0.25 + 1e-12),
                         "gpu-hours rounded": dict(warm_start_gpu_hours=0.3)}.items():
            with self.subTest(name), self.assertRaises(L.WarmStartError):
                self.check(run, **kw)
        with self.assertRaises(L.WarmStartError):  # a tier-2 DPO arm from a tier-1 SFT run
            cfg = C.make_config(self.draw(run, [], tier=2))
            L.check_warm_start(cfg)
        # the adapter is not the one the run saved
        (run / L.ADAPTER_DIR / "adapter_model.safetensors").write_bytes(b"swapped")
        with self.assertRaises(L.WarmStartError):
            self.check(run)
        # trained on other train-data bytes
        run, _ = self.fake_sft_run()
        cfg = self.dcfg(run, [])
        with self.assertRaises(L.WarmStartError):
            L.check_warm_start(cfg, {L.hash_key(self.t1_path): "0" * 64})
        # no manifest at all
        shutil.rmtree(run / L.ADAPTER_DIR)
        (run / MF.MANIFEST_NAME).unlink()
        with self.assertRaises(L.WarmStartError):
            L.check_warm_start(cfg)

    def test_sft_and_distill_configs_are_not_warm_started(self):
        with self.assertRaises(L.WarmStartError):
            L.check_warm_start(C.make_config(self.raw()))


class TestPairs(DpoFixture):
    def records(self, cfg):
        return {r["id"]: r for r in sft.read_records(cfg) if cfg.tier == 2 or sft.check_tier1_record(r)}

    def tier2_run(self):
        return self.fake_sft_run(tier=2)

    def test_tier1_rule_and_counts(self):
        run, _ = self.fake_sft_run()
        h = self.adapter(run)
        cfg = self.dcfg(run, tier1_rows(h))
        pairs, rep = D.select_pairs(tier1_rows(h), self.records(cfg), cfg, h)
        self.assertEqual(rep, {"samples": 9, "chosen": 4, "rejected": 4, "items": 4, "items_with_pair": 2, "pairs": 2,
                               "dropped": {"undecided": 1, "duplicate": 1, "unpaired": 3, "ambiguous": 0,
                                           "render_mismatch": 0},
                               "items_without_pair": {"no_chosen": 1, "no_rejected": 1}, "render_check": False})
        for c, r in pairs:
            self.assertEqual((c["outcome"], r["outcome"]), ("correct", "wrong"))
            self.assertEqual((c["item_id"], c["question"]), (r["item_id"], r["question"]))
        self.assertEqual({(c["item_id"], c["completion"]) for c, _ in pairs}, {(R[0]["id"], "A"), (R[1]["id"], "B")})

    def test_tier1_d18_unreadable_is_rejected(self):
        # D-18: the tier-1 gate step is a readable letter. The decider's reading makes an
        # unreadable completion "undecided"; it is rejected (gate step failed), not dropped,
        # while a readable undecided (action C, defer) is still dropped.
        run, _ = self.fake_sft_run()
        h = self.adapter(run)
        self.assertEqual(D.side(s1(R[0], "action", 0, "", "undecided", h), 1), D.REJECTED)            # empty
        self.assertEqual(D.side(s1(R[0], "action", 0, "the answer is A", "undecided", h), 1), D.REJECTED)  # prose
        self.assertEqual(D.side(s1(R[0], "action", 0, "D", "undecided", h), 1), D.REJECTED)           # not an option
        self.assertIsNone(D.side(s1(R[0], "action", 0, "C", "undecided", h), 1))                      # defer
        # readability is the first token's (the evaluation decider's), not the text's first word
        self.assertEqual(D.side(s1(R[0], "action", 0, "A,", "correct", h, first_token="A"), 1), D.CHOSEN)
        self.assertEqual(D.side(s1(R[0], "action", 0, " A", "correct", h, first_token=" A"), 1), D.CHOSEN)
        self.assertEqual(D.side(s1(R[0], "action", 0, "", "undecided", h, first_token="<|im_end|>"), 1), D.REJECTED)
        self.assertEqual(D.side(s1(R[2], "orientation", 0, "C", "wrong", h), 1), D.REJECTED)          # unclear, not gold
        rows = [s1(R[0], "action", 0, "A", "correct", h), s1(R[0], "action", 1, "maybe", "undecided", h),
                s1(R[0], "action", 2, "C", "undecided", h), s1(R[1], "action", 0, "", "undecided", h)]
        cfg = self.dcfg(run, rows)
        pairs, rep = D.select_pairs(rows, self.records(cfg), cfg, h)
        (c, r), = pairs
        self.assertEqual((c["completion"], r["completion"]), ("A", "maybe"))
        self.assertEqual((rep["chosen"], rep["rejected"], rep["dropped"]["undecided"]), (1, 2, 1))
        self.assertEqual(rep["samples"], rep["chosen"] + rep["rejected"] + rep["dropped"]["undecided"])
        self.assertEqual(rep["items_without_pair"], {"no_chosen": 1, "no_rejected": 0})

    def test_tier1_outcome_recomputed_every_mislabel_refused(self):
        # the file's tier-1 outcome must be the decider's reading of the first token, all three ways
        run, _ = self.fake_sft_run()
        h = self.adapter(run)
        good = [s1(R[0], "action", 0, "A", "correct", h), s1(R[0], "action", 1, "B", "wrong", h)]
        bad = {
            "wrong labelled undecided": s1(R[0], "action", 9, "B", "undecided", h),
            "defer labelled wrong": s1(R[0], "action", 9, "C", "wrong", h),
            "wrong labelled correct": s1(R[0], "action", 9, "B", "correct", h),
            "unreadable labelled wrong": s1(R[0], "action", 9, "", "wrong", h),
            "unreadable labelled correct": s1(R[0], "action", 9, "\nA", "correct", h, first_token="\n"),
            "correct labelled undecided": s1(R[0], "action", 9, "A", "undecided", h),
            "unclear-gold labelled undecided": s1(R[3], "orientation", 9, "C", "undecided", h),
            "first_token missing": {k: v for k, v in s1(R[0], "action", 9, "A", "correct", h).items()
                                    if k != "first_token"},
            "first_token not text": s1(R[0], "action", 9, "A", "correct", h, first_token=None),
        }
        for name, row in bad.items():
            rows = good + [row]
            cfg = self.dcfg(run, rows)
            with self.subTest(name), self.assertRaises(D.SampleError):
                D.select_pairs(rows, self.records(cfg), cfg, h)
        # the letter is the first token's, not the text's first word
        rows = good + [s1(R[0], "action", 2, "A,", "correct", h, first_token="A"),
                       s1(R[0], "action", 3, "", "undecided", h, first_token="<|im_end|>")]
        cfg = self.dcfg(run, rows)
        D.select_pairs(rows, self.records(cfg), cfg, h)

    def test_tier1_first_token_must_start_the_completion(self):
        run, _ = self.fake_sft_run()
        h = self.adapter(run)
        good = [s1(R[0], "action", 0, "A", "correct", h), s1(R[0], "action", 1, "B", "wrong", h),
                s1(R[1], "action", 0, "B", "correct", h), s1(R[1], "action", 1, "A", "wrong", h)]
        forged = {
            "first token A, completion B": s1(R[0], "action", 9, "B", "correct", h, first_token="A"),
            "first token A, completion C": s1(R[2], "action", 9, "C", "correct", h, first_token="A"),
            "empty completion, letter first token": s1(R[0], "action", 9, "", "correct", h, first_token="A"),
            "empty completion, empty first token": s1(R[0], "action", 9, "", "undecided", h, first_token=""),
            "stop token, non-empty completion": s1(R[0], "action", 9, "A", "undecided", h, first_token="<|im_end|>"),
            "empty first token": s1(R[0], "action", 9, "A", "undecided", h, first_token=""),
        }
        for name, row in forged.items():
            rows = good + [row]
            cfg = self.dcfg(run, rows)
            with self.subTest(name), self.assertRaises(D.SampleError):
                D.select_pairs(rows, self.records(cfg), cfg, h)
        # honest: the text starts with the token; a token ending mid-character decodes with U+FFFD
        rows = good + [s1(R[0], "action", 2, "A. Record it", "correct", h, first_token="A"),
                       s1(R[0], "action", 3, "\u00e9t\u00e9", "undecided", h, first_token="\ufffd"),
                       s1(R[0], "action", 4, "", "undecided", h, first_token="<|endoftext|>")]
        cfg = self.dcfg(run, rows)
        D.select_pairs(rows, self.records(cfg), cfg, h)

    def test_tier1_side_decided_by_what_is_trained_qwen(self):
        from test_reward import qwen_tokenizer
        tok = qwen_tokenizer()
        if tok is None:
            self.skipTest("the pinned Qwen3-0.6B tokenizer is not in the local HF cache, or transformers is missing")
        run, _ = self.fake_sft_run()
        h = self.adapter(run)
        # "\nA": first generated token "\n" (no letter at evaluation: rejected), but Qwen3's template trims
        # it and DPO would train "A" as rejected against the chosen "A. Record it"
        rows = [s1(R[0], "action", 0, "A. Record it", "correct", h, first_token="A"),
                s1(R[0], "action", 1, "\nA", "undecided", h, first_token="\n"),
                s1(R[0], "action", 2, " B", "wrong", h, first_token=" B"),
                s1(R[1], "action", 0, "B", "correct", h), s1(R[1], "action", 1, "A", "wrong", h)]
        cfg = self.dcfg(run, rows)
        unchecked, _ = D.select_pairs(rows, self.records(cfg), cfg, h)
        self.assertIn("\nA", {r["completion"] for _, r in unchecked})  # what the check prevents
        pairs, rep = D.select_pairs(rows, self.records(cfg), cfg, h, tokenizer=tok)
        self.assertEqual(rep["dropped"]["render_mismatch"], 1)
        self.assertTrue(rep["render_check"])
        self.assertEqual(sorted((c["completion"], r["completion"]) for c, r in pairs),
                         [("A. Record it", " B"), ("B", "A")])
        self.assertEqual(rep["samples"], rep["chosen"] + rep["rejected"] + rep["dropped"]["undecided"]
                         + rep["dropped"]["render_mismatch"])
        for c, r in pairs:  # no rejected side trains a letter the decider reads as correct
            exs = L.encode_turns(tok, D.conversation(r, self.records(cfg)[r["item_id"]], None))[0]
            first = next(t for t, lab in zip(exs.input_ids, exs.labels) if lab != L.IGNORE_INDEX)
            self.assertNotEqual(tok.decode([first]).strip(), sft.action_letter(self.records(cfg)[r["item_id"]]))

    def test_tier1_one_rendering_on_both_sides_is_ambiguous(self):
        run, _ = self.fake_sft_run()
        h = self.adapter(run)
        rows = [s1(R[0], "action", 0, "A", "correct", h), s1(R[0], "action", 1, "\nA", "undecided", h, first_token="\n"),
                s1(R[0], "action", 2, "A", "correct", h), s1(R[0], "action", 3, "B", "wrong", h),
                s1(R[1], "action", 0, "B", "correct", h), s1(R[1], "action", 1, "A", "wrong", h)]
        cfg = self.dcfg(run, rows)
        pairs, rep = D.select_pairs(rows, self.records(cfg), cfg, h)
        self.assertEqual(rep["dropped"]["ambiguous"], 3)  # "A" twice (chosen) and "\nA" (rejected): one rendering
        self.assertEqual(rep["dropped"]["duplicate"], 0)
        self.assertEqual([(c["item_id"], c["completion"]) for c, _ in pairs], [(R[1]["id"], "B")])
        self.assertEqual(rep["items_without_pair"], {"no_chosen": 1, "no_rejected": 0})

    def test_tier2_rule(self):
        run, _ = self.tier2_run()
        h = self.adapter(run)
        tasks = [t2_review(r) for r in R[:3]]
        self.assertEqual(D.side(s2(tasks[0], 0, True, "correct", h), 2), D.CHOSEN)
        self.assertEqual(D.side(s2(tasks[0], 0, False, "correct", h), 2), D.REJECTED)   # gate failed, correct
        self.assertEqual(D.side(s2(tasks[0], 0, True, "wrong", h), 2), D.REJECTED)      # gate passed, wrong
        self.assertIsNone(D.side(s2(tasks[0], 0, True, "undecided", h), 2))             # defer: neither
        self.assertEqual(D.side(s2(tasks[0], 0, False, "undecided", h), 2), D.REJECTED)  # the gate decides first
        rows = [s2(tasks[0], 0, True, "correct", h, "confirm"), s2(tasks[0], 1, False, "correct", h, "confirm  "),
                s2(tasks[0], 2, True, "wrong", h, "reject"), s2(tasks[0], 3, True, "undecided", h, "defer"),
                s2(tasks[1], 0, False, "wrong", h, "reject")]
        cfg = self.dcfg(run, rows, tier=2)
        pairs, rep = D.select_pairs(rows, self.records(cfg), cfg, h)
        self.assertEqual((rep["chosen"], rep["rejected"], rep["dropped"]["undecided"], rep["pairs"]), (1, 3, 1, 1))
        self.assertEqual(rep["items_without_pair"], {"no_chosen": 1, "no_rejected": 0})
        (c, r), = pairs
        self.assertEqual(c["sample"], 0)
        self.assertIn(r["sample"], (1, 2))

    def test_deterministic_given_the_seed_not_the_line_order(self):
        run, _ = self.fake_sft_run()
        h = self.adapter(run)
        rows = tier1_rows(h)
        cfg = self.dcfg(run, rows)
        recs = self.records(cfg)
        a, _ = D.select_pairs(rows, recs, cfg, h)
        shuffled = rows[:]
        random.Random(9).shuffle(shuffled)
        b, _ = D.select_pairs(shuffled, recs, cfg, h)
        self.assertEqual(a, b)
        # R1 has two rejected completions: which one is paired is the seed's choice
        picked = set()
        for seed in range(12):
            run_s, _ = self.fake_sft_run(seed=seed)
            hs = self.adapter(run_s)
            rows_s = tier1_rows(hs, seed)
            cfg_s = self.dcfg(run_s, rows_s, seed=seed)
            pairs, _ = D.select_pairs(rows_s, recs, cfg_s, hs)
            picked.add(next(r["completion"] for c, r in pairs if c["item_id"] == R[1]["id"]))
        self.assertEqual(picked, {"A", "A."})

    def test_whole_file_refused(self):
        run, _ = self.fake_sft_run()
        h = self.adapter(run)
        good = tier1_rows(h)[:2]
        bad = {
            "other adapter": s1(R[0], "action", 5, "A", "correct", OTHER),
            "other seed": s1(R[0], "action", 5, "A", "correct", h, seed=SEED + 1),
            "unknown item": s1(dict(R[0], id="s-9999/x->y"), "action", 0, "A", "correct", h),
            "settled item": s1(R[5], "action", 0, "A", "correct", h),
            "tier 2 sample": s2(t2_review(R[0]), 0, True, "correct", h),
            "tier-1 gate": s1(R[0], "action", 5, "A", "correct", h, gate_passed=True),
            "extra key": dict(s1(R[0], "action", 5, "A", "correct", h), reward=1),
            "bad outcome": s1(R[0], "action", 5, "A", "defer", h),
            "claims correct, letter wrong": s1(R[0], "action", 5, "B", "correct", h),
            "claims wrong, letter right": s1(R[0], "action", 5, "A", "wrong", h),
            "think tag": s1(R[0], "action", 5, "<think> x </think> A", "wrong", h),
            "orientation of a directed candidate": s1(R[0], "orientation", 0, "A", "correct", h),
            "repeated sample": s1(R[0], "action", 0, "B", "wrong", h),
            "negative sample": s1(R[0], "action", -1, "B", "wrong", h),
        }
        cfg = self.dcfg(run, good)
        recs = self.records(cfg)
        for name, row in bad.items():
            with self.subTest(name), self.assertRaises(D.SampleError):
                D.select_pairs(good + [row], recs, cfg, h)
        with self.assertRaises(D.SampleError):  # nothing pairs
            D.select_pairs(good[:1], recs, cfg, h)

    def test_tier2_refusals(self):
        run, _ = self.tier2_run()
        h = self.adapter(run)
        task = t2_review(R[0])
        good = [s2(task, 0, True, "correct", h), s2(task, 1, True, "wrong", h, "reject")]
        cfg = self.dcfg(run, good, tier=2)
        recs = self.records(cfg)
        same = s2(task, 2, False, "correct", h)  # the chosen completion again, now rejected
        with self.assertRaises(D.SampleError):
            D.select_pairs(good + [same], recs, cfg, h)
        with_reasoning = s2(task, 3, True, "wrong", h, "reject")
        with_reasoning["messages"][-1]["reasoning"] = "hidden"
        for row in (with_reasoning, s2(task, 3, None, "wrong", h), s2(task, 3, True, "wrong", h, tools=[])):
            with self.subTest(row=row), self.assertRaises(D.SampleError):
                D.select_pairs(good + [row], recs, cfg, h)
        self.assertEqual(D.select_pairs(good, recs, cfg, h)[1]["pairs"], 1)

    # --- review round 1 -----------------------------------------------------------

    def tier2_select(self, rows):
        run, _ = self.tier2_run()
        h = self.adapter(run)
        rows = [dict(r, source_adapter_sha256=h) for r in rows]
        cfg = self.dcfg(run, rows, tier=2)
        return D.select_pairs(rows, self.records(cfg), cfg, h)

    def test_tools_must_be_the_registrys_and_one_per_item(self):
        task = t2_review(R[0])
        good = [s2(task, 0, True, "correct", "x"), s2(task, 1, False, "wrong", "x", "reject")]
        self.assertEqual(self.tier2_select(good)[1]["pairs"], 1)
        bad = {"other tools on one side": [good[0], dict(good[1], tools=[tool("drop_everything")])],
               "a subset of the registry": [dict(g, tools=TOOLS[:1]) for g in good],
               "the explain registry on a review item": [dict(g, tools=[tool("get_graph")]) for g in good],
               "same names, other schema on one side": [good[0], dict(good[1], tools=[dict(TOOLS[0], extra=1)]
                                                                     + TOOLS[1:])],
               "a malformed tool entry": [dict(g, tools=[{"type": "function", "function": "get_state"}] + TOOLS[1:])
                                          for g in good],
               "a tool entry that is not an object": [dict(g, tools=["get_state"] + TOOLS[1:]) for g in good]}
        for name, rows in bad.items():
            with self.subTest(name), self.assertRaises(D.SampleError):
                self.tier2_select(rows)

    def test_tier2_tool_call_protocol_refused_before_model_work(self):  # review of #116
        task = t2_review(R[0])
        good = [s2(task, 0, True, "correct", "x"), s2(task, 1, False, "wrong", "x", "reject")]
        self.assertEqual(self.tier2_select(good)[1]["pairs"], 1)

        def edit(f):
            rows = copy.deepcopy(good)
            f(rows[1]["messages"])
            return rows

        def setcall(key, value):
            return lambda m: m[0]["tool_calls"][0].__setitem__(key, value)
        bad = {"tool_calls not a list": edit(lambda m: m[0].__setitem__("tool_calls", "not-a-list")),
               "call not an object": edit(lambda m: m[0].__setitem__("tool_calls", ["get_state"])),
               "numeric call id": edit(setcall("id", 7)),
               "type not function": edit(setcall("type", "code")),
               "no function name": edit(setcall("function", {"arguments": "{}"})),
               "numeric tool_call_id": edit(lambda m: m[1].__setitem__("tool_call_id", 1)),
               "call left unanswered": edit(lambda m: m.pop(1)),
               "orphan tool turn": edit(lambda m: m.insert(2, {"role": "tool", "content": "{}",
                                                                "tool_call_id": m[1]["tool_call_id"]}))}
        for name, rows in bad.items():
            with self.subTest(name), self.assertRaisesRegex(D.SampleError, "tool|call"):
                self.tier2_select(rows)

    @staticmethod
    def with_id(s, cid):
        s = copy.deepcopy(s)
        s["messages"][0]["tool_calls"][0]["id"] = cid
        s["messages"][1]["tool_call_id"] = cid
        return s

    def test_tool_call_ids_are_not_identity(self):
        task = t2_review(R[0])
        rows = ([self.with_id(s2(task, i, True, "correct", "x"), f"call_{i}") for i in range(3)]
                + [s2(task, 3 + i, True, "wrong", "x", a) for i, a in enumerate(["reject", "defer", "associate"])])
        pairs, rep = self.tier2_select(rows)
        self.assertEqual((rep["chosen"], rep["dropped"]["duplicate"], rep["pairs"]), (3, 2, 1))
        # the same episode, ids aside, on both sides: refused before any model work
        rows = [self.with_id(s2(task, 0, True, "correct", "x"), "a"), self.with_id(s2(task, 1, False, "correct", "x"), "b")]
        with self.assertRaises(D.SampleError):
            self.tier2_select(rows)

    def test_edge_whitespace_is_not_identity(self):
        run, _ = self.fake_sft_run()
        h = self.adapter(run)
        rows = [s1(R[0], "action", 0, "A", "correct", h), s1(R[0], "action", 1, "A\n", "correct", h),
                s1(R[0], "action", 2, "B", "wrong", h)]
        cfg = self.dcfg(run, rows)
        _, rep = D.select_pairs(rows, self.records(cfg), cfg, h)
        self.assertEqual((rep["dropped"]["duplicate"], rep["pairs"]), (1, 1))

    def test_build_refuses_samples_of_another_adapter(self):
        run, _ = self.fake_sft_run()
        cfg = self.dcfg(run, tier1_rows(OTHER))
        with self.assertRaises(D.SampleError):
            D.build(cfg)
        pairs, rep = D.build(self.dcfg(run, tier1_rows(self.adapter(run))))
        self.assertEqual(rep["pairs"], 2)
        self.assertEqual(pairs[0].chosen.messages[:-1], pairs[0].rejected.messages[:-1])  # one prompt
        self.assertEqual(pairs[0].chosen.template_kwargs, {"enable_thinking": False})

    def test_tier2_build_records_the_pinned_gate(self):  # P-09b: the scorer reads data.gate_pinned for dpo too
        run, _ = self.tier2_run()
        h = self.adapter(run)
        task = t2_review(R[0])
        pairs, rep = D.build(self.dcfg(run, [s2(task, 0, True, "correct", h), s2(task, 1, True, "wrong", h, "reject")],
                                       tier=2))
        self.assertEqual(rep["pairs"], 1)
        self.assertIs(rep["gate_pinned"], True)
        self.assertIs(rep["sampling"]["gate_pinned"], True)
        # tier 1 has no gate: no gate_pinned at the top of the report (the sampling record's is null)
        run1, _ = self.fake_sft_run()
        _, rep1 = D.build(self.dcfg(run1, tier1_rows(self.adapter(run1))))
        self.assertNotIn("gate_pinned", rep1)
        self.assertIsNone(rep1["sampling"]["gate_pinned"])

    def test_val_paths_refused_before_model_work(self):
        run, _ = self.fake_sft_run()
        val = write_jsonl(self.root / "split/tier1/val.jsonl", RECORDS)
        cfgs = [self.draw(run, [], train_data=[val]),
                dict(self.draw(run, []), preference_samples=write_jsonl(self.root / "test/samples.jsonl", []))]

        class Untouchable:
            def __getattr__(self, name):
                raise AssertionError("the model was touched")
        for raw in cfgs:
            p = self.root / "cfg-val.json"
            p.write_text(json.dumps(raw), encoding="utf-8")
            with self.subTest(raw=raw), self.assertRaises(C.ConfigError):
                D.main(["--config", str(p), "--out", str(self.root / "run")], model=Untouchable(),
                       tokenizer=Untouchable())
            self.assertFalse((self.root / "run").exists())


@unittest.skipUnless(TRAIN_STACK, SKIP_REASON)
class TestLoss(unittest.TestCase):
    def test_equal_policy_and_reference_is_log2(self):
        import torch
        x = torch.tensor([-3.0, -1.5])
        self.assertAlmostEqual(float(D.dpo_loss(x, x - 1, x, x - 1, 0.1)), math.log(2), places=6)
        self.assertLess(float(D.dpo_loss(x + 1, x - 1, x, x - 1, 0.1)), math.log(2))  # chosen up: loss down


@unittest.skipUnless(TRAIN_STACK, SKIP_REASON)
class TestTier2LogProbs(unittest.TestCase):  # final review of #115: one example per assistant turn
    def setUp(self):
        task = t2_review(R[0])
        self.pair = D.PreferencePair(task["id"], D.conversation(s2(task, 0, True, "correct", OTHER), task, None),
                                     D.conversation(s2(task, 1, True, "wrong", OTHER, "reject"), task, None))
        self.model, self.tok = tiny(corpus([self.pair.chosen, self.pair.rejected]))
        self.pad = self.tok.pad_token_id

    def test_a_completions_logprob_is_the_sum_over_its_turns(self):
        import torch
        exs = L.encode_turns(self.tok, self.pair.chosen)
        self.assertEqual(len(exs), 2)  # the tool call and the answer, each in its inference context
        self.model.eval()
        with torch.no_grad():
            alone = sum(float(D.sequence_logprobs(self.model, L.collate([e], self.pad))[0]) for e in exs)
            both = D.side_logprobs(self.model, [exs, L.encode_turns(self.tok, self.pair.rejected)], self.pad,
                                   lambda b: b)
        self.assertAlmostEqual(float(both[0]), alone, places=4)

    def test_tier2_pairs_train_and_step1_is_log2(self):
        import types
        step = D.dpo_step(L.add_lora(self.model, types.SimpleNamespace(lora_r=4, lora_alpha=8)), self.tok, [self.pair],
                          types.SimpleNamespace(batch=1, seed=1, lr=1e-2, dpo_beta=0.1))
        self.assertAlmostEqual(step(1), math.log(2), places=4)
        self.assertTrue(math.isfinite(step(2)))


@unittest.skipUnless(TRAIN_STACK, SKIP_REASON)
class TestRun(DpoFixture):
    EXTRA = ["A", "B", "C", "A."]

    def base(self):
        texts = corpus(sft.build(C.make_config(self.raw()))) + self.EXTRA
        return tiny(texts)  # the same random base and tokenizer every call

    def sft_run(self):
        out = self.root / "sft"
        model, tok = self.base()
        with contextlib.redirect_stdout(io.StringIO()):
            sft.main(["--config", self.config_file(), "--out", str(out)], model=model, tokenizer=tok)
        return out

    def dpo_main(self, run, out, **kw):
        h = self.adapter(run)
        p = self.root / f"dpo-{out}.json"
        p.write_text(json.dumps(self.draw(run, tier1_rows(h), **kw.pop("cfg", {}))), encoding="utf-8")
        model, tok = self.base()
        with contextlib.redirect_stdout(io.StringIO()):
            D.main(["--config", str(p), "--out", str(self.root / out)], model=model, tokenizer=tok, **kw)
        return json.loads((self.root / out / MF.MANIFEST_NAME).read_text())

    def test_five_steps_from_the_sft_adapter(self):
        run = self.sft_run()
        sft_man = json.loads((run / MF.MANIFEST_NAME).read_text())
        seen = {}

        def make_step(model, tok, data, cfg):
            # the policy as handed to DPO carries the SFT adapter's weights, not a fresh LoRA
            import peft
            from safetensors.torch import load_file
            saved = load_file(str(run / L.ADAPTER_DIR / "adapter_model.safetensors"))
            live = peft.get_peft_model_state_dict(model)
            seen["same"] = set(saved) == set(live) and all(torch_equal(saved[k], live[k]) for k in saved)
            seen["nonzero_B"] = any(float(v.abs().sum()) > 0 for k, v in saved.items() if "lora_B" in k)
            return D.dpo_step(model, tok, data, cfg)

        man = self.dpo_main(run, "dpo", make_step=make_step)
        self.assertTrue(seen["same"] and seen["nonzero_B"], seen)
        self.assertEqual((man["status"], man["technique"], man["training"]["steps"]), ("finished", "dpo", 5))
        losses = [json.loads(x)["loss"] for x in (self.root / "dpo" / L.TRAIN_LOG).read_text().splitlines()]
        self.assertEqual(len(losses), 5)
        self.assertTrue(all(math.isfinite(x) for x in losses))
        self.assertAlmostEqual(losses[0], math.log(2), places=4)  # step 1: policy == reference
        self.assertEqual(man["warm_start"], {"run_id": sft_man["run_id"], "run_dir": str(run.resolve()),
                                             "technique": "sft", "adapter_sha256": sft_man["training"]["adapter_sha256"],
                                             "gpu_hours": sft_man["gpu_hours"]})
        self.assertEqual(man["budget"]["warm_start_gpu_hours"], sft_man["gpu_hours"])
        self.assertEqual((man["data"]["pairs"], man["data"]["items_with_pair"], man["data"]["dropped"]),
                         (2, 2, {"undecided": 1, "duplicate": 1, "unpaired": 3, "ambiguous": 0, "render_mismatch": 0}))
        self.assertIs(man["data"]["render_check"], True)  # main runs it with the student's tokenizer
        self.assertEqual([Path(d["path"]).name for d in man["datasets"]], ["train.jsonl", "samples.jsonl"])
        self.assertEqual({d["hashed_at"] for d in man["datasets"]}, {"read"})
        self.assertEqual(man["training"]["adapter_sha256"], L.adapter_sha256(self.root / "dpo" / L.ADAPTER_DIR))
        # tier 1: one example per side, so two per pair; n_examples is the older name of n_data_items
        tr = man["training"]
        self.assertEqual((tr["n_data_items"], tr["n_examples"], tr["n_turn_examples"]),
                         (man["data"]["pairs"], man["data"]["pairs"], 2 * man["data"]["pairs"]))
        self.assertNotEqual(man["training"]["adapter_sha256"], sft_man["training"]["adapter_sha256"])
        self.assertEqual(man["config"]["dpo_beta"], C.DPO_BETA_DEFAULT)

    def test_cap_stops_the_run(self):
        run = self.sft_run()
        warm = json.loads((run / MF.MANIFEST_NAME).read_text())["gpu_hours"]
        clock = [0.0]

        def make_step(model, tok, data, cfg):
            inner = D.dpo_step(model, tok, data, cfg)

            def step(n):
                clock[0] += 0.4 * 3600
                return inner(n)
            return step

        # cap 2.0 less the warm start leaves just under 2.0: four 0.4 GPU-h steps fit, a fifth is
        # 2.0 > 2.0 − warm and is not taken
        man = self.dpo_main(run, "dpo-cap", make_step=make_step, clock=lambda: clock[0], cfg={"max_steps": 50})
        self.assertEqual((man["training"]["steps"], man["training"]["stopped_by"]), (4, "cap"))
        self.assertAlmostEqual(man["gpu_hours"], 1.6)
        self.assertFalse(man["budget"]["overran"])
        self.assertAlmostEqual(man["budget"]["run_cap_gpu_hours"], 2.0 - warm)

    def test_reference_precompute_is_charged(self):
        run = self.sft_run()
        clock = [0.0]
        real = D.sequence_logprobs

        def timed(model, batch):
            import torch
            if not torch.is_grad_enabled():  # the reference pass, before step 1
                clock[0] += 0.7 * 3600
            return real(model, batch)

        def make_step(model, tok, data, cfg):
            inner = D.dpo_step(model, tok, data, cfg)

            def step(n):
                clock[0] += 0.4 * 3600
                return inner(n)
            return step

        D.sequence_logprobs = timed
        try:
            man = self.dpo_main(run, "dpo-ref", make_step=make_step, clock=lambda: clock[0], cfg={"max_steps": 50})
        finally:
            D.sequence_logprobs = real
        # two pairs: 1.4 GPU-h of reference pass, then one 0.4 GPU-h step; a second would pass 2.0 − warm
        self.assertEqual((man["training"]["steps"], man["training"]["stopped_by"]), (1, "cap"))
        self.assertAlmostEqual(man["gpu_hours"], 1.8)

    def test_run_refuses_a_bad_warm_start_before_model_work(self):
        run = self.sft_run()
        self.edit_manifest(run, technique="distill")
        with self.assertRaises(L.WarmStartError):
            self.dpo_main(run, "dpo-bad")
        self.assertFalse((self.root / "dpo-bad").exists())


def torch_equal(a, b) -> bool:
    import torch
    return torch.equal(a.cpu(), b.detach().cpu())


if __name__ == "__main__":
    unittest.main()
