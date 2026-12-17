"""The preference sampler (Task 1.7): draws from the SFT checkpoint that DPO reads, the
sampling record, and the sampling cost charged to the DPO arm."""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import sys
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
from test_dpo import DpoFixture, tier1_rows  # noqa: E402
from test_grpo import SNAPSHOTS, Scripted, Tier2Fixture, Untouchable, honest_review, labelgen_bin  # noqa: E402
from test_sft import RECORDS, write_jsonl  # noqa: E402
from tiny_lm import SKIP_REASON, TRAIN_STACK, corpus, tiny  # noqa: E402

import gate as G  # noqa: E402
import metrics as M  # noqa: E402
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


class TestDpoCharges(DpoFixture):
    """dpo.py's hook: the sampling record must match the samples and its GPU-hours are charged."""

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
                           "negative hours": {"gpu_hours": -0.1}, "no hours": {"gpu_hours": None}}.items():
            side.unlink(missing_ok=True)
            if edit is not None:
                D.write_sampling_record(cfg.preference_samples, dict(good, **edit))
            with self.subTest(name), self.assertRaises(D.SampleError):
                D.build(cfg)
        side.unlink(missing_ok=True)
        D.write_sampling_record(cfg.preference_samples, good)
        with self.assertRaises(FileExistsError):  # never overwritten
            D.write_sampling_record(cfg.preference_samples, good)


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
        self.assertEqual(rec["counts"]["drawn"], 5)
        self.assertEqual(len(rows) + sum(rec["counts"]["dropped"].values()), 5)
        self.assertGreater(len(rows), 0)
        records = {r["id"]: r for r in sft.read_records(cfg)}
        for i, row in enumerate(rows):
            D.check_sample(row, cfg, warm.adapter_sha256, records.get(row["item_id"]), f"row {i}")
        self.assertEqual([r["sample"] for r in rows], sorted({r["sample"] for r in rows}))
        self.assertEqual({r["source_adapter_sha256"] for r in rows}, {warm.adapter_sha256})
        D.read_sampling_record(cfg.preference_samples, hashes[L.hash_key(cfg.preference_samples)],
                               warm.adapter_sha256, cfg)
        self.assertEqual((rec["status"], rec["samples_per_prompt"], rec["temperature"], rec["max_new_tokens"],
                          rec["stopped_by"], rec["items"], rec["items_done"]), ("finished", 5, 1.0, 3, "max_steps", 1, 1))
        self.assertGreater(rec["gpu_hours"], 0)
        # deterministic: the same draws again
        raw2 = self.sample_raw(run, self.one, "t1-again.jsonl")
        model, tok = self.base()
        SA.draw(C.make_config(raw2, sampling=True), samples_per_prompt=5, max_new_tokens=3, model=model, tokenizer=tok)
        self.assertEqual(Path(raw2["preference_samples"]).read_bytes(), Path(raw["preference_samples"]).read_bytes())
        # never overwritten
        with self.assertRaises(C.ConfigError):
            C.make_config(raw, sampling=True)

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
                          tokenizer=tok, clock=lambda: clock[0])
        finally:
            RO.tier1_turn = real
        # cap 2.0 less a tiny warm start: six 0.3 GPU-h items fit (1.8); a seventh (2.1) would pass the cap
        self.assertEqual((rec["items"], rec["items_done"], rec["stopped_by"]), (8, 6, "cap"))
        self.assertAlmostEqual(rec["gpu_hours"], 1.8)
        self.assertEqual(rec["counts"]["drawn"], 12)
        # the DPO arm is charged the 1.8 GPU-h before step 1. The first step's length is unknown
        # (budget.run_steps always takes it), so it runs and overruns; the overrun is recorded
        rows = [json.loads(x) for x in Path(raw["preference_samples"]).read_text().splitlines()]
        h = rows[0]["source_adapter_sha256"]
        Path(raw["preference_samples"]).unlink()
        D.sampling_record_path(raw["preference_samples"]).unlink()
        man = self.dpo_with_sampling(run, tier1_rows(h), sampling_gpu_hours=rec["gpu_hours"])
        self.assertEqual((man["training"]["steps"], man["training"]["stopped_by"], man["budget"]["overran"]),
                         (1, "cap", True))
        # sampling that spent the whole cap leaves no step at all
        man = self.dpo_with_sampling(run, tier1_rows(h), sampling_gpu_hours=2.0, out="dpo-all")
        self.assertEqual((man["training"]["steps"], man["training"]["stopped_by"]), (0, "cap"))
        man = self.dpo_with_sampling(run, tier1_rows(h), sampling_gpu_hours=0.8, out="dpo-08")
        # 0.8 pre-charged + 0.4 GPU-h steps within 2.0 − warm: two steps (1.6), a third (2.0) would pass
        self.assertEqual((man["training"]["steps"], man["training"]["stopped_by"]), (2, "cap"))
        self.assertAlmostEqual(man["gpu_hours"], 1.6)
        self.assertEqual(man["budget"]["pre_charged_gpu_hours"], 0.8)
        self.assertEqual(man["data"]["sampling"]["gpu_hours"], 0.8)

    def dpo_with_sampling(self, run, rows, sampling_gpu_hours, out="dpo"):
        m = json.loads((run / MF.MANIFEST_NAME).read_text())
        name = f"samples-{out}.jsonl"
        path = self.samples(rows, name=name, sampling_gpu_hours=sampling_gpu_hours)
        raw = self.raw(technique="dpo", warm_start_adapter=str(run), warm_start_gpu_hours=m["gpu_hours"],
                       preference_samples=path, max_steps=50)
        p = self.root / f"dpo-{out}.json"
        p.write_text(json.dumps(raw), encoding="utf-8")
        model, tok = self.base()
        clock = [0.0]

        def make_step(model_, tok_, data, cfg):
            inner = D.dpo_step(model_, tok_, data, cfg)

            def step(n):
                clock[0] += 0.4 * 3600
                return inner(n)
            return step

        with contextlib.redirect_stdout(io.StringIO()):
            D.main(["--config", str(p), "--out", str(self.root / out)], model=model, tokenizer=tok,
                   make_step=make_step, clock=lambda: clock[0])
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
        self.edit_manifest(run, technique="distill")
        with self.assertRaises(L.WarmStartError):
            SA.draw(C.make_config(raw, sampling=True), model=Untouchable(), tokenizer=Untouchable())
        self.assertFalse(Path(raw["preference_samples"]).exists())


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
                      snapshots=SNAPSHOTS, model=model, tokenizer=tok)
        self.assertEqual(rec["counts"]["drawn"], 5)
        rows = self.check_rows(raw, sft_man["training"]["adapter_sha256"])
        self.assertEqual(len(rows) + sum(rec["counts"]["dropped"].values()), 5)
        self.assertEqual(rec["labelgen"]["sha256"], hashlib.sha256(Path(self.bin).read_bytes()).hexdigest())
        self.assertEqual(rec["registries"], {"review": sorted(D.registry_tool_names("review"))})
        for row in rows:
            self.assertEqual(sorted(t["function"]["name"] for t in row["tools"]), sorted(D.registry_tool_names("review")))
            self.assertNotIn("violation", json.dumps(row))

    def test_scripted_episode_row(self):
        """An episode with tool calls is a row DPO accepts; one that ran out of budget is dropped."""
        run, sft_man = self.sft_run()
        h = sft_man["training"]["adapter_sha256"]
        raw = self.sample_raw(run, "scripted.jsonl")
        cfg = C.make_config(raw, sampling=True)
        _, tok = self.base()
        p = RO.tier2_prompt(self.tasks[0], None, self.bin, SNAPSHOTS)
        gate = G.LabelgenGate(self.bin)
        counts = {"dropped": {"budget_exhausted": 0, "no_answer": 0, "think_tag": 0}}
        turns, _ = honest_review(self.bin, self.tasks[0])
        row = SA._tier2_row(Scripted(tok, turns), tok, p, 0, 1, self.bin, SNAPSHOTS, gate, cfg, counts)
        self.assertEqual((row["gate_passed"], row["outcome"]), (True, "correct"))
        wrong, _ = honest_review(self.bin, self.tasks[0], "defer")
        row2 = SA._tier2_row(Scripted(tok, wrong), tok, p, 1, 1, self.bin, SNAPSHOTS, gate, cfg, counts)
        self.assertEqual((row2["gate_passed"], row2["outcome"]), (True, "undecided"))
        get = '<tool_call>{"name": "get_state", "arguments": {}}</tool_call>'
        self.assertIsNone(SA._tier2_row(Scripted(tok, [get] * 6 + ['{"suggested_action": "defer"}']), tok, p, 2, 1,
                                        self.bin, SNAPSHOTS, gate, cfg, counts))
        self.assertIsNone(SA._tier2_row(Scripted(tok, [get] * 7), tok, p, 3, 1, self.bin, SNAPSHOTS, gate, cfg, counts))
        self.assertEqual(counts["dropped"], {"budget_exhausted": 2, "no_answer": 0, "think_tag": 0})
        rows = [dict(r, source_adapter_sha256=h, seed=SEED) for r in (row, row2)]
        Path(cfg.preference_samples).write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        self.assertEqual(len(self.check_rows(raw, h)), 2)
        self.assertEqual([m["role"] for m in row["messages"]], ["assistant", "tool", "tool", "assistant"])


if __name__ == "__main__":
    unittest.main()
