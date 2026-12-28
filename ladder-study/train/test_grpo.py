"""GRPO (Task 1.8) and the rollouts it shares with the sampler: tier-1 GRPO under D-18
(decider prompts, the tier-1 reward, no gate, a run on the tiny model), the config keys,
group-relative advantages, tool-call parsing, tier-2 episodes against the real ``labelgen tools`` and gate, the loss mask, the reference, and runs on
the tiny model.

The labelgen binary is built from this checkout's ``semantic-map/go`` into a temporary
directory (as ``eval/test_labelgen_integration.py`` does); the tier-2 tests skip, with the
reason, when Go is not installed. Tier-2 records are the train split of the labelgen
fixture (``eval/testdata/labelgen``, training families only) as ``gen/tier2_tasks.py``
builds them, written to a temporary ``tier2/train.jsonl``; no val, test or real file is
opened.
"""

from __future__ import annotations

import atexit
import contextlib
import hashlib
import io
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(STUDY / "gen"))

import budget as B  # noqa: E402
import config as C  # noqa: E402
import dpo as D  # noqa: E402
import grpo as GR  # noqa: E402
import loop as L  # noqa: E402
import manifest as MF  # noqa: E402
import rollout as RO  # noqa: E402
import samples as S  # noqa: E402
import sft  # noqa: E402
from test_sft import RECORDS as SFT_RECORDS  # noqa: E402
from tiny_lm import SKIP_REASON, TRAIN_STACK, corpus, tiny  # noqa: E402

import gate as G  # noqa: E402  (eval, on sys.path via rollout)
import prompts as P  # noqa: E402
import reward as RW  # noqa: E402
import tier2_tasks  # noqa: E402

FIXTURE = STUDY / "eval" / "testdata" / "labelgen"
SNAPSHOTS = str(FIXTURE / "snapshots")
GO_MODULE = STUDY.parent / "semantic-map" / "go"
SEED = 4

_BIN: list = []


def labelgen_bin() -> str:
    """The labelgen binary, built once per process from this checkout; SkipTest without Go."""
    if not _BIN:
        if shutil.which("go") is None:
            raise unittest.SkipTest("Go is not installed; the tier-2 rollout tests need a labelgen binary built "
                                    "from semantic-map/go/cmd/labelgen")
        tmp = tempfile.mkdtemp(prefix="labelgen-train-")
        atexit.register(shutil.rmtree, tmp, True)
        out = os.path.join(tmp, "labelgen")
        proc = subprocess.run(["go", "build", "-o", out, "./cmd/labelgen"], cwd=GO_MODULE, capture_output=True,
                              text=True, timeout=600)
        if proc.returncode != 0:
            raise RuntimeError(f"go build ./cmd/labelgen failed:\n{proc.stderr}")
        _BIN.append(out)
    return _BIN[0]


_TASKS: list = []


def train_tasks() -> list:
    """The labelgen fixture's tier-2 train-split tasks (built in memory)."""
    if not _TASKS:
        out, _ = tier2_tasks.build(str(FIXTURE), seed=0)
        _TASKS.extend(out["train"])
    return _TASKS


def pick_tasks(n_review=2, n_explain=1) -> list:
    ts = train_tasks()
    rev = [t for t in ts if t["task"] == "review"][:n_review]
    ex = [t for t in ts if t["task"] == "explain" and t["registry"] == "explain"][:n_explain]
    return rev + ex


def tool_lines(binary: str, sid: str, calls: list, registry: str = "review") -> list[str]:
    """The answer lines of one ``labelgen tools`` session, verbatim."""
    lines = "".join(json.dumps(c) + "\n" for c in calls)
    proc = subprocess.run([binary, "tools", "-snapshot", os.path.join(SNAPSHOTS, sid + ".json"), "-registry",
                           registry], input=lines, capture_output=True, text=True, timeout=120, check=True)
    return proc.stdout.splitlines()


def write_jsonl(path: Path, rows) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return str(path)


def call(name, args, i=0, turn=0):
    return {"name": name, "arguments": args}


def tool_call_text(*calls) -> str:
    return " ".join("<tool_call>" + json.dumps(c) + "</tool_call>" for c in calls)


class Scripted:
    """A policy that answers turn k with ``texts[k]`` and records the contexts it saw."""

    def __init__(self, tokenizer, texts):
        self.tok, self.texts, self.seen = tokenizer, list(texts), []

    def generate(self, ctx, seed):
        text = self.texts[len(self.seen)]
        self.seen.append((list(ctx), seed))
        return list(self.tok(text, add_special_tokens=False)["input_ids"]) + [self.tok.eos_token_id], text


class Untouchable:
    def __getattr__(self, name):
        raise AssertionError("the model was touched")


class Tier2Fixture(unittest.TestCase):
    """Tier-2 train tasks, an explain prompt, configs; a fabricated tier-2 SFT run."""
    n_review, n_explain = 2, 1

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="train-grpo-")
        self.root = Path(self.tmp.name)
        self.tasks = pick_tasks(self.n_review, self.n_explain)
        self.t2_path = write_jsonl(self.root / "tier2" / "train.jsonl", self.tasks)
        self.explain = self.root / "explain-v2.filled.md"
        self.explain.write_text("You answer one question about a machine's state model.", encoding="utf-8")
        self.n = 0

    def tearDown(self):
        self.tmp.cleanup()

    def raw(self, **kw):
        r = {"technique": "sft", "tier": 2, "student": "student_0_6b", "seed": SEED, "lr": 1e-2, "batch": 1,
             "lora_r": 4, "lora_alpha": 8, "max_steps": 5, "cap_gpu_hours": 2.0, "train_data": [self.t2_path]}
        r.update(kw)
        return r

    def texts(self):
        out = [P.REASON_SYSTEM + P.REVIEW_CITE_ADDENDUM, self.explain.read_text() + P.EXPLAIN_VALUE_ADDENDUM,
               P.NO_MORE_CALLS, "A B C confirm reject defer"]
        for t in self.tasks:
            out += [t.get("rendering") or "", t.get("question") or ""]
        return out + list(self.extra_texts())

    def extra_texts(self):
        return []

    def base(self):
        return tiny(self.texts())  # the same random base and tokenizer every call

    def sft_run(self, gpu_hours=0.25, real_adapter=True, device=None, **kw):
        """A fabricated finished tier-2 SFT run (fast; sft.py's tier-2 run is tested in test_gold.py): a real LoRA adapter on the tiny
        base with random lora_B (so the SFT policy is not the base), and its manifest. ``device``
        (a resolved device) adds the manifest's ``device`` record; without it the manifest is
        one written before the key existed."""
        self.n += 1
        run = self.root / f"sft-run-{self.n}"
        cfg = C.make_config(self.raw(**kw))
        (run / L.ADAPTER_DIR).mkdir(parents=True)
        if real_adapter:
            import torch
            model, _ = self.base()
            model = L.add_lora(model, cfg)
            g = torch.Generator().manual_seed(self.n)
            with torch.no_grad():
                for name, p in model.named_parameters():
                    if "lora_B" in name:
                        p.copy_(torch.randn(p.shape, generator=g) * 0.05)
            model.save_pretrained(run / L.ADAPTER_DIR)
        else:
            (run / L.ADAPTER_DIR / "adapter_model.safetensors").write_bytes(b"weights %d" % self.n)
        clock = [0.0]
        b = B.GpuBudget.from_config(cfg, clock=lambda: clock[0])
        b.start()
        clock[0] = gpu_hours * 3600
        b.charge()
        data = cfg.train_data[0]
        m = MF.build_manifest(cfg, run_id=f"sft-t2-{self.n}", budget=b, started_at="2026-12-17T10:00:00+00:00",
                              ended_at="2026-12-17T10:15:00+00:00", status="finished",
                              read_hashes={L.hash_key(data): hashlib.sha256(Path(data).read_bytes()).hexdigest()})
        m["training"] = {"adapter_sha256": L.adapter_sha256(run / L.ADAPTER_DIR)}
        m["run_dir"] = str(run.resolve())
        if device is not None:
            m["device"] = L.device_record(cfg.device, device, "float32")
        MF.write_run_manifest(run, m)
        return run, m

    def grpo_raw(self, run, **kw):
        m = json.loads((run / MF.MANIFEST_NAME).read_text())
        base = dict(technique="grpo", warm_start_adapter=str(run), warm_start_gpu_hours=m["gpu_hours"],
                    grpo_group_size=2, max_new_tokens=4)
        base.update(kw)
        return self.raw(**base)

    def config_file(self, raw) -> str:
        p = self.root / f"cfg-{len(list(self.root.glob('cfg-*')))}.json"
        p.write_text(json.dumps(raw), encoding="utf-8")
        return str(p)


# --- torch-free -------------------------------------------------------------------------

class TestConfig(Tier2Fixture):
    def test_grpo_keys_and_defaults(self):
        run, _ = self.sft_run(real_adapter=False)
        cfg = C.make_config(self.grpo_raw(run, grpo_group_size=None, max_new_tokens=None))
        self.assertEqual((cfg.grpo_group_size, cfg.grpo_temperature, cfg.grpo_kl_coef, cfg.max_new_tokens),
                         (8, 1.0, 0.04, 1024))
        self.assertEqual({k: cfg.to_dict()[k] for k in C.GRPO_DEFAULTS}, C.GRPO_DEFAULTS)  # recorded in the manifest
        self.assertEqual(C.make_config(self.grpo_raw(run, grpo_kl_coef=0)).grpo_kl_coef, 0.0)
        for kw in (dict(grpo_group_size=1), dict(grpo_group_size=2.0), dict(grpo_temperature=0),
                   dict(grpo_kl_coef=-0.1), dict(max_new_tokens=0), dict(dpo_beta=0.1)):
            with self.subTest(kw=kw), self.assertRaises(C.ConfigError):
                C.make_config(self.grpo_raw(run, **kw))
        for kw in (dict(grpo_group_size=4), dict(grpo_temperature=1.0), dict(grpo_kl_coef=0.1),
                   dict(max_new_tokens=8)):
            with self.subTest(kw=kw), self.assertRaises(C.ConfigError):
                C.make_config(self.raw(**kw))  # sft has none of them
        self.assertIsNone(C.make_config(self.raw()).grpo_group_size)

    def test_sampling_config(self):
        run, m = self.sft_run(real_adapter=False)
        dpo = dict(technique="dpo", warm_start_adapter=str(run), warm_start_gpu_hours=m["gpu_hours"])
        new = str(self.root / "samples" / "s.jsonl")
        (self.root / "samples").mkdir()
        cfg = C.make_config(self.raw(preference_samples=new, **dpo), sampling=True)
        self.assertEqual(cfg.preference_samples, new)
        with self.assertRaises(C.ConfigError):  # not there yet: DPO itself refuses
            C.make_config(self.raw(preference_samples=new, **dpo))
        Path(new).write_text("")
        with self.assertRaises(C.ConfigError):  # never overwritten
            C.make_config(self.raw(preference_samples=new, **dpo), sampling=True)
        for bad in (self.root / "val" / "s.jsonl", self.root / "samples" / "test.jsonl",
                    self.root / "split" / "Validation" / "s.jsonl"):
            with self.subTest(bad=str(bad)), self.assertRaises(C.ConfigError):
                C.make_config(self.raw(preference_samples=str(bad), **dpo), sampling=True)
        with self.assertRaises(C.ConfigError):  # only a dpo config is sampled for
            C.make_config(self.grpo_raw(run), sampling=True)


class Tier1Fixture(Tier2Fixture):
    """Tier-1 train records (test_sft's hand-made fixtures), a fabricated tier-1 SFT run (a
    random LoRA adapter on the tiny base), tier-1 GRPO configs."""

    def setUp(self):
        super().setUp()
        self.t1_path = write_jsonl(self.root / "split" / "tier1" / "train.jsonl", SFT_RECORDS)

    def raw(self, **kw):
        r = {"technique": "sft", "tier": 1, "student": "student_0_6b", "seed": SEED, "lr": 1e-2, "batch": 2,
             "lora_r": 4, "lora_alpha": 8, "max_steps": 5, "cap_gpu_hours": 2.0, "train_data": [self.t1_path]}
        r.update(kw)
        return r

    def texts(self):
        return corpus(sft.tier1_conversations(SFT_RECORDS)) + ["A B C a b c the answer is maybe"]

    def grpo_main(self, run, out, cfg=None, extra=(), **kw):
        model, tok = self.base()
        argv = ["--config", self.config_file(self.grpo_raw(run, **(cfg or {}))), "--out", str(self.root / out),
                *extra]
        with contextlib.redirect_stdout(io.StringIO()):
            GR.main(argv, model=model, tokenizer=tok, **kw)
        return json.loads((self.root / out / MF.MANIFEST_NAME).read_text())


class TestTier1Config(Tier1Fixture):
    def test_max_new_tokens_defaults_to_and_is_capped_at_16(self):
        run, _ = self.sft_run(real_adapter=False)
        self.assertEqual(C.make_config(self.grpo_raw(run, max_new_tokens=None)).max_new_tokens, 16)
        self.assertEqual(C.make_config(self.grpo_raw(run, max_new_tokens=16)).max_new_tokens, 16)
        with self.assertRaises(C.ConfigError):
            C.make_config(self.grpo_raw(run, max_new_tokens=17))

    def test_build_prompts_are_the_decider_questions(self):
        run, _ = self.sft_run(real_adapter=False)
        cfg = C.make_config(self.grpo_raw(run))
        prompts, rep = GR.build(cfg, None, None, None)
        # 5 trainable records (one tier-0-settled skipped), 3 of them undirected: 5 action + 3 orientation
        self.assertEqual(sorted(p.item_id for p in prompts),
                         sorted([f"{r['id']}#action" for r in SFT_RECORDS[:5]]
                                + [f"{r['id']}#orientation" for r in SFT_RECORDS[2:5]]))
        self.assertEqual((rep["prompts"], rep["by_question"], rep["records"]),
                         (8, {"action": 5, "orientation": 3}, 5))
        self.assertIn("D-18", rep["reward"])
        self.assertNotIn("labelgen", rep)
        self.assertNotIn("gate_pinned", rep)

    def test_gate_arguments_refused_before_model_work(self):
        run, _ = self.sft_run(real_adapter=False)
        for extra in (["--labelgen", "/nonexistent/labelgen"], ["--snapshots", SNAPSHOTS],
                      ["--explain-prompt", str(self.explain)]):
            out = self.root / "refused"
            with self.subTest(extra=extra), self.assertRaises(C.ConfigError):
                GR.main(["--config", self.config_file(self.grpo_raw(run)), "--out", str(out), *extra],
                        model=Untouchable(), tokenizer=Untouchable())
            self.assertFalse(out.exists())
        with self.assertRaises(C.ConfigError):  # no gate to opt out of
            GR.main(["--config", self.config_file(self.grpo_raw(run)), "--out", str(self.root / "r2")],
                    model=Untouchable(), tokenizer=Untouchable(), allow_unpinned_gate=True)
        self.assertFalse((self.root / "r2").exists())



class TestTier2NeedsTheGate(Tier2Fixture):
    def test_tier2_still_needs_the_gate(self):
        run, _ = self.sft_run(real_adapter=False)
        t2 = self.grpo_raw(run)
        C.make_config(t2)  # a valid tier-2 GRPO config: the refusals below are the missing gate's
        out = self.root / "t2"
        with self.assertRaises(C.ConfigError):
            GR.main(["--config", self.config_file(t2), "--out", str(out), "--snapshots", SNAPSHOTS],
                    model=Untouchable(), tokenizer=Untouchable())
        with self.assertRaises(C.ConfigError):
            GR.build(C.make_config(t2), None, None, SNAPSHOTS)
        self.assertFalse(out.exists())


@unittest.skipUnless(TRAIN_STACK, SKIP_REASON)
class TestTier1Run(Tier1Fixture):
    def test_tier1_steps_manifest_and_dumps(self):
        run, sft_man = self.sft_run()
        man = self.grpo_main(run, "grpo-t1", cfg={"max_steps": 3, "sample_dump_every": 1, "sample_dump_n": 2})
        out = self.root / "grpo-t1"
        self.assertEqual((man["status"], man["technique"], man["tier"], man["training"]["steps"]),
                         ("finished", "grpo", 1, 3))
        log = [json.loads(x) for x in (out / GR.GRPO_LOG).read_text().splitlines()]
        self.assertEqual([x["step"] for x in log], [1, 2, 3])
        self.assertTrue(all(x["groups"] == 2 and x["completions"] == 4 for x in log))  # batch 2 x G 2
        self.assertEqual(man["config"]["max_new_tokens"], 4)
        self.assertEqual(man["data"]["reward"], GR.REWARD_TIER1)
        self.assertEqual(man["data"]["prompts"], 8)
        self.assertNotIn("labelgen", man["data"])
        self.assertEqual(man["warm_start"]["adapter_sha256"], sft_man["training"]["adapter_sha256"])
        self.assertEqual(man["budget"]["warm_start_gpu_hours"], sft_man["gpu_hours"])
        self.assertEqual(man["training"]["adapter_sha256"], L.adapter_sha256(out / L.ADAPTER_DIR))
        rid = "grpo-tier1-student_0_6b-seed4"
        for step in (1, 2, 3):
            rows = [json.loads(x) for x in (out / S.SAMPLES_DIR / rid / f"step_{step}.jsonl").read_text().splitlines()]
            self.assertEqual(len(rows), 2)
            for r in rows:
                self.assertTrue(r["prompt_id"].endswith(("#action", "#orientation")))
                self.assertIn(r["reward"], (-1.0, -0.3, 1.0))

    def test_rewards_are_rl_reward_tier1_and_the_adapter_moves(self):
        run, sft_man = self.sft_run()
        seen = []
        real = RW.rl_reward_tier1

        def spy(pred, rec):
            r = real(pred, rec)
            seen.append((pred, r))
            return r

        # a scripted policy turn per draw: readable correct, wrong, defer and unreadable answers,
        # so groups have reward variance and the update moves the adapter
        texts = ["A", "B", "C", "", "maybe", "b"]
        orig_turn = RO.tier1_turn

        def scripted(policy, tokenizer, rec, question, seed):
            t = orig_turn(policy, tokenizer, rec, question, seed)
            text = texts[len(seen) % len(texts)]
            ids = tuple(tokenizer(text, add_special_tokens=False)["input_ids"]) + (tokenizer.eos_token_id,)
            return RO.Turn(t.context_ids, ids, text, first_token=RO.first_token_text(tokenizer, ids))

        RW.rl_reward_tier1, RO.tier1_turn = spy, scripted
        try:
            man = self.grpo_main(run, "grpo-t1-sig", cfg={"max_steps": 2, "grpo_group_size": 3})
        finally:
            RW.rl_reward_tier1, RO.tier1_turn = real, orig_turn
        self.assertEqual(len(seen), 2 * 2 * 3)
        self.assertTrue(all(isinstance(p["first_token"], str) for p, _ in seen))  # the decider's token reading
        self.assertEqual({p["first_token"] for p, _ in seen if p["completion"] == ""}, {"<|im_end|>"})
        for pred, r in seen:
            self.assertEqual(r, real(pred, next(x for x in SFT_RECORDS if pred["item_id"].startswith(x["id"] + "#"))))
        self.assertIn(-1.0, [r for p, r in seen if p["completion"] in ("", "maybe")])
        self.assertTrue(all(r == -1.0 for p, r in seen if p["completion"] in ("", "maybe")))
        self.assertNotEqual(man["training"]["adapter_sha256"], sft_man["training"]["adapter_sha256"])

    def test_cap_stops_the_tier1_run(self):
        run, _ = self.sft_run()
        clock = [0.0]

        def wrap(step):
            def timed(n):
                clock[0] += 0.4 * 3600
                return step(n)
            return timed

        man = self.grpo_main(run, "grpo-t1-cap", cfg={"max_steps": 50}, wrap_step=wrap, clock=lambda: clock[0])
        self.assertEqual((man["training"]["steps"], man["training"]["stopped_by"]), (4, "cap"))


class TestAdvantages(unittest.TestCase):
    def test_zero_std_group_is_zero(self):
        for rs in ([-1.0, -1.0, -1.0], [-0.3] * 7, [1.0, 1.0]):
            with self.subTest(rs=rs):
                self.assertEqual(GR.group_advantages(rs), [0.0] * len(rs))

    def test_group_relative(self):
        a = GR.group_advantages([1.0, -1.0])  # mean 0, population std 1
        self.assertAlmostEqual(a[0], 1 / (1 + GR.ADV_EPS))
        self.assertAlmostEqual(a[1], -1 / (1 + GR.ADV_EPS))
        a = GR.group_advantages([1.0, -0.3, -1.0, -1.0])
        mean = (1.0 - 0.3 - 1.0 - 1.0) / 4
        std = math.sqrt(sum((r - mean) ** 2 for r in [1.0, -0.3, -1.0, -1.0]) / 4)
        self.assertEqual(len(a), 4)
        for got, r in zip(a, [1.0, -0.3, -1.0, -1.0]):
            self.assertAlmostEqual(got, (r - mean) / (std + GR.ADV_EPS))
        self.assertAlmostEqual(sum(a), 0.0)


class TestToolCallParsing(unittest.TestCase):
    def test_qwen_format(self):
        text = 'reading both <tool_call>\n{"name": "get_property", "arguments": {"property": "a"}}\n</tool_call>' \
               '<tool_call>{"name": "get_state", "arguments": {}}</tool_call>'
        content, calls = RO.parse_tool_calls(text, 3)
        self.assertEqual(content, "reading both")
        self.assertEqual(calls, [
            {"id": "call_3_0", "type": "function", "function": {"name": "get_property", "arguments": '{"property": "a"}'}},
            {"id": "call_3_1", "type": "function", "function": {"name": "get_state", "arguments": "{}"}}])

    def test_malformed_is_text(self):
        for text in ('{"suggested_action": "confirm"}', "<tool_call>not json</tool_call>",
                     '<tool_call>{"arguments": {}}</tool_call>', '<tool_call>["get_state"]</tool_call>'):
            with self.subTest(text=text):
                self.assertEqual(RO.parse_tool_calls(text, 0), (text, []))


class TestDumps(unittest.TestCase):
    def test_due_at_multiples(self):
        d = S.SampleDumper("/nonexistent", "r", SEED)  # plan defaults: every 50 steps, 20 samples
        self.assertEqual([s for s in range(1, 201) if d.due(s)], [50, 100, 150, 200])
        self.assertEqual((d.every, d.n), (50, 20))


class TestGatePin(unittest.TestCase):
    """The gate is the labelgen binary; it must be a clean build of STUDY.lock's di_agent_commit."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.commit = C.read_lock()["di_agent_commit"]

    def tearDown(self):
        self.tmp.cleanup()

    START = b"0w\xaf\x0c\x92t\x08\x02A\xe1\xc1\x07\xe6\xd6\x18\xe6"  # Go's modinfo sentinels
    END = b"\xf92C1\x86\x18 r\x00\x82B\x10A\x16\xd8\xf2"

    @staticmethod
    def uvarint(n: int) -> bytes:
        out = b""
        while True:
            c = n & 0x7F
            n >>= 7
            out += bytes([c | (0x80 if n else 0)])
            if not n:
                return out

    def blob(self, settings, path=RO.LABELGEN_MAIN) -> bytes:
        """A Go >= 1.18 build-info blob (header, ptr size, inline flag, version, modinfo)."""
        mod = (f"path\t{path}\nmod\tgithub.com/DiyazY/di-agent\t(devel)\t\n"
               + "".join(f"build\t{k}={v}\n" for k, v in settings)).encode()
        mod = self.START + mod + self.END
        head = b"\xff Go buildinf:" + bytes([8, 2])
        head += b"\0" * (32 - len(head))
        return head + self.uvarint(8) + b"go1.26.5" + self.uvarint(len(mod)) + mod

    def clean(self, **over):
        st = [("-buildmode", "exe"), ("-compiler", "gc"), ("CGO_ENABLED", "1"), ("GOARCH", "arm64"),
              ("GOOS", "darwin"), ("GOARM64", "v8.0"), ("vcs", "git"), ("vcs.revision", self.commit),
              ("vcs.time", "2026-12-04T07:47:37Z"), ("vcs.modified", "false")]
        d = dict(st)
        d.update(over)
        return [(k, v) for k, v in d.items() if v is not None]

    def fake(self, body: bytes, name="labelgen") -> str:
        p = Path(self.tmp.name) / name
        p.write_bytes(b"\x7fELF...code..." + body + b"...")
        p.chmod(0o755)
        return str(p)

    def test_pinned_only_for_a_clean_build_of_the_commit(self):
        info = RO.labelgen_info(self.fake(self.blob(self.clean())))
        self.assertEqual((info["vcs_revision"], info["vcs_modified"], info["pinned"], info["pin_problems"]),
                         (self.commit, False, True, []))
        self.assertTrue(RO.require_pinned(info))
        stamp = b"build\tvcs.revision=" + self.commit.encode() + b"\nbuild\tvcs.modified=false\n"
        bad = {
            "other commit": self.blob(self.clean(**{"vcs.revision": "0" * 40})),
            "modified": self.blob(self.clean(**{"vcs.modified": "true"})),
            "no stamp": self.blob(self.clean(vcs=None, **{"vcs.revision": None, "vcs.modified": None})),
            "no modified flag": self.blob(self.clean(**{"vcs.modified": None})),
            "-ldflags": self.blob(self.clean() + [("-ldflags", '"-s -w"')]),
            "-gcflags": self.blob(self.clean() + [("-gcflags", "all=-N")]),
            "-tags": self.blob(self.clean() + [("-tags", "evil")]),
            "GOEXPERIMENT": self.blob(self.clean() + [("GOEXPERIMENT", "x")]),
            "another main package": self.blob(self.clean(), path="github.com/x/evil"),
            "stamp twice in the blob": self.blob(self.clean() + [("vcs.revision", self.commit)]),
            "two build-info blobs": self.blob(self.clean()) + self.blob(self.clean()),
            # the regex of round 1 accepted this: an unstamped build with the stamp lines appended
            "stamp appended outside the blob": self.blob(self.clean(vcs=None, **{"vcs.revision": None,
                                                                                 "vcs.modified": None})) + stamp,
            "stamp text without any blob": stamp,
        }
        for name, body in bad.items():
            info = RO.labelgen_info(self.fake(body, name.replace(" ", "-")))
            with self.subTest(name):
                self.assertFalse(info["pinned"], info["pin_problems"])
                with self.assertRaises(RO.GateNotPinned):
                    RO.require_pinned(info)
                self.assertFalse(RO.require_pinned(info, allow_unpinned=True))  # tests only: recorded as false

    def test_reads_a_real_go_binary(self):
        info = RO.labelgen_info(labelgen_bin())  # built in a worktree: no VCS stamp, so not pinned
        self.assertEqual(info["main_path"], RO.LABELGEN_MAIN)
        self.assertTrue(info["go_version"].startswith("go1."))
        self.assertIn("-buildmode=exe", info["build_settings"])
        self.assertFalse(info["pinned"])


# --- tier 2 against labelgen ---------------------------------------------------------------

def honest_review(binary, t, action=None, cite=True):
    """A scripted review episode: get_property on both ends, then the JSON answer citing the
    values the tool server returned. ``action`` None: the correct decision."""
    sid = t["snapshot_id"]
    calls = [{"tool": "get_property", "args": {"property": p}} for p in (t["from"], t["to"])]
    props = [json.loads(x)["property"] for x in tool_lines(binary, sid, calls)]
    positive = t["label"] == "causal" or (t["undirected"] and t["label_reverse"] == "causal")
    end = t["from"] if t["label"] == "causal" else t["to"]
    correct = "confirm" if positive else "reject"
    action = action or correct
    ans = {"analysis": "read both ends", "suggested_action": action, "from": end if action == "confirm" else "",
           "citations": [{"kind": "property", "id": p["id"], "value": p["value"]} for p in props] if cite else []}
    turns = [tool_call_text(call("get_property", {"property": t["from"]}), call("get_property", {"property": t["to"]})),
             json.dumps(ans)]
    return turns, correct


@unittest.skipUnless(TRAIN_STACK, SKIP_REASON)
class TestTier2Episode(Tier2Fixture):
    def setUp(self):
        super().setUp()
        self.bin = labelgen_bin()
        self.review = self.tasks[0]

    def extra_texts(self):
        # the tool answers of the review's two get_property calls, so each is one known token
        t = pick_tasks(1, 0)[0]
        return tool_lines(labelgen_bin(), t["snapshot_id"],
                          [{"tool": "get_property", "args": json.dumps({"property": p})} for p in (t["from"], t["to"])])

    def prompt(self, rec=None):
        return RO.tier2_prompt(rec or self.review, self.explain.read_text(), self.bin, SNAPSHOTS)

    def test_tools_offered_are_the_registrys(self):
        p = self.prompt()
        self.assertEqual(sorted(t["function"]["name"] for t in p.tools), sorted(D.registry_tool_names("review")))
        ex = self.prompt(self.tasks[-1])
        self.assertEqual(ex.registry, "explain")
        self.assertEqual(sorted(t["function"]["name"] for t in ex.tools), sorted(D.registry_tool_names("explain")))
        self.assertEqual((p.max_calls, ex.max_calls), (P.REASON_MAX_CALLS, P.EXPLAIN_MAX_CALLS))

    def test_episode_reward_is_the_table_value(self):
        _, tok = self.base()
        p = self.prompt()
        rec = self.review
        _, correct = honest_review(self.bin, rec)
        wrong = "reject" if correct == "confirm" else "confirm"
        # (answer action, cite?, expected reward) -- written from the plan's table: gate fail -1;
        # pass: +1 correct, -1 wrong, -0.3 defer
        for action, cite, want in ((None, True, 1.0), (wrong, True, -1.0), ("defer", True, -0.3),
                                   (None, False, -1.0)):
            with self.subTest(action=action, cite=cite):
                turns, _ = honest_review(self.bin, rec, action, cite)
                ep = RO.run_tier2(Scripted(tok, turns), tok, p, self.bin, seed=1)
                pred = ep.prediction("m", SEED)
                self.assertEqual(RW.rl_reward(pred, rec, G.LabelgenGate(self.bin), SNAPSHOTS), want)
        # an episode without the tool calls: the gate's tool-use rule fails it
        turns, _ = honest_review(self.bin, rec)
        ep = RO.run_tier2(Scripted(tok, turns[1:]), tok, p, self.bin, seed=1)
        self.assertEqual(ep.transcript, ())
        self.assertEqual(RW.rl_reward(ep.prediction("m", SEED), rec, G.LabelgenGate(self.bin), SNAPSHOTS), -1.0)

    def test_tool_message_is_the_servers_line_and_masked(self):
        model, tok = self.base()
        p = self.prompt()
        turns, _ = honest_review(self.bin, self.review)
        policy = Scripted(tok, turns)
        ep = RO.run_tier2(policy, tok, p, self.bin, seed=1)
        lines = tool_lines(self.bin, self.review["snapshot_id"],
                           [{"tool": "get_property", "args": json.dumps({"property": x})}
                            for x in (self.review["from"], self.review["to"])])
        tool_msgs = [m for m in ep.messages if m["role"] == "tool"]
        self.assertEqual([m["content"] for m in tool_msgs], lines)  # byte for byte
        self.assertEqual([m["tool_call_id"] for m in tool_msgs], ["call_0_0", "call_0_1"])
        self.assertEqual([r["response"] for r in ep.transcript], lines)
        self.assertEqual([m["role"] for m in ep.messages], ["assistant", "tool", "tool", "assistant"])
        self.assertFalse(ep.budget_exhausted)
        # the tool messages are context of the second turn ...
        ctx1 = list(ep.turns[1].context_ids)
        tool_tokens = set()
        for line in lines:
            span = tok(line, add_special_tokens=False)["input_ids"]
            self.assertNotIn(tok.unk_token_id, span)
            self.assertTrue(any(ctx1[i:i + len(span)] == span for i in range(len(ctx1) - len(span) + 1)))
            tool_tokens |= set(span)
        self.assertEqual(policy.seen[1][0], ctx1)
        # ... and the loss path (episode_logprobs, as grpo_step calls it) scores exactly the generated
        # tokens: with position-independent logits W, d(sum log p)/dW = counts - N softmax(W), so at W = 0
        # the gradient gives back the multiset of scored tokens
        import torch
        from collections import Counter

        class Bag(torch.nn.Module):
            def __init__(self, v):
                super().__init__()
                self.w = torch.nn.Parameter(torch.zeros(v))

            def forward(self, input_ids):
                return types.SimpleNamespace(logits=self.w.expand(1, input_ids.shape[1], -1))

        bag = Bag(len(tok))
        lp = GR.episode_logprobs(bag, ep.turns)
        gen = [t for turn in ep.turns for t in turn.gen_ids]
        self.assertEqual(len(lp), len(gen))
        lp.sum().backward()
        counts = (bag.w.grad + len(gen) / len(tok)).round().long().tolist()
        self.assertEqual({i: c for i, c in enumerate(counts) if c}, dict(Counter(gen)))
        self.assertTrue(any(counts[t] == 0 for t in tool_tokens - set(gen)))  # tool-only tokens never scored
        self.assertEqual(len(GR.episode_logprobs(model, ep.turns)), len(gen))

    def test_budget_then_one_turn_without_tools(self):
        _, tok = self.base()
        p = self.prompt()
        get = tool_call_text(call("get_state", {}))
        answer = '{"suggested_action": "defer"}'
        policy = Scripted(tok, [get] * P.REASON_MAX_CALLS + [answer])
        ep = RO.run_tier2(policy, tok, p, self.bin, seed=2)
        self.assertTrue(ep.budget_exhausted)
        self.assertEqual(ep.answer, answer)
        self.assertEqual(len(ep.transcript), P.REASON_MAX_CALLS)
        self.assertEqual(ep.messages[-2], {"role": "user", "content": P.NO_MORE_CALLS})
        tools_tok = tok.convert_tokens_to_ids("<tools>")
        self.assertEqual(policy.seen[0][0][0], tools_tok)   # tools offered
        self.assertNotEqual(policy.seen[-1][0][0], tools_tok)  # the last turn: no tools
        # calling tools again past the budget: no answer, and the call never reaches the server
        ep = RO.run_tier2(Scripted(tok, [get] * (P.REASON_MAX_CALLS + 1)), tok, p, self.bin, seed=2)
        self.assertIsNone(ep.answer)
        self.assertEqual(len(ep.transcript), P.REASON_MAX_CALLS)
        self.assertEqual(ep.messages[-1], {"role": "tool", "content": json.dumps({"error": "no more tool calls"}),
                                           "tool_call_id": f"call_{P.REASON_MAX_CALLS}_0"})
        self.assertEqual(ep.prediction("m", 0)["answer"], "")

    def test_tool_server_exit_status_fails_the_episode(self):
        _, tok = self.base()
        p = self.prompt()
        broken = self.root / "labelgen-broken"
        broken.write_text("#!/bin/sh\nexit 3\n")
        broken.chmod(0o755)
        # the server died at startup and the policy made no tool call: not scored as model behaviour
        with self.assertRaises(RO.ToolServerError):
            RO.run_tier2(Scripted(tok, ['{"suggested_action": "defer"}']), tok, p, str(broken), seed=1)
        # a healthy server exits 0
        RO.run_tier2(Scripted(tok, ['{"suggested_action": "defer"}']), tok, p, self.bin, seed=1)

    def test_verify_labelgen_catches_a_changed_binary_or_schemas(self):
        copy = self.root / "labelgen-copy"
        shutil.copy2(self.bin, copy)
        info = RO.labelgen_info(str(copy))
        RO.offered_tools(str(copy), "review")
        RO.verify_labelgen(info, ["review"])
        with open(copy, "ab") as f:
            f.write(b"\0")
        with self.assertRaises(RO.RolloutError):
            RO.verify_labelgen(info, ["review"])
        # same bytes, other schemas: a script whose schema answer changes between calls
        script = self.root / "labelgen-script"
        state = self.root / "n"
        good = json.dumps([{"type": "function", "function": {"name": n}} for n in D.registry_tool_names("review")])
        bad = json.dumps([{"type": "function", "function": {"name": n, "x": 1}} for n in D.registry_tool_names("review")])
        script.write_text(f"#!/bin/sh\nif [ -f {state} ]; then echo '{bad}'; else touch {state}; echo '{good}'; fi\n")
        script.chmod(0o755)
        info = RO.labelgen_info(str(script))
        RO.offered_tools(str(script), "review")
        with self.assertRaises(RO.RolloutError):
            RO.verify_labelgen(info, ["review"])

    def test_logprobs_at_the_sampling_temperature(self):
        import torch
        devices = ["cpu"] + (["mps"] if torch.backends.mps.is_available() else [])
        for dev in devices:
            model, tok = self.base()
            model = model.to(dev)
            ctx = RO.context_ids(tok, [{"role": "system", "content": "x"}, {"role": "user", "content": "y"}])
            for T in (0.5, 1.0, 1.7):
                pol = RO.HfPolicy(model, tok, T, 8)
                gen, text = pol.generate(ctx, 5)
                turn = RO._turn(pol, ctx, gen, text)
                self.assertEqual(len(turn.gen_logprobs), len(gen))
                got = GR.turn_logprobs(model, turn, T).detach().cpu()  # compared on the CPU, whatever the device
                with self.subTest(device=dev, T=T):
                    self.assertTrue(torch.allclose(got, torch.tensor(turn.gen_logprobs), atol=1e-5),
                                    (got, turn.gen_logprobs))
                    if T != 1.0:  # the T = 1 log-probabilities are not the sampling ones
                        self.assertFalse(torch.allclose(GR.turn_logprobs(model, turn).detach().cpu(),
                                                        torch.tensor(turn.gen_logprobs), atol=1e-5))

    def test_held_out_snapshots_refused_at_the_prompt(self):
        held = self.root / "data" / "test" / "snapshots"
        shutil.copytree(SNAPSHOTS, held)
        with self.assertRaises(C.ConfigError):
            RO.tier2_prompt(self.review, None, self.bin, str(held))

    def test_registry_mismatch_refused(self):
        fake = self.root / "fake-labelgen"
        fake.write_text("#!/bin/sh\necho '[{\"type\":\"function\",\"function\":{\"name\":\"get_state\"}}]'\n")
        fake.chmod(0o755)
        with self.assertRaises(RO.RolloutError):
            RO.offered_tools(str(fake), "review")


@unittest.skipUnless(TRAIN_STACK, SKIP_REASON)
class TestReference(Tier2Fixture):
    def test_reference_is_the_sft_adapter_and_restored(self):
        import torch
        run, _ = self.sft_run()
        model, tok = self.base()
        cfg = C.make_config(self.grpo_raw(run))
        hashes = {}
        import sft
        sft.read_records(cfg, hashes)
        policy = L.load_warm_start(model, L.check_warm_start(cfg, hashes))
        ref = GR.trainable_state(policy)
        turn = RO.Turn(tuple(range(5, 12)), (13, 14, 3), "")
        sft_lp = GR.turn_logprobs(policy, turn).detach()
        with torch.no_grad():
            for _, p_ in policy.named_parameters():
                if p_.requires_grad:
                    p_.add_(0.1)
        moved = GR.turn_logprobs(policy, turn).detach()
        self.assertFalse(torch.allclose(moved, sft_lp))
        with GR.reference(policy, ref):
            self.assertTrue(torch.allclose(GR.turn_logprobs(policy, turn), sft_lp))
        self.assertTrue(torch.allclose(GR.turn_logprobs(policy, turn).detach(), moved))

    def test_loss_at_the_reference(self):
        import torch
        lp = torch.tensor([-1.0, -2.0], requires_grad=True)
        loss = GR.completion_loss(lp, lp.detach(), 0.5, 0.04)
        self.assertAlmostEqual(float(loss.detach()), -0.5)  # ratio 1, KL 0
        loss.backward()
        self.assertTrue(torch.allclose(lp.grad, torch.tensor([-0.25, -0.25])))  # -A / n_tokens
        self.assertGreater(float(GR.completion_loss(lp, lp.detach() - 1, 0.0, 0.04)), 0)  # KL > 0 away from ref


@unittest.skipUnless(TRAIN_STACK, SKIP_REASON)
class TestGrpoRun(Tier2Fixture):
    def setUp(self):
        super().setUp()
        self.bin = labelgen_bin()

    def grpo_main(self, run, out, cfg=None, **kw):
        model, tok = self.base()
        argv = ["--config", self.config_file(self.grpo_raw(run, **(cfg or {}))), "--out", str(self.root / out),
                "--labelgen", self.bin, "--snapshots", SNAPSHOTS, "--explain-prompt", str(self.explain)]
        kw.setdefault("allow_unpinned_gate", True)  # the test binary is built in a worktree: no VCS stamp
        with contextlib.redirect_stdout(io.StringIO()):
            GR.main(argv, model=model, tokenizer=tok, **kw)
        return json.loads((self.root / out / MF.MANIFEST_NAME).read_text())

    def test_five_steps_manifest_and_dumps(self):
        run, sft_man = self.sft_run()
        man = self.grpo_main(run, "grpo", cfg={"sample_dump_every": 2, "sample_dump_n": 3})
        out = self.root / "grpo"
        self.assertEqual((man["status"], man["technique"], man["tier"], man["training"]["steps"]),
                         ("finished", "grpo", 2, 5))
        self.assertEqual(len((out / L.TRAIN_LOG).read_text().splitlines()), 5)
        log = [json.loads(x) for x in (out / GR.GRPO_LOG).read_text().splitlines()]
        self.assertEqual([x["step"] for x in log], [1, 2, 3, 4, 5])
        self.assertTrue(all(x["completions"] == 2 and -1.0 <= x["reward_mean"] <= 1.0 for x in log))
        c = man["config"]
        self.assertEqual((c["grpo_group_size"], c["grpo_temperature"], c["grpo_kl_coef"], c["max_new_tokens"]),
                         (2, 1.0, 0.04, 4))
        lg = man["data"]["labelgen"]
        self.assertEqual((lg["path"], lg["sha256"]),
                         (str(Path(self.bin).resolve()), hashlib.sha256(Path(self.bin).read_bytes()).hexdigest()))
        self.assertEqual(man["data"]["registries"], {"explain": sorted(D.registry_tool_names("explain")),
                                                     "review": sorted(D.registry_tool_names("review"))})
        self.assertEqual(man["data"]["prompts"], 3)
        self.assertIs(man["data"]["gate_pinned"], False)  # the test's opt-out, recorded
        self.assertEqual(man["warm_start"]["adapter_sha256"], sft_man["training"]["adapter_sha256"])
        self.assertEqual(man["budget"]["warm_start_gpu_hours"], sft_man["gpu_hours"])
        self.assertEqual(man["training"]["adapter_sha256"], L.adapter_sha256(out / L.ADAPTER_DIR))
        # dumps at the multiples of the interval only, nothing but the six fields
        dumps = sorted(p.name for p in (out / S.SAMPLES_DIR / "grpo-tier2-student_0_6b-seed4").iterdir())
        self.assertEqual(dumps, ["step_2.jsonl", "step_4.jsonl"])
        for name in dumps:
            rows = [json.loads(x) for x in (out / S.SAMPLES_DIR / "grpo-tier2-student_0_6b-seed4" / name)
                    .read_text().splitlines()]
            self.assertEqual(len(rows), 2)  # min(n=3, the step's 2 completions)
            for r in rows:
                self.assertEqual(set(r), {"run_id", "seed", "step", "prompt_id", "completion", "reward"})
                self.assertIn(r["reward"], (-1.0, -0.3, 1.0))
                self.assertNotIn("violation", r["completion"])

    def test_learning_signal_moves_the_adapter(self):
        run, sft_man = self.sft_run()
        # a test gate that passes about half the answers: rewards -0.3 / -1 vary inside groups
        gate = G.FakeGate(lambda a, s: len(json.dumps(a)) % 2 == 0)
        man = self.grpo_main(run, "grpo-sig", cfg={"max_steps": 3, "grpo_group_size": 4, "max_new_tokens": 6},
                             gate=gate)
        log = [json.loads(x) for x in (self.root / "grpo-sig" / GR.GRPO_LOG).read_text().splitlines()]
        self.assertLess(sum(x["zero_variance_groups"] for x in log), 3, log)
        self.assertNotEqual(man["training"]["adapter_sha256"], sft_man["training"]["adapter_sha256"])
        self.assertTrue(all(o.get("redact") for o in gate.options))
        self.assertTrue(all(isinstance(o.get("transcript"), list) for o in gate.options))

    def test_seeded_generation_is_deterministic(self):
        run, _ = self.sft_run()
        a = self.grpo_main(run, "det-a", cfg={"max_steps": 2, "sample_dump_every": 1})
        b = self.grpo_main(run, "det-b", cfg={"max_steps": 2, "sample_dump_every": 1})
        rid = "grpo-tier2-student_0_6b-seed4"
        for step in (1, 2):
            pa = (self.root / "det-a" / S.SAMPLES_DIR / rid / f"step_{step}.jsonl").read_text()
            pb = (self.root / "det-b" / S.SAMPLES_DIR / rid / f"step_{step}.jsonl").read_text()
            self.assertEqual(pa, pb)
        self.assertEqual(a["training"]["adapter_sha256"], b["training"]["adapter_sha256"])

    def test_cap_stops_the_run(self):
        run, sft_man = self.sft_run()
        clock = [0.0]

        def wrap(step):
            def timed(n):
                clock[0] += 0.4 * 3600  # generation + gate + reference + update, all inside the step
                return step(n)
            return timed

        man = self.grpo_main(run, "grpo-cap", cfg={"max_steps": 50}, wrap_step=wrap, clock=lambda: clock[0])
        # cap 2.0 less the 0.25 warm start: four 0.4 GPU-h steps (1.6) fit, a fifth (2.0) would not
        self.assertEqual((man["training"]["steps"], man["training"]["stopped_by"]), (4, "cap"))
        self.assertAlmostEqual(man["gpu_hours"], 1.6)
        self.assertAlmostEqual(man["budget"]["run_cap_gpu_hours"], 1.75)
        self.assertFalse(man["budget"]["overran"])

    def test_a_changed_gate_fails_the_run(self):
        run, _ = self.sft_run()
        lg = self.root / "lg" / "labelgen"
        lg.parent.mkdir()
        shutil.copy2(self.bin, lg)
        other = self.root / "lg" / "labelgen-stripped"
        subprocess.run(["go", "build", "-ldflags=-s -w", "-o", str(other), "./cmd/labelgen"], cwd=GO_MODULE,
                       check=True, capture_output=True, timeout=600)

        def wrap(step):
            def swapping(n):
                if n == 2:
                    os.replace(other, lg)  # another (working) build replaces the gate mid-run
                return step(n)
            return swapping

        model, tok = self.base()
        argv = ["--config", self.config_file(self.grpo_raw(run)), "--out", str(self.root / "swap"),
                "--labelgen", str(lg), "--snapshots", SNAPSHOTS, "--explain-prompt", str(self.explain)]
        with self.assertRaises(RO.RolloutError), contextlib.redirect_stdout(io.StringIO()):
            GR.main(argv, model=model, tokenizer=tok, wrap_step=wrap, allow_unpinned_gate=True)
        man = json.loads((self.root / "swap" / MF.MANIFEST_NAME).read_text())
        self.assertEqual((man["status"], man["training"]["steps"]), ("failed", 1))
        self.assertGreater(man["gpu_hours"], 0)  # the hours are charged

    def test_labelgen_is_resolved_once(self):
        """--labelgen as a symlink re-pointed mid-run: the run keeps executing the file it hashed."""
        run, _ = self.sft_run()
        real = self.root / "lg" / "labelgen"
        real.parent.mkdir()
        shutil.copy2(self.bin, real)
        broken = self.root / "lg" / "broken"
        broken.write_text("#!/bin/sh\nexit 3\n")
        broken.chmod(0o755)
        link = self.root / "lg" / "current"
        link.symlink_to(real)

        def wrap(step):
            def repoint(n):
                if n == 2:
                    tmp = self.root / "lg" / "tmp-link"
                    tmp.symlink_to(broken)
                    os.replace(tmp, link)  # as `ln -sfn` would
                return step(n)
            return repoint

        model, tok = self.base()
        argv = ["--config", self.config_file(self.grpo_raw(run, max_steps=3)), "--out", str(self.root / "link"),
                "--labelgen", str(link), "--snapshots", SNAPSHOTS, "--explain-prompt", str(self.explain)]
        with contextlib.redirect_stdout(io.StringIO()):
            GR.main(argv, model=model, tokenizer=tok, wrap_step=wrap, allow_unpinned_gate=True)
        man = json.loads((self.root / "link" / MF.MANIFEST_NAME).read_text())
        self.assertEqual((man["status"], man["training"]["steps"]), ("finished", 3))
        self.assertEqual(man["data"]["labelgen"]["path"], str(real.resolve()))

    def test_zero_steps_is_never_finished(self):
        run, _ = self.sft_run()
        clock = [0.0]

        def wrap(step):
            clock[0] += 2.0 * 3600  # model load and setup took the whole cap
            return step

        with self.assertRaises(L.NoStepsError):
            self.grpo_main(run, "grpo-zero", wrap_step=wrap, clock=lambda: clock[0])
        man = json.loads((self.root / "grpo-zero" / MF.MANIFEST_NAME).read_text())
        self.assertEqual((man["status"], man["training"]["steps"], man["training"]["stopped_by"]), ("failed", 0, "cap"))

    def test_failed_run_writes_a_failed_manifest(self):
        run, _ = self.sft_run()

        def wrap(step):
            def failing(n):
                if n == 3:
                    raise RuntimeError("labelgen tools exited")
                return step(n)
            return failing

        with self.assertRaises(RuntimeError):
            self.grpo_main(run, "grpo-fail", wrap_step=wrap)
        man = json.loads((self.root / "grpo-fail" / MF.MANIFEST_NAME).read_text())
        self.assertEqual((man["status"], man["training"]["steps"]), ("failed", 2))

    def test_refusals_before_model_work(self):
        run, _ = self.sft_run()
        model = Untouchable()
        held = self.root / "data" / "test" / "snapshots"
        shutil.copytree(SNAPSHOTS, held)
        val_prompt = self.root / "val" / "explain-v2.filled.md"
        val_prompt.parent.mkdir()
        val_prompt.write_text(self.explain.read_text())
        cases = {
            "explain without its prompt": (self.grpo_raw(run), ["--labelgen", self.bin, "--snapshots", SNAPSHOTS]),
            "no labelgen": (self.grpo_raw(run), ["--labelgen", str(self.root / "nope"), "--snapshots", SNAPSHOTS,
                                                 "--explain-prompt", str(self.explain)]),
            "no snapshots": (self.grpo_raw(run), ["--labelgen", self.bin, "--snapshots", str(self.root),
                                                  "--explain-prompt", str(self.explain)]),
            "a val train file": (self.grpo_raw(run, train_data=[write_jsonl(self.root / "x" / "val" / "tier2" /
                                                                            "train.jsonl", self.tasks)]),
                                 ["--labelgen", self.bin, "--snapshots", SNAPSHOTS]),
            "snapshots under test/": (self.grpo_raw(run), ["--labelgen", self.bin, "--snapshots", str(held),
                                                           "--explain-prompt", str(self.explain)]),
            "explain prompt under val/": (self.grpo_raw(run), ["--labelgen", self.bin, "--snapshots", SNAPSHOTS,
                                                               "--explain-prompt", str(val_prompt)]),
        }
        for name, (raw, extra) in cases.items():
            out = self.root / "refused"
            with self.subTest(name), self.assertRaises((ValueError, C.ConfigError)):
                GR.main(["--config", self.config_file(raw), "--out", str(out)] + extra, model=model,
                        tokenizer=model, allow_unpinned_gate=True)
            self.assertFalse(out.exists())
        # the gate must be the pinned release: no opt-out, refused before any model work
        out = self.root / "unpinned"
        with self.assertRaises(RO.GateNotPinned):
            GR.main(["--config", self.config_file(self.grpo_raw(run)), "--out", str(out), "--labelgen", self.bin,
                     "--snapshots", SNAPSHOTS, "--explain-prompt", str(self.explain)], model=model, tokenizer=model)
        self.assertFalse(out.exists())
        self.edit = json.loads((run / MF.MANIFEST_NAME).read_text())
        self.edit["technique"] = "distill"
        (run / MF.MANIFEST_NAME).write_text(json.dumps(self.edit))
        with self.assertRaises(L.WarmStartError):
            GR.main(["--config", self.config_file(self.grpo_raw(run)), "--out", str(self.root / "r2"), "--labelgen",
                     self.bin, "--snapshots", SNAPSHOTS, "--explain-prompt", str(self.explain)], model=model,
                    tokenizer=model)


if __name__ == "__main__":
    unittest.main()
