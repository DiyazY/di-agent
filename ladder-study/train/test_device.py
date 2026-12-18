"""The ``device`` option: validation, resolution (auto never picks mps), the manifest's
device record, the warm-start device-class refusal and, where Apple MPS is available,
a tiny SFT run and a tier-2 GRPO run on mps."""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import config as C  # noqa: E402
import loop as L  # noqa: E402
import manifest as MF  # noqa: E402
import mlx_sft  # noqa: E402
import sample as SA  # noqa: E402
from test_dpo import DpoFixture, tier1_rows  # noqa: E402
from tiny_lm import SKIP_REASON, TRAIN_STACK, tiny  # noqa: E402

if TRAIN_STACK:
    import torch  # noqa: E402
    MPS = torch.backends.mps.is_available()
    CUDA = torch.cuda.is_available()
else:
    MPS = CUDA = False
MPS_SKIP = "Apple MPS is not available on this machine"


@contextlib.contextmanager
def torch_as(fake):
    """``config.resolve_device`` sees ``fake`` as torch (availability only)."""
    orig = C._import_torch
    C._import_torch = lambda: fake
    try:
        yield
    finally:
        C._import_torch = orig


def fake_torch(cuda: bool, mps: bool):
    return SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: cuda),
                           backends=SimpleNamespace(mps=SimpleNamespace(is_available=lambda: mps)))


class TrainFile(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="train-device-")
        self.root = Path(self.tmp.name)
        data = self.root / "split/tier1/train.jsonl"
        data.parent.mkdir(parents=True)
        data.write_text('{"id": "x"}\n', encoding="utf-8")
        self.data = str(data)

    def tearDown(self):
        self.tmp.cleanup()

    def raw(self, **kw):
        r = {"technique": "sft", "tier": 1, "student": "student_0_6b", "seed": 1, "lr": 1e-2, "batch": 2,
             "lora_r": 4, "lora_alpha": 8, "max_steps": 5, "cap_gpu_hours": 1.0, "train_data": [self.data]}
        r.update(kw)
        return r


class TestConfigAndResolution(TrainFile):
    def test_default_is_auto_and_known_values_load(self):
        self.assertEqual(C.make_config(self.raw()).device, "auto")
        self.assertEqual(C.make_config(self.raw()).to_dict()["device"], "auto")
        for d in C.DEVICES:
            self.assertEqual(C.make_config(self.raw(device=d)).device, d)

    def test_unknown_values_refused(self):
        for bad in ("gpu", "MPS", "cuda:0", "", None, 1, True):
            with self.assertRaises(C.DeviceError, msg=repr(bad)):
                C.make_config(self.raw(device=bad))
        with self.assertRaises(C.DeviceError):
            C.resolve_device("metal", torch=fake_torch(True, True))

    def test_auto_never_picks_mps(self):
        self.assertEqual(C.resolve_device("auto", torch=fake_torch(cuda=False, mps=True)), "cpu")
        self.assertEqual(C.resolve_device("auto", torch=fake_torch(cuda=True, mps=True)), "cuda")
        self.assertEqual(C.resolve_device("auto", torch=fake_torch(cuda=False, mps=False)), "cpu")
        if TRAIN_STACK:  # this machine: cuda if it has it, else cpu, whatever mps says
            self.assertEqual(C.resolve_device("auto"), "cuda" if CUDA else "cpu")

    def test_explicit_device_must_be_available(self):
        none = fake_torch(cuda=False, mps=False)
        with self.assertRaisesRegex(C.DeviceError, "CUDA is not available"):
            C.resolve_device("cuda", torch=none)
        with self.assertRaisesRegex(C.DeviceError, "MPS is not available"):
            C.resolve_device("mps", torch=none)
        self.assertEqual(C.resolve_device("cpu", torch=none), "cpu")
        both = fake_torch(cuda=True, mps=True)
        self.assertEqual([C.resolve_device(d, torch=both) for d in ("cuda", "mps", "cpu")], ["cuda", "mps", "cpu"])

    def test_without_torch_only_cpu_resolves(self):
        orig = C._import_torch
        C._import_torch = lambda: None
        try:
            self.assertEqual((C.resolve_device("auto"), C.resolve_device("cpu")), ("cpu", "cpu"))
            for d in ("cuda", "mps"):
                with self.assertRaisesRegex(C.DeviceError, "torch is not installed"):
                    C.resolve_device(d)
        finally:
            C._import_torch = orig

    def test_device_class(self):
        self.assertEqual([C.device_class(d) for d in ("mps", "cuda", "cpu", None)],
                         ["mps", "cuda-or-cpu", "cuda-or-cpu", "cuda-or-cpu"])


@unittest.skipUnless(TRAIN_STACK, SKIP_REASON)
class TestLoopDevice(TrainFile):
    SYSTEM, USER = "decide one question", "state cpu rises Question: A) yes B) no Answer with the letter only."

    def convs(self):
        return [L.Conversation(f"i{i}", ({"role": "system", "content": self.SYSTEM},
                                         {"role": "user", "content": self.USER},
                                         {"role": "assistant", "content": a}),
                               template_kwargs={"enable_thinking": False}) for i, a in enumerate("ABA")]

    def run_(self, out, model=None, **cfg_kw):
        m, t = tiny([self.SYSTEM, self.USER, "A B"])
        m = m if model is None else model(m)
        hashes = {L.hash_key(self.data): hashlib.sha256(Path(self.data).read_bytes()).hexdigest()}
        res = L.run(C.make_config(self.raw(**cfg_kw)), self.root / out, self.convs(), model=m, tokenizer=t,
                    read_hashes=hashes)
        return res, json.loads(res.manifest_path.read_text()), m

    def test_default_device_manifest_unchanged_behaviour(self):
        res, man, m = self.run_("run")
        # auto leaves an injected model where it is (the CPU here, also on a CUDA host)
        self.assertEqual(man["device"], {"requested": "auto", "resolved": "cpu", "class": "cuda-or-cpu",
                                         "dtype": "float32"})
        self.assertEqual(next(m.parameters()).device.type, "cpu")
        self.assertEqual(man["config"]["device"], "auto")
        self.assertNotIn("note", man["budget"])
        self.assertEqual(res.steps, 5)

    def test_auto_never_moves_an_injected_model(self):
        """M-1: on a host where auto resolves to cuda, an injected CPU model stays on the CPU
        and the manifest records where it trained."""
        with torch_as(fake_torch(cuda=True, mps=True)):
            self.assertEqual(C.resolve_device("auto"), "cuda")
            res, man, m = self.run_("cuda-host")
        self.assertEqual((man["device"]["resolved"], next(m.parameters()).device.type), ("cpu", "cpu"))
        self.assertEqual(res.steps, 5)

    @unittest.skipUnless(MPS, MPS_SKIP)
    def test_auto_with_an_injected_mps_model_is_refused(self):
        with self.assertRaisesRegex(C.DeviceError, "auto never trains on mps"):
            self.run_("auto-mps", model=lambda m: m.to("mps"))
        man = json.loads((self.root / "auto-mps" / MF.MANIFEST_NAME).read_text())  # caught at placement: failed
        self.assertEqual((man["status"], man["training"]["steps"]), ("failed", 0))
        self.assertFalse((self.root / "auto-mps" / L.ADAPTER_DIR).exists())

    def test_unavailable_device_refused_before_any_model_work(self):
        with torch_as(fake_torch(cuda=False, mps=False)):
            for d in ("cuda", "mps"):
                with self.assertRaises(C.DeviceError):
                    L.run(C.make_config(self.raw(device=d)), self.root / d, self.convs(), model=object(),
                          tokenizer=object(), read_hashes={})
                self.assertFalse((self.root / d).exists())

    def test_model_dtype(self):
        self.assertEqual([L.model_dtype(d) for d in ("cuda", "cpu", "mps")],
                         [torch.bfloat16, torch.float32, torch.float32])

    @unittest.skipUnless(MPS, MPS_SKIP)
    def test_five_step_sft_on_mps(self):
        res, man, m = self.run_("mps", device="mps")
        self.assertEqual((man["status"], res.steps, res.stopped_by), ("finished", 5, "max_steps"))
        d = man["device"]
        self.assertEqual((d["requested"], d["resolved"], d["class"], d["dtype"]), ("mps", "mps", "mps", "float32"))
        self.assertTrue(d.get("chip") or d.get("chip_unavailable"))
        self.assertIn("not comparable to CSC GPU-hours", man["budget"]["note"])
        self.assertEqual(next(m.parameters()).device.type, "mps")
        self.assertEqual(len((self.root / "mps" / "train_log.jsonl").read_text().splitlines()), 5)


class TestMlxRefusesDevice(TrainFile):
    """M-2: the MLX path ignores ``device``, so it accepts only the default."""
    def test_explicit_device_refused_before_model_work(self):
        class Untouchable:
            def __getattr__(self, name):
                raise AssertionError("the model was touched")
        for d in ("cuda", "mps", "cpu"):
            cfg = self.root / f"mlx-{d}.json"
            cfg.write_text(json.dumps(self.raw(device=d)), encoding="utf-8")
            with self.assertRaisesRegex(C.ConfigError, "torch-path key"):
                mlx_sft.main(["--config", str(cfg), "--out", str(self.root / d)], model=Untouchable(),
                             tokenizer=Untouchable())
            with self.assertRaisesRegex(C.ConfigError, "torch-path key"):
                mlx_sft.run(C.make_config(self.raw(device=d)), self.root / d, [object()], read_hashes={})
            self.assertFalse((self.root / d).exists())
        mlx_sft.refuse_device(C.make_config(self.raw()))  # auto (unset) passes


class TestRecordLostAttemptDevice(DpoFixture):
    """L-2: recording a lost attempt is bookkeeping; it does not need the config's device present."""
    def test_mps_arm_recorded_on_a_machine_without_mps(self):
        run, _ = self.fake_sft_run()
        self.edit_manifest(run, device={"requested": "mps", "resolved": "mps", "class": "mps", "dtype": "float32"})
        raw = self.draw(run, tier1_rows(self.adapter(run)), device="mps")
        cfg = self.ledger(raw, open_attempts=1)
        p = self.root / "dpo-mps.json"
        p.write_text(json.dumps(raw), encoding="utf-8")
        with torch_as(fake_torch(cuda=False, mps=False)):
            with self.assertRaises(C.DeviceError):  # what the old code path did
                L.check_warm_start(cfg)
            with contextlib.redirect_stdout(io.StringIO()):
                SA.main(["--config", str(p), "--record-lost-attempt", "open-0", "--gpu-hours", "0.4"])
            # the class check still holds: an mps arm cannot record against a cuda-or-cpu SFT run
            self.edit_manifest(run, device={"requested": "cpu", "resolved": "cpu", "class": "cuda-or-cpu",
                                            "dtype": "float32"})
            with self.assertRaises(L.WarmStartError):
                SA.main(["--config", str(p), "--record-lost-attempt", "open-0", "--gpu-hours", "0.4"])
        events = [json.loads(x) for x in __import__("dpo").ledger_path(cfg).read_text().splitlines()]
        self.assertIn(("ended", "open-0", "failed"), [(e["event"], e["attempt"], e.get("status")) for e in events])


if TRAIN_STACK:
    import test_grpo as TG  # noqa: E402  (the tier-2 fixture: tasks, a fabricated SFT run, labelgen)
    _Fixture = TG.Tier2Fixture
else:
    _Fixture = unittest.TestCase


@unittest.skipUnless(TRAIN_STACK, SKIP_REASON)
class TestWarmStartDevice(_Fixture):
    def check(self, run, device):
        import sft
        cfg = C.make_config(self.grpo_raw(run))
        hashes: dict = {}
        sft.read_records(cfg, hashes)
        return L.check_warm_start(cfg, hashes, device)

    def test_malformed_device_record_refused(self):
        """L-1: a present device record must be readable; only a missing one means cuda-or-cpu."""
        run, _ = self.sft_run(device="cpu")
        path = run / MF.MANIFEST_NAME
        good = json.loads(path.read_text())
        bad = ["cpu", None, {}, {"resolved": "cpu"}, {"resolved": "mps:0", "class": "mps"},
               {"resolved": "MPS", "class": "mps"}, {"resolved": "auto", "class": "cuda-or-cpu"},
               {"resolved": "mps", "class": "cuda-or-cpu"}, {"resolved": "cpu", "class": "mps"}]
        full = good["device"]  # review of #120: the whole record shape and types, not just resolved/class
        self.assertEqual(set(full), {"requested", "resolved", "class", "dtype"})
        bad += [{"resolved": "cpu", "class": "cuda-or-cpu"},                      # requested, dtype missing
                dict(full, requested=None), dict(full, requested="cuda"), dict(full, requested="gpu"),
                dict(full, dtype=None), dict(full, dtype=32), dict(full, dtype="int8"),
                dict(full, extra=1), dict(full, chip="Apple M5 Pro"),            # chip on a cpu record
                dict(full, resolved="mps", requested="mps", chip=7, **{"class": "mps"}),
                dict(full, resolved="mps", requested="mps", chip="M5", chip_unavailable="x", **{"class": "mps"})]
        for rec in bad:
            path.write_text(json.dumps(dict(good, device=rec)))
            with self.subTest(rec=rec), self.assertRaisesRegex(L.WarmStartError, "device record"):
                self.check(run, "cpu")
        path.write_text(json.dumps(good))
        self.check(run, "cpu")

    def test_device_class_must_match(self):
        old, _ = self.sft_run()  # a manifest written before the device record existed: cuda-or-cpu
        cpu, _ = self.sft_run(device="cpu")
        cuda, _ = self.sft_run(device="cuda")
        mps, _ = self.sft_run(device="mps")
        for run in (old, cpu, cuda):
            self.check(run, "cpu")
            self.check(run, "cuda")
            with self.assertRaisesRegex(L.WarmStartError, "device class 'cuda-or-cpu', this run's is 'mps'"):
                self.check(run, "mps")
        self.check(mps, "mps")
        for d in ("cpu", "cuda"):
            with self.assertRaisesRegex(L.WarmStartError, "device class 'mps', this run's is 'cuda-or-cpu'"):
                self.check(mps, d)


@unittest.skipUnless(TRAIN_STACK, SKIP_REASON)
@unittest.skipUnless(MPS, MPS_SKIP)
class TestMpsRollout(unittest.TestCase):
    def test_seeded_generation_is_deterministic_on_mps(self):
        import rollout as RO
        model, tok = tiny(["a b c d e f g"])
        model = model.to("mps")
        pol = RO.HfPolicy(model, tok, 1.0, 8)
        ctx = tok("a b c", add_special_tokens=False)["input_ids"]
        a, b = pol.generate(ctx, 11), pol.generate(ctx, 11)
        self.assertEqual(a, b)
        self.assertEqual(len(pol.last_logprobs), len(a[0]))


@unittest.skipUnless(TRAIN_STACK, SKIP_REASON)
@unittest.skipUnless(MPS, MPS_SKIP)
class TestGrpoOnMps(_Fixture):
    def test_three_step_tier2_grpo_on_mps(self):
        import grpo as GR
        bin_ = TG.labelgen_bin()
        run, sft_man = self.sft_run(device="mps")
        model, tok = self.base()
        argv = ["--config", self.config_file(self.grpo_raw(run, device="mps", max_steps=3)),
                "--out", str(self.root / "grpo-mps"), "--labelgen", bin_, "--snapshots", TG.SNAPSHOTS,
                "--explain-prompt", str(self.explain)]
        with contextlib.redirect_stdout(io.StringIO()):
            GR.main(argv, model=model, tokenizer=tok, allow_unpinned_gate=True)
        man = json.loads((self.root / "grpo-mps" / MF.MANIFEST_NAME).read_text())
        self.assertEqual((man["status"], man["technique"], man["training"]["steps"]), ("finished", "grpo", 3))
        self.assertEqual((man["device"]["resolved"], man["device"]["dtype"]), ("mps", "float32"))
        self.assertEqual(man["config"]["device"], "mps")
        self.assertIn("note", man["budget"])
        self.assertEqual(man["warm_start"]["adapter_sha256"], sft_man["training"]["adapter_sha256"])
        self.assertNotEqual(man["training"]["adapter_sha256"], sft_man["training"]["adapter_sha256"])
        self.assertEqual(next(model.parameters()).device.type, "mps")
        self.assertEqual(len((self.root / "grpo-mps" / L.TRAIN_LOG).read_text().splitlines()), 3)


if __name__ == "__main__":
    unittest.main()
