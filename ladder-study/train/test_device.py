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
from tiny_lm import SKIP_REASON, TRAIN_STACK, tiny  # noqa: E402

if TRAIN_STACK:
    import torch  # noqa: E402
    MPS = torch.backends.mps.is_available()
    CUDA = torch.cuda.is_available()
else:
    MPS = CUDA = False
MPS_SKIP = "Apple MPS is not available on this machine"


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
        import loop as L
        return [L.Conversation(f"i{i}", ({"role": "system", "content": self.SYSTEM},
                                         {"role": "user", "content": self.USER},
                                         {"role": "assistant", "content": a}),
                               template_kwargs={"enable_thinking": False}) for i, a in enumerate("ABA")]

    def run_(self, out, **cfg_kw):
        import loop as L
        m, t = tiny([self.SYSTEM, self.USER, "A B"])
        hashes = {L.hash_key(self.data): hashlib.sha256(Path(self.data).read_bytes()).hexdigest()}
        res = L.run(C.make_config(self.raw(**cfg_kw)), self.root / out, self.convs(), model=m, tokenizer=t,
                    read_hashes=hashes)
        return res, json.loads(res.manifest_path.read_text()), m

    def test_default_device_manifest_unchanged_behaviour(self):
        res, man, _ = self.run_("run")
        want = "cuda" if CUDA else "cpu"
        self.assertEqual(man["device"], {"requested": "auto", "resolved": want, "class": "cuda-or-cpu",
                                         "dtype": "float32"})  # an injected fp32 model keeps its dtype
        self.assertEqual(man["config"]["device"], "auto")
        self.assertNotIn("note", man["budget"])
        self.assertEqual(res.steps, 5)

    def test_unavailable_device_refused_before_any_model_work(self):
        import loop as L
        orig = C._import_torch
        C._import_torch = lambda: fake_torch(cuda=False, mps=False)
        try:
            for d in ("cuda", "mps"):
                with self.assertRaises(C.DeviceError):
                    L.run(C.make_config(self.raw(device=d)), self.root / d, self.convs(), model=object(),
                          tokenizer=object(), read_hashes={})
                self.assertFalse((self.root / d).exists())
        finally:
            C._import_torch = orig

    def test_model_dtype(self):
        import loop as L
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


if TRAIN_STACK:
    import test_grpo as TG  # noqa: E402  (the tier-2 fixture: tasks, a fabricated SFT run, labelgen)
    _Fixture = TG.Tier2Fixture
else:
    _Fixture = unittest.TestCase


@unittest.skipUnless(TRAIN_STACK, SKIP_REASON)
class TestWarmStartDevice(_Fixture):
    def check(self, run, device):
        import loop as L
        import sft
        cfg = C.make_config(self.grpo_raw(run))
        hashes: dict = {}
        sft.read_records(cfg, hashes)
        return L.check_warm_start(cfg, hashes, device)

    def test_device_class_must_match(self):
        import loop as L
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
        import loop as L
        import manifest as MF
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
