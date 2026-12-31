"""Tests for train/merge_adapter.py (P-03b) on synthetic data only.

    cd ladder-study && HF_HUB_OFFLINE=1 .venv-train/bin/python -m unittest discover -s train -p 'test_merge_adapter.py' -v

A toy tier-1 SFT run is trained with ``sft.main`` on the ``tiny_lm`` base (``test_score_checkpoint.Tier1Fixture``),
then merged with the same random base re-created and injected (no download).

``RealModelMerge`` runs the weight and logits checks on the real Qwen3-0.6B at its STUDY.lock pin from the local Hub
cache (never downloaded): honest merges at r=16 and r=64 pass, a module left out of the fold and a module folded at
twice its scale are refused. It is skipped without the train stack or the cached snapshot, or with
``MERGE_SKIP_REAL_MODEL=1`` (it loads the 0.6B 14 times, about 30 s on an M-series CPU).
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from tiny_lm import SKIP_REASON, TRAIN_STACK  # noqa: E402
from test_score_checkpoint import Tier1Fixture, edit_manifest  # noqa: E402
import merge_adapter as MA  # noqa: E402
import loop as L  # noqa: E402
import prompting as PR  # noqa: E402


PER_LAYER = ("left_out", "double_scale", "float16", "float16_update", "off64ulp", "nan", "bfloat16_param")


@contextlib.contextmanager
def tampered_merge(how, module=None):
    """Break the merge ``merge_adapter`` does. Per layer (``MA._merge_layer``: peft merges, then the merged weight
    is changed; ``module`` = that module only, else every module): ``left_out`` restores the base weight (not folded
    in), ``double_scale`` folds the update in a second time (2x scale), ``float16`` rounds the merged weight through
    float16 (a reduced-precision merge), ``float16_update`` adds the update rounded through float16 (on the real 0.6B
    about 400x the bound and 1.6e-4 in the logits), ``off64ulp`` moves every entry by 64 float32 ulps of
    ``|W| + (r+2)*s*(|B|@|A|)`` (always between about 30x and 150x the bound: past the true bound, inside a 1000x
    looser one), ``nan`` puts a NaN in entry [0, 0]. Whole model (``MA._unload``): ``non_target`` moves
    ``model.norm.weight`` by one float32 ulp (``bfloat16_param`` per layer stores the merged weight as bfloat16), ``extra_key`` registers a persistent buffer,
    ``target_after_check`` moves layer 0's ``mlp.down_proj`` weight by one ulp. Yields a dict that receives
    the modules tampered with."""
    import torch
    real_merge, real_unload, seen = MA._merge_layer, MA._unload, {"modules": []}

    def merge_layer(name, layer):
        base_w = layer.get_base_layer().weight.detach().clone()
        delta = layer.get_delta_weight("default").detach().clone()
        real_merge(name, layer)
        if how not in PER_LAYER or (module is not None and name != module):
            return
        w = layer.get_base_layer().weight
        with torch.no_grad():
            if how == "left_out":
                w.copy_(base_w)
            elif how == "double_scale":
                w.add_(delta)
            elif how == "float16":
                w.copy_(w.half().float())
            elif how == "float16_update":
                w.copy_(base_w + delta.half().float())
            elif how == "off64ulp":
                A, B = layer.lora_A["default"].weight.double(), layer.lora_B["default"].weight.double()
                r, s = A.shape[0], layer.scaling["default"]
                m = base_w.double().abs() + (r + 2) * s * (B.abs() @ A.abs())
                w.copy_((w.double() + 64 * MA._ulp32(m)).float())
            elif how == "nan":
                w[0, 0] = float("nan")
            elif how == "bfloat16_param":  # the merged weight stored in another dtype
                layer.get_base_layer().weight = torch.nn.Parameter(w.detach().bfloat16(), requires_grad=False)
        seen["modules"].append(name)

    def unload(peft_model):
        merged = real_unload(peft_model)
        with torch.no_grad():
            if how == "non_target":
                w = merged.get_submodule("model.norm").weight
                w.copy_(torch.nextafter(w, w + 1))
            elif how == "extra_key":
                merged.register_buffer("leftover", torch.zeros(1))
            elif how == "target_after_check":  # a targeted weight moved by one ulp after its check
                w = merged.get_submodule("model.layers.0.mlp.down_proj").weight
                w.copy_(torch.nextafter(w, w + 1))
        return merged
    with mock.patch.object(MA, "_merge_layer", side_effect=merge_layer), \
            mock.patch.object(MA, "_unload", side_effect=unload):
        yield seen


@contextlib.contextmanager
def tampered_load(module, factor=1.01):
    """peft loads the adapter, then ``module``'s base weight is scaled by ``factor`` (a change to the base after the
    snapshot ``merge_adapter`` takes before the load: review r2 N1)."""
    import peft
    import torch
    real = peft.PeftModel.from_pretrained

    def load(model, path, *a, **k):
        pm = real(model, path, *a, **k)
        with torch.no_grad():
            pm.base_model.model.get_submodule(module).get_base_layer().weight.mul_(factor)
        return pm
    with mock.patch.object(peft.PeftModel, "from_pretrained", side_effect=load):
        yield


def adapter_on(base, adapter_dir, r, alpha, b_std, seed=1, **cfg):
    """Save a LoRA adapter for ``base`` with B ~ N(0, b_std) (peft initialises B to zero) at ``adapter_dir``."""
    import peft
    import torch
    lc = peft.LoraConfig(r=r, lora_alpha=alpha, lora_dropout=0.0, target_modules="all-linear", task_type="CAUSAL_LM",
                         **cfg)
    pm = peft.get_peft_model(base, lc)
    torch.manual_seed(seed)
    with torch.no_grad():
        for n, p in pm.named_parameters():
            if "lora_B" in n:
                p.normal_(0, b_std)
    pm.save_pretrained(str(adapter_dir))
    return Path(adapter_dir)


def merge_and_unload_reference(base, adapter_dir):
    """peft's own ``merge_and_unload`` of the same adapter (what the layer-by-layer path must equal)."""
    import peft
    pm = peft.PeftModel.from_pretrained(base, str(adapter_dir), is_trainable=False)
    return pm.merge_and_unload()


def assert_same_state(test, a, b):
    import torch
    sa, sb = a.state_dict(), b.state_dict()
    test.assertEqual(sorted(sa), sorted(sb))
    bad = [k for k in sa if sa[k].dtype != sb[k].dtype or not torch.equal(sa[k], sb[k])]
    test.assertEqual(bad, [])


@unittest.skipUnless(TRAIN_STACK, SKIP_REASON)
class TestMerge(Tier1Fixture):
    STEPS = 20

    @classmethod
    def setUpClass(cls):
        cls._run_cache = {}

    def run_dir(self):
        return self.train_sft()

    def merge(self, run, out="merged", **kw):
        kw.setdefault("model", self.base()[0])
        return MA.merge(str(run), str(self.root / out), **kw)

    def test_merge_record_and_checkpoint(self):
        import torch
        from transformers import AutoModelForCausalLM
        run = self.run_dir()
        tm = json.loads((run / "manifest.json").read_text())
        rec = self.merge(run)
        out = self.root / "merged"
        raw = (out / MA.MERGE_NAME).read_bytes()
        self.assertEqual(raw, MA.canonical_bytes(json.loads(raw)))  # canonical: an embedded copy reproduces it
        self.assertEqual(json.loads(raw), rec)
        t = rec["training"]
        self.assertEqual((t["run_id"], t["adapter_sha256"], t["adapter_sha256_after_merge"]),
                         (tm["run_id"], tm["training"]["adapter_sha256"], tm["training"]["adapter_sha256"]))
        self.assertEqual(t["manifest_sha256"], L.hashlib.sha256((run / "manifest.json").read_bytes()).hexdigest())
        self.assertEqual((rec["base"]["repo"], rec["base"]["revision"], rec["base"]["injected"]),
                         (tm["student_checkpoint_id"], tm["student_checkpoint_revision"], True))
        self.assertEqual(rec["dtype"], "bfloat16")
        self.assertEqual(rec["files"], MA.file_hashes(out))
        self.assertIn("model.safetensors", rec["files"])
        self.assertNotIn(MA.MERGE_NAME, rec["files"])
        c = rec["check"]
        self.assertEqual((c["atol"], c["rtol"]), (MA.MERGE_ATOL, MA.MERGE_RTOL))
        self.assertEqual(c["tolerance"], MA.logits_tolerance(c["adapter_effect_max_abs_logit_diff"]))
        self.assertLessEqual(c["max_abs_logit_diff"], MA.MERGE_ATOL)
        self.assertGreater(c["adapter_effect_max_abs_logit_diff"], 1.0)  # not vacuous
        w = rec["check"]["weights"]
        n_sd = len(self.base()[0].state_dict())
        self.assertEqual((w["modules_checked"], w["non_target_tensors_identical"]), (14, n_sd - 14))  # 2 layers x 7
        self.assertLessEqual(w["max_bound_fraction"], 1.0)
        self.assertEqual((w["rule"], w["scale"]), (MA.WEIGHT_CHECK_RULE, 2.0))  # lora_alpha 8 / r 4
        self.assertGreater(w["max_abs_update"], 1000 * w["max_abs_deviation_any_module"])  # not vacuous
        self.assertIn(w["worst_module"], MA.adapter_factors(run / "adapter"))
        import importlib.util
        spec = importlib.util.spec_from_file_location("bg_rec", MA.PINNED_SNAPSHOTS.parent / "build_gguf.py")
        bg = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(bg)
        self.assertTrue(bg.has_weight_check(rec))  # build_gguf classes this record as merged
        self.assertLessEqual(w["worst_module_ulps"], w["max_ulps_any_module"])
        self.assertFalse(rec["confirmatory"])
        self.assertTrue(any("injected" in r for r in rec["not_confirmatory_because"]))
        for k in ("torch", "transformers", "peft"):
            self.assertTrue(rec["versions"][k])
        self.assertRegex(rec["git_commit"], r"^[0-9a-f]{40}$")
        m = AutoModelForCausalLM.from_pretrained(str(out))
        self.assertEqual(next(m.parameters()).dtype, torch.bfloat16)
        self.assertFalse(any(p.name.startswith(".merge-") for p in self.root.iterdir()))

    def test_refuses_what_score_checkpoint_refuses(self):
        run = self.run_dir()
        edit_manifest(run, status="failed")
        self.assertRefused(lambda: self.merge(run), "only a finished run has a checkpoint")
        self.assertFalse((self.root / "merged").exists())

    def test_adapter_hash_checked(self):
        run = self.run_dir()
        (run / "adapter" / "extra.txt").write_text("x")
        self.assertRefused(lambda: self.merge(run), "do not hash to the manifest's training.adapter_sha256")

    def test_existing_out_refused(self):
        run = self.run_dir()
        (self.root / "merged").mkdir()
        self.assertRefused(lambda: self.merge(run), "exists; choose another --out")

    def test_require_confirmatory(self):
        run = self.run_dir()
        self.assertRefused(lambda: self.merge(run, require_confirmatory=True), "would not be confirmatory")
        self.assertFalse((self.root / "merged").exists())

    def test_numerical_check_refuses_a_wrong_merge(self):
        run = self.run_dir()
        real = MA.logits
        calls = []

        def skewed(model, ids):
            out = real(model, ids)
            calls.append(1)
            # the merged model's: past 2e-3 + 2e-3 * effect (effect about 31 here), inside MERGE_ATOL = 1.0
            return out + 0.3 if len(calls) == 3 else out
        with mock.patch.object(MA, "logits", side_effect=skewed):
            self.assertRefused(lambda: self.merge(run), "the merged model's logits differ")
        self.assertFalse((self.root / "merged").exists())

    def merge_refusal(self, how, **kw):
        """The refusal message of a merge ``tampered_merge`` breaks, and the modules it broke."""
        run = self.run_dir()
        with tampered_merge(how, **kw) as seen, self.assertRaises(PR.Refused) as cm:
            self.merge(run, out=f"m-{how}")
        self.assertFalse((self.root / f"m-{how}").exists())
        return str(cm.exception), seen["modules"]

    def assert_weight_refused(self, how, **kw):
        msg, modules = self.merge_refusal(how, **kw)
        self.assertIn(f"weight check: {modules[0]}.weight deviates", msg)
        return msg

    def test_weight_check_refuses_a_module_left_out(self):
        self.assert_weight_refused("left_out")

    def test_weight_check_refuses_a_wrong_scale(self):
        self.assertIn("x the float32 rounding bound", self.assert_weight_refused("double_scale"))

    def test_weight_check_refuses_a_reduced_precision_merge(self):
        self.assert_weight_refused("float16")

    def test_weight_check_refuses_an_update_added_in_float16(self):
        self.assert_weight_refused("float16_update")

    def test_weight_check_refuses_a_merged_weight_of_another_dtype(self):  # review r2: M17
        msg, modules = self.merge_refusal("bfloat16_param")
        self.assertIn(f"weight check: {modules[0]}.weight is torch.bfloat16", msg)

    def test_weight_check_refuses_a_nan(self):
        self.assertIn("by up to nan", self.assert_weight_refused("nan"))

    def test_every_module_is_checked(self):  # review r2 M3: each module, off by 64 ulps (30-150x the bound)
        run = self.run_dir()
        names = sorted(MA.adapter_factors(run / "adapter"))
        self.assertEqual(len(names), 14)
        for name in names:
            base = self.base()[0]
            with self.subTest(module=name), tampered_merge("off64ulp", module=name) as seen, \
                    self.assertRaises(PR.Refused) as cm:
                MA.merge_and_check(base, run / "adapter", MA.synthetic_ids(base.config.vocab_size))
            self.assertEqual(seen["modules"], [name])
            self.assertIn(f"weight check: {name}.weight deviates", str(cm.exception))
            frac = float(str(cm.exception).split("ulp, ")[1].split("x the")[0])
            self.assertTrue(10 < frac < 1000, frac)  # past the bound, inside a 1000x looser one

    def test_modules_checked_counts_the_loop(self):  # review r2 M3
        run = self.run_dir()
        real = MA.check_module
        with mock.patch.object(MA, "check_module", side_effect=real) as spy:
            rec = self.merge(run)
        self.assertEqual(spy.call_count, 14)
        self.assertEqual(rec["check"]["weights"]["modules_checked"], 14)
        self.assertEqual(sorted(c.args[0] for c in spy.call_args_list), sorted(MA.adapter_factors(run / "adapter")))

    def test_weight_check_refuses_a_changed_non_target(self):
        msg, _ = self.merge_refusal("non_target")
        self.assertIn("tensors the adapter does not target changed in the merge: ['model.norm.weight']", msg)

    def test_weight_check_refuses_a_changed_state_dict_key_set(self):  # review r2 L7
        msg, _ = self.merge_refusal("extra_key")
        self.assertIn("the merged state-dict keys differ from the base's: missing [], extra ['leftover']", msg)

    def test_a_base_weight_changed_after_the_snapshot_is_refused(self):  # review r3 N1
        run = self.run_dir()
        victim = "model.layers.1.mlp.down_proj"
        with tampered_load(victim):
            self.assertRefused(lambda: self.merge(run),
                               f"weight check: {victim}.weight changed between the base snapshot (before peft loaded "
                               "the adapter) and its merge")
        self.assertFalse((self.root / "merged").exists())

    def test_a_merged_weight_changed_after_its_check_is_refused(self):  # review r3 N2
        msg, _ = self.merge_refusal("target_after_check")
        self.assertIn("targeted weights changed after their check (in the unload): "
                      "['model.layers.0.mlp.down_proj.weight']", msg)

    def test_layer_by_layer_merge_equals_merge_and_unload(self):  # review r2 M2
        run = self.run_dir()
        base = self.base()[0]
        merged, *_ = MA.merge_and_check(base, run / "adapter", MA.synthetic_ids(base.config.vocab_size))
        assert_same_state(self, merged, merge_and_unload_reference(self.base()[0], run / "adapter"))
        self.assertEqual(type(merged).__name__, "Qwen3ForCausalLM")
        self.assertFalse(any("lora" in n for n, _ in merged.named_modules()))

    def test_scales_other_than_two(self):  # review r2 L4/L5: s = 1 and a non-dyadic s = 0.15
        for r, alpha in ((4, 4), (2, 0.3)):
            with self.subTest(r=r, alpha=alpha):
                d = adapter_on(self.base()[0], self.root / f"ad-{r}-{alpha}", r, alpha, 0.05)
                base = self.base()[0]
                _, _, _, _, w = MA.merge_and_check(base, d, MA.synthetic_ids(base.config.vocab_size))
                self.assertEqual(w["scale"], alpha / r)
                self.assertLessEqual(w["max_bound_fraction"], 1.0)
                base = self.base()[0]
                with tampered_merge("double_scale"), self.assertRaises(PR.Refused) as cm:
                    MA.merge_and_check(base, d, MA.synthetic_ids(base.config.vocab_size))
                self.assertIn("x the float32 rounding bound", str(cm.exception))

    def test_bound_holds_for_a_non_dyadic_scale_under_cancellation(self):  # review r2 L4 (scaleprobe)
        import peft
        import torch
        from torch import nn

        class Lin(nn.Module):
            def __init__(self, n):
                super().__init__()
                self.lin = nn.Linear(n, n, bias=False)
        r, alpha, n = 2, 0.3, 2048
        torch.manual_seed(0)
        m = Lin(n)
        A, B = torch.randn(r, n), torch.randn(n, r)
        s = alpha / r
        with torch.no_grad():
            m.lin.weight.copy_(-(s * (B.double() @ A.double())).float())  # W cancels the update
        W = m.lin.weight.detach().clone()
        pm = peft.get_peft_model(m, peft.LoraConfig(r=r, lora_alpha=alpha, target_modules=["lin"], lora_dropout=0.0))
        layer = pm.base_model.model.lin
        with torch.no_grad():
            layer.lora_A["default"].weight.copy_(A)
            layer.lora_B["default"].weight.copy_(B)
        self.assertEqual(MA.lora_scale(pm), s)
        MA._merge_layer("lin", layer)
        st = MA.check_module("lin", layer.get_base_layer().weight, W, A, B, s)
        self.assertLessEqual(st["bound_fraction"], 1.0)
        self.assertGreater(st["bound_fraction"], 0.5)  # the r+2 bound is nearly attained here (r+1 would refuse)

    def test_module_set_mismatch_with_real_peft(self):  # review r2 L8: a module dropped from the file, or not wrapped
        import shutil
        from safetensors.torch import load_file, save_file
        run = self.run_dir()
        victim = "model.layers.1.mlp.down_proj"
        d = self.root / "ad-missing"
        shutil.copytree(run / "adapter", d)
        f = d / "adapter_model.safetensors"
        save_file({k: v for k, v in load_file(str(f)).items() if f".{victim}." not in k}, str(f))
        base = self.base()[0]
        self.assertRefused(lambda: MA.merge_and_check(base, d, MA.synthetic_ids(base.config.vocab_size)),
                           f"wrapped but not in the adapter ['{victim}']")
        d = self.root / "ad-unwrapped"
        shutil.copytree(run / "adapter", d)
        cfg = json.loads((d / "adapter_config.json").read_text())
        cfg["target_modules"] = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj"]
        (d / "adapter_config.json").write_text(json.dumps(cfg))
        base = self.base()[0]
        self.assertRefused(lambda: MA.merge_and_check(base, d, MA.synthetic_ids(base.config.vocab_size)),
                           "in the adapter but not wrapped ['model.layers.0.mlp.down_proj'")
        self.assertRefused(lambda: MA.module_set_check({"a", "b"}, {"a"}), "in the adapter but not wrapped ['b']")
        self.assertRefused(lambda: MA.module_set_check({"a"}, {"a", "b"}), "wrapped but not in the adapter ['b']")
        MA.module_set_check({"a"}, {"a"})

    def test_adapter_factors_for_a_module_the_base_lacks(self):
        import torch
        self.assertRefused(lambda: MA.base_snapshot(self.base()[0], {"model.layers.7.mlp.up_proj": None}),
                           "no Linear weight for: ['model.layers.7.mlp.up_proj.weight']")
        from safetensors.torch import save_file
        d = self.root / "ad"
        d.mkdir()
        save_file({"base_model.model.x.lora_A.weight": torch.zeros(2, 3)}, str(d / "adapter_model.safetensors"))
        self.assertRefused(lambda: MA.adapter_factors(d), "module x does not have a lora_A (r x in) and lora_B")
        save_file({"base_model.model.x.lora_embedding_A": torch.zeros(2, 3)}, str(d / "adapter_model.safetensors"))
        self.assertRefused(lambda: MA.adapter_factors(d), "is not a base_model.model.<module>.lora_A/B.weight factor")

    def test_lora_scale_refuses_unsupported_configs_and_a_layer_scale_off_the_config(self):
        import peft
        cfg = dict(r=4, lora_alpha=8, lora_dropout=0.0, target_modules="all-linear", task_type="CAUSAL_LM")
        self.assertEqual(MA.lora_scale(peft.get_peft_model(self.base()[0], peft.LoraConfig(**cfg))), 2.0)
        for extra, text in (({"use_rslora": True}, "['use_rslora']"),
                            ({"alora_invocation_tokens": [5]}, "['alora_invocation_tokens']"),
                            ({"init_lora_weights": "pissa"}, "[\"init_lora_weights='pissa'\"]"),
                            ({"init_lora_weights": "olora"}, "[\"init_lora_weights='olora'\"]")):
            with self.subTest(extra=extra):
                pm = types.SimpleNamespace(peft_config={"default": peft.LoraConfig(**cfg, **extra)},
                                           named_modules=lambda: iter(()))
                self.assertRefused(lambda: MA.lora_scale(pm), f"the adapter config sets {text}")
        for k in MA.UNSUPPORTED_CONFIG:  # every listed field refuses when set
            pm = types.SimpleNamespace(peft_config={"default": types.SimpleNamespace(
                lora_alpha=8, r=4, init_lora_weights=True, **{k: True})}, named_modules=lambda: iter(()))
            self.assertRefused(lambda: MA.lora_scale(pm), f"the adapter config sets ['{k}']")
        pm = peft.get_peft_model(self.base()[0], peft.LoraConfig(**cfg))
        layer = pm.base_model.model.model.layers[1].mlp.down_proj
        layer.scaling["default"] *= 2
        self.assertRefused(lambda: MA.lora_scale(pm), "mlp.down_proj has scale 4.0 and r 4, the config says 2.0")

    def test_a_merge_peft_cannot_do_is_a_refusal_exit_2(self):  # review r2 L6: aLoRA raises NotImplementedError
        run = self.run_dir()
        err = io.StringIO()
        with mock.patch("peft.tuners.lora.layer.Linear.merge",
                        side_effect=NotImplementedError("aLoRA does not support merging.")), \
                contextlib.redirect_stderr(err):
            rc = MA.main(["--run", str(run), "--out", str(self.root / "m-ni")], model=self.base()[0])
        self.assertEqual(rc, 2)
        self.assertIn("merge_adapter: peft cannot merge model.layers.0.", err.getvalue())
        self.assertIn("aLoRA does not support merging.", err.getvalue())
        self.assertFalse((self.root / "m-ni").exists())

    def test_a_merge_peft_refuses_is_a_refusal(self):  # review r2 L6: peft's own merge guard (gptq, replication)
        from peft.tuners.lora import LoraModel
        run = self.run_dir()
        with mock.patch.object(LoraModel, "_check_merge_allowed",
                               side_effect=ValueError("Cannot merge LORA layers when the model is gptq quantized")):
            self.assertRefused(lambda: self.merge(run), "peft refuses to merge this adapter: Cannot merge LORA layers")
        self.assertFalse((self.root / "merged").exists())

    def test_tensor_hash_covers_dtype_and_shape(self):  # review r2 L7
        import torch
        x = torch.arange(6, dtype=torch.bfloat16)
        self.assertNotEqual(MA._tensor_sha256(x), MA._tensor_sha256(x.view(torch.float16)))  # same bytes
        self.assertNotEqual(MA._tensor_sha256(torch.zeros(0, 6)), MA._tensor_sha256(torch.zeros(6, 0)))
        y = torch.arange(6, dtype=torch.float32)
        self.assertNotEqual(MA._tensor_sha256(y), MA._tensor_sha256(y.reshape(2, 3)))
        self.assertEqual(MA._tensor_sha256(y.reshape(2, 3).t()), MA._tensor_sha256(y.reshape(2, 3).t().contiguous()))
        self.assertNotEqual(MA._tensor_sha256(torch.tensor([0.0])), MA._tensor_sha256(torch.tensor([-0.0])))

    def test_ulp32(self):
        import torch
        x = torch.tensor([0.0, 1.0, 1.5, 2.0 ** -130, 2.0 ** -126, 3.0e38], dtype=torch.float64)
        want = [2.0 ** -149, 2.0 ** -23, 2.0 ** -23, 2.0 ** -149, 2.0 ** -149, 2.0 ** 104]
        self.assertEqual(MA._ulp32(x).tolist(), want)

    def test_saved_checkpoint_must_reload_equal(self):
        run = self.run_dir()
        import torch
        from transformers import AutoModelForCausalLM
        real = AutoModelForCausalLM.from_pretrained

        def perturbed(*a, **k):
            m = real(*a, **k)
            with torch.no_grad():
                next(m.parameters()).add_(1.0)
            return m
        with mock.patch.object(AutoModelForCausalLM, "from_pretrained", side_effect=perturbed):
            self.assertRefused(lambda: self.merge(run), "the saved checkpoint reloaded is not the merged model")
        self.assertFalse((self.root / "merged").exists())

    def test_adapter_rehashed_after_merging(self):
        run = self.run_dir()
        real = MA.logits
        calls = []

        def tamper(model, ids):  # the run's adapter changes while the merged model is computed
            calls.append(1)
            if len(calls) == 3:
                (run / "adapter" / "late.txt").write_text("x")
            return real(model, ids)
        with mock.patch.object(MA, "logits", side_effect=tamper):
            self.assertRefused(lambda: self.merge(run), "the adapter changed while it was merged")
        self.assertFalse((self.root / "merged").exists())

    def test_the_loaded_copy_rehashed_after_merging(self):
        run = self.run_dir()
        made, real_mkdtemp, real_logits = [], MA.tempfile.mkdtemp, MA.logits

        def mkdtemp(*a, **k):
            made.append(real_mkdtemp(*a, **k))
            return made[-1]
        calls = []

        def tamper(model, ids):  # the copy peft loaded changes while the merged model is computed
            calls.append(1)
            if len(calls) == 3:
                (Path(made[0]) / "adapter" / "late.txt").write_text("x")
            return real_logits(model, ids)
        with mock.patch.object(MA.tempfile, "mkdtemp", side_effect=mkdtemp), \
                mock.patch.object(MA, "logits", side_effect=tamper):
            self.assertRefused(lambda: self.merge(run), "the adapter changed while it was merged")

    def test_peft_loads_the_hashed_copy_not_the_run(self):  # review 68 L2
        import peft
        run = self.run_dir()
        real, seen = peft.PeftModel.from_pretrained, []

        def spy(model, path, *a, **k):
            seen.append(Path(path).resolve())
            return real(model, path, *a, **k)
        with mock.patch.object(peft.PeftModel, "from_pretrained", side_effect=spy):
            self.merge(run)
        self.assertEqual(len(seen), 1)
        self.assertNotEqual(seen[0], (run / "adapter").resolve())
        self.assertTrue(seen[0].name == "adapter" and seen[0].parent.name.startswith("merge-adapter-"), seen)

    def test_adapter_rehashed_before_merge_json_is_written(self):  # review 68 M6
        run = self.run_dir()
        real = MA.file_hashes

        def tamper(d):
            (run / "adapter" / "late.txt").write_text("x")
            return real(d)
        with mock.patch.object(MA, "file_hashes", side_effect=tamper):
            self.assertRefused(lambda: self.merge(run), "the adapter changed while the merged checkpoint was saved")
        self.assertFalse((self.root / "merged").exists())

    def test_the_merged_adapter_is_the_hashed_copy(self):  # review 68 L2: hash what is opened
        run = self.run_dir()
        real = MA.shutil.copytree

        def tampered_copy(src, dst, *a, **k):
            out = real(src, dst, *a, **k)
            (Path(dst) / "swapped.txt").write_text("x")
            return out
        with mock.patch.object(MA.shutil, "copytree", side_effect=tampered_copy):
            self.assertRefused(lambda: self.merge(run), "the adapter copied for the merge does not hash")

    def test_dirty_tree_is_not_confirmatory(self):  # review 68 M8
        run = self.run_dir()
        with mock.patch.object(MA.T, "_git_info", return_value=("0" * 40, True)):
            rec = self.merge(run)
        self.assertTrue(rec["git_dirty"])
        self.assertIn("this checkout's git tree is dirty: the merge code is not a commit", rec["not_confirmatory_because"])
        with mock.patch.object(MA.SC, "confirmatory_status", return_value=(True, [])):
            ok, why = MA.merge_status(None, False, True)
        self.assertEqual((ok, why), (False, ["this checkout's git tree is dirty: the merge code is not a commit"]))

    def test_unreadable_run_exits_2_not_a_traceback(self):  # review 68 L1
        err = io.StringIO()
        with contextlib.redirect_stderr(err), mock.patch.object(MA, "merge", side_effect=OSError("disk gone")):
            rc = MA.main(["--run", "x", "--out", str(self.root / "m")])
        self.assertEqual(rc, 2)
        self.assertIn("merge_adapter: OSError: disk gone", err.getvalue())
        err = io.StringIO()  # review r2 L6: a NotImplementedError from anywhere in peft is a refusal, not a traceback
        with contextlib.redirect_stderr(err), \
                mock.patch.object(MA, "merge", side_effect=NotImplementedError("aLoRA does not support merging.")):
            rc = MA.main(["--run", "x", "--out", str(self.root / "m")])
        self.assertEqual(rc, 2)
        self.assertIn("merge_adapter: NotImplementedError: aLoRA does not support merging.", err.getvalue())

    def pinned_file(self, entry):
        self._pins = getattr(self, "_pins", 0) + 1
        p = self.root / f"pinned-{self._pins}.json"
        p.write_text(json.dumps({} if entry is None else {"o/m@" + "a" * 40: {"files": entry}}))
        return p

    def snapshot(self):
        d = self.root / "snap"
        d.mkdir(exist_ok=True)
        (d / "config.json").write_text("{}")
        (d / "model.safetensors").write_bytes(b"w")
        (d / "tokenizer.json").write_text("{}")  # tokenizer files are build_gguf's tokenizer pin, not compared here
        return d

    def test_base_files_check(self):  # review 72 M-1: the files a load reads
        d = self.snapshot()
        want = {n: L.hashlib.sha256((d / n).read_bytes()).hexdigest() for n in ("config.json", "model.safetensors")}
        docs = {"LICENSE": "1" * 64, "README.md": "2" * 64}
        pinned = self.pinned_file({**want, **docs, "tokenizer.json": "0" * 64})
        # a cache filled by from_pretrained: no LICENSE/README.md
        ok = MA.base_files_check("o/m", "a" * 40, d, pinned)
        self.assertEqual(ok, {"pinned": True, "files": want, "compared": ["config.json", "model.safetensors"]})
        (d / "LICENSE").write_text("another licence text")  # documentation present, whatever its bytes
        self.assertTrue(MA.base_files_check("o/m", "a" * 40, d, pinned)["pinned"])
        cases = [({**want, **docs, "model.safetensors": "0" * 64}, "other sha256 ['model.safetensors']"),
                 ({**want, "generation_config.json": "0" * 64}, "missing ['generation_config.json']")]
        for entry, text in cases:
            self.assertRefused(lambda: MA.base_files_check("o/m", "a" * 40, d, self.pinned_file(entry)), text)
        (d / "model-00002-of-00002.safetensors").write_bytes(b"extra shard")
        self.assertRefused(lambda: MA.base_files_check("o/m", "a" * 40, d, pinned),
                           "not pinned ['model-00002-of-00002.safetensors']")
        (d / "model-00002-of-00002.safetensors").unlink()
        (d / "model.safetensors").unlink()
        self.assertRefused(lambda: MA.base_files_check("o/m", "a" * 40, d, pinned), "missing ['model.safetensors']")
        un = MA.base_files_check("o/m", "a" * 40, d, self.pinned_file(None))
        self.assertFalse(un["pinned"])
        self.assertIn("has no file hashes for o/m@", un["why"])
        self.assertTrue(MA.PINNED_SNAPSHOTS.is_file())
        import importlib.util
        spec = importlib.util.spec_from_file_location("bg_for_test", MA.PINNED_SNAPSHOTS.parent / "build_gguf.py")
        bg = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(bg)
        self.assertEqual(MA.TOKENIZER_FILES, bg.TOKENIZER_FILES)  # one rule for both sides
        self.assertTrue(MA.WEIGHT_CHECK_RULE.startswith(bg.WEIGHT_RULE_PREFIX))  # build_gguf.has_weight_check
        for n in ("LICENSE", "LICENSE.txt", "README.md", "NOTICE.md", "config.json", "model.safetensors", "x.mdx"):
            self.assertEqual(MA.is_documentation(n), bg.is_documentation(n), n)

    def test_a_from_pretrained_cache_of_the_pinned_student_passes(self):  # review 72 M-1, the real 0.6B entry
        snap = Path.home() / ".cache/huggingface/hub/models--Qwen--Qwen3-0.6B/snapshots" / \
            "c1899de289a04d12100db370d81485cdf75e47ca"
        if not (snap / "model.safetensors").is_file():
            self.skipTest("the cached Qwen3-0.6B snapshot is needed")
        d = self.root / "fp-cache"
        d.mkdir()
        for n in ("config.json", "generation_config.json", "model.safetensors", "tokenizer.json",
                  "tokenizer_config.json", "vocab.json", "merges.txt"):  # what from_pretrained downloads
            (d / n).symlink_to((snap / n).resolve())
        ok = MA.base_files_check("Qwen/Qwen3-0.6B", "c1899de289a04d12100db370d81485cdf75e47ca", d)
        self.assertEqual((ok["pinned"], ok["compared"]),
                         (True, ["config.json", "generation_config.json", "model.safetensors"]))

    def test_an_unpinned_base_alone_makes_the_merge_not_confirmatory(self):  # review 72 L-1 (MX2)
        run = self.run_dir()
        d = self.snapshot()
        common = [mock.patch.object(MA, "load_base", return_value=self.base()[0]),
                  mock.patch.object(MA, "base_snapshot_dir", return_value=d),
                  mock.patch.object(MA, "merge_status", side_effect=lambda *a: (True, [])),  # otherwise confirmatory
                  mock.patch.object(MA, "PINNED_SNAPSHOTS", self.pinned_file(None))]
        with contextlib.ExitStack() as st:
            for c in common:
                st.enter_context(c)
            rec = self.merge(run, model=None)
            self.assertRefused(lambda: self.merge(run, out="m-req", model=None, require_confirmatory=True),
                               "--require-confirmatory: this merge would not be confirmatory: PINNED_SNAPSHOTS.json "
                               "has no file hashes")
        self.assertFalse(rec["confirmatory"])
        self.assertEqual(len(rec["not_confirmatory_because"]), 1)
        self.assertIn("PINNED_SNAPSHOTS.json has no file hashes", rec["not_confirmatory_because"][0])
        self.assertFalse((self.root / "m-req").exists())

    def test_a_loaded_base_is_checked_and_an_unpinned_one_is_not_confirmatory(self):
        run = self.run_dir()
        d = self.snapshot()
        with mock.patch.object(MA, "load_base", return_value=self.base()[0]), \
                mock.patch.object(MA, "base_snapshot_dir", return_value=d):
            # the toy run's base (Qwen3-0.6B) has a PINNED_SNAPSHOTS.json entry: a snapshot that differs is refused
            self.assertRefused(lambda: self.merge(run, out="m0", model=None),
                               "does not match PINNED_SNAPSHOTS.json's files")
            with mock.patch.object(MA, "PINNED_SNAPSHOTS", self.pinned_file(None)):  # a size with no entry
                rec = self.merge(run, model=None)
        self.assertFalse(rec["base"]["injected"])
        self.assertFalse(rec["base"]["files_check"]["pinned"])
        self.assertFalse(rec["confirmatory"])
        self.assertTrue(any("PINNED_SNAPSHOTS.json has no file hashes" in r for r in rec["not_confirmatory_because"]))
        with mock.patch.object(MA, "load_base", return_value=self.base()[0]), \
                mock.patch.object(MA, "base_snapshot_dir", return_value=d), \
                mock.patch.object(MA, "base_files_check", side_effect=PR.Refused("files differ")):
            self.assertRefused(lambda: self.merge(run, out="m2", model=None), "files differ")
        self.assertFalse((self.root / "m0").exists() or (self.root / "m2").exists())

    def test_cli_refusal_exit_2(self):
        run = self.run_dir()
        edit_manifest(run, status="failed")
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            rc = MA.main(["--run", str(run), "--out", str(self.root / "m")], model=self.base()[0])
        self.assertEqual(rc, 2)
        self.assertIn("merge_adapter:", err.getvalue())


def real_student():
    """The STUDY.lock pin of the 0.6B student when its snapshot is in the local Hub cache, else None."""
    if not TRAIN_STACK or os.environ.get("MERGE_SKIP_REAL_MODEL") == "1":
        return None
    import config as C
    from huggingface_hub import try_to_load_from_cache
    s = C.resolve_student("student_0_6b")
    try:
        p = try_to_load_from_cache(s.repo, "model.safetensors", revision=s.revision)
    except Exception:  # noqa: BLE001
        return None
    return s if isinstance(p, str) else None


REAL = real_student()
REAL_SKIP = ("needs the train stack and the cached Qwen3-0.6B snapshot at its STUDY.lock pin "
             "(and MERGE_SKIP_REAL_MODEL unset)")


@unittest.skipUnless(REAL, REAL_SKIP)
class RealModelMerge(unittest.TestCase):
    """The P-03d measurement as a test: the study's LoRA (all-linear, dropout 0, alpha = 2r) on the real 0.6B."""
    LAYER14 = "model.layers.14.mlp.down_proj"

    @classmethod
    def setUpClass(cls):
        cls._td = tempfile.TemporaryDirectory(prefix="merge-real-")
        cls.root = Path(cls._td.name)
        cls.adapters = {(r, b): cls.make_adapter(r, 2 * r, b) for r, b in ((16, 0.02), (64, 0.02), (16, 0.5))}

    @classmethod
    def tearDownClass(cls):
        cls._td.cleanup()

    @staticmethod
    def base():
        import torch
        from transformers import AutoModelForCausalLM
        m = AutoModelForCausalLM.from_pretrained(REAL.repo, revision=REAL.revision, dtype=torch.float32)
        return m.eval()

    @classmethod
    def make_adapter(cls, r, alpha, b_std):
        import torch
        pm = L.add_lora(cls.base(), types.SimpleNamespace(lora_r=r, lora_alpha=alpha))
        torch.manual_seed(1)
        with torch.no_grad():
            for n, p in pm.named_parameters():
                if "lora_B" in n:
                    p.normal_(0, b_std)
        d = cls.root / f"adapter-r{r}-s{b_std}"
        pm.save_pretrained(str(d))
        return d

    def assert_honest(self, key):
        base = self.base()
        _, _, diff, effect, w = MA.merge_and_check(base, self.adapters[key], MA.synthetic_ids(base.config.vocab_size))
        self.assertLessEqual(diff, MA.logits_tolerance(effect))
        self.assertGreater(effect, 1.0)  # the adapter moves the logits: the check is not vacuous
        self.assertEqual((w["modules_checked"], w["scale"]), (28 * 7, 2.0))
        self.assertLessEqual(w["max_bound_fraction"], 1.0)
        self.assertGreater(w["max_abs_update"], 1000 * w["max_abs_deviation_any_module"])
        return diff, effect

    def test_honest_merge_r16(self):
        self.assert_honest((16, 0.02))

    def test_honest_merge_r64(self):
        self.assert_honest((64, 0.02))

    def test_honest_merge_of_a_large_adapter(self):  # 1.85e-2 measured: past MERGE_ATOL alone, inside the relative part
        diff, effect = self.assert_honest((16, 0.5))
        self.assertGreater(diff, MA.MERGE_ATOL)

    def test_layer_by_layer_merge_equals_merge_and_unload(self):  # review r2 M2
        base = self.base()
        merged, *_ = MA.merge_and_check(base, self.adapters[(16, 0.02)], MA.synthetic_ids(base.config.vocab_size))
        assert_same_state(self, merged, merge_and_unload_reference(self.base(), self.adapters[(16, 0.02)]))

    def assert_weight_refusal(self, how):
        base = self.base()
        with tampered_merge(how, self.LAYER14), self.assertRaises(PR.Refused) as cm:
            MA.merge_and_check(base, self.adapters[(16, 0.02)], MA.synthetic_ids(base.config.vocab_size))
        self.assertIn(f"weight check: {self.LAYER14}.weight deviates", str(cm.exception))

    def test_module_left_out_is_refused(self):
        import torch
        self.assert_weight_refusal("left_out")
        import peft
        base = self.base()
        ids = MA.synthetic_ids(base.config.vocab_size)
        b0 = MA.logits(base, ids)
        w14 = base.get_submodule(self.LAYER14).weight.detach().clone()
        pm = peft.PeftModel.from_pretrained(base, str(self.adapters[(16, 0.02)]), is_trainable=False).eval()
        ref = MA.logits(pm, ids)
        merged = pm.merge_and_unload()
        with torch.no_grad():
            merged.get_submodule(self.LAYER14).weight.copy_(w14)
        with self.assertRaises(PR.Refused):  # the logits check alone refuses it too (0.41 measured)
            MA.logits_check(MA.logits(merged, ids), ref, float((ref - b0).abs().max()))

    def test_wrong_scale_is_refused(self):
        self.assert_weight_refusal("double_scale")

    def test_a_base_weight_changed_after_the_snapshot_is_refused(self):  # review r3 N1: x1.01 on one down_proj
        base = self.base()
        with tampered_load(self.LAYER14), self.assertRaises(PR.Refused) as cm:
            MA.merge_and_check(base, self.adapters[(16, 0.02)], MA.synthetic_ids(base.config.vocab_size))
        self.assertIn(f"weight check: {self.LAYER14}.weight changed between the base snapshot", str(cm.exception))

    def test_reduced_precision_merge_is_refused(self):  # the logits check passes both (1.1e-3 and 1.9e-4 measured)
        self.assert_weight_refusal("float16")
        self.assert_weight_refusal("float16_update")


if __name__ == "__main__":
    unittest.main()
