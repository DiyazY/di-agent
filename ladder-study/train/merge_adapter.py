"""P-03b: merge a finished training run's peft adapter into its pinned base, for the GGUF build (plan Task 2.2).

    HF_HUB_OFFLINE=1 python ladder-study/train/merge_adapter.py --run <training run dir> --out <merged dir> \
        [--require-confirmatory]

Task 2.2 measures "the best tier-1 LLM at each size (GGUF Q8_0)"; when that is a trained arm, its GGUF is built from
the adapter merged into the base. This writes the merged checkpoint and ``merge.json``, the link that
``deploy/tier1-latency/build_gguf.py`` and ``latency.py ratios`` follow from a GGUF back to the training run.

Input: the output directory of one Stage-1 torch training run, verified exactly as ``score_checkpoint.py`` verifies
it (``score_checkpoint.verify_training_run``: valid manifest without held-out data, torch backend, a Stage-1
technique, ``status: finished``, read from the directory it was written to, ``adapter/`` hashing to
``training.adapter_sha256``, ``config.student``'s STUDY.lock pin equal to the manifest's student checkpoint, a
DPO/GRPO run's warm-start parent verified); whatever it refuses is refused here, with its message.

Steps: the pinned base is loaded at its exact revision (``from_pretrained(repo, revision=<40-hex>)``) in float32 on
the CPU; the adapter is copied to a temporary directory, the copy must hash to ``training.adapter_sha256``, and peft
loads the copy (non-trainable, eval mode), so what is merged is what was hashed;
peft folds ``B @ A * scale`` into the base weights in float32, one layer at a time (below); the merged model is saved as
safetensors in ``SAVE_DTYPE`` (``SAVE_DTYPE_WHY``); the copy and the run's adapter are re-hashed after merging and
the run's adapter again before ``merge.json`` is written (a change is refused).

Base files: before loading, the files a load of the base's local Hub snapshot reads (not tokenizer files, not
LICENSE*/*.md, which ``from_pretrained`` neither reads nor downloads) are hashed (``base_files_check``) against
``deploy/tier1-latency/PINNED_SNAPSHOTS.json``: a pin with an entry is refused when one of its files is missing, has
another sha256, or the snapshot holds an unpinned one (an extra weight shard); the compared names are recorded; a pin without one is
recorded ``pinned: false`` and the merge is not confirmatory (as a base build of that size is not).

Weight check (``WEIGHT_CHECK_RULE``, the primary guard): before peft loads the adapter, the LoRA factors are read
from the hashed copy (``adapter_model.safetensors``: every tensor must be a ``lora_A``/``lora_B`` pair of one module)
and every base tensor is hashed (dtype, shape and bytes; the targeted weights are not cloned here). The adapter
config must be plain
LoRA: none of ``UNSUPPORTED_CONFIG`` (rsLoRA, DoRA, rank/alpha patterns, fan_in_fan_out, LoRA bias, modules_to_save,
layers_to_transform/pattern, aLoRA, QALoRA, BD-LoRA, Arrow, KaSA, MonteCLoRA, layer replication, target_parameters,
trainable tokens, weight tying, Megatron) and ``init_lora_weights`` in ``PLAIN_INITS``, so the scale is
``lora_alpha / r``; every peft LoRA layer must report that scale, and the set of modules peft wrapped must equal the
set of modules in the adapter file (none missing, none extra). The merge is peft's own, one layer at a time
(``merge_checked``): each layer's base weight is cloned and must hash to the snapshot (a base weight changed after
peft loaded is refused, naming the module), the layer merged (``LoraLayer.merge``), its merged float32
weight compared entry by entry with ``e = W + s*(B@A)`` computed in float64,
``|merged - e| <= 1.01 * u * (|e| + (r+2) * s * (|B|@|A|)) + 2**-149`` with ``u = 2**-24`` (``WEIGHT_BOUND_WHY``),
the merged weight hashed, and the clone dropped, so the extra memory is one module, not the model. The modules
checked must be the modules in the adapter. ``unload()`` then gives the model ``merge_and_unload()`` would (a test
compares the two); its state-dict keys must equal the base's, every targeted weight must still hash to what it was
right after its check, and every tensor the adapter does not target must be bit-identical to the base. A merge
peft refuses (``ValueError``) or cannot do (``NotImplementedError``) is a refusal. ``merge.json`` records the modules
checked, the worst module by fraction of the bound (with its deviation in float32 ulps of ``|W| + s*(|B|@|A|)`` and
absolute), the largest deviation and ulps over all modules, and the largest update ``|s*(B@A)|`` (the check is not
vacuous when the update is many bounds wide).

Logits check (``MERGE_CHECK_RULE``, end to end): on ``N_PROMPTS`` synthetic token sequences (fixed seed, ids drawn
from the vocabulary; no data file is read) the merged float32 model's logits must equal the adapter-on-base model's
within ``MERGE_ATOL + MERGE_RTOL * effect`` (max over every position and vocabulary entry; effect = max
|adapter-on-base - base| logits), else refused. The tolerance is calibrated on the real Qwen3-0.6B at its STUDY.lock
pin (``MERGE_ATOL_WHY``): every honest merge measured passes and every merge with one module left out is refused. The
weight check is the exact guard; this one sees what the state dict cannot. The saved checkpoint is then
reloaded and its tensors must equal the merged model's cast to ``SAVE_DTYPE`` exactly (else refused); the logit
deviation the cast costs is recorded (``check.saved_max_abs_logit_diff``), not a guard: llama.cpp converts the saved
weights to f16 and then Q8_0 exactly as it converts a base checkpoint.

``merge.json`` (written last, canonical JSON: ``json.dumps(..., indent=1, sort_keys=True)``, so a copy embedded in
a build record reproduces its sha256): the training run's run_id, run_dir, manifest sha256, technique and arm, tier,
seed, adapter sha256 (before loading and after merging); the base (student key, repo, revision, injected); the merge
and save dtypes; ``files`` (name -> sha256 of every file written except ``merge.json``; tokenizer files are not
written: build with ``build_gguf.py --tokenizer-from <the base's pinned Hub snapshot>``); the check (logits and weights); torch,
transformers, peft and tokenizers versions; this checkout's git commit and dirty flag; ``confirmatory`` and the
reasons it is not (``score_checkpoint.confirmatory_status`` of the training run, plus an injected base or a dirty
tree here). ``--require-confirmatory`` refuses a run that would not be, before any model work.

Everything is written to a temporary directory next to ``--out`` and renamed into place; an existing ``--out`` is
refused; a refusal (``prompting.Refused``, or an unreadable input or unwritable ``--out``) exits 2 with a message
and leaves nothing. Tests inject the base model
(``model=``); the merge is then never confirmatory.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import score_checkpoint as SC  # noqa: E402  (verify_training_run, load_adapter, confirmatory_status)
import prompting as PR  # noqa: E402
import loop as L  # noqa: E402

Refused = PR.Refused
T = PR.T
TASK = "P-03b (plan Task 2.2: the trained arm's merged checkpoint for the GGUF build)"
MERGE_NAME = "merge.json"
MERGE_DTYPE = "float32"
SAVE_DTYPE = "bfloat16"
SAVE_DTYPE_WHY = ("the Qwen3 students are published in bfloat16 (their config.json torch_dtype), so the merged "
                  "checkpoint has the base checkpoint's dtype and range and goes through convert_hf_to_gguf.py "
                  "--outtype f16 and llama-quantize Q8_0 exactly as a base build does; float16 would add a range "
                  "change (overflow above 65504) that the base arms do not have; the merge itself is done in float32 "
                  "and rounded once")
N_PROMPTS = 4
PROMPT_LEN = 16
PROMPT_SEED = 0
MERGE_ATOL = 2e-3
MERGE_RTOL = 2e-3
MERGE_ATOL_WHY = ("measured on the real Qwen3-0.6B at its STUDY.lock pin (CPU, float32, the study's all-linear LoRA "
                  "with alpha = 2r and B ~ N(0, s), seed 1; effect = max |adapter-on-base - base| logits; honest = "
                  "max |merged - adapter-on-base|; left out = layer 14 mlp.down_proj not folded in). "
                  "r=16, s = 0.002 / 0.02 / 0.2 / 0.5 / 1.0: effect 1.18 / 9.09 / 29.1 / 26.3 / 24.7, honest "
                  "1.4e-4 / 1.8e-4 / 1.02e-2 / 1.85e-2 / 7.3e-3, left out 3.5e-2 / 0.41 / 22.9 / 25.9 / 26.5. "
                  "r=64, same s: effect 2.03 / 20.2 / 23.0 / 24.8 / 27.3, honest 1.8e-4 / 3.3e-4 / 9.4e-3 / "
                  "6.4e-3 / 4.7e-3, left out 7.5e-2 / 1.38 / 25.5 / 26.4 / 29.1. Other seeds (P-03d lead and "
                  "adversarial review, r=16): honest 1.64e-2 at s=0.3 and 2.53e-2 at s=1.0, left out 3.3e-2 at "
                  "s=0.002 (effect 1.29). The honest error is float32 reassociation through 28 layers, grows with "
                  "the adapter and is not monotonic in s, so the tolerance is MERGE_ATOL + MERGE_RTOL * effect: "
                  "2e-3 + 2e-3 * effect passes every honest case above with at least a 2.9x margin (2.53e-2 at "
                  "about 2x, if its effect is near the 24.7-27.3 measured at s=1.0) and refuses every left-out case "
                  "with at least 7.9x (3.5e-2 against 4.4e-3 at effect 1.18); a module left out of an adapter below "
                  "about s = 1.2e-4 (linear extrapolation) would pass it. The weight check is the exact guard; this is "
                  "the end-to-end sanity bound (what the state "
                  "dict cannot show: config, non-persistent buffers, leftover hooks)")
MERGE_CHECK_RULE = (f"{N_PROMPTS} synthetic sequences of {PROMPT_LEN} token ids (torch.Generator seed {PROMPT_SEED}, "
                    "uniform over the vocabulary); logits of the merged float32 model vs the float32 base with the "
                    f"adapter loaded: max |difference| <= {MERGE_ATOL} + {MERGE_RTOL} * effect, effect = max "
                    "|adapter-on-base - base| logits (calibrated on the real Qwen3-0.6B, MERGE_ATOL_WHY); the saved "
                    f"{SAVE_DTYPE} checkpoint reloaded equals the merged model cast to {SAVE_DTYPE} tensor by tensor")
U32 = 2.0 ** -24  # float32 unit roundoff
WEIGHT_SLACK = 1.01
SUBNORMAL = 2.0 ** -149  # float32's smallest spacing: the relative bound does not hold for subnormal results
WEIGHT_BOUND_WHY = ("peft merges each layer in float32 as W += (B@A) * s, s a Python float that torch rounds to "
                    "float32 before it multiplies: the r-term product has error <= gamma_r * (|B|@|A|) in any "
                    "summation order (FMA or not), rounding s to float32 one more relative u, the multiply one more, "
                    "the add one more, so |merged - e| <= u*|e| + (1+u)*gamma_(r+2)*s*(|B|@|A|) with gamma_n = "
                    "n*u/(1-n*u) (r+1 suffices when s is a power of two, as alpha = 2r gives; a non-dyadic s such as "
                    "0.3/2 needs r+2: an honest merge cancelling W reached 1.07x of the r+1 bound). The factor 1.01 "
                    "covers gamma's denominator and the float64 rounding of e (about 2**-29 of the bound), 2**-149 a "
                    "subnormal result. Not k*ulp(|e|) alone: where W and s*(B@A) cancel, |e| is small but the "
                    "update's rounding is not. When the update is small against W the bound is about one ulp of the "
                    "weight and the u*|e| term is attained: with every weight x1e4 an honest merge reached 0.989 of "
                    "the bound, 0.9986 of it without the 1.01 slack, so the slack stays; "
                    "honest merges of the real 0.6B (r=16/64, alpha=2r) reach 0.31-0.95 of it, at most 5.7 ulp of "
                    "|W| + s*(|B|@|A|); a module left out or folded at 2x scale exceeds it about 1e6 times, a module "
                    "rounded through float16 5.6e3 times, an update added in float16 380-446 times")
WEIGHT_CHECK_RULE = ("every LoRA-targeted Linear, merged one layer at a time: the merged float32 weight vs e = W + "
                     "s*(B@A) in float64, W the layer's base weight cloned just before its merge, A and B from the "
                     "hashed adapter copy, s = lora_alpha/r (plain LoRA only), the clone hashing to the base as it was "
                     "before peft loaded the adapter: "
                     f"|merged - e| <= {WEIGHT_SLACK} * 2**-24 * (|e| + (r+2)*s*(|B|@|A|)) + 2**-149 entry by entry; "
                     "the modules peft wrapped == the modules in the adapter file == the modules checked; each merged "
                     "weight hashes after the unload to what it was right after its check; every other "
                     "tensor bit-identical to the base (sha256 of its dtype, shape and bytes), the state-dict keys "
                     "unchanged")
UNSUPPORTED_CONFIG = ("use_rslora", "use_dora", "fan_in_fan_out", "lora_bias", "rank_pattern", "alpha_pattern",
                      "modules_to_save", "layers_to_transform", "layers_pattern", "alora_invocation_tokens",
                      "use_qalora", "use_bdlora", "arrow_config", "kasa_config", "monteclora_config",
                      "layer_replication", "target_parameters", "trainable_token_indices", "ensure_weight_tying",
                      "megatron_config")
PLAIN_INITS = (True, False, "gaussian")  # init_lora_weights values whose load leaves the base weights untouched
ADAPTER_PREFIX = "base_model.model."  # peft's saved key prefix: base_model.model.<module>.lora_{A,B}.weight


PINNED_SNAPSHOTS = Path(__file__).resolve().parent.parent / "deploy" / "tier1-latency" / "PINNED_SNAPSHOTS.json"
TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt", "special_tokens_map.json",
                   "added_tokens.json", "chat_template.jinja", "chat_template.json", "tokenizer.model")  # build_gguf's


def base_snapshot_dir(run: SC.TrainedRun) -> Path:
    """The local Hub snapshot ``from_pretrained(repo, revision=...)`` loads the base from (offline)."""
    from huggingface_hub import snapshot_download
    return Path(snapshot_download(run.pin.repo, revision=run.pin.revision, local_files_only=True))


def is_documentation(name: str) -> bool:
    """build_gguf.is_documentation (one rule for both sides; test_merge_adapter checks they agree)."""
    return name.startswith("LICENSE") or name.endswith(".md")


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def base_files_check(repo: str, revision: str, snapshot: Path, pinned=None) -> dict:
    """The files a load of the base snapshot reads against ``PINNED_SNAPSHOTS.json`` (the file build_gguf.py binds
    base builds to): not tokenizer files, not documentation (LICENSE*, *.md: ``from_pretrained`` neither reads nor
    downloads them, so a cache it filled lacks them). Every such pinned file must be present with its pinned sha256
    and no other such file may be present (an extra weight shard is refused); the compared names are recorded.
    ``pinned: false`` with the reason when the pin has no entry (the merge is then not confirmatory, as a base build
    of that size is not)."""
    have = {p.name: _sha256(p) for p in sorted(Path(snapshot).iterdir())
            if p.is_file() and not p.name.startswith(".") and p.name not in TOKENIZER_FILES
            and not is_documentation(p.name)}
    data = json.loads(Path(pinned or PINNED_SNAPSHOTS).read_text(encoding="utf-8"))
    e = data.get(f"{repo}@{revision}")
    if not isinstance(e, dict) or not isinstance(e.get("files"), dict):
        return {"pinned": False, "files": have,
                "why": f"PINNED_SNAPSHOTS.json has no file hashes for {repo}@{revision}: the base's weights are bound "
                       "to the pin by the Hub cache only"}
    want = {n: h for n, h in e["files"].items() if n not in TOKENIZER_FILES and not is_documentation(n)}
    if have != want:
        missing = sorted(set(want) - set(have))
        extra = sorted(set(have) - set(want))
        wrong = sorted(n for n in set(have) & set(want) if have[n] != want[n])
        raise Refused(f"the base snapshot {snapshot} for {repo}@{revision} does not match PINNED_SNAPSHOTS.json's "
                      f"files: missing {missing}, not pinned {extra}, other sha256 {wrong}")
    return {"pinned": True, "files": have, "compared": sorted(want)}


def file_hashes(d: Path) -> dict:
    return {str(p.relative_to(d)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(d.rglob("*")) if p.is_file() and p.name != MERGE_NAME}


def canonical_bytes(record: dict) -> bytes:
    """The bytes ``merge.json`` is written as (and a build record's embedded copy must reproduce)."""
    return json.dumps(record, indent=1, sort_keys=True).encode("utf-8")


def synthetic_ids(vocab_size: int):
    import torch
    g = torch.Generator().manual_seed(PROMPT_SEED)
    return torch.randint(0, vocab_size, (N_PROMPTS, PROMPT_LEN), generator=g)


def logits(model, ids):
    import torch
    with torch.no_grad():
        return model(input_ids=ids).logits.float()


def load_base(run: SC.TrainedRun):
    """The pinned base at its exact revision, float32, CPU."""
    L.require_torch()
    import torch
    from transformers import AutoModelForCausalLM
    return AutoModelForCausalLM.from_pretrained(run.pin.repo, revision=run.pin.revision, dtype=torch.float32)


def merge_status(run: SC.TrainedRun, injected: bool, git_dirty: bool) -> tuple[bool, list]:
    _, why = SC.confirmatory_status(run, injected, None)
    if git_dirty:
        why.append("this checkout's git tree is dirty: the merge code is not a commit")
    return not why, why


def adapter_factors(adapter_dir: Path) -> dict:
    """``{module: (A, B)}`` (float32, CPU) from the adapter's ``adapter_model.safetensors``; any other tensor, or a
    module without both factors, is refused."""
    from safetensors.torch import load_file
    f = Path(adapter_dir) / "adapter_model.safetensors"
    if not f.is_file():
        raise Refused(f"{adapter_dir}: no adapter_model.safetensors (the weight check reads the factors from it)")
    parts: dict = {}
    for k, t in load_file(str(f), device="cpu").items():
        for which in ("A", "B"):
            suf = f".lora_{which}.weight"
            if k.startswith(ADAPTER_PREFIX) and k.endswith(suf):
                parts.setdefault(k[len(ADAPTER_PREFIX):-len(suf)], {})[which] = t.float()
                break
        else:
            raise Refused(f"{f}: tensor {k} is not a {ADAPTER_PREFIX}<module>.lora_A/B.weight factor; the weight "
                          "check covers plain LoRA only")
    out = {}
    for m, p in sorted(parts.items()):
        if set(p) != {"A", "B"} or p["A"].dim() != 2 or p["B"].dim() != 2 or p["B"].shape[1] != p["A"].shape[0]:
            raise Refused(f"{f}: module {m} does not have a lora_A (r x in) and lora_B (out x r) pair")
        out[m] = (p["A"], p["B"])
    if not out:
        raise Refused(f"{f}: no LoRA factors")
    return out


def _tensor_sha256(t) -> str:
    import torch
    t = t.detach().to("cpu").contiguous()
    raw = t.reshape(-1).view(torch.uint8) if t.numel() and t.dtype != torch.bool else t.reshape(-1).to(torch.uint8)
    return hashlib.sha256(str((str(t.dtype), tuple(t.shape))).encode() + raw.numpy().tobytes()).hexdigest()


def base_snapshot(base, modules) -> dict:
    """Before peft touches the base: every state-dict tensor the adapter does not target, hashed; the targeted
    weights' shapes and sha256 (no clone: each is cloned during the merge, just before its layer merges, and that
    clone must hash to this record)."""
    sd = base.state_dict()
    targets = {f"{m}.weight" for m in modules}
    missing = sorted(t for t in targets if t not in sd or sd[t].dim() != 2)
    if missing:
        raise Refused(f"the adapter has factors for modules the base has no Linear weight for: {missing[:5]}")
    return {"targets": {k: tuple(sd[k].shape) for k in sorted(targets)},
            "target_hashes": {k: _tensor_sha256(sd[k]) for k in sorted(targets)},
            "hashes": {k: _tensor_sha256(v) for k, v in sd.items() if k not in targets}}


def lora_layers(peft_model) -> dict:
    """The modules peft wrapped with a LoRA layer, named as in the base: ``{name: layer}``."""
    from peft.tuners.lora import LoraLayer
    return {n[len(ADAPTER_PREFIX):] if n.startswith(ADAPTER_PREFIX) else n: mod
            for n, mod in peft_model.named_modules() if isinstance(mod, LoraLayer)}


def lora_modules(peft_model) -> set:
    return set(lora_layers(peft_model))


def module_set_check(in_file: set, wrapped: set) -> None:
    if in_file != wrapped:
        raise Refused(f"weight check: the modules peft wrapped are not the modules in the adapter: in the adapter but "
                      f"not wrapped {sorted(in_file - wrapped)[:5]}, wrapped but not in the adapter "
                      f"{sorted(wrapped - in_file)[:5]}")


def lora_scale(peft_model) -> float:
    """``lora_alpha / r`` from the loaded adapter config, refused unless it is plain LoRA (``UNSUPPORTED_CONFIG``
    unset, ``init_lora_weights`` in ``PLAIN_INITS``); every LoRA layer must report that scale and r."""
    from peft.tuners.lora import LoraLayer
    cfg = peft_model.peft_config["default"]
    unsupported = [k for k in UNSUPPORTED_CONFIG if getattr(cfg, k, None)]
    init = getattr(cfg, "init_lora_weights", True)
    if not any(init is v or (isinstance(v, str) and init == v) for v in PLAIN_INITS):
        unsupported.append(f"init_lora_weights={init!r}")
    if unsupported:
        raise Refused(f"weight check: the adapter config sets {unsupported}; the check covers plain LoRA with "
                      "scale lora_alpha / r only")
    scale = float(cfg.lora_alpha) / float(cfg.r)
    for n, mod in peft_model.named_modules():
        if isinstance(mod, LoraLayer):
            got = mod.scaling.get("default")
            if got is None or float(got) != scale or mod.r.get("default") != cfg.r:
                raise Refused(f"weight check: {n} has scale {got} and r {mod.r.get('default')}, the config says "
                              f"{scale} (lora_alpha {cfg.lora_alpha} / r {cfg.r})")
    return scale


def _ulp32(x):
    """The float32 ulp of non-negative float64 values (2**-149, the subnormal spacing, below the normal range and
    at 0)."""
    import torch
    _, e = torch.frexp(x)
    u = torch.ldexp(torch.ones_like(x), (e - 24).clamp(min=-149))
    return torch.where(x == 0, torch.full_like(x, SUBNORMAL), u)


def check_module(name: str, got, W, A, B, scale: float) -> dict:
    """One merged weight against ``e = W + s*(B@A)`` (``WEIGHT_CHECK_RULE``); refuses naming the module."""
    import torch
    k = f"{name}.weight"
    if got.dtype != torch.float32 or tuple(got.shape) != tuple(W.shape):
        raise Refused(f"weight check: {k} is {got.dtype} {tuple(got.shape)}, not float32 {tuple(W.shape)}")
    W64, A64, B64 = W.double(), A.double(), B.double()
    if B64.shape[0] != W64.shape[0] or A64.shape[1] != W64.shape[1]:
        raise Refused(f"weight check: {name}: B {tuple(B.shape)} @ A {tuple(A.shape)} does not fit W {tuple(W.shape)}")
    r = A64.shape[0]
    update = scale * (B64 @ A64)
    e = W64 + update
    spread = scale * (B64.abs() @ A64.abs())
    bound = WEIGHT_SLACK * U32 * (e.abs() + (r + 2) * spread) + SUBNORMAL
    dev = (got.detach().double() - e).abs()
    f = float((dev / bound).max())
    u = float((dev / _ulp32(W64.abs() + spread)).max())
    a = float(dev.max())
    if not f <= 1.0:  # NaN refuses too
        raise Refused(f"weight check: {k} deviates from W + {scale:g}*(B@A) by up to {a:.3g} ({u:.3g} ulp, "
                      f"{f:.3g}x the float32 rounding bound) ({WEIGHT_CHECK_RULE}); not saved")
    return {"bound_fraction": f, "ulps": u, "abs_deviation": a, "max_abs_update": float(update.abs().max())}


def _merge_layer(name: str, layer) -> None:
    """peft's own per-layer merge (what ``merge_and_unload`` calls for each layer); a merge peft cannot do refuses."""
    try:
        layer.merge(adapter_names=["default"])
    except NotImplementedError as e:
        raise Refused(f"peft cannot merge {name}: {e}") from e


def _unload(peft_model):
    """The base model with the (already merged) LoRA layers replaced by their base layers: with every layer merged,
    the model ``merge_and_unload`` returns."""
    return peft_model.unload()


def merge_checked(peft_model, factors: dict, scale: float, snap: dict) -> tuple[dict, dict]:
    """Merge layer by layer, each checked against its factors right after its merge; one base weight is cloned at a
    time (peak extra memory: one module, not the model). The clone must hash to the base as snapshotted before peft
    loaded the adapter (``base_snapshot``), so a base weight changed after the snapshot cannot become the W the
    merge is checked against. Returns the per-module summary and the sha256 of each merged weight, taken right after
    its check (``model_check`` compares the unloaded model with them)."""
    layers = lora_layers(peft_model)
    try:
        peft_model.base_model._check_merge_allowed()
    except ValueError as e:
        raise Refused(f"peft refuses to merge this adapter: {e}") from e
    checked, worst, max_abs, max_ulps, max_update, merged_hashes = [], None, 0.0, 0.0, 0.0, {}
    for m in sorted(factors):
        layer = layers[m]
        k = f"{m}.weight"
        W = layer.get_base_layer().weight.detach().clone()
        if _tensor_sha256(W) != snap["target_hashes"][k]:
            raise Refused(f"weight check: {k} changed between the base snapshot (before peft loaded the adapter) and "
                          f"its merge; not saved")
        _merge_layer(m, layer)
        st = check_module(m, layer.get_base_layer().weight, W, *factors[m], scale)
        del W
        merged_hashes[k] = _tensor_sha256(layer.get_base_layer().weight)
        checked.append(m)
        if worst is None or st["bound_fraction"] > worst["bound_fraction"]:
            worst = {"module": m, **{k: st[k] for k in ("bound_fraction", "ulps", "abs_deviation")}}
        max_abs, max_ulps = max(max_abs, st["abs_deviation"]), max(max_ulps, st["ulps"])
        max_update = max(max_update, st["max_abs_update"])
    if set(checked) != set(factors) or len(checked) != len(factors):
        raise Refused(f"weight check: checked {len(checked)} modules, the adapter has {len(factors)}: "
                      f"{sorted(set(factors) - set(checked))[:5]} unchecked")
    return {"rule": WEIGHT_CHECK_RULE, "bound_why": WEIGHT_BOUND_WHY, "scale": scale, "modules_checked": len(checked),
            "max_bound_fraction": worst["bound_fraction"] if worst else 0.0,
            "worst_module": worst and worst["module"],
            "worst_module_ulps": worst and worst["ulps"],
            "worst_module_abs_deviation": worst and worst["abs_deviation"],
            "max_abs_deviation_any_module": max_abs, "max_ulps_any_module": max_ulps,
            "max_abs_update": max_update}, merged_hashes


def model_check(merged, snap: dict, merged_hashes: dict) -> int:
    """The merged model's state-dict keys equal the base's, every targeted weight still hashes to what it was right
    after its layer's check, and every tensor the adapter does not target is bit-identical to the base; returns the
    number of such tensors."""
    sd = merged.state_dict()
    want_keys = set(snap["targets"]) | set(snap["hashes"])
    if set(sd) != want_keys:
        raise Refused(f"weight check: the merged state-dict keys differ from the base's: missing "
                      f"{sorted(want_keys - set(sd))[:5]}, extra {sorted(set(sd) - want_keys)[:5]}")
    moved = sorted(k for k in snap["targets"]
                   if merged_hashes.get(k) is None or _tensor_sha256(sd[k]) != merged_hashes[k])
    if moved:
        raise Refused(f"weight check: targeted weights changed after their check (in the unload): {moved[:5]}; "
                      "not saved")
    changed = sorted(k for k, h in snap["hashes"].items() if _tensor_sha256(sd[k]) != h)
    if changed:
        raise Refused(f"weight check: tensors the adapter does not target changed in the merge: {changed[:5]} "
                      f"({WEIGHT_CHECK_RULE}); not saved")
    return len(snap["hashes"])


def logits_tolerance(effect: float) -> float:
    return MERGE_ATOL + MERGE_RTOL * effect


def logits_check(got, ref, effect: float) -> float:
    diff = float((got - ref).abs().max())
    tol = logits_tolerance(effect)
    if not diff <= tol:
        raise Refused(f"the merged model's logits differ from the adapter-on-base model's by {diff:.3g} > {tol:.3g} "
                      f"(adapter effect {effect:.3g}; {MERGE_CHECK_RULE}); not saved")
    return diff


def merge_and_check(base, adapter_dir: Path, ids):
    """Load the adapter at ``adapter_dir`` onto ``base`` (non-trainable, eval), merge it layer by layer under the
    weight check, unload, and run the model and logits checks. Returns (merged model, adapter-on-base logits,
    max |merged - adapter-on-base| logits, the adapter's logit effect, the weight-check record)."""
    import peft
    factors = adapter_factors(adapter_dir)
    snap = base_snapshot(base, factors)
    base_logits = logits(base, ids)
    peft_model = peft.PeftModel.from_pretrained(base, str(adapter_dir), is_trainable=False)
    peft_model.eval()
    scale = lora_scale(peft_model)
    module_set_check(set(factors), lora_modules(peft_model))
    ref = logits(peft_model, ids)
    weights, merged_hashes = merge_checked(peft_model, factors, scale, snap)
    merged = _unload(peft_model)
    merged.eval()
    weights["non_target_tensors_identical"] = model_check(merged, snap, merged_hashes)
    effect = float((ref - base_logits).abs().max())
    diff = logits_check(logits(merged, ids), ref, effect)
    return merged, ref, diff, effect, weights


def _merge_from_copy(run: SC.TrainedRun, base, ids, adir: Path):
    """Hash what is opened: the adapter is copied into ``adir``, the copy must hash to the training record, and
    peft loads the copy (a swap-and-restore of the run's files cannot reach the merge). Returns (merged model,
    adapter-on-base logits, max |merged - adapter-on-base|, the adapter's logit effect, the weight-check record, the
    adapter sha256 re-read after merging)."""
    copy = adir / L.ADAPTER_DIR
    shutil.copytree(run.adapter_dir, copy)
    if L.adapter_sha256(copy) != run.adapter_sha256:
        raise Refused(f"{run.adapter_dir}: the adapter copied for the merge does not hash to the training record "
                      f"{run.adapter_sha256}")
    merged, ref, diff, effect, weights = merge_and_check(base, copy, ids)
    after = L.adapter_sha256(copy)
    if after != run.adapter_sha256 or L.adapter_sha256(run.adapter_dir) != run.adapter_sha256:
        raise Refused(f"{run.adapter_dir}: the adapter changed while it was merged ({after} != {run.adapter_sha256})")
    return merged, ref, diff, effect, weights, after


def merge(run_dir: str, out_dir: str, *, require_confirmatory: bool = False, model=None,
          repo_dir=PR.STUDY.parent) -> dict:
    out = Path(out_dir)
    if out.exists():
        raise Refused(f"{out} exists; choose another --out")
    run = SC.verify_training_run(run_dir)
    injected = model is not None
    commit, dirty = T._git_info(Path(repo_dir))
    confirmatory, why = merge_status(run, injected, dirty)
    files_check = None
    if not injected:
        files_check = base_files_check(run.pin.repo, run.pin.revision, base_snapshot_dir(run))
        if not files_check["pinned"]:
            why.append(files_check["why"])
            confirmatory = False
    if require_confirmatory and not confirmatory:
        raise Refused("--require-confirmatory: this merge would not be confirmatory: " + "; ".join(why))
    L.require_torch()
    import torch
    base = load_base(run) if model is None else model.float()
    base.eval()
    ids = synthetic_ids(base.config.vocab_size)
    adir = Path(tempfile.mkdtemp(prefix="merge-adapter-"))
    try:
        merged, ref, diff, effect, weights, after = _merge_from_copy(run, base, ids, adir)
    finally:
        shutil.rmtree(adir, ignore_errors=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix=".merge-", dir=out.parent))
    try:
        save = merged.to(getattr(torch, SAVE_DTYPE))
        save.save_pretrained(tmp, safe_serialization=True)
        from transformers import AutoModelForCausalLM
        back = AutoModelForCausalLM.from_pretrained(str(tmp), dtype=getattr(torch, SAVE_DTYPE))
        mine, theirs = save.state_dict(), back.state_dict()
        bad = sorted(k for k in set(mine) | set(theirs)
                     if k not in mine or k not in theirs or mine[k].dtype != theirs[k].dtype
                     or not torch.equal(mine[k], theirs[k]))
        if bad:
            raise Refused(f"the saved checkpoint reloaded is not the merged model cast to {SAVE_DTYPE}: {bad[:5]}")
        saved_diff = float((logits(back.float(), ids) - ref).abs().max())
        record = {
            "task": TASK, "created_at": datetime.now(timezone.utc).isoformat(),
            "training": {"run_id": run.run_id, "run_dir": run.run_dir, "manifest_sha256": run.manifest_sha256,
                         "technique": run.manifest["technique"], "arm": SC.arm_technique(run.manifest),
                         "tier": run.tier, "seed": run.seed, "adapter_sha256": run.adapter_sha256,
                         "adapter_sha256_after_merge": after,
                         "warm_start_parent": None if run.parent is None else {
                             k: run.parent[k] for k in ("run_id", "manifest_sha256", "adapter_sha256")}},
            "base": {"student": run.student, "repo": run.pin.repo, "revision": run.pin.revision,
                     "injected": injected,
                     "name_or_path": getattr(base.config, "_name_or_path", None) if injected else None,
                     "files_check": files_check},
            "merge_dtype": MERGE_DTYPE, "dtype": SAVE_DTYPE, "dtype_why": SAVE_DTYPE_WHY,
            "files": file_hashes(tmp),
            "check": {"rule": MERGE_CHECK_RULE, "atol": MERGE_ATOL, "rtol": MERGE_RTOL,
                      "tolerance": logits_tolerance(effect), "max_abs_logit_diff": diff,
                      "adapter_effect_max_abs_logit_diff": effect,
                      "saved_tensors_equal": True, "saved_max_abs_logit_diff": saved_diff, "weights": weights},
            "versions": PR.versions(), "git_commit": commit, "git_dirty": dirty,
            "confirmatory": confirmatory, "not_confirmatory_because": why}
        if L.adapter_sha256(run.adapter_dir) != run.adapter_sha256:
            raise Refused(f"{run.adapter_dir}: the adapter changed while the merged checkpoint was saved")
        (tmp / MERGE_NAME).write_bytes(canonical_bytes(record))
        if out.exists():
            raise Refused(f"{out} appeared during the merge; nothing kept")
        os.rename(tmp, out)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    return record


def main(argv=None, **inject) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run", required=True, help="the finished torch training run's directory (manifest.json, adapter/)")
    ap.add_argument("--out", required=True, help="the merged checkpoint directory (must not exist)")
    ap.add_argument("--require-confirmatory", action="store_true",
                    help="refuse a run whose merge would not be confirmatory (before any model work)")
    a = ap.parse_args(argv)
    try:
        rec = merge(a.run, a.out, require_confirmatory=a.require_confirmatory, **inject)
    except Refused as e:
        print(f"merge_adapter: {e}", file=sys.stderr)
        return 2
    except (OSError, ValueError, TypeError, KeyError, AttributeError, NotImplementedError,
            T.TrackingError) as e:
        print(f"merge_adapter: {type(e).__name__}: {e}", file=sys.stderr)  # a refusal, not a traceback
        return 2
    print(json.dumps({"out": str(Path(a.out).resolve()), "files": rec["files"], "confirmatory": rec["confirmatory"]},
                     sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
