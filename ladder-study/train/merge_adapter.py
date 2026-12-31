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
``merge_and_unload()`` folds ``B @ A * scale`` into the base weights in float32; the merged model is saved as
safetensors in ``SAVE_DTYPE`` (``SAVE_DTYPE_WHY``); the copy and the run's adapter are re-hashed after merging and
the run's adapter again before ``merge.json`` is written (a change is refused).

Base files: before loading, the files a load of the base's local Hub snapshot reads (not tokenizer files, not
LICENSE*/*.md, which ``from_pretrained`` neither reads nor downloads) are hashed (``base_files_check``) against
``deploy/tier1-latency/PINNED_SNAPSHOTS.json``: a pin with an entry is refused when one of its files is missing, has
another sha256, or the snapshot holds an unpinned one (an extra weight shard); the compared names are recorded; a pin without one is
recorded ``pinned: false`` and the merge is not confirmatory (as a base build of that size is not).

Weight check (``WEIGHT_CHECK_RULE``, the primary guard): before peft loads the adapter, the LoRA factors are read
from the hashed copy (``adapter_model.safetensors``: every tensor must be a ``lora_A``/``lora_B`` pair of one module),
the base weights of those modules are cloned and every other base tensor is hashed. The adapter config must be plain
LoRA (no rsLoRA, DoRA, rank/alpha patterns, fan_in_fan_out, LoRA bias or modules_to_save), so the scale is
``lora_alpha / r``; every peft LoRA layer must report that scale, and the set of modules peft wrapped must equal the
set of modules in the adapter file (none missing, none extra). After ``merge_and_unload()`` every targeted weight is
recomputed in float64, ``e = W + s*(B@A)``, and the merged float32 weight must satisfy, entry by entry,
``|merged - e| <= 1.01 * u * (|e| + (r+1) * s * (|B|@|A|)) + 2**-149`` with ``u = 2**-24``
(``WEIGHT_BOUND_WHY``); every other tensor must be bit-identical to the base and the state-dict keys unchanged. ``merge.json`` records the modules
checked, the worst deviation (absolute, in float32 ulps of ``|W| + s*(|B|@|A|)``, and as a fraction of the bound)
and the largest update ``|s*(B@A)|`` (the check is not vacuous when the update is many bounds wide).

Logits check (``MERGE_CHECK_RULE``, end to end): on ``N_PROMPTS`` synthetic token sequences (fixed seed, ids drawn
from the vocabulary; no data file is read) the merged float32 model's logits must equal the adapter-on-base model's
within ``MERGE_ATOL`` (absolute, max over every position and vocabulary entry), else refused. ``MERGE_ATOL`` is
calibrated on the real Qwen3-0.6B at its STUDY.lock pin (``MERGE_ATOL_WHY``). The saved checkpoint is then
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
MERGE_ATOL = 1e-2
MERGE_ATOL_WHY = ("measured on the real Qwen3-0.6B at its STUDY.lock pin (CPU, float32, the study's all-linear LoRA "
                  "with B ~ N(0, s)): an honest merge differs from adapter-on-base by 1.6e-4 / 3.2e-4 / 6.1e-3 at "
                  "r=16 and s = 0.002 / 0.02 / 0.2 (adapter effect 1.3 / 13.9 / 26.9 logits) and by 1.1e-3 at r=64, "
                  "s=0.02 (float32 reassociation through 28 layers; it grows with the adapter); one module left "
                  "unmerged (layer 14 mlp.down_proj) differs by 3.3e-2 / 0.55 / 18.3; re-measured (other seed): 1.4e-4 / "
                  "2.3e-4 / 4.0e-3 at r=16, 4.4e-4 / 6.2e-3 at r=64 and s = 0.02 / 0.2. 1e-2 passes the largest "
                  "honest value 1.6x over and sits 3.3x under the smallest wrong one; the weight check is the exact "
                  "guard")
MERGE_CHECK_RULE = (f"{N_PROMPTS} synthetic sequences of {PROMPT_LEN} token ids (torch.Generator seed {PROMPT_SEED}, "
                    "uniform over the vocabulary); logits of the merged float32 model vs the float32 base with the "
                    f"adapter loaded: max |difference| <= {MERGE_ATOL} (calibrated on the real Qwen3-0.6B, "
                    f"MERGE_ATOL_WHY); the saved {SAVE_DTYPE} checkpoint reloaded equals the merged model cast to "
                    f"{SAVE_DTYPE} tensor by tensor")
U32 = 2.0 ** -24  # float32 unit roundoff
WEIGHT_SLACK = 1.01
SUBNORMAL = 2.0 ** -149  # float32's smallest spacing: the relative bound does not hold for subnormal results
WEIGHT_BOUND_WHY = ("peft merges in float32 as W += (B@A) * s: the r-term product has error <= gamma_r * (|B|@|A|) "
                    "in any summation order (FMA or not), the multiply by s one rounding, the add one more, so "
                    "|merged - e| <= u*|e| + (1+u)*gamma_(r+1)*s*(|B|@|A|) with gamma_n = n*u/(1-n*u); the factor 1.01 "
                    "covers gamma's denominator and the float64 rounding of e (about 2**-29 of the bound), 2**-149 a "
                    "subnormal result. Not "
                    "k*ulp(|e|) alone: where W and s*(B@A) cancel, |e| is small but the update's rounding is not. "
                    "When the update is small against W the bound is about one ulp of the weight, and it is nearly "
                    "attained: honest merges of the real 0.6B (r=16/64) reach 0.31-0.95 of it, at most 5.7 ulp of "
                    "|W| + s*(|B|@|A|); a module left out or folded at 2x scale exceeds it about 1e6 times")
WEIGHT_CHECK_RULE = ("every LoRA-targeted Linear: the merged float32 weight vs e = W + s*(B@A) in float64, W the "
                     "cloned base weight, A and B from the hashed adapter copy, s = lora_alpha/r (rsLoRA off): "
                     f"|merged - e| <= {WEIGHT_SLACK} * 2**-24 * (|e| + (r+1)*s*(|B|@|A|)) + 2**-149 entry by entry; the "
                     "modules peft wrapped == the modules in the adapter file; every other tensor bit-identical to "
                     "the base (sha256 of its bytes), the state-dict keys unchanged")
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
    """Before peft touches the base: the targeted weights cloned (float32), every other state-dict tensor hashed."""
    sd = base.state_dict()
    targets = {f"{m}.weight" for m in modules}
    missing = sorted(t for t in targets if t not in sd or sd[t].dim() != 2)
    if missing:
        raise Refused(f"the adapter has factors for modules the base has no Linear weight for: {missing[:5]}")
    return {"weights": {k: sd[k].detach().float().clone() for k in sorted(targets)},
            "hashes": {k: _tensor_sha256(v) for k, v in sd.items() if k not in targets}}


def lora_modules(peft_model) -> set:
    """The modules peft wrapped with a LoRA layer, named as in the base."""
    from peft.tuners.lora import LoraLayer
    return {n[len(ADAPTER_PREFIX):] if n.startswith(ADAPTER_PREFIX) else n
            for n, mod in peft_model.named_modules() if isinstance(mod, LoraLayer)}


def module_set_check(in_file: set, wrapped: set) -> None:
    if in_file != wrapped:
        raise Refused(f"weight check: the modules peft wrapped are not the modules in the adapter: in the adapter but "
                      f"not wrapped {sorted(in_file - wrapped)[:5]}, wrapped but not in the adapter "
                      f"{sorted(wrapped - in_file)[:5]}")


def lora_scale(peft_model) -> float:
    """``lora_alpha / r`` from the loaded adapter config, refused unless it is plain LoRA; every LoRA layer must
    report that scale (what peft multiplies by when it merges)."""
    from peft.tuners.lora import LoraLayer
    cfg = peft_model.peft_config["default"]
    unsupported = [k for k in ("use_rslora", "use_dora", "fan_in_fan_out", "lora_bias", "rank_pattern",
                               "alpha_pattern", "modules_to_save", "layers_to_transform")
                   if getattr(cfg, k, None)]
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
    """The float32 ulp of non-negative float64 values (the subnormal spacing below the normal range)."""
    import torch
    _, e = torch.frexp(x)
    return torch.ldexp(torch.ones_like(x), (e - 24).clamp(min=-149))


def weight_check(merged, snap: dict, factors: dict, scale: float) -> dict:
    """``WEIGHT_CHECK_RULE`` on the merged model; refuses naming the module and its deviation."""
    import torch
    sd = merged.state_dict()
    want_keys = set(snap["weights"]) | set(snap["hashes"])
    if set(sd) != want_keys:
        raise Refused(f"weight check: the merged state-dict keys differ from the base's: missing "
                      f"{sorted(want_keys - set(sd))[:5]}, extra {sorted(set(sd) - want_keys)[:5]}")
    worst = {"ulps": 0.0, "bound_fraction": 0.0, "abs": 0.0, "module": None}
    max_update = 0.0
    for m, (A, B) in sorted(factors.items()):
        k = f"{m}.weight"
        got = sd[k]
        if got.dtype != torch.float32 or got.shape != snap["weights"][k].shape:
            raise Refused(f"weight check: {k} is {got.dtype} {tuple(got.shape)}, not float32 "
                          f"{tuple(snap['weights'][k].shape)}")
        W, A64, B64 = snap["weights"][k].double(), A.double(), B.double()
        if B64.shape[0] != W.shape[0] or A64.shape[1] != W.shape[1]:
            raise Refused(f"weight check: {m}: B {tuple(B.shape)} @ A {tuple(A.shape)} does not fit W {tuple(W.shape)}")
        r = A64.shape[0]
        update = scale * (B64 @ A64)
        e = W + update
        spread = scale * (B64.abs() @ A64.abs())
        bound = WEIGHT_SLACK * U32 * (e.abs() + (r + 1) * spread) + SUBNORMAL
        dev = (got.double() - e).abs()
        frac = dev / bound
        ulps = dev / _ulp32(W.abs() + spread)
        f, u, a = float(frac.max()), float(ulps.max()), float(dev.max())
        max_update = max(max_update, float(update.abs().max()))
        if not f <= 1.0:
            raise Refused(f"weight check: {k} deviates from W + {scale:g}*(B@A) by up to {a:.3g} ({u:.3g} ulp, "
                          f"{f:.3g}x the float32 rounding bound) ({WEIGHT_CHECK_RULE}); not saved")
        if f > worst["bound_fraction"]:
            worst.update(bound_fraction=f, module=m)
        worst["ulps"], worst["abs"] = max(worst["ulps"], u), max(worst["abs"], a)
    changed = sorted(k for k, h in snap["hashes"].items() if _tensor_sha256(sd[k]) != h)
    if changed:
        raise Refused(f"weight check: tensors the adapter does not target changed in the merge: {changed[:5]} "
                      f"({WEIGHT_CHECK_RULE}); not saved")
    return {"rule": WEIGHT_CHECK_RULE, "bound_why": WEIGHT_BOUND_WHY, "scale": scale,
            "modules_checked": len(factors), "non_target_tensors_identical": len(snap["hashes"]),
            "max_abs_deviation": worst["abs"], "max_ulps": worst["ulps"],
            "max_bound_fraction": worst["bound_fraction"], "worst_module": worst["module"],
            "max_abs_update": max_update}


def logits_check(got, ref) -> float:
    diff = float((got - ref).abs().max())
    if not diff <= MERGE_ATOL:
        raise Refused(f"the merged model's logits differ from the adapter-on-base model's by {diff:.3g} > "
                      f"{MERGE_ATOL} ({MERGE_CHECK_RULE}); not saved")
    return diff


def merge_and_check(base, adapter_dir: Path, ids):
    """Load the adapter at ``adapter_dir`` onto ``base`` (non-trainable, eval), merge, and run both checks. Returns
    (merged model, adapter-on-base logits, max |merged - adapter-on-base| logits, the weight-check record)."""
    import peft
    factors = adapter_factors(adapter_dir)
    snap = base_snapshot(base, factors)
    peft_model = peft.PeftModel.from_pretrained(base, str(adapter_dir), is_trainable=False)
    peft_model.eval()
    scale = lora_scale(peft_model)
    module_set_check(set(factors), lora_modules(peft_model))
    ref = logits(peft_model, ids)
    merged = peft_model.merge_and_unload()
    merged.eval()
    weights = weight_check(merged, snap, factors, scale)
    diff = logits_check(logits(merged, ids), ref)
    return merged, ref, diff, weights


def _merge_from_copy(run: SC.TrainedRun, base, ids, adir: Path):
    """Hash what is opened: the adapter is copied into ``adir``, the copy must hash to the training record, and
    peft loads the copy (a swap-and-restore of the run's files cannot reach the merge). Returns (merged model,
    adapter-on-base logits, max |merged - adapter-on-base|, the weight-check record, the adapter sha256 re-read
    after merging)."""
    copy = adir / L.ADAPTER_DIR
    shutil.copytree(run.adapter_dir, copy)
    if L.adapter_sha256(copy) != run.adapter_sha256:
        raise Refused(f"{run.adapter_dir}: the adapter copied for the merge does not hash to the training record "
                      f"{run.adapter_sha256}")
    merged, ref, diff, weights = merge_and_check(base, copy, ids)
    after = L.adapter_sha256(copy)
    if after != run.adapter_sha256 or L.adapter_sha256(run.adapter_dir) != run.adapter_sha256:
        raise Refused(f"{run.adapter_dir}: the adapter changed while it was merged ({after} != {run.adapter_sha256})")
    return merged, ref, diff, weights, after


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
    base_logits = logits(base, ids)
    adir = Path(tempfile.mkdtemp(prefix="merge-adapter-"))
    try:
        merged, ref, diff, weights, after = _merge_from_copy(run, base, ids, adir)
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
            "check": {"rule": MERGE_CHECK_RULE, "atol": MERGE_ATOL, "max_abs_logit_diff": diff,
                      "adapter_effect_max_abs_logit_diff": float((ref - base_logits).abs().max()),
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
    except (OSError, ValueError, TypeError, KeyError, AttributeError, T.TrackingError) as e:
        print(f"merge_adapter: {type(e).__name__}: {e}", file=sys.stderr)  # a refusal, not a traceback
        return 2
    print(json.dumps({"out": str(Path(a.out).resolve()), "files": rec["files"], "confirmatory": rec["confirmatory"]},
                     sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
