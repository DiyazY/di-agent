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

Numerical check (``MERGE_CHECK_RULE``): on ``N_PROMPTS`` synthetic token sequences (fixed seed, ids drawn from the
vocabulary; no data file is read) the merged float32 model's logits must equal the adapter-on-base model's within
``MERGE_ATOL`` (absolute, max over every position and vocabulary entry), else refused. The saved checkpoint is then
reloaded and its tensors must equal the merged model's cast to ``SAVE_DTYPE`` exactly (else refused); the logit
deviation the cast costs is recorded (``check.saved_max_abs_logit_diff``), not a guard: llama.cpp converts the saved
weights to f16 and then Q8_0 exactly as it converts a base checkpoint. ``MERGE_ATOL`` is calibrated on the tiny test
models only; check it on a real student (0.6B) before the Stage-2 merges (fp32 differences grow with depth and logit
scale; a too-tight bound refuses, it does not pass a wrong merge).

``merge.json`` (written last, canonical JSON: ``json.dumps(..., indent=1, sort_keys=True)``, so a copy embedded in
a build record reproduces its sha256): the training run's run_id, run_dir, manifest sha256, technique and arm, tier,
seed, adapter sha256 (before loading and after merging); the base (student key, repo, revision, injected); the merge
and save dtypes; ``files`` (name -> sha256 of every file written except ``merge.json``; tokenizer files are not
written: build with ``build_gguf.py --tokenizer-from <the base's pinned Hub snapshot>``); the check; torch,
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
MERGE_ATOL = 1e-4
MERGE_CHECK_RULE = (f"{N_PROMPTS} synthetic sequences of {PROMPT_LEN} token ids (torch.Generator seed {PROMPT_SEED}, "
                    "uniform over the vocabulary); logits of the merged float32 model vs the float32 base with the "
                    f"adapter loaded: max |difference| <= {MERGE_ATOL}; the saved {SAVE_DTYPE} checkpoint reloaded "
                    f"equals the merged model cast to {SAVE_DTYPE} tensor by tensor")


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


def _merge_from_copy(run: SC.TrainedRun, base, ids, adir: Path):
    """Hash what is opened: the adapter is copied into ``adir``, the copy must hash to the training record, and
    peft loads the copy (a swap-and-restore of the run's files cannot reach the merge). Returns (merged model,
    adapter-on-base logits, max |merged - adapter-on-base|, the adapter sha256 re-read after merging)."""
    import peft
    copy = adir / L.ADAPTER_DIR
    shutil.copytree(run.adapter_dir, copy)
    if L.adapter_sha256(copy) != run.adapter_sha256:
        raise Refused(f"{run.adapter_dir}: the adapter copied for the merge does not hash to the training record "
                      f"{run.adapter_sha256}")
    peft_model = peft.PeftModel.from_pretrained(base, str(copy), is_trainable=False)
    peft_model.eval()
    ref = logits(peft_model, ids)
    merged = peft_model.merge_and_unload()
    merged.eval()
    got = logits(merged, ids)
    diff = float((got - ref).abs().max())
    if not diff <= MERGE_ATOL:
        raise Refused(f"the merged model's logits differ from the adapter-on-base model's by {diff:.3g} > "
                      f"{MERGE_ATOL} ({MERGE_CHECK_RULE}); not saved")
    after = L.adapter_sha256(copy)
    if after != run.adapter_sha256 or L.adapter_sha256(run.adapter_dir) != run.adapter_sha256:
        raise Refused(f"{run.adapter_dir}: the adapter changed while it was merged ({after} != {run.adapter_sha256})")
    return merged, ref, diff, after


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
        merged, ref, diff, after = _merge_from_copy(run, base, ids, adir)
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
                      "saved_tensors_equal": True, "saved_max_abs_logit_diff": saved_diff},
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
