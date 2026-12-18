"""Task 1.5 LoRA SFT on Apple silicon with MLX (backlog T-03): smoke runs and local iteration.

    .venv-mlx/bin/python train/mlx_sft.py --config <config.json> --out <run dir> [--run-id ID]

The same config as ``sft.py`` (``config.load_config``: technique ``sft``, tier 1; tier 2
refused by ``sft.build`` as ``sft.py`` refuses it, D-19), the same conversations
(``sft.build``), the same encoding (``loop.encode``: the tokenizer's chat template,
thinking off, labels on assistant tokens only), the same seeded batch order
(``loop.batch_order``), the same budget (``GpuBudget.from_config`` / ``run_steps``, the
clock started before the student is loaded) and the same manifest
(``manifest.build_manifest`` / ``write_run_manifest``; a failed run writes a ``failed``
manifest). Only the trainer is MLX: LoRA (r from the config, scale = alpha / r as peft
applies it, dropout 0) on every linear layer of every transformer block, AdamW (torch's
defaults: betas 0.9/0.999, eps 1e-8, weight decay 0.01, bias correction on), constant lr,
mean next-token cross-entropy over the target tokens of the batch.

The student is ``STUDY.lock``'s pin, downloaded at exactly that revision
(``huggingface_hub.snapshot_download(repo, revision=<40-hex>)``) and loaded from the
local snapshot; the manifest records repo, revision and the sha256 of every snapshot
file under ``student_snapshot``. The manifest also records ``backend: "mlx"``, the
hardware (chip, memory) and the library versions.

**Not a Stage-1 arm.** Mac wall hours are charged as "GPU-hours" with ``n_gpus`` = 1 so
the cap stops the run as on CSC, but they are not comparable to CSC GPU-hours and must
never be mixed into a Stage-1 arm's matched budget. The adapter is in MLX's format, not
peft's: ``loop.check_warm_start`` refuses an MLX run as a DPO/GRPO warm start. See
``train/README.md`` ("MLX path").
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Optional, Sequence

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import loop as L  # noqa: E402  (torch-free parts: encode, batch_order, adapter_sha256, the run's constants)
import manifest as MF  # noqa: E402
import sft  # noqa: E402
from budget import GpuBudget, run_steps  # noqa: E402
from config import TrainConfig, load_config, seed_everything  # noqa: E402

try:
    import mlx.core as mx  # type: ignore[import-not-found]
    import mlx.nn as nn  # type: ignore[import-not-found]
    import mlx.optimizers as optim  # type: ignore[import-not-found]
except ImportError:  # the module imports (for its constants) without MLX
    mx = nn = optim = None

BACKEND = "mlx"
ADAPTER_WEIGHTS = "adapters.safetensors"
ADAPTER_CONFIG = "adapter_config.json"
LORA_TARGETS = "all-linear (every nn.Linear in model.layers; lm_head and embeddings excluded)"
# torch.optim.AdamW's defaults, set explicitly: MLX's AdamW defaults to bias_correction=False.
ADAMW = {"betas": [0.9, 0.999], "eps": 1e-8, "weight_decay": 0.01, "bias_correction": True}


def require_mlx() -> None:
    if mx is None:
        raise ImportError("the MLX path needs mlx and mlx-lm: install ladder-study/requirements-mlx.txt into "
                          "ladder-study/.venv-mlx (see train/README.md)")


# --- the student -----------------------------------------------------------------------

def snapshot_files_sha256(root: str | os.PathLike) -> dict:
    """sha256 of every file of a model snapshot, by relative posix path."""
    root = Path(root)
    out = {}
    for p in sorted(q for q in root.rglob("*") if q.is_file()):
        h = hashlib.sha256()
        with open(p, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 24), b""):
                h.update(chunk)
        out[p.relative_to(root).as_posix()] = h.hexdigest()
    if not out:
        raise ValueError(f"{root}: an empty snapshot")
    return out


def download_student(cfg: TrainConfig) -> Path:
    """The pinned student's snapshot, downloaded at exactly ``revision`` (never a branch)."""
    from huggingface_hub import snapshot_download
    pin = cfg.student_pin
    path = Path(snapshot_download(pin.repo, revision=pin.revision))
    if path.name != pin.revision:  # the hub cache keeps a snapshot under its commit
        raise ValueError(f"{pin.repo}@{pin.revision}: the snapshot resolved to {path}, not that commit")
    return path


def load_student(cfg: TrainConfig):
    """``(model, tokenizer, snapshot record)``: the MLX model from the pinned snapshot and
    the same Hugging Face tokenizer the torch path loads (its chat template)."""
    require_mlx()
    from mlx_lm.utils import load_model
    from transformers import AutoTokenizer
    path = download_student(cfg)
    files = snapshot_files_sha256(path)
    model, _ = load_model(path)
    tok = AutoTokenizer.from_pretrained(str(path))
    pin = cfg.student_pin
    return model, tok, {"repo": pin.repo, "revision": pin.revision, "files_sha256": files}


def add_lora(model, cfg: TrainConfig):
    """Freeze the model and wrap every linear layer of every block in LoRA (r, alpha / r)."""
    require_mlx()
    from mlx_lm.tuner.utils import linear_to_lora_layers
    model.freeze()
    linear_to_lora_layers(model, len(model.layers), lora_parameters(cfg))
    n = sum(v.size for _, v in _flat(model.trainable_parameters()))
    if not n:
        raise ValueError("LoRA wrapped no layer")
    return model


def lora_parameters(cfg: TrainConfig) -> dict:
    # peft scales the update by lora_alpha / r; mlx-lm's LoRALinear multiplies by ``scale`` itself
    return {"rank": cfg.lora_r, "scale": cfg.lora_alpha / cfg.lora_r, "dropout": L.LORA_DROPOUT}


def _flat(tree):
    from mlx.utils import tree_flatten
    return tree_flatten(tree)


def save_adapter(model, cfg: TrainConfig, out: Path) -> None:
    """mlx-lm's adapter layout (``adapter_config.json`` + ``adapters.safetensors``), marked
    as MLX: a peft loader cannot read it."""
    adir = out / L.ADAPTER_DIR
    adir.mkdir(parents=True)
    weights = dict(_flat(model.trainable_parameters()))
    mx.save_safetensors(str(adir / ADAPTER_WEIGHTS), weights)
    meta = {"backend": BACKEND, "fine_tune_type": "lora", "num_layers": len(model.layers),
            "lora_parameters": lora_parameters(cfg), "lora_alpha": cfg.lora_alpha, "student": cfg.student,
            "base_model": f"{cfg.student_pin.repo}@{cfg.student_pin.revision}"}
    (adir / ADAPTER_CONFIG).write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8")


# --- the step ---------------------------------------------------------------------------

def collate(examples: Sequence[L.Example], pad_id: int):
    """Right-padded ids and labels (pads labelled -100), as ``loop.collate``; no
    attention mask is needed for a causal model with right padding."""
    width = max(len(e.input_ids) for e in examples)
    ids = [list(e.input_ids) + [pad_id] * (width - len(e.input_ids)) for e in examples]
    labels = [list(e.labels) + [L.IGNORE_INDEX] * (width - len(e.labels)) for e in examples]
    return mx.array(ids, dtype=mx.int32), mx.array(labels, dtype=mx.int32)


def loss_fn(model, ids, labels):
    """Mean next-token cross-entropy over target tokens (labels != -100) of the batch --
    what a Hugging Face causal LM returns as ``loss``."""
    logits = model(ids[:, :-1]).astype(mx.float32)
    targets = labels[:, 1:]
    mask = targets != L.IGNORE_INDEX
    ce = nn.losses.cross_entropy(logits, mx.where(mask, targets, 0), reduction="none")
    return (ce * mask).sum() / mask.sum()


def supervised_step(model, tokenizer, data: Sequence[L.Conversation], cfg: TrainConfig) -> Callable[[int], float]:
    """One AdamW step per seeded batch of encoded conversations (``loop.supervised_step``'s twin)."""
    require_mlx()
    examples = [L.encode(tokenizer, c) for c in data]
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    if pad_id is None:
        raise ValueError("tokenizer has neither a pad nor an eos token")
    order = L.batch_order(len(examples), cfg.batch, cfg.seed)
    opt = optim.AdamW(learning_rate=cfg.lr, **ADAMW)
    grad = nn.value_and_grad(model, loss_fn)
    model.train()

    def step(n: int) -> float:
        ids, labels = collate([examples[i] for i in next(order)], pad_id)
        loss, grads = grad(model, ids, labels)
        mx.eval(loss)
        value = loss.item()
        if not math.isfinite(value):
            raise FloatingPointError(f"step {n}: non-finite loss {value}")
        opt.update(model, grads)
        mx.eval(model.trainable_parameters(), opt.state)
        return float(value)

    return step


# --- provenance -------------------------------------------------------------------------

def _sysctl(name: str) -> Optional[str]:
    try:
        r = subprocess.run(["sysctl", "-n", name], capture_output=True, text=True, timeout=5)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return (r.stdout.strip() or None) if r.returncode == 0 else None


def hardware() -> dict:
    mem = _sysctl("hw.memsize")
    info = {}
    if mx is not None:
        try:
            info = {k: (v if isinstance(v, (int, float, str)) else str(v)) for k, v in mx.device_info().items()}
        except Exception:  # device_info is informative only
            info = {}
    return {"chip": _sysctl("machdep.cpu.brand_string"), "memory_bytes": int(mem) if mem and mem.isdigit() else None,
            "macos": platform.mac_ver()[0] or None, "mlx_device": str(mx.default_device()) if mx else None,
            "mlx_device_info": info}


def versions() -> dict:
    from importlib.metadata import PackageNotFoundError, version
    out = {"python": platform.python_version()}
    for pkg in ("mlx", "mlx-metal", "mlx-lm", "transformers", "tokenizers", "huggingface_hub", "safetensors"):
        try:
            out[pkg] = version(pkg)
        except PackageNotFoundError:
            out[pkg] = None
    return out


# --- the run ----------------------------------------------------------------------------

def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def run(cfg: TrainConfig, out_dir: str | os.PathLike, data: Sequence[L.Conversation], *,
        make_step: Optional[Callable] = None, model=None, tokenizer=None,
        clock: Callable[[], float] = time.monotonic, run_id: Optional[str] = None,
        prompt_text: Optional[str] = None, repo_dir: Optional[str | os.PathLike] = None,
        read_hashes: dict) -> L.RunResult:
    """``loop.run`` for the MLX backend, SFT only (no warm start, no pre-charge): the same
    checks before the out dir, the same budget clock from the start, the same manifest
    (plus ``backend``, ``hardware``, ``versions``, ``student_snapshot``, peak memory)."""
    require_mlx()
    if (model is None) != (tokenizer is None):
        raise ValueError("inject model and tokenizer together, or neither")
    if cfg.technique != "sft":
        raise ValueError(f"the MLX path trains sft configs only, not {cfg.technique}")
    if cfg.n_gpus != 1:
        raise ValueError(f"n_gpus={cfg.n_gpus}: the MLX path trains on one device")
    if not data:
        raise ValueError("no training data")
    MF.check_read_hashes(cfg, read_hashes)
    out = Path(out_dir)
    if (out / MF.MANIFEST_NAME).exists() or (out / L.ADAPTER_DIR).exists():
        raise FileExistsError(f"{out} holds a run already; a run is never overwritten")
    out.mkdir(parents=True, exist_ok=True)
    run_id = run_id or L.default_run_id(cfg) + "-mlx"
    started = _now_iso()
    budget = GpuBudget.from_config(cfg, clock=clock)
    budget.start()
    seed_everything(cfg.seed)
    mx.random.seed(cfg.seed)  # the LoRA A init
    mx.reset_peak_memory()
    losses: list[float] = []
    status, stopped_by = "failed", "error"
    error: Optional[BaseException] = None
    adapter_hash: Optional[str] = None
    snapshot: Optional[dict] = None
    try:
        if model is None:
            model, tokenizer, snapshot = load_student(cfg)
        model = add_lora(model, cfg)
        step_fn = (make_step or supervised_step)(model, tokenizer, data, cfg)
        with open(out / L.TRAIN_LOG, "w", encoding="utf-8") as log:
            def logged(n: int) -> None:
                loss = step_fn(n)
                if not isinstance(loss, float) or not math.isfinite(loss):
                    raise FloatingPointError(f"step {n}: loss {loss!r}")
                losses.append(loss)
                log.write(json.dumps({"step": n, "loss": loss}) + "\n")
                log.flush()
            done, stopped_by = run_steps(logged, budget, cfg.max_steps)
        if done != len(losses):
            raise RuntimeError(f"run_steps counted {done} steps, {len(losses)} were logged")
        if done == 0:
            raise L.NoStepsError(f"no optimizer step fit in the budget (stopped by {stopped_by}); the run is failed, "
                                 "not finished")
        save_adapter(model, cfg, out)
        adapter_hash = L.adapter_sha256(out / L.ADAPTER_DIR)
        status = "finished"
    except BaseException as e:
        error = e
        raise
    finally:
        steps = len(losses)
        try:
            budget.charge()
            kw = {} if repo_dir is None else {"repo_dir": repo_dir}
            m = MF.build_manifest(cfg, run_id=run_id, budget=budget, started_at=started, ended_at=_now_iso(),
                                  status=status, prompt_text=prompt_text, read_hashes=read_hashes, **kw)
            m["training"] = {"steps": steps, "stopped_by": stopped_by,
                             "final_loss": losses[-1] if losses else None, "lora_targets": LORA_TARGETS,
                             "lora_dropout": L.LORA_DROPOUT, "lora_scale": cfg.lora_alpha / cfg.lora_r,
                             "optimizer": "AdamW", "optimizer_settings": ADAMW, "lr_schedule": "constant",
                             "n_examples": len(data), "adapter_sha256": adapter_hash, "adapter_format": "mlx-lm",
                             "peak_memory_bytes": int(mx.get_peak_memory())}
            m["budget"]["pre_charged_gpu_hours"] = budget.pre_charged_hours
            m["budget"]["note"] = ("Mac wall hours (MLX, n_gpus=1): not comparable to CSC GPU-hours; never part of "
                                   "a Stage-1 arm's matched budget")
            m["run_dir"] = str(out.resolve())
            m["backend"] = BACKEND
            m["hardware"] = {**(m.get("hardware") or {}), **hardware()}
            m["versions"] = versions()
            m["student_snapshot"] = snapshot  # None when a model was injected (tests)
            path = MF.write_run_manifest(out, m)
        except Exception as merr:
            if error is None:
                raise
            error.add_note(f"the failed-run manifest could not be written: {merr!r}")
    return L.RunResult(steps, stopped_by, tuple(losses), out, path)


def main(argv=None, **inject) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--run-id")
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    hashes: dict = {}
    data = sft.build(cfg, hashes)  # refuses another technique and tier 2 (D-19), before any model work
    t0 = time.monotonic()
    res = run(cfg, a.out, data, run_id=a.run_id, prompt_text=sft.prompt_text(), read_hashes=hashes, **inject)
    print(f"{res.steps} steps, stopped by {res.stopped_by}; losses {[round(x, 4) for x in res.losses]}; "
          f"wall {time.monotonic() - t0:.1f} s; peak memory {mx.get_peak_memory() / 2**30:.2f} GiB; "
          f"manifest {res.manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
