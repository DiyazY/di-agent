"""Task 1.5 LoRA SFT on Apple silicon with MLX (backlog T-03): smoke runs and local iteration.

    .venv-mlx/bin/python train/mlx_sft.py --config <config.json> --out <run dir> [--run-id ID]

The same config as ``sft.py`` (``config.load_config``: technique ``sft``, tier 1; tier 2
refused here -- ``MLX_TIER2_REFUSAL``: this is a smoke path, and tier-2 SFT on the D-19(i)
gold trajectories runs on the torch path, ``sft.py``), the same conversations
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
(``huggingface_hub.snapshot_download(repo, revision=<40-hex>)``), checked by
``verify_snapshot`` (every file a hub-cache blob whose bytes hash to its blob name; see
there for what that does and does not prove) and loaded from the local snapshot; the
manifest records repo, revision and the sha256 of every snapshot file under
``student_snapshot`` (kept in a failed manifest when loading fails after the check). The manifest also records ``backend: "mlx"``, the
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
import re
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
from config import ConfigError, TrainConfig, load_config, seed_everything  # noqa: E402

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
MLX_TIER2_REFUSAL = ("the MLX path trains tier 1 only (a smoke path, not a Stage-1 arm): tier-2 SFT on the D-19(i) "
                     "gold trajectories needs the pinned labelgen and runs on the torch path, train/sft.py")
ADAMW = {"betas": [0.9, 0.999], "eps": 1e-8, "weight_decay": 0.01, "bias_correction": True}


def require_mlx() -> None:
    if mx is None:
        raise ImportError("the MLX path needs mlx and mlx-lm: install ladder-study/requirements-mlx.txt into "
                          "ladder-study/.venv-mlx (see train/README.md)")


# --- the student -----------------------------------------------------------------------

_SHA256_HEX = re.compile(r"[0-9a-f]{64}")
_SHA1_HEX = re.compile(r"[0-9a-f]{40}")


class SnapshotError(ValueError):
    """A local model snapshot whose files are not the blobs the hub cache names."""


def _file_digest(path: Path, h, prefix: bytes = b"") -> str:
    h.update(prefix)
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_snapshot(snapshot: str | os.PathLike) -> dict:
    """Check a Hugging Face hub-cache snapshot and return the sha256 of every file, by
    relative posix path.

    Every file under ``<repo cache>/snapshots/<commit>/`` must be a symlink into the
    repo cache's ``blobs/`` directory (that blob may itself link on into the hub's shared
    store; its content is read through), and its bytes must hash to the blob's name: a
    64-hex name (an LFS file; the Hub names it by its sha256) must equal the file's
    sha256, a 40-hex name (a regular git file; named by its git blob id) must equal
    ``sha1(b"blob <size>\0" + bytes)``. Anything else -- a regular file, a link
    outside ``blobs/``, another name, a mismatch -- raises ``SnapshotError``. What this
    proves: every file is intact and is the blob the cache recorded for it. What it does
    not prove: that the commit's tree maps these file names to these blobs (that needs the
    Hub's tree listing, or hashes pinned beside the revision, which STUDY.lock does not
    hold); a cache assembled by hand with correctly named blobs passes."""
    root = Path(snapshot)
    blobs = (root.parent.parent / "blobs").resolve()
    out = {}
    entries = sorted(q for q in root.rglob("*") if not q.is_dir())
    for p in entries:
        rel = p.relative_to(root).as_posix()
        if not p.is_symlink():
            raise SnapshotError(f"{root}: {rel} is not a link into the hub cache's blobs/ (a copied or hand-placed "
                                "file); the snapshot cannot be verified")
        # one hop: the snapshot entry names a blob of this repo's cache; the blob itself may be a
        # further link (huggingface_hub's shared xet store, hub/blobs/<xx>/<hash>), read through
        target = Path(os.path.normpath(os.path.join(p.parent, os.readlink(p))))
        if target.parent.resolve() != blobs or not target.is_file():
            raise SnapshotError(f"{root}: {rel} links to {target}, not to a blob in {blobs}")
        name = target.name
        sha256 = _file_digest(target, hashlib.sha256())
        if _SHA256_HEX.fullmatch(name):
            ok = sha256 == name
        elif _SHA1_HEX.fullmatch(name):
            ok = _file_digest(target, hashlib.sha1(), b"blob %d\0" % target.stat().st_size) == name
        else:
            raise SnapshotError(f"{root}: {rel} links to blob {name!r}, neither a sha256 (LFS) nor a git blob id")
        if not ok:
            raise SnapshotError(f"{root}: {rel}: its bytes do not hash to its blob name {name} (corrupt, truncated "
                                "or replaced)")
        out[rel] = sha256
    if not out:
        raise SnapshotError(f"{root}: an empty snapshot")
    return out


def download_student(cfg: TrainConfig, cache_dir: Optional[str | os.PathLike] = None,
                     local_files_only: bool = False) -> Path:
    """The pinned student's snapshot, downloaded at exactly ``revision`` (never a branch).
    ``cache_dir`` / ``local_files_only`` go to ``snapshot_download`` (tests use an offline cache)."""
    from huggingface_hub import snapshot_download
    pin = cfg.student_pin
    path = Path(snapshot_download(pin.repo, revision=pin.revision, cache_dir=cache_dir,
                                  local_files_only=local_files_only))
    if path.name != pin.revision or path.parent.name != "snapshots":  # the hub cache keeps a snapshot under its commit
        raise SnapshotError(f"{pin.repo}@{pin.revision}: the snapshot resolved to {path}, not that commit")
    return path


def fetch_student(cfg: TrainConfig, **download) -> tuple[Path, dict]:
    """The pinned snapshot's path and its record (repo, revision, local path, sha256 of every
    file), after ``verify_snapshot``; no model is loaded yet."""
    path = download_student(cfg, **download)
    pin = cfg.student_pin
    return path, {"repo": pin.repo, "revision": pin.revision, "snapshot_path": str(path),
                  "verified": "every file is a hub-cache blob whose bytes hash to its blob name",
                  "files_sha256": verify_snapshot(path)}


def load_snapshot(path: str | os.PathLike):
    """``(model, tokenizer)``: the MLX model from a local snapshot and the same Hugging Face
    tokenizer the torch path loads (its chat template)."""
    require_mlx()
    from mlx_lm.utils import load_model
    from transformers import AutoTokenizer
    model, _ = load_model(Path(path))
    return model, AutoTokenizer.from_pretrained(str(path))


def load_student(cfg: TrainConfig, **download):
    """``(model, tokenizer, snapshot record)`` of the pinned student."""
    path, record = fetch_student(cfg, **download)
    model, tok = load_snapshot(path)
    return model, tok, record


def init_lora(model, cfg: TrainConfig):
    """``add_lora`` with the MLX generator seeded immediately before, so the LoRA A init
    depends on the seed alone, not on what loading or building the model drew."""
    require_mlx()
    mx.random.seed(cfg.seed)
    return add_lora(model, cfg)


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

def pad_batch(examples: Sequence[L.Example], pad_id: int) -> tuple[list, list]:
    """Right-padded ids and labels (pads labelled -100) as lists, as ``loop.collate`` pads
    them (framework-free, so a torch-only test can compare the two)."""
    width = max(len(e.input_ids) for e in examples)
    ids = [list(e.input_ids) + [pad_id] * (width - len(e.input_ids)) for e in examples]
    labels = [list(e.labels) + [L.IGNORE_INDEX] * (width - len(e.labels)) for e in examples]
    return ids, labels


def collate(examples: Sequence[L.Example], pad_id: int):
    """``pad_batch`` as MLX arrays; no attention mask is needed for a causal model with
    right padding."""
    ids, labels = pad_batch(examples, pad_id)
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

def _sysctl(name: str) -> tuple[Optional[str], Optional[str]]:
    """``(value, None)`` or ``(None, why it is missing)``."""
    try:
        r = subprocess.run(["sysctl", "-n", name], capture_output=True, text=True, timeout=5)
    except (OSError, subprocess.TimeoutExpired) as e:
        return None, f"sysctl -n {name}: {e!r}"
    if r.returncode != 0:
        return None, f"sysctl -n {name}: exit {r.returncode}: {r.stderr.strip()[:200]}"
    return (r.stdout.strip(), None) if r.stdout.strip() else (None, f"sysctl -n {name}: empty output")


def hardware() -> dict:
    """Chip, memory, macOS, the Metal device. A field that cannot be read is null, and
    ``unavailable`` says why (never silently empty)."""
    why: dict = {}
    chip, why["chip"] = _sysctl("machdep.cpu.brand_string")
    mem, why["memory_bytes"] = _sysctl("hw.memsize")
    if mem is not None and not mem.isdigit():
        why["memory_bytes"], mem = f"hw.memsize: not an integer: {mem!r}", None
    macos = platform.mac_ver()[0] or None
    if macos is None:
        why["macos"] = "platform.mac_ver() returned no version"
    info = None
    if mx is None:
        why["mlx_device_info"] = "mlx is not installed"
    else:
        try:
            info = {k: (v if isinstance(v, (int, float, str)) else str(v)) for k, v in mx.device_info().items()}
        except (AttributeError, RuntimeError, ValueError) as e:
            why["mlx_device_info"] = f"mx.device_info(): {e!r}"
    out = {"chip": chip, "memory_bytes": int(mem) if mem else None, "macos": macos,
           "mlx_device": str(mx.default_device()) if mx is not None else None, "mlx_device_info": info,
           # track's field: the accelerator name (Metal reports the chip), so runs group by device
           "gpu_name": (info or {}).get("device_name") or chip}
    unavailable = {k: v for k, v in why.items() if v}
    if unavailable:
        out["unavailable"] = unavailable
    return out


VERSIONED = ("mlx", "mlx-metal", "mlx-lm", "transformers", "tokenizers", "huggingface_hub", "safetensors")


def versions() -> dict:
    """Python and the libraries the run used; a package not found is null and listed with
    the reason under ``unavailable``."""
    from importlib.metadata import PackageNotFoundError, version
    out: dict = {"python": platform.python_version()}
    unavailable = {}
    for pkg in VERSIONED:
        try:
            out[pkg] = version(pkg)
        except PackageNotFoundError as e:
            out[pkg] = None
            unavailable[pkg] = f"PackageNotFoundError: {e}"
    if unavailable:
        out["unavailable"] = unavailable
    return out


# --- the run ----------------------------------------------------------------------------

def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def refuse_device(cfg: TrainConfig) -> None:
    """``device`` is a torch-path key: the MLX path runs on Metal, so only ``auto`` (unset) is accepted."""
    if cfg.device != "auto":
        raise ConfigError(f"device {cfg.device!r}: device is a torch-path key (train/loop.py); the MLX path runs "
                          "on Metal and takes only the default 'auto'")


def run(cfg: TrainConfig, out_dir: str | os.PathLike, data: Sequence[L.Conversation], *,
        make_step: Optional[Callable] = None, model=None, tokenizer=None,
        clock: Callable[[], float] = time.monotonic, run_id: Optional[str] = None,
        prompt_text: Optional[str] = None, repo_dir: Optional[str | os.PathLike] = None,
        student_download: Optional[dict] = None, read_hashes: dict) -> L.RunResult:
    """``loop.run`` for the MLX backend, SFT only (no warm start, no pre-charge): the same
    checks before the out dir, the same budget clock from the start, the same manifest
    (plus ``backend``, ``hardware``, ``versions``, ``student_snapshot``, peak memory).
    ``student_download`` (``cache_dir``, ``local_files_only``) goes to ``download_student``."""
    refuse_device(cfg)
    require_mlx()
    if (model is None) != (tokenizer is None):
        raise ValueError("inject model and tokenizer together, or neither")
    if cfg.technique != "sft":
        raise ValueError(f"the MLX path trains sft configs only, not {cfg.technique}")
    if cfg.tier != 1:
        raise sft.GoldTrajectoryUnavailable(MLX_TIER2_REFUSAL)
    if cfg.n_gpus != 1:
        raise ValueError(f"n_gpus={cfg.n_gpus}: the MLX path trains on one device")
    if not data:
        raise ValueError("no training data")
    MF.check_read_hashes(cfg, read_hashes)
    base = L.base_record(cfg, model)
    out = Path(out_dir)
    if (out / MF.MANIFEST_NAME).exists() or (out / L.ADAPTER_DIR).exists():
        raise FileExistsError(f"{out} holds a run already; a run is never overwritten")
    out.mkdir(parents=True, exist_ok=True)
    run_id = run_id or L.default_run_id(cfg) + "-mlx"
    started = _now_iso()
    budget = GpuBudget.from_config(cfg, clock=clock)
    budget.start()
    seed_everything(cfg.seed)
    mx.reset_peak_memory()
    losses: list[float] = []
    status, stopped_by = "failed", "error"
    error: Optional[BaseException] = None
    adapter_hash: Optional[str] = None
    snapshot: Optional[dict] = None
    try:
        if model is None:
            path, snapshot = fetch_student(cfg, **(student_download or {}))  # recorded even if loading fails
            model, tokenizer = load_snapshot(path)
        model = init_lora(model, cfg)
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
                             "n_examples": len(data), "n_data_items": len(data),
                             "n_turn_examples": len(data),  # tier 1 only: one example per conversation (loop.encode)
                             "adapter_sha256": adapter_hash, "adapter_format": "mlx-lm",
                             "peak_memory_bytes": int(mx.get_peak_memory())}
            m["budget"]["pre_charged_gpu_hours"] = budget.pre_charged_hours
            m["budget"]["note"] = ("Mac wall hours (MLX, n_gpus=1): not comparable to CSC GPU-hours; never part of "
                                   "a Stage-1 arm's matched budget")
            m["run_dir"] = str(out.resolve())
            m["backend"] = BACKEND
            m["hardware"] = {**(m.get("hardware") or {}), **hardware()}
            m["versions"] = versions()
            m["student_snapshot"] = snapshot  # None when a model was injected (tests)
            m["base"] = base  # loop.base_record: the pinned student fetched here, or an injected model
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
    refuse_device(cfg)
    if cfg.tier != 1:  # before any model work
        raise sft.GoldTrajectoryUnavailable(MLX_TIER2_REFUSAL)
    hashes: dict = {}
    data = sft.build(cfg, hashes)  # refuses another technique, before any model work
    t0 = time.monotonic()
    res = run(cfg, a.out, data, run_id=a.run_id, prompt_text=sft.prompt_text(), read_hashes=hashes, **inject)
    print(f"{res.steps} steps, stopped by {res.stopped_by}; losses {[round(x, 4) for x in res.losses]}; "
          f"wall {time.monotonic() - t0:.1f} s; peak memory {mx.get_peak_memory() / 2**30:.2f} GiB; "
          f"manifest {res.manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
