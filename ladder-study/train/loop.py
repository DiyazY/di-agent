"""The trainer loop every Stage-1 technique shares (plan Tasks 1.5–1.8).

One run: ``config`` (already loaded, so a val/test path was refused before any model
work) → output directory claimed → ``seed_everything`` → tokenizer, conversations
encoded → model (the pinned student, ``from_pretrained(repo, revision=<40-hex>)``; an
injected model and tokenizer in tests) → LoRA (``peft``, r / alpha from the config) →
``budget.run_steps`` drives every optimizer step under ``GpuBudget.from_config``, so the
matched cap stops the run → adapter saved → ``manifest.write_run_manifest``. A run
that raises still writes a ``failed`` manifest (GPU time spent is GPU time spent) and
re-raises.

A technique plugs in through ``make_step(model, tokenizer, data, cfg) -> step_fn``:
``step_fn(step)`` performs exactly one optimizer step and returns its loss.
``supervised_step`` is that factory for SFT and distillation (next-token loss on the
target tokens only); DPO and GRPO (slice b2) bring their own and reuse the rest.

Encoding (``encode``). A ``Conversation`` is a chat (system, user, assistant, tool …
messages, optionally the tool schemas offered) rendered with the tokenizer's own chat
template, as the served model renders it. Every assistant message is a target: its
tokens get their ids as labels, every other token (system, user, tool results, and the
assistant header the generation prompt supplies at inference) gets ``-100``. Spans are
found by rendering growing prefixes, and the encoding is refused (``ChatTemplateError``)
when a prefix does not render as a prefix of the longer chat, or when tokenizing the
spans one by one does not give the tokens of the whole text -- so a template that
rewrites earlier turns, or a span boundary inside a token, fails loudly instead of
training on mislabelled tokens. No truncation: a sequence is trained whole.

Fixed here because the plan does not fix them (each recorded in the manifest's
config or noted in the README): LoRA on every linear layer (``all-linear``), dropout 0;
AdamW at the config's ``lr``, constant schedule; batches drawn in seeded epochs; one
device (``n_gpus`` > 1 is refused, there is no data-parallel launcher yet).
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import random
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Optional, Sequence

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from budget import GpuBudget, run_steps  # noqa: E402
from config import TrainConfig, seed_everything  # noqa: E402
import manifest as MF  # noqa: E402

try:
    import torch  # type: ignore[import-not-found]
except ImportError:  # the framework-free modules and their tests run without torch
    torch = None

IGNORE_INDEX = -100
ADAPTER_DIR = "adapter"
TRAIN_LOG = "train_log.jsonl"
LORA_TARGETS = "all-linear"
LORA_DROPOUT = 0.0


class ChatTemplateError(ValueError):
    """A conversation the tokenizer's chat template cannot be trained on safely."""


def require_torch() -> None:
    if torch is None:
        raise ImportError("training needs torch, transformers and peft: install ladder-study/requirements-train.txt "
                          "into ladder-study/.venv-train (see train/README.md)")


# --- data ----------------------------------------------------------------------------

@dataclass(frozen=True)
class Conversation:
    """One training chat. ``template_kwargs`` go to ``apply_chat_template`` (e.g.
    ``enable_thinking``); ``tools`` are the tool schemas the episode offered."""
    item_id: str
    messages: tuple
    tools: Optional[tuple] = None
    template_kwargs: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.item_id, str) or not self.item_id:
            raise ValueError("item_id must be a non-empty string")
        if not self.messages or not any(m.get("role") == "assistant" for m in self.messages):
            raise ValueError(f"{self.item_id}: a training conversation needs an assistant message")
        if self.messages[0].get("role") == "assistant":
            raise ValueError(f"{self.item_id}: a conversation cannot open with the assistant")


@dataclass(frozen=True)
class Example:
    item_id: str
    input_ids: tuple
    labels: tuple

    @property
    def n_target(self) -> int:
        return sum(1 for x in self.labels if x != IGNORE_INDEX)


def _render(tokenizer, messages, conv: Conversation, gen: bool) -> str:
    return tokenizer.apply_chat_template(list(messages), tools=list(conv.tools) if conv.tools else None,
                                         tokenize=False, add_generation_prompt=gen, **conv.template_kwargs)


def _ids(tokenizer, text: str) -> list:
    return list(tokenizer(text, add_special_tokens=False)["input_ids"]) if text else []


def encode(tokenizer, conv: Conversation) -> Example:
    """Token ids and labels of one conversation; see the module docstring."""
    msgs = list(conv.messages)
    spans: list[tuple[str, bool]] = []
    done = ""
    for i, m in enumerate(msgs):
        if m.get("role") != "assistant":
            continue
        before = _render(tokenizer, msgs[:i], conv, gen=False)
        prompt = _render(tokenizer, msgs[:i], conv, gen=True)
        after = _render(tokenizer, msgs[:i + 1], conv, gen=False)
        for short, long_ in ((done, before), (before, prompt), (before, after)):
            if not long_.startswith(short):
                raise ChatTemplateError(f"{conv.item_id}: message {i}: the chat template does not render a prefix "
                                        "of the conversation as a prefix of the longer one")
        spans.append((before[len(done):], False))
        header, turn = prompt[len(before):], after[len(before):]
        k = 0
        while k < min(len(header), len(turn)) and header[k] == turn[k]:
            k += 1
        spans += [(turn[:k], False), (turn[k:], True)]
        done = after
    full = _render(tokenizer, msgs, conv, gen=False)
    if not full.startswith(done):
        raise ChatTemplateError(f"{conv.item_id}: the full chat does not extend its last assistant turn")
    spans.append((full[len(done):], False))
    ids: list[int] = []
    labels: list[int] = []
    for text, train in spans:
        t = _ids(tokenizer, text)
        ids += t
        labels += t if train else [IGNORE_INDEX] * len(t)
    if ids != _ids(tokenizer, full):
        raise ChatTemplateError(f"{conv.item_id}: tokenizing the spans apart differs from tokenizing the chat whole "
                                "(a span boundary falls inside a token)")
    if not any(x != IGNORE_INDEX for x in labels):
        raise ChatTemplateError(f"{conv.item_id}: no target tokens")
    return Example(conv.item_id, tuple(ids), tuple(labels))


def hash_read(path: str | os.PathLike) -> tuple[bytes, str]:
    """The file's bytes and their sha256, read once: parse the bytes returned, record
    the hash returned, so the manifest names exactly what was trained on."""
    raw = Path(path).read_bytes()
    return raw, hashlib.sha256(raw).hexdigest()


hash_key = MF.dataset_key  # how read_hashes is keyed: the resolved path, as track records datasets


def batch_order(n: int, batch: int, seed: int):
    """Endless index batches: each epoch a permutation fixed by (seed, epoch); a batch
    may span an epoch boundary. Deterministic for a seed."""
    if n < 1:
        raise ValueError("no training examples")
    buf: list[int] = []
    epoch = 0
    while True:
        while len(buf) < batch:
            perm = list(range(n))
            random.Random(f"train-order:{seed}:{epoch}").shuffle(perm)
            buf += perm
            epoch += 1
        yield buf[:batch]
        buf = buf[batch:]


def collate(examples: Sequence[Example], pad_id: int) -> dict:
    require_torch()
    width = max(len(e.input_ids) for e in examples)
    ids, labels, mask = [], [], []
    for e in examples:
        pad = width - len(e.input_ids)
        ids.append(list(e.input_ids) + [pad_id] * pad)
        labels.append(list(e.labels) + [IGNORE_INDEX] * pad)
        mask.append([1] * len(e.input_ids) + [0] * pad)
    return {"input_ids": torch.tensor(ids), "labels": torch.tensor(labels), "attention_mask": torch.tensor(mask)}


def supervised_step(model, tokenizer, data: Sequence[Conversation], cfg: TrainConfig) -> Callable[[int], float]:
    """SFT / distillation: one AdamW step per batch of encoded conversations, loss on
    target tokens only (the model's mean over labels != -100)."""
    require_torch()
    examples = [encode(tokenizer, c) for c in data]
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    if pad_id is None:
        raise ValueError("tokenizer has neither a pad nor an eos token")
    order = batch_order(len(examples), cfg.batch, cfg.seed)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=cfg.lr)
    device = next(model.parameters()).device

    def step(n: int) -> float:
        batch = collate([examples[i] for i in next(order)], pad_id)
        batch = {k: v.to(device) for k, v in batch.items()}
        model.train()
        loss = model(**batch).loss
        if not torch.isfinite(loss):
            raise FloatingPointError(f"step {n}: non-finite loss {loss.item()}")
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
        return float(loss.detach())

    return step


# --- model -----------------------------------------------------------------------------

def load_student(cfg: TrainConfig):
    """The pinned student and its tokenizer, exactly ``repo@revision`` from STUDY.lock."""
    require_torch()
    from transformers import AutoModelForCausalLM, AutoTokenizer
    pin = cfg.student_pin
    tok = AutoTokenizer.from_pretrained(pin.repo, revision=pin.revision)
    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    model = AutoModelForCausalLM.from_pretrained(pin.repo, revision=pin.revision, dtype=dtype)
    if torch.cuda.is_available():
        model = model.to("cuda")
    return model, tok


def add_lora(model, cfg: TrainConfig):
    require_torch()
    import peft
    lc = peft.LoraConfig(r=cfg.lora_r, lora_alpha=cfg.lora_alpha, lora_dropout=LORA_DROPOUT,
                         target_modules=LORA_TARGETS, task_type="CAUSAL_LM")
    return peft.get_peft_model(model, lc)


# --- the run ---------------------------------------------------------------------------

@dataclass(frozen=True)
class RunResult:
    steps: int
    stopped_by: str
    losses: tuple
    out_dir: Path
    manifest_path: Path


def default_run_id(cfg: TrainConfig) -> str:
    tag = f"-{cfg.distill_variant}" if cfg.distill_variant else ""
    return f"{cfg.technique}{tag}-tier{cfg.tier}-{cfg.student}-seed{cfg.seed}"


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def run(cfg: TrainConfig, out_dir: str | os.PathLike, data: Sequence, *,
        make_step: Callable = supervised_step, model=None, tokenizer=None,
        clock: Callable[[], float] = time.monotonic, run_id: Optional[str] = None,
        prompt_text: Optional[str] = None, teacher_version_id: Optional[str] = None,
        repo_dir: Optional[str | os.PathLike] = None, data_report: Optional[dict] = None,
        read_hashes: dict) -> RunResult:
    """Train one arm. ``data`` is what ``make_step`` consumes (conversations for
    ``supervised_step``). ``model`` and ``tokenizer`` are injected together or not at
    all (then the pinned student is loaded). ``out_dir`` must not hold a run already.
    ``data_report`` (what was kept or dropped building ``data``) goes into the manifest.
    ``read_hashes`` maps every dataset file (train data, teacher traces) to the sha256 of
    the bytes that were parsed into ``data`` (``hash_read``); the manifest records those
    and flags any file whose bytes changed since (``manifest.build_manifest``).

    The budget clock starts here, before the student is loaded, wrapped and the data
    encoded: GPU-hours are wall time while the run holds its GPUs, busy or not, so setup
    counts against the cap (a setup that already passes it leaves zero steps, recorded as
    an overrun)."""
    require_torch()
    if (model is None) != (tokenizer is None):
        raise ValueError("inject model and tokenizer together, or neither")
    if cfg.n_gpus != 1:
        raise ValueError(f"n_gpus={cfg.n_gpus}: this loop trains on one device; a multi-GPU launcher is not built")
    if not data:
        raise ValueError("no training data")
    MF.check_read_hashes(cfg, read_hashes)  # before the out dir, the clock and any model work
    out = Path(out_dir)
    if (out / MF.MANIFEST_NAME).exists() or (out / ADAPTER_DIR).exists():
        raise FileExistsError(f"{out} holds a run already; a run is never overwritten")
    out.mkdir(parents=True, exist_ok=True)
    run_id = run_id or default_run_id(cfg)
    started = _now_iso()
    budget = GpuBudget.from_config(cfg, clock=clock)
    budget.start()
    seed_everything(cfg.seed)
    losses: list[float] = []
    status, stopped_by = "failed", "error"
    error: Optional[BaseException] = None
    try:
        if model is None:
            model, tokenizer = load_student(cfg)
        model = add_lora(model, cfg)
        step_fn = make_step(model, tokenizer, data, cfg)
        with open(out / TRAIN_LOG, "w", encoding="utf-8") as log:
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
        model.save_pretrained(out / ADAPTER_DIR)
        status = "finished"
    except BaseException as e:
        error = e
        raise
    finally:
        steps = len(losses)  # steps completed, as train_log.jsonl lists them, whether or not the run failed
        try:
            budget.charge()
            kw = {} if repo_dir is None else {"repo_dir": repo_dir}
            m = MF.build_manifest(cfg, run_id=run_id, budget=budget, started_at=started, ended_at=_now_iso(),
                                  status=status, prompt_text=prompt_text, teacher_version_id=teacher_version_id,
                                  read_hashes=read_hashes, **kw)
            m["training"] = {"steps": steps, "stopped_by": stopped_by,
                             "final_loss": losses[-1] if losses else None, "lora_targets": LORA_TARGETS,
                             "lora_dropout": LORA_DROPOUT, "optimizer": "AdamW", "lr_schedule": "constant",
                             "n_examples": len(data)}
            if data_report is not None:
                m["data"] = data_report
            path = MF.write_run_manifest(out, m)
        except Exception as merr:
            if error is None:
                raise
            # The run's own error propagates; the manifest's failure rides along as a note.
            error.add_note(f"the failed-run manifest could not be written: {merr!r}")
    return RunResult(steps, stopped_by, tuple(losses), out, path)
