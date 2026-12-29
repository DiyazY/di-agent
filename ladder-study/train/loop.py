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
target tokens only); DPO (``dpo.py``) and GRPO bring their own and reuse the rest.

Warm start (DPO, GRPO). Plan, Matched budget: "DPO and RL start from the Task 1.5
gold-label SFT checkpoint (never from the distilled model), and their cap = cap − the
warm start's hours." The config's ``warm_start_adapter`` names that SFT run's output
directory; ``check_warm_start`` reads its manifest before the out dir is claimed or a
model is touched and refuses anything but a finished torch ``sft`` run (an MLX run, ``train/mlx_sft.py``, is refused) of the same tier,
student pin, seed, LoRA r/alpha and cap, read from the directory it was written to
(its manifest's ``run_dir``: a copied or moved run is refused), trained on the same train-data bytes, whose
``gpu_hours`` equal the config's ``warm_start_gpu_hours`` exactly (copy the manifest's
value; no tolerance) and whose adapter files hash to the ``adapter_sha256`` its manifest
recorded. The policy then continues from that adapter (trainable, no fresh LoRA), and
the new manifest records the warm start (run id, run dir, adapter hash, GPU-hours)
under ``warm_start``. Every run records its own adapter's hash under
``training.adapter_sha256`` (``adapter_sha256``: sha256 over each adapter file's
relative path and sha256, in path order).

Encoding (``encode_turns``). A ``Conversation`` is a chat (system, user, assistant, tool
… messages, optionally the tool schemas offered) rendered with the tokenizer's own chat
template, as the served model renders it. Each assistant message ``k`` is one training
example, built as inference sees it: the context is the template's rendering of
``messages[:k]`` with the generation prompt (thinking on or off per ``template_kwargs``),
earlier assistant turns without their reasoning (``pilot/tier2_llm.py`` never sends it
back), all ``-100``; the target is what rendering ``messages[:k+1]`` -- turn ``k`` as the final
message -- adds after that context (the turn's tokens and its end of turn). Qwen3's
template renders the final assistant turn with a ``<think>…</think>`` block (empty
without reasoning) but an earlier turn without reasoning bare, so one sequence for the
whole chat cannot match what inference renders for every turn; one example per turn
does. The encoding is refused (``ChatTemplateError``) when a turn's rendering does not
extend its context, or when tokenizing context and target apart does not give the
tokens of the whole text -- so a span boundary inside a token fails loudly instead of
training on mislabelled tokens. ``encode`` is the one example of a single-turn (tier-1)
conversation. ``run`` encodes the data once (``preflight_encode``) before the out dir is
claimed and before any model is loaded, so a template refusal costs no model work. No
truncation: a sequence is trained whole.

Fixed here because the plan does not fix them (each recorded in the manifest's
config or noted in the README): LoRA on every linear layer (``all-linear``), dropout 0;
AdamW at the config's ``lr``, constant schedule; batches drawn in seeded epochs; one
device (``n_gpus`` > 1 is refused, there is no data-parallel launcher yet). The device is
the config's ``device`` (``auto``: CUDA if available, else CPU; ``mps`` only when asked for);
dtype bf16 on CUDA, fp32 on CPU and MPS. A warm start must share the run's device class
(``mps`` vs ``cuda-or-cpu``).
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import random
import subprocess
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Optional, Sequence

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from budget import GpuBudget, run_steps  # noqa: E402
from config import (DEVICES, WARM_STARTED, T, DeviceError, TrainConfig, device_class,  # noqa: E402
                    resolve_device, seed_everything)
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


class NoStepsError(RuntimeError):
    """A run whose budget left no optimizer step: recorded as failed, never as a trained arm."""


class WarmStartError(ValueError):
    """A warm start a DPO or GRPO run must not continue from."""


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


REASONING_KEYS = ("reasoning_content", "reasoning")


def _without_reasoning(m: dict) -> dict:
    """An earlier assistant turn as the served loop sends it back: without its reasoning
    (``pilot/tier2_llm.run_episode`` appends only content and tool calls)."""
    if m.get("role") != "assistant":
        return m
    return {k: v for k, v in m.items() if k not in REASONING_KEYS}


def encode_turns(tokenizer, conv: Conversation) -> tuple:
    """One ``Example`` per assistant message, in order; see the module docstring.

    For assistant message ``k`` the context is the chat template's rendering of
    ``messages[:k]`` with the generation prompt -- exactly what the served model is given
    when it generates that turn (thinking on or off as ``conv.template_kwargs`` say) -- and
    the target is what the rendering of ``messages[:k+1]``, turn ``k`` as the final message,
    adds after that context. Earlier assistant turns are rendered without their reasoning
    (``reasoning_content`` / ``reasoning``), as the served loop sends them back; turn ``k``
    keeps its own reasoning, which is part of its target. Refused (``ChatTemplateError``) when that rendering does not
    extend the context, when tokenizing context and target apart differs from tokenizing
    them whole, or when a turn has no target tokens."""
    msgs = list(conv.messages)
    out = []
    for k, m in enumerate(msgs):
        if m.get("role") != "assistant":
            continue
        before = [_without_reasoning(x) for x in msgs[:k]]  # inference never sends reasoning back
        context = _render(tokenizer, before, conv, gen=True)
        whole = _render(tokenizer, before + [m], conv, gen=False)
        if not whole.startswith(context):
            raise ChatTemplateError(f"{conv.item_id}: message {k}: the chat template does not render the turn as an "
                                    "extension of its generation prompt (the context the model sees at inference)")
        c_ids, t_ids = _ids(tokenizer, context), _ids(tokenizer, whole[len(context):])
        if c_ids + t_ids != _ids(tokenizer, whole):
            raise ChatTemplateError(f"{conv.item_id}: message {k}: tokenizing the context and the turn apart differs "
                                    "from tokenizing them whole (a span boundary falls inside a token)")
        if not t_ids:
            raise ChatTemplateError(f"{conv.item_id}: message {k}: no target tokens")
        out.append(Example(conv.item_id, tuple(c_ids + t_ids), tuple([IGNORE_INDEX] * len(c_ids) + t_ids)))
    if not out:
        raise ChatTemplateError(f"{conv.item_id}: no target tokens")
    return tuple(out)


def encode(tokenizer, conv: Conversation) -> Example:
    """The one ``Example`` of a conversation with a single assistant turn (tier 1); a
    multi-turn conversation is refused here -- use ``encode_turns``."""
    exs = encode_turns(tokenizer, conv)
    if len(exs) != 1:
        raise ChatTemplateError(f"{conv.item_id}: {len(exs)} assistant turns encode to {len(exs)} examples; "
                                "use encode_turns")
    return exs[0]


def encode_all(tokenizer, data: Sequence[Conversation]) -> list:
    """Every conversation's examples (``encode_turns``), flattened in order."""
    return [ex for c in data for ex in encode_turns(tokenizer, c)]


def preflight_encode(tokenizer, data: Sequence) -> Optional[int]:
    """Encode every ``Conversation`` in ``data`` -- directly, or as a preference pair's
    ``chosen`` / ``rejected`` -- so a chat-template refusal happens before the out dir is
    claimed and before any model is loaded. Items of other kinds are left to ``make_step``.
    Returns the number of per-turn examples (both sides of a pair counted), or None when
    no item holds a ``Conversation`` (e.g. GRPO prompts)."""
    n, seen = 0, False
    for x in data:
        for c in (x,) if isinstance(x, Conversation) else (getattr(x, "chosen", None), getattr(x, "rejected", None)):
            if isinstance(c, Conversation):
                n += len(encode_turns(tokenizer, c))
                seen = True
    return n if seen else None


def load_tokenizer(cfg: TrainConfig):
    """The pinned student's tokenizer alone (``repo@revision`` from STUDY.lock)."""
    require_torch()
    from transformers import AutoTokenizer
    pin = cfg.student_pin
    return AutoTokenizer.from_pretrained(pin.repo, revision=pin.revision)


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
    """SFT / distillation: one AdamW step per batch of examples (one per assistant turn,
    ``encode_all``), loss on target tokens only (the model's mean over labels != -100)."""
    require_torch()
    examples = encode_all(tokenizer, data)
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

def model_dtype(device: str):
    """The base weights' dtype on ``device``: bf16 on CUDA; fp32 on CPU and on MPS (bf16 on
    MPS is not used)."""
    require_torch()
    return torch.bfloat16 if device == "cuda" else torch.float32


def load_student(cfg: TrainConfig, device: Optional[str] = None):
    """The pinned student and its tokenizer, exactly ``repo@revision`` from STUDY.lock, on
    ``device`` (resolved from ``cfg.device`` when not given) in ``model_dtype``."""
    require_torch()
    from transformers import AutoModelForCausalLM, AutoTokenizer
    device = device or resolve_device(cfg.device)
    pin = cfg.student_pin
    tok = AutoTokenizer.from_pretrained(pin.repo, revision=pin.revision)
    model = AutoModelForCausalLM.from_pretrained(pin.repo, revision=pin.revision, dtype=model_dtype(device))
    return place(model, device), tok


def base_record(cfg: TrainConfig, model=None) -> dict:
    """The manifest's ``base`` record: how the model that was trained was obtained. ``{"injected": false, "repo",
    "revision"}`` when the run loads the pinned student itself (``load_student``); ``{"injected": true,
    "name_or_path"}`` (the injected model's ``config._name_or_path``, or null) when a model was passed in (tests, the
    Python API). The manifest's ``student_checkpoint_id``/``revision`` always name the config's pin; only this record
    says whether those weights were the ones trained (``train/score_checkpoint.py`` requires ``injected: false``
    for a confirmatory score)."""
    if model is None:
        pin = cfg.student_pin
        return {"injected": False, "repo": pin.repo, "revision": pin.revision}
    name = getattr(getattr(model, "config", None), "_name_or_path", None)
    return {"injected": True, "name_or_path": name if isinstance(name, str) and name else None}


def place(model, device: str):
    """``model`` moved to ``device`` (in place, as ``nn.Module.to`` does)."""
    return model.to(device)


def injected_device(cfg: TrainConfig, model, resolved: str) -> str:
    """The device a run with an injected ``model`` trains on. An explicit ``cfg.device``:
    ``resolved`` (the model is moved there). ``auto``: the injected model is not moved,
    so the run's device is the one it sits on (a CUDA host's tests stay on the CPU, as
    before the key existed); a model on mps under ``auto`` is refused (auto never means mps)."""
    if cfg.device != "auto":
        return resolved
    p = next(iter(model.parameters()), None)
    here = resolved if p is None else p.device.type
    if here not in ("cuda", "cpu"):
        raise DeviceError(f"device 'auto' with an injected model on {here!r}: auto never trains on mps; set "
                          "\"device\": \"mps\" in the config")
    return here


def _chip() -> tuple[Optional[str], Optional[str]]:
    try:
        r = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True, timeout=5)
    except (OSError, subprocess.SubprocessError) as e:
        return None, f"sysctl -n machdep.cpu.brand_string: {e!r}"
    out = r.stdout.strip()
    return (out, None) if r.returncode == 0 and out else (None, f"sysctl exit {r.returncode}: {r.stderr.strip()[:200]}")


MPS_BUDGET_NOTE = ("Mac wall hours (torch on Apple mps, n_gpus=1): not comparable to CSC GPU-hours; never part of a "
                   "Stage-1 matched budget (smoke tests and local iteration only)")


def base_dtype(model) -> Optional[str]:
    """The dtype of the model's first parameter (the base weights, read before LoRA), e.g. ``float32``."""
    p = next(iter(model.parameters()), None)
    return None if p is None else str(p.dtype).removeprefix("torch.")


def device_record(requested: str, resolved: str, dtype: Optional[str]) -> dict:
    """The manifest's ``device`` block: requested and resolved device, its warm-start class,
    the base weights' dtype (null when the run failed before a model was placed) and, on
    mps, the chip (null with ``chip_unavailable`` when it cannot be read)."""
    rec: dict = {"requested": requested, "resolved": resolved, "class": device_class(resolved), "dtype": dtype}
    if resolved == "mps":
        rec["chip"], why = _chip()
        if why:
            rec["chip_unavailable"] = why
    return rec


DEVICE_RECORD_DTYPES = ("float32", "bfloat16", "float16")


def device_record_problem(rec) -> Optional[str]:
    """Why ``rec`` is not a device record as ``device_record`` writes it for a run that placed
    a model (None when it is one): exactly ``requested``, ``resolved``, ``class``, ``dtype``
    and, on mps only, an optional ``chip`` (text or null) with ``chip_unavailable`` (text) only when the
    chip is null; ``requested`` one of ``DEVICES`` and equal to ``resolved`` unless ``auto``;
    ``resolved`` a concrete device; ``class`` its ``device_class``; ``dtype`` a torch float
    dtype name."""
    if not isinstance(rec, dict):
        return "not an object"
    base = {"requested", "resolved", "class", "dtype"}
    resolved = rec.get("resolved")
    allowed = base | ({"chip", "chip_unavailable"} if resolved == "mps" else set())
    if not base <= set(rec) or not set(rec) <= allowed:
        return f"fields must be {sorted(base)}" + (" plus chip (and chip_unavailable)" if resolved == "mps" else "")
    if resolved not in DEVICES[1:]:
        return f"resolved must be one of {DEVICES[1:]}"
    if rec["requested"] not in DEVICES or rec["requested"] not in ("auto", resolved):
        return f"requested must be 'auto' or the resolved device {resolved!r}"
    if rec["class"] != device_class(resolved):
        return "class must be config.device_class(resolved)"
    if rec["dtype"] not in DEVICE_RECORD_DTYPES:
        return f"dtype must be one of {DEVICE_RECORD_DTYPES}"
    if resolved == "mps":
        if "chip" in rec and not (rec["chip"] is None or (isinstance(rec["chip"], str) and rec["chip"])):
            return "an mps record's chip is non-empty text or null"
        if "chip_unavailable" in rec and (rec.get("chip") is not None or not isinstance(rec["chip_unavailable"], str)):
            return "chip_unavailable (text) only when chip is null"
    return None


def add_lora(model, cfg: TrainConfig):
    require_torch()
    import peft
    lc = peft.LoraConfig(r=cfg.lora_r, lora_alpha=cfg.lora_alpha, lora_dropout=LORA_DROPOUT,
                         target_modules=LORA_TARGETS, task_type="CAUSAL_LM")
    return peft.get_peft_model(model, lc)


# --- warm start ------------------------------------------------------------------------

WARM_START_TECHNIQUE = "sft"  # plan: the Task 1.5 gold-label SFT checkpoint, never the distilled model


def adapter_sha256(adapter_dir: str | os.PathLike) -> str:
    """One hash of a saved adapter: sha256 over ``<relative posix path>\0<file sha256>\n``
    for every file under the directory, in path order."""
    root = Path(adapter_dir)
    files = sorted(p for p in root.rglob("*") if p.is_file())
    if not files:
        raise WarmStartError(f"{root}: no adapter files")
    h = hashlib.sha256()
    for p in files:
        h.update(f"{p.relative_to(root).as_posix()}\0{hashlib.sha256(p.read_bytes()).hexdigest()}\n".encode())
    return h.hexdigest()


@dataclass(frozen=True)
class WarmStart:
    run_id: str
    run_dir: str
    adapter_dir: str
    adapter_sha256: str
    gpu_hours: float

    def record(self) -> dict:
        return {"run_id": self.run_id, "run_dir": self.run_dir, "technique": WARM_START_TECHNIQUE,
                "adapter_sha256": self.adapter_sha256, "gpu_hours": self.gpu_hours}


def check_warm_start(cfg: TrainConfig, read_hashes: Optional[dict] = None,
                     device: Optional[str] = None) -> WarmStart:
    """The warm start ``cfg`` names, verified from its run's manifest (module docstring).
    With ``read_hashes`` (this run's, keyed as ``hash_key``) the SFT run's train data must
    be the same bytes as this run's ``train_data``. ``device`` is this run's resolved
    device (``resolve_device(cfg.device)`` when not given): the SFT run's device class
    (``config.device_class``: ``mps`` or ``cuda-or-cpu``; a manifest without a ``device``
    record is ``cuda-or-cpu``) must be this run's. Torch-free; raises ``WarmStartError``."""
    if cfg.technique not in WARM_STARTED:
        raise WarmStartError(f"{cfg.technique} runs are not warm-started")
    run_dir = Path(cfg.warm_start_adapter)
    mpath = run_dir / MF.MANIFEST_NAME
    try:
        m = json.loads(mpath.read_text(encoding="utf-8"))
        T.validate_manifest(m)
    except (OSError, ValueError) as e:
        raise WarmStartError(f"{mpath}: not a readable run manifest: {e}") from e
    where = f"warm start {run_dir}"
    if m.get("backend", "torch") != "torch":
        raise WarmStartError(f"{where}: a {m.get('backend')!r} run (train/mlx_sft.py); its adapter is in that "
                             "backend's format, not peft's, and its hours are not CSC GPU-hours -- a DPO/GRPO "
                             "warm start is a torch SFT run")
    mine = device_class(device or resolve_device(cfg.device))
    if "device" not in m:
        theirs = device_class(None)  # a manifest written before the device record existed
    else:
        rec = m["device"]
        why = device_record_problem(rec)
        if why:
            raise WarmStartError(f"{where}: its manifest's device record {rec!r} is malformed: {why}")
        theirs = device_class(rec["resolved"])
    if mine != theirs:
        raise WarmStartError(f"{where}: trained on device class {theirs!r}, this run's is {mine!r}; an mps SFT run "
                             "warm-starts only an mps smoke run (its hours are not CSC GPU-hours), and an mps run "
                             "only from an mps SFT run")
    if m["technique"] != WARM_START_TECHNIQUE:
        raise WarmStartError(f"{where}: a {m['technique']!r} run; {cfg.technique} starts from the Task 1.5 "
                             "gold-label SFT checkpoint, never from another technique's")
    if m["status"] != "finished":
        raise WarmStartError(f"{where}: status {m['status']!r}; only a finished SFT run has a checkpoint")
    if m.get("run_dir") != str(run_dir.resolve()):
        raise WarmStartError(f"{where}: its manifest records run_dir {m.get('run_dir')!r}, but it is read from "
                             f"{run_dir.resolve()}; a copied or moved SFT run is refused (its sampling ledger and "
                             "identity live in the directory the run wrote)")
    pin = cfg.student_pin
    mc = m.get("config") or {}
    checks = (("tier", m["tier"], cfg.tier), ("seed", m["seed"], cfg.seed),
              ("student", mc.get("student"), cfg.student),
              ("student_checkpoint_id", m["student_checkpoint_id"], pin.repo),
              ("student_checkpoint_revision", m["student_checkpoint_revision"], pin.revision),
              ("lora_r", mc.get("lora_r"), cfg.lora_r), ("lora_alpha", mc.get("lora_alpha"), cfg.lora_alpha),
              ("cap_gpu_hours", (m.get("budget") or {}).get("cap_gpu_hours"), cfg.cap_gpu_hours))
    for name, got, want in checks:
        if got != want or type(got) is bool:
            raise WarmStartError(f"{where}: {name} {got!r}, this config's is {want!r}")
    if m["gpu_hours"] != cfg.warm_start_gpu_hours:
        raise WarmStartError(f"{where}: its manifest records {m['gpu_hours']!r} GPU-h, the config charges "
                             f"warm_start_gpu_hours={cfg.warm_start_gpu_hours!r}; copy the manifest's gpu_hours "
                             "exactly (no tolerance)")
    recorded = (m.get("training") or {}).get("adapter_sha256")
    adir = run_dir / ADAPTER_DIR
    if not adir.is_dir():
        raise WarmStartError(f"{where}: no {ADAPTER_DIR}/ directory")
    if not isinstance(recorded, str) or adapter_sha256(adir) != recorded:
        raise WarmStartError(f"{where}: the adapter files do not hash to the manifest's adapter_sha256 "
                             f"({recorded!r}); the checkpoint is not the one that run saved")
    if read_hashes is not None:
        mine = sorted(read_hashes[hash_key(p)] for p in cfg.train_data)
        theirs = sorted(d["sha256"] for d in m["datasets"])
        if mine != theirs:
            raise WarmStartError(f"{where}: trained on other train-data bytes than this run's train_data "
                                 "(plan: all arms draw from the same training items)")
    return WarmStart(m["run_id"], str(run_dir.resolve()), str(adir.resolve()), recorded, float(m["gpu_hours"]))


def load_warm_start(model, warm: WarmStart):
    """The base ``model`` with the warm start's adapter loaded, trainable: the policy
    continues from the SFT checkpoint instead of a fresh LoRA."""
    require_torch()
    import peft
    if adapter_sha256(warm.adapter_dir) != warm.adapter_sha256:
        raise WarmStartError(f"{warm.adapter_dir}: the adapter changed after it was checked")
    return peft.PeftModel.from_pretrained(model, warm.adapter_dir, is_trainable=True)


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
        pre_charged_gpu_hours: float = 0.0, read_hashes: dict) -> RunResult:
    """Train one arm. ``data`` is what ``make_step`` consumes (conversations for
    ``supervised_step``). ``model`` and ``tokenizer`` are injected together or not at
    all (then the pinned student is loaded). ``out_dir`` must not hold a run already.
    ``data_report`` (what was kept or dropped building ``data``) goes into the manifest.
    The manifest's ``training`` records ``n_data_items`` (``len(data)``: conversations, DPO
    pairs, GRPO prompts), ``n_turn_examples`` (``preflight_encode``'s count, null for data
    that are not conversations) and ``n_examples``, the older name of ``n_data_items``,
    kept for readers of earlier manifests.
    ``read_hashes`` maps every dataset file (train data, teacher traces) to the sha256 of
    the bytes that were parsed into ``data`` (``hash_read``); the manifest records those
    and flags any file whose bytes changed since (``manifest.build_manifest``).

    The budget clock starts here, before the student is loaded, wrapped and the data
    encoded: GPU-hours are wall time while the run holds its GPUs, busy or not, so setup
    counts against the cap (a setup that already passes it leaves zero steps: ``NoStepsError``
    is raised and the manifest is ``failed``, with the hours charged and the overrun recorded). ``pre_charged_gpu_hours`` is GPU time the arm spent before this run (a DPO
    arm's preference sampling): charged to the budget before step 1
    (``GpuBudget.pre_charge``) and recorded under the manifest's ``budget``.

    Device: ``cfg.device`` is resolved (``config.resolve_device``) before anything else is
    touched; the loaded model is placed there (``load_student``), an injected one only when
    the config names a device (``auto`` leaves it where it is: ``injected_device``), and
    the manifest records ``device`` {requested, resolved, class, dtype, chip on mps}; an mps
    run's ``budget.note`` says its hours are not CSC GPU-hours."""
    require_torch()
    if (model is None) != (tokenizer is None):
        raise ValueError("inject model and tokenizer together, or neither")
    if cfg.n_gpus != 1:
        raise ValueError(f"n_gpus={cfg.n_gpus}: this loop trains on one device; a multi-GPU launcher is not built")
    if not data:
        raise ValueError("no training data")
    device = resolve_device(cfg.device)  # an unavailable or unknown device: refused before any model work
    base = base_record(cfg, model)  # before the model is wrapped
    MF.check_read_hashes(cfg, read_hashes)  # before the out dir, the clock and any model work
    warm = check_warm_start(cfg, read_hashes, device) if cfg.technique in WARM_STARTED else None
    # a template refusal before any model work; the per-turn example count goes to the manifest
    n_turn_examples = preflight_encode(tokenizer if tokenizer is not None else load_tokenizer(cfg), data)
    out = Path(out_dir)
    if (out / MF.MANIFEST_NAME).exists() or (out / ADAPTER_DIR).exists():
        raise FileExistsError(f"{out} holds a run already; a run is never overwritten")
    out.mkdir(parents=True, exist_ok=True)
    run_id = run_id or default_run_id(cfg)
    started = _now_iso()
    budget = GpuBudget.from_config(cfg, clock=clock)
    budget.start()
    budget.pre_charge(pre_charged_gpu_hours)
    seed_everything(cfg.seed)
    losses: list[float] = []
    status, stopped_by = "failed", "error"
    error: Optional[BaseException] = None
    adapter_hash: Optional[str] = None
    dtype: Optional[str] = None
    try:
        if model is None:
            model, tokenizer = load_student(cfg, device)
        else:  # under auto the class is cuda-or-cpu either way (an injected mps model is refused here)
            device = injected_device(cfg, model, device)
            if cfg.device != "auto":
                model = place(model, device)
        dtype = base_dtype(model)
        model = add_lora(model, cfg) if warm is None else load_warm_start(model, warm)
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
        if done == 0:
            # the cap left no step: the adapter would be the starting one, never a trained arm
            raise NoStepsError(f"no optimizer step fit in the budget (stopped by {stopped_by}); the run is failed, "
                               "not finished")
        model.save_pretrained(out / ADAPTER_DIR)
        adapter_hash = adapter_sha256(out / ADAPTER_DIR)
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
                             "n_examples": len(data), "n_data_items": len(data),
                             "n_turn_examples": n_turn_examples, "adapter_sha256": adapter_hash}
            m["budget"]["pre_charged_gpu_hours"] = budget.pre_charged_hours
            m["run_dir"] = str(out.resolve())  # a warm start checks it: a copied or moved run is refused
            m["base"] = base  # whether the trained base was the pin loaded here or an injected model
            m["device"] = device_record(cfg.device, device, dtype)
            if device == "mps":
                m["budget"]["note"] = MPS_BUDGET_NOTE
            if warm is not None:
                m["warm_start"] = warm.record()
            if data_report is not None:
                m["data"] = data_report
            path = MF.write_run_manifest(out, m)
        except Exception as merr:
            if error is None:
                raise
            # The run's own error propagates; the manifest's failure rides along as a note.
            error.add_note(f"the failed-run manifest could not be written: {merr!r}")
    return RunResult(steps, stopped_by, tuple(losses), out, path)
