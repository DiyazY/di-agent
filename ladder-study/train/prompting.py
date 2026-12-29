"""Task 1.2 (confirmatory): prompting baselines of the 1.7B student, both tiers.

    python ladder-study/train/prompting.py --tier 1 --split <split dir> --out <results/stage1/prompting> \
        [--variants zeroshot,4shot,constrained] [--device auto|cuda|mps|cpu] [--student student_1_7b]
    python ladder-study/train/prompting.py --tier 2 --tasks <split>/tier2/val.jsonl --snapshots <dir> \
        --labelgen <labelgen built at STUDY.lock's di_agent_commit> --explain-prompt <explain-v2 filled .md> \
        --out <results/stage1/prompting> [--device ...] [--max-new-tokens 1024]

Plan text (``small-models-review-ladder-plan.md``, Task 1.2, frozen):

    "Zero-shot and 4-shot 1.7B with the `text-v2` text; decision-letter probabilities as in `logprobs.go`"
    "Constrained-decoding variant (decision grammar)"
    "Tier 2 with the snapshot tool server"

The model is the pinned student (STUDY.lock ``student_1_7b`` = ``Qwen/Qwen3-1.7B@<40-hex>``, loaded with
``from_pretrained(repo, revision=...)``; ``--student`` names another pinned size for smoke runs only, recorded and
then not confirmatory). Thinking is off, as di-agent's decision tier runs ("reasoning_effort none"): Qwen3's chat
template with ``enable_thinking=False`` and the generation prompt (``rollout.context_ids``). Decoding is greedy
(temperature 0). The flags and the template's sha256 are in every manifest.

Tier 1 (``--tier 1``)
---------------------
The messages are ``pilot/tier1_llm.py``'s, unchanged: ``LogprobsBackend`` itself builds them (system
``LOGPROBS_SYSTEM``, the record's text-v2 ``rendering`` + the lettered options, earlier user/assistant turns for the
shots) and runs the undirected candidate's second (orientation) call, option mass the minimum of the two. Its
``post`` is ``LocalModel.post``, which answers the OpenAI-shaped request locally instead of over HTTP:

* **Letter probabilities** (``letter_probs``, logprobs.go's rule as the pilot implements it): the next-token
  distribution of the chat-template rendering is ``log_softmax`` of the last position's logits (fp32); its 10
  most probable tokens (``TOP_LOGPROBS``; a tie at the cut goes to the lower token id) are each decoded alone
  (``tokenizer.decode([id])``, special tokens kept) and handed to ``tier1_llm.letter_probs``: each token text trimmed
  of " ).:\\n\\t", upper-cased, a single option letter adds its probability to that letter; the letters are then
  normalised (``probs = raw / mass``) and the option mass is the summed letter probability. Unavoidable differences
  from the Ollama path (``logprobs.go`` against Ollama's /v1/chat/completions):
  - the weights are the HF safetensors at the pinned revision in bf16 (CUDA) or fp32 (CPU, MPS), not Ollama's GGUF
    build (``qwen3:1.7b`` is a 4-bit quantisation), so the numbers differ by quantisation;
  - the prompt is rendered by the HF tokenizer's Jinja chat template with ``enable_thinking=False`` (an empty
    ``<think></think>`` block after the generation prompt), not by Ollama's Go template with thinking switched off
    through ``reasoning_effort: none``; any whitespace difference between the two templates changes the context;
  - the log-probabilities are of the raw logits (no sampler, no repetition penalty); Ollama reports the
    log-probabilities of its own sampling pipeline at temperature 0, which for these settings is also the raw
    softmax, but that is Ollama's implementation, not checked here;
  - a token's text is ``decode([id])`` of one id; Ollama's ``token`` field is the piece text the server returns.
    For a byte-level BPE token that is part of a multi-byte character the two can differ (never for a letter);
  - no option letter among the top 10: ``logprobs.go`` returns an error (the decision tier then has no verdict);
    the pilot rule, kept here as the brief asks, gives every letter probability 0 and ``tier1_llm.prediction``
    records the option mass as 1e-12, which the harness scores as low option mass (wrong).
* **Constrained decoding** (``prompting-constrained``, the "decision grammar"): the next token is restricted to the
  option letters of the question: the distribution is renormalised over the letters' token ids only
  (``log_softmax`` over those logits), so the option mass is 1 by construction and every probability sits on a
  letter. The letter ids are found by encoding each letter alone (``tokenizer(letter, add_special_tokens=False)``);
  a letter that is not exactly one token, or whose id does not decode back to the letter, is refused
  (``LetterTokenError``) before any item is scored (letters ``A``..``C``: the action question's three options and
  the orientation question's three). With the Qwen3 tokenizer ``A``..``E`` are single tokens (tested when the cached
  Qwen3-0.6B tokenizer is present). Only the bare letter is allowed (not `` A``): after the generation prompt the
  answer's first token is the bare letter.
* **Shots.** ``zeroshot``: none. ``4shot``: ``tier1_llm.shots_from_train`` on the train file (2 causal, 2 not;
  directed only; hash order); their ids (``shot_ids``, the same selection, checked against the pilot function's
  output) are in the manifest, and a shot id equal to a val item id is refused (``ShotFromVal``).
* **4-shot status: confirmatory.** The plan lists it as a Task 1.2 deliverable ("Zero-shot and 4-shot 1.7B with
  the `text-v2` text", Task 1.2), and H1 covers "**every** tier-1 LLM arm X of Stages 1–2". The pilot calls its
  4-shot arm exploratory ("``--shots 4`` (exploratory, Task 0.11's 4-shot arm) ... it is not what the deployed agent
  does", ``pilot/tier1_llm.py``); that label is the pilot's, and where the sources disagree the plan decides
  (``CONFIRMATORY_SOURCE``). Every Task 1.2 run is labelled confirmatory in its manifest; the disagreement is
  recorded there.
* **Predictions** in the harness schema: ``item_id``, ``model_id`` (the student repo), ``seed`` (0; greedy decoding
  has no seed), ``technique`` (``prompting-zeroshot`` | ``prompting-4shot`` | ``prompting-constrained``), ``tier``
  1, ``p_confirm/p_reject/p_defer`` (the normalised letter probabilities, ``Verdict.Actions`` form) with
  ``option_mass``, ``orientation`` (a distribution over ``from``, ``to``, ``unclear``) on undirected items, as
  ``tier1_llm.prediction`` writes them, minus the timing fields (``latency_ms``, ``prompt_tok_per_s``), which would
  break byte determinism; latency is P-03. Keys sorted.
* **No calibration here.** P-06 (Task 1.9) temperature-scales every tier-1 model on val; these are raw
  probabilities.

Tier 2 (``--tier 2``)
---------------------
``rollout.run_tier2``: di-agent's tool loop (``tier2_llm.run_episode``) against one ``labelgen tools -snapshot
<snapshots>/<snapshot_id>.json -registry <registry> -transcript <file>`` process per episode, the tools of
``labelgen tools -schemas`` (names checked against STUDY.lock), prompts ``tier2_llm.task_prompts`` with the ``cite``
variant (review: ``reasonSystem`` + the citation addendum; Explain: the filled explain-v2 prompt + the value
addendum, ``--explain-prompt``), all through ``rollout.tier2_prompt``. The policy is ``GreedyPolicy``, an
``rollout.HfPolicy`` whose next token is the argmax (temperature 0) instead of a sample, with HfPolicy's stop tokens.
Its ``generate`` mirrors ``HfPolicy.generate``'s KV-cached loop line for line with ``argmax`` in place of
``torch.multinomial``: rollout's loop always samples (it refuses temperature 0 and has no greedy switch), and
rollout is read-only for this task; a test checks the greedy sequence against an uncached step-by-step argmax.
The gate is the pinned release: ``rollout.labelgen_info`` + ``require_pinned`` refuse a labelgen that is not a clean
build of STUDY.lock's ``di_agent_commit`` before any model work (tests only: the injected ``allow_unpinned_gate``,
recorded as ``gate_pinned: false``; there is no flag), and ``verify_labelgen`` re-hashes it and re-reads its schemas
after the last episode and again after the harness CLI has scored the written predictions. The snapshots the tasks
reference are hashed with ``gold.snapshots_digest`` (the D-19(i) build's provenance record) before the first episode
and re-hashed after the last; a change refuses the run. A tool server that exits non-zero refuses the run (an infrastructure fault, not model
behaviour). Predictions: ``Episode.prediction`` (``answer``, ``transcript``) with ``technique`` ``prompting-cite``,
``budget_exhausted`` and ``episode_error``. The harness scores them with the gate (``--gate-bin``, ``--snapshots``).

Guards (both tiers; house style of ``train/classical.py``)
----------------------------------------------------------
* Paths: tier 1 reads ``<split>/tier1/train.jsonl`` and ``<split>/tier1/val.jsonl`` only, tier 2
  ``<split>/tier2/val.jsonl`` only (file name = role, parent directory = tier); a test, held-out or real path
  (``track.is_heldout_path``, ``harness.is_real_file``) is refused before it is opened. ``--snapshots`` and
  ``--explain-prompt`` pass ``config.check_input_path``.
* Records: the pilot's ``common.check_record`` (training families only, no ``source: real``), the harness's
  ``is_real_record``; tier 1: text-v2 rendering, not tier-0 settled, not composition, a tier-1 review record; tier 2:
  a tier-2 review or Explain record. Tier 1: train and val scenario-disjoint.
* All or nothing: every prediction, the in-memory harness evaluation (``H.evaluate``, scored count = val count) and
  every manifest are computed before the first directory is made; a refusal is ``Refused`` (CLI exit 2, a message,
  nothing written); a failure while writing removes what this invocation wrote. An existing run directory or index
  is refused before any model work.
* Outputs: ``<out>/<run_id>/{predictions.jsonl, summary.json, manifest.json}`` per (tier, variant), run id
  ``<technique>-tier<tier>-<student>-seed0``; ``summary.json`` is the harness CLI run in-process on the written
  predictions, bound to the manifest with ``track.bind_summary``; the manifest (``track.create_manifest``) carries
  ``prompt_sha256`` (plan Task 0.12): the sha256 of a canonical JSON (sorted keys, no whitespace) of everything the
  run sends besides the record's own text -- tier 1 (``tier1_prompt_text``): the system prompt, the
  ``letter_prompt`` layout rendered with placeholders, the action and orientation questions and option texts, the
  shots (4-shot) and the decoding rule (letter probabilities or the constraint); tier 2 (``tier2_prompt_text``):
  the review and Explain system prompts as ``tier2_llm.task_prompts`` builds them (``cite``), the "No more tool
  calls" turn, the tool budgets and the tool-schema JSON offered per registry. Also the datasets hashed from the
  bytes this run parsed, the chat-template flags, decoding, device and versions. ``confirmatory`` is true only for
  the pinned default student loaded by the runner; with an injected model (tests) it is false, and the
  student checkpoint id is the model's ``config._name_or_path`` (or null) with a null revision. ``<out>/prompting-tier<tier>-<student>.json`` indexes the
  invocation.

Held-out mode (P-07b, ``run_heldout``; ``--validation-run`` ``--analysis-manifest`` ``--heldout`` ``--heldout-split``)
---------------------------------------------------------------------------------------------------------------
Scores one frozen held-out file with a selected Task 1.2 validation run's configuration for the analysis run: guards
and output shape in ``train/heldout.py``; variant, shots (re-selected from the recorded train file), decoding, chat
template, student and prompt come from the validation run and a differing value is refused. Tier-1 runs record
``reading: "first-token"`` (``READING``), which the analysis run requires of a tier-1 LLM.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import rollout as RO  # noqa: E402  (puts train/, pilot/ and eval/ on sys.path)
import common  # noqa: E402  (pilot)
import gold  # noqa: E402  (snapshots_digest, as the D-19(i) build records it)
import gate as G  # noqa: E402  (eval)
import harness as H  # noqa: E402
import heldout as HO  # noqa: E402  (P-07b held-out mode, shared with score_checkpoint.py and classical.py)
import loop as L  # noqa: E402
import metrics as M  # noqa: E402
import prompts as P  # noqa: E402
import reward as RW  # noqa: E402
import sft  # noqa: E402
import tier1_llm as T1  # noqa: E402  (pilot)
import tier2_llm as T2  # noqa: E402  (pilot)
from config import DEVICES, STUDENT_KEYS, T, check_input_path, resolve_device, resolve_student  # noqa: E402

STUDY = RO.STUDY
TASK = "1.2"
TOP_LOGPROBS = 10  # logprobs.go / tier1_llm: top_logprobs 10
SEED = 0  # greedy decoding: no randomness; the prediction's seed
DEFAULT_STUDENT = "student_1_7b"  # plan: "Stage-1 size: 1.7B for every LLM technique"
TIER2_MAX_NEW_TOKENS = 1024  # config.GRPO_DEFAULTS' per-turn cap; not fixed by the plan
TEMPLATE_KWARGS = dict(RO.THINKING_OFF)  # {"enable_thinking": False}
VARIANTS = ("zeroshot", "4shot", "constrained")
TECHNIQUE = {"zeroshot": "prompting-zeroshot", "4shot": "prompting-4shot", "constrained": "prompting-constrained"}
TIER2_VARIANT = RO.VARIANT  # "cite"
TIER2_TECHNIQUE = "prompting-" + TIER2_VARIANT
N_SHOTS = 4
# the most options any decider question has: the action question's three, the orientation question's three
N_LETTERS = max(len(P.ACTION_OPTIONS), len(P.orientation_options("a", "b")))
CONFIRMATORY_SOURCE = (
    "plan Task 1.2: \"Zero-shot and 4-shot 1.7B with the `text-v2` text; decision-letter probabilities as in "
    "`logprobs.go`\"; H1: \"For **every** tier-1 LLM arm X of Stages 1-2\". The pilot's \"--shots 4 (exploratory, "
    "Task 0.11's 4-shot arm)\" (pilot/tier1_llm.py) labels the pilot run; the sources disagree and the plan decides")
CALIBRATION = "none: raw letter probabilities; P-06 (Task 1.9) temperature-scales every tier-1 model on val"
LETTER_RULE = ("tier1_llm.letter_probs on the top-10 next tokens of log_softmax(last-position logits, fp32), each "
               "decoded alone; trimmed of ' ).:\\n\\t', upper-cased, a single option letter adds exp(logprob); "
               "probabilities normalised over the letters, option mass = their sum; undirected: orientation call, "
               "option mass = min of the two")
CONSTRAINED_RULE = ("next token restricted to the question's option-letter token ids: log_softmax over those logits "
                    "only, read by tier1_llm.letter_probs (option mass 1 by construction)")
SEED_DEPENDENCE = "none: greedy decoding (temperature 0); seed is a recorded parameter (0)"
READING = "first-token"  # the letter is read at the first generated position (eval/analysis_run's tier-1 identity)


class Refused(RuntimeError):
    """The runner will not run on these inputs."""


class LetterTokenError(Refused):
    """An option letter that is not one token of the tokenizer: the decision grammar cannot be applied."""


class ShotFromVal(Refused):
    """A 4-shot example whose id is a val item's."""


# --- inputs ---------------------------------------------------------------------------

def check_path(path: str, role: str, tier: int) -> None:
    """``path`` is ``<split>/tier<tier>/<role>.jsonl`` and no test, held-out or real path."""
    if T.is_heldout_path(path) or H.is_real_file(path):
        raise Refused(f"{role} file {path} is a test, held-out or real path; Task 1.2 reads train and val only "
                      "(test is scored in the analysis run, P-07)")
    p = Path(path)
    for q in (p, p.resolve()):
        if q.name != f"{role}.jsonl" or q.parent.name != f"tier{tier}":
            raise Refused(f"{role} file {path} is not <split>/tier{tier}/{role}.jsonl (gen/split.py and "
                          "gen/tier2_tasks.py naming); a renamed or swapped file is refused")


def _common_checks(rec: dict, where: str) -> None:
    try:
        common.check_record(rec, where.rsplit(":", 1)[0])
    except common.HeldOutRefused as e:
        raise Refused(f"{where}: {e}") from e
    if H.is_real_record(rec):
        raise Refused(f"{where}: record {rec.get('id')!r} is a real-set record; refused")


def check_tier1_eligible(rec: dict, where: str) -> None:
    """A scorable tier-1 review item rendered as the decider receives it."""
    _common_checks(rec, where)
    rid = rec.get("id")
    if rec.get("tier", 1) != 1 or rec.get("task", "review") != "review":
        raise Refused(f"{where}: record {rid!r} is not a tier-1 review record "
                      f"(tier {rec.get('tier')!r}, task {rec.get('task')!r})")
    if rec.get("renderer") != sft.RENDERER or not isinstance(rec.get("rendering"), str) or not rec["rendering"]:
        raise Refused(f"{where}: record {rid!r} has no {sft.RENDERER} rendering (renderer {rec.get('renderer')!r})")
    try:
        settled = H._tier0(rec)
        label = M.candidate_label(rec["label"], rec.get("label_reverse"), bool(rec["undirected"]))
    except (KeyError, ValueError, H.DataError) as e:
        raise Refused(f"{where}: record {rid!r} is not a labelled tier-1 record: {e}") from e
    if settled is not None:
        raise Refused(f"{where}: record {rid!r} was settled by tier 0 ({settled}); not a tier-1 item")
    if label == M.COMPOSITION:
        raise Refused(f"{where}: record {rid!r} is a composition candidate (settled by tier 0)")


def check_tier2_eligible(rec: dict, where: str) -> None:
    _common_checks(rec, where)
    if not RW._is_tier2_record(rec):
        raise Refused(f"{where}: record {rec.get('id')!r} is not a tier-2 review or Explain task record")


def load_file(path: str, role: str, tier: int) -> tuple[list[dict], str]:
    """Records and the sha256 of the bytes parsed. Path guard first, then every record."""
    check_path(path, role, tier)
    data = Path(path).read_bytes()
    check = check_tier1_eligible if tier == 1 else check_tier2_eligible
    recs = []
    for n, line in enumerate(data.decode("utf-8").splitlines(), 1):
        if not line.strip():
            continue
        rec = json.loads(line)
        check(rec, f"{path}:{n}")
        recs.append(rec)
    if not recs:
        raise Refused(f"{role} file {path} holds no records")
    return recs, hashlib.sha256(data).hexdigest()


# --- shots ----------------------------------------------------------------------------

def shot_ids(train: list[dict], n: int = N_SHOTS) -> list[str]:
    """The ids of ``tier1_llm.shots_from_train(train, n)``'s items, in its order (same selection)."""
    rs = sorted([r for r in train if not r["undirected"]], key=lambda r: hashlib.sha256(r["id"].encode()).hexdigest())
    pos = [r for r in rs if common.is_causal(r)][: n // 2]
    neg = [r for r in rs if not common.is_causal(r)][: n - n // 2]
    return [x["id"] for pair in zip(pos, neg) for x in pair]


def select_shots(train: list[dict], val: list[dict]) -> tuple[list[tuple[str, str]], list[str]]:
    """(the pilot's shots, their train ids); refused unless there are exactly four, the ids reproduce the pilot's
    messages, and no id is a val item's."""
    shots = T1.shots_from_train(train, N_SHOTS)
    ids = shot_ids(train, N_SHOTS)
    by_id = {r["id"]: r for r in train}
    again = [(P.letter_prompt(by_id[i]["rendering"], P.ACTION_QUESTION, P.ACTION_OPTIONS),
              P.LETTERS[0] if common.is_causal(by_id[i]) else P.LETTERS[1]) for i in ids]
    if again != shots:
        raise Refused("shot_ids no longer reproduces tier1_llm.shots_from_train; the recorded ids would not be the "
                      "shots used")
    if len(shots) != N_SHOTS:
        raise Refused(f"train holds {len(shots)} usable shots (directed, 2 causal + 2 not); 4-shot needs {N_SHOTS}")
    val_ids = {r["id"] for r in val}
    clash = [i for i in ids if i in val_ids]
    if clash:
        raise ShotFromVal(f"4-shot example(s) {clash} are val item ids; shots come from train only")
    return shots, ids


# --- the local model ------------------------------------------------------------------

def letter_token_ids(tokenizer, n: int = N_LETTERS) -> list[int]:
    """The token id of each of the first ``n`` option letters, encoded alone; refused unless each letter is exactly
    one token that decodes back to the letter."""
    out = []
    for letter in P.LETTERS[:n]:
        ids = list(tokenizer(letter, add_special_tokens=False)["input_ids"])
        if len(ids) != 1:
            raise LetterTokenError(f"option letter {letter!r} is {len(ids)} tokens {ids} for this tokenizer; the "
                                   "constrained variant needs each letter to be one token")
        if tokenizer.decode(ids, skip_special_tokens=False) != letter:
            raise LetterTokenError(f"option letter {letter!r}: token {ids[0]} decodes to "
                                   f"{tokenizer.decode(ids, skip_special_tokens=False)!r}")
        out.append(ids[0])
    if len(set(out)) != len(out):
        raise LetterTokenError(f"option letters share token ids {out}")
    return out


class LocalModel:
    """The student's next-token distribution after the chat-template rendering of a conversation, and an
    OpenAI-shaped ``post`` for ``tier1_llm.LogprobsBackend`` (module docstring)."""

    def __init__(self, model, tokenizer, top_logprobs: int = TOP_LOGPROBS):
        self.model, self.tokenizer, self.top = model, tokenizer, top_logprobs

    def next_logprobs(self, messages):
        """(log_softmax of the last position's logits as fp32 on the CPU, prompt token count)."""
        torch = L.torch
        ids = RO.context_ids(self.tokenizer, messages)  # thinking off, generation prompt
        device = next(self.model.parameters()).device
        self.model.eval()
        with torch.no_grad():
            logits = self.model(input_ids=torch.tensor([ids], device=device)).logits[0, -1].float()
        return torch.log_softmax(logits, dim=-1).cpu(), len(ids)

    def top_tokens(self, logp) -> list[dict]:
        """The ``top_logprobs`` most probable next tokens, ties to the lower id, each decoded alone."""
        torch = L.torch
        kth = float(torch.topk(logp, self.top).values[-1])
        cand = torch.nonzero(logp >= kth).flatten().tolist()  # the top k and every token tied with the k-th
        val = dict(zip(cand, logp[cand].tolist()))
        order = sorted(cand, key=lambda i: (-val[i], i))[: self.top]
        return [{"token": self.tokenizer.decode([i], skip_special_tokens=False), "logprob": float(logp[i])}
                for i in order]

    def post(self, path: str, body: dict) -> dict:
        """What /v1/chat/completions answers to ``LogprobsBackend.ask``'s request (max_tokens 1, temperature 0,
        top_logprobs), computed from the local model. Anything else is refused."""
        if path != "/v1/chat/completions" or body.get("max_tokens") != 1 or body.get("temperature") != 0:
            raise Refused(f"local post: unexpected request {path} {sorted(body)}")
        if body.get("reasoning_effort") != "none":
            raise Refused("local post: the decision tier runs with reasoning_effort none (thinking off)")
        if body.get("top_logprobs") != self.top:
            raise Refused(f"local post: top_logprobs {body.get('top_logprobs')} != {self.top}")
        logp, n = self.next_logprobs(body["messages"])
        top = self.top_tokens(logp)
        return {"choices": [{"message": {"role": "assistant", "content": top[0]["token"]},
                             "logprobs": {"content": [{"token": top[0]["token"], "logprob": top[0]["logprob"],
                                                       "top_logprobs": top}]}}],
                "usage": {"prompt_tokens": n, "completion_tokens": 1}}


class ConstrainedBackend(T1.LogprobsBackend):
    """``LogprobsBackend`` with the next token restricted to the question's option letters (module docstring)."""
    name = "constrained"

    def __init__(self, local: LocalModel, model_id: str, letter_ids: list[int], shots=None):
        super().__init__(model_id, post=local.post, keep_alive=None, shots=shots, top_logprobs=local.top)
        self.local, self.letter_ids = local, list(letter_ids)

    def ask(self, state: str, question: str, opts) -> dict:
        torch = L.torch
        n_opts = len(opts)
        if n_opts > len(self.letter_ids):
            raise LetterTokenError(f"{n_opts} options but only {len(self.letter_ids)} letter tokens")
        t = time.perf_counter()
        logp, n = self.local.next_logprobs(self._messages(P.letter_prompt(state, question, opts)))
        sub = logp[self.letter_ids[:n_opts]]
        sub = torch.log_softmax(sub, dim=-1)
        top = [{"token": P.LETTERS[i], "logprob": float(sub[i])} for i in range(n_opts)]
        raw, mass = T1.letter_probs(top, n_opts)
        probs = {k: (raw[i] / mass if mass else 0.0) for i, (k, _) in enumerate(opts)}
        best = max(range(n_opts), key=lambda i: (raw[i], -i))
        return {"probs": probs, "mass": mass, "seconds": time.perf_counter() - t, "answered": P.LETTERS[best],
                "prompt_tokens": n, "completion_tokens": 1}


class GreedyPolicy(RO.HfPolicy):
    """``rollout.HfPolicy`` with the argmax as the next token (temperature 0): same stop tokens, same KV-cached
    loop, the seed unused. ``last_logprobs`` are of the raw logits."""

    def __init__(self, model, tokenizer, max_new_tokens: int):
        super().__init__(model, tokenizer, temperature=1.0, max_new_tokens=max_new_tokens)
        self.temperature = 0.0

    def generate(self, context_ids, seed: int) -> tuple[list, str]:
        torch = L.torch
        model = self.model
        device = next(model.parameters()).device
        was_training = model.training
        model.eval()
        new: list[int] = []
        lps: list[float] = []
        try:
            with torch.no_grad():
                out = model(input_ids=torch.tensor([list(context_ids)], device=device), use_cache=True)
                for _ in range(self.max_new_tokens):
                    logp = torch.log_softmax(out.logits[0, -1].float(), dim=-1)
                    t = int(torch.argmax(logp))
                    new.append(t)
                    lps.append(float(logp[t]))
                    if t in self.stop:
                        break
                    out = model(input_ids=torch.tensor([[t]], device=device), cache=out.cache, use_cache=True)
        finally:
            model.train(was_training)
        body = new[:-1] if new and new[-1] in self.stop else new
        self.last_logprobs = tuple(lps)
        return new, self.tokenizer.decode(body, skip_special_tokens=False)


def load_student(student: str, device: str):
    """The pinned student and tokenizer at their exact revision, on ``device`` in ``loop.model_dtype``."""
    L.require_torch()
    from transformers import AutoModelForCausalLM, AutoTokenizer
    pin = resolve_student(student)
    tok = AutoTokenizer.from_pretrained(pin.repo, revision=pin.revision)
    model = AutoModelForCausalLM.from_pretrained(pin.repo, revision=pin.revision, dtype=L.model_dtype(device))
    return L.place(model, device), tok


def resolve_run_device(requested: str, model=None) -> str:
    """``config.resolve_device``; with an injected model under ``auto``, the device it sits on (not moved)."""
    resolved = resolve_device(requested)
    if model is not None and requested == "auto":
        p = next(iter(model.parameters()), None)
        return resolved if p is None else p.device.type
    return resolved


# --- outputs --------------------------------------------------------------------------

TIMING_FIELDS = ("latency_ms", "prompt_tok_per_s")


def tier1_prediction(rec: dict, model_id: str, technique: str, decided: dict) -> dict:
    p = T1.prediction(rec, model_id, technique, decided)
    for k in TIMING_FIELDS:
        p.pop(k, None)
    return p


def predictions_bytes(preds: list[dict]) -> bytes:
    return "".join(json.dumps(p, sort_keys=True) + "\n" for p in preds).encode("utf-8")


def check_scored(summary: dict, n: int, what: str) -> dict:
    groups = summary.get("groups") or []
    if len(groups) != 1 or groups[0].get("n") != n:
        raise Refused(f"{what}: the harness scored {[g.get('n') for g in groups]} item(s), expected one group of "
                      f"the {n} val items")
    return groups[0]


def harness_argv(datasets: list[str], predictions: Path, summary: Path, extra: list[str]) -> list[str]:
    argv = []
    for d in datasets:
        argv += ["--dataset", d]
    return argv + ["--predictions", str(predictions), "--out", str(summary), *extra]


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def versions() -> dict:
    v = {"python": platform.python_version()}
    for mod in ("torch", "transformers", "tokenizers"):
        try:
            v[mod] = __import__(mod).__version__
        except ImportError:
            v[mod] = None
    return v


def template_record(tokenizer, tools: bool) -> dict:
    tpl = getattr(tokenizer, "chat_template", None)
    if not isinstance(tpl, str):
        tpl = json.dumps(tpl, sort_keys=True)
    return {"kwargs": dict(TEMPLATE_KWARGS), "add_generation_prompt": True, "tools_offered": tools,
            "chat_template_sha256": hashlib.sha256(tpl.encode("utf-8")).hexdigest()}


def canonical(obj) -> str:
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def tier1_prompt_text(variant: str, shots) -> str:
    """What ``prompt_sha256`` hashes at tier 1: a canonical JSON of everything sent besides the record's rendering
    (module docstring)."""
    layout_opts = [(f"<option {i}>", f"<option {i} text>") for i in range(N_LETTERS)]
    return canonical({
        "prompt": P.DECIDE_PROMPT + "/" + sft.RENDERER, "system": P.LOGPROBS_SYSTEM,
        "letter_prompt_layout": P.letter_prompt("<rendering>", "<question>", layout_opts),
        "action_question": P.ACTION_QUESTION, "action_options": [list(o) for o in P.ACTION_OPTIONS],
        "orientation_question": P.ORIENTATION_QUESTION,
        "orientation_options": [list(o) for o in P.orientation_options("<from>", "<to>")],
        "shots": [list(s) for s in shots] if shots else [],
        "decoding": CONSTRAINED_RULE if variant == "constrained" else LETTER_RULE})


def tier2_prompt_text(explain: Optional[str], labelgen: str, registries) -> str:
    """What ``prompt_sha256`` hashes at tier 2: the cite review and Explain system prompts as
    ``tier2_llm.task_prompts`` builds them, the budget turn, the budgets and the tool schemas offered."""
    review = T2.task_prompts({"task": "review", "rendering": ""}, TIER2_VARIANT, explain or "")[0]
    expl = T2.task_prompts({"task": "explain", "question": ""}, TIER2_VARIANT, explain)[0] if explain else None
    return canonical({
        "prompt": P.REASON_PROMPT + "/" + sft.RENDERER, "variant": TIER2_VARIANT, "review_system": review,
        "explain_system": expl, "no_more_calls": P.NO_MORE_CALLS,
        "budgets": {"review": P.REASON_MAX_CALLS, "explain": P.EXPLAIN_MAX_CALLS},
        "tools": {r: list(RO.offered_tools(labelgen, r)) for r in registries}})


def check_snapshots(snapshots: str, tasks: list[dict], before: dict) -> None:
    now = gold.snapshots_digest(snapshots, [t["snapshot_id"] for t in tasks])
    if now["snapshots_sha256"] != before["snapshots_sha256"]:
        raise Refused(f"the snapshots under {snapshots} changed during the run ({before['snapshots_sha256']} -> "
                      f"{now['snapshots_sha256']}); the episodes and the gate must read the bytes recorded")


def tier2_setup(tasks: list[dict], snapshots: str, labelgen: str, explain_prompt: Optional[str],
                allow_unpinned_gate: bool):
    """The tier-2 inputs besides the tasks, checked before any model work: (explain prompt text or None, the
    labelgen realpath, its ``labelgen_info``, gate_pinned, the episode prompts, the registries they use)."""
    check_input_path(snapshots, "the snapshots directory", is_dir=True)
    explain = None
    if explain_prompt:
        check_input_path(explain_prompt, "the explain prompt")
        explain = Path(explain_prompt).read_text(encoding="utf-8")
    labelgen = os.path.realpath(labelgen)
    lg = RO.labelgen_info(labelgen)
    gate_pinned = RO.require_pinned(lg, allow_unpinned_gate)  # before any model work
    prompts = [RO.tier2_prompt(r, explain, labelgen, snapshots) for r in tasks]
    registries = sorted({p.registry for p in prompts})
    return explain, labelgen, lg, gate_pinned, prompts, registries


def tier2_predictions(policy, tokenizer, prompts, labelgen: str, model_id: str, technique: str,
                      seed: int = SEED) -> list[dict]:
    """One greedy episode per prompt (``rollout.run_tier2``), as harness predictions."""
    preds = []
    for p in prompts:
        ep = RO.run_tier2(policy, tokenizer, p, labelgen, seed)
        pred = ep.prediction(model_id, seed)
        pred.update(technique=technique, budget_exhausted=ep.budget_exhausted, episode_error=ep.error)
        preds.append(pred)
    return preds


def index_name(tier: int, student: str) -> str:
    return f"prompting-tier{tier}-{student}.json"


def run_id_for(technique: str, tier: int, student: str) -> str:
    return f"{technique}-tier{tier}-{student}-seed{SEED}"


def _preflight_out(out: Path, run_ids: list[str], tier: int, student: str) -> None:
    idx = out / index_name(tier, student)
    if idx.exists():
        raise Refused(f"{idx} exists; choose another --out")
    for rid in run_ids:
        if (out / rid).exists():
            raise Refused(f"{out / rid} exists; choose another --out")


# --- runs -----------------------------------------------------------------------------

def run_tier1(train_path: str, val_path: str, out_dir: str, variants=VARIANTS, *, student: str = DEFAULT_STUDENT,
              device: str = "auto", model=None, tokenizer=None, repo_dir=STUDY.parent) -> dict:
    """Task 1.2 tier 1. ``model``/``tokenizer`` are injected by tests (otherwise the pinned student is loaded)."""
    return _guarded(lambda: _run_tier1(train_path, val_path, out_dir, tuple(variants), student, device, model,
                                       tokenizer, repo_dir))


def run_tier2(tasks_path: str, snapshots: str, labelgen: str, explain_prompt: Optional[str], out_dir: str, *,
              student: str = DEFAULT_STUDENT, device: str = "auto", max_new_tokens: int = TIER2_MAX_NEW_TOKENS,
              model=None, tokenizer=None, repo_dir=STUDY.parent, allow_unpinned_gate: bool = False) -> dict:
    """Task 1.2 tier 2. ``allow_unpinned_gate`` is ``rollout.require_pinned``'s test-only escape hatch (an injected
    argument, never a flag; recorded as ``gate_pinned: false``)."""
    return _guarded(lambda: _run_tier2(tasks_path, snapshots, labelgen, explain_prompt, out_dir, student, device,
                                       max_new_tokens, model, tokenizer, repo_dir, allow_unpinned_gate))


def _guarded(fn) -> dict:
    try:
        return fn()
    except Refused:
        raise
    except HO.HeldoutRefused as e:
        raise Refused(f"held-out mode: {e}") from e
    except (ValueError, T.TrackingError, H.DataError, H.HeldOutError, common.HeldOutRefused, G.GateUnavailable,
            G.GateError, RO.ToolServerError, OSError, subprocess.CalledProcessError) as e:
        raise Refused(f"{type(e).__name__}: {e}") from e


def _check_common_args(student: str, device: str) -> None:
    if student not in STUDENT_KEYS:
        raise Refused(f"unknown student {student!r}; expected one of {STUDENT_KEYS}")
    if device not in DEVICES:
        raise Refused(f"device must be one of {DEVICES}, got {device!r}")


def identity(student: str, model, injected: bool) -> dict:
    """model_id, student checkpoint id and revision, and confirmatory: the pin for the runner-loaded student; for an
    injected model its ``config._name_or_path`` (or null), no revision, never confirmatory."""
    if not injected:
        pin = resolve_student(student)
        return {"model_id": pin.repo, "checkpoint_id": pin.repo, "revision": pin.revision,
                "confirmatory": student == DEFAULT_STUDENT}
    name = getattr(getattr(model, "config", None), "_name_or_path", None) or None
    return {"model_id": f"injected:{name or 'model'}", "checkpoint_id": name, "revision": None, "confirmatory": False}


def _model(student: str, device: str, model, tokenizer):
    """(model, tokenizer, resolved device, injected?)."""
    if (model is None) != (tokenizer is None):
        raise Refused("inject both a model and a tokenizer, or neither")
    injected = model is not None
    resolved = resolve_run_device(device, model)
    if not injected:
        model, tokenizer = load_student(student, resolved)
    elif device != "auto":
        model = L.place(model, resolved)
    return model, tokenizer, resolved, injected


def _run_tier1(train_path, val_path, out_dir, variants, student, device, model, tokenizer, repo_dir) -> dict:
    _check_common_args(student, device)
    bad = [v for v in variants if v not in VARIANTS]
    if bad or not variants or len(set(variants)) != len(variants):
        raise Refused(f"variant list {list(variants)} is not a subset of {VARIANTS}")
    train, train_sha = load_file(train_path, "train", 1)
    val, val_sha = load_file(val_path, "val", 1)
    if os.path.samefile(train_path, val_path):  # a hard link of one under the other's name (names are checked above)
        raise Refused("train and val are the same file (a hard link); the split must be two files")
    shots = ids = None
    if "4shot" in variants:
        shots, ids = select_shots(train, val)
    shared = {r["scenario"] for r in train} & {r["scenario"] for r in val}
    if shared:
        raise Refused(f"train and val share scenario(s) {sorted(shared)[:3]}; the split must be scenario-disjoint")
    read_hashes = {str(Path(train_path).resolve()): train_sha, str(Path(val_path).resolve()): val_sha}
    out = Path(out_dir)
    techs = {v: TECHNIQUE[v] for v in variants}
    _preflight_out(out, [run_id_for(t, 1, student) for t in techs.values()], 1, student)
    resolve_student(student)

    # ---- phase 1: everything in memory ----
    model, tokenizer, resolved, injected = _model(student, device, model, tokenizer)
    ident = identity(student, model, injected)
    local = LocalModel(model, tokenizer)
    letter_ids = letter_token_ids(tokenizer) if "constrained" in variants else None
    ds = H.load_dataset([train_path, val_path])
    datasets = [train_path, val_path]
    plans = []
    for v in variants:
        tech = techs[v]
        started, t0 = _now(), time.perf_counter()
        sh = shots if v == "4shot" else None
        if v == "constrained":
            be = ConstrainedBackend(local, ident["model_id"], letter_ids)
        else:
            be = T1.LogprobsBackend(ident["model_id"], post=local.post, keep_alive=None, shots=sh,
                                    top_logprobs=TOP_LOGPROBS)
        preds = [tier1_prediction(r, ident["model_id"], tech, be.decide(r)) for r in val]
        seconds = time.perf_counter() - t0
        run_id = run_id_for(tech, 1, student)
        summary, _ = H.evaluate(ds, preds)
        check_scored(summary, len(val), run_id)
        cfg = {"task": TASK, "tier": 1, "variant": v, "technique": tech, "confirmatory": ident["confirmatory"],
               "confirmatory_source": CONFIRMATORY_SOURCE, "student": student,
               "renderer": sft.RENDERER, "prompt": P.DECIDE_PROMPT + "/" + sft.RENDERER,
               "decoding": {"greedy": True, "temperature": 0, "max_tokens": 1, "top_logprobs": TOP_LOGPROBS},
               "chat_template": template_record(tokenizer, False), "reading": READING,
               "letter_rule": CONSTRAINED_RULE if v == "constrained" else LETTER_RULE,
               "calibration": CALIBRATION, "seed_dependence": SEED_DEPENDENCE,
               "n_train": len(train), "n_val": len(val), "versions": versions(),
               "device": L.device_record(device, resolved, L.base_dtype(model)), "model_injected": injected}
        if v == "constrained":
            cfg["letter_token_ids"] = {P.LETTERS[i]: t for i, t in enumerate(letter_ids)}
        if v == "4shot":
            cfg["shots"] = {"n": N_SHOTS, "source": str(Path(train_path).resolve()), "ids": ids,
                            "rule": "tier1_llm.shots_from_train: directed train items, 2 causal + 2 not, sha256(id) "
                                    "order, alternating; the same four action-question turns (answers A/B) precede "
                                    "the orientation question of an undirected item too (the pilot's behaviour)"}
        plans.append(_plan(out, run_id, tech, 1, ident, cfg, preds, datasets, read_hashes, started, seconds, resolved,
                           tier1_prompt_text(v, sh), [], repo_dir, None))
    return _write(out, plans, {"task": TASK, "tier": 1, "student": student, "variants": list(variants),
                               "datasets": read_hashes, "runs": []}, index_name(1, student), len(val))



def _run_tier2(tasks_path, snapshots, labelgen, explain_prompt, out_dir, student, device, max_new_tokens, model,
               tokenizer, repo_dir, allow_unpinned_gate) -> dict:
    _check_common_args(student, device)
    if isinstance(max_new_tokens, bool) or not isinstance(max_new_tokens, int) or max_new_tokens < 1:
        raise Refused(f"max_new_tokens must be an integer >= 1, got {max_new_tokens!r}")
    tasks, tasks_sha = load_file(tasks_path, "val", 2)
    explain, labelgen, lg, gate_pinned, prompts, registries = tier2_setup(tasks, snapshots, labelgen, explain_prompt,
                                                                           allow_unpinned_gate)
    read_hashes = {str(Path(tasks_path).resolve()): tasks_sha}
    out = Path(out_dir)
    run_id = run_id_for(TIER2_TECHNIQUE, 2, student)
    _preflight_out(out, [run_id], 2, student)
    resolve_student(student)

    model, tokenizer, resolved, injected = _model(student, device, model, tokenizer)
    ident = identity(student, model, injected)
    snaps = gold.snapshots_digest(snapshots, [t["snapshot_id"] for t in tasks])  # before the first episode
    policy = GreedyPolicy(model, tokenizer, max_new_tokens)
    started, t0 = _now(), time.perf_counter()
    preds = tier2_predictions(policy, tokenizer, prompts, labelgen, ident["model_id"], TIER2_TECHNIQUE)
    seconds = time.perf_counter() - t0
    RO.verify_labelgen(lg, registries)  # the gate and tools used are the ones recorded, or the run fails
    check_snapshots(snapshots, tasks, snaps)
    ds = H.load_dataset([tasks_path])
    summary, _ = H.evaluate(ds, preds, G.LabelgenGate(labelgen), snapshots)
    check_scored(summary, len(tasks), run_id)
    cfg = {"task": TASK, "tier": 2, "variant": TIER2_VARIANT, "technique": TIER2_TECHNIQUE,
           "confirmatory": ident["confirmatory"], "confirmatory_source": "plan Task 1.2: \"Tier 2 with the "
           "snapshot tool server\"", "student": student,
           "prompts": "tier2_llm.task_prompts(cite) via rollout.tier2_prompt",
           "explain_prompt_sha256": hashlib.sha256(explain.encode("utf-8")).hexdigest() if explain else None,
           "decoding": {"greedy": True, "temperature": 0, "max_new_tokens": max_new_tokens},
           "chat_template": template_record(tokenizer, True), "tool_budget": {"review": P.REASON_MAX_CALLS,
                                                                              "explain": P.EXPLAIN_MAX_CALLS},
           "labelgen": lg, "gate_pinned": gate_pinned,
           "registries": {r: sorted(t["function"]["name"] for t in RO.offered_tools(labelgen, r)) for r in registries},
           "snapshots": str(Path(snapshots).resolve()), **snaps, "calibration": "none (tier 2 is scored by its gated answer)",
           "seed_dependence": SEED_DEPENDENCE, "n_tasks": len(tasks),
           "by_task": {k: sum(1 for t in tasks if t.get("task", "review") == k) for k in ("review", "explain")},
           "versions": versions(), "device": L.device_record(device, resolved, L.base_dtype(model)),
           "model_injected": injected}
    extra = ["--snapshots", snapshots, "--gate-bin", labelgen]

    def after_scoring():  # the gate that scored the written summary is the recorded one; the snapshots too
        RO.verify_labelgen(lg, registries)
        check_snapshots(snapshots, tasks, snaps)

    plans = [_plan(out, run_id, TIER2_TECHNIQUE, 2, ident, cfg, preds, [tasks_path], read_hashes, started, seconds,
                   resolved, tier2_prompt_text(explain, labelgen, registries), extra, repo_dir, after_scoring)]
    return _write(out, plans, {"task": TASK, "tier": 2, "student": student, "variants": [TIER2_VARIANT],
                               "datasets": read_hashes, "runs": []}, index_name(2, student), len(tasks))


def _plan(out, run_id, tech, tier, ident, cfg, preds, datasets, read_hashes, started, seconds, resolved, prompt_text,
          extra, repo_dir, after_scoring, seed: int = SEED) -> dict:
    pbytes = predictions_bytes(preds)
    rd = out / run_id
    pf, sf = rd / "predictions.jsonl", rd / "summary.json"
    cfg = {**cfg, "predictions_sha256": hashlib.sha256(pbytes).hexdigest(),
           "harness_command": ["python", "ladder-study/eval/harness.py", *harness_argv(datasets, pf, sf, extra)]}
    m = T.create_manifest(
        run_id=run_id, repo_dir=repo_dir, dataset_paths=datasets, config=cfg, seed=seed, technique=tech,
        tier=tier, model_id=ident["model_id"], student_checkpoint_id=ident["checkpoint_id"],
        student_checkpoint_revision=ident["revision"],
        wall_time_seconds=seconds, gpu_hours=seconds / 3600 if resolved == "cuda" else 0.0, started_at=started,
        ended_at=_now(), status="finished", prompt_text=prompt_text)
    for row in m["datasets"]:  # the hash of the bytes this run parsed
        if row["sha256"] != read_hashes[row["path"]]:
            raise Refused(f"{row['path']} changed while the run read it")
    T.validate_heldout(m)
    return {"run_id": run_id, "dir": rd, "manifest": m, "preds": pbytes, "datasets": datasets, "extra": extra,
            "technique": tech, "after_scoring": after_scoring}


def _write(out: Path, plans: list, index: dict, idx_name: str, n: int) -> dict:
    """Phase 2: write every run, run the harness CLI on it and bind its summary; on failure remove what this
    invocation wrote."""
    idx_path = out / idx_name
    made_out = not out.exists()
    made = []
    try:
        out.mkdir(parents=True, exist_ok=True)
        for pl in plans:
            rd = pl["dir"]
            rd.mkdir()
            made.append(rd)
            pf, sf = rd / "predictions.jsonl", rd / "summary.json"
            pf.write_bytes(pl["preds"])
            rc = H.main(harness_argv(pl["datasets"], pf, sf, pl["extra"]))
            if rc != 0:
                raise Refused(f"harness refused {pf} (exit {rc}); see its message above")
            if pl["after_scoring"] is not None:
                pl["after_scoring"]()
            summary = json.loads(sf.read_text(encoding="utf-8"))
            g = check_scored(summary, n, pl["run_id"])
            m = pl["manifest"]
            T.bind_summary(m, summary, pf)
            m["harness_summary"] = {"path": str(sf.resolve()), "sha256": hashlib.sha256(sf.read_bytes()).hexdigest()}
            T.write_manifest(rd / "manifest.json", m)
            row = {"run_id": pl["run_id"], "technique": pl["technique"], "dir": str(rd),
                   "confirmatory": m["config"]["confirmatory"]}
            if "tier1" in g:
                t1 = g["tier1"]
                row.update(val_macro_f1=t1.get("macro_f1"), val_brier=t1.get("brier"),
                           val_accuracy=t1.get("accuracy"), val_n_low_option_mass=t1.get("n_low_option_mass"),
                           val_n_wrong_orientation=t1.get("n_wrong_orientation"))
            for k in ("tier2_review", "tier2_explain", "tier2_pooled"):
                if k in g:
                    row["val_" + k] = {f: v for f, v in g[k].items()
                                       if f in ("n", "grounded_correct_rate", "gate_pass_rate", "decision_accuracy",
                                                "answer_accuracy", "rate")}
            index["runs"].append(row)
        fd, tmp = tempfile.mkstemp(prefix=".index-", dir=out)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(index, f, indent=1, sort_keys=True)
        os.replace(tmp, idx_path)
    except BaseException as e:
        for rd in made:
            shutil.rmtree(rd, ignore_errors=True)
        for leftover in out.glob(".index-*"):
            leftover.unlink(missing_ok=True)
        if made_out:
            shutil.rmtree(out, ignore_errors=True)
        if isinstance(e, (ValueError, T.TrackingError, OSError)):
            raise Refused(f"writing the runs failed, nothing kept: {type(e).__name__}: {e}") from e
        raise
    return index


# --- held-out mode (P-07b) -------------------------------------------------------------

# what a held-out manifest repeats from its validation run's config (heldout.py: the compared keys are checked first)
HELDOUT_INHERIT = ("technique", "tier", "variant", "reading", "decoding", "chat_template", "letter_rule", "renderer",
                   "prompt", "student", "shots", "letter_token_ids", "confirmatory_source", "seed_dependence", "prompts",
                   "explain_prompt_sha256", "tool_budget")


def run_heldout(validation_run: str, analysis_manifest: str, heldout_path: str, split: str, out_dir: str, *,
                device: str = "auto", real_candidates: Optional[str] = None, labelgen: Optional[str] = None,
                snapshots: Optional[str] = None, explain_prompt: Optional[str] = None, model=None, tokenizer=None,
                repo_dir=STUDY.parent, allow_unpinned_gate: bool = False) -> dict:
    """P-07b: score one frozen held-out file with the configuration of ``validation_run`` (a Task 1.2 run that is
    one of ``analysis_manifest``'s selected runs); ``train/heldout.py`` holds the guards and the output shape.
    Variant, shots, decoding, chat template, student, prompt (and at tier 2 the explain prompt, the tool budgets and
    registries, the per-turn token cap) come from the validation run; ``labelgen``/``snapshots``/``explain_prompt``
    are inputs whose sha256s must be the recorded ones."""
    return _guarded(lambda: _heldout(validation_run, analysis_manifest, heldout_path, split, out_dir, device,
                                     real_candidates, labelgen, snapshots, explain_prompt, model, tokenizer, repo_dir,
                                     allow_unpinned_gate))


def _heldout(validation_run, analysis_manifest, path, split, out_dir, device, real_candidates, labelgen, snapshots,
             explain_prompt, model, tokenizer, repo_dir, allow_unpinned_gate) -> dict:
    analysis = HO.load_analysis(analysis_manifest)
    val = HO.load_validation(validation_run, analysis)
    vm, vcfg = val["manifest"], val["config"]
    if vcfg.get("task") != TASK or vm["technique"] not in set(TECHNIQUE.values()) | {TIER2_TECHNIQUE}:
        raise Refused(f"held-out mode: validation run: {vm['run_id']!r} is not a train/prompting.py (Task 1.2) run "
                      f"(task {vcfg.get('task')!r}, technique {vm['technique']!r})")
    student = vcfg.get("student")
    _check_common_args(student, device)
    tier = int(vm["tier"])
    heldout = HO.load_heldout_file(path, split, tier, analysis, real_candidates)
    rd = HO.preflight(out_dir, val, split)
    started, t0 = _now(), time.perf_counter()
    if tier == 1:
        if labelgen or snapshots or explain_prompt:
            raise Refused("held-out mode: --labelgen, --snapshots and --explain-prompt are tier-2 arguments; the "
                          "validation run is tier 1")
        for r in heldout["records"]:
            if r.get("renderer") != sft.RENDERER or not isinstance(r.get("rendering"), str) or not r["rendering"]:
                raise Refused(f"held-out mode: held-out file: record {r.get('id')!r} has no {sft.RENDERER} rendering")
        variant = vcfg.get("variant")
        if variant not in VARIANTS:
            raise Refused(f"held-out mode: validation run: variant {variant!r} is not one of {VARIANTS}")
        shots = ids = None
        if variant == "4shot":
            src = (vcfg.get("shots") or {}).get("source")
            rows = {r["path"]: r["sha256"] for r in vm["datasets"]}
            if src not in rows:
                raise Refused(f"held-out mode: configuration: the validation run's shot source {src!r} is not one of "
                              "its datasets")
            train, train_sha = load_file(src, "train", 1)
            if train_sha != rows[src]:
                raise Refused(f"held-out mode: configuration: the shot source {src} changed since the validation run")
            shots, ids = select_shots(train, heldout["records"])
            if ids != (vcfg.get("shots") or {}).get("ids"):
                raise Refused("held-out mode: configuration: the 4 shots are not the validation run's")
        ptext = tier1_prompt_text(variant, shots)
        if hashlib.sha256(ptext.encode("utf-8")).hexdigest() != vm["prompt_sha256"]:
            raise Refused("held-out mode: configuration: the prompt this run would send hashes differently from the "
                          "validation run's prompt_sha256")
        model, tokenizer, resolved, injected = _model(student, device, model, tokenizer)
        ident = identity(student, model, injected)
        tech = vm["technique"]
        letter_ids = letter_token_ids(tokenizer) if variant == "constrained" else None
        if letter_ids is not None and vcfg.get("letter_token_ids") != {P.LETTERS[i]: t for i, t in enumerate(letter_ids)}:
            raise Refused("held-out mode: configuration: the option-letter token ids differ from the validation run's")
        mine = {"variant": variant, "reading": READING, "renderer": sft.RENDERER, "student": student,
                "prompt": P.DECIDE_PROMPT + "/" + sft.RENDERER, "chat_template": template_record(tokenizer, False),
                "decoding": {"greedy": True, "temperature": 0, "max_tokens": 1, "top_logprobs": TOP_LOGPROBS},
                "letter_rule": CONSTRAINED_RULE if variant == "constrained" else LETTER_RULE,
                "thinking": TEMPLATE_KWARGS["enable_thinking"]}
        HO.check_configuration(val, mine, {"model_id": ident["model_id"], "student_checkpoint_id": ident["checkpoint_id"],
                                           "student_checkpoint_revision": ident["revision"], "technique": tech,
                                           "seed": SEED, "tier": 1}, vm["prompt_sha256"])
        local = LocalModel(model, tokenizer)
        if variant == "constrained":
            be = ConstrainedBackend(local, ident["model_id"], letter_ids)
        else:
            be = T1.LogprobsBackend(ident["model_id"], post=local.post, keep_alive=None, shots=shots,
                                    top_logprobs=TOP_LOGPROBS)
        preds = [tier1_prediction(r, ident["model_id"], tech, be.decide(r)) for r in heldout["records"]]
        extra = {}
    else:
        if not (snapshots and labelgen):
            raise Refused("held-out mode: a tier-2 validation run needs --snapshots (the held-out set's) and --labelgen")
        trained_regs = sorted(vcfg.get("registries") or {})
        explain, labelgen, lg, gate_pinned, prompts, registries = tier2_setup(heldout["records"], snapshots, labelgen,
                                                                               explain_prompt, allow_unpinned_gate)
        esha = hashlib.sha256(explain.encode("utf-8")).hexdigest() if explain else None
        if esha != vcfg.get("explain_prompt_sha256"):
            raise Refused("held-out mode: configuration: --explain-prompt is not the validation run's explain prompt")
        if lg.get("sha256") != (vcfg.get("labelgen") or {}).get("sha256"):
            raise Refused("held-out mode: configuration: --labelgen is not the labelgen binary the validation run used")
        if not set(registries) <= set(trained_regs):
            raise Refused(f"held-out mode: configuration: registries {registries} not all offered in validation "
                          f"{trained_regs}")
        ptext = tier2_prompt_text(explain, labelgen, trained_regs)
        if hashlib.sha256(ptext.encode("utf-8")).hexdigest() != vm["prompt_sha256"]:
            raise Refused("held-out mode: configuration: the prompt this run would send hashes differently from the "
                          "validation run's prompt_sha256")
        max_new = (vcfg.get("decoding") or {}).get("max_new_tokens")
        if isinstance(max_new, bool) or not isinstance(max_new, int) or max_new < 1:
            raise Refused(f"held-out mode: validation run: decoding.max_new_tokens {max_new!r}")
        model, tokenizer, resolved, injected = _model(student, device, model, tokenizer)
        ident = identity(student, model, injected)
        tech = vm["technique"]
        mine = {"variant": TIER2_VARIANT, "student": student, "chat_template": template_record(tokenizer, True),
                "decoding": {"greedy": True, "temperature": 0, "max_new_tokens": max_new},
                "thinking": TEMPLATE_KWARGS["enable_thinking"]}
        HO.check_configuration(val, mine, {"model_id": ident["model_id"], "student_checkpoint_id": ident["checkpoint_id"],
                                           "student_checkpoint_revision": ident["revision"], "technique": tech,
                                           "seed": SEED, "tier": 2}, vm["prompt_sha256"])
        snaps = gold.snapshots_digest(snapshots, [t["snapshot_id"] for t in heldout["records"]])
        policy = GreedyPolicy(model, tokenizer, max_new)
        preds = tier2_predictions(policy, tokenizer, prompts, labelgen, ident["model_id"], tech)
        RO.verify_labelgen(lg, registries)
        check_snapshots(snapshots, heldout["records"], snaps)
        extra = {"labelgen": lg, "gate_pinned": gate_pinned, "registries_used": registries,
                 "snapshots": str(Path(snapshots).resolve()), **snaps}
    seconds = time.perf_counter() - t0
    HO.guard_predictions(heldout, preds)
    why = []
    if not ident["confirmatory"]:
        why.append("this run's model is not the runner-loaded pinned default student (injected or another size)")
    if vcfg.get("confirmatory") is not True:
        why.append(f"the validation run records confirmatory {vcfg.get('confirmatory')!r}")
    if tier == 2 and extra.get("gate_pinned") is not True:
        why.append("the tool server is not the pinned labelgen release")
    pbytes = predictions_bytes(preds)
    m = HO.build_manifest(val=val, analysis=analysis, heldout=heldout, preds_bytes=pbytes,
                          inherited={k: vcfg[k] for k in HELDOUT_INHERIT if k in vcfg}, confirmatory=not why,
                          not_confirmatory_because=why, prompt_text=ptext, repo_dir=repo_dir, started=started,
                          seconds=seconds, gpu_hours=seconds / 3600 if resolved == "cuda" else 0.0,
                          extra={**extra, "versions": versions(), "model_injected": injected,
                                 "device": L.device_record(device, resolved, L.base_dtype(model))})
    return HO.write(rd, pbytes, m)


def main(argv=None, **inject) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tier", type=int, choices=[1, 2], help="required except in held-out mode (taken from the run)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--split", help="tier 1: split directory holding tier1/train.jsonl and tier1/val.jsonl")
    ap.add_argument("--train", help="tier 1: <split>/tier1/train.jsonl (instead of --split)")
    ap.add_argument("--val", help="tier 1: <split>/tier1/val.jsonl (instead of --split)")
    ap.add_argument("--variants", default=",".join(VARIANTS), help=f"tier 1: comma-separated subset of {VARIANTS}")
    ap.add_argument("--tasks", help="tier 2: <split>/tier2/val.jsonl")
    ap.add_argument("--snapshots", help="tier 2: the snapshots directory")
    ap.add_argument("--labelgen", help="tier 2: labelgen built at STUDY.lock's di_agent_commit (tools + gate)")
    ap.add_argument("--explain-prompt", help="tier 2: the filled explain-v2 prompt (Explain tasks)")
    ap.add_argument("--max-new-tokens", type=int, default=TIER2_MAX_NEW_TOKENS, help="tier 2: per turn")
    ap.add_argument("--device", default="auto", choices=DEVICES)
    ap.add_argument("--student", default=DEFAULT_STUDENT, choices=STUDENT_KEYS,
                    help="the pinned student (default the plan's 1.7B; another size is not confirmatory)")
    ap.add_argument("--validation-run", help="held-out mode (P-07b): the selected Task 1.2 validation run directory")
    ap.add_argument("--analysis-manifest", help="held-out mode: the analysis run's manifest (selected_configs)")
    ap.add_argument("--heldout", help="held-out mode: the frozen held-out file to score")
    ap.add_argument("--heldout-split", choices=HO.SPLITS, help="held-out mode: which split --heldout is")
    ap.add_argument("--real-candidates", help="held-out mode, real tier 2: the frozen candidates.jsonl")
    a = ap.parse_args(argv)
    heldout_args = (a.validation_run, a.analysis_manifest, a.heldout, a.heldout_split, a.real_candidates)
    try:
        if any(heldout_args):
            if a.tier or a.split or a.train or a.val or a.tasks or a.student != DEFAULT_STUDENT \
                    or a.variants != ",".join(VARIANTS) or a.max_new_tokens != TIER2_MAX_NEW_TOKENS:
                ap.error("held-out mode takes its tier, variant, student, data and decoding from --validation-run; "
                         "give only --validation-run, --analysis-manifest, --heldout, --heldout-split, --out, --device "
                         "(tier 2: --snapshots, --labelgen, --explain-prompt; real tier 2: --real-candidates)")
            if not (a.validation_run and a.analysis_manifest and a.heldout and a.heldout_split):
                ap.error("held-out mode needs --validation-run, --analysis-manifest, --heldout and --heldout-split")
            index = run_heldout(a.validation_run, a.analysis_manifest, a.heldout, a.heldout_split, a.out,
                                device=a.device, real_candidates=a.real_candidates, labelgen=a.labelgen,
                                snapshots=a.snapshots, explain_prompt=a.explain_prompt, **inject)
        elif a.tier is None:
            ap.error("--tier is required (or held-out mode: --validation-run ...)")
        elif a.tier == 1:
            if a.tasks or a.snapshots or a.labelgen or a.explain_prompt:
                ap.error("--tasks, --snapshots, --labelgen and --explain-prompt are tier-2 arguments")
            if a.split and (a.train or a.val) or not a.split and not (a.train and a.val):
                ap.error("give --split, or both --train and --val")
            train = a.train or os.path.join(a.split, "tier1", "train.jsonl")
            val = a.val or os.path.join(a.split, "tier1", "val.jsonl")
            index = run_tier1(train, val, a.out, [v for v in a.variants.split(",") if v], student=a.student,
                              device=a.device, **inject)
        else:
            if a.split or a.train or a.val:
                ap.error("--split, --train and --val are tier-1 arguments; tier 2 takes --tasks")
            if not (a.tasks and a.snapshots and a.labelgen):
                ap.error("tier 2 needs --tasks, --snapshots and --labelgen")
            index = run_tier2(a.tasks, a.snapshots, a.labelgen, a.explain_prompt, a.out, student=a.student,
                              device=a.device, max_new_tokens=a.max_new_tokens, **inject)
    except Refused as e:
        print(f"prompting: {e}", file=sys.stderr)
        return 2
    print(json.dumps(index, indent=1, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
