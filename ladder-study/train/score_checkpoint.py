"""P-09: score a finished training run's checkpoint on val (both tiers), as P-06 and P-07 read a run.

    python ladder-study/train/score_checkpoint.py --run <training run dir> --val <split>/tier1/val.jsonl \
        --out <results/stage1/scored> [--device auto|cuda|mps|cpu] [--require-confirmatory]
    python ladder-study/train/score_checkpoint.py --run <training run dir> --tasks <split>/tier2/val.jsonl \
        --snapshots <dir> --labelgen <labelgen built at STUDY.lock's di_agent_commit> \
        [--explain-prompt <explain-v2 filled .md>] --out <...> [--device ...] [--max-new-tokens 1024]

Input: the output directory of one Stage-1 torch training run (``train/sft.py``, ``distill.py``, ``dpo.py``,
``grpo.py``: ``loop.run`` wrote ``manifest.json`` and the peft adapter in ``adapter/``). Output: the run's val
predictions at the run's tier in the harness schema, the harness summary, and a ``track`` manifest with
``config.calibration: "none"``, ``config.predictions_sha256`` and the summary bound (``track.bind_summary``) -- the
shape ``train/prompting.py`` and ``train/classical.py`` runs have, so ``eval/calibrate.py`` (P-06, tier 1) and P-07
accept it.

The training run is verified before any model work (``verify_training_run``, torch-free; the pattern of
``loop.check_warm_start``, which is not changed): its manifest is a valid ``track`` manifest with no held-out
dataset (``track.validate_heldout``); a torch run (an MLX run, ``train/mlx_sft.py``, is refused: its adapter is in
MLX's format, not peft's); one of ``config.TECHNIQUES``; ``status: finished``; read from the directory it was
written to (its ``run_dir``: a copied or moved run is refused, as a warm start refuses one); ``adapter/`` hashes
(``loop.adapter_sha256``) to ``training.adapter_sha256``; its ``config.student`` is a ``student_*`` key whose
STUDY.lock pin is exactly the manifest's ``student_checkpoint_id`` / ``student_checkpoint_revision`` (always
refused otherwise: the adapter would be applied to another base); a well-formed ``device`` record when there is
one (``loop.device_record_problem``); a ``prompt_sha256``. The adapter is re-hashed immediately before it is
loaded and again after the last item is scored.

The model is the pinned base (``prompting.load_student``: ``from_pretrained(repo, revision=<40-hex>)``) with the
adapter loaded non-trainable (``peft.PeftModel.from_pretrained(..., is_trainable=False)``, eval mode). Tests inject
the base model and tokenizer (then the run is never confirmatory and the identity is ``prompting.identity``'s
injected one).

Prompts: the trained model is scored as it was trained. Every Stage-1 technique builds its tier-1 training prompt
with ``sft.decide_messages`` (``sft.tier1_conversations``; ``distill.tier1_conversation``; ``dpo.py`` "msgs =
sft.decide_messages(rec, s["question"])"; ``grpo.py`` "prompt ``sft.decide_messages``"): system
``LOGPROBS_SYSTEM``, the record's text-v2 rendering + the lettered options, zero-shot -- exactly the messages
``tier1_llm.LogprobsBackend`` sends with no shots (``test_sft.test_prompts_equal_the_evaluation_prompts``). So
tier 1 is ``prompting``'s ``zeroshot`` path: ``LocalModel`` (top-10 letter probabilities, the pilot's rule),
``tier1_prediction``, undirected items' orientation call. Tier 2 is ``prompting``'s tier-2 path
(``tier2_setup``, ``GreedyPolicy``, ``tier2_predictions`` via ``rollout.run_tier2``: the ``cite`` review and
Explain prompts the rollouts, GRPO and the gold trajectories use). As a check, the sha256 of
``distill.prompt_text(tier, explain)`` -- what every technique's main records as its ``prompt_sha256`` -- must equal
the training manifest's: a different explain prompt, or a changed decider prompt, is refused. Greedy, thinking off
(``enable_thinking=False``), template flags and the template's sha256 recorded (``reading: "first-token"``).
At tier 2 the tool names per registry the training run recorded (``data.registries``) must equal those offered
here; the labelgen sha256 is compared and recorded. What is and is not compared is in ``config.sent_vs_trained``.

Tier-1 ``distill`` of variant ``reasoning`` (trained with thinking on): decision D-19(ii) (2026-12-28, verbatim)
"the reasoning-distilled tier-1 model is evaluated with thinking on, the letter read after the reasoning ends,
reported as its own condition". ``AfterReasoningBackend`` (``AFTER_REASONING_RULE``): thinking-on generation
prompt, greedy reasoning until ``</think>`` or ``--reasoning-cap`` tokens (default ``REASONING_CAP`` = 2048,
``REASONING_CAP_WHY``), then the same top-10 letter rule at the position after ``</think>`` and the chat template's
separator (``reader_setup``: the text the template renders between ``</think>`` and a final turn's content). No
``</think>`` within the cap: no letter mass, scored 0.5 by the harness's low-mass rule, counted in
``config.reasoning`` (``reasoning_counts``), which also counts calls whose reasoning ended but put no mass, or less
than MinOptionMass, on a letter at the decision position, with their top-1 tokens. The arm trains exactly that
shape: distill.py's tier-1 reasoning target is the reasoning, then the letter ``parse_letter`` reads from the
teacher's completion. Recorded as ``reading: "after-reasoning"`` with thinking on, the cap and the separator; the
technique stays ``distill-reasoning``. Confirmatory follows the normal rule (the decided reading). A tier-2
distill-reasoning run is scored thinking off and is not confirmatory (D-19(ii) decides tier 1 only).

Predictions: tier 1 as ``prompting``'s ``prompting-zeroshot`` records and tier 2 as its ``prompting-cite``
records, but ``technique`` = the arm (``arm_technique``: the training technique, ``sft`` | ``dpo`` | ``grpo``, and
for distillation ``distill-answer`` | ``distill-reasoning``, as ``loop.default_run_id`` names the arm, so the two
distillation arms never share a harness group) and ``seed`` = the training run's seed (the model seed, SCHEMA.md).
``model_id`` is the student repo (the injected identity in tests) + ``+<training run_id>@<adapter sha256[:12]>``,
so two checkpoints of one arm and seed never share a ``(model_id, technique, seed)`` group (and P-07 groups an
arm's seeds by technique, student and seed, not by model_id, which is per checkpoint) (the harness and
calibrate take any non-empty model_id; calibrate checks it equals the manifest's); ``config.checkpoint_id`` is
``<run_id>@<full adapter sha256>``. Run id ``<training run_id>-val``; outputs
``<out>/<run id>/{predictions.jsonl, summary.json, manifest.json}`` and the index ``<out>/score-<run id>.json``.

Manifest ``config``: everything ``prompting`` records for the variant, plus ``lineage``: the training run's run_id,
run_dir, manifest sha256 (of its bytes as read), technique, distill_variant, tier, seed, student, adapter_sha256,
gpu_hours, budget, device, git commit (and ``scoring_git_commit``, this run's; not required equal), datasets
(paths and sha256 from its manifest), prompt_sha256, teacher_version_id, ``warm_start`` record (or null), ``base``
record and ``generation`` (GRPO's ``max_new_tokens`` etc. when recorded). ``confirmatory`` and the reasons it is not.

``confirmatory`` (the training manifest does not record one; decided here, ``confirmatory_status``): true only when
all hold -- the training run loaded the pinned base itself (its manifest's ``base`` record, ``loop.base_record``,
says ``injected: false``; a missing record means not confirmatory) and this runner loaded the pin too (not
injected); the student is ``student_1_7b`` (plan: "Stage-1 size: 1.7B for every LLM technique"); the run did not
train on mps (an mps run is allowed and scored as a smoke run: its hours are not CSC GPU-hours,
``loop.MPS_BUDGET_NOTE``); ``git_dirty`` false; ``budget.overran`` false; a DPO/GRPO run records its warm start; the
training manifest lists no dataset changed since read; a tier-2 ``sft``/``grpo``/``dpo`` run records
``data.gate_pinned: true`` (missing = not pinned; DPO refuses tier-2 samples whose sampling record is not
``gate_pinned: true`` and records the field; distill has no gate step of its own and records none); a tier-1
``distill``-``reasoning`` run records ``data.tier1_reasoning_target: "letter"`` (``TIER1_REASONING_TARGET``: the
rule that built its target, distill.py; a run without it, or with another value, was not shown to train the shape
D-19(ii) reads); at tier 2 the scoring gate is the pinned release; not a tier-2 distill
run (either variant: the traces' ``gate_passed`` carries no labelgen provenance; the trace generator, T-04, must
record it); not a tier-2 distill-reasoning run (D-19(ii) is tier 1 only). A DPO/GRPO run's warm-start SFT parent is
read from its warm-start record's ``run_dir`` (``verify_warm_start_parent``: a valid finished ``sft`` manifest, read
from where it was written, whose ``run_id`` and ``training.adapter_sha256`` are the record's, with a well-formed
``device`` record when it has one, whose adapter hashes to the record's ``adapter_sha256``; refused otherwise) and must meet
the same record conditions (``provenance_reasons``: base not injected, clean tree, no overrun, not mps, no dataset
changed since read, tier-2 gate pinned); its status is in ``lineage.warm_start_parent``. The
verification above is a precondition (a failure refuses the run). ``--require-confirmatory`` refuses a run that
would not be confirmatory, before any model work, naming the reasons.

Guards (house style of ``train/prompting.py``, through its functions): the val file is ``<split>/tier<tier>/
val.jsonl`` at the training run's tier (another tier is refused with a tier-mismatch message), never a test,
held-out or real path (``prompting.check_path``), every record through ``prompting``'s eligibility predicates
(``load_file``). The training run's ``config.train_data`` files are read (a held-out or real path refused before
it is opened), must still hash to its manifest's record, and must share no scenario with val. All or nothing
(``prompting._plan`` / ``_write``): predictions, in-memory harness evaluation and manifest are computed before
anything is written; an existing run directory or index is refused before model work; a refusal is
``prompting.Refused`` (CLI exit 2, a message, nothing written).

Held-out mode (P-07b, ``score_heldout``): one frozen held-out file scored with a selected scored run's checkpoint
(re-verified from its ``lineage.run_dir``: same manifest and adapter sha256) and configuration (reading, decoding,
reasoning cap, chat template, prompt; tier 2 also explain prompt, labelgen, registries); guards and output shape in
``train/heldout.py``. ``confirmatory`` = ``confirmatory_status`` now AND the validation run's.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
import types
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import prompting as PR  # noqa: E402  (puts train/, pilot/ and eval/ on sys.path)
import config as C  # noqa: E402
import distill  # noqa: E402  (prompt_text: what every technique's manifest hashes as its prompt)
import gate as G  # noqa: E402
import gold  # noqa: E402
import harness as H  # noqa: E402
import heldout as HO  # noqa: E402  (P-07b held-out mode)
import loop as L  # noqa: E402
import manifest as MF  # noqa: E402
import prompts as P  # noqa: E402
import sft  # noqa: E402
import tier1_llm as T1  # noqa: E402
import metrics as M  # noqa: E402

T = PR.T
Refused = PR.Refused
TASK = "P-09"
CONFIRMATORY_STUDENT = PR.DEFAULT_STUDENT  # plan: "Stage-1 size: 1.7B for every LLM technique"
CALIBRATION = "none"
CALIBRATION_NOTE = ("raw model probabilities (tier 1: letter probabilities; tier 2 is scored by its gated answer); "
                    "P-06 (Task 1.9) temperature-scales every tier-1 model on val")
CONFIRMATORY_RULE = (
    "true only when: the training run loaded the pinned base itself (its manifest's base.injected is false; a "
    "missing record is not evidence) and this runner loaded the pin too (not injected); student is "
    f"{CONFIRMATORY_STUDENT}; the run did not train on mps; its git tree was clean; its budget did not overrun; a "
    "dpo/grpo run records its warm start; no training dataset changed since read; a tier-2 sft/grpo/dpo run records "
    "data.gate_pinned true; a tier-1 distill-reasoning run records data.tier1_reasoning_target 'letter'; at tier 2 the scoring gate is the pinned release; not a tier-2 distill run (trace gate "
    "provenance not recorded; distill-reasoning also: D-19(ii) decides the tier-1 reading only); a dpo/grpo run's "
    "warm-start SFT parent meets the same record conditions (base, clean tree, no overrun, not mps, no dataset "
    "changed, tier-2 gate). The training run's full verification is a precondition (else refused)")
GATE_RECORDING = ("sft", "grpo", "dpo")  # the techniques that record data.gate_pinned at tier 2 (sft/grpo run labelgen
# while building their data; dpo refuses samples whose sampling record is not gate_pinned true and records that)
TIER1_REASONING_TARGET = "letter"  # distill.py's data.tier1_reasoning_target: the rule D-19(ii)'s reading assumes
# D-19(ii) (2026-12-28, backlog, verbatim): "the reasoning-distilled tier-1 model is evaluated with thinking on, the
# letter read after the reasoning ends, reported as its own condition."
THINKING_ON = {"enable_thinking": True}  # as distill._thinking("reasoning") trained it
THINK_END = "</think>"
REASONING_CAP = 2048
REASONING_CAP_WHY = ("2x the per-turn generation cap the study already uses (config.GRPO_DEFAULTS max_new_tokens "
                     "1024, prompting's TIER2_MAX_NEW_TOKENS): a tier-1 decision's reasoning is one turn; a run that "
                     "has not closed its reasoning by then has no letter (counted)")
READING_AFTER_REASONING = "after-reasoning"
AFTER_REASONING_RULE = (
    "D-19(ii): chat template with enable_thinking=True and the generation prompt; greedy (argmax) generation, "
    "KV-cached (prompting.GreedyPolicy) until the </think> token, an end-of-turn token, or the reasoning cap; with "
    "</think> generated, the decision position is right after </think> followed by the template's separator (the "
    "text the chat template renders between </think> and the answer content of a final assistant turn with "
    "reasoning, tokenized alone, as distill.py's targets contain it); there, tier1_llm.letter_probs on the top-10 "
    "of log_softmax(logits, fp32), as the thinking-off rule. No </think> within the cap (or end of turn first): no "
    "letter mass (option mass 1e-12 -> the harness's low-mass rule scores 0.5). Undirected: the orientation call "
    "the same way; option mass = min of the two")


@dataclass(frozen=True)
class TrainedRun:
    """A training run verified by ``verify_training_run``."""
    run_dir: str
    adapter_dir: str
    manifest: dict
    manifest_sha256: str
    adapter_sha256: str
    pin: C.Student
    parent: Optional[dict] = None  # a DPO/GRPO run's warm-start SFT run, verified (verify_warm_start_parent)

    @property
    def tier(self) -> int:
        return int(self.manifest["tier"])

    @property
    def seed(self) -> int:
        return self.manifest["seed"]

    @property
    def student(self) -> str:
        return self.manifest["config"]["student"]

    @property
    def run_id(self) -> str:
        return self.manifest["run_id"]

    @property
    def trained_on(self) -> Optional[str]:
        return (self.manifest.get("device") or {}).get("resolved")


def arm_technique(m: dict) -> str:
    """The arm's technique name: the training technique; distillation with its variant (``loop.default_run_id``)."""
    v = (m.get("config") or {}).get("distill_variant")
    return f"{m['technique']}-{v}" if m["technique"] == "distill" and v else m["technique"]


def verify_training_run(run_dir: str | os.PathLike) -> TrainedRun:
    """The training run in ``run_dir``, verified from its manifest and adapter (module docstring). Torch-free;
    raises ``Refused``."""
    rd = Path(run_dir)
    where = f"training run {rd}"
    mpath = rd / MF.MANIFEST_NAME
    try:
        mbytes = mpath.read_bytes()
        m = json.loads(mbytes.decode("utf-8"))
        T.validate_heldout(m)  # track.validate_manifest first, then no held-out dataset
    except (OSError, ValueError, T.TrackingError) as e:
        raise Refused(f"{where}: {mpath} is not a readable run manifest without held-out data: {e}") from e
    if m.get("backend", "torch") != "torch":
        raise Refused(f"{where}: a {m.get('backend')!r} run (train/mlx_sft.py); its adapter is in that backend's "
                      "format, not peft's, so this runner cannot load it (MLX runs are smoke runs, not scored here)")
    if m["technique"] not in C.TECHNIQUES:
        raise Refused(f"{where}: technique {m['technique']!r} is not a Stage-1 training technique {C.TECHNIQUES}")
    if m["status"] != "finished":
        raise Refused(f"{where}: status {m['status']!r}; only a finished run has a checkpoint to score")
    if m.get("run_dir") != str(rd.resolve()):
        raise Refused(f"{where}: its manifest records run_dir {m.get('run_dir')!r}, but it is read from "
                      f"{rd.resolve()}; a copied or moved run is refused (score it where it was trained)")
    if str(m["tier"]) not in ("1", "2"):
        raise Refused(f"{where}: tier {m['tier']!r}")
    mc = m.get("config") or {}
    try:
        pin = C.resolve_student(mc.get("student"))
    except C.ConfigError as e:
        raise Refused(f"{where}: {e}") from e
    got = (m["student_checkpoint_id"], m["student_checkpoint_revision"])
    if got != (pin.repo, pin.revision):
        raise Refused(f"{where}: trained on {got[0]}@{got[1]}, but STUDY.lock pins {pin.key} = "
                      f"{pin.repo}@{pin.revision}; the adapter belongs to the base it was trained on")
    if "device" in m:
        why = L.device_record_problem(m["device"])
        if why:
            raise Refused(f"{where}: its manifest's device record {m['device']!r} is malformed: {why}")
    if not isinstance(m.get("prompt_sha256"), str):
        raise Refused(f"{where}: its manifest records no prompt_sha256; the scoring prompt cannot be checked "
                      "against the training prompt")
    recorded = (m.get("training") or {}).get("adapter_sha256")
    adir = rd / L.ADAPTER_DIR
    if not adir.is_dir():
        raise Refused(f"{where}: no {L.ADAPTER_DIR}/ directory")
    try:
        now = L.adapter_sha256(adir)
    except L.WarmStartError as e:
        raise Refused(f"{where}: {e}") from e
    if not isinstance(recorded, str) or now != recorded:
        raise Refused(f"{where}: the adapter files do not hash to the manifest's training.adapter_sha256 "
                      f"({recorded!r}); the checkpoint is not the one that run saved")
    return TrainedRun(str(rd.resolve()), str(adir.resolve()), m, hashlib.sha256(mbytes).hexdigest(), recorded, pin,
                      verify_warm_start_parent(m, where))


def verify_warm_start_parent(m: dict, where: str) -> Optional[dict]:
    """A DPO/GRPO run's warm-start SFT run, read from its warm-start record's ``run_dir``: a valid manifest with no
    held-out dataset, a finished ``sft`` run read from the directory it records, whose ``run_id`` and own
    ``training.adapter_sha256`` are the warm-start record's, whose ``device`` record (when there is one) is well formed
    (``loop.device_record_problem``), and whose ``adapter/`` hashes to the warm-start record's ``adapter_sha256``
    (refused otherwise). None for other techniques, or when there is no
    warm-start record (``confirmatory_status`` then says so)."""
    ws = m.get("warm_start")
    if m["technique"] not in C.WARM_STARTED or not isinstance(ws, dict):
        return None
    if not isinstance(ws.get("run_dir"), str) or not isinstance(ws.get("adapter_sha256"), str):
        raise Refused(f"{where}: its warm_start record {ws!r} names no run_dir and adapter_sha256")
    pdir = Path(ws["run_dir"])
    pwhere = f"{where}: warm-start parent {pdir}"
    try:
        pbytes = (pdir / MF.MANIFEST_NAME).read_bytes()
        pm = json.loads(pbytes.decode("utf-8"))
        T.validate_heldout(pm)
    except (OSError, ValueError, T.TrackingError) as e:
        raise Refused(f"{pwhere}: not a readable run manifest without held-out data: {e}") from e
    if pm["technique"] != L.WARM_START_TECHNIQUE or pm["status"] != "finished":
        raise Refused(f"{pwhere}: a {pm['status']} {pm['technique']!r} run; a warm start is a finished sft run")
    if pm.get("run_dir") != str(pdir.resolve()):
        raise Refused(f"{pwhere}: its manifest records run_dir {pm.get('run_dir')!r}; a copied or moved run is refused")
    if pm["run_id"] != ws.get("run_id"):
        raise Refused(f"{pwhere}: its manifest's run_id {pm['run_id']!r} is not the warm-start record's run_id "
                      f"{ws.get('run_id')!r}; the record names another run")
    if "device" in pm:
        why = L.device_record_problem(pm["device"])
        if why:
            raise Refused(f"{pwhere}: its manifest's device record {pm['device']!r} is malformed: {why}")
    adir = pdir / L.ADAPTER_DIR
    try:
        now = L.adapter_sha256(adir)
    except L.WarmStartError as e:
        raise Refused(f"{pwhere}: {e}") from e
    if now != ws["adapter_sha256"]:
        raise Refused(f"{pwhere}: its adapter files do not hash to the warm-start record's adapter_sha256 "
                      f"({ws['adapter_sha256']!r}); the run did not start from this checkpoint")
    if (pm.get("training") or {}).get("adapter_sha256") != ws["adapter_sha256"]:
        raise Refused(f"{pwhere}: its manifest's training.adapter_sha256 "
                      f"{(pm.get('training') or {}).get('adapter_sha256')!r} is not the warm-start record's "
                      f"adapter_sha256 ({ws['adapter_sha256']!r}); the record and the parent disagree on its checkpoint")
    return {"run_id": pm["run_id"], "run_dir": str(pdir.resolve()), "manifest": pm,
            "manifest_sha256": hashlib.sha256(pbytes).hexdigest(), "adapter_sha256": now}


def confirmatory_status(run: TrainedRun, injected: bool, scoring_gate_pinned: Optional[bool]) -> tuple[bool, list]:
    """(confirmatory, the reasons it is not) -- module docstring. ``scoring_gate_pinned`` is None at tier 1."""
    m = run.manifest
    why = []
    if injected:
        why.append("the base model was injected (tests), not the STUDY.lock pin loaded by this runner")
    why += provenance_reasons(m)
    if run.student != CONFIRMATORY_STUDENT:
        why.append(f"student {run.student} is not the Stage-1 size {CONFIRMATORY_STUDENT}")
    if m["technique"] in C.WARM_STARTED and not isinstance(m.get("warm_start"), dict):
        why.append(f"a {m['technique']} run without a warm_start record")
    if scoring_gate_pinned is False:
        why.append("the scoring gate is not the pinned labelgen release")
    if run.tier == 2 and m["technique"] == "distill":
        why.append("a tier-2 distill run: trace gate provenance not recorded (the teacher traces' gate_passed carries "
                   "no labelgen sha256 or pin; T-04 must record it)")
    target = (m.get("data") or {}).get("tier1_reasoning_target") if isinstance(m.get("data"), dict) else None
    if (run.tier == 1 and m["technique"] == "distill" and (m.get("config") or {}).get("distill_variant") == "reasoning"
            and target != TIER1_REASONING_TARGET):
        why.append(f"a tier-1 distill-reasoning run whose data report does not record the reasoning-arm target rule "
                   f"(data.tier1_reasoning_target {target!r}, not {TIER1_REASONING_TARGET!r}): trained before the arm "
                   "trained the letter after the reasoning, or by another rule, so not the shape D-19(ii) reads")
    if run.tier == 2 and (m.get("config") or {}).get("distill_variant") == "reasoning":
        why.append("a tier-2 distill-reasoning run: D-19(ii) decides the tier-1 reading only; scored thinking off "
                   "pending a decision")
    if run.parent is not None:
        why += parent_reasons(run)
    return not why, why


def provenance_reasons(m: dict, who: str = "the training run") -> list:
    """The conditions on one training manifest's own record: a runner-loaded base, a clean tree, no overrun, not
    mps, no dataset changed since read, a tier-2 sft/grpo/dpo run's pinned gate."""
    why = []
    base = m.get("base")
    if not isinstance(base, dict) or "injected" not in base:
        why.append(f"{who}'s manifest has no base record (base.injected): no evidence the pinned weights were "
                   "the ones trained")
    elif base["injected"] is not False:
        why.append(f"{who} trained an injected base model (base.injected {base['injected']!r}), not the pin it loads")
    if m.get("git_dirty") is not False:
        why.append(f"{who}'s git tree was dirty (git_dirty {m.get('git_dirty')!r}): its code is not a commit")
    if (m.get("budget") or {}).get("overran") is not False:
        why.append(f"{who}'s budget overran or does not say (budget.overran "
                   f"{(m.get('budget') or {}).get('overran')!r}): not a matched-budget arm")
    if (m.get("device") or {}).get("resolved") == "mps":
        why.append(f"{who} trained on mps: a smoke run (its hours are not CSC GPU-hours)")
    if m.get("datasets_changed_since_read"):
        why.append(f"{who}'s training datasets changed since read: {m['datasets_changed_since_read']}")
    if (str(m.get("tier")) == "2" and m.get("technique") in GATE_RECORDING
            and (m.get("data") or {}).get("gate_pinned") is not True):
        why.append(f"{who}'s training data were not shown to be built with the pinned labelgen (data.gate_pinned "
                   f"{(m.get('data') or {}).get('gate_pinned')!r}, unpinned labelgen or not recorded)")
    return why


def parent_reasons(run: TrainedRun) -> list:
    """``provenance_reasons`` of a DPO/GRPO run's warm-start SFT parent."""
    return provenance_reasons(run.parent["manifest"], f"warm-start parent {run.parent['run_id']}")


def check_prompt(run: TrainedRun, explain: Optional[str]) -> str:
    """The training prompt record equals what this run sends; returns the training prompt text's sha256."""
    text = distill.prompt_text(types.SimpleNamespace(tier=run.tier), explain)
    sha = hashlib.sha256(text.encode("utf-8")).hexdigest()
    if sha != run.manifest["prompt_sha256"]:
        hint = (" (tier 2: pass the --explain-prompt the run was trained with, or none if it had none)"
                if run.tier == 2 else "")
        raise Refused(f"training run {run.run_dir}: its prompt_sha256 {run.manifest['prompt_sha256'][:12]}... is not "
                      f"the sha256 of the prompts this run sends ({sha[:12]}...){hint}; the model is scored as it "
                      "was trained")
    return sha


def check_disjoint(run: TrainedRun, val: list[dict]) -> None:
    """The training run's train files still hash to its record and share no scenario with val."""
    rows = {row["path"]: row["sha256"] for row in run.manifest["datasets"]}
    scen = set()
    for p in (run.manifest["config"].get("train_data") or []):
        key = MF.dataset_key(p)
        if T.is_heldout_path(key) or H.is_real_file(key):
            raise Refused(f"training data {p} is a test, held-out or real path")
        try:
            raw = Path(key).read_bytes()
        except OSError as e:
            raise Refused(f"training data {p} cannot be read ({e}); the scenario-disjointness check needs it") from e
        if hashlib.sha256(raw).hexdigest() != rows.get(key):
            raise Refused(f"training data {p} no longer hashes to the training manifest's record")
        for line in raw.decode("utf-8").splitlines():
            if line.strip():
                s = json.loads(line).get("scenario")
                if s is not None:
                    scen.add(s)
    shared = scen & {r.get("scenario") for r in val}
    if shared:
        raise Refused(f"the training data and val share scenario(s) {sorted(shared)[:3]}; val must be "
                      "scenario-disjoint from what the checkpoint was trained on")


def lineage(run: TrainedRun) -> dict:
    m = run.manifest
    return {"run_id": m["run_id"], "run_dir": run.run_dir, "manifest_sha256": run.manifest_sha256,
            "technique": m["technique"], "distill_variant": m["config"].get("distill_variant"), "tier": m["tier"],
            "seed": m["seed"], "student": run.student, "student_checkpoint_id": m["student_checkpoint_id"],
            "student_checkpoint_revision": m["student_checkpoint_revision"], "adapter_sha256": run.adapter_sha256,
            "gpu_hours": m["gpu_hours"], "budget": m.get("budget"), "device": m.get("device"),
            "git_commit": m["git_commit"], "git_dirty": m["git_dirty"],
            "datasets": [{"path": d["path"], "sha256": d["sha256"]} for d in m["datasets"]],
            "prompt_sha256": m["prompt_sha256"], "teacher_version_id": m["teacher_version_id"],
            "warm_start": m.get("warm_start"), "base": m.get("base"),
            "warm_start_parent": None if run.parent is None else {
                k: run.parent[k] for k in ("run_id", "run_dir", "manifest_sha256", "adapter_sha256")} | {
                "base": run.parent["manifest"].get("base"), "git_dirty": run.parent["manifest"].get("git_dirty"),
                "budget_overran": (run.parent["manifest"].get("budget") or {}).get("overran"),
                "device": run.parent["manifest"].get("device"),
                "gate_pinned": (run.parent["manifest"].get("data") or {}).get("gate_pinned"),
                "not_confirmatory_because": parent_reasons(run)},
            "generation": {k: m["config"].get(k) for k in ("max_new_tokens", "grpo_group_size", "grpo_temperature")
                           if m["config"].get(k) is not None} or None,
            "scoring_git_commit": None}  # filled from the scored manifest (track.create_manifest's git_commit)


def load_adapter(model, run: TrainedRun):
    """``model`` with the run's adapter, non-trainable, in eval mode; the files re-hashed first."""
    L.require_torch()
    import peft
    if L.adapter_sha256(run.adapter_dir) != run.adapter_sha256:
        raise Refused(f"{run.adapter_dir}: the adapter changed after it was verified")
    model = peft.PeftModel.from_pretrained(model, run.adapter_dir, is_trainable=False)
    model.eval()
    return model


def recheck_adapter(run: TrainedRun) -> None:
    if L.adapter_sha256(run.adapter_dir) != run.adapter_sha256:
        raise Refused(f"{run.adapter_dir}: the adapter changed while the run was scored")


def compare_tools(run: TrainedRun, offered: dict, lg: dict) -> dict:
    """Tier 2: the tool names per registry the training run recorded (``data.registries``: sft's gold trajectories,
    grpo's rollouts) must equal what this run offers, for every registry both name (refused otherwise). The labelgen
    binary's sha256 is compared and recorded, not required equal (the pin decides the gate)."""
    data = run.manifest.get("data") or {}
    trained = data.get("registries") if isinstance(data.get("registries"), dict) else None
    out = {"tool_names": "not recorded by the training run" if trained is None else "equal"}
    if trained is not None:
        for reg in sorted(set(trained) & set(offered)):
            if sorted(trained[reg]) != sorted(offered[reg]):
                raise Refused(f"training run {run.run_dir}: registry {reg!r} offered tools {sorted(trained[reg])} in "
                              f"training, {sorted(offered[reg])} here; the model is scored as it was trained")
        out["registries_compared"] = sorted(set(trained) & set(offered))
    tsha = (data.get("labelgen") or {}).get("sha256") if isinstance(data.get("labelgen"), dict) else None
    out["labelgen_sha256_training"] = tsha
    out["labelgen_same_as_training"] = None if tsha is None else tsha == lg["sha256"]
    return out


NOT_COMPARED = ("the chat template text (training manifests record no template sha256; this run's is in "
                "config.chat_template)", "prompts.letter_prompt's layout and, at tier 2, the tool-schema JSON beyond "
                "the names, the budget turn and the call budgets (in this run's prompt_sha256, not recorded by "
                "training)", "the tokenizer files (loaded from the same pin)",
                "code between the two commits (lineage.git_commit vs lineage.scoring_git_commit, recorded, not "
                "required equal)")


def reader_setup(tokenizer) -> tuple[int, list, str]:
    """D-19(ii): (the ``</think>`` token id, the separator's token ids, the separator text). The separator is what
    the chat template renders between ``</think>`` and the content of a final assistant turn with reasoning (as
    distill.py's targets contain it). Refused unless ``</think>`` is one token and the separator tokenizes the
    same alone as before an option letter."""
    ids = list(tokenizer(THINK_END, add_special_tokens=False)["input_ids"])
    if len(ids) != 1 or tokenizer.decode(ids, skip_special_tokens=False) != THINK_END:
        raise Refused(f"{THINK_END!r} is not one token of this tokenizer ({ids}); the after-reasoning reading needs it")
    sentinel = "LETTERSENTINEL"
    text = tokenizer.apply_chat_template(
        [{"role": "user", "content": "u"}, {"role": "assistant", "content": sentinel, "reasoning_content": "r"}],
        tokenize=False, add_generation_prompt=False, **THINKING_ON)
    i = text.rfind(THINK_END)
    j = text.find(sentinel, i + len(THINK_END)) if i >= 0 else -1
    if j < 0:
        raise Refused(f"the chat template does not render a final assistant turn with reasoning as "
                      f"{THINK_END!r} followed by its content; the after-reasoning position is undefined")
    sep = text[i + len(THINK_END):j]
    enc = (lambda t: list(tokenizer(t, add_special_tokens=False)["input_ids"]) if t else [])
    sep_ids = enc(sep)
    for letter in P.LETTERS[:PR.N_LETTERS]:
        if enc(sep + letter) != sep_ids + enc(letter):
            raise Refused(f"the separator {sep!r} after {THINK_END!r} merges with option letter {letter!r} when "
                          "tokenized; the decision position is not a token boundary")
    return ids[0], sep_ids, sep


class AfterReasoningBackend(T1.LogprobsBackend):
    """D-19(ii)'s reading (``AFTER_REASONING_RULE``): ``LogprobsBackend``'s messages and ``decide``, each question
    answered after the model's own greedy reasoning."""
    name = "after-reasoning"

    def __init__(self, local: PR.LocalModel, model_id: str, cap: int):
        super().__init__(model_id, post=local.post, keep_alive=None, top_logprobs=local.top)
        self.local, self.cap = local, cap
        self.end_id, self.sep_ids, self.sep = reader_setup(local.tokenizer)
        self.policy = PR.GreedyPolicy(local.model, local.tokenizer, cap)
        self.policy.stop = frozenset(self.policy.stop | {self.end_id})

    def context_ids(self, messages) -> list:
        tok = self.local.tokenizer
        text = tok.apply_chat_template(list(messages), tokenize=False, add_generation_prompt=True, **THINKING_ON)
        return list(tok(text, add_special_tokens=False)["input_ids"])

    def ask(self, state: str, question: str, opts) -> dict:
        torch = L.torch
        t = time.perf_counter()
        ctx = self.context_ids(self._messages(P.letter_prompt(state, question, opts)))
        gen, _ = self.policy.generate(ctx, 0)  # greedy: the seed is unused
        ended = bool(gen) and gen[-1] == self.end_id
        top = []
        if ended:
            model = self.local.model
            ids = ctx + list(gen) + self.sep_ids
            model.eval()
            with torch.no_grad():
                logits = model(input_ids=torch.tensor([ids], device=next(model.parameters()).device)).logits[0, -1]
            top = self.local.top_tokens(torch.log_softmax(logits.float(), dim=-1).cpu())
        raw, mass = T1.letter_probs(top, len(opts))
        probs = {k: (raw[i] / mass if mass else 0.0) for i, (k, _) in enumerate(opts)}
        return {"probs": probs, "mass": mass, "seconds": time.perf_counter() - t,
                "answered": top[0]["token"] if top else "", "prompt_tokens": len(ctx),
                "completion_tokens": len(gen), "reasoning_ended": ended}


def reasoning_counts(decided: list) -> dict:
    """What the after-reasoning reading saw, over every call (``AfterReasoningBackend.ask`` results) of every item
    (``decide`` results): calls whose reasoning never ended (no letter mass), calls whose reasoning ended but put
    no mass (or less than MinOptionMass) on a letter at the decision position and their top-1 tokens, items with any
    call that did not end, and the longest generation."""
    calls = [c for d in decided for c in d["calls"]]
    low = [c for c in calls if c["reasoning_ended"] and c["mass"] < M.MIN_OPTION_MASS]
    return {"n_calls": len(calls), "n_calls_no_end": sum(not c["reasoning_ended"] for c in calls),
            "n_calls_ended_no_letter": sum(c["mass"] == 0 for c in low), "n_calls_ended_low_mass": len(low),
            "min_option_mass": M.MIN_OPTION_MASS,
            "top1_ended_low_mass": dict(Counter(c["answered"] for c in low).most_common(20)),
            "n_items_no_letter": sum(any(not c["reasoning_ended"] for c in d["calls"]) for d in decided),
            "max_tokens": max((c["completion_tokens"] for c in calls), default=0)}


def run_id_for(run: TrainedRun) -> str:
    return f"{run.run_id}-val"


def index_name(run_id: str) -> str:
    return f"score-{run_id}.json"


def _preflight_out(out: Path, run_id: str) -> None:
    for p in (out / index_name(run_id), out / run_id):
        if p.exists():
            raise Refused(f"{p} exists; choose another --out")


# --- the run --------------------------------------------------------------------------

def score(run_dir: str, out_dir: str, *, val: Optional[str] = None, tasks: Optional[str] = None,
          snapshots: Optional[str] = None, labelgen: Optional[str] = None, explain_prompt: Optional[str] = None,
          device: str = "auto", max_new_tokens: int = PR.TIER2_MAX_NEW_TOKENS, require_confirmatory: bool = False,
          reasoning_cap: int = REASONING_CAP, model=None, tokenizer=None, repo_dir=PR.STUDY.parent,
          allow_unpinned_gate: bool = False) -> dict:
    """Score the checkpoint in ``run_dir`` on val (``val`` at tier 1; ``tasks`` + ``snapshots`` + ``labelgen`` at
    tier 2). ``model``/``tokenizer`` inject the base (tests); ``allow_unpinned_gate`` is ``rollout.require_pinned``'s
    test-only escape hatch (never a flag)."""
    return PR._guarded(lambda: _score(run_dir, out_dir, val, tasks, snapshots, labelgen, explain_prompt, device,
                                      max_new_tokens, require_confirmatory, reasoning_cap, model, tokenizer,
                                      repo_dir, allow_unpinned_gate))


def _data_path(run: TrainedRun, val, tasks) -> str:
    want, other = ("--val", "--tasks") if run.tier == 1 else ("--tasks", "--val")
    given = val if run.tier == 1 else tasks
    stray = tasks if run.tier == 1 else val
    if stray is not None or given is None:
        raise Refused(f"tier mismatch: training run {run.run_dir} is tier {run.tier}; give {want} "
                      f"(<split>/tier{run.tier}/val.jsonl), not {other}")
    parent = Path(given).parent.name
    if parent in ("tier1", "tier2") and parent != f"tier{run.tier}":
        raise Refused(f"tier mismatch: training run {run.run_dir} is tier {run.tier}, the data file {given} is "
                      f"{parent}")
    return given


def _score(run_dir, out_dir, val, tasks, snapshots, labelgen, explain_prompt, device, max_new_tokens,
           require_confirmatory, reasoning_cap, model, tokenizer, repo_dir, allow_unpinned_gate) -> dict:
    if device not in C.DEVICES:
        raise Refused(f"device must be one of {C.DEVICES}, got {device!r}")
    if (model is None) != (tokenizer is None):
        raise Refused("inject both a model and a tokenizer, or neither")
    run = verify_training_run(run_dir)
    tier = run.tier
    path = _data_path(run, val, tasks)
    recs, sha = PR.load_file(path, "val", tier)
    check_disjoint(run, recs)
    read_hashes = {str(Path(path).resolve()): sha}
    explain = lg = gate_pinned = prompts = registries = None
    if tier == 2:
        if not (snapshots and labelgen):
            raise Refused("tier 2 needs --snapshots and --labelgen")
        if isinstance(max_new_tokens, bool) or not isinstance(max_new_tokens, int) or max_new_tokens < 1:
            raise Refused(f"max_new_tokens must be an integer >= 1, got {max_new_tokens!r}")
        explain, labelgen, lg, gate_pinned, prompts, registries = PR.tier2_setup(recs, snapshots, labelgen,
                                                                                 explain_prompt, allow_unpinned_gate)
    elif snapshots or labelgen or explain_prompt:
        raise Refused("--snapshots, --labelgen and --explain-prompt are tier-2 arguments; this run is tier 1")
    after_reasoning = tier == 1 and run.manifest["config"].get("distill_variant") == "reasoning"
    if after_reasoning and (isinstance(reasoning_cap, bool) or not isinstance(reasoning_cap, int) or reasoning_cap < 1):
        raise Refused(f"reasoning_cap must be an integer >= 1, got {reasoning_cap!r}")
    train_prompt_sha = check_prompt(run, explain)
    tools_cmp = None
    if tier == 2:
        tools_cmp = compare_tools(run, {r: sorted(t["function"]["name"] for t in PR.RO.offered_tools(labelgen, r))
                                        for r in registries}, lg)
    injected = model is not None
    confirmatory, not_why = confirmatory_status(run, injected, gate_pinned)
    if require_confirmatory and not confirmatory:
        raise Refused("--require-confirmatory: this run would not be confirmatory: " + "; ".join(not_why))
    out = Path(out_dir)
    run_id = run_id_for(run)
    _preflight_out(out, run_id)
    tech = arm_technique(run.manifest)

    # ---- phase 1: everything in memory ----
    base, tokenizer, resolved, injected = PR._model(run.student, device, model, tokenizer)
    model = load_adapter(base, run)
    ident = PR.identity(run.student, base, injected)
    checkpoint_id = f"{run.run_id}@{run.adapter_sha256}"
    # the predictions' model_id names the checkpoint, so two checkpoints of one arm and seed never share a
    # (model_id, technique, seed) group in the harness, calibrate or P-07
    ident = {**ident, "model_id": f"{ident['model_id']}+{run.run_id}@{run.adapter_sha256[:12]}"}
    started, t0 = PR._now(), time.perf_counter()
    common_cfg = {"task": TASK, "tier": tier, "technique": tech, "confirmatory": confirmatory,
                  "confirmatory_rule": CONFIRMATORY_RULE, "not_confirmatory_because": not_why,
                  "student": run.student, "lineage": lineage(run), "training_prompt_sha256": train_prompt_sha,
                  "calibration": CALIBRATION, "calibration_note": CALIBRATION_NOTE,
                  "seed_dependence": PR.SEED_DEPENDENCE + "; seed = the training run's seed (the model seed)",
                  "versions": PR.versions(), "device": L.device_record(device, resolved, L.base_dtype(base)),
                  "model_injected": injected, "adapter": {"dir": run.adapter_dir, "sha256": run.adapter_sha256,
                                                          "trainable": False},
                  "checkpoint_id": checkpoint_id,
                  "sent_vs_trained": {"compared": {"prompt_sha256": "equal (refused otherwise)"},
                                      "not_compared": list(NOT_COMPARED)}}
    if tier == 1:
        local = PR.LocalModel(model, tokenizer)
        if after_reasoning:
            be = AfterReasoningBackend(local, ident["model_id"], reasoning_cap)
        else:
            be = T1.LogprobsBackend(ident["model_id"], post=local.post, keep_alive=None, shots=None,
                                    top_logprobs=PR.TOP_LOGPROBS)
        decided = [be.decide(r) for r in recs]
        preds = [{**PR.tier1_prediction(r, ident["model_id"], tech, d), "seed": run.seed} for r, d in zip(recs, decided)]
        seconds = time.perf_counter() - t0
        recheck_adapter(run)
        summary, _ = H.evaluate(H.load_dataset([path]), preds)
        PR.check_scored(summary, len(recs), run_id)
        cfg = {**common_cfg, "variant": "zeroshot", "renderer": sft.RENDERER,
               "prompt": P.DECIDE_PROMPT + "/" + sft.RENDERER, "n_val": len(recs)}
        if after_reasoning:
            tpl = PR.template_record(tokenizer, False)
            cfg.update(reading=READING_AFTER_REASONING, decision="D-19(ii)",
                       decoding={"greedy": True, "temperature": 0, "reasoning_cap": reasoning_cap,
                                 "reasoning_cap_why": REASONING_CAP_WHY, "top_logprobs": PR.TOP_LOGPROBS},
                       chat_template={**tpl, "kwargs": dict(THINKING_ON)}, letter_rule=AFTER_REASONING_RULE,
                       separator={"text": be.sep, "token_ids": be.sep_ids, "think_end_id": be.end_id},
                       reasoning=reasoning_counts(decided))
            ptext = PR.canonical({**json.loads(PR.tier1_prompt_text("zeroshot", None)),
                                  "decoding": AFTER_REASONING_RULE, "reasoning_cap": reasoning_cap})
        else:
            cfg.update(reading="first-token", decoding={"greedy": True, "temperature": 0, "max_tokens": 1,
                                                         "top_logprobs": PR.TOP_LOGPROBS},
                       chat_template=PR.template_record(tokenizer, False), letter_rule=PR.LETTER_RULE)
            ptext = PR.tier1_prompt_text("zeroshot", None)
        plan = PR._plan(out, run_id, tech, 1, ident, cfg, preds, [path], read_hashes, started, seconds, resolved,
                        ptext, [], repo_dir, None, seed=run.seed)
    else:
        snaps = gold.snapshots_digest(snapshots, [t["snapshot_id"] for t in recs])  # before the first episode
        policy = PR.GreedyPolicy(model, tokenizer, max_new_tokens)
        preds = PR.tier2_predictions(policy, tokenizer, prompts, labelgen, ident["model_id"], tech, run.seed)
        seconds = time.perf_counter() - t0
        recheck_adapter(run)
        PR.RO.verify_labelgen(lg, registries)
        PR.check_snapshots(snapshots, recs, snaps)
        summary, _ = H.evaluate(H.load_dataset([path]), preds, G.LabelgenGate(labelgen), snapshots)
        PR.check_scored(summary, len(recs), run_id)
        offered = {r: sorted(t["function"]["name"] for t in PR.RO.offered_tools(labelgen, r)) for r in registries}
        common_cfg["sent_vs_trained"]["compared"]["tools"] = tools_cmp
        cfg = {**common_cfg, "variant": PR.TIER2_VARIANT,
               "prompts": "tier2_llm.task_prompts(cite) via rollout.tier2_prompt",
               "explain_prompt_sha256": hashlib.sha256(explain.encode("utf-8")).hexdigest() if explain else None,
               "decoding": {"greedy": True, "temperature": 0, "max_new_tokens": max_new_tokens},
               "chat_template": PR.template_record(tokenizer, True),
               "tool_budget": {"review": P.REASON_MAX_CALLS, "explain": P.EXPLAIN_MAX_CALLS},
               "labelgen": lg, "gate_pinned": gate_pinned,
               "registries": offered,
               "snapshots": str(Path(snapshots).resolve()), **snaps, "n_tasks": len(recs),
               "by_task": {k: sum(1 for t in recs if t.get("task", "review") == k) for k in ("review", "explain")}}

        def after_scoring():  # the gate that scored the written summary is the recorded one; the snapshots too
            PR.RO.verify_labelgen(lg, registries)
            PR.check_snapshots(snapshots, recs, snaps)

        plan = PR._plan(out, run_id, tech, 2, ident, cfg, preds, [path], read_hashes, started, seconds, resolved,
                        PR.tier2_prompt_text(explain, labelgen, registries),
                        ["--snapshots", snapshots, "--gate-bin", labelgen], repo_dir, after_scoring, seed=run.seed)
    plan["manifest"]["config"]["lineage"]["scoring_git_commit"] = plan["manifest"]["git_commit"]
    return PR._write(out, [plan], {"task": TASK, "tier": tier, "training_run": lineage(run)["run_id"],
                                   "training_run_dir": run.run_dir, "datasets": read_hashes, "runs": []},
                     index_name(run_id), len(recs))


# --- held-out mode (P-07b) -------------------------------------------------------------

HELDOUT_INHERIT = ("technique", "tier", "variant", "reading", "decoding", "chat_template", "letter_rule", "renderer",
                   "prompt", "student", "adapter", "checkpoint_id", "lineage", "training_prompt_sha256",
                   "confirmatory_rule", "decision", "separator", "seed_dependence", "prompts", "explain_prompt_sha256",
                   "tool_budget", "sent_vs_trained")


def score_heldout(validation_run: str, analysis_manifest: str, heldout_path: str, split: str, out_dir: str, *,
                  device: str = "auto", real_candidates: Optional[str] = None, labelgen: Optional[str] = None,
                  snapshots: Optional[str] = None, explain_prompt: Optional[str] = None, model=None, tokenizer=None,
                  repo_dir=PR.STUDY.parent, allow_unpinned_gate: bool = False) -> dict:
    """P-07b: score one frozen held-out file with the checkpoint and configuration of ``validation_run`` (a P-09
    scored run that is one of ``analysis_manifest``'s selected runs). The training run is re-verified from the
    validation run's ``lineage.run_dir`` (``verify_training_run``) and must be the one it scored (manifest and adapter
    sha256); reading, decoding, reasoning cap, chat template, prompt and (tier 2) explain prompt, labelgen and
    registries come from the validation run. ``confirmatory`` is ``confirmatory_status`` now AND the validation run's.
    Guards and output shape: ``train/heldout.py``."""
    return PR._guarded(lambda: _score_heldout(validation_run, analysis_manifest, heldout_path, split, out_dir, device,
                                              real_candidates, labelgen, snapshots, explain_prompt, model, tokenizer,
                                              repo_dir, allow_unpinned_gate))


def _score_heldout(validation_run, analysis_manifest, path, split, out_dir, device, real_candidates, labelgen,
                   snapshots, explain_prompt, model, tokenizer, repo_dir, allow_unpinned_gate) -> dict:
    if device not in C.DEVICES:
        raise Refused(f"device must be one of {C.DEVICES}, got {device!r}")
    if (model is None) != (tokenizer is None):
        raise Refused("inject both a model and a tokenizer, or neither")
    analysis = HO.load_analysis(analysis_manifest)
    val = HO.load_validation(validation_run, analysis)
    vm, vcfg = val["manifest"], val["config"]
    if vcfg.get("task") != TASK:
        raise Refused(f"held-out mode: validation run: {vm['run_id']!r} is not a train/score_checkpoint.py (P-09) run "
                      f"(task {vcfg.get('task')!r})")
    lin = vcfg.get("lineage") or {}
    run = verify_training_run(lin.get("run_dir") or "")
    if run.manifest_sha256 != lin.get("manifest_sha256") or run.adapter_sha256 != (vcfg.get("adapter") or {}).get(
            "sha256"):
        raise Refused("held-out mode: configuration: the training run or its adapter is not the one the validation run "
                      "scored (manifest or adapter sha256 differs)")
    tier = run.tier
    if str(vm["tier"]) != str(tier):
        raise Refused(f"held-out mode: validation run: tier {vm['tier']!r}, its training run tier {tier}")
    heldout = HO.load_heldout_file(path, split, tier, analysis, real_candidates)
    recs = heldout["records"]
    check_disjoint(run, recs)
    explain = lg = gate_pinned = prompts = registries = None
    if tier == 2:
        if not (snapshots and labelgen):
            raise Refused("held-out mode: a tier-2 run needs --snapshots (the held-out set's) and --labelgen")
        explain, labelgen, lg, gate_pinned, prompts, registries = PR.tier2_setup(recs, snapshots, labelgen,
                                                                                 explain_prompt, allow_unpinned_gate)
        if (hashlib.sha256(explain.encode("utf-8")).hexdigest() if explain else None) != vcfg.get(
                "explain_prompt_sha256"):
            raise Refused("held-out mode: configuration: --explain-prompt is not the validation run's explain prompt")
        if lg.get("sha256") != (vcfg.get("labelgen") or {}).get("sha256"):
            raise Refused("held-out mode: configuration: --labelgen is not the labelgen binary the validation run used")
        if not set(registries) <= set(vcfg.get("registries") or {}):
            raise Refused(f"held-out mode: configuration: registries {registries} not all offered in validation")
    elif snapshots or labelgen or explain_prompt:
        raise Refused("held-out mode: --snapshots, --labelgen and --explain-prompt are tier-2 arguments; this run is "
                      "tier 1")
    train_prompt_sha = check_prompt(run, explain)
    after_reasoning = tier == 1 and run.manifest["config"].get("distill_variant") == "reasoning"
    dec = vcfg.get("decoding") or {}
    rd = HO.preflight(out_dir, val, split)
    tech = arm_technique(run.manifest)
    started, t0 = PR._now(), time.perf_counter()
    base, tokenizer, resolved, injected = PR._model(run.student, device, model, tokenizer)
    confirmatory, why = confirmatory_status(run, injected, gate_pinned)
    model = load_adapter(base, run)
    ident = PR.identity(run.student, base, injected)
    ident = {**ident, "model_id": f"{ident['model_id']}+{run.run_id}@{run.adapter_sha256[:12]}"}
    checkpoint_id = f"{run.run_id}@{run.adapter_sha256}"
    common = {"student": run.student, "checkpoint_id": checkpoint_id, "adapter_sha256": run.adapter_sha256}
    if tier == 1:
        local = PR.LocalModel(model, tokenizer)
        if after_reasoning:
            cap = dec.get("reasoning_cap")
            if isinstance(cap, bool) or not isinstance(cap, int) or cap < 1:
                raise Refused(f"held-out mode: validation run: decoding.reasoning_cap {cap!r}")
            be = AfterReasoningBackend(local, ident["model_id"], cap)
            mine = {**common, "reading": READING_AFTER_REASONING, "letter_rule": AFTER_REASONING_RULE,
                    "decoding": {"greedy": True, "temperature": 0, "reasoning_cap": cap,
                                 "reasoning_cap_why": REASONING_CAP_WHY, "top_logprobs": PR.TOP_LOGPROBS},
                    "chat_template": {**PR.template_record(tokenizer, False), "kwargs": dict(THINKING_ON)},
                    "thinking": True}
            ptext = PR.canonical({**json.loads(PR.tier1_prompt_text("zeroshot", None)),
                                  "decoding": AFTER_REASONING_RULE, "reasoning_cap": cap})
        else:
            be = T1.LogprobsBackend(ident["model_id"], post=local.post, keep_alive=None, shots=None,
                                    top_logprobs=PR.TOP_LOGPROBS)
            mine = {**common, "reading": "first-token", "letter_rule": PR.LETTER_RULE,
                    "decoding": {"greedy": True, "temperature": 0, "max_tokens": 1, "top_logprobs": PR.TOP_LOGPROBS},
                    "chat_template": PR.template_record(tokenizer, False), "thinking": False}
            ptext = PR.tier1_prompt_text("zeroshot", None)
        mine.update(variant="zeroshot", renderer=sft.RENDERER, prompt=P.DECIDE_PROMPT + "/" + sft.RENDERER)
        HO.check_configuration(val, mine, {"model_id": ident["model_id"], "student_checkpoint_id": ident["checkpoint_id"],
                                           "student_checkpoint_revision": ident["revision"], "technique": tech,
                                           "seed": run.seed, "tier": 1},
                               hashlib.sha256(ptext.encode("utf-8")).hexdigest())
        decided = [be.decide(r) for r in recs]
        preds = [{**PR.tier1_prediction(r, ident["model_id"], tech, d), "seed": run.seed} for r, d in zip(recs, decided)]
        recheck_adapter(run)
        extra = {"reasoning": reasoning_counts(decided)} if after_reasoning else {}
    else:
        max_new = dec.get("max_new_tokens")
        if isinstance(max_new, bool) or not isinstance(max_new, int) or max_new < 1:
            raise Refused(f"held-out mode: validation run: decoding.max_new_tokens {max_new!r}")
        ptext = PR.tier2_prompt_text(explain, labelgen, sorted(vcfg.get("registries") or {}))
        mine = {**common, "variant": PR.TIER2_VARIANT, "chat_template": PR.template_record(tokenizer, True),
                "decoding": {"greedy": True, "temperature": 0, "max_new_tokens": max_new}, "thinking": False}
        HO.check_configuration(val, mine, {"model_id": ident["model_id"], "student_checkpoint_id": ident["checkpoint_id"],
                                           "student_checkpoint_revision": ident["revision"], "technique": tech,
                                           "seed": run.seed, "tier": 2},
                               hashlib.sha256(ptext.encode("utf-8")).hexdigest())
        snaps = gold.snapshots_digest(snapshots, [t["snapshot_id"] for t in recs])
        policy = PR.GreedyPolicy(model, tokenizer, max_new)
        preds = PR.tier2_predictions(policy, tokenizer, prompts, labelgen, ident["model_id"], tech, run.seed)
        recheck_adapter(run)
        PR.RO.verify_labelgen(lg, registries)
        PR.check_snapshots(snapshots, recs, snaps)
        extra = {"labelgen": lg, "gate_pinned": gate_pinned, "registries_used": registries,
                 "snapshots": str(Path(snapshots).resolve()), **snaps}
    seconds = time.perf_counter() - t0
    HO.guard_predictions(heldout, preds)
    if vcfg.get("confirmatory") is not True:
        why = why + [f"the validation run records confirmatory {vcfg.get('confirmatory')!r}"]
    pbytes = HO.predictions_bytes(preds)
    m = HO.build_manifest(val=val, analysis=analysis, heldout=heldout, preds_bytes=pbytes,
                          inherited={k: vcfg[k] for k in HELDOUT_INHERIT if k in vcfg}, confirmatory=not why,
                          not_confirmatory_because=why, prompt_text=ptext, repo_dir=repo_dir, started=started,
                          seconds=seconds, gpu_hours=seconds / 3600 if resolved == "cuda" else 0.0,
                          extra={**extra, "training_prompt_sha256_now": train_prompt_sha, "versions": PR.versions(),
                                 "model_injected": injected,
                                 "device": L.device_record(device, resolved, L.base_dtype(base))})
    return HO.write(rd, pbytes, m)


def main(argv=None, **inject) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run", help="the training run's output directory (manifest.json, adapter/); not in held-out mode")
    ap.add_argument("--out", required=True)
    ap.add_argument("--val", help="tier 1: <split>/tier1/val.jsonl")
    ap.add_argument("--tasks", help="tier 2: <split>/tier2/val.jsonl")
    ap.add_argument("--snapshots", help="tier 2: the snapshots directory")
    ap.add_argument("--labelgen", help="tier 2: labelgen built at STUDY.lock's di_agent_commit (tools + gate)")
    ap.add_argument("--explain-prompt", help="tier 2: the filled explain-v2 prompt the run was trained with")
    ap.add_argument("--max-new-tokens", type=int, default=PR.TIER2_MAX_NEW_TOKENS, help="tier 2: per turn")
    ap.add_argument("--device", default="auto", choices=C.DEVICES)
    ap.add_argument("--reasoning-cap", type=int, default=REASONING_CAP,
                    help="tier-1 distill-reasoning (D-19(ii)): the most reasoning tokens before the letter")
    ap.add_argument("--require-confirmatory", action="store_true",
                    help="refuse a run that would not be confirmatory (before any model work)")
    ap.add_argument("--validation-run", help="held-out mode (P-07b): the selected scored run directory (<run>-val)")
    ap.add_argument("--analysis-manifest", help="held-out mode: the analysis run's manifest (selected_configs)")
    ap.add_argument("--heldout", help="held-out mode: the frozen held-out file to score")
    ap.add_argument("--heldout-split", choices=HO.SPLITS, help="held-out mode: which split --heldout is")
    ap.add_argument("--real-candidates", help="held-out mode, real tier 2: the frozen candidates.jsonl")
    a = ap.parse_args(argv)
    if a.validation_run or a.analysis_manifest or a.heldout or a.heldout_split or a.real_candidates:
        if a.run or a.val or a.tasks or a.require_confirmatory or a.reasoning_cap != REASONING_CAP \
                or a.max_new_tokens != PR.TIER2_MAX_NEW_TOKENS:
            ap.error("held-out mode takes its checkpoint, data and decoding from --validation-run; give only "
                     "--validation-run, --analysis-manifest, --heldout, --heldout-split, --out, --device (tier 2: "
                     "--snapshots, --labelgen, --explain-prompt; real tier 2: --real-candidates)")
        if not (a.validation_run and a.analysis_manifest and a.heldout and a.heldout_split):
            ap.error("held-out mode needs --validation-run, --analysis-manifest, --heldout and --heldout-split")
        try:
            index = score_heldout(a.validation_run, a.analysis_manifest, a.heldout, a.heldout_split, a.out,
                                  device=a.device, real_candidates=a.real_candidates, labelgen=a.labelgen,
                                  snapshots=a.snapshots, explain_prompt=a.explain_prompt, **inject)
        except Refused as e:
            print(f"score_checkpoint: {e}", file=sys.stderr)
            return 2
        print(json.dumps(index, indent=1, sort_keys=True))
        return 0
    if not a.run:
        ap.error("--run is required (or held-out mode: --validation-run ...)")
    try:
        index = score(a.run, a.out, val=a.val, tasks=a.tasks, snapshots=a.snapshots, labelgen=a.labelgen,
                      explain_prompt=a.explain_prompt, device=a.device, max_new_tokens=a.max_new_tokens,
                      require_confirmatory=a.require_confirmatory, reasoning_cap=a.reasoning_cap, **inject)
    except Refused as e:
        print(f"score_checkpoint: {e}", file=sys.stderr)
        return 2
    print(json.dumps(index, indent=1, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
