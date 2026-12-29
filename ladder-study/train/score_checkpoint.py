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
(``enable_thinking=False``), template flags and the template's sha256 recorded. A ``distill`` arm of variant
``reasoning`` was trained with thinking on; it is scored with thinking off, as di-agent's decision tier runs it
(the letter rule reads the first generated token), and the manifest says so (``thinking_note``).

Predictions: tier 1 as ``prompting``'s ``prompting-zeroshot`` records and tier 2 as its ``prompting-cite``
records, but ``technique`` = the arm (``arm_technique``: the training technique, ``sft`` | ``dpo`` | ``grpo``, and
for distillation ``distill-answer`` | ``distill-reasoning``, as ``loop.default_run_id`` names the arm, so the two
distillation arms never share a harness group) and ``seed`` = the training run's seed (the model seed, SCHEMA.md).
``model_id`` is the student repo (the injected identity in tests). Run id ``<training run_id>-val``; outputs
``<out>/<run id>/{predictions.jsonl, summary.json, manifest.json}`` and the index ``<out>/score-<run id>.json``.

Manifest ``config``: everything ``prompting`` records for the variant, plus ``lineage``: the training run's run_id,
run_dir, manifest sha256 (of its bytes as read), technique, distill_variant, tier, seed, student, adapter_sha256,
gpu_hours, budget, device, git commit, datasets (paths and sha256 from its manifest), prompt_sha256,
teacher_version_id and ``warm_start`` record (or null). ``confirmatory`` and the reasons it is not.

``confirmatory`` (the training manifest does not record one; decided here, ``confirmatory_status``): true only when
all hold -- the base was loaded by this runner from the pin (not injected); the student is ``student_1_7b`` (plan:
"Stage-1 size: 1.7B for every LLM technique"); the run did not train on mps (an mps run is allowed and scored as a
smoke run: its hours are not CSC GPU-hours, ``loop.MPS_BUDGET_NOTE``); a DPO/GRPO run records its warm start; the
training manifest lists no dataset changed since read; a tier-2 SFT run's gold trajectories were built with the
pinned labelgen (its ``data.gate_pinned`` is not false); at tier 2 the scoring gate is the pinned release. The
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
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
import types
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
import loop as L  # noqa: E402
import manifest as MF  # noqa: E402
import prompts as P  # noqa: E402
import sft  # noqa: E402
import tier1_llm as T1  # noqa: E402

T = PR.T
Refused = PR.Refused
TASK = "P-09"
CONFIRMATORY_STUDENT = PR.DEFAULT_STUDENT  # plan: "Stage-1 size: 1.7B for every LLM technique"
CALIBRATION = "none"
CALIBRATION_NOTE = ("raw model probabilities (tier 1: letter probabilities; tier 2 is scored by its gated answer); "
                    "P-06 (Task 1.9) temperature-scales every tier-1 model on val")
THINKING_NOTE = ("distill-reasoning was trained with thinking on; scored with thinking off as di-agent's decision "
                 "tier runs (the letter rule reads the first generated token)")
CONFIRMATORY_RULE = (
    "true only when: the base is the STUDY.lock pin loaded by this runner (not injected); student is "
    f"{CONFIRMATORY_STUDENT}; the run did not train on mps; a dpo/grpo run records its warm start; no training "
    "dataset changed since read; a tier-2 SFT run's gold trajectories used the pinned labelgen; at tier 2 the "
    "scoring gate is the pinned release. The training run's full verification is a precondition (else refused)")


@dataclass(frozen=True)
class TrainedRun:
    """A training run verified by ``verify_training_run``."""
    run_dir: str
    adapter_dir: str
    manifest: dict
    manifest_sha256: str
    adapter_sha256: str
    pin: C.Student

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
        T.validate_manifest(m)
        T.validate_heldout(m)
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
    return TrainedRun(str(rd.resolve()), str(adir.resolve()), m, hashlib.sha256(mbytes).hexdigest(), recorded, pin)


def confirmatory_status(run: TrainedRun, injected: bool, scoring_gate_pinned: Optional[bool]) -> tuple[bool, list]:
    """(confirmatory, the reasons it is not) -- module docstring. ``scoring_gate_pinned`` is None at tier 1."""
    m = run.manifest
    why = []
    if injected:
        why.append("the base model was injected (tests), not the STUDY.lock pin loaded by this runner")
    if run.student != CONFIRMATORY_STUDENT:
        why.append(f"student {run.student} is not the Stage-1 size {CONFIRMATORY_STUDENT}")
    if run.trained_on == "mps":
        why.append("trained on mps: a smoke run (its hours are not CSC GPU-hours)")
    if m["technique"] in C.WARM_STARTED and not isinstance(m.get("warm_start"), dict):
        why.append(f"a {m['technique']} run without a warm_start record")
    if m.get("datasets_changed_since_read"):
        why.append(f"training datasets changed since read: {m['datasets_changed_since_read']}")
    if (m.get("data") or {}).get("gate_pinned") is False:
        why.append("the training data were built with an unpinned labelgen (data.gate_pinned false)")
    if scoring_gate_pinned is False:
        why.append("the scoring gate is not the pinned labelgen release")
    return not why, why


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
            "warm_start": m.get("warm_start")}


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
          model=None, tokenizer=None, repo_dir=PR.STUDY.parent, allow_unpinned_gate: bool = False) -> dict:
    """Score the checkpoint in ``run_dir`` on val (``val`` at tier 1; ``tasks`` + ``snapshots`` + ``labelgen`` at
    tier 2). ``model``/``tokenizer`` inject the base (tests); ``allow_unpinned_gate`` is ``rollout.require_pinned``'s
    test-only escape hatch (never a flag)."""
    return PR._guarded(lambda: _score(run_dir, out_dir, val, tasks, snapshots, labelgen, explain_prompt, device,
                                      max_new_tokens, require_confirmatory, model, tokenizer, repo_dir,
                                      allow_unpinned_gate))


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
           require_confirmatory, model, tokenizer, repo_dir, allow_unpinned_gate) -> dict:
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
    train_prompt_sha = check_prompt(run, explain)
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
    started, t0 = PR._now(), time.perf_counter()
    common_cfg = {"task": TASK, "tier": tier, "technique": tech, "confirmatory": confirmatory,
                  "confirmatory_rule": CONFIRMATORY_RULE, "not_confirmatory_because": not_why,
                  "student": run.student, "lineage": lineage(run), "training_prompt_sha256": train_prompt_sha,
                  "calibration": CALIBRATION, "calibration_note": CALIBRATION_NOTE,
                  "seed_dependence": PR.SEED_DEPENDENCE + "; seed = the training run's seed (the model seed)",
                  "versions": PR.versions(), "device": L.device_record(device, resolved, L.base_dtype(base)),
                  "model_injected": injected, "adapter": {"dir": run.adapter_dir, "sha256": run.adapter_sha256,
                                                          "trainable": False}}
    if run.manifest["config"].get("distill_variant") == "reasoning":
        common_cfg["thinking_note"] = THINKING_NOTE
    if tier == 1:
        local = PR.LocalModel(model, tokenizer)
        be = T1.LogprobsBackend(ident["model_id"], post=local.post, keep_alive=None, shots=None,
                                top_logprobs=PR.TOP_LOGPROBS)
        preds = [{**PR.tier1_prediction(r, ident["model_id"], tech, be.decide(r)), "seed": run.seed} for r in recs]
        seconds = time.perf_counter() - t0
        recheck_adapter(run)
        summary, _ = H.evaluate(H.load_dataset([path]), preds)
        PR.check_scored(summary, len(recs), run_id)
        cfg = {**common_cfg, "variant": "zeroshot", "renderer": sft.RENDERER,
               "prompt": P.DECIDE_PROMPT + "/" + sft.RENDERER,
               "decoding": {"greedy": True, "temperature": 0, "max_tokens": 1, "top_logprobs": PR.TOP_LOGPROBS},
               "chat_template": PR.template_record(tokenizer, False), "letter_rule": PR.LETTER_RULE,
               "n_val": len(recs)}
        plan = PR._plan(out, run_id, tech, 1, ident, cfg, preds, [path], read_hashes, started, seconds, resolved,
                        PR.tier1_prompt_text("zeroshot", None), [], repo_dir, None, seed=run.seed)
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
        cfg = {**common_cfg, "variant": PR.TIER2_VARIANT,
               "prompts": "tier2_llm.task_prompts(cite) via rollout.tier2_prompt",
               "explain_prompt_sha256": hashlib.sha256(explain.encode("utf-8")).hexdigest() if explain else None,
               "decoding": {"greedy": True, "temperature": 0, "max_new_tokens": max_new_tokens},
               "chat_template": PR.template_record(tokenizer, True),
               "tool_budget": {"review": P.REASON_MAX_CALLS, "explain": P.EXPLAIN_MAX_CALLS},
               "labelgen": lg, "gate_pinned": gate_pinned,
               "registries": {r: sorted(t["function"]["name"] for t in PR.RO.offered_tools(labelgen, r))
                              for r in registries},
               "snapshots": str(Path(snapshots).resolve()), **snaps, "n_tasks": len(recs),
               "by_task": {k: sum(1 for t in recs if t.get("task", "review") == k) for k in ("review", "explain")}}

        def after_scoring():  # the gate that scored the written summary is the recorded one; the snapshots too
            PR.RO.verify_labelgen(lg, registries)
            PR.check_snapshots(snapshots, recs, snaps)

        plan = PR._plan(out, run_id, tech, 2, ident, cfg, preds, [path], read_hashes, started, seconds, resolved,
                        PR.tier2_prompt_text(explain, labelgen, registries),
                        ["--snapshots", snapshots, "--gate-bin", labelgen], repo_dir, after_scoring, seed=run.seed)
    return PR._write(out, [plan], {"task": TASK, "tier": tier, "training_run": lineage(run)["run_id"],
                                   "training_run_dir": run.run_dir, "datasets": read_hashes, "runs": []},
                     index_name(run_id), len(recs))


def main(argv=None, **inject) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run", required=True, help="the training run's output directory (manifest.json, adapter/)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--val", help="tier 1: <split>/tier1/val.jsonl")
    ap.add_argument("--tasks", help="tier 2: <split>/tier2/val.jsonl")
    ap.add_argument("--snapshots", help="tier 2: the snapshots directory")
    ap.add_argument("--labelgen", help="tier 2: labelgen built at STUDY.lock's di_agent_commit (tools + gate)")
    ap.add_argument("--explain-prompt", help="tier 2: the filled explain-v2 prompt the run was trained with")
    ap.add_argument("--max-new-tokens", type=int, default=PR.TIER2_MAX_NEW_TOKENS, help="tier 2: per turn")
    ap.add_argument("--device", default="auto", choices=C.DEVICES)
    ap.add_argument("--require-confirmatory", action="store_true",
                    help="refuse a run that would not be confirmatory (before any model work)")
    a = ap.parse_args(argv)
    try:
        index = score(a.run, a.out, val=a.val, tasks=a.tasks, snapshots=a.snapshots, labelgen=a.labelgen,
                      explain_prompt=a.explain_prompt, device=a.device, max_new_tokens=a.max_new_tokens,
                      require_confirmatory=a.require_confirmatory, **inject)
    except Refused as e:
        print(f"score_checkpoint: {e}", file=sys.stderr)
        return 2
    print(json.dumps(index, indent=1, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
