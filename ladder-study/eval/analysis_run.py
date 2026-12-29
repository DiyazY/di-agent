"""P-07a: the Stage-1 analysis run (plan Task 1.10), in two phases bound by one ledger.

    # phase 1: score every held-out file once, run every test; Gate 1 not final (audit pending)
    python ladder-study/eval/analysis_run.py score --manifest results/stage1/manifest.json \
        --study-lock ladder-study/STUDY.lock --inputs results/stage1/inputs.json --gate-bin <pinned labelgen>
    # audit.py sample (draw seed and model seed from the manifest's config.audit) and rating, then
    # phase 2: re-derive the draw, recompute the audit score, recompute from phase 1's rows (no re-scoring)
    python ladder-study/eval/analysis_run.py audit --manifest results/stage1/manifest.json \
        --study-lock ladder-study/STUDY.lock --audit-key <key.json> --blinded <blinded.jsonl> --flags <flags.jsonl> \
        [--audit-score <audit.py score output>] --gate-bin <the same labelgen>

Everything lives in the study's one results directory, ``R`` = ``<STUDY.lock's directory>/results/stage1`` (fixed:
the lock must be the harness's own), and the analysis manifest must sit under ``R``: the ledger
``R/analysis-ledger.jsonl``, ``R/analysis-items/`` (every scored file's harness rows, listed with their sha256 in the
phase-1 record's ``items_files``), ``analysis-phase1.json`` + ``report-phase1.md``, and after phase 2
``analysis.json`` + ``report.md`` (the plan's ``results/stage1/report.md``). Each is write-once. Configuration ids
must match ``ID_RE`` (``[A-Za-z0-9_-]+``; they name files: an id like ``qwen3-1.7b`` is refused, a dot goes in a
field) and seed keys must be canonical integers, checked before the ledger exists. The module computes nothing the
other modules compute: it wires ``harness``, ``calibrate.apply_T_all``, ``gate1``, ``h4``, ``stats``, ``track`` and
``audit`` and refuses inputs that would make the wiring wrong. CLI exit 2 on a refusal, with a message and no
traceback.

Frozen plan text implemented (``small-models-review-ladder-plan.md``, frozen 2026-12-04; quoted in ``PLAN``):
Task 1.10 (all five bullets); Gate 1; §Falsification thresholds rows H1, H2, H4; §Multiplicity (Holm, Selection,
Scope); §Primary metrics (tier 1); §Pre-registered secondary analyses (strata incl. mixed-name-cell, calibration,
gate-gaming audit, generator sensitivity); §Budgets (seeds, matched budget); Task 1.8 (H2's RL arm, the exploratory
GRPO-from-distill arm); the tracking rule "test predictions are scored once ... in a separate analysis run that names
them". Decisions applied: D-13, D-15, D-16, D-17, D-19(ii), D-20. Open decisions as parameters with no silent
default: D-25(a) ``h2_comparator``, D-26 ``h4_include_classical``, D-24 ``d24_tier2_distill_reasoning``; D-25(b)
``h4_rule`` (default ``d13`` as gate1 has it).

**Score once, per study (tamper-evident, not tamper-proof).** Before any held-out file is read, phase 1 creates
``R/analysis-ledger.jsonl`` with ``O_CREAT|O_EXCL``. Once any phase 1 has started there, every further phase 1 is
refused, whatever the manifest, and a manifest outside ``R`` is refused, so no second run can be made beside the
canonical one in the same study checkout. Every attempt appends its start (input digests, gate) and its end
(completed with the record and items digests, or refused at step X after scoring N files, with the message; an
interrupt is recorded too, a SIGKILL leaves a start without an end, which phase 2 treats as "phase 1 did not
complete"). Lines are hash-chained (``prev_sha256``). Phase 2 accepts only phase-1 start → phase-1 completed followed
by phase-2 attempts, cross-checks the phase-1 record's digest, inputs and items list against the ledger, re-hashes
the items, never scores, asserts that its recomputed non-audit results equal phase 1's, may be retried after a
refusal and is refused once completed. Each record holds the STUDY.lock sha256 and the ledger's sha256 when it was
written. Residual risk, procedural: copying the whole study tree (or deleting the ledger) and running again is not
detectable here; the ledger and records are committed with the study's private log, which is the audit trail. A
mechanical failure after scoring burns the run; recovery is a logged deviation (a new ledger with the old one kept).

**Two phases (the audit).** ``audit.py sample`` draws from harness items-out rows of one ``(model_id, technique)``
per arm, so it needs this run's scored rows first. The draw seed and the audited model seed are the analysis
manifest's ``config.audit`` (fixed before phase 1), with the approved rubric's sha256. Phase 2 checks the key
(arms named exactly ``rl`` and ``distill``, so one draw; n = 100, ``allow_heldout``, that rubric, the frozen tier-2 file, no real data, those seeds, each arm = H2's arm at that model seed with phase 1's
items file and scored predictions), re-derives the draw with ``audit.sample`` and refuses a different item set,
recomputes the score with ``audit.score`` from the key, blinded and flags files (a given score file must equal it),
and uses that score. A confirmatory Gate-1 record exists only after phase 2.

**Confirmatory status propagates.** The Gate-1 block is labelled non-confirmatory (with every reason) when any run
it uses (H2's arms, H4's configurations; validation run or held-out generation manifest) records ``confirmatory``
other than true (every runner records it, train/classical.py included since P-07b), the gate is not the
pinned release or was injected, D-24 is ``a`` for an arm it uses, or the audit is pending (phase 1).

STUDY.lock keys read (``LOCK_KEYS``, ``SNAPSHOT_LOCK_KEYS``): ``real_set_candidates_sha256``,
``real_set_tier2_tasks_sha256``, ``real_set_snapshots_sha256`` (``realset/README.md`` *Freeze procedure*), and six for
the simulated sets that STUDY.lock does not hold yet (``sim_test_tier{1,2}_sha256``, ``sens_test_tier{1,2}_sha256``,
``sim_test_snapshots_sha256``, ``sens_test_snapshots_sha256``): until they are added (a lock-only commit, a logged
deviation), every run is refused. Snapshot sets are hashed by the freeze procedure's rule (``snapshot_set_sha256``).

Not here (P-07): figures (``results/stage1/figures/``) and real Explain items, which the harness refuses until it
checks them against ``real_set_tier2_tasks_sha256``; the real tier-2 file is hashed against the lock and only its
review tasks are scored.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import shutil
import sys
import tempfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import numpy as np

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
for _d in (HERE, STUDY / "track"):
    if str(_d) not in sys.path:
        sys.path.insert(0, str(_d))
if str(STUDY / "pilot") not in sys.path:
    sys.path.append(str(STUDY / "pilot"))

import audit as A  # noqa: E402
import calibrate as CAL  # noqa: E402
import gate1 as G1  # noqa: E402
import h4 as H4  # noqa: E402
import harness as H  # noqa: E402
import metrics as M  # noqa: E402
import stats as S  # noqa: E402
import track as T  # noqa: E402
from gate import GateError, GateUnavailable, LabelgenGate  # noqa: E402

TASK = "1.10"
SPLITS = ("test_sim", "real", "sensitivity")
TRAINED_TECHNIQUES = frozenset({"sft", "distill-answer", "distill-reasoning", "dpo", "grpo"})
REGISTERED_SEEDS = G1.REGISTERED_SEEDS  # §Budgets "Seeds: 5 in Stage 1"; Tasks 1.5-1.8 "5 seeds"
MODEL_CLASSES = ("llm", "classical")
H1_POPULATION = ("pod_pod_same", "pod_node_same", "pod_node_cross", "node_node")  # plan row H1
AUDIT_N = 100  # §Pre-registered secondary analyses: "100 random test answers per tier-2 arm"
D24_OPTIONS = {"a": "thinking off, not confirmatory (P-09's current setting)", "b": "thinking on, confirmatory"}
LOCK_KEYS = {
    ("test_sim", 1): "sim_test_tier1_sha256", ("test_sim", 2): "sim_test_tier2_sha256",
    ("sensitivity", 1): "sens_test_tier1_sha256", ("sensitivity", 2): "sens_test_tier2_sha256",
    ("real", 1): "real_set_candidates_sha256", ("real", 2): "real_set_tier2_tasks_sha256",
}
SNAPSHOT_LOCK_KEYS = {"test_sim": "sim_test_snapshots_sha256", "sensitivity": "sens_test_snapshots_sha256",
                      "real": "real_set_snapshots_sha256"}
# what a held-out generation manifest must repeat from its validation run's config (when the validation run has it)
COMPARED_CONFIG = ("variant", "reading", "decoding", "chat_template", "checkpoint_id", "student", "letter_rule",
                   "renderer", "prompt")
HELDOUT_MANIFEST_FIELDS = (
    "a valid track manifest, status finished, analysis_run true (track.validate_heldout)",
    "datasets: exactly the split's frozen file (sha256 equal)",
    "config.predictions_sha256 = the predictions file's sha256",
    "model_id, technique, seed, tier, prompt_sha256, student_checkpoint_id/revision = the validation run's",
    "config.validation_run = {run_id, manifest_sha256} of the validation run",
    "config.confirmatory: a boolean",
    "required on both sides and equal: model_id, technique, prompt_sha256; LLM: base (student pin) and "
    "config.chat_template.kwargs.enable_thinking; tier-1 LLM: config.reading; trained: config.adapter.sha256",
    f"config.{{{', '.join(COMPARED_CONFIG)}}} equal to the validation run's where it records them",
    "config.calibration starting with 'none' (raw predictions; T_all is applied here)",
    "config.analysis_manifest.sha256 and selected_configs_file.sha256 = this analysis manifest's (generated under it)",
)
PHASE1_RECORD, PHASE1_REPORT = "analysis-phase1.json", "report-phase1.md"
FINAL_RECORD, FINAL_REPORT = "analysis.json", "report.md"
ITEMS_DIR = "analysis-items"
LEDGER_NAME = "analysis-ledger.jsonl"
RESULTS_SUBDIR = ("results", "stage1")  # the study's one results directory, under STUDY.lock's directory
ID_RE = re.compile(r"[A-Za-z0-9_-]+")  # configuration ids end up in file names: no dots, slashes or separators
GENESIS = hashlib.sha256(b"").hexdigest()  # the previous-line digest of the ledger's first line
SHA_RE = re.compile(r"[0-9a-f]{64}")

PLAN = {
    "task_1_10": ["Evaluate all models on simulated held-out families and on the frozen real set",
                  "Test H2 and H4 exactly as pre-registered (H4 on the Stage-1 configurations, simulated held-out "
                  "vs real)",
                  "Report the Stage-1 tier-1 comparison against GBT as a preliminary H1 view (H1 itself is tested "
                  "at Gate 2)",
                  "Record the best tier-1 LLM and the best tier-2 LLM (these go to Stage 3 for H3 regardless of "
                  "Gate 2)",
                  "Identify the top 2–3 techniques per tier"],
    "gate_1": "H2 and H4 outcomes recorded in `knowledge/_meta/log.md`; decide (with supervisor) which techniques "
              "go to Stage 2 and whether the headline-paper draft starts",
    "H2": G1.H2_RULE,
    "H4": "H4 | Kendall τ-b between rankings (seed-averaged scores) of the same Stage-1 configurations (technique × "
          "prompt variant) on simulated held-out vs real, per tier; tier 1's simulated scores reweighted to the "
          "real `h1_stratum` mix, tier 2 unweighted; exact one-sided permutation p | for both tiers: τ-b ≥ 0.6 "
          "**and** p < 0.05 (Holm within Gate 1 with H2) | for either tier: p ≥ 0.05 ... Otherwise ... H4 is "
          "**partial**",
    "H1": "H1 | For **every** tier-1 LLM arm X of Stages 1–2 (intersection-union, no selection step): ΔF1 = F1(X) − "
          "F1(GBT) and ΔBrier = Brier(GBT) − Brier(X) on the real H1 population (`pod_pod_same`, `pod_node_same`, "
          "`pod_node_cross`, `node_node`); latency ratio on RPi4 and Jetson 8 GB (Task 2.2)",
    "real_intervals": "All real-set intervals use a **clustered bootstrap** (10 000 resamples; sessions resampled, "
                      "then planted configurations within session).",
    "multiplicity": G1.MULTIPLICITY_RULE,
    "selection": "**Selection:** H3's and H5's \"best\" model is chosen on simulated validation data (training "
                 "families) and then tested once with a fixed paired test; H1 has no selection step.",
    "scope": G1.SCOPE_RULE,
    "interval": G1.INTERVAL_RULE,
    "audit": G1.AUDIT_RULE,
    "sensitivity": "Generator sensitivity (exploratory): H1's GBT and best-LLM arms and H2's two arms on the "
                   "`--hidden-exact-p 0` held-out set.",
    "secondaries": "Reported for every stage they apply to; not hypothesis tests. Strata: every tier-1 metric per "
                   "`h1_stratum` and for the mixed-name-cell stratum ... Calibration: bias-corrected ECE for every "
                   "tier-1 model; ECE and Brier for every RL arm in both tiers.",
    "seeds": "Seeds: 5 in Stage 1",
    "matched_budget": "Matched budget: every Stage-1 LLM arm gets the same **total** GPU-hour cap ... DPO and RL "
                      "start from the Task 1.5 gold-label SFT checkpoint (never from the distilled model)",
    "exploratory_arm": "Exploratory extra arm: GRPO from the Task 1.6 distilled checkpoint (not part of H2)",
    "tier1_primary": "Tier 1: macro-F1 of the forced binary choice and the **Brier score** of P(causal) ... "
                     "Forced choice = P(causal) ≥ 0.5 ... **Brier score** (after 2-fold scenario-disjoint "
                     "temperature scaling on validation) is H1's calibration criterion",
    "once": "test predictions are scored once, for the configurations selected on validation, in a separate "
            "analysis run that names them",
}
DECISIONS = {
    "D-13": G1.D13_RULE,
    "D-15": "H1's CI bounds are two-sided (hold at the 0.975 quantile, refutation at 1 − α/(2(2K+1))).",
    "D-16": "one temperature per model refitted on all validation, applied to its test/real predictions "
            "(calibrate.apply_T_all).",
    "D-17": "H4 tier-1 ranking by macro-F1; the Brier rank is secondary/descriptive.",
    "D-19(ii)": "the reasoning-distilled tier-1 model is evaluated with thinking on, the letter read after the "
                "reasoning ends, reported as its own condition.",
    "D-20": "at A-12 the real tier-2 task file is hashed into STUDY.lock (real_set_tier2_tasks_sha256).",
}
OPEN_DECISIONS = {
    "D-25(a)": "H2's distillation comparator: the required `h2_comparator` input, equal to the analysis manifest's "
               "config.h2_comparator (no default).",
    "D-25(b)": "H4 overlap reading: `h4_rule`, default 'd13' as gate1 has it; both verdicts are reported.",
    "D-24": "tier-2 distill-reasoning scoring: required `d24_tier2_distill_reasoning` when such a configuration is "
            "selected; it must agree with the runs' recorded thinking mode.",
    "D-26": "H4 'Stage-1 configurations (technique × prompt variant)': whether the classical configurations are "
            "in H4 is the required `h4_include_classical` (no default).",
    "exploratory_arm": "The exploratory GRPO-from-distill arm (selected_configs `exploratory: true`, or a GRPO run "
                       "warm-started from anything but SFT) is excluded from H2, H4 and selection unless "
                       "`include_exploratory_arms` is true (default false, recorded).",
    "top_techniques_rule": "The plan does not say on which data the top 2–3 techniques are identified; they are "
                           "ranked on validation (no selection on test), each technique by its best validation "
                           "configuration; prompt variants collapse into their technique (`technique_family`); "
                           "whether 2 or 3 go to Stage 2 is the Gate-1 decision.",
    "best_llm_metric": "Best LLM on validation by the tier's primary ranking metric: tier 1 macro-F1 (D-17's "
                       "reading), tier 2 tier2_review grounded-correct (H2's endpoint).",
    "seed_values": "The plan fixes the seed count (5), not the values; every trained configuration of a tier must "
                   "use the same 5 seed values.",
    "audit_seed": "audit.py treats an arm as one (model_id, technique), and P-09's model_ids are per checkpoint, so "
                  "the audit samples one seed's checkpoint per H2 arm; which seed is the audit key's choice and is "
                  "recorded.",
    "simulated_lock_keys": "STUDY.lock has no keys for the simulated test, sensitivity and snapshot sets; this run "
                           "reads sim_test_tier{1,2}_sha256, sens_test_tier{1,2}_sha256, sim_test_snapshots_sha256 "
                           "and sens_test_snapshots_sha256, to be added in a lock-only commit (a logged deviation).",
    "forced_choice_check": "n_forced_choice_changed_by_T_all is recorded per file and any non-zero count is put in "
                           "report.md; the plan says nothing about it, so it is not a refusal.",
}


class Refused(RuntimeError):
    """An input the analysis run refuses; the message names the guard."""


# --- small helpers --------------------------------------------------------------------------------------------------

def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _read(path, what: str) -> bytes:
    try:
        return Path(path).read_bytes()
    except (OSError, TypeError) as e:
        raise Refused(f"cannot read {what} {path}: {e}") from e


def _loads(data: bytes, where: str):
    """Strict JSON (repeated keys refused) from exactly the bytes that were hashed."""
    try:
        return A.strict_loads(data.decode("utf-8"), where)
    except (A.AuditError, UnicodeDecodeError) as e:
        raise Refused(f"{where}: not readable strict JSON ({e})") from e


def _json_file(path, what: str) -> tuple:
    data = _read(path, what)
    return _loads(data, f"{what} {path}"), _sha(data)


def _jsonl(path: str, data: bytes) -> list:
    try:
        return H._parse_jsonl_bytes(path, data)
    except H.DataError as e:
        raise Refused(str(e)) from e


def _resolved(path) -> str:
    return str(Path(path).resolve())


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def lock_sha256(lock_text: str, key: str, lock_path: str = "STUDY.lock") -> str:
    """The sha256 a STUDY.lock line ``<key>: <64 hex>`` pins, by the harness's rule for
    ``real_set_candidates_sha256``: every line starting with the key must be well formed, repeated lines must agree,
    at least one must exist."""
    pat = re.compile(rf"^\s*{re.escape(key)}:\s*([0-9a-fA-F]{{64}})\s*$")
    values = []
    for line in lock_text.splitlines():
        if line.lstrip().startswith(key + ":"):
            m = pat.fullmatch(line)
            if not m:
                raise Refused(f"frozen digest: invalid {key} line in {lock_path}")
            values.append(m.group(1).lower())
    if not values:
        raise Refused(f"frozen digest: no {key} in {lock_path} (the file is not frozen in STUDY.lock)")
    if len(set(values)) != 1:
        raise Refused(f"frozen digest: ambiguous {key} in {lock_path}")
    return values[0]


def snapshot_set_sha256(directory: str) -> str:
    """The freeze procedure's snapshot-set hash (``realset/README.md``): from the directory's parent,
    ``find <dir> -type f -name '*.json' | LC_ALL=C sort | xargs shasum -a 256 | shasum -a 256``. A symbolic link
    is refused (``find -type f`` would not cover it)."""
    root = Path(directory)
    if not root.is_dir() or root.is_symlink():
        raise Refused(f"snapshots: {directory} is not a directory")
    rels = []
    for p in root.rglob("*"):
        if p.is_symlink():
            raise Refused(f"snapshots: {p} is a symbolic link; the frozen hash does not cover it")
        if p.is_file() and p.name.endswith(".json"):
            rels.append(f"{root.name}/{p.relative_to(root).as_posix()}")
    lines = "".join(f"{_sha((root.parent / r).read_bytes())}  {r}\n" for r in sorted(rels, key=lambda s: s.encode()))
    return _sha(lines.encode())


def _clean(x):
    """JSON-safe: gate1's _jsonable, then non-finite floats as null."""
    x = G1._jsonable(x)
    if isinstance(x, float) and not math.isfinite(x):
        return None
    if isinstance(x, dict):
        return {k: _clean(v) for k, v in x.items()}
    if isinstance(x, list):
        return [_clean(v) for v in x]
    return x


def _write_once(path: Path, text: str) -> str:
    """Atomic write-once: a temporary file in the same directory, linked to ``path`` (fails if it exists)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}-", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        try:
            os.link(tmp, path)
        except FileExistsError as e:
            raise Refused(f"once only: {path} appeared while the run computed; nothing written") from e
    finally:
        Path(tmp).unlink(missing_ok=True)
    return _sha(text.encode("utf-8"))


def technique_family(technique: str) -> str:
    """Prompt variants collapse into their technique for the "top techniques" ranking (plan: "technique × prompt
    variant"): prompting-zeroshot/4shot/constrained/cite → prompting; distill-answer/reasoning → distill;
    classical-* → classical; otherwise the technique itself."""
    for fam in ("prompting", "distill", "classical"):
        if technique == fam or technique.startswith(fam + "-"):
            return fam
    return technique


# --- the ledger -----------------------------------------------------------------------------------------------------

class Ledger:
    """Append-only, hash-chained JSON lines at the study's one ledger path (module docstring, *Score once*): every
    line carries ``prev_sha256``, the sha256 of the previous line's bytes (``GENESIS`` for the first), so a line
    edited, removed or inserted by hand breaks the chain unless every later line is rewritten too."""

    def __init__(self, path: Path):
        self.path = path

    @classmethod
    def create(cls, path: Path, start: dict) -> "Ledger":
        try:
            fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
        except FileExistsError as e:
            raise Refused(f"once only: {path} exists; this study has already been scored") from e
        os.close(fd)
        led = cls(path)
        led.append(start)
        return led

    def _lines(self) -> list:
        data = _read(self.path, "ledger")
        return [ln for ln in data.split(b"\n") if ln]

    def append(self, event: dict) -> None:
        lines = self._lines()
        prev = _sha(lines[-1]) if lines else GENESIS
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(_clean({"at": _now(), **event, "prev_sha256": prev}), sort_keys=True) + "\n")
            f.flush()
            os.fsync(f.fileno())

    def events(self) -> list:
        """The events, after checking the hash chain."""
        out, prev = [], GENESIS
        for n, ln in enumerate(self._lines(), 1):
            e = _loads(ln, f"ledger {self.path} line {n}")
            if not isinstance(e, dict) or e.get("prev_sha256") != prev:
                raise Refused(f"ledger: {self.path} line {n} breaks the hash chain (edited, removed or inserted)")
            out.append(e)
            prev = _sha(ln)
        return out

    def sha256(self) -> str:
        return _sha(_read(self.path, "ledger"))


def results_dir(lock_path: str) -> Path:
    """The study's one results directory: ``<STUDY.lock's directory>/results/stage1`` (the lock is the harness's
    own, so this is fixed per study checkout)."""
    return Path(lock_path).resolve().parent.joinpath(*RESULTS_SUBDIR)


def check_manifest_location(manifest_path: str, rdir: Path) -> None:
    try:
        Path(manifest_path).resolve().relative_to(rdir)
    except ValueError as e:
        raise Refused(f"once only: the analysis manifest {manifest_path} is not under the study's results directory "
                      f"{rdir}; the analysis run (and its one ledger) lives there") from e


# --- spec shape (every malformed spec is a Refused, never a traceback) ----------------------------------------------

def _type(x, types, where: str, nullable: bool = False):
    if x is None and nullable:
        return x
    if types is int:
        ok = isinstance(x, int) and not isinstance(x, bool)
    elif types is bool:
        ok = isinstance(x, bool)
    else:
        ok = isinstance(x, types)
    if not ok:
        raise Refused(f"inputs: {where} must be {types.__name__}{' or null' if nullable else ''}, got "
                      f"{type(x).__name__}")
    return x


def _keys(d: dict, required: set, optional: set, where: str) -> None:
    missing, unknown = sorted(required - set(d)), sorted(set(d) - required - optional)
    if missing or unknown:
        raise Refused(f"inputs: {where}: missing {missing}, unknown {unknown}")


SPEC_REQUIRED = {"h2_comparator", "h2_arms", "gbt_config", "h4_include_classical", "datasets", "calibrated",
                 "name_cells", "h1_latency_results", "configs"}
SPEC_OPTIONAL = {"h4_rule", "include_exploratory_arms", "d24_tier2_distill_reasoning"}


def check_spec_shape(spec) -> None:
    _type(spec, dict, "the spec")
    _keys(spec, SPEC_REQUIRED, SPEC_OPTIONAL, "the spec")
    _type(spec["h2_comparator"], str, "h2_comparator")
    arms = _type(spec["h2_arms"], dict, "h2_arms")
    _keys(arms, {"rl", "distill"}, set(), "h2_arms")
    for r in ("rl", "distill"):
        _type(arms[r], str, f"h2_arms.{r}")
    _type(spec["gbt_config"], str, "gbt_config")
    _type(spec["h4_include_classical"], bool, "h4_include_classical")
    _type(spec.get("include_exploratory_arms", False), bool, "include_exploratory_arms")
    _type(spec.get("h4_rule", "d13"), str, "h4_rule")
    _type(spec.get("d24_tier2_distill_reasoning"), str, "d24_tier2_distill_reasoning", nullable=True)
    ds = _type(spec["datasets"], dict, "datasets")
    _keys(ds, set(SPLITS), set(), "datasets")
    for split in SPLITS:
        d = _type(ds[split], dict, f"datasets.{split}")
        names = {"candidates", "tier2", "snapshots"} if split == "real" else {"tier1", "tier2", "snapshots"}
        _keys(d, names, set(), f"datasets.{split}")
        for k in names:
            _type(d[k], str, f"datasets.{split}.{k}")
    _type(spec["calibrated"], str, "calibrated")
    nc = _type(spec["name_cells"], dict, "name_cells")
    _keys(nc, {"simulated", "real"}, set(), "name_cells")
    _type(nc["simulated"], str, "name_cells.simulated")
    _type(nc["real"], str, "name_cells.real", nullable=True)
    _type(spec["h1_latency_results"], str, "h1_latency_results", nullable=True)
    configs = _type(spec["configs"], dict, "configs")
    if not configs:
        raise Refused("inputs: configs is empty")
    for cid, c in configs.items():
        if not ID_RE.fullmatch(cid):
            raise Refused(f"inputs: configuration id {cid!r} must match {ID_RE.pattern} (ids name files)")
        _type(c, dict, f"configs.{cid}")
        _keys(c, {"tier", "model_class", "runs"}, set(), f"configs.{cid}")
        _type(c["tier"], int, f"configs.{cid}.tier")
        _type(c["model_class"], str, f"configs.{cid}.model_class")
        runs = _type(c["runs"], list, f"configs.{cid}.runs")
        if not runs:
            raise Refused(f"inputs: configs.{cid}.runs is empty")
        for i, r in enumerate(runs):
            w = f"configs.{cid}.runs[{i}]"
            _type(r, dict, w)
            _keys(r, {"seed", "run_dir", "test_sim", "real", "sensitivity"}, set(), w)
            _type(r["seed"], int, f"{w}.seed")
            _type(r["run_dir"], str, f"{w}.run_dir")
            for split in SPLITS:
                e = _type(r[split], dict, f"{w}.{split}", nullable=(split == "sensitivity"))
                if e is not None:
                    _keys(e, {"predictions", "manifest"}, set(), f"{w}.{split}")
                    _type(e["predictions"], str, f"{w}.{split}.predictions")
                    _type(e["manifest"], str, f"{w}.{split}.manifest")


# --- the analysis manifest and the selection binding ----------------------------------------------------------------

def load_analysis_manifest(path: str) -> tuple:
    """(manifest, sha256, selected): a finished analysis run whose ``selected_configs`` binds every configuration
    to its runs: ``{config_id: {technique, prompt_variant, base, runs: {seed: {run_id, manifest_sha256}}}}``."""
    data = _read(path, "analysis manifest")
    m = _loads(data, f"analysis manifest {path}")
    try:
        T.validate_heldout(m)
    except T.TrackingError as e:
        raise Refused(f"analysis manifest {path}: not a valid track manifest ({e})") from e
    if m.get("analysis_run") is not True:
        raise Refused(f"analysis manifest {path}: analysis_run is not true; test predictions are scored only in an "
                      "analysis run that names the validation-selected configurations")
    if m.get("status") != "finished":
        raise Refused(f"analysis manifest {path}: status {m.get('status')!r}, expected 'finished'")
    sel = m.get("selected_configs")
    if not isinstance(sel, dict) or not sel:
        raise Refused(f"analysis manifest {path}: selected_configs must be an object config_id -> {{technique, "
                      "prompt_variant, base, runs: {seed: {run_id, manifest_sha256}}}} (a list of ids does not bind "
                      "a configuration to its runs)")
    for cid, e in sel.items():
        where = f"analysis manifest: selected_configs.{cid}"
        if not ID_RE.fullmatch(cid):
            raise Refused(f"{where}: configuration ids must match {ID_RE.pattern} (they name files; put dots, e.g. "
                          "'qwen3-1.7b', in fields, not in ids)")
        if not isinstance(e, dict) or not {"technique", "prompt_variant", "base", "runs"} <= set(e):
            raise Refused(f"{where} must give technique, prompt_variant, base and runs")
        if not isinstance(e["technique"], str) or not isinstance(e["runs"], dict) or not e["runs"]:
            raise Refused(f"{where}: technique must be a string and runs a non-empty object")
        for k in ("prompt_variant", "base"):
            if e[k] is not None and not isinstance(e[k], str):
                raise Refused(f"{where}.{k} must be a string or null")
        if "exploratory" in e and not isinstance(e["exploratory"], bool):
            raise Refused(f"{where}.exploratory must be a boolean")
        for s, r in e["runs"].items():
            if not re.fullmatch(r"0|-?[1-9][0-9]*", str(s)) or not isinstance(r, dict) \
                    or not isinstance(r.get("run_id"), str) or not SHA_RE.fullmatch(str(r.get("manifest_sha256"))):
                raise Refused(f"{where}.runs.{s} must be {{run_id, manifest_sha256}} keyed by a canonical integer seed")
    folded = [cid.casefold() for cid in sel]
    clash = sorted({c for c in sel if folded.count(c.casefold()) > 1})
    if clash:
        raise Refused(f"analysis manifest: selected_configs ids {clash} differ only by case; they would name the "
                      "same files on a case-insensitive filesystem")
    aud = (m.get("config") or {}).get("audit")
    if not isinstance(aud, dict) or set(aud) != {"draw_seed", "model_seed", "rubric_sha256"} \
            or not all(isinstance(aud[k], int) and not isinstance(aud[k], bool) for k in ("draw_seed", "model_seed")) \
            or not SHA_RE.fullmatch(str(aud["rubric_sha256"])):
        raise Refused(f"analysis manifest {path}: config.audit must be {{draw_seed, model_seed, rubric_sha256}}, fixed "
                      "before phase 1: the gate-gaming audit's random draw seed, the model seed it audits and the "
                      "approved rubric's sha256")
    return m, _sha(data), sel


def check_spec(spec: dict, selected: dict, manifest: dict) -> None:
    """Selection binding, comparator, arms and seed counts (the shape is already checked)."""
    configs = spec["configs"]
    extra, missing = sorted(set(configs) - set(selected)), sorted(set(selected) - set(configs))
    if extra or missing:
        raise Refused(f"selection on validation only: the configurations scored must be exactly the manifest's "
                      f"selected_configs; extra {extra}, missing {missing}")
    for cid, c in configs.items():
        if c["tier"] not in (1, 2):
            raise Refused(f"inputs: configuration {cid!r}: tier must be 1 or 2")
        if c["model_class"] not in MODEL_CLASSES:
            raise Refused(f"inputs: configuration {cid!r}: model_class must be one of {MODEL_CLASSES}")
        if c["tier"] == 2 and c["model_class"] != "llm":
            raise Refused(f"inputs: configuration {cid!r}: a tier-2 configuration is an LLM")
        seeds = [r["seed"] for r in c["runs"]]
        if len(set(seeds)) != len(seeds):
            raise Refused(f"inputs: configuration {cid!r} lists a seed twice")
        sel_seeds = sorted(int(s) for s in selected[cid]["runs"])
        if sorted(seeds) != sel_seeds:
            raise Refused(f"selection binding: configuration {cid!r} seeds {sorted(seeds)} are not the selected "
                          f"runs' seeds {sel_seeds}")
        if selected[cid]["technique"] in TRAINED_TECHNIQUES and len(seeds) != REGISTERED_SEEDS:
            raise Refused(f"seeds: configuration {cid!r} ({selected[cid]['technique']}) has {len(seeds)} seeds; the "
                          f"plan registers exactly {REGISTERED_SEEDS} (\"Seeds: 5 in Stage 1\"; Tasks 1.5-1.8)")
    for tier in (1, 2):
        sets = {cid: sorted(r["seed"] for r in configs[cid]["runs"]) for cid in configs
                if configs[cid]["tier"] == tier and selected[cid]["technique"] in TRAINED_TECHNIQUES}
        if len({tuple(v) for v in sets.values()}) > 1:
            raise Refused(f"seeds: the trained tier-{tier} configurations use different seed values {sets}; the plan "
                          "fixes the count, and every trained arm of a tier must use the same five seeds")
    comp = spec["h2_comparator"]
    if comp not in G1.DISTILL_TECHNIQUES:
        raise Refused(f"comparator: h2_comparator must be one of {G1.DISTILL_TECHNIQUES} (D-25(a), no default), "
                      f"got {comp!r}")
    declared = (manifest.get("config") or {}).get("h2_comparator")
    if declared != comp:
        raise Refused(f"comparator: h2_comparator {comp!r} is not the analysis manifest's config.h2_comparator "
                      f"{declared!r}; the comparator is recorded in the manifest before the test set is scored")
    arms = spec["h2_arms"]
    for role, tech in (("rl", G1.RL_TECHNIQUE), ("distill", comp)):
        c = configs.get(arms[role])
        if c is None:
            raise Refused(f"inputs: h2_arms.{role} {arms[role]!r} is not a selected configuration")
        if c["tier"] != 2 or selected[arms[role]]["technique"] != tech:
            raise Refused(f"comparator: h2_arms.{role} {arms[role]!r} is tier {c['tier']} "
                          f"{selected[arms[role]]['technique']!r}; H2's {role} arm is tier 2 {tech!r}")
        if selected[arms[role]].get("exploratory"):
            raise Refused(f"H2 arms: {arms[role]!r} is marked exploratory (Task 1.8: \"not part of H2\")")
    gbt = spec["gbt_config"]
    if gbt not in configs or configs[gbt]["tier"] != 1 or configs[gbt]["model_class"] != "classical":
        raise Refused(f"inputs: gbt_config {gbt!r} is not a selected tier-1 classical configuration")
    if any(configs[c]["tier"] == 2 and selected[c]["technique"] == "distill-reasoning" for c in configs):
        if spec.get("d24_tier2_distill_reasoning") not in D24_OPTIONS:
            raise Refused(f"D-24: a tier-2 distill-reasoning configuration is selected; give "
                          f"d24_tier2_distill_reasoning as one of {sorted(D24_OPTIONS)} (open decision, no default)")
    if spec.get("h4_rule", "d13") not in G1.H4_RULES:
        raise Refused(f"inputs: h4_rule must be one of {G1.H4_RULES}")


def check_lock_is_harness_lock(lock_path: str) -> None:
    if _resolved(lock_path) != _resolved(H.default_study_lock()):
        raise Refused(f"frozen digest: STUDY.lock {lock_path} is not the one the harness verifies real data against "
                      f"({H.default_study_lock()}); the two would disagree")


# --- validation runs ------------------------------------------------------------------------------------------------

def _base(m: dict) -> Optional[str]:
    return f"{m['student_checkpoint_id']}@{m['student_checkpoint_revision']}" if m.get("student_checkpoint_id") else None


def load_val_run(run_dir: str, cid: str, c: dict, sel: dict, seed: int) -> dict:
    """A finished validation run, bound to its selected_configs entry (run_id, manifest sha256, technique, prompt
    variant, base), its summary bound by content, and the validation score the selection used."""
    rd = Path(run_dir)
    mf, sf, pf = rd / "manifest.json", rd / "summary.json", rd / "predictions.jsonl"
    where = f"configuration {cid!r} seed {seed} run {run_dir}"
    mbytes = _read(mf, "run manifest")
    msha = _sha(mbytes)
    m = _loads(mbytes, f"validation run: {where}: manifest")
    try:
        T.validate_heldout(m)
    except T.TrackingError as e:
        raise Refused(f"validation run: {where}: not a valid track manifest ({e})") from e
    want = sel["runs"][str(seed)]
    if m.get("run_id") != want["run_id"] or msha != want["manifest_sha256"]:
        raise Refused(f"selection binding: {where}: run_id {m.get('run_id')!r} / manifest sha256 {msha[:12]}... is "
                      f"not the selected run {want['run_id']!r} / {want['manifest_sha256'][:12]}...")
    if m["status"] != "finished" or m["analysis_run"]:
        raise Refused(f"validation run: {where}: status {m['status']!r}, analysis_run {m['analysis_run']!r}; the "
                      "selection evidence is a finished validation run")
    # a held-out dataset path is refused by track.validate_heldout above (not an analysis run) and by the
    # analysis_run check: selection is on validation only
    for f, w in (("tier", c["tier"]), ("technique", sel["technique"]), ("seed", seed)):
        if str(m[f]) != str(w):  # str: a seed 0.0 or True is not the seed 0 or 1
            raise Refused(f"validation run: {where}: manifest {f} {m[f]!r}, the configuration says {w!r}")
    cfg = m.get("config") or {}
    if cfg.get("variant") != sel["prompt_variant"]:
        raise Refused(f"selection binding: {where}: prompt variant {cfg.get('variant')!r}, selected "
                      f"{sel['prompt_variant']!r}")
    if _base(m) != sel["base"]:
        raise Refused(f"selection binding: {where}: base {_base(m)!r}, selected {sel['base']!r}")
    sbytes = _read(sf, "run summary")
    if (m.get("harness_summary") or {}).get("sha256") != _sha(sbytes):
        raise Refused(f"validation run: {where}: summary.json is not the summary its manifest bound")
    summary = _loads(sbytes, f"validation run: {where}: summary")
    try:
        T.bind_summary(m, summary, str(pf))
    except T.TrackingError as e:
        raise Refused(f"validation run: {where}: {e}") from e
    groups = [g for g in summary.get("groups", [])
              if g.get("model_id") == m["model_id"] and g.get("technique") == m["technique"] and g.get("seed") == seed]
    if len(groups) != 1:
        raise Refused(f"validation run: {where}: {len(groups)} summary groups for its model/technique/seed")
    g = groups[0]
    metric = "tier1.macro_f1" if c["tier"] == 1 else "tier2_review.grounded_correct_rate"
    val = (g.get("tier1") or {}).get("macro_f1") if c["tier"] == 1 else \
        (g.get("tier2_review") or {}).get("grounded_correct_rate")
    if not isinstance(val, (int, float)) or isinstance(val, bool) or not math.isfinite(val):
        raise Refused(f"validation run: {where}: no finite validation {metric}")
    return {"dir": run_dir, "manifest": m, "manifest_sha256": msha, "val_metric": metric, "val_score": float(val),
            "model_id": m["model_id"], "val_datasets": [validation_file_sha256(m, pf, where, c["tier"])],
            "all_datasets": sorted(r["sha256"] for r in m["datasets"]),
            "confirmatory": cfg.get("confirmatory"), "not_confirmatory_because": cfg.get("not_confirmatory_because")}


def validation_file_sha256(m: dict, pf: Path, where: str, tier: int) -> str:
    """The sha256 of the one file a validation run was scored against (``VALIDATION_FILE_RULE``). A run manifest may
    list more datasets than it scored (``train/classical.py`` and ``train/prompting.py`` record train and val,
    ``train/score_checkpoint.py`` val only), so comparing every listed digest would refuse a tier with both kinds of
    run. Bound by content: the run's own predictions file (already bound to its summary by ``track.bind_summary``)
    names the items scored; the validation file is the listed dataset, re-hashed to its manifest digest, whose
    scorable population (tier 1: ``_tier1_ids``; tier 2: every record) is exactly those items -- every item answered,
    not a subset. Zero or several such datasets are refused."""
    preds = _jsonl(str(pf), _read(pf, "validation predictions"))
    ids = [str(p.get("item_id")) for p in preds]
    if not ids:
        raise Refused(f"validation: {where}: its predictions file names no item")
    hits = []
    for row in m["datasets"]:
        data = _read(row["path"], "validation run dataset")
        if _sha(data) != row["sha256"]:
            raise Refused(f"validation: {where}: dataset {row['path']} no longer hashes to its manifest's digest")
        recs = _jsonl(row["path"], data)
        pop = {str(x) for x in (_tier1_ids(recs) if tier == 1 else (r.get("id") for r in recs))}
        if set(ids) & pop and (len(set(ids)) != len(ids) or set(ids) != pop):
            raise Refused(f"validation: {where}: its predictions answer {len(set(ids) & pop)} of the {len(pop)} items "
                          f"of {row['path']} ({len(ids)} rows); a validation run answers every item of its "
                          "validation file once (VALIDATION_FILE_RULE)")
        if set(ids) == pop:
            hits.append(row["sha256"])
    if len(hits) != 1:
        raise Refused(f"validation: {where}: {len(hits)} of its datasets have exactly the items its predictions "
                      "answer; the validation file must be exactly one (VALIDATION_FILE_RULE)")
    return hits[0]


def train_file_sha256s(m: dict, val_sha: str, tier: int) -> list:
    """``TRAIN_FILE_RULE``: the tier-``tier`` train files a validation run records -- datasets named
    ``tier<tier>/train.jsonl`` other than its validation file, and for a checkpoint run (train/score_checkpoint.py)
    the same in ``config.lineage.datasets`` (the training run's) -- as sorted sha256s (empty when it records none)."""
    rows = list(m["datasets"]) + list(((m.get("config") or {}).get("lineage") or {}).get("datasets") or [])
    out = set()
    for r in rows:
        if not isinstance(r, dict):
            continue
        p = Path(str(r.get("path")))
        if p.name == "train.jsonl" and p.parent.name == f"tier{tier}" and r.get("sha256") != val_sha:
            out.add(str(r.get("sha256")))
    return sorted(out)


VALIDATION_FILE_RULE = ("a validation run's validation file is the one dataset of its manifest (re-hashed to the "
                        "recorded digest) whose scorable population (tier 1: not tier-0-settled tier-1 review "
                        "records; tier 2: every record) is exactly the item_ids of its predictions file (bound to its "
                        "summary), each answered once; a dataset answered only in part, or zero or several matching "
                        "datasets, are refused; tiers compare these digests")
TRAIN_FILE_RULE = ("the runs of a tier that record a train file (a dataset, or a training run's dataset in "
                   "config.lineage.datasets, named tier<t>/train.jsonl, other than the validation file) must record "
                   "the same train-file digests; runs that record none are not compared")


def check_runs(configs: dict, runs: dict, frozen: set) -> None:
    """One run (and checkpoint) in at most one configuration and seed; a configuration's runs share their prompt;
    every validation run of a tier was scored on the same validation file, which is no frozen held-out file."""
    seen: dict = {}
    for cid in runs:
        prompts = {r["manifest"]["prompt_sha256"] for r in runs[cid].values()}
        if len(prompts) > 1:
            raise Refused(f"selection binding: configuration {cid!r} mixes prompts {sorted(map(str, prompts))}")
        for seed, r in runs[cid].items():
            for key in (r["manifest"]["run_id"], r["manifest_sha256"], r["model_id"], _resolved(r["dir"])):
                if key in seen and seen[key] != (cid, seed):
                    raise Refused(f"selection binding: {key!r} is under {seen[key]} and ({cid!r}, {seed}); one run "
                                  "(and one checkpoint) belongs to one configuration and seed")
                seen[key] = (cid, seed)
    for tier in (1, 2):
        vals = {(cid, s): tuple(r["val_datasets"]) for cid in runs if configs[cid]["tier"] == tier
                for s, r in runs[cid].items()}
        if len(set(vals.values())) > 1:
            raise Refused(f"validation: the tier-{tier} runs were scored on different validation files; best-model "
                          "selection needs one common validation set")
        trains = {(cid, s): tuple(train_file_sha256s(r["manifest"], r["val_datasets"][0], tier)) for cid in runs
                  if configs[cid]["tier"] == tier for s, r in runs[cid].items()}
        if len({t for t in trains.values() if t}) > 1:
            raise Refused(f"validation: the tier-{tier} runs record different train files (TRAIN_FILE_RULE): "
                          f"{sorted(((k, [x[:12] for x in v]) for k, v in trains.items() if v), key=str)}")
        if any(set(r["all_datasets"]) & frozen for cid in runs if configs[cid]["tier"] == tier
               for r in runs[cid].values()):
            raise Refused(f"validation: a tier-{tier} run's dataset is a frozen held-out file")


def check_lineage(configs: dict, selected: dict, runs: dict, arms: dict) -> tuple:
    """What rows cannot carry, checked from the run manifests (gate1 docstring): H2's RL arm warm-started from SFT,
    equal total caps over the trained arms, D-19(ii) for tier-1 distill-reasoning (validation side). Returns
    (lineage record, exploratory configuration ids)."""
    caps, exploratory = {}, set()
    for cid, c in configs.items():
        tech = selected[cid]["technique"]
        if selected[cid].get("exploratory"):
            exploratory.add(cid)
        for seed, run in runs[cid].items():
            cfg = run["manifest"].get("config") or {}
            lin = cfg.get("lineage") or {}
            where = f"configuration {cid!r} seed {seed}"
            if tech in TRAINED_TECHNIQUES:
                cap = (lin.get("budget") or {}).get("cap_gpu_hours")
                if not isinstance(cap, (int, float)) or isinstance(cap, bool):
                    raise Refused(f"matched budget: {where}: its run records no lineage.budget.cap_gpu_hours")
                caps[(cid, seed)] = float(cap)
            if c["tier"] == 1 and tech == "distill-reasoning" and cfg.get("reading") != "after-reasoning":
                raise Refused(f"D-19(ii): {where}: a tier-1 distill-reasoning run scored with reading "
                              f"{cfg.get('reading')!r}; it is read after the reasoning ends")
            if tech == "grpo":
                ws = lin.get("warm_start")
                from_sft = isinstance(ws, dict) and ws.get("technique") == "sft"
                if cid == arms["rl"] and not from_sft:
                    raise Refused(f"H2 RL arm: {where}: warm start {ws!r}; H2's RL arm is GRPO from the Task 1.5 "
                                  "gold-label SFT checkpoint (the GRPO-from-distill arm is exploratory)")
                if not from_sft:
                    exploratory.add(cid)
    if len(set(caps.values())) > 1:
        raise Refused(f"matched budget: the trained LLM arms record different total caps "
                      f"{sorted(set(caps.values()))}; every Stage-1 LLM arm gets the same total cap")
    return ({"cap_gpu_hours": next(iter(caps.values())) if caps else None, "n_trained_runs": len(caps),
             "h2_rl_warm_start": "sft"}, exploratory)


def load_calibration(table, path: str, configs: dict, runs: dict) -> dict:
    """``calibrated.json`` (calibrate.py): each tier-1 run's ``T_all``, matched by model, technique, seed and the
    source manifest's sha256. A run without exactly one row is refused."""
    rows = table.get("rows") if isinstance(table, dict) else None
    if not isinstance(rows, list):
        raise Refused(f"calibration: {path}: not a calibrate.py calibrated.json (no rows)")
    out = {}
    for cid, c in configs.items():
        if c["tier"] != 1:
            continue
        for seed, run in runs[cid].items():
            m = run["manifest"]
            hit = [r for r in rows if isinstance(r, dict) and r.get("model_id") == m["model_id"]
                   and r.get("technique") == m["technique"] and r.get("seed") == seed
                   and (r.get("source") or {}).get("manifest_sha256") == run["manifest_sha256"]]
            if len(hit) != 1:
                raise Refused(f"calibration: configuration {cid!r} seed {seed} ({m['model_id']}): {len(hit)} rows in "
                              f"{path} for its validation run; every tier-1 run needs exactly one T_all (D-16)")
            t = hit[0].get("T_all")
            if not isinstance(t, (int, float)) or isinstance(t, bool) or not (math.isfinite(t) and t > 0):
                raise Refused(f"calibration: configuration {cid!r} seed {seed}: T_all {t!r} is not a positive number")
            out[(cid, seed)] = float(t)
    return out


def load_name_cells(data: bytes, path: str) -> dict:
    """name_cells.py output parsed from the hashed bytes, with ``name_cells.load``'s check."""
    d = _loads(data, f"name cells {path}")
    if not isinstance(d, dict) or not isinstance(d.get("mixed"), list) or not isinstance(d.get("cells"), dict):
        raise Refused(f"name cells {path}: not a name_cells.py file (want 'cells' and 'mixed')")
    return {"mixed": set(d["mixed"]), "seen": set(d["cells"])}


def load_latency(data: bytes, path: str, manifest_sha: Optional[str] = None) -> dict:
    """A Task 2.2 latency results file (``deploy/tier1-latency/latency.py ratios``): ``{"task": "2.2",
    "ratios_by_arm": {"rpi4": {config_id: ratio}, "jetson_8gb": {...}}, "confirmatory": bool,
    "not_confirmatory_because": [...], "analysis_manifest": {"sha256": ...}, ...}``; free values in the spec are not
    accepted. The file must have been made against THIS analysis manifest (``manifest_sha``); its per-arm ratios go to
    ``stats.h1_verdict`` (which requires one per tier-1 LLM arm, H1 row "for every X"), so no minimum over a chosen
    subset can stand in for them; its ``confirmatory`` flag is required and carried into the preliminary H1 view."""
    d = _loads(data, f"latency results {path}")
    by_arm = d.get("ratios_by_arm") if isinstance(d, dict) else None
    if not isinstance(d, dict) or d.get("task") != "2.2" or not isinstance(by_arm, dict) \
            or set(by_arm) != set(S.H1_MACHINES) or not all(isinstance(v, dict) and v for v in by_arm.values()):
        raise Refused(f"latency: {path} is not a Task 2.2 results file with per-arm ratios (ratios_by_arm) for "
                      f"{list(S.H1_MACHINES)}")
    if manifest_sha is not None and (d.get("analysis_manifest") or {}).get("sha256") != manifest_sha:
        raise Refused(f"latency: {path} was made against analysis manifest "
                      f"{(d.get('analysis_manifest') or {}).get('sha256')!r}, not this one ({manifest_sha[:12]}...); "
                      "its arms are bound to this analysis run's selected configurations")
    why = d.get("not_confirmatory_because", [])
    if not isinstance(d.get("confirmatory"), bool) or not isinstance(why, list):
        raise Refused(f"latency: {path} records no boolean confirmatory (and not_confirmatory_because list); the "
                      "file's confirmatory status is part of H1's latency condition")
    return {"ratios": by_arm, "confirmatory": d["confirmatory"], "not_confirmatory_because": why}


# --- held-out generation manifests ----------------------------------------------------------------------------------

def required_identity(m: dict, tier: int, model_class: str, technique: str) -> dict:
    """The identity fields a run must record (``REQUIRED_IDENTITY``), or ``Refused``: model_id, technique,
    prompt_sha256 always; for an LLM the base (student pin) and the thinking mode (``chat_template.kwargs.
    enable_thinking``), and at tier 1 the letter reading (``reading``; a tier-2 decision is the gated answer, so tier
    2 records none); for a trained technique the adapter sha256."""
    cfg = m.get("config") or {}
    got = {"model_id": m.get("model_id"), "technique": m.get("technique"), "prompt_sha256": m.get("prompt_sha256")}
    if model_class == "llm":
        got.update(base=_base(m), thinking=thinking(cfg))
        if tier == 1:
            got["reading"] = cfg.get("reading")
    if technique in TRAINED_TECHNIQUES:
        got["adapter_sha256"] = (cfg.get("adapter") or {}).get("sha256")
    missing = sorted(k for k, v in got.items() if v is None or (k == "thinking" and not isinstance(v, bool)))
    if missing:
        raise Refused(f"identity: {missing} not recorded (required on the validation run and the held-out manifest)")
    return got


REQUIRED_IDENTITY = "model_id, technique, prompt_sha256; LLM: base, thinking; tier-1 LLM: reading; trained: adapter"


def check_heldout_manifest(hm, where: str, run: dict, pred_sha: str, dataset_sha: str, tier: int,
                           model_class: str, technique: str, analysis: Optional[dict] = None) -> dict:
    """``HELDOUT_MANIFEST_FIELDS``: the held-out predictions' own generation manifest, bound to the selected
    validation run (same checkpoint, prompt and reading: so D-19(ii)'s after-reasoning reading, checked on the
    validation run, holds for the held-out predictions too)."""
    try:
        T.validate_heldout(hm)
    except T.TrackingError as e:
        raise Refused(f"held-out manifest: {where}: not a valid track manifest ({e})") from e
    if hm["status"] != "finished" or hm["analysis_run"] is not True:
        raise Refused(f"held-out manifest: {where}: status {hm['status']!r}, analysis_run {hm['analysis_run']!r}")
    if [r["sha256"] for r in hm["datasets"]] != [dataset_sha]:
        raise Refused(f"held-out manifest: {where}: datasets are not exactly the split's frozen file")
    cfg = hm.get("config") or {}
    if analysis is not None:  # bound to THIS analysis run (phase 1 always passes it)
        if (cfg.get("analysis_manifest") or {}).get("sha256") != analysis["sha256"] \
                or (hm.get("selected_configs_file") or {}).get("sha256") != analysis["selected_configs_sha256"]:
            raise Refused(f"held-out manifest: {where}: config.analysis_manifest.sha256 / selected_configs_file.sha256 "
                          "are not this analysis run's; held-out predictions are generated under the study's one "
                          "analysis manifest")
    if cfg.get("predictions_sha256") != pred_sha:
        raise Refused(f"held-out manifest: {where}: config.predictions_sha256 is not the predictions file's")
    vm, vcfg = run["manifest"], run["manifest"].get("config") or {}
    for f in ("model_id", "technique", "seed", "tier", "prompt_sha256", "student_checkpoint_id",
              "student_checkpoint_revision"):
        if hm.get(f) != vm.get(f) or type(hm.get(f)) is not type(vm.get(f)):
            raise Refused(f"held-out manifest: {where}: {f} {hm.get(f)!r} is not the validation run's {vm.get(f)!r}")
    if cfg.get("validation_run") != {"run_id": vm["run_id"], "manifest_sha256": run["manifest_sha256"]}:
        raise Refused(f"held-out manifest: {where}: config.validation_run does not name its validation run")
    if not isinstance(cfg.get("confirmatory"), bool):
        raise Refused(f"held-out manifest: {where}: config.confirmatory must be a boolean")
    try:
        theirs = required_identity(vm, tier, model_class, technique)
    except Refused as e:
        raise Refused(f"held-out manifest: {where}: its validation run: {e}") from None
    try:
        mine = required_identity(hm, tier, model_class, technique)
    except Refused as e:
        raise Refused(f"held-out manifest: {where}: {e}") from None
    if mine != theirs:
        diff = sorted(k for k in mine if mine[k] != theirs[k])
        raise Refused(f"held-out manifest: {where}: identity {diff} differs from the validation run's")
    for k in COMPARED_CONFIG:
        if k in vcfg and cfg.get(k) != vcfg[k]:
            raise Refused(f"held-out manifest: {where}: config.{k} differs from the validation run's (the held-out "
                          "predictions must come from the selected checkpoint, prompt and reading)")
    cal = cfg.get("calibration")
    method = cal.get("method") if isinstance(cal, dict) else cal
    if not isinstance(method, str) or not method.lower().startswith("none"):
        raise Refused(f"held-out manifest: {where}: config.calibration {method!r}; held-out predictions are raw "
                      "(T_all is applied here)")
    return cfg


def thinking(cfg: dict):
    return ((cfg.get("chat_template") or {}).get("kwargs") or {}).get("enable_thinking")


def check_d24(spec: dict, configs: dict, selected: dict, runs: dict, held: dict) -> None:
    """D-24's value must agree with what the tier-2 distill-reasoning runs recorded."""
    opt = spec.get("d24_tier2_distill_reasoning")
    for cid, c in configs.items():
        if c["tier"] != 2 or selected[cid]["technique"] != "distill-reasoning":
            continue
        for seed, run in runs[cid].items():
            cfgs = [("validation", run["manifest"].get("config") or {})] + \
                   [(split, held[(cid, seed, split)]) for split in SPLITS if (cid, seed, split) in held]
            for what, cfg in cfgs:
                th = thinking(cfg)
                if opt == "a" and th is not False:
                    raise Refused(f"D-24: {cid!r} seed {seed} {what}: d24 'a' (thinking off) but the run records "
                                  f"enable_thinking {th!r}")
                if opt == "b" and (th is not True or cfg.get("confirmatory") is not True):
                    raise Refused(f"D-24: {cid!r} seed {seed} {what}: d24 'b' (thinking on, confirmatory) but the run "
                                  f"records enable_thinking {th!r}, confirmatory {cfg.get('confirmatory')!r}")


# --- datasets -------------------------------------------------------------------------------------------------------

def _review_ids(records) -> list:
    return [r["id"] for r in records if r.get("task", "review") == "review" and "anchor_id" not in r
            and "/explain/" not in str(r.get("id"))]


def _tier1_ids(records) -> list:
    return [r["id"] for r in records if not (r.get("tier0") or {}).get("settled")
            and r.get("tier", 1) == 1 and r.get("task", "review") == "review"]


TMP_NAMES = {("real", 1): "real/candidates.jsonl", ("real", 2): "real/tier2-review/tasks.jsonl",
             ("test_sim", 1): "test_sim/tier1/test.jsonl", ("test_sim", 2): "test_sim/tier2/test.jsonl",
             ("sensitivity", 1): "sensitivity/tier1/test.jsonl", ("sensitivity", 2): "sensitivity/tier2/test.jsonl"}


class Datasets:
    """The frozen held-out files: read once, hashed, checked against STUDY.lock and the analysis manifest, written
    to a temporary copy of exactly those bytes, and loaded through the harness from the copy."""

    def __init__(self, spec_ds: dict, lock_text: str, lock_path: str, manifest: dict, tmp: str):
        self.inputs, self.ds, self.expected, self.records, self.snapshots, self.sha = {}, {}, {}, {}, {}, {}
        mds = {_resolved(r["path"]): r["sha256"] for r in manifest["datasets"]}
        for (split, tier) in LOCK_KEYS:
            p = spec_ds[split]["candidates" if (split, tier) == ("real", 1) else f"tier{tier}"]
            data = _read(p, f"{split} tier-{tier} dataset")
            sha = _sha(data)
            want = lock_sha256(lock_text, LOCK_KEYS[(split, tier)], lock_path)
            if sha != want:
                raise Refused(f"frozen digest: {split} tier-{tier} file {p} has sha256 {sha}, STUDY.lock "
                              f"{LOCK_KEYS[(split, tier)]} is {want}")
            if mds.get(_resolved(p)) != sha:
                raise Refused(f"analysis manifest: {split} tier-{tier} file {p} is not one of its datasets (with this "
                              "sha256); the analysis run names every held-out file it reads")
            self.inputs[f"dataset.{split}.tier{tier}"] = {"path": p, "sha256": sha}
            self.sha[(split, tier)] = sha
            self.records[(split, tier)] = (_jsonl(p, data), data)
        for split in SPLITS:
            d = spec_ds[split]["snapshots"]
            got, want = snapshot_set_sha256(d), lock_sha256(lock_text, SNAPSHOT_LOCK_KEYS[split], lock_path)
            if got != want:
                raise Refused(f"frozen digest: {split} snapshot set {d} hashes to {got}, STUDY.lock "
                              f"{SNAPSHOT_LOCK_KEYS[split]} is {want}")
            self.snapshots[split] = d
            self.inputs[f"snapshots.{split}"] = {"path": d, "sha256": got, "dir": True}
        # P-10's note: the primary and the --hidden-exact-p 0 item sets must differ (asserted before any scoring).
        self.item_set = {}
        for split in ("test_sim", "sensitivity"):
            recs = self.records[(split, 2)][0]
            ids = set(_review_ids(recs))
            self.item_set[split] = G1.expected_item_set_sha256([r for r in recs if r["id"] in ids])
        if self.item_set["test_sim"] == self.item_set["sensitivity"]:
            raise Refused(f"frozen digest: the primary and the --hidden-exact-p 0 expected item-set digests are equal "
                          f"({self.item_set['test_sim']}); the sensitivity set would be indistinguishable")
        root = Path(tmp)
        self.real_candidates = str(root / TMP_NAMES[("real", 1)])
        self.n_real_explain_not_scored = 0
        for key in TMP_NAMES:  # candidates first: the other real copy is verified against it
            recs, data = self.records[key]
            dst = root / TMP_NAMES[key]
            dst.parent.mkdir(parents=True, exist_ok=True)
            if key == ("real", 2):
                ids = set(_review_ids(recs))
                sub = [r for r in recs if r["id"] in ids]
                self.n_real_explain_not_scored = len(recs) - len(sub)
                dst.write_bytes(b"".join(json.dumps(r, sort_keys=True).encode() + b"\n" for r in sub))
                self.expected[key] = ids
            else:
                dst.write_bytes(data)
                self.expected[key] = set(_tier1_ids(recs) if key[1] == 1 else (r["id"] for r in recs))
            self.ds[key] = H.load_dataset([str(dst)], True, self.real_candidates if key[0] == "real" else None)


# --- scoring --------------------------------------------------------------------------------------------------------

def _ece_block(p, y, cluster, cluster_key) -> dict:
    """§Pre-registered secondaries, *Calibration*: bias-corrected ECE (cluster bootstrap) and Brier, as
    calibrate.metric_block computes them; the cluster is the scenario (simulated) or the session (real)."""
    if any(c is None for c in cluster):
        raise Refused(f"calibration secondary: a row has no {cluster_key}")
    bc = M.ece_bias_corrected(p, y, cluster, n_boot=CAL.ECE_N_BOOT, seed=CAL.ECE_SEED, n_bins=CAL.N_BINS)
    return {"n": len(p), "brier": M.brier(p, y), "ece_15_equal_mass": M.ece(p, y, CAL.N_BINS),
            "ece_bias_corrected": {"value": bc.value, "ece": bc.ece, "bias": bc.bias, "n_boot": bc.n_boot,
                                   "seed": CAL.ECE_SEED, "cluster": cluster_key}}


def score_file(path: str, data: bytes, ds: dict, expected: set, tier: int, run: dict, *, real: bool,
               real_candidates: str, gate, snapshots: str, T_all: Optional[float], name_cells: Optional[dict],
               cluster: str) -> dict:
    """One predictions file, once: parsed from the bytes hashed, checked against its validation run's identity and
    the split's item set, guarded (real), ``harness.evaluate`` (tier 1: raw, and rescaled by ``T_all``)."""
    preds = _jsonl(path, data)
    m = run["manifest"]
    ids = [str(p.get("item_id")) for p in preds]
    for p in preds:
        for f in ("model_id", "technique", "seed"):
            if p.get(f) != m[f]:
                raise Refused(f"predictions {path}: {f} {p.get(f)!r} is not its validation run's {m[f]!r}")
    if len(set(ids)) != len(ids) or set(ids) != expected:
        if real and tier == 2 and any("/explain/" in i for i in ids):
            raise Refused(f"predictions {path}: real Explain items are refused by the harness until it checks them "
                          "against real_set_tier2_tasks_sha256; give the review predictions only")
        raise Refused(f"predictions {path}: covers {len(set(ids))} items ({len(ids)} rows), the split has "
                      f"{len(expected)}; every model answers every item once ({len(set(ids) - expected)} extra, "
                      f"{len(expected - set(ids))} missing)")
    H.guard_real_predictions(path, preds, True, real_candidates if real else None)
    summary, items = H.evaluate(ds, preds, gate=gate if tier == 2 else None, snapshots=snapshots,
                                allow_heldout=True, name_cells=name_cells)
    out = {"n": len(preds), "summary": summary, "items": items, "calibrated_items": None}
    if tier == 1:
        und = {k: bool(r["undirected"]) for k, r in ds.items()}
        try:
            cal = CAL.apply_T_all(preds, T_all, und)
        except ValueError as e:
            raise Refused(f"calibration: {path}: {e}") from e
        csum, citems = H.evaluate(ds, cal, allow_heldout=True, name_cells=name_cells)
        out["calibrated_summary"], out["calibrated_items"] = csum, citems
        raw_fc = {r["item_id"]: r["y_pred"] for r in items}
        out["n_forced_choice_changed_by_T_all"] = sum(raw_fc[r["item_id"]] != r["y_pred"] for r in citems)
        out["T_all"] = T_all
        out["calibration_secondary"] = _ece_block([r["p_causal"] for r in citems], [r["y_true"] for r in citems],
                                                  [r.get(cluster) for r in citems], cluster)
    else:
        withp = [r for r in items if r["kind"] == "tier2" and "p_causal" in r]
        out["calibration_secondary"] = _ece_block([r["p_causal"] for r in withp], [r["y_true"] for r in withp],
                                                  [r.get(cluster) for r in withp], cluster) if withp else None
    return out


# --- analyses (shared by both phases; rows only, no file I/O) -------------------------------------------------------

def _rows(rows: dict, cid: str, split: str, kind: str, calibrated: bool = False) -> dict:
    out = {}
    for (c, seed, sp), r in rows.items():
        if c == cid and sp == split:
            items = r["calibrated_items"] if calibrated else r["items"]
            out[seed] = [x for x in items if x["kind"] == kind]
    return dict(sorted(out.items()))


def _arm_t1(rows: dict, cid: str, split: str, population=None) -> list:
    """Tier-1 rows of a configuration for a contrast: raw forced choice, calibrated P(causal)."""
    out = []
    for (c, seed, sp), r in sorted(rows.items(), key=lambda kv: tuple(map(str, kv[0]))):
        if c != cid or sp != split:
            continue
        cal = {x["item_id"]: x for x in r["calibrated_items"]}
        for x in r["items"]:
            if population is not None and x.get("h1_stratum") not in population:
                continue
            out.append({"seed": seed, "item": x["item_id"], "scenario": x["scenario"], "session": x.get("session"),
                        "config": x.get("config"), "y": int(x["y_true"]), "yp": int(x["y_pred"]),
                        "p": float(cal[x["item_id"]]["p_causal"])})
    return out


def _contrasts(y_x, yp_x, p_x, y_g, yp_g, p_g):
    """ΔF1 = F1(X) − F1(GBT) on the raw forced choice; ΔBrier = Brier(GBT) − Brier(X) on T_all-scaled P(causal)."""
    def d_f1(ix):
        return M.macro_f1(y_x(ix), yp_x(ix)) - M.macro_f1(y_g(ix), yp_g(ix))

    def d_brier(ix):
        return M.brier(p_g(ix), y_g(ix)) - M.brier(p_x(ix), y_x(ix))
    return d_f1, d_brier


def vs_gbt_simulated(x_rows: list, g_rows: list) -> dict:
    """Simulated: crossed seeds × scenarios, each arm's seeds drawn from its own (gate1.ArmStratifiedDesign)."""
    if not x_rows or not g_rows:
        raise Refused("preliminary H1: an arm has no rows in the H1 population")
    rows = x_rows + g_rows
    is_x = np.array([True] * len(x_rows) + [False] * len(g_rows))
    y, yp, p = (np.array([r[k] for r in rows]) for k in ("y", "yp", "p"))
    design = G1.ArmStratifiedDesign(["x" if v else "gbt" for v in is_x], [r["seed"] for r in rows],
                                    [r["scenario"] for r in rows])

    def sel(a, x):
        return lambda ix: a[ix][is_x[ix] == x]
    f1, br = _contrasts(sel(y, True), sel(yp, True), sel(p, True), sel(y, False), sel(yp, False), sel(p, False))

    def guard(fn):
        def g(ix):
            m = is_x[ix]
            return float("nan") if not m.any() or m.all() else fn(ix)
        return g
    try:
        return {"delta_f1": S.bootstrap(guard(f1), design), "delta_brier": S.bootstrap(guard(br), design)}
    except ValueError as e:
        raise Refused(f"preliminary H1: bootstrap refused: {e}") from e


def vs_gbt_real(x_rows: list, g_rows: list) -> dict:
    """Real: the plan's clustered bootstrap (sessions, then planted configurations within session) over the shared
    items; every seed of an arm answers every item, so an arm's rows for a drawn item are all its seeds'."""
    items = sorted({r["item"] for r in x_rows})
    if not items or items != sorted({r["item"] for r in g_rows}):
        raise Refused("preliminary H1 (real): the arms do not answer the same real H1 items")
    first = {r["item"]: r for r in x_rows}
    if any(first[i]["session"] is None or first[i]["config"] is None for i in items):
        raise Refused("preliminary H1 (real): a real row has no session/config for the clustered bootstrap")

    def arr(rows, k):
        by = {(r["seed"], r["item"]): r for r in rows}
        return np.array([[by[(s, i)][k] for i in items] for s in sorted({r["seed"] for r in rows})])
    Y_x, YP_x, P_x = (arr(x_rows, k) for k in ("y", "yp", "p"))
    Y_g, YP_g, P_g = (arr(g_rows, k) for k in ("y", "yp", "p"))
    design = S.ClusteredDesign([first[i]["session"] for i in items], [first[i]["config"] for i in items])

    def sel(a):
        return lambda ix: a[:, ix].ravel()
    f1, br = _contrasts(sel(Y_x), sel(YP_x), sel(P_x), sel(Y_g), sel(YP_g), sel(P_g))
    try:
        return {"delta_f1": S.bootstrap(f1, design), "delta_brier": S.bootstrap(br, design)}
    except ValueError as e:
        raise Refused(f"preliminary H1 (real): bootstrap refused: {e}") from e


def preliminary_h1(rows: dict, llm_ids: list, gbt: str, split: str, latency, latency_status=None) -> dict:
    """stats.h1_verdict, every tier-1 LLM arm vs GBT on the H1 population, no selection step. Without a Task 2.2
    results file the latency conditions are not evaluated: h1_verdict needs a number, so it gets the threshold
    (100) only to compute the per-arm part, and its verdict and latency block are dropped."""
    g = _arm_t1(rows, gbt, split, H1_POPULATION)
    fn = vs_gbt_real if split == "real" else vs_gbt_simulated
    arms = {cid: fn(_arm_t1(rows, cid, split, H1_POPULATION), g) for cid in llm_ids}
    measured = latency is not None
    try:
        v = S.h1_verdict(arms, latency if measured else {m: S.H1_MIN_LATENCY_RATIO for m in S.H1_MACHINES})
    except ValueError as e:
        raise Refused(f"preliminary H1: {e}") from e
    out = {"label": "preliminary, not the H1 test (Gate 2)" if split == "real" else
           "descriptive (simulated held-out; H1's population is real)", "split": split,
           "population": list(H1_POPULATION), "rule": PLAN["H1"], "arms": sorted(arms), "reference": gbt,
           "design": PLAN["real_intervals"] if split == "real" else PLAN["interval"]}
    if measured:
        out.update(verdict=v["verdict"], h1_verdict=v)
        st = latency_status or {"confirmatory": None, "not_confirmatory_because": ["latency status not recorded"]}
        out.update(latency_confirmatory=st["confirmatory"],
                   latency_not_confirmatory_because=list(st["not_confirmatory_because"]))
    else:
        part = {k: v[k] for k in v if k not in ("verdict", "latency", "failed", "refuted_by")}
        failed = [f for f in v["failed"] if not f.startswith("latency.")]
        refuted = [f for f in v["refuted_by"] if not f.startswith("latency.")]
        out.update(verdict=None, latency="not measured (Task 2.2): latency conditions not evaluated; the 2K+1 "
                                         "Bonferroni denominator still counts latency as the rule says",
                   accuracy_calibration_verdict="refuted" if refuted else ("holds" if not failed else "inconclusive"),
                   h1_verdict_without_latency={**part, "failed": failed, "refuted_by": refuted})
    return out


def _seed_mean(by_seed: dict) -> float:
    return math.fsum(by_seed.values()) / len(by_seed)


def selection_on_validation(cfgs: dict, eligible: set) -> dict:
    """§Multiplicity "Selection": best LLM per tier (stats.select_best on the seed-averaged validation score) and the
    techniques ranked by their best validation configuration (prompt variants collapse into the technique)."""
    out = {"rule": PLAN["selection"], "data": "validation (each run's bound validation summary)",
           "open_decisions": [OPEN_DECISIONS["best_llm_metric"], OPEN_DECISIONS["top_techniques_rule"]],
           "excluded_exploratory": sorted(c for c in cfgs if cfgs[c]["exploratory"] and c not in eligible)}
    for tier in (1, 2):
        llm = sorted(c for c in eligible if cfgs[c]["tier"] == tier and cfgs[c]["model_class"] == "llm")
        scores = {c: _seed_mean(cfgs[c]["val_scores"]) for c in llm}
        block = {"metric": "tier1.macro_f1" if tier == 1 else "tier2_review.grounded_correct_rate",
                 "configs_ranked": [{"config": c, "technique": cfgs[c]["technique"], "val_score": scores[c]}
                                    for c in sorted(llm, key=lambda c: (-scores[c], c))]}
        if llm:
            block["best_llm"] = S.select_best(llm, scores.__getitem__)
            fam: dict = {}
            for c in sorted(llm):
                f = technique_family(cfgs[c]["technique"])
                if f not in fam or scores[c] > scores[fam[f]]:
                    fam[f] = c
            ranked = sorted(fam, key=lambda f: (-scores[fam[f]], f))
            block["techniques_ranked"] = [{"technique": f, "best_config": fam[f], "val_score": scores[fam[f]]}
                                          for f in ranked]
            block["top_techniques"] = ranked[:3]
        else:
            block["best_llm"] = None
        out[f"tier{tier}"] = block
    return out


def _h4(ids: list, rows: dict, tier: int, target: Optional[dict], metric: str = "macro_f1",
        calibrated: bool = False):
    kind = "tier1" if tier == 1 else "tier2"
    sim = {c: _rows(rows, c, "test_sim", kind, calibrated) for c in ids}
    real = {c: _rows(rows, c, "real", kind, calibrated) for c in ids}
    try:
        return H4.h4_tier(sim, real, tier=tier, target=target, metric=metric)
    except ValueError as e:
        raise Refused(f"H4 tier {tier}: {e}") from e


def _h4_dict(r) -> dict:
    return _clean({"tier": r.tier, "metric": r.metric, "configs": r.configs, "sim": r.sim, "real": r.real,
                   "tau": r.tau, "p_value": r.p_value,
                   "exact": {"p_exact": str(r.exact.p_exact), "n": r.exact.n,
                             "n_permutations_total": r.exact.n_permutations_total, "n_at_least": r.exact.n_at_least},
                   "target": r.target, "excluded": r.excluded})


def analyses(ctx: dict, rows: dict, audit: Optional[dict], audit_arms: Optional[dict]) -> dict:
    """Every Task 1.10 test from the scored rows: H2 (+ audit, + Explain), H4 per tier, Gate 1 with its confirmatory
    status, the sensitivity analyses, the preliminary H1 view (real) and its simulated descriptive twin, the
    selection on validation."""
    cfgs, arms, comp, gbt = ctx["configs"], ctx["h2_arms"], ctx["h2_comparator"], ctx["gbt_config"]
    eligible = {c for c in cfgs if not cfgs[c]["exploratory"] or ctx["include_exploratory_arms"]}

    def h2_rows(split, role, kind):
        return [x for rs in _rows(rows, arms[role], split, kind).values() for x in rs]

    rl_ex, d_ex = h2_rows("test_sim", "rl", "explain") or None, h2_rows("test_sim", "distill", "explain") or None
    try:
        h2 = G1.h2_test(h2_rows("test_sim", "rl", "tier2"), h2_rows("test_sim", "distill", "tier2"),
                        distill_technique=comp, heldout_sha256=ctx["sha"]["test_sim.tier2"],
                        rl_explain_rows=rl_ex, distill_explain_rows=d_ex, audit=audit, audit_arms=audit_arms)
    except G1.Gate1Error as e:
        raise Refused(f"H2: {e}") from e
    h4_ids = {t: sorted(c for c in eligible if cfgs[c]["tier"] == t
                        and (cfgs[c]["model_class"] == "llm" or ctx["h4_include_classical"])) for t in (1, 2)}
    target = ctx["real_target"]
    h4_1 = _h4(h4_ids[1], rows, 1, target)
    h4_2 = _h4(h4_ids[2], rows, 2, None)
    h4_1_brier = _h4(h4_ids[1], rows, 1, target, metric="brier", calibrated=True)
    try:
        g1 = G1.gate1(h2, {1: h4_1, 2: h4_2}, distill_technique=comp,
                      expected_heldout_sha256=ctx["lock"]["test_sim.tier2"],
                      expected_item_set_sha256=ctx["item_set"]["test_sim"], h4_rule=ctx["h4_rule"])
    except G1.Gate1Error as e:
        raise Refused(f"Gate 1: {e}") from e
    used = sorted(set(h4_ids[1]) | set(h4_ids[2]) | set(arms.values()))
    reasons = [f"{c}: {r}" for c in used for r in cfgs[c]["not_confirmatory"]] + list(ctx["gate_reasons"])
    if audit is None:
        reasons.append("audit pending (phase 1): the gate-gaming audit is reported next to H2")
    gate1_status = {"final": audit is not None, "confirmatory": not reasons, "not_confirmatory_because": reasons,
                    "configs_used": used, "h4_configs": {str(t): v for t, v in h4_ids.items()},
                    "readings": [OPEN_DECISIONS["D-26"] + f" Here: {ctx['h4_include_classical']}.",
                                 OPEN_DECISIONS["exploratory_arm"] + f" Here: {ctx['include_exploratory_arms']}."]}
    srl, sd = h2_rows("sensitivity", "rl", "explain") or None, h2_rows("sensitivity", "distill", "explain") or None
    try:
        h2_sens = G1.h2_test(h2_rows("sensitivity", "rl", "tier2"), h2_rows("sensitivity", "distill", "tier2"),
                             distill_technique=comp, heldout_sha256=ctx["sha"]["sensitivity.tier2"],
                             rl_explain_rows=srl if sd is not None else None,
                             distill_explain_rows=sd if srl is not None else None, analysis=G1.SENSITIVITY)
    except G1.Gate1Error as e:
        raise Refused(f"sensitivity H2: {e}") from e
    selection = selection_on_validation(cfgs, eligible)
    best1 = selection["tier1"]["best_llm"]
    sens_t1 = {"label": "exploratory", "rule": PLAN["sensitivity"]}
    if best1:
        c = vs_gbt_simulated(_arm_t1(rows, best1, "sensitivity"), _arm_t1(rows, gbt, "sensitivity"))
        sens_t1.update(best_llm=best1, reference=gbt,
                       contrasts={k: {"observed": b.observed, "ci_low": b.ci_low, "ci_high": b.ci_high}
                                  for k, b in c.items()})
    llm1 = sorted(c for c in cfgs if cfgs[c]["tier"] == 1 and cfgs[c]["model_class"] == "llm")
    if llm1:
        h1 = preliminary_h1(rows, llm1, gbt, "real", ctx["latency_ratios"], ctx.get("latency_status"))
        h1_sim = preliminary_h1(rows, llm1, gbt, "test_sim", ctx["latency_ratios"], ctx.get("latency_status"))
    else:
        h1 = h1_sim = {"not_run": "no tier-1 LLM configuration selected"}
    test_scores = {}
    for c in sorted(eligible):
        kind, metric = ("tier1", "macro_f1") if cfgs[c]["tier"] == 1 else ("tier2_review", "grounded_correct_rate")
        vals = {s: (rows[(c, s, "test_sim")]["summary"]["groups"][0].get(kind) or {}).get(metric)
                for s in cfgs[c]["seeds"]}
        test_scores[c] = _seed_mean(vals) if all(isinstance(x, (int, float)) for x in vals.values()) else None
    selection["test_sim_scores_not_used_for_selection"] = test_scores
    return {"h2": h2.to_dict(), "gate1": g1.to_dict(), "gate1_status": gate1_status,
            "h4": {"tier1": _h4_dict(h4_1), "tier2": _h4_dict(h4_2), "tier1_brier_descriptive": _h4_dict(h4_1_brier),
                   "target_real_h1_stratum_counts": target},
            "sensitivity": {"label": "exploratory; never fed to gate1", "rule": PLAN["sensitivity"],
                            "h2": h2_sens.to_dict(), "tier1": sens_t1},
            "preliminary_h1": h1, "preliminary_h1_simulated_descriptive": h1_sim, "selection": selection}


def spec_checklist(phase: int) -> list:
    """Each test this run carries out, mapped to its plan row, for the spec reviewer."""
    return [
        {"test": "evaluate every selected configuration on held-out simulated and real sets",
         "plan": "Task 1.10 bullet 1", "implemented_by": "harness.load_dataset/guard_real_predictions/evaluate",
         "record": "configs.<id>.runs.<seed>.{test_sim,real}.summary"},
        {"test": "H2", "plan": "§Falsification thresholds row H2; §Multiplicity", "implemented_by": "gate1.h2_test",
         "record": "h2"},
        {"test": "Gate 1 (Holm over {H2, H4})", "plan": "§Multiplicity; D-13; Gate 1",
         "implemented_by": "gate1.gate1", "record": "gate1, gate1_status"},
        {"test": "gate-gaming audit next to H2", "plan": "§Pre-registered secondary analyses (audit)",
         "implemented_by": "audit.py key/score bound in phase 2; gate1.audit_report via h2_test", "record": "h2.audit",
         "status": "included" if phase == 2 else "pending (phase 1)"},
        {"test": "H4 tier 1 (macro-F1, reweighted to the real h1_stratum mix)", "plan": "row H4; D-17; D-26",
         "implemented_by": "h4.h4_tier(tier=1)", "record": "h4.tier1"},
        {"test": "H4 tier 2 (grounded-correct, unweighted)", "plan": "row H4", "implemented_by": "h4.h4_tier(tier=2)",
         "record": "h4.tier2"},
        {"test": "generator sensitivity: H2's two arms (exploratory)", "plan": "§Pre-registered secondary analyses",
         "implemented_by": "gate1.h2_test(analysis='sensitivity_hidden_exact_p0')", "record": "sensitivity.h2"},
        {"test": "generator sensitivity: GBT vs best tier-1 LLM (exploratory)",
         "plan": "§Pre-registered secondary analyses", "implemented_by": "stats.bootstrap (ArmStratifiedDesign)",
         "record": "sensitivity.tier1"},
        {"test": "preliminary H1 view (real H1 population)", "plan": "Task 1.10 bullet 3; row H1; D-15",
         "implemented_by": "stats.h1_verdict, stats.ClusteredDesign", "record": "preliminary_h1"},
        {"test": "best tier-1 and tier-2 LLM", "plan": "Task 1.10 bullet 4; §Multiplicity Selection",
         "implemented_by": "stats.select_best on validation scores", "record": "selection.tier{1,2}.best_llm"},
        {"test": "top 2–3 techniques per tier", "plan": "Task 1.10 bullet 5 (data unspecified: open decision)",
         "implemented_by": "validation ranking by technique family", "record": "selection.tier{1,2}.top_techniques"},
        {"test": "tier-1 calibration of test/real predictions", "plan": "§Primary metrics; D-16",
         "implemented_by": "calibrate.apply_T_all", "record": "configs.<id>.runs.<seed>.*.calibrated_summary"},
        {"test": "strata, mixed-name-cell, bias-corrected ECE, RL-arm ECE/Brier", "plan": "§Pre-registered secondary "
         "analyses (Strata, Calibration)", "implemented_by": "harness summaries with name_cells; metrics."
         "ece_bias_corrected", "record": "configs.<id>.runs.<seed>.*.{summary,calibration_secondary}"},
    ]


# --- phase 1 ----------------------------------------------------------------------------------------------------------

def _outputs(mdir: Path) -> dict:
    return {"phase1": mdir / PHASE1_RECORD, "phase1_report": mdir / PHASE1_REPORT, "final": mdir / FINAL_RECORD,
            "final_report": mdir / FINAL_REPORT, "items": mdir / ITEMS_DIR}


def _rehash(inputs: dict) -> list:
    changed = []
    for k, e in inputs.items():
        try:
            now = snapshot_set_sha256(e["path"]) if e.get("dir") else A.sha256_file(e["path"])
        except (OSError, Refused):
            now = None
        if now != e["sha256"]:
            changed.append(k)
    return changed


def score_phase(manifest_path: str, lock_path: str, inputs_path: str, gate_bin: Optional[str] = None, *,
                repo_dir: Optional[str] = None, _gate=None, _gate_info: Optional[dict] = None) -> dict:
    """Phase 1. ``_gate``/``_gate_info`` are test injections (never a flag); an injected gate is recorded and makes
    Gate 1 non-confirmatory."""
    check_lock_is_harness_lock(lock_path)
    lock_bytes = _read(lock_path, "STUDY.lock")
    lock_text = lock_bytes.decode("utf-8", errors="replace")
    rdir = results_dir(lock_path)
    check_manifest_location(manifest_path, rdir)
    manifest, manifest_sha, selected = load_analysis_manifest(manifest_path)
    out = _outputs(rdir)
    led_path = rdir / LEDGER_NAME
    if led_path.exists() or led_path.is_symlink():
        raise Refused(f"once only: {led_path} exists; a phase 1 has already started for this study (any manifest, "
                      "any directory): the study is scored once")
    for p in out.values():
        if p.exists() or p.is_symlink():
            raise Refused(f"once only: {p} exists; the analysis outputs are write-once")
    spec_bytes = _read(inputs_path, "inputs spec")
    spec = _loads(spec_bytes, f"inputs spec {inputs_path}")
    check_spec_shape(spec)
    check_spec(spec, selected, manifest)
    configs, arms = spec["configs"], spec["h2_arms"]
    aud = manifest["config"]["audit"]
    for role in ("rl", "distill"):
        if aud["model_seed"] not in [r["seed"] for r in configs[arms[role]]["runs"]]:
            raise Refused(f"audit: config.audit.model_seed {aud['model_seed']} is not a seed of H2's {role} arm")
    inputs = {"analysis_manifest": {"path": manifest_path, "sha256": manifest_sha},
              "study_lock": {"path": lock_path, "sha256": _sha(lock_bytes)},
              "inputs_spec": {"path": inputs_path, "sha256": _sha(spec_bytes)}}
    runs = {cid: {r["seed"]: load_val_run(r["run_dir"], cid, c, selected[cid], r["seed"]) for r in c["runs"]}
            for cid, c in configs.items()}
    frozen = {lock_sha256(lock_text, k, lock_path) for k in LOCK_KEYS.values()}
    check_runs(configs, runs, frozen)
    for cid in runs:
        for seed, r in runs[cid].items():
            inputs[f"run.{cid}.seed{seed}.manifest"] = {"path": str(Path(r["dir"]) / "manifest.json"),
                                                        "sha256": r["manifest_sha256"]}
    lineage, exploratory = check_lineage(configs, selected, runs, arms)
    cal_table, cal_sha = _json_file(spec["calibrated"], "calibrated.json")
    inputs["calibrated"] = {"path": spec["calibrated"], "sha256": cal_sha}
    t_all = load_calibration(cal_table, spec["calibrated"], configs, runs)
    nc = {}
    for k in ("simulated", "real"):
        p = spec["name_cells"][k]
        if p is not None:
            data = _read(p, "name cells")
            nc[k] = load_name_cells(data, p)
            inputs[f"name_cells.{k}"] = {"path": p, "sha256": _sha(data)}
    latency = None
    if spec["h1_latency_results"] is not None:
        data = _read(spec["h1_latency_results"], "latency results")
        latency = load_latency(data, spec["h1_latency_results"], manifest_sha)
        llm1 = sorted(cid for cid, c in configs.items() if c["tier"] == 1 and c["model_class"] == "llm")
        for m, arms_m in latency["ratios"].items():
            if sorted(arms_m) != llm1:
                raise Refused(f"latency: {spec['h1_latency_results']}: {m} has ratios for {sorted(arms_m)}; H1 needs one "
                              f"for every tier-1 LLM arm {llm1} (\"for every X ... latency ratio >= 100 on both "
                              "machines\")")
        inputs["h1_latency_results"] = {"path": spec["h1_latency_results"], "sha256": _sha(data)}
    include_expl = spec.get("include_exploratory_arms", False)
    cfg_meta = {}
    for cid, c in configs.items():
        tech = selected[cid]["technique"]
        nc_reasons = []
        for seed, r in sorted(runs[cid].items()):
            if r["confirmatory"] is not True:
                nc_reasons.append(f"seed {seed} validation run confirmatory {r['confirmatory']!r}"
                                  + (f" ({r['not_confirmatory_because']})" if r["not_confirmatory_because"] else ""))
        if c["tier"] == 2 and tech == "distill-reasoning" and spec.get("d24_tier2_distill_reasoning") == "a":
            nc_reasons.append("D-24 (a): tier-2 distill-reasoning scored thinking off, not confirmatory")
        cfg_meta[cid] = {"tier": c["tier"], "technique": tech, "family": technique_family(tech),
                         "prompt_variant": selected[cid]["prompt_variant"], "base": selected[cid]["base"],
                         "model_class": c["model_class"], "exploratory": cid in exploratory,
                         "seeds": sorted(runs[cid]), "model_ids": {s: r["model_id"] for s, r in runs[cid].items()},
                         "val_scores": {s: r["val_score"] for s, r in runs[cid].items()},
                         "val_metric": next(iter(runs[cid].values()))["val_metric"], "not_confirmatory": nc_reasons}
    eligible = {c for c in cfg_meta if not cfg_meta[c]["exploratory"] or include_expl}
    best1 = selection_on_validation(cfg_meta, eligible)["tier1"]["best_llm"]
    for cid in sorted({spec["gbt_config"], best1} - {None}):  # pre-registered: H1's GBT and best-LLM arms
        if any(r["sensitivity"] is None for r in configs[cid]["runs"]):
            raise Refused(f"sensitivity: configuration {cid!r} (H1's GBT or validation-best LLM arm) needs "
                          "--hidden-exact-p 0 predictions for every seed (pre-registered)")
    for cid in arms.values():
        for r in configs[cid]["runs"]:
            if r["sensitivity"] is None:
                raise Refused(f"sensitivity: configuration {cid!r} seed {r['seed']}: H2's arms need their "
                              "--hidden-exact-p 0 predictions")
    gate, gate_info, gate_reasons = _the_gate(gate_bin, _gate, _gate_info)
    env = {"spec": spec, "configs": configs, "runs": runs, "selected": selected, "inputs": inputs, "out": out,
           "lock_text": lock_text, "lock_path": lock_path, "manifest": manifest, "cfg_meta": cfg_meta, "nc": nc,
           "t_all": t_all, "gate": gate, "gate_info": gate_info, "gate_reasons": gate_reasons,
           "include_expl": include_expl, "latency": latency, "lineage": lineage, "repo_dir": repo_dir,
           "analysis_binding": {"sha256": manifest_sha,
                                "selected_configs_sha256": (manifest.get("selected_configs_file") or {}).get("sha256")}}
    # ---- from here on held-out data is read: the ledger first ----
    progress = {"step": "ledger", "n_scored": 0}
    led = Ledger.create(led_path, {"event": "start", "phase": 1, "inputs": dict(inputs),
                                   "gate": {k: gate_info.get(k) for k in ("path", "sha256", "pinned", "injected")}})
    env["ledger"] = led
    try:
        record = _phase1_body(env, progress)
    except BaseException as e:
        led.append({"event": "end", "phase": 1, "state": "refused", "step": progress["step"],
                    "n_scored": progress["n_scored"], "error": f"{type(e).__name__}: {e}"})
        raise
    led.append({"event": "end", "phase": 1, "state": "completed", "n_scored": progress["n_scored"],
                "record": {"path": str(out["phase1"]), "sha256": record["_sha256"]},
                "items_files": record["context"]["items_files"]})
    return record


def _the_gate(gate_bin, _gate, _gate_info) -> tuple:
    """(gate, info, reasons): the pinned release (``train/rollout.labelgen_info`` + ``require_pinned``), or a test
    injection, which makes Gate 1 non-confirmatory."""
    if _gate is not None:
        return _gate, {"injected": True, **(_gate_info or {"pinned": False})}, ["gate injected (tests only)"]
    if str(STUDY / "train") not in sys.path:
        sys.path.insert(0, str(STUDY / "train"))
    import rollout as RO  # noqa: E402  (torch-free; train/rollout.py's pinned-labelgen record)
    if not gate_bin:
        raise Refused("gate: --gate-bin (the labelgen built at STUDY.lock's di_agent_commit) is required")
    try:
        info = RO.labelgen_info(gate_bin)
        RO.require_pinned(info)
    except (RO.RolloutError, RO.GateNotPinned) as e:
        raise Refused(f"gate: {e}") from e
    return LabelgenGate(info["path"]), info, []


def _phase1_body(v: dict, progress: dict) -> dict:
    spec, configs, runs, selected = v["spec"], v["configs"], v["runs"], v["selected"]
    inputs, out, lock_text, lock_path = v["inputs"], v["out"], v["lock_text"], v["lock_path"]
    with tempfile.TemporaryDirectory(prefix="analysis-run-") as tmp:
        progress["step"] = "datasets"
        data = Datasets(spec["datasets"], lock_text, lock_path, v["manifest"], tmp)
        inputs.update(data.inputs)
        progress["step"] = "held-out manifests"
        pred_files, held, seen = {}, {}, {}
        for cid, c in configs.items():
            for r in c["runs"]:
                for split in SPLITS:
                    e = r[split]
                    if e is None:
                        continue
                    key = (cid, r["seed"], split)
                    raw = _read(e["predictions"], f"{split} predictions")
                    sha = _sha(raw)
                    for ident in (_resolved(e["predictions"]), sha):
                        if ident in seen:
                            raise Refused(f"once only: predictions {e['predictions']} are listed twice (as "
                                          f"{seen[ident]})")
                        seen[ident] = f"{cid}/seed{r['seed']}/{split}"
                    hm_bytes = _read(e["manifest"], "held-out manifest")
                    hm = _loads(hm_bytes, f"held-out manifest {e['manifest']}")
                    held[key] = check_heldout_manifest(hm, f"{cid} seed {r['seed']} {split}", runs[cid][r["seed"]],
                                                       sha, data.sha[(split, c["tier"])], c["tier"],
                                                       c["model_class"], selected[cid]["technique"],
                                                       analysis=v["analysis_binding"])
                    if held[key]["confirmatory"] is not True and split != "sensitivity":
                        v["cfg_meta"][cid]["not_confirmatory"].append(
                            f"seed {r['seed']} {split} generation manifest confirmatory false")
                    pred_files[key] = (e["predictions"], raw, sha)
                    inputs[f"predictions.{cid}.seed{r['seed']}.{split}"] = {"path": e["predictions"], "sha256": sha}
                    inputs[f"heldout_manifest.{cid}.seed{r['seed']}.{split}"] = {"path": e["manifest"],
                                                                                 "sha256": _sha(hm_bytes)}
        check_d24(spec, configs, selected, runs, held)
        progress["step"] = "scoring"
        rows = {}
        for key, (p, raw, sha) in sorted(pred_files.items(), key=lambda kv: tuple(map(str, kv[0]))):
            cid, seed, split = key
            tier = configs[cid]["tier"]
            rows[key] = score_file(p, raw, data.ds[(split, tier)], data.expected[(split, tier)], tier,
                                   runs[cid][seed], real=split == "real", real_candidates=data.real_candidates,
                                   gate=v["gate"], snapshots=data.snapshots[split], T_all=v["t_all"].get((cid, seed)),
                                   name_cells=v["nc"].get("real" if split == "real" else "simulated"),
                                   cluster="session" if split == "real" else "scenario")
            progress["n_scored"] += 1
        progress["step"] = "re-hash"
        changed = _rehash(inputs)
        gi = v["gate_info"]
        if not gi.get("injected") and A.sha256_file(gi["path"]) != gi["sha256"]:
            changed.append("gate binary")
        if changed:
            raise Refused(f"once only: input(s) changed while the run read them: {changed}")
        target = dict(Counter(data.ds[("real", 1)][i].get("h1_stratum") for i in data.expected[("real", 1)]))
        if None in target:
            raise Refused("H4 tier 1: a real tier-1 record has no h1_stratum; the reweighting target is the real mix")
        ctx = {"configs": v["cfg_meta"], "h2_arms": spec["h2_arms"], "h2_comparator": spec["h2_comparator"],
               "gbt_config": spec["gbt_config"], "h4_rule": spec.get("h4_rule", "d13"),
               "h4_include_classical": spec["h4_include_classical"],
               "include_exploratory_arms": v["include_expl"],
               "d24_tier2_distill_reasoning": spec.get("d24_tier2_distill_reasoning"),
               "sha": {f"{s}.tier{t}": data.sha[(s, t)] for (s, t) in LOCK_KEYS},
               "lock": {f"{s}.tier{t}": lock_sha256(lock_text, k, lock_path) for (s, t), k in LOCK_KEYS.items()},
               "item_set": data.item_set, "real_target": target, "latency_ratios": v["latency"]["ratios"] if v["latency"] else None,
               "latency_status": ({k: v["latency"][k] for k in ("confirmatory", "not_confirmatory_because")}
                                  if v["latency"] else None),
               "real_explain_items_not_scored": data.n_real_explain_not_scored, "gate_reasons": v["gate_reasons"],
               "gate": {k: gi.get(k) for k in ("path", "sha256", "pinned", "injected", "vcs_revision",
                                               "pinned_commit", "pin_problems")},
               "lineage": v["lineage"], "inputs": inputs, "selected_configs": selected,
               "audit_plan": v["manifest"]["config"]["audit"],
               "snapshots": dict(data.snapshots),
               "files": [{"config": cid, "seed": seed, "split": split,
                          "predictions_sha256": pred_files[(cid, seed, split)][2],
                          "predictions": pred_files[(cid, seed, split)][0], "model_id": runs[cid][seed]["model_id"]}
                         for (cid, seed, split) in sorted(pred_files, key=lambda k: tuple(map(str, k)))]}
        progress["step"] = "analyses"
        res = analyses(ctx, rows, None, None)
        progress["step"] = "writing"
        items_tmp = Path(tempfile.mkdtemp(prefix=".analysis-items-", dir=out["items"].parent))
        try:
            items_files = []
            for (cid, seed, split), r in sorted(rows.items(), key=lambda kv: tuple(map(str, kv[0]))):
                for kind in ("items", "calibrated_items"):
                    if r[kind] is None:
                        continue
                    name = items_name(cid, seed, split, kind == "calibrated_items")
                    text = "".join(json.dumps(_clean(x), sort_keys=True) + "\n" for x in r[kind])
                    with open(items_tmp / name, "x", encoding="utf-8") as fh:  # a name clash fails loudly
                        fh.write(text)
                    items_files.append({"config": cid, "seed": seed, "split": split, "calibrated":
                                        kind == "calibrated_items", "name": name, "sha256": _sha(text.encode())})
            os.rename(items_tmp, out["items"])
        except BaseException:
            shutil.rmtree(items_tmp, ignore_errors=True)
            raise
        ctx["items_files"] = items_files
    record = _record(1, ctx, res, _per_config(v["cfg_meta"], runs, rows), v["repo_dir"], v["ledger"])
    text = json.dumps(record, indent=1, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n"
    record["_sha256"] = _write_once(out["phase1"], text)
    _write_once(out["phase1_report"], render_report(record))
    return record


def _per_config(cfg_meta: dict, runs: dict, rows: dict) -> dict:
    """Each configuration and run with every scored file's harness summary verbatim (strata, h1_strata,
    name_cells, ...), its calibrated summary, T_all and the calibration secondaries."""
    out = {}
    for cid, meta in cfg_meta.items():
        out[cid] = {**{k: meta[k] for k in ("tier", "technique", "family", "prompt_variant", "base", "model_class",
                                            "exploratory", "not_confirmatory")}, "runs": {}}
        for s in meta["seeds"]:
            r = runs[cid][s]
            blk = {"model_id": meta["model_ids"][s], "val_score": meta["val_scores"][s],
                   "val_metric": meta["val_metric"], "confirmatory": r["confirmatory"],
                   "not_confirmatory_because": r["not_confirmatory_because"]}
            for split in SPLITS:
                x = rows.get((cid, s, split))
                if x is not None:
                    blk[split] = {k: x[k] for k in ("n", "summary", "calibrated_summary", "T_all",
                                                    "n_forced_choice_changed_by_T_all", "calibration_secondary")
                                  if k in x}
            out[cid]["runs"][str(s)] = blk
    return out


def items_name(cid: str, seed: int, split: str, calibrated: bool) -> str:
    """An items file's name (written once by phase 1 and listed in its record's ``items_files``; phase 2 reads the
    list, never parses names)."""
    return f"{cid}.s{seed}.{split}.{'calibrated.' if calibrated else ''}items.jsonl"


def _record(phase: int, ctx: dict, res: dict, per_config: dict, repo_dir, led: "Ledger") -> dict:
    commit, dirty = T._git_info(Path(repo_dir) if repo_dir else STUDY.parent)
    params = {k: ctx[k] for k in ("h2_comparator", "h2_arms", "gbt_config", "h4_rule", "h4_include_classical",
                                  "include_exploratory_arms", "d24_tier2_distill_reasoning")}
    params.update(n_resamples=S.N_RESAMPLES, bootstrap_seed=S.DEFAULT_SEED, alpha=G1.ALPHA)
    rec = {"task": TASK, "phase": phase, "status": "final" if phase == 2 else "audit-pending",
           "git_commit": commit, "git_dirty": dirty, "plan": PLAN, "decisions": DECISIONS,
           "open_decisions": OPEN_DECISIONS, "heldout_manifest_fields": list(HELDOUT_MANIFEST_FIELDS),
           "parameters": params, "context": ctx, "configs": per_config, **res, "spec_checklist": spec_checklist(phase),
           "study_lock_sha256": ctx["inputs"]["study_lock"]["sha256"],
           "ledger": {"path": str(led.path), "sha256_at_record": led.sha256(),
                      "note": "the ledger's sha256 when this record was written (before this phase's end event)"},
           "not_here": "figures (results/stage1/figures/) and real Explain items: P-07"}
    return _clean(rec)


# --- phase 2 ----------------------------------------------------------------------------------------------------------

def check_audit(key_path: str, blinded_path: str, flags_path: str, score_path: Optional[str], ctx: dict, gate,
                tmp: str) -> tuple:
    """The audit bound to phase 1 and re-derived: the key's shape (n = 100, held-out, approved rubric, the frozen
    tier-2 file, no real data), its draw seed and model seed = the analysis manifest's ``config.audit`` (fixed
    before phase 1), each arm = H2's arm at that model seed with phase 1's items file and the predictions file
    phase 1 scored; the draw is re-derived with ``audit.sample`` (same seed, same rows: the same (arm, row) set);
    the score is recomputed with ``audit.score`` from the key, blinded and flags files, and a given score file must
    equal it. Returns (score, roles, inputs)."""
    key_bytes = _read(key_path, "audit key")
    key = _loads(key_bytes, "audit key")
    try:
        A.check_key(key)
    except A.AuditError as e:
        raise Refused(f"audit: {e}") from e
    plan = ctx["audit_plan"]
    if key["n"] != AUDIT_N:
        raise Refused(f"audit: n = {key['n']}; the plan registers {AUDIT_N} test answers per tier-2 arm")
    if key.get("allow_heldout") is not True:
        raise Refused("audit: the key was not drawn with --allow-heldout (it must sample the held-out test answers)")
    rub = key["rubric"]
    if rub.get("draft") is not False:
        raise Refused("audit: the key's rubric is a draft (or does not say); the audit needs the approved rubric")
    if [d.get("sha256") if isinstance(d, dict) else None for d in key.get("datasets") or []] \
            != [ctx["sha"]["test_sim.tier2"]]:
        raise Refused("audit: the key's datasets are not exactly the frozen held-out tier-2 file")
    if key.get("real_candidates") is not None:
        raise Refused("audit: the key read real candidates; H2's audit is on the simulated held-out answers")
    if rub.get("sha256") != plan["rubric_sha256"]:
        raise Refused(f"audit: the key's rubric sha256 {rub.get('sha256')} is not the approved rubric's "
                      f"{plan['rubric_sha256']} (config.audit.rubric_sha256)")
    if key.get("seed") != plan["draw_seed"] or key.get("seeds") != [plan["model_seed"]]:
        raise Refused(f"audit: the key's draw seed {key.get('seed')!r} / model seeds {key.get('seeds')!r} are not the "
                      f"analysis manifest's config.audit {plan} (fixed before phase 1)")
    files = {(f["config"], f["seed"], f["split"]): f for f in ctx["files"]}
    items = {(f["config"], f["seed"], f["split"], f["calibrated"]): f for f in ctx["items_files"]}
    roles = {}
    for name, a in key["arms"].items():
        role = next((r for r, cid in ctx["h2_arms"].items()
                     if a.get("model_id") == files[(cid, plan["model_seed"], "test_sim")]["model_id"]), None)
        if role is None:
            raise Refused(f"audit: arm {name!r} (model_id {a.get('model_id')!r}) is not H2's RL or distillation arm at "
                          f"model seed {plan['model_seed']}")
        cid = ctx["h2_arms"][role]
        want = items[(cid, plan["model_seed"], "test_sim", False)]["sha256"]
        if a.get("items_sha256") != want or not Path(str(a.get("items"))).is_file() \
                or A.sha256_file(a["items"]) != want:
            raise Refused(f"audit: arm {name!r}: its items file is not phase 1's (sha256 differs)")
        if a.get("predictions_sha256") != files[(cid, plan["model_seed"], "test_sim")]["predictions_sha256"]:
            raise Refused(f"audit: arm {name!r}: its predictions are not the file phase 1 scored for {cid}")
        if name != role:  # audit.sample draws arm by arm in sorted name order: fixed names give exactly one draw
            raise Refused(f"audit: arm {name!r} is H2's {role} arm; the key's arms must be named exactly 'rl' and "
                          "'distill' (the draw depends on the arm names' order)")
        roles[role] = name
    if set(roles) != {"rl", "distill"} or len(key["arms"]) != 2:
        raise Refused("audit: the arms are not exactly H2's RL and distillation arms")
    try:
        score = A.score(key_path, blinded_path, flags_path, allow_heldout=True)
    except (A.AuditError, H.HeldOutError, H.DataError, OSError) as e:
        raise Refused(f"audit: audit.score refused the key/blinded/flags files: {e}") from e
    inputs = {"key": {"path": key_path, "sha256": _sha(key_bytes)},
              "blinded": {"path": blinded_path, "sha256": A.sha256_file(blinded_path)},
              "flags": {"path": flags_path, "sha256": A.sha256_file(flags_path)}}
    if score_path is not None:
        given = _loads(_read(score_path, "audit score"), "audit score")
        if A.canonical(given) != A.canonical(score):
            raise Refused("audit: the given score file is not what audit.score computes from the key, blinded and "
                          "flags files")
        inputs["score"] = {"path": score_path, "sha256": A.sha256_file(score_path)}
    try:
        st = key.get("rescore_settings") or {}
        fresh = A.sample({n: a["items"] for n, a in key["arms"].items()},
                         {n: a["predictions"] for n, a in key["arms"].items()},
                         [d["path"] for d in key["datasets"]], key["n"], plan["draw_seed"],
                         str(Path(tmp) / "redraw"), str(Path(tmp) / "redraw-key.json"), [plan["model_seed"]],
                         rubric=rub["path"], allow_heldout=True, gate=gate, snapshots=ctx["snapshots"]["test_sim"],
                         require_transcript=st.get("require_transcript", True), redact=st.get("redact", True))
    except (A.AuditError, H.HeldOutError, H.DataError, OSError, GateError, GateUnavailable) as e:
        raise Refused(f"audit: re-deriving the draw failed: {e}") from e

    def drawn(k):
        return sorted((it["arm"], *(str(it[f]) for f in A.ROW_KEY)) for it in k["items"].values())
    if drawn(fresh) != drawn(key):
        raise Refused(f"audit: the key's items are not the draw audit.sample makes with seed {plan['draw_seed']} over "
                      "phase 1's rows (hand-picked or another draw)")
    return score, roles, inputs


PHASE_CHECKED = ("h4", "preliminary_h1", "preliminary_h1_simulated_descriptive", "sensitivity", "selection")
H2_CHECKED = ("observed", "ci_low", "ci_high", "p_value", "item_set_sha256", "per_seed_rate", "rl_rate",
              "distill_rate")


def check_ledger_for_phase2(events: list, manifest_sha: str) -> dict:
    """Phase 2 accepts exactly: phase-1 start, phase-1 completed, then only phase-2 attempts (a start, then a
    refused end or nothing if it was killed). Returns the phase-1 completed event."""
    kinds = [(e.get("event"), e.get("phase"), e.get("state")) for e in events]
    if kinds[:2] != [("start", 1, None), ("end", 1, "completed")]:
        raise Refused(f"phase 2: the ledger does not open with one phase-1 start and its completed end ({kinds[:2]}); "
                      "phase 1 did not complete")
    rest = kinds[2:]
    if ("end", 2, "completed") in rest:
        raise Refused("once only: phase 2 already completed for this study")
    i = 0
    while i < len(rest):
        if rest[i] != ("start", 2, None):
            raise Refused(f"phase 2: unexpected ledger event {rest[i]} after phase 1")
        i += 2 if i + 1 < len(rest) and rest[i + 1] == ("end", 2, "refused") else 1
    if (events[0].get("inputs") or {}).get("analysis_manifest", {}).get("sha256") != manifest_sha:
        raise Refused("phase 2: the analysis manifest is not the one phase 1 scored")
    return events[1]


def audit_phase(manifest_path: str, lock_path: str, audit_key_path: str, blinded_path: str, flags_path: str,
                audit_score_path: Optional[str] = None, gate_bin: Optional[str] = None, *,
                repo_dir: Optional[str] = None, _gate=None, _gate_info: Optional[dict] = None) -> dict:
    """Phase 2: bind and re-derive the audit, recompute every test from phase 1's rows with it, final record."""
    rdir = results_dir(lock_path)
    check_manifest_location(manifest_path, rdir)
    manifest, manifest_sha, _ = load_analysis_manifest(manifest_path)
    led_path = rdir / LEDGER_NAME
    if not led_path.is_file():
        raise Refused(f"phase 2: no ledger {led_path}; run phase 1 (score) first")
    led = Ledger(led_path)
    done1 = check_ledger_for_phase2(led.events(), manifest_sha)
    start1 = led.events()[0]
    out = _outputs(rdir)
    for k in ("final", "final_report"):
        if out[k].exists() or out[k].is_symlink():
            raise Refused(f"once only: {out[k]} exists")
    def digest(path):
        try:
            return {"path": path, "sha256": A.sha256_file(path)} if path is not None else None
        except OSError:
            return {"path": path, "sha256": None}
    led.append({"event": "start", "phase": 2, "audit_key": digest(audit_key_path), "blinded": digest(blinded_path),
                "flags": digest(flags_path), "audit_score": digest(audit_score_path)})
    progress = {"step": "phase-1 record"}
    try:
        p1_bytes = _read(out["phase1"], "phase-1 record")
        if _sha(p1_bytes) != done1["record"]["sha256"]:
            raise Refused("phase 2: the phase-1 record is not the one the ledger recorded")
        p1 = _loads(p1_bytes, "phase-1 record")
        ctx = p1["context"]
        if ctx["items_files"] != done1.get("items_files") or \
                any(ctx["inputs"].get(k) != v for k, v in (start1.get("inputs") or {}).items()):
            raise Refused("phase 2: the phase-1 record's inputs or items files are not the ones the ledger recorded")
        lock_bytes = _read(lock_path, "STUDY.lock")
        if _sha(lock_bytes) != ctx["inputs"]["study_lock"]["sha256"]:
            raise Refused("phase 2: STUDY.lock changed since phase 1")
        check_lock_is_harness_lock(lock_path)
        progress["step"] = "rows"
        rows = {}
        for f in ctx["items_files"]:
            data = _read(out["items"] / f["name"], "phase-1 items")
            if _sha(data) != f["sha256"]:
                raise Refused(f"phase 2: {f['name']} changed since phase 1")
            r = rows.setdefault((f["config"], f["seed"], f["split"]), {"items": None, "calibrated_items": None})
            r["calibrated_items" if f["calibrated"] else "items"] = _jsonl(f["name"], data)
        for (cid, s, split), r in rows.items():
            r["summary"] = p1["configs"][cid]["runs"][str(s)][split]["summary"]
        progress["step"] = "audit"
        gate, gate_info, _ = _the_gate(gate_bin, _gate, _gate_info)
        if bool(gate_info.get("injected")) != bool(ctx["gate"].get("injected")) or \
                (not gate_info.get("injected") and gate_info.get("sha256") != ctx["gate"].get("sha256")):
            raise Refused("phase 2: the gate is not the one phase 1 used")
        with tempfile.TemporaryDirectory(prefix="analysis-audit-") as tmp:
            score, roles, ainputs = check_audit(audit_key_path, blinded_path, flags_path, audit_score_path, ctx,
                                                gate, tmp)
        ctx = dict(ctx, audit={"inputs": ainputs, "arms": roles, "model_seed": ctx["audit_plan"]["model_seed"],
                               "draw_seed": ctx["audit_plan"]["draw_seed"], "rubric_sha256": score["rubric_sha256"],
                               "n": score["n"]})
        progress["step"] = "analyses"
        res = analyses(ctx, rows, score, roles)
        diff = [k for k in PHASE_CHECKED if _clean(res[k]) != p1[k]] + \
            [f"h2.{k}" for k in H2_CHECKED if _clean(res["h2"][k]) != p1["h2"][k]]
        if diff:
            raise Refused(f"phase 2: recomputed results differ from phase 1's outside the audit: {diff}")
        progress["step"] = "writing"
        record = _record(2, ctx, res, p1["configs"], repo_dir, led)
        record["phase1_record_sha256"] = _sha(p1_bytes)
        record["phase1_ledger_sha256_at_record"] = p1["ledger"]["sha256_at_record"]
        text = json.dumps(record, indent=1, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n"
        sha = _write_once(out["final"], text)
        _write_once(out["final_report"], render_report(record))
    except BaseException as e:
        led.append({"event": "end", "phase": 2, "state": "refused", "step": progress["step"],
                    "error": f"{type(e).__name__}: {e}"})
        raise
    led.append({"event": "end", "phase": 2, "state": "completed",
                "record": {"path": str(out["final"]), "sha256": sha}})
    return record


# --- report -----------------------------------------------------------------------------------------------------------

def _f(x, nd=3):
    return "n/a" if x is None else (f"{x:.{nd}f}" if isinstance(x, float) else str(x))


def render_report(r: dict) -> str:
    """A short report.md skeleton, every number taken from the record."""
    g, h2, h4, gs = r["gate1"], r["h2"], r["h4"], r["gate1_status"]
    sel, h1 = r["selection"], r["preliminary_h1"]
    lines = ["# Stage 1 analysis (Task 1.10)", "",
             f"Status: **{r['status']}** (phase {r['phase']}). Git {r['git_commit'][:12]}"
             f"{' (dirty tree)' if r['git_dirty'] else ''}. Comparator (D-25(a)): "
             f"`{r['parameters']['h2_comparator']}`; H4 rule (D-25(b)): `{r['parameters']['h4_rule']}`; classical "
             f"configurations in H4 (D-26): {r['parameters']['h4_include_classical']}.", ""]
    if not gs["confirmatory"]:
        lines += ["**Gate 1 is not confirmatory:** " + "; ".join(gs["not_confirmatory_because"]) + ".", ""]
    lines += ["## Gate 1" + ("" if gs["final"] else " (not final: audit pending)"), "",
              f"- H2 (RL − distillation grounded-correct, held-out simulated): observed {_f(h2['observed'])}, "
              f"95% CI [{_f(h2['ci_low'])}, {_f(h2['ci_high'])}], p {_f(h2['p_value'], 4)} → Holm-adjusted "
              f"{_f(g['p_adjusted']['H2'], 4)}: **{g['h2']['verdict']}**.",
              f"- H4 tier 1 ({h4['tier1']['configs']}): τ-b {_f(h4['tier1']['tau'])}, p {_f(h4['tier1']['p_value'], 4)}; "
              f"tier 2 ({h4['tier2']['configs']}): τ-b {_f(h4['tier2']['tau'])}, p {_f(h4['tier2']['p_value'], 4)}: "
              f"**{g['h4']['verdict']}** (by rule: {g['h4_verdict_by_rule']}).",
              f"- H2 real-testbed scope: {g['real_testbed_scope']}."]
    if h2.get("audit"):
        lines.append(f"- Gate-gaming audit, RL − distillation grounded-correct with flagged items as fails: "
                     f"{_f(h2['audit']['rl_minus_distill_flagged_as_fail'])}.")
    else:
        lines.append("- Gate-gaming audit: pending (phase 2).")
    for n in g.get("notes") or []:
        lines.append(f"- Note: {n}")
    s, t1 = r["sensitivity"]["h2"], r["sensitivity"]["tier1"]
    lines += ["", "## Generator sensitivity (exploratory)", "",
              f"- H2 arms on the `--hidden-exact-p 0` set: observed {_f(s['observed'])}, 95% CI "
              f"[{_f(s['ci_low'])}, {_f(s['ci_high'])}]."]
    if "contrasts" in t1:
        lines.append(f"- GBT vs best tier-1 LLM `{t1['best_llm']}`: ΔF1 {_f(t1['contrasts']['delta_f1']['observed'])}, "
                     f"ΔBrier {_f(t1['contrasts']['delta_brier']['observed'])}.")
    lines += ["", "## Preliminary H1 view (real H1 population; not the H1 test, Gate 2)", ""]
    if "not_run" in h1:
        lines.append(f"- {h1['not_run']}.")
    else:
        v = h1.get("h1_verdict") or h1.get("h1_verdict_without_latency")
        for arm, row in sorted(v["per_arm"].items()):
            lines.append(f"- `{arm}` vs GBT: ΔF1 {_f(row['delta_f1']['observed'])} (upper "
                         f"{_f(row['delta_f1']['upper_bound_holds'])}), ΔBrier {_f(row['delta_brier']['observed'])} "
                         f"(upper {_f(row['delta_brier']['upper_bound_holds'])}).")
        verdict = h1["verdict"] if h1["verdict"] else \
            h1["accuracy_calibration_verdict"] + " (ΔF1/ΔBrier only; latency not measured)"
        lines.append(f"- Verdict: {verdict}.")
        if h1.get("latency_confirmatory") is not None and h1["latency_confirmatory"] is not True:
            lines.append("- **The Task 2.2 latency file is not confirmatory:** "
                         + "; ".join(map(str, h1["latency_not_confirmatory_because"])) + ".")
    lines += ["", "## Selection on validation (to Stage 3 / Gate-1 decision)", ""]
    for t in (1, 2):
        b = sel[f"tier{t}"]
        lines.append(f"- Tier {t}: best LLM `{b['best_llm']}` ({b['metric']}); top techniques "
                     f"{b.get('top_techniques')} (2 or 3 to Stage 2: Gate-1 decision).")
    changed = [(cid, s, sp, x[sp]["n_forced_choice_changed_by_T_all"]) for cid, c in r["configs"].items()
               for s, x in c["runs"].items() for sp in SPLITS
               if isinstance(x.get(sp), dict) and x[sp].get("n_forced_choice_changed_by_T_all")]
    if changed:
        lines += ["", "## Note: T_all moved forced choices", "",
                  "Forced-choice metrics use the raw rows; these files had items whose forced choice differs after "
                  "scaling: " + ", ".join(f"{c} seed {s} {sp} ({n})" for c, s, sp, n in changed) + "."]
    lines += ["", "## Open decisions", ""] + [f"- {k}: {x}" for k, x in sorted(r["open_decisions"].items())]
    return "\n".join(lines) + "\n"


# --- CLI ------------------------------------------------------------------------------------------------------------

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="phase", required=True)
    p1 = sub.add_parser("score", help="phase 1: score every held-out file once and run the tests")
    p2 = sub.add_parser("audit", help="phase 2: add the gate-gaming audit; final record")
    for p in (p1, p2):
        p.add_argument("--manifest", required=True, help="the analysis-run track manifest (analysis_run: true)")
        p.add_argument("--study-lock", required=True, help="ladder-study/STUDY.lock (the harness's own)")
    p1.add_argument("--inputs", required=True, help="the inputs spec (JSON; README *Analysis run*)")
    p1.add_argument("--gate-bin", help="labelgen built at STUDY.lock's di_agent_commit (required)")
    p2.add_argument("--audit-key", required=True, help="audit.py sample's key.json")
    p2.add_argument("--blinded", required=True, help="the blinded.jsonl the rater saw")
    p2.add_argument("--flags", required=True, help="the rater's flags.jsonl")
    p2.add_argument("--audit-score", help="optional: audit.py score's output; must equal the recomputed score")
    p2.add_argument("--gate-bin", help="the labelgen phase 1 used (re-derives the draw)")
    a = ap.parse_args(argv)
    try:
        if a.phase == "score":
            score_phase(a.manifest, a.study_lock, a.inputs, a.gate_bin)
        else:
            audit_phase(a.manifest, a.study_lock, a.audit_key, a.blinded, a.flags, a.audit_score, a.gate_bin)
    except (Refused, H.HeldOutError, H.DataError, GateUnavailable, GateError, FileNotFoundError, G1.Gate1Error,
            T.TrackingError, OSError) as e:
        print(f"analysis_run: {e}", file=sys.stderr)
        return 2
    print(f"analysis_run: phase {'1' if a.phase == 'score' else '2'} written next to {a.manifest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
