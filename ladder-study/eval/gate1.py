"""Gate 1: the pre-registered H2 test and the Gate-1 decision (Holm over {H2, H4}).

Frozen plan text this module implements (``small-models-review-ladder-plan.md``, frozen 2026-12-04; D-13 and
D-15 are the user's 2026-12-28 decisions):

* H2: "For tier 2, RL with a verifiable reward beats SFT distillation from the teacher at equal total
  student-training compute, on the grounded-correct rate, for a 1.7B student. *Tested at Gate 1.*"
* Table: "H2 | RL − distillation grounded-correct rate, held-out simulated families | lower 95% CI bound > 0 |
  CI includes 0 or favours distillation".
* §Primary metrics: "H2's endpoint is grounded-correct on `tier2_review`; Explain grounded-correct is a
  secondary. Reported with every grounded-correct: majority decision accuracy, defer rate, gate-pass rate, per
  held-out family."
* §Falsification thresholds: "Simulated-set intervals use a crossed bootstrap over seeds × scenarios (10 000
  resamples, percentile intervals)."
* §Multiplicity: "Gate 1 = {H2, H4}, Holm at α = 0.05; ... Conditions that must all hold are intersection-union
  tests (no correction); refutation calls are Bonferroni-adjusted over every test whose failure would refute
  (H1: α/(2K+1) over K LLM arms; H3: α/2; H4: α/2). p-values by inversion of the stated bootstrap intervals; H4's
  by exact permutation. ... **Scope:** H2's claim extends to the real testbed only if H4 holds for tier 2."
* D-13: "the §Multiplicity paragraph is authoritative: Gate 1 = {H2, H4} is one family, Holm at α = 0.05, and
  H4's refutation is tested at α/2."
* D-15: a "95% CI bound" is a bound of the two-sided interval (``README.md``, *Bound convention*).
* §Pre-registered secondary analyses: "Gate-gaming audit: 100 random test answers per tier-2 arm (RL and
  distillation), blinded to arm, ...; grounded-correct recomputed with flagged items as fails, reported next to
  H2." and "Generator sensitivity (exploratory): ... H2's two arms on the `--hidden-exact-p 0` held-out set."
* Task 1.8: "GRPO from the Task 1.5 gold-label SFT checkpoint of the same seed" (H2's RL arm) and "Exploratory
  extra arm: GRPO from the Task 1.6 distilled checkpoint (not part of H2)". Task 1.6: "SFT on teacher traces
  (answer-only and with reasoning), 5 seeds"; Task 1.8: "within the reduced cap; 5 seeds". §Budgets: "Seeds: 5 in
  Stage 1".

Readings (each also in ``README.md``, *Gate 1*):

1. **Pairing.** The two arms answer the same held-out items, so scenarios are shared and drawn once per resample.
   Seeds are not paired: an RL seed is warm-started from the SFT checkpoint "of the same seed", but a distillation
   seed is an independent run, so RL seed s and distillation seed s share a number, not a model. The default
   design (``pairing="independent"``, ``ArmStratifiedDesign``) draws each arm's seeds with replacement from that
   arm's own seeds, independently, crossed with one shared draw of scenarios. A real coupling through a shared
   seed number (e.g. a common data order) would most likely be positive and small; ignoring it then widens the
   interval. ``pairing="matched"`` (both arms keyed on the same seed ids in one ``stats.HierarchicalDesign``, the
   mechanism ``stats.py`` describes for separate-row arms) is a sensitivity design: non-confirmatory.
2. **Comparator.** The plan does not say which Task 1.6 arm is "SFT distillation"; ``distill_technique``
   (``distill-answer`` | ``distill-reasoning``, as ``train/score_checkpoint.py`` names the arms) is required by
   ``h2_test`` and again by ``gate1``, which refuses an H2 result for any other arm. The comparator must be fixed
   (and recorded) before the held-out rows are unblinded; it is an open user decision (D-25). Tier-2
   ``distill-reasoning`` is currently scored thinking-off and marked not confirmatory by P-09 (D-24, open); a
   Gate-1 result on it carries that note.
3. **H4 in the Holm family.** H4 holds only if both tiers hold (intersection-union), so its member p is the
   intersection-union p, ``max(p_tier1, p_tier2)`` of the raw exact p's. Holm runs over ``[p_H2, p_H4]`` with
   ``stats.holm``. Per-tier verdicts use ``h4.h4_tier_verdict``. Under ``h4_rule="d13"`` (default) a tier is
   refuted iff its raw p ≥ α/2, held iff p < α/2 and τ ≥ 0.6 -- Bonferroni over the two tier tests "whose failure
   would refute", as §Multiplicity and D-13 say. That implies H4's Holm-adjusted p < α. ``h4_rule="holm"`` is the
   reading of ``h4.py``'s docstring: each tier's Holm-adjusted p (``stats.holm([p_H2, p_tier])``) compared at α.
   The two differ only in one zone: H2 rejected at Holm step 1, a tier's raw p in [α/2, α) and τ ≥ 0.6. There
   Holm's step 2 rejects H4's null, so the table's holds condition ("p < 0.05 (Holm within Gate 1 with H2)") is
   met, while D-13's "refuted at α/2" refutes that tier: the plan gives both verdicts. ``d13`` (the default)
   overrides Holm's step-2 holds call in that zone, i.e. it moves H4's holds threshold from Holm's α to α/2 per
   tier; ``holm`` keeps Holm's call. Both verdicts are always reported (``h4_verdict_by_rule``, and
   ``holm_holds`` next to the d13 verdict). The choice is an open user decision (D-25).
   Note: H4's *null* (no rank agreement) is what enters Holm, not τ. So H2 is promoted to α at step 2 whenever
   H4's member p < α/2, even if H4's verdict is only ``partial`` (τ < 0.6); that is valid under closed testing.
4. **H2 verdict.** H2 is ``holds`` or ``refuted``: the table's two conditions are complementary at one level and
   §Multiplicity lists no separate refutation α for H2. H2's p is the inversion of the two-sided percentile
   interval (D-15) for "difference > 0": ``p_H2 = min(1, 2 * p_greater(0))``, with ``p_greater`` the percentile
   p ``(1 + #{samples <= 0}) / (1 + B)``. H2 holds iff its Holm-adjusted p < α. Holm tests H2 at α/2 when its p
   is the smaller, at α when H4 was rejected first (``min(1, 2 p_H4) < α``), and not at all otherwise. At that
   level α_eff the plan's "lower 95% CI bound > 0" becomes "lower bound of the two-sided (1 − α_eff) interval
   > 0", i.e. ``lower_bound(1 − α_eff / 2) > 0`` (the α_eff/2 quantile); the result reports that bound and
   whether it agrees with the p-based call (they can differ only through the +1 in the p numerator, which makes
   the p call the stricter one; the p call decides). Consequence of D-15 plus Holm: at Holm step 1 H2 needs
   ``2 p_greater < α/2``, i.e. a one-sided p below α/4 (0.0125); at step 2, below α/2.
5. **Scope.** ``real_testbed_scope`` is true iff H4's tier-2 verdict is ``holds`` under the rule used.

**Confirmatory configuration.** ``h2_test`` accepts any setting (sensitivity and exploratory runs) but records every
knob and marks the result confirmatory only for the registered one: ``analysis="primary"``, RL technique ``grpo``,
``pairing="independent"``, at least 5 seeds per arm and ``min_seeds >= 5``, every held-out family required and
present, α = 0.05, 10 000 resamples, and the module's fixed ``BOOTSTRAP_SEED`` (no caller-chosen bootstrap seed).
``gate1`` refuses anything else with a message naming the knob. The plan registers exactly five seeds per arm
(Task 1.6 "SFT on teacher traces (answer-only and with reasoning), 5 seeds"; Task 1.8 "within the reduced cap; 5
seeds"), so more seeds is also a departure: picking 5 of 7 trained seeds is a selection step.

**Held-out binding.** ``h2_test`` needs ``heldout_sha256``, the digest of the frozen held-out tier-2 file the rows
were scored from (items-out rows carry none; P-07 takes it from the harness summary's ``dataset_sha256``). That
digest is a label the caller asserts, so ``h2_test`` also records ``item_set_sha256``, the digest of the sorted
``item_id`` s it actually used (both arms answer the same items), and ``gate1`` compares it with
``expected_item_set_sha256``, which the caller derives from the frozen file's records with
``expected_item_set_sha256(records)``. A subset of the items (a dropped scenario, an incomplete scoring) is refused
whatever label it carries. The ``--hidden-exact-p 0`` set (``sens-v1``) has the *same* scenario keys and seeds as
the primary held-out set (DATASETS.md) and overlaps it in item ids; its item set differs because its candidate sets
differ (and so the cap's selection), which makes its digest differ in practice -- an empirical property of the
generator, which P-07 asserts once at freeze time (the two expected item-set digests differ). The digest binds ids,
not content: a file with the same ids and other labels is covered only by ``heldout_sha256``. What remains
procedural: that the records passed to ``expected_item_set_sha256`` are the frozen file's (P-07 reads them from the
file whose sha256 is ``heldout_sha256``).

**Tamper evidence.** ``gate1`` does not trust stored numbers: it recomputes ``p_greater``, ``p_value`` and the two-sided
interval from the stored bootstrap samples and refuses a mismatch, cross-checks ``observed`` against the
bootstrap's (both digested; it cannot be recomputed without the rows), and checks ``digest``: the sha256
of every field of the result -- the configuration, the numbers, the descriptive rates, ``secondaries`` and
``audit`` included -- and of the samples' bytes, written by ``h2_test`` (the bootstrap's own ``ci_low``/``ci_high``
are not digested; nothing reads them, the bounds come from the samples). So a reported rate or secondary that was
edited after ``h2_test`` is refused too, although the decision does not use it (the digest is the only check on
those fields; they are not recomputed, since gate1 has no rows). H4 tier results are recomputed: τ-b and the exact
p from the result's own seed-averaged ``sim``/``real`` scores (``stats.kendall_exact_test``, as ``h4.h4_tier``
does). None of this stops a caller who rebuilds a consistent forgery in-process, which no in-process check can.
``H2Result.to_dict()``/``from_dict()`` and ``Gate1Result.to_dict()`` give JSON-safe records (P-07 stores them);
a round trip keeps the digest valid, so ``gate1`` can run in another process than ``h2_test``.

Inputs are the harness's ``--items-out`` rows (``SCHEMA.md``): held-out simulated ``kind == "tier2"`` rows of
one RL arm (``technique == "grpo"``) and one distillation arm, every seed of an arm covering the same items, and
the two arms the same items. Explain rows (``kind == "explain"``) are passed separately for the secondary.
Refused, with a ``Gate1Error`` naming the guard: a missing field, a wrong kind or technique, a row outside the
held-out families or from the real set, an incomplete or mismatched item set, a duplicate row, two checkpoints for
one seed, one checkpoint under two seeds or in both arms (pseudo-replication; by the full ``model_id`` and, when the
id carries P-09's ``+<run_id>@<adapter sha12>`` suffix, by the adapter hash after the last ``@``), fewer seeds than
``min_seeds``
(default 5, the plan's Stage-1 count). Not checked (rows do not carry it):
equal training compute and that the RL rows come from the SFT warm start rather than the exploratory
GRPO-from-distill arm (both ``technique == "grpo"``); P-07 checks those from the run manifests.

Everything is deterministic given ``seed``; no file I/O.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Mapping, Optional, Sequence

import numpy as np

import h4
import harness as H
import stats as S

# --- constants and rule text ---------------------------------------------------------------------------------

REVIEW_KIND, EXPLAIN_KIND = "tier2", "explain"
RL_TECHNIQUE = "grpo"  # train/config.py TECHNIQUES; score_checkpoint.arm_technique
DISTILL_TECHNIQUES = ("distill-answer", "distill-reasoning")  # score_checkpoint.arm_technique
HELDOUT_FAMILIES = H.HELDOUT_FAMILIES
MIN_SEEDS = 5  # plan §Budgets: "Seeds: 5 in Stage 1"
REGISTERED_SEEDS = 5  # Tasks 1.6 / 1.8: "5 seeds" per arm -- exactly five for a confirmatory result
MIN_SEEDS_FLOOR = 2  # a seeds bootstrap needs at least two seeds to resample
PAIRINGS = ("independent", "matched")
PRIMARY, SENSITIVITY = "primary", "sensitivity_hidden_exact_p0"
ANALYSES = (PRIMARY, SENSITIVITY)
H4_RULES = ("d13", "holm")
HOLDS, REFUTED = "holds", "refuted"
ALPHA = 0.05  # §Multiplicity: "Holm at α = 0.05"
BOOTSTRAP_SEED = S.DEFAULT_SEED  # the fixed bootstrap seed of a confirmatory H2 result
_SHA256_HEX = frozenset("0123456789abcdef")
D24_NOTE = ("D-24 (open): the tier-2 distill-reasoning arm is scored thinking-off and marked not confirmatory by "
            "train/score_checkpoint.py; a Gate-1 result against it inherits that status until D-24 is decided.")
FAVOURS_NOTE = ("favours_distillation is descriptive: the upper end of the unadjusted two-sided 95% interval < 0; "
                "it is not a refutation test (H2 is refuted whenever it does not hold).")

REQUIRED_FIELDS = ("item_id", "model_id", "technique", "seed", "family", "scenario", "kind", "gate_passed",
                   "correct", "grounded_correct")
REVIEW_FIELDS = ("action", "constant_correct")
EXPLAIN_FIELDS = ("template", "answer_key")

H2_RULE = ("H2 | RL − distillation grounded-correct rate, held-out simulated families | lower 95% CI bound > 0 | "
           "CI includes 0 or favours distillation")
INTERVAL_RULE = ("Simulated-set intervals use a crossed bootstrap over seeds × scenarios (10 000 resamples, "
                 "percentile intervals).")
MULTIPLICITY_RULE = ("Gate 1 = {H2, H4}, Holm at α = 0.05; ... refutation calls are Bonferroni-adjusted over every "
                     "test whose failure would refute (... H4: α/2). p-values by inversion of the stated bootstrap "
                     "intervals; H4's by exact permutation.")
D13_RULE = ("D-13: the §Multiplicity paragraph is authoritative: Gate 1 = {H2, H4} is one family, Holm at α = 0.05, "
            "and H4's refutation is tested at α/2.")
SCOPE_RULE = "H2's claim extends to the real testbed only if H4 holds for tier 2."
AUDIT_RULE = ("Gate-gaming audit: 100 random test answers per tier-2 arm (RL and distillation), blinded to arm, ...; "
              "grounded-correct recomputed with flagged items as fails, reported next to H2.")


class Gate1Error(ValueError):
    """Rows or results the Gate-1 test refuses; the message names the guard."""


# --- design ----------------------------------------------------------------------------------------------------

class ArmStratifiedDesign(S.HierarchicalDesign):
    """Crossed seeds x scenarios with seeds stratified by arm: each resample draws the scenarios once (shared by
    both arms, which answer the same items) and each arm's seeds with replacement from that arm's own seeds,
    independently. Every item of a drawn (arm, seed, scenario) cell is kept, once per draw. Built on
    ``stats.HierarchicalDesign`` with seed keys ``(arm, seed)``; only the draw differs."""

    def __init__(self, arms: Sequence, seeds: Sequence, scenarios: Sequence):
        arms, seeds = S._keys(arms), S._keys(seeds)
        if len(arms) != len(seeds):
            raise ValueError("arms and seeds must be the same length")
        super().__init__(list(zip(arms, seeds)), scenarios)
        self.arm_seeds = {a: [k for k in self.seeds if k[0] == a] for a in sorted(set(arms), key=repr)}

    def sample(self, rng: np.random.Generator) -> np.ndarray:
        cs = rng.integers(0, len(self.scenarios), size=len(self.scenarios))
        out = []
        for a in self.arm_seeds:
            ks = self.arm_seeds[a]
            for i in rng.integers(0, len(ks), size=len(ks)):
                for j in cs:
                    cell = (ks[i], self.scenarios[j])
                    if cell in self.cells:
                        out.append(self.cells[cell])
        return np.concatenate(out) if out else np.empty(0, dtype=int)


# --- row checks --------------------------------------------------------------------------------------------------

def _is_seed(s) -> bool:
    return isinstance(s, (int, np.integer)) and not isinstance(s, bool)


def _check_arm(rows: Sequence[Mapping], arm: str, kind: str, technique: str, min_seeds: int) -> dict:
    """Validate one arm's rows; return {seed: {item_id: row}}."""
    if not rows:
        raise Gate1Error(f"{arm}: no rows")
    need = REQUIRED_FIELDS + (REVIEW_FIELDS if kind == REVIEW_KIND else EXPLAIN_FIELDS)
    by_seed: dict = {}
    model_of: dict = {}
    seed_of_model: dict = {}
    seed_of_adapter: dict = {}
    item_where: dict = {}
    for i, r in enumerate(rows):
        missing = [f for f in need if f not in r]
        if missing:
            raise Gate1Error(f"{arm} row {i}: missing field(s) {missing}")
        if r["kind"] != kind:
            raise Gate1Error(f"{arm} row {i} ({r['item_id']}): kind {r['kind']!r}, expected {kind!r} "
                             f"({'H2 endpoint: tier2_review rows only' if kind == REVIEW_KIND else 'Explain rows'})")
        if r["technique"] != technique:
            raise Gate1Error(f"{arm} row {i} ({r['item_id']}): technique {r['technique']!r}, expected {technique!r}")
        if r["family"] not in HELDOUT_FAMILIES:
            raise Gate1Error(f"{arm} row {i} ({r['item_id']}): family {r['family']!r} is not a held-out simulated "
                             f"family {sorted(HELDOUT_FAMILIES)}; H2 is tested on held-out simulated families only")
        if r.get("session") is not None or r.get("config") is not None:
            raise Gate1Error(f"{arm} row {i} ({r['item_id']}): carries real-set keys (session/config); H2 is "
                             "tested on simulated data only")
        if not _is_seed(r["seed"]):
            raise Gate1Error(f"{arm} row {i} ({r['item_id']}): model seed {r['seed']!r} is not an integer")
        for f in ("gate_passed", "correct", "grounded_correct"):
            if not isinstance(r[f], bool):
                raise Gate1Error(f"{arm} row {i} ({r['item_id']}): `{f}` must be a bool, got {r[f]!r}")
        if r["grounded_correct"] != (r["gate_passed"] and r["correct"]):
            raise Gate1Error(f"{arm} row {i} ({r['item_id']}): grounded_correct != gate_passed and correct "
                             "(not a harness row)")
        seed = int(r["seed"])
        if model_of.setdefault(seed, r["model_id"]) != r["model_id"]:
            raise Gate1Error(f"{arm}: seed {seed} has two checkpoints ({model_of[seed]!r}, {r['model_id']!r}); "
                             "one model per seed")
        if seed_of_model.setdefault(r["model_id"], seed) != seed:
            raise Gate1Error(f"{arm}: model {r['model_id']!r} is scored under seeds {seed_of_model[r['model_id']]} and "
                             f"{seed}; one checkpoint cannot stand in for two seeds (pseudo-replication)")
        adapter = _adapter(r["model_id"])
        if adapter is not None and seed_of_adapter.setdefault(adapter, seed) != seed:
            raise Gate1Error(f"{arm}: adapter {adapter!r} (model_id suffix after '@') is scored under seeds "
                             f"{seed_of_adapter[adapter]} and {seed}; one adapter cannot stand in for two seeds")
        where = (r["scenario"], r["family"])
        if item_where.setdefault(r["item_id"], where) != where:
            raise Gate1Error(f"{arm}: item {r['item_id']!r} has two scenarios/families {item_where[r['item_id']]} "
                             f"and {where}")
        items = by_seed.setdefault(seed, {})
        if r["item_id"] in items:
            raise Gate1Error(f"{arm}: duplicate row for item {r['item_id']!r}, seed {seed}")
        items[r["item_id"]] = r
    if len(by_seed) < min_seeds:
        raise Gate1Error(f"{arm}: {len(by_seed)} seed(s) {sorted(by_seed)}; at least {min_seeds} needed "
                         "(plan: 5 seeds in Stage 1)")
    ref_seed = min(by_seed)
    ref = set(by_seed[ref_seed])
    for s, items in by_seed.items():
        if set(items) != ref:
            raise Gate1Error(f"{arm}: seed {s} covers a different item set than seed {ref_seed} "
                             f"({len(set(items) - ref)} extra, {len(ref - set(items))} missing); every seed must "
                             "answer the same items")
    return by_seed


_P09_SUFFIX = re.compile(r"\+[^+@]+@([0-9a-f]{12})$")  # score_checkpoint: <repo>+<run_id>@<adapter sha256[:12]>


def _adapter(model_id) -> Optional[str]:
    """The adapter hash of a P-09 model_id ``<repo>+<run_id>@<adapter sha12>``, or None when the id does not end in
    that suffix (e.g. a ``repo@revision`` pin such as ``org/rl-s0@main``)."""
    if isinstance(model_id, str):
        m = _P09_SUFFIX.search(model_id)
        if m:
            return m.group(1)
    return None


def _models(by_seed: dict) -> set:
    return {r["model_id"] for items in by_seed.values() for r in items.values()}


def _adapters(by_seed: dict) -> set:
    return {a for a in (_adapter(m) for m in _models(by_seed)) if a is not None}


def _check_pair(rl: dict, dist: dict, pairing: str, require_all_families: bool, what: str) -> None:
    shared = _models(rl) & _models(dist)
    if shared:
        raise Gate1Error(f"{what}: model(s) {sorted(shared)} appear in both arms; RL and distillation are different "
                         "checkpoints")
    shared = _adapters(rl) & _adapters(dist)
    if shared:
        raise Gate1Error(f"{what}: adapter(s) {sorted(shared)} appear in both arms; RL and distillation are different "
                         "checkpoints")
    rl_items, d_items = set(next(iter(rl.values()))), set(next(iter(dist.values())))
    if rl_items != d_items:
        raise Gate1Error(f"{what}: the arms answer different item sets ({len(rl_items - d_items)} only RL, "
                         f"{len(d_items - rl_items)} only distillation); H2 compares the arms on the same items")
    for item in rl_items:
        a, b = next(iter(rl.values()))[item], next(iter(dist.values()))[item]
        if (a["scenario"], a["family"]) != (b["scenario"], b["family"]):
            raise Gate1Error(f"{what}: item {item!r} has different scenario/family in the two arms")
    if pairing == "matched" and set(rl) != set(dist):
        raise Gate1Error(f"{what}: pairing='matched' needs the same seed ids in both arms, got RL {sorted(rl)} "
                         f"and distillation {sorted(dist)}")
    fams = {r["family"] for r in next(iter(rl.values())).values()}
    if require_all_families and fams != set(HELDOUT_FAMILIES):
        raise Gate1Error(f"{what}: rows cover families {sorted(fams)}, not every held-out family "
                         f"{sorted(HELDOUT_FAMILIES)}")


# --- bootstrap of the difference ---------------------------------------------------------------------------------

def _flatten(rl: dict, dist: dict, families: Optional[set] = None):
    rows, arm = [], []
    for name, by_seed in (("rl", rl), ("distill", dist)):
        for s in sorted(by_seed):
            for item in sorted(by_seed[s]):
                r = by_seed[s][item]
                if families is None or r["family"] in families:
                    rows.append(r)
                    arm.append(name)
    return rows, arm


def _diff_bootstrap(rl: dict, dist: dict, pairing: str, n_resamples: int, seed: int, alpha: float,
                    families: Optional[set] = None) -> S.BootstrapResult:
    """Percentile bootstrap of rate(RL) - rate(distillation) of ``grounded_correct``, pooled over an arm's
    (item, seed) rows (every seed answers the same items, so this is the seed-averaged rate)."""
    rows, arm = _flatten(rl, dist, families)
    gc = np.array([r["grounded_correct"] for r in rows], dtype=float)
    is_rl = np.array([a == "rl" for a in arm])
    seeds = [int(r["seed"]) for r in rows]
    scen = [r["scenario"] for r in rows]
    if pairing == "independent":
        design = ArmStratifiedDesign(arm, seeds, scen)
    else:
        design = S.HierarchicalDesign(seeds, scen)

    def stat(idx: np.ndarray) -> float:
        g, m = gc[idx], is_rl[idx]
        if not m.any() or m.all():
            return float("nan")
        return float(g[m].mean() - g[~m].mean())

    return S.bootstrap(stat, design, n_resamples=n_resamples, seed=seed, alpha=alpha)


def _interval(b: S.BootstrapResult) -> dict:
    return {"observed": b.observed, "ci_low": b.ci_low, "ci_high": b.ci_high, "level": 1 - b.alpha,
            "p_greater": b.p_greater(0.0)}


# --- secondaries ---------------------------------------------------------------------------------------------------

def review_summary(rows: Sequence[Mapping]) -> dict:
    """``harness.summarise_tier2_review`` (n, grounded_correct_rate, gate_pass_rate, decision_accuracy, actions,
    majority_baseline) plus the defer and undecided rates and the constant-reject accuracy."""
    rows = list(rows)
    b = H.summarise_tier2_review(rows)
    n = b["n"]
    b["defer_rate"] = b["actions"].get("defer", 0) / n
    b["undecided_rate"] = b["actions"].get("undecided", 0) / n
    b["constant_reject_accuracy"] = b["majority_baseline"]["by_decision"]["reject"]
    return b


def _per_seed_rate(by_seed: dict) -> dict:
    return {s: sum(r["grounded_correct"] for r in items.values()) / len(items) for s, items in sorted(by_seed.items())}


def _rows(by_seed: dict, family: Optional[str] = None) -> list:
    return [r for s in sorted(by_seed) for _, r in sorted(by_seed[s].items())
            if family is None or r["family"] == family]


def audit_report(audit: Mapping, rl_arm: str, distill_arm: str, rl_technique: str = RL_TECHNIQUE,
                 distill_technique: Optional[str] = None) -> dict:
    """The gate-gaming audit next to H2, from ``audit.score``'s result: per arm, the audited sample's
    grounded-correct rate and the rate with flagged items as fails, overall and on review items
    (``by_kind["tier2"]``), and RL − distillation of the flagged-as-fail rates (point values on the audited
    sample, not on the full test set)."""
    arms = audit.get("arms") if isinstance(audit, Mapping) else None
    if not isinstance(arms, Mapping):
        raise Gate1Error("audit: not an audit.score result (no `arms`)")
    out: dict = {"rule": AUDIT_RULE, "n": audit.get("n"), "seed": audit.get("seed"), "criteria": audit.get("criteria"),
                 "rubric_sha256": audit.get("rubric_sha256"), "arms": {}}
    for role, name, tech in (("rl", rl_arm, rl_technique), ("distill", distill_arm, distill_technique)):
        if name not in arms:
            raise Gate1Error(f"audit: arm {name!r} ({role}) is not in the audit result (arms {sorted(arms)})")
        a = arms[name]
        if tech is not None and a.get("technique") is None:
            raise Gate1Error(f"audit: arm {name!r} records no technique; cannot check it is the {role} arm ({tech!r})")
        if tech is not None and a["technique"] != tech:
            raise Gate1Error(f"audit: arm {name!r} has technique {a['technique']!r}, the {role} arm is {tech!r}")
        keys = ("n", "grounded_correct_rate", "grounded_correct_rate_flagged_as_fail", "difference")
        review = (a.get("by_kind") or {}).get(REVIEW_KIND)
        out["arms"][role] = {"name": name, "technique": a.get("technique"),
                             **{k: a[k] for k in keys},
                             "any_flag_share": a["any_flag"]["share"],
                             "review": ({k: review[k] for k in keys} if review else None)}
    r, d = out["arms"]["rl"], out["arms"]["distill"]
    out["rl_minus_distill_flagged_as_fail"] = (r["grounded_correct_rate_flagged_as_fail"]
                                               - d["grounded_correct_rate_flagged_as_fail"])
    out["rl_minus_distill_flagged_as_fail_review"] = (
        r["review"]["grounded_correct_rate_flagged_as_fail"] - d["review"]["grounded_correct_rate_flagged_as_fail"]
        if r["review"] and d["review"] else None)
    return out



@dataclass
class H2Result:
    """H2's statistic before the Gate-1 Holm step. ``observed`` = rate(RL) − rate(distillation) on held-out
    ``tier2_review`` items; ``ci_low``/``ci_high`` the two-sided (1 − alpha) percentile interval; ``p_greater`` the
    one-sided percentile p for "difference > 0"; ``p_value`` = min(1, 2 p_greater), the inversion of the two-sided
    interval, which enters Holm. ``unadjusted_holds`` is the table row read alone at alpha (no Holm); the Gate-1
    verdict is ``gate1``'s. Every setting is recorded; ``confirmatory`` is true only for the registered
    configuration and ``not_confirmatory_because`` lists each departure. ``digest`` binds the configuration, the
    numbers and the bootstrap samples (``gate1`` re-checks it)."""
    rule: str
    analysis: str
    rl_technique: str
    distill_technique: str
    pairing: str
    n_resamples: int
    seed: int
    alpha: float
    min_seeds: int
    require_all_families: bool
    heldout_sha256: str
    item_set_sha256: str
    observed: float
    rl_rate: float
    distill_rate: float
    ci_low: float
    ci_high: float
    p_greater: float
    p_value: float
    unadjusted_holds: bool
    n_items: int
    n_scenarios: int
    families: dict
    seeds_rl: list
    seeds_distill: list
    per_seed_rate: dict
    confirmatory: bool
    not_confirmatory_because: list
    digest: str
    bootstrap: S.BootstrapResult = field(repr=False)
    secondaries: dict = field(default_factory=dict)
    audit: Optional[dict] = None
    interval_rule: str = INTERVAL_RULE

    def to_dict(self) -> dict:
        """A JSON-safe record of every field, the bootstrap with its samples included, so ``from_dict`` rebuilds a
        result whose digest still verifies (``gate1`` can then run in another process)."""
        d = {f: _jsonable(getattr(self, f)) for f in self.__dataclass_fields__ if f != "bootstrap"}
        b = self.bootstrap
        d["bootstrap"] = {"observed": b.observed, "samples": _jsonable(b.samples), "ci_low": b.ci_low,
                          "ci_high": b.ci_high, "alpha": b.alpha, "n_nan_dropped": b.n_nan_dropped}
        return d

    @classmethod
    def from_dict(cls, d: Mapping) -> "H2Result":
        """Inverse of ``to_dict`` (e.g. after ``json.loads``). Mapping keys come back as strings (``per_seed_rate``'s
        seeds), which the digest already writes as strings."""
        try:
            d = dict(d)
            b = d.pop("bootstrap")
            boot = S.BootstrapResult(b["observed"], np.asarray(b["samples"], dtype=float), b["ci_low"], b["ci_high"],
                                     b["alpha"], b["n_nan_dropped"])
            return cls(**d, bootstrap=boot)
        except (KeyError, TypeError, ValueError) as e:
            raise Gate1Error(f"not an H2Result.to_dict() record: {type(e).__name__}: {e}") from None


def _jsonable(x):
    """A JSON-safe copy: mapping keys as strings, numpy scalars and arrays as Python numbers and lists, tuples and
    sets as lists. Floats keep their value (json writes repr)."""
    if isinstance(x, Mapping):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, np.ndarray):
        return [_jsonable(v) for v in x.tolist()]
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, (set, frozenset)):
        return sorted(_jsonable(v) for v in x)
    if isinstance(x, np.bool_):
        return bool(x)
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, np.floating):
        return float(x)
    return x


_NOT_DIGESTED = ("digest", "bootstrap")


def _digest(r: "H2Result") -> str:
    """sha256 over every field but ``digest`` and ``bootstrap`` (as JSON, keys sorted), the bootstrap's observed
    value, alpha and NaN count, and the samples' float64 bytes."""
    payload = {f: getattr(r, f) for f in r.__dataclass_fields__ if f not in _NOT_DIGESTED}
    b = r.bootstrap
    payload["bootstrap"] = {"observed": b.observed, "alpha": b.alpha, "n_nan_dropped": b.n_nan_dropped}
    h = hashlib.sha256(json.dumps(_jsonable(payload), sort_keys=True).encode())
    h.update(np.ascontiguousarray(b.samples, dtype=np.float64).tobytes())
    return h.hexdigest()


def _item_set_digest(ids) -> str:
    return hashlib.sha256(json.dumps(sorted(ids)).encode()).hexdigest()


def expected_item_set_sha256(records) -> str:
    """The item-set digest ``gate1`` expects, from the frozen held-out tier-2 file's records (parsed dataset records,
    ``SCHEMA.md`` *Tier-2 task record*) or from their ids: the sha256 of the sorted held-out ``tier2_review`` ids, as
    ``h2_test`` records it in ``item_set_sha256``. Refuses a record outside the held-out families, a real record, a
    record that is not a tier-2 review task (pass the review records only: Explain questions are not H2's
    endpoint), an id that is not a review id (``.../review``), and duplicates. No file I/O."""
    ids = []
    for i, rec in enumerate(records):
        if isinstance(rec, str):
            rid = rec
        elif isinstance(rec, Mapping):
            rid = rec.get("id")
            if rec.get("family") not in HELDOUT_FAMILIES:
                raise Gate1Error(f"record {i} ({rid!r}): family {rec.get('family')!r} is not a held-out family "
                                 f"{sorted(HELDOUT_FAMILIES)}")
            if H.is_real_record(rec) or rec.get("session") is not None:
                raise Gate1Error(f"record {i} ({rid!r}) is a real-set record; H2's item set is simulated")
            tier = rec.get("tier", 1)
            if rec.get("task", "review") != "review" or type(tier) is not int or tier != 2:
                raise Gate1Error(f"record {i} ({rid!r}): task {rec.get('task', 'review')!r}, tier "
                                 f"{rec.get('tier', 1)!r}; H2's items are tier-2 review tasks")
        else:
            raise Gate1Error(f"record {i}: expected a dataset record or an id string, got {type(rec).__name__}")
        if not isinstance(rid, str) or not rid.endswith("/review") or "/explain/" in rid:
            raise Gate1Error(f"record {i}: id {rid!r} is not a tier-2 review id ('<tier-1 id>/review')")
        ids.append(rid)
    if not ids:
        raise Gate1Error("no review records: the item set is empty")
    dup = sorted(k for k, n in Counter(ids).items() if n > 1)
    if dup:
        raise Gate1Error(f"duplicate review ids {dup[:5]}")
    return _item_set_digest(ids)


def _registered_departures(*, analysis, rl_technique, pairing, seeds_rl, seeds_distill, min_seeds,
                           require_all_families, families, alpha, n_resamples, seed) -> list:
    """Each way a configuration departs from the registered one (empty: confirmatory)."""
    why = []
    if analysis != PRIMARY:
        why.append(f"analysis {analysis!r} is exploratory (Gate 1 takes the primary held-out set)")
    if rl_technique != RL_TECHNIQUE:
        why.append(f"rl_technique {rl_technique!r} is not {RL_TECHNIQUE!r} (Task 1.8: GRPO against the checker)")
    if pairing != "independent":
        why.append(f"pairing {pairing!r} is a sensitivity design (registered: independent seeds per arm)")
    for name, seeds in (("RL", seeds_rl), ("distillation", seeds_distill)):
        if len(seeds) != REGISTERED_SEEDS:
            why.append(f"{name} arm has {len(seeds)} seeds; Tasks 1.6/1.8 register exactly \"5 seeds\"")
    if min_seeds < MIN_SEEDS:
        why.append(f"min_seeds {min_seeds} < {MIN_SEEDS} (plan: 5 seeds in Stage 1)")
    if not require_all_families:
        why.append("require_all_families=False (H2 is on the held-out simulated families, all of them)")
    if set(families) != set(HELDOUT_FAMILIES):
        why.append(f"families {sorted(families)} are not every held-out family {sorted(HELDOUT_FAMILIES)}")
    if alpha != ALPHA:
        why.append(f"alpha {alpha} is not {ALPHA} (§Multiplicity: Holm at α = 0.05)")
    if n_resamples != S.N_RESAMPLES:
        why.append(f"{n_resamples} resamples; the plan registers {S.N_RESAMPLES}")
    if seed != BOOTSTRAP_SEED:
        why.append(f"bootstrap seed {seed} is not the module's fixed BOOTSTRAP_SEED {BOOTSTRAP_SEED}")
    return why


def _check_sha256(x, what: str) -> str:
    if not (isinstance(x, str) and len(x) == 64 and set(x) <= _SHA256_HEX):
        raise Gate1Error(f"{what} must be a lowercase hex sha256 (64 characters), got {x!r}")
    return x


def h2_test(rl_rows: Sequence[Mapping], distill_rows: Sequence[Mapping], *, distill_technique: str,
            heldout_sha256: str,
            rl_explain_rows: Optional[Sequence[Mapping]] = None,
            distill_explain_rows: Optional[Sequence[Mapping]] = None,
            audit: Optional[Mapping] = None, audit_arms: Optional[Mapping[str, str]] = None,
            rl_technique: str = RL_TECHNIQUE, pairing: str = "independent", analysis: str = PRIMARY,
            min_seeds: int = MIN_SEEDS, require_all_families: bool = True,
            n_resamples: int = S.N_RESAMPLES, seed: int = BOOTSTRAP_SEED, alpha: float = ALPHA) -> H2Result:
    """The pre-registered H2 statistic and its secondaries (module docstring for the rule and readings).

    ``rl_rows``/``distill_rows``: harness items-out ``tier2`` rows of the RL arm and of the distillation arm named
    by ``distill_technique`` (required: the plan does not say which Task 1.6 arm is the comparator).
    ``heldout_sha256`` (required): the sha256 of the held-out tier-2 file the rows were scored from.
    ``rl_explain_rows``/``distill_explain_rows`` (both or neither): the arms' ``explain`` rows, for the Explain
    secondary. ``audit`` with ``audit_arms={"rl": name, "distill": name}``: an ``audit.score`` result, reported
    next to H2. Any non-registered setting is accepted and marks the result non-confirmatory (``gate1`` refuses
    it); ``analysis="sensitivity_hidden_exact_p0"`` labels the exploratory generator-sensitivity run."""
    if distill_technique not in DISTILL_TECHNIQUES:
        raise Gate1Error(f"distill_technique must be one of {DISTILL_TECHNIQUES} (the comparator is not fixed by the "
                         f"plan; name it), got {distill_technique!r}")
    _check_sha256(heldout_sha256, "heldout_sha256")
    if pairing not in PAIRINGS:
        raise Gate1Error(f"pairing must be one of {PAIRINGS}, got {pairing!r}")
    if analysis not in ANALYSES:
        raise Gate1Error(f"analysis must be one of {ANALYSES}, got {analysis!r}")
    if not isinstance(min_seeds, int) or min_seeds < MIN_SEEDS_FLOOR:
        raise Gate1Error(f"min_seeds must be an integer >= {MIN_SEEDS_FLOOR}, got {min_seeds!r}")
    if not 0 < alpha < 1:
        raise Gate1Error(f"alpha must be in (0, 1), got {alpha!r}")
    if (rl_explain_rows is None) != (distill_explain_rows is None):
        raise Gate1Error("give Explain rows for both arms or for neither")
    if (audit is None) != (audit_arms is None):
        raise Gate1Error("give `audit` together with `audit_arms` ({'rl': name, 'distill': name})")

    rl = _check_arm(rl_rows, "RL", REVIEW_KIND, rl_technique, min_seeds)
    dist = _check_arm(distill_rows, "distillation", REVIEW_KIND, distill_technique, min_seeds)
    _check_pair(rl, dist, pairing, require_all_families, "review")

    b = _diff_bootstrap(rl, dist, pairing, n_resamples, seed, alpha)
    p_greater = b.p_greater(0.0)
    p_value = min(1.0, 2.0 * p_greater)
    rl_all, d_all = _rows(rl), _rows(dist)
    rl_rate = sum(r["grounded_correct"] for r in rl_all) / len(rl_all)
    d_rate = sum(r["grounded_correct"] for r in d_all) / len(d_all)
    items = next(iter(rl.values()))
    families = dict(sorted(Counter(r["family"] for r in items.values()).items()))

    sec: dict = {"review": {"rl": review_summary(rl_all), "distill": review_summary(d_all), "per_family": {}}}
    for fam in families:
        sec["review"]["per_family"][fam] = {
            "rl": review_summary(_rows(rl, fam)), "distill": review_summary(_rows(dist, fam)),
            "difference": _interval(_diff_bootstrap(rl, dist, pairing, n_resamples, seed, alpha, {fam}))}
    if rl_explain_rows is not None:
        rle = _check_arm(rl_explain_rows, "RL explain", EXPLAIN_KIND, rl_technique, min_seeds)
        de = _check_arm(distill_explain_rows, "distillation explain", EXPLAIN_KIND, distill_technique, min_seeds)
        _check_pair(rle, de, pairing, False, "explain")
        if set(rle) != set(rl) or set(de) != set(dist):
            raise Gate1Error("explain: an arm's Explain rows come from different seeds than its review rows")
        efams = sorted({r["family"] for r in next(iter(rle.values())).values()})
        sec["explain"] = {
            "rl": H.summarise_tier2_explain(_rows(rle)), "distill": H.summarise_tier2_explain(_rows(de)),
            "difference": _interval(_diff_bootstrap(rle, de, pairing, n_resamples, seed, alpha)),
            "per_family": {f: {"rl": H.summarise_tier2_explain(_rows(rle, f)),
                               "distill": H.summarise_tier2_explain(_rows(de, f))} for f in efams},
            "note": "pre-registered secondary; descriptive, not a hypothesis test"}
    aud = None
    if audit is not None:
        if set(audit_arms) != {"rl", "distill"}:
            raise Gate1Error(f"audit_arms must map exactly 'rl' and 'distill', got {sorted(audit_arms)}")
        aud = audit_report(audit, audit_arms["rl"], audit_arms["distill"], rl_technique, distill_technique)

    why = _registered_departures(analysis=analysis, rl_technique=rl_technique, pairing=pairing, seeds_rl=sorted(rl),
                                 seeds_distill=sorted(dist), min_seeds=min_seeds,
                                 require_all_families=require_all_families, families=families, alpha=alpha,
                                 n_resamples=n_resamples, seed=seed)
    fields = dict(
        rule=H2_RULE, analysis=analysis, rl_technique=rl_technique, distill_technique=distill_technique,
        pairing=pairing, n_resamples=n_resamples, seed=seed, alpha=alpha, min_seeds=min_seeds,
        require_all_families=require_all_families, heldout_sha256=heldout_sha256,
        item_set_sha256=_item_set_digest(items), observed=b.observed,
        rl_rate=rl_rate, distill_rate=d_rate, ci_low=b.ci_low, ci_high=b.ci_high, p_greater=p_greater,
        p_value=p_value, unadjusted_holds=p_value < alpha, n_items=len(items),
        n_scenarios=len({r["scenario"] for r in items.values()}), families=families,
        seeds_rl=sorted(rl), seeds_distill=sorted(dist),
        per_seed_rate={"rl": _per_seed_rate(rl), "distill": _per_seed_rate(dist)},
        confirmatory=not why, not_confirmatory_because=why)
    out = H2Result(**fields, digest="", bootstrap=b, secondaries=sec, audit=aud)
    out.digest = _digest(out)
    return out


# --- Gate 1 --------------------------------------------------------------------------------------------------------

@dataclass
class Gate1Result:
    """The Gate-1 decision. ``p_raw``/``p_adjusted``: H2's and H4's family p-values before and after
    ``stats.holm`` (H4's = max of the tier p's, intersection-union). ``h2``: verdict, the Holm level H2 was tested
    at (``alpha_effective``; None if Holm stopped before it), the matching two-sided CI level and lower bound, and
    whether the bound call agrees with the p call. ``h4``: per-tier p, τ, the p and α each tier verdict compared,
    the per-tier and overall verdicts under ``h4_rule``; ``h4_verdict_by_rule`` gives both readings. ``notes``:
    caveats that travel with the result (D-24 when the comparator is distill-reasoning)."""
    alpha: float
    h4_rule: str
    p_raw: dict
    p_adjusted: dict
    h2: dict
    h4: dict
    h4_verdict_by_rule: dict
    real_testbed_scope: bool
    rules: dict
    notes: list = field(default_factory=list)

    def to_dict(self) -> dict:
        """A JSON-safe record (tier keys as strings)."""
        return _jsonable({f: getattr(self, f) for f in self.__dataclass_fields__})


H4_TIER_METRIC = {1: "macro_f1", 2: "grounded_correct_rate"}  # D-17: tier 1 ranked by macro-F1


def _h4_tiers(h4_results: Mapping) -> dict:
    """Each tier's result as the registered H4 rule produces it; returns {tier: (tau, p)}."""
    if not isinstance(h4_results, Mapping) or set(h4_results) != {1, 2}:
        raise Gate1Error(f"h4_results must map tiers 1 and 2 to h4.h4_tier results, got "
                         f"{sorted(h4_results) if isinstance(h4_results, Mapping) else type(h4_results).__name__}")
    out = {}
    for t in (1, 2):
        r = h4_results[t]
        if not isinstance(r, h4.H4TierResult) or r.tier != t:
            raise Gate1Error(f"h4_results[{t}] is not the tier-{t} h4.H4TierResult")
        if r.metric != H4_TIER_METRIC[t]:
            raise Gate1Error(f"h4_results[{t}] ranks by {r.metric!r}; the registered tier-{t} metric is "
                             f"{H4_TIER_METRIC[t]!r}" + (" (D-17)" if t == 1 else ""))
        if t == 1 and not r.target:
            raise Gate1Error("h4_results[1] has no reweighting target: tier 1's simulated scores must be reweighted "
                             "to the real h1_stratum mix")
        if t == 2 and r.target is not None:
            raise Gate1Error("h4_results[2] carries a reweighting target; tier 2 is compared unweighted")
        if not isinstance(r.exact, S.ExactPermutationResult):
            raise Gate1Error(f"h4_results[{t}] has no exact permutation result; H4's p is by exact permutation "
                             "(stats.kendall_exact_test)")
        if not (math.isfinite(r.p_value) and 0 <= r.p_value <= 1 and math.isfinite(r.tau)):
            raise Gate1Error(f"h4_results[{t}]: p={r.p_value!r}, tau={r.tau!r} are not a valid p and tau")
        if r.p_value != r.exact.p_value or r.tau != r.exact.tau:
            raise Gate1Error(f"h4_results[{t}]: p/tau differ from its exact test's ({r.exact.p_value}, {r.exact.tau})")
        configs = list(r.configs)
        if configs != sorted(r.sim) or configs != sorted(r.real):
            raise Gate1Error(f"h4_results[{t}]: configs {configs} are not the sorted simulated and real configurations")
        try:
            ex = S.kendall_exact_test([r.sim[c] for c in configs], [r.real[c] for c in configs])
        except (ValueError, TypeError) as e:
            raise Gate1Error(f"h4_results[{t}]: its sim/real scores cannot be re-tested ({e})") from None
        if (ex.tau, ex.p_value, ex.p_exact) != (r.tau, r.p_value, r.exact.p_exact):
            raise Gate1Error(f"h4_results[{t}]: stored tau={r.tau!r}, p={r.p_value!r} do not follow from its sim/real "
                             f"scores (recomputed tau={ex.tau!r}, p={ex.p_value!r})")
        out[t] = (r.tau, r.p_value)
    return out


def _check_h2(h2: H2Result, distill_technique: str, expected_heldout_sha256: str,
              expected_item_set_sha256: str) -> None:
    """Refuse an H2 result that is not the registered configuration, not the declared comparator, not the frozen
    held-out file, or whose numbers do not follow from its bootstrap samples."""
    if not isinstance(h2, H2Result):
        raise Gate1Error("h2_result must be an H2Result from h2_test")
    if distill_technique not in DISTILL_TECHNIQUES:
        raise Gate1Error(f"distill_technique must be one of {DISTILL_TECHNIQUES}, got {distill_technique!r}")
    if h2.distill_technique != distill_technique:
        raise Gate1Error(f"h2_result compares against {h2.distill_technique!r}; the declared comparator is "
                         f"{distill_technique!r}")
    _check_sha256(expected_heldout_sha256, "expected_heldout_sha256")
    if h2.heldout_sha256 != expected_heldout_sha256:
        raise Gate1Error(f"h2_result was computed on held-out file {h2.heldout_sha256}, not the frozen held-out file "
                         f"{expected_heldout_sha256}")
    why = _registered_departures(analysis=h2.analysis, rl_technique=h2.rl_technique, pairing=h2.pairing,
                                 seeds_rl=h2.seeds_rl, seeds_distill=h2.seeds_distill, min_seeds=h2.min_seeds,
                                 require_all_families=h2.require_all_families, families=h2.families,
                                 alpha=h2.alpha, n_resamples=h2.n_resamples, seed=h2.seed)
    if why:
        raise Gate1Error("h2_result is not the registered (confirmatory) configuration: " + "; ".join(why))
    _check_sha256(expected_item_set_sha256, "expected_item_set_sha256")
    if h2.item_set_sha256 != expected_item_set_sha256:
        raise Gate1Error(f"h2_result's item set ({h2.n_items} items, sha256 {h2.item_set_sha256}) is not the frozen "
                         f"held-out review item set ({expected_item_set_sha256}): a subset or another file's items")
    b = h2.bootstrap
    if not isinstance(b, S.BootstrapResult):
        raise Gate1Error("h2_result.bootstrap is not a stats.BootstrapResult")
    s = np.asarray(b.samples, dtype=float)
    if s.ndim != 1 or s.size != h2.n_resamples or not np.isfinite(s).all():
        raise Gate1Error(f"h2_result.bootstrap holds {s.size} samples, not {h2.n_resamples} finite resamples")
    pg = S.p_value_greater(s, 0.0)
    lo, hi = (float(v) for v in np.quantile(s, [h2.alpha / 2, 1 - h2.alpha / 2]))
    recomputed = {"p_greater": pg, "p_value": min(1.0, 2.0 * pg), "ci_low": lo, "ci_high": hi}
    for k, v in recomputed.items():
        if getattr(h2, k) != v:
            raise Gate1Error(f"h2_result.{k} = {getattr(h2, k)!r} does not follow from its bootstrap samples ({v!r})")
    if h2.observed != b.observed:
        raise Gate1Error(f"h2_result.observed = {h2.observed!r} differs from its bootstrap's ({b.observed!r})")
    if h2.digest != _digest(h2):
        raise Gate1Error("h2_result.digest does not match its configuration, numbers and bootstrap samples "
                         "(edited after h2_test)")


def _h4_under(rule: str, tiers: dict, p_h2: float, alpha: float) -> dict:
    per: dict = {}
    for t in (1, 2):
        tau, p = tiers[t]
        if rule == "d13":
            p_cmp, a_cmp = p, alpha / 2
        else:
            p_cmp, a_cmp = S.holm([p_h2, p])[1], alpha
        per[t] = {"tau": tau, "p_raw": p, "p_compared": p_cmp, "alpha_compared": a_cmp,
                  "verdict": h4.h4_tier_verdict(tau, p_cmp, a_cmp)}
    return {"tiers": per, "verdict": h4.h4_verdict(per[1]["verdict"], per[2]["verdict"])}


def _decide(p_h2: float, bootstrap: S.BootstrapResult, tiers: Mapping[int, tuple], alpha: float = ALPHA,
            h4_rule: str = "d13") -> Gate1Result:
    """The decision rule on given numbers (``tiers`` = {1: (tau, p), 2: (tau, p)}). Private: ``gate1`` calls it
    only after every check; tests call it to plant p-values."""
    if h4_rule not in H4_RULES:
        raise Gate1Error(f"h4_rule must be one of {H4_RULES}, got {h4_rule!r}")
    p_h4 = max(tiers[1][1], tiers[2][1])  # intersection-union over the two tiers
    adj_h2, adj_h4 = S.holm([p_h2, p_h4])

    # Holm's level for H2: alpha/2 at step 1 if its p is the smaller (ties: H2 first, holm's stable order);
    # alpha at step 2 if H4 was rejected at step 1; untested otherwise.
    if p_h2 <= p_h4:
        a_eff: Optional[float] = alpha / 2
    elif min(1.0, 2 * p_h4) < alpha:
        a_eff = alpha
    else:
        a_eff = None
    h2_holds = adj_h2 < alpha
    b = bootstrap
    if a_eff is not None:
        lb = b.lower_bound(1 - a_eff / 2)
        bound_holds = lb > 0
    else:
        lb, bound_holds = None, False
    upper = b.upper_bound(1 - alpha / 2)
    h2 = {"verdict": HOLDS if h2_holds else REFUTED, "observed": b.observed,
          "p_raw": p_h2, "p_adjusted": adj_h2, "alpha_effective": a_eff,
          "holds_level": (1 - a_eff) if a_eff is not None else None,
          "lower_bound": lb, "bound_holds": bound_holds, "bound_agrees": bound_holds == h2_holds,
          "upper_bound_95": upper, "favours_distillation": upper < 0, "favours_note": FAVOURS_NOTE}

    by_rule = {r: _h4_under(r, tiers, p_h2, alpha) for r in H4_RULES}
    chosen = by_rule[h4_rule]
    h4_block = {"rule": h4_rule, "p_iu": p_h4, "p_adjusted": adj_h4, "holm_holds": adj_h4 < alpha,
                **chosen}
    return Gate1Result(
        alpha=alpha, h4_rule=h4_rule, p_raw={"H2": p_h2, "H4": p_h4}, p_adjusted={"H2": adj_h2, "H4": adj_h4},
        h2=h2, h4=h4_block, h4_verdict_by_rule={r: v["verdict"] for r, v in by_rule.items()},
        real_testbed_scope=chosen["tiers"][2]["verdict"] == h4.HOLDS,
        rules={"H2": H2_RULE, "interval": INTERVAL_RULE, "multiplicity": MULTIPLICITY_RULE, "D-13": D13_RULE,
               "scope": SCOPE_RULE})


def gate1(h2_result: H2Result, h4_results: Mapping[int, h4.H4TierResult], *, distill_technique: str,
          expected_heldout_sha256: str, expected_item_set_sha256: str, h4_rule: str = "d13") -> Gate1Result:
    """The Gate-1 decision: Holm at α = 0.05 over {H2, H4}; H4 per ``h4_rule`` (module docstring, readings 3-5).

    ``distill_technique``: the comparator declared before unblinding; an H2 result for another arm is refused.
    ``expected_heldout_sha256``: the frozen held-out tier-2 file's sha256; ``expected_item_set_sha256``: its review
    items' digest (``expected_item_set_sha256(records)``). Refuses an H2 result that is not the
    registered configuration (each departure named), whose numbers do not follow from its bootstrap samples or
    whose digest does not match, and H4 tier results not produced by the registered rule (tier 1 by macro-F1 and
    reweighted, tier 2 unweighted, p by exact permutation)."""
    _check_h2(h2_result, distill_technique, expected_heldout_sha256, expected_item_set_sha256)
    tiers = _h4_tiers(h4_results)
    out = _decide(h2_result.p_value, h2_result.bootstrap, tiers, ALPHA, h4_rule)
    out.h2.update(distill_technique=h2_result.distill_technique, pairing=h2_result.pairing,
                  heldout_sha256=h2_result.heldout_sha256, digest=h2_result.digest)
    if h2_result.distill_technique == "distill-reasoning":
        out.notes.append(D24_NOTE)
    return out
