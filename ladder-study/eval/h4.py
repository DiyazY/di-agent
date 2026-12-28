"""H4 at Gate 1: does the simulated held-out set rank Stage-1 configurations the
way the real set does?

Pre-registered rule (frozen): Kendall tau-b between the rankings (seed-averaged
scores) of the same Stage-1 configurations (technique x prompt variant) on
simulated held-out vs real, per tier; tier 1's simulated scores reweighted to the
real ``h1_stratum`` mix, tier 2 unweighted; exact one-sided permutation p
(``stats.kendall_exact_test``). Per tier: holds iff tau-b >= 0.6 and p < alpha;
refuted iff p >= alpha; otherwise partial. H4 holds only if both tiers hold, is
refuted if either is refuted, and is partial otherwise.

Holm with H2 happens at the gate, outside this module. ``h4_tier`` returns the
raw exact p; ``h4_tier_verdict`` takes whichever p the caller compares, so the
gate passes the Holm-adjusted p (``stats.holm``) with the default alpha = 0.05,
which is the Holm procedure itself. Per-stratum tau is descriptive and never part
of the verdict; this module does not compute one.

Inputs are the harness's scored rows (``harness.py``): tier-1 rows carry
``y_true``, ``y_pred``, ``p_causal`` and ``h1_stratum``; tier-2 review rows carry
``grounded_correct``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Hashable, Mapping, Optional, Sequence

import metrics as M
import stats as S

# Tier-1 metrics. Decided (D-17): H4 ranks tier 1 by macro_f1; the Brier rank is
# secondary and descriptive.
TIER1_METRICS = ("macro_f1", "brier")
TAU_THRESHOLD = 0.6
HOLDS, PARTIAL, REFUTED = "holds", "partial", "refuted"
VERDICTS = (HOLDS, PARTIAL, REFUTED)

Rows = Sequence[Mapping]
BySeed = Mapping[Hashable, Rows]


def tier1_score(rows: Rows, metric: str = "macro_f1",
                target: Optional[Mapping[str, float]] = None) -> float:
    """Tier-1 score of one (configuration, seed) run.

    ``metric`` is ``macro_f1`` (higher is better; NaN when the rows of positive
    weight hold one class) or ``brier`` (lower is better). The default,
    ``macro_f1``, is the decided H4 ranking metric (D-17); ``brier`` gives the
    secondary, descriptive rank.

    Unweighted when ``target`` is None; otherwise each row weighs as
    ``metrics.stratum_weights([r["h1_stratum"] ...], target)`` says, so every
    ``h1_stratum`` gets its target share. Use ``tier1_score_report`` to also get
    the reweighting report (shares, missing, excluded).
    """
    return tier1_score_report(rows, metric, target)[0]


def tier1_score_report(rows: Rows, metric: str = "macro_f1",
                       target: Optional[Mapping[str, float]] = None) -> tuple[float, Optional[dict]]:
    """``tier1_score`` and the ``stratum_weights`` report (None when unweighted).

    Raises ValueError for an empty list, an unknown metric, or (with ``target``)
    a row without ``h1_stratum``."""
    if metric not in TIER1_METRICS:
        raise ValueError(f"unknown tier-1 metric {metric!r}; one of {TIER1_METRICS}")
    if not rows:
        raise ValueError("no tier-1 rows to score")
    _check_binary(rows, ("y_true", "y_pred"))
    bad = [i for i, r in enumerate(rows) if not (isinstance(r["p_causal"], (int, float)) and 0.0 <= r["p_causal"] <= 1.0)]
    if bad:
        raise ValueError(f"`p_causal` must be a probability in [0, 1]; rows {bad[:5]} are not")
    y = [r["y_true"] for r in rows]
    if target is None:
        if metric == "macro_f1":
            return M.macro_f1(y, [r["y_pred"] for r in rows]), None
        return M.brier([r["p_causal"] for r in rows], y), None
    missing = [i for i, r in enumerate(rows) if not r.get("h1_stratum")]
    if missing:
        raise ValueError(f"reweighting needs `h1_stratum` on every row; {len(missing)} of {len(rows)} "
                         f"have none (row indices {missing[:5]})")
    w, report = M.stratum_weights([r["h1_stratum"] for r in rows], target)
    if metric == "macro_f1":
        return M.weighted_macro_f1(y, [r["y_pred"] for r in rows], w), report
    return M.weighted_brier([r["p_causal"] for r in rows], y, w), report


def tier2_score(rows: Rows) -> float:
    """Grounded-correct rate of one (configuration, seed) run: the mean of
    ``grounded_correct``. Never reweighted."""
    if not rows:
        raise ValueError("no tier-2 rows to score")
    bad = [i for i, r in enumerate(rows) if not isinstance(r["grounded_correct"], bool)]
    if bad:
        raise ValueError(f"`grounded_correct` must be a bool; rows {bad[:5]} are not")
    return sum(r["grounded_correct"] for r in rows) / len(rows)


def _check_binary(rows: Rows, keys: Sequence[str]) -> None:
    """Labels and forced choices must be 0/1 (bools allowed): metrics casts with
    astype(int), which would truncate 0.9 to 0 and accept a label 2 silently."""
    for k in keys:
        bad = [i for i, r in enumerate(rows) if r[k] not in (0, 1)]
        if bad:
            raise ValueError(f"`{k}` must be 0 or 1; rows {bad[:5]} hold {[rows[i][k] for i in bad[:5]]}")


def seed_averaged(scores_by_config: Mapping[str, Mapping[Hashable, float]]) -> dict[str, float]:
    """Mean over seeds per configuration.

    Raises ValueError for a configuration with no seeds and for a None, NaN or
    infinite score (a single-class subset gives NaN macro-F1; it must not
    silently drop out of the mean), naming the configuration and seed."""
    out: dict[str, float] = {}
    for config, by_seed in scores_by_config.items():
        if not by_seed:
            raise ValueError(f"configuration {config!r} has no seeds")
        for seed, v in by_seed.items():
            if v is None or not isinstance(v, (int, float)) or not math.isfinite(v):
                raise ValueError(f"configuration {config!r} seed {seed!r}: score {v!r} is not a finite "
                                 f"number (a single-class subset gives NaN macro-F1)")
        out[config] = math.fsum(float(v) for v in by_seed.values()) / len(by_seed)
    return out


@dataclass
class H4TierResult:
    """One tier's H4 statistic. ``sim``/``real`` are the seed-averaged scores per
    configuration, ``configs`` the order the vectors were ranked in. Scores keep
    the metric's own orientation (Brier is not negated): tau-b is invariant when
    both sides use the same metric, so a "same ranking" gives tau = +1 either way.
    ``p_value`` is the raw exact one-sided p; the gate Holm-adjusts it.

    Tier 1 only: ``reweighting`` holds the ``stratum_weights`` report of every
    simulated (configuration, seed) run, and ``missing``/``excluded`` the union of
    the target strata absent from some run and of the run strata given no
    weight -- non-empty means the reweighting did not reproduce the target mix."""
    tier: int
    metric: str
    configs: list[str]
    sim: dict[str, float]
    real: dict[str, float]
    tau: float
    p_value: float
    exact: S.ExactPermutationResult
    target: Optional[dict] = None
    reweighting: dict = field(default_factory=dict)
    missing: list[str] = field(default_factory=list)
    excluded: list[str] = field(default_factory=list)


def _check_configs(sim: Mapping, real: Mapping) -> list[str]:
    s, r = set(sim), set(real)
    if s != r:
        raise ValueError(f"simulated and real configuration sets differ: only simulated {sorted(s - r)}, "
                         f"only real {sorted(r - s)}")
    if len(s) < 2:
        raise ValueError(f"need at least 2 configurations to rank, got {len(s)}")
    return sorted(s)


def h4_tier(sim: Mapping[str, BySeed], real: Mapping[str, BySeed], *, tier: int,
            target: Optional[Mapping[str, float]] = None, metric: str = "macro_f1") -> H4TierResult:
    """H4's statistic for one tier. ``sim`` and ``real`` map configuration -> seed
    -> scored rows.

    Tier 1: simulated runs scored with ``tier1_score(..., metric, target)``
    (``target`` is the real ``h1_stratum`` mix and is required), real runs
    unweighted with the same metric. Tier 2: both unweighted grounded-correct
    rates; ``target`` is refused and ``metric`` ignored. Seed-averaged per
    configuration, then ``stats.kendall_exact_test(sim, real)``.

    Raises ValueError for a bad tier, a missing (tier 1) or given (tier 2)
    target, different configuration sets, fewer than 2 configurations, and
    whatever the scoring, seed averaging and exact test refuse."""
    configs = _check_configs(sim, real)
    for c in configs:
        if set(sim[c]) != set(real[c]):
            raise ValueError(f"configuration {c!r}: simulated seeds {sorted(map(str, sim[c]))} differ from real "
                             f"seeds {sorted(map(str, real[c]))}; a configuration's average must be over the "
                             f"same models on both sides")
    reweighting: dict = {}
    if tier == 1:
        if target is None:
            raise ValueError("tier 1 needs `target`: the frozen rule reweights the simulated scores "
                             "to the real h1_stratum mix")
        sim_scores: dict = {}
        for c in configs:
            sim_scores[c] = {}
            for seed, rows in sim[c].items():
                sim_scores[c][seed], reweighting.setdefault(c, {})[seed] = tier1_score_report(rows, metric, target)
        _check_same_mix(reweighting)
        _check_real_matches_target(real, target)
        real_scores = {c: {seed: tier1_score(rows, metric) for seed, rows in real[c].items()} for c in configs}
    elif tier == 2:
        if target is not None:
            raise ValueError("tier 2 is never reweighted: the frozen rule compares it unweighted")
        metric = "grounded_correct_rate"
        sim_scores = {c: {seed: tier2_score(rows) for seed, rows in sim[c].items()} for c in configs}
        real_scores = {c: {seed: tier2_score(rows) for seed, rows in real[c].items()} for c in configs}
    else:
        raise ValueError(f"tier must be 1 or 2, got {tier!r}")
    s_avg, r_avg = seed_averaged(sim_scores), seed_averaged(real_scores)
    exact = S.kendall_exact_test([s_avg[c] for c in configs], [r_avg[c] for c in configs])
    reports = [rep for by_seed in reweighting.values() for rep in by_seed.values()]
    return H4TierResult(
        tier=tier, metric=metric, configs=configs, sim=s_avg, real=r_avg,
        tau=exact.tau, p_value=exact.p_value, exact=exact,
        target=dict(target) if target is not None else None, reweighting=reweighting,
        missing=sorted({s for rep in reports for s in rep["missing"]}),
        excluded=sorted({s for rep in reports for s in rep["excluded"]}))


def _check_same_mix(reweighting: Mapping[str, Mapping]) -> None:
    """Every simulated run must reproduce the target mix the same way: a target
    stratum a run lacks (``missing``) means the run cannot be reweighted to the real
    mix -- and a configuration lacking a stratum the others hold would be scored on a
    different population, so the ranking would not compare like with like. With no
    run missing a stratum, every run has the target's own shares. Strata the target
    gives no weight (``excluded``) weigh 0 and are only reported."""
    gaps = [(c, seed, rep["missing"]) for c, by_seed in reweighting.items()
            for seed, rep in by_seed.items() if rep["missing"]]
    if gaps:
        raise ValueError(f"simulated runs lack target strata, so they cannot be reweighted to the real mix: "
                         f"{[(c, s, m) for c, s, m in gaps[:5]]}")


MIX_TOLERANCE = 1e-6


def _check_real_matches_target(real: Mapping[str, BySeed], target: Mapping[str, float]) -> None:
    """``target`` must be the real ``h1_stratum`` mix: every real run holds exactly
    the target's positive strata, in the target's (normalised) shares within
    ``MIX_TOLERANCE``. Otherwise rows the target omits would weigh 0 on
    the simulated side but count on the (unweighted) real side, and a misspelt
    stratum would drop out silently."""
    want = {s for s, v in target.items() if v > 0}
    total = sum(target[s] for s in want)
    target_share = {s: target[s] / total for s in want}
    for c, by_seed in real.items():
        for seed, rows in by_seed.items():
            missing = [i for i, r in enumerate(rows) if not r.get("h1_stratum")]
            if missing:
                raise ValueError(f"real run {c!r} seed {seed!r}: `h1_stratum` missing on rows {missing[:5]}")
            have = {r["h1_stratum"] for r in rows}
            if have != want:
                raise ValueError(f"target is not the real h1_stratum mix: real run {c!r} seed {seed!r} holds "
                                 f"{sorted(have)}, target's positive strata are {sorted(want)}")
            counts = {s: 0 for s in want}
            for r in rows:
                counts[r["h1_stratum"]] += 1
            share = {s: n / len(rows) for s, n in counts.items()}
            if any(abs(share[s] - target_share[s]) > MIX_TOLERANCE for s in want):
                raise ValueError(f"target is not the real h1_stratum mix: real run {c!r} seed {seed!r} has shares "
                                 f"{ {s: round(v, 6) for s, v in sorted(share.items())} }, the target (normalised) "
                                 f"{ {s: round(v, 6) for s, v in sorted(target_share.items())} }")


def h4_tier_verdict(tau: float, p: float, alpha: float = 0.05) -> str:
    """Per-tier verdict: ``holds`` iff tau >= 0.6 and p < alpha; ``refuted`` iff
    p >= alpha; otherwise ``partial``. Pass the Holm-adjusted p from the gate
    (the raw p is ``H4TierResult.p_value``)."""
    if not (math.isfinite(tau) and math.isfinite(p)):
        raise ValueError(f"tau and p must be finite, got tau={tau!r}, p={p!r}")
    if p >= alpha:
        return REFUTED
    return HOLDS if tau >= TAU_THRESHOLD else PARTIAL


def h4_verdict(tier1: str, tier2: str) -> str:
    """H4 from the two per-tier verdicts: holds only if both hold, refuted if
    either is refuted, partial otherwise."""
    for v in (tier1, tier2):
        if v not in VERDICTS:
            raise ValueError(f"unknown tier verdict {v!r}; one of {VERDICTS}")
    if REFUTED in (tier1, tier2):
        return REFUTED
    return HOLDS if tier1 == tier2 == HOLDS else PARTIAL
