"""Resampling statistics for the review-ladder study (plan: *Falsification
thresholds*).

The bootstrap engine separates *how units are resampled* (a design) from *what
is computed* (a statistic). A statistic is a function of an index array into the
caller's per-item arrays (indices repeat, as resampling is with replacement).
Pairing comes from computing both arms on the same index array, or -- when the
arms are separate rows -- from both arms sharing the design keys (session,
configuration, seed, scenario), so they are resampled together.

Designs:

* ``IIDDesign`` -- items resampled with replacement (the plain paired bootstrap).
* ``ClusteredDesign`` -- real set: sessions resampled with replacement, then,
  within each drawn session, its planted configurations resampled with
  replacement; every item of a drawn (session, configuration) cluster is kept.
* ``HierarchicalDesign`` -- simulated sets: seeds and scenarios resampled with
  replacement independently (a crossed two-way bootstrap); every item of a drawn
  (seed, scenario) cell is kept, once per (seed draw x scenario draw).

Interval and test options (the plan picks one of each at pre-registration):

* two-sided percentile CI (``ci_low``/``ci_high``) and one-sided percentile
  bounds (``lower_bound(level)``, ``upper_bound(level)``) that match the
  one-sided tests: at level 1 - alpha, ``lower_bound > margin`` iff the
  percentile ``p_greater(margin) <= alpha`` (up to the +1 in the p-value);
* percentile p-values (the share of resamples on the null side of the margin)
  or re-centred, null-shifted p-values (``method="recentred"``: the bootstrap
  distribution is shifted to sit on the margin and compared with the observed
  value);
* a seed-level t-interval (``seed_t_interval``) for when between-seed variance
  dominates, where the crossed bootstrap under-covers with 3-5 seeds;
* argmax-inside-the-resample (``best_vs_reference``, read with the basic
  bounds / re-centred p-values) or validation-selected
  (``best_vs_reference_validated``) handling of "best model" contrasts.

All randomness flows from ``numpy.random.default_rng(seed)``; the default
``seed=0`` and ``n_resamples=10_000`` make every result reproducible.
"""

from __future__ import annotations

import functools
import math
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Callable, Mapping, Optional, Sequence

import numpy as np

N_RESAMPLES = 10_000
DEFAULT_SEED = 0
MAX_NAN_FRACTION = 0.01

Statistic = Callable[[np.ndarray], float]


# --- designs -----------------------------------------------------------------

def _keys(keys) -> list:
    """Plain Python list of hashable keys (numpy arrays and scalars included)."""
    if isinstance(keys, np.ndarray):
        return keys.tolist()
    return [k.item() if isinstance(k, np.generic) else k for k in keys]


class IIDDesign:
    def __init__(self, n: int):
        if n <= 0:
            raise ValueError("no items")
        self.n = n

    def all(self) -> np.ndarray:
        return np.arange(self.n)

    def sample(self, rng: np.random.Generator) -> np.ndarray:
        return rng.integers(0, self.n, size=self.n)


def _groups(keys: Sequence) -> tuple[list, dict]:
    uniq = sorted(set(keys), key=repr)  # deterministic order whatever the key type
    pos = {k: [] for k in uniq}
    for i, k in enumerate(keys):
        pos[k].append(i)
    return uniq, {k: np.asarray(v, dtype=int) for k, v in pos.items()}


class ClusteredDesign:
    """Sessions, then planted configurations within session."""

    def __init__(self, sessions: Sequence, configs: Sequence):
        sessions, configs = _keys(sessions), _keys(configs)
        if len(sessions) != len(configs) or len(sessions) == 0:
            raise ValueError("sessions and configs must be non-empty and the same length")
        self.n = len(sessions)
        self.sessions, by_session = _groups(sessions)
        self.cells: dict = {}
        for s in self.sessions:
            idx = by_session[s]
            cfgs, by = _groups([configs[i] for i in idx])
            self.cells[s] = (cfgs, {c: idx[by[c]] for c in cfgs})

    def all(self) -> np.ndarray:
        return np.arange(self.n)

    def sample(self, rng: np.random.Generator) -> np.ndarray:
        out = []
        for si in rng.integers(0, len(self.sessions), size=len(self.sessions)):
            cfgs, by = self.cells[self.sessions[si]]
            for ci in rng.integers(0, len(cfgs), size=len(cfgs)):
                out.append(by[cfgs[ci]])
        return np.concatenate(out)


class HierarchicalDesign:
    """Seeds x scenarios, crossed."""

    def __init__(self, seeds: Sequence, scenarios: Sequence):
        seeds, scenarios = _keys(seeds), _keys(scenarios)
        if len(seeds) != len(scenarios) or len(seeds) == 0:
            raise ValueError("seeds and scenarios must be non-empty and the same length")
        self.n = len(seeds)
        self.seeds, _ = _groups(seeds)
        self.scenarios, _ = _groups(scenarios)
        cells: dict = {}
        for i, (a, b) in enumerate(zip(seeds, scenarios)):
            cells.setdefault((a, b), []).append(i)
        self.cells = {k: np.asarray(v, dtype=int) for k, v in cells.items()}

    def all(self) -> np.ndarray:
        return np.arange(self.n)

    def sample(self, rng: np.random.Generator) -> np.ndarray:
        ss = rng.integers(0, len(self.seeds), size=len(self.seeds))
        cs = rng.integers(0, len(self.scenarios), size=len(self.scenarios))
        out = [self.cells[(self.seeds[a], self.scenarios[b])]
               for a in ss for b in cs if (self.seeds[a], self.scenarios[b]) in self.cells]
        return np.concatenate(out) if out else np.empty(0, dtype=int)


# --- p-values ------------------------------------------------------------------

PERCENTILE, RECENTRED = "percentile", "recentred"


def _null_samples(samples, margin: float, method: str, observed: Optional[float]) -> tuple[np.ndarray, float]:
    """(distribution, reference) to count against. Percentile: the bootstrap
    distribution against the margin. Re-centred: the distribution shifted so its
    centre (the observed value) sits on the margin, against the observed value."""
    s = np.asarray(samples, dtype=float)
    if method == PERCENTILE:
        return s, margin
    if method == RECENTRED:
        if observed is None or not math.isfinite(observed):
            raise ValueError("the re-centred p-value needs the observed statistic")
        return s - observed + margin, observed
    raise ValueError(f"unknown p-value method {method!r}; expected {PERCENTILE!r} or {RECENTRED!r}")


def p_value_greater(samples: Sequence[float], margin: float = 0.0, method: str = PERCENTILE,
                    observed: Optional[float] = None) -> float:
    """One-sided bootstrap p-value for H1: difference > margin (H0: <= margin).

    * ``percentile``: (1 + #{samples <= margin}) / (1 + B).
    * ``recentred``: (1 + #{samples - observed + margin >= observed}) / (1 + B),
      i.e. the bootstrap distribution translated onto the null boundary.
    """
    s, ref = _null_samples(samples, margin, method, observed)
    hits = np.sum(s <= ref) if method == PERCENTILE else np.sum(s >= ref)
    return float((1 + hits) / (1 + s.size))


def p_value_less(samples: Sequence[float], margin: float = 0.0, method: str = PERCENTILE,
                 observed: Optional[float] = None) -> float:
    """One-sided bootstrap p-value for H1: difference < margin (H0: >= margin).
    H1 of the plan uses this with margin 0.03 on ΔF1 = best LLM - GBT.

    * ``percentile``: (1 + #{samples >= margin}) / (1 + B).
    * ``recentred``: (1 + #{samples - observed + margin <= observed}) / (1 + B).
    """
    s, ref = _null_samples(samples, margin, method, observed)
    hits = np.sum(s >= ref) if method == PERCENTILE else np.sum(s <= ref)
    return float((1 + hits) / (1 + s.size))


def noninferiority_p(samples: Sequence[float], margin: float, method: str = PERCENTILE,
                     observed: Optional[float] = None) -> float:
    """Non-inferiority: H1: difference > -margin (H5: Δutility > -0.02)."""
    return p_value_greater(samples, -abs(margin), method, observed)


# --- bootstrap ---------------------------------------------------------------

@dataclass
class BootstrapResult:
    observed: float
    samples: np.ndarray = field(repr=False)
    ci_low: float
    ci_high: float
    alpha: float
    n_nan_dropped: int = 0              # resamples whose statistic was NaN (dropped)
    selection_counts: Optional[dict] = None  # best_vs_reference: how often each model was the argmax

    def lower_bound(self, level: float = 0.95) -> float:
        """One-sided percentile lower bound at ``level``: the (1 - level) quantile.
        Matches ``p_greater``: lower_bound(1 - a) > m  <=>  #{samples <= m} < a B."""
        return float(np.quantile(self.samples, 1 - level))

    def upper_bound(self, level: float = 0.95) -> float:
        """One-sided percentile upper bound at ``level``: the ``level`` quantile.
        Matches ``p_less``."""
        return float(np.quantile(self.samples, level))

    @property
    def bias(self) -> float:
        """Bootstrap bias estimate: mean(resamples) - observed."""
        return float(np.mean(self.samples) - self.observed)

    def basic_lower_bound(self, level: float = 0.95) -> float:
        """One-sided *basic* (pivotal) lower bound: 2 * observed - (``level``
        quantile). It reflects the resample distribution about the observed value,
        so a bias of the resampled statistic is subtracted rather than added.
        Matches the re-centred ``p_greater``: basic_lower_bound(1 - a) > m  <=>
        #{samples - observed + m >= observed} < a B. Use it (or the re-centred
        p-value) for ``best_vs_reference``, whose resamples are inflated by the
        argmax."""
        return float(2 * self.observed - np.quantile(self.samples, level))

    def basic_upper_bound(self, level: float = 0.95) -> float:
        """One-sided basic upper bound: 2 * observed - (1 - ``level``) quantile.
        Matches the re-centred ``p_less``."""
        return float(2 * self.observed - np.quantile(self.samples, 1 - level))

    def p_greater(self, margin: float = 0.0, method: str = PERCENTILE) -> float:
        """One-sided p for H1: statistic > margin (see ``p_value_greater``)."""
        return p_value_greater(self.samples, margin, method, self.observed)

    def p_less(self, margin: float = 0.0, method: str = PERCENTILE) -> float:
        return p_value_less(self.samples, margin, method, self.observed)

    def p_noninferior(self, margin: float, method: str = PERCENTILE) -> float:
        return noninferiority_p(self.samples, margin, method, self.observed)


def bootstrap(statistic: Statistic, design, n_resamples: int = N_RESAMPLES, seed: int = DEFAULT_SEED,
              alpha: float = 0.05, max_nan_fraction: float = MAX_NAN_FRACTION) -> BootstrapResult:
    """Percentile bootstrap of ``statistic`` under ``design``; two-sided
    (1 - alpha) CI. Resamples whose statistic is NaN (e.g. a draw with a single
    class for macro-F1) are dropped and counted in ``n_nan_dropped``; if more than
    ``max_nan_fraction`` of them are NaN a ValueError is raised, since the
    interval would then describe a different population."""
    rng = np.random.default_rng(seed)
    obs = float(statistic(design.all()))
    samples = np.empty(n_resamples)
    for i in range(n_resamples):
        idx = design.sample(rng)
        samples[i] = statistic(idx) if idx.size else np.nan
    return _finish(obs, samples, alpha, max_nan_fraction)


def _finish(obs: float, samples: np.ndarray, alpha: float, max_nan_fraction: float, **extra) -> BootstrapResult:
    nan = np.isnan(samples)
    if nan.all() or nan.mean() > max_nan_fraction:
        raise ValueError(f"{int(nan.sum())} of {samples.size} resamples gave NaN; the statistic is not "
                         f"defined on too many draws (limit {max_nan_fraction:.1%})")
    kept = samples[~nan]
    lo, hi = np.quantile(kept, [alpha / 2, 1 - alpha / 2])
    return BootstrapResult(obs, kept, float(lo), float(hi), alpha, int(nan.sum()), **extra)


def paired_bootstrap(metric: Callable[[np.ndarray], float], a, b, n_resamples: int = N_RESAMPLES,
                     seed: int = DEFAULT_SEED, alpha: float = 0.05, design=None,
                     max_nan_fraction: float = MAX_NAN_FRACTION) -> BootstrapResult:
    """Bootstrap of metric(a) - metric(b) where a and b are per-item arrays over the
    same items (same order). ``metric`` takes the resampled slice of one arm.
    ``design`` defaults to IID over items; pass a ClusteredDesign or
    HierarchicalDesign keyed on the shared items to cluster."""
    a, b = np.asarray(a), np.asarray(b)
    if len(a) != len(b):
        raise ValueError("paired arms must cover the same items")
    design = design or IIDDesign(len(a))
    return bootstrap(lambda idx: metric(a[idx]) - metric(b[idx]), design, n_resamples, seed, alpha,
                     max_nan_fraction)


# --- best-model selection --------------------------------------------------------

def select_best(candidates: Sequence[str], score: Callable[[str], float], maximize: bool = True) -> str:
    """The candidate with the best score; ties go to the first name in sorted
    order (so the choice is deterministic). NaN scores never win."""
    best, bs = None, None
    for c in sorted(candidates):
        v = score(c)
        if v is None or not math.isfinite(v):
            continue
        if bs is None or (v > bs if maximize else v < bs):
            best, bs = c, v
    if best is None:
        raise ValueError("no candidate has a finite score")
    return best


def best_vs_reference(metric: Callable[[np.ndarray], float], candidates: Mapping[str, object], reference,
                      design=None, select_metric: Optional[Callable[[np.ndarray], float]] = None,
                      maximize: bool = True, n_resamples: int = N_RESAMPLES, seed: int = DEFAULT_SEED,
                      alpha: float = 0.05, max_nan_fraction: float = MAX_NAN_FRACTION) -> BootstrapResult:
    """metric(best candidate) - metric(reference), with the argmax redone inside
    every resample (H1: best LLM - GBT; the H3 building block).

    ``candidates`` maps a model name to its per-item array, aligned with
    ``reference`` (same items, same order). The best model is the argmax (or
    argmin, ``maximize=False``) of ``select_metric`` (default: ``metric``) over
    the candidates *on the resampled items*, so the interval carries the
    selection step and is not biased by picking the winner on the same data it is
    then evaluated on. ``selection_counts`` reports how often each model won.
    H1's ΔECE uses ``metric=ece`` with ``select_metric=macro-F1``: the model chosen
    on F1, its calibration compared.

    Read the result with the *basic* bounds (``basic_lower_bound`` /
    ``basic_upper_bound``) or the re-centred p-values (``method="recentred"``),
    not the percentile ones: the maximum over resampled candidates sits above the
    observed maximum on average (``bias`` > 0), and the percentile bounds would
    add that inflation to the winner's advantage, while the basic bounds subtract
    it. At exact ties among the best candidates no bootstrap of a maximum is
    exact; ``best_vs_reference_validated`` (selection on separate data) is the
    clean alternative.
    """
    if not candidates:
        raise ValueError("no candidate models")
    arrs = {k: np.asarray(v) for k, v in candidates.items()}
    ref = np.asarray(reference)
    for k, v in arrs.items():
        if len(v) != len(ref):
            raise ValueError(f"candidate {k!r} does not cover the reference's items")
    sel = select_metric or metric
    design = design or IIDDesign(len(ref))
    counts: dict = {k: 0 for k in sorted(arrs)}

    def stat(idx: np.ndarray, count: bool) -> float:
        try:
            best = select_best(list(arrs), lambda c: sel(arrs[c][idx]), maximize)
        except ValueError:
            return float("nan")
        if count:
            counts[best] += 1
        return metric(arrs[best][idx]) - metric(ref[idx])

    rng = np.random.default_rng(seed)
    obs = float(stat(design.all(), False))
    samples = np.empty(n_resamples)
    for i in range(n_resamples):
        idx = design.sample(rng)
        samples[i] = stat(idx, True) if idx.size else np.nan
    return _finish(obs, samples, alpha, max_nan_fraction, selection_counts=counts)


@dataclass
class ValidatedResult:
    selected: str
    validation_scores: dict
    result: BootstrapResult


def best_vs_reference_validated(metric: Callable[[np.ndarray], float], val_candidates: Mapping[str, object],
                                test_candidates: Mapping[str, object], test_reference, design=None,
                                select_metric: Optional[Callable[[np.ndarray], float]] = None,
                                maximize: bool = True, n_resamples: int = N_RESAMPLES,
                                seed: int = DEFAULT_SEED, alpha: float = 0.05,
                                max_nan_fraction: float = MAX_NAN_FRACTION) -> ValidatedResult:
    """Select the best model once on a separate validation set, then fix it and
    run an ordinary paired bootstrap of metric(selected) - metric(reference) on
    the test set. Selection and evaluation use disjoint data, so no argmax is
    needed inside the resamples. ``design`` is over the test items."""
    sel = select_metric or metric
    scores = {k: float(sel(np.asarray(v))) for k, v in val_candidates.items()}
    best = select_best(list(scores), scores.__getitem__, maximize)
    if best not in test_candidates:
        raise ValueError(f"selected model {best!r} has no test predictions")
    res = paired_bootstrap(metric, test_candidates[best], test_reference, n_resamples, seed, alpha, design,
                           max_nan_fraction)
    return ValidatedResult(best, scores, res)


# --- seed-level interval -----------------------------------------------------------

def _t_ppf(q: float, df: int) -> float:
    from scipy.stats import t  # scipy is pinned in requirements.txt
    return float(t.ppf(q, df))


def _t_sf(x: float, df: int) -> float:
    from scipy.stats import t
    return float(t.sf(x, df))


@dataclass
class SeedInterval:
    """Seed-level paired interval and the variance components behind it."""

    observed: float              # mean over seeds of the per-seed difference
    per_seed: dict               # seed -> metric(a on that seed) - metric(b on that seed)
    n_seeds: int
    df: int
    se: float
    ci_low: float
    ci_high: float
    alpha: float
    between_seed_var: float      # sample variance of the per-seed differences (ddof=1)
    within_seed_var: float       # mean over seeds of the item-sampling variance of a seed's difference
    seed_component_var: float    # max(0, between - within): variance attributable to seeds themselves

    def lower_bound(self, level: float = 0.95) -> float:
        return self.observed - _t_ppf(level, self.df) * self.se

    def upper_bound(self, level: float = 0.95) -> float:
        return self.observed + _t_ppf(level, self.df) * self.se

    def _t(self, margin: float) -> float:
        if self.se == 0:
            return math.copysign(math.inf, self.observed - margin) if self.observed != margin else 0.0
        return (self.observed - margin) / self.se

    def p_greater(self, margin: float = 0.0) -> float:
        """One-sided t-test p for H1: difference > margin."""
        return _t_sf(self._t(margin), self.df)

    def p_less(self, margin: float = 0.0) -> float:
        return _t_sf(-self._t(margin), self.df)

    def p_noninferior(self, margin: float) -> float:
        return self.p_greater(-abs(margin))


def seed_t_interval(metric: Callable[[np.ndarray], float], a, b, seeds: Sequence, alpha: float = 0.05,
                    within_resamples: int = 200, seed: int = DEFAULT_SEED) -> SeedInterval:
    """Paired seed-level t-interval for metric(a) - metric(b).

    ``a`` and ``b`` are per-row arrays aligned with ``seeds`` (arm A's seed s and
    arm B's seed s cover the same items, row for row). The metric difference is
    computed once per seed, and the interval is mean ± t_{1-alpha/2, n-1} · sd /
    sqrt(n) over the n seeds. Because the seed is the unit, the interval keeps its
    coverage when between-seed variance dominates, where the crossed bootstrap
    under-covers with 3-5 seeds. Items enter only through each seed's metric.

    Variance components: ``between_seed_var`` is the sample variance of the
    per-seed differences; ``within_seed_var`` is the mean, over seeds, of the
    variance of a seed's difference under an IID item bootstrap
    (``within_resamples`` draws) -- the part of the between-seed spread that item
    sampling alone would produce. ``seed_component_var`` = max(0, between -
    within) is the method-of-moments estimate of the variance due to seeds.
    """
    a, b = np.asarray(a), np.asarray(b)
    keys = _keys(seeds)
    if not (len(a) == len(b) == len(keys)) or len(keys) == 0:
        raise ValueError("a, b and seeds must be non-empty and the same length")
    uniq, by = _groups(keys)
    if len(uniq) < 2:
        raise ValueError("a seed-level interval needs at least two seeds")
    rng = np.random.default_rng(seed)
    per_seed, within = {}, []
    for s in uniq:
        idx = by[s]
        per_seed[s] = float(metric(a[idx]) - metric(b[idx]))
        if within_resamples > 0:
            draws = np.array([metric(a[j]) - metric(b[j])
                              for j in (idx[rng.integers(0, idx.size, idx.size)] for _ in range(within_resamples))],
                             dtype=float)
            draws = draws[~np.isnan(draws)]
            if draws.size > 1:
                within.append(float(np.var(draws, ddof=1)))
    d = np.array(list(per_seed.values()), dtype=float)
    if np.isnan(d).any():
        raise ValueError(f"the metric is undefined on some seed: {per_seed}")
    n = d.size
    sd = float(np.std(d, ddof=1))
    se = sd / math.sqrt(n)
    mean = float(d.mean())
    h = _t_ppf(1 - alpha / 2, n - 1) * se
    between = sd ** 2
    w = float(np.mean(within)) if within else float("nan")
    comp = max(0.0, between - w) if math.isfinite(w) else float("nan")
    return SeedInterval(mean, per_seed, n, n - 1, se, mean - h, mean + h, alpha, between, w, comp)


# --- Kendall tau-b -----------------------------------------------------------

def kendall_tau_b(x: Sequence[float], y: Sequence[float]) -> float:
    """Tie-aware Kendall tau-b: (C - D) / sqrt((n0 - n1)(n0 - n2)), where n1, n2
    count pairs tied in x, y. NaN if either ranking is constant."""
    xa, ya = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if xa.shape != ya.shape or xa.size < 2:
        raise ValueError("need two equal-length rankings of at least two items")
    i, j = np.triu_indices(xa.size, k=1)
    dx, dy = np.sign(xa[i] - xa[j]), np.sign(ya[i] - ya[j])
    s = np.sum(dx * dy)
    n0 = i.size
    n1, n2 = np.sum(dx == 0), np.sum(dy == 0)
    den = np.sqrt((n0 - n1) * (n0 - n2))
    return float(s / den) if den > 0 else float("nan")


@dataclass
class PermutationResult:
    tau: float
    p_value: float
    n_permutations: int


def kendall_permutation_test(x: Sequence[float], y: Sequence[float], n_permutations: int = N_RESAMPLES,
                             seed: int = DEFAULT_SEED) -> PermutationResult:
    """One-sided Monte Carlo permutation test of H1: tau > 0. y is permuted
    against x; p = (1 + #{tau* >= tau_obs}) / (1 + B).

    Exploratory only: never used for the H4 gate, which uses the exact
    ``kendall_exact_test``."""
    rng = np.random.default_rng(seed)
    obs = kendall_tau_b(x, y)
    ya = np.asarray(y, dtype=float)
    ge = 0
    for _ in range(n_permutations):
        if kendall_tau_b(x, rng.permutation(ya)) >= obs - 1e-12:
            ge += 1
    return PermutationResult(obs, (1 + ge) / (1 + n_permutations), n_permutations)


# The H4 gate's test. Exact, over all n! pairings, with ties in either ranking.

KENDALL_EXACT_MAX_N = 20


@dataclass
class ExactPermutationResult:
    """``p_value`` = ``n_at_least / n_permutations_total`` = P(S* >= S_obs)
    over all n! permutations of y against fixed x; ``p_exact`` is the same
    number as a Fraction."""
    tau: float
    p_value: float
    n: int
    n_permutations_total: int
    s_observed: int = 0
    n_at_least: int = 0
    p_exact: Fraction = field(default_factory=Fraction)


def _kendall_s(x: Sequence[float], y: Sequence[float]) -> int:
    """S = sum_{i<j} sign(x_i - x_j) sign(y_i - y_j), as an exact integer."""
    def sgn(v):
        return (v > 0) - (v < 0)
    n = len(x)
    return sum(sgn(x[i] - x[j]) * sgn(y[i] - y[j]) for i in range(n) for j in range(i + 1, n))


def _tie_counts(v: Sequence[float]) -> list[int]:
    """Multiplicities of the distinct values, in increasing value order."""
    vals, counts = np.unique(np.asarray(v, dtype=float), return_counts=True)
    return [int(c) for c in counts]


@functools.lru_cache(maxsize=None)
def _qbinom(n: int, k: int) -> tuple:
    """Coefficients of the Gaussian binomial [n choose k]_q (index = power of q),
    by the q-Pascal rule [n;k] = [n-1;k-1] + q^k [n-1;k]."""
    if k < 0 or k > n:
        return ()
    if k == 0 or k == n:
        return (1,)
    out = [0] * (k * (n - k) + 1)
    for t, c in enumerate(_qbinom(n - 1, k - 1)):
        out[t] += c
    for t, c in enumerate(_qbinom(n - 1, k)):
        out[t + k] += c
    return tuple(out)


def _polymul(a: list[int], b: list[int]) -> list[int]:
    out = [0] * (len(a) + len(b) - 1)
    for i, ca in enumerate(a):
        if ca:
            for j, cb in enumerate(b):
                out[i + j] += ca * cb
    return out


def _s_distribution_one_side_untied(blocks: list[int]) -> dict[int, int]:
    """S distribution when one ranking has no ties and the other has tie blocks
    of the given sizes. Reading the blocks in the untied ranking's order gives a
    word over block labels; S = P - 2 * inversions, P = pairs not tied in the
    blocked ranking. Inversions of a multiset word follow the q-multinomial
    prod_i [B_i choose b_i]_q (B_i = b_1 + ... + b_i); each word stands for
    prod_i b_i! labelled permutations."""
    n = sum(blocks)
    poly, used = [1], 0
    for b in blocks:
        used += b
        poly = _polymul(poly, _qbinom(used, b))
    pairs = n * (n - 1) // 2 - sum(b * (b - 1) // 2 for b in blocks)
    mult = math.prod(math.factorial(b) for b in blocks)
    return {pairs - 2 * inv: c * mult for inv, c in enumerate(poly) if c}


def _submultisets(c: tuple, b: int, k: int = 0):
    """Vectors a with 0 <= a_l <= c_l (l >= k) and sum a = b."""
    if k == len(c):
        if b == 0:
            yield ()
        return
    rest = sum(c[k + 1:])
    for a in range(max(0, b - rest), min(c[k], b) + 1):
        for tail in _submultisets(c, b - a, k + 1):
            yield (a,) + tail


def _s_distribution_dp(x_blocks: list[int], y_counts: list[int]) -> dict[int, int]:
    """S distribution over all n! labelled permutations, general ties.

    x tie blocks are taken in increasing x order; pairs inside a block add 0.
    The state is the vector of y items not yet placed, per distinct y value
    (increasing). Placing sub-multiset a in the next block: prod_l C(c_l, a_l)
    ways to pick the labelled items, b! orders inside the block, and each placed
    item is compared with every later (larger-x) item, adding
    sum_k a_k * (#later items with larger y - #later items with smaller y)."""
    n = sum(y_counts)
    m = n * (n - 1) // 2
    width = 2 * m + 1
    layer = {tuple(y_counts): np.zeros(width, dtype=np.int64)}
    layer[tuple(y_counts)][m] = 1
    for b in x_blocks:
        nxt: dict = {}
        fb = math.factorial(b)
        for c, poly in layer.items():
            nz = np.nonzero(poly)[0]
            lo, hi = int(nz[0]), int(nz[-1]) + 1
            for a in _submultisets(c, b):
                rem = [cl - al for cl, al in zip(c, a)]
                cross, below, above = 0, 0, sum(rem)
                for al, rl in zip(a, rem):
                    above -= rl
                    cross += al * (above - below)
                    below += rl
                coef = fb * math.prod(math.comb(cl, al) for cl, al in zip(c, a))
                key = tuple(rem)
                tgt = nxt.get(key)
                if tgt is None:
                    tgt = nxt[key] = np.zeros(width, dtype=np.int64)
                tgt[lo + cross:hi + cross] += coef * poly[lo:hi]
        layer = nxt
    (poly,) = layer.values()
    return {int(i) - m: int(v) for i, v in enumerate(poly) if v}


def kendall_exact_test(x: Sequence[float], y: Sequence[float]) -> ExactPermutationResult:
    """Exact one-sided permutation test of H1: tau-b > 0 -- the H4 gate's test.

    Null: all n! permutations of y against fixed x are equally likely (y items
    labelled, so tied y values count as distinct permutations; every distinct
    arrangement is counted equally often, so p is the same). The tau-b
    denominator depends only on the tie counts, which no permutation changes,
    so p = P(S* >= S_obs) with S = sum_{i<j} sign(x_i - x_j) sign(y_i - y_j)
    compared as integers, counted with Python integers and divided once.

    Ties on one side only use the q-multinomial closed form; ties on both use a
    DP over x tie blocks whose state is the multiset of y values left (the side
    with fewer such states plays y; S is symmetric and so is the null). Both
    assert the total is exactly n!.

    Raises ValueError for unequal lengths, n < 2, NaN or inf, a constant
    ranking (tau-b undefined), and n > KENDALL_EXACT_MAX_N: the DP state space
    is up to 2^n vectors of n(n-1)+1 counts and the counts must fit int64.
    Cost: one side untied is milliseconds at any allowed n; ties on both sides
    near the worst case (one tie pair each) take ~2 s at n = 16, ~45 s at n = 20."""
    if len(x) != len(y):
        raise ValueError(f"rankings differ in length: {len(x)} vs {len(y)}")
    n = len(x)
    if n < 2:
        raise ValueError("need at least two items")
    if n > KENDALL_EXACT_MAX_N:
        raise ValueError(f"n = {n} exceeds KENDALL_EXACT_MAX_N = {KENDALL_EXACT_MAX_N}: the exact "
                         f"distribution costs up to 2^n DP states (and n! must fit int64)")
    xa, ya = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if not (np.isfinite(xa).all() and np.isfinite(ya).all()):
        raise ValueError("rankings must be finite (no NaN or inf)")
    xc, yc = _tie_counts(xa), _tie_counts(ya)
    if len(xc) == 1 or len(yc) == 1:
        raise ValueError("a constant ranking: tau-b is undefined")
    s_obs = _kendall_s(xa.tolist(), ya.tolist())
    if len(yc) == n:
        dist = _s_distribution_one_side_untied(xc)
    elif len(xc) == n:
        dist = _s_distribution_one_side_untied(yc)
    else:
        sx, sy = math.prod(c + 1 for c in xc), math.prod(c + 1 for c in yc)
        dist = _s_distribution_dp(yc, xc) if sx < sy else _s_distribution_dp(xc, yc)
    total = sum(dist.values())
    if total != math.factorial(n):
        raise AssertionError(f"exact S distribution sums to {total}, not {n}! = {math.factorial(n)}")
    ge = sum(c for s, c in dist.items() if s >= s_obs)
    p = Fraction(ge, total)
    return ExactPermutationResult(kendall_tau_b(xa, ya), float(p), n, total, s_obs, ge, p)


# --- Holm ----------------------------------------------------------------------

def holm(p_values: Sequence[float]) -> list[float]:
    """Holm step-down adjusted p-values, in the input order:
    adj_(k) = max_{j<=k} min(1, (m - j + 1) p_(j))."""
    p = np.asarray(p_values, dtype=float)
    m = p.size
    order = np.argsort(p, kind="stable")
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[i]))
        adj[i] = running
    return adj.tolist()


# --- H1 verdict (intersection-union) ---------------------------------------------

H1_MARGIN_F1 = 0.03
H1_MARGIN_BRIER = 0.015
H1_MIN_LATENCY_RATIO = 100.0
H1_MACHINES = ("rpi4", "jetson_8gb")
H1_CONTRASTS = ("delta_f1", "delta_brier")
HOLDS, REFUTED, INCONCLUSIVE = "holds", "refuted", "inconclusive"


def _as_result(value, name: str) -> BootstrapResult:
    """A BootstrapResult as given, or one built from ``(observed, samples)``."""
    if isinstance(value, BootstrapResult):
        return value
    try:
        observed, samples = value
    except (TypeError, ValueError):
        raise ValueError(f"{name}: expected a BootstrapResult or an (observed, samples) pair") from None
    s = np.asarray(samples, dtype=float)
    if s.ndim != 1 or s.size == 0:
        raise ValueError(f"{name}: samples must be a non-empty 1-D array")
    return _finish(float(observed), s, 0.05, MAX_NAN_FRACTION)


def _latency(latency_ratios: Mapping[str, object], arm_names: list) -> tuple[dict, dict]:
    """Per machine: the ratio the condition uses (the minimum over arms when a
    per-arm mapping is given) and the ratios as given."""
    if set(latency_ratios) != set(H1_MACHINES):
        raise ValueError(f"latency ratios must be given for exactly {list(H1_MACHINES)}, got {sorted(latency_ratios)}")
    used, given = {}, {}
    for m in H1_MACHINES:
        v = latency_ratios[m]
        if isinstance(v, Mapping):
            if set(v) != set(arm_names):
                raise ValueError(f"latency ratios on {m} must cover exactly the arms {arm_names}, got {sorted(v)}")
            vals = {a: float(v[a]) for a in arm_names}
        else:
            vals = {"*": float(v)}
        for a, x in vals.items():
            if not math.isfinite(x) or x <= 0:
                raise ValueError(f"latency ratio on {m} ({a}) must be a positive finite number, got {x}")
        given[m] = vals if isinstance(v, Mapping) else vals["*"]
        used[m] = min(vals.values())
    return used, given


def h1_verdict(arms: Mapping[str, Mapping[str, object]], latency_ratios: Mapping[str, object],
               alpha: float = 0.05, bounds: str = PERCENTILE) -> dict:
    """The pre-registered H1 decision rule, applied to every tier-1 LLM arm.

    The rule (frozen; quoted from the plan):

        "H1: For every tier-1 LLM arm X of Stages 1-2 (intersection-union, no
        selection step): ΔF1 = F1(X) - F1(GBT) and ΔBrier = Brier(GBT) - Brier(X)
        on the real H1 population; latency ratio on RPi4 and Jetson 8 GB. HOLDS if
        for every X: upper 95% CI bound of ΔF1 < 0.03 and upper 95% bound of
        ΔBrier < 0.015; and latency ratio >= 100 on both machines. REFUTED if for
        some X: lower bound of ΔF1 > 0.03 or lower bound of ΔBrier > 0.015; or
        latency ratio < 100 on either machine; each refutation test at
        α/(2K+1), K = number of LLM arms (Bonferroni over every arm x condition
        plus latency); otherwise INCONCLUSIVE."

    Inputs. ``arms`` maps each LLM arm name to ``{"delta_f1": r, "delta_brier": r}``
    where ``r`` is the paired ``BootstrapResult`` of that contrast against GBT
    (from ``paired_bootstrap`` with the real set's ``ClusteredDesign``, sessions ->
    configurations) or an ``(observed, samples)`` pair. Signs are the rule's:
    ΔF1 = F1(X) - F1(GBT), ΔBrier = Brier(GBT) - Brier(X); positive favours X.
    Every arm is tested as given: there is no selection step and no argmax.

    ``latency_ratios`` maps each machine in ``H1_MACHINES`` (``rpi4``,
    ``jetson_8gb``) to the measured ratio LLM latency / GBT latency, either one
    float or a mapping ``{arm: ratio}`` whose keys equal ``arms``' keys. With a
    mapping the condition uses the minimum over arms: GBT must be at least 100x
    faster than every arm.

    Bound convention. "95% CI bound" is read as a bound of the *two-sided* 95%
    interval, the convention of ``realset/power.py`` (module docstring and
    ``run_test``: "the plan's lower 95% CI bound" is the 2.5% quantile,
    ``lower_bound(0.975)``; its Holm step at 0.01 is the 0.5% quantile), on which
    the real set's session count was sized; ``BootstrapResult.ci_low``/``ci_high``
    are two-sided too. With ``bounds="percentile"`` (the default; ``"basic"``
    uses ``basic_upper_bound`` / ``basic_lower_bound`` at the same levels):

    * HOLDS conditions -- ``upper_bound(1 - alpha/2)``, the 0.975 quantile at
      alpha = 0.05: ΔF1 < 0.03 and ΔBrier < 0.015 for every arm. Intersection-
      union: each condition at alpha with no correction, and all must hold.
    * REFUTED conditions -- ``lower_bound(1 - alpha_refute/2)`` with
      alpha_refute = alpha/(2K+1) (two-sided Bonferroni over the 2K arm x contrast
      tests plus latency), i.e. the alpha/(2(2K+1)) quantile: ΔF1 > 0.03 or
      ΔBrier > 0.015 for any arm.

    The p-values reported alongside are the one-sided bootstrap p-values
    (``p_less(margin)`` for the holds side, ``p_greater(margin)`` for the
    refutation side; re-centred when ``bounds="basic"``). They invert the bounds:
    a holds condition is met iff ``p_holds`` <= alpha/2 and a refutation iff
    ``p_refute`` <= alpha_refute/2, up to the +1 in the p-value numerator. The
    verdict is decided by the bounds, as the rule states.

    Latency. The module has no interval for a latency ratio, so each is compared
    with 100 as a fixed measured number (holds needs >= 100 on both machines;
    refuted if < 100 on either). It counts as one of the 2K+1 tests in the
    Bonferroni denominator, as the rule says, but spends no alpha here.

    HOLDS and REFUTED cannot both be met: the refutation lower bound sits at or
    below the holds upper bound, and the latency conditions are complementary.

    Returns ``{"verdict": "holds" | "refuted" | "inconclusive", "alpha",
    "alpha_refute": alpha/(2K+1), "holds_level": 1 - alpha/2, "refute_level":
    1 - alpha_refute/2, "k": K, "bounds", "per_arm": {arm: {contrast: {observed,
    margin, upper_bound_holds, holds_level, holds_ok, p_holds,
    lower_bound_refute, refute_level, refuted, p_refute}, "holds", "refuted",
    "failed": [contrasts], "refuted_by": [contrasts]}}, "latency": {"ratios":
    the ratio used per machine, "given": the ratios as passed, "min_ratio": 100,
    "holds", "refuted", "failed": [machines], "interval": None}, "failed":
    [...], "refuted_by": [...]}``.
    """
    if bounds not in (PERCENTILE, "basic"):
        raise ValueError(f"unknown bounds {bounds!r}; expected {PERCENTILE!r} or 'basic'")
    if not arms:
        raise ValueError("H1 needs at least one LLM arm")
    if not 0 < alpha < 1:
        raise ValueError("alpha must be in (0, 1)")
    arm_names = sorted(arms)
    lat, lat_given = _latency(latency_ratios, arm_names)

    k = len(arms)
    alpha_refute = alpha / (2 * k + 1)
    holds_level, refute_level = 1 - alpha / 2, 1 - alpha_refute / 2
    margins = {"delta_f1": H1_MARGIN_F1, "delta_brier": H1_MARGIN_BRIER}
    p_method = PERCENTILE if bounds == PERCENTILE else RECENTRED

    per_arm: dict = {}
    for arm in arm_names:
        given = arms[arm]
        if set(given) != set(H1_CONTRASTS):
            raise ValueError(f"arm {arm!r} must give exactly {list(H1_CONTRASTS)}, got {sorted(given)}")
        row: dict = {"failed": [], "refuted_by": []}
        for c in H1_CONTRASTS:
            r = _as_result(given[c], f"{arm}.{c}")
            m = margins[c]
            if bounds == PERCENTILE:
                ub, lb = r.upper_bound(holds_level), r.lower_bound(refute_level)
            else:
                ub, lb = r.basic_upper_bound(holds_level), r.basic_lower_bound(refute_level)
            ok, ref = ub < m, lb > m
            row[c] = {"observed": r.observed, "margin": m,
                      "upper_bound_holds": ub, "holds_level": holds_level, "holds_ok": ok,
                      "p_holds": r.p_less(m, p_method),
                      "lower_bound_refute": lb, "refute_level": refute_level, "refuted": ref,
                      "p_refute": r.p_greater(m, p_method)}
            if not ok:
                row["failed"].append(c)
            if ref:
                row["refuted_by"].append(c)
        row["holds"], row["refuted"] = not row["failed"], bool(row["refuted_by"])
        per_arm[arm] = row

    lat_failed = [m for m in H1_MACHINES if lat[m] < H1_MIN_LATENCY_RATIO]
    latency = {"ratios": lat, "given": lat_given, "min_ratio": H1_MIN_LATENCY_RATIO, "holds": not lat_failed,
               "refuted": bool(lat_failed), "failed": lat_failed, "interval": None}

    failed = [f"{a}.{c}" for a, row in per_arm.items() for c in row["failed"]] + \
             [f"latency.{m}" for m in lat_failed]
    refuted_by = [f"{a}.{c}" for a, row in per_arm.items() for c in row["refuted_by"]] + \
                 [f"latency.{m}" for m in lat_failed]
    if refuted_by:
        verdict = REFUTED
    elif not failed:
        verdict = HOLDS
    else:
        verdict = INCONCLUSIVE
    return {"verdict": verdict, "alpha": alpha, "alpha_refute": alpha_refute, "holds_level": holds_level,
            "refute_level": refute_level, "k": k, "bounds": bounds, "per_arm": per_arm, "latency": latency,
            "failed": failed, "refuted_by": refuted_by}
