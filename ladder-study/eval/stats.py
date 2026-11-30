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

import math
from dataclasses import dataclass, field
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
    """One-sided permutation test of H1: tau > 0. y is permuted against x;
    p = (1 + #{tau* >= tau_obs}) / (1 + B)."""
    rng = np.random.default_rng(seed)
    obs = kendall_tau_b(x, y)
    ya = np.asarray(y, dtype=float)
    ge = 0
    for _ in range(n_permutations):
        if kendall_tau_b(x, rng.permutation(ya)) >= obs - 1e-12:
            ge += 1
    return PermutationResult(obs, (1 + ge) / (1 + n_permutations), n_permutations)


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
