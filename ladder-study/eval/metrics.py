"""Per-item scoring and point metrics for the review-ladder study.

Every definition here is the one pre-registered in the study plan
(``small-models-review-ladder-plan.md``, sections *Labels (ground truth)* and
*Primary metrics*), and the decision semantics follow di-agent's
``semantic-map/go/pkg/autonomy`` exactly:

* ``Verdict.Actions`` is a distribution over confirm / reject / defer.
* ``Verdict.OptionMass`` (``logprobs.go``) is the share of the model's
  *first-token* probability that fell on any option's letter, summed over the
  letters before they are normalised; for an undirected candidate it is the
  minimum of the action question's mass and the orientation question's mass.
  ``OptionMass == 0`` means the backend answers over the options by
  construction (``systemone``) and no mass check applies.
* ``autonomy.MinOptionMass = 0.5``: a verdict with ``0 < OptionMass < 0.5`` is
  undecided in di-agent. In this study such an item counts as a wrong answer.
* ``argmax`` breaks ties by sorting keys and taking the first strict maximum.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, Mapping, Optional, Sequence

import numpy as np

# --- constants mirrored from di-agent ---------------------------------------

MIN_OPTION_MASS = 0.5  # autonomy.MinOptionMass

CONFIRM, ASSOCIATE, REJECT, DEFER, UNDECIDED = "confirm", "associate", "reject", "defer", "undecided"
ACTIONS = (CONFIRM, ASSOCIATE, REJECT, DEFER, UNDECIDED)
UNCLEAR = "unclear"  # the orientation option "neither drives the other"

# autonomy.DefaultThresholds; the plan's level `full` uses exactly these.
DEFAULT_THRESHOLDS = {CONFIRM: 0.85, REJECT: 0.95, DEFER: 0.7}
LEVELS = ("suggest", "rules", "bounded", "full")

# --- labels ------------------------------------------------------------------

COMPOSITION, CAUSAL, CONFOUNDED, SPURIOUS = "composition", "causal", "confounded", "spurious"
LABELS = (COMPOSITION, CAUSAL, CONFOUNDED, SPURIOUS)
# Plan: "composition > causal > confounded > spurious".
PRECEDENCE = {COMPOSITION: 3, CAUSAL: 2, CONFOUNDED: 1, SPURIOUS: 0}

# --- the correct-outcome table (plan, Labels table, column "Correct ladder
# outcome"), as data. "undecided" is the plan's −0.3 cell: defer, or nothing
# decided. A confirm is scored against the label of the ordered pair it asserts
# (see `asserted_label`), so a confirm with the wrong orientation is scored
# against the reverse pair's label.
CORRECT, WRONG, UNDECIDED_OUTCOME = "correct", "wrong", "undecided"
OUTCOME_TABLE: Mapping[str, Mapping[str, str]] = {
    COMPOSITION: {CONFIRM: CORRECT, ASSOCIATE: WRONG, REJECT: WRONG, DEFER: UNDECIDED_OUTCOME, UNDECIDED: UNDECIDED_OUTCOME},
    CAUSAL: {CONFIRM: CORRECT, ASSOCIATE: WRONG, REJECT: WRONG, DEFER: UNDECIDED_OUTCOME, UNDECIDED: UNDECIDED_OUTCOME},
    CONFOUNDED: {CONFIRM: WRONG, ASSOCIATE: CORRECT, REJECT: CORRECT, DEFER: UNDECIDED_OUTCOME, UNDECIDED: UNDECIDED_OUTCOME},
    SPURIOUS: {CONFIRM: WRONG, ASSOCIATE: WRONG, REJECT: CORRECT, DEFER: UNDECIDED_OUTCOME, UNDECIDED: UNDECIDED_OUTCOME},
}
UTILITY_VALUE = {CORRECT: 1.0, WRONG: -1.0, UNDECIDED_OUTCOME: -0.3}


def _check_label(label: str) -> None:
    if label not in PRECEDENCE:
        raise ValueError(f"unknown label {label!r}; expected one of {LABELS}")


def candidate_label(label: str, reverse_label: Optional[str], undirected: bool) -> str:
    """The label of a candidate as a whole.

    A directed candidate is the ordered pair from→to. An undirected candidate
    covers both orders and takes the higher-precedence of the two labels, so a
    pair that is causal in one direction is a causal candidate.
    """
    _check_label(label)
    if not undirected:
        return label
    if reverse_label is None:
        raise ValueError("an undirected candidate needs reverse_label (the label of to→from)")
    _check_label(reverse_label)
    return label if PRECEDENCE[label] >= PRECEDENCE[reverse_label] else reverse_label


def asserted_label(label: str, reverse_label: Optional[str], undirected: bool,
                   end: Optional[str], from_id: str, to_id: str) -> Optional[str]:
    """The label of the ordered pair a confirm asserts.

    Directed: from→to. Undirected: the pair running from ``end`` (the orientation
    argmax, or a ladder confirm's ``from``). Returns None when no end was chosen
    (``unclear``, or missing): such a confirm asserts no relationship and is wrong.
    """
    _check_label(label)
    if not undirected:
        return label
    if end == from_id:
        return label
    if end == to_id:
        if reverse_label is None:
            raise ValueError("an undirected candidate needs reverse_label")
        _check_label(reverse_label)
        return reverse_label
    return None


# --- di-agent decision helpers ---------------------------------------------

def argmax(m: Mapping[str, float]) -> tuple[str, float]:
    """autonomy.argmax: keys sorted, first strict maximum wins, p floored at 0."""
    best, bp = "", -1.0
    for k in sorted(m):
        if m[k] > bp:
            best, bp = k, m[k]
    return best, max(bp, 0.0)


@dataclass(frozen=True)
class CausalProb:
    """P(causal) for one item, with the option-mass bookkeeping."""

    p_causal: float          # P(confirm)/(P(confirm)+P(reject)); 0.5 when undefined
    option_mass: float       # di-agent OptionMass (see module docstring); 1.0 if not applicable
    decision_share: float    # (P(confirm)+P(reject)) / (P(confirm)+P(reject)+P(defer))
    low_mass: bool           # OptionMass below MIN_OPTION_MASS -> counts as a wrong answer
    defined: bool            # False when P(confirm)+P(reject) == 0 -> counts as a wrong answer

    @property
    def valid(self) -> bool:
        return self.defined and not self.low_mass


def p_causal(p_confirm: float, p_reject: float, p_defer: float,
             option_mass: Optional[float] = None,
             orientation_mass: Optional[float] = None) -> CausalProb:
    """Renormalised P(causal) and the option mass, exactly as di-agent defines it.

    Two input modes:

    * ``option_mass is None`` -- the three numbers are the *raw* first-token
      probabilities of the letters (di-agent's ``raw`` slice in
      ``Logprobs.ask``, before normalisation). The mass is their sum, and for an
      undirected candidate ``min(mass, orientation_mass)`` where
      ``orientation_mass`` is the raw letter sum of the orientation question
      (``logprobs.go``: ``math.Min(mass, m)``). A raw sum of 0 is di-agent's
      "put no probability on any option" error and is flagged as low mass.
    * ``option_mass`` given -- the numbers are ``Verdict.Actions`` (already
      normalised) and ``option_mass`` is ``Verdict.OptionMass``, which already
      includes the orientation question. 0 means the backend answers over the
      options by construction: no mass check applies (``choose``:
      ``v.OptionMass > 0 && v.OptionMass < MinOptionMass``).

    The mass is over *all three* options; the defer share is excluded only from
    P(causal), and reported as ``1 - decision_share``.
    """
    for name, v in (("p_confirm", p_confirm), ("p_reject", p_reject), ("p_defer", p_defer)):
        if v is None or not math.isfinite(v) or v < 0:
            raise ValueError(f"{name} must be a finite non-negative number, got {v!r}")
    total = p_confirm + p_reject + p_defer
    if option_mass is None:
        mass = total
        if orientation_mass is not None:
            mass = min(mass, orientation_mass)
        low = mass < MIN_OPTION_MASS  # includes the raw-sum-0 error case
    else:
        if orientation_mass is not None:
            raise ValueError("orientation_mass is only meaningful with raw letter probabilities "
                             "(Verdict.OptionMass already includes the orientation question)")
        mass = option_mass
        low = 0 < mass < MIN_OPTION_MASS
        if mass == 0:
            mass = 1.0  # by construction; reported as 1
    cr = p_confirm + p_reject
    defined = cr > 0
    pc = p_confirm / cr if defined else 0.5
    share = cr / total if total > 0 else 0.0
    return CausalProb(p_causal=pc, option_mass=mass, decision_share=share, low_mass=low, defined=defined)


Orientation = Optional[Mapping[str, float] | str]


def normalise_orientation(orientation: Orientation) -> dict:
    """An orientation is either a distribution ``{from_id: p, to_id: p,
    "unclear": p}`` (an LLM's ``Verdict.Orientation``) or, for a classical model
    whose orientation comes from a separate deterministic classifier, the id of
    the chosen source end as a plain string (equivalent to ``{end: 1.0}``).
    ``None`` -> ``{}`` (no orientation: an undirected confirm is then wrong)."""
    if orientation is None:
        return {}
    if isinstance(orientation, str):
        return {orientation: 1.0}
    return dict(orientation)


@dataclass(frozen=True)
class ForcedChoice:
    confirm: bool            # P(causal) >= 0.5
    end: Optional[str]       # orientation argmax for an undirected confirm
    correct: bool
    y_true: int              # 1 iff the candidate is causal
    y_pred: int              # y_true if correct else 1 - y_true


def forced_choice(prob: CausalProb | float, label: str, reverse_label: Optional[str] = None,
                  undirected: bool = False, orientation: Orientation = None,
                  from_id: str = "from", to_id: str = "to") -> ForcedChoice:
    """The plan's forced binary choice and whether it is correct.

    Truth: positive iff the candidate is causal (``candidate_label``). Choice:
    confirm iff P(causal) >= 0.5. A confirm on an undirected candidate asserts the
    order running from the orientation argmax (di-agent ``argmax`` over
    ``Verdict.Orientation``, keys = the two property ids and ``unclear``; or a
    plain end id, see ``normalise_orientation``) and is
    correct only if that ordered pair is causal; ``unclear``, or no orientation,
    makes it a wrong confirm. A reject is correct iff the candidate is not causal.
    An item whose option mass is below ``MIN_OPTION_MASS``, or whose P(causal) is
    undefined, is wrong whatever it chose.

    ``y_pred`` encodes the item for the binary confusion matrix: an item scored
    wrong lands in the cell opposite its truth (a wrong-orientation confirm on a
    causal pair is a false negative, a low-mass item on a negative is a false
    positive), so every item contributes exactly one cell.
    """
    if not isinstance(prob, CausalProb):
        prob = CausalProb(float(prob), 1.0, 1.0, False, True)
    cand = candidate_label(label, reverse_label, undirected)
    if cand == COMPOSITION:
        raise ValueError("composition candidates are settled by tier 0 and are not scored as a binary choice")
    y_true = int(cand == CAUSAL)
    confirm = prob.p_causal >= 0.5
    end = None
    if not prob.valid:
        correct = False
    elif confirm:
        if undirected:
            end, _ = argmax(normalise_orientation(orientation))
            if end not in (from_id, to_id):
                end = None
        correct = asserted_label(label, reverse_label, undirected, end, from_id, to_id) == CAUSAL
    else:
        correct = y_true == 0
    return ForcedChoice(confirm, end, correct, y_true, y_true if correct else 1 - y_true)


def choose(actions: Mapping[str, float], option_mass: float = 0.0, undirected: bool = False,
           orientation: Optional[Mapping[str, float]] = None, from_id: str = "from", to_id: str = "to",
           thresholds: Mapping[str, float] = DEFAULT_THRESHOLDS) -> tuple[str, Optional[str]]:
    """Python mirror of ``Reviewer.choose``: a verdict -> (action, from).

    Top action if it reaches its threshold; for an undirected confirm, an end must
    also reach the confirm threshold; otherwise undecided.
    """
    top, p = argmax(actions)
    if top == "":
        return UNDECIDED, None
    if 0 < option_mass < MIN_OPTION_MASS:
        return UNDECIDED, None
    if p < thresholds.get(top, math.inf):
        return UNDECIDED, None
    if top == CONFIRM and undirected:
        end, pe = argmax(orientation or {})
        if end not in (from_id, to_id) or pe < thresholds[CONFIRM]:
            return UNDECIDED, None
        return CONFIRM, end
    return top, None


def level_permits(level: str, tier: int, action: str) -> bool:
    """``Level.permits``. ``associate`` is a tier-0 confirm in di-agent."""
    if level not in LEVELS:
        raise ValueError(f"unknown level {level!r}")
    if level == "rules":
        return tier == 0
    if level == "bounded":
        return tier == 0 or action != REJECT
    if level == "full":
        return True
    return False


def effective_action(level: str, tier: int, action: str) -> str:
    """What the ladder actually did: an action the level reserves stays pending,
    i.e. is scored as undecided (it is recorded only as a suggestion)."""
    if action == UNDECIDED:
        return UNDECIDED
    return action if level_permits(level, tier, action) else UNDECIDED


# --- tier 1 ------------------------------------------------------------------

def _f1(tp: int, fp: int, fn: int) -> float:
    d = 2 * tp + fp + fn
    return 2 * tp / d if d else 0.0


def macro_f1(y_true: Sequence[int], y_pred: Sequence[int]) -> float:
    """Unweighted mean of the F1 of class 1 and the F1 of class 0.

    Undefined (NaN) when ``y_true`` holds a single class: the F1 of the absent
    class is then 0 or undefined whatever the model did, so the macro average
    measures the label mix of the draw, not the model. A bootstrap resample that
    happens to contain one class therefore yields NaN, and ``stats.bootstrap``
    drops it and reports the count. A class that is present in ``y_true`` but
    never predicted has F1 = 0 (sklearn's ``zero_division=0``).
    """
    yt, yp = np.asarray(y_true, dtype=int), np.asarray(y_pred, dtype=int)
    if yt.shape != yp.shape or yt.size == 0:
        raise ValueError("y_true and y_pred must be non-empty and the same length")
    if np.unique(yt).size < 2:
        return float("nan")
    tp = int(np.sum((yt == 1) & (yp == 1)))
    tn = int(np.sum((yt == 0) & (yp == 0)))
    fp = int(np.sum((yt == 0) & (yp == 1)))
    fn = int(np.sum((yt == 1) & (yp == 0)))
    return (_f1(tp, fp, fn) + _f1(tn, fn, fp)) / 2


def equal_mass_bins(p: Sequence[float], n_bins: int = 15) -> list[np.ndarray]:
    """Index arrays of up to ``n_bins`` equal-mass bins, tie-preserving.

    Rule (order-invariant): sort the N predicted values, s_1 <= ... <= s_N. The
    bin edges are the empirical quantiles e_k = s_{r_k} with r_k = ceil(k N /
    n_bins), k = 1 .. n_bins-1. Bin b holds the items with e_{b-1} < p <= e_b
    (e_0 = -inf, e_{n_bins} = +inf). An item equal to an edge goes to the lower
    bin, so all items sharing a value always land in the same bin. Bins are
    therefore a function of the multiset of values alone -- permuting the input
    never changes them. With distinct values the bin sizes differ by at most one;
    ties make bins unequal, and coinciding edges leave empty bins, which are
    dropped (all values equal -> one bin). Each returned index array is sorted.
    """
    pa = np.asarray(p, dtype=float)
    if pa.ndim != 1 or pa.size == 0:
        raise ValueError("p must be a non-empty 1-D sequence")
    if n_bins < 1:
        raise ValueError("n_bins must be >= 1")
    n = pa.size
    s = np.sort(pa)
    ranks = np.ceil(np.arange(1, n_bins) * n / n_bins).astype(int)
    edges = s[np.clip(ranks, 1, n) - 1]
    which = np.searchsorted(edges, pa, side="left")  # number of edges strictly below p
    return [b for b in (np.flatnonzero(which == k) for k in range(n_bins)) if b.size]


def ece(p: Sequence[float], y: Sequence[int], n_bins: int = 15) -> float:
    """Expected calibration error with equal-mass, tie-preserving bins
    (``equal_mass_bins``): sum_b (n_b / N) * |mean(y_b) - mean(p_b)|."""
    pa, ya = np.asarray(p, dtype=float), np.asarray(y, dtype=float)
    if pa.shape != ya.shape or pa.size == 0:
        raise ValueError("p and y must be non-empty and the same length")
    n = pa.size
    return float(sum(b.size / n * abs(ya[b].mean() - pa[b].mean()) for b in equal_mass_bins(pa, n_bins)))


def brier(p: Sequence[float], y: Sequence[int]) -> float:
    pa, ya = np.asarray(p, dtype=float), np.asarray(y, dtype=float)
    if pa.shape != ya.shape or pa.size == 0:
        raise ValueError("p and y must be non-empty and the same length")
    return float(np.mean((pa - ya) ** 2))


# --- calibration: temperature scaling and bias-corrected ECE -------------------
# Plan, *Primary metrics*: the Brier score of P(causal) after 2-fold scenario-disjoint
# temperature scaling on validation is H1's calibration criterion; ECE with
# cluster-bootstrap bias correction is reported as secondary.

# Fixed analysis constants. p is clipped to [P_CLIP, 1 - P_CLIP] before the logit, so
# an exact 0 or 1 enters temperature scaling as logit -13.8 or +13.8.
P_CLIP = 1e-6
LOG_T_BOUNDS = (-5.0, 5.0)  # T is searched on log scale: T in [e^-5, e^5]
BOUND_TOL = 1e-3            # an optimum within this of a bound (in log T) is refused


def _logit(p: np.ndarray) -> np.ndarray:
    pc = np.clip(p, P_CLIP, 1 - P_CLIP)
    return np.log(pc) - np.log1p(-pc)


def _check_p(p: Sequence[float]) -> np.ndarray:
    pa = np.asarray(p, dtype=float)
    if pa.ndim != 1 or pa.size == 0:
        raise ValueError("p must be a non-empty 1-D sequence")
    if not np.isfinite(pa).all() or np.any((pa < 0) | (pa > 1)):
        raise ValueError("p must be probabilities in [0, 1]")
    return pa


def _check_py(p: Sequence[float], y: Sequence[int]) -> tuple[np.ndarray, np.ndarray]:
    pa, ya = _check_p(p), np.asarray(y, dtype=float)
    if pa.shape != ya.shape:
        raise ValueError("p and y must be non-empty 1-D sequences of the same length")
    if not np.isin(ya, (0.0, 1.0)).all():
        raise ValueError("y must be 0/1")
    return pa, ya


def apply_temperature(p: Sequence[float], t: float) -> np.ndarray:
    """sigmoid(logit(p) / t), with p clipped to [1e-6, 1 - 1e-6] first. p must be a
    non-empty 1-D sequence of finite probabilities in [0, 1], as for ``fit_temperature``."""
    if not (t > 0 and math.isfinite(t)):
        raise ValueError("temperature must be finite and > 0")
    z = _logit(_check_p(p)) / t
    return 1.0 / (1.0 + np.exp(-z))


def fit_temperature(p: Sequence[float], y: Sequence[int]) -> float:
    """The single temperature T > 0 minimising the mean log-loss of
    sigmoid(logit(p) / T) against ``y``.

    p is clipped to [P_CLIP, 1 - P_CLIP] = [1e-6, 1 - 1e-6] before the logit (a
    fixed analysis constant: exact 0/1 probabilities get logit -13.8/+13.8). The
    search is a bounded scalar minimisation (scipy ``minimize_scalar``, method
    ``bounded``) over log T in [-5, 5], so the result is deterministic. T > 1
    softens overconfident probabilities toward 0.5; T < 1 sharpens underconfident
    ones.

    Raises ``ValueError`` rather than return a meaningless T when: ``y`` holds a
    single class; every clipped p is 0.5 (logit 0, so the loss does not depend on
    T); or the optimum lies within ``BOUND_TOL`` = 1e-3 of either bound in log T,
    which happens when the data are one-class or perfectly separated in effect
    (the loss keeps falling as T -> 0 or T -> inf).

    This function transforms whatever arrays it is given. Decided (D-16): one
    temperature per trained model, i.e. per (configuration, seed) run, for every
    tier-1 model, classical ones (GBT) included: this function fitted on all of
    that run's validation predictions, applied to its test and real predictions
    with ``apply_temperature`` (README, *Calibration*).
    """
    from scipy.optimize import minimize_scalar  # scipy is pinned in requirements.txt

    pa, ya = _check_py(p, y)
    if np.unique(ya).size < 2:
        raise ValueError("fit_temperature: y holds a single class; the temperature is undefined")
    z = _logit(pa)
    if not np.any(z):
        raise ValueError("fit_temperature: every p is 0.5 (logit 0); the loss does not depend on T")

    def nll(log_t: float) -> float:
        s = z / math.exp(log_t)
        # -[y log sigmoid(s) + (1-y) log sigmoid(-s)], numerically stable
        return float(np.mean(ya * np.logaddexp(0.0, -s) + (1 - ya) * np.logaddexp(0.0, s)))

    res = minimize_scalar(nll, bounds=LOG_T_BOUNDS, method="bounded",
                          options={"xatol": 1e-8, "maxiter": 500})
    lo, hi = LOG_T_BOUNDS
    if res.x - lo < BOUND_TOL or hi - res.x < BOUND_TOL:
        raise ValueError(
            f"fit_temperature: temperature at the optimiser bound (log T = {res.x:.4f}, bounds "
            f"{LOG_T_BOUNDS}) (fold is one-class or perfectly separated)")
    return float(math.exp(res.x))


def scenario_folds(scenarios: Sequence[str]) -> dict:
    """Fold (0 or 1) of each distinct scenario id: sorted by ``str(id)``, then
    alternating 0, 1, 0, … — the rule of the pilot that informed the pre-registered
    calibration criterion. Deterministic, scenario-disjoint, and balanced (fold sizes
    differ by at most one scenario), so both folds are non-empty whenever there are
    at least two scenarios."""
    return {s: k % 2 for k, s in enumerate(sorted({str(x) for x in scenarios}))}


@dataclass(frozen=True)
class CrossfitTemperature:
    """Result of ``crossfit_temperature``. ``q[i]`` is item i's probability
    scaled by the temperature fitted on the *other* fold; ``fold[i]`` is its fold;
    ``temperatures[k]`` was fitted on fold k and applied to fold 1 - k."""
    q: np.ndarray
    fold: np.ndarray
    temperatures: tuple[float, float]


def crossfit_temperature(p: Sequence[float], y: Sequence[int],
                         scenario: Sequence[str]) -> CrossfitTemperature:
    """2-fold scenario-disjoint temperature scaling.

    Each scenario goes to fold ``scenario_folds(scenarios)[scenario]``, so all items of a
    scenario share a fold. T_0 is fitted on fold 0 and applied to fold 1; T_1 is
    fitted on fold 1 and applied to fold 0. Every item is therefore rescaled by a
    temperature fitted without its own fold, hence without its own scenario.
    Raises ``ValueError`` when either fold is empty (fewer than two scenarios), or
    when ``fit_temperature`` refuses a fold (one class, all p = 0.5, optimum at a
    bound); the message names the fold.

    Pass validation predictions: the pre-registration fits the scaling "on
    validation". Decided (D-16): this cross-fit gives the reported validation
    Brier only; each run's (configuration, seed; GBT included) test and real
    predictions are rescaled by one temperature refitted on all of its validation
    predictions (``fit_temperature``), not by T_0, T_1 or their mean.
    """
    pa, ya = _check_py(p, y)
    sc = list(scenario)
    if len(sc) != pa.size:
        raise ValueError("scenario must have one entry per item")
    folds = scenario_folds(sc)
    fold = np.fromiter((folds[str(s)] for s in sc), dtype=int, count=pa.size)
    masks = (fold == 0, fold == 1)
    for k, m in enumerate(masks):
        if not m.any():
            raise ValueError(
                f"crossfit_temperature: fold {k} is empty -- {len(folds)} scenario(s); "
                f"2-fold scenario-disjoint scaling needs at least two scenarios")
    temps = []
    for k, m in enumerate(masks):
        try:
            temps.append(fit_temperature(pa[m], ya[m]))
        except ValueError as e:
            raise ValueError(f"crossfit_temperature: fold {k}: {e}") from e
    temps = (temps[0], temps[1])
    q = np.empty_like(pa)
    q[masks[1]] = apply_temperature(pa[masks[1]], temps[0])
    q[masks[0]] = apply_temperature(pa[masks[0]], temps[1])
    return CrossfitTemperature(q=q, fold=fold, temperatures=temps)


@dataclass(frozen=True)
class BiasCorrectedECE:
    """``value`` = ``ece`` - ``bias``, with ``bias`` = mean(bootstrap ECE) - ``ece``."""
    value: float
    ece: float
    bias: float
    n_boot: int


def ece_bias_corrected(p: Sequence[float], y: Sequence[int], cluster: Sequence[str],
                       n_boot: int = 2000, seed: int = 0, n_bins: int = 15) -> BiasCorrectedECE:
    """ECE with cluster-bootstrap bias correction. Pass scenario ids as ``cluster``
    (items of one scenario are not independent).

    Estimator: let E = ``ece(p, y, n_bins)``. Draw ``n_boot`` resamples, each
    taking as many clusters as there are distinct clusters, uniformly with
    replacement (a cluster drawn twice contributes all its items twice), and let
    E*_b be the ECE of resample b, with the bins recomputed on it. The bias
    estimate is mean(E*) - E, and the corrected value is E - (mean(E*) - E) =
    2E - mean(E*). ECE is biased upward because the absolute value of a noisy bin
    gap is positive on average even under perfect calibration; the correction
    removes that bias to first order. It is not clipped and can be slightly
    negative.

    The distinct clusters are sorted (as strings) and drawn with
    ``numpy.random.default_rng(seed)``, so the result depends only on the inputs
    and ``seed``.
    """
    pa, ya = _check_py(p, y)
    cl = [str(c) for c in cluster]
    if len(cl) != pa.size:
        raise ValueError("cluster must have one entry per item")
    if n_boot < 1:
        raise ValueError("n_boot must be >= 1")
    raw = ece(pa, ya, n_bins)
    members: dict[str, list[int]] = {}
    for i, c in enumerate(cl):
        members.setdefault(c, []).append(i)
    groups = [np.asarray(members[c], dtype=int) for c in sorted(members)]
    rng = np.random.default_rng(seed)
    boot = np.empty(n_boot)
    for b in range(n_boot):
        ix = np.concatenate([groups[j] for j in rng.integers(0, len(groups), len(groups))])
        boot[b] = ece(pa[ix], ya[ix], n_bins)
    bias = float(boot.mean() - raw)
    return BiasCorrectedECE(value=raw - bias, ece=raw, bias=bias, n_boot=n_boot)


# --- reweighting ---------------------------------------------------------------
# Metrics under item weights, for headline numbers reweighted to a target stratum mix
# (harness --reweight). With equal weights each equals its unweighted counterpart.

def _weights(w: Sequence[float], n: int) -> np.ndarray:
    wa = np.asarray(w, dtype=float)
    if wa.shape != (n,) or np.any(wa < 0) or not np.isfinite(wa).all() or wa.sum() <= 0:
        raise ValueError("weights must be finite, non-negative, one per item, and not all zero")
    return wa


def weighted_macro_f1(y_true: Sequence[int], y_pred: Sequence[int], w: Sequence[float]) -> float:
    """macro_f1 with every item counted ``w`` times (a weighted confusion matrix).
    NaN when the items of positive weight hold a single class."""
    yt, yp = np.asarray(y_true, dtype=int), np.asarray(y_pred, dtype=int)
    if yt.shape != yp.shape or yt.size == 0:
        raise ValueError("y_true and y_pred must be non-empty and the same length")
    wa = _weights(w, yt.size)
    if np.unique(yt[wa > 0]).size < 2:
        return float("nan")
    tp = float(np.sum(wa * ((yt == 1) & (yp == 1))))
    tn = float(np.sum(wa * ((yt == 0) & (yp == 0))))
    fp = float(np.sum(wa * ((yt == 0) & (yp == 1))))
    fn = float(np.sum(wa * ((yt == 1) & (yp == 0))))
    return (_f1(tp, fp, fn) + _f1(tn, fn, fp)) / 2


def weighted_mean(x: Sequence[float], w: Sequence[float]) -> float:
    xa = np.asarray(x, dtype=float)
    wa = _weights(w, xa.size)
    return float(np.sum(wa * xa) / wa.sum())


def weighted_brier(p: Sequence[float], y: Sequence[int], w: Sequence[float]) -> float:
    pa, ya = np.asarray(p, dtype=float), np.asarray(y, dtype=float)
    if pa.shape != ya.shape or pa.size == 0:
        raise ValueError("p and y must be non-empty and the same length")
    return weighted_mean((pa - ya) ** 2, w)


def stratum_weights(strata: Sequence[str], target: Mapping[str, float]) -> tuple[np.ndarray, dict]:
    """Item weights giving each stratum its ``target`` share of the total.

    ``target`` maps stratum -> non-negative weight, normalised over the strata the
    items hold; a stratum the items hold but ``target`` omits gets weight 0. Each item
    of stratum s weighs target_share(s) / n_s. Returns (weights, report) where the
    report names the shares used, the target strata absent from the items
    (``missing``; their share is spread over the rest by the normalisation) and the
    item strata given no weight (``excluded``)."""
    if not target or any(not isinstance(v, (int, float)) or v < 0 or not math.isfinite(v)
                         for v in target.values()):
        raise ValueError("target stratum weights must be finite non-negative numbers")
    counts: dict = {}
    for s in strata:
        counts[s] = counts.get(s, 0) + 1
    present = {s: float(target[s]) for s in counts if target.get(s, 0) > 0}
    total = sum(present.values())
    if total <= 0:
        raise ValueError(f"no item falls in a stratum of positive target weight (items: {sorted(counts)})")
    share = {s: v / total for s, v in present.items()}
    w = np.array([share.get(s, 0.0) / counts[s] for s in strata], dtype=float)
    report = {"shares": dict(sorted(share.items())),
              "missing": sorted(s for s, v in target.items() if v > 0 and s not in counts),
              "excluded": sorted(s for s in counts if s not in present)}
    return w, report


# --- tier 2 ------------------------------------------------------------------

def grounded_correct(gate_passed: bool, correct: bool) -> bool:
    return bool(gate_passed) and bool(correct)


def explain_correct(answer, truth, tolerance: float = 0.0) -> bool:
    """An Explain answer matches the code-computed answer: |answer - truth| <=
    tolerance for numbers; exact equality for anything else (names, booleans).
    A missing or non-numeric answer to a numeric question is wrong."""
    if isinstance(truth, bool) or not isinstance(truth, (int, float)):
        return answer == truth
    if isinstance(answer, bool) or not isinstance(answer, (int, float)) or not math.isfinite(answer):
        return False
    return abs(float(answer) - float(truth)) <= float(tolerance) + 1e-12


def grounded_correct_rate(gate_passed: Sequence[bool], correct: Sequence[bool]) -> float:
    if len(gate_passed) != len(correct) or not gate_passed:
        raise ValueError("inputs must be non-empty and the same length")
    return float(np.mean([grounded_correct(g, c) for g, c in zip(gate_passed, correct)]))


# --- whole ladder -------------------------------------------------------------

def ladder_outcome(label: str, reverse_label: Optional[str], undirected: bool, action: str,
                   end: Optional[str] = None, from_id: str = "from", to_id: str = "to") -> str:
    """correct / wrong / undecided for one candidate under the correct-outcome
    table. A confirm is judged on the ordered pair it asserts (its ``from`` for an
    undirected candidate); every other action on the candidate's label."""
    if action not in ACTIONS:
        raise ValueError(f"unknown action {action!r}; expected one of {ACTIONS}")
    if action == CONFIRM:
        lab = asserted_label(label, reverse_label, undirected, end, from_id, to_id)
        if lab is None:
            return WRONG  # an undirected confirm with no end asserts nothing correct
        return OUTCOME_TABLE[lab][CONFIRM]
    return OUTCOME_TABLE[candidate_label(label, reverse_label, undirected)][action]


def utility(label: str, reverse_label: Optional[str], undirected: bool, action: str,
            end: Optional[str] = None, from_id: str = "from", to_id: str = "to") -> float:
    return UTILITY_VALUE[ladder_outcome(label, reverse_label, undirected, action, end, from_id, to_id)]


def escalation_rate(tiers_reached: Iterable[int]) -> float:
    """Share of candidates that reached tier 2."""
    t = list(tiers_reached)
    if not t:
        raise ValueError("no candidates")
    return sum(1 for x in t if x >= 2) / len(t)
