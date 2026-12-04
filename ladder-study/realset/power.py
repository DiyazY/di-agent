"""Clustered power simulation for H1 on the real held-out set (plan Task 0.10).

H1 is refuted when the lower bound of dF1 = macro-F1(LLM) - macro-F1(GBT) on the real
set's H1 population (tier-1 items in the structural strata ``labels.H1_STRATA``) exceeds
the margin 0.03. Intervals come from a clustered bootstrap: sessions resampled, then
clusters within session (``eval/stats.py``: ``ClusteredDesign``, ``bootstrap``). This
script estimates the probability of that refutation when the true dF1 is 0.08, for a
number of sessions run from ``sessions.json`` in order, at two levels:

* ``two_sided``: the plan's lower 95% bound (2.5% quantile);
* ``holm1``: Holm's first step over the five primary tests, two-sided (alpha 0.05/5 =
  0.01 two-sided: the 0.5% quantile). The session count is chosen on this one.

Generative model (all effects on the logit of "the classifier is right"):

    eta_k = mu_k + a_role + u_session + v_cluster + e_item  +/-  (b_role + du + dv) / 2

* ``a_role``/``b_role``: one shared and one classifier-specific effect per role (a fixed
  design factor), drawn once per *design draw*; the true dF1 is calibrated conditional on
  them; power is averaged over ``design_draws`` (>= 32) draws and reported with a Monte
  Carlo interval from the spread of the per-draw powers.
* ``u``/``du`` per session; ``v``/``dv`` per cluster (a configuration, or a wave's cross
  cluster of pod <-> pod pairs across configurations).
* ``e_item`` shared by both classifiers; the ``+/-`` terms (variance ``f`` x the shared
  one) are the classifier-by-cluster interaction that widens the dF1 interval. ``f`` is an
  assumption: no classifier may be run on testbed data before the freeze.

Per cluster the number of H1 items is Poisson(lambda_role), or negative binomial with
dispersion ``disp`` (zero items allowed: no forced item per configuration), each positive
with probability pi_role. The roles and their counts per session are read from
``sessions.json`` (``Design.from_sessions``). lambda, pi and disp are assumptions until the
rehearsal (``refit`` replaces them with the measured counts).

Subcommands::

    python power.py grid      --out-dir <dir> [--sessions 24,30,36,39,42,45] [--params base,...]
    python power.py nsessions --out-dir <dir> [--yields <labels.py yields json>]
    python power.py refit     --yields <rehearsal yields json> --out-dir <dir>   # = nsessions with the refit
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, replace
from typing import Optional

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "eval"))
sys.path.insert(0, HERE)

import stats as ST  # noqa: E402  (ladder-study/eval/stats.py, imported, not copied)

MARGIN = 0.03
SESSIONS_JSON = os.path.join(HERE, "sessions.json")

# role: (lambda = expected H1 tier-1 items per cluster, pi = share causal)
# Assumed design values (schedule.md §6), to be replaced by the rehearsal refit.
# "cross" is a wave's cluster of pod <-> pod pairs across configurations. writeback: its
# kept cache -> the page-cache dimension is causal, -> disk writes confounded (review M4).
ROLES = {
    "cycler": (1.5, 1.0), "hog": (3.0, 0.75), "io-wave": (2.0, 1.0), "io-read": (1.5, 1.0),
    "mem-wave": (2.0, 1.0), "squeeze": (2.0, 1.0), "writeback": (2.5, 0.35), "noise": (0.3, 0.0),
    "twins": (7.0, 0.4), "clock-group": (10.0, 0.25), "beat-pair": (2.5, 0.6),
    "host-clock": (2.0, 0.5), "contention": (7.0, 0.65), "cross": (1.5, 0.05),
}
DISP = 0.0   # negative-binomial dispersion of the counts (0: Poisson)


@dataclass
class Params:
    delta: float = 0.08          # true dF1 (A - B)
    f1_ref: float = 0.80         # population macro-F1 of the reference (GBT)
    var_role: float = 1.5        # shared role variance (logit scale)
    var_session: float = 0.15
    var_setting: float = 0.75
    var_item: float = 1.0
    f: float = 0.5               # classifier-specific share of each clustered variance
    design_draws: int = 32       # role-effect draws power is averaged over

    def label(self) -> str:
        return f"f={self.f},role={self.var_role},set={self.var_setting},ses={self.var_session}"


def presets() -> dict:
    """Named variance scenarios bracketing ``base`` (no classifier output exists to estimate f)."""
    b = Params()
    weak = replace(b, var_role=0.5, var_setting=0.25, var_session=0.05, f=0.25)
    return {
        "base": b,
        "f0.25": replace(b, f=0.25),
        "f1.0": replace(b, f=1.0),
        "strong": replace(b, var_role=3.0, var_setting=1.5),
        "weak": weak,
        "none": replace(b, var_role=0.0, var_setting=0.0, var_session=0.0, f=0.0, design_draws=1),
    }


@dataclass
class Design:
    sessions: int
    per_session: int = 12
    rows: Optional[list] = None   # [[(role, cluster id)]] per session; None: synthetic rotation

    @classmethod
    def from_sessions(cls, n: int, path: str = SESSIONS_JSON, key: str = "sessions") -> "Design":
        """The first n sessions of sessions.json: one cluster per configuration, plus one
        cross cluster per wave."""
        from sessions import load_plans   # the file, or the same schedule rebuilt from the seed
        plans = load_plans(path)[key]
        if n > len(plans):
            raise ValueError(f"{path} has {len(plans)} sessions, not {n}")
        rows = []
        for s in plans[:n]:
            row = [(c["role"], c["config"]) for c in s["configs"]]
            row += [("cross", f"{s['session']}-w{w}-x") for w in sorted({c["wave"] for c in s["configs"]})]
            rows.append(row)
        return cls(n, len(plans[0]["configs"]), rows)

    def schedule(self) -> list:
        if self.rows is not None:
            return self.rows
        roles = sorted(ROLES)
        return [[(roles[(s * self.per_session + j) % len(roles)], f"s{s}c{j}")
                 for j in range(self.per_session)] for s in range(self.sessions)]


# --- macro-F1 -------------------------------------------------------------------

def macro_f1_counts(tp, fp, fn, tn):
    """Macro-F1 from confusion counts (scalars or arrays); NaN when a class is absent."""
    tp, fp, fn, tn = (np.asarray(x, dtype=float) for x in (tp, fp, fn, tn))
    pos, neg = tp + fn, tn + fp
    with np.errstate(invalid="ignore", divide="ignore"):
        f1p = np.where(2 * tp + fp + fn > 0, 2 * tp / (2 * tp + fp + fn), 0.0)
        f1n = np.where(2 * tn + fn + fp > 0, 2 * tn / (2 * tn + fn + fp), 0.0)
        out = (f1p + f1n) / 2
    return np.where((pos > 0) & (neg > 0), out, np.nan)


def macro_f1(y: np.ndarray, p: np.ndarray) -> float:
    """Vectorised equivalent of eval/metrics.macro_f1 (the unittest checks it)."""
    y = np.asarray(y, dtype=bool)
    p = np.asarray(p, dtype=bool)
    tp = np.count_nonzero(y & p)
    fn = np.count_nonzero(y & ~p)
    fp = np.count_nonzero(~y & p)
    tn = y.size - tp - fn - fp
    return float(macro_f1_counts(tp, fp, fn, tn))


# --- calibration ------------------------------------------------------------------

_GH_X, _GH_W = np.polynomial.hermite.hermgauss(64)


def _expit(x):
    return 1.0 / (1.0 + np.exp(-x))


def _p_right(mu: float, var: float) -> float:
    return float(np.sum(_GH_W * _expit(mu + math.sqrt(2 * var) * _GH_X)) / math.sqrt(math.pi))


def population_f1(mu: float, sign: int, role_eff: dict, weights: dict, p: Params, roles=None) -> float:
    roles = roles or ROLES
    var = p.var_session + p.var_setting + p.var_item + p.f * (p.var_session + p.var_setting) / 4
    tp = fp = fn = tn = 0.0
    for r, w in weights.items():
        lam, pi = roles[r]
        a, b = role_eff[r]
        q = _p_right(mu + a + sign * b / 2, var)
        pos, neg = w * lam * pi, w * lam * (1 - pi)
        tp += q * pos
        fn += (1 - q) * pos
        tn += q * neg
        fp += (1 - q) * neg
    return float(macro_f1_counts(tp, fp, fn, tn))


def solve_mu(target: float, sign: int, role_eff: dict, weights: dict, p: Params, roles=None) -> float:
    lo, hi = -15.0, 15.0
    for _ in range(80):
        mid = (lo + hi) / 2
        if population_f1(mid, sign, role_eff, weights, p, roles) < target:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def draw_roles(rng: np.random.Generator, p: Params, roles=None) -> dict:
    return {r: (rng.normal(0, math.sqrt(p.var_role)), rng.normal(0, math.sqrt(p.f * p.var_role)))
            for r in sorted(roles or ROLES)}


def role_weights(design: Design) -> dict:
    w: dict = {}
    for row in design.schedule():
        for r, _ in row:
            w[r] = w.get(r, 0) + 1
    return w


# --- one simulated real set ---------------------------------------------------------

@dataclass
class SimSet:
    y: np.ndarray
    pred_a: np.ndarray
    pred_b: np.ndarray
    session: np.ndarray
    config: np.ndarray


def _count(rng, lam: float, disp: float) -> int:
    if lam <= 0:
        return 0
    if disp > 0:
        lam = rng.gamma(1.0 / disp, lam * disp)
    return int(rng.poisson(lam))


def simulate(rng: np.random.Generator, design: Design, p: Params, role_eff: dict,
             mu_a: float, mu_b: float, roles=None, disp: float = None) -> SimSet:
    roles = roles or ROLES
    disp = DISP if disp is None else disp
    ys, pa, pb, ss, cc = [], [], [], [], []
    for s, row in enumerate(design.schedule()):
        u, du = rng.normal(0, math.sqrt(p.var_session)), rng.normal(0, math.sqrt(p.f * p.var_session))
        for role, cid in row:
            v, dv = rng.normal(0, math.sqrt(p.var_setting)), rng.normal(0, math.sqrt(p.f * p.var_setting))
            lam, pi = roles[role]
            m = _count(rng, lam, disp)
            if m == 0:
                continue
            a, b = role_eff[role]
            y = rng.random(m) < pi
            e = rng.normal(0, math.sqrt(p.var_item), m)
            base = a + u + v + e
            d = (b + du + dv) / 2
            right_a = rng.random(m) < _expit(mu_a + base + d)
            right_b = rng.random(m) < _expit(mu_b + base - d)
            ys.append(y)
            pa.append(np.where(right_a, y, ~y))
            pb.append(np.where(right_b, y, ~y))
            ss.append(np.full(m, s))
            cc.append(np.full(m, cid, dtype=object))
    return SimSet(np.concatenate(ys), np.concatenate(pa), np.concatenate(pb),
                  np.concatenate(ss), np.concatenate(cc))


def delta_statistic(sim: SimSet):
    y, a, b = sim.y, sim.pred_a, sim.pred_b

    def stat(idx: np.ndarray) -> float:
        return macro_f1(y[idx], a[idx]) - macro_f1(y[idx], b[idx])

    return stat


@dataclass
class TestResult:
    observed: float
    two_sided_low: float     # 2.5% quantile: the plan's "lower 95% CI bound"
    holm1_low: float         # 0.5% quantile: Holm's first step (0.05/5), two-sided
    n_items: int
    n_positive: int
    n_nan: int


def run_test(sim: SimSet, n_resamples: int, seed: int) -> TestResult:
    design = ST.ClusteredDesign(sim.session, sim.config)
    res = ST.bootstrap(delta_statistic(sim), design, n_resamples=n_resamples, seed=seed,
                       max_nan_fraction=0.05)
    return TestResult(res.observed, res.lower_bound(0.975), res.lower_bound(0.995),
                      int(sim.y.size), int(sim.y.sum()), res.n_nan_dropped)


# --- one cell: power with a Monte Carlo interval -----------------------------------------

def _mc(per_draw: list) -> tuple:
    """Mean of per-draw powers and a 95% Monte Carlo interval from their spread (it carries
    both the within-draw binomial error and the between-draw variation of the design)."""
    x = np.asarray(per_draw, dtype=float)
    m = float(x.mean())
    se = float(x.std(ddof=1) / math.sqrt(len(x))) if len(x) > 1 else float("nan")
    return m, max(0.0, m - 1.96 * se), min(1.0, m + 1.96 * se)


def _cell(args) -> dict:
    design, p, reps_per_draw, n_resamples, seed, roles, disp = args
    roles = roles or ROLES
    t0 = time.time()
    weights = role_weights(design)
    per = {"two_sided": [], "holm1": []}
    items, pos, obs, failed = [], [], [], 0
    for d in range(p.design_draws):
        rng_d = np.random.default_rng([seed, 7919, d])
        role_eff = draw_roles(rng_d, p, roles)
        mu_b = solve_mu(p.f1_ref, -1, role_eff, weights, p, roles)
        mu_a = solve_mu(p.f1_ref + p.delta, +1, role_eff, weights, p, roles)
        hits = {"two_sided": 0, "holm1": 0}
        for r in range(reps_per_draw):
            rng = np.random.default_rng([seed, d, r])
            sim = simulate(rng, design, p, role_eff, mu_a, mu_b, roles, disp)
            try:
                t = run_test(sim, n_resamples, seed=int(rng.integers(2**31)))
            except ValueError:
                failed += 1   # too many single-class resamples: no refutation
                continue
            hits["two_sided"] += t.two_sided_low > MARGIN
            hits["holm1"] += t.holm1_low > MARGIN
            items.append(t.n_items)
            pos.append(t.n_positive / t.n_items)
            obs.append(t.observed)
        for k in per:
            per[k].append(hits[k] / reps_per_draw)
    out = {"sessions": design.sessions, "clusters": sum(len(r) for r in design.schedule()),
           "delta": p.delta, "params": p.label(), "design_draws": p.design_draws,
           "reps": p.design_draws * reps_per_draw, "resamples": n_resamples, "failed": failed,
           "items_mean": float(np.mean(items)) if items else float("nan"),
           "pos_share": float(np.mean(pos)) if pos else float("nan"),
           "observed_mean": float(np.mean(obs)) if obs else float("nan"),
           "seconds": round(time.time() - t0, 1)}
    for k, v in per.items():
        m, lo, hi = _mc(v)
        out[f"power_{k}"], out[f"power_{k}_lo"], out[f"power_{k}_hi"] = m, lo, hi
    return out


def grid(designs, params_list, reps_per_draw, n_resamples, workers, seed=20261130, roles=None, disp=None):
    disp = DISP if disp is None else disp
    jobs = [(d, p, reps_per_draw, n_resamples, seed + i, roles, disp)
            for i, (d, p) in enumerate((d, p) for p in params_list for d in designs)]
    if workers <= 1:
        return [_cell(j) for j in jobs]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        return list(ex.map(_cell, jobs))


# --- refit from rehearsal counts ---------------------------------------------------------

def refit(yield_rows: list, prior: dict = None, kappa: float = 1.0) -> tuple[dict, float, dict]:
    """lambda, pi per role from ``labels.py yields`` rows (one per cluster, zeros included),
    shrunk toward the prior by ``kappa`` pseudo-clusters (a role seen in two clusters is
    not trusted alone); pooled negative-binomial dispersion by moments. Returns (roles,
    disp, per-role counts)."""
    prior = prior or ROLES
    by: dict = {}
    for r in yield_rows:
        by.setdefault(r["role"], []).append((int(r["items"]), int(r["positive"])))
    roles, counts = dict(prior), {}
    num = den = 0.0
    for role, rows in by.items():
        if role not in prior:
            raise ValueError(f"unknown role {role} in the yields")
        n = np.array([a for a, _ in rows], float)
        k = np.array([b for _, b in rows], float)
        lam0, pi0 = prior[role]
        lam = (n.sum() + kappa * lam0) / (len(n) + kappa)
        pi = (k.sum() + kappa * lam0 * pi0) / (n.sum() + kappa * lam0) if n.sum() + lam0 > 0 else pi0
        roles[role] = (float(lam), float(pi))
        counts[role] = {"clusters": len(n), "items": int(n.sum()), "positive": int(k.sum())}
        num += float(np.sum((n - n.mean()) ** 2 - n.mean()))
        den += float(len(n) * n.mean() ** 2)
    disp = max(0.0, num / den) if den > 0 else 0.0
    return roles, disp, counts


def nsessions(out_dir, candidates, params, reps_per_draw, n_resamples, workers, roles=None, disp=None,
              path=SESSIONS_JSON, target=0.80):
    designs = [Design.from_sessions(n, path) for n in candidates]
    rows = grid(designs, [params], reps_per_draw, n_resamples, workers, roles=roles, disp=disp)
    need = {}
    for k in ("two_sided", "holm1"):
        ok = [r["sessions"] for r in rows if r[f"power_{k}"] >= target]
        safe = [r["sessions"] for r in rows if r[f"power_{k}_lo"] >= target]
        need[k] = {"sessions_for_80": min(ok) if ok else None,
                   "sessions_for_80_mc_lower": min(safe) if safe else None}
    return rows, need


# --- CLI ---------------------------------------------------------------------------------

def _table(rows: list[dict]) -> str:
    head = ("| sessions | clusters | H1 items (mean) | positives | power two-sided 95% [MC 95%] | "
            "power Holm step 1, two-sided [MC 95%] |")
    lines = [head, "|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['sessions']} | {r['clusters']} | {r['items_mean']:.0f} | {r['pos_share']:.2f} | "
                     f"{r['power_two_sided']:.2f} [{r['power_two_sided_lo']:.2f}, {r['power_two_sided_hi']:.2f}] | "
                     f"{r['power_holm1']:.2f} [{r['power_holm1_lo']:.2f}, {r['power_holm1_hi']:.2f}] |")
    return "\n".join(lines)


def _write(out_dir, tag, payload, rows):
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, f"power_{tag}.json"), "w") as fh:
        json.dump(payload, fh, indent=2)
    with open(os.path.join(out_dir, f"power_{tag}.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--out-dir", required=True)
    common.add_argument("--reps-per-draw", type=int, default=12)
    common.add_argument("--design-draws", type=int, default=32)
    common.add_argument("--resamples", type=int, default=2000)
    common.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    common.add_argument("--sessions-json", default=SESSIONS_JSON)
    common.add_argument("--tag", default="")
    g = sub.add_parser("grid", parents=[common])
    g.add_argument("--sessions", default="24,30,36,39,42,45")
    g.add_argument("--params", default="base", help="presets: " + ",".join(presets()))
    g.add_argument("--delta", type=float, default=None)
    n = sub.add_parser("nsessions", parents=[common])
    n.add_argument("--candidates", default="24,27,30,33,36,39,42,45")
    n.add_argument("--params", default="base")
    n.add_argument("--yields", help="labels.py yields JSON: refit lambda/pi/dispersion first")
    r = sub.add_parser("refit", parents=[common])
    r.add_argument("--yields", required=True, help="labels.py yields JSON from the rehearsal")
    r.add_argument("--candidates", default="24,27,30,33,36,39,42,45")
    r.add_argument("--params", default="base")
    a = ap.parse_args(argv)
    if a.design_draws < 32:
        raise SystemExit("--design-draws must be >= 32")

    roles, disp, counts = None, None, None
    if getattr(a, "yields", None):
        with open(a.yields) as fh:
            roles, disp, counts = refit(json.load(fh))
    t0 = time.time()
    if a.cmd == "grid":
        sess = [int(x) for x in a.sessions.split(",")]
        plist = [replace(presets()[x], design_draws=a.design_draws) for x in a.params.split(",")]
        if a.delta is not None:
            plist = [replace(p, delta=a.delta) for p in plist]
        designs = [Design.from_sessions(s, a.sessions_json) for s in sess]
        rows = grid(designs, plist, a.reps_per_draw, a.resamples, a.workers)
        md = []
        for p in plist:
            md += [f"\n### {p.label()}, true dF1 = {p.delta}\n", _table([x for x in rows if x["params"] == p.label()])]
        payload = {"meta": {"roles": ROLES, "disp": DISP, "margin": MARGIN, "seconds": round(time.time() - t0)},
                   "grid": rows}
        _write(a.out_dir, f"grid{a.tag}", payload, rows)
        with open(os.path.join(a.out_dir, f"power_grid{a.tag}.md"), "w") as fh:
            fh.write("\n".join(md) + "\n")
        print("\n".join(md))
        return 0
    cand = [int(x) for x in a.candidates.split(",")]
    p = replace(presets()[a.params], design_draws=a.design_draws)
    rows, need = nsessions(a.out_dir, cand, p, a.reps_per_draw, a.resamples, a.workers, roles, disp,
                           a.sessions_json)
    payload = {"meta": {"roles": roles or ROLES, "disp": DISP if disp is None else disp, "refit_counts": counts,
                        "params": asdict(p), "seconds": round(time.time() - t0)},
               "grid": rows, "sessions_needed": need}
    _write(a.out_dir, f"{a.cmd}{a.tag}", payload, rows)
    print(_table(rows))
    print(json.dumps({"sessions_needed": need, "roles": roles or ROLES,
                      "disp": DISP if disp is None else disp}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
