#!/usr/bin/env python3
"""Scenario-family generator for the review-ladder study (Task 0.6).

Writes scripted-scenario JSON files in the format of
semantic-map/go/internal/scripted/scenario.go, one parameterised template per
family. Ground-truth labels are NOT written here: they are derived later from the
coupling graph in each file (scripted.Labels), so `expect` stays minimal.

Names are realistic and role-consistent: every subject metric and node property is
a MetricType from semantic-map/go/pkg/types (plus cpu_idle_ratio and
memory_available_ratio, which the catalogue lacks), and a node property computes
what its name says (node cpu_utilization is the pods' CPU summed,
cpu_pressure_ratio rises with node CPU load, memory_available_ratio falls as pods
use more). See README.md for the coupling catalogue.

Stdlib only. Deterministic: a (family, seed) pair always produces the same file.

    python3 ladder-study/gen/families.py --family all --count 10 --seed 1000 \
        --out ladder-study/data/scenarios [--anonymise]
"""

import argparse
import copy
import hashlib
import json
import math
import os
import random
import sys

FAMILIES = ["linear", "saturation", "confounded", "decoupled", "churn", "twin", "lagged"]
HELD_OUT = ["saturation", "twin"]

# ---------------------------------------------------------------- catalogue
# Subject (pod) metrics, each a share of the node's capacity on [0, 1] (unit
# "fraction", the scripted collector's default), as pkg/types declares them:
# cpu_utilization and memory_utilization of the node, block_io_util of its disk
# bandwidth, network_rx/tx_bps of link capacity. `lo`/`span` draw a pod's schedule
# (min, max - min); `base` is the node total's own floor (system daemons, the kernel,
# page cache), which no pod accounts for.
POD_METRICS = {
    "cpu_utilization":    {"lo": (0.01, 0.06), "span": (0.08, 0.30), "base": (0.03, 0.10)},
    "memory_utilization": {"lo": (0.03, 0.10), "span": (0.05, 0.20), "base": (0.15, 0.30)},
    "block_io_util":      {"lo": (0.00, 0.04), "span": (0.10, 0.35), "base": (0.01, 0.04)},
    "network_rx_bps":     {"lo": (0.01, 0.04), "span": (0.08, 0.30), "base": (0.005, 0.03)},
    "network_tx_bps":     {"lo": (0.01, 0.04), "span": (0.08, 0.30), "base": (0.005, 0.03)},
}
CHANNELS = list(POD_METRICS)
HIDDEN_ON_POD_P = 0.4   # per draw (two draws): hidden load on a pod's exact schedule

# Pod -> pod contention (decision 2026-11-30: contention between pods is causal). A
# CPU-heavy pod (the hog) takes cycles a co-located pod (the victim) needs. Crowding
# does not raise CFS throttling (throttling is a pod running into its own quota); it
# makes the victim wait on the run queue and lose CPU share. So a victim carries, as
# coupled properties computed from one driver, the two signals the real testbed labels
# (realset/labels.py: the victim's `.cont` and `.cpu`):
#   cpu_contention_ratio  (pkg/types CPUContentionRatio, per pod, [0, 1]): a logistic
#                         of the driver with its knee at the oversubscription point (at
#                         or past the top of the driver's range: convex, rising faster
#                         as the driver nears it)
#   cpu_utilization       its CPU share: a steady demand b less what the driver
#                         displaces, b + gain * driver with gain = -f * b / (driver's
#                         peak), capped at -VICTIM_MAX_GAIN (place_shares), so the share
#                         falls linearly as the driver rises (the contention logistic is
#                         placed near-linear too) and is b while the driver is absent
# A victim is always a pod of its own (a steady workload, as the testbed's victim), and
# both properties carry one mechanism tag:
#   contention     the driver is an emitted pod's cpu_utilization (causal pod -> pod)
#   hidden_exact   the driver is hidden load (CPU no collector attributes: host work, a
#                  tenant outside the pods' view) on a CPU pod's period and phase: it
#                  looks like contention with that pod, but is confounded
#   hidden_other   hidden load on a period near a CPU pod's (spurious)
# All three go through the same placement, so neither property's level says which it
# is (check_level_parity). cpu_throttle_ratio is not modelled: it would arise from a
# pod's own limit (own demand -> own throttling, a same-subject pair that is always
# causal), which no family has.
VICTIM_METRIC = "cpu_contention_ratio"
HOG_METRIC = "cpu_utilization"
VICTIM_PROPS = (HOG_METRIC, VICTIM_METRIC)   # what a victim carries, both coupled
CONTENTION_P = 0.5      # per scenario: one hog with a victim; independently, one decoy
SECOND_VICTIM_P = 0.25  # the hog has a second victim
DECOY_EXACT_P = 0.5     # a decoy's hidden load runs a CPU pod's period and phase
VICTIM_DEMAND = (0.10, 0.30)   # a victim's steady CPU demand b (share of the node)
VICTIM_DISPLACED = (0.3, 0.7)  # f: the share of b the driver displaces at its peak
VICTIM_MIN_DROP = 0.04         # the victim's share must fall at least this much
VICTIM_MAX_GAIN = 0.8          # it loses at most this share of what its driver gains
HIDDEN_WORDS = ["backup", "scrub", "tenant", "uplink", "peer", "neighbour", "kthread"]

# How the node reports each channel. A node reports a channel's load either as the
# total of the pods' metric (the same name, so composition), or as what is left
# (free / idle, falling as pods use more: a sum with gain -1), never both, since two
# plain sums of one metric would be one signal twice. Block I/O may go unreported:
# a derived property then reads the pods' sum directly.
#   channel metric: [(node property, gain, probability)]
REPORTS = {
    "cpu_utilization":    [("cpu_utilization", 1, 0.75), ("cpu_idle_ratio", -1, 0.25)],
    "memory_utilization": [("memory_utilization", 1, 0.6), ("memory_available_ratio", -1, 0.4)],
    "block_io_util":      [("block_io_util", 1, 0.6), (None, 1, 0.4)],
    "network_rx_bps":     [("network_rx_bps", 1, 1.0)],
}
# The floor of a free / idle property (its value with no pods).
FREE_BASE = {"cpu_idle_ratio": (0.85, 0.95), "memory_available_ratio": (0.7, 0.85)}

# Node properties derived from a channel through a logistic (rising with load; a
# signal reported as free / idle is read with gain -1), with what can physically
# drive each and how often. "ext" is a hidden driver: load the node feels that no
# collector attributes (a host backup job or another tenant on shared storage,
# congestion on the path to a peer, a flaky link, a noisy neighbour VM). A scenario
# picks one driver per derived property among those it has, so the same name pair
# is causal in one scenario and not in another, as on real machines:
#   cpu_pressure_ratio     the node's CPU load; or contention from outside the pods
#                          (a noisy neighbour VM, host work). Receive processing
#                          (softirq) under heavy network receive is not offered: it
#                          would also show in the node's CPU total, which sums the
#                          pods' cpu_utilization only, so the physics would disagree
#   memory_pressure_ratio  the node's memory; buffered writes churning the page
#                          cache (the testbed's mem-squeeze: block I/O through a
#                          small memory limit); or reclaim forced by memory no pod
#                          accounts for (host page cache filled by a backup)
#   io_pressure_ratio      disk saturation; reclaim and refault I/O as memory fills;
#                          or I/O the node does not attribute
#   network_latency_ms     queueing on the link; CPU-bound packet processing; or the path
#   network_loss_ratio     drops at the receive queue, or a flaky link
#   cpu_steal_ratio        a noisy neighbour (hidden), or nothing
DERIVED = {
    "cpu_pressure_ratio":    [("cpu_utilization", 0.5), ("ext", 0.25)],
    "memory_pressure_ratio": [("memory_utilization", 0.5), ("block_io_util", 0.3), ("ext", 0.2)],
    "io_pressure_ratio":     [("block_io_util", 0.4), ("memory_utilization", 0.3), ("ext", 0.3)],
    "network_latency_ms":    [("network_rx_bps", 0.4), ("cpu_utilization", 0.3), ("ext", 0.3)],
    "network_loss_ratio":    [("network_rx_bps", 0.6), ("ext", 0.4)],
    "cpu_steal_ratio":       [("ext", 1.0)],
}


def drivers(name):
    """The channels and "ext" that can drive a derived property."""
    return [m for m, _ in DERIVED[name]]


# Enrichment parameters (CLI: --hidden-exact-p, --ext-weight, --derived-weights), per
# family; each scenario records the values it was drawn with in its `generator` block.
#   hidden_exact_p   chance, per draw (two draws per scenario), of a derived property
#                    on hidden load with a pod's period and phase (_hidden_on_pod)
#   ext_weight       multiplies the weight of "ext" (hidden load) in DERIVED
#   derived_weights  the DERIVED table: what drives each derived property, how often;
#                    every pod channel but the first is an alternative driver
#   contention_p     chance per scenario of pod -> pod contention (a hog and one or two
#                    victims); the same chance, independently, of a decoy victim of
#                    hidden load (Builder.contention)
FAMILY_PARAMS = {
    "linear":     {"hidden_exact_p": HIDDEN_ON_POD_P, "ext_weight": 1.0, "contention_p": CONTENTION_P},
    "saturation": {"hidden_exact_p": HIDDEN_ON_POD_P, "ext_weight": 1.0, "contention_p": CONTENTION_P},
    "confounded": {"hidden_exact_p": 0.3, "ext_weight": 1.0, "contention_p": CONTENTION_P},
    "decoupled":  {"hidden_exact_p": HIDDEN_ON_POD_P, "ext_weight": 6.0, "contention_p": CONTENTION_P},
    "churn":      {"hidden_exact_p": HIDDEN_ON_POD_P, "ext_weight": 1.0, "contention_p": CONTENTION_P},
    "twin":       {"hidden_exact_p": HIDDEN_ON_POD_P, "ext_weight": 1.0, "contention_p": CONTENTION_P},
    "lagged":     {"hidden_exact_p": 0.3, "ext_weight": 1.0, "contention_p": CONTENTION_P},
}


def derived_table(weights):
    """{name: [(driver, weight)]} as DERIVED, with `weights` ({name: {driver: weight}})
    replacing the listed entries. A weight of 0 removes a driver; a driver a property
    cannot have (not in DERIVED) is refused."""
    table = {n: list(opts) for n, opts in DERIVED.items()}
    for name, over in (weights or {}).items():
        if name not in table:
            raise ValueError("derived weights: unknown property %r" % name)
        known = dict(table[name])
        for m, w in over.items():
            if m not in known:
                raise ValueError("derived weights: %s cannot be driven by %r (have %s)"
                                 % (name, m, ", ".join(known)))
            if w < 0:
                raise ValueError("derived weights: negative weight for %s/%s" % (name, m))
            known[m] = float(w)
        table[name] = [(m, known[m]) for m, _ in table[name] if known[m] > 0]
    return table


def family_params(family, hidden_exact_p=None, ext_weight=None, derived_weights=None, contention_p=None):
    """The effective enrichment parameters: the family's defaults, overridden."""
    p = dict(FAMILY_PARAMS[family])
    if contention_p is not None:
        if not 0 <= contention_p <= 1:
            raise ValueError("contention_p must be in [0, 1]")
        p["contention_p"] = float(contention_p)
    if hidden_exact_p is not None:
        if not 0 <= hidden_exact_p <= 1:
            raise ValueError("hidden_exact_p must be in [0, 1]")
        p["hidden_exact_p"] = float(hidden_exact_p)
    if ext_weight is not None:
        if ext_weight < 0:
            raise ValueError("ext_weight must not be negative")
        p["ext_weight"] = float(ext_weight)
    table = derived_table(derived_weights)
    p["derived_weights"] = {n: {m: w for m, w in opts} for n, opts in table.items()}
    return p


# Mechanism tags, one per node property, written into the scenario's node couplings as
# `mechanism` (scripted.Coupling.Mechanism). They are ground-truth metadata for
# stratified evaluation (labelgen's `stratum`), never model input.
#   total            sum of a pod metric (gain +1): the node's total of that metric
#   free_idle        sum with gain -1: what is left (cpu_idle_ratio, memory_available_ratio)
#   pod_obvious      logistic of the property's first (most usual) channel in DERIVED
#   pod_alternative  logistic of another pod channel (memory pressure from block I/O)
#   hidden_exact     logistic of hidden load on a pod's period and phase
#   hidden_other     logistic of hidden load on a schedule of its own
#   undriven         nothing drives it (coupling none)
MECHANISMS = ("total", "free_idle", "pod_obvious", "pod_alternative", "hidden_exact",
              "hidden_other", "undriven")
# Mechanism tags of coupled subject properties (a victim's two properties, see
# VICTIM_METRIC), written as the property's `mechanism` (scripted.PropertySpec.Mechanism).
SUBJECT_MECHANISMS = ("contention", "hidden_exact", "hidden_other")


# Exogenous schedules: a hidden subject's property ext_<name>, read (base + its sum)
# by the logistic of the node property <name> it drives (Builder.hidden_logistic).
# `lo`/`span` as for pods; `base` the logistic's input floor.
EXT = {"lo": (0.0, 0.04), "span": (0.08, 0.30), "base": (0.005, 0.04)}

# Neutral subject names: a subject ID must not reveal its role to a model under test.
NAME_WORDS = ["api", "web", "db", "cache", "batch", "etl", "auth", "queue", "search",
              "report", "ingest", "media", "proxy", "sched", "store", "index"]

# Periods (seconds). Every property outside the family's shared-driver group gets a
# period no other property has, so no two of them share a driver.
SLOW_PERIODS = list(range(120, 721, 20))
LAG_PERIODS = list(range(300, 901, 20))     # lagged: slow enough that a lag keeps the phase
FAST_PERIODS = list(range(40, 171, 10))

MIN_DRIFT_CYCLES = 1.0   # independent periods drift >= one relative cycle over the run
MAX_NODE = 0.95          # sums stay below the clip at 1
MIN_HEADROOM = 0.05      # a negative-gain (free / idle) sum stays above the clip at 0
INDEPENDENT_MAX_R = 0.3  # |Pearson r| bound between independent properties
SHARED_MIN_R = 0.99      # Pearson r floor within a shared-driver group
NEAR_LINEAR_MIN_R = 0.97  # training logistics: r(input, output) over the scenario
SATURATED_MAX_R = 0.95    # saturation logistics: correlation must visibly fade
MAX_ATTEMPTS = 200


def opaque_name(family, seed):
    """The scenario's name: it reaches the agent's evidence and renderings, so it must
    not say the family. Stable per (family, seed); the family stays in `family`."""
    return "s-" + hashlib.sha256(("%s:%d" % (family, seed)).encode()).hexdigest()[:10]


# ---------------------------------------------------------------- pattern model
# A port of evalPattern / Active / NodeValues from system.go, used to size
# amplitudes, place logistics and check independence. Nothing depends on it being
# bit-exact.

def eval_pattern(ps, t):
    p = ps["pattern"]
    if p == "constant":
        return ps.get("value", 0.0)
    lo, hi, period = ps.get("min", 0.0), ps.get("max", 0.0), ps.get("period", 0)
    if p == "ramp":
        if period <= 0:
            return hi
        return lo + (hi - lo) * min(1.0, t / period)
    if p == "sine":
        mid, amp = (lo + hi) / 2, (hi - lo) / 2
        if period <= 0:
            return mid
        return mid + amp * math.sin(2 * math.pi * t / period)
    if p == "burst":
        tt = t % period if period > 0 else t
        bs, bd = ps.get("burst_start", 0), ps.get("burst_duration", 0)
        return hi if bs <= tt < bs + bd else lo
    raise ValueError(p)


def active(sub, sec):
    if sec < sub["arrive"]:
        return False
    if sub.get("depart") is None or sec < sub["depart"]:
        return True
    return sub.get("return") is not None and sec >= sub["return"]


def coupled(ps):
    """Whether a subject property is computed from other subjects' (a coupling)."""
    return "coupling" in ps


def logistic(z):
    return 1 / (1 + math.exp(-max(-60.0, min(60.0, z))))


def coupled_input(sc, ps, sec):
    """base + the sum of a coupled property's inputs present at sec - its delay."""
    at = sec - ps.get("delay_seconds", 0)
    total = ps.get("base", 0.0)
    for ref in ps["inputs"]:
        m, sid = ref.split("@", 1)
        v = subject_value(subject_by_id(sc, sid), m, at, sc)
        if v is not None:
            total += v
    return total


def subject_by_id(sc, sid):
    for s in sc["subjects"]:
        if s["id"] == sid:
            return s
    raise KeyError(sid)


def subject_value(sub, prop, sec, sc=None):
    """Noiseless value, or None when the subject is absent or lacks the property. A
    coupled property needs the scenario `sc` to read its inputs."""
    if not active(sub, sec) or prop not in sub["properties"]:
        return None
    ps = sub["properties"][prop]
    if coupled(ps):
        x = coupled_input(sc, ps, sec)
        g = ps.get("gain", 1.0)
        if ps["coupling"] == "sum":
            v = ps.get("base", 0.0) + g * (x - ps.get("base", 0.0))
        else:
            v = logistic(g * (x - ps["theta"]) / ps["k"])
    else:
        since = sec - sub["arrive"]
        if sub.get("return") is not None and sec >= sub["return"]:
            since = sec - sub["return"]
        v = eval_pattern(ps, since)
    lo, hi = ps.get("range", [0.0, 1.0])
    return min(hi, max(lo, v))


def ticks(sc):
    return range(sc["tick_seconds"], sc["duration_seconds"] + 1, sc["tick_seconds"])


def metric_sum(sc, metric, sec):
    return sum(v for v in (subject_value(s, metric, sec, sc) for s in sc["subjects"]) if v is not None)


def metric_sum_series(sc, metric):
    return [metric_sum(sc, metric, sec) for sec in ticks(sc)]


def clip01(v):
    return min(1.0, max(0.0, v))


def gain_of(c):
    return c.get("gain", 1.0)


def node_value(sc, name, sec):
    """Noiseless truth of one node property, as NodeValues computes it."""
    c = sc["node"][name]
    at = sec - c.get("delay_seconds", 0)
    if c["coupling"] == "none":
        return clip01(c["base"])
    if c["coupling"] == "sum":
        return clip01(c["base"] + gain_of(c) * metric_sum(sc, c["of"], at))
    if c["of"] in sc["node"]:
        x = node_value(sc, c["of"], at)
    else:
        x = c["base"] + metric_sum(sc, c["of"], at)
    return clip01(logistic(gain_of(c) * (x - c["theta"]) / c["k"]))


def logistic_input(sc, c, sec):
    """What a logistic reads at sec (its own delay applied): its node property, or
    base + the subjects' sum."""
    at = sec - c.get("delay_seconds", 0)
    if c["of"] in sc["node"]:
        return node_value(sc, c["of"], at)
    return c["base"] + metric_sum(sc, c["of"], at)


def node_series(sc, name):
    return [node_value(sc, name, sec) for sec in ticks(sc)]


def property_series(sc, sub, metric):
    return [subject_value(sub, metric, sec, sc) for sec in ticks(sc)]


def subject_series(sc, sub, metric=None):
    """A subject property's series; `metric` may be omitted for a one-property subject."""
    if metric is None:
        (metric,) = sub["properties"].keys()
    return property_series(sc, sub, metric)


def pearson(xs, ys):
    pts = [(x, y) for x, y in zip(xs, ys) if x is not None and y is not None]
    if len(pts) < 20:
        return None
    n = len(pts)
    mx = sum(p[0] for p in pts) / n
    my = sum(p[1] for p in pts) / n
    sxx = sum((p[0] - mx) ** 2 for p in pts)
    syy = sum((p[1] - my) ** 2 for p in pts)
    if sxx < 1e-12 or syy < 1e-12:
        return None
    sxy = sum((p[0] - mx) * (p[1] - my) for p in pts)
    return sxy / math.sqrt(sxx * syy)


def schedule_signature(sub, metric=None):
    """Everything about a property's timing except its amplitude, as driverKey in
    labels.go sees its first stretch of presence: a periodic schedule (sine or burst)
    by its pattern, period, burst window and phase (arrival modulo the period), so two
    subjects on one wall-clock schedule match whenever each arrived; anything else
    (a constant step, a ramp) by its literal arrival, departure and return. `metric`
    may be omitted for a one-property subject."""
    if metric is None:
        (ps,) = sub["properties"].values()
    else:
        ps = sub["properties"][metric]
    head = (ps["pattern"], ps.get("period", 0), ps.get("burst_start", 0), ps.get("burst_duration", 0))
    if ps["pattern"] in ("sine", "burst") and ps.get("period", 0) > 0:
        return head + (sub["arrive"] % ps["period"],)
    return head + (sub["arrive"], sub.get("depart"), sub.get("return"))


def first_stretch(sc, sub, series):
    """`series` with every tick from the subject's first departure on set to None:
    the stretch over which schedule_signature describes it."""
    if sub.get("depart") is None:
        return series
    return [None if sec >= sub["depart"] else v for sec, v in zip(ticks(sc), series)]


def property_ids(sc):
    """(property id, subject, metric) for every scheduled subject property (a coupled
    one has no schedule of its own: coupled_ids)."""
    return [("%s@%s" % (m, s["id"]), s, m) for s in sc["subjects"] for m in sorted(s["properties"])
            if not coupled(s["properties"][m])]


def coupled_ids(sc):
    """(property id, subject, metric) for every coupled subject property."""
    return [("%s@%s" % (m, s["id"]), s, m) for s in sc["subjects"] for m in sorted(s["properties"])
            if coupled(s["properties"][m])]


# ---------------------------------------------------------------- builder

def r4(x):
    return round(float(x), 4)


class Builder:
    """Accumulates one scenario. `groups[property id]` names its driver group:
    properties in one group share a schedule on purpose; every other pair must be
    independent."""

    def __init__(self, family, seed, rng, params=None):
        self.family, self.seed, self.rng = family, seed, rng
        self.params = params or family_params(family)
        self.derived = {n: list(opts.items()) for n, opts in self.params["derived_weights"].items()}
        self.tick = rng.choice([5, 10, 15])
        self.duration = rng.choice([5400, 7200])
        self.noise = r4(rng.uniform(0.005, 0.03))
        self.node = {}
        self.subjects = []
        self.groups = {}
        self.used_periods = set()
        self.used_names = set()
        self.patterns = ["sine", "sine", "burst"]
        self.ext_pending = []  # exogenous node properties awaiting a hidden schedule
        self.ext_near_natural = False
        self.signals = {}    # pod metric -> (what a logistic reads, sign, base if a pod sum)
        self.logistics = {}  # derived node property -> the signal tuple it reads
        self.hidden_exact = set()  # derived properties on hidden load with a pod's phase
        self.victims = []        # (victim, its cpu_contention_ratio spec, its cpu share spec)
        self.coupled_delay = None  # () -> delay of a coupled subject property (lagged)

    # -- helpers
    def align(self, sec):
        return max(0, int(round(sec / self.tick)) * self.tick)

    def name(self):
        while True:
            n = "pod:%s-%02x" % (self.rng.choice(NAME_WORDS), self.rng.randrange(256))
            if n not in self.used_names:
                self.used_names.add(n)
                return n

    def period(self, pool=None, near=None):
        """A period no other property has, at most a third of the run, and at least one
        whole relative cycle away from every period already used over the run
        (|1/p - 1/q| * duration >= 1), so independent waves drift through every phase
        and stay uncorrelated over the scenario. `near` prefers the periods closest to
        it that still pass: over a window they hold nearly the same phase."""
        D = self.duration

        def free(cands):
            return [p for p in cands if p <= D / 3 and p not in self.used_periods
                    and all(abs(1 / p - 1 / q) * D >= MIN_DRIFT_CYCLES for q in self.used_periods)]
        pool = free(pool or SLOW_PERIODS) or free(SLOW_PERIODS)
        if not pool:
            raise ValueError("no period left")
        if near is not None:
            pool.sort(key=lambda p: abs(1 / p - 1 / near))
            pool = pool[:2]
        p = self.rng.choice(pool)
        self.used_periods.add(p)
        return p

    def moving_spec(self, metric, period, pattern=None):
        rng = self.rng
        pattern = pattern or rng.choice(self.patterns)
        m = POD_METRICS.get(metric, EXT)
        lo = rng.uniform(*m["lo"])
        span = rng.uniform(*m["span"])
        spec = {"pattern": pattern, "min": r4(lo), "max": r4(lo + span), "period": period}
        if pattern == "burst":
            dur = self.align(period * rng.uniform(0.25, 0.5)) or self.tick
            spec["burst_start"] = self.align(rng.uniform(0, period - dur))
            spec["burst_duration"] = dur
        return spec

    def add(self, props, group=None, arrive=0, depart=None, ret=None, sid=None, align=True):
        """A subject with properties {metric: spec}; `group` (default: each property
        its own) names the driver group of every property given. `align=False` keeps
        `arrive` as given, negative included (hidden load already running at the
        start)."""
        sid = sid or self.name()
        sub = {"id": sid, "arrive": self.align(arrive) if align else int(arrive)}
        if depart is not None:
            sub["depart"] = self.align(depart)
        if ret is not None:
            sub["return"] = self.align(ret)
        sub["properties"] = props
        self.subjects.append(sub)
        for m in props:
            pid = "%s@%s" % (m, sid)
            self.groups[pid] = group or pid
        return sub

    def independent(self, metric, pool=None, pattern=None, near=None):
        return self.moving_spec(metric, self.period(pool, near=near), pattern=pattern)

    def add_pod(self, metrics, pool=None, arrive=None, **kw):
        """A pod whose properties each run their own independent schedule."""
        props = {m: self.independent(m, pool=pool) for m in metrics}
        if arrive is None:
            first = min(p["period"] for p in props.values())
            arrive = self.rng.uniform(0, min(first, self.duration / 6))
        return self.add(props, arrive=arrive, **kw)

    # -- node model
    def report(self, metric, choice=None):
        """Put the node's view of a channel in place (REPORTS) and record the signal a
        derived property reads: (node property or subject metric, sign)."""
        rng = self.rng
        opts = REPORTS[metric]
        if choice is None:
            x, acc = rng.random(), 0.0
            for choice in opts:
                acc += choice[2]
                if x < acc:
                    break
        name, gain, _ = choice
        if name is None:
            # not reported: a derived property reads the pods' sum directly
            self.signals[metric] = (metric, 1, r4(rng.uniform(*POD_METRICS[metric]["base"])))
            return
        if gain > 0:
            c = {"coupling": "sum", "base": r4(rng.uniform(*POD_METRICS[metric]["base"])), "of": metric}
        else:
            c = {"coupling": "sum", "base": r4(rng.uniform(*FREE_BASE[name])), "of": metric,
                 "gain": -1.0}
        self.node[name] = c
        self.signals[metric] = (name, gain, None)

    def hidden_id(self):
        rng = self.rng
        while True:
            sid = "ext:%s-%02x" % (rng.choice(HIDDEN_WORDS), rng.randrange(256))
            if sid not in self.used_names:
                self.used_names.add(sid)
                return sid

    def hidden_logistic(self, name):
        """`name` as a logistic of hidden load ext_<name> (base + its sum), through the
        same near-linear placement as a pod-driven logistic (place_logistics), so its
        level does not tell the driver apart. Returns the hidden metric."""
        hm = "ext_" + name
        self.node[name] = {"coupling": "logistic", "base": r4(self.rng.uniform(*EXT["base"])), "of": hm,
                           "theta": 0.0, "k": 1.0}
        self.logistics[name] = (hm, 1, self.node[name]["base"])
        return hm

    def pod_logistics(self):
        """Derived properties a pod channel drives."""
        return [n for n, sig in self.logistics.items() if not sig[0].startswith("ext_")]

    def exogenous(self, name):
        """A node property only hidden load drives: the node property now, its hidden
        schedule in place_exogenous, once the pods' periods are known."""
        self.hidden_logistic(name)
        self.ext_pending.append(name)

    def place_exogenous(self, near_p=0.7):
        """The hidden schedules behind exogenous node properties. Usually the period is
        the nearest still-free one to some pod's (with ext_near_natural, a pod of the
        property's natural channel, e.g. a network pod for network_latency_ms): over
        the run they drift apart, but over the proposer's window they hold nearly the
        same phase, so a pod and a property it does not drive can look coupled (a
        plausible, spurious candidate)."""
        rng = self.rng
        for name in self.ext_pending:
            natural = [m for m, _ in self.derived.get(name, []) if m in POD_METRICS]
            pods = [(m, ps["period"]) for s in self.subjects if not s.get("hidden")
                    for m, ps in s["properties"].items() if ps.get("period")]
            if self.ext_near_natural and any(m in natural for m, _ in pods):
                pods = [x for x in pods if x[0] in natural]
            near = rng.choice(pods)[1] if pods and rng.random() < near_p else None
            hm = self.node[name]["of"]
            spec = self.moving_spec(hm, self.period(near=near))
            sub = self.add({hm: spec}, sid=self.hidden_id(),
                           arrive=rng.uniform(0, min(spec["period"], self.duration / 6)))
            sub["hidden"] = True
        self.ext_pending = []

    def pick_derived(self, p_include=0.7, p_undriven=0.1, at_least=1, delay=None):
        """Choose which derived properties exist and what drives each, weighted as in
        the derived-weights table (DERIVED by default) among the channels the scenario
        has (or hidden load, its weight scaled by the ext_weight parameter). Logistic
        parameters are placed later (place_logistics), once the pods are sized."""
        rng = self.rng
        ext_weight = self.params["ext_weight"]
        chosen = 0
        names = list(DERIVED)
        rng.shuffle(names)
        for name in names:
            if name in self.node:
                continue
            options = [(m, w * (ext_weight if m == "ext" else 1.0)) for m, w in self.derived[name]
                       if (m == "ext" or m in self.signals) and w * (ext_weight if m == "ext" else 1.0) > 0]
            pod_driven = [m for m, _ in options if m != "ext"]
            if not options:
                continue
            if rng.random() >= p_include and (chosen >= at_least or not pod_driven):
                continue
            if rng.random() < p_undriven:
                self.node[name] = {"coupling": "none", "base": r4(rng.uniform(0.01, 0.08))}
                continue
            x, acc = rng.random() * sum(w for _, w in options), 0.0
            for m, w in options:
                acc += w
                if x < acc:
                    break
            if m == "ext":
                self.exogenous(name)
                continue
            sig, sign, base = self.signals[m]
            self.logistics[name] = (sig, sign, base)
            c = {"coupling": "logistic", "of": sig, "theta": 0.0, "k": 1.0}
            if base is not None:
                c["base"] = base
            if sign < 0:
                c["gain"] = -1.0
            if delay is not None:
                d = delay()
                if d:
                    c["delay_seconds"] = d
            self.node[name] = c
            chosen += 1
        if not chosen:
            raise ValueError("no derived property driven by a pod channel")
        return chosen

    def undriven(self, p=0.5):
        """Sometimes a node property nothing drives (hypervisor steal on a quiet host)."""
        if "cpu_steal_ratio" not in self.node and self.rng.random() < p:
            self.node["cpu_steal_ratio"] = {"coupling": "none", "base": r4(self.rng.uniform(0.0, 0.05))}

    # -- sizing
    def sum_couplings(self):
        return [(n, c) for n, c in self.node.items() if c["coupling"] == "sum"]

    def read_metrics(self):
        """Subject metrics some node property reads: summed, or read by a logistic
        directly."""
        return {c["of"] for c in self.node.values()
                if c["coupling"] == "sum" or (c["coupling"] == "logistic" and c["of"] not in self.node)}

    def scale_metric(self, metric, f):
        for sub in self.subjects:
            ps = sub["properties"].get(metric)
            if ps is None:
                continue
            if coupled(ps):
                if ps["coupling"] == "sum":
                    ps["base"] = r4(ps["base"] * f)   # a victim's demand (its gain is placed later)
                continue
            for k in ("min", "max", "value"):
                if k in ps:
                    ps[k] = r4(ps[k] * f)

    def fit_sums(self):
        """Scale each summed metric's subjects so every node sum stays inside [0, 1]."""
        sc = self.peek()
        for name, c in sorted(self.sum_couplings()):
            peak = max(metric_sum_series(sc, c["of"]))
            if peak <= 0:
                continue
            room = (MAX_NODE - c["base"]) if gain_of(c) > 0 else (c["base"] - MIN_HEADROOM)
            if peak > room:
                self.scale_metric(c["of"], room / peak * 0.97)

    def place_logistics(self, saturating=False):
        """Put each logistic's theta and k against its input's actual range: near-linear
        (correlation with its input >= NEAR_LINEAR_MIN_R over the scenario) for
        training families, steep with theta inside the range for saturation."""
        rng = self.rng
        for name in sorted(self.logistics):
            c = self.node[name]
            sig, sign, _ = self.logistics[name]
            xs = self.signal_series(name)
            delay = c.pop("delay_seconds", 0)   # placed against the input as it is now
            lo, hi = min(xs), max(xs)
            width = max(hi - lo, 0.02)
            if saturating:
                c["k"] = r4(max(0.002, width * rng.uniform(0.03, 0.07)))
                c["theta"] = r4(lo + width * rng.uniform(0.35, 0.65))
                if delay:
                    c["delay_seconds"] = delay
                continue
            k = width * rng.uniform(0.6, 1.2)
            for _ in range(20):
                # rising: the knee sits at or past the top of the range, so the property
                # moves on the convex, unsaturated side (pressure is low when idle);
                # falling (gain -1): mirrored, at or below the bottom.
                off = rng.uniform(-0.2, 0.5) * k
                theta = hi + off if sign > 0 else lo - off
                c["theta"], c["k"] = r4(theta), r4(k)
                r = pearson(xs, node_series(self.peek(), name))
                if r is not None and r * sign >= NEAR_LINEAR_MIN_R:
                    break
                k *= 1.25
            if delay:
                c["delay_seconds"] = delay

    # -- pod -> pod contention
    def cpu_pods(self, exclude=()):
        """Emitted pods whose CPU moves (a constant pod drives nothing)."""
        return [s for s in self.subjects if not s.get("hidden") and s["id"] not in exclude
                and HOG_METRIC in s["properties"]
                and s["properties"][HOG_METRIC].get("pattern", "constant") != "constant"]

    def victim(self, ref, mechanism):
        """A new pod, the victim of `ref` (<metric>@<subject>, the driver): its
        cpu_contention_ratio a logistic of the driver and its cpu_utilization a steady
        demand less what the driver displaces (see VICTIM_METRIC). The logistic's theta
        and k and the share's gain are placed later (place_shares, place_contention),
        once the sums are fitted; until then the share is its demand."""
        rng = self.rng
        demand = r4(rng.uniform(*VICTIM_DEMAND))
        share = {"coupling": "sum", "inputs": [ref], "base": demand, "gain": -1e-6, "mechanism": mechanism}
        cont = {"coupling": "logistic", "inputs": [ref], "base": r4(rng.uniform(0.0, 0.03)),
                "theta": 0.0, "k": 1.0, "mechanism": mechanism}
        if self.coupled_delay is not None:
            d = self.coupled_delay()
            if d:
                share["delay_seconds"] = cont["delay_seconds"] = d
        # a steady workload, running from the start: an arrival would be a step of its
        # whole demand in the node's CPU sum, which only pod-driven node logistics read
        # (it would break their level parity with hidden-driven ones)
        host = self.add({HOG_METRIC: share, VICTIM_METRIC: cont}, arrive=0)
        self.victims.append((host, cont, share))

    def contention(self):
        """Pod -> pod contention and its decoys (see VICTIM_METRIC). With chance
        contention_p: a moving CPU pod (the hog) and one or two victims whose contention
        rises and CPU share falls with its CPU. With the same chance, independently: a
        decoy, a victim of hidden CPU load, either on a CPU pod's period and phase (that
        pod looks like a hog: confounded) or on a period near one (spurious)."""
        rng = self.rng
        p = self.params.get("contention_p", 0.0)
        if rng.random() < p:
            hogs = self.cpu_pods()
            if hogs:
                hog = rng.choice(hogs)
                for _ in range(2 if rng.random() < SECOND_VICTIM_P else 1):
                    self.victim("%s@%s" % (HOG_METRIC, hog["id"]), "contention")
        if rng.random() < p:
            cpu = self.cpu_pods()
            hm = "ext_" + VICTIM_METRIC
            if cpu and rng.random() < DECOY_EXACT_P:
                src = rng.choice(cpu)
                spec = dict(src["properties"][HOG_METRIC])
                lo, span = rng.uniform(*EXT["lo"]), rng.uniform(*EXT["span"])
                spec.update({"min": r4(lo), "max": r4(lo + span)})
                period = spec["period"]
                phase = src["arrive"] % period
                hid = self.add({hm: spec}, group=self.groups["%s@%s" % (HOG_METRIC, src["id"])],
                               sid=self.hidden_id(), arrive=phase - period if phase else 0, align=False)
                mech = "hidden_exact"
            else:
                near = rng.choice(cpu)["properties"][HOG_METRIC]["period"] if cpu and rng.random() < 0.7 else None
                spec = self.moving_spec(hm, self.period(near=near))
                hid = self.add({hm: spec}, sid=self.hidden_id(),
                               arrive=rng.uniform(0, min(spec["period"], self.duration / 6)))
                mech = "hidden_other"
            hid["hidden"] = True
            self.victim("%s@%s" % (hm, hid["id"]), mech)

    def driver_values(self, sc, host, ps):
        """The driver of a victim's coupled property over the ticks the victim is
        present (absent ticks of the driver omitted)."""
        out = []
        for sec in ticks(sc):
            if not active(host, sec):
                continue
            ref = ps["inputs"][0]
            m, sid = ref.split("@", 1)
            v = subject_value(subject_by_id(sc, sid), m, sec - ps.get("delay_seconds", 0), sc)
            if v is not None:
                out.append(v)
        return out

    def place_shares(self):
        """The gain of every victim's CPU share, -g: g = f * b / (the driver's peak), f
        drawn from VICTIM_DISPLACED, raised until the share falls at least
        VICTIM_MIN_DROP over the victim's presence, and capped so the victim never
        loses more than VICTIM_MAX_GAIN of what the driver gains (CFS is work-conserving:
        the node's CPU total still rises with the driver) nor more than 0.9 of b. Runs
        after fit_sums (the share never exceeds its demand b, which fit_sums counted) and
        before place_logistics (node logistics read the CPU sum the share is part of)."""
        rng = self.rng
        sc = self.peek()
        for host, _, share in self.victims:
            xs = self.driver_values(sc, host, share)
            b = share["base"]
            hi = max(xs) if xs else 0.0
            lo = min(xs) if xs else 0.0
            if hi <= 0:
                continue   # check_physics refuses a share that does not move
            g = rng.uniform(*VICTIM_DISPLACED) * b / hi
            if hi > lo:
                g = max(g, VICTIM_MIN_DROP / (hi - lo))
            g = min(g, VICTIM_MAX_GAIN, 0.9 * b / hi)
            share["gain"] = r4(-g)

    def place_contention(self, saturating=False):
        """theta and k of every contention logistic against its input over the time its
        pod is present, as place_logistics places a rising node logistic: near-linear
        with the knee at or past the top of the range in training families, steep with
        the knee inside it in saturation."""
        rng = self.rng
        for host, ps, _ in self.victims:
            sc = self.peek()
            secs = [sec for sec in ticks(sc) if active(host, sec)]
            xs = [coupled_input(sc, ps, sec) for sec in secs]
            lo, hi = min(xs), max(xs)
            width = max(hi - lo, 0.02)
            if saturating:
                ps["k"] = r4(max(0.002, width * rng.uniform(0.03, 0.07)))
                ps["theta"] = r4(lo + width * rng.uniform(0.35, 0.65))
                continue
            k = width * rng.uniform(0.6, 1.2)
            for _ in range(20):
                ps["theta"], ps["k"] = r4(hi + rng.uniform(-0.2, 0.5) * k), r4(k)
                r = pearson(xs, [subject_value(host, VICTIM_METRIC, sec, sc) for sec in secs])
                if r is not None and r >= NEAR_LINEAR_MIN_R:
                    break
                k *= 1.25

    def signal_series(self, name):
        """The input a logistic reads, as it is now: its node property, or base + the
        pods' sum."""
        sc, c = self.peek(), self.node[name]
        if c["of"] in self.node:
            return node_series(sc, c["of"])
        return [c["base"] + v for v in metric_sum_series(sc, c["of"])]

    # -- output
    def peek(self):
        return {"tick_seconds": self.tick, "duration_seconds": self.duration,
                "subjects": self.subjects, "node": self.node}

    def mechanism(self, name):
        """The node property's mechanism tag (MECHANISMS)."""
        c = self.node[name]
        if c["coupling"] == "none":
            return "undriven"
        if c["coupling"] == "sum":
            return "total" if gain_of(c) > 0 else "free_idle"
        if c["of"].startswith("ext_"):
            return "hidden_exact" if name in self.hidden_exact else "hidden_other"
        channel = self.node[c["of"]]["of"] if c["of"] in self.node else c["of"]
        return "pod_obvious" if channel == DERIVED[name][0][0] else "pod_alternative"

    def build(self, expect=None):
        for name in self.node:
            self.node[name]["mechanism"] = self.mechanism(name)
        props = {m for s in self.subjects for m in s["properties"]}
        for name, c in self.node.items():
            if c["coupling"] == "sum" and c["of"] not in props:
                raise AssertionError("%s: node %s sums %s, which no subject has"
                                     % (self.family, name, c["of"]))
        return {
            "name": opaque_name(self.family, self.seed),
            "family": self.family,
            "seed": self.seed,
            "tick_seconds": self.tick,
            "duration_seconds": self.duration,
            "noise": self.noise,
            "node": self.node,
            "subjects": self.subjects,
            "expect": expect or {"admitted_within_ticks": 1},
            "generator": self.params,
        }


# ---------------------------------------------------------------- families
# Shared-driver groups: a request-driven pod's two resources on one schedule and
# hidden load on a pod's schedule (any family); several pods on one schedule with
# different metrics (`confounded`) or the same metric (`twin` only, held out).

def _channels(b, n_extra=None):
    """The resource channels the node reports: cpu always, plus 1-2 of memory, block
    I/O and network receive. Returns (read, unread): `unread` is a pod metric some
    pods carry that nothing on the node reads (the node does not report it)."""
    rng = b.rng
    extra = ["memory_utilization", "block_io_util", "network_rx_bps"]
    rng.shuffle(extra)
    k = n_extra if n_extra is not None else rng.choice([1, 2, 2])
    read = ["cpu_utilization"] + extra[:k]
    for m in read:
        b.report(m)
    unread = rng.choice([m for m in CHANNELS if m not in read])
    return read, unread


# Which second resource a pod plausibly uses, for pods with two metrics: a web or
# proxy pod moves CPU with network traffic, a database memory with block I/O.
SECOND = {
    "cpu_utilization":    ["network_rx_bps", "network_rx_bps", "network_tx_bps", "memory_utilization"],
    "network_rx_bps":     ["cpu_utilization", "cpu_utilization", "network_tx_bps"],
    "network_tx_bps":     ["cpu_utilization", "network_rx_bps"],
    "memory_utilization": ["block_io_util", "block_io_util", "cpu_utilization"],
    "block_io_util":      ["memory_utilization", "memory_utilization", "cpu_utilization"],
}


def _pods(b, read, unread, per_channel=(1, 2), unread_n=(1, 1), two_metric_p=0.35, comove_p=0.6,
          pool=None):
    """Pods on the read channels and on the unread metric. A two-metric pod's
    resources either run one schedule (request-driven: one load moves both, a
    cross-metric shared driver within the pod) or each their own."""
    rng = b.rng
    for m in read:
        for _ in range(rng.randint(*per_channel)):
            others = [x for x in SECOND[m] if x in read or x == unread]
            if others and rng.random() < two_metric_p:
                other = rng.choice(others)
                if rng.random() < comove_p:
                    key = "c%d" % len(b.subjects)
                    _shared(b, [(key, m), (key, other)], group="pod%d" % len(b.subjects))
                else:
                    b.add_pod([m, other], pool=pool)
            else:
                b.add_pod([m], pool=pool)
    for _ in range(rng.randint(*unread_n)):
        b.add_pod([unread], pool=pool)


def _hidden_on_pod(b):
    """Hidden load on a pod's period and phase: a wall-clock cron that fires a job in
    the pod and, at the same minutes, a replica on a neighbour VM sharing the host. The
    hidden load is present from the scenario start (its arrival is moved back by whole
    periods, so its phase matches the pod's) and never departs: when the pod arrives,
    leaves or returns the property it drives does not follow, so the pod's lifecycle is
    no evidence that the pod is the cause. A derived property it drives (instead of its
    usual channel) then moves with that pod's natural metric although the pod does not
    drive it: a confounded pair in a cell that is causal in other scenarios."""
    rng = b.rng
    pod_driven = b.pod_logistics()
    spare = [n for n in DERIVED if any(m == "ext" for m, _ in b.derived[n])
             and any(m in POD_METRICS for m, _ in b.derived[n])
             and (n not in b.node or n in b.ext_pending or (n in pod_driven and len(pod_driven) > 1))]
    rng.shuffle(spare)
    for name in spare:
        natural = [m for m, _ in b.derived[name] if m in POD_METRICS]
        hosts = [(sub, m) for sub in b.subjects if not sub.get("hidden")
                 for m in sorted(sub["properties"]) if m in natural
                 and sub["properties"][m]["pattern"] != "constant"]
        if not hosts:
            continue
        sub, m = rng.choice(hosts)
        if name in b.ext_pending:
            b.ext_pending.remove(name)
        b.logistics.pop(name, None)
        hm = b.hidden_logistic(name)
        b.hidden_exact.add(name)
        spec = dict(sub["properties"][m])
        lo, span = rng.uniform(*EXT["lo"]), rng.uniform(*EXT["span"])
        spec.update({"min": r4(lo), "max": r4(lo + span)})
        period = spec["period"]
        phase = sub["arrive"] % period
        hid = b.add({hm: spec}, group=b.groups["%s@%s" % (m, sub["id"])], sid=b.hidden_id(),
                    arrive=phase - period if phase else 0, align=False)
        hid["hidden"] = True
        return name
    return None


def _finish(b, saturating=False, expect=None):
    have = {m for sub in b.subjects for m in sub["properties"]}
    for m in sorted((b.read_metrics() & set(POD_METRICS)) - have):
        b.add_pod([m])   # every channel the node reads has at least one pod behind it
    for _ in range(2):   # up to two derived properties on hidden load
        if b.rng.random() < b.params["hidden_exact_p"]:
            _hidden_on_pod(b)
    b.place_exogenous()
    b.contention()
    b.undriven()
    b.fit_sums()
    b.place_shares()
    b.place_logistics(saturating=saturating)
    b.place_contention(saturating=saturating)
    return b.build(expect)


def gen_linear(b):
    read, unread = _channels(b)
    b.pick_derived()
    _pods(b, read, unread)
    return _finish(b)


def gen_saturation(b):
    # As linear, but every logistic is steep with its knee inside the input's range,
    # so the property saturates and correlation fades in the saturated region.
    b.patterns = ["sine"]   # a two-level burst would make any monotone function linear
    read, unread = _channels(b)
    b.pick_derived(p_undriven=0.0)
    _pods(b, read, unread, per_channel=(1, 2))
    return _finish(b, saturating=True)


def _shared(b, members, group, pattern=None):
    """members: list of (pod key, metric). One schedule (pattern, period, arrival,
    burst window) for all, differing only in amplitude. Members with the same key
    become one pod with several properties; a key starting with "h" is hidden load
    (an exogenous node property's driver, on the pod's schedule)."""
    rng = b.rng
    period = b.period()
    pattern = pattern or rng.choice(b.patterns)
    proto = b.moving_spec("cpu_utilization", period, pattern=pattern)
    arrive = rng.uniform(0, min(period, b.duration / 6))
    pods = {}
    for key, m in members:
        spec = b.moving_spec(m, period, pattern=pattern)
        for k in ("burst_start", "burst_duration"):
            if k in proto:
                spec[k] = proto[k]
        pods.setdefault(key, {})[m] = spec
    for key, props in pods.items():
        if key.startswith("h"):
            b.add(props, group=group, arrive=arrive, sid=b.hidden_id())["hidden"] = True
        else:
            b.add(props, group=group, arrive=arrive)


def gen_confounded(b):
    rng = b.rng
    read, unread = _channels(b, n_extra=rng.choice([1, 2, 2]))
    b.pick_derived()
    # Cross-metric shared drivers only (the same metric on one schedule is `twin`,
    # held out): one request-driven pod whose two resources move together, or two pods
    # on different resources run by one cron. At least one member's metric is read.
    metrics = rng.sample(read + [unread], 2 if rng.random() < 0.7 else 3)
    if not set(metrics) & set(read):
        metrics[0] = rng.choice(read)
    if rng.random() < 0.5:
        members = [("p0", m) for m in metrics[:2]] + [("p1", m) for m in metrics[2:]]
    else:
        members = [("p%d" % i, m) for i, m in enumerate(metrics)]
    _shared(b, members, group="shared")
    if rng.random() < 0.2:
        a, c = rng.sample(read + [unread], 2)
        _shared(b, [("q0", a), ("q1" if rng.random() < 0.5 else "q0", c)], group="shared2")
    _pods(b, read, unread, per_channel=(1, 2), unread_n=(0, 1), two_metric_p=0.2)
    return _finish(b)


def gen_decoupled(b):
    rng = b.rng
    read, unread = _channels(b)
    # Most derived properties are driven by hidden load, not by the pods, and each
    # hidden schedule takes the period nearest to a pod of that property's natural
    # channel (place_exogenous): over the run the two drift a full cycle apart and are
    # uncorrelated, but over the proposer's window they hold nearly one phase, so the
    # pod looks like it drives a property it does not (a plausible, spurious
    # candidate). One derived property stays pod-driven.
    b.pick_derived(p_include=0.85)   # ext_weight 6 (FAMILY_PARAMS)
    b.ext_near_natural = True
    _pods(b, read, unread, two_metric_p=0.3)
    # fast, wide noise pods (the testbed's `noise`)
    for _ in range(rng.randint(0, 2)):
        b.add_pod([rng.choice(read + [unread])], pool=FAST_PERIODS)
    return _finish(b)


def gen_churn(b):
    rng = b.rng
    D = b.duration
    read, unread = _channels(b)
    b.pick_derived()
    used_times = set()

    def t(lo, hi):
        while True:
            v = b.align(rng.uniform(lo, hi) * D)
            if v not in used_times:
                used_times.add(v)
                return v

    # leaves and comes back (the reproposal loop)
    b.add_pod([rng.choice(read)], arrive=0, depart=t(0.25, 0.45), ret=t(0.6, 0.8))
    # arrives late and stays
    b.add_pod([rng.choice(read)], arrive=t(0.15, 0.4))
    # leaves for good
    if rng.random() < 0.7:
        b.add_pod([rng.choice(read)], arrive=0, depart=t(0.45, 0.7))
    # a steady contributor on each read channel, sometimes
    for m in read:
        if rng.random() < 0.5:
            lo, _ = POD_METRICS[m]["lo"]
            b.add({m: {"pattern": "constant", "value": r4(rng.uniform(lo + 0.02, lo + 0.12))}})
    # an independent moving pod per read channel, sometimes
    for m in read:
        if rng.random() < 0.5:
            b.add_pod([m])
    # a pod on the unread metric that also churns
    b.add_pod([unread], arrive=t(0.05, 0.3), depart=t(0.5, 0.9))
    return _finish(b, expect={"admitted_within_ticks": 1, "stale_within_seconds": 120,
                              "retired_within_seconds": 600})


def gen_twin(b):
    rng = b.rng
    # Same-metric shared drivers (held out): two or three pods' cpu_utilization, or
    # another read metric, on one wall-clock schedule, like the testbed's twin-a/twin-b.
    read, unread = _channels(b)
    b.pick_derived(p_undriven=0.0)
    m = "cpu_utilization" if rng.random() < 0.75 else rng.choice(read)
    n = rng.choice([2, 2, 3])
    _shared(b, [("t%d" % i, m) for i in range(n)], group="shared")
    _pods(b, read, unread, per_channel=(0, 1), unread_n=(1, 1), two_metric_p=0.2)
    return _finish(b)


def gen_lagged(b):
    rng = b.rng
    tick = b.tick
    read, unread = _channels(b)
    # a late total now and then, and every derived property lagged behind its signal;
    # schedules are slow, so a lag of a few ticks shifts the phase by well under a
    # quarter cycle and the coupling still shows
    for name, c in b.node.items():
        if c["coupling"] == "sum" and rng.random() < 0.4:
            c["delay_seconds"] = tick * rng.randint(1, 2)
    b.pick_derived(p_undriven=0.05, delay=lambda: tick * rng.randint(1, 2))
    b.coupled_delay = lambda: tick * rng.randint(0, 2)
    _pods(b, read, unread, pool=LAG_PERIODS)
    return _finish(b)


TEMPLATES = {
    "linear": gen_linear, "saturation": gen_saturation, "confounded": gen_confounded,
    "decoupled": gen_decoupled, "churn": gen_churn, "twin": gen_twin, "lagged": gen_lagged,
}


# ---------------------------------------------------------------- checks

def check_drivers(sc, groups):
    """Raise ValueError if independent properties look like they share a driver, or a
    declared group does not actually share one."""
    props = property_ids(sc)
    series = {pid: property_series(sc, s, m) for pid, s, m in props}
    for i, (pa, sa_, ma) in enumerate(props):
        for pb, sb_, mb in props[i + 1:]:
            same = groups[pa] == groups[pb]
            sa, sb = schedule_signature(sa_, ma), schedule_signature(sb_, mb)
            r = pearson(series[pa], series[pb])
            if same:
                if sa != sb:
                    raise ValueError("group %s: schedules differ" % groups[pa])
                # over the first stretch both are present: a returning pod restarts its
                # schedule, which the ever-present hidden copy of it does not
                r = pearson(first_stretch(sc, sa_, series[pa]), first_stretch(sc, sb_, series[pb]))
                if r is not None and r < SHARED_MIN_R:
                    raise ValueError("group %s: r=%.3f" % (groups[pa], r))
            else:
                moving = sa[0] != "constant" and sb[0] != "constant"
                if moving and sa[1] == sb[1]:
                    raise ValueError("independent %s and %s share period %d" % (pa, pb, sa[1]))
                if r is not None and abs(r) > INDEPENDENT_MAX_R:
                    raise ValueError("independent %s and %s: r=%.3f" % (pa, pb, r))


def check_physics(sc):
    """Raise ValueError unless the node model is what the README promises: at most one
    plain sum per subject metric (no redundant totals), sums inside [0, 1], every
    logistic near-linear outside `saturation` and visibly saturating in it, every
    driven node property actually moving, and no pod arriving before the start. That a
    derived property's level does not reveal its driver type is a property of a batch,
    checked by check_level_parity."""
    for sub in sc["subjects"]:
        for m, ps in sub["properties"].items():
            if sub.get("hidden") == (m in POD_METRICS or m == VICTIM_METRIC):
                raise ValueError("%s carries %s: pods carry pod metrics, hidden load only "
                                 "ext_<the property it drives>" % (sub["id"], m))
            if m == VICTIM_METRIC and not coupled(ps):
                raise ValueError("%s: %s exists only as a victim's coupled property" % (sub["id"], m))
        if any(coupled(ps) for ps in sub["properties"].values()):
            # a victim: exactly its share and its contention, both coupled to one driver
            props = sub["properties"]
            if set(props) != set(VICTIM_PROPS) or not all(coupled(ps) for ps in props.values()):
                raise ValueError("%s: a victim carries coupled %s and nothing else" % (sub["id"], VICTIM_PROPS))
            if len({tuple(ps["inputs"]) for ps in props.values()}) != 1:
                raise ValueError("%s: a victim's properties read different drivers" % sub["id"])
            if not sub.get("hidden") and sub["arrive"] < 0:
                raise ValueError("pod %s arrives before the start" % sub["id"])
    for pid, sub, m in coupled_ids(sc):
        ps = sub["properties"][m]
        secs = [sec for sec in ticks(sc) if active(sub, sec)]
        ys = [subject_value(sub, m, sec, sc) for sec in secs]
        if max(ys) - min(ys) < 0.03:
            raise ValueError("%s barely moves (%.3f)" % (pid, max(ys) - min(ys)))
        r = pearson([coupled_input(sc, ps, sec) for sec in secs], ys)
        if ps["coupling"] == "sum":
            # a victim's share: linear in its driver, falling
            if r is None or -r < NEAR_LINEAR_MIN_R:
                raise ValueError("victim share %s does not fall with its driver (r=%s)" % (pid, r))
            continue
        if sc["family"] == "saturation":
            if r is not None and r > SATURATED_MAX_R:
                raise ValueError("saturation contention %s too linear (r=%.3f)" % (pid, r))
        elif r is None or r < NEAR_LINEAR_MIN_R:
            raise ValueError("contention %s not near-linear (r=%s)" % (pid, r))
    seen = {}
    for name, c in sc["node"].items():
        if c["coupling"] == "sum":
            if c["of"] in seen:
                raise ValueError("two sums of %s: %s and %s" % (c["of"], seen[c["of"]], name))
            seen[c["of"]] = name
            raw = [c["base"] + gain_of(c) * v for v in metric_sum_series(sc, c["of"])]
            if max(raw) > MAX_NODE + 1e-9 or min(raw) < -1e-9:
                raise ValueError("node %s leaves [0, %.2f]" % (name, MAX_NODE))
    for name, c in sc["node"].items():
        if c["coupling"] == "none":
            continue
        ys = node_series(sc, name)
        if max(ys) - min(ys) < 0.03:
            raise ValueError("node %s barely moves (%.3f)" % (name, max(ys) - min(ys)))
        if c["coupling"] == "logistic":
            r = pearson([logistic_input(sc, c, sec) for sec in ticks(sc)], ys)
            r = r * gain_of(c) if r is not None else None
            if sc["family"] == "saturation":
                if r is not None and r > SATURATED_MAX_R:
                    raise ValueError("saturation logistic %s too linear (r=%.3f)" % (name, r))
            elif r is None or r < NEAR_LINEAR_MIN_R:
                raise ValueError("logistic %s not near-linear (r=%s)" % (name, r))


# Level parity: a derived property's level must not say what drives it. Every driver
# reaches a derived property through the same near-linear logistic (place_logistics),
# so per name the run-mean level of pod-driven and hidden-driven instances should
# match; LEVEL_MAX_GAP bounds the gap in means, and the two-sample KS statistic must
# stay under its critical value at LEVEL_KS_ALPHA, each checked only once both sides
# have LEVEL_MIN_N instances.
LEVEL_MAX_GAP = 0.05
LEVEL_KS_ALPHA = 0.001
LEVEL_MIN_N = 15
POD_DRIVEN = ("pod_obvious", "pod_alternative")
HIDDEN_DRIVEN = ("hidden_exact", "hidden_other")


def ks_statistic(xs, ys):
    """Two-sample Kolmogorov-Smirnov statistic: the largest gap between the two
    empirical CDFs."""
    xs, ys = sorted(xs), sorted(ys)
    i = j = 0
    d = 0.0
    while i < len(xs) and j < len(ys):
        v = min(xs[i], ys[j])
        while i < len(xs) and xs[i] <= v:
            i += 1
        while j < len(ys) and ys[j] <= v:
            j += 1
        d = max(d, abs(i / len(xs) - j / len(ys)))
    return d


def ks_critical(n, m, alpha=LEVEL_KS_ALPHA):
    """The asymptotic two-sample KS critical value at level alpha."""
    return math.sqrt(-math.log(alpha / 2) / 2) * math.sqrt((n + m) / (n * m))


def derived_levels(scenarios):
    """{(derived name, "pod" | "hidden"): [run-mean noiseless level]} over scenarios. A
    victim's coupled properties count as the names "cpu_contention_ratio@pod" and
    "cpu_utilization@pod", pod-driven when contention, hidden-driven when a decoy, each
    its mean over the ticks its pod is present."""
    out = {}
    for sc in scenarios:
        for name, c in sc["node"].items():
            mech = c.get("mechanism")
            side = "pod" if mech in POD_DRIVEN else "hidden" if mech in HIDDEN_DRIVEN else None
            if side is None:
                continue
            ys = node_series(sc, name)
            out.setdefault((name, side), []).append(sum(ys) / len(ys))
        for _, sub, m in coupled_ids(sc):
            mech = sub["properties"][m].get("mechanism")
            side = "pod" if mech == "contention" else "hidden" if mech in HIDDEN_DRIVEN else None
            if side is None:
                continue
            ys = [v for v in property_series(sc, sub, m) if v is not None]
            out.setdefault((m + "@pod", side), []).append(sum(ys) / len(ys))
    return out


def level_parity(scenarios):
    """[(name, n_pod, n_hidden, mean gap, KS)] for every derived name with both driver
    types among `scenarios`."""
    lv = derived_levels(scenarios)
    rows = []
    for name in sorted({n for n, _ in lv}):
        pod, hid = lv.get((name, "pod"), []), lv.get((name, "hidden"), [])
        if pod and hid:
            gap = abs(sum(pod) / len(pod) - sum(hid) / len(hid))
            rows.append((name, len(pod), len(hid), gap, ks_statistic(pod, hid)))
    return rows


def check_level_parity(scenarios, min_n=LEVEL_MIN_N):
    """Raise ValueError if, for some derived name with at least `min_n` instances of
    each driver type, the pod-driven and hidden-driven levels differ: mean gap >=
    LEVEL_MAX_GAP, or KS above its critical value at LEVEL_KS_ALPHA. The corpus-level
    half of check_physics (a single scenario has one driver per name). Returns the
    rows checked."""
    rows = [r for r in level_parity(scenarios) if r[1] >= min_n and r[2] >= min_n]
    for name, n_pod, n_hid, gap, ks in rows:
        crit = ks_critical(n_pod, n_hid)
        if gap >= LEVEL_MAX_GAP or ks > crit:
            raise ValueError("%s: pod-driven (n=%d) and hidden-driven (n=%d) levels differ: mean gap "
                             "%.3f, KS %.3f (bounds %.2f, %.3f)"
                             % (name, n_pod, n_hid, gap, ks, LEVEL_MAX_GAP, crit))
    return rows


def generate_with_groups(family, seed, params=None):
    """(scenario, driver groups). `params` are the enrichment parameters
    (family_params; default: the family's)."""
    if family not in TEMPLATES:
        raise ValueError("unknown family %r (have %s)" % (family, ", ".join(FAMILIES)))
    params = params or family_params(family)
    rng = random.Random("%s:%d" % (family, seed))
    last = None
    for _ in range(MAX_ATTEMPTS):
        b = Builder(family, seed, rng, params=copy.deepcopy(params))
        try:
            sc = TEMPLATES[family](b)
            check_drivers(sc, b.groups)
            check_physics(sc)
        except ValueError as e:
            last = e
            continue
        return sc, dict(b.groups)
    raise RuntimeError("%s seed %d: no valid draw in %d attempts (last: %s)"
                       % (family, seed, MAX_ATTEMPTS, last))


def generate(family, seed, params=None):
    return generate_with_groups(family, seed, params)[0]


# ---------------------------------------------------------------- anonymised condition

def anonymise(sc):
    """A copy of the scenario with every metric / property name replaced by an opaque
    alias, consistent within the scenario (the same name always gets the same alias,
    so a pod metric and the node total of that metric still share one and stay
    composition) and different across scenarios. Subject ids are already neutral.
    For the exploratory anonymised-name ablation only."""
    names = sorted({m for s in sc["subjects"] for m in s["properties"]} | set(sc["node"]))
    alias, used = {}, set()
    for n in names:
        salt = 0
        while True:
            a = "m" + hashlib.sha256(("%s|%s|%d" % (sc["name"], n, salt)).encode()).hexdigest()[:6]
            if a not in used:
                break
            salt += 1
        alias[n] = a
        used.add(a)
    out = copy.deepcopy(sc)
    out["node"] = {}
    for n, c in sc["node"].items():
        c = dict(c)
        if "of" in c:
            c["of"] = alias[c["of"]]
        out["node"][alias[n]] = c
    for sub in out["subjects"]:
        sub["properties"] = {alias[m]: ps for m, ps in sub["properties"].items()}
        for ps in sub["properties"].values():
            if "inputs" in ps:
                ps["inputs"] = ["%s@%s" % (alias[r.split("@", 1)[0]], r.split("@", 1)[1]) for r in ps["inputs"]]
    return out


def summary(sc):
    def coupling(n, c):
        extra = ""
        if c.get("gain") is not None:
            extra += ",g%+g" % c["gain"]
        if c.get("delay_seconds"):
            extra += ",+%ds" % c["delay_seconds"]
        return "%s=%s(%s%s)" % (n, c["coupling"], c.get("of", ""), extra)
    couplings = ", ".join(coupling(n, c) for n, c in sorted(sc["node"].items()))
    def sched(p):
        if coupled(p):
            return "%s(%s)" % (p["coupling"], ",".join(p["inputs"]))
        return p["pattern"][0] + str(p.get("period", ""))
    subs = ", ".join("%s:%s/%s" % (s["id"], m, sched(p))
                     for s in sc["subjects"] for m, p in sorted(s["properties"].items()))
    return "%-12s seed=%-6d tick=%-2d dur=%-4d noise=%.3f n_sub=%d | node: %s | subjects: %s" % (
        sc["family"], sc["seed"], sc["tick_seconds"], sc["duration_seconds"], sc["noise"],
        len(sc["subjects"]), couplings, subs)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--family", required=True, help="one of %s, or all" % ", ".join(FAMILIES))
    ap.add_argument("--count", type=int, default=1, help="scenarios per family (seeds S..S+N-1)")
    ap.add_argument("--seed", type=int, default=0, help="first seed")
    ap.add_argument("--out", default="ladder-study/data/scenarios")
    ap.add_argument("--anonymise", action="store_true",
                    help="replace every metric/property name with a per-scenario opaque alias "
                         "(exploratory ablation)")
    ap.add_argument("--dry-run", action="store_true", help="print a summary, write nothing")
    ap.add_argument("--hidden-exact-p", type=float, default=None,
                    help="chance per draw (two per scenario) of a derived property on hidden load "
                         "with a pod's period and phase (default: the family's, FAMILY_PARAMS)")
    ap.add_argument("--ext-weight", type=float, default=None,
                    help="multiplier on hidden load's weight among a derived property's drivers "
                         "(default: the family's: 6 for decoupled, else 1)")
    ap.add_argument("--derived-weights", default=None,
                    help='JSON {property: {driver: weight}} replacing entries of the DERIVED table, '
                         'e.g. \'{"memory_pressure_ratio": {"block_io_util": 0.1}}\' (0 removes a driver)')
    ap.add_argument("--contention-p", type=float, default=None,
                    help="chance per scenario of pod -> pod contention (a CPU hog raising a co-located "
                         "pod's cpu_contention_ratio and lowering its CPU share), and, independently, of a "
                         "decoy victim of hidden load (default: the family's, %.1f)" % CONTENTION_P)
    args = ap.parse_args(argv)
    fams = FAMILIES if args.family == "all" else [args.family]
    for f in fams:
        if f not in TEMPLATES:
            ap.error("unknown family %r" % f)
    try:
        weights = json.loads(args.derived_weights) if args.derived_weights else None
        params = {f: family_params(f, args.hidden_exact_p, args.ext_weight, weights, args.contention_p)
                  for f in fams}
    except ValueError as e:
        ap.error(str(e))
    out = []
    for f in fams:
        for seed in range(args.seed, args.seed + args.count):
            out.append((f, seed, generate(f, seed, params[f])))
    # the corpus-level physics check, where the batch is large enough to test
    train = [sc for f, _, sc in out if f not in HELD_OUT]
    try:
        check_level_parity(train)
    except ValueError as e:
        raise SystemExit("families.py: level parity failed: %s" % e)
    for f, seed, sc in out:
        if args.anonymise:
            sc = anonymise(sc)
        if args.dry_run:
            print(summary(sc))
        else:
            d = os.path.join(args.out, f)
            os.makedirs(d, exist_ok=True)
            with open(os.path.join(d, "%d.json" % seed), "w") as fh:
                json.dump(sc, fh, indent=2)
                fh.write("\n")
    if not args.dry_run:
        print("wrote %d scenarios under %s" % (len(out), args.out), file=sys.stderr)


if __name__ == "__main__":
    main()
