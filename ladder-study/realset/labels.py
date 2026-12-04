"""Ground-truth labels for the real held-out set (Task 0.10).

This module is the executable form of the label table in ``schedule.md`` §5. It labels an
ordered pair of agent property ids (``<metric>@pod:<uid>``, ``<metric>@<kind>:<id>`` or a
bare node ``<metric>``) from the session manifest: which planted pods ran, in which wave
and configuration, with which role and parameters, and the node facts the preflight
measured.

Labels follow the plan's definitions (causal = B is computed from A through a generating
link; on the testbed a planted load path across metrics, now including pod -> pod
contention and cross-resource paths). Only planted pairs and designed decoys are labelled:
a pair whose label the table does not state returns ``None`` and is excluded. Precedence is
composition > causal > confounded > spurious; the reverse of a causal or composition pair
is spurious (``semantic-map/go/internal/scripted/labels.go``).

The manifest (``build_manifest``)::

    {"session", "machine", "pod_cpus",
     "oversubscribed_waves": {"1": bool, ...},   # CPU demand of the wave >= cores - 0.5
     "psi_throttle_at_root": bool,               # preflight probe: throttled time is root CPU stall
     "ram_shmem_dims": [...], "ram_pagecache_dims": [...],   # system.ram dims (preflight probes)
     "pods": {"<uid>": {"name", "role", "config", "config_role", "wave", "clock",
                        "partners", "params", "cpu_limit", "host_quota"}}}
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Optional

COMPOSITION, CAUSAL, CONFOUNDED, SPURIOUS = "composition", "causal", "confounded", "spurious"
PRECEDENCE = {COMPOSITION: 3, CAUSAL: 2, CONFOUNDED: 1, SPURIOUS: 0}

# Pod roles (the "role" of a pod in sessions.json) and the resource of their planted load.
RESOURCE = {"cycler": "cpu", "hog": "cpu", "twin": "cpu", "noise": "cpu", "follower": "cpu",
            "victim": "cpu", "mem-wave": "memory", "writeback": "memory", "squeeze": "memory",
            "io-wave": "io", "io-read": "io"}
THROTTLED_ROLES = {"twin", "hog"}           # busy past their CPU limit by construction
DISK_ROLES = {"io-wave", "io-read", "writeback", "squeeze"}   # share the disk queue

CPU_UTIL, THR, PSI, CONT = "cpu_utilization", "cpu_throttle_ratio", "cpu_pressure_ratio", "cpu_contention_ratio"
MEM_UTIL, MEM_PSI, IO_PSI = "memory_utilization", "memory_pressure_ratio", "io_pressure_ratio"

# The pod metrics that carry each role's own planted load (or, for the victim, what it
# suffers): only these are labelled against other properties; any other metric of a pod is
# a sibling and excluded (except composition, by name).
SELF = {
    "cycler": {CPU_UTIL}, "noise": {CPU_UTIL}, "follower": {CPU_UTIL},
    "hog": {CPU_UTIL, THR}, "twin": {CPU_UTIL, THR},
    "victim": {CPU_UTIL, CONT, PSI},
    "mem-wave": {MEM_UTIL}, "writeback": {MEM_UTIL}, "squeeze": {MEM_PSI},
    "io-wave": {IO_PSI}, "io-read": {IO_PSI},
}
VICTIM_TARGETS = {CPU_UTIL, CONT, PSI}      # what a contender's CPU moves in its victim

# Node targets by name; subject-scoped device targets (disk:*) are matched on the metric.
USER, IOWAIT = "system.cpu.user", "system.cpu.iowait"
RAM_FREE = "system.ram.free"
DISK_WRITE = {"disk.io.writes", "system.io.out"}
DISK_READ = {"disk.io.reads", "system.io.in"}
DISK_UTIL = "disk.util.utilization"

# Labels that rest on a stated convention, recorded per record (``label_basis``) so the
# pre-registered sensitivity analyses can drop them.
STALL_AS_LOAD = "stall_as_load"     # a pod's io/memory stall stands for its I/O load
PSI_THROTTLE = "psi_throttle"       # throttled time counted as root CPU stall (probe)
HOST_CLOCK = "host_clock"           # confounded by the hidden host-level load


# --- structure: resources, end classes, the structural (H1) stratum ----------------------
# A port of semantic-map/go/internal/scripted/strata.go (MetricResource, EndClass,
# H1StratumOf); the table internal/scripted/testdata/h1_strata.json holds both to one
# answer (test_realset.TestStructureAgreesWithGo and Go's TestH1StratumTable).

RESOURCE_PREFIXES = (
    ("block_io", "io"), ("io_", "io"), ("system.io.", "io"), ("disk.", "io"),
    ("cpu_", "cpu"), ("system.cpu.", "cpu"), ("cpu.", "cpu"),
    ("memory_", "memory"), ("system.ram.", "memory"), ("mem.", "memory"),
    ("network_", "network"), ("system.net.", "network"), ("net.", "network"),
)
WORKLOAD_KINDS = frozenset({"pod", "container", "unit"})
DEVICE_KINDS = frozenset({"disk", "net", "cpu"})
USAGE_METRICS = {"cpu_utilization": "cpu", "memory_utilization": "memory"}
FREE_METRICS = {"cpu_idle_ratio": "cpu", "system.cpu.idle": "cpu", "memory_available_ratio": "memory",
                "system.ram.free": "memory", "mem.available": "memory"}


def metric_resource(metric: str) -> str:
    """Which resource a metric measures, by name: cpu, memory, io, network or other.
    iowait (``*.iowait``) is I/O: CPU time idle with I/O pending. ``other`` (startup and
    scheduling latency, energy, hidden ext_*) is never the same resource as anything."""
    if metric.endswith(".iowait"):
        return "io"
    for prefix, res in RESOURCE_PREFIXES:
        if metric.startswith(prefix):
            return res
    return "other"


def same_resource(a: str, b: str) -> bool:
    ra = metric_resource(a)
    return ra != "other" and ra == metric_resource(b)


def end_class(prop_id: str) -> tuple:
    """(metric, class): a bare metric is the node's ("node"); ``<metric>@<kind>:<id>`` is a
    workload's ("pod") for kinds pod, container, unit, the node side's for device kinds
    disk, net, cpu, and another subject's ("subject") otherwise."""
    if "@" not in prop_id:
        return prop_id, "node"
    metric, subject = prop_id.split("@", 1)
    kind = subject.split(":", 1)[0]
    if kind in WORKLOAD_KINDS:
        return metric, "pod"
    if kind in DEVICE_KINDS:
        return metric, "node"
    return metric, "subject"


@dataclass(frozen=True)
class End:
    metric: str
    kind: str            # "pod", "subject" (another subject kind) or "node"
    ident: Optional[str]  # pod uid / subject id, None for a node property


def parse(prop_id: str) -> End:
    if "@" not in prop_id:
        return End(prop_id, "node", None)
    metric, subject = prop_id.split("@", 1)
    kind, _, ident = subject.partition(":")
    return End(metric, "pod" if kind == "pod" else "subject", ident if kind == "pod" else subject)


def _node_target(e: End) -> bool:
    """A node property, or a device subject's (disk:*) property: the node side."""
    return e.kind == "node" or (e.kind == "subject" and e.ident.startswith("disk:"))


def _pod(manifest: Mapping, e: End) -> Optional[Mapping]:
    pc = manifest["pods"].get(e.ident) if e.kind == "pod" else None
    return pc if pc and pc.get("role") in RESOURCE else None


def _over(manifest: Mapping, *pods: Mapping) -> bool:
    """Whether the pods' CPUs were oversubscribed while these pods ran (per wave)."""
    waves = manifest.get("oversubscribed_waves")
    if waves is not None and all(p.get("wave") is not None for p in pods):
        return any(waves.get(str(p["wave"]), False) for p in pods)
    return bool(manifest.get("oversubscribed"))


def _limit_cores(limit) -> Optional[float]:
    if limit is None:
        return None
    s = str(limit)
    return float(s[:-1]) / 1000 if s.endswith("m") else float(s)


def cpu_weight(pod: Mapping) -> Optional[float]:
    """The pod's CFS weight, in cores: its CPU request (cgroup v2 cpu.weight is set from
    it), which Kubernetes defaults to the limit when only a limit is set; None for a pod
    with neither."""
    req = _limit_cores(pod.get("cpu_request"))
    return req if req is not None else _limit_cores(pod.get("cpu_limit"))


def cpu_demand(pod: Mapping) -> float:
    """Cores a CPU pod can burn at once: min(busy threads, its CPU limit)."""
    role, params = pod["role"], pod.get("params", {})
    threads = float(params.get("THREADS", {"hog": 6, "victim": 3}.get(role, 1)))
    lim = _limit_cores(pod.get("cpu_limit"))
    return threads if lim is None else min(threads, lim)


def _same_wave(manifest, p, q) -> bool:
    return p.get("wave") is None or q.get("wave") is None or p["wave"] == q["wave"]


CONTENTION_MARGIN = 0.5   # cores the victim must lose while x runs


def contention_deficit(manifest: Mapping, x: Mapping, victim: Mapping) -> float:
    """Cores the victim loses while x runs, x and the victim alone on the pod CPUs under
    CFS weighted fair sharing (work-conserving): the victim gets
    min(d_v, max(cores·w_v/(w_v + w_x), cores − d_x)) — its weighted share, or whatever
    x leaves idle — and the deficit is d_v less that. Positive only when both hold:
    d_v + d_x > cores (oversubscribed) and d_v > cores·w_v/(w_v + w_x) (the victim wants
    more than its weighted share). Weights are CPU requests (cpu_weight); a pod without
    one has no claim and gets what is left."""
    cores = float(manifest["pod_cpus"])
    dv, dx = cpu_demand(victim), cpu_demand(x)
    wv, wx = cpu_weight(victim) or 0.0, cpu_weight(x) or 0.0
    share = cores * wv / (wv + wx) if wv + wx > 0 else 0.0
    return dv - min(dv, max(share, cores - dx))


def _strong(manifest: Mapping, x: Mapping, victim: Mapping) -> bool:
    """x alone takes at least CONTENTION_MARGIN cores the victim wants while it runs
    (contention_deficit: oversubscription and CFS weighted fair share both). Pairwise is
    the stricter reading: the victim's weighted share among every CPU-demanding cgroup of
    the wave, cores·w_v/Σw, is at most its share against x alone, so a victim x alone
    crowds is crowded in the wave too; joint crowding by weaker pods is excluded."""
    return (RESOURCE[x["role"]] == "cpu" and x["role"] != "victim" and _same_wave(manifest, x, victim)
            and contention_deficit(manifest, x, victim) >= CONTENTION_MARGIN)


def _contended(manifest: Mapping, victim: Mapping) -> bool:
    return any(_strong(manifest, q, victim) for q in manifest["pods"].values()
               if q is not victim and q.get("role") in RESOURCE)


def _own(manifest: Mapping, p: Mapping, m: str, t: str):
    """The pod's own path m -> node target t: a label, None (stated uncertain: excluded) or
    False (no own path; decoy logic decides)."""
    role, res, tres = p["role"], RESOURCE[p["role"]], metric_resource(t)
    psi_thr = bool(manifest.get("psi_throttle_at_root"))
    if res == "cpu":
        if t == IOWAIT:
            return None                      # CPU load displaces iowait: no clean label
        if tres != "cpu":
            return False
        if t == USER:
            if m == CPU_UTIL:
                return CAUSAL                # busy loops are user time
            if m == THR and role in THROTTLED_ROLES:
                return CONFOUNDED            # throttling and user time: both the pod's own loop
            if role == "victim" and m in (CONT, PSI) and _contended(manifest, p):
                return CONFOUNDED            # the contender drives the stall and the user time
            return None
        if t == PSI:
            if role in THROTTLED_ROLES and m in (CPU_UTIL, THR):
                return CAUSAL if (psi_thr or _over(manifest, p)) else None
            if role == "cycler" and m == CPU_UTIL:
                return CAUSAL if _over(manifest, p) else None
            if role == "follower" and m == CPU_UTIL:
                # its own throttled time would be a path into root PSI: validate.py measures
                # it and lists the config when it is not ~0 (host_clock_excluded)
                ok = (psi_thr and p.get("host_quota") and not _over(manifest, p)
                      and p.get("config") not in manifest.get("host_clock_excluded", ()))
                return CONFOUNDED if ok else None
            if role == "victim" and m == CONT and _contended(manifest, p):
                return CAUSAL                # the root's stall counts the victim's waiting tasks
            return None
        return None
    if res == "memory":
        if tres == "cpu":
            return False if t == USER else None   # mem roles: only system.cpu.user as a decoy
        if role == "mem-wave":
            if tres == "io":
                return False
            if m != MEM_UTIL:
                return None
            if t == RAM_FREE:
                return CAUSAL
            if t in ("system.ram.used", "system.ram.cached"):
                return CAUSAL if t.rsplit(".", 1)[1] in manifest.get("ram_shmem_dims", []) else None
            return None
        if role == "writeback":
            if m != MEM_UTIL:
                return None
            if t == RAM_FREE:
                return CAUSAL                # its page cache is node memory
            if t in DISK_WRITE or t == DISK_UTIL:
                # each dd writes through with fsync: the loop writes the block to disk and
                # the clean, kept cache is what remains. The cache does not cause the writes
                # (nothing dirty is written back from it); the loop drives both.
                return CONFOUNDED
            if t in ("system.ram.used", "system.ram.cached"):
                return CAUSAL if t.rsplit(".", 1)[1] in manifest.get("ram_pagecache_dims", []) else None
            return None
        if role == "squeeze":
            if m != MEM_PSI:
                return None
            if t in DISK_WRITE or t in (DISK_UTIL, IO_PSI):
                return CAUSAL                # reclaim under its limit forces writeback
            return None
    # io roles
    if tres == "cpu" and t != IOWAIT:
        return None                          # dd burns CPU: a share mixed with a driver
    if m != IO_PSI:
        return None
    targets = (DISK_WRITE if role == "io-wave" else DISK_READ) | {DISK_UTIL, IOWAIT}
    if t in targets:
        return CAUSAL
    return False if tres == "memory" else None


def _drives(manifest: Mapping, q: Mapping, t: str) -> bool:
    """Whether q's planted load moves node target t: an own causal path, or the writeback
    loop's disk writes (its kept cache is confounded with them, but the loop moves them)."""
    if q["role"] == "writeback" and (t in DISK_WRITE or t == DISK_UTIL):
        return True
    return any(_own(manifest, q, m, t) == CAUSAL for m in SELF[q["role"]])


def _decoy(manifest: Mapping, a: End, pa: Mapping, b: End) -> Optional[str]:
    """No own path a -> b (another resource). Labelled only when b's planted mover in this
    wave is a's clock partner (confounded) or a designed independent partner (spurious)."""
    movers = [q for uid, q in manifest["pods"].items()
              if uid != a.ident and q.get("role") in RESOURCE and _same_wave(manifest, pa, q)
              and RESOURCE[q["role"]] != RESOURCE[pa["role"]] and _drives(manifest, q, b.metric)]
    if not movers:
        return None
    clock = pa.get("clock")
    if clock and any(q.get("clock") == clock for q in movers):
        return CONFOUNDED
    partners = set(pa.get("partners", ()))
    if any(q["config"] in partners for q in movers):
        return SPURIOUS
    return None


def _pod_to_node(manifest: Mapping, a: End, pa: Mapping, b: End) -> Optional[str]:
    if b.kind == "node" and a.metric == b.metric:
        return COMPOSITION                   # the proposer's rule: metricOf(from) == to
    if a.metric not in SELF[pa["role"]]:
        return None
    own = _own(manifest, pa, a.metric, b.metric)
    if own is False:
        return _decoy(manifest, a, pa, b)
    return own


def _pod_to_pod(manifest: Mapping, a: End, pa: Mapping, b: End, pb: Mapping) -> Optional[str]:
    if a.ident == b.ident or not _same_wave(manifest, pa, pb):
        return None                          # same subject; or never concurrent
    ra, rb = pa["role"], pb["role"]
    # Contention: a CPU pod strong enough to crowd the victim -> the victim's stall/share.
    if rb == "victim" and _strong(manifest, pa, pb):
        return CAUSAL if a.metric == CPU_UTIL and b.metric in VICTIM_TARGETS else None
    if ra == "victim" and _strong(manifest, pb, pa):
        return SPURIOUS if b.metric == CPU_UTIL and a.metric in VICTIM_TARGETS else None
    if ra in DISK_ROLES and rb in DISK_ROLES:
        return None                          # one's I/O stalls the other on the shared queue
    sa, sb = SELF[ra], SELF[rb]
    if pa.get("clock") and pa.get("clock") == pb.get("clock"):
        if a.metric in sa and b.metric in sb:
            return CONFOUNDED                # one wall-clock schedule; neither computes the other
        ok_a = a.metric in sa or (a.metric == PSI and ra in THROTTLED_ROLES)
        ok_b = b.metric in sb or (b.metric == PSI and rb in THROTTLED_ROLES)
        if ok_a and ok_b and not _over(manifest, pa, pb):
            return CONFOUNDED                # a throttled twin's stall is its own clock's doing
        return None
    if a.metric in sa and b.metric in sb:
        if RESOURCE[ra] == "cpu" and RESOURCE[rb] == "cpu" and _over(manifest, pa, pb):
            return None                      # one may slow the other below the contention bar
        return SPURIOUS
    return None


def ordered_label(from_id: str, to_id: str, manifest: Mapping) -> Optional[str]:
    """The label of from -> to, or None when the table does not state one."""
    a, b = parse(from_id), parse(to_id)
    pa, pb = _pod(manifest, a), _pod(manifest, b)
    if (a.kind == "pod" and not pa) or (b.kind == "pod" and not pb):
        return None                          # an unplanted pod: no truth
    if pa and pb:
        return _pod_to_pod(manifest, a, pa, b, pb)
    if pa and _node_target(b):
        return _pod_to_node(manifest, a, pa, b)
    if pb and _node_target(a):
        rev = _pod_to_node(manifest, b, pb, a)
        if rev in (COMPOSITION, CAUSAL):
            return SPURIOUS                  # the reverse of a generating link
        return rev                           # confounded / spurious are symmetric
    return None


def _best(label: str, rev: Optional[str]) -> str:
    return label if rev is None or PRECEDENCE[label] >= PRECEDENCE[rev] else rev


def cluster_key(from_id: str, to_id: str, manifest: Mapping) -> str:
    """The bootstrap's configuration key: the configuration of the pod end(s); a pod <-> pod
    pair across two configurations belongs to its wave's cross cluster ``<session>-w<k>-x``
    (one parent, so every item nests in one cluster within its session)."""
    pods = [manifest["pods"][e.ident] for e in (parse(from_id), parse(to_id))
            if e.kind == "pod" and e.ident in manifest["pods"]]
    cfgs = sorted({p["config"] for p in pods})
    if len(cfgs) == 1:
        return cfgs[0]
    waves = {p.get("wave") for p in pods}
    if len(waves) == 1 and None not in waves:
        return f"{manifest.get('session', 's')}-w{waves.pop()}-x"
    return "+".join(cfgs)


def label_candidate(from_id: str, to_id: str, undirected: bool, manifest: Mapping):
    """(label, label_reverse, config) for a candidate, or None when excluded."""
    lab = ordered_label(from_id, to_id, manifest)
    if lab is None:
        return None
    rev = ordered_label(to_id, from_id, manifest) if undirected else None
    if undirected and rev is None:
        return None
    return lab, rev, cluster_key(from_id, to_id, manifest)


def binary(label: str, rev: Optional[str]) -> int:
    """Tier-1 target: 1 iff causal (an undirected candidate takes the higher-precedence
    label of its two orders, as eval/metrics.candidate_label)."""
    return int(_best(label, rev) == CAUSAL)


def label_basis(from_id: str, to_id: str, label: str, rev: Optional[str], manifest: Mapping) -> list:
    """The conventions a label rests on (schedule.md §5, sensitivity analyses)."""
    out = set()
    best = _best(label, rev)
    for x, y in ((from_id, to_id), (to_id, from_id)):
        a, b = parse(x), parse(y)
        pa = _pod(manifest, a)
        if not pa or not _node_target(b):
            continue
        if best == CAUSAL and a.metric in (IO_PSI, MEM_PSI) and pa["role"] in ("io-wave", "io-read", "squeeze"):
            out.add(STALL_AS_LOAD)
        if (best == CAUSAL and b.metric == PSI and pa["role"] in THROTTLED_ROLES
                and not _over(manifest, pa)):
            out.add(PSI_THROTTLE)
        if best == CONFOUNDED and pa["role"] == "follower":
            out.add(HOST_CLOCK)
    return sorted(out)


# --- strata -----------------------------------------------------------------------------

H1_STRATA = ("pod_pod_same", "pod_node_same", "pod_node_cross")   # the H1 population on the real set
SINGLE_CLASS_STRATA = ("pod_pod_cross",)   # by design: no cross-resource pod -> pod path
ALL_H1_STRATA = ("pod_pod_same", "pod_pod_cross", "pod_node_same", "pod_node_cross", "node_node", "identity",
                 "other")


def h1_stratum(from_id: str, to_id: str) -> str:
    """Structural stratum, from the candidate's ids alone (never its label), identical for
    simulated and real records (labelgen writes the same field, scripted.H1StratumOf).
    The first rule that holds decides: identity (a workload's cpu/memory usage and the
    node's free/idle of that resource); other (an end of another subject kind);
    pod_pod_same/cross; pod_node_same/cross; node_node. The pod_* cells are the cells of
    the two-feature rule, so within one structure predicts nothing; H1 is tested on the
    strata listed in H1_STRATA."""
    (fm, fc), (tm, tc) = end_class(from_id), end_class(to_id)

    def identity(um, uc, nm, nc):
        return uc == "pod" and nc == "node" and um in USAGE_METRICS and FREE_METRICS.get(nm) == USAGE_METRICS[um]

    same = same_resource(fm, tm)
    if identity(fm, fc, tm, tc) or identity(tm, tc, fm, fc):
        return "identity"
    if "subject" in (fc, tc):
        return "other"
    if fc == "pod" and tc == "pod":
        return "pod_pod_same" if same else "pod_pod_cross"
    if "pod" in (fc, tc):
        return "pod_node_same" if same else "pod_node_cross"
    return "node_node"


def stratum(from_id: str, to_id: str, label: str, rev: Optional[str], manifest: Optional[Mapping] = None) -> str:
    """The eval/SCHEMA.md stratum (scripted.StratumOf's rules as they occur on a testbed),
    for per-stratum reporting comparable with the simulated sets. Label-defined, so a
    stratum here may be single-class; H1 uses ``h1_stratum``."""
    a, b = parse(from_id), parse(to_id)
    best = _best(label, rev)
    if a.kind == "pod" and b.kind == "pod":
        return "pod_pod_causal" if best == CAUSAL else "pod_pod"
    if best == COMPOSITION:
        return "composition"
    if RAM_FREE in (a.metric, b.metric) and MEM_UTIL in (a.metric, b.metric):
        return "identity"
    if best == CONFOUNDED:
        if manifest is not None and HOST_CLOCK in label_basis(from_id, to_id, label, rev, manifest):
            return "hidden_exact"
        return "shared_driver"
    return "plain"


# --- session manifest, labelling of exported records, counts ------------------------------

def build_manifest(plan: Mapping, pods_jsonl: list[Mapping], preflight: Mapping,
                   validity: Optional[Mapping] = None) -> dict:
    """The labelling manifest of one session: the plan's pods keyed by the uid the run
    recorded when each was applied, the machine's pod CPUs, per-wave oversubscription (CPU
    pods and host-level loads running at once demand at least the cores less half a core),
    the preflight's probes, and the host-clock configurations validate.py excluded (a
    follower that was throttled itself)."""
    uid_of = {p["name"]: p["uid"] for p in pods_jsonl if p.get("event") == "applied" and p.get("uid")}
    pods = {}
    host_demand: dict = {}
    for cfg in plan["configs"]:
        hu = cfg.get("host_unit")
        quota = hu["quota_pct"] / 100.0 if hu else None
        if hu:
            host_demand[str(cfg.get("wave"))] = host_demand.get(str(cfg.get("wave")), 0.0) + quota
        for p in cfg["pods"]:
            if p["name"] not in uid_of:
                continue  # never applied: nothing of it can be in the map
            pods[uid_of[p["name"]]] = {
                "name": p["name"], "role": p["role"], "config": cfg["config"],
                "config_role": cfg.get("role"), "clock": cfg.get("clock"),
                "partners": cfg.get("partners", []), "params": p.get("params", {}),
                "cpu_limit": p.get("cpu_limit"), "cpu_request": p.get("cpu_request"),
                "wave": cfg.get("wave"),
                "host_quota": quota if p["role"] == "follower" else None,
            }
    cores = float(preflight["nproc"])
    demand: dict = dict(host_demand)
    for p in pods.values():
        if RESOURCE.get(p["role"]) == "cpu":
            demand[str(p["wave"])] = demand.get(str(p["wave"]), 0.0) + cpu_demand(p)
    over = {w: d >= cores - 0.5 for w, d in demand.items()}
    return {"session": plan["session"], "machine": plan["machine"], "pod_cpus": cores,
            "oversubscribed": any(over.values()), "oversubscribed_waves": over,
            "cpu_demand_waves": demand,
            "psi_throttle_at_root": bool(preflight.get("psi_throttle_at_root", False)),
            "ram_shmem_dims": preflight.get("ram_shmem_dims", []),
            "ram_pagecache_dims": preflight.get("ram_pagecache_dims", []),
            "host_clock_excluded": sorted((validity or {}).get("host_clock_excluded", [])), "pods": pods}


def apply_labels(records: list[Mapping], manifest: Mapping) -> tuple[list[dict], dict]:
    """Label export-live records with the table; drop what it does not label."""
    out, dropped = [], {"unlabelled": 0}
    for r in records:
        res = label_candidate(r["from"], r["to"], bool(r.get("undirected")), manifest)
        if res is None:
            dropped["unlabelled"] += 1
            continue
        lab, rev, cfg = res
        h1 = h1_stratum(r["from"], r["to"])
        if r.get("h1_stratum") not in (None, h1):
            raise ValueError(f"{r.get('id')}: labelgen wrote h1_stratum {r['h1_stratum']!r}, labels.py computes "
                             f"{h1!r}: the Go and Python structural strata disagree")
        rec = dict(r)
        rec.update({"label": lab, "source": "real", "session": manifest["session"], "config": cfg,
                    "family": "real", "scenario": manifest["session"], "machine": manifest["machine"],
                    "stratum": stratum(r["from"], r["to"], lab, rev, manifest),
                    "h1_stratum": h1,
                    "label_basis": label_basis(r["from"], r["to"], lab, rev, manifest)})
        if rev is not None:
            rec["label_reverse"] = rev
        else:
            rec.pop("label_reverse", None)
        rec["id"] = f"{manifest['session']}/{r['candidate_id']}"
        rec.setdefault("seed", 0)
        out.append(rec)
    return out, dropped


def _tier1(records):
    return [r for r in records if not r.get("tier0", {}).get("settled")]


def summary(records: list[Mapping], manifests: list[Mapping]) -> dict:
    """Counts against the plan's Stop Criterion (tier-1 items: tier 0 left them open), the
    label mix per stratum, and the H1 population (tier-1 items in H1_STRATA)."""
    t1 = _tier1(records)
    pos = sum(binary(r["label"], r.get("label_reverse")) for r in t1)
    h1 = [r for r in t1 if r.get("h1_stratum") in H1_STRATA]
    h1pos = sum(binary(r["label"], r.get("label_reverse")) for r in h1)
    # A distinct planted configuration (workload set x parameter setting) counts only when
    # it produced at least one labelled tier-1 item.
    produced = {(r["session"], r["config"]) for r in t1}
    distinct = set()
    for m in manifests:
        by_cfg: dict = {}
        for p in m["pods"].values():
            by_cfg.setdefault(p["config"], []).append(
                (p["role"], tuple(sorted((k, str(v)) for k, v in p["params"].items())),
                 str(p.get("cpu_limit")), bool(p.get("clock"))))
        distinct |= {tuple(sorted(v)) for c, v in by_cfg.items() if (m["session"], c) in produced}
    mix: dict = {}
    for key in ("stratum", "h1_stratum"):
        mix[key] = {}
        for r in t1:
            d = mix[key].setdefault(r.get(key, "none"), {"n": 0, "positive": 0})
            d["n"] += 1
            d["positive"] += binary(r["label"], r.get("label_reverse"))
    sessions = {m["session"] for m in manifests}
    machines = {m["machine"].split("-")[0] for m in manifests}
    return {
        "tier1_labelled": len(t1), "tier0_labelled": len(records) - len(t1),
        "tier1_positive_share": pos / len(t1) if t1 else None,
        "h1_items": len(h1), "h1_positive_share": h1pos / len(h1) if h1 else None,
        "sessions": len(sessions), "machine_types": sorted(machines),
        "clusters_session_config": len(produced),
        "distinct_planted_settings_with_items": len(distinct),
        "labels": {k: sum(1 for r in t1 if _best(r["label"], r.get("label_reverse")) == k) for k in PRECEDENCE},
        "mix": mix,
        "stop_criterion_counts_met": bool(t1) and len(t1) >= 200 and 0.30 <= pos / len(t1) <= 0.60
        and len(sessions) >= 8 and len(machines) >= 2 and len(distinct) >= 20,
    }


def yields(records: list[Mapping], manifests: list[Mapping]) -> list[dict]:
    """Per (session, cluster): H1-eligible tier-1 items and positives, zeros included —
    what ``power.py refit`` reads. Clusters are the configurations and each wave's cross
    cluster."""
    rows: dict = {}
    for m in manifests:
        for p in m["pods"].values():
            key = (m["session"], p["config"])
            rows.setdefault(key, {"session": m["session"], "machine": m["machine"], "config": p["config"],
                                  "role": p.get("config_role") or p["role"], "wave": p.get("wave"),
                                  "items": 0, "positive": 0})
            if p.get("wave") is not None:
                x = f"{m['session']}-w{p['wave']}-x"
                rows.setdefault((m["session"], x), {"session": m["session"], "machine": m["machine"],
                                                    "config": x, "role": "cross", "wave": p["wave"],
                                                    "items": 0, "positive": 0})
    for r in _tier1(records):
        if r.get("h1_stratum") not in H1_STRATA:
            continue
        row = rows.get((r["session"], r["config"]))
        if row is None:
            continue
        row["items"] += 1
        row["positive"] += binary(r["label"], r.get("label_reverse"))
    return [rows[k] for k in sorted(rows)]


def _read_jsonl(path: str) -> list[dict]:
    import json
    with open(path) as fh:
        return [json.loads(line) for line in fh if line.strip()]


def _dataset(ds):
    import json
    import os
    recs, mans = [], []
    for f in sorted(os.listdir(os.path.join(ds, "sessions"))):
        recs += _read_jsonl(os.path.join(ds, "sessions", f))
    for f in sorted(os.listdir(os.path.join(ds, "manifests"))):
        with open(os.path.join(ds, "manifests", f)) as fh:
            mans.append(json.load(fh))
    return recs, mans


def main(argv=None) -> int:
    import argparse
    import json
    import os
    ap = argparse.ArgumentParser(description="label exported real-set records (Task 0.10)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("apply", help="label one session's export-live records")
    a.add_argument("--session-dir", required=True, help="collect.sh run output: plan.json, pods.jsonl, preflight.json")
    a.add_argument("--records", required=True, help="labelgen export-live records (JSONL, label unlabelled)")
    a.add_argument("--out", required=True)
    m = sub.add_parser("assemble", help="sessions/*.jsonl -> candidates.jsonl, sorted by id")
    m.add_argument("--dataset", required=True)
    s = sub.add_parser("summary", help="stop-criterion counts over labelled sessions (counts only)")
    s.add_argument("--dataset", required=True, help="dataset dir with sessions/*.jsonl and manifests/*.json")
    y = sub.add_parser("yields", help="per-cluster H1 item counts, for power.py refit (counts only)")
    y.add_argument("--dataset", required=True)
    y.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    if args.cmd == "apply":
        d = args.session_dir
        with open(os.path.join(d, "validity.json")) as fh:
            validity = json.load(fh)
        if not validity.get("valid"):
            raise SystemExit(f"{d}: session invalid ({validity.get('reasons')}): discard it and rerun the plan")
        with open(os.path.join(d, "plan.json")) as fh:
            plan = json.load(fh)
        with open(os.path.join(d, "preflight.json")) as fh:
            pre = json.load(fh)
        man = build_manifest(plan, _read_jsonl(os.path.join(d, "pods.jsonl")), pre, validity)
        recs, dropped = apply_labels(_read_jsonl(args.records), man)
        recs.sort(key=lambda r: r["id"])
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as fh:
            for r in recs:
                fh.write(json.dumps(r, sort_keys=True, separators=(",", ":"), ensure_ascii=False) + "\n")
        mpath = os.path.join(os.path.dirname(os.path.abspath(args.out)), "..", "manifests", plan["session"] + ".json")
        os.makedirs(os.path.dirname(mpath), exist_ok=True)
        with open(mpath, "w") as fh:
            json.dump(man, fh, indent=1, sort_keys=True)
        print(json.dumps({"session": plan["session"], "labelled": len(recs), **dropped,
                          "oversubscribed_waves": man["oversubscribed_waves"]}))
        return 0
    if args.cmd == "assemble":
        lines = []
        for f in sorted(os.listdir(os.path.join(args.dataset, "sessions"))):
            with open(os.path.join(args.dataset, "sessions", f), encoding="utf-8") as fh:
                lines += [ln for ln in fh if ln.strip()]
        lines.sort(key=lambda ln: json.loads(ln)["id"])
        ids = [json.loads(ln)["id"] for ln in lines]
        if len(ids) != len(set(ids)):
            raise SystemExit("duplicate record ids across sessions")
        with open(os.path.join(args.dataset, "candidates.jsonl"), "w", encoding="utf-8") as fh:
            fh.writelines(ln if ln.endswith("\n") else ln + "\n" for ln in lines)
        print(f"{len(lines)} records -> {os.path.join(args.dataset, 'candidates.jsonl')}")
        return 0
    recs, mans = _dataset(args.dataset)
    if args.cmd == "yields":
        with open(args.out, "w") as fh:
            json.dump(yields(recs, mans), fh, indent=1)
        return 0
    print(json.dumps(summary(recs, mans), indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
