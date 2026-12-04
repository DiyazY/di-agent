"""Generate sessions.json, the machine-readable session schedule (schedule.md).

    python sessions.py [--seed 20261130] [--out sessions.json]
    python sessions.py --from-session 13 [--out sessions.json]   # keep 1..12, regenerate 13.. (logged)

Deterministic for a seed. ``sessions.json`` is not committed until the freeze (it is
published then); anything that reads it (``power.py``, ``shortcut.py``) rebuilds it in memory
from the default seed when the file is absent (``load_plans``). ``sessions`` holds the real-set sessions in run order (machine
types interleaved, so any prefix is balanced); ``rehearsal`` holds the four rehearsal
sessions (schedule.md §7), whose data never enter the real set.

Every (session, configuration) gets its own parameter draw, so planted settings do not
recur. Within one wave, periods of independent workloads are kept apart (>= 7 s, not within
3% of 1:2 or 1:3) and no planted period is a multiple of 5 s (the agent's 5 s ingest, the
30 s capture polls, Netdata's and the kubelet's 10/15 s housekeeping); only designed pairs
share a period (a clock group, a host clock) or sit 2-4 s apart (a beat pair). Pods of a
wave arrive at random offsets (gaps of 25-55 s), written into the plan.

``--from-session N`` keeps the sessions before N as they are in ``--out`` and regenerates N
and later with a seed derived from (seed, N): for a change of mix after the rehearsal or an
interim count, which is logged.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random

# machine: cores, MiB a planted memory wave may take, whether the disk is an SD card
MACHINES = {
    "rpi4": {"cores": 4, "mem_mb": 400, "sd": True},      # Raspberry Pi 4, 8 GB, SD card
    "orin8": {"cores": 6, "mem_mb": 400, "sd": False},    # reComputer J4011, Orin NX 8 GB, NVMe
    "orin16": {"cores": 8, "mem_mb": 800, "sd": False},   # reComputer J4012, Orin NX 16 GB, NVMe
}
SESSIONS_PER_MACHINE = 15      # 45 sessions generated; the count run is fixed after the rehearsal
WAVES, PER_WAVE = 3, 4
BASELINE, HOLD, GAP, TAIL = 10, 35, 2, 15   # minutes
STAGGER = (25, 55)             # seconds between consecutive pod arrivals in a wave
AVOID_DIVISOR = 5              # no planted period is a multiple of 5 s
SD_WRITE_BOUND_MB = 256        # planted disk writes per session on an SD-card node
ORIN_ONLY = {"io-wave", "squeeze", "writeback"}   # disk-write roles: never on an SD card
# CPU requests (CFS weights; collect.sh sets resources.requests.cpu from cpu_request, and
# labels.py reads them): every CPU pod states one, so the label table knows the weights
HOG_REQUEST = "1"              # a hog (contention and hog roles): one core, <= its limit
VICTIM_REQUEST = "100m"        # the contention victim: the workload's own request
SMALL_REQUEST = {"cycler": "100m", "noise": "50m", "twin": "50m", "follower": "50m"}   # the workloads' own
FOLLOWER_LIMITS = ("1500m", "2")   # the host-clock follower's CPU limit: one thread, never throttled
CAUSAL_ROLES = ("cycler", "hog", "io-wave", "io-read", "mem-wave", "squeeze", "writeback")

# Wave templates: each session runs A, B and C once (order rotates). A is the contention
# wave (oversubscribed by design), B the host-clock wave (kept under the cores, so the
# follower has no path into node pressure), C the beat/hog wave. The slot entries take a
# resource role; on an SD card only roles that do not write to the disk.
TEMPLATES = {
    "A": ["contention", "clock-group", "mem-slot", "io-slot"],
    "B": ["host-clock", "twins", "cycler", "mem-slot"],
    "C": ["beat-pair", "noise", "hog", "io-slot"],
}
SLOTS = {   # per (template, slot): the roles it rotates through, (SD card, NVMe)
    ("A", "mem-slot"): (["mem-wave"], ["writeback", "mem-wave", "squeeze"]),
    ("A", "io-slot"): (["io-read"], ["io-wave", "io-read"]),
    ("B", "mem-slot"): (["mem-wave"], ["squeeze", "writeback", "mem-wave"]),
    ("C", "io-slot"): (["io-read"], ["io-read", "io-wave", "writeback"]),
}
# The rehearsal (schedule.md §7): every role on every machine type it may run on, the
# NVMe-only roles twice.
REHEARSAL = [
    ("rpi4", {}),
    ("orin8", {("A", "mem-slot"): "writeback", ("A", "io-slot"): "io-wave",
               ("B", "mem-slot"): "squeeze", ("C", "io-slot"): "io-read"}),
    ("orin16", {("A", "mem-slot"): "squeeze", ("A", "io-slot"): "io-read",
                ("B", "mem-slot"): "writeback", ("C", "io-slot"): "io-wave"}),
    ("rpi4", {}),
]


def _clash(p: float, used: list[float]) -> bool:
    if p % AVOID_DIVISOR == 0:
        return True
    for q in used:
        if abs(p - q) < 7:
            return True
        for r in (2, 3):
            if abs(p / q - r) < 0.03 * r or abs(q / p - r) < 0.03 * r:
                return True
    return False


def _period(rng: random.Random, lo: int, hi: int, used: list[float]) -> int:
    for _ in range(1000):
        p = rng.randint(lo, hi)
        if not _clash(p, used):
            used.append(p)
            return p
    raise RuntimeError("no free period")


def _split(rng: random.Random, period: int) -> tuple[int, int]:
    on = max(10, round(period * rng.uniform(0.35, 0.65)))
    return on, period - on


def _mb(rng, lo, hi, step=50):
    return rng.randrange(lo, hi + 1, step)


def _write_rate(block_mb: float, pause: float, disk_mb_s: float) -> float:
    """MB/s of a dd-then-pause loop: a block at disk speed, then the pause."""
    return block_mb / (block_mb / disk_mb_s + pause)


def config(rng, role, cid, machine, used, partners_of_wave):
    m = MACHINES[machine]
    cores, mem_mb, sd = m["cores"], m["mem_mb"], m["sd"]
    if sd and role in ORIN_ONLY:
        raise ValueError(f"{role} writes to the disk: not on an SD-card node ({machine})")
    disk = 20.0 if sd else 400.0   # MB/s assumed for the write estimate
    pods, clock, partners, host = [], None, [], None
    hold_s = HOLD * 60

    def busy_idle(lo, hi):
        return _split(rng, _period(rng, lo, hi, used))

    if role == "cycler":
        busy, idle = busy_idle(50, 130)
        pods.append({"name": f"cycler-{cid}", "workload": "cycler", "role": "cycler",
                     "params": {"BUSY": busy, "IDLE": idle}, "cpu_limit": "1"})
    elif role == "hog":
        on, off = busy_idle(50, 130)
        threads = rng.randint(cores, cores + 2)
        limit = round(min(cores - 0.5, threads * 0.75), 1)
        pods.append({"name": f"hog-{cid}", "workload": "hog", "role": "hog",
                     "params": {"THREADS": threads, "ON": on, "OFF": off}, "cpu_limit": f"{int(limit * 1000)}m",
                     "cpu_request": HOG_REQUEST})
    elif role == "contention":
        # A steady victim (never throttled: limit above its threads) and an on/off hog whose
        # CPU, with the victim's, exceeds the cores by at least half a core: while the hog
        # runs it takes cycles the victim needs (labels.py: hog CPU -> victim stall, causal).
        # CFS shares the CPUs by weight (cpu.weight from the CPU request): with the
        # workloads' own requests (100m each) the victim's weighted share against the hog
        # would be half the cores, at or above its demand on the RPi4. So the hog requests
        # a core (HOG_REQUEST, <= its limit) and the victim keeps 100m (VICTIM_REQUEST):
        # its share, cores * 0.1 / 1.1, is far below its demand and
        # labels.contention_deficit >= 0.5 core holds by design, while the wave's requests
        # stay well inside the node's allocatable CPU.
        vt = rng.randint(*{4: (2, 3), 6: (3, 4), 8: (4, 6)}[cores])
        on, off = busy_idle(50, 130)
        threads = rng.randint(cores, cores + 2)
        lo = max(cores + 0.5 - vt, 1.0)
        limit = round(rng.uniform(lo, cores - 0.5), 1)
        pods.append({"name": f"victim-{cid}", "workload": "victim", "role": "victim",
                     "params": {"THREADS": vt}, "cpu_limit": str(vt + 1), "cpu_request": VICTIM_REQUEST})
        pods.append({"name": f"hog-{cid}", "workload": "hog", "role": "hog",
                     "params": {"THREADS": threads, "ON": on, "OFF": off}, "cpu_limit": f"{int(limit * 1000)}m",
                     "cpu_request": HOG_REQUEST})
    elif role == "io-wave":
        busy, idle = busy_idle(60, 140)
        block, pause = rng.choice([16, 24, 32]), 1
        pods.append({"name": f"io-wave-{cid}", "workload": "io-wave", "role": "io-wave",
                     "params": {"BUSY": busy, "IDLE": idle, "BLOCK_MB": block, "PAUSE": pause},
                     "write_mb_est": round(_write_rate(block, pause, disk) * busy / (busy + idle) * hold_s)})
    elif role == "io-read":
        busy, idle = busy_idle(60, 140)
        block = rng.choice([16, 24, 32]) if sd else rng.choice([64, 96, 128])
        pods.append({"name": f"io-read-{cid}", "workload": "io-wave", "role": "io-read",
                     "params": {"READ": 1, "BUSY": busy, "IDLE": idle, "BLOCK_MB": block},
                     "write_mb_est": block})
    elif role == "squeeze":
        busy, idle = busy_idle(80, 170)
        block, pause = rng.choice([96, 128, 160]), rng.choice([4, 6, 8])
        pods.append({"name": f"squeeze-{cid}", "workload": "mem-squeeze", "role": "squeeze",
                     "params": {"BUSY": busy, "IDLE": idle, "BLOCK_MB": block, "PAUSE": pause},
                     "write_mb_est": round(_write_rate(block, pause, disk) * busy / (busy + idle) * hold_s)})
    elif role == "writeback":
        busy, idle = busy_idle(80, 170)
        block = rng.choice([4, 6, 8]) if cores < 8 else rng.choice([8, 12, 16])
        pause = 1
        peak = block * math.ceil(busy / pause)
        pods.append({"name": f"writeback-{cid}", "workload": "mem-squeeze", "role": "writeback",
                     "params": {"KEEP": 1, "BUSY": busy, "IDLE": idle, "BLOCK_MB": block, "PAUSE": pause},
                     "mem_limit_mi": peak + 256,
                     "write_mb_est": round(_write_rate(block, pause, disk) * busy / (busy + idle) * hold_s)})
    elif role == "mem-wave":
        hold, free = busy_idle(80, 170)
        pods.append({"name": f"mem-wave-{cid}", "workload": "mem-wave", "role": "mem-wave",
                     "params": {"HOLD": hold, "FREE": free, "MB": _mb(rng, mem_mb // 2, mem_mb)}})
    elif role == "noise":
        partners = list(partners_of_wave)
        pods.append({"name": f"noise-{cid}", "workload": "noise", "role": "noise",
                     "params": {"MAXBUSY": rng.randint(4, 10), "MAXIDLE": rng.randint(10, 30)},
                     "cpu_limit": "200m"})
    elif role in ("twins", "clock-group"):
        period = _period(rng, 70, 160, used)
        on, _ = _split(rng, period)
        clock = f"k-{cid}"
        lim = rng.choice(["100m", "200m", "300m"])
        for half in ("a", "b"):
            pods.append({"name": f"twin-{half}-{cid}", "workload": f"twin-{half}", "role": "twin",
                         "params": {"PERIOD": period, "ON": on}, "cpu_limit": lim})
        if role == "clock-group":
            if rng.random() < 0.5:
                pods.append({"name": f"mem-clock-{cid}", "workload": "mem-wave", "role": "mem-wave",
                             "params": {"CLOCK_PERIOD": period, "CLOCK_ON": on,
                                        "MB": _mb(rng, mem_mb // 2, mem_mb)}})
            else:
                block = 32 if sd else 96
                pods.append({"name": f"io-clock-{cid}", "workload": "io-wave", "role": "io-read",
                             "params": {"READ": 1, "CLOCK_PERIOD": period, "CLOCK_ON": on, "BLOCK_MB": block},
                             "write_mb_est": block})
    elif role == "host-clock":
        # A follower pod (one unthrottled thread under a 1-core limit) on the wall clock of a
        # host-level load outside Kubernetes: a systemd unit, not allowlisted for the agent,
        # whose loops are held by CPUQuota so that their throttled time is node CPU pressure
        # while the cores stay free (labels.py: follower CPU -> node pressure, confounded).
        period = _period(rng, 70, 160, used)
        on, _ = _split(rng, period)
        clock = f"k-{cid}"
        # 1.5-2 cores of quota for one thread: CFS quota accounting can throttle a lone
        # thread at a 1-core limit, which would give the follower its own path into root PSI
        # (validate.py measures its throttled time and excludes the config if it is not ~0)
        pods.append({"name": f"follower-{cid}", "workload": "twin-a", "role": "follower",
                     "params": {"PERIOD": period, "ON": on}, "cpu_limit": rng.choice(FOLLOWER_LIMITS)})
        host = {"name": f"realset-host-{cid}", "threads": 2, "quota_pct": rng.choice([20, 30, 40, 50]),
                "period": period, "on": on}
    elif role == "beat-pair":
        p1 = _period(rng, 60, 140, used)
        p2 = p1
        for _ in range(100):
            p2 = p1 + rng.choice([2, 3, 4])
            if p2 % AVOID_DIVISOR:
                break
        used.append(p2)
        partners = [cid]
        pods.append({"name": f"cycler-{cid}", "workload": "cycler", "role": "cycler",
                     "params": {"BUSY": p1 // 2, "IDLE": p1 - p1 // 2}, "cpu_limit": "1"})
        pods.append({"name": f"mem-wave-{cid}", "workload": "mem-wave", "role": "mem-wave",
                     "params": {"HOLD": p2 // 2, "FREE": p2 - p2 // 2, "MB": _mb(rng, mem_mb // 2, mem_mb)}})
    else:
        raise ValueError(role)
    for p in pods:
        p["params"] = {k: str(v) for k, v in p["params"].items()}
        if p["role"] in SMALL_REQUEST and "cpu_limit" in p:
            p.setdefault("cpu_request", SMALL_REQUEST[p["role"]])
    out = {"config": cid, "role": role, "clock": clock, "partners": partners, "pods": pods}
    if host:
        out["host_unit"] = host
    return out


def _session(rng, sid, machine, k, overrides=None):
    """k: the session's ordinal among its machine type's sessions (wave order and slot
    choices rotate with it)."""
    sd = MACHINES[machine]["sd"]
    order = ["ABC", "BCA", "CAB"][k % 3]
    configs = []
    for w, tname in enumerate(order, 1):
        used: list[float] = []
        roles = []
        for slot in TEMPLATES[tname]:
            if slot.endswith("-slot"):
                if overrides is not None:
                    role = overrides.get((tname, slot)) or SLOTS[(tname, slot)][0][0]
                else:
                    choices = SLOTS[(tname, slot)][0 if sd else 1]
                    role = choices[(k // 3 + k) % len(choices)]
            else:
                role = slot
            roles.append(role)
        cids = [f"{sid}-w{w}c{j + 1}" for j in range(PER_WAVE)]
        causal = [c for c, r in zip(cids, roles) if r in CAUSAL_ROLES]
        cfgs = [config(rng, r, c, machine, used, causal) for r, c in zip(roles, cids)]
        t = 0   # random arrival offsets within the wave, in config order
        for c in cfgs:
            c["wave"] = w
            c["template"] = tname
            for p in c["pods"]:
                p["offset_s"] = t
                t += rng.randint(*STAGGER)
            if c.get("host_unit"):
                c["host_unit"]["offset_s"] = c["pods"][0]["offset_s"]
        configs += cfgs
    writes = sum(p.get("write_mb_est", 0) for c in configs for p in c["pods"])
    if sd and writes > SD_WRITE_BOUND_MB:
        raise ValueError(f"{sid}: planted writes {writes} MB exceed the SD bound {SD_WRITE_BOUND_MB} MB")
    return {"session": sid, "machine": machine, "baseline_min": BASELINE, "waves": WAVES,
            "hold_min": HOLD, "gap_min": GAP, "tail_min": TAIL,
            "planted_write_mb_est": writes, "configs": configs}


def _order():
    return [m for i in range(SESSIONS_PER_MACHINE) for m in MACHINES]


def build(seed: int, keep: list | None = None, from_session: int = 1) -> dict:
    rng = random.Random(seed)
    sessions = []
    for n, machine in enumerate(_order(), 1):
        sid = f"s{n:02d}-{machine}"
        if n == from_session and from_session > 1:
            rng = random.Random(f"{seed}:{from_session}")
        s = _session(rng, sid, machine, (n - 1) // len(MACHINES))
        if keep is not None and n < from_session:
            s = keep[n - 1]
        sessions.append(s)
    rrng = random.Random(f"{seed}:rehearsal")
    rehearsal = [_session(rrng, f"r{k:02d}-{m}", m, k - 1, overrides=ov)
                 for k, (m, ov) in enumerate(REHEARSAL, 1)]
    out = {"seed": seed, "generator": "ladder-study/realset/sessions.py", "sessions": sessions,
           "rehearsal": rehearsal}
    if from_session > 1:
        out["regenerated_from_session"] = from_session
    return out


DEFAULT_SEED = 20261130
DEFAULT_OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sessions.json")


def load_plans(path: str = DEFAULT_OUT) -> dict:
    """The session schedule: the file at path, or, when the default file has not been
    written (it is generated, not committed, until the freeze), the same schedule built
    in memory from the default seed."""
    if path == DEFAULT_OUT and not os.path.exists(path):
        return build(DEFAULT_SEED)
    with open(path) as fh:
        return json.load(fh)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--from-session", type=int, default=1,
                    help="keep sessions before N from --out; regenerate N and later")
    a = ap.parse_args(argv)
    keep = None
    if a.from_session > 1:
        with open(a.out) as fh:
            old = json.load(fh)
        if old.get("seed") != a.seed:
            raise SystemExit(f"{a.out} was generated with seed {old.get('seed')}, not {a.seed}")
        keep = old["sessions"]
        if len(keep) < a.from_session - 1:
            raise SystemExit(f"{a.out} has only {len(keep)} sessions")
    with open(a.out, "w") as fh:
        json.dump(build(a.seed, keep, a.from_session), fh, indent=1)
        fh.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
