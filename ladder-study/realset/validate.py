"""The session-validity gate (schedule.md §2.3): stdlib only, runs on the node.

    python3 validate.py <session-dir>      writes <session-dir>/validity.json, exit 1 if invalid
    python3 validate.py --journal-files <session-dir>
                                           the journal generations, comma-joined, oldest first:
                                           what collect.sh export passes to export-live -journal

A session is valid when all of these hold:

1. the run started and reached its end mark (phases.jsonl ``session start`` / ``session end``)
   and was not a dry run (version.json: the pinned build, the running agent the same);
2. the agent was up throughout: every liveness poll answered, no gap between polls longer
   than 3 x their period, one main PID;
3. the capture has no gap: successful ``/state`` polls at most 3 x 30 s apart, at most 2% of
   ``/state`` polls failed;
4. the journal is continuous, by exactly the rule ``labelgen export-live`` applies
   (``cmd/labelgen/exportlive.go``: ``readJournal``, ``verifySequence``), so a session this
   gate passes is one export-live accepts: every line's digest verifies (an incomplete last
   line of a file, an agent stopped mid-write, is skipped), one owner, no sequence number
   twice, the first incarnation starting at seq 1 (a fresh map; the oldest generation
   kept), and every number from an incarnation's first to its last an event line or the
   ticket a generated decision id took (``-<inc>.<n>``). The gate is stricter in one way:
   one incarnation only (an agent restart invalidates the session). The shared fixtures
   ``semantic-map/go/cmd/labelgen/testdata/journals/`` hold both to these verdicts;
5. the capture backend's directory was copied (``capture/index.jsonl`` with at least one
   cycle line); its cap being reached is a warning (later cycles have no snapshot);
6. every planted pod was Running within 60 s of its apply and had no restart before its
   delete; every host-level unit was active when started.

An invalid session is discarded whole and rerun with the same plan into a new directory;
the discard and its reasons are logged (private log). Warnings (disk writes over the SD
budget) do not invalidate.

Two checks narrow what is labelled without invalidating the session:

- **Host-clock follower throttling.** The follower's pairs with node CPU pressure are
  labelled confounded because its lone thread, unthrottled, has no path into root PSI. Its
  throttled share is measured: ``throttled_usec / usage_usec`` from the follower's cgroup
  ``cpu.stat``, read by ``collect.sh`` just before the wave's delete, or, when that is
  missing, the mean of its ``cpu_throttle_ratio`` over the session's ``/state`` polls. Above
  ``FOLLOWER_THROTTLE_MAX`` (1%), or unmeasured, its configuration is listed in
  ``host_clock_excluded`` and ``labels.py apply`` drops its host-clock items.
- **Contention magnitude** (read in the rehearsal, schedule.md §7). For each contention
  configuration: the victim's ``cpu_contention_ratio`` over the ``/state`` polls where the
  hog's CPU is at least half its peak (hog on) less that where it is at most a fifth of its
  peak (hog off). Below ``CONTENTION_MIN_DELTA`` (0.10) it is a warning: contention is not
  realised as designed.
"""

from __future__ import annotations

import glob
import hashlib
import json
import os
import re
import sys

SD_TOTAL_WRITE_WARN_MB = 1024
FOLLOWER_THROTTLE_MAX = 0.01   # throttled share above which a follower's host-clock items are dropped
CONTENTION_MIN_DELTA = 0.10    # victim cpu_contention_ratio, hog on less hog off


def _jsonl(path):
    if not os.path.exists(path):
        return []
    out = []
    with open(path) as fh:
        for ln in fh:
            ln = ln.strip()
            if ln:
                try:
                    out.append(json.loads(ln))
                except json.JSONDecodeError:
                    out.append({"_bad": True})
    return out


def _json(path):
    try:
        with open(path) as fh:
            return json.load(fh)
    except (OSError, json.JSONDecodeError):
        return None


def journal_files(d):
    """The session's journal generations, oldest first: every rotated generation the
    watcher copied (``journal/journal.ndjson.1.g<k>``, by k), then the current file."""
    gens = sorted(glob.glob(os.path.join(d, "journal", "journal.ndjson.1.g*")),
                  key=lambda p: int(re.search(r"\.g(\d+)$", p).group(1)))
    cur = os.path.join(d, "journal", "journal.ndjson")
    return gens + ([cur] if os.path.exists(cur) else [])


DIGEST_KEY = b',"digest":"'
TICKET_RE = re.compile(r"-(\d+)\.(\d+)(?:-|$)")


def decode_journal_line(raw: bytes):
    """A journal line, its digest verified as statemap writes it (the sha256 of the line
    with the digest field cut and the brace restored), or None."""
    b = raw[:-1] if raw.endswith(b"\n") else raw
    i = b.rfind(DIGEST_KEY)
    if i < 0 or len(b) != i + len(DIGEST_KEY) + 64 + 2 or not b.endswith(b'"}'):
        return None
    body = b[:i] + b"}"
    if hashlib.sha256(body).hexdigest().encode() != b[i + len(DIGEST_KEY):i + len(DIGEST_KEY) + 64]:
        return None
    try:
        line = json.loads(body)
    except (ValueError, UnicodeDecodeError):
        return None
    return line if isinstance(line, dict) else None


def ticket_of(decision_id: str, inc: int) -> int:
    """The sequence number a decision id generated in incarnation inc took, or 0."""
    for m in TICKET_RE.finditer(decision_id or ""):
        if int(m.group(1)) == inc:
            return int(m.group(2))
    return 0


def check_journal(files):
    """(reasons, stats): export-live's continuity rule (readJournal, verifySequence),
    plus one incarnation only."""
    if not files:
        return ["no journal copied"], {}
    lines, owners, partial = [], {}, False
    for f in files:
        if "," in f:
            return [f"journal path {f} holds a comma: export-live -journal cannot name it"], {}
        with open(f, "rb") as fh:
            raws = fh.read().split(b"\n")
        # split leaves "" after a final newline; a last piece without one is incomplete
        complete = [r + b"\n" for r in raws[:-1]]
        tail = raws[-1]
        for n, raw in enumerate(complete + ([tail] if tail else []), 1):
            if raw == b"\n":
                continue                     # the recovery newline after a failed write
            ln = decode_journal_line(raw)
            if ln is None:
                if not raw.endswith(b"\n"):
                    partial = True           # an agent stopped mid-write
                    break
                return [f"{os.path.basename(f)} line {n} does not verify: the journal is damaged"], {}
            owners[ln.get("owner")] = owners.get(ln.get("owner"), 0) + 1
            lines.append(ln)
    if len(owners) > 1:
        return [f"journal holds lines of {len(owners)} owners"], {}
    if not lines:
        return ["journal holds no lines"], {}
    by_inc: dict = {}
    for ln in lines:
        inc = int(ln.get("inc", 0))
        st = by_inc.setdefault(inc, {"seen": set(), "dup": 0, "dup_first": None, "events": 0, "tickets": 0})

        def mark(n, st=st):
            if n in st["seen"]:
                st["dup"] += 1
                st["dup_first"] = st["dup_first"] or n
            st["seen"].add(n)
        mark(int(ln.get("seq", 0)))
        st["events"] += 1
        d = ln.get("decision")
        if ln.get("kind") == "decision" and isinstance(d, dict):
            t = ticket_of(d.get("id", ""), inc)
            if t > 0:
                mark(t)
                st["tickets"] += 1
    reasons, incs = [], sorted(by_inc)
    for k, inc in enumerate(incs):
        st = by_inc[inc]
        first, last = min(st["seen"]), max(st["seen"])
        st.update(first=first, last=last)
        if st["dup"]:
            reasons.append(f"incarnation {inc}: seq {st['dup_first']} appears twice ({st['dup']} duplicates)")
            continue
        if k == 0 and first != 1:
            reasons.append(f"journal starts at seq {first}, not 1: an early generation is missing")
        missing = (last - first + 1) - len(st["seen"])
        if missing:
            reasons.append(f"incarnation {inc}: {missing} seq numbers between {first} and {last} are missing: "
                           "events were lost (a generation is missing)")
    if len(incs) > 1:
        reasons.append(f"journal holds {len(incs)} incarnations: the agent restarted")
    s0 = by_inc[incs[0]]
    return reasons, {"journal_lines": len(lines), "journal_first_seq": s0.get("first"),
                     "journal_last_seq": by_inc[incs[-1]].get("last"), "journal_incarnations": len(incs),
                     "journal_tickets": sum(b["tickets"] for b in by_inc.values()),
                     "journal_partial_tail": partial, "journal_generations": len(files)}


def check_capture(d):
    """(reasons, warnings, stats) of the capture backend's directory, copied at teardown."""
    idx = os.path.join(d, "capture", "index.jsonl")
    if not os.path.exists(idx):
        return ["no capture directory (capture/index.jsonl): was loops.review.decision.backend capture?"], [], {}
    rows = _jsonl(idx)
    cycles = sum(1 for r in rows if r.get("kind") == "cycle")
    reviews = sum(1 for r in rows if r.get("kind") == "review")
    cap = any(r.get("kind") == "cap" for r in rows)
    snaps = len(glob.glob(os.path.join(d, "capture", "snapshots", "*.json")))
    reasons = [] if cycles else ["capture index has no cycle line: no review cycle was captured"]
    warnings = ["capture cap reached: later cycles have no snapshot"] if cap else []
    return reasons, warnings, {"capture_cycles": cycles, "capture_reviews": reviews, "capture_snapshots": snaps,
                               "capture_cap_reached": cap}


def _state_values(d):
    """[(t, {property id: value})] of the successful /state polls (capture.jsonl)."""
    out = []
    for c in _jsonl(os.path.join(d, "capture.jsonl")):
        e = c.get("endpoint", "")
        body = c.get("body") if (e == "/state" or e.startswith("/state?")) and c.get("status") == 200 else None
        if not isinstance(body, dict):
            continue
        props = body.get("properties") or []
        out.append((float(c.get("t", 0)), {p.get("id"): p.get("value") for p in props if isinstance(p, dict)}))
    return out


def check_followers(plan, pods, states):
    """(excluded configs, warnings, {config: throttled share or None}) for the host-clock
    followers: cpu.stat throttled_usec / usage_usec at delete, else the mean of the
    follower's cpu_throttle_ratio over the /state polls."""
    uid = {p["name"]: p.get("uid") for p in pods if p.get("event") == "applied"}
    stat = {p["name"]: p.get("cpu_stat") for p in pods if p.get("event") == "deleted"}
    excluded, warnings, shares = [], [], {}
    for c in plan.get("configs", []):
        if not c.get("host_unit"):
            continue
        for p in c["pods"]:
            if p.get("role") != "follower":
                continue
            share, cs = None, stat.get(p["name"])
            if isinstance(cs, dict) and cs.get("usage_usec") and "throttled_usec" in cs:
                share = float(cs["throttled_usec"]) / float(cs["usage_usec"])
            elif uid.get(p["name"]):
                pid = f"cpu_throttle_ratio@pod:{uid[p['name']]}"
                vals = [v[pid] for _, v in states if isinstance(v.get(pid), (int, float))]
                share = sum(vals) / len(vals) if vals else None
            shares[c["config"]] = share
            if share is None:
                excluded.append(c["config"])
                warnings.append(f"follower {p['name']}: throttled share unmeasured; host-clock items dropped")
            elif share > FOLLOWER_THROTTLE_MAX:
                excluded.append(c["config"])
                warnings.append(f"follower {p['name']}: throttled share {share:.3f} > {FOLLOWER_THROTTLE_MAX}; "
                                "host-clock items dropped")
    return sorted(set(excluded)), warnings, shares


def check_contention(plan, pods, states):
    """(warnings, {config: delta or None}): the victim's cpu_contention_ratio with the hog
    on (hog CPU >= half its peak) less with it off (<= a fifth), per contention config."""
    uid = {p["name"]: p.get("uid") for p in pods if p.get("event") == "applied"}
    warnings, deltas = [], {}
    for c in plan.get("configs", []):
        if c.get("role") != "contention":
            continue
        roles = {p["role"]: uid.get(p["name"]) for p in c["pods"]}
        hog, vic = roles.get("hog"), roles.get("victim")
        delta = None
        if hog and vic:
            hk, vk = f"cpu_utilization@pod:{hog}", f"cpu_contention_ratio@pod:{vic}"
            rows = [(v.get(hk) or 0.0, v[vk]) for _, v in states if isinstance(v.get(vk), (int, float))]
            peak = max((h for h, _ in rows), default=0.0)
            on = [x for h, x in rows if peak > 0 and h >= 0.5 * peak]
            off = [x for h, x in rows if h <= 0.2 * peak]
            if on and off:
                delta = sum(on) / len(on) - sum(off) / len(off)
        deltas[c["config"]] = delta
        if delta is None:
            warnings.append(f"contention {c['config']}: victim contention not measured (hog on and off)")
        elif delta < CONTENTION_MIN_DELTA:
            warnings.append(f"contention {c['config']}: victim cpu_contention_ratio rises {delta:.3f} with the hog "
                            f"(< {CONTENTION_MIN_DELTA}): contention not realised as designed")
    return warnings, deltas


def validate(d) -> dict:
    reasons, warnings, stats = [], [], {}
    phases = _jsonl(os.path.join(d, "phases.jsonl"))
    plan = _json(os.path.join(d, "plan.json")) or {}
    start = [p for p in phases if p.get("phase") == "session" and p.get("event") == "start"]
    end = [p for p in phases if p.get("phase") == "session" and p.get("event") == "end"]
    if not start or not end:
        reasons.append("no session start/end mark")
    scale = float(start[0].get("scale", 1)) if start else 1.0
    t0 = float(start[0]["t"]) if start else None
    t1 = float(end[0]["t"]) if end else None
    ver = _json(os.path.join(d, "version.json")) or {}
    if ver.get("dry_run"):
        reasons.append(f"dry run: {ver.get('refused_because')}")
    elif ver.get("running_commit") != ver.get("binary_commit"):
        reasons.append("running agent is not the checked binary")

    live = [x for x in _jsonl(os.path.join(d, "liveness.jsonl")) if t0 is None or float(x["t"]) >= t0 - 1]
    if t1 is not None:
        live = [x for x in live if float(x["t"]) <= t1]
    if not live:
        reasons.append("no liveness polls")
    else:
        bad = sum(not x["ok"] for x in live)
        gaps = [float(b["t"]) - float(a["t"]) for a, b in zip(live, live[1:])]
        pids = {x.get("pid") for x in live if x.get("pid") not in (None, "", "0")}
        stats.update({"liveness_polls": len(live), "liveness_failed": bad,
                      "liveness_max_gap_s": max(gaps, default=0), "agent_pids": len(pids)})
        if bad:
            reasons.append(f"agent unhealthy in {bad} polls")
        if gaps and max(gaps) > 30:
            reasons.append(f"liveness gap of {max(gaps):.0f} s")
        if len(pids) > 1:
            reasons.append("agent PID changed: it restarted")

    cap = [c for c in _jsonl(os.path.join(d, "capture.jsonl")) if c.get("endpoint") == "/state"]
    ok = [float(c["t"]) for c in cap if c.get("status") == 200 and c.get("body") is not None]
    if not ok:
        reasons.append("no successful /state capture")
    else:
        edges = ([t0] if t0 else []) + ok + ([t1] if t1 else [])
        gap = max((b - a for a, b in zip(edges, edges[1:])), default=0)
        failed = 1 - len(ok) / len(cap)
        stats.update({"capture_state_polls": len(cap), "capture_max_gap_s": gap, "capture_failed_share": failed})
        if gap > max(90.0, 90 * scale):
            reasons.append(f"capture gap of {gap:.0f} s")
        if failed > 0.02:
            reasons.append(f"{failed:.1%} of /state polls failed")

    jr, js = check_journal(journal_files(d))
    reasons += jr
    stats.update(js)
    cr, cw, cs = check_capture(d)
    reasons += cr
    warnings += cw
    stats.update(cs)

    pods = _jsonl(os.path.join(d, "pods.jsonl"))
    planned = [p["name"] for c in plan.get("configs", []) for p in c["pods"]]
    applied = {p["name"] for p in pods if p.get("event") == "applied"}
    after = {p["name"]: p for p in pods if p.get("event") == "status_after_apply"}
    deleted = {p["name"]: p.get("status_before_delete", {}) for p in pods if p.get("event") == "deleted"}
    for n in planned:
        if n not in applied:
            reasons.append(f"{n} never applied")
            continue
        if after.get(n, {}).get("phase") != "Running":
            reasons.append(f"{n} not Running within 60 s of apply")
        r = deleted.get(n, {}).get("restarts")
        if r not in (0, None):
            reasons.append(f"{n} restarted {r} times")
        if n not in deleted and end:
            reasons.append(f"{n} has no delete record")
    hosts = [c["host_unit"]["name"] for c in plan.get("configs", []) if c.get("host_unit")]
    started = {p["name"]: p for p in pods if p.get("event") == "host_started"}
    for h in hosts:
        if started.get(h, {}).get("active") != "active":
            reasons.append(f"host unit {h} not active when started")

    states = _state_values(d)
    excluded, fw, shares = check_followers(plan, pods, states)
    cw2, deltas = check_contention(plan, pods, states)
    warnings += fw + cw2
    stats.update({"follower_throttled_share": shares, "contention_delta": deltas})

    pre = _json(os.path.join(d, "preflight.json")) or {}
    endst = _jsonl(os.path.join(d, "storage_end.json"))
    try:
        s0 = pre["storage"]["/var/lib/k0s"]
        s1 = endst[-1]["storage_end"]["/var/lib/k0s"]
        mb = (s1["sectors_written"] - s0["sectors_written"]) * 512 / 2**20
        stats["device_written_mb"] = round(mb)
        stats["device_kind"] = s0["kind"]
        if s0["kind"] == "sd" and mb > SD_TOTAL_WRITE_WARN_MB:
            warnings.append(f"{mb:.0f} MB written to the SD card (budget {SD_TOTAL_WRITE_WARN_MB} MB)")
    except (KeyError, IndexError, TypeError):
        warnings.append("device writes not measured")
    return {"session": plan.get("session"), "valid": not reasons, "reasons": reasons,
            "warnings": warnings, "stats": stats, "host_clock_excluded": excluded,
            "rule": "invalid: discard the whole session, rerun the same plan into a new directory, log it"}


def main(argv=None) -> int:
    args = argv if argv is not None else sys.argv[1:]
    if args and args[0] == "--journal-files":
        files = journal_files(args[1])
        if not files or any("," in f for f in files):
            print(f"validate: no journal under {args[1]}/journal, or a path with a comma", file=sys.stderr)
            return 1
        print(",".join(files))
        return 0
    d = args[0]
    res = validate(d)
    with open(os.path.join(d, "validity.json"), "w") as fh:
        json.dump(res, fh, indent=1)
    print(json.dumps({k: res[k] for k in ("session", "valid", "reasons", "warnings")}))
    return 0 if res["valid"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
