"""Tests for the real-set label table, schedule, design check, validity gate and power
simulation. Run:

    ladder-study/.venv/bin/python -m unittest discover ladder-study/realset
"""

import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "eval"))

import labels as L  # noqa: E402
import metrics as M  # noqa: E402
import power as P  # noqa: E402
import sessions as S  # noqa: E402
import shortcut as SC  # noqa: E402
import validate as V  # noqa: E402


GO = os.path.join(HERE, "..", "..", "semantic-map", "go")
H1_TABLE = os.path.join(GO, "internal", "scripted", "testdata", "h1_strata.json")
JOURNAL_FIXTURES = os.path.join(GO, "cmd", "labelgen", "testdata", "journals")
EXPORTLIVE_GO = os.path.join(GO, "cmd", "labelgen", "exportlive.go")
COLLECT = os.path.join(HERE, "collect.sh")
SESSIONS_TMP = None   # sessions.json regenerated for the tests (setUpModule): never the tree's


def setUpModule():
    global SESSIONS_TMP, _TMPDIR
    _TMPDIR = tempfile.mkdtemp(prefix="realset-sessions-")
    SESSIONS_TMP = os.path.join(_TMPDIR, "sessions.json")
    S.main(["--out", SESSIONS_TMP])


def tearDownModule():
    shutil.rmtree(_TMPDIR, ignore_errors=True)


def pod(metric, uid):
    return f"{metric}@pod:{uid}"


def journal_line(inc, seq, did=None, owner="node-a"):
    """One journal line as statemap writes it: the event, then its sha256 digest."""
    ev = {"owner": owner, "inc": inc, "seq": seq, "revision": seq, "at": "2026-11-30T10:00:00Z",
          "kind": "decision" if did else "observe", "target": "x", "actor": "agent"}
    if did:
        ev["decision"] = {"id": did, "at": ev["at"], "revision": seq, "kind": "review"}
    body = json.dumps(ev, separators=(",", ":")).encode()
    return (body[:-1] + b',"digest":"' + hashlib.sha256(body).hexdigest().encode() + b'"}\n').decode()


def manifest(over1=False, psi=True, cores=4):
    """Wave 1: contention, clock group with mem-clock, writeback, io-read.
    Wave 2: host-clock follower, twins, cycler, squeeze. Wave 3: beat pair, noise, hog."""
    pods = {
        "vic": {"role": "victim", "config": "c-con", "wave": 1, "params": {"THREADS": "3"}, "cpu_limit": "4",
                "cpu_request": "100m"},
        "hogc": {"role": "hog", "config": "c-con", "wave": 1, "params": {"THREADS": "5"}, "cpu_limit": "2500m",
                 "cpu_request": "1"},
        "ta": {"role": "twin", "config": "c-clk", "wave": 1, "clock": "k1", "cpu_limit": "200m"},
        "tb": {"role": "twin", "config": "c-clk", "wave": 1, "clock": "k1", "cpu_limit": "200m"},
        "mc": {"role": "mem-wave", "config": "c-clk", "wave": 1, "clock": "k1"},
        "wb": {"role": "writeback", "config": "c-wb", "wave": 1},
        "rd": {"role": "io-read", "config": "c-rd", "wave": 1},
        "fol": {"role": "follower", "config": "c-host", "wave": 2, "cpu_limit": "1", "host_quota": 0.3},
        "t2a": {"role": "twin", "config": "c-tw", "wave": 2, "clock": "k2", "cpu_limit": "100m"},
        "t2b": {"role": "twin", "config": "c-tw", "wave": 2, "clock": "k2", "cpu_limit": "100m"},
        "cyc": {"role": "cycler", "config": "c-cyc", "wave": 2, "cpu_limit": "1"},
        "sq": {"role": "squeeze", "config": "c-sq", "wave": 2},
        "bc": {"role": "cycler", "config": "c-beat", "wave": 3, "partners": ["c-beat"], "cpu_limit": "1"},
        "bm": {"role": "mem-wave", "config": "c-beat", "wave": 3, "partners": ["c-beat"]},
        "noi": {"role": "noise", "config": "c-noise", "wave": 3, "partners": ["c-hog"], "cpu_limit": "200m"},
        "hog": {"role": "hog", "config": "c-hog", "wave": 3, "params": {"THREADS": "5"}, "cpu_limit": "3500m"},
        "u-squeeze": {"role": "mem-squeeze-old", "config": "c-x", "wave": 1},
    }
    for p in pods.values():
        p.setdefault("params", {})
    return {"session": "s", "pods": pods, "pod_cpus": cores, "psi_throttle_at_root": psi,
            "oversubscribed_waves": {"1": True, "2": over1, "3": True},
            "ram_shmem_dims": ["used"], "ram_pagecache_dims": ["cached"]}


class TestLabelTable(unittest.TestCase):
    def setUp(self):
        self.m = manifest()

    def lab(self, a, b, m=None):
        return L.ordered_label(a, b, m or self.m)

    def test_composition_same_metric(self):
        self.assertEqual(self.lab(pod("cpu_utilization", "cyc"), "cpu_utilization"), L.COMPOSITION)
        self.assertEqual(self.lab(pod("cpu_contention_ratio", "vic"), "cpu_contention_ratio"), L.COMPOSITION)

    def test_same_resource_causal(self):
        self.assertEqual(self.lab(pod("cpu_utilization", "cyc"), "system.cpu.user"), L.CAUSAL)
        self.assertEqual(self.lab(pod("cpu_throttle_ratio", "ta"), "cpu_pressure_ratio"), L.CAUSAL)
        self.assertEqual(self.lab(pod("io_pressure_ratio", "rd"), "disk.io.reads@disk:mmcblk0"), L.CAUSAL)
        self.assertEqual(self.lab(pod("io_pressure_ratio", "rd"), "system.cpu.iowait"), L.CAUSAL)
        self.assertIsNone(self.lab(pod("io_pressure_ratio", "rd"), "disk.io.writes@disk:mmcblk0"))
        self.assertEqual(self.lab(pod("memory_utilization", "mc"), "system.ram.free"), L.CAUSAL)

    def test_cross_resource_causal(self):
        # reclaim-forced writeback drives the disk; the writeback pod's kept page cache is node memory
        self.assertEqual(self.lab(pod("memory_utilization", "wb"), "system.ram.cached"), L.CAUSAL)
        self.assertEqual(self.lab(pod("memory_utilization", "wb"), "system.ram.free"), L.CAUSAL)
        self.assertEqual(self.lab(pod("memory_pressure_ratio", "sq"), "system.io.out"), L.CAUSAL)
        self.assertEqual(self.lab(pod("memory_pressure_ratio", "sq"), "io_pressure_ratio"), L.CAUSAL)
        self.assertIsNone(self.lab(pod("memory_utilization", "sq"), "system.io.out"))

    def test_writeback_cache_and_disk_writes_are_confounded(self):
        # dd ... conv=fsync writes each block through: the loop drives the writes and leaves
        # clean, kept cache; the cache does not cause the writes (review M4)
        for t in ("disk.io.writes@disk:nvme0n1", "system.io.out", "disk.util.utilization@disk:nvme0n1"):
            self.assertEqual(self.lab(pod("memory_utilization", "wb"), t), L.CONFOUNDED, t)
        res = L.label_candidate("system.io.out", pod("memory_utilization", "wb"), True, self.m)
        self.assertEqual(res[:2], (L.CONFOUNDED, L.CONFOUNDED))
        self.assertEqual(L.binary(*res[:2]), 0)

    def test_same_resource_non_causal(self):
        # throttling and user time share the pod's loop
        self.assertEqual(self.lab(pod("cpu_throttle_ratio", "hog"), "system.cpu.user"), L.CONFOUNDED)
        # the contender drives both the victim's stall and node user time
        self.assertEqual(self.lab(pod("cpu_contention_ratio", "vic"), "system.cpu.user"), L.CONFOUNDED)
        self.assertEqual(self.lab(pod("cpu_contention_ratio", "vic"), "cpu_pressure_ratio"), L.CAUSAL)
        # the follower: no path into pressure, the hidden host load on its clock moves it
        self.assertEqual(self.lab(pod("cpu_utilization", "fol"), "cpu_pressure_ratio"), L.CONFOUNDED)
        self.assertEqual(self.lab(pod("cpu_utilization", "fol"), "system.cpu.user"), L.CAUSAL)
        self.assertIsNone(self.lab(pod("cpu_utilization", "fol"), "cpu_pressure_ratio", manifest(over1=True)))
        self.assertIsNone(self.lab(pod("cpu_utilization", "fol"), "cpu_pressure_ratio", manifest(psi=False)))

    def test_psi_probe_condition(self):
        # without throttled time in root PSI, a throttled pod -> pressure needs oversubscription
        m = manifest(psi=False)
        self.assertIsNone(L.ordered_label(pod("cpu_throttle_ratio", "t2a"), "cpu_pressure_ratio", m))
        self.assertEqual(L.ordered_label(pod("cpu_throttle_ratio", "ta"), "cpu_pressure_ratio", m), L.CAUSAL)
        self.assertIsNone(L.ordered_label(pod("cpu_utilization", "cyc"), "cpu_pressure_ratio", m))

    def test_contention_pod_pod_causal(self):
        res = L.label_candidate(pod("cpu_utilization", "hogc"), pod("cpu_contention_ratio", "vic"), True, self.m)
        self.assertEqual(res, (L.CAUSAL, L.SPURIOUS, "c-con"))
        self.assertEqual(L.binary(*res[:2]), 1)
        self.assertEqual(self.lab(pod("cpu_utilization", "hogc"), pod("cpu_utilization", "vic")), L.CAUSAL)
        self.assertIsNone(self.lab(pod("cpu_throttle_ratio", "hogc"), pod("cpu_contention_ratio", "vic")))
        # the twins (0.2 core) cannot crowd the victim alone: excluded in the oversubscribed wave
        self.assertIsNone(self.lab(pod("cpu_utilization", "ta"), pod("cpu_contention_ratio", "vic")))
        self.assertEqual(L.stratum(pod("cpu_utilization", "hogc"), pod("cpu_contention_ratio", "vic"),
                                   L.CAUSAL, L.SPURIOUS), "pod_pod_causal")

    def test_contention_needs_weighted_fair_share(self):
        """CFS shares the CPUs by weight (the CPU request): a hog strong enough by demand
        alone does not crowd a victim whose weighted share covers its demand (review M3)."""
        m = manifest()
        m["pods"]["vic"] = dict(m["pods"]["vic"], cpu_request=None)          # weight = its limit, 4
        m["pods"]["hogc"] = dict(m["pods"]["hogc"], cpu_limit="1500m", cpu_request=None)   # weight 1.5
        # demand 3 + 1.5 >= 4.5 (the old bar), but the victim's share 4 * 4 / 5.5 = 2.9 of 3
        self.assertAlmostEqual(L.contention_deficit(m, m["pods"]["hogc"], m["pods"]["vic"]), 3 - 2.909, places=2)
        self.assertIsNone(L.ordered_label(pod("cpu_utilization", "hogc"), pod("cpu_contention_ratio", "vic"), m))
        self.assertIsNone(L.ordered_label(pod("cpu_contention_ratio", "vic"), "cpu_pressure_ratio", m))
        # the victim at 100m: its share 4 * 0.1 / 1.6 = 0.25; it keeps what the hog leaves, 2.5
        m["pods"]["vic"]["cpu_request"] = "100m"
        self.assertAlmostEqual(L.contention_deficit(m, m["pods"]["hogc"], m["pods"]["vic"]), 0.5)
        self.assertEqual(L.ordered_label(pod("cpu_utilization", "hogc"), pod("cpu_contention_ratio", "vic"), m),
                         L.CAUSAL)
        # not oversubscribed: no deficit whatever the weights
        m["pods"]["hogc"]["cpu_limit"] = "500m"
        self.assertLessEqual(L.contention_deficit(m, m["pods"]["hogc"], m["pods"]["vic"]), 0)

    def test_follower_excluded_when_throttled(self):
        m = manifest()
        self.assertEqual(L.ordered_label(pod("cpu_utilization", "fol"), "cpu_pressure_ratio", m), L.CONFOUNDED)
        m["host_clock_excluded"] = ["c-host"]
        self.assertIsNone(L.ordered_label(pod("cpu_utilization", "fol"), "cpu_pressure_ratio", m))
        self.assertEqual(L.ordered_label(pod("cpu_utilization", "fol"), "system.cpu.user", m), L.CAUSAL)

    def test_m4_exclusions(self):
        self.assertIsNone(self.lab(pod("cpu_utilization", "cyc"), "system.cpu.iowait"))   # displacement
        self.assertIsNone(self.lab(pod("memory_utilization", "mc"), "cpu_pressure_ratio"))
        self.assertEqual(self.lab(pod("memory_utilization", "mc"), "system.cpu.user"), L.CONFOUNDED)
        self.assertIsNone(self.lab(pod("io_pressure_ratio", "rd"), pod("memory_utilization", "wb")))  # shared disk
        self.assertIsNone(self.lab(pod("memory_pressure_ratio", "sq"), pod("io_pressure_ratio", "rd")))

    def test_decoys(self):
        self.assertEqual(self.lab(pod("cpu_utilization", "ta"), "system.ram.free"), L.CONFOUNDED)
        self.assertEqual(self.lab(pod("cpu_utilization", "bc"), "system.ram.free"), L.SPURIOUS)
        self.assertEqual(self.lab(pod("memory_utilization", "bm"), "system.cpu.user"), L.SPURIOUS)
        self.assertEqual(self.lab(pod("cpu_utilization", "bc"), pod("memory_utilization", "bm")), L.SPURIOUS)
        self.assertIsNone(self.lab(pod("cpu_utilization", "cyc"), "system.io.out"))   # undesigned

    def test_twins_and_symmetric_psi(self):
        self.assertEqual(self.lab(pod("cpu_utilization", "t2a"), pod("cpu_utilization", "t2b")), L.CONFOUNDED)
        res = L.label_candidate(pod("cpu_pressure_ratio", "t2a"), pod("cpu_utilization", "t2b"), True, self.m)
        self.assertEqual(res[:2], (L.CONFOUNDED, L.CONFOUNDED))
        self.assertIsNone(L.label_candidate(pod("cpu_pressure_ratio", "t2a"), pod("cpu_utilization", "t2b"),
                                            True, manifest(over1=True)))

    def test_exclusions(self):
        self.assertIsNone(self.lab(pod("cpu_pressure_ratio", "rd"), pod("io_pressure_ratio", "rd")))
        self.assertIsNone(self.lab(pod("cpu_utilization", "unplanted"), "system.cpu.user"))
        self.assertIsNone(self.lab(pod("memory_pressure_ratio", "u-squeeze"), "system.cpu.system"))
        self.assertIsNone(self.lab("system.cpu.user", "system.ram.free"))
        self.assertIsNone(self.lab(pod("cpu_utilization", "cyc"), pod("cpu_utilization", "bc")))  # other wave

    def test_undirected_device_pair_and_basis(self):
        res = L.label_candidate("disk.io.reads@disk:mmcblk0", pod("io_pressure_ratio", "rd"), True, self.m)
        self.assertEqual(res, (L.SPURIOUS, L.CAUSAL, "c-rd"))
        self.assertEqual(L.label_basis("disk.io.reads@disk:mmcblk0", pod("io_pressure_ratio", "rd"),
                                       *res[:2], self.m), [L.STALL_AS_LOAD])
        b = L.label_basis(pod("cpu_utilization", "fol"), "cpu_pressure_ratio", L.CONFOUNDED, None, self.m)
        self.assertEqual(b, [L.HOST_CLOCK])
        self.assertEqual(L.stratum(pod("cpu_utilization", "fol"), "cpu_pressure_ratio", L.CONFOUNDED, None,
                                   self.m), "hidden_exact")

    def test_cluster_key(self):
        res = L.label_candidate(pod("cpu_utilization", "noi"), pod("memory_utilization", "bm"), True, self.m)
        self.assertEqual(res, (L.SPURIOUS, L.SPURIOUS, "s-w3-x"))
        self.assertEqual(L.cluster_key(pod("cpu_utilization", "ta"), pod("cpu_utilization", "tb"), self.m), "c-clk")

    def test_h1_stratum(self):
        self.assertEqual(L.h1_stratum(pod("cpu_utilization", "x"), "system.cpu.user"), "pod_node_same")
        self.assertEqual(L.h1_stratum("disk.io.writes@disk:sda", pod("memory_utilization", "x")), "pod_node_cross")
        self.assertEqual(L.h1_stratum(pod("cpu_utilization", "x"), pod("cpu_contention_ratio", "y")), "pod_pod_same")
        self.assertEqual(L.h1_stratum(pod("cpu_utilization", "x"), pod("memory_utilization", "y")), "pod_pod_cross")
        self.assertEqual(L.metric_resource("system.cpu.iowait"), "io")
        self.assertEqual(L.h1_stratum(pod("memory_utilization", "x"), "system.ram.free"), "identity")
        self.assertEqual(L.h1_stratum("system.cpu.user", "disk.io.writes@disk:sda"), "node_node")

    def test_apply_refuses_a_different_h1_stratum(self):
        rec = {"candidate_id": "a", "from": pod("cpu_utilization", "cyc"), "to": "system.cpu.user",
               "undirected": False, "tier0": {"settled": False}, "h1_stratum": "pod_node_cross"}
        m = dict(self.m, session="s", machine="rpi4")
        with self.assertRaises(ValueError):
            L.apply_labels([rec], m)
        out, _ = L.apply_labels([dict(rec, h1_stratum="pod_node_same")], m)
        self.assertEqual(out[0]["h1_stratum"], "pod_node_same")


class TestStructureAgreesWithGo(unittest.TestCase):
    """labels.py's structural stratum and resource mapping reproduce the table Go's
    scripted.H1StratumOf / MetricResource are held to (TestH1StratumTable)."""

    def test_shared_table(self):
        with open(H1_TABLE) as fh:
            table = json.load(fh)
        for metric, res in table["resources"].items():
            self.assertEqual(L.metric_resource(metric), res, metric)
        seen = set()
        for f, t, want in table["pairs"]:
            self.assertEqual(L.h1_stratum(f, t), want, (f, t))
            self.assertEqual(L.h1_stratum(t, f), want, (t, f))
            seen.add(want)
        self.assertEqual(seen, set(L.ALL_H1_STRATA))

    def test_labelgen_records(self):
        """Every h1_stratum labelgen wrote into the eval fixture is the one labels.py computes."""
        fx = os.path.join(HERE, "..", "eval", "testdata", "labelgen")
        n = 0
        for tier in ("tier0", "tier1"):
            for f in sorted(os.listdir(os.path.join(fx, tier))):
                with open(os.path.join(fx, tier, f)) as fh:
                    for line in fh:
                        r = json.loads(line)
                        self.assertEqual(L.h1_stratum(r["from"], r["to"]), r["h1_stratum"], r["id"])
                        n += 1
        self.assertGreater(n, 20)


PLAN = {"session": "s01-rpi4", "machine": "rpi4", "configs": [
    {"config": "c01", "role": "cycler", "wave": 1, "clock": None, "partners": [],
     "pods": [{"name": "cycler-c01", "role": "cycler", "params": {"BUSY": "31", "IDLE": "32"}, "cpu_limit": "1"}]},
    {"config": "c02", "role": "host-clock", "wave": 1, "clock": "k97", "partners": [],
     "host_unit": {"name": "realset-host-c02", "threads": 2, "quota_pct": 30, "period": 97, "on": 48},
     "pods": [{"name": "follower-c02", "role": "follower", "params": {"PERIOD": "97", "ON": "48"}, "cpu_limit": "1"}]},
    {"config": "c03", "role": "hog", "wave": 2, "clock": None, "partners": [],
     "pods": [{"name": "hog-c03", "role": "hog", "params": {"THREADS": "6", "ON": "41", "OFF": "42"},
               "cpu_limit": "3500m"}]},
    {"config": "c04", "role": "noise", "wave": 2, "clock": None, "partners": [],
     "pods": [{"name": "never-applied", "role": "noise", "params": {}}]},
]}
PODS = [{"event": "applied", "name": n, "uid": u} for n, u in
        (("cycler-c01", "u1"), ("follower-c02", "u2"), ("hog-c03", "u4"))]


class TestSessionPipeline(unittest.TestCase):
    def test_manifest(self):
        m = L.build_manifest(PLAN, PODS, {"nproc": 4, "psi_throttle_at_root": True})
        self.assertEqual(set(m["pods"]), {"u1", "u2", "u4"})
        self.assertAlmostEqual(m["cpu_demand_waves"]["1"], 1 + 1 + 0.3)   # host quota counted
        self.assertEqual(m["oversubscribed_waves"], {"1": False, "2": True})
        self.assertEqual(m["pods"]["u2"]["host_quota"], 0.3)
        self.assertEqual(m["pods"]["u2"]["config_role"], "host-clock")
        self.assertEqual(L.ordered_label(pod("cpu_utilization", "u2"), "cpu_pressure_ratio", m), L.CONFOUNDED)

    def test_apply_summary_yields(self):
        m = L.build_manifest(PLAN, PODS, {"nproc": 4, "psi_throttle_at_root": True})
        recs = [
            {"candidate_id": "a", "from": pod("cpu_utilization", "u1"), "to": "system.cpu.user",
             "undirected": False, "tier0": {"settled": False}},
            {"candidate_id": "b", "from": pod("cpu_utilization", "u2"), "to": "cpu_pressure_ratio",
             "undirected": False, "tier0": {"settled": False}},
            {"candidate_id": "c", "from": pod("cpu_utilization", "u1"), "to": "cpu_utilization",
             "undirected": False, "tier0": {"settled": True}},
            {"candidate_id": "d", "from": "system.cpu.user", "to": "system.ram.free",
             "undirected": True, "tier0": {"settled": False}},
        ]
        out, dropped = L.apply_labels(recs, m)
        self.assertEqual(dropped["unlabelled"], 1)
        by = {r["candidate_id"]: r for r in out}
        self.assertEqual(by["a"]["label"], L.CAUSAL)
        self.assertEqual((by["b"]["label"], by["b"]["stratum"], by["b"]["h1_stratum"]),
                         (L.CONFOUNDED, "hidden_exact", "pod_node_same"))
        self.assertEqual(by["b"]["label_basis"], [L.HOST_CLOCK])
        self.assertEqual(by["c"]["stratum"], "composition")
        s = L.summary(out, [m])
        self.assertEqual((s["tier1_labelled"], s["tier0_labelled"], s["h1_items"]), (2, 1, 2))
        self.assertEqual(s["distinct_planted_settings_with_items"], 2)   # the hog produced nothing
        y = {r["config"]: r for r in L.yields(out, [m])}
        self.assertEqual((y["c01"]["items"], y["c03"]["items"], y["c03"]["role"]), (1, 0, "hog"))
        self.assertIn("s01-rpi4-w2-x", y)


class TestSessions(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.d = S.build(S.DEFAULT_SEED)

    def test_written_file_is_the_build(self):
        # sessions.json is regenerated, never read from the tree (it is published at the freeze)
        with tempfile.TemporaryDirectory() as d:
            out = os.path.join(d, "sessions.json")
            S.main(["--out", out])
            with open(out) as fh:
                self.assertEqual(json.load(fh), json.loads(json.dumps(S.build(S.DEFAULT_SEED))))
            self.assertEqual(S.load_plans(out), json.loads(json.dumps(self.d)))
        old = S.DEFAULT_OUT
        try:
            S.DEFAULT_OUT = os.path.join(tempfile.gettempdir(), "no-such-dir-realset", "sessions.json")
            self.assertEqual(S.load_plans(S.DEFAULT_OUT), self.d)    # absent default: rebuilt from the seed
        finally:
            S.DEFAULT_OUT = old

    def test_gitignored(self):
        with open(os.path.join(HERE, "..", ".gitignore")) as fh:
            self.assertIn("realset/sessions.json", fh.read().split())

    def test_every_contention_config_crowds_its_victim(self):
        """By design: the hog alone takes >= 0.5 core the victim wants, under CFS weighted
        fair share (the requests the plan sets), on every machine type (review M3)."""
        for s in self.d["sessions"] + self.d["rehearsal"]:
            cores = S.MACHINES[s["machine"]]["cores"]
            for c in s["configs"]:
                if c["role"] != "contention":
                    continue
                pods = {p["role"]: dict(p, wave=c["wave"]) for p in c["pods"]}
                man = {"pod_cpus": cores, "pods": {}}
                d = L.contention_deficit(man, pods["hog"], pods["victim"])
                self.assertGreaterEqual(d, L.CONTENTION_MARGIN, (s["session"], c["config"], d))
                self.assertTrue(L._strong(man, pods["hog"], pods["victim"]))
                # requests stay inside the node: the wave's planted CPU requests
                req = sum(L._limit_cores(p.get("cpu_request")) or 0 for cc in s["configs"]
                          if cc["wave"] == c["wave"] for p in cc["pods"])
                self.assertLess(req, cores - 1, (s["session"], req))

    def test_follower_limit(self):
        for s in self.d["sessions"] + self.d["rehearsal"]:
            for c in s["configs"]:
                for p in c["pods"]:
                    if p["role"] == "follower":
                        self.assertIn(p["cpu_limit"], S.FOLLOWER_LIMITS)
                        self.assertGreaterEqual(L._limit_cores(p["cpu_limit"]), 1.5)

    def test_shape_and_rules(self):
        d = self.d
        self.assertEqual(len(d["sessions"]), 45)
        self.assertEqual([s["machine"] for s in d["sessions"][:3]], ["rpi4", "orin8", "orin16"])
        for s in d["sessions"] + d["rehearsal"]:
            self.assertEqual(len(s["configs"]), 12)
            for c in s["configs"]:
                if s["machine"] == "rpi4":
                    self.assertNotIn(c["role"], S.ORIN_ONLY)
                for p in c["pods"]:
                    for k in ("BUSY", "PERIOD", "CLOCK_PERIOD"):
                        if k in p["params"] and k != "BUSY":
                            self.assertNotEqual(int(p["params"][k]) % 5, 0)
                    if "BUSY" in p["params"] and "IDLE" in p["params"]:
                        self.assertNotEqual((int(p["params"]["BUSY"]) + int(p["params"]["IDLE"])) % 5, 0)
            if s["machine"] == "rpi4":
                self.assertLessEqual(s["planted_write_mb_est"], S.SD_WRITE_BOUND_MB)
            for w in (1, 2, 3):
                offs = [p["offset_s"] for c in s["configs"] if c["wave"] == w for p in c["pods"]]
                gaps = np.diff(offs)
                self.assertTrue(np.all((gaps >= 25) & (gaps <= 55)))

    def test_rehearsal_covers_every_role(self):
        roles = {}
        for s in self.d["rehearsal"]:
            for c in s["configs"]:
                roles.setdefault(c["role"], set()).add(s["machine"])
        self.assertEqual(set(roles), set(P.ROLES) - {"cross"})
        for r in S.ORIN_ONLY:
            self.assertEqual(roles[r], {"orin8", "orin16"})

    def test_from_session_keeps_prefix(self):
        d2 = S.build(20261130, keep=self.d["sessions"], from_session=13)
        self.assertEqual(d2["sessions"][:12], self.d["sessions"][:12])
        self.assertNotEqual(d2["sessions"][12], self.d["sessions"][12])
        self.assertEqual(d2, S.build(20261130, keep=self.d["sessions"], from_session=13))


class TestShortcut(unittest.TestCase):
    def test_structure_does_not_decide(self):
        plans = S.build(S.DEFAULT_SEED)["sessions"][:9]
        items = SC.enumerate_items(plans)
        y = np.array([it["y"] for it in items])
        rule = np.array([SC.two_feature_rule(it) for it in items])
        self.assertLess(np.mean(rule == y), 0.95)
        for st in L.H1_STRATA:
            ys = {it["y"] for it in items if it["h1"] == st}
            self.assertEqual(ys, {0, 1}, st)
        self.assertEqual({it["y"] for it in items if it["h1"] in L.SINGLE_CLASS_STRATA}, {0})


class TestValidate(unittest.TestCase):
    def _session(self, d, jump=1, restarts=0):
        def w(name, rows):
            with open(os.path.join(d, name), "w") as fh:
                fh.writelines(json.dumps(r) + "\n" for r in rows)
        with open(os.path.join(d, "plan.json"), "w") as fh:
            json.dump({"session": "s", "configs": [{"config": "c", "pods": [{"name": "p"}]}]}, fh)
        with open(os.path.join(d, "version.json"), "w") as fh:
            json.dump({"binary_commit": "abcdef1", "running_commit": "abcdef1"}, fh)
        w("phases.jsonl", [{"t": 0, "phase": "session", "event": "start", "scale": 1},
                           {"t": 300, "phase": "session", "event": "end"}])
        w("liveness.jsonl", [{"t": t, "ok": True, "pid": "42"} for t in range(0, 301, 10)])
        w("capture.jsonl", [{"t": t, "endpoint": "/state", "status": 200, "body": {}} for t in range(0, 301, 30)])
        w("pods.jsonl", [{"event": "applied", "name": "p"}, {"event": "status_after_apply", "name": "p", "phase": "Running"},
                         {"event": "deleted", "name": "p", "status_before_delete": {"restarts": restarts}}])
        os.makedirs(os.path.join(d, "journal"))
        with open(os.path.join(d, "journal", "journal.ndjson.1.g1"), "w") as fh:
            fh.writelines(journal_line(1, s) for s in range(1, 50))
        with open(os.path.join(d, "journal", "journal.ndjson"), "w") as fh:
            # seq 50 is the ticket review-1.50-... took; a jump loses events
            fh.write(journal_line(1, 49 + jump + 1, did=f"review-1.{49 + jump}-c"))
            fh.writelines(journal_line(1, s) for s in range(51 + jump, 90 + jump))
        os.makedirs(os.path.join(d, "capture", "snapshots"))
        w("capture/index.jsonl", [{"kind": "review", "inc": 1, "cycle": 1, "pass": 1},
                                  {"kind": "cycle", "inc": 1, "cycle": 1, "seq": 60, "reviews": 1}])

    def test_valid_and_invalid(self):
        with tempfile.TemporaryDirectory() as d:
            self._session(d)
            r = V.validate(d)
            self.assertTrue(r["valid"], r["reasons"])
        with tempfile.TemporaryDirectory() as d:
            self._session(d, jump=5000, restarts=2)
            r = V.validate(d)
            self.assertFalse(r["valid"])
            self.assertEqual(len(r["reasons"]), 2)
            self.assertIn("missing", " ".join(r["reasons"]))
        with tempfile.TemporaryDirectory() as d:
            self._session(d)
            shutil.rmtree(os.path.join(d, "capture"))
            r = V.validate(d)
            self.assertFalse(r["valid"])
            self.assertIn("capture", r["reasons"][0])

    def test_follower_throttle_and_contention_checks(self):
        plan = {"configs": [
            {"config": "h1", "host_unit": {"name": "realset-host-h1"},
             "pods": [{"name": "fol-1", "role": "follower"}]},
            {"config": "h2", "host_unit": {"name": "realset-host-h2"},
             "pods": [{"name": "fol-2", "role": "follower"}]},
            {"config": "h3", "host_unit": {"name": "realset-host-h3"},
             "pods": [{"name": "fol-3", "role": "follower"}]},
            {"config": "h4", "host_unit": {"name": "realset-host-h4"},
             "pods": [{"name": "fol-4", "role": "follower"}]},
            {"config": "k1", "role": "contention",
             "pods": [{"name": "vic-1", "role": "victim"}, {"name": "hog-1", "role": "hog"}]}]}
        pods = [{"event": "applied", "name": n, "uid": u} for n, u in
                (("fol-1", "f1"), ("fol-2", "f2"), ("fol-3", "f3"), ("fol-4", "f4"), ("vic-1", "v1"), ("hog-1", "g1"))]
        pods += [{"event": "deleted", "name": "fol-1", "cpu_stat": {"usage_usec": 1e6, "throttled_usec": 5e3}},
                 {"event": "deleted", "name": "fol-2", "cpu_stat": {"usage_usec": 1e6, "throttled_usec": 5e4}},
                 {"event": "deleted", "name": "fol-3", "cpu_stat": None},
                 {"event": "deleted", "name": "fol-4", "cpu_stat": None}]
        # fol-3 falls back to its cpu_throttle_ratio in /state (0.2: throttled); fol-4 is unmeasured
        states = [(t, {"cpu_throttle_ratio@pod:f3": 0.2, "cpu_utilization@pod:g1": hog,
                       "cpu_contention_ratio@pod:v1": 0.05 + 0.3 * (hog > 1)})
                  for t, hog in enumerate([0.0, 2.5, 2.4, 0.1, 2.5, 0.0])]
        excluded, warnings, shares = V.check_followers(plan, pods, states)
        self.assertEqual(excluded, ["h2", "h3", "h4"])           # 0.5% passes; 5%, 20% and unmeasured do not
        self.assertAlmostEqual(shares["h1"], 0.005)
        self.assertIsNone(shares["h4"])
        self.assertEqual(len(warnings), 3)
        w, deltas = V.check_contention(plan, pods, states)
        self.assertAlmostEqual(deltas["k1"], 0.3)
        self.assertEqual(w, [])
        flat = [(t, dict(v, **{"cpu_contention_ratio@pod:v1": 0.05})) for t, v in states]
        w, deltas = V.check_contention(plan, pods, flat)
        self.assertAlmostEqual(deltas["k1"], 0.0)
        self.assertIn("not realised", w[0])

    def test_journal_rule_agrees_with_export_live(self):
        """The shared fixtures: the gate's verdict is the fixture's, and it never passes a
        journal export-live refuses (Go: TestJournalContinuityFixtures)."""
        cases = sorted(os.listdir(JOURNAL_FIXTURES))
        self.assertGreaterEqual(len(cases), 5)
        for case in cases:
            with open(os.path.join(JOURNAL_FIXTURES, case, "expect.json")) as fh:
                want = json.load(fh)
            reasons, _ = V.check_journal(V.journal_files(os.path.join(JOURNAL_FIXTURES, case)))
            self.assertEqual(not reasons, want["validate"], (case, reasons))
            if want["validate"]:
                self.assertTrue(want["export_live"], case)

    def test_journal_files_cli(self):
        with tempfile.TemporaryDirectory() as d:
            os.makedirs(os.path.join(d, "journal"))
            for g in ("journal.ndjson.1.g10", "journal.ndjson.1.g2", "journal.ndjson.1.g1", "journal.ndjson"):
                open(os.path.join(d, "journal", g), "w").close()
            out = subprocess.run([sys.executable, os.path.join(HERE, "validate.py"), "--journal-files", d],
                                 capture_output=True, text=True, check=True).stdout.strip()
            self.assertEqual([os.path.basename(p) for p in out.split(",")],
                             ["journal.ndjson.1.g1", "journal.ndjson.1.g2", "journal.ndjson.1.g10", "journal.ndjson"])


class TestCollectScript(unittest.TestCase):
    def test_reads_param(self):
        wl = os.path.join(HERE, "..", "..", "poc", "casestudy", "workloads")
        script = ("eval \"$(sed -n '/^reads_param()/,/^}/p' %s/collect.sh)\"; cd %s; "
                  "for a in 'io-wave.yaml BUSY' 'io-wave.yaml READ' 'mem-squeeze.yaml KEEP' 'io-wave.yaml MB' "
                  "'io-wave.yaml KEEP' 'hog.yaml OFF'; do reads_param $a && echo y || echo n; done") % (HERE, wl)
        out = subprocess.run(["bash", "-c", script], capture_output=True, text=True).stdout.split()
        self.assertEqual(out, ["y", "y", "y", "n", "n", "y"])


def _exportlive_flags():
    with open(EXPORTLIVE_GO) as fh:
        src = fh.read()
    body = src[src.index("func exportLive("):]
    return set(re.findall(r'fs\.String\("([a-z-]+)"', body))


def _fake_session(d, session="s01-rpi4"):
    """A valid session directory as collect.sh run leaves it, enough for export."""
    os.makedirs(os.path.join(d, "journal"))
    for g in ("journal.ndjson.1.g2", "journal.ndjson.1.g10", "journal.ndjson.1.g1", "journal.ndjson"):
        open(os.path.join(d, "journal", g), "w").close()
    os.makedirs(os.path.join(d, "capture", "snapshots"))
    with open(os.path.join(d, "capture", "index.jsonl"), "w") as fh:
        fh.write(json.dumps({"kind": "cycle", "inc": 1, "cycle": 1, "seq": 9, "reviews": 0}) + "\n")
    plan = dict(PLAN, session=session)
    for name, obj in (("plan.json", plan), ("validity.json", {"valid": True}),
                      ("preflight.json", {"nproc": 4, "psi_throttle_at_root": True})):
        with open(os.path.join(d, name), "w") as fh:
            json.dump(obj, fh)
    with open(os.path.join(d, "pods.jsonl"), "w") as fh:
        fh.writelines(json.dumps(p) + "\n" for p in PODS)
    with open(os.path.join(d, "phases.jsonl"), "w") as fh:
        fh.write(json.dumps({"t": 0, "phase": "session", "event": "start"}) + "\n")


FAKE_LABELGEN = r"""#!/usr/bin/env bash
# stands in for labelgen export-live: logs its arguments, writes one unassigned record
[ "$2" = -h ] && exit 0
printf '%s\n' "$@" >"$FAKE_LOG"
while [ $# -gt 0 ]; do [ "$1" = -out ] && out="$2"; shift; done
mkdir -p "$out/snapshots"
echo '{"id":"s01-rpi4/a","candidate_id":"a","from":"cpu_utilization@pod:u1","to":"system.cpu.user","undirected":false,"label":"unassigned","stratum":"","h1_stratum":"pod_node_same","tier0":{"settled":false},"snapshot_id":"s01-rpi4.t000060"}' >"$out/records.jsonl"
echo '{}' >"$out/snapshots/s01-rpi4.t000060.json"
"""


@unittest.skipIf(shutil.which("jq") is None, "collect.sh needs jq")
class TestCollectExportContract(unittest.TestCase):
    """collect.sh <-> labelgen export-live: what export passes is what export-live reads."""

    def _env(self, **kw):
        return dict(os.environ, PY=sys.executable, **kw)

    def test_export_args(self):
        with tempfile.TemporaryDirectory() as d:
            sdir = os.path.join(d, "s01")
            _fake_session(sdir)
            out = subprocess.run(["bash", COLLECT, "export-args", sdir, os.path.join(d, "out")], env=self._env(),
                                 capture_output=True, text=True)
            self.assertEqual(out.returncode, 0, out.stderr)
            args = out.stdout.splitlines()
        self.assertEqual(args[0], "export-live")
        kv = dict(zip(args[1::2], args[2::2]))
        self.assertEqual(len(args), 1 + 2 * len(kv))
        flags = _exportlive_flags()
        self.assertTrue({k.lstrip("-") for k in kv} <= flags, (set(kv), flags))
        # ExportLive refuses without these
        for f in ("-session", "-journal", "-capture", "-out"):
            self.assertIn(f, kv)
        self.assertEqual(kv["-session"], "s01-rpi4")
        self.assertEqual([os.path.basename(p) for p in kv["-journal"].split(",")],
                         ["journal.ndjson.1.g1", "journal.ndjson.1.g2", "journal.ndjson.1.g10", "journal.ndjson"])
        self.assertEqual(kv["-capture"], os.path.join(sdir, "capture"))      # the directory, not capture.jsonl
        self.assertEqual(kv["-phases"], os.path.join(sdir, "phases.jsonl"))
        self.assertEqual(kv["-rules"], "composition,persistent-correlation")

    def test_export_end_to_end_with_a_fake_labelgen(self):
        with tempfile.TemporaryDirectory() as d:
            sdir, ds = os.path.join(d, "s01"), os.path.join(d, "ds")
            _fake_session(sdir)
            fake, log = os.path.join(d, "labelgen"), os.path.join(d, "args.log")
            with open(fake, "w") as fh:
                fh.write(FAKE_LABELGEN)
            os.chmod(fake, 0o755)
            env = self._env(LABELGEN=fake, FAKE_LOG=log)
            r = subprocess.run(["bash", COLLECT, "export", ds, sdir], env=env, capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stderr)
            with open(log) as fh:
                logged = fh.read().splitlines()
            with open(os.path.join(ds, "sessions", "s01-rpi4.jsonl")) as fh:
                recs = [json.loads(x) for x in fh]
            self.assertTrue(os.path.exists(os.path.join(ds, "snapshots", "s01-rpi4.t000060.json")))
            self.assertTrue(os.path.exists(os.path.join(ds, "candidates.jsonl")))
        self.assertEqual(logged[:3], ["export-live", "-session", "s01-rpi4"])
        self.assertIn("-capture", logged)
        self.assertEqual(len(recs), 1)
        self.assertEqual((recs[0]["label"], recs[0]["h1_stratum"]), (L.CAUSAL, "pod_node_same"))

    def test_config_and_teardown(self):
        with open(os.path.join(HERE, "agent-realset.yaml")) as fh:
            cfg = fh.read()
        self.assertRegex(cfg, r"\n\s+decision: \{ backend: capture, capture_dir: /var/lib/di-agent/capture,")
        script = ("CONFIG=%s/agent-realset.yaml; eval \"$(sed -n '/^cfg_value()/,/^}/p;/^cfg_rules()/,/^}/p' %s)\"; "
                  "cfg_value capture_dir; cfg_value capture_max_bytes; cfg_rules") % (HERE, COLLECT)
        out = subprocess.run(["bash", "-c", script], capture_output=True, text=True).stdout.split()
        self.assertEqual(out, ["/var/lib/di-agent/capture", "536870912", "composition,persistent-correlation"])
        with open(COLLECT) as fh:
            src = fh.read()
        self.assertIn('mv "$CAPTURE_DIR" "$OUT/capture"', src)          # teardown moves the directory off
        self.assertIn("trap 'exit 129' HUP", src)
        self.assertIn("RuntimeMaxSec", src)
        self.assertNotIn("capture.jsonl\" -phases", src)                # export never reads the HTTP poll


class TestMacroF1(unittest.TestCase):
    def test_matches_eval_metrics(self):
        rng = np.random.default_rng(0)
        for _ in range(200):
            n = int(rng.integers(1, 30))
            y = rng.random(n) < rng.random()
            p = rng.random(n) < rng.random()
            a, b = P.macro_f1(y, p), M.macro_f1(y.astype(int), p.astype(int))
            if math.isnan(b):
                self.assertTrue(math.isnan(a))
            else:
                self.assertAlmostEqual(a, b, places=12)


class TestPower(unittest.TestCase):
    def test_design_from_sessions(self):
        d = P.Design.from_sessions(6, SESSIONS_TMP)
        rows = d.schedule()
        self.assertEqual(len(rows), 6)
        self.assertTrue(all(len(r) == 15 for r in rows))   # 12 configurations + 3 cross clusters
        self.assertEqual(sum(1 for r in rows for role, _ in r if role == "contention"), 6)
        self.assertEqual(len({cid for r in rows for _, cid in r}), 90)

    def test_calibration(self):
        p = P.Params()
        d = P.Design.from_sessions(9, SESSIONS_TMP)
        w = P.role_weights(d)
        eff = P.draw_roles(np.random.default_rng(3), p)
        for target, sign in ((0.80, -1), (0.88, 1)):
            mu = P.solve_mu(target, sign, eff, w, p)
            self.assertAlmostEqual(P.population_f1(mu, sign, eff, w, p), target, places=6)

    def test_counts_may_be_zero(self):
        rng = np.random.default_rng(1)
        self.assertTrue(any(P._count(rng, 0.3, 0.0) == 0 for _ in range(50)))
        x = [P._count(rng, 4.0, 1.0) for _ in range(4000)]
        self.assertGreater(np.var(x), 2 * np.mean(x))      # overdispersed

    def test_large_sample_delta(self):
        p = P.Params(var_session=0.0, var_setting=0.2)
        d = P.Design(400, 12)
        w = P.role_weights(d)
        eff = P.draw_roles(np.random.default_rng(5), p)
        mu_b = P.solve_mu(0.80, -1, eff, w, p)
        mu_a = P.solve_mu(0.88, +1, eff, w, p)
        sim = P.simulate(np.random.default_rng(6), d, p, eff, mu_a, mu_b)
        self.assertAlmostEqual(P.macro_f1(sim.y, sim.pred_a) - P.macro_f1(sim.y, sim.pred_b), 0.08, delta=0.015)

    def test_bounds_order_and_cell(self):
        p = P.Params(delta=0.18, var_role=0.1, var_setting=0.1, var_session=0.0, f=0.1)
        d = P.Design.from_sessions(12, SESSIONS_TMP)
        w = P.role_weights(d)
        eff = P.draw_roles(np.random.default_rng(1), p)
        sim = P.simulate(np.random.default_rng(2), d, p, eff, P.solve_mu(0.98, 1, eff, w, p), P.solve_mu(0.80, -1, eff, w, p))
        t = P.run_test(sim, n_resamples=400, seed=0)
        self.assertLessEqual(t.holm1_low, t.two_sided_low)
        r = P._cell((P.Design.from_sessions(6, SESSIONS_TMP), P.Params(design_draws=4), 2, 100, 1, None, 0.0))
        self.assertEqual(r["reps"], 8)
        self.assertLessEqual(r["power_holm1_lo"], r["power_holm1"])
        self.assertLessEqual(r["power_holm1"], r["power_holm1_hi"])

    def test_refit(self):
        rows = [{"role": "hog", "items": 6, "positive": 3}, {"role": "hog", "items": 0, "positive": 0},
                {"role": "cross", "items": 1, "positive": 0}]
        roles, disp, counts = P.refit(rows)
        self.assertAlmostEqual(roles["hog"][0], (6 + 3.0) / 3)
        self.assertEqual(roles["cycler"], P.ROLES["cycler"])
        self.assertGreater(disp, 0)
        self.assertEqual(counts["hog"], {"clusters": 2, "items": 6, "positive": 3})
        with self.assertRaises(SystemExit):
            P.main(["grid", "--out-dir", "/tmp/x", "--design-draws", "4"])


if __name__ == "__main__":
    unittest.main()
