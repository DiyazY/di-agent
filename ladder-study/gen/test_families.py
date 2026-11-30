"""Tests for families.py. Run: python3 -m unittest discover ladder-study/gen"""

import json
import os
import re
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import families as F  # noqa: E402

SCENARIO_GO = os.path.join(HERE, "..", "..", "semantic-map", "go", "internal", "scripted",
                           "scenario.go")
TYPES_GO = os.path.join(HERE, "..", "..", "semantic-map", "go", "pkg", "types", "types.go")
TRAINING = [f for f in F.FAMILIES if f not in F.HELD_OUT]
SEEDS = range(0, 12)


def struct_fields():
    """{struct name: set of json tags}, parsed from scenario.go so drift is caught."""
    with open(SCENARIO_GO) as fh:
        src = fh.read()
    out = {}
    for m in re.finditer(r"type (\w+) struct \{(.*?)\n\}", src, re.S):
        out[m.group(1)] = set(re.findall(r'json:"([^",]+)', m.group(2)))
    return out


def all_scenarios():
    for fam in F.FAMILIES:
        for seed in SEEDS:
            sc, groups = F.generate_with_groups(fam, seed)
            yield fam, seed, sc, groups


class TestFields(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fields = struct_fields()

    def test_go_structs_found(self):
        for name in ("Scenario", "Coupling", "SubjectSpec", "PropertySpec", "Expectations"):
            self.assertIn(name, self.fields, "struct %s not found in scenario.go" % name)

    def test_new_fields_declared_in_go(self):
        # family, delay_seconds, gain and hidden are emitted; scenario.go must accept them.
        self.assertIn("family", self.fields["Scenario"])
        self.assertIn("delay_seconds", self.fields["Coupling"])
        self.assertIn("gain", self.fields["Coupling"])
        self.assertIn("hidden", self.fields["SubjectSpec"])
        self.assertIn("mechanism", self.fields["Coupling"])
        self.assertIn("generator", self.fields["Scenario"])

    def test_emitted_fields_are_accepted(self):
        f = self.fields
        for fam, seed, sc, _ in all_scenarios():
            ctx = "%s/%d" % (fam, seed)
            self.assertEqual(set(sc), f["Scenario"], ctx)
            for name, c in sc["node"].items():
                self.assertLessEqual(set(c), f["Coupling"], ctx + " node " + name)
                if "gain" in c:
                    self.assertNotEqual(c["gain"], 0, ctx)   # Validate refuses an explicit 0
            for sub in sc["subjects"]:
                self.assertLessEqual(set(sub), f["SubjectSpec"], ctx)
                for ps in sub["properties"].values():
                    self.assertLessEqual(set(ps), f["PropertySpec"], ctx)
            self.assertLessEqual(set(sc["expect"]), f["Expectations"], ctx)
            self.assertEqual(sc["family"], fam)

    def test_json_roundtrip(self):
        for _, _, sc, _ in all_scenarios():
            self.assertEqual(json.loads(json.dumps(sc)), sc)


def pods(sc):
    return [s for s in sc["subjects"] if not s.get("hidden")]


class TestValidity(unittest.TestCase):
    """Mirror the rules of Scenario.Validate that a generator could break, and the
    physics the README promises."""

    def test_validate_rules(self):
        metric = re.compile(r"^[A-Za-z0-9._-]+$")
        subject = re.compile(r"^[A-Za-z0-9._-]+:[A-Za-z0-9._:-]+$")
        for fam, seed, sc, _ in all_scenarios():
            ctx = "%s/%d" % (fam, seed)
            self.assertGreater(sc["tick_seconds"], 0)
            props = set()
            ids = [s["id"] for s in sc["subjects"]]
            self.assertEqual(len(ids), len(set(ids)), ctx)
            for sub in sc["subjects"]:
                self.assertRegex(sub["id"], subject, ctx)
                self.assertTrue(sub["properties"], ctx)
                for name, ps in sub["properties"].items():
                    self.assertRegex(name, metric)
                    self.assertIn(ps["pattern"], ("constant", "ramp", "sine", "burst"))
                    props.add(name)
                if "depart" in sub:
                    self.assertGreater(sub["depart"], sub["arrive"], ctx)
                if "return" in sub:
                    self.assertGreater(sub["return"], sub["depart"], ctx)
            for name, c in sc["node"].items():
                self.assertRegex(name, metric)
                self.assertIn(c["coupling"], ("sum", "logistic", "none"))
                if c["coupling"] == "sum":
                    self.assertIn(c["of"], props, ctx)
                if c["coupling"] == "logistic":
                    self.assertGreater(c["k"], 0)
                    self.assertTrue(c["of"] in props or c["of"] in sc["node"], ctx)
                    if c["of"] in sc["node"]:
                        self.assertNotEqual(sc["node"][c["of"]]["coupling"], "logistic", ctx)

    def test_names_are_role_consistent(self):
        """Pods carry pod metrics; a node property sharing a pod metric's name is that
        metric's total (gain +1); hidden load carries only the node property it drives;
        every name is a pkg/types MetricType or one of the two free/idle names."""
        with open(TYPES_GO) as fh:
            catalogue = set(re.findall(r'MetricType = "([a-z_]+)"', fh.read()))
        allowed = catalogue | set(F.FREE_BASE)
        pod_names = set(F.POD_METRICS)
        for fam, seed, sc, _ in all_scenarios():
            ctx = "%s/%d" % (fam, seed)
            for sub in sc["subjects"]:
                for m in sub["properties"]:
                    if sub.get("hidden"):
                        # hidden load carries ext_<the node property it drives>
                        self.assertTrue(m.startswith("ext_"), ctx)
                        self.assertIn(m[4:], allowed, ctx)
                        self.assertEqual(sc["node"][m[4:]]["of"], m, ctx)
                    else:
                        self.assertIn(m, allowed, ctx)
                        self.assertIn(m, pod_names, ctx)
                        self.assertTrue(sub["id"].startswith("pod:"), ctx)
            for name, c in sc["node"].items():
                self.assertIn(name, allowed, ctx)
                self.assertNotEqual(name, "memory_admission_headroom_ratio", ctx)  # kept out of discovery
                if name in pod_names:
                    self.assertEqual((c["coupling"], c["of"], c.get("gain", 1)), ("sum", name, 1), ctx)
                if name in F.FREE_BASE:
                    self.assertEqual((c["coupling"], c.get("gain")), ("sum", -1.0), ctx)
                    self.assertIn(c["of"], pod_names, ctx)

    def test_no_redundant_totals(self):
        # at most one plain sum per subject metric: never cpu_utilization and cpu_idle_ratio
        for fam, seed, sc, _ in all_scenarios():
            ofs = [c["of"] for c in sc["node"].values() if c["coupling"] == "sum"]
            self.assertEqual(len(ofs), len(set(ofs)), "%s/%d" % (fam, seed))

    def test_physics(self):
        # check_physics: sums inside [0, 1], logistics near-linear outside saturation
        # and steep inside it, every driven node property moving.
        for fam, seed, sc, _ in all_scenarios():
            F.check_physics(sc)
            for name, c in sc["node"].items():
                if c["coupling"] == "sum":
                    raw = [c["base"] + F.gain_of(c) * v for v in F.metric_sum_series(sc, c["of"])]
                    self.assertLessEqual(max(raw), F.MAX_NODE + 1e-9, "%s/%d %s" % (fam, seed, name))
                    self.assertGreaterEqual(min(raw), 0.0, "%s/%d %s" % (fam, seed, name))

    def test_saturation_is_steep_and_training_is_not(self):
        for fam, seed, sc, _ in all_scenarios():
            for name, c in sc["node"].items():
                if c["coupling"] != "logistic":
                    continue
                xs = [F.logistic_input(sc, c, t) for t in F.ticks(sc)]
                width = max(xs) - min(xs)
                if fam == "saturation":
                    self.assertLessEqual(c["k"], 0.08 * width + 0.002, "%s/%d" % (fam, seed))
                    self.assertTrue(min(xs) < c["theta"] < max(xs), "%s/%d" % (fam, seed))
                else:
                    self.assertGreaterEqual(c["k"], 0.5 * width, "%s/%d %s" % (fam, seed, name))

    def test_negative_couplings_occur(self):
        for fam in TRAINING:
            negs = sum(1 for seed in SEEDS for c in F.generate(fam, seed)["node"].values()
                       if c.get("gain", 1) < 0)
            self.assertGreater(negs, 0, fam)

    def test_distractors_everywhere(self):
        for fam, seed, sc, _ in all_scenarios():
            ctx = "%s/%d" % (fam, seed)
            read = {c.get("of") for c in sc["node"].values()}
            unread = [m for s in pods(sc) for m in s["properties"] if m not in read]
            if fam != "confounded":   # confounded may put its unread metric in a group
                self.assertTrue(unread, ctx + ": no pod metric nothing reads")
            # at least one derived property a pod channel drives (a causal, not
            # composition, path)
            self.assertTrue(any(c["coupling"] == "logistic" for c in sc["node"].values()), ctx)


def mech(sc, name):
    return sc["node"][name]["mechanism"]


class TestMechanisms(unittest.TestCase):
    def test_every_node_property_is_tagged_consistently(self):
        for fam, seed, sc, _ in all_scenarios():
            ctx = "%s/%d" % (fam, seed)
            hidden_ofs = {m for s in sc["subjects"] if s.get("hidden") for m in s["properties"]}
            for name, c in sc["node"].items():
                m = c["mechanism"]
                self.assertIn(m, F.MECHANISMS, ctx)
                if c["coupling"] == "none":
                    self.assertEqual(m, "undriven", ctx)
                elif c["coupling"] == "sum":
                    self.assertEqual(m, "total" if F.gain_of(c) > 0 else "free_idle", ctx)
                elif c["of"].startswith("ext_"):
                    self.assertIn(m, ("hidden_exact", "hidden_other"), ctx)
                    self.assertIn(c["of"], hidden_ofs, ctx)
                else:
                    ch = sc["node"][c["of"]]["of"] if c["of"] in sc["node"] else c["of"]
                    self.assertEqual(m, "pod_obvious" if ch == F.DERIVED[name][0][0] else "pod_alternative", ctx)

    def test_hidden_drivers_are_logistics(self):
        # C1: hidden load reaches a derived property through the same logistic as a pod
        # channel, never as a plain sum (which sat at a lower level and gave it away)
        for fam, seed, sc, _ in all_scenarios():
            for name, c in sc["node"].items():
                if c["mechanism"] in F.HIDDEN_DRIVEN:
                    self.assertEqual(c["coupling"], "logistic", "%s/%d %s" % (fam, seed, name))

    def test_hidden_exact_shares_period_and_phase_only(self):
        # M1: present from the start, never departing, on the host pod's period, phase
        # and burst window, whatever the pod's own arrival or churn
        seen = 0
        for fam, seed, sc, groups in all_scenarios():
            for sub in sc["subjects"]:
                if not sub.get("hidden"):
                    continue
                (hm, ps), = sub["properties"].items()
                name = hm[4:]
                if mech(sc, name) != "hidden_exact":
                    continue
                seen += 1
                ctx = "%s/%d %s" % (fam, seed, sub["id"])
                self.assertLessEqual(sub["arrive"], 0, ctx)
                self.assertGreater(sub["arrive"], -ps["period"] - 1, ctx)
                self.assertNotIn("depart", sub, ctx)
                self.assertNotIn("return", sub, ctx)
                host = [(s, m) for pid, s, m in F.property_ids(sc)
                        if not s.get("hidden") and groups[pid] == groups["%s@%s" % (hm, sub["id"])]]
                self.assertTrue(host, ctx)
                for s, m in host:
                    self.assertEqual(F.schedule_signature(s, m), F.schedule_signature(sub, hm), ctx)
        self.assertGreater(seen, 0)

    def test_no_softirq_driver(self):
        # cpu_pressure_ratio is not driven by network receive: the node CPU total would
        # have to include that softirq time too
        self.assertNotIn("network_rx_bps", F.drivers("cpu_pressure_ratio"))
        for fam, seed, sc, _ in all_scenarios():
            c = sc["node"].get("cpu_pressure_ratio")
            if c and c["coupling"] == "logistic" and not c["of"].startswith("ext_"):
                ch = sc["node"][c["of"]]["of"] if c["of"] in sc["node"] else c["of"]
                self.assertEqual(ch, "cpu_utilization", "%s/%d" % (fam, seed))


def fake_level_scenario(name, mechanism, level):
    """A one-property scenario whose derived property sits at `level` throughout."""
    return {"tick_seconds": 10, "duration_seconds": 100, "subjects": [],
            "node": {name: {"coupling": "none", "base": level, "mechanism": mechanism}}}


class TestLevelParity(unittest.TestCase):
    def test_ks_statistic(self):
        self.assertEqual(F.ks_statistic([1, 2, 3], [1, 2, 3]), 0.0)
        self.assertEqual(F.ks_statistic([1, 2], [3, 4]), 1.0)
        self.assertAlmostEqual(F.ks_statistic([1, 2, 3, 4], [3, 4, 5, 6]), 0.5)

    def test_check_refuses_a_level_gap(self):
        pod = [fake_level_scenario("cpu_pressure_ratio", "pod_obvious", 0.30 + 0.001 * i) for i in range(20)]
        hid = [fake_level_scenario("cpu_pressure_ratio", "hidden_other", 0.12 + 0.001 * i) for i in range(20)]
        with self.assertRaises(ValueError):
            F.check_level_parity(pod + hid)
        # the same levels pass, and too few instances of a side are not tested
        same = [fake_level_scenario("cpu_pressure_ratio", "hidden_exact", 0.30 + 0.001 * i) for i in range(20)]
        self.assertEqual(len(F.check_level_parity(pod + same)), 1)
        self.assertEqual(F.check_level_parity(pod + hid[:5]), [])

    def test_training_levels_match_across_driver_types(self):
        scs = [F.generate(f, s) for f in TRAINING for s in range(100, 112)]
        rows = F.check_level_parity(scs, min_n=10)
        self.assertTrue(rows, "no derived name with both driver types")


class TestParams(unittest.TestCase):
    def test_defaults_are_recorded(self):
        for fam in F.FAMILIES:
            g = F.generate(fam, 3)["generator"]
            self.assertEqual(g["hidden_exact_p"], F.FAMILY_PARAMS[fam]["hidden_exact_p"])
            self.assertEqual(g["ext_weight"], F.FAMILY_PARAMS[fam]["ext_weight"])
            self.assertEqual(g["derived_weights"], {n: dict(o) for n, o in F.DERIVED.items()})

    def test_overrides_change_the_mix_and_are_recorded(self):
        p = F.family_params("linear", hidden_exact_p=0.0, ext_weight=0.0)
        for seed in range(6):
            sc = F.generate("linear", seed, p)
            self.assertEqual(sc["generator"]["hidden_exact_p"], 0.0)
            self.assertFalse([n for n, c in sc["node"].items() if c["mechanism"] in F.HIDDEN_DRIVEN
                              and n != "cpu_steal_ratio"])
        p = F.family_params("linear", derived_weights={"memory_pressure_ratio": {"block_io_util": 0}})
        self.assertEqual(p["derived_weights"]["memory_pressure_ratio"], {"memory_utilization": 0.5, "ext": 0.2})
        with self.assertRaises(ValueError):
            F.family_params("linear", derived_weights={"cpu_pressure_ratio": {"network_rx_bps": 1}})

    def test_cli_options(self):
        with tempfile.TemporaryDirectory() as d:
            F.main(["--family", "churn", "--count", "1", "--seed", "5", "--out", d,
                    "--hidden-exact-p", "1", "--ext-weight", "2",
                    "--derived-weights", '{"io_pressure_ratio": {"memory_utilization": 0.6}}'])
            with open(os.path.join(d, "churn", "5.json")) as fh:
                g = json.load(fh)["generator"]
            self.assertEqual((g["hidden_exact_p"], g["ext_weight"]), (1.0, 2.0))
            self.assertEqual(g["derived_weights"]["io_pressure_ratio"]["memory_utilization"], 0.6)


class TestDeterminism(unittest.TestCase):
    def test_same_seed_same_output(self):
        for fam in F.FAMILIES:
            for seed in (0, 7, 12345):
                self.assertEqual(json.dumps(F.generate(fam, seed)),
                                 json.dumps(F.generate(fam, seed)), fam)

    def test_seeds_differ(self):
        for fam in F.FAMILIES:
            self.assertNotEqual(json.dumps(F.generate(fam, 1)), json.dumps(F.generate(fam, 2)))

    def test_cli_writes_family_seed_paths(self):
        with tempfile.TemporaryDirectory() as d:
            F.main(["--family", "all", "--count", "2", "--seed", "40", "--out", d])
            for fam in F.FAMILIES:
                for seed in (40, 41):
                    p = os.path.join(d, fam, "%d.json" % seed)
                    with open(p) as fh:
                        self.assertEqual(json.load(fh), F.generate(fam, seed))


def multi_pod_groups(sc, groups):
    """{group: [(subject, metric)]} for groups spanning two or more pods."""
    out = {}
    for pid, sub, m in F.property_ids(sc):
        if not sub.get("hidden"):
            out.setdefault(groups[pid], []).append((sub["id"], m))
    return {g: v for g, v in out.items() if len({s for s, _ in v}) > 1}


class TestDrivers(unittest.TestCase):
    def test_twin_is_same_metric(self):
        for seed in SEEDS:
            sc, groups = F.generate_with_groups("twin", seed)
            # the twin pods (hidden load may join their group on their phase)
            members = [(s, m) for pid, s, m in F.property_ids(sc)
                       if groups[pid] == "shared" and not s.get("hidden")]
            self.assertGreaterEqual(len(members), 2)
            self.assertEqual(len({m for _, m in members}), 1, "twins carry one metric")
            self.assertEqual(len({F.schedule_signature(s, m) for s, m in members}), 1)
            series = [F.property_series(sc, s, m) for s, m in members]
            for other in series[1:]:
                self.assertGreater(F.pearson(series[0], other), F.SHARED_MIN_R)

    def test_training_shared_drivers_are_cross_metric(self):
        # The same metric on two subjects' one schedule is twin's structure, held out.
        for fam in TRAINING:
            for seed in SEEDS:
                sc, groups = F.generate_with_groups(fam, seed)
                for g, members in multi_pod_groups(sc, groups).items():
                    ms = [m for _, m in members]
                    self.assertEqual(len(ms), len(set(ms)), "%s/%d %s: same metric shared" % (fam, seed, g))
                    self.assertEqual(fam, "confounded", "%s/%d: multi-pod group" % (fam, seed))

    def test_confounded_has_cross_metric_group(self):
        for seed in SEEDS:
            sc, groups = F.generate_with_groups("confounded", seed)
            group = [(s, m) for pid, s, m in F.property_ids(sc) if groups[pid] == "shared"]
            self.assertGreaterEqual(len({m for _, m in group}), 2)
            self.assertEqual(len({F.schedule_signature(s, m) for s, m in group}), 1)

    def test_independent_properties_do_not_share_a_driver(self):
        for fam, seed, sc, groups in all_scenarios():
            props = F.property_ids(sc)
            for i, (pa, sa_, ma) in enumerate(props):
                for pb, sb_, mb in props[i + 1:]:
                    if groups[pa] == groups[pb]:
                        continue
                    ctx = "%s/%d %s %s" % (fam, seed, pa, pb)
                    sa, sb = F.schedule_signature(sa_, ma), F.schedule_signature(sb_, mb)
                    offset = ("constant", 0, 0, 0, 0, None, None)   # no driver (driverKey)
                    if sa != offset:
                        self.assertNotEqual(sa, sb, ctx)
                    if sa[0] != "constant" and sb[0] != "constant":
                        self.assertNotEqual(sa[1], sb[1], ctx + ": same period")
                    r = F.pearson(F.property_series(sc, sa_, ma), F.property_series(sc, sb_, mb))
                    if r is not None:
                        self.assertLess(abs(r), F.INDEPENDENT_MAX_R, ctx)

    def test_hidden_load_is_exogenous(self):
        seen = False
        for fam, seed, sc, groups in all_scenarios():
            for sub in sc["subjects"]:
                if sub.get("hidden"):
                    seen = True
                    self.assertTrue(sub["id"].startswith("ext:"))
        self.assertTrue(seen)


class TestNames(unittest.TestCase):
    def test_names_are_opaque_and_distinct(self):
        # The name reaches the agent's evidence; it must not say the family.
        names = set()
        for fam, seed, sc, _ in all_scenarios():
            self.assertRegex(sc["name"], r"^s-[0-9a-f]{10}$")
            self.assertEqual(sc["family"], fam)
            for f in F.FAMILIES:
                self.assertNotIn(f, sc["name"])
            names.add(sc["name"])
        self.assertEqual(len(names), len(F.FAMILIES) * len(SEEDS))


class TestAnonymise(unittest.TestCase):
    def test_consistent_aliases_keep_structure(self):
        for fam, seed, sc, _ in all_scenarios():
            an = F.anonymise(sc)
            ctx = "%s/%d" % (fam, seed)
            orig = {m for s in sc["subjects"] for m in s["properties"]} | set(sc["node"])
            dump = json.dumps({"node": an["node"], "subjects": an["subjects"]})
            for n in orig:
                self.assertNotIn('"%s"' % n, dump, ctx)
            for n in set(an["node"]) | {m for s in an["subjects"] for m in s["properties"]}:
                self.assertRegex(n, r"^m[0-9a-f]{6}$")
            # composition by name survives: a same-name total stays a same-name total
            same = sorted(n for n, c in sc["node"].items() if c.get("of") == n)
            same_an = [n for n, c in an["node"].items() if c.get("of") == n]
            self.assertEqual(len(same), len(same_an), ctx)
            self.assertEqual(len(an["node"]), len(sc["node"]))
            self.assertEqual([len(s["properties"]) for s in an["subjects"]],
                             [len(s["properties"]) for s in sc["subjects"]])
            self.assertEqual(an, F.anonymise(sc))   # deterministic
            self.assertEqual(an["name"], sc["name"])

    def test_cli_flag(self):
        with tempfile.TemporaryDirectory() as d:
            F.main(["--family", "linear", "--count", "1", "--seed", "3", "--out", d, "--anonymise"])
            with open(os.path.join(d, "linear", "3.json")) as fh:
                self.assertEqual(json.load(fh), F.anonymise(F.generate("linear", 3)))


class TestLagged(unittest.TestCase):
    def test_delays_are_tick_multiples_and_chain_exists(self):
        for seed in SEEDS:
            sc = F.generate("lagged", seed)
            tick = sc["tick_seconds"]
            delays = {n: c.get("delay_seconds", 0) for n, c in sc["node"].items()}
            for n, d in delays.items():
                self.assertIsInstance(d, int)
                self.assertEqual(d % tick, 0, n)
                self.assertGreaterEqual(d, 0)
                self.assertLess(d, sc["duration_seconds"])
            # subject -> node signal -> lagged derived property
            chain = [n for n, c in sc["node"].items() if c["coupling"] == "logistic" and delays[n] > 0]
            self.assertTrue(chain, "no lagged chain")

    def test_delay_only_in_lagged(self):
        for fam, seed, sc, _ in all_scenarios():
            if fam != "lagged":
                for c in sc["node"].values():
                    self.assertNotIn("delay_seconds", c, "%s/%d" % (fam, seed))


if __name__ == "__main__":
    unittest.main()
