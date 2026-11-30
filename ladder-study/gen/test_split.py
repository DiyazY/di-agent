"""Tests for split.py on a synthetic labelgen-shaped fixture.

    python3 -m unittest discover ladder-study/gen
"""

import contextlib
import io
import json
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import split as SP  # noqa: E402

TRAIN_FAMS = ("linear", "confounded", "decoupled", "churn", "lagged")
ALL_FAMS = TRAIN_FAMS + SP.HELDOUT_FAMILIES


def record(fam, scen, cand, label, undirected=False, label_reverse=None, settled=False):
    r = {"id": f"{scen}/{cand}", "candidate_id": cand, "scenario": scen, "family": fam, "seed": 1,
         "from": "a", "to": "b", "undirected": undirected, "label": label,
         "tier0": {"settled": True, "rule": "composition", "action": "confirm"} if settled else {"settled": False},
         "snapshot_id": f"{scen}.t1"}
    if undirected:
        r["label_reverse"] = label_reverse
    return r


def fixture(n_scen=20, per_scen=3):
    """{tier: [(rec, line)]}: every family, n_scen scenarios, per_scen tier-1
    candidates each (candidate ids repeat across scenarios), one tier-0 record
    per scenario."""
    data = {"tier1": [], "tier0": []}
    labels = ("causal", "confounded", "spurious")
    for fam in ALL_FAMS:
        for i in range(n_scen):
            scen = f"{fam}.{fam}-{1000 + i}.s{1000 + i}"
            for j in range(per_scen):
                und = j == 2
                r = record(fam, scen, f"p{j}", labels[(i + j) % 3], und, "spurious" if und else None)
                data["tier1"].append((r, json.dumps(r)))
            r = record(fam, scen, "comp", "composition", settled=True)
            data["tier0"].append((r, json.dumps(r)))
    return data


def scen_of(rows):
    return {r["scenario"] for r, _ in rows}


class TestSplit(unittest.TestCase):
    def test_families_and_scenarios(self):
        out, rep = SP.split(fixture())
        for tier in SP.TIERS:
            test_f = {r["family"] for r, _ in out[tier]["test"]}
            self.assertEqual(test_f, set(SP.HELDOUT_FAMILIES))
            for sp in ("train", "val"):
                self.assertFalse({r["family"] for r, _ in out[tier][sp]} & set(SP.HELDOUT_FAMILIES))
        # no scenario in two sets, across tiers too
        sets = {sp: scen_of(out["tier1"][sp]) | scen_of(out["tier0"][sp]) for sp in SP.SPLITS}
        for a in SP.SPLITS:
            for b in SP.SPLITS:
                if a < b:
                    self.assertFalse(sets[a] & sets[b], (a, b))
        # tier-0 records follow their scenario
        for sp in SP.SPLITS:
            self.assertEqual(scen_of(out["tier0"][sp]), scen_of(out["tier1"][sp]))
        # nothing lost
        self.assertEqual(sum(len(out["tier1"][sp]) for sp in SP.SPLITS), len(ALL_FAMS) * 20 * 3)
        self.assertEqual(rep["tier1_total"], len(ALL_FAMS) * 20 * 3)

    def test_val_fraction_per_family(self):
        out, rep = SP.split(fixture(n_scen=20))
        for fam in TRAIN_FAMS:
            self.assertEqual(rep["splits"]["val"]["families"][fam]["scenarios"], 1)  # 5% of 20
            self.assertEqual(rep["splits"]["train"]["families"][fam]["scenarios"], 19)
        out, rep = SP.split(fixture(n_scen=100, per_scen=1))
        self.assertEqual(rep["splits"]["val"]["scenarios"], 5 * len(TRAIN_FAMS))
        out, rep = SP.split(fixture(n_scen=100, per_scen=1), val_fraction=0.1)
        self.assertEqual(rep["splits"]["val"]["scenarios"], 10 * len(TRAIN_FAMS))

    def test_deterministic_and_seeded(self):
        a, ra = SP.split(fixture(), seed=0)
        b, rb = SP.split(fixture(), seed=0)
        self.assertEqual([l for _, l in a["tier1"]["val"]], [l for _, l in b["tier1"]["val"]])
        self.assertEqual(ra, rb)
        # independent of input order
        f = fixture()
        f["tier1"].reverse()
        c, _ = SP.split(f, seed=0)
        self.assertEqual([l for _, l in a["tier1"]["val"]], [l for _, l in c["tier1"]["val"]])
        # another seed picks other val scenarios (5 families x 20 scenarios: a collision is ~1e-7)
        d, _ = SP.split(fixture(), seed=1)
        self.assertNotEqual(scen_of(a["tier1"]["val"]), scen_of(d["tier1"]["val"]))
        self.assertEqual(SP.scenario_hash("x", 0), SP.scenario_hash("x", 0))
        self.assertTrue(0 <= SP.scenario_hash("x", 3) < 1)

    def test_cap_drops_whole_scenarios(self):
        targets = {"train": 100, "val": 1000, "test": 50}
        full, _ = SP.split(fixture(), targets=targets)
        capped, rep = SP.split(fixture(), targets=targets, cap=True)
        self.assertLessEqual(len(capped["tier1"]["train"]), 100)
        self.assertGreater(len(capped["tier1"]["train"]), 100 - 3)  # within one scenario of the target
        self.assertLessEqual(len(capped["tier1"]["test"]), 50)
        self.assertEqual(len(capped["tier1"]["val"]), len(full["tier1"]["val"]))  # under target: untouched
        for sp in SP.SPLITS:
            kept = scen_of(capped["tier1"][sp])
            self.assertTrue(kept <= scen_of(full["tier1"][sp]))
            # every kept scenario keeps all its candidates
            n_full = {s: sum(1 for r, _ in full["tier1"][sp] if r["scenario"] == s) for s in kept}
            n_cap = {s: sum(1 for r, _ in capped["tier1"][sp] if r["scenario"] == s) for s in kept}
            self.assertEqual(n_full, n_cap)
            self.assertEqual(scen_of(capped["tier0"][sp]), kept)
        self.assertGreater(rep["dropped_by_cap"]["train"], 0)
        again, _ = SP.split(fixture(), targets=targets, cap=True)
        self.assertEqual([l for _, l in again["tier1"]["train"]], [l for _, l in capped["tier1"]["train"]])

    def test_unlabelled_excluded(self):
        f = fixture(n_scen=2)
        r = record("linear", "linear.linear-1000.s1000", "u1", "unlabelled")
        r2 = record("linear", "linear.linear-1000.s1000", "u2", "causal", True, "unlabelled")
        f["tier1"] += [(r, json.dumps(r)), (r2, json.dumps(r2))]
        out, rep = SP.split(f)
        ids = {x["id"] for sp in SP.SPLITS for x, _ in out["tier1"][sp]}
        self.assertFalse({r["id"], r2["id"]} & ids)
        self.assertEqual(rep["excluded_unlabelled"], {"tier1/linear": 2})

    def test_report_label_mix_and_needs(self):
        out, rep = SP.split(fixture(n_scen=20, per_scen=3))
        tr = rep["splits"]["train"]
        self.assertEqual(sum(tr["tier1_labels"].values()), tr["tier1"])
        self.assertEqual(tr["tier1_target"], 20_000)
        self.assertEqual(tr["tier1_shortfall"], 20_000 - tr["tier1"])
        for fam in TRAIN_FAMS:
            fr = tr["families"][fam]
            self.assertEqual(sum(fr["tier1_labels"].values()), fr["tier1"])
            self.assertEqual(fr["tier0_labels"], {"composition": fr["tier0"]})
        # 3 tier-1 per scenario; train+val share 21 000 / 5 = 4200 -> 1400 scenarios, 20 made
        self.assertEqual(rep["families"]["linear"]["tier1_per_scenario"], 3.0)
        self.assertEqual(rep["families"]["linear"]["more_scenarios_needed"], 1400 - 20)
        # test 2000 / 2 = 1000 -> 334 scenarios
        self.assertEqual(rep["families"]["twin"]["more_scenarios_needed"], 334 - 20)
        self.assertEqual(rep["families"]["twin"]["role"], "test")
        # undirected candidate takes the higher-precedence label
        self.assertEqual(SP.candidate_label({"label": "spurious", "undirected": True, "label_reverse": "causal"}),
                         "causal")

    def test_errors(self):
        f = fixture(n_scen=1)
        r = record("twin", "linear.linear-1000.s1000", "x", "causal")  # same scenario, other family
        f["tier1"].append((r, json.dumps(r)))
        with self.assertRaises(SP.SplitError):
            SP.split(f)
        with tempfile.TemporaryDirectory() as d:
            real = os.path.join(d, "real", "out")
            os.makedirs(os.path.join(real, "tier1"))
            with self.assertRaises(SP.SplitError):
                SP.read_dir(real)
            with self.assertRaises(SP.SplitError):
                SP.read_dir(os.path.join(d, "nope"))
            src = os.path.join(d, "lg")
            os.makedirs(os.path.join(src, "tier1"))
            with open(os.path.join(src, "tier1", "linear.jsonl"), "w") as fh:
                fh.write(json.dumps(dict(record("linear", "s", "c", "causal"), source="real")) + "\n")
            with self.assertRaises(SP.SplitError):
                SP.read_dir(src)


class TestCLI(unittest.TestCase):
    def test_end_to_end(self):
        with tempfile.TemporaryDirectory() as d:
            src = os.path.join(d, "lg")
            data = fixture(n_scen=4)
            for tier in SP.TIERS:
                os.makedirs(os.path.join(src, tier))
                by_fam = {}
                for r, line in data[tier]:
                    by_fam.setdefault(r["family"], []).append(line)
                for fam, lines in by_fam.items():
                    with open(os.path.join(src, tier, f"{fam}.jsonl"), "w") as fh:
                        fh.write("\n".join(lines) + "\n")
            os.makedirs(os.path.join(src, "snapshots"))
            os.makedirs(os.path.join(src, "reviews"))  # tolerated, not split
            dst = os.path.join(d, "split")
            with contextlib.redirect_stdout(io.StringIO()) as so:
                self.assertEqual(SP.main(["--in", src, "--out", dst, "--seed", "3"]), 0)
            rep = json.loads(so.getvalue())
            self.assertEqual(rep["seed"], 3)
            src_lines = {line for tier in SP.TIERS for _, line in data[tier]}
            n = 0
            for tier in SP.TIERS:
                for sp in SP.SPLITS:
                    with open(os.path.join(dst, tier, f"{sp}.jsonl")) as fh:
                        lines = fh.read().splitlines()
                    self.assertTrue(set(lines) <= src_lines)  # verbatim
                    n += len(lines)
            self.assertEqual(n, len(src_lines))
            self.assertTrue(os.path.islink(os.path.join(dst, "snapshots")))
            with open(os.path.join(dst, "split.json")) as fh:
                self.assertEqual(json.load(fh)["splits"], rep["splits"])
            # re-running over an existing output is fine
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(SP.main(["--in", src, "--out", dst, "--seed", "3"]), 0)


if __name__ == "__main__":
    unittest.main()
