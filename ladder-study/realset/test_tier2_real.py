"""Tests for tier2_real.py, the real tier-2 task builder (D-20).

Fixtures are synthetic only: the simulated labelgen fixture (eval/testdata/labelgen) rewritten
into the real export's shape (source/family real, sessions s01-fixture..., snapshots renamed)
under a temporary directory. No real-set file is ever read. Run:

    ladder-study/.venv/bin/python -m unittest discover -s ladder-study/realset -p 'test_tier2_real.py'
"""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "gen"))
sys.path.insert(0, os.path.join(HERE, "..", "eval"))

import harness as H  # noqa: E402
import tier2_real as R  # noqa: E402
import tier2_tasks as T  # noqa: E402

SIM = os.path.join(HERE, "..", "eval", "testdata", "labelgen")


def _read(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path: str, rows: list[dict]) -> str:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, sort_keys=True, separators=(",", ":"), ensure_ascii=False) + "\n")
    return path


def make_real_export(root: str) -> tuple[str, str]:
    """<root>/real/candidates.jsonl and <root>/real/snapshots/: the simulated fixture's tier-1
    and tier-0 records and snapshots in the real export's shape. Returns (candidates, snapshots)."""
    recs = [r for tier in ("tier1", "tier0") for name in sorted(os.listdir(os.path.join(SIM, tier)))
            for r in _read(os.path.join(SIM, tier, name))]
    scen = {s: f"s{i:02d}-fixture" for i, s in enumerate(sorted({r["scenario"] for r in recs}), 1)}

    def sid(old: str) -> str:
        s, t = old.split(".", 1)
        return f"{scen[s]}.{t}"

    out, seen = [], set()
    for r in recs:
        s = scen[r["scenario"]]
        rec = dict(r, source="real", family="real", scenario=s, session=s, seed=0, id=f"{s}/{r['candidate_id']}",
                   config=f"{s}-c1", machine="rpi4-fixture", label_basis=[], snapshot_id=sid(r["snapshot_id"]))
        if rec["id"] in seen:
            continue
        seen.add(rec["id"])
        out.append(rec)
    out.sort(key=lambda r: r["id"])
    snaps = os.path.join(root, "real", "snapshots")
    os.makedirs(snaps)
    for name in sorted(os.listdir(os.path.join(SIM, "snapshots"))):
        with open(os.path.join(SIM, "snapshots", name), encoding="utf-8") as f:
            snap = json.load(f)
        new = sid(snap["snapshot_id"])
        snap.update(snapshot_id=new, scenario=scen[snap["scenario"]], family="real", seed=0)
        with open(os.path.join(snaps, new + ".json"), "w", encoding="utf-8") as f:
            json.dump(snap, f, sort_keys=True)
    return write_jsonl(os.path.join(root, "real", "candidates.jsonl"), out), snaps


class TestTier2Real(unittest.TestCase):
    def setUp(self):
        self.root = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.root)
        self.cand, self.snaps = make_real_export(self.root)
        self.records = _read(self.cand)

    def run_cli(self, *argv) -> tuple[int, str, str]:
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            rc = R.main(list(argv))
        return rc, out.getvalue(), err.getvalue()

    def build_file(self, name="real-tier2.jsonl", *extra) -> str:
        out = os.path.join(self.root, name)
        rc, _, err = self.run_cli("--candidates", self.cand, "--out", out, *extra)
        self.assertEqual(rc, 0, err)
        return out

    # --- shapes -----------------------------------------------------------------------

    def test_review_and_explain_records(self):
        tasks = _read(self.build_file())
        tier1 = [r for r in self.records if not r["tier0"]["settled"]]
        settled = [r for r in self.records if r["tier0"]["settled"]]
        self.assertTrue(tier1 and settled)
        reviews = [t for t in tasks if t["task"] == "review"]
        # one review task per tier-1 item, exactly gen/tier2_tasks.review_task of it
        self.assertEqual(sorted(t["id"] for t in reviews), sorted(r["id"] + "/review" for r in tier1))
        by_id = {r["id"]: r for r in self.records}
        for t in reviews:
            self.assertEqual(t, json.loads(json.dumps(T.review_task(by_id[t["tier1_id"]]))))
            self.assertEqual(t["source"], "real")
        self.assertFalse({r["id"] + "/review" for r in settled} & {t["id"] for t in tasks})
        # Explain: every applicable template at every moment holding a tier-1 item (no balance
        # dropping), the simulated shape plus the real anchor's cluster keys
        explain = [t for t in tasks if t["task"] == "explain"]
        moments = sorted({r["snapshot_id"] for r in tier1})
        want = []
        for sid in moments:
            anchor = min((r for r in tier1 if r["snapshot_id"] == sid), key=lambda r: r["id"])
            want += T.explain_tasks(R.load_snapshot(self.snaps, sid), anchor, R.SEED)
        extra = set(R.REAL_ANCHOR_FIELDS) - set(T.ANCHOR_FIELDS)
        self.assertEqual(sorted(({k: v for k, v in t.items() if k not in extra} for t in explain),
                                key=lambda t: t["id"]),
                         sorted(json.loads(json.dumps(want)), key=lambda t: t["id"]))
        for t in explain:
            sid, kind, tpl = t["id"].rsplit("/", 2)
            self.assertEqual((sid, kind, tpl), (t["snapshot_id"], "explain", t["template"]))
            self.assertTrue(t["id"].startswith("s0"))
            self.assertEqual(t["source"], "real")
            for k in ("session", "config", "machine", "label_basis", "anchor_id", "question", "explain_truth"):
                self.assertIn(k, t)
        # sorted as gen/tier2_tasks.py sorts a split
        self.assertEqual(tasks, sorted(tasks, key=lambda t: (t["family"], t["scenario"], t["task"], t["id"])))

    def test_report_records_command_and_hashes(self):
        out = os.path.join(self.root, "real-tier2.jsonl")
        argv = ["--candidates", self.cand, "--out", out]
        rc, printed, _ = self.run_cli(*argv)
        self.assertEqual(rc, 0)
        with open(R.report_path(out), encoding="utf-8") as f:
            rep = json.load(f)
        self.assertEqual(json.loads(printed), rep)
        self.assertEqual(shlex.split(rep["command"])[2:], argv)
        self.assertTrue(shlex.split(rep["command"])[1].endswith("tier2_real.py"))
        with open(out, "rb") as f:
            self.assertEqual(rep["tier2_tasks_sha256"], hashlib.sha256(f.read()).hexdigest())
        with open(self.cand, "rb") as f:
            self.assertEqual(rep["candidates_sha256"], hashlib.sha256(f.read()).hexdigest())
        # the README's snapshot-set pipeline, run from the export directory
        shell = subprocess.run("find snapshots -type f -name '*.json' | LC_ALL=C sort | xargs shasum -a 256 "
                               "| shasum -a 256", shell=True, cwd=os.path.dirname(self.cand),
                               capture_output=True, text=True, check=True)
        self.assertEqual(rep["snapshots_sha256"], shell.stdout.split()[0])
        self.assertEqual(rep["seed"], 0)
        self.assertEqual((rep["review"], rep["tier0_settled_excluded"]),
                         (rep["tier1_items"], sum(r["tier0"]["settled"] for r in self.records)))
        self.assertEqual(set(rep["builder_sha256"]), {"tier2_real.py", "tier2_tasks.py", "split.py", "labels.py"})

    def test_deterministic(self):
        a, b = self.build_file("real-a.jsonl"), self.build_file("real-b.jsonl")
        with open(a, "rb") as f, open(b, "rb") as g:
            self.assertEqual(f.read(), g.read())

    # --- the harness ------------------------------------------------------------------

    def test_harness_accepts_reviews_and_refuses_explain(self):
        tasks = _read(self.build_file())
        lock = os.path.join(self.root, "STUDY.lock")
        with open(self.cand, "rb") as f, open(lock, "w", encoding="utf-8") as g:
            g.write(f"real_set_candidates_sha256: {hashlib.sha256(f.read()).hexdigest()}\n")
        reviews = write_jsonl(os.path.join(self.root, "real-reviews.jsonl"),
                              [t for t in tasks if t["task"] == "review"])
        full = os.path.join(self.root, "real-tier2.jsonl")
        with mock.patch.object(H, "default_study_lock", return_value=lock):
            ds = H.load_dataset([reviews], allow_heldout=True, real_candidates=self.cand)
            self.assertEqual(len(ds), sum(t["task"] == "review" for t in tasks))
            # expected until P-07: real Explain items are refused, pin or not
            with self.assertRaisesRegex(H.HeldOutError, "Explain"):
                H.load_dataset([full], allow_heldout=True, real_candidates=self.cand)
            # and a review task that is not review_task of its parent is refused
            bad = dict(next(t for t in tasks if t["task"] == "review"), registry="explain")
            badf = write_jsonl(os.path.join(self.root, "real-bad.jsonl"), [bad])
            with self.assertRaisesRegex(H.HeldOutError, "differs from the review task"):
                H.load_dataset([badf], allow_heldout=True, real_candidates=self.cand)

    # --- guards -----------------------------------------------------------------------

    def refused(self, *argv, match: str):
        rc, out, err = self.run_cli(*argv)
        self.assertEqual(rc, 2, (out, err))
        self.assertIn(match, err)

    def test_refuses_non_real_input_path(self):
        sim = os.path.join(self.root, "data", "candidates.jsonl")
        os.makedirs(os.path.dirname(sim))
        shutil.copy(self.cand, sim)
        shutil.copytree(self.snaps, os.path.join(self.root, "data", "snapshots"))
        self.refused("--candidates", sim, "--out", os.path.join(self.root, "real-x.jsonl"),
                     match="does not look like the real set")
        # a real-looking candidates file with a non-real snapshot directory
        self.refused("--candidates", self.cand, "--snapshots", os.path.join(self.root, "data", "snapshots"),
                     "--out", os.path.join(self.root, "real-x.jsonl"), match="does not look like the real set")
        self.assertFalse(os.path.exists(os.path.join(self.root, "real-x.jsonl")))

    def test_refuses_input_not_named_candidates(self):
        other = os.path.join(self.root, "real", "sessions.jsonl")
        shutil.copy(self.cand, other)
        self.refused("--candidates", other, "--snapshots", self.snaps,
                     "--out", os.path.join(self.root, "real-x.jsonl"), match="frozen candidates.jsonl")

    def test_refuses_non_real_output_path(self):
        self.refused("--candidates", self.cand, "--out", os.path.join(self.root, "out", "tasks.jsonl"),
                     match="does not look like the real set")

    def test_refuses_non_real_record(self):
        sim = dict(self.records[0], source="sim", family="linear", scenario="s-abc", id="s-abc/x")
        sim.pop("session")
        write_jsonl(self.cand, self.records + [sim])
        self.refused("--candidates", self.cand, "--out", os.path.join(self.root, "real-x.jsonl"),
                     match="not a real-set record")

    def test_refuses_output_inside_input_dir(self):
        for out in (os.path.join(self.root, "real", "tier2.jsonl"),
                    os.path.join(self.snaps, "tier2.jsonl")):
            self.refused("--candidates", self.cand, "--out", out, match="inside the input directory")
            self.assertFalse(os.path.exists(out))

    def test_refuses_existing_output(self):
        out = os.path.join(self.root, "real-tier2.jsonl")
        with open(out, "w") as f:
            f.write("keep\n")
        self.refused("--candidates", self.cand, "--out", out, match="never overwrites")
        with open(out) as f:
            self.assertEqual(f.read(), "keep\n")
        os.remove(out)
        with open(R.report_path(out), "w") as f:
            f.write("keep\n")
        self.refused("--candidates", self.cand, "--out", out, match="never overwrites")
        self.assertFalse(os.path.exists(out))

    def test_refuses_unlabelled_and_bad_snapshots(self):
        i = next(n for n, r in enumerate(self.records) if not r["tier0"]["settled"])
        recs = [dict(r) for r in self.records]
        for lab in ("unassigned", "unlabelled"):
            recs[i]["label"] = lab
            write_jsonl(self.cand, recs)
            self.refused("--candidates", self.cand, "--out", os.path.join(self.root, "real-x.jsonl"),
                         match="is not the table's")
        j = next(n for n, r in enumerate(self.records) if r.get("undirected") and not r["tier0"]["settled"])
        recs = [dict(r) for r in self.records]
        recs[j]["label_reverse"] = "unassigned"
        write_jsonl(self.cand, recs)
        self.refused("--candidates", self.cand, "--out", os.path.join(self.root, "real-x.jsonl"),
                     match="is not the table's")
        write_jsonl(self.cand, self.records)
        sid = self.records[i]["snapshot_id"]
        path = os.path.join(self.snaps, sid + ".json")
        with open(path, encoding="utf-8") as f:
            snap = json.load(f)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(dict(snap, snapshot_id="s99-other.t000001"), f)
        self.refused("--candidates", self.cand, "--out", os.path.join(self.root, "real-x.jsonl"),
                     match="holds snapshot_id")
        os.remove(path)
        self.refused("--candidates", self.cand, "--out", os.path.join(self.root, "real-x.jsonl"),
                     match="does not exist")

    # --- round 2 ----------------------------------------------------------------------

    def out(self, name="real-x.jsonl") -> str:
        return os.path.join(self.root, name)

    def test_records_without_snapshot_get_no_task(self):
        tier1 = [r for r in self.records if not r["tier0"]["settled"]]
        a, b = tier1[0], tier1[1]
        recs = []
        for r in self.records:
            r = dict(r)
            if r["id"] == a["id"]:
                r["snapshot_id"] = ""
            elif r["id"] == b["id"]:
                r.pop("snapshot_id")
            recs.append(r)
        write_jsonl(self.cand, recs)
        out = self.build_file()
        tasks = _read(out)
        ids = {t["id"] for t in tasks}
        for r in (a, b):
            self.assertNotIn(r["id"] + "/review", ids)
            self.assertFalse([t for t in tasks if t.get("anchor_id") == r["id"]])
        with open(R.report_path(out), encoding="utf-8") as f:
            rep = json.load(f)
        self.assertEqual(rep["tier1_without_snapshot"], 2)
        self.assertEqual(rep["review"], rep["tier1_items"] - 2)

    def shell_hash(self, cwd: str, name: str) -> str:
        res = subprocess.run(f"find {name} -type f -name '*.json' | LC_ALL=C sort | xargs shasum -a 256 "
                             "| shasum -a 256", shell=True, cwd=cwd, capture_output=True, text=True, check=True)
        return res.stdout.split()[0]

    def test_snapshot_hash_matches_find_with_symlinks(self):
        outside = os.path.join(self.root, "outside.json")
        with open(outside, "w") as f:
            f.write("{}")
        os.symlink(outside, os.path.join(self.snaps, "s99-link.t000001.json"))
        parent = os.path.dirname(self.snaps)
        self.assertEqual(R.snapshot_set_sha256(self.snaps), self.shell_hash(parent, "snapshots"))
        # a symlinked snapshot directory: find (no -L) does not enter it
        os.symlink(self.snaps, os.path.join(parent, "snaplink"))
        self.assertEqual(R.snapshot_set_sha256(os.path.join(parent, "snaplink")), self.shell_hash(parent, "snaplink"))
        # and the builder refuses both, so everything it reads is in the hash
        self.refused("--candidates", self.cand, "--snapshots", os.path.join(parent, "snaplink"), "--out", self.out(),
                     match="symbolic link")
        os.remove(os.path.join(self.snaps, "s99-link.t000001.json"))
        sid = next(r for r in self.records if not r["tier0"]["settled"])["snapshot_id"]
        path = os.path.join(self.snaps, sid + ".json")
        os.rename(path, outside)
        os.symlink(outside, path)
        self.refused("--candidates", self.cand, "--out", self.out(), match="symbolic link")

    def test_refuses_non_bool_tier0_and_undirected(self):
        for i, change in enumerate(({"tier0": {"settled": "false"}}, {"tier0": "open"}, {"undirected": "true"})):
            recs = [dict(r) for r in self.records]
            recs[0].update(change)
            write_jsonl(self.cand, recs)
            with self.subTest(change=change):
                self.refused("--candidates", self.cand, "--out", self.out(f"real-x{i}.jsonl"), match="must be")

    def test_refuses_snapshot_of_another_moment(self):
        sid = next(r for r in self.records if not r["tier0"]["settled"])["snapshot_id"]
        path = os.path.join(self.snaps, sid + ".json")
        with open(path, encoding="utf-8") as f:
            snap = json.load(f)
        for bad in (dict(snap, scenario="s98-other"), dict(snap, cycle=snap["cycle"] + 1),
                    {k: v for k, v in snap.items() if k != "cycle"}):
            with open(path, "w", encoding="utf-8") as f:
                json.dump(bad, f)
            self.refused("--candidates", self.cand, "--out", self.out(), match="of its records' moment")

    def test_refuses_snapshots_changed_during_build(self):
        sid = next(r for r in self.records if not r["tier0"]["settled"])["snapshot_id"]
        path = os.path.join(self.snaps, sid + ".json")
        orig = R.build

        def build_then_edit(records, snapshots):
            res = orig(records, snapshots)
            with open(path, "a", encoding="utf-8") as f:
                f.write("\n")
            return res

        with mock.patch.object(R, "build", side_effect=build_then_edit):
            self.refused("--candidates", self.cand, "--out", self.out(), match="changed while it was read")
        self.assertFalse(os.path.exists(self.out()))


if __name__ == "__main__":
    unittest.main()
