"""Tests for train/prompting.py (Task 1.2 runner) on a synthetic toy split.

    cd ladder-study && .venv-train/bin/python -m unittest discover -s train -p 'test_prompting.py' -v

Tier 1 uses the labelgen fixture's tier-1 records (``eval/testdata/labelgen``, training families only), split by
scenario into a temporary ``split/tier1/{train,val}.jsonl``, and the random ``tiny_lm`` model. Tier 2 uses the
fixture's tier-2 train tasks as ``gen/tier2_tasks.py`` builds them, written to a temporary ``tier2/val.jsonl``
(the runner's val naming; no real val data), and labelgen built from this checkout (as ``test_grpo.py`` builds it;
skipped without Go). The cached Qwen3-0.6B tokenizer, if present, is read offline for the single-token letter check.
"""

from __future__ import annotations

import contextlib
import hashlib
import copy
import io
import json
import math
import os
import shutil
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from tiny_lm import SKIP_REASON, TRAIN_STACK, tiny  # noqa: E402
import prompting as PR  # noqa: E402
import config as C  # noqa: E402
import harness as H  # noqa: E402
import prompts as P  # noqa: E402
import rollout as RO  # noqa: E402
import sft  # noqa: E402
import tier1_llm as T1  # noqa: E402

FIXTURE = PR.STUDY / "eval" / "testdata" / "labelgen"
VAL_SCENARIOS = {"s-18d7cd424c", "s-4230de4bfa", "s-565e8b9367"}  # the fixture's linear scenarios


def fixture_tier1() -> list[dict]:
    out = []
    for f in sorted((FIXTURE / "tier1").glob("*.jsonl")):
        out += [json.loads(x) for x in f.read_text().splitlines() if x.strip()]
    return out


def write_jsonl(path: Path, recs) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in recs), encoding="utf-8")
    return str(path)


def read_lines(path) -> list[dict]:
    return [json.loads(x) for x in Path(path).read_text().splitlines() if x.strip()]


def corpus(recs) -> list[str]:
    out = ["A B C D E"]
    for r in recs:
        for q in ("action", "orientation") if r["undirected"] else ("action",):
            out += [m["content"] for m in sft.decide_messages(r, q)]
    return out


class Split(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory(prefix="prompting-")
        self.root = Path(self._td.name)
        recs = fixture_tier1()
        self.train_recs = [r for r in recs if r["scenario"] not in VAL_SCENARIOS]
        self.val_recs = [r for r in recs if r["scenario"] in VAL_SCENARIOS]
        self.train, self.val = self.write(self.train_recs, self.val_recs)

    def tearDown(self):
        self._td.cleanup()

    def write(self, train, val, name="split"):
        return (write_jsonl(self.root / name / "tier1" / "train.jsonl", train),
                write_jsonl(self.root / name / "tier1" / "val.jsonl", val))

    def model(self):
        return tiny(corpus(self.train_recs + self.val_recs))

    def run1(self, out="out", variants=PR.VARIANTS, train=None, val=None, **kw):
        if "model" not in kw:
            kw["model"], kw["tokenizer"] = self.model()
        return PR.run_tier1(train or self.train, val or self.val, str(self.root / out), variants, **kw)

    def assertRefused(self, fn, text, exc=PR.Refused):
        with self.assertRaises(exc) as cm:
            fn()
        self.assertIn(text, str(cm.exception))
        return cm.exception


# --- tier 1: the letter rule -----------------------------------------------------------

class Planted(object):
    """A model whose next-token logits are a planted vector, whatever the input."""

    def __init__(self, logits):
        import torch
        self.w = torch.nn.Parameter(torch.tensor(logits, dtype=torch.float32))

    def parameters(self):
        return iter([self.w])

    def eval(self):
        return self

    def __call__(self, input_ids, **kw):
        return types.SimpleNamespace(logits=self.w.detach().expand(1, input_ids.shape[1], -1))


@unittest.skipUnless(TRAIN_STACK, SKIP_REASON)
class TestLetterRule(Split):
    def planted(self, tok, values: dict, rest=-6.0):
        logits = [rest] * len(tok)
        for word, v in values.items():
            logits[tok.convert_tokens_to_ids(word)] = v
        return Planted(logits)

    def pilot_rule(self, tok, logits, n_opts):
        """The pilot's rule on the same top-10, computed independently: sort by logprob (ties: lower id), keep 10,
        hand the decoded tokens to tier1_llm.letter_probs."""
        import torch
        lp = torch.log_softmax(torch.tensor(logits, dtype=torch.float32), dim=-1).tolist()  # the runner's fp32 values
        top = sorted(range(len(lp)), key=lambda i: (-lp[i], i))[:10]
        return T1.letter_probs([{"token": tok.decode([i]), "logprob": lp[i]} for i in top], n_opts)

    def test_letter_probs_equal_the_pilot_rule_on_the_same_top10(self):
        _, tok = self.model()
        # "A)" and "B)" trim to letters; "C" sits outside the top 10 (it must not count); nine filler words above it
        words = [w for w in tok.get_vocab() if w.isalpha() and len(w) > 3][:9]
        plant = {"A)": 3.0, "B)": 2.5, **{w: 2.0 for w in words[:8]}, "C": 1.0}
        model = self.planted(tok, plant)
        logits = model.w.tolist()
        raw, mass = self.pilot_rule(tok, logits, 3)
        self.assertEqual(raw[2], 0.0)
        local = PR.LocalModel(model, tok)
        be = T1.LogprobsBackend("m", post=local.post, keep_alive=None)
        got = be.ask("state", P.ACTION_QUESTION, P.ACTION_OPTIONS)
        self.assertAlmostEqual(got["mass"], mass, places=12)
        for i, (k, _) in enumerate(P.ACTION_OPTIONS):
            self.assertAlmostEqual(got["probs"][k], raw[i] / mass, places=12)
        self.assertEqual(got["answered"], "A)")  # the argmax token, as max_tokens 1 answers

    def test_ties_at_the_cut_go_to_the_lower_token_id(self):
        _, tok = self.model()
        ids = {w: tok.convert_tokens_to_ids(w) for w in ("A)", "B)")}
        hi, lo = sorted(ids, key=ids.get, reverse=True)  # the letter token with the higher id is cut
        fillers = [i for w, i in sorted(tok.get_vocab().items(), key=lambda kv: kv[1])
                   if i < ids[hi] and i != ids[lo] and w.isalpha() and len(w) > 3][:9]
        self.assertEqual(len(fillers), 9)
        logits = [-6.0] * len(tok)
        for i in fillers + [ids["A)"], ids["B)"]]:  # 11 tokens tied at the top: the 10 lowest ids are kept
            logits[i] = 2.0
        local = PR.LocalModel(Planted(logits), tok)
        got = T1.LogprobsBackend("m", post=local.post, keep_alive=None).ask("s", P.ACTION_QUESTION, P.ACTION_OPTIONS)
        kept = "confirm" if lo == "A)" else "reject"
        cut = "reject" if kept == "confirm" else "confirm"
        self.assertEqual((got["probs"][kept], got["probs"][cut]), (1.0, 0.0))
        raw, mass = self.pilot_rule(tok, Planted(logits).w.tolist(), 3)
        self.assertAlmostEqual(got["mass"], mass, places=12)

    def test_constrained_is_the_softmax_over_the_letter_logits(self):
        _, tok = self.model()
        model = self.planted(tok, {"A": 0.5, "B": -1.0, "C": 2.0, "reject": 9.0})
        ids = PR.letter_token_ids(tok)
        be = PR.ConstrainedBackend(PR.LocalModel(model, tok), "m", ids)
        got = be.ask("state", P.ACTION_QUESTION, P.ACTION_OPTIONS)
        z = [math.exp(x) for x in (0.5, -1.0, 2.0)]
        for i, (k, _) in enumerate(P.ACTION_OPTIONS):
            self.assertAlmostEqual(got["probs"][k], z[i] / sum(z), places=6)
        self.assertAlmostEqual(got["mass"], 1.0, places=6)
        self.assertEqual(got["answered"], "C")

    def test_letter_tokens_must_be_single_tokens(self):
        class Stub:
            def __init__(self, enc, dec):
                self.enc, self.dec = enc, dec

            def __call__(self, text, add_special_tokens=False):
                return {"input_ids": self.enc[text]}

            def decode(self, ids, skip_special_tokens=False):
                return self.dec[tuple(ids)]

        ok = {"A": [1], "B": [2], "C": [3]}
        self.assertEqual(PR.letter_token_ids(Stub(ok, {(1,): "A", (2,): "B", (3,): "C"})), [1, 2, 3])
        self.assertRefused(lambda: PR.letter_token_ids(Stub({**ok, "B": [2, 9]}, {(1,): "A"})),
                           "'B' is 2 tokens", PR.LetterTokenError)
        self.assertRefused(lambda: PR.letter_token_ids(Stub(ok, {(1,): "A", (2,): "<unk>", (3,): "C"})),
                           "decodes to '<unk>'", PR.LetterTokenError)


class TestQwenTokenizer(unittest.TestCase):
    def test_letters_a_to_e_are_single_tokens(self):
        if not TRAIN_STACK:
            self.skipTest(SKIP_REASON)
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        from transformers import AutoTokenizer
        pin = C.resolve_student("student_0_6b")
        try:
            tok = AutoTokenizer.from_pretrained(pin.repo, revision=pin.revision, local_files_only=True)
        except Exception as e:  # not cached here
            self.skipTest(f"cached {pin.repo}@{pin.revision} tokenizer not available offline: {type(e).__name__}")
        ids = PR.letter_token_ids(tok, 5)
        self.assertEqual(len(set(ids)), 5)
        self.assertEqual([tok.decode([i]) for i in ids], list("ABCDE"))


# --- tier 1: end to end ----------------------------------------------------------------

@unittest.skipUnless(TRAIN_STACK, SKIP_REASON)
class TestTier1Run(Split):
    def test_all_variants_end_to_end(self):
        index = self.run1()
        self.assertEqual([r["technique"] for r in index["runs"]],
                         ["prompting-zeroshot", "prompting-4shot", "prompting-constrained"])
        out = self.root / "out"
        self.assertTrue((out / PR.index_name(1, PR.DEFAULT_STUDENT)).is_file())
        for row in index["runs"]:
            rd = Path(row["dir"])
            preds = read_lines(rd / "predictions.jsonl")
            self.assertEqual(sorted(p["item_id"] for p in preds), sorted(r["id"] for r in self.val_recs))
            for p in preds:
                self.assertEqual((p["tier"], p["seed"], p["model_id"], p["technique"]),
                                 (1, 0, "injected:model", row["technique"]))
                self.assertNotIn("latency_ms", p)
                s = p["p_confirm"] + p["p_reject"] + p["p_defer"]
                self.assertTrue(abs(s - 1) < 1e-9 or p["option_mass"] == 1e-12, (s, p["option_mass"]))
            by_id = {r["id"]: r for r in self.val_recs}
            und = [p for p in preds if by_id[p["item_id"]]["undirected"]]
            self.assertTrue(und)
            for p in und:
                r = by_id[p["item_id"]]
                self.assertEqual(set(p["orientation"]), {r["from"], r["to"], "unclear"})
            # the predictions validate through the harness CLI, and the summary binds to the manifest
            again = rd / "again.json"
            self.assertEqual(H.main(["--dataset", self.train, "--dataset", self.val, "--predictions",
                                     str(rd / "predictions.jsonl"), "--out", str(again)]), 0)
            summary = json.loads((rd / "summary.json").read_text())
            self.assertEqual(summary["groups"][0]["n"], len(self.val_recs))
            m = json.loads((rd / "manifest.json").read_text())
            PR.T.validate_manifest(m)
            PR.T.validate_heldout(m)
            PR.T.bind_summary(m, summary, rd / "predictions.jsonl")
            # an injected model is never the pinned student: no pinned id or revision, not confirmatory
            self.assertEqual((m["model_id"], m["student_checkpoint_id"], m["student_checkpoint_revision"]),
                             ("injected:model", None, None))
            self.assertEqual(m["config"]["chat_template"]["kwargs"], {"enable_thinking": False})
            self.assertFalse(m["config"]["confirmatory"])
            self.assertFalse(row["confirmatory"])
            self.assertEqual(m["config"]["calibration"], PR.CALIBRATION)
            self.assertRegex(m["prompt_sha256"], r"^[0-9a-f]{64}$")
            self.assertEqual({d["path"] for d in m["datasets"]},
                             {str(Path(self.train).resolve()), str(Path(self.val).resolve())})
        mans = {r["technique"]: json.loads((Path(r["dir"]) / "manifest.json").read_text()) for r in index["runs"]}
        # prompt_sha256 is the sha256 of the canonical JSON of what each variant sends
        import hashlib
        for v in PR.VARIANTS:
            sh = PR.select_shots(self.train_recs, self.val_recs)[0] if v == "4shot" else None
            self.assertEqual(mans[PR.TECHNIQUE[v]]["prompt_sha256"],
                             hashlib.sha256(PR.tier1_prompt_text(v, sh).encode()).hexdigest())
        self.assertEqual(len({m["prompt_sha256"] for m in mans.values()}), 3)
        shots = mans["prompting-4shot"]["config"]["shots"]
        train_ids = {r["id"] for r in self.train_recs}
        self.assertEqual(len(shots["ids"]), 4)
        self.assertTrue(set(shots["ids"]) <= train_ids)
        self.assertEqual(shots["ids"], PR.shot_ids(self.train_recs))
        self.assertIn("letter_token_ids", mans["prompting-constrained"]["config"])

    def test_constrained_puts_all_mass_on_letters(self):
        index = self.run1(variants=["constrained"])
        preds = read_lines(Path(index["runs"][0]["dir"]) / "predictions.jsonl")
        for p in preds:
            self.assertAlmostEqual(p["option_mass"], 1.0, places=6)
            self.assertAlmostEqual(p["p_confirm"] + p["p_reject"] + p["p_defer"], 1.0, places=9)
            if "orientation" in p:
                self.assertAlmostEqual(sum(p["orientation"].values()), 1.0, places=6)

    def test_deterministic(self):
        model, tok = self.model()
        a = self.run1("a", model=model, tokenizer=tok)
        b = self.run1("b", model=model, tokenizer=tok)
        for ra, rb in zip(a["runs"], b["runs"]):
            self.assertEqual((Path(ra["dir"]) / "predictions.jsonl").read_bytes(),
                             (Path(rb["dir"]) / "predictions.jsonl").read_bytes())

    def test_4shot_messages_are_the_pilots(self):
        model, tok = self.model()
        seen = []
        local = PR.LocalModel(model, tok)
        real = local.post

        def spy(path, body):
            seen.append(body["messages"])
            return real(path, body)

        shots, _ = PR.select_shots(self.train_recs, self.val_recs)
        be = T1.LogprobsBackend("m", post=spy, keep_alive=None, shots=shots)
        rec = next(r for r in self.val_recs if r["undirected"])
        be.decide(rec)
        self.assertEqual(len(seen), 2)  # action + orientation
        self.assertEqual(seen[0][0], {"role": "system", "content": P.LOGPROBS_SYSTEM})
        self.assertEqual([m["role"] for m in seen[0][1:9]], ["user", "assistant"] * 4)
        self.assertEqual(seen[0][-1]["content"], P.letter_prompt(rec["rendering"], P.ACTION_QUESTION,
                                                                 P.ACTION_OPTIONS))

    def test_identity_of_the_runner_loaded_student(self):
        pin = C.resolve_student(PR.DEFAULT_STUDENT)
        self.assertEqual(PR.identity(PR.DEFAULT_STUDENT, None, False),
                         {"model_id": pin.repo, "checkpoint_id": pin.repo, "revision": pin.revision,
                          "confirmatory": True})
        self.assertFalse(PR.identity("student_0_6b", None, False)["confirmatory"])
        model, _ = self.model()
        model.config._name_or_path = "some/where"
        self.assertEqual(PR.identity(PR.DEFAULT_STUDENT, model, True),
                         {"model_id": "injected:some/where", "checkpoint_id": "some/where", "revision": None,
                          "confirmatory": False})

    def test_prompt_text_covers_the_layout(self):
        before = PR.tier1_prompt_text("zeroshot", None)
        with mock.patch.object(P, "letter_prompt", lambda st, q, o: st + q + "|".join(t for _, t in o)):
            self.assertNotEqual(PR.tier1_prompt_text("zeroshot", None), before)
        self.assertIn(P.LOGPROBS_SYSTEM, before)
        self.assertNotEqual(PR.tier1_prompt_text("constrained", None), before)

    def test_reasoning_effort_must_be_none(self):
        model, tok = self.model()
        local = PR.LocalModel(model, tok)
        body = {"messages": [{"role": "user", "content": "A"}], "max_tokens": 1, "temperature": 0,
                "top_logprobs": 10, "reasoning_effort": "low"}
        self.assertRefused(lambda: local.post("/v1/chat/completions", body), "reasoning_effort none")
        body["reasoning_effort"] = "none"
        local.post("/v1/chat/completions", body)

    def test_cli(self):
        model, tok = self.model()
        with contextlib.redirect_stdout(io.StringIO()):
            rc = PR.main(["--tier", "1", "--split", str(self.root / "split"), "--out", str(self.root / "cli"),
                          "--variants", "zeroshot"], model=model, tokenizer=tok)
        self.assertEqual(rc, 0)
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            rc = PR.main(["--tier", "1", "--split", str(self.root / "split"), "--out", str(self.root / "cli"),
                          "--variants", "zeroshot"], model=model, tokenizer=tok)
        self.assertEqual(rc, 2)
        self.assertIn("exists", err.getvalue())


# --- tier 1: refusals ------------------------------------------------------------------

class Untouchable:
    def __getattr__(self, name):
        raise AssertionError("the model was touched")


class TestTier1Refusals(Split):
    """Each refusal before any model work (the model is ``Untouchable``) and with nothing written."""

    def refused(self, text, exc=PR.Refused, **kw):
        kw.setdefault("model", Untouchable())
        kw.setdefault("tokenizer", Untouchable())
        e = self.assertRefused(lambda: self.run1(**kw), text, exc)
        self.assertFalse((self.root / kw.get("out", "out")).exists())
        return e

    def test_test_heldout_and_real_paths(self):
        for name in ("test", "real-set"):
            with self.subTest(name=name):
                tr, va = self.write(self.train_recs, self.val_recs, name=name)
                self.refused("test, held-out or real path", train=tr, val=va)
        p = write_jsonl(self.root / "split" / "tier1" / "test.jsonl", self.val_recs)
        self.refused("test, held-out or real path", val=p)

    def test_renamed_or_swapped_files(self):
        p = write_jsonl(self.root / "split" / "tier1" / "validation.jsonl", self.val_recs)
        self.refused("is not <split>/tier1/val.jsonl", val=p)
        self.refused("is not <split>/tier1/train.jsonl", train=self.val, val=self.train)
        p = write_jsonl(self.root / "split" / "tier2" / "val.jsonl", self.val_recs)
        self.refused("is not <split>/tier1/val.jsonl", val=p)

    def test_heldout_family_record(self):
        bad = copy.deepcopy(self.val_recs)
        bad[0]["family"] = "saturation"
        _, va = self.write(self.train_recs, bad, name="fam")
        self.refused("not a training family", val=va)

    def test_real_records(self):
        bad = copy.deepcopy(self.val_recs)
        bad[0]["source"] = "real"
        _, va = self.write(self.train_recs, bad, name="src")
        self.refused("real records are held out", val=va)
        bad = copy.deepcopy(self.val_recs)
        bad[0]["session"] = "s01-x"  # a real session id on a training-family record
        _, va = self.write(self.train_recs, bad, name="ses")
        self.refused("is a real-set record", val=va)

    def test_tier0_settled_and_composition(self):
        bad = copy.deepcopy(self.val_recs)
        bad[0]["tier0"] = {"settled": True, "rule": "composition", "action": "confirm", "why": "x"}
        _, va = self.write(self.train_recs, bad, name="t0")
        self.refused("settled by tier 0", val=va)
        bad = copy.deepcopy(self.val_recs)
        bad[0].update(label="composition", undirected=False)
        bad[0].pop("label_reverse", None)
        _, va = self.write(self.train_recs, bad, name="comp")
        self.refused("composition candidate", val=va)

    def test_not_a_tier1_review_or_not_rendered(self):
        bad = copy.deepcopy(self.val_recs)
        bad[0]["tier"] = 2
        _, va = self.write(self.train_recs, bad, name="t2")
        self.refused("not a tier-1 review record", val=va)
        bad = copy.deepcopy(self.val_recs)
        bad[0]["renderer"] = "text-v1"
        _, va = self.write(self.train_recs, bad, name="r1")
        self.refused("rendering", val=va)

    def test_shot_drawn_from_val(self):
        ids = PR.shot_ids(self.train_recs)
        shot = copy.deepcopy(next(r for r in self.train_recs if r["id"] == ids[0]))
        shot["scenario"] = "s-18d7cd424c"  # a val scenario, the same id as the train shot
        _, va = self.write(self.train_recs, self.val_recs + [shot], name="shot")
        self.refused("are val item ids", PR.ShotFromVal, val=va, variants=["4shot"])

    def test_too_few_shots(self):
        tr, _ = self.write([r for r in self.train_recs if r["undirected"] or not
                            PR.common.is_causal(r)][:6], self.val_recs, name="few")
        self.refused("usable shots", train=tr, variants=["4shot"])

    def test_scenario_overlap(self):
        moved = copy.deepcopy(self.val_recs[0])
        moved["id"] = moved["id"] + "#copy"
        moved["candidate_id"] = moved["candidate_id"] + "#copy"
        tr, _ = self.write(self.train_recs + [moved], self.val_recs, name="ovl")
        self.refused("share scenario", train=tr)

    def test_symlink_and_hard_link_of_train_as_val(self):
        link = self.root / "lnk" / "tier1" / "val.jsonl"
        link.parent.mkdir(parents=True)
        link.symlink_to(Path(self.train).resolve())  # resolves to tier1/train.jsonl
        self.refused("is not <split>/tier1/val.jsonl", val=str(link))
        hard = self.root / "hard" / "tier1" / "val.jsonl"
        hard.parent.mkdir(parents=True)
        os.link(self.train, hard)
        self.refused("same file (a hard link)", val=str(hard))

    @unittest.skipUnless(TRAIN_STACK, SKIP_REASON)
    def test_shot_ids_must_reproduce_the_pilots_shots(self):
        real = PR.shot_ids
        with mock.patch.object(PR, "shot_ids", lambda train, n=4: list(reversed(real(train, n)))):
            self.refused("no longer reproduces", variants=["4shot"])

    @unittest.skipUnless(TRAIN_STACK, SKIP_REASON)
    def test_dataset_changed_while_read(self):
        real = H.evaluate

        def evaluate_then_touch(*a, **kw):
            out = real(*a, **kw)
            with open(self.val, "a", encoding="utf-8") as f:
                f.write("\n")
            return out

        with mock.patch.object(PR.H, "evaluate", evaluate_then_touch):
            self.assertRefused(lambda: self.run1(variants=["zeroshot"]), "changed while the run read it")
        self.assertFalse((self.root / "out").exists())

    def test_check_scored(self):
        PR.check_scored({"groups": [{"n": 3}]}, 3, "x")
        self.assertRefused(lambda: PR.check_scored({"groups": [{"n": 2}]}, 3, "x"), "expected one group")
        self.assertRefused(lambda: PR.check_scored({"groups": [{"n": 3}, {"n": 3}]}, 3, "x"), "expected one group")
        self.assertRefused(lambda: PR.check_scored({}, 3, "x"), "expected one group")

    def test_inject_both_or_neither(self):
        self.refused("inject both", model=Untouchable(), tokenizer=None)

    def test_unknown_variant(self):
        self.refused("not a subset", variants=["fewshot"])
        self.refused("not a subset", variants=[])

    def test_existing_run_or_index(self):
        out = self.root / "out"
        (out / PR.run_id_for("prompting-zeroshot", 1, PR.DEFAULT_STUDENT)).mkdir(parents=True)
        e = self.assertRefused(lambda: self.run1(model=Untouchable(), tokenizer=Untouchable()), "exists")
        self.assertIn("prompting-zeroshot", str(e))
        out2 = self.root / "out2"
        out2.mkdir()
        (out2 / PR.index_name(1, PR.DEFAULT_STUDENT)).write_text("{}")
        self.assertRefused(lambda: self.run1("out2", model=Untouchable(), tokenizer=Untouchable()), "exists")

    def test_unknown_student_and_device(self):
        # refused before any input is read (the files do not exist)
        missing = str(self.root / "none" / "tier1" / "train.jsonl"), str(self.root / "none" / "tier1" / "val.jsonl")
        self.refused("unknown student", student="student_3b", train=missing[0], val=missing[1])
        self.refused("device must be one of", device="tpu", train=missing[0], val=missing[1])
        self.refused("No such file", train=missing[0], val=missing[1])

    @unittest.skipUnless(TRAIN_STACK, SKIP_REASON)
    def test_constrained_refused_for_a_tokenizer_without_letter_tokens(self):
        # a vocabulary without the bare letters: "A" encodes to <unk>
        texts = [" ".join(w for w in t.split() if w != "A") for t in corpus(self.train_recs + self.val_recs)]
        model, tok = tiny(texts)
        self.assertEqual(tok.convert_tokens_to_ids("A"), tok.unk_token_id)
        self.assertRefused(lambda: self.run1(model=model, tokenizer=tok, variants=["constrained"]),
                           "decodes to", PR.LetterTokenError)
        self.assertFalse((self.root / "out").exists())

    @unittest.skipUnless(TRAIN_STACK, SKIP_REASON)
    def test_failure_after_compute_writes_nothing(self):
        real = PR.check_scored
        calls = []

        def second_fails(summary, n, what):
            calls.append(what)
            if len(calls) == 2:
                raise PR.Refused("planted")
            return real(summary, n, what)

        with mock.patch.object(PR, "check_scored", second_fails), \
                mock.patch.object(PR, "_write", side_effect=AssertionError("phase 2 reached")):
            self.assertRefused(lambda: self.run1(), "planted")  # in phase 1, before anything is written
        self.assertFalse((self.root / "out").exists())

    @unittest.skipUnless(TRAIN_STACK, SKIP_REASON)
    def test_failure_while_writing_removes_what_was_written(self):
        real = H.main
        calls = []

        def second_fails(argv):
            calls.append(argv)
            return real(argv) if len(calls) == 1 else 2

        with mock.patch.object(PR.H, "main", second_fails), contextlib.redirect_stderr(io.StringIO()):
            self.assertRefused(lambda: self.run1(), "harness refused")
        self.assertEqual(len(calls), 2)
        self.assertFalse((self.root / "out").exists())

    @unittest.skipUnless(TRAIN_STACK, SKIP_REASON)
    def test_failure_while_writing_into_an_existing_out(self):
        out = self.root / "shared"
        out.mkdir()
        (out / "keep.txt").write_text("another run's file")
        real = H.main
        calls = []

        def second_fails(argv):
            calls.append(argv)
            return real(argv) if len(calls) == 1 else 2

        with mock.patch.object(PR.H, "main", second_fails), contextlib.redirect_stderr(io.StringIO()):
            self.assertRefused(lambda: self.run1("shared"), "harness refused")
        self.assertEqual(sorted(p.name for p in out.iterdir()), ["keep.txt"])  # this invocation's runs removed

    def test_cli_refusal_is_exit_2(self):
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            rc = PR.main(["--tier", "1", "--train", self.train, "--val",
                          write_jsonl(self.root / "test" / "tier1" / "val.jsonl", self.val_recs),
                          "--out", str(self.root / "o")], model=Untouchable(), tokenizer=Untouchable())
        self.assertEqual(rc, 2)
        self.assertIn("prompting: ", err.getvalue())
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            PR.main(["--tier", "1", "--split", "x", "--labelgen", "y", "--out", "o"])


# --- tier 2 ----------------------------------------------------------------------------

def _grpo_helpers():
    import test_grpo  # labelgen_bin (built once per process, SkipTest without Go), the fixture's tier-2 tasks
    return test_grpo


class Tier2Split(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory(prefix="prompting-t2-")
        self.root = Path(self._td.name)
        tg = _grpo_helpers()
        self.snapshots = tg.SNAPSHOTS
        self.tasks = tg.pick_tasks(1, 1)  # one review task, one Explain task
        self.tasks_path = write_jsonl(self.root / "split" / "tier2" / "val.jsonl", self.tasks)
        self.explain = self.root / "explain-v2.filled.md"
        self.explain.write_text("You answer one question about a machine's state model.", encoding="utf-8")
        self.tg = tg

    def tearDown(self):
        self._td.cleanup()

    def model(self):
        texts = [P.REASON_SYSTEM + P.REVIEW_CITE_ADDENDUM, self.explain.read_text() + P.EXPLAIN_VALUE_ADDENDUM,
                 P.NO_MORE_CALLS, '{"suggested_action": "reject"}']
        for t in self.tasks:
            texts += [t.get("rendering") or "", t.get("question") or ""]
        return tiny(texts)

    def run2(self, out="out", tasks=None, labelgen=None, snapshots=None, explain=None, **kw):
        if "model" not in kw:
            kw["model"], kw["tokenizer"] = self.model()
        kw.setdefault("max_new_tokens", 6)
        return PR.run_tier2(tasks or self.tasks_path, snapshots or self.snapshots, labelgen or self.tg.labelgen_bin(),
                            explain or str(self.explain), str(self.root / out), **kw)

    def assertRefused(self, fn, text, exc=PR.Refused):
        with self.assertRaises(exc) as cm:
            fn()
        self.assertIn(text, str(cm.exception))


@unittest.skipUnless(TRAIN_STACK, SKIP_REASON)
class TestTier2Run(Tier2Split):
    def test_review_and_explain_end_to_end(self):
        index = self.run2(allow_unpinned_gate=True)
        (row,) = index["runs"]
        rd = Path(row["dir"])
        preds = read_lines(rd / "predictions.jsonl")
        self.assertEqual([p["item_id"] for p in preds], [t["id"] for t in self.tasks])
        for p in preds:
            self.assertEqual((p["tier"], p["technique"]), (2, PR.TIER2_TECHNIQUE))
            self.assertIn("answer", p)
            self.assertIsInstance(p["transcript"], list)
        summary = json.loads((rd / "summary.json").read_text())
        g = summary["groups"][0]
        self.assertEqual((g["tier2_review"]["n"], g["tier2_explain"]["n"]), (1, 1))
        m = json.loads((rd / "manifest.json").read_text())
        PR.T.validate_manifest(m)
        PR.T.bind_summary(m, summary, rd / "predictions.jsonl")
        cfg = m["config"]
        self.assertFalse(cfg["gate_pinned"])  # a worktree build, through the test-only escape hatch
        self.assertEqual(cfg["chat_template"]["kwargs"], {"enable_thinking": False})
        self.assertEqual(sorted(cfg["registries"]), ["explain", "review"])
        self.assertIn("--gate-bin", cfg["harness_command"])
        self.assertRegex(m["prompt_sha256"], r"^[0-9a-f]{64}$")
        self.assertFalse(cfg["confirmatory"])
        self.assertEqual((m["student_checkpoint_id"], m["student_checkpoint_revision"]), (None, None))
        sids = [t["snapshot_id"] for t in self.tasks]
        want = PR.gold.snapshots_digest(self.snapshots, sids)
        self.assertEqual((cfg["snapshots_sha256"], cfg["snapshots_used"]),
                         (want["snapshots_sha256"], len(set(sids))))
        import hashlib
        self.assertEqual(m["prompt_sha256"], hashlib.sha256(PR.tier2_prompt_text(
            self.explain.read_text(), self.tg.labelgen_bin(), ["explain", "review"]).encode()).hexdigest())
        text = json.loads(PR.tier2_prompt_text(self.explain.read_text(), self.tg.labelgen_bin(), ["review"]))
        self.assertEqual(sorted(t["function"]["name"] for t in text["tools"]["review"]),
                         sorted(PR.RO.offered_tools(self.tg.labelgen_bin(), "review")[i]["function"]["name"]
                                for i in range(3)))
        # the harness CLI validates the predictions with the gate
        self.assertEqual(H.main(["--dataset", self.tasks_path, "--predictions", str(rd / "predictions.jsonl"),
                                 "--out", str(rd / "again.json"), "--snapshots", self.snapshots, "--gate-bin",
                                 self.tg.labelgen_bin()]), 0)

    def test_deterministic(self):
        model, tok = self.model()
        a = self.run2("a", model=model, tokenizer=tok, allow_unpinned_gate=True)
        b = self.run2("b", model=model, tokenizer=tok, allow_unpinned_gate=True)
        self.assertEqual((Path(a["runs"][0]["dir"]) / "predictions.jsonl").read_bytes(),
                         (Path(b["runs"][0]["dir"]) / "predictions.jsonl").read_bytes())

    def test_greedy_policy_is_the_argmax(self):
        model, tok = self.model()
        pol = PR.GreedyPolicy(model, tok, 8)
        ctx = RO.context_ids(tok, [{"role": "user", "content": P.NO_MORE_CALLS}])
        gen, _ = pol.generate(ctx, seed=1)
        self.assertEqual(gen, pol.generate(ctx, seed=2)[0])  # no randomness
        import torch
        seq, want = list(ctx), []
        with torch.no_grad():  # uncached, step by step: the KV-cached loop must give the same tokens
            for _ in range(8):
                t = int(torch.argmax(model(input_ids=torch.tensor([seq])).logits[0, -1]))
                want.append(t)
                seq.append(t)
                if t in pol.stop:
                    break
        self.assertEqual(gen, want)

    def copy_snapshots(self):
        d = self.root / "snaps"
        d.mkdir()
        for t in self.tasks:
            shutil.copy2(Path(self.snapshots) / f"{t['snapshot_id']}.json", d)
        return str(d)

    def test_snapshot_changed_during_the_episodes(self):
        snaps = self.copy_snapshots()
        real = PR.RO.run_tier2
        n = [0]

        def run_then_touch(*a, **kw):
            ep = real(*a, **kw)
            n[0] += 1
            if n[0] == 1:
                with open(Path(snaps) / f"{self.tasks[0]['snapshot_id']}.json", "a") as f:
                    f.write("\n")
            return ep

        with mock.patch.object(PR.RO, "run_tier2", run_then_touch), \
                mock.patch.object(PR, "_write", side_effect=AssertionError("phase 2 reached")):
            self.assertRefused(lambda: self.run2(snapshots=snaps, allow_unpinned_gate=True), "snapshots under")
        self.assertFalse((self.root / "out").exists())

    def harness_then(self, action):
        real = H.main

        def main(argv):
            rc = real(argv)
            action()
            return rc
        return mock.patch.object(PR.H, "main", main)

    def test_snapshot_changed_while_scoring(self):
        snaps = self.copy_snapshots()

        def touch():
            with open(Path(snaps) / f"{self.tasks[0]['snapshot_id']}.json", "a") as f:
                f.write("\n")

        with self.harness_then(touch):
            self.assertRefused(lambda: self.run2(snapshots=snaps, allow_unpinned_gate=True), "snapshots under")
        self.assertFalse((self.root / "out").exists())

    def copy_labelgen(self):
        lg = self.root / "labelgen-copy"
        shutil.copy2(self.tg.labelgen_bin(), lg)
        return str(lg)

    def test_labelgen_changed_during_the_episodes(self):
        lg = self.copy_labelgen()
        real = PR.RO.run_tier2
        n = [0]

        def run_then_touch(*a, **kw):
            ep = real(*a, **kw)
            n[0] += 1
            if n[0] == len(self.tasks):
                with open(lg, "ab") as f:
                    f.write(b"\0")
            return ep

        with mock.patch.object(PR.RO, "run_tier2", run_then_touch), \
                mock.patch.object(PR, "_write", side_effect=AssertionError("phase 2 reached")):
            self.assertRefused(lambda: self.run2(labelgen=lg, allow_unpinned_gate=True), "changed during the run")

    def test_labelgen_changed_while_scoring(self):
        lg = self.copy_labelgen()

        def touch():
            with open(lg, "ab") as f:
                f.write(b"\0")

        with self.harness_then(touch):
            self.assertRefused(lambda: self.run2(labelgen=lg, allow_unpinned_gate=True), "changed during the run")
        self.assertFalse((self.root / "out").exists())


class TestTier2Refusals(Tier2Split):
    def test_unpinned_gate_refused_before_model_work(self):
        if not TRAIN_STACK:
            self.skipTest(SKIP_REASON)
        self.assertRefused(lambda: self.run2(model=Untouchable(), tokenizer=Untouchable()),
                           "is not a clean build of STUDY.lock's di_agent_commit")
        self.assertFalse((self.root / "out").exists())

    def test_failing_labelgen_is_a_refusal(self):
        fake = self.root / "labelgen-fails"
        fake.write_text("#!/bin/sh\nexit 1\n")
        fake.chmod(0o755)
        self.assertRefused(lambda: self.run2(labelgen=str(fake), allow_unpinned_gate=True, model=Untouchable(),
                                             tokenizer=Untouchable()), "CalledProcessError")
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            rc = PR.main(["--tier", "2", "--tasks", self.tasks_path, "--snapshots", self.snapshots, "--labelgen",
                          str(fake), "--explain-prompt", str(self.explain), "--out", str(self.root / "o")],
                         allow_unpinned_gate=True, model=Untouchable(), tokenizer=Untouchable())
        self.assertEqual(rc, 2)
        self.assertIn("CalledProcessError", err.getvalue())

    def test_paths(self):
        lg = "/nonexistent/labelgen"  # never reached
        for rel in ("test/tier2/val.jsonl", "real/tier2/val.jsonl", "split/tier2/test.jsonl",
                    "split/tier2/train.jsonl", "split/tier1/val.jsonl"):
            with self.subTest(path=rel):
                p = write_jsonl(self.root / rel, self.tasks)
                self.assertRefused(lambda: self.run2(tasks=p, labelgen=lg, model=Untouchable(),
                                                     tokenizer=Untouchable()), "tier2/val.jsonl"
                                   if "test" not in rel and "real" not in rel else "test, held-out or real")
        snaps = self.root / "val" / "snapshots"
        snaps.mkdir(parents=True)
        self.assertRefused(lambda: self.run2(snapshots=str(snaps), labelgen=lg, model=Untouchable(),
                                             tokenizer=Untouchable()), "held-out directory")
        ex = self.root / "validation" / "explain-v2.filled.md"
        ex.parent.mkdir()
        ex.write_text(self.explain.read_text())
        self.assertRefused(lambda: self.run2(explain=str(ex), labelgen=lg, model=Untouchable(),
                                             tokenizer=Untouchable()), "the explain prompt under a held-out directory")

    def test_records(self):
        lg = "/nonexistent/labelgen"
        for field, value, text in (("family", "twin", "not a training family"),
                                   ("source", "real", "real records are held out"),
                                   ("session", "s01-x", "is a real-set record"),
                                   ("tier", 1, "not a tier-2 review or Explain")):
            with self.subTest(field=field):
                bad = copy.deepcopy(self.tasks)
                bad[0][field] = value
                if field == "tier":
                    bad = [bad[0]]  # the review task; an Explain task is tier 2 by its task
                p = write_jsonl(self.root / field / "tier2" / "val.jsonl", bad)
                self.assertRefused(lambda: self.run2(tasks=p, labelgen=lg, model=Untouchable(),
                                                     tokenizer=Untouchable()), text)


# --- held-out mode (P-07b) -------------------------------------------------------------

@unittest.skipUnless(TRAIN_STACK, SKIP_REASON)
class TestHeldoutMode(Split):
    """prompting.run_heldout: a Task 1.2 validation run's configuration on a held-out file, for the analysis run."""

    def setUp(self):
        super().setUp()
        import test_classical as TC  # analysis_fixture, check_with_analysis_run (torch-free helpers)
        self.TC = TC
        lock = TC.lock_patch(self.root)
        lock.start()
        self.addCleanup(lock.stop)
        self.heldout_recs = [dict(r) for r in self.val_recs]  # not the train file: a shot among held-out items is refused
        self.test = write_jsonl(self.root / "heldout" / "test" / "tier1" / "test.jsonl", self.heldout_recs)
        with mock.patch.object(PR.T, "_git_info", return_value=TC.FAKE_GIT):
            self.run1(variants=("zeroshot", "4shot", "constrained"), model=self.named()[0], tokenizer=self.named()[1])
        self.cs = str(self.root / "out" / PR.run_id_for("prompting-constrained", 1, PR.DEFAULT_STUDENT))
        self.zs = str(self.root / "out" / PR.run_id_for("prompting-zeroshot", 1, PR.DEFAULT_STUDENT))
        self.fs = str(self.root / "out" / PR.run_id_for("prompting-4shot", 1, PR.DEFAULT_STUDENT))

    @property
    def analysis(self):
        return self.TC.analysis_fixture(self.root, {"t1-zeroshot": [self.zs], "t1-4shot": [self.fs]}, [self.test])

    def named(self, name="tiny-test"):
        model, tok = self.model()
        model.config._name_or_path = name
        return model, tok

    def heldout(self, run=None, analysis=None, path=None, split="test_sim", out="held", **kw):
        if "model" not in kw:
            kw["model"], kw["tokenizer"] = self.named()
        with mock.patch.object(PR.T, "_git_info", return_value=self.TC.FAKE_GIT):
            return PR.run_heldout(run or self.zs, analysis or self.analysis, path or self.test, split,
                                  str(self.root / out), **kw)

    def test_zeroshot_and_4shot_meet_the_analysis_runs_contract(self):
        scored = [r for r in self.heldout_recs if not r["tier0"]["settled"]]
        for run, tech, out in ((self.zs, "prompting-zeroshot", "h1"), (self.fs, "prompting-4shot", "h2")):
            res = self.heldout(run=run, out=out)
            preds = read_lines(res["predictions"])
            self.assertEqual([p["item_id"] for p in preds], [r["id"] for r in scored])
            self.assertEqual({(p["technique"], p["model_id"]) for p in preds}, {(tech, "injected:tiny-test")})
            cfg = self.TC.check_with_analysis_run(self, res["manifest"], res["predictions"], run, self.test, 1, "llm")
            self.assertIs(cfg["confirmatory"], False)  # an injected model is never confirmatory
            self.assertIn("not the runner-loaded pinned default student", cfg["not_confirmatory_because"][0])
            self.assertEqual(cfg["reading"], PR.READING)

    def test_same_predictions_as_the_validation_path(self):
        # the held-out path decides exactly as run_tier1 does: score the held-out records through run_tier1's code
        res = self.heldout()
        model, tok = self.named()
        be = T1.LogprobsBackend("injected:tiny-test", post=PR.LocalModel(model, tok).post, keep_alive=None,
                                top_logprobs=PR.TOP_LOGPROBS)
        scored = [r for r in self.heldout_recs if not r["tier0"]["settled"]]
        want = [PR.tier1_prediction(r, "injected:tiny-test", "prompting-zeroshot", be.decide(r)) for r in scored]
        self.assertEqual(read_lines(res["predictions"]), json.loads(json.dumps(want)))

    def test_not_a_prompting_run(self):
        vm = json.loads((Path(self.zs) / "manifest.json").read_text())
        vm["config"]["task"] = "1.1"
        (Path(self.zs) / "manifest.json").write_text(json.dumps(vm))
        a = self.TC.analysis_fixture(self.root, {"t1-zeroshot": [self.zs]}, [self.test], name="a2")
        self.assertRefused(lambda: self.heldout(analysis=a), "is not a train/prompting.py (Task 1.2) run")

    def test_chat_template_must_be_the_validation_runs(self):
        model, tok = self.named()
        tok.chat_template = tok.chat_template + " "
        self.assertRefused(lambda: self.heldout(model=model, tokenizer=tok), "configuration: ['chat_template']")

    def test_identity_must_be_the_validation_runs(self):
        model, tok = self.named("another-model")
        self.assertRefused(lambda: self.heldout(model=model, tokenizer=tok),
                           "configuration: identity ['model_id', 'student_checkpoint_id']")

    def test_prompt_must_hash_to_the_validation_runs(self):
        vm = json.loads((Path(self.zs) / "manifest.json").read_text())
        vm["prompt_sha256"] = "0" * 64
        (Path(self.zs) / "manifest.json").write_text(json.dumps(vm))
        a = self.TC.analysis_fixture(self.root, {"t1-zeroshot": [self.zs]}, [self.test], name="a3")
        self.assertRefused(lambda: self.heldout(analysis=a, model=Untouchable(), tokenizer=Untouchable()),
                           "hashes differently from the validation run's prompt_sha256")

    def test_4shot_shots_must_be_the_validation_runs(self):
        vm = json.loads((Path(self.fs) / "manifest.json").read_text())
        vm["config"]["shots"]["ids"] = list(reversed(vm["config"]["shots"]["ids"]))
        (Path(self.fs) / "manifest.json").write_text(json.dumps(vm))
        a = self.TC.analysis_fixture(self.root, {"t1-4shot": [self.fs]}, [self.test], name="a4")
        self.assertRefused(lambda: self.heldout(run=self.fs, analysis=a, model=Untouchable(), tokenizer=Untouchable()),
                           "the 4 shots are not the validation run's")

    def test_4shot_shot_among_the_heldout_items_refused(self):
        p = write_jsonl(self.root / "heldout3" / "test" / "tier1" / "test.jsonl", self.train_recs)
        a = self.TC.analysis_fixture(self.root, {"t1-4shot": [self.fs]}, [p], name="a6")
        self.assertRefused(lambda: self.heldout(run=self.fs, path=p, analysis=a, model=Untouchable(),
                                                tokenizer=Untouchable()), "shots come from train only", PR.ShotFromVal)

    def test_records_need_the_rendering(self):
        recs = [dict(r) for r in self.heldout_recs]
        recs[0] = {k: v for k, v in recs[0].items() if k != "rendering"}
        recs[0]["tier0"] = {"settled": False}
        p = write_jsonl(self.root / "heldout2" / "test" / "tier1" / "test.jsonl", recs)
        a = self.TC.analysis_fixture(self.root, {"t1-zeroshot": [self.zs]}, [p], name="a5")
        self.assertRefused(lambda: self.heldout(path=p, analysis=a, model=Untouchable(), tokenizer=Untouchable()),
                           "has no text-v2 rendering")

    def test_tier2_arguments_on_a_tier1_run(self):
        self.assertRefused(lambda: self.heldout(labelgen="x", model=Untouchable(), tokenizer=Untouchable()),
                           "are tier-2 arguments")

    def edit_val(self, fn, name, run=None):
        run = run or self.zs
        vm = json.loads((Path(run) / "manifest.json").read_text())
        fn(vm)
        (Path(run) / "manifest.json").write_text(json.dumps(vm))
        cid = {self.zs: "t1-zeroshot", self.fs: "t1-4shot", self.cs: "t1-constrained"}[run]
        return self.TC.analysis_fixture(self.root, {cid: [run]}, [self.test], name=name)

    def test_constrained_variant_and_its_letter_ids(self):
        a = self.TC.analysis_fixture(self.root, {"t1-constrained": [self.cs]}, [self.test], name="c1")
        res = self.heldout(run=self.cs, analysis=a, out="hc")
        self.assertEqual({p["technique"] for p in read_lines(res["predictions"])}, {"prompting-constrained"})
        self.TC.check_with_analysis_run(self, res["manifest"], res["predictions"], self.cs, self.test, 1, "llm")
        a = self.edit_val(lambda m: m["config"].update(letter_token_ids={"A": 0, "B": 1, "C": 2}), "c2", run=self.cs)
        self.assertRefused(lambda: self.heldout(run=self.cs, analysis=a, out="hc2"),
                           "the option-letter token ids differ")

    def test_variant_must_be_a_tier1_variant(self):
        a = self.edit_val(lambda m: m["config"].update(variant="8shot"), "v1")
        self.assertRefused(lambda: self.heldout(analysis=a, model=Untouchable(), tokenizer=Untouchable()),
                           "variant '8shot' is not one of")

    # generation identity (round 2, H3)
    def test_device_flag_must_be_the_validation_runs(self):
        self.assertRefused(lambda: self.heldout(device="cpu", model=Untouchable(), tokenizer=Untouchable()),
                           "generation: --device cpu is not the validation run's requested device 'auto'")

    def test_device_dtype_versions_commit_must_be_the_validation_runs(self):
        # the reviewer's exploit (test_adv_prompting.test_device_dtype_versions_commit_not_compared), now refused
        a = self.edit_val(lambda m: m["config"].update(device={"requested": "auto", "resolved": "cuda",
                                                                "class": "cuda", "dtype": "bfloat16"}), "g1")
        self.assertRefused(lambda: self.heldout(analysis=a), "in ['class', 'dtype', 'resolved'] (dtype follows the device)")
        a = self.edit_val(lambda m: (m["config"].update(device={"requested": "auto", "resolved": "cpu",
                                                                 "class": PR.L.device_class("cpu"), "dtype": "float32"}),
                                     m["config"]["versions"].update(torch="2.1.0")), "g2")
        self.assertRefused(lambda: self.heldout(analysis=a, model=Untouchable(), tokenizer=Untouchable()),
                           "generation: versions of ['torch']")
        a = self.edit_val(lambda m: (m.update(git_commit="f" * 40), m["config"]["versions"].update(
            torch=PR.versions()["torch"])), "g3")
        self.assertRefused(lambda: self.heldout(analysis=a, model=Untouchable(), tokenizer=Untouchable()),
                           "generation: this checkout is at git commit 0000")
        a = self.edit_val(lambda m: (m.update(git_commit="0" * 40), m["config"].pop("versions")), "g4")
        self.assertRefused(lambda: self.heldout(analysis=a, model=Untouchable(), tokenizer=Untouchable()),
                           "records no config.versions")

    def test_dirty_tree_is_not_confirmatory(self):
        model, tok = self.named()
        with mock.patch.object(PR.T, "_git_info", return_value=("0" * 40, True)):
            res = PR.run_heldout(self.zs, self.analysis, self.test, "test_sim", str(self.root / "dirty"), model=model,
                                 tokenizer=tok)
        self.assertIn("git tree is dirty", json.loads(Path(res["manifest"]).read_text())["config"]
                      ["not_confirmatory_because"][-1])

    def test_compared_key_on_one_side_refused(self):
        # the reviewer's exploit (test_unrecorded_compared_key_skipped): a validation run without chat_template
        a = self.edit_val(lambda m: [m["config"].pop(k) for k in ("chat_template", "decoding", "letter_rule")], "k1")
        self.assertRefused(lambda: self.heldout(analysis=a), "recorded by only one of validation run")

    def test_validation_runs_confirmatory_propagates(self):
        real_identity = PR.identity
        with mock.patch.object(PR, "identity", side_effect=lambda *a: dict(real_identity(*a), confirmatory=True)):
            res = self.heldout()
        why = json.loads(Path(res["manifest"]).read_text())["config"]["not_confirmatory_because"]
        self.assertEqual(why, ["the validation run records confirmatory False"])

    def test_malformed_selected_entry_exits_2(self):
        # the reviewer's exploit (test_selected_runs_value_not_object_traceback)
        a = self.TC.analysis_fixture(self.root, {"t1-zeroshot": [self.zs]}, [self.test], name="bad",
                                     edit_selected=lambda s: s["t1-zeroshot"]["runs"].update({"0": "oops"}))
        model, tok = self.named()
        err = io.StringIO()
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(err):
            rc = PR.main(["--validation-run", self.zs, "--analysis-manifest", a, "--heldout", self.test,
                          "--heldout-split", "test_sim", "--out", str(self.root / "cli3")], model=model, tokenizer=tok)
        self.assertEqual(rc, 2)
        self.assertIn("must be {run_id, manifest_sha256}", err.getvalue())

    def test_cli(self):
        model, tok = self.named()
        argv = ["--validation-run", self.zs, "--analysis-manifest", self.analysis, "--heldout", self.test,
                "--heldout-split", "test_sim", "--out", str(self.root / "cli")]
        with contextlib.redirect_stdout(io.StringIO()), mock.patch.object(PR.T, "_git_info",
                                                                          return_value=self.TC.FAKE_GIT):
            self.assertEqual(PR.main(argv, model=model, tokenizer=tok), 0)
        for extra in (["--tier", "1"], ["--variants", "zeroshot"], ["--student", "student_0_6b"],
                      ["--max-new-tokens", "7"]):
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                PR.main(argv + extra, model=model, tokenizer=tok)


@unittest.skipUnless(TRAIN_STACK, SKIP_REASON)
class TestHeldoutTier2(unittest.TestCase):
    """prompting.run_heldout at tier 2, with the labelgen tool server, snapshots and episodes faked (tier2_setup,
    tier2_prompt_text, tier2_predictions, verify_labelgen, check_snapshots, snapshots_digest patched): the tier-2
    configuration guards (heldout.check_tier2_inputs) and the output's shape."""

    EXPLAIN = "explain prompt v2"
    LG = {"sha256": "1" * 64, "path": "/x/labelgen", "pinned": True}

    def setUp(self):
        import test_classical as TC
        self.TC = TC
        self._td = tempfile.TemporaryDirectory(prefix="heldout-t2-")
        self.root = Path(self._td.name)
        lock = TC.lock_patch(self.root)
        lock.start()
        self.addCleanup(lock.stop)
        self.addCleanup(self._td.cleanup)
        self.recs = [{"id": f"s{i}/c{i}/review", "task": "review", "snapshot_id": f"snap{i}"} for i in range(3)] + \
            [{"id": "s0/explain/q", "task": "explain", "snapshot_id": "snap0"}]
        self.test = write_jsonl(self.root / "heldout" / "test" / "tier2" / "test.jsonl", self.recs)
        val = write_jsonl(self.root / "split" / "tier2" / "val.jsonl", [{"id": "v/1"}])
        model, tok = self.model()
        vcfg = {"task": PR.TASK, "tier": 2, "variant": PR.TIER2_VARIANT, "technique": PR.TIER2_TECHNIQUE,
                "confirmatory": False, "student": PR.DEFAULT_STUDENT, "prompts": "tier2_llm.task_prompts(cite)",
                "explain_prompt_sha256": hashlib.sha256(self.EXPLAIN.encode()).hexdigest(),
                "decoding": {"greedy": True, "temperature": 0, "max_new_tokens": 8},
                "chat_template": PR.template_record(tok, True), "labelgen": dict(self.LG), "gate_pinned": True,
                "registries": {"review": ["get_property"], "explain": ["get_property"]},
                "tool_budget": {"review": 4, "explain": 4}, "versions": PR.versions(),
                "device": PR.L.device_record("auto", "cpu", "float32"), "calibration": "none"}
        self.vdir = self.root / "val2"
        self.vdir.mkdir()
        with mock.patch.object(PR.T, "_git_info", return_value=TC.FAKE_GIT):
            m = PR.T.create_manifest(run_id="prompting-cite-tier2-student_1_7b-seed0", repo_dir=PR.STUDY.parent,
                                     dataset_paths=[val], config=vcfg, seed=0, technique=PR.TIER2_TECHNIQUE, tier=2,
                                     model_id="injected:tiny-test", student_checkpoint_id="tiny-test",
                                     student_checkpoint_revision=None, wall_time_seconds=1.0, gpu_hours=0.0,
                                     started_at="2026-01-01T00:00:00+00:00", ended_at="2026-01-01T00:00:01+00:00",
                                     status="finished", prompt_text="PTEXT")
        PR.T.write_manifest(self.vdir / "manifest.json", m)

    @property
    def analysis(self):
        return self.TC.analysis_fixture(self.root, {"t2-cite": [str(self.vdir)]}, [self.test])

    def model(self):
        model, tok = tiny(["A B C D E review explain"])
        model.config._name_or_path = "tiny-test"
        return model, tok

    def run_t2(self, explain=None, lg=None, registries=("review", "explain"), out="held"):
        explain = self.EXPLAIN if explain is None else explain
        prompts = [types.SimpleNamespace(registry=("explain" if r["task"] == "explain" else "review")) for r in self.recs]
        setup = (explain, "/x/labelgen", lg or dict(self.LG), True, prompts, sorted(registries))

        def preds(policy, tok, prompts, labelgen, model_id, tech, seed=0):
            return [{"item_id": r["id"], "model_id": model_id, "technique": tech, "seed": seed,
                     "answer": {"analysis": "a"}, "transcript": []} for r in self.recs]
        model, tok = self.model()
        with mock.patch.object(PR, "tier2_setup", return_value=setup), \
                mock.patch.object(PR, "tier2_prompt_text", return_value="PTEXT"), \
                mock.patch.object(PR, "tier2_predictions", side_effect=preds), \
                mock.patch.object(PR.gold, "snapshots_digest", return_value={"snapshots_sha256": "s" * 64}), \
                mock.patch.object(PR.RO, "verify_labelgen", return_value=None), \
                mock.patch.object(PR, "check_snapshots", return_value=None), \
                mock.patch.object(PR.T, "_git_info", return_value=self.TC.FAKE_GIT):
            return PR.run_heldout(str(self.vdir), self.analysis, self.test, "test_sim", str(self.root / out),
                                  snapshots=str(self.root), labelgen="/x/labelgen", explain_prompt="e.md",
                                  model=model, tokenizer=tok)

    def test_tier2_output_meets_the_analysis_runs_contract(self):
        res = self.run_t2()
        preds = read_lines(res["predictions"])
        self.assertEqual([p["item_id"] for p in preds], [r["id"] for r in self.recs])  # Explain kept (simulated)
        cfg = self.TC.check_with_analysis_run(self, res["manifest"], res["predictions"], str(self.vdir), self.test, 2,
                                              "llm")
        self.assertEqual(cfg["labelgen"]["sha256"], self.LG["sha256"])

    def test_explain_prompt_must_be_the_validation_runs(self):
        with self.assertRaises(PR.Refused) as cm:
            self.run_t2(explain="another explain prompt")
        self.assertIn("--explain-prompt is not the validation run's explain prompt", str(cm.exception))

    def test_labelgen_must_be_the_validation_runs(self):
        with self.assertRaises(PR.Refused) as cm:
            self.run_t2(lg=dict(self.LG, sha256="2" * 64))
        self.assertIn("--labelgen is not the labelgen binary the validation run used", str(cm.exception))

    def test_registries_must_be_among_the_validation_runs(self):
        with self.assertRaises(PR.Refused) as cm:
            self.run_t2(registries=("review", "other"))
        self.assertIn("are not all among those the validation run offered", str(cm.exception))


if __name__ == "__main__":
    unittest.main()
