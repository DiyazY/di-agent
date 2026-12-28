"""Task 1.5: LoRA SFT on gold labels (tier 1) and gold tool-call trajectories (tier 2).

    python ladder-study/train/sft.py --config <config.json> --out <run dir> [--run-id ID]
    python ladder-study/train/sft.py --config <tier-2 config.json> --out <run dir> \
        --labelgen <pinned labelgen> --snapshots <snapshots dir> [--explain-prompt <explain-v2 filled>]

Tier 1. Each training record becomes the conversations di-agent's tier-1 decider
(``openai-logprobs``, ``pilot/tier1_llm.py``) has with the model, built by the same
code the evaluation uses (``pilot/prompts.py``: ``LOGPROBS_SYSTEM``, ``letter_prompt``
over the record's ``text-v2`` rendering), so training prompts equal evaluation prompts.
The target is the gold letter:

* action question -- ``A`` (confirm) when the candidate is causal
  (``metrics.candidate_label``: for an undirected candidate the higher-precedence label
  of its two orders), else ``B`` (reject). Never ``C`` (defer): the correct-outcome
  table scores a defer as undecided, never correct.
* orientation question (undirected candidates, as the decider asks it) -- ``A`` when
  from→to is the causal order, ``B`` when to→from is, ``C`` (unclear) when neither is.

The decision tier runs with thinking off (``reasoning_effort`` "none"), so the chat
is rendered with ``enable_thinking=False``. Records tier 0 settles (``tier0.settled``)
never reach tier 1 and are skipped; a composition label that tier 0 did not settle, a
renderer other than ``text-v2`` and a record of a held-out family are refused.

Tier 2: decision D-19(i) (2026-12-28), "tier-2 gold trajectories: a deterministic
template per snapshot, fixed before any training — call the `labelgen tools` that return
every `gate_require` element, then the final answer citing them with the gold decision."
``train/gold.py`` builds one conversation per tier-2 task record (review or Explain) with
the pinned ``labelgen`` (tool server and gate; ``--labelgen``, ``--snapshots``, and
``--explain-prompt`` when the file holds Explain tasks): the evaluation's prompts and tools,
the selected tool calls, the server's answer lines as tool messages, the cited gold answer;
every trajectory is verified by ``eval/harness.score_item`` with that gate (passed and
correct) before it is used, and a record that cannot be is refused and counted. Training
is ``loop.encode_turns``: one example per assistant turn (the tool-call turn and the
answer), tool messages as context only; thinking off, as the rollouts run tier 2. The
manifest's ``data`` records the template version and rule, the labelgen path, sha256 and
build revision, and the counts (records, built, refused by reason). See ``train/README.md``.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
for _d in (HERE, STUDY / "pilot"):
    if str(_d) not in sys.path:
        sys.path.insert(0, str(_d))

import common  # noqa: E402  (pilot: the held-out record guard; puts eval/ and gen/ on sys.path)
import metrics as M  # noqa: E402
import prompts as P  # noqa: E402
from config import ConfigError, TrainConfig, load_config  # noqa: E402
from loop import Conversation, hash_key, hash_read  # noqa: E402  (torch-free; torch is imported only to train)

RENDERER = "text-v2"
DECIDE_TEMPLATE_KWARGS = {"enable_thinking": False}


class GoldTrajectoryUnavailable(ConfigError):
    """Tier-2 SFT asked of a path that cannot build its gold trajectories (no labelgen or
    snapshots given; the MLX smoke path)."""


TIER2_NEEDS_GATE = ("tier-2 SFT trains on D-19(i) gold trajectories, built and verified with the pinned labelgen: "
                    "pass --labelgen (tool server and gate) and --snapshots (and --explain-prompt for Explain tasks)")


def action_letter(rec: dict) -> str:
    cand = M.candidate_label(rec["label"], rec.get("label_reverse"), bool(rec["undirected"]))
    if cand == M.COMPOSITION:
        raise ValueError(f"{rec['id']}: a composition candidate tier 0 did not settle; it has no tier-1 gold letter")
    return P.LETTERS[0] if cand == M.CAUSAL else P.LETTERS[1]


def orientation_letter(rec: dict) -> str:
    fwd, rev = rec["label"] == M.CAUSAL, rec["label_reverse"] == M.CAUSAL
    if fwd and rev:
        raise ValueError(f"{rec['id']}: causal in both orders; no single gold orientation")
    return P.LETTERS[0] if fwd else P.LETTERS[1] if rev else P.LETTERS[2]


def decide_messages(rec: dict, question: str) -> list[dict]:
    """System and user message of one decider question, as ``pilot/tier1_llm.py`` sends it."""
    if question == "action":
        q, opts = P.ACTION_QUESTION, P.ACTION_OPTIONS
    elif question == "orientation":
        if not rec["undirected"]:
            raise ValueError(f"{rec['id']}: a directed candidate has no orientation question")
        q, opts = P.ORIENTATION_QUESTION, P.orientation_options(rec["from"], rec["to"])
    else:
        raise ValueError(f"unknown question {question!r}")
    return [{"role": "system", "content": P.LOGPROBS_SYSTEM},
            {"role": "user", "content": P.letter_prompt(rec["rendering"], q, opts)}]


def check_tier1_record(rec: dict) -> bool:
    """True if the record is trained on; False if tier 0 settles it. Raises on a record
    training must not see or cannot render as evaluated."""
    common.check_record(rec)
    if rec.get("renderer") != RENDERER:
        raise ValueError(f"{rec.get('id')}: renderer {rec.get('renderer')!r}, expected {RENDERER}")
    return not (rec.get("tier0") or {}).get("settled")


def tier1_conversations(records: list[dict]):
    out = []
    for rec in records:
        if not check_tier1_record(rec):
            continue
        golds = [("action", action_letter(rec))]
        if rec["undirected"]:
            golds.append(("orientation", orientation_letter(rec)))
        for question, letter in golds:
            msgs = decide_messages(rec, question) + [{"role": "assistant", "content": letter}]
            out.append(Conversation(f"{rec['id']}#{question}", tuple(msgs), template_kwargs=dict(DECIDE_TEMPLATE_KWARGS)))
    if not out:
        raise ValueError("no trainable tier-1 records")
    return out


def parse_jsonl(raw: bytes, path: str, check=common.check_record) -> list[dict]:
    """``common.read_jsonl`` over bytes already read (and hashed): blank lines skipped,
    every record through ``check`` (default: refuses real records and held-out families)."""
    out = []
    for line in raw.decode("utf-8").splitlines():
        if line.strip():
            rec = json.loads(line)
            if check:
                check(rec, path)
            out.append(rec)
    return out


def read_records(cfg: TrainConfig, read_hashes: dict | None = None) -> list[dict]:
    """The records of the config's train files, each file read once; the sha256 of the
    bytes parsed goes into ``read_hashes`` (for the manifest)."""
    recs = []
    for path in cfg.train_data:
        raw, sha = hash_read(path)
        recs += parse_jsonl(raw, path)
        if read_hashes is not None:
            read_hashes[hash_key(path)] = sha
    ids = [r["id"] for r in recs]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate record ids across train_data")
    return recs


def build(cfg: TrainConfig, read_hashes: dict | None = None, *, labelgen: str | None = None,
          snapshots: str | None = None, explain_prompt: str | None = None, allow_unpinned_gate: bool = False,
          gate=None, report: dict | None = None):
    """The conversations an SFT config trains on; raises before any model work.
    ``read_hashes`` receives the sha256 of every file parsed. Tier 2 needs ``labelgen``
    (resolved once; refused unless it is the pinned release -- ``allow_unpinned_gate`` and
    an injected ``gate`` are for tests only) and ``snapshots``; ``report`` receives the data
    report (``gold.build``'s, plus the labelgen record). Tier 1 refuses them."""
    if cfg.technique != "sft":
        raise ConfigError(f"sft.py runs sft configs, not {cfg.technique}")
    if cfg.tier == 1:
        given = [n for n, v in (("labelgen", labelgen), ("snapshots", snapshots), ("explain prompt", explain_prompt))
                 if v is not None]
        if given:
            raise ConfigError(f"tier-1 SFT has no gate, tool server or Explain task; {given} not used")
        return tier1_conversations(read_records(cfg, read_hashes))
    if not labelgen or not snapshots:
        raise GoldTrajectoryUnavailable(TIER2_NEEDS_GATE)
    import gold
    import rollout as RO
    from config import check_input_path
    check_input_path(snapshots, "the snapshots directory", is_dir=True)
    labelgen = os.path.realpath(labelgen)  # the file hashed, verified and executed is one file
    lg = RO.labelgen_info(labelgen)
    gate_pinned = RO.require_pinned(lg, allow_unpinned_gate)
    recs = read_records(cfg, read_hashes)
    if gate is None:
        import gate as G
        gate = G.LabelgenGate(labelgen)
    convs, rep = gold.build(recs, explain_prompt, labelgen, snapshots, gate)
    regs = sorted({r.get("registry") or "review" for r in recs})  # as pilot/tier2_llm.py defaults it
    RO.verify_labelgen(lg, regs)  # the binary and schemas the trajectories were built with, unchanged
    rep.update({"labelgen": lg, "gate_pinned": gate_pinned, "snapshots": str(Path(snapshots).resolve()),
                "registries": {r: sorted(t["function"]["name"] for t in RO.offered_tools(labelgen, r)) for r in regs}})
    if report is not None:
        report.update(rep)
    return convs


def prompt_text(cfg: TrainConfig | None = None, explain_prompt: str | None = None) -> str:
    """What the manifest hashes as the prompt: tier 1 the decider's system prompt and
    questions; tier 2 the reasoner's and Explain prompts (``distill.prompt_text``)."""
    if cfg is not None and cfg.tier == 2:
        import distill
        return distill.prompt_text(cfg, explain_prompt)
    return "\n".join([P.DECIDE_PROMPT + "/" + RENDERER, P.LOGPROBS_SYSTEM, P.ACTION_QUESTION,
                      *(t for _, t in P.ACTION_OPTIONS), P.ORIENTATION_QUESTION])


def main(argv=None, **inject) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--run-id")
    ap.add_argument("--labelgen", help="tier 2: labelgen built at STUDY.lock's di_agent_commit (tools + gate)")
    ap.add_argument("--snapshots", help="tier 2: the snapshots directory of the tier-2 train tasks")
    ap.add_argument("--explain-prompt", help="tier 2 with Explain tasks: the filled explain-v2 prompt")
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    explain = None
    if a.explain_prompt:
        from config import check_input_path
        check_input_path(a.explain_prompt, "the explain prompt")
        explain = Path(a.explain_prompt).read_text(encoding="utf-8")
    hashes: dict = {}
    rep: dict = {}
    data = build(cfg, hashes, labelgen=a.labelgen, snapshots=a.snapshots, explain_prompt=explain,
                 allow_unpinned_gate=inject.pop("allow_unpinned_gate", False),  # tests only
                 gate=inject.pop("gate", None), report=rep)
    import loop
    res = loop.run(cfg, a.out, data, run_id=a.run_id, prompt_text=prompt_text(cfg, explain), read_hashes=hashes,
                   data_report=rep or None, **inject)
    print(f"{len(data)} conversations; {res.steps} steps, stopped by {res.stopped_by}; manifest {res.manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
