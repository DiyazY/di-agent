"""Task 1.5: LoRA SFT on gold labels (tier 1).

    python ladder-study/train/sft.py --config <config.json> --out <run dir> [--run-id ID]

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

Tier 2 is refused (``GoldTrajectoryUnavailable``): the plan's Task 1.5 tier-2 gold
tool-call trajectories are to be derived from snapshots, and the derivation policy
(which tool calls, the responses ``labelgen tools`` gives on the snapshot, the answer
text) is not fixed yet -- open decision D-19. See ``train/README.md``.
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
    """Tier-2 SFT needs gold tool-call trajectories the task records do not hold."""


TIER2_REFUSAL = ("tier-2 SFT is not built: the plan's Task 1.5 tier-2 gold tool-call trajectories are to be derived "
                 "from snapshots, and the derivation policy (which tool calls, their labelgen-tools responses on the "
                 "snapshot, the answer text) is not fixed -- open decision D-19; see train/README.md")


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


def build(cfg: TrainConfig, read_hashes: dict | None = None):
    """The conversations an SFT config trains on; raises before any model work.
    ``read_hashes`` receives the sha256 of every file parsed."""
    if cfg.technique != "sft":
        raise ConfigError(f"sft.py runs sft configs, not {cfg.technique}")
    if cfg.tier == 2:
        raise GoldTrajectoryUnavailable(TIER2_REFUSAL)
    return tier1_conversations(read_records(cfg, read_hashes))


def prompt_text() -> str:
    """What the manifest hashes as the prompt: the decider's system prompt and questions."""
    return "\n".join([P.DECIDE_PROMPT + "/" + RENDERER, P.LOGPROBS_SYSTEM, P.ACTION_QUESTION,
                      *(t for _, t in P.ACTION_OPTIONS), P.ORIENTATION_QUESTION])


def main(argv=None, **inject) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--run-id")
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    hashes: dict = {}
    data = build(cfg, hashes)
    import loop
    res = loop.run(cfg, a.out, data, run_id=a.run_id, prompt_text=prompt_text(), read_hashes=hashes, **inject)
    print(f"{res.steps} steps, stopped by {res.stopped_by}; manifest {res.manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
