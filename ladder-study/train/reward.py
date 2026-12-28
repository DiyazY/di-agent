"""The pre-registered RL reward of one tier-2 episode or one tier-1 decider answer.

Plan §Stage 1 design, RL reward (``small-models-review-ladder-plan.md``): "RL reward:
gate fail → −1; gate pass → +1 correct, −1 wrong, −0.3 defer (correctness per the
correct-outcome column). A critic LLM is never part of the reward. The gate is frozen
at the pinned release."

Nothing about an outcome is decided here. The episode is scored by
``eval/harness.py::score_item`` (redacted gate, the pinned labelgen gate in
production) and the review value is ``metrics.UTILITY_VALUE`` of the harness's
outcome, so the reward cannot drift from the evaluation:

* review (row kind ``tier2``): gate fail → −1; else correct +1, wrong −1, undecided
  −0.3. Undecided is a defer *or* anything the harness does not read as a review
  action -- ``associate`` is not one (``harness.REVIEW_ACTIONS``), nor is an answer
  with no JSON object -- so both score −0.3 once the gate passes.
* Explain (row kind ``explain``): gate fail → −1; else +1 correct, −1 wrong. An
  Explain answer has no defer.

Which items are rewarded is decided by the dataset record alone: a tier-2 task record
(``gen/tier2_tasks.py`` writes ``tier: 2`` on review and Explain tasks, ``task:
"explain"`` on the latter). A prediction cannot promote a tier-1 record to a tier-2
episode by claiming ``tier: 2`` (tier-1 records have their own reward, below); a
prediction whose ``tier`` disagrees with its record, or that carries a ladder record, is refused. The transcript is always required: the
gate's tool-use rule is part of the frozen gate, so an episode without one is an
episode that called nothing.

The gate's violations are never returned, logged or stored: a violation fed back to
the model can hand it the answer (``eval/gate.py``). ``score_item`` drops them, and
this module only reads ``gate_passed`` and the outcome from its row.

Tier 1 (``rl_reward_tier1``), decision D-18 (2026-12-28): "tier 1 uses the frozen
+1/−1/−0.3 reward with the gate step read as 'a parseable decision letter'
(unparseable → −1); stated as the reading of the frozen reward, not a change. Same
reading for tier-1 DPO pairs (Task 1.7) and tier-1 distillation rejection (Task 1.6)."
One completion to one decider question (``sft.decide_messages``: ``action`` or
``orientation``) is read as the evaluation decider reads it (``rollout.tier1_letter``, the
reader ``rollout.tier1_outcome`` uses; no other parser exists here). The evaluation decider
(``tier1_llm.LogprobsBackend``) reads the FIRST GENERATED TOKEN through
``tier1_llm.letter_probs``; a prediction from a rollout carries that token's decoded text
(``first_token``, as GRPO passes it), and the letter is ``distill.token_letter`` of it. A
text-only prediction (no ``first_token``) is read by ``distill.strict_letter``, the first
whitespace word, none when the text starts with whitespace -- the closest reading
available without the tokens (a word of several tokens, "A,", can still read otherwise):

* no such letter (empty completion, prose, a letter outside the question's options) →
  −1, the gate step failed;
* a letter → ``metrics.UTILITY_VALUE`` of ``rollout.tier1_outcome``: +1 the gold letter,
  −0.3 the action question's ``C`` (defer), −1 any other letter. The orientation
  question's ``C`` (unclear) is an answer, not a defer: gold where neither order is
  causal, wrong elsewhere (``sft.orientation_letter``).

Which records are rewarded at tier 1 is again the record's alone: a tier-1 record
(no ``tier`` or ``tier: 1``, not an Explain task) that tier 0 does not settle
(``sft.check_tier1_record``, as SFT skips settled ones); a prediction claiming
another tier, or carrying a ladder record, is refused, and ``rl_reward`` refuses
tier-1 records, so a prediction cannot move a record to the other reward either way.
"""

from __future__ import annotations

import os
import sys
from typing import Callable, Optional

_EVAL = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "eval")
if _EVAL not in sys.path:
    sys.path.insert(0, _EVAL)

import harness as H  # noqa: E402
import metrics as M  # noqa: E402

GATE_FAIL = -1.0
EXPLAIN_CORRECT, EXPLAIN_WRONG = 1.0, -1.0
REWARDED_KINDS = ("tier2", "explain")
TIER1_QUESTIONS = ("action", "orientation")
D18 = ("D-18 (2026-12-28): tier 1 uses the frozen +1/-1/-0.3 reward with the gate step read as 'a parseable "
       "decision letter' (unparseable -> -1); the reading of the frozen reward, not a change")


class RewardError(ValueError):
    """An episode the RL reward is not defined for."""


def _is_tier2_record(rec: dict) -> bool:
    tier = rec.get("tier")
    return rec.get("task") == "explain" or (type(tier) is int and tier == 2)


def rl_reward(pred: dict, rec: dict, gate: Callable, snapshots: Optional[str] = None) -> float:
    """The reward of one episode: ``pred`` is the prediction record (``answer``,
    ``transcript``, ``item_id``), ``rec`` its dataset record. Raises ``RewardError``
    for anything that is not a tier-2 review or Explain item; the harness's own
    ``DataError`` (also a ValueError) for a malformed one."""
    item = pred.get("item_id")
    if not _is_tier2_record(rec):
        raise RewardError(f"{item}: rl_reward is defined for tier-2 review and Explain records (tier 1: "
                          f"rl_reward_tier1); this record has tier={rec.get('tier')!r}, task={rec.get('task')!r}")
    if "tier" in pred and not (type(pred["tier"]) is int and pred["tier"] == 2):
        raise RewardError(f"{item}: prediction says tier={pred['tier']!r}, its record is a tier-2 task")
    if "ladder_action" in pred:
        raise RewardError(f"{item}: a ladder record is not a tier-2 episode")
    row = H.score_item(pred, rec, gate, snapshots, "full", require_transcript=True, redact=True)
    kind = row["kind"]
    if kind not in REWARDED_KINDS:
        raise RewardError(f"{pred.get('item_id')}: the RL reward is defined for tier-2 review and Explain "
                          f"episodes, not {kind!r} items")
    if not row["gate_passed"]:
        return GATE_FAIL
    if kind == "tier2":
        return M.UTILITY_VALUE[row["outcome"]]
    return EXPLAIN_CORRECT if row["correct"] else EXPLAIN_WRONG


def rl_reward_tier1(pred: dict, rec: dict) -> float:
    """The D-18 reward of one tier-1 decider answer (module docstring): ``pred`` has
    ``item_id``, ``question``, ``completion`` (the generated text) and, from a rollout,
    ``first_token`` (the first generated token decoded alone); ``rec`` is its tier-1
    dataset record. Raises ``RewardError`` for anything else."""
    import rollout as RO  # noqa: E402  (train/; imported here: rollout imports this module)
    import sft  # noqa: E402
    item = pred.get("item_id")
    tier = rec.get("tier")
    if _is_tier2_record(rec) or ("tier" in rec and not (type(tier) is int and tier == 1)):
        raise RewardError(f"{item}: the tier-1 reward is defined for tier-1 records; this record has "
                          f"tier={tier!r}, task={rec.get('task')!r}")
    if "tier" in pred and not (type(pred["tier"]) is int and pred["tier"] == 1):
        raise RewardError(f"{item}: prediction says tier={pred['tier']!r}, its record is a tier-1 record")
    if "ladder_action" in pred:
        raise RewardError(f"{item}: a ladder record is not a tier-1 decider answer")
    if not sft.check_tier1_record(rec):
        raise RewardError(f"{item}: tier 0 settles this record; it never reaches the tier-1 decider")
    question = pred.get("question")
    if question not in TIER1_QUESTIONS:
        raise RewardError(f"{item}: question must be one of {TIER1_QUESTIONS}, got {question!r}")
    if question == "orientation" and not rec["undirected"]:
        raise RewardError(f"{item}: a directed candidate has no orientation question")
    completion = pred.get("completion")
    if not isinstance(completion, str):
        raise RewardError(f"{item}: completion must be the generated text")
    first = pred.get("first_token")
    if first is not None and not isinstance(first, str):
        raise RewardError(f"{item}: first_token must be the first generated token's text")
    if RO.tier1_letter(question, completion, first) is None:
        return GATE_FAIL  # D-18: the gate step is a parseable decision letter
    return M.UTILITY_VALUE[RO.tier1_outcome(rec, question, completion, first)]
