"""The pre-registered RL reward of one tier-2 episode.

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
"explain"`` on the latter). A prediction cannot promote a tier-1 record to a rewarded
episode by claiming ``tier: 2``; a prediction whose ``tier`` disagrees with its record,
or that carries a ladder record, is refused. The transcript is always required: the
gate's tool-use rule is part of the frozen gate, so an episode without one is an
episode that called nothing.

The gate's violations are never returned, logged or stored: a violation fed back to
the model can hand it the answer (``eval/gate.py``). ``score_item`` drops them, and
this module only reads ``gate_passed`` and the outcome from its row.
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
        raise RewardError(f"{item}: the RL reward is defined for tier-2 review and Explain records; this "
                          f"record has tier={rec.get('tier')!r}, task={rec.get('task')!r}")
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
