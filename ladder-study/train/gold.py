"""Tier-2 gold tool-call trajectories for SFT (plan Task 1.5), decision D-19(i).

D-19(i), as decided (2026-12-28): "tier-2 gold trajectories: a deterministic template per
snapshot, fixed before any training — call the `labelgen tools` that return every
`gate_require` element, then the final answer citing them with the gold decision."

One tier-2 task record (review or Explain, as ``gen/tier2_tasks.py`` writes it; see
``eval/SCHEMA.md`` "Tier-2 task record") and its snapshot become one conversation, in
exactly the shape the evaluation and the rollouts run an episode:

* system and user message: ``pilot/tier2_llm.task_prompts`` with the ``cite`` variant
  (``rollout.tier2_prompt``: review ``reasonSystem`` + citation addendum, user = the
  record's ``rendering``; Explain the filled explain-v2 prompt + value addendum, user = the
  question);
* tools: ``labelgen tools -schemas -registry <registry>``, refused unless their names are
  STUDY.lock's for that registry (``rollout.offered_tools`` / ``dpo.registry_tool_names``);
* one assistant turn carrying every selected tool call (below), in Qwen3's hermes form as
  ``rollout.parse_tool_calls`` reads it back: ``content`` "", ``tool_calls`` with ids
  ``call_0_<i>`` and the arguments as JSON text;
* one tool message per call: the answer line of the real ``labelgen tools -snapshot ...
  -registry ... -transcript ...`` process, byte for byte -- the episode is driven through
  ``pilot/tier2_llm.run_episode`` against that server by ``rollout.drive_episode``, the code
  ``rollout.run_tier2`` runs, with a scripted chat in place of a sampled policy;
* the final answer, one JSON object (``harness.parse_answer`` reads it), citing every
  ``gate_require`` element with the number a tool response of this episode showed for it
  (none required: the extension's first citable element, below), with the gold decision:

  - review: ``{"analysis", "suggested_action", "from", "citations"}``. The gold action is
    the first of (confirm from ``from``; confirm from ``to``, undirected candidates only;
    reject) whose outcome under the correct-outcome table (``metrics.ladder_outcome`` on the
    record's ``label`` / ``label_reverse``) is ``correct``; a directed confirm names its
    ``from``, a reject names ``""``;
  - Explain: ``{"answer", "value", "citations"}`` with ``value`` = the record's
    ``explain_truth``.

  A property is cited as ``{"kind": "property", "id", "value"}``; a relationship as
  ``{"kind": "edge", "id": <label>, "from", "to"}`` (its ends as the response gives them)
  plus the first number the response object carries among ``EDGE_NUMBERS``.

**The tool-selection rule** (``RULE``), fixed here before any training. The episode's tools
are taken in the order ``labelgen tools -schemas`` lists them (the order the model is
offered them; for both registries it is STUDY.lock's order). For a tool and an element the
candidate arguments are, from the tool's pinned schema:

  1. the tool has a ``property`` parameter: ``{"property": p}`` for each property the
     element names (a property: its id; a relationship: its ``from``, then its ``to``);
  2. else it has ``from`` and ``to`` parameters: a property ``{"from": p}``, then
     ``{"to": p}``; a relationship ``{"from": from, "to": to}``, then the reverse;
  3. else it has no required parameter: ``{}``;
  4. else the tool is never selected.

Arguments are sent as ``json.dumps(args, ensure_ascii=False)``, the text
``rollout.parse_tool_calls`` gives a generated call. Elements are taken in ``gate_require``
order. An element a call selected earlier already shows takes no new call; otherwise the
first (tool, arguments) in that order whose response shows it is selected. A response shows
an element when one JSON object in it (depth first, in document order) names it under the
keys the gate reads (``id`` / ``property`` for a property, ``proposition_id`` / ``label``
for a relationship, whose ``from`` / ``to`` are its ends in either order) with a number in a
field the gate accepts for it (a property's ``value``; a relationship's ``EDGE_NUMBERS``).
The gate also reads plain-text responses; the selection does not, so it is never wider than
the gate. Responses are those of a separate probe session of the same server on the same
snapshot (the server answers each call from the snapshot alone), and the episode's own tool
messages must equal them.

**Template extension (``d19i-v2``, strict truth fields ``d19i-v3``)**, fixed with the template before any training, so that
the gold answer is grounded in what the episode read:

  (a) Explain: after the ``gate_require`` calls, if no selected call's response shows the
      answer's truth value (``explain_truth``), the first (tool, arguments) in ``-schemas``
      order whose response shows it is added. Arguments by the same schema rule, over the
      ``gate_require`` elements in order, deduplicated, and then ``{}`` for a tool with no
      required parameter (so a record with no element, ``subject_count``, still reaches the
      parameter-free tools). Strict (``d19i-v3``): a response shows the value only in the
      field ``TRUTH_FIELDS`` names for the record's template --

        property_value         ``value`` of the object naming the asked property
        property_status        ``status`` of the object naming the asked property
        relationship_sign      ``direction`` of the object naming the asked relationship
        relationship_strength  ``effective`` of the object naming the asked relationship
        subject_count          ``counts.subjects`` of a state response
        neighbour_max_r        ``candidate`` of a row of a candidates response

      (the asked element is the record's one ``gate_require`` element; a relationship's
      object names its label and both ends) -- compared as a string exactly, an integer truth
      an integer exactly, any other number within ``max(explain_tolerance, 1e-12)``, a
      boolean never. An equal value in any other field does not count, and a template without
      an entry is never shown (no any-leaf fallback). No such call: refused ``answer_unreachable``; one that
      brings the calls to the budget: ``over_budget``. (Review answers are decisions, not values.)
  (b) ``gate_require`` empty (``subject_count``): the answer cites the first element the
      selected calls' responses show, in call order, objects depth first in document order --
      a property (``id`` / ``property`` naming it and a numeric ``value``) or a relationship
      (``proposition_id`` / ``label``, string ``from`` and ``to``, and a number among
      ``EDGE_NUMBERS``), cited as above. None: refused ``no_citable_element``.

**Refusals** (counted by reason, never emitted): an element no candidate call shows
(``unreachable``); as many calls as the episode's budget or more (``prompts.REASON_MAX_CALLS``
6, Explain ``EXPLAIN_MAX_CALLS`` 10: ``over_budget``, the extension's answer call included -- at
the budget ``tier2_llm.run_episode`` sends the answer turn after an extra "No more tool calls"
user message and without tools, a context the template does not build, so the gold stays
strictly under the budget); an element kind other than property or
edge (``unknown_element``); an episode whose tool messages differ from the probe
(``episode_mismatch``, also a loop that does not end with the scripted answer); and every built episode is scored by ``eval/harness.score_item``
with the gate (redacted, transcript required -- ``rollout.score_tier2``, as the RL reward
scores it): a gate failure is ``gate_failed`` and a passing answer that is not correct is
``not_correct``; the extension adds ``answer_unreachable`` and ``no_citable_element``.
``sft.build`` passes the gate: the pinned
release only (``rollout.require_pinned``; tests opt out with an injected
``allow_unpinned_gate``, recorded as ``gate_pinned: false``), re-verified after the build
(``rollout.verify_labelgen``).
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import tempfile
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
for _d in (HERE, STUDY / "pilot", STUDY / "eval"):
    if str(_d) not in sys.path:
        sys.path.insert(0, str(_d))

import metrics as M  # noqa: E402
import rollout as RO  # noqa: E402
import tier2_llm as T2  # noqa: E402
from loop import Conversation  # noqa: E402

D19I = ("tier-2 gold trajectories: a deterministic template per snapshot, fixed before any training — call the "
        "`labelgen tools` that return every `gate_require` element, then the final answer citing them with the "
        "gold decision.")
TEMPLATE = "d19i-v3"
RULE = ("per-element-first-shown: gate_require in order; an element an earlier selected call shows takes none; else "
        "the first tool in -schemas order, arguments by the schema rule (property param -> each property the element "
        "names; from/to params -> from, then to / the edge's ends, then reversed; no required param -> {}), whose "
        "response object names the element with a gate-accepted number; v2: (a) Explain, if no selected response "
        "shows explain_truth, add the first tool in -schemas order (same arguments over the gate_require elements, "
        "then {} for a tool with no required param) whose response shows it in the template's truth field (v3, TRUTH_FIELDS: property_value value / property_status "
        "status of the asked property's object; relationship_sign direction / relationship_strength effective of the "
        "asked relationship's object; subject_count counts.subjects of a state response; neighbour_max_r candidate of "
        "a candidates row; no entry -> never), within the budget, else answer_unreachable; (b) gate_require empty: cite the first property/edge with a gate-accepted number the "
        "selected responses show, in call order, else no_citable_element")
EDGE_NUMBERS = ("effective", "established", "ema_weight", "confidence", "n_observations")
ID_KEYS = {"property": ("id", "property"), "edge": ("proposition_id", "label")}
REFUSAL_REASONS = ("unknown_element", "unreachable", "over_budget", "answer_unreachable", "no_citable_element",
                   "episode_mismatch", "gate_failed", "not_correct")
GOLD_MODEL_ID = "gold-" + TEMPLATE
THINKING_OFF = dict(RO.THINKING_OFF)


class GoldRefused(ValueError):
    """A record the D-19(i) template cannot turn into a gate-passing, correct trajectory."""

    def __init__(self, item_id: str, reason: str, detail: str):
        if reason not in REFUSAL_REASONS:
            raise ValueError(f"unknown refusal reason {reason!r}")
        self.item_id, self.reason = item_id, reason
        super().__init__(f"{item_id}: refused ({reason}): {detail}")


# --- what a response shows ------------------------------------------------------------------

def _is_num(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def _objects(v):
    """Every JSON object in ``v``, depth first, in document order."""
    if isinstance(v, dict):
        yield v
        for x in v.values():
            yield from _objects(x)
    elif isinstance(v, list):
        for x in v:
            yield from _objects(x)


def _names(o: dict, kind: str, ident: str) -> bool:
    return any(isinstance(o.get(k), str) and o[k] == ident for k in ID_KEYS[kind])


def citation_shown(response: str, el: dict) -> Optional[dict]:
    """The citation of ``el`` that ``response`` (one tool message) shows, or None (module
    docstring: object path only, the first matching object)."""
    try:
        v = json.loads(response)
    except json.JSONDecodeError:
        return None
    kind = el["kind"]
    for o in _objects(v):
        if not _names(o, kind, el["id"]):
            continue
        if kind == "property":
            if _is_num(o.get("value")):
                return {"kind": "property", "id": el["id"], "value": o["value"]}
            continue
        f, t = o.get("from"), o.get("to")
        if {f, t} != {el["from"], el["to"]} or not (isinstance(f, str) and isinstance(t, str)):
            continue
        for k in EDGE_NUMBERS:
            if _is_num(o.get(k)):
                return {"kind": "edge", "id": el["id"], "from": f, "to": t, k: o[k]}
    return None


def first_citable(responses) -> Optional[dict]:
    """Extension (b): the first element the responses show, in order, objects depth first in
    document order -- a property with a numeric ``value`` or a relationship with string ends
    and a number among ``EDGE_NUMBERS`` -- as its citation; None if there is none."""
    for r in responses:
        try:
            v = json.loads(r)
        except json.JSONDecodeError:
            continue
        for o in _objects(v):
            pid = next((o[k] for k in ID_KEYS["property"] if isinstance(o.get(k), str)), None)
            if pid is not None and _is_num(o.get("value")):
                return {"kind": "property", "id": pid, "value": o["value"]}
            label = next((o[k] for k in ID_KEYS["edge"] if isinstance(o.get(k), str)), None)
            f, t = o.get("from"), o.get("to")
            if label is not None and isinstance(f, str) and isinstance(t, str):
                for k in EDGE_NUMBERS:
                    if _is_num(o.get(k)):
                        return {"kind": "edge", "id": label, "from": f, "to": t, k: o[k]}
    return None


def _leaf_equals(x, value, tol: float) -> bool:
    if isinstance(value, bool) or isinstance(x, bool):
        return False
    if isinstance(value, str):
        return isinstance(x, str) and x == value
    if isinstance(value, int):
        return isinstance(x, int) and x == value
    if isinstance(value, float):
        return _is_num(x) and abs(float(x) - value) <= max(tol, 1e-12)
    return False


def _element_field(field: str):
    """The truth is ``field`` of an object naming the record's one ``gate_require`` element
    (a property under ``id`` / ``property``; a relationship under ``proposition_id`` /
    ``label`` with its ends in either order)."""
    def read(v, rec):
        req = rec.get("gate_require") or []
        if len(req) != 1 or req[0].get("kind") not in ID_KEYS:
            return
        el = req[0]
        for o in _objects(v):
            if not _names(o, el["kind"], el["id"]):
                continue
            if el["kind"] == "edge" and {o.get("from"), o.get("to")} != {el["from"], el["to"]}:
                continue
            if field in o:
                yield o[field]
    return read


def _state_subjects(v, rec):
    if isinstance(v, dict) and isinstance(v.get("counts"), dict) and "subjects" in v["counts"]:
        yield v["counts"]["subjects"]


def _candidate_ids(v, rec):
    if isinstance(v, dict) and isinstance(v.get("candidates"), list):
        for row in v["candidates"]:
            if isinstance(row, dict) and "candidate" in row:
                yield row["candidate"]


# Extension (a), strict: per Explain template, the response field that carries its truth
# (eval/SCHEMA.md "Truth from"). A template without an entry never qualifies a call.
TRUTH_FIELDS = {
    "property_value": ("`value` of the object naming the asked property", _element_field("value")),
    "property_status": ("`status` of the object naming the asked property", _element_field("status")),
    "relationship_sign": ("`direction` of the object naming the asked relationship (label and ends)",
                          _element_field("direction")),
    "relationship_strength": ("`effective` of the object naming the asked relationship (label and ends)",
                              _element_field("effective")),
    "subject_count": ("`counts.subjects` of a state response (top-level `counts` object)", _state_subjects),
    "neighbour_max_r": ("`candidate` of a row of a candidates response (top-level `candidates` list)",
                        _candidate_ids),
}


def truth_shown(rec: dict, response: str) -> bool:
    """Extension (a): whether ``response`` shows the Explain truth in the field
    ``TRUTH_FIELDS`` names for the record's template (strings and integers exactly, other
    numbers within the record's tolerance, booleans never); an equal value in any other
    field does not count, and a template without an entry is never shown."""
    entry = TRUTH_FIELDS.get(rec.get("template"))
    if entry is None:
        return False
    try:
        v = json.loads(response)
    except json.JSONDecodeError:
        return False
    tol = float(rec.get("explain_tolerance") or 0.0)
    return any(_leaf_equals(x, rec["explain_truth"], tol) for x in entry[1](v, rec))


def element_properties(el: dict) -> list:
    return [el["id"]] if el["kind"] == "property" else [el["from"], el["to"]]


def candidate_args(tool: dict, el: dict) -> list:
    """The arguments the rule tries for ``tool`` and ``el`` (module docstring, steps 1-4)."""
    params = (tool.get("function") or {}).get("parameters") or {}
    props = params.get("properties") or {}
    if "property" in props:
        return [{"property": p} for p in element_properties(el)]
    if "from" in props and "to" in props:
        if el["kind"] == "property":
            return [{"from": el["id"]}, {"to": el["id"]}]
        return [{"from": el["from"], "to": el["to"]}, {"from": el["to"], "to": el["from"]}]
    if not params.get("required"):
        return [{}]
    return []


def args_text(args: dict) -> str:
    return json.dumps(args, ensure_ascii=False)


class Probe:
    """One ``labelgen tools`` session on the record's snapshot, for selection only; each
    (tool, arguments) is asked once."""

    def __init__(self, labelgen: str, prompt: RO.Tier2Prompt):
        self._td = tempfile.TemporaryDirectory(prefix="gold-probe-")
        self.server = T2.ToolServer(labelgen, prompt.snapshot, prompt.registry,
                                    os.path.join(self._td.name, "probe.jsonl"))
        self.item_id = prompt.item_id
        self.seen: dict = {}

    def __call__(self, name: str, args: str) -> str:
        if (name, args) not in self.seen:
            self.seen[(name, args)] = self.server.call(name, args)
        return self.seen[(name, args)]

    def close(self):
        self.server.close()
        rc = self.server.p.wait(timeout=10)
        err = self.server.p.stderr.read()[:300] if rc else ""
        for pipe in (self.server.p.stdout, self.server.p.stderr):
            pipe.close()
        self._td.cleanup()
        if rc != 0:
            raise RO.ToolServerError(f"{self.item_id}: labelgen tools (probe) exited {rc}: {err}")


def select_calls(rec: dict, prompt: RO.Tier2Prompt, probe: Callable[[str, str], str]) -> list:
    """The (tool name, arguments text) calls of the gold trajectory, in order (``RULE``)."""
    calls: list = []
    for el in rec.get("gate_require") or ():
        if el.get("kind") not in ID_KEYS:
            raise GoldRefused(rec["id"], "unknown_element", f"gate_require element kind {el.get('kind')!r}")
        if any(citation_shown(probe(*c), el) for c in calls):
            continue
        chosen = None
        for tool in prompt.tools:
            name = tool["function"]["name"]
            for args in candidate_args(tool, el):
                c = (name, args_text(args))
                if citation_shown(probe(*c), el):
                    chosen = c
                    break
            if chosen:
                break
        if chosen is None:
            raise GoldRefused(rec["id"], "unreachable",
                              f"no {prompt.registry!r} tool call shows the {el['kind']} {el['id']!r}")
        calls.append(chosen)
    if len(calls) >= prompt.max_calls:  # strictly under: at the budget the loop adds NO_MORE_CALLS
        raise GoldRefused(rec["id"], "over_budget", f"{len(calls)} calls; the gold stays under the budget of "
                          f"{prompt.max_calls}")
    if rec.get("task", "review") == "explain":
        calls += answer_call(rec, prompt, probe, calls)
    return calls


def value_args(tool: dict, rec: dict) -> list:
    """Extension (a)'s arguments for ``tool``: the schema rule over the ``gate_require``
    elements in order, deduplicated, then ``{}`` when the tool has no required parameter."""
    out: list = []
    for el in rec.get("gate_require") or ():
        for a in candidate_args(tool, el):
            if a not in out:
                out.append(a)
    params = (tool.get("function") or {}).get("parameters") or {}
    if not params.get("required") and {} not in out:
        out.append({})
    return out


def answer_call(rec: dict, prompt: RO.Tier2Prompt, probe: Callable[[str, str], str], calls: list) -> list:
    """Extension (a): ``[]`` when a selected call shows the Explain truth, else the one call
    added for it; refuses ``answer_unreachable`` when none does within the budget."""
    if any(truth_shown(rec, probe(*c)) for c in calls):
        return []
    if rec.get("template") not in TRUTH_FIELDS:
        raise GoldRefused(rec["id"], "answer_unreachable",
                          f"template {rec.get('template')!r} has no truth field (TRUTH_FIELDS); no call can show it")
    for tool in prompt.tools:
        for args in value_args(tool, rec):
            c = (tool["function"]["name"], args_text(args))
            if c not in calls and truth_shown(rec, probe(*c)):
                if len(calls) + 1 >= prompt.max_calls:  # strictly under the budget, as above
                    raise GoldRefused(rec["id"], "over_budget", f"with the call that shows the answer, {len(calls) + 1} "
                                      f"calls; the gold stays under the budget of {prompt.max_calls}")
                return [c]
    raise GoldRefused(rec["id"], "answer_unreachable", f"no {prompt.registry!r} tool call shows the answer's value")


# --- the gold answer ------------------------------------------------------------------------

def gold_review_decision(rec: dict) -> tuple[str, str]:
    """(suggested_action, from) of the gold review answer (module docstring)."""
    label, rev, undirected = rec["label"], rec.get("label_reverse"), bool(rec["undirected"])
    options = [("confirm", rec["from"])] + ([("confirm", rec["to"])] if undirected else []) + [("reject", "")]
    for action, end in options:
        if M.ladder_outcome(label, rev, undirected, action, end or None, rec["from"], rec["to"]) == M.CORRECT:
            return action, end
    raise ValueError(f"{rec['id']}: no review action is correct for label {label!r} / {rev!r}")


def answer_text(rec: dict, citations: list) -> str:
    """The final answer (one JSON object) citing ``citations`` with the gold decision."""
    if rec.get("task", "review") == "explain":
        value = rec["explain_truth"]
        obj = {"answer": f"The tools return {json.dumps(value, ensure_ascii=False)} for this question.",
               "value": value, "citations": citations}
    else:
        action, end = gold_review_decision(rec)
        analysis = f"Read {rec['from']} and {rec['to']} through the tools; decision: {action}"
        obj = {"analysis": analysis + (f" from {end}." if action == "confirm" else "."),
               "suggested_action": action, "from": end, "citations": citations}
    return json.dumps(obj, ensure_ascii=False)


# --- one trajectory -------------------------------------------------------------------------

@dataclass(frozen=True)
class Gold:
    conversation: Conversation
    prediction: dict           # the harness's tier-2 prediction of the episode (answer + transcript)
    calls: tuple               # (tool name, arguments text) per call, in order


def build_one(rec: dict, explain_prompt: Optional[str], labelgen: str, snapshots: str, gate) -> Gold:
    """The gold trajectory of one record, verified by ``score_item`` with ``gate``; raises
    ``GoldRefused`` (module docstring) instead of returning one the gate fails."""
    prompt = RO.tier2_prompt(rec, explain_prompt, labelgen, snapshots)
    probe = Probe(labelgen, prompt)
    try:
        calls = select_calls(rec, prompt, probe)
        probed = [probe(*c) for c in calls]
    finally:
        probe.close()
    elements = list(rec.get("gate_require") or ())
    state: dict = {}

    def chat(msgs, tools):
        turn = state.setdefault("turn", 0)
        state["turn"] = turn + 1
        if calls and turn == 0:
            tcs = [{"id": f"call_0_{i}", "type": "function", "function": {"name": n, "arguments": a}}
                   for i, (n, a) in enumerate(calls)]
            return {"choices": [{"message": {"role": "assistant", "content": "", "tool_calls": tcs}}], "usage": {}}
        responses = [m["content"] for m in msgs if m.get("role") == "tool"]
        state["responses"] = responses
        if responses != probed:
            raise GoldRefused(rec["id"], "episode_mismatch", "the episode's tool messages differ from the probe's")
        cites = []
        for el in elements:
            cite = next((c for c in (citation_shown(r, el) for r in responses) if c), None)
            if cite is None:
                raise GoldRefused(rec["id"], "episode_mismatch", f"no tool message of the episode shows {el['id']!r}")
            cites.append(cite)
        if not elements:  # extension (b)
            cite = first_citable(responses)
            if cite is None:
                raise GoldRefused(rec["id"], "no_citable_element", "no tool response of the episode shows a property "
                                  "or relationship with a number the gate accepts")
            cites.append(cite)
        state["answer"] = answer_text(rec, cites)
        return {"choices": [{"message": {"role": "assistant", "content": state["answer"]}}], "usage": {}}

    ep, transcript = RO.drive_episode(prompt, labelgen, chat)
    if ep.get("error") or ep.get("text") != state.get("answer"):
        raise GoldRefused(rec["id"], "episode_mismatch", f"the tool loop ended with {ep.get('error')!r}")
    pred = {"item_id": rec["id"], "model_id": GOLD_MODEL_ID, "seed": 0, "tier": 2, "answer": ep["text"],
            "transcript": list(transcript)}
    passed, outcome = RO.score_tier2(pred, rec, gate, snapshots)
    if not passed:
        raise GoldRefused(rec["id"], "gate_failed", "the gate fails the gold answer")
    if outcome != M.CORRECT:
        raise GoldRefused(rec["id"], "not_correct", f"score_item scores the gold answer {outcome!r}")
    msgs = [{"role": "system", "content": prompt.system}, {"role": "user", "content": prompt.user}]
    if calls:
        msgs.append({"role": "assistant", "content": "",
                     "tool_calls": [{"id": f"call_0_{i}", "type": "function", "function": {"name": n, "arguments": a}}
                                    for i, (n, a) in enumerate(calls)]})
        msgs += [{"role": "tool", "content": r, "tool_call_id": f"call_0_{i}"}
                 for i, r in enumerate(state["responses"])]
    msgs.append({"role": "assistant", "content": state["answer"]})
    conv = Conversation(rec["id"], tuple(msgs), tools=tuple(prompt.tools), template_kwargs=dict(THINKING_OFF))
    return Gold(conv, pred, tuple(calls))


# --- a train file ---------------------------------------------------------------------------

def snapshots_digest(snapshots: str, snapshot_ids) -> dict:
    """Provenance of the snapshots the built trajectories used: their count and the sha256 of
    the sorted lines ``<file name>\t<file sha256>\n``."""
    lines = []
    for sid in sorted(set(snapshot_ids)):
        name = f"{sid}.json"
        lines.append(f"{name}\t{hashlib.sha256(Path(snapshots, name).read_bytes()).hexdigest()}\n")
    return {"snapshots_used": len(lines),
            "snapshots_sha256": hashlib.sha256("".join(sorted(lines)).encode()).hexdigest(),
            "snapshots_digest": "sha256 of the sorted '<file name>\\t<file sha256>\\n' lines of the snapshots the "
                                "built trajectories used"}


def build(records: list, explain_prompt: Optional[str], labelgen: str, snapshots: str, gate,
          log: Callable[[str], None] = lambda s: print(s, file=sys.stderr)) -> tuple[list, dict]:
    """(gold conversations, report) of the tier-2 records; a refused record is counted by
    reason (``refused``, and per task / Explain template under ``refused_by_kind``) and
    logged, never emitted. Raises when nothing is built."""
    convs, refused, by_kind, built = [], Counter(), Counter(), Counter()
    calls_hist = Counter()
    used: set = set()
    for rec in records:
        kind = rec.get("template") or rec.get("task", "review")
        try:
            g = build_one(rec, explain_prompt, labelgen, snapshots, gate)
        except GoldRefused as e:
            refused[e.reason] += 1
            by_kind[f"{kind}:{e.reason}"] += 1
            log(str(e))
            continue
        convs.append(g.conversation)
        built[kind] += 1
        calls_hist[len(g.calls)] += 1
        used.add(rec["snapshot_id"])
    if not convs:
        raise ValueError(f"no tier-2 gold trajectory built from {len(records)} records (refused: {dict(refused)})")
    rep = {"decision": "D-19(i): " + D19I, "template": TEMPLATE, "rule": RULE, "records": len(records),
           "built": len(convs), "built_by_kind": dict(sorted(built.items())), "refused": dict(sorted(refused.items())),
           "refused_by_kind": dict(sorted(by_kind.items())),
           "calls_per_trajectory": {str(k): v for k, v in sorted(calls_hist.items())},
           **snapshots_digest(snapshots, used),
           "verified": "every built trajectory: eval/harness.score_item with the gate (redacted, transcript "
                       "required) -> gate passed and correct"}
    return convs, rep
