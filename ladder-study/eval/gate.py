"""The groundedness gate, as an interface onto di-agent's Go validator.

The gate is *not* reimplemented here: the plan (Task 0.9) requires the pinned
di-agent gate. ``LabelgenGate`` shells out to

    labelgen gate -snapshot <snapshot.json> [-task review|explain] [-candidate <id>]
        [-require <property>]... [-require-edge <from>|<to>|<label>]...
        [-transcript <episode.jsonl>] [-redact]          # answer JSON on stdin

which must print one JSON object on stdout:

    {"passed": true|false, "violations": ["...", ...]}

and exit 0 whether or not the answer passed (a non-zero exit is an error in the
gate itself, not a failed answer). The subcommand (``semantic-map/go/cmd/labelgen/
gate.go``) applies di-agent's Explain citation validator to the answer's citations
against the map rebuilt from the snapshot; ``SCHEMA.md`` gives the answer
forms and what each flag adds. ``LabelgenGate`` raises ``GateUnavailable`` when the
binary is missing or has no ``gate`` subcommand.

Violations are for the harness and its logs. They must never be shown to a model being
trained or evaluated: a violation fed back can hand it the answer. ``redact=True``
(what the harness passes for evaluation and the RL reward) keeps the map's values out
of them; it does not make them safe to feed back.

``FakeGate`` is for tests only.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
from dataclasses import dataclass, field
from typing import Callable, Iterable, Optional, Union

Answer = Union[str, dict, list]


@dataclass(frozen=True)
class GateResult:
    passed: bool
    violations: list = field(default_factory=list)


class GateUnavailable(NotImplementedError):
    """The labelgen binary, or its ``gate`` subcommand, is not available."""


class GateError(RuntimeError):
    """The gate ran but did not answer in the agreed protocol."""


def _answer_text(answer: Answer) -> str:
    return answer if isinstance(answer, str) else json.dumps(answer, sort_keys=True)


class LabelgenGate:
    def __init__(self, binary: Optional[str] = None, timeout: float = 60.0):
        self.binary = binary or os.environ.get("LABELGEN", "labelgen")
        self.timeout = timeout

    def _resolve(self) -> str:
        path = self.binary if os.path.sep in self.binary else shutil.which(self.binary)
        if not path or not os.path.isfile(path) or not os.access(path, os.X_OK):
            raise GateUnavailable(
                f"labelgen binary {self.binary!r} not found or not executable. The gate is di-agent's Go "
                "groundedness validator exposed as `labelgen gate -snapshot <path>`; build it "
                "(`go build ./cmd/labelgen` in semantic-map/go) and pass --gate-bin or set LABELGEN.")
        return path

    def __call__(self, answer: Answer, snapshot_path: str, *, task: Optional[str] = None,
                 candidate: Optional[str] = None, require: Iterable[dict] = (),
                 transcript: Union[None, str, list] = None, redact: bool = False) -> GateResult:
        """``require`` is a task's ``gate_require``; ``transcript`` the episode's tool
        calls, as a path to the JSONL ``labelgen tools -transcript`` writes or as a list
        of its records (None: no tool-use rule; an empty list: an episode that called
        nothing)."""
        if not os.path.isfile(snapshot_path):
            raise FileNotFoundError(f"snapshot {snapshot_path} does not exist")
        cmd = [self._resolve(), "gate", "-snapshot", snapshot_path]
        if task:
            cmd += ["-task", task]
        if candidate:
            cmd += ["-candidate", candidate]
        for r in require or ():
            if r.get("kind") == "edge":
                cmd += ["-require-edge", f"{r['from']}|{r['to']}|{r['id']}"]
            elif r.get("kind") == "property":
                cmd += ["-require", r["id"]]
            else:
                raise GateError(f"unknown gate requirement {r!r}")
        if redact:
            cmd.append("-redact")
        tmp = None
        try:
            if isinstance(transcript, str):
                cmd += ["-transcript", transcript]
            elif transcript is not None:
                fd, tmp = tempfile.mkstemp(prefix="gate-transcript-", suffix=".jsonl")
                with os.fdopen(fd, "w", encoding="utf-8") as f:
                    for e in transcript:
                        f.write(json.dumps(e, sort_keys=True) + "\n")
                cmd += ["-transcript", tmp]
            proc = subprocess.run(cmd, input=_answer_text(answer), capture_output=True, text=True,
                                  timeout=self.timeout)
        finally:
            if tmp:
                os.unlink(tmp)
        if proc.returncode != 0:
            err = (proc.stderr or proc.stdout).strip()
            low = err.lower()
            if "unknown" in low or "usage" in low or "not defined" in low or "flag provided" in low:
                raise GateUnavailable(f"labelgen has no working `gate` subcommand: {err[:400]}")
            raise GateError(f"labelgen gate exited {proc.returncode}: {err[:400]}")
        try:
            out = json.loads(proc.stdout)
        except json.JSONDecodeError as e:
            raise GateError(f"labelgen gate printed non-JSON output: {proc.stdout[:400]!r}") from e
        if not isinstance(out, dict) or not isinstance(out.get("passed"), bool):
            raise GateError(f"labelgen gate output lacks a boolean 'passed': {out!r}")
        return GateResult(out["passed"], list(out.get("violations") or []))


def gate_check(answer_json: Answer, snapshot_path: str, binary: Optional[str] = None, **opts) -> GateResult:
    """Run the pinned di-agent gate on one answer against one map snapshot; ``opts``
    are ``LabelgenGate.__call__``'s keywords."""
    return LabelgenGate(binary)(answer_json, snapshot_path, **opts)


class FakeGate:
    """Test double. ``rule(answer_dict, snapshot_path) -> bool | GateResult``;
    default: pass iff the answer has ``"grounded": true``. Records every call, with
    the keyword options in ``options``."""

    def __init__(self, rule: Optional[Callable[[dict, str], Union[bool, GateResult]]] = None):
        self.rule = rule or (lambda a, _s: bool(isinstance(a, dict) and a.get("grounded")))
        self.calls: list = []
        self.options: list = []

    def __call__(self, answer: Answer, snapshot_path: str, **opts) -> GateResult:
        if isinstance(answer, str):  # model text: the object inside any fence or prose
            i, j = answer.find("{"), answer.rfind("}")
            a = json.loads(answer[i:j + 1]) if 0 <= i < j else answer
        else:
            a = answer
        self.calls.append((a, snapshot_path))
        self.options.append(opts)
        r = self.rule(a, snapshot_path)
        return r if isinstance(r, GateResult) else GateResult(bool(r), [] if r else ["fake: not grounded"])
