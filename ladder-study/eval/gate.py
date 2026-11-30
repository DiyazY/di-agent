"""The groundedness gate, as an interface onto di-agent's Go validator.

The gate is *not* reimplemented here: the plan (Task 0.9) requires the pinned
di-agent gate. ``LabelgenGate`` shells out to

    labelgen gate -snapshot <snapshot.json>      # answer JSON on stdin

which must print one JSON object on stdout:

    {"passed": true|false, "violations": ["...", ...]}

and exit 0 whether or not the answer passed (a non-zero exit is an error in the
gate itself, not a failed answer). The subcommand is built in Task 0.8; until
then ``LabelgenGate`` raises ``GateUnavailable``.

``FakeGate`` is for tests only.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from dataclasses import dataclass, field
from typing import Callable, Optional, Union

Answer = Union[str, dict, list]


@dataclass(frozen=True)
class GateResult:
    passed: bool
    violations: list = field(default_factory=list)


class GateUnavailable(NotImplementedError):
    """The labelgen binary or its ``gate`` subcommand is not available yet (Task 0.8)."""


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
                "groundedness validator exposed as `labelgen gate -snapshot <path>` (Task 0.8); build it "
                "(`go build ./cmd/labelgen` in semantic-map/go) and pass --gate-bin or set LABELGEN.")
        return path

    def __call__(self, answer: Answer, snapshot_path: str) -> GateResult:
        if not os.path.isfile(snapshot_path):
            raise FileNotFoundError(f"snapshot {snapshot_path} does not exist")
        proc = subprocess.run([self._resolve(), "gate", "-snapshot", snapshot_path],
                              input=_answer_text(answer), capture_output=True, text=True, timeout=self.timeout)
        if proc.returncode != 0:
            err = (proc.stderr or proc.stdout).strip()
            low = err.lower()
            if "unknown" in low or "usage" in low or "not defined" in low or "flag provided" in low:
                raise GateUnavailable(f"labelgen has no working `gate` subcommand yet (Task 0.8): {err[:400]}")
            raise GateError(f"labelgen gate exited {proc.returncode}: {err[:400]}")
        try:
            out = json.loads(proc.stdout)
        except json.JSONDecodeError as e:
            raise GateError(f"labelgen gate printed non-JSON output: {proc.stdout[:400]!r}") from e
        if not isinstance(out, dict) or not isinstance(out.get("passed"), bool):
            raise GateError(f"labelgen gate output lacks a boolean 'passed': {out!r}")
        return GateResult(out["passed"], list(out.get("violations") or []))


def gate_check(answer_json: Answer, snapshot_path: str, binary: Optional[str] = None) -> GateResult:
    """Run the pinned di-agent gate on one answer against one map snapshot."""
    return LabelgenGate(binary)(answer_json, snapshot_path)


class FakeGate:
    """Test double. ``rule(answer_dict, snapshot_path) -> bool | GateResult``;
    default: pass iff the answer has ``"grounded": true``. Records every call."""

    def __init__(self, rule: Optional[Callable[[dict, str], Union[bool, GateResult]]] = None):
        self.rule = rule or (lambda a, _s: bool(isinstance(a, dict) and a.get("grounded")))
        self.calls: list = []

    def __call__(self, answer: Answer, snapshot_path: str) -> GateResult:
        a = json.loads(answer) if isinstance(answer, str) else answer
        self.calls.append((a, snapshot_path))
        r = self.rule(a, snapshot_path)
        return r if isinstance(r, GateResult) else GateResult(bool(r), [] if r else ["fake: not grounded"])
