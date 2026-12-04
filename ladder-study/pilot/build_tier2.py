"""Run gen/tier2_tasks.py with one pilot-local workaround.

tier2_tasks._answer_in_question checks a numeric truth with ``repr(t) in text``. A truth
of integer 0 (an ``effective`` of 0 is written as JSON ``0``) has ``repr`` "0", which
occurs in subject ids such as ``pod:web-05``, so the build aborts on a question that
does not give its answer away. The wrapper formats integer-valued numeric truths as
floats before the check; the check itself and everything else are unchanged.

    python ladder-study/pilot/build_tier2.py --in <labelgen out> --out <dir> [tier2_tasks args]
"""

from __future__ import annotations

import sys

import common  # noqa: F401  (sets sys.path)
import tier2_tasks as T

_orig = T._answer_in_question


def _patched(q: dict) -> bool:
    if q.get("answer_type") == "number" and isinstance(q.get("truth"), int) and not isinstance(q["truth"], bool):
        q = dict(q, truth=float(q["truth"]))
    return _orig(q)


T._answer_in_question = _patched

if __name__ == "__main__":
    sys.exit(T.main(sys.argv[1:]))
