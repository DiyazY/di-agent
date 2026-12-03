"""Shared helpers for the Task 0.11 pilot (out-of-the-box measurement on one machine).

Pre-registration rule: the pilot reads only training-family train/val splits. Every
loader here refuses held-out families (`saturation`, `twin`) and real records, the same
rule the harness applies, so a mistaken path fails before any model sees an item.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
sys.path.insert(0, str(STUDY / "eval"))
sys.path.insert(0, str(STUDY / "gen"))

TRAINING_FAMILIES = ("linear", "confounded", "decoupled", "churn", "lagged")
HELDOUT_FAMILIES = ("saturation", "twin")


class HeldOutRefused(RuntimeError):
    pass


def check_record(rec: dict, path: str = "") -> None:
    if rec.get("source") == "real" or any(p.startswith("real") for p in Path(path).parts):
        raise HeldOutRefused(f"{path}: real records are held out until pre-registration")
    fam = rec.get("family")
    if fam in HELDOUT_FAMILIES or fam not in TRAINING_FAMILIES:
        raise HeldOutRefused(f"{path}: family {fam!r} is not a training family")


def read_jsonl(path: str, check: bool = True) -> list[dict]:
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            if check:
                check_record(rec, path)
            out.append(rec)
    return out


def append_jsonl(path: str, rec: dict) -> None:
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, sort_keys=True) + "\n")
        f.flush()


def done_ids(path: str, key: str = "item_id") -> set:
    """Item ids already written to a checkpointed predictions file (resume support).
    A torn last line (interrupted write) is ignored and will be redone."""
    if not os.path.exists(path):
        return set()
    ids = set()
    with open(path, encoding="utf-8") as f:
        for line in f:
            try:
                ids.add(json.loads(line)[key])
            except (json.JSONDecodeError, KeyError):
                continue
    return ids


def drop_torn_tail(path: str) -> None:
    """Rewrite a checkpoint file without an unparsable last line, so appends stay valid."""
    if not os.path.exists(path):
        return
    with open(path, encoding="utf-8") as f:
        lines = f.readlines()
    good = []
    for ln in lines:
        try:
            json.loads(ln)
            good.append(ln if ln.endswith("\n") else ln + "\n")
        except json.JSONDecodeError:
            continue
    if len(good) != len(lines) or (lines and not lines[-1].endswith("\n")):
        with open(path, "w", encoding="utf-8") as f:
            f.writelines(good)


def is_causal(rec: dict) -> int:
    """Tier-1 binary truth: the candidate (undirected: either order) is causal."""
    labs = [rec["label"]] + ([rec["label_reverse"]] if rec.get("undirected") else [])
    return int("causal" in labs or "composition" in labs)


def rss_mb_of(pattern: str) -> float | None:
    """Summed resident memory (MB) of processes whose command line contains pattern;
    used to approximate the Ollama runner's footprint (MLX memory is wired unified
    memory and shows up in the runner's RSS / footprint)."""
    try:
        out = subprocess.run(["ps", "-axo", "rss=,command="], capture_output=True, text=True, timeout=10).stdout
    except Exception:
        return None
    tot = 0
    for ln in out.splitlines():
        ln = ln.strip()
        if pattern in ln:
            try:
                tot += int(ln.split(None, 1)[0])
            except ValueError:
                pass
    return tot / 1024 if tot else None


def now() -> float:
    return time.perf_counter()
