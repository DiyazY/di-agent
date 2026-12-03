"""Task 1.2 preview (pilot): tier-1 LLMs out of the box, asked as di-agent asks them.

    python ladder-study/pilot/tier1_llm.py --split <split dir> --out <results/pilot/tier1> \
        --model qwen3.8:27b-nvfp4 --backend logprobs [--limit N] [--shots 0|4]

Backends (di-agent's, semantic-map/go/pkg/autonomy):

* ``logprobs`` = ``openai-logprobs`` (logprobs.go): Ollama /v1/chat/completions, system
  ``logprobsSystem``, the text-v2 state + lettered options, ``max_tokens 1``,
  ``logprobs``/``top_logprobs 10``, temperature 0, ``reasoning_effort`` "none" (the spec
  default for the decision tier), the letter probabilities summed over the top-10
  tokens after trimming " ).:\\n\\t" and normalised over the letters; option mass = the
  summed letter probability; undirected: a second call for orientation, option mass the
  minimum of the two.
* ``sampled`` (study baseline, not di-agent's): for served models without
  log-probabilities (the AIC API's Ollama-proxied models). Same messages, temperature 0,
  the answer text parsed for the option letter (a reasoning model's ``<think>`` block
  stripped first); the parsed option gets probability 1 and option mass 1, an
  unparseable answer option mass ~0, which the harness scores as low mass (wrong). Only
  accuracy / macro-F1 are meaningful for it, not calibration.
* ``systemone`` (decider.go): Ollama /v1/systemone with the state and typed choice
  questions; the decision models (``tev1``, ``nimble-v3``) serve only this endpoint and
  answer over the options by construction (option mass 0 = no check, as in di-agent).

The state is the record's ``rendering`` (labelgen writes ``Render(evidence, "")``, what a
first review's tier 1 receives). ``--shots 4`` (exploratory, Task 0.11's 4-shot arm)
prepends four solved training items as earlier user/assistant turns; it is not what the
deployed agent does.

Writes ``<out>/<model>__<backend>[__4shot].jsonl`` (harness prediction records plus raw
fields), checkpointed per item: a rerun skips items already written. ``<out>/<...>.meta.json``
holds load time, memory and throughput.

``--client aic`` sends the same requests to the Tampere AIC API (``aic_client``: thinking
off, ``reasoning_effort`` dropped, machine-wide cap of 4 requests in flight, retries with
backoff, a per-request log ``<out>/<tag>.requests.jsonl``); ``--workers`` items run
concurrently (still under the cap).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import statistics
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import common
from common import append_jsonl, done_ids, drop_torn_tail, is_causal, read_jsonl
import ollama_client as oc
import prompts as P


def letter_probs(top_logprobs: list[dict], n_opts: int) -> tuple[list[float], float]:
    """Raw per-letter probability and option mass, exactly as Logprobs.ask computes them."""
    raw = [0.0] * n_opts
    for t in top_logprobs:
        tok = t["token"].strip(" ).:\n\t").upper()
        if len(tok) == 1 and tok in P.LETTERS[:n_opts]:
            raw[P.LETTERS.index(tok)] += math.exp(t["logprob"])
    return raw, sum(raw)


class LogprobsBackend:
    name = "logprobs"

    def __init__(self, model: str, post=oc.post, effort: str = "none", keep_alive: str = "30m", shots=None,
                 top_logprobs: int = 10):
        self.model, self.post, self.effort, self.keep_alive = model, post, effort, keep_alive
        self.shots = shots or []
        self.no_effort = False
        self.top_logprobs = top_logprobs

    def _messages(self, user: str) -> list[dict]:
        msgs = [{"role": "system", "content": P.LOGPROBS_SYSTEM}]
        for u, a in self.shots:
            msgs += [{"role": "user", "content": u}, {"role": "assistant", "content": a}]
        return msgs + [{"role": "user", "content": user}]

    def ask(self, state: str, question: str, opts) -> dict:
        body = {"model": self.model, "messages": self._messages(P.letter_prompt(state, question, opts)),
                "temperature": 0, "stream": False, "max_tokens": 1, "logprobs": True, "top_logprobs": self.top_logprobs}
        if self.keep_alive:
            body["keep_alive"] = self.keep_alive
        if self.effort and not self.no_effort:
            body["reasoning_effort"] = self.effort
        t = time.perf_counter()
        try:
            resp = self.post("/v1/chat/completions", body)
        except oc.HTTPError as e:
            if body.get("reasoning_effort") and e.code == 400 and "reasoning_effort" in e.body:
                self.no_effort = True
                body.pop("reasoning_effort")
                resp = self.post("/v1/chat/completions", body)
            else:
                raise
        dt = time.perf_counter() - t
        ch = resp["choices"][0]
        lp = (ch.get("logprobs") or {}).get("content") or []
        if not lp:
            raise RuntimeError(f"{self.model} returned no log-probabilities")
        raw, mass = letter_probs(lp[0].get("top_logprobs") or [], len(opts))
        probs = {k: (raw[i] / mass if mass else 0.0) for i, (k, _) in enumerate(opts)}
        usage = resp.get("usage") or {}
        return {"probs": probs, "mass": mass, "seconds": dt, "answered": ch["message"].get("content", ""),
                "prompt_tokens": usage.get("prompt_tokens"), "completion_tokens": usage.get("completion_tokens")}

    def decide(self, rec: dict) -> dict:
        a = self.ask(rec["rendering"], P.ACTION_QUESTION, P.ACTION_OPTIONS)
        out = {"actions": a["probs"], "option_mass": a["mass"], "calls": [a]}
        if rec["undirected"]:
            o = self.ask(rec["rendering"], P.ORIENTATION_QUESTION, P.orientation_options(rec["from"], rec["to"]))
            out["orientation"] = {rec["from"]: o["probs"][P.ORIENT_FIRST], rec["to"]: o["probs"][P.ORIENT_SECOND],
                                  P.ORIENT_UNCLEAR: o["probs"][P.ORIENT_UNCLEAR]}
            out["option_mass"] = min(a["mass"], o["mass"])
            out["calls"].append(o)
        return out


_THINK = re.compile(r"<think>.*?(</think>|$)", re.S | re.I)


def parse_letter(text: str, n_opts: int) -> str | None:
    """The option letter a sampled answer gives, or None. A ``<think>`` block is dropped;
    then the answer must start with the letter (optionally wrapped: "(B)", "**B**", "B)",
    "B."), or say "answer: B" / "answer is B"."""
    t = _THINK.sub("", text or "").strip()
    ok = P.LETTERS[:n_opts]
    m = re.match(r"^[\s*_(\[\"']*([A-H])(?![A-Za-z])", t)
    if m and m.group(1) in ok:
        return m.group(1)
    m = re.search(r"\b(?:answer|option)\s*(?:is|:)?\s*[*(\[]*([A-H])(?![A-Za-z])", t, re.I)
    if m and m.group(1).upper() in ok:
        return m.group(1).upper()
    return None


class SampledBackend(LogprobsBackend):
    """Letter answer sampled at temperature 0 and parsed; see the module docstring.
    ``orient_if_confirm``: ask the orientation question only when the action answer is
    confirm (the only case the harness scores it); saves load on slow served models,
    at the price of no orientation statistics for non-confirms."""
    name = "sampled"
    orient_if_confirm = False

    def decide(self, rec: dict) -> dict:
        if not self.orient_if_confirm or not rec["undirected"]:
            return super().decide(rec)
        a = self.ask(rec["rendering"], P.ACTION_QUESTION, P.ACTION_OPTIONS)
        out = {"actions": a["probs"], "option_mass": a["mass"], "calls": [a]}
        if a["probs"].get("confirm", 0) < 1:
            return out
        o = self.ask(rec["rendering"], P.ORIENTATION_QUESTION, P.orientation_options(rec["from"], rec["to"]))
        out["orientation"] = {rec["from"]: o["probs"][P.ORIENT_FIRST], rec["to"]: o["probs"][P.ORIENT_SECOND],
                              P.ORIENT_UNCLEAR: o["probs"][P.ORIENT_UNCLEAR]}
        out["option_mass"] = min(a["mass"], o["mass"])
        out["calls"].append(o)
        return out

    def ask(self, state: str, question: str, opts) -> dict:
        body = {"model": self.model, "messages": self._messages(P.letter_prompt(state, question, opts)),
                "temperature": 0, "stream": False}
        t = time.perf_counter()
        resp = self.post("/v1/chat/completions", body)
        dt = time.perf_counter() - t
        ch = resp["choices"][0]
        text = ch["message"].get("content") or ""
        letter = parse_letter(text, len(opts))
        probs = {k: (1.0 if letter == P.LETTERS[i] else 0.0) for i, (k, _) in enumerate(opts)}
        usage = resp.get("usage") or {}
        return {"probs": probs, "mass": 1.0 if letter else 0.0, "seconds": dt,
                "answered": _THINK.sub("", text).strip()[:200], "think_chars": len(text) - len(_THINK.sub("", text)),
                "finish_reason": ch.get("finish_reason"),
                "prompt_tokens": usage.get("prompt_tokens"), "completion_tokens": usage.get("completion_tokens")}


class SystemOneBackend:
    name = "systemone"

    def __init__(self, model: str, post=oc.post, keep_alive: str = "30m"):
        self.model, self.post = model, post

    def decide(self, rec: dict) -> dict:
        qs = {"action": P.systemone_question(P.ACTION_QUESTION, P.ACTION_OPTIONS)}
        if rec["undirected"]:
            qs["orientation"] = P.systemone_question(P.ORIENTATION_QUESTION,
                                                     P.orientation_options(rec["from"], rec["to"]))
        t = time.perf_counter()
        resp = self.post("/v1/systemone", {"model": self.model, "state": rec["rendering"], "questions": qs})
        dt = time.perf_counter() - t
        if resp.get("error"):
            raise RuntimeError(resp["error"])
        ans = resp.get("answers") or {}
        act = (ans.get("action") or {}).get("probabilities") or {}
        if not act:
            raise RuntimeError(f"{self.model} answered no action probabilities")
        usage = resp.get("usage") or {}
        out = {"actions": act, "option_mass": 0.0,
               "calls": [{"seconds": dt, "prompt_tokens": usage.get("input_tokens"),
                          "completion_tokens": usage.get("output_tokens"),
                          "cached": resp.get("prompt_eval_cached_count")}]}
        if rec["undirected"]:
            o = (ans.get("orientation") or {}).get("probabilities") or {}
            out["orientation"] = {rec["from"]: o.get(P.ORIENT_FIRST, 0.0), rec["to"]: o.get(P.ORIENT_SECOND, 0.0),
                                  P.ORIENT_UNCLEAR: o.get(P.ORIENT_UNCLEAR, 0.0)}
        return out


def prediction(rec: dict, model: str, technique: str, d: dict) -> dict:
    """A harness prediction record (Verdict.Actions + option_mass form) plus raw fields."""
    acts = d["actions"]
    mass = d["option_mass"]
    secs = sum(c["seconds"] for c in d["calls"])
    ptok = sum(c.get("prompt_tokens") or 0 for c in d["calls"])
    p = {"item_id": rec["id"], "model_id": model, "seed": 0, "technique": technique, "tier": 1,
         "p_confirm": acts.get("confirm", 0.0), "p_reject": acts.get("reject", 0.0), "p_defer": acts.get("defer", 0.0),
         # di-agent: a mass of exactly 0 means "answers over the options by construction";
         # a logprobs call that put no probability on any letter is recorded as a tiny
         # positive mass so the harness scores it as low option mass (wrong).
         "option_mass": mass if (mass > 0 or technique.startswith("systemone")) else 1e-12,
         "latency_ms": secs * 1000, "n_calls": len(d["calls"]), "prompt_tokens": ptok,
         "prompt_tok_per_s": (ptok / secs) if secs and ptok else None,
         "answered": [c.get("answered") for c in d["calls"]],
         "completion_tokens": sum(c.get("completion_tokens") or 0 for c in d["calls"])}
    if any(c.get("finish_reason") for c in d["calls"]):
        p["finish_reason"] = [c.get("finish_reason") for c in d["calls"]]
    if "orientation" in d:
        p["orientation"] = d["orientation"]
    return p


def shots_from_train(train: list[dict], n: int = 4) -> list[tuple[str, str]]:
    """Four solved training items (2 causal, 2 not; directed only, so one call answers
    them), in hash order: user = the action prompt, assistant = the gold letter."""
    rs = sorted([r for r in train if not r["undirected"]], key=lambda r: hashlib.sha256(r["id"].encode()).hexdigest())
    pos = [r for r in rs if is_causal(r)][: n // 2]
    neg = [r for r in rs if not is_causal(r)][: n - n // 2]
    out = []
    for r in [x for pair in zip(pos, neg) for x in pair]:
        letter = "A" if is_causal(r) else "B"
        out.append((P.letter_prompt(r["rendering"], P.ACTION_QUESTION, P.ACTION_OPTIONS), letter))
    return out


def order_items(val: list[dict], limit: int | None) -> list[dict]:
    """Hash order, so --limit takes a deterministic, family-mixed subsample."""
    rs = sorted(val, key=lambda r: hashlib.sha256(("pilot:" + r["id"]).encode()).hexdigest())
    return rs[:limit] if limit else rs


def slug(model: str) -> str:
    return model.replace(":", "_").replace("/", "_")


def run(split_dir: str, out_dir: str, model: str, backend: str, limit=None, shots: int = 0,
        post=oc.post, unload=True, log=print, client: str = "ollama", workers: int = 1,
        redo_errors: bool = False, top_logprobs: int = 10, orient_if_confirm: bool = False) -> str:
    """Score the val items with one model; resumable. Returns the predictions path."""
    os.makedirs(out_dir, exist_ok=True)
    val = read_jsonl(os.path.join(split_dir, "tier1", "val.jsonl"))
    items = order_items(val, limit)
    tag = f"{slug(model)}__{backend}" + (f"__{shots}shot" if shots else "")
    path = os.path.join(out_dir, tag + ".jsonl")
    meta_path = os.path.join(out_dir, tag + ".meta.json")
    drop_torn_tail(path)
    if redo_errors and os.path.exists(path):
        keep = [ln for ln in open(path, encoding="utf-8") if not json.loads(ln).get("error")]
        with open(path, "w", encoding="utf-8") as f:
            f.writelines(keep)
    done = done_ids(path)
    todo = [r for r in items if r["id"] not in done]
    log(f"{tag}: {len(items)} items, {len(done)} done, {len(todo)} to do")
    if not todo:
        return path
    aic_stats = {}
    if client == "aic":
        import aic_client
        post = aic_client.make_post(thinking=False, log_path=os.path.join(out_dir, tag + ".requests.jsonl"),
                                    tag=tag, stats=aic_stats)
        unload = False
    train = read_jsonl(os.path.join(split_dir, "tier1", "train.jsonl"))
    warm = next((r for r in train if r["undirected"]), None)
    sh = shots_from_train(train) if shots else None
    if backend == "logprobs":
        be = LogprobsBackend(model, post=post, shots=sh, top_logprobs=top_logprobs)
    elif backend == "sampled":
        be = SampledBackend(model, post=post, shots=sh)
        be.orient_if_confirm = orient_if_confirm
    else:
        be = SystemOneBackend(model, post=post)
    technique = f"{backend}-{'%dshot' % shots if shots else 'zeroshot'}"
    if unload:
        oc.unload_all()
    mem = oc.MemSampler()
    meta = {}
    if os.path.exists(meta_path):
        with open(meta_path) as f:
            meta = json.load(f)
    meta.update({"model": model, "backend": backend, "shots": shots, "n_items": len(items),
                 "prompt": P.DECIDE_PROMPT + "/text-v2", "client": client, "workers": workers,
                 "orient_if_confirm": orient_if_confirm})
    # warm-up on a training item (not a val item: Ollama's prompt cache would make that
    # item's timed call look free): the first call pays the model load; excluded
    t = time.perf_counter()
    be.decide(warm or todo[0])
    meta.setdefault("load_plus_first_call_s", []).append(round(time.perf_counter() - t, 2))
    local = client != "aic"
    if local:
        mem.sample()
    errors = meta.get("errors", 0)
    t_start = time.perf_counter()
    lock = threading.Lock()
    count = [0]

    def one(rec):
        nonlocal errors
        try:
            out = prediction(rec, model, technique, be.decide(rec))
        except Exception as e:  # a failed call is recorded, never silently dropped
            out = {"item_id": rec["id"], "model_id": model, "seed": 0, "technique": technique,
                   "tier": 1, "p_confirm": 0.0, "p_reject": 0.0, "p_defer": 0.0,
                   "option_mass": 1e-12, "error": str(e)[:300]}
        with lock:
            if out.get("error"):
                errors += 1
            append_jsonl(path, out)
            count[0] += 1
            i = count[0]
            if i % 25 == 1:
                if local:
                    mem.sample()
                log(f"{tag}: {i}/{len(todo)}  {time.perf_counter() - t_start:.0f}s")

    if workers > 1:
        with ThreadPoolExecutor(workers) as ex:
            list(ex.map(one, todo))
    else:
        for rec in todo:
            one(rec)
    if local:
        mem.sample()
    meta.update({"errors": errors, "peak_memory": mem.peak, "resident_models": mem.models,
                 "wall_seconds_last_run": round(time.perf_counter() - t_start, 1)})
    if aic_stats:
        meta.setdefault("aic_requests", []).append(dict(aic_stats))
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=1)
    if unload:
        oc.unload_all()
    return path


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--split", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--backend", choices=["logprobs", "systemone", "sampled"], required=True)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--shots", type=int, default=0, choices=[0, 4])
    ap.add_argument("--client", choices=["ollama", "aic"], default="ollama")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--redo-errors", action="store_true", help="drop error rows from the checkpoint and redo them")
    ap.add_argument("--top-logprobs", type=int, default=10)
    ap.add_argument("--orient-if-confirm", action="store_true", help="sampled: orientation only after a confirm")
    a = ap.parse_args(argv)
    run(a.split, a.out, a.model, a.backend, a.limit, a.shots, client=a.client, workers=a.workers,
        redo_errors=a.redo_errors, top_logprobs=a.top_logprobs, orient_if_confirm=a.orient_if_confirm)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
