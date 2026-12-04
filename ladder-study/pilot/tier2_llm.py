"""Task 1.2 preview (pilot): tier 2 out of the box, through di-agent's tool loop against
the snapshot tool server, scored by the gate.

    python ladder-study/pilot/tier2_llm.py --tasks <tier2/val.jsonl> --snapshots <dir> \
        --labelgen <bin> --explain-prompt <explain-v2.filled.md> --out <results/pilot/tier2> \
        --model qwen3.8:27b-nvfp4 --variant cite [--task review|explain] [--limit N]

The loop is ``autonomy.Chat.Reason`` (reasoner.go) as a Python mirror: system + user
message, the registry's tool schemas, at most 6 tool calls (10 for Explain, the
explain-v2 budget); past the budget one more turn without tools after "No more tool
calls. Answer now with the JSON object."; a model that calls tools again then gives no
answer. Every tool call goes to one ``labelgen tools -snapshot <snapshot> -registry <r>
-transcript <episode file>`` process per episode, whose answer line is the tool
message, byte for byte as the live loop would send it. The request is di-agent's
(temperature 0, no stream, ``keep_alive``; the reasoning spec sets no
``reasoning_effort``, so a thinking model thinks at its default).

Prompts:

* review, ``verbatim``: ``reasonSystem`` unchanged, user = the record's ``rendering``. Its
  answer has no citations, so the gate fails it by construction; decision accuracy is
  still measured.
* review, ``cite``: ``reasonSystem`` + ``prompts.REVIEW_CITE_ADDENDUM`` (citation format).
* explain (``cite``): explain-v2.md with {{DOMAIN}} filled as the daemon fills it
  (``pilot/domsum``) + ``prompts.EXPLAIN_VALUE_ADDENDUM``; user = the question.
  di-agent's Explain runs planner + answer + critic; this is the single answering model
  in one tool loop (exploratory simplification).

Writes ``<out>/<model>__<variant>__<task>.jsonl`` (harness tier-2 predictions with
``answer`` = the model's final text and ``transcript`` = the episode's records, plus turns,
tool calls, wall time and tokens), checkpointed per task.

``--client aic`` runs the same loop against the Tampere AIC API (``aic_client``; thinking
off unless ``--thinking``, which adds ``__think`` to the file name; the separately
returned ``reasoning_content`` is measured, never sent back). ``--workers`` episodes run
concurrently, each with its own tool server (still under the 4-request cap).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import common
from common import append_jsonl, done_ids, drop_torn_tail, read_jsonl
import ollama_client as oc
import prompts as P


class ToolServer:
    """One ``labelgen tools`` process for one episode."""

    def __init__(self, labelgen: str, snapshot: str, registry: str, transcript: str):
        self.p = subprocess.Popen([labelgen, "tools", "-snapshot", snapshot, "-registry", registry,
                                   "-transcript", transcript],
                                  stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        self.registry = registry

    def call(self, name: str, args_text: str) -> str:
        self.p.stdin.write(json.dumps({"tool": name, "args": args_text or "{}", "registry": self.registry}) + "\n")
        self.p.stdin.flush()
        line = self.p.stdout.readline()
        if not line:
            raise RuntimeError("labelgen tools exited: " + self.p.stderr.read()[:300])
        return line.rstrip("\n")

    def close(self):
        try:
            self.p.stdin.close()
            self.p.wait(timeout=10)
        except Exception:
            self.p.kill()


_schemas: dict = {}


def schemas(labelgen: str, registry: str) -> list:
    if registry not in _schemas:
        out = subprocess.run([labelgen, "tools", "-schemas", "-registry", registry], capture_output=True,
                             text=True, check=True).stdout
        _schemas[registry] = json.loads(out)
    return _schemas[registry]


def run_episode(system: str, user: str, tools: list, call_tool, chat, max_calls: int) -> dict:
    """autonomy.Chat.Reason's loop. ``chat(messages, tools)`` returns the OpenAI response;
    ``call_tool(name, args_text)`` the tool message content. Returns the final text (or
    None), turns, tool calls and token counts."""
    msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    calls, final, turns = 0, False, 0
    ptok = ctok = max_turn = rchars = 0
    while True:
        offer = tools
        if calls >= max_calls:
            if final:
                return {"text": None, "error": "kept calling tools after the budget", "turns": turns,
                        "tool_calls": calls, "prompt_tokens": ptok, "completion_tokens": ctok,
                        "max_turn_prompt_tokens": max_turn}
            final, offer = True, None
            msgs.append({"role": "user", "content": P.NO_MORE_CALLS})
        resp = chat(msgs, offer)
        turns += 1
        u = resp.get("usage") or {}
        ptok += u.get("prompt_tokens") or 0
        ctok += u.get("completion_tokens") or 0
        max_turn = max(max_turn, u.get("prompt_tokens") or 0)
        msg = resp["choices"][0]["message"]
        tcs = msg.get("tool_calls") or []
        if tcs:
            rchars += len(msg.get("reasoning") or msg.get("reasoning_content") or "")
        if not tcs:
            text = (msg.get("content") or "").strip()
            return {"text": text or None, "error": None if text else "no answer", "turns": turns,
                    "tool_calls": calls, "prompt_tokens": ptok, "completion_tokens": ctok,
                    "reasoning_chars": rchars + len(msg.get("reasoning") or msg.get("reasoning_content") or ""),
                    "max_turn_prompt_tokens": max_turn}
        msgs.append({"role": "assistant", "content": msg.get("content") or "", "tool_calls": tcs})
        for tc in tcs:
            if calls >= max_calls:
                out = json.dumps({"error": "no more tool calls"})
            else:
                calls += 1
                fn = tc.get("function") or {}
                out = call_tool(fn.get("name", ""), fn.get("arguments") or "{}")
            msgs.append({"role": "tool", "content": out, "tool_call_id": tc.get("id", "")})


def make_chat(model: str, post=oc.post, keep_alive: str = "30m"):
    def chat(msgs, tools):
        body = {"model": model, "messages": msgs, "temperature": 0, "stream": False}
        if tools:
            body["tools"] = tools
        if keep_alive:
            body["keep_alive"] = keep_alive
        return post("/v1/chat/completions", body, timeout=900)
    return chat


def task_prompts(rec: dict, variant: str, explain_prompt: str) -> tuple[str, str, int]:
    if rec.get("task", "review") == "review":
        system = P.REASON_SYSTEM + (P.REVIEW_CITE_ADDENDUM if variant == "cite" else "")
        return system, rec["rendering"], P.REASON_MAX_CALLS
    return explain_prompt + P.EXPLAIN_VALUE_ADDENDUM, rec["question"], P.EXPLAIN_MAX_CALLS


def order_tasks(tasks: list[dict], limit=None) -> list[dict]:
    rs = sorted(tasks, key=lambda r: hashlib.sha256(("pilot-t2:" + r["id"]).encode()).hexdigest())
    return rs[:limit] if limit else rs


def run(tasks_path, snapshots, labelgen, explain_prompt_path, out_dir, model, variant, task, limit=None,
        post=oc.post, unload=True, log=print, client: str = "ollama", thinking: bool = False, workers: int = 1,
        redo_errors: bool = False) -> str:
    os.makedirs(out_dir, exist_ok=True)
    explain_prompt = open(explain_prompt_path, encoding="utf-8").read() if explain_prompt_path else ""
    tasks = [r for r in read_jsonl(tasks_path) if r.get("task", "review") == task]
    if task == "explain" and variant == "verbatim":
        raise SystemExit("explain has no verbatim variant: explain-v2's answer has no value field")
    items = order_tasks(tasks, limit)
    tag = f"{model.replace(':', '_')}__{variant}__{task}" + ("__think" if thinking else "")
    path = os.path.join(out_dir, tag + ".jsonl")
    meta_path = os.path.join(out_dir, tag + ".meta.json")
    drop_torn_tail(path)
    if redo_errors and os.path.exists(path):
        # only transport failures are redone (an episode that ended without an answer is a result)
        keep = [ln for ln in open(path, encoding="utf-8") if not (json.loads(ln).get("error") or "").startswith("HTTPError")]
        with open(path, "w", encoding="utf-8") as f:
            f.writelines(keep)
    done = done_ids(path)
    todo = [r for r in items if r["id"] not in done]
    log(f"{tag}: {len(items)} tasks, {len(done)} done, {len(todo)} to do")
    if not todo:
        return path
    aic_stats = {}
    if client == "aic":
        import aic_client
        post = aic_client.make_post(thinking=thinking, log_path=os.path.join(out_dir, tag + ".requests.jsonl"),
                                    tag=tag, stats=aic_stats)
        unload = False
    if unload:
        resident = [m["name"] for m in oc.resident()]
        if resident and resident != [model]:
            oc.unload_all()
    chat = make_chat(model, post=post)
    mem = oc.MemSampler()
    meta = {}
    if os.path.exists(meta_path):
        with open(meta_path) as f:
            meta = json.load(f)
    meta.update({"model": model, "variant": variant, "task": task, "n_tasks": len(items), "client": client,
                 "thinking": thinking, "workers": workers,
                 "prompt": (P.REASON_PROMPT + "/text-v2") if task == "review" else "explain-v2"})
    t_all = time.perf_counter()
    lock = threading.Lock()
    count = [0]

    def one(rec):
        system, user, max_calls = task_prompts(rec, variant, explain_prompt)
        reg = rec.get("registry") or "review"
        snap = os.path.join(snapshots, rec["snapshot_id"] + ".json")
        with tempfile.TemporaryDirectory() as td:
            tr_path = os.path.join(td, "episode.jsonl")
            ts = ToolServer(labelgen, snap, reg, tr_path)
            t = time.perf_counter()
            try:
                ep = run_episode(system, user, schemas(labelgen, reg), ts.call, chat, max_calls)
            except Exception as e:
                ep = {"text": None, "error": f"{type(e).__name__}: {str(e)[:300]}", "turns": 0, "tool_calls": 0}
            wall = time.perf_counter() - t
            ts.close()
            transcript = read_jsonl(tr_path, check=False) if os.path.exists(tr_path) else []
        rec_out = {"item_id": rec["id"], "model_id": model, "seed": 0,
                   "technique": f"tier2-{variant}" + ("-think" if thinking else ""), "tier": 2,
                   "answer": ep["text"] if ep["text"] is not None else "", "transcript": transcript,
                   "latency_ms": wall * 1000, "turns": ep.get("turns"), "tool_calls": ep.get("tool_calls"),
                   "prompt_tokens": ep.get("prompt_tokens"), "completion_tokens": ep.get("completion_tokens"),
                   "reasoning_chars": ep.get("reasoning_chars"),
                   "max_turn_prompt_tokens": ep.get("max_turn_prompt_tokens"), "error": ep.get("error")}
        with lock:
            append_jsonl(path, rec_out)
            if client != "aic":
                mem.sample()
            count[0] += 1
            log(f"{tag}: {count[0]}/{len(todo)} turns={ep.get('turns')} calls={ep.get('tool_calls')} {wall:.0f}s "
                f"err={ep.get('error')}")

    if workers > 1:
        with ThreadPoolExecutor(workers) as ex:
            list(ex.map(one, todo))
    else:
        for rec in todo:
            one(rec)
    if aic_stats:
        meta.setdefault("aic_requests", []).append(dict(aic_stats))
    meta.update({"peak_memory": mem.peak, "resident_models": mem.models,
                 "wall_seconds_last_run": round(time.perf_counter() - t_all, 1)})
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=1)
    return path


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tasks", required=True)
    ap.add_argument("--snapshots", required=True)
    ap.add_argument("--labelgen", required=True)
    ap.add_argument("--explain-prompt")
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--variant", choices=["verbatim", "cite"], default="cite")
    ap.add_argument("--task", choices=["review", "explain"], default="review")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--client", choices=["ollama", "aic"], default="ollama")
    ap.add_argument("--thinking", action="store_true", help="AIC vLLM models: chat_template_kwargs.enable_thinking")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--redo-errors", action="store_true", help="redo episodes that failed on transport errors")
    a = ap.parse_args(argv)
    run(a.tasks, a.snapshots, a.labelgen, a.explain_prompt, a.out, a.model, a.variant, a.task, a.limit,
        client=a.client, thinking=a.thinking, workers=a.workers, redo_errors=a.redo_errors)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
