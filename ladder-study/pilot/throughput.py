"""Teacher throughput (pilot, Task 0.11): prompt and generation tokens/s of a model on this
machine, on realistic tier-1 and tier-2 prompts, from Ollama's native timings
(/api/chat: prompt_eval_count/_duration, eval_count/_duration).

    python ladder-study/pilot/throughput.py --split <split dir> --tasks <tier2/val.jsonl> \
        --model qwen3.8:27b-nvfp4 --out <results/pilot/throughput.json> [--n 5]

Cases (each over n distinct val items, so no prompt-cache hit inflates prefill):

* ``tier1_letter``: di-agent's tier-1 letter prompt, think off, 1 token (prefill speed);
* ``tier1_trace``: the same prompt, thinking at the model's default, up to 1024 tokens
  (what a teacher trace for a tier-1 item costs: reasoning + answer);
* ``tier2_first_turn``: reasonSystem + the review rendering with the review tools
  offered, thinking at the default, up to 1024 tokens (one tier-2 turn).
"""

from __future__ import annotations

import argparse
import json
import os
import statistics

import common
from common import read_jsonl
import ollama_client as oc
import prompts as P
import tier1_llm as T1


def chat_native(model, messages, think, num_predict, tools=None, post=oc.post):
    body = {"model": model, "messages": messages, "stream": False, "think": think, "keep_alive": "30m",
            "options": {"temperature": 0, "num_predict": num_predict}}
    if tools:
        body["tools"] = tools
    r = post("/api/chat", body, timeout=1200)
    pe, pd = r.get("prompt_eval_count") or 0, (r.get("prompt_eval_duration") or 0) / 1e9
    ge, gd = r.get("eval_count") or 0, (r.get("eval_duration") or 0) / 1e9
    return {"prompt_tokens": pe, "prompt_s": pd, "gen_tokens": ge, "gen_s": gd,
            "total_s": (r.get("total_duration") or 0) / 1e9, "load_s": (r.get("load_duration") or 0) / 1e9,
            "prompt_tok_s": pe / pd if pd else None, "gen_tok_s": ge / gd if gd else None,
            "thinking_chars": len((r.get("message") or {}).get("thinking") or "")}


def summarise(rows):
    def med(k):
        xs = [r[k] for r in rows if r.get(k)]
        return statistics.median(xs) if xs else None
    return {"n": len(rows), "median_prompt_tokens": med("prompt_tokens"), "median_prompt_tok_s": med("prompt_tok_s"),
            "median_gen_tokens": med("gen_tokens"), "median_gen_tok_s": med("gen_tok_s"),
            "median_total_s": med("total_s"), "rows": rows}


def run(split_dir, tasks_path, model, n, labelgen=None, post=oc.post) -> dict:
    val = T1.order_items(read_jsonl(os.path.join(split_dir, "tier1", "val.jsonl")), None)
    reviews = [r for r in read_jsonl(tasks_path) if r.get("task", "review") == "review"]
    out = {"model": model}
    # warm-up (load), not counted
    chat_native(model, [{"role": "user", "content": "Say OK."}], False, 2, post=post)
    sys1 = {"role": "system", "content": P.LOGPROBS_SYSTEM}
    letter = lambda r: {"role": "user", "content": P.letter_prompt(r["rendering"], P.ACTION_QUESTION, P.ACTION_OPTIONS)}
    out["tier1_letter"] = summarise([chat_native(model, [sys1, letter(r)], False, 1, post=post)
                                     for r in val[-n:]])
    out["tier1_trace"] = summarise([chat_native(model, [sys1, letter(r)], True, 1024, post=post)
                                    for r in val[-2 * n:-n]])
    tools = None
    if labelgen:
        import tier2_llm as T2
        tools = T2.schemas(labelgen, "review")
    out["tier2_first_turn"] = summarise([chat_native(model, [{"role": "system", "content": P.REASON_SYSTEM},
                                                             {"role": "user", "content": r["rendering"]}],
                                                     True, 1024, tools=tools, post=post)
                                         for r in reviews[-n:]])
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--split", required=True)
    ap.add_argument("--tasks", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--labelgen")
    ap.add_argument("--n", type=int, default=5)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    res = run(a.split, a.tasks, a.model, a.n, a.labelgen)
    json.dump(res, open(a.out, "w"), indent=1)
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "rows"} if isinstance(v, dict) else v
                      for k, v in res.items()}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
