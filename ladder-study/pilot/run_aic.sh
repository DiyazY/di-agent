#!/usr/bin/env bash
# Task 0.11 pilot, AIC extension: the same tier-1 / tier-2 runs against models served by the
# Tampere AIC API (aic_client.py). Reads the existing pilot data under $R/data (val split of
# the training families only) and writes everything under $R/aic. Resumable like
# run_pilot.sh: every step skips items already written. At most 4 requests in flight
# machine-wide (AIC_MAX_CONCURRENCY), whatever the step or worker count.
#
#   R=<private results/pilot dir> LABELGEN=<labelgen binary> ladder-study/pilot/run_aic.sh [step...]
#
# Steps (default: all, in order): t1-qwen t1-gemma t1-qwen-4shot t1-gemma-4shot t2-qwen t2-gemma
# t2-qwen-think report. The Ollama-proxied models (Llama3.1-8b, Phi4-14b, Deepseek-r1-8b) are
# not run: their proxy does not enforce max_tokens; aic_client refuses them.
set -euo pipefail
: "${R:?set R to the private results/pilot directory}"
: "${LABELGEN:?set LABELGEN to the labelgen binary}"
HERE="$(cd "$(dirname "$0")" && pwd)"
PY="$HERE/../.venv/bin/python"
O="$R/aic"
SPLIT="$R/data/split"
TASKS="$R/data/tier2/val.jsonl"
SNAPS="$R/data/labelgen/snapshots"
EXPLAIN="$R/data/explain-v2.filled.md"
T2_REVIEW=${T2_REVIEW:-50}
T2_EXPLAIN=${T2_EXPLAIN:-50}
T2_VERBATIM=${T2_VERBATIM:-20}
W=${W:-4}
QWEN=Qwen3.8-27B-AIC
GEMMA=Gemma-4-26B-A4B-it-AIC
mkdir -p "$O/tier1" "$O/tier2"
cd "$HERE"

t1() { "$PY" tier1_llm.py --split "$SPLIT" --out "$O/tier1" --client aic --workers "$W" "$@"; }
t2() { "$PY" tier2_llm.py --tasks "$TASKS" --snapshots "$SNAPS" --labelgen "$LABELGEN" \
         --explain-prompt "$EXPLAIN" --out "$O/tier2" --client aic --workers "$W" "$@"; }

steps=("$@")
[ ${#steps[@]} -eq 0 ] && steps=(t1-qwen t1-gemma t1-qwen-4shot t1-gemma-4shot t2-qwen t2-gemma t2-qwen-think report)
for s in "${steps[@]}"; do
  echo "=== $s $(date '+%F %T')"
  case "$s" in
    t1-qwen)         t1 --model "$QWEN" --backend logprobs ;;
    t1-gemma)        t1 --model "$GEMMA" --backend logprobs ;;
    t1-qwen-4shot)   t1 --model "$QWEN" --backend logprobs --shots 4 ;;
    t1-gemma-4shot)  t1 --model "$GEMMA" --backend logprobs --shots 4 ;;
    t2-qwen)
      t2 --model "$QWEN" --variant cite --task review --limit "$T2_REVIEW"
      t2 --model "$QWEN" --variant cite --task explain --limit "$T2_EXPLAIN"
      t2 --model "$QWEN" --variant verbatim --task review --limit "$T2_VERBATIM" ;;
    t2-gemma)
      t2 --model "$GEMMA" --variant cite --task review --limit "$T2_REVIEW"
      t2 --model "$GEMMA" --variant cite --task explain --limit "$T2_EXPLAIN" ;;
    t2-qwen-think)   t2 --model "$QWEN" --variant cite --task review --limit "$T2_REVIEW" --thinking ;;
    report)
      "$PY" report.py --results "$R" --extra "$O" --out "$O" --labelgen "$LABELGEN"
      "$PY" aic_agreement.py --results "$R" --out "$O" ;;
    *) echo "unknown step $s" >&2; exit 2 ;;
  esac
done
echo "=== done $(date '+%F %T')"
