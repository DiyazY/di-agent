#!/usr/bin/env bash
# Task 0.11 pilot: the model queue, one model resident at a time. Resumable: every step
# skips items already written, so rerunning after an interruption continues.
#
#   R=<private results/pilot dir> LABELGEN=<labelgen binary> ladder-study/pilot/run_pilot.sh [step...]
#
# Steps (default: all, in order): t1-tev1 t1-nimble t1-qwen25 t1-qwen3s t1-qwen3s-4shot t1-27b
# t2-27b throughput t2-qwen25. Data must exist under $R/data (see the module docstrings).
set -euo pipefail
: "${R:?set R to the private results/pilot directory}"
: "${LABELGEN:?set LABELGEN to the labelgen binary}"
HERE="$(cd "$(dirname "$0")" && pwd)"
PY="$HERE/../.venv/bin/python"
SPLIT="$R/data/split"
TASKS="$R/data/tier2/val.jsonl"
SNAPS="$R/data/labelgen/snapshots"
EXPLAIN="$R/data/explain-v2.filled.md"
T2_REVIEW=${T2_REVIEW:-50}
T2_EXPLAIN=${T2_EXPLAIN:-50}
T2_VERBATIM=${T2_VERBATIM:-20}
cd "$HERE"

t1() { "$PY" tier1_llm.py --split "$SPLIT" --out "$R/tier1" "$@"; }
t2() { "$PY" tier2_llm.py --tasks "$TASKS" --snapshots "$SNAPS" --labelgen "$LABELGEN" \
         --explain-prompt "$EXPLAIN" --out "$R/tier2" "$@"; }

steps=("$@")
[ ${#steps[@]} -eq 0 ] && steps=(t1-tev1 t1-nimble t1-qwen25 t1-qwen3s t1-qwen3s-4shot t1-27b t2-27b throughput t2-qwen25)
for s in "${steps[@]}"; do
  echo "=== $s $(date '+%F %T')"
  case "$s" in
    t1-tev1)         t1 --model tev1:4b --backend systemone ;;
    t1-nimble)       t1 --model nimble-v3:9b-nvfp4 --backend systemone ;;
    t1-qwen25)       t1 --model qwen2.5:7b-instruct --backend logprobs ;;
    t1-qwen3s)       t1 --model qwen3:1.7b --backend logprobs ;;
    t1-qwen3s-4shot) t1 --model qwen3:1.7b --backend logprobs --shots 4 ;;
    t1-27b)          t1 --model qwen3.8:27b-nvfp4 --backend logprobs ;;
    t2-27b)
      t2 --model qwen3.8:27b-nvfp4 --variant cite --task review --limit "$T2_REVIEW"
      t2 --model qwen3.8:27b-nvfp4 --variant cite --task explain --limit "$T2_EXPLAIN"
      t2 --model qwen3.8:27b-nvfp4 --variant verbatim --task review --limit "$T2_VERBATIM" ;;
    throughput)
      [ -f "$R/throughput.json" ] || "$PY" throughput.py --split "$SPLIT" --tasks "$TASKS" \
          --model qwen3.8:27b-nvfp4 --labelgen "$LABELGEN" --out "$R/throughput.json" ;;
    t2-qwen25)
      t2 --model qwen2.5:7b-instruct --variant cite --task review --limit "$T2_REVIEW"
      t2 --model qwen2.5:7b-instruct --variant cite --task explain --limit "$T2_EXPLAIN" ;;
    *) echo "unknown step $s" >&2; exit 2 ;;
  esac
done
curl -s localhost:11434/api/ps >/dev/null && "$PY" -c "import ollama_client as o; o.unload_all()"
echo "=== done $(date '+%F %T')"
