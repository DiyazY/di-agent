# deploy/tier1-latency

Tier-1 edge cost harness (backlog P-03; plan Task 1.1 "Measure latency and memory on RPi4 and Jetson 8 GB", Task 2.2
"GGUF Q8_0 … measure median latency per decision over the real set", H1's "≥100× lower median latency per decision on
the same edge machine"). It measures **median latency per decision** and **peak resident memory** of one tier-1 arm on
the machine it runs on: a saved classical model (`train/classical.py`) or a GGUF Q8_0 LLM served by `llama-server` at
the pinned llama.cpp. Energy is out of scope (D-06: no power meter). The module docstring of `latency.py` is the
specification (what is timed, how memory is read on each OS, every guard).

| File | Holds |
|---|---|
| `latency.py` | the harness (CLI; arms `classical` and `llm`) |
| `build_gguf.py` | HF checkpoint → GGUF f16 → Q8_0 at the pinned llama.cpp, with a build record |
| `LLAMA_CPP.lock` | the llama.cpp pin: `tag: b13761`, `commit: e87e6459…` |
| `test_latency.py` | unit, guard and integration tests |

## llama.cpp at the pin

Build it from a clean checkout at `LLAMA_CPP.lock`'s commit on each machine (not run from this repository; record
the output of `build/bin/llama-server --version`, which `latency.py` checks against the lock):

```sh
git clone https://github.com/ggml-org/llama.cpp && cd llama.cpp
git checkout e87e6459b5c1c7cb0e4262b47b70b84c98eb032c          # tag b13761
# Raspberry Pi 4 (Cortex-A72, CPU only)
cmake -B build -DGGML_NATIVE=ON -DCMAKE_BUILD_TYPE=Release
# Jetson 8 GB (CUDA; JetPack's nvcc on PATH)
cmake -B build -DGGML_CUDA=ON -DCMAKE_BUILD_TYPE=Release
# macOS (development only; Metal is on by default)
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j --target llama-server llama-quantize
```

The GGUF conversion runs where the HF checkpoint is; the Q8_0 file and its `build.json` are copied to the edge
machine, and `latency.py --build-record <build.json>` refuses a GGUF whose sha256 is not the record's Q8_0 output, a
record that is not Q8_0 or not built at the lock commit, and a `--tokenizer` directory whose tokenizer files differ
from the ones the build used (`--allow-unpinned` runs it anyway, with `confirmatory: false`). The converter
interpreter is a venv built from the checkout's own `requirements/requirements-convert_hf_to_gguf.txt` at the pinned
commit (it brings `sentencepiece`, which the converter imports even for Qwen3's BPE tokenizer); `build_gguf.py`
installs nothing and refuses an interpreter that lacks the converter's dependencies or cannot run `pip freeze`:

```sh
python3 -m venv <llama.cpp>/.venv-convert
<llama.cpp>/.venv-convert/bin/pip install -r <llama.cpp>/requirements/requirements-convert_hf_to_gguf.txt
python ladder-study/deploy/tier1-latency/build_gguf.py --checkpoint <hf checkpoint dir> \
    --llama-cpp <llama.cpp> --python <llama.cpp>/.venv-convert/bin/python --out <dir> \
    --tokenizer-from ~/.cache/huggingface/hub/models--Qwen--Qwen3-<size>/snapshots/<STUDY.lock student revision>
```

**Tokenizer files.** A fine-tuned or merged student saved from `.venv-train` (transformers 5) has a
`tokenizer_config.json` the converter venv's transformers 4 cannot read. `--tokenizer-from` stages a temporary copy of
the checkpoint with links to its weights and config and the tokenizer files of the given directory: use the base
student's pinned Hub snapshot (`.../snapshots/<revision>` with the revision from `STUDY.lock`). The record then carries
`tokenizer_pinned: true`; any other source gives `tokenizer_pinned: false`, and a latency run on that build is not
confirmatory. Pass the same snapshot directory as `latency.py --tokenizer`.

**After-reasoning arms.** A tier-1 distill-reasoning arm is measured as it is scored (D-19(ii)): `latency.py llm
--reading after-reasoning [--reasoning-cap 2048]` renders thinking on, asks llama-server to generate greedily until
`</think>` (a preserved stop token; `return_tokens`), then reads the letter at the next position after the template's
separator with a second request that reuses the slot cache. The reasoning ends on the `</think>` token id, as scoring
(`GreedyPolicy`) ends it: when the model writes the characters `</think>` as ordinary tokens, the server's stop string
fires but generation continues from what was generated, with the rest of the cap, until the token, the cap or end of
turn. All requests are inside the timed span; a reasoning that hits the cap counts its full time and is counted in
`summary.reasoning`. Each plain-text `</think>` costs one extra HTTP round trip and a short cached prefill that scoring
does not pay (llama-server cannot stop on a token id); it is small and recorded per call in `generation_requests`, so a
model that often writes the literal is not misread as slower decoding. A call's `timings` (and the
`server_timings_secondary` medians) are its first generation request's; continuations are in `generation_requests`,
the decision read in `timings_read`. `ratios` also requires the measurement's separator and chat template sha256 to be the scored
runs' (`config.separator`, `config.chat_template`); what it binds for each reading is listed under Task 2.2 below.

**Provenance.** A trained arm is built from its merged checkpoint (`train/merge_adapter.py`, which writes
`merge.json`); a prompting arm from the base student's pinned Hub snapshot itself. `build.json` records
`provenance`: `kind: "merged"` (merge.json must be canonical JSON naming the training run_id, training manifest
sha256, adapter sha256 and a STUDY.lock base pin, and every built file other than merge.json and the tokenizer files
must hash exactly to its `files`, else refused; its sha256 and full record are carried, confirmatory only when it says
so), `kind: "base"` (the checkpoint is a pinned snapshot whose files hash to `PINNED_SNAPSHOTS.json`'s entry for the
pin; refused if they do not, `confirmatory: false` without an entry), or `kind: "unverified"` (anything else: built,
but `confirmatory: false` with the reason). `tokenizer_pinned` also needs the tokenizer snapshot to be the
checkpoint's base and its files to hash to the pinned entry. Every checkpoint file is re-hashed after conversion
(a change is refused). A base snapshot is compared on the files a load reads (`build_gguf.model_files`, `DOC_WHY`): every
pinned non-tokenizer, non-documentation file present with its pinned sha256 and no other such file present, so a
cache filled by `from_pretrained` (no LICENSE or README.md) passes and an extra weight shard is refused;
`merge_adapter.py` checks the merge's base the same way, and `ratios` lists a merge whose base was not checked as a
reason. `PINNED_SNAPSHOTS.json` holds every STUDY.lock student: Qwen3-0.6B (hashed from the local cache; its LFS blob
names agree), Qwen3-1.7B, 4B and 8B (from the Hub's file listing at each pinned revision: LFS files take the listing's
sha256, every other file was downloaded and its size and git blob sha1 checked against the listing; the same procedure
re-derives the 0.6B entry byte-identically). A repo or revision without an entry still fails closed: its base builds,
the tokenizer pin of its builds and its merges are not confirmatory.

**Merge checks (P-03d):** `merge_adapter.py` merges layer by layer under a weight check. Every LoRA-targeted weight
must be within float32 rounding of `W + s*(B@A)` computed in float64, every other tensor must be bit-identical to the
base, and the modules checked must be the modules in the adapter. A logits check against adapter-on-base, within
`2e-3 + 2e-3 × effect`, follows. Both are calibrated on the real Qwen3-0.6B (`train/README.md`, "Merging a trained
adapter"); the larger students are not measured yet. `build_gguf.py` builds a checkpoint whose `merge.json` lacks
`check.weights` (written by the pre-P-03d, logits-only merge) as `kind: "unverified"`, never confirmatory.
When `LLAMA_CPP.lock` carries `llama_quantize_sha256`, another llama-quantize binary is refused. A latency run lists a non-confirmatory or missing provenance
among its `confirmatory_reasons`.

```sh
HF_HUB_OFFLINE=1 ladder-study/.venv-train/bin/python ladder-study/train/merge_adapter.py --run <training run dir> \
    --out <merged dir> --require-confirmatory
python ladder-study/deploy/tier1-latency/build_gguf.py --checkpoint <merged dir> ... \
    --tokenizer-from <the base student's pinned snapshot>
```

`<dir>` then holds `model-f16.gguf`, `model-Q8_0.gguf`, `build.json` (lock, HEAD, `quant_type`, sha256 of every
checkpoint file, `tokenizer_files`, `tokenizer_from`, `tokenizer_pinned`, `provenance`, both outputs, `llama-quantize`'s version
line, which must name the lock commit, the converter interpreter and its `pip freeze` sha256, both commands) and the
two command logs. `--outtype f16` (tests only) stops before quantising; `latency.py` refuses it.

## Running

```sh
# classical: a raw or temperature run directory written by train/classical.py
python ladder-study/deploy/tier1-latency/latency.py classical --run-dir <run dir> \
    --items <split>/tier1/val.jsonl --warmup-file <split>/tier1/train.jsonl --out <out>
# LLM: RPi4 (CPU) defaults; on the Jetson add --ngl 99 --tegrastats /usr/bin/tegrastats (classical: --tegrastats)
HF_HUB_OFFLINE=1 python ladder-study/deploy/tier1-latency/latency.py llm --gguf <dir>/model-Q8_0.gguf \
    --build-record <dir>/build.json --tokenizer <the snapshot dir the build used> \
    --llama-server <llama.cpp>/build/bin/llama-server \
    --items <split>/tier1/val.jsonl --warmup-file <split>/tier1/train.jsonl --out <out> \
    [--shots 4 --shots-train <split>/tier1/train.jsonl]
```

The LLM arm needs `transformers` (the tokenizer and chat template; `ladder-study/.venv-train`; the client and its
baseline child run with torch blocked, `sys.modules["torch"] = None`, recorded as `client_torch_blocked: true`
in the summary and manifest config and `torch_loaded: false` per process: the decision path needs only the tokenizer), the classical arm only the main stack. Defaults: `--warmup 3` items from `--warmup-file` (required,
not the measured file; every measured item counts), `--cache-prompt on`, `--threads` = the CPUs this process may use,
`--ngl 0`, `--ctx 4096`. llama-server runs with `--parallel 1 --cache-ram 0`: one slot, no host-RAM prompt cache, so
`cache_prompt` is only the slot's reuse of the previous prompt's common prefix. Before the real-set freeze the items
file must be a split's `tier1/train.jsonl` or `tier1/val.jsonl`; `--real-set-run` (latency and memory over the frozen
`candidates.jsonl`; nothing but `summary.json`, `latency.jsonl` and `manifest.json` is written, no temporary file) is
refused until `STUDY.lock`'s `real_set_*` freeze fields are filled.

`confirmatory: true` needs the pinned llama-server, a verified build record with `tokenizer_pinned: true`,
`--cache-prompt on`, `--warmup >= 1`, the default `--ctx`, and `--ngl 0` (or `--ngl > 0` with `--tegrastats`);
otherwise `confirmatory_reasons` lists what is missing. Memory: the primary figure is the decision path's summed peak
RSS (classical: the timed child; LLM: llama-server + the client child), with each arm's increment over a baseline
child that imports the same modules and loads no model. With `--tegrastats` (the Jetson, where CUDA memory is not in
RSS) the primary figure of **both** arms is the `tegrastats` RAM peak minus its pre-run sample, so the classical run
on the Jetson needs `--tegrastats` too; the RSS figures stay as secondary fields. llama-server and tegrastats run in
their own process group and, on Linux, with `PR_SET_PDEATHSIG=SIGKILL`, so not even a SIGKILLed harness orphans them.

Out of scope: the `prompting-constrained` tier-1 variant (P-03 measures the confirmatory text variants, zero-shot and
4-shot) and energy (D-06: no power meter).

`<out>`: `summary.json` (latency statistics, memory, settings, server and host facts, item ids), `latency.jsonl` (one
row per item, warm-up rows flagged), `manifest.json` (`track`), and outside a real-set run `predictions.jsonl`,
`harness_summary.json` and, for the LLM, `server.log`.

## Task 2.2 results file

```sh
python ladder-study/deploy/tier1-latency/latency.py ratios --analysis-manifest results/stage1/manifest.json \
    --inputs results/stage1/inputs.json --gbt rpi4=<dir> --gbt jetson_8gb=<dir> \
    --llm rpi4=<config id>=<dir> --llm jetson_8gb=<config id>=<dir> [one --llm per tier-1 LLM arm and machine] \
    [--best-llm-list <["config id", ...]>] --out results/stage2/tier1_latency.json
```

From saved `<out>` directories it writes the file `eval/analysis_run.py` reads as `h1_latency_results`:
`{"task": "2.2", "ratios_by_arm": {machine: {config_id: ratio}}, "ratios": {machine: minimum}, "confirmatory": bool,
"not_confirmatory_because": [...], "analysis_manifest": {path, sha256}, "inputs": {...}, ...}`. Per LLM arm and machine
the ratio is that arm's median latency per decision / GBT's on the same machine. The analysis run refuses a file made
against another analysis manifest, refuses one that lacks a ratio for any tier-1 LLM arm, and gives
`stats.h1_verdict` the per-arm ratios (H1 row: "for every X ... latency ratio >= 100 on both machines"; the minimum
in `ratios` is descriptive only). Checks here:

- the configurations come from the analysis run, not the operator: `--analysis-manifest` (its `selected_configs`)
  and `--inputs` (the analysis inputs spec; each listed run's manifest re-hashed to its selected `manifest_sha256`
  and of the spec's tier); the arms are exactly the spec's tier-1 LLM configurations, or exactly `--best-llm-list`,
  whose ids must all be tier-1 LLM configurations of that run (an invented, tier-2 or classical id is refused; such a
  partial file is `arms_complete: false`, and the analysis run refuses it);
- each directory's `summary.json` equals its manifest's config; `latency.jsonl` hashes to `latency_jsonl_sha256` and
  gives the summary's median again; malformed results are refused (exit 2), never a traceback;
- GBT is the LightGBM classical arm and measured a run of the spec's `gbt_config` (run_id and manifest sha256); a
  GBT other than `classical-temperature` is not confirmatory;
- every LLM result is the llm arm of its configuration, of the configuration's prompt variant; one GGUF per
  configuration, the same on both machines, never shared; the same arms on both machines;
- each LLM configuration's kind and reading come from its selected runs (`ARM_RULE`): trained when its technique is
  one of `TRAINED_TIER1` and every selected run is a scored checkpoint (`config.lineage`), prompting when it is
  `prompting-zeroshot`/`prompting-4shot` and none is; every run's technique is the configuration's; an unknown
  technique or a mix is refused; the reading is the runs' one `config.reading`, and a result measured with another
  `--reading` (or another `--reasoning-cap`) is refused;
- the `--inputs` spec lists exactly the selected seeds of each configuration, each once (as
  `eval/analysis_run.check_spec`); a missing, unselected or repeated seed is refused by name, so the checks below see
  every selected run, and an after-reasoning arm cannot drop a seed from its minimum;
- what the measurement must reproduce from the selected runs (`ARM_RULE`), each refused naming both values (a
  malformed run manifest is refused, never a traceback; a sha256 must be 64 lowercase hex characters):
  - both readings: the chat template. Every selected run must record one
    `config.chat_template.chat_template_sha256` (`train/score_checkpoint.py` records it for both readings,
    `train/prompting.py` for its first-token runs), all the same, and every result's
    `arm_config.chat_template.chat_template_sha256` must be it; a run without the record, or runs that disagree,
    are refused;
  - after-reasoning also: the separator (one `config.separator`, equal to the result's) and the cap (above);
  - first-token also: the prompt. Every selected run must record one `prompt_sha256` and every result's
    `arm_config.prompt_sha256` must be it. Both are the sha256 of `prompting.tier1_prompt_text` (the decider
    prompt, system prompt, letter layout, questions, options, shots and letter rule): `prompting.py` records it for
    its runs and `score_checkpoint.py` for a first-token scored checkpoint, as `latency.py llm` does, so a result
    measured with different shots or a changed decider prompt is refused (a 4-shot train file that differs only in
    records that are not shots gives the same shots and the same hash). A scored checkpoint's training prompt hash is a
    different quantity (`config.training_prompt_sha256`, checked by `score_checkpoint.py` itself) and is not compared;
  - not bound for after-reasoning: the prompt. An after-reasoning run's `prompt_sha256` hashes the after-reasoning
    rule and cap together with `tier1_prompt_text`; a latency result records only `tier1_prompt_text`'s sha256, so
    the two are not the same quantity (the cap, the separator and the template are compared instead);
- seeds (`SEED_RULE`, lead decision 2026-12-31): a first-token arm takes one result per machine built from any selected
  seed (one forward pass of a fixed shape: latency does not depend on the weights' values), the seed recorded; an
  after-reasoning arm (D-19(ii)) takes one result per selected seed and machine (`--llm MACHINE=CONFIG=DIR` once per
  seed), every seed required, and its ratio is the minimum over seeds (the reading hardest for H1 to hold);
- the provenance chain of every LLM result (`CHAIN_RULE`): its summary embeds the build record (`latency.py llm`
  records it under `arm_config.build_record.record`), which must reproduce the recorded build-record sha256 and whose
  Q8_0 output is the measured GGUF; a trained configuration's build must be `kind: "merged"`, its merge.json copy
  reproducing `merge_json_sha256`, and its training run_id, training manifest sha256 and adapter sha256 equal to
  `config.lineage` of one of the configuration's selected validation runs (`score_checkpoint.py`), with that run's
  and the configuration's base; a prompting configuration's build must be `kind: "base"` with the configuration's
  base, which every selected run has (with `PINNED_SNAPSHOTS.json`'s files when it has the pin). The build's
  checkpoint files must be merge.json's files. build.json, the GGUF and merge.json are re-hashed from their recorded
  paths when those exist on the machine running `ratios` (none is required; each chain lists `rehashed_from_disk` and
  `embedded_copies_only`: when the edge directories are not mounted, the chain rests on the embedded copies, which are
  cross-checked against each other and the analysis run's selected runs).
  Anything else is refused; the file records each chain (and the seed matched);
- `confirmatory` is re-derived from the embedded build, not taken from the result's flag alone: a non-confirmatory
  provenance or merge, an injected merge base, an unpinned tokenizer, build-record problems or an unpinned server each
  add a reason;
- machine identity from the results' own host record (`TASK22_MACHINE_RULE`): rpi4 = aarch64 with a device-tree (or
  CPU) model "Raspberry Pi 4..."; jetson_8gb = aarch64, device-tree model containing "Jetson", 6-9 GiB memory (an x86
  host or swapped machines are refused); GBT and LLMs of one machine share a host, the two machines do not;
- one items file across all results.

`confirmatory` is true only when every result is confirmatory under the rules above, each is a `--real-set-run`
(Task 2.2: "over the real set"), and GBT is `classical-temperature`. Every input's sha256 is recorded; an existing
`--out` is never overwritten. `host_facts` records `/proc/device-tree/model` for the machine check (results measured
before it lack the field and must be re-measured). Results measured before the build record was embedded (or built
before `provenance` was recorded) are refused by the chain check and must be rebuilt/re-measured.

## Tests

```sh
HF_HUB_OFFLINE=1 LLAMA_CPP_DIR=<llama.cpp, built> LLAMA_CPP_PYTHON=<llama.cpp>/.venv-convert/bin/python \
    ladder-study/.venv-train/bin/python -m unittest discover -s ladder-study/deploy/tier1-latency -p 'test_latency.py'
```

Without `LLAMA_CPP_DIR`/`LLAMA_CPP_PYTHON` (or the cached Qwen3-0.6B snapshot) the llama.cpp integration tests skip;
without torch/transformers the LLM tests skip. The integration tests open a localhost port for `llama-server`; they
include an f16 equivalence check of the server's letter probabilities against `prompting.LocalModel` (tolerance 2e-3).
