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

The GGUF conversion runs where the HF checkpoint is (no need to convert on the edge machine; the Q8_0 file is copied
over and its sha256 compared with `build.json`). The converter interpreter is a venv built from the checkout's own
`requirements/requirements-convert_hf_to_gguf.txt` at the pinned commit (it brings `sentencepiece`, which the
converter imports even for Qwen3's BPE tokenizer); `build_gguf.py` installs nothing and refuses an interpreter that
lacks the converter's dependencies:

```sh
python3 -m venv <llama.cpp>/.venv-convert
<llama.cpp>/.venv-convert/bin/pip install -r <llama.cpp>/requirements/requirements-convert_hf_to_gguf.txt
python ladder-study/deploy/tier1-latency/build_gguf.py --checkpoint <hf checkpoint dir> \
    --llama-cpp <llama.cpp> --python <llama.cpp>/.venv-convert/bin/python --out <dir>
```

`<dir>` then holds `model-f16.gguf`, `model-Q8_0.gguf`, `build.json` (lock, HEAD, sha256 of every checkpoint file and
of both outputs, the converter interpreter and its `pip freeze` sha256, both commands) and the two command logs.

## Running

```sh
# classical: a raw or temperature run directory written by train/classical.py
python ladder-study/deploy/tier1-latency/latency.py classical --run-dir <run dir> \
    --items <split>/tier1/val.jsonl --out <out>
# LLM: RPi4 (CPU) defaults; on the Jetson add --ngl 99 --tegrastats /usr/bin/tegrastats
HF_HUB_OFFLINE=1 python ladder-study/deploy/tier1-latency/latency.py llm --gguf <dir>/model-Q8_0.gguf \
    --tokenizer <hf checkpoint dir> --llama-server <llama.cpp>/build/bin/llama-server \
    --items <split>/tier1/val.jsonl --out <out> [--shots 4 --shots-train <split>/tier1/train.jsonl]
```

The LLM arm needs `transformers` (the tokenizer and chat template; `ladder-study/.venv-train`), the classical arm only
the main stack. Defaults: `--warmup 3`, `--cache-prompt on`, `--threads` = `os.cpu_count()`, `--ngl 0`, `--ctx` sized
to the longest prompt. Before the real-set freeze the items file must be a split's `tier1/train.jsonl` or
`tier1/val.jsonl`; `--real-set-run` (latency and memory over the frozen `candidates.jsonl`, no predictions) is refused
until `STUDY.lock`'s `real_set_*` freeze fields are filled.

`<out>`: `summary.json` (latency statistics, memory, settings, server and host facts, item ids), `latency.jsonl` (one
row per item, warm-up rows flagged), `manifest.json` (`track`), and outside a real-set run `predictions.jsonl`,
`harness_summary.json` and, for the LLM, `server.log`.

## Tests

```sh
HF_HUB_OFFLINE=1 LLAMA_CPP_DIR=<llama.cpp, built> LLAMA_CPP_PYTHON=<llama.cpp>/.venv-convert/bin/python \
    ladder-study/.venv-train/bin/python -m unittest discover -s ladder-study/deploy/tier1-latency -p 'test_latency.py'
```

Without `LLAMA_CPP_DIR`/`LLAMA_CPP_PYTHON` the llama.cpp integration test skips; without torch/transformers the LLM
tests skip. The integration test opens a localhost port for `llama-server`.
