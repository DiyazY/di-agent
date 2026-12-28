# ladder-study

Code for a comparative study of small models for di-agent's review ladder: tier 1 decides a candidate relationship from its evidence, tier 2 reviews it (and answers Explain questions) with read-only tools over the Semantic Map. The study compares classical models, prompting, LoRA SFT, distillation, DPO, RL against a verifiable reward, quantization and pruning on labelled candidates whose truth is known by construction, then on a real testbed set.

| Directory | Holds |
|---|---|
| `gen/` | scenario families, the train/val/test split, tier-2 task sets |
| `eval/` | the evaluation harness: metrics, bootstraps, the grounding gate (calls `labelgen gate`) |
| `train/` | the Stage-1 training code: the pre-registered RL reward, GPU-hour cap, configs and seeds, run manifests, RL sample dumps, and the LoRA trainers (SFT, distillation; torch in `requirements-train.txt`, venv `.venv-train`) |
| `realset/` | the real held-out set: session plan, collection, validity gate, labels, power model |
| `pilot/` | the out-of-the-box pilot that informed the pre-registration |
| `track/` | per-run manifests and a local MLflow mirror |
| `deploy/tier1-latency/` | the tier-1 edge latency and memory harness and the GGUF Q8_0 build, at a pinned llama.cpp (P-03) |
| `STUDY.lock` | the pinned di-agent commit, ladder configuration, checkpoints and teacher |

To reproduce: check out `di_agent_commit` from `STUDY.lock` (tag `ladder-study-v1`), install `requirements.txt` into `ladder-study/.venv`, build `semantic-map/go/cmd/labelgen`, generate the data with `gen/` (its README), and score predictions with `eval/harness.py` (its README). Datasets are generated, not committed (`.gitignore`); the real set is published with its hash at its freeze.

## Building the simulated datasets

The study's simulated sets come from one fixed recipe: generator defaults (the frozen `FAMILY_PARAMS` and
`CONTENTION_P` = 0.5, no generation flags), seed 0, and `labelgen` built from `di_agent_commit`. Run from the
repository root of a checkout whose `ladder-study/gen/` and `semantic-map/domain_spec.json` are as at
`di_agent_commit` (`git diff <di_agent_commit> -- ladder-study/gen semantic-map/domain_spec.json` empty), with `D` a
data directory outside the repository and `LABELGEN` the built binary. On a laptop the scenarios take about 3½ min,
the labelgen export about 12 min (run it in the background), split and tier 2 under a minute:

```sh
PY=ladder-study/.venv/bin/python
go -C semantic-map/go build -o "$LABELGEN" ./cmd/labelgen          # at di_agent_commit
$PY ladder-study/gen/families.py --family all --count 360 --seed 0 --out "$D/scenarios"
"$LABELGEN" export -scenarios "$D/scenarios" -out "$D/labelgen" -split-by-family \
    -domain semantic-map/domain_spec.json
$PY ladder-study/gen/split.py --in "$D/labelgen" --out "$D/split" --seed 0 --cap
$PY ladder-study/gen/tier2_tasks.py --in "$D/labelgen" --out "$D" --seed 0 --cap 5000,250,750 --ratio 3:1,1:1,2:1
```

360 scenarios per family (2 520 in all) is enough for every split to reach its target before the cap trims it.
`--cap` drops whole scenarios (largest scenario hash first) until each split is at or below its target, so a split
can fall short by less than one scenario's records; `split/split.json` reports the realised sizes and shortfalls.
On the recipe above:

| Set | train | val | test (held-out families `saturation`, `twin`) |
|---|---|---|---|
| tier 1 (after tier-0 exclusion), target | 20 000 | 1 000 | 2 000 |
| tier 1, realised | 19 986 | 988 | 1 989 |
| tier 2 (review : Explain) | 5 000 (3 750 : 1 250) | 250 (125 : 125) | 750 (500 : 250) |

The build is deterministic: an independent rebuild gives byte-identical `split/tier0/*.jsonl`,
`split/tier1/*.jsonl`, `tier2/*.jsonl` and snapshot set (`find labelgen/snapshots -type f | LC_ALL=C sort | xargs
shasum -a 256 | shasum -a 256`). The two reports, `split/split.json` and `tier2/tier2.json`, each record the absolute
input path in `source` (and `split/snapshots` is a symlink to an absolute path), so their hashes match only for the
same `D`; with `source` removed they are identical. `labelgen/summary.json` likewise records the absolute path of the
domain spec in `domain.path` (next to its SHA-256), so it depends on where the repository is checked out. Test files are the held-out evaluation set —
nothing is fitted or tuned on them, and `eval/harness.py` refuses held-out families without `--allow-heldout`.

The dataset card, `DATASETS.md`, describes the simulated sets: families, sizes, labels, intended use and known limits.
