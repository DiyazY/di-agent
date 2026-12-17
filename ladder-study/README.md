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
| `STUDY.lock` | the pinned di-agent commit, ladder configuration, checkpoints and teacher |

To reproduce: check out `di_agent_commit` from `STUDY.lock` (tag `ladder-study-v1`), install `requirements.txt` into `ladder-study/.venv`, build `semantic-map/go/cmd/labelgen`, generate the data with `gen/` (its README), and score predictions with `eval/harness.py` (its README). Datasets are generated, not committed (`.gitignore`); the real set is published with its hash at its freeze.
