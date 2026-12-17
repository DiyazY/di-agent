# train/

The framework-free part of the Stage-1 training code (plan Tasks 1.4–1.8). No torch here: these modules hold what
every technique shares, so each per-technique script only plugs a trainer in.

| Module | Holds | Plan |
|---|---|---|
| `reward.py` | `rl_reward(pred, rec, gate)`: the pre-registered RL reward of a tier-2 review or Explain episode (decided by the dataset record; transcript always required), scored by `eval/harness.py::score_item` with the redacted gate (gate fail −1; pass: +1 correct, −1 wrong, −0.3 undecided; Explain +1 / −1). Refuses any other item kind. Never returns the gate's violations | "RL reward" (Stage 1 design) |
| `budget.py` | `GpuBudget` / `GpuBudget.from_config` (wall time × GPUs against the cap, less a DPO/RL warm start) and `run_steps`, which stops before a step would pass the cap and charges a step that raises | "Matched budget"; Task 1.4 |
| `config.py` | `load_config` / `make_config`: technique, tier, pinned student (resolved from `STUDY.lock`, exact `org/repo@<40-hex>`), seed, lr, batch, LoRA r/alpha, steps, cap, warm start (required > 0 for DPO/GRPO, refused for SFT/distill), sample-dump cadence; unknown or duplicate keys refused; training data must be existing `tier<tier>/train.jsonl` files of the config's own tier (val, test, held-out, `real*` and repeated paths refused). `seed_everything` | Tasks 1.5–1.8 |
| `manifest.py` | `build_manifest` / `write_run_manifest`: the run manifest via `track/track.py`, held-out guard first; refuses a budget that is not the config's and records cap, warm start, run cap and `overran` under `budget` | run tracking |
| `samples.py` | `SampleDumper`: every 50 steps, 20 samples (run id, seed, step, prompt id, completion, reward) to `<out>/rl_samples/<run_id>/step_<N>.jsonl`, chosen by seed; never overwrites a dump | Task 1.8 |

Training paths are checked by name only: a hard link or a copy of a val file under a train name is not caught here; data identity is checked by the harness and by the sha256 of every dataset file that `track` records in the manifest.

RL sample dumps and run outputs are private (plan: `mega-research/ladder-study/results/`); point `<out>` there.

```bash
cd ladder-study
.venv/bin/python -m unittest discover -s train
```

**Next (slice T-02(b)):** `sft.py`, `distill.py`, `dpo.py`, `grpo.py`, each a trainer (LoRA on the pinned student)
wired to `config` → `seed_everything` → `run_steps` under the `GpuBudget` → `SampleDumper` (GRPO) → `manifest`,
with `rl_reward` as GRPO's reward and the DPO preference signal; each tested for 5 steps on a tiny random model.
