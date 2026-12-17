# train/

The framework-free part of the Stage-1 training code (plan Tasks 1.4–1.8). No torch here: these modules hold what
every technique shares, so each per-technique script only plugs a trainer in.

| Module | Holds | Plan |
|---|---|---|
| `reward.py` | `rl_reward(pred, rec, gate)`: the pre-registered RL reward of a tier-2 review or Explain episode, scored by `eval/harness.py::score_item` with the redacted gate (gate fail −1; pass: +1 correct, −1 wrong, −0.3 undecided; Explain +1 / −1). Refuses any other item kind. Never returns the gate's violations | "RL reward" (Stage 1 design) |
| `budget.py` | `GpuBudget` (wall time × GPUs against the cap, less a DPO/RL warm start) and `run_steps`, which stops before a step would pass the cap | "Matched budget"; Task 1.4 |
| `config.py` | `load_config` / `make_config`: technique, tier, pinned student (resolved from `STUDY.lock`), seed, lr, batch, LoRA r/alpha, steps, cap, sample-dump cadence; unknown keys refused; training data must be `tier1/train.jsonl` or `tier2/train.jsonl` (val, test, held-out and `real*` paths refused). `seed_everything` | Tasks 1.5–1.8 |
| `manifest.py` | `build_manifest` / `write_run_manifest`: the run manifest via `track/track.py`, held-out guard first | run tracking |
| `samples.py` | `SampleDumper`: every 50 steps, 20 samples (prompt id, completion, reward) to `<out>/rl_samples/step_<N>.jsonl`, chosen by seed | Task 1.8 |

RL sample dumps and run outputs are private (plan: `mega-research/ladder-study/results/`); point `<out>` there.

```bash
cd ladder-study
.venv/bin/python -m unittest discover -s train
```

**Next (slice T-02(b)):** `sft.py`, `distill.py`, `dpo.py`, `grpo.py`, each a trainer (LoRA on the pinned student)
wired to `config` → `seed_everything` → `run_steps` under the `GpuBudget` → `SampleDumper` (GRPO) → `manifest`,
with `rl_reward` as GRPO's reward and the DPO preference signal; each tested for 5 steps on a tiny random model.
