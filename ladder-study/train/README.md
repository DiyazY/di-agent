# train/

The Stage-1 training code (plan Tasks 1.4–1.8). The framework-free modules hold what every technique shares;
`loop.py` is the torch trainer they plug into, and each technique is one script on top of it.

| Module | Holds | Plan |
|---|---|---|
| `reward.py` | `rl_reward(pred, rec, gate)`: the pre-registered RL reward of a tier-2 review or Explain episode (decided by the dataset record; transcript always required), scored by `eval/harness.py::score_item` with the redacted gate (gate fail −1; pass: +1 correct, −1 wrong, −0.3 undecided; Explain +1 / −1). Refuses any other item kind. Never returns the gate's violations | "RL reward" (Stage 1 design) |
| `budget.py` | `GpuBudget` / `GpuBudget.from_config` (wall time × GPUs against the cap, less a DPO/RL warm start) and `run_steps`, which stops before a step would pass the cap and charges a step that raises | "Matched budget"; Task 1.4 |
| `config.py` | `load_config` / `make_config`: technique, tier, pinned student (resolved from `STUDY.lock`, exact `org/repo@<40-hex>`), seed, lr, batch, LoRA r/alpha, steps, cap, warm start (required > 0 for DPO/GRPO, refused for SFT/distill), sample-dump cadence, and for distillation only `distill_variant` (`answer` \| `reasoning`) and `teacher_traces` (not under or named after a held-out directory -- val, validation, test, dev, heldout, case-insensitive -- and not a train file); unknown or duplicate keys refused; training data must be existing `tier<tier>/train.jsonl` files of the config's own tier (val/validation/test/dev/heldout directories in any case, track's held-out paths, `real*` and repeated paths refused). `seed_everything` | Tasks 1.5–1.8 |
| `manifest.py` | `build_manifest` / `write_run_manifest`: the run manifest via `track/track.py`, held-out guard first; refuses a budget that is not the config's and records cap, warm start, run cap and `overran` under `budget`; hashes the teacher traces with the training data; `teacher_version_id` required for distillation and refused otherwise | run tracking |
| `samples.py` | `SampleDumper`: every 50 steps, 20 samples (run id, seed, step, prompt id, completion, reward) to `<out>/rl_samples/<run_id>/step_<N>.jsonl`, chosen by seed; never overwrites a dump | Task 1.8 |
| `loop.py` | `run(cfg, out, data, make_step=…, read_hashes=…)`: budget clock started → seed → pinned student `from_pretrained(repo, revision=<40-hex>)` (or an injected model + tokenizer) → LoRA (`peft`, r/alpha from the config, all linear layers, dropout 0) → every optimizer step through `run_steps` under `GpuBudget.from_config` → adapter → manifest (`training` and `data` blocks added; a failed run writes a `failed` manifest). `encode_turns` makes one example per assistant turn, as inference sees it: context = the chat template's rendering of the messages before the turn with the generation prompt, earlier assistant turns without their reasoning as `pilot/tier2_llm.py` sends them back (−100), target = what rendering the turn as the final message adds (Qwen3 renders a final turn with a `<think>` block, empty without reasoning, and an earlier one without reasoning bare, so one sequence per chat cannot match inference); refused when the turn's rendering does not extend its context or a span boundary falls inside a token. `encode` is the single example of a one-turn (tier-1) chat. `run` encodes the data once before the out dir is claimed or a model loaded, so a template refusal costs no model work. The manifest's `training` records `n_data_items` (conversations; preference pairs for DPO; prompts for GRPO), `n_turn_examples` (per-turn training examples, both sides of a pair counted; null when the data are not conversations) and, for older readers, `n_examples` (= `n_data_items`, kept unchanged). `supervised_step`: AdamW, constant lr, seeded batches of examples | Tasks 1.5–1.8 |
| `sft.py` | Tier 1: each record → the decider's action question (gold `A` confirm if causal, else `B` reject; never defer) and, undirected, its orientation question (`A`/`B` the causal order, `C` unclear when neither is), prompts built by `pilot/prompts.py` exactly as `pilot/tier1_llm.py` sends them, thinking off; tier-0-settled records skipped. **Tier 2 refused**: see below | Task 1.5 |
| `distill.py` | Teacher-traces JSONL (schema in the module docstring) → rejection rule (keep gate passed and decision correct; tier 1 has no gate, so `gate_passed` is null there and `decision_correct` is cross-checked against the gold letter) → the config's variant: `answer` renders thinking off and trains, at tier 1, exactly the decider-readable letter (unreadable completions dropped and counted), at tier 2 the episode without its reasoning fields; `reasoning` keeps the full completion and its reasoning as `reasoning_content`, thinking on. The file is refused on tier-2 tools that are not the item's registry's as STUDY.lock pins them (`registry_tool_names`, `check_offered_tools`; shared with DPO) or differ between traces of one item, an unknown item id, another teacher than `STUDY.lock`'s, a `<think>` tag in content, a repeated trace or a malformed field. Tier 2 prompts from `pilot/tier2_llm.task_prompts` (`cite`); Explain needs `--explain-prompt` | Task 1.6 |
| `tiny_lm.py` | test helper: a 2-layer random `Qwen3ForCausalLM` and an offline word-level tokenizer with a Qwen3-like chat template (the final assistant turn rendered with a think block); no download | tests |

Training paths are checked by name only: a hard link or a copy of a val file under a train name is not caught here; data identity is checked by the harness and by the sha256 of every dataset file that `track` records in the manifest.

RL sample dumps and run outputs are private (plan: `mega-research/ladder-study/results/`); point `<out>` there.

```bash
cd ladder-study
/opt/homebrew/bin/python3.14 -m venv .venv-train && .venv-train/bin/pip install -r requirements-train.txt
.venv-train/bin/python -m unittest discover -s train -v       # all tests, 5-step runs on a tiny random model
.venv/bin/python -m unittest discover -s train                # torch-less: the trainer tests skip
.venv-train/bin/python train/sft.py --config <cfg.json> --out <run dir> [--run-id ID]
.venv-train/bin/python train/distill.py --config <cfg.json> --out <run dir> [--explain-prompt <explain-v2 filled>]
```

**Tier-2 SFT is not built.** The plan's Task 1.5 tier-2 gold tool-call trajectories are to be derived from
snapshots; the derivation policy is not fixed (open decision D-19). A tier-2 task record (`gen/tier2_tasks.py`)
holds the gold decision (`label`/`label_reverse`, or `explain_truth`) and the elements the answer must cite
(`gate_require`); the policy has to fix which tool calls a gold trajectory makes, take their responses from
`labelgen tools` on the snapshot, and fix the answer text. `sft.py` refuses a tier-2 config
(`GoldTrajectoryUnavailable`) until then.

Choices the plan does not fix, made here or flagged:
- LoRA on all linear layers, dropout 0; AdamW, constant lr; no truncation; one device (`n_gpus` > 1 refused); the
  teacher-trace schema. The budget clock starts when `loop.run` starts, so model load, LoRA wrap and encoding count
  against the cap. Every dataset file is hashed when it is read; the manifest records those hashes and lists any file
  changed since (`datasets_changed_since_read`).
- Tier-1 distillation has no gate, so its rejection rests on `decision_correct` alone (tied to open decision D-18,
  the tier-1 RL reward).
- Tier-1 `answer` distillation trains exactly the decision letter the evaluation decider reads (the completion's first
  word through `tier1_llm.letter_probs`); a correct trace without such a letter is dropped (`unreadable`), never
  guessed. Tier-2 `answer` drops every reasoning field but keeps the assistant contents (tool calls and the cited
  answer the gate checked): free-text reasoning inside a tier-2 answer (its `analysis`) cannot be stripped
  mechanically.
- The tier-1 `reasoning` variant trains with thinking on, while the tier-1 evaluation decider runs thinking off
  (`reasoning_effort` "none", one-token letters). Open train/eval question flagged for the user (D-19); not
  resolved in code.
- Orientation gold for an undirected candidate causal in neither order is `C` (unclear). Side effect: a teacher that
  always answers "unclear" passes the rejection rule on every non-causal undirected pair (and only on those).

The real Qwen3 chat template is exercised when the pinned tokenizer (`Qwen/Qwen3-0.6B@c1899de2`) is in the local
Hugging Face cache (`test_loop.TestRealQwen3Tokenizer`, skipped otherwise): a tier-2 tool call → tool result → answer
episode encodes in both variants, including a reasoning episode whose tool-call turn has no reasoning; each example is
exactly the template's generation prompt plus the turn. `tiny_lm`'s template renders the final turn the same way.

**Next (slice T-02(b2)):** `dpo.py` and `grpo.py`, each a `make_step` for `loop.run` (warm-started from the SFT
adapter, its GPU-hours charged), with the DPO preference signal and `rl_reward` + `SampleDumper` for GRPO; each
tested for 5 steps on the tiny model.
