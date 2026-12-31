# train/

The Stage-1 training code (plan Tasks 1.4–1.8). The framework-free modules hold what every technique shares;
`loop.py` is the torch trainer they plug into, and each technique is one script on top of it.

| Module | Holds | Plan |
|---|---|---|
| `reward.py` | `rl_reward(pred, rec, gate)`: the pre-registered RL reward of a tier-2 review or Explain episode (decided by the dataset record; transcript always required), scored by `eval/harness.py::score_item` with the redacted gate (gate fail −1; pass: +1 correct, −1 wrong, −0.3 undecided; Explain +1 / −1). Refuses any other item kind. Never returns the gate's violations. `rl_reward_tier1(pred, rec)`: the tier-1 reward of one decider answer under decision D-18 (no decision letter −1, read as the evaluation decider reads it: `tier1_llm.letter_probs` on the first generated token, `pred["first_token"]`, which GRPO passes; a text-only prediction falls back to `distill.strict_letter`, the first word, none when the text starts with whitespace, the closest reading available without tokens; readable: `metrics.UTILITY_VALUE` of `rollout.tier1_outcome`, +1 correct, −1 wrong, −0.3 the action question's defer); tier-1, non-tier-0-settled records only; a prediction claiming another tier refused, and `rl_reward` refuses tier-1 records | "RL reward" (Stage 1 design), D-18 |
| `budget.py` | `GpuBudget` / `GpuBudget.from_config` (wall time × GPUs against the cap, less a DPO/RL warm start; `pre_charge` adds GPU-hours the arm spent before the run, a DPO arm's sampling) and `run_steps`, which stops before a step would pass the cap and charges a step that raises | "Matched budget"; Task 1.4 |
| `config.py` | `load_config` / `make_config`: technique, tier, pinned student (resolved from `STUDY.lock`, exact `org/repo@<40-hex>`), seed, lr, batch, LoRA r/alpha, steps, cap, warm start (`warm_start_gpu_hours` > 0 and `warm_start_adapter`, the SFT run directory, both required for DPO/GRPO and refused for SFT/distill), sample-dump cadence, for DPO only `preference_samples` (same path rules as the teacher traces; `load_config(..., sampling=True)`, the sampler's reading, requires that it not exist yet) and `dpo_beta` (default 0.1), for GRPO only `grpo_group_size`, `grpo_temperature`, `grpo_kl_coef`, `max_new_tokens` (defaults `GRPO_DEFAULTS`: 8, 1.0, 0.04, 1024), `device` (`auto` \| `cuda` \| `mps` \| `cpu`, default `auto`; see "Device" below), and for distillation only `distill_variant` (`answer` \| `reasoning`) and `teacher_traces` (not under or named after a held-out directory -- val, validation, test, dev, heldout, case-insensitive -- and not a train file); unknown or duplicate keys refused; training data must be existing `tier<tier>/train.jsonl` files of the config's own tier (val/validation/test/dev/heldout directories in any case, track's held-out paths, `real*` and repeated paths refused). `seed_everything` (also seeds MPS when available). `resolve_device`, `device_class` | Tasks 1.5–1.8 |
| `manifest.py` | `build_manifest` / `write_run_manifest`: the run manifest via `track/track.py`, held-out guard first; refuses a budget that is not the config's and records cap, warm start, run cap and `overran` under `budget`; hashes the teacher traces (distillation) or the preference samples (DPO) with the training data; `teacher_version_id` required for distillation and refused otherwise | run tracking |
| `samples.py` | `SampleDumper`: every 50 steps, 20 samples (run id, seed, step, prompt id, completion, reward) to `<out>/rl_samples/<run_id>/step_<N>.jsonl`, chosen by seed; never overwrites a dump | Task 1.8 |
| `loop.py` | `run(cfg, out, data, make_step=…, read_hashes=…)`: device resolved (`config.resolve_device`, refused before the out dir) → budget clock started → seed → pinned student `from_pretrained(repo, revision=<40-hex>)` (or an injected model + tokenizer), placed on the resolved device → LoRA (`peft`, r/alpha from the config, all linear layers, dropout 0), or for DPO/GRPO the warm start's adapter loaded trainable → every optimizer step through `run_steps` under `GpuBudget.from_config` → adapter → manifest (`training` (incl. the saved adapter's `adapter_sha256`), `data` and, warm-started, `warm_start` blocks added; a failed run writes a `failed` manifest). **Warm start hook** `check_warm_start(cfg, read_hashes)`, run before the out dir or any model work: the named run must be a finished torch `sft` run (not distill, not failed, not an MLX run: `backend` other than torch is refused) of the same tier, student pin, seed, LoRA r/alpha and cap, trained on the same train-data bytes, whose manifest `gpu_hours` equal the config's `warm_start_gpu_hours` exactly and whose adapter files hash to its recorded `adapter_sha256`; the new manifest records `warm_start` {run id, run dir, adapter hash, GPU-hours}. **Base record** (`base_record`, P-09): every manifest records `base` = `{"injected": false, "repo", "revision"}` when the run loaded the pinned student itself, `{"injected": true, "name_or_path"}` when a model was injected (tests, the Python API); `student_checkpoint_id`/`revision` always name the config's pin, so only `base` says whether those weights were trained (`mlx_sft.py` writes it too). `encode_turns` makes one example per assistant turn, as inference sees it: context = the chat template's rendering of the messages before the turn with the generation prompt, earlier assistant turns without their reasoning as `pilot/tier2_llm.py` sends them back (−100), target = what rendering the turn as the final message adds (Qwen3 renders a final turn with a `<think>` block, empty without reasoning, and an earlier one without reasoning bare, so one sequence per chat cannot match inference); refused when the turn's rendering does not extend its context or a span boundary falls inside a token. `encode` is the single example of a one-turn (tier-1) chat. `run` encodes the data once before the out dir is claimed or a model loaded, so a template refusal costs no model work. The manifest's `training` records `n_data_items` (conversations; preference pairs for DPO; prompts for GRPO), `n_turn_examples` (per-turn training examples, both sides of a pair counted; null when the data are not conversations) and, for older readers, `n_examples` (= `n_data_items`, kept unchanged). `supervised_step`: AdamW, constant lr, seeded batches of examples | Tasks 1.5–1.8 |
| `sft.py` | Tier 1: each record → the decider's action question (gold `A` confirm if causal, else `B` reject; never defer) and, undirected, its orientation question (`A`/`B` the causal order, `C` unclear when neither is), prompts built by `pilot/prompts.py` exactly as `pilot/tier1_llm.py` sends them, thinking off; tier-0-settled records skipped. Tier 2 (D-19(i)): the `gold.py` trajectories, `loop.encode_turns` (one example per assistant turn, tool messages as context), `--labelgen` (pinned) and `--snapshots` required: see below | Task 1.5 |
| `distill.py` | Teacher-traces JSONL (schema in the module docstring) → rejection rule (keep gate passed and decision correct; tier 1 has no labelgen gate, so `gate_passed` is null there, the gate step is a readable letter (D-18) and `decision_correct` is cross-checked against the gold letter) → the config's variant: `answer` renders thinking off and trains, at tier 1, exactly the decider-readable letter (unreadable completions dropped and counted), at tier 2 the episode without its reasoning fields; `reasoning` keeps the reasoning as `reasoning_content`, thinking on, and trains at tier 1 the decision letter `parse_letter` reads from the completion (`**B**`, `The answer is B` → content `B`; unreadable dropped and counted), so the student learns "reasoning, then the letter", which D-19(ii)'s evaluation reads (lead decision, P-09 round 3); at tier 2 the full assistant contents. The file is refused on tier-2 tools that are not the item's registry's as STUDY.lock pins them (`registry_tool_names`, `check_offered_tools`; shared with DPO) or differ between traces of one item, an unknown item id, another teacher than `STUDY.lock`'s, a `<think>` tag in content, a repeated trace or a malformed field. Tier 2 prompts from `pilot/tier2_llm.task_prompts` (`cite`); Explain needs `--explain-prompt` | Task 1.6 |
| `dpo.py` | Preference-samples JSONL (schema in the module docstring; drawn from the warm start's adapter, hash-matched, items in the config's train files, same tier and seed, hashed at read) → pairs: tier 2 chosen = gate passed and correct, rejected = gate failed or wrong, gate-passed undecided dropped; tier 1 (D-18) chosen = readable letter and correct, rejected = no readable letter or wrong, readable undecided dropped; distinct completions per side, seeded shuffle, zipped (min(#chosen, #rejected) pairs per item, each completion once). Counts (samples, chosen, rejected, items, items with a pair, pairs, dropped by reason, items without a pair by reason) go to the manifest's `data`. Loss: sigmoid DPO with `dpo_beta`, log-probs summed over completion tokens only (`encode_turns`' labels; a multi-turn completion's log-prob is the sum over its turns' examples); the reference is the frozen SFT policy, its log-probs precomputed before step 1 inside the budget clock | Task 1.7 |
| `rollout.py` | Shared by the sampler and GRPO. `HfPolicy`: pure temperature sampling, one sequence at a time, KV-cached, a `torch.Generator` seeded per draw (`derive_seed`: arm seed + the draw's coordinates), thinking off, stop at eos (kept in the generated tokens). Tier 1: the decider's question (`sft.decide_messages`), one turn, `tier1_outcome` read as the decider reads it. Tier 2: `pilot/tier2_llm.run_episode` itself (tool budget 6, 10 for Explain, the "No more tool calls" turn without tools), one `labelgen tools -snapshot … -registry … -transcript …` process per episode (tool message = the server's answer line byte for byte), tools from `labelgen tools -schemas` refused unless their names are STUDY.lock's (`dpo.registry_tool_names`), prompts `tier2_llm.task_prompts` (`cite`); Qwen3 (hermes) `<tool_call>{json}</tool_call>` parsing. Each turn keeps (context tokens, generated tokens): losses see generated tokens only, tool messages are context. `score_tier2`: gate verdict and outcome from `score_item`, never violations | Tasks 1.7, 1.8 |
| `sample.py` | Task 1.7's preference samples from the SFT checkpoint: reads the DPO arm's config with `sampling=True` (its `preference_samples` is the file written), `check_warm_start` before any model work, the adapter loaded for inference and hashed from its files; K draws per train item (tier 1: each decider question; tier 2: each task, scored by `score_item` + the redacted gate); rows in `dpo.py`'s schema, every episode kept as the loop ran it (a `<think>` draw fails the sampling); the pinned gate required; items through `run_steps` under the DPO arm's budget (stops at the cap); `started`/`ended` events in the arm's sampling ledger in the SFT run (one finished sampling per arm; `--record-lost-attempt` for a crash); writes the sampling record `<samples>.sampling.json` (GPU-hours, samples sha256, adapter hash, seed, tier, `gate_pinned`, generation settings, labelgen, counts) | Task 1.7 |
| `grpo.py` | Task 1.8, tiers 1 and 2. Tier 1 (D-18): prompts = each train record's decider questions (`rollout.tier1_units`), G completions of one decider turn each (`rollout.tier1_turn`, thinking off, `max_new_tokens` ≤ 16), reward `rl_reward_tier1`; no gate, `--labelgen`/`--snapshots`/`--explain-prompt` refused; manifest `data.reward` names the D-18 reading. Tier 2 below; everything else is shared. Warm start via `check_warm_start`, cap − warm start; per step: `batch` prompts × G episodes (`rollout.run_tier2`), reward `rl_reward` only (pinned gate required, re-verified every step), group-relative advantage (population std, `ADV_EPS` 1e-4; all-equal group → 0), reference log-probs from the frozen SFT adapter (weights kept aside, swapped in), loss (log-probs at the sampling temperature) = mean over completions of mean over generated tokens of −A·ratio + β·k3 KL, one AdamW update (μ = 1, no clip); everything inside the budget clock; `SampleDumper` every `sample_dump_every` steps; `grpo_log.jsonl` (mean reward, zero-variance groups); manifest `data`: labelgen path, sha256, build revision, registries + tools, snapshots, reward | Task 1.8 |
| `gold.py` | D-19(i) tier-2 gold trajectories: one tier-2 task record (review or Explain) + its snapshot → one conversation as the rollouts run it (cite prompts, the registry's pinned tools, one assistant turn of tool calls chosen by the fixed rule `gold.RULE`, the `labelgen tools` server's answer lines as tool messages, the final answer citing every `gate_require` element with the gold decision); every trajectory verified by `score_item` with the gate (passed and correct) before use, else refused and counted by reason | Task 1.5, D-19(i) |
| `mlx_sft.py` | Backlog T-03: tier-1 LoRA SFT on Apple silicon with MLX, for smoke runs and local iteration only (**not a Stage-1 arm**). The same config (`load_config`), conversations (`sft.build`; tier 2 refused here, `MLX_TIER2_REFUSAL`: tier-2 SFT runs on the torch path), encoding (`loop.encode`), batch order, budget and manifest as `sft.py`; the pinned student downloaded at its exact revision; the manifest adds `backend: "mlx"`, hardware, versions and the snapshot's file hashes. See "MLX path" below | T-03 |
| `classical.py` | Task 1.1, confirmatory: LogisticRegression and LightGBM (`lightgbm.LGBMClassifier`, no fallback) on the `evidence` features, grid by 5-fold scenario-grouped CV on all of train (log-loss), a same-family orienter, C-02/D-16 temperature calibration on val; predictions in the harness schema, harness summary, `track` manifest and saved model per (model, variant); all computed before anything is written. See "Classical baselines" below | Task 1.1 |
| `prompting.py` | Task 1.2, confirmatory: the 1.7B student prompted as di-agent asks it, thinking off, greedy. Tier 1: `pilot/tier1_llm.py`'s `LogprobsBackend` messages and `letter_probs` rule, answered by the local model's next-token distribution (`prompting-zeroshot`, `prompting-4shot`), and the decision-grammar variant (`prompting-constrained`: next token restricted to the option-letter tokens). Tier 2: `rollout.run_tier2` with a greedy `HfPolicy`, the pinned gate, `cite` prompts (`prompting-cite`). Predictions, harness summary and `track` manifest per (tier, variant); all computed before anything is written. See "Prompting baselines" below | Task 1.2 |
| `tiny_lm.py` | test helper: a 2-layer random `Qwen3ForCausalLM` and an offline word-level tokenizer with a Qwen3-like chat template (the final assistant turn rendered with a think block); no download | tests |

Training paths are checked by name only: a hard link or a copy of a val file under a train name is not caught here; data identity is checked by the harness and by the sha256 of every dataset file that `track` records in the manifest.

RL sample dumps and run outputs are private (`grpo.py --dump-dir`) (plan: `mega-research/ladder-study/results/`); point `<out>` there.

```bash
cd ladder-study
/opt/homebrew/bin/python3.14 -m venv .venv-train && .venv-train/bin/pip install -r requirements-train.txt
.venv-train/bin/python -m unittest discover -s train -v       # all tests, 5-step runs on a tiny random model
.venv/bin/python -m unittest discover -s train                # torch-less: the trainer tests skip
.venv-train/bin/python train/sft.py --config <cfg.json> --out <run dir> [--run-id ID]
.venv-train/bin/python train/sft.py --config <tier-2 cfg.json> --out <run dir> --labelgen <bin> --snapshots <dir> \
    [--explain-prompt <explain-v2 filled>]                    # tier 2: D-19(i) gold trajectories
.venv-train/bin/python train/distill.py --config <cfg.json> --out <run dir> [--explain-prompt <explain-v2 filled>]
.venv-train/bin/python train/sample.py --config <dpo cfg.json> [--samples-per-prompt K] [--temperature T] \
    [--max-new-tokens N] [--labelgen <bin> --snapshots <dir> [--explain-prompt <explain-v2 filled>]]  # writes preference_samples
.venv-train/bin/python train/dpo.py --config <cfg.json> --out <run dir> [--explain-prompt <explain-v2 filled>]
.venv-train/bin/python train/grpo.py --config <cfg.json> --out <run dir> --labelgen <bin> --snapshots <dir> \
    [--explain-prompt <explain-v2 filled>] [--dump-dir <results/stage1>]
.venv-train/bin/python train/prompting.py --tier 1 --split <split dir> --out <dir>   # Task 1.2; see "Prompting baselines"
```

The tier-2 tests build `labelgen` from `semantic-map/go/cmd/labelgen` into a temporary directory (Go required;
skipped with the reason otherwise) and use the train split of the `eval/testdata/labelgen` fixture.

**Tier-2 SFT (decision D-19(i), 2026-12-28):** "tier-2 gold trajectories: a deterministic template per snapshot,
fixed before any training — call the `labelgen tools` that return every `gate_require` element, then the final answer
citing them with the gold decision." `gold.py` implements it (template `d19i-v3`: the rule below plus the extension that grounds the answer in what
the episode read, both fixed before any training; the module docstring is the full specification):
- Shape: the evaluation's own episode -- `tier2_llm.task_prompts` (`cite`), the registry's tools from `labelgen tools
  -schemas` (names checked against STUDY.lock), one assistant turn carrying every selected call (hermes form, ids
  `call_0_<i>`, arguments as `json.dumps` text, which `rollout.parse_tool_calls` reads back), the tool messages, the
  final answer. The episode is driven through `tier2_llm.run_episode` against a real `labelgen tools -snapshot …
  -registry … -transcript …` process by `rollout.drive_episode` (the code `run_tier2` runs), so each tool message is
  the server's line byte for byte and the transcript is the server's.
- Tool selection (`gold.RULE`): `gate_require` in order; an element a call already selected shows takes no new call;
  otherwise the first tool in `-schemas` order (STUDY.lock's order for both registries), with arguments from its
  schema (a `property` parameter: each property the element names; `from`/`to` parameters: the property as `from`,
  then `to`, or the relationship's ends, then reversed; no required parameter: `{}`), whose response holds a JSON
  object naming the element under the keys the gate reads with a number the gate accepts for it. In the fixture this
  gives review `get_property(from)`, `get_property(to)`; Explain property `get_state {}`; Explain relationship
  `get_edges {from, to}`; `neighbour_max_r` (registry review) `get_property` on both ends.
- Extension (`d19i-v2`; truth fields strict since `d19i-v3`): (a) Explain -- when no selected call's response shows
  the truth value in its template's truth field (`gold.TRUTH_FIELDS`: `property_value` → `value`, `property_status`
  → `status` of the object naming the asked property; `relationship_sign` → `direction`, `relationship_strength` →
  `effective` of the object naming the asked relationship, label and ends; `subject_count` → `counts.subjects` of a
  state response; `neighbour_max_r` → `candidate` of a row of a candidates response; compared as strings and integers
  exactly, other numbers within the record's tolerance, booleans never; an equal value in another field does not
  count, and a template without an entry is never shown, so it refuses `answer_unreachable`), the first tool in
  `-schemas` order whose response shows it is added (arguments: the same schema rule over the `gate_require`
  elements, then `{}` for a tool with no required parameter); none: `answer_unreachable`; one that brings the calls
  to the budget: `over_budget`;
  (b) `gate_require` empty (`subject_count`) -- the answer cites the first property or relationship with a number the
  gate accepts that the selected calls' responses show, in call order, else `no_citable_element`. In the fixture:
  `neighbour_max_r` adds `get_candidates` on the first end; `subject_count` calls `get_state {}` (its
  `counts.subjects` is the value) and cites the first property it lists.
- Answer: review `{"analysis", "suggested_action", "from", "citations"}`, the action the first of confirm-from-`from`,
  confirm-from-`to` (undirected), reject that the correct-outcome table scores correct; Explain `{"answer", "value",
  "citations"}`, value = `explain_truth`. Each element cited with the number this episode's tool response showed (a
  relationship: the first of effective, established, ema_weight, confidence, n_observations it carries).
- Refusals, counted by reason in the manifest (`data.refused`, `data.refused_by_kind`) and logged, never trained on:
  `unreachable` (no candidate call shows an element), `over_budget` (as many calls as the budget or more: 6,
  Explain 10 -- at the budget `tier2_llm.run_episode` sends the answer turn after an extra "No more tool calls" user
  message and without tools, a context the template does not build, so the gold stays strictly under the budget),
  `answer_unreachable`, `no_citable_element`, `unknown_element`, `episode_mismatch`, `gate_failed`, `not_correct`.
  Every built trajectory is scored by `score_item` with the gate (redacted, transcript required, as `rl_reward`
  scores) before use. On the labelgen fixture's train split all 52 records are emitted (none refused).
- The gate must be the pinned release (`rollout.require_pinned`, as GRPO and the sampler; on the study Mac the clean
  build of 34027fa is `/Users/vvdiya/di/projects/realset-build/labelgen-darwin-34027fa` -- the earlier
  `labelgen-darwin` there carries no VCS stamp and is refused); after the build the binary
  and its schemas are re-verified (`rollout.verify_labelgen`). The manifest's `data` records the decision, `template`,
  `rule`, `labelgen` (path, sha256, build revision, pin problems), `gate_pinned`, `snapshots`, `registries`, `records`,
  `built`, `built_by_kind`, `refused`, `refused_by_kind`, `calls_per_trajectory`, and the snapshots' provenance:
  `snapshots_used` (how many the built trajectories referenced) and `snapshots_sha256` (sha256 of the sorted
  `<file name>\t<file sha256>\n` lines of those files).
- Training: `loop.encode_turns`, one example per assistant turn (the tool-call turn and the answer); tool messages are
  only ever context. Thinking off, as DPO, GRPO and the `answer` distillation variant run tier 2.

Choices the plan does not fix, made here or flagged:
- LoRA on all linear layers, dropout 0; AdamW, constant lr; no truncation; one device (`n_gpus` > 1 refused); the
  teacher-trace schema. The budget clock starts when `loop.run` starts, so model load, LoRA wrap and encoding count
  against the cap. Every dataset file is hashed when it is read; the manifest records those hashes and lists any file
  changed since (`datasets_changed_since_read`).
- Tier-1 distillation has no labelgen gate. Decision D-18 (2026-12-28): "tier 1 uses the frozen +1/−1/−0.3 reward with the gate step read as 'a parseable decision letter' (unparseable → −1); stated as the reading of the frozen reward, not a change. Same reading for tier-1 DPO pairs (Task 1.7) and tier-1 distillation rejection (Task 1.6)."
  So a tier-1 trace is kept only when its letter is readable and `decision_correct` (cross-checked against the gold
  letter); an unreadable trace is counted `unreadable` before `wrong`, as tier 2 counts `gate_failed` first.
  Readable means: the `answer` arm, by `distill.strict_letter` (the first word through `letter_probs`, none when the
  completion starts with whitespace: teacher traces are text only, so this is the closest available reading of the
  decider's first-token letter); the
  `reasoning` arm, by `tier1_llm.parse_letter` (the reader its correctness cross-check already used).
- Tier-1 `answer` distillation trains exactly the decision letter the evaluation decider reads (the completion's first
  word through `tier1_llm.letter_probs`); a trace without such a letter is dropped (`unreadable`), never
  guessed. Tier-2 `answer` drops every reasoning field but keeps the assistant contents (tool calls and the cited
  answer the gate checked): free-text reasoning inside a tier-2 answer (its `analysis`) cannot be stripped
  mechanically.
- The tier-1 `reasoning` variant trains with thinking on, while the standard tier-1 evaluation decider runs
  thinking off (`reasoning_effort` "none", one-token letters). Settled by decision D-19(ii) (2026-12-28): the
  reasoning-distilled tier-1 model is evaluated with thinking on, the letter read after the reasoning ends
  (`tier1_llm.parse_letter` on the post-`</think>` text), reported as its own condition. `score_checkpoint.py`
  implements it (section "Scoring a trained checkpoint" below) with the lead's reading of "the letter read after
  the reasoning ends": greedy reasoning to `</think>`, then the top-10 letter-probability rule at the next decision
  position (probabilities, as P-06 needs), not `parse_letter` on sampled text.
- Orientation gold for an undirected candidate causal in neither order is `C` (unclear). Side effect: a teacher that
  always answers "unclear" passes the rejection rule on every non-causal undirected pair (and only on those).

DPO (Task 1.7), choices the plan does not fix:
- `warm_start_gpu_hours` must equal the SFT manifest's `gpu_hours` exactly (copy the value; no tolerance). The SFT
  run must also share this arm's cap, LoRA r/alpha and train-data bytes (the plan matches caps and training items
  across arms; a DPO adapter cannot change rank).
- `dpo_beta` default 0.1 (unregistered). Loss: the standard sigmoid DPO, mean over the batch of `batch` pairs; AdamW,
  constant lr, as SFT.
- Reference log-probs are computed once, before step 1, by the policy as loaded (it is the SFT checkpoint then), and
  that time is charged to the budget; no second adapter is held in memory.
- Undecided (defer) samples are neither chosen nor rejected (the plan names only "correct" vs "failing or wrong").
  A gate-failed sample is rejected whatever its outcome, undecided included (the gate decides first, as in the RL
  reward).
- Tier 1 (decision D-18: the gate step is "a parseable decision letter"): chosen = a readable letter
  (`distill.token_letter` of the sample's `first_token`) that is correct; rejected = no readable letter (empty or
  prose completions, a whitespace or stop first token; their outcome is `undecided`) or wrong; a readable undecided sample (the action
  question's C, defer) is dropped -- mirroring tier 2's gate-failed-or-wrong / gate-passed-undecided. Counts still add
  up: samples = chosen + rejected + dropped.undecided. A tier-1 sample's outcome is cross-checked one way: `correct`
  is refused unless it equals `rollout.tier1_outcome` on its `first_token` (correct, wrong and undecided all
  recomputed; nothing is trusted from the file). One rendering on both sides (edge whitespace is not identity, but
  "\nA" has first token "\n" and no letter while "A" is correct) is dropped from both sides as `ambiguous`; a
  tier-2 episode on both sides still refuses the file. A tier-1 `first_token` must start its completion (or be a stop
  token, no letter, for an empty completion; a token ending mid-character only up to its U+FFFD), as every
  `sample.py` row does -- else the file is refused (`check_first_token`). The side must be decided by what is
  trained: the template may rewrite a completion (Qwen3 trims "\nA" to "A"), so a sample whose rendered training
  target's first token (`loop.encode_turns`, as the loss encodes it) reads another letter than its `first_token` is
  dropped (`dropped.render_mismatch`, not refused, so honest files load). `dpo.py` always runs this with the
  student's tokenizer (`data.render_check: true`); samples = chosen + rejected + undecided + render_mismatch.
- Pairs per item: min(#distinct chosen, #distinct rejected), each distinct completion in at most one pair, chosen by a
  shuffle seeded with (seed, item key); identical completions count once per side; one completion on both sides
  refuses the file. Identity is what the template renders: tier-1 text stripped at the edges; tier-2 tools plus turns
  without tool-call ids, assistant contents edge-stripped. Tier-2 samples must offer exactly their record's registry
  tools by name (STUDY.lock `tier2_tools` / `explain_served_from_snapshots`), the same schemas for every sample of an
  item. A pair whose sides still encode to the same tokens fails in `dpo_step`, inside the budget. Completions are trained thinking off (tier 1 as the decider runs; tier 2 as the `answer`
  distillation variant), and samples carry no reasoning fields.
- Sampling cost is charged per arm, every attempt: the sampling ledger `<SFT run>/sampling-ledger.jsonl` (fixed per
  seed, so another samples path is no fresh account) holds `started` / `ended` events per sampling attempt, keyed by
  the arm (tier, seed, student pin, warm-start adapter sha256, cap). `sample.py` writes `started` before its clock and
  `ended` (finished | failed + GPU-hours) when it stops, and refuses to start while the arm has an unended or a
  finished attempt (no best-of-N). DPO refuses while an attempt has no end (record its hours with `sample.py
  --record-lost-attempt <id> --gpu-hours <h>`), requires exactly one finished attempt naming this samples file with
  these bytes, and charges the SUM of all ended attempts before step 1 (`loop.run(pre_charged_gpu_hours=…)` →
  `GpuBudget.pre_charge`), recorded as `budget.pre_charged_gpu_hours` and `data.sampling_ledger`; the manifest's
  `gpu_hours` include them. A DPO arm with nothing left (cap − warm − sampling <= 0) is refused before model work.
  `budget.run_steps` always takes the first step (its length is unknown), so sampling that left less than one step
  gives one step and an overrun, recorded as such. A run that ends with zero steps (any technique) raises
  `loop.NoStepsError` and writes a `failed` manifest, never `finished`.
- The samples file also needs the sampler's record (`<samples>.sampling.json`): finished, matching the bytes, the
  warm start's adapter, seed and tier, and the ledger's finished attempt (same attempt id and GPU-hours); at tier 2
  `gate_pinned` must be true (tier 1: null).
- Ledger mechanics: every read-check-append holds an exclusive `fcntl.flock` on `<ledger>.lock`; `started` records the
  sampler's pid and host; `--record-lost-attempt` needs hours > 0, refuses an attempt whose pid is alive on this host
  and an attempt that already ended; a malformed ledger line refuses the arm, naming file and line, until the ledger
  is repaired by hand from the sampling records (nothing is skipped automatically). A sampling that drew no item or
  wrote no sample is failed (hours charged), never finished. The SFT manifest records its resolved `run_dir`, and
  `check_warm_start` refuses a copied or moved SFT run, so a copy is no fresh ledger.
- **Threat model.** These checks (ledger, warm-start identity, gate pin, schema) are built against an honest operator's
  mistakes -- a wrong path, a crash, a rerun, a copied directory, a stray build -- not against a forger who edits
  manifests, ledgers or binaries. A deliberate SFT rerun into a new directory, for instance, has its own ledger.

Tier-2 DPO is coded and tested at the pair level; its warm start is a tier-2 SFT run on the D-19(i) gold
trajectories (`sft.py` tier 2).

Sampling (`sample.py`), choices the plan does not fix (unregistered; recorded in the sampling record):
- K = 4 samples per prompt, temperature 1.0 (no top-k / top-p; the checkpoint's `generation_config` is used for its
  stop tokens only), at most 16 new tokens per turn at tier 1 and 1024 at tier 2; thinking off. HF generation, one
  sequence at a time (no vLLM): correct, slow on the real students.
- Tier-1 outcome: correct iff the decider's letter is the gold letter, read as the evaluation decider reads it --
  `tier1_llm.letter_probs` on the FIRST GENERATED TOKEN (`rollout.tier1_letter` with `Turn.first_token`, the token
  decoded alone, stop tokens kept; each row records it as `first_token`); no readable letter or the action
  question's C (defer) is undecided; another letter is wrong (the orientation
  question's C, unclear, is wrong where it is not the gold letter).
- `dpo.py`'s tier-2 schema holds every episode as the loop ran it, walked as the loop runs: each assistant
  `tool_calls` is a non-empty list of well-formed calls, answered in order by one tool turn each with the call's id;
  within the budget a call is answered by the server (one JSON object, never the over-budget error), past it by the
  loop's `{"error": "no more tool calls"}`; when the real calls reach the budget the fixed "No more tool calls.
  Answer now with the JSON object." user turn follows, then one answer or tool calls answered by the error (the
  episode ends). An empty final answer is kept (no answer: the gate fails it). Tier-1 completions may be empty (never
  correct). The one draw the schema cannot hold, `<think>` in content, fails the sampling at that first draw (the
  message names the count; the attempt is failed and charged: DPO samples are drawn thinking off, and D-19(ii),
  decided 2026-12-28, puts thinking on only for evaluating the reasoning-distilled tier-1 model, letter read by
  `tier1_llm.parse_letter` after `</think>`, reported as its own condition);
  `allow_drops` is a test-only injected override.
- The gate must be the pinned release (see GRPO); `--snapshots` and `--explain-prompt` go through
  `config.check_input_path` (the held-out path refusal of the data paths); `--max-new-tokens` < 1 is refused.

GRPO (Task 1.8), choices the plan does not fix (unregistered; recorded in the manifest's config / data):
- `grpo_group_size` G = 8, `grpo_temperature` 1.0, `grpo_kl_coef` 0.04 (DeepSeekMath's GRPO), `max_new_tokens` 1024
  per turn; advantage std = population std of the group, `ADV_EPS` = 1e-4 (TRL's); the KL estimator is k3
  (`exp(ρ−π) − (ρ−π) − 1`); per-completion token mean, then mean over completions; one update per batch of rollouts,
  so the PPO ratio is 1 and the clip is omitted; AdamW, constant lr.
- Thinking off in rollouts (as DPO and `answer` distillation train tier 2). Earlier assistant turns are re-rendered by
  the chat template from their parsed content and tool calls (as a server does), not replayed as generated bytes.
- The reference for the KL term is the SFT adapter's weights as loaded, swapped into the LoRA parameters for each
  reference pass (no second model in memory).
- The gate is the `--labelgen` binary, resolved once (realpath): the file hashed, verified and executed (tool server,
  schemas, gate) is the same one. `rollout.labelgen_info` parses Go's embedded build info (the `\xff Go buildinf:`
  blob, as `debug/buildinfo` does; no `go` needed); `grpo.py` and `sample.py` refuse, before any model work, a binary
  that is not a clean build of STUDY.lock's `di_agent_commit`: exactly one build-info blob, main package
  `github.com/DiyazY/di-agent/cmd/labelgen`, `vcs=git`, `vcs.revision` = the commit (once), `vcs.modified=false`, and
  no build setting outside a clean build (`-ldflags`, `-gcflags`, `-tags`, `GOEXPERIMENT` ... refused). Build it with
  `git checkout <di_agent_commit> && go build -buildvcs=true ./cmd/labelgen` in `semantic-map/go`. This catches
  accidental mismatches, not a deliberately forged build: `go build -overlay` leaves no trace in the build info. The
  binary's sha256 is recorded in every manifest and sampling record (no sha256 is pinned in STUDY.lock: builds differ
  per platform, and STUDY.lock is frozen). Tests opt out only through an injected `allow_unpinned_gate` argument (no
  flag, no env var), recorded as `gate_pinned: false` -- which DPO refuses. Every GRPO step (and the sampler before
  it writes) re-hashes the binary and re-reads its tool schemas; a change fails the run (failed manifest, hours
  charged). A `labelgen tools` process that exits non-zero fails the episode (`ToolServerError`), never scored.
- Policy and reference log-probabilities are taken at the sampling temperature (logits / `grpo_temperature`), so the
  update is on-policy for any T; `HfPolicy` keeps the sampling log-probs (`Turn.gen_logprobs`) and a test checks
  they equal the recomputed ones.
- Tier-1 GRPO uses the D-18 reading of the frozen reward (`reward.rl_reward_tier1`): no gate binary, no tool
  server; one decider turn per completion, `max_new_tokens` defaulting to and capped at 16
  (`config.TIER1_MAX_NEW_TOKENS`, the sampler's tier-1 cap). Its tests run on the tiny model from a fabricated
  tier-1 SFT run (a random LoRA adapter). Tier-2 GRPO warm-starts from a tier-2 SFT run on the D-19(i)
  gold trajectories (`sft.py` tier 2); its tests use a fabricated tier-2 SFT run (a random LoRA adapter on the tiny
  model) for speed.

## Classical baselines (Task 1.1, backlog P-01)

`classical.py` runs on the main `.venv` (no torch). It reads `<split>/tier1/train.jsonl` and `<split>/tier1/val.jsonl`
only. It refuses the following before anything is written:
- test, held-out and real paths (`track.is_heldout_path`, `harness.is_real_file`);
- a `tier0/` file, or a renamed or swapped train/val pair (each file name must equal its role, under `tier1/`);
- records that are held-out family or real (the pilot's `check_record`, the harness's `is_real_record`);
- records settled by tier 0 (`harness._tier0`) or that are composition candidates (`metrics.candidate_label`);
- records that are not tier-1 reviews (a `tier` other than 1, a `task` other than `review`);
- a train/val scenario overlap, or fewer than 5 train scenarios (also in the orientation subset);
- a failed `import lightgbm`, when LightGBM is requested (`LightGBMUnavailable`, whose `reason` says
  `lightgbm not installed` or `libomp missing`).

```bash
cd ladder-study
.venv/bin/python train/classical.py --split <split dir> --out <results/stage1/classical> [--seed 0] \
    [--models lr,lgbm] [--exploratory-platt]
.venv/bin/python -m unittest discover -s train -p 'test_classical.py'   # 200-record synthetic split
```

- **Features.** The 17 numeric evidence columns of `pilot/classical.py::EVIDENCE_NAMES`, from the pilot's
  `evidence_num`, imported unchanged. A test checks that the matrix equals the pilot's `Featuriser("evidence")`. No
  metric names and no ground-truth fields.
- **Grids.**
  - LR: `C` in {0.01, 0.1, 1, 10} (lbfgs, standardised features).
  - LightGBM: `num_leaves` in {7, 15} x `learning_rate` in {0.03, 0.1}, 200 trees, `min_child_samples` 20,
    `reg_lambda` 1, `deterministic`, one thread, `random_state` = seed.
  - Selection is by 5-fold `GroupKFold` by scenario over all of train, using log-loss. The manifest config records
    every grid point's per-fold log-loss, each fold's held-out scenarios and the choice.
- **Orientation (lead decision, round 1).** Each arm has its own orienter: LR for the LR arm, `LGBMClassifier` for
  the LightGBM arm.
  - It uses the same grid and CV rule as the arm.
  - It is trained on the pilot orienter's subset (train's undirected items causal in exactly one order), with the
    pilot's `orient_feats(r, "evidence")`.
  - The config records its estimator, grid, CV and choice. `n_wrong_orientation` is in the index next to macro-F1.
- **Seeds (lead decision, round 3).** The classical arms do not depend on the seed.
  - LR (lbfgs) and LightGBM (no bagging or feature subsampling, `deterministic`, one thread) are deterministic given
    the data, and `GroupKFold` is unshuffled.
  - **Task 1.1 needs ONE run per model**; seed replicates are identical copies and meaningless as replicates.
  - `--seed` is kept only as a recorded parameter: the prediction's `seed`, LightGBM's `random_state` and the run id.
  - Every manifest config carries `seed_dependence`, and a test pins the invariance (seed 0 and seed 1 give
    identical predictions). The grids are unchanged.
- **Runs.** One directory per run, `<model_id>-<variant>-seed<seed>/`, holding `predictions.jsonl`, `summary.json`,
  `manifest.json` and `model/`. The variants are:
  - `classical-raw`: uncalibrated.
  - `classical-temperature`, **confirmatory**: `metrics.crossfit_temperature` on val, with T_0 and T_1 recorded.
  - `classical-platt-exploratory`, only with `--exploratory-platt`: the pilot's Platt on a 20% scenario slice of
    train.
  - `T_all` (`fit_temperature` on all of val) is recorded for P-07, which rescales test and real predictions with
    `metrics.apply_temperature(p, T_all)` (D-16). This runner never scores test.
- **Saved models, for P-07.** `model/` holds the fitted model and the orienter, with their sha256 under the config's
  `artifacts`.
  - LR is saved as a pickle of `{"scaler", "model"}`. LightGBM is saved as `booster_.model_to_string()` text.
  - `classical.score_saved(run_dir, records)` checks the hashes, reloads both, and returns raw p, p rescaled by
    T_all, and the orientations.
  - On the val records, the raw p must hash to the config's `val_p_raw_sha256` (sha256 of the little-endian float64
    vector). That shows the reloaded model is the one T_all was fitted for. It is tested.
  - That hash is bit-exact only on the same host and build. P-07 checks `val_p_raw_sha256` when it runs on the same
    host or build. Otherwise (another host, BLAS or OpenMP build), a last-ulp difference in LR's dot product or
    LightGBM's tree sums would fail the hash even though the model is the same. P-07 then falls back to a tolerance
    check: `np.allclose(p_raw, saved, rtol=0, atol=1e-12)` against the raw run's saved val predictions (the
    `p_causal` of `<model_id>-raw-seed<seed>/predictions.jsonl`; `json.dumps` round-trips float64 exactly).
  - `score_saved` refuses a `classical-platt-exploratory` run: exploratory output is never used for test or real
    scoring.
- **All or nothing.**
  - Every model, the CV, the calibration, an in-memory harness evaluation (`H.evaluate`, scored count = val count)
    and the manifests are computed before the first directory is made.
  - A `ValueError` (for example a one-class calibration fold), a `TrackingError` or a harness `DataError` is a
    refusal: exit 2, a message, no traceback, no output.
  - A failure while writing removes what the invocation wrote.
  - An existing run directory, or an existing index `<out>/classical-<models>-seed<seed>.json`, is refused.
- **Harness binding (lead-accepted).** The harness runs in-process with `--dataset <train> --dataset <val>`, so that
  `track.bind_summary` can bind it to the manifest, whose datasets are both files. It scores only the val
  predictions; the check that the scored count equals the val count restores the "unknown item" backstop that
  loading train removes. The exact command is in the manifest config (`harness_command`).
- **LightGBM on macOS.** LightGBM 4.7.0 needs `libomp.dylib` (`brew install libomp`). The LightGBM tests skip with
  the actual reason when it is missing or not installed. Latency and memory on RPi4/Jetson are P-03.

## Prompting baselines (Task 1.2, backlog P-02)

`prompting.py` runs on `.venv-train` (torch, transformers). It loads the pinned student (`student_1_7b` from
STUDY.lock, `from_pretrained(repo, revision=<40-hex>)`; `--student` another pinned size for smoke runs only, then
`confirmatory: false`; a model injected through the Python API (tests) is never confirmatory and records no pinned
id or revision) on `--device` (`auto` | `cuda` | `mps` | `cpu`, as the trainer resolves it). Thinking is off
(`enable_thinking=False` in the chat template, as di-agent's decision tier runs with `reasoning_effort` none) and
decoding is greedy; the template flags and its sha256 are in every manifest. The module docstring is the full
specification.

```bash
cd ladder-study
HF_HUB_OFFLINE=1 .venv-train/bin/python train/prompting.py --tier 1 --split <split dir> --out <results/stage1/prompting> \
    [--variants zeroshot,4shot,constrained] [--device cuda]
HF_HUB_OFFLINE=1 .venv-train/bin/python train/prompting.py --tier 2 --tasks <split>/tier2/val.jsonl --snapshots <dir> \
    --labelgen <labelgen at di_agent_commit> --explain-prompt <explain-v2 filled> --out <results/stage1/prompting>
.venv-train/bin/python -m unittest discover -s train -p 'test_prompting.py' -v   # toy split, tiny_lm, labelgen built here
```

- **Tier 1, letter probabilities.** `tier1_llm.LogprobsBackend` builds the messages (system prompt, text-v2
  rendering, lettered options, the undirected candidate's second call, option mass = the minimum) and its `post` is
  answered locally: the 10 most probable next tokens of `log_softmax` (fp32; ties to the lower id), each decoded
  alone, go through `tier1_llm.letter_probs` (trim " ).:\n\t", single option letter, summed; normalised over the
  letters; option mass = the sum). Differences from the Ollama path (`logprobs.go`): HF weights at the pinned revision
  (bf16 on CUDA, fp32 on CPU/MPS) instead of Ollama's quantised GGUF; the HF Jinja chat template with
  `enable_thinking=False` instead of Ollama's template; raw-logit log-probabilities; a token's text is `decode([id])`;
  no letter in the top 10 is an error in `logprobs.go` but, by the pilot rule kept here, zero probabilities with the
  option mass floored to 1e-12 (scored as low option mass).
- **Constrained.** The next token is restricted to the question's option letters: `log_softmax` over the letters'
  token ids only, so the option mass is 1. Letter ids come from encoding each letter alone; a letter that is not one
  token, or does not decode back to itself, is refused (`LetterTokenError`). Qwen3's `A`..`E` are single tokens
  (tested on the cached Qwen3-0.6B tokenizer).
- **4-shot: confirmatory.** The plan lists it in Task 1.2 ("Zero-shot and 4-shot 1.7B with the `text-v2` text") and
  H1 covers every tier-1 LLM arm; the pilot's "exploratory" label (`pilot/tier1_llm.py`) was the pilot's. The sources
  disagree and the plan decides; the manifest records both (`confirmatory_source`). Shots are
  `tier1_llm.shots_from_train` on the train file; their ids are in the manifest, and an id equal to a val item is
  refused (`ShotFromVal`).
- **No calibration.** Raw probabilities; P-06 (Task 1.9) temperature-scales every tier-1 model on val.
- **Tier 2.** `rollout.tier2_prompt` (`cite`) and `rollout.run_tier2` against `labelgen tools`, the policy a
  `GreedyPolicy` (an `HfPolicy` taking the argmax). The labelgen must be a clean build of STUDY.lock's
  `di_agent_commit` (`labelgen_info` + `require_pinned`, before any model work; tests use the injected
  `allow_unpinned_gate`, recorded as `gate_pinned: false`); `verify_labelgen` after the last episode and again after
  the harness CLI scored the written predictions. The snapshots the tasks reference are hashed with
  `gold.snapshots_digest` before the first episode (`snapshots_sha256`, `snapshots_used` in the manifest) and
  re-checked after the last episode and after scoring; a change refuses the run. The harness scores with `--gate-bin`
  and `--snapshots`. `GreedyPolicy.generate` mirrors `HfPolicy.generate`'s loop with the argmax (rollout's loop always
  samples and is read-only here); a test checks it against an uncached step-by-step argmax.
- **Refused** before anything is written: test, held-out and real paths; any file other than
  `<split>/tier1/{train,val}.jsonl` (tier 1) or `<split>/tier2/val.jsonl` (tier 2); held-out-family, real,
  tier-0-settled, composition, non-text-v2 or wrong-tier records; a val that is a symlink or hard link of train; a
  train/val scenario overlap; fewer than four usable
  shots; a shot id that is a val id; snapshots or explain prompt under a held-out directory; an unpinned gate; an
  existing run directory or index; a labelgen that fails `tools -schemas`. A refusal is exit 2 with a message.
- **Outputs.** `<out>/<technique>-tier<tier>-<student>-seed0/{predictions.jsonl, summary.json, manifest.json}` and the
  index `<out>/prompting-tier<tier>-<student>.json`. Predictions carry no timing (byte-identical across runs; latency
  is P-03). The manifest's `prompt_sha256` is the sha256 of a canonical JSON (sorted keys, no whitespace) of everything
  sent besides the record's own text: tier 1 the system prompt, the `letter_prompt` layout with placeholders, the
  questions and option texts, the shots and the decoding rule (`tier1_prompt_text`); tier 2 the cite review and
  Explain system prompts from `tier2_llm.task_prompts`, the budget turn, the budgets and the tool-schema JSON per
  registry (`tier2_prompt_text`). The harness summary is bound with `track.bind_summary`.

## Scoring a trained checkpoint on val (backlog P-09)

`score_checkpoint.py` (`.venv-train`) scores the checkpoint of one finished torch training run (`sft.py`,
`distill.py`, `dpo.py`, `grpo.py`: `manifest.json` + the peft adapter in `adapter/`) on val at the run's tier, and
writes a run that `eval/calibrate.py` (P-06, tier 1) and P-07 read like a `prompting.py` run. The module docstring is
the full specification.

```bash
cd ladder-study
HF_HUB_OFFLINE=1 .venv-train/bin/python train/score_checkpoint.py --run <training run dir> \
    --val <split>/tier1/val.jsonl --out <results/stage1/scored> [--device cuda] [--require-confirmatory]
HF_HUB_OFFLINE=1 .venv-train/bin/python train/score_checkpoint.py --run <tier-2 training run dir> \
    --tasks <split>/tier2/val.jsonl --snapshots <dir> --labelgen <labelgen at di_agent_commit> \
    --explain-prompt <the explain-v2 filled prompt the run was trained with> --out <results/stage1/scored>
.venv-train/bin/python -m unittest discover -s train -p 'test_score_checkpoint.py' -v   # toy checkpoints, labelgen built here
```

- **Verified before any model work** (the pattern of `loop.check_warm_start`, which is unchanged): a valid manifest
  with no held-out dataset; a torch run (an MLX run is refused: its adapter is not peft's); a Stage-1 technique;
  `status: finished`; read from its own `run_dir` (a copied or moved run is refused: score it where it was trained);
  `adapter/` hashes to `training.adapter_sha256` (re-hashed again right before loading and after the last item);
  the manifest's student checkpoint id and revision are STUDY.lock's pin for its `config.student` (always refused
  otherwise: the adapter belongs to its base); a well-formed device record; and the sha256 of the prompt text every
  technique records (`distill.prompt_text(tier, explain)`) equals the manifest's `prompt_sha256` (a different
  explain prompt or a changed decider prompt is refused).
- **Model.** The pinned base (`from_pretrained(repo, revision=...)`) with the adapter loaded non-trainable
  (`PeftModel.from_pretrained(..., is_trainable=False)`, eval mode); `--device` as `prompting.py`.
- **Prompts: as trained.** Every technique's tier-1 training prompt is `sft.decide_messages` (system
  `LOGPROBS_SYSTEM`, text-v2 rendering + lettered options, zero-shot), which is `prompting.py`'s `zeroshot`
  messages; tier 1 is scored by that path (top-10 letter probabilities, the pilot rule; `reading: "first-token"`).
  Tier 2 is `prompting.py`'s tier-2 path (`cite` prompts, `GreedyPolicy`, `rollout.run_tier2`, pinned labelgen with
  the test-only hatch, snapshots hashed before and after, labelgen and snapshots re-checked after the episodes and
  after the harness CLI scored). Greedy, thinking off.
- **Tier-1 `distill-reasoning`: D-19(ii)** ("the reasoning-distilled tier-1 model is evaluated with thinking on, the
  letter read after the reasoning ends, reported as its own condition"). Chat template with `enable_thinking=True`
  (as distill.py trained it); greedy reasoning until `</think>`, an end-of-turn token, or `--reasoning-cap` tokens
  (default 2048: twice the per-turn cap the study uses, `config.GRPO_DEFAULTS` max_new_tokens 1024); the decision
  position is right after `</think>` plus the chat template's separator (the text it renders between `</think>`
  and a final turn's content: `"\n\n"`, one token, for Qwen3; tested on the cached tokenizer), where the same top-10
  letter rule reads the letter; the undirected second call the same way. No `</think>` within the cap: no letter
  mass (scored 0.5 by the harness's low-mass rule), counted in `config.reasoning`, which also counts calls whose
  reasoning ended but put no (or less than MinOptionMass) letter mass at the position, with their top-1 tokens. The
  arm is trained for this reading: its tier-1 target is the reasoning, then the letter (`distill.py`). Recorded as `reading:
  "after-reasoning"`, `decision: "D-19(ii)"`, thinking on, the cap and the separator. Confirmatory follows the normal
  rule. A tier-2 distill-reasoning run is scored thinking off and is not confirmatory (D-19(ii) is tier 1 only).
- **What is compared with training** (`config.sent_vs_trained`): the prompt hash (refused on mismatch) and, at tier 2,
  the tool names per registry the run recorded in `data.registries` (refused on mismatch) and the labelgen sha256
  (recorded, `labelgen_same_as_training`). Not compared, because training manifests do not record them: the chat
  template (this run's sha256 and flags are in `config.chat_template`), the `letter_prompt` layout, the tool-schema
  JSON beyond names, the budget turn and call budgets (all in this run's `prompt_sha256`), the tokenizer files (same
  pin). `lineage.git_commit` (training) and `lineage.scoring_git_commit` are both recorded, not required equal.
- **Predictions and manifest.** `technique` = the arm (`sft`, `dpo`, `grpo`, `distill-answer`,
  `distill-reasoning`), `seed` = the training seed, `model_id` = the student repo + `+<training run_id>@<adapter
  sha256[:12]>` (so two checkpoints of one arm and seed never share a harness/calibrate/P-07 group; both accept any
  model_id), `config.checkpoint_id` = `<run_id>@<adapter sha256>`. **`model_id` is per checkpoint**, so P-07
  groups an arm across seeds by technique, student (`config.lineage.student` / `student_checkpoint_id`) and seed,
  never by `model_id`. `config.calibration: "none"`,
  `config.predictions_sha256`, the harness summary bound, and `config.lineage`: training run id, run dir, manifest
  sha256, adapter sha256, datasets, prompt sha256, budget, device, teacher version, warm-start record, `base`
  record, GRPO generation settings (`max_new_tokens` etc.) when recorded, both git commits. Outputs
  `<out>/<training run_id>-val/{predictions.jsonl, summary.json, manifest.json}` and `<out>/score-<run id>.json`.
- **Confirmatory** (training manifests do not record it; decided here): true only when the training manifest's
  `base.injected` is false (a missing `base` record is not evidence) and this runner loaded the pin too (never with
  an injected model), the student is `student_1_7b`, the run did not train on mps (an mps run is scored as a smoke
  run), `git_dirty` and `budget.overran` are false, a DPO/GRPO run records its warm start, no training dataset
  changed since read, a tier-2 `sft`/`grpo`/`dpo` run records `data.gate_pinned: true` (missing = not pinned; DPO
  refuses tier-2 samples whose sampling record is not `gate_pinned: true` and records it; distill has no gate step
  and records none), a tier-1 distill-reasoning run records `data.tier1_reasoning_target: "letter"` (distill.py's
  marker of the rule that built its target; missing or another value = not confirmatory: a run trained before the
  arm trained the letter after the reasoning), the scoring gate is pinned
  (tier 2), and it is not a tier-2 distill run (either variant: the traces carry no labelgen provenance, "trace
  gate provenance not recorded"; T-04's trace generator must record it). A DPO/GRPO run's warm-start SFT parent is
  read from the warm-start record's `run_dir` (valid finished `sft` manifest, not moved, its `run_id` and own
  `training.adapter_sha256` equal to the record's, a well-formed `device` record when it has one, adapter hashing
  to the record's `adapter_sha256`; refused otherwise) and must meet the same record conditions (base not injected, clean
  tree, no overrun, not mps, no dataset changed, tier-2 gate pinned); its status is in
  `config.lineage.warm_start_parent`. The reasons it
  is not are in `config.not_confirmatory_because`; `--require-confirmatory` refuses such a run before model work.
- **Not detectable: manifests edited after training.** The training manifest and the warm-start parent's manifest
  are read as they are at scoring time; nothing binds them to what the runs wrote (the warm-start record carries no
  parent manifest sha256), so a manifest edited afterwards (say `git_dirty` flipped to `false`) cannot be told from
  the files. The scorer records the sha256 of each manifest as it read it (`config.lineage.manifest_sha256`,
  `config.lineage.warm_start_parent.manifest_sha256`), so a later edit is visible against that record.
- **Refused** (exit 2, nothing written): the verification failures above; a val file at another tier than the run
  (tier mismatch), or not `<split>/tier<tier>/val.jsonl`; test, held-out or real paths and records (`prompting.py`'s
  predicates); training data that no longer hash to the training manifest or share a scenario with val; an existing
  run directory or index.

## Merging a trained adapter for the GGUF build (P-03b)

`merge_adapter.py` (`.venv-train`) merges one finished torch training run's adapter into its pinned base and writes
the merged checkpoint plus `merge.json`, which `deploy/tier1-latency/build_gguf.py` and `latency.py ratios` follow
back to the training run (Task 2.2 builds "the best tier-1 LLM at each size (GGUF Q8_0)"). The module docstring is
the specification.

```bash
cd ladder-study
HF_HUB_OFFLINE=1 .venv-train/bin/python train/merge_adapter.py --run <training run dir> --out <merged dir> \
    [--require-confirmatory]
HF_HUB_OFFLINE=1 .venv-train/bin/python -m unittest discover -s train -p 'test_merge_adapter.py' -v
```

- The run is verified by `score_checkpoint.verify_training_run` (whatever scoring refuses, merging refuses).
- Pinned base at its revision in float32 on the CPU; the adapter is copied, the copy must hash to the training record,
  and peft loads the copy non-trainable (what is merged is what was hashed); `merge_and_unload`
  in float32; saved as safetensors in **bfloat16** (the Qwen3 students' published dtype, so the merged checkpoint
  goes through `convert_hf_to_gguf.py --outtype f16` and `Q8_0` exactly as a base build; float16 would add an overflow
  range the base arms do not have). No tokenizer is written: build with `--tokenizer-from` the base's pinned snapshot.
- Before loading, the base snapshot's loaded files (not tokenizer, not LICENSE/README) are checked against
  `deploy/tier1-latency/PINNED_SNAPSHOTS.json` (missing, other sha256 or an unpinned extra file refuses; a size with
  no entry is recorded unpinned and the merge is not confirmatory).
- Checks (each refuses):
  - **Weights (the primary guard).**
    - The LoRA factors are read from the hashed copy.
    - The adapter must be plain LoRA, so the scale is `lora_alpha / r`, and every peft LoRA layer must report it.
      Refused: rsLoRA, DoRA, rank/alpha patterns, fan_in_fan_out, LoRA bias, modules_to_save,
      layers_to_transform/pattern, aLoRA, QALoRA, BD-LoRA, Arrow, KaSA, MonteCLoRA, layer replication,
      target_parameters, trainable tokens, weight tying, Megatron, and any `init_lora_weights` other than
      true/false/gaussian.
    - The modules peft wrapped must be exactly the modules in the adapter file.
    - peft merges one layer at a time (`LoraLayer.merge`). Each layer's base weight is cloned just before its merge,
      and the merged weight is compared with `e = W + s*(B@A)` computed in float64:
      `|merged - e| <= 1.01 * 2^-24 * (|e| + (r+2)*s*(|B|@|A|)) + 2^-149`. This is the float32 rounding bound of
      peft's `W += (B@A)*s`; the `r+2` covers torch rounding a non-dyadic `s` to float32 before it multiplies. It is
      about one ulp of the weight when the update is small. The clone is then dropped.
    - Each targeted weight is hashed before peft loads the adapter (no clone). The clone taken at merge time must
      hash to that record, so a base weight changed after the load is refused. The merged weight is hashed right
      after its check and must still hash to that after `unload()`.
    - The modules checked must be the modules in the adapter.
    - `unload()` gives the model `merge_and_unload()` would (a test compares their state dicts). Its state-dict keys
      must equal the base's, and every other tensor must be bit-identical to the base.
    - A merge peft refuses or cannot do (e.g. aLoRA's `NotImplementedError`) exits 2 with a message.
    - Peak extra memory on the real 0.6B is +0.38 GiB (it was +2.00 GiB when every targeted weight was cloned up
      front).
  - **Logits (end to end).** The merged float32 logits must match adapter-on-base on 4 synthetic token sequences
    within **2e-3 + 2e-3 × effect**, where effect = max |adapter-on-base − base| logits.
  - The saved checkpoint reloaded must equal the merged model cast to bfloat16, tensor by tensor.
  - The adapter is re-hashed after merging.

  The bfloat16 cast's logit deviation is recorded, not checked. `merge.json` records the logits tolerance and the
  effect. For the weights it records the modules checked, the worst module by fraction of the bound (with its
  deviation absolute and in ulps), the largest deviation and ulps over all modules, and the largest update.
  `deploy/tier1-latency/build_gguf.py` builds a checkpoint whose merge.json lacks the weight-check record as
  `unverified`.
- Calibrated on the real Qwen3-0.6B at its pin (CPU, float32, all-linear LoRA with alpha = 2r and B ~ N(0, s)).
  `RealModelMerge` in `test_merge_adapter.py` reruns parts of the measurement; it is skipped when the snapshot is not
  cached or with `MERGE_SKIP_REAL_MODEL=1`. Logits, as max |merged − adapter-on-base| (left out = layer 14
  `mlp.down_proj` not folded in):

  | r | s | effect | honest | tolerance | left out |
  |---|---|---|---|---|---|
  | 16 | 0.002 | 1.18 | 1.4e-4 | 4.4e-3 | 3.5e-2 |
  | 16 | 0.02 | 9.09 | 1.8e-4 | 2.0e-2 | 0.41 |
  | 16 | 0.2 | 29.1 | 1.02e-2 | 6.0e-2 | 22.9 |
  | 16 | 0.5 | 26.3 | 1.85e-2 | 5.5e-2 | 25.9 |
  | 16 | 1.0 | 24.7 | 7.3e-3 | 5.1e-2 | 26.5 |
  | 64 | 0.002 | 2.03 | 1.8e-4 | 6.1e-3 | 7.5e-2 |
  | 64 | 0.02 | 20.2 | 3.3e-4 | 4.2e-2 | 1.38 |
  | 64 | 0.2 | 23.0 | 9.4e-3 | 4.8e-2 | 25.5 |
  | 64 | 0.5 | 24.8 | 6.4e-3 | 5.2e-2 | 26.4 |
  | 64 | 1.0 | 27.3 | 4.7e-3 | 5.7e-2 | 29.1 |

  Other seeds (P-03d lead and adversarial review, r=16) gave honest 1.64e-2 at s=0.3 and 2.53e-2 at s=1.0, and left
  out 3.3e-2 at s=0.002. Every honest case in the table passes with at least a 2.9x margin. The adversarial 2.53e-2
  passes with about 2x, if its effect is near the 24.7–27.3 measured at s=1.0. Every left-out case is refused with at
  least a 7.9x margin. The honest error is not monotonic in s, so the tolerance grows with the adapter's effect
  instead of being one absolute number: the old 1e-4 refused every honest merge, and 1e-2 refused honest merges of
  larger adapters.

  Weight check, r=16, s=0.02 unless stated:

  | case | logit diff | weight check |
  |---|---|---|
  | honest, r=16/64, s = 0.002 to 0.2 | see above | passes, 0.31–0.95 of the bound |
  | layer 14 `mlp.down_proj` left out | 0.41 | refused, about 1e6x the bound |
  | layer 14 `mlp.down_proj` at 2x scale | 0.43 | refused, about 1e6x the bound |
  | layer 14 `mlp.down_proj` rounded through float16 | 1.1e-3 (passes the logits check) | refused, 5.6e3x the bound |
  | its update added after rounding through float16, s = 0.002 / 0.02 | 1.6e-4 / 1.9e-4 (as small as honest noise) | refused, 380x / 431x the bound |

  Only the weight check sees the reduced-precision cases. A module left out of a very small adapter would also fall
  under the logits tolerance: below about s = 1.2e-4, by linear extrapolation from s = 0.002.
- `merge.json` (canonical JSON): training run_id, run_dir, manifest sha256, adapter sha256 (before and after), base
  repo/revision and whether it was injected, dtypes, sha256 of every merged file, the check, torch/transformers/peft
  versions, git commit/dirty, and `confirmatory` (`score_checkpoint.confirmatory_status` plus an injected base or a
  dirty tree here).

## Device (torch path; T-03 follow-up)

The config key `device` picks where `loop.run` (SFT, distillation, DPO, GRPO) and `sample.py` put the model:

| `device` | Resolves to | Base dtype |
|---|---|---|
| `auto` (default) | `cuda` if CUDA is available, else `cpu` -- **never `mps`** (it must be asked for, so existing configs behave as before) | bf16 on CUDA, fp32 on CPU |
| `cuda` | `cuda`; refused (`config.DeviceError`) when CUDA is not available | bf16 (unchanged) |
| `mps` | `mps` (Apple silicon); refused when MPS is not available | **fp32** (bf16 on MPS is not used) |
| `cpu` | `cpu` | fp32 (unchanged) |

Any other value is refused when the config is read. The device is resolved before the out dir, the ledger, the clock
or any model work; the loaded student (`loop.load_student(cfg, device)`) is put there. An injected model (tests) is
moved (`loop.place`) only when the config names a device: under `auto` it stays where it is and the manifest records
that device (`loop.injected_device`; an injected model on mps under `auto` is refused), so a CUDA host's tests keep
their tiny models on the CPU as before; LoRA adapters, the GRPO reference weights and the DPO reference log-probs follow the model's device, and the
rollout `torch.Generator` is created on the model's device (on MPS the same seed gives the same draws on the same
device; draws are not comparable across devices). `seed_everything` also seeds MPS when it is available.

The manifest records `device` {`requested`, `resolved`, `class`, `dtype` (the base weights' dtype; null when the run
failed before a model was placed), and on mps `chip` (`sysctl machdep.cpu.brand_string`; null with `chip_unavailable`
if unreadable)}; the sampling record of `sample.py` holds the same block. **Hours on `mps`, like MLX hours, are Mac
wall hours charged as GPU-hours with `n_gpus` = 1: not comparable to CSC GPU-hours and never part of a Stage-1 matched
budget** -- an mps run's manifest says so under `budget.note` (and a sampling record under `budget_note`).

Warm starts: `check_warm_start` refuses an SFT run whose device class differs from this run's. Classes are `mps` and
`cuda-or-cpu`; a manifest written before the `device` record existed counts as `cuda-or-cpu`. So an mps SFT run can
warm-start an mps DPO/GRPO smoke run (and an mps sampling), never a cuda or cpu arm, and an mps run never continues a
cuda/cpu SFT run. CUDA and CPU stay one class (as before this key existed). A `device` record that is present but
malformed (not an object, `resolved` not one of cuda/mps/cpu, or `class` not the class of `resolved`) refuses the warm
start. `sample.py --record-lost-attempt` (bookkeeping) uses the config's device for the class check without requiring
that device on the machine.

`mlx_sft.py` reads the same config but runs on MLX (Metal): it refuses any `device` other than the default `auto`
(`mlx_sft.refuse_device`, before any model work).

## MLX path (backlog T-03)

`mlx_sft.py` trains tier-1 LoRA SFT on a Mac (Apple silicon, Metal) from the very same config file as `sft.py`.
It exists for the D16 smoke runs (T-03b) and local iteration before CSC access; **its runs are not Stage-1 arms.**

```bash
cd ladder-study
/opt/homebrew/bin/python3.14 -m venv .venv-mlx && .venv-mlx/bin/pip install -r requirements-mlx.txt   # no torch
.venv-mlx/bin/python -m unittest train.test_mlx_sft -v      # tiny random MLX Qwen3, offline tokenizer, no download
.venv-mlx/bin/python train/mlx_sft.py --config <cfg.json> --out <run dir> [--run-id ID]
```

Shared with `sft.py`, unchanged: `config.load_config` (technique `sft`, tier 1; tier 2 refused by `mlx_sft.py` itself, `MLX_TIER2_REFUSAL`:
this is a smoke path, and tier-2 SFT on the D-19(i) gold trajectories runs on the torch path, `sft.py`;
another technique refused), the conversations (`sft.build`: same prompts, gold letters, skipped tier-0 records), the
tokenizer (`AutoTokenizer` from the pinned snapshot, its own chat template, thinking off), `loop.encode` (a tier-1 chat's one
example: the generation-prompt context masked, the assistant turn as target; the extension and tokenization checks), `loop.batch_order` (same seed, same batches),
`seed_everything` (plus `mx.random.seed(seed)` immediately before the LoRA wrap, so the A init depends on the seed
alone, not on what building the model drew), `GpuBudget.from_config` / `run_steps` (clock started before the
student is loaded; cap stop), `manifest.build_manifest` / `write_run_manifest` (a failed run writes a `failed`
manifest; zero steps is `NoStepsError`), the adapter hash (`loop.adapter_sha256`, recorded as
`training.adapter_sha256`). The student is STUDY.lock's pin, fetched with
`huggingface_hub.snapshot_download(repo, revision=<40-hex>)` (the path must be the hub cache's
`snapshots/<that commit>`), checked by `verify_snapshot`, and loaded by `mlx_lm.utils.load_model` from the local path.
**What is verified**: every file of the snapshot is a symlink into the repo cache's `blobs/` (a blob may link on into
huggingface_hub's shared xet store, read through) and its bytes hash to the blob's name -- sha256 for a 64-hex (LFS)
name, the git blob id `sha1("blob <size>\0" + bytes)` for a 40-hex name; a copied or hand-placed file, a link outside
`blobs/`, any other name or any mismatch refuses the run (`SnapshotError`, failed manifest). That catches a corrupt,
truncated or edited file and files dropped into the revision's folder. **What is not verified**: that the commit's
tree maps these file names to these blobs -- a cache assembled by hand with correctly named blobs of another model
passes; that needs the Hub's tree listing or hashes pinned beside the revision (STUDY.lock is frozen and holds none;
`deploy/tier1-latency/PINNED_SNAPSHOTS.json` holds them for every student, checked by `merge_adapter.py` and
`build_gguf.py`, not by training).
The torch path (`loop.load_student`, `from_pretrained(repo, revision=…)`) does no such check. The manifest records
`student_snapshot` {repo, revision, snapshot path, sha256 of every file} (kept in a failed manifest when loading fails
after the check), `backend: "mlx"`, `hardware` (chip, memory, macOS, Metal device info; `gpu_name` = the Metal device
name; a field that cannot be read is null with its reason under `hardware.unavailable`), `versions` (python, mlx,
mlx-lm, transformers ...; a missing package likewise under `versions.unavailable`) and `training.peak_memory_bytes`.
`run` itself refuses a tier-2 config, as `main` does.

Where MLX matches torch and where it cannot:
- **LoRA scaling**: matched. peft scales the update by `lora_alpha / r`; mlx-lm's `LoRALinear` multiplies by its
  `scale`, so `scale = lora_alpha / lora_r` (recorded as `training.lora_scale`). No rsLoRA in either.
- **Layer set**: matched for Qwen3. peft `all-linear` wraps every `nn.Linear` except the output layer; MLX wraps every
  `nn.Linear` inside `model.layers` (q/k/v/o and gate/up/down, 7 per block, every block); `lm_head` and the embeddings
  are excluded in both. Parameter names differ (`model.layers.N.self_attn.q_proj.lora_a` vs peft's
  `...q_proj.lora_A.default.weight`) and MLX stores A as (in, r), peft as (r, in).
- **LoRA init**: same distributions (A uniform in ±1/sqrt(in), B zero), different random generators, so the same seed
  draws a different A on each backend (MLX: seeded right before the wrap, so independent of the model build's draws,
  but still dependent on mlx-lm's `LoRALinear` drawing order): losses are not bitwise comparable across backends (they are across MLX runs:
  the same config gave identical losses twice).
- **Dropout**: 0 in both.
- **AdamW**: matched by setting torch's defaults explicitly (betas 0.9/0.999, eps 1e-8, weight decay 0.01 decoupled,
  **bias correction on** -- MLX's AdamW defaults to `bias_correction=False`); constant lr; no gradient clipping in
  either. Same update formula (checked against `mlx/optimizers`).
- **Precision**: not matched to the CPU torch path. MLX keeps the base weights in the checkpoint's dtype (bf16 for
  Qwen3-0.6B) with fp32 LoRA matrices and fp32 logits for the loss -- close to the CUDA path (`loop.load_student`:
  bf16 base on CUDA; peft keeps adapters in fp32), unlike torch on CPU/MPS (fp32 throughout).
- **Loss**: the same definition (mean next-token cross-entropy over the batch's target tokens, as a Hugging Face causal
  LM returns it); right padding, so MLX needs no attention mask; a test checks it against a hand computation.
- **Kernels**: Metal vs CUDA/CPU kernels; results differ at float rounding.
- **Adapter format**: mlx-lm's (`adapter/adapters.safetensors` + `adapter/adapter_config.json`, marked
  `"backend": "mlx"`), not peft's. It **cannot warm-start the torch DPO/GRPO path** without a conversion (renaming,
  transposing, a peft `adapter_config.json`) that is not built; `loop.check_warm_start` refuses any run whose manifest
  `backend` is not torch (tested: a run matching a DPO config in everything else is refused for its backend alone).
- **Budget**: Mac wall hours are charged as GPU-hours with `n_gpus` = 1, so the cap stops the run as on CSC, and the
  manifest's `budget.note` says so. **Mac hours are not comparable to CSC GPU-hours and must never be mixed into a
  Stage-1 arm's matched budget**; MLX runs are for smoke tests and iteration unless the user decides otherwise.
- Not ported: distillation, DPO, GRPO, sampling (`mlx_sft.py` refuses any technique but `sft`). mlx-lm 0.32.2 has no
  GRPO (its tuner is LoRA/DoRA/full SFT; no GRPO anywhere in the package); the third-party `mlx-lm-lora` package advertises GRPO but is not
  used. The torch GRPO path runs on Apple `mps` with the tiny model (see the T-03 report); a real-student torch run on `mps`
  takes `"device": "mps"` in the config (see "Device" below).

First real run (2026-12-18, Apple M5 Pro 24 GB): 10 steps on Qwen3-0.6B at the pinned revision on the S-01 tier-1
train file, batch 4, finished; the real Qwen3 chat template passed `encode`'s prefix and tokenization checks on every
conversation; ~38 s wall with the snapshot cached; peak Metal memory 13.5 GiB (fp32 logits over the 151k vocabulary
for whole prompts).

The real Qwen3 chat template is exercised when the pinned tokenizer (`Qwen/Qwen3-0.6B@c1899de2`) is in the local
Hugging Face cache (`test_loop.TestRealQwen3Tokenizer`, skipped otherwise): a tier-2 tool call → tool result → answer
episode encodes in both variants, including a reasoning episode whose tool-call turn has no reasoning; each example is
exactly the template's generation prompt plus the turn. `tiny_lm`'s template renders the final turn the same way. The first MLX run on the pinned
tokenizer (the same transformers version and files the torch path loads) passed the encoding's checks on every tier-1
conversation (they fail loudly, never silently).

**Next slice:** D-18 is implemented (tier-1 reward, tier-1 GRPO, tier-1 DPO/distillation rejection); D-19(i) is
implemented (tier-2 gold trajectories, tier-2 SFT: the tier-2 DPO/GRPO warm start); a batched or vLLM generation path if
the HF sampler is too slow under the cap.

## Held-out mode (P-07b; `heldout.py`)

The analysis run (`eval/analysis_run.py`, Task 1.10) scores held-out predictions once; the runners write them, each
from one selected validation run's configuration:

```sh
python ladder-study/train/classical.py --validation-run <classical run dir> --analysis-manifest results/stage1/manifest.json \
    --heldout <frozen tier-1 file> --heldout-split test_sim|real|sensitivity --out <dir>
python ladder-study/train/prompting.py --validation-run <prompting run dir> --analysis-manifest ... --heldout ... \
    --heldout-split ... --out <dir> [--device ...] [tier 2: --snapshots <held-out snapshots> --labelgen ... --explain-prompt ...]
python ladder-study/train/score_checkpoint.py --validation-run <scored run dir (<training run>-val)> --analysis-manifest ... \
    --heldout ... --heldout-split ... --out <dir> [--device ...] [tier 2: as prompting; real tier 2: --real-candidates]
```

Guards (each a `held-out mode: <guard>: ...` refusal, before any model work unless it needs the model): the analysis
manifest is what phase 1 loads (`analysis_run.load_analysis_manifest`); `ANALYSIS_MANIFEST_RULE`: it is
`<STUDY.lock dir>/results/stage1/manifest.json` and no other analysis manifest (a `manifest.json` anywhere under
`results/stage1` with `analysis_run: true` and a `config.audit` object) exists there; phase 1 has not started there (no
ledger), and its selected-configs file is unchanged (the analysis run in turn refuses held-out manifests generated
under another analysis manifest); the validation run is finished, not an analysis run, and its run_id + manifest sha256 are one of the
selected runs (at its seed), of that entry's technique; the held-out file is a held-out path and exactly one of the
analysis manifest's datasets (path + sha256); `--heldout-split real` exactly for a real-set file; real records are
verified against the frozen candidates from the bytes read (no copy is written; real Explain items are not scored)
and the predictions pass `harness.guard_real_predictions` (C-09). The configuration is the validation run's: the
runner computes what it would record (variant, reading, decoding, chat template and thinking flag, letter rule,
renderer, prompt, student, checkpoint id, adapter sha256) and refuses any key that differs from, or is recorded on
only one side of, the validation run, and refuses an identity (model_id, student pin, technique, seed, tier,
prompt_sha256) that differs; at tier 2 the explain prompt, labelgen binary and registries must be the validation
run's. Generation identity: the checkout is at the validation run's git commit (a dirty tree, here or recorded by the
validation run -- `git_dirty` not false -- makes the output non-confirmatory, with the reason), the generating libraries (torch, transformers, tokenizers, peft; classical: numpy, scipy,
scikit-learn, lightgbm) are the recorded versions, and the device is the validation run's (`--device` may only repeat
it; requested, resolved, class and dtype compared); a validation run that records none of this is refused.
`prompting.py` re-selects the 4 shots from the recorded train file (same sha256, same ids, none among the held-out
items); `score_checkpoint.py` re-verifies the training run from `lineage.run_dir` (same manifest and adapter sha256)
and its scenario-disjointness from the held-out file; `classical.py` reloads the saved model (`score_saved`, hashes
checked) and writes raw p (the analysis run applies `T_all`, D-16). Items: tier 1 not settled by tier 0, tier 1,
review; tier 2 every record (real: review tasks only).

Output `<out>/<validation run_id>-<split>/{predictions.jsonl, manifest.json}` (no harness summary: the analysis run
scores), the manifest meeting `analysis_run.HELDOUT_MANIFEST_FIELDS`: `analysis_run` true with the analysis
manifest's selected-configs file, datasets = the held-out file, `config.predictions_sha256`, `config.validation_run`
`{run_id, manifest_sha256}`, `config.calibration` `"none: ..."`, `config.confirmatory` (this run's rule AND the
validation run's; classical: `CONFIRMATORY_RULE`, true only for `classical-temperature`, also recorded on every
classical validation run since P-07b), the compared keys copied from the validation run. Since P-07b
`prompting.py` tier-1 runs record `reading: "first-token"` and classical runs a `prompt_sha256` (of the feature
definition, `classical.feature_text`), both of which the analysis run requires; validation runs written before then
must be re-run to be scored.

