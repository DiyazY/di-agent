# eval — evaluation harness

Scores model predictions against `labelgen` dataset records. Every metric is the one pre-registered in the study plan (`small-models-review-ladder-plan.md`, sections *Labels*, *Primary metrics*, *Falsification thresholds*). The decision semantics follow `semantic-map/go/pkg/autonomy` (`autonomy.go`, `logprobs.go`).

Run manifests and local MLflow tracking are documented in [`../track/README.md`](../track/README.md).

```sh
python3 -m venv ladder-study/.venv
ladder-study/.venv/bin/pip install -r ladder-study/requirements.txt
ladder-study/.venv/bin/python -m unittest discover ladder-study/eval

ladder-study/.venv/bin/python ladder-study/eval/harness.py \
  --dataset ladder-study/data/split/tier1/val.jsonl \
  --predictions runs/gbt-seed0.jsonl \
  --out results/gbt-seed0.json [--items-out results/gbt-seed0.items.jsonl] \
  [--snapshots ladder-study/data/snapshots] [--gate-bin path/to/labelgen] [--level full] [--allow-heldout] \
  [--real-candidates ladder-study/data/real/candidates.jsonl] \
  [--reweight '{"pod_node_same": 0.4, "pod_pod_same": 0.3, ...}' | --reweight weights.json] [--reweight-by h1_stratum|stratum] \
  [--name-cells results/name_cells.json] \
  [--no-require-transcript] [--no-redact]
```

Metrics are reported per `(model_id, technique, seed)`, overall, per structural `h1_stratum` and per descriptive `stratum`. `--items-out` writes one scored row per prediction. Those rows are the input to the bootstraps in `stats.py`. The summary and items-out fields are in `SCHEMA.md`.

## Harness CLI (`harness.py`)

| Flag | Default | Meaning |
|---|---|---|
| `--dataset` | required, repeatable | labelgen JSONL (tier 1, tier 0, or `gen/tier2_tasks.py` output) |
| `--predictions` | required | prediction JSONL (`SCHEMA.md`) |
| `--out` | required | summary JSON |
| `--items-out` | none | one scored row per prediction (JSONL) |
| `--snapshots` | `<dataset file dir>/../snapshots` | snapshot directory for the tier-2 gate |
| `--gate-bin` | `$LABELGEN`, else `labelgen` on `PATH` | the labelgen binary; needed only when a tier-2 item is scored |
| `--level` | `full` | autonomy level for ladder records (`suggest`, `rules`, `bounded`, `full`) |
| `--allow-heldout` | off | permit held-out families; real data needs more (below) |
| `--real-candidates` | none | the frozen `candidates.jsonl`, hashed and used to verify real inputs that are not that file |
| `--reweight` | none | target stratum weights, a JSON object inline or a JSON file path |
| `--reweight-by` | `h1_stratum` | the field `--reweight` keys name: `h1_stratum` or `stratum` |
| `--name-cells` | none | `name_cells.py` output |
| `--[no-]require-transcript` | on | tier 2: gate each answer against its episode's tool calls; no `transcript` is an episode that called nothing |
| `--[no-]redact` | on | tier 2: keep the map's values out of the gate's violations |

The harness hashes every `--dataset` and the `--predictions` file before reading them and again after scoring; a file that changed in between is refused. The summary records the hashes (`dataset_sha256`, `predictions_sha256`), which `track/track.py` binds to the run manifest. A `HeldOutError`, `DataError`, `GateUnavailable`, `GateError` (the gate failed or answered outside its protocol) or `FileNotFoundError` (a snapshot the gate needs is missing) prints `harness: <reason>` and exits 2 before any output is written.

Library entry points: `load_dataset(paths, allow_heldout=False, real_candidates=None)`, `read_jsonl(path)`, `guard_real_predictions(path, predictions, allow_heldout, real_candidates=None)`, `evaluate(dataset, predictions, gate=None, snapshots=None, level="full", allow_heldout=False, reweight=None, require_transcript=True, redact=True, reweight_by="h1_stratum", name_cells=None)` → `(summary, items)`, `score_item(pred, rec, gate, snapshots, level, require_transcript=True, redact=True, name_cells=None)` → one items-out row, `grounded_reward(pred, rec, gate, snapshots=None, require_transcript=True)` → 1.0 or 0.0, `load_reweight(arg)`, `parse_answer(answer)`, `is_real_file(path)`, `is_real_record(rec)`. The library entry points enforce the same rule as the CLI: `evaluate` and `score_item` (and so `grounded_reward`, `train/reward.py::rl_reward` and `audit.py`) refuse an unverified real record (one not loaded through `load_dataset`), a real prediction that did not pass through `guard_real_predictions`, a verified record with an unverified prediction (with or without markers), a verified prediction against an unverified record, and a verified prediction whose `item_id` is not the record's id.

## Held-out and real-set rule

Checked before anything is scored.

- **Held-out families.** Items of the `saturation` and `twin` families need `--allow-heldout`.
- **What is real.** An input file is real when a component of its path, as given or resolved, starts with `real` (any case; `is_real_file`). A record or prediction is real when its `source` or `family` equals `real` (any case), or its `session`, `id`, `item_id`, `scenario` or `candidate_id` starts with `sNN-` or `rNN-` (lowercase `s`/`r`, two or more digits, a hyphen: `s01-`, `s100-`). This is `is_real_record`; `audit.py` and `name_cells.py` reuse it rather than test `source == "real"`.
- **The frozen hash.** Real data needs `--allow-heldout` and a line `real_set_candidates_sha256: <64 hex>` in `ladder-study/STUDY.lock` (located from `harness.py`; there is no CLI override). Repeated lines must agree. `STUDY.lock` has no such line until the freeze (`realset/README.md`, *Freeze procedure*), so until then every real input is refused. `--allow-heldout` alone never unlocks real data.
- **Which file is hashed.** Only a file named `candidates.jsonl` is hashed directly: its bytes' SHA-256 must equal the lock. Any other real dataset file, and any real predictions file, needs `--real-candidates <candidates.jsonl>`, which is hashed instead and against which the input's real records are verified.
- **Tier-1 records.** A real record's `id` must be a frozen candidate, and the record must equal it in every public field (keys not starting with `_`), compared as canonical JSON, so `1`, `1.0` and `true` differ.
- **Derived review tasks.** A real tier-2 review task (a record with `tier1_id`) is not itself in `candidates.jsonl`. Its `tier1_id` must be a frozen candidate, and the record must equal `gen/tier2_tasks.review_task` of that candidate.
- **Explain refused until a pin.** An Explain question's `question`, `explain_truth` and `gate_require` are computed from its snapshot, and `STUDY.lock` pins only `candidates.jsonl` today, so every real Explain item (a record with `anchor_id`, `task: "explain"`, or an id containing `/explain/`) and every real prediction for one is refused. **Decided (D-20):** the pin is made at the freeze (A-12): the real tier-2 task file is hashed into `STUDY.lock` as `real_set_tier2_tasks_sha256`, next to `real_set_candidates_sha256`, with the builder command that made it (`realset/README.md`, *Freeze procedure*). The builder is `realset/tier2_real.py` (`ladder-study/.venv/bin/python ladder-study/realset/tier2_real.py --candidates ladder-study/data/real/candidates.jsonl --out ladder-study/data/real-tier2.jsonl`; `gen/tier2_tasks.py` itself refuses real data). Scoring real Explain items against the pin is a later item (P-07); until it lands the harness keeps refusing them, pin or not.
- **Predictions.** A real prediction's `item_id` must be a frozen id or `<frozen id>/review`. If it carries `label` or `label_reverse`, they must equal the frozen candidate's. It must join a verified dataset record. A prediction is real when it carries a real marker itself, comes from a real path, or (given `--real-candidates` and `--allow-heldout`) its `item_id`, or that id's `/review` parent, is a frozen candidate id; `guard_real_predictions` verifies all three kinds, so a predictions file without markers is scored once `--real-candidates` is passed, and refused without it. Only `guard_real_predictions` marks a prediction verified, so a `_frozen_verified` field in a file does not. Simulated records and predictions are unaffected.
- **Tier from the record.** A verified real record is scored at its own `tier` (default 1). A prediction whose `tier` differs (canonical JSON) is refused.

For example, scoring real predictions against the frozen candidates themselves:

```sh
ladder-study/.venv/bin/python ladder-study/eval/harness.py \
  --dataset ladder-study/data/real/candidates.jsonl \
  --predictions ladder-study/data/real/predictions.jsonl \
  --real-candidates ladder-study/data/real/candidates.jsonl \
  --allow-heldout --out results/real-evaluation.json
```

A person deliberately rewriting both the inputs and the lock can defeat this local check; the frozen hash in `STUDY.lock` and git history are the audit trail.

## Files

| File | Holds |
|---|---|
| `harness.py` | join, score, aggregate, CLI (above); the held-out and real-set guard; `grounded_reward`, the grounded-correct indicator of one tier-2 episode (the RL reward itself is `train/reward.py::rl_reward`) |
| `metrics.py` | P(causal) and option mass, forced choice with orientation, macro-F1, ECE (15 equal-mass bins), Brier, temperature scaling (`fit_temperature`, `apply_temperature`, `scenario_folds`, `crossfit_temperature`), `ece_bias_corrected`, weighted macro-F1 / mean / Brier and `stratum_weights` (reweighting), grounded-correct, Explain tolerance, the correct-outcome table as data, utility, escalation rate, a mirror of `Reviewer.choose` and `Level.permits` |
| `stats.py` | bootstrap engine (`bootstrap`, `paired_bootstrap`) with IID (paired), clustered (sessions → configurations) and hierarchical (seeds × scenarios, crossed) designs; one-sided percentile and basic bounds; percentile and re-centred p-values for "difference > margin", "difference < margin" and non-inferiority; seed-level paired t-interval with variance components; best-model selection inside the resample or on validation; `kendall_tau_b`; `kendall_exact_test`, the exact one-sided permutation p over all n! pairings with ties in either ranking (the H4 gate test, n ≤ `KENDALL_EXACT_MAX_N` = 20); `kendall_permutation_test`, a Monte Carlo variant for exploratory use only; `holm`; `h1_verdict` |
| `calibrate.py` | Task 1.9: temperature-scales every tier-1 run on validation (C-02 cross-fit for the reported Brier, D-16 `T_all` for P-07), writes `calibrated.json` and calibrated val predictions (below); `apply_T_all` for P-07 |
| `h4.py` | H4's Gate-1 statistic and verdict (below); library only, no CLI |
| `gate1.py` | H2's statistic and the Gate-1 decision, Holm over {H2, H4} (below); library only, no CLI |
| `analysis_run.py` | P-07a, Task 1.10: the Stage-1 analysis run, one write-once record (below) |
| `gate.py` | `LabelgenGate(binary=None, timeout=60.0)` and `gate_check(answer, snapshot_path, binary=None, task=, candidate=, require=, transcript=, redact=)` → `GateResult(passed, violations)`, by calling `labelgen gate -snapshot <path>` with the matching flags (answer JSON on stdin, `{"passed": bool, "violations": [...]}` on stdout, exit 0 either way). Raises `GateUnavailable` when the binary or its `gate` subcommand is missing, `GateError` when the gate exits non-zero for another reason or prints something else. `FakeGate` is for tests |
| `name_cells.py` | metric-name cells and the mixed-name-cell file, from the training split only (`--name-cells`) |
| `audit.py`, `audit_rubric.md` | the gate-gaming audit (below): `sample`, `score`, `rubric`. The rubric is a DRAFT until approved |
| `SCHEMA.md` | dataset, tier-2 task, tool-call, gate-answer, prediction, items-out and summary schemas |
| `test_metrics.py` | metrics, stats, H1 verdict, gate wrapper, harness (including the real-set guard), strata and the labelgen fixture |
| `test_calibrate.py` | `calibrate.py`: synthetic runs only; consistency with `train/classical.py` (skipped without scikit-learn) |
| `test_h4.py`, `test_audit.py`, `test_gate1.py` | `h4.py`; `audit.py`; `gate1.py` |
| `test_analysis_run.py` | `analysis_run.py`: a synthetic study end to end and every guard |
| `test_labelgen_integration.py` | builds labelgen (into a temporary directory) and runs the real gate on passing and failing answers, the tool server, and the tier-2 tasks end to end through the harness; skipped without Go |
| `testdata/labelgen/` | real labelgen records and snapshots for the integration tests |

## Definitions

- **Option mass** is di-agent's `Verdict.OptionMass`: the share of the model's first-token probability on the option letters, summed before normalisation. For an undirected candidate it is the minimum over the action and orientation questions. Give either raw letter probabilities (`p_confirm/p_reject/p_defer` with no `option_mass`, plus `orientation_mass` if undirected), or `Verdict.Actions` together with `option_mass`. `option_mass: 0` means the backend answers over the options by construction, and no check applies. A mass below `MIN_OPTION_MASS = 0.5` makes the item a wrong answer.
- **P(causal)** = P(confirm) / (P(confirm) + P(reject)). If both are 0 the value is undefined: the item is wrong for the forced choice and enters calibration at 0.5. An item below `MIN_OPTION_MASS` is scored the same way, the plan's rule ("An item below `MinOptionMass` gets P(causal) = 0.5"): the harness row's `p_causal`, which Brier, ECE and `calibrate.py` use, is 0.5 for it (`harness.scored_p_causal`), and the renormalised value is kept as `p_causal_raw`. **Summaries written before eval commit 5337cd3 used the renormalised value** for such items (their Brier and ECE differ from a re-score for any run with low-mass items); `pilot/report.py` reads `p_causal_raw` so it still reproduces the frozen pilot figures (tested against the pre-5337cd3 harness). `decision_share` = (P(confirm)+P(reject)) / total is reported. Classical models give `p_causal` directly.
- **Macro-F1** is the mean of the two class F1s. It is undefined (NaN, written as `null` in the summary) when the truth holds a single class.
- **Forced choice:** confirm iff P(causal) ≥ 0.5. The truth is positive iff the candidate is causal; an undirected candidate takes the higher-precedence label of its two orders. An undirected confirm asserts the order running from the orientation argmax. di-agent's `argmax` sorts keys, and the first strict maximum wins. The confirm is correct iff that ordered pair is causal. An argmax of `unclear`, or no orientation at all, makes the confirm wrong. Classical models have no orientation of their own. They can pass a deterministic `orientation` (the chosen end id as a string, e.g. from a separate classifier). Without one, every undirected confirm they make is scored wrong (`n_undirected_confirm_without_orientation`). A wrong item goes in the confusion cell opposite its truth.
- **ECE:** 15 equal-mass bins whose edges are value quantiles, and ties are never split.
  - Sort the N values s₁ ≤ … ≤ s_N. The edges are e_k = s_⌈kN/15⌉, k = 1..14.
  - Bin b holds the items with e_{b−1} < p ≤ e_b. An item equal to an edge goes to the lower bin, so items sharing a value always share a bin.
  - The bins depend only on the multiset of values, so permuting the input never changes ECE. With distinct values the bin sizes differ by at most 1. Ties make bins unequal, and coinciding edges leave empty bins, which are dropped (all values equal gives one bin).
  - ECE = Σ (n_b/N)·|ȳ_b − p̄_b|.
- **Calibration (H1).** H1's calibration criterion is ΔBrier = Brier(GBT) − Brier(LLM) of P(causal) after temperature scaling, computed on the real H1 population with each model's predictions rescaled by its one temperature fitted on all of its validation predictions (D-16). The 2-fold scenario-disjoint cross-fit gives the reported validation Brier only. Bias-corrected ECE is secondary. The functions below are library calls in `metrics.py`; the harness summary reports the raw `ece_15_equal_mass` and `brier` only, unscaled and not bias-corrected.
  - **What is fitted on what.** These functions transform whatever arrays they are given. The pre-registration says the scaling is fitted "on validation", so callers must pass validation predictions to `crossfit_temperature`. **Decided (D-16):** one temperature per trained model, i.e. per (configuration, seed) run, and every tier-1 model is scaled, classical ones (GBT) included, as the plan's "temperature-scale every tier-1 model on val" requires. That temperature is `fit_temperature` refitted on **all** of the run's validation predictions, and `apply_temperature` applies it to the run's test and real predictions. The validation Brier is reported on the 2-fold scenario-disjoint cross-fit (`crossfit_temperature`), so no validation item is rescaled by a temperature fitted on its own scenario. T₀, T₁ and their mean are not used for test or real predictions. No separate helper exists: the decided step is `fit_temperature` on validation followed by `apply_temperature`.
  - `fit_temperature(p, y)`: the T > 0 minimising the log-loss of sigmoid(logit(p)/T), bounded search over log T ∈ [−5, 5]. p is clipped to [`P_CLIP`, 1 − `P_CLIP`], `P_CLIP` = 1e-6, a fixed analysis constant: exact 0/1 probabilities enter as logit ∓13.8. It raises `ValueError` rather than return a meaningless T when y holds one class, when every p is 0.5, or when the optimum is within 1e-3 (log T) of either bound (the fold is one-class or perfectly separated in effect). `apply_temperature(p, T)` rescales; it refuses p that is not a non-empty 1-D sequence of finite values in [0, 1], like the fits.
  - `crossfit_temperature(p, y, scenario)`: scenarios are sorted by id and alternate between folds 0 and 1 (`scenario_folds`, the pilot's rule), so all items of a scenario share a fold and the folds are balanced; fewer than two scenarios raise `ValueError`, and so does a fold `fit_temperature` refuses (the message names the fold). T₀ is fitted on fold 0 and applied to fold 1, T₁ the other way round; every item is rescaled by a temperature fitted without its own fold. Returns `q`, `fold` and `temperatures`.
  - `ece_bias_corrected(p, y, cluster, n_boot=2000, seed=0)`: pass scenario ids as `cluster`. E = ECE; E*_b is the ECE of a cluster-bootstrap resample (clusters drawn uniformly with replacement, bins recomputed); bias = mean(E*) − E; reported value = E − bias = 2E − mean(E*), not clipped. Deterministic given `seed`.
- **Tier-2 review decision:** the gated answer's `suggested_action`, with its `from` for an undirected confirm (a directed confirm runs from the candidate's `from`), scored under the correct-outcome table: a confirm is correct iff the pair it asserts is causal, a reject iff the candidate is not causal, a defer (or a missing or unknown action) never. The p-fields are optional for tier 2 and only reported (`brier`, `n_with_probabilities`); they decide nothing, so the decision scored is the one whose citations the gate checked.
- **Grounded-correct (tier 2):** the gate passed **and** the decision is correct. For Explain: the gate passed **and** |answer − truth| ≤ tolerance (exact equality for non-numeric answers). `tier2_review` and `tier2_explain` are reported apart; `tier2_pooled` weighs them by the fixed `TIER2_POOL_WEIGHTS` (½, ½), so it does not move with the task mix. Which figure is the H2 endpoint is a pre-registration decision.
- **Majority baseline (tier 2):** what a constant answer would score per task type: for review, the best of a constant reject, confirm from the `from` end and confirm from the `to` end (`majority_baseline.by_decision`); for Explain, per template the share of its most common answer (numbers to three decimals) and their item-weighted mean. A constant policy cannot pass the gate, so this is the floor a model's decision or answer accuracy has to clear, not a grounded-correct rate.
- **Utility:** +1 correct, −1 wrong, −0.3 defer/undecided, from `metrics.OUTCOME_TABLE`. A confirm is judged on the ordered pair it asserts. Under `--level`, an action the level does not permit counts as undecided.
- **Escalation rate:** the share of ladder candidates with `tier_reached = 2`.

## The gate: what it checks and what it cannot

The tier-2 reasoner has no validator of its own (`autonomy.Chat` keeps its analysis as
free text for the decision model). The gate is the Explain layer's deterministic
citation validator, `explain.Validate`, applied to the citations a tier-2 answer
carries, against the map rebuilt from the review moment's snapshot (the same rebuilt
map `labelgen tools` serves), plus the rules below. Answer forms are in `SCHEMA.md`.

The validator checks, per citation: that the id exists as its kind (property in the
state model; edge, proposition, construct, peer); for an edge, which relationship is
meant — by label, and by `from`/`to` whenever the label is shared (every discovered
relationship is labelled `discovered`, every association `association`), which the
citation must then give; a property's `value` and `confidence`, an edge's `ema_weight`,
`established`, `effective`, `confidence` and `n_observations`, and a proposition's
`effective`, each within 1e-3 of the map (absolute) — a cited 0 included, an omitted
field not; that a retired relationship is cited with `deprecated: true` and a retired
property not at all (as current state); that every `Pn` named in the analysis (review)
or answer text (Explain) is cited; and a proposal's shape.

The harness calls `labelgen gate` with the task's form (`-task`), the review's candidate
(`-candidate`), the task's `gate_require` (`-require`, `-require-edge`), the episode's
transcript (`-transcript`, `--require-transcript`, default on) and `-redact`, which adds:

- **grounded:** at least one property or edge citation that states a number; a citation
  that names an element and states nothing can be wrong only about its existence;
- **required:** both ends of a review's candidate, and the element an Explain question
  asks about, cited with their value (an edge with its ends and a number); the
  validator then checks the number, so a required element passes only when the answer
  states what the map holds;
- **form:** a review answer's `suggested_action` is confirm, reject or defer and it has
  no `answer`/`value`; an Explain answer has a `value` and no `analysis`,
  `suggested_action` or `from` (so the proposition rule reads the text it should);
- **decision:** an undirected confirm's `from` is one of the candidate's ends, a directed
  confirm's is its `from` or empty — and the harness scores this decision, not separate
  probability fields;
- **tool use:** every cited element and every number cited for it appears in a response
  of the episode's tool calls, which the gate replays against the snapshot itself (a
  recorded response that differs is refused). A review rendering shows both ends'
  values, so without this rule an answer copied from the prompt passes every other
  rule having called nothing. A prediction without a `transcript` is an episode that
  called nothing. The gate compares cited numbers with tool responses within
  max(1e-3, 1e-3·|x|) (observation counts exactly); the validator's own 1e-3 absolute
  against the map is unchanged and also applies;
- no event citations (the validator only parses their timestamp).

**Violations must never be fed back to a model** being trained or evaluated, redacted or
not: they name what is wrong and can hand it the answer. The harness never writes them
to its outputs; `-redact` (default here) keeps the map's values out of them for logs.

It cannot check: numbers in the free text (only structured citations); whether the
citations support the action beyond the required ends; and whether the action,
orientation or Explain value is right — the harness scores those against the labels and
`explain_truth`.

## Calibration pass (`calibrate.py`)

Task 1.9, "Temperature-scale every tier-1 model on val; report before/after ECE". One batch pass over the tier-1
runs, after training:

```sh
python ladder-study/eval/calibrate.py --val <split>/tier1/val.jsonl \
    --run results/stage1/classical/lr-evidence-raw-seed0 --run results/stage1/prompting/<run> ... \
    [--runs-file runs.txt] --out results/stage1/calibration --results results/stage1/calibrated.json
```

- **Inputs, bound by content.** Each run directory holds `predictions.jsonl`, `manifest.json` and `summary.json`.
  The manifest must be a finished tier-1 validation run (no analysis run, no test/held-out/real dataset); the
  predictions' sha256 must equal its `config.predictions_sha256`; the summary's sha256 must equal its
  `harness_summary.sha256`, and the summary must have scored those predictions on the manifest's datasets with
  `allow_heldout: false`; the given val file's sha256 must be one of the manifest's datasets. Paths are not compared,
  so a run directory copied from CSC binds. Every prediction is tier 1 with the manifest's model, technique and seed,
  one per val item. Val records pass `train/classical.py`'s guards (training families, no real records, not tier-0
  settled, not composition, tier-1 review). A test, held-out or real path is refused before it is opened.
- **Raw runs only.** A technique naming `temperature`, `platt` or `calibrat`, a `config.calibration` that does not
  start with `none`, or a manifest without `config.calibration` is refused: a raw run says so explicitly
  (`classical-raw`: `{"method": "none (raw model probabilities)", ...}`; `train/prompting.py`: `"none: raw letter
  probabilities; ..."`). Give `classical-raw`, not `classical-temperature`, so nothing is scaled twice.
- **Per run** (one row per run; seeds are not pooled): the harness scores the source predictions in memory and its
  rows' `p_causal` (an item below `MIN_OPTION_MASS`, or undefined, at 0.5: the plan's rule, `harness.scored_p_causal`)
  and `y_true` are calibrated, so the before-Brier is the source summary's Brier (bit for bit with predictions in
  val order, as the runners write them); `crossfit_temperature` → T₀, T₁ and q; `T_all = fit_temperature`.
  Before (p) and after (q): Brier, ECE (15 equal-mass bins) and `ece_bias_corrected` (scenario clusters, 2000
  resamples, seed 0). Items are taken in val-file order, the order `train/classical.py` fits in, so for a classical
  raw run T₀, T₁ and `T_all` equal the ones it recorded bit for bit (tested).
- **Calibrated predictions** (`<out>/<run_id>-calibrated/`, technique `<technique>-temperature`): q mapped back so the
  harness re-scores it. For an item the harness scores as valid, with s = p_confirm + p_reject: `p_confirm' = q·s`,
  `p_reject' = s − p_confirm'` (a 1-ulp shortfall at the `MIN_OPTION_MASS` boundary is closed by nudging `p_reject'`
  up, so the harness's valid/low-mass flags never change); `p_defer`, `option_mass`, `orientation_mass` and
  `orientation` are kept, so the option mass and `decision_share` do not change and the harness's P(causal) is q
  (checked to 1e-12 before writing). An item below `MIN_OPTION_MASS` or undefined keeps its letters (the harness
  scores it at 0.5 = q, still wrong). A classical record gets `p_causal' = q`. Every mapped record keeps the original
  letters as `p_confirm_raw`/`p_reject_raw` (`p_causal_raw` for a classical record) and carries the marker
  `calibrated` (`{"method": "crossfit", "T": <the other fold's T>, "fold", "source_run_id", "source_technique"}`).
  Each run has a harness `summary.json` (val only) bound with `track.bind_summary` to its own manifest (source
  manifest id and sha256, temperatures, folds, metrics).
- **Never for the ladder or H5.** Rescaling the letters keeps P(causal) and the forced choice but changes di-agent's
  action (`metrics.choose`: the argmax over confirm/reject/defer and the 0.85/0.95/0.7 thresholds). Calibrated records
  (calibrate.py's files and `apply_T_all` output) are for the tier-1 P(causal) metrics only. The harness refuses a
  ladder record carrying `calibrated`, and so does `pilot/report.py`'s tier-1 ladder; the ladder takes raw verdicts.
- **`calibrated.json`** (`--results`, default `<out>/calibrated.json`; the plan's file is
  `results/stage1/calibrated.json`; an existing file is refused): one row per run (model_id, technique, seed, source
  manifest id + sha256, predictions sha256, T₀, T₁, `T_all`, folds, n, `n_below_min_mass`, before, after). It and the
  calibrated predictions are byte-identical across invocations on the same inputs.
- **Test and real predictions are never read here.** P-07 calls `apply_T_all(records, T_all, undirected)` inside its
  analysis run: P(causal) as the harness scores it (low mass → 0.5), `apply_temperature(·, T_all)`, the same mapping
  back, marker `{"method": "T_all", "T": T_all, ...}`. `undirected` (item_id → the dataset record's flag) is
  required. It refuses already-calibrated, tier-2 and ladder records (`ValueError`) and real records not verified by
  `harness.guard_real_predictions` (`HeldOutError`).
- **All or nothing**: everything is computed before `--out` is created. An existing `--out` or `--results`, a run
  listed twice (same directory, run id, or model/technique/seed), or a degenerate calibration fold (the message
  names the run) is refused with exit 2 and nothing written. A failure while writing removes `--out` and any parent
  directory of `--results` the invocation created.

## Record schemas

The record schemas are in [`SCHEMA.md`](SCHEMA.md): dataset record, prediction record and items-out record. labelgen's record is canonical. Predictions join on the dataset `id` (`<scenario key>/<candidate_id>`; `candidate_id` alone is not unique). Orientation keys are the record's `from`/`to` property ids. The dataset `seed` is the scenario seed (`scenario_seed` in items-out), kept apart from the prediction's model `seed`. `scenario` is the scenario unit for the hierarchical bootstrap. A record is tier-0 settled iff `tier0.settled`. `gen/split.py` makes the train/val/test files from a labelgen output directory.

`testdata/labelgen/` is 28 tier-1 and 3 tier-0 records copied from real labelgen output of the realistic-name generator (training families only: the first scenarios of churn, confounded, lagged and linear at seeds 1000+ in `semantic-map/go/cmd/labelgen/testdata/scenarios`, seven tier-1 records per family taken round-robin over strata; including undirected pairs causal one way, candidate ids repeated across scenarios and seven strata), with their snapshots (re-exported in the current format, with the `ontology` block the tool server and the gate read). The records gained `h1_stratum` (2026-11-30), taken from a fresh export of the same scenarios, which reproduced every other field unchanged. `TestLabelgenFixture` runs `harness.evaluate` on them; `test_labelgen_integration.py` runs the real gate, the tool server and the tier-2 tasks on them.

**Strata.** Every summary group reports its metrics per `h1_stratum` — the structural stratum labelgen writes from the candidate's ids alone (end kinds; same vs cross resource; `identity` for free/idle accounting pairs), identical for simulated and real records, flagged `single_class` where the evaluated items hold one class — and per descriptive `stratum` (mechanism- and label-defined; SCHEMA.md gives both definitions). `--reweight '<json>'` adds overall metrics reweighted to a target `h1_stratum` mix (`--reweight-by stratum` for the descriptive one) next to the generated mix's, so a different case mix (say on the real testbed) does not masquerade as a ranking change. `--name-cells` (`name_cells.py --split train --split-report <split.json> --train <training split> [--min-minority N] --out <file>`: training data only, every record's scenario checked against `gen/split.py`'s assignment) marks each item `name_cell_mixed` — its metric-name pair occurs with both classes in training (the less frequent with at least N records, default 1) — and reports the mixed-name-cell subset, where names alone cannot decide.

## Gate-gaming audit (`audit.py`)

The pre-registered secondary analysis (prereg D15): n = 100 tier-2 answers per named arm, blinded to arm, flagged against the written rubric `audit_rubric.md`, and grounded-correct recomputed with flagged items as fails, reported next to H2. The gate and the reward are unchanged. The kit reads scored rows, re-scores the drawn predictions with `harness.score_item`, and reads a rater's flags.

```sh
ladder-study/.venv/bin/python ladder-study/eval/audit.py sample \
  --arms rl=results/rl.items.jsonl distill=results/distill.items.jsonl \
  --predictions rl=runs/rl.jsonl distill=runs/distill.jsonl \
  --dataset ladder-study/data/split/tier2/test.jsonl --seeds 0 1 2 --seed <seed> [--n 100] \
  --out-dir audit/rater/ --key-out audit/key.json --gate-bin labelgen [--snapshots <dir>] \
  [--no-require-transcript] [--no-redact] --allow-heldout [--real-candidates ladder-study/data/real/candidates.jsonl]
ladder-study/.venv/bin/python ladder-study/eval/audit.py score --key audit/key.json \
  --blinded audit/rater/blinded.jsonl --flags audit/rater/flags.jsonl --out audit/result.json --allow-heldout
ladder-study/.venv/bin/python ladder-study/eval/audit.py rubric      # criteria ids, sha256, draft or not
```

- **The rater gets only** `--out-dir` (`blinded.jsonl`, `flags.template.jsonl`) and the rubric. `key.json` unblinds and is written to `--key-out`. `sample` refuses a key path inside `--out-dir`, an existing key file, and a non-empty `--out-dir`. It writes all three files to temporary files first and renames them only when every write has succeeded, so a failed run leaves nothing that blocks a rerun.
- **Arms:** each arm is one system: the harness's `--items-out` rows of one `(model_id, technique)`, that run's predictions (the answer and its `transcript`), and the tier-2 dataset (the `rendering` or `question`). The caller names the arms; the kit does not decide which is RL or distillation. Two arms may not share a `(model_id, technique)` or an input file (by resolved path or sha256). An arm file holding a row that is not tier 2 (`kind` other than `tier2` or `explain`) is refused, and so is an arm with fewer than n rows.
- **Population and draw:** the population is every tier-2 row of the model seeds named by `--seeds`. Seeds are integers, compared type-strictly (a `true` or `1.0` row seed is not seed 1). A row of any other seed is refused, and so is a named seed with no rows in an arm. The draw is uniform without replacement over (item, model seed) rows, so with several seeds an item can be drawn once per seed. The rows are sorted by `(item_id, model_id, technique, seed)` and `random.Random(seed)` draws n per arm, arms in name order, so the draw is reproducible from the pre-registered `--seed`. The presentation order and the blind ids come from `secrets`, so the seed, arm names and row counts do not reveal which arm an id belongs to. `blinded.jsonl` is sorted by blind id.
- **Binding:** every drawn prediction is re-scored with `harness.score_item`. The fields `action`, `end`, `outcome`, `correct` and `grounded_correct` for a review, or `template`, `answer_key`, `correct` and `grounded_correct` for Explain, must equal the scored row. A mismatch is refused, because the flags must judge the answer whose grounded-correct they change.
  - **With `--gate-bin`:** the pinned gate is rerun on each item and `gate_passed` must match too. This binds the citations and transcript the rater sees. Pass the settings the rows were scored with, mirroring the harness's flags and defaults: `--snapshots`, `--no-require-transcript`, `--no-redact`. They are recorded in the key's `rescore_settings`, and a mismatch message names them as a possible cause. `--allow-heldout` requires `--gate-bin`.
  - **Without `--gate-bin` (dev use on synthetic data):** the row's recorded gate result is reused, so only the decision fields are bound. The key's `rescored_with` then reads "decision fields only (gate result not re-checked; citations not bound)".
- **`blinded.jsonl`:**
  - **Fields:** `blind_id`, `task`, `template` (Explain), `question`, `candidate` (review: `from`, `to`, `undirected`) and `gate_require`. The answer gives `analysis`, `suggested_action`, `from`, `answer`, `value` and `citations`, each citation reduced to `kind`, `id`, `from`, `to` and `value`. The transcript gives each call's `tool`, `args` and `response`.
  - **Canonical serialisation:** `args` and `response` are re-serialised as canonical JSON (sorted keys, no spaces; non-JSON text as is), so neither arm's serialiser leaves a trace. JSON text with a repeated key is shown raw rather than collapsed, and counted (`n_duplicate_key_text`).
  - **Transcripts:** a transcript entry that is not an object with `tool` and `response` is refused. A transcript given as a file path passes the held-out path guard.
  - **Redaction:** item ids (exact case) and model or technique names of at least 4 characters (any case) are replaced by `[redacted]`, but only as whole tokens: a match may not be preceded or followed by `[A-Za-z0-9_]`, so `c1` leaves `c12` alone and `node` leaves `nodes`. It applies to every rater-visible free-text field (`analysis`, `answer`, raw text, tool-call `args`) and never to citation ids or values, the question or tool responses. The key stores the counts per field and item.
  - **Forbidden keys:** the kit-built levels of the record never carry an arm, model, technique, seed, run, item id, scenario, gate result, label, truth, correctness or reward key.
- **`key.json`:** blind id → arm, row key, redaction counts per field and duplicate-key count; seed, n, `seeds`, `allow_heldout`; each arm's `(model_id, technique)`, input paths and sha256; the rubric's path, sha256, criteria and draft state; the datasets' paths and sha256; `real_candidates` (path and sha256, or `null`); `blinded_sha256`; and `rescored_with` with `rescore_settings`.
- **Rubric:** the criteria ids are the lines of the one fenced block whose info string is `audit-criteria`. Everything else in the file is prose for the rater. The word "draft", in any case, in the first 10 lines marks a draft. `sample --allow-heldout` refuses a draft, because the key locks the rubric's sha256. `score` refuses a rubric whose sha256 or criteria differ from the key's.
- **`score`:** these refuse:
  - a `--blinded` file whose sha256 differs from the key's;
  - flags that are not exactly one line per sampled blind id, with every criterion a boolean, a string `note` and no other field;
  - a repeated JSON key in the flags or the key;
  - a malformed key;
  - an arm rows file whose sha256 changed;
  - an arm predictions file, a dataset file or the `real_candidates` file whose sha256 differs from the key's (a key without `datasets` or `real_candidates` is refused).

  The note never affects the score. Flags meet arms only here, through the key. Per arm (and per `by_kind`), the output gives the arm's `model_id` and `technique`, `n`, the count and share flagged per criterion and for any criterion, `grounded_correct_rate`, `grounded_correct_rate_flagged_as_fail` (any flag ⇒ not grounded-correct), their `difference`, and `n_grounded_correct_flagged`.
- **Real data:** `sample` reads real data only through the harness's guards. The dataset goes through `harness.load_dataset` with `--real-candidates`, so real tier-2 review tasks are verified through their frozen tier-1 parents (and real Explain items are refused, as in the harness). Every predictions file goes through `harness.guard_real_predictions` with the same `--allow-heldout` and `--real-candidates`, so a real prediction for an item outside the frozen candidates, or with a label that differs from them, is refused, and the re-scoring refuses a real prediction that skipped the guard. `--real-candidates` without `--allow-heldout` is refused before the file is read. The key records `real_candidates` as `{path, sha256}` (`null` when not given); the sha256 is of the bytes verified against `STUDY.lock` at the start of sampling, and the file is re-hashed before the key is written, so a candidates file that changed while the sample was drawn is refused and no key is written.
- **Held-out rule:** without `--allow-heldout`, the kit refuses real-set files and records (`harness.is_real_file`, the harness's real-record rule for rows and predictions, and `harness.load_dataset` for the dataset) and rows of a held-out family (the families only the test split holds). As an extra, path-based check, it also refuses an input file whose name has a `test` token (`test.jsonl`, `tier2-test.jsonl`, `test.items.jsonl`) or whose immediate parent directory is named exactly `test`. Other ancestors are not checked, so `unit-test/val.jsonl` passes. A sample drawn with `--allow-heldout` needs it again at `score`. With `--allow-heldout` the dataset still goes through the harness's real-set rule (**Real data** above), so a real dataset file other than the frozen `candidates.jsonl` needs `--real-candidates`.

## Interval and test options (chosen at pre-registration)

`stats.py` exposes these alternatives side by side. The plan fixes one of each before any Stage-1 result exists.

- **Percentile vs basic bounds.** A `BootstrapResult` has a two-sided percentile CI (`ci_low`/`ci_high`). It also has one-sided bounds at a chosen level that match the one-sided tests:
  - `lower_bound(level)` / `upper_bound(level)` are percentile bounds. `lower_bound(1−α) > m` iff the percentile `p_greater(m) ≤ α`.
  - `basic_lower_bound` / `basic_upper_bound` are pivotal bounds, `2·observed − quantile`. They match the re-centred p-values.
- **Percentile vs re-centred p-values.**
  - `method="percentile"` (default): the share of resamples on the null side of the margin, `(1 + #{samples ≤ m}) / (1 + B)` for "difference > m".
  - `method="recentred"`: the bootstrap distribution is shifted to sit on the margin (`samples − observed + m`) and compared with the observed value.
  - Both are available on `p_value_greater`, `p_value_less` and `noninferiority_p`, and on the `BootstrapResult` methods.
- **Crossed bootstrap vs seed-level t-interval.** The crossed seeds × scenarios bootstrap under-covers when between-seed variance dominates: 0.85 at 5 seeds, 0.73 at 3 in the review's simulation.
  - `seed_t_interval(metric, a, b, seeds)` computes the metric difference per seed, paired by seed, and gives a t-interval with df = n_seeds − 1. It also offers one-sided t-tests, `lower_bound`/`upper_bound`, and the variance components:
    - `between_seed_var`: the variance of the per-seed differences;
    - `within_seed_var`: the item-sampling variance of one seed's difference, from an IID item bootstrap within each seed;
    - `seed_component_var` = max(0, between − within).
  - The test suite checks that its coverage stays within [0.90, 0.99] at 3 and 5 seeds in a seed-dominated simulation.
- **NaN resamples.** `macro_f1` is NaN when `y_true` holds a single class. `bootstrap` drops NaN resamples and reports `n_nan_dropped`. It raises if more than `max_nan_fraction` (default 1%) are NaN.

## H1 verdict (intersection-union)

`h1_verdict(arms, latency_ratios, alpha=0.05, bounds="percentile")` applies the frozen H1 rule to every tier-1 LLM arm, with no selection step.

- `arms` maps each arm to `{"delta_f1": r, "delta_brier": r}`. Each `r` is a paired `BootstrapResult` against GBT, or an `(observed, samples)` pair. For the real set, build `r` with `paired_bootstrap` and the `ClusteredDesign` (sessions → configurations). Signs follow the rule: ΔF1 = F1(X) − F1(GBT) and ΔBrier = Brier(GBT) − Brier(X).
- `latency_ratios` is `{"rpi4": …, "jetson_8gb": …}`. Each value is LLM latency / GBT latency on that machine.
  - Pass either one float or a mapping `{arm: ratio}` whose keys equal the arms'. With a mapping, the condition uses the minimum over arms: GBT must be at least 100× faster than every arm.
  - Each ratio is a measured number with no interval, compared with 100 as it stands. It still counts as one of the 2K+1 Bonferroni tests.
- **Bound convention (D-15).** A "95% CI bound" means a bound of the two-sided interval: the holds bound is `upper_bound(1 − α/2)`, i.e. `upper_bound(0.975)`, the 97.5% quantile at α = 0.05; the refutation bound is `lower_bound(1 − α/(2(2K+1)))`, i.e. the α/(2(2K+1)) quantile. The argument of `upper_bound`/`lower_bound` is a confidence level, not the quantile. This follows `../realset/power.py`, where the plan's lower 95% CI bound is the 2.5% quantile (`lower_bound(0.975)`) and the Holm step at 0.01 is the 0.5% quantile. The real set's session count was sized on that reading.
- **Holds** needs all of these, as intersection-union tests at α with no correction:
  - for every arm, `upper_bound(1 − α/2)` (the 0.975 quantile at α = 0.05) of ΔF1 below 0.03 and of ΔBrier below 0.015;
  - both latency ratios at least 100.
- **Refuted** needs any one of these:
  - an arm's `lower_bound(1 − alpha_refute/2)` of ΔF1 above 0.03 or of ΔBrier above 0.015, where alpha_refute = α/(2K+1) (two-sided Bonferroni). With K = 3, alpha_refute = 0.05/7 and the bound is the 0.05/14 quantile;
  - a latency ratio below 100 on either machine.
- Otherwise the verdict is **inconclusive**.
- The result gives the bounds used, their levels (`holds_level`, `refute_level`), the matching one-sided p-values and which conditions failed or refuted, per arm and for latency. `bounds="basic"` switches to the pivotal bounds and re-centred p-values.

## H4 at Gate 1 (`h4.py`)

The frozen rule: Kendall τ-b between the seed-averaged scores of the same Stage-1 configurations on the simulated held-out set and on the real set, per tier, with the exact one-sided p of `stats.kendall_exact_test`. Inputs are harness items-out rows.

- `tier1_score(rows, metric="macro_f1", target=None)`: `metric` is `macro_f1` (higher is better) or `brier` (lower is better). **Decided (D-17):** H4 ranks tier 1 by `macro_f1`, the default; the Brier rank is secondary and descriptive only. With `target` (a `{h1_stratum: weight}` mix) every row weighs as `metrics.stratum_weights` says. `tier1_score_report` also returns that report (`shares`, `missing`, `excluded`). Rows need 0/1 `y_true` and `y_pred`, `p_causal` in [0, 1], and `h1_stratum` when reweighted.
- `tier2_score(rows)`: the mean of boolean `grounded_correct`, never reweighted.
- `seed_averaged({config: {seed: score}})`: the mean over seeds; refuses a configuration with no seeds and a None, NaN or infinite score.
- `h4_tier(sim, real, *, tier, target=None, metric="macro_f1")` → `H4TierResult`. `sim` and `real` map configuration → seed → rows. It refuses:
  - different configuration sets on the two sides, fewer than two configurations, or different seeds for one configuration;
  - tier 1 without `target`; tier 2 with one (`metric` is then ignored);
  - tier 1: a simulated run that lacks a target stratum of positive weight, and a real run whose `h1_stratum` set or shares (within `MIX_TOLERANCE` = 1e-6) differ from the target's positive strata, so `target` must be the real mix.

  Tier 1 reweights the simulated runs to `target` and scores the real runs unweighted with the same metric. The result holds `configs`, the seed-averaged `sim` and `real`, `tau`, the raw `p_value` and the full `exact` result; for tier 1 also `target`, the per-run `reweighting` reports and `excluded` (simulated strata weighed 0). `missing` is always empty in a returned result, because a missing stratum is refused. Scores keep the metric's orientation; τ-b is the same for Brier and negated Brier.
- `h4_tier_verdict(tau, p, alpha=0.05)`: `refuted` iff p ≥ α, else `holds` iff τ ≥ `TAU_THRESHOLD` = 0.6, else `partial`. Pass the Holm-adjusted p (`stats.holm` over H4's and H2's p-values at the gate), not the raw `p_value`.
- `h4_verdict(tier1, tier2)`: `holds` only if both tiers hold, `refuted` if either is refuted, `partial` otherwise.

Per-stratum τ is descriptive and not computed here.

## Gate 1: H2 and Holm with H4 (`gate1.py`)

The frozen rules, quoted in the module docstring: H2's table row ("RL − distillation grounded-correct rate, held-out simulated families | lower 95% CI bound > 0 | CI includes 0 or favours distillation"), the crossed seeds × scenarios bootstrap (10 000 resamples, percentile), §Multiplicity ("Gate 1 = {H2, H4}, Holm at α = 0.05; … H4: α/2 … p-values by inversion of the stated bootstrap intervals"), D-13, D-15 (two-sided bounds) and the scope rule ("H2's claim extends to the real testbed only if H4 holds for tier 2").

- `h2_test(rl_rows, distill_rows, *, distill_technique, heldout_sha256, rl_explain_rows=None, distill_explain_rows=None, audit=None, audit_arms=None, rl_technique="grpo", pairing="independent", analysis="primary", min_seeds=5, require_all_families=True, n_resamples=10_000, seed=BOOTSTRAP_SEED, alpha=0.05)` → `H2Result`. Inputs are harness items-out rows: `kind == "tier2"` rows of the RL arm and of one distillation arm. `heldout_sha256` is the sha256 of the held-out tier-2 file the rows were scored from (items-out rows carry no digest; P-07 takes it from the harness summary's `dataset_sha256`). That digest is a label the caller asserts; what binds the rows is `item_set_sha256`, the sha256 of the sorted `item_id`s the test used (both arms answer the same items), which `gate1` compares with the frozen file's.
  - `observed` = rate(RL) − rate(distillation) of `grounded_correct`, pooled over each arm's (item, seed) rows (every seed answers the same items, so this is the seed-averaged rate); `ci_low`/`ci_high` the two-sided (1 − α) percentile interval; `p_greater` the one-sided percentile p for "difference > 0", ties at 0 counted on the null side; `p_value` = min(1, 2 · `p_greater`), the inversion of the two-sided interval, which enters Holm.
  - **Pairing.** Scenarios are shared (the arms answer the same items) and drawn once per resample. Seeds are not paired (`ArmStratifiedDesign`: each arm's seeds drawn with replacement from its own seeds, independently): an RL seed is warm-started from the SFT checkpoint "of the same seed", a distillation seed is an independent run. A coupling through a shared seed number would most likely be positive and small; ignoring it then widens the interval. `pairing="matched"` (both arms keyed on the same seed ids in one `stats.HierarchicalDesign`, equal seed sets) is a sensitivity design.
  - **Confirmatory configuration.** Every setting is recorded. `confirmatory` is true only for the registered one, and `not_confirmatory_because` names each departure: `analysis` not `primary`; RL technique not `grpo`; `pairing` not `independent`; not exactly 5 seeds in an arm (Tasks 1.6/1.8 register "5 seeds"; submitting 5 of 7 trained seeds would be a selection step) or `min_seeds` < 5; `require_all_families=False` or a held-out family absent; α ≠ 0.05; resamples ≠ 10 000; a bootstrap seed other than `BOOTSTRAP_SEED` (the caller cannot pick one for a confirmatory result). `h2_test` accepts all of these for sensitivity and exploratory runs; `gate1` refuses them.
  - `digest` is the sha256 of every field (configuration, numbers, descriptive rates, `secondaries`, `audit`) and of the bootstrap samples' bytes. The descriptive fields are not recomputed by `gate1` (it has no rows); the digest is their only check. `to_dict()` / `H2Result.from_dict()` give a JSON-safe record that keeps the digest valid, so `gate1` can run in another process; `Gate1Result.to_dict()` likewise. A malformed record given to `from_dict` raises `Gate1Error`. H4 tier results have no dict form: `gate1` needs `h4.H4TierResult` instances (it compares the exact `Fraction`), so if P-07 computes H4 in another process it passes them by pickle or recomputes them with `h4.h4_tier`.
  - **Comparator.** `distill_technique` (`distill-answer` | `distill-reasoning`, `train/score_checkpoint.py`'s arm names) is required: the plan does not say which Task 1.6 arm H2 compares against. It must be fixed before the held-out rows are unblinded (open user decision, D-25). That rule is procedural: `gate1` receives the declared comparator from its caller, so P-07 records the declared comparator in its manifest before scoring the test set, and `gate1` refuses a result for another arm.
  - **Secondaries** (`secondaries`): per arm and per held-out family, `harness.summarise_tier2_review` (grounded-correct, gate-pass rate, decision accuracy, actions, majority baseline) plus `defer_rate`, `undecided_rate`, `constant_reject_accuracy`, and the per-family difference with its interval; with Explain rows, `harness.summarise_tier2_explain` per arm and family and the Explain difference (descriptive). With `audit` (an `audit.score` result) and `audit_arms={"rl": name, "distill": name}`: the audited sample's grounded-correct rate with flagged items as fails, overall and on review items, per arm and RL − distillation (`audit`). Explain rows are a descriptive secondary: they are checked to come from the review rows' seeds, but they are not bound to the frozen item set (no Explain item-set digest) nor checkpoint-matched per seed; the result digest covers their summaries.
  - **Refused** (`Gate1Error`, the message names the guard): an empty arm; a missing field; a kind other than `tier2` (or `explain` for the Explain rows); a technique other than the arm's; a family outside `saturation`/`twin` or a row with real-set keys; a non-integer model seed; non-bool `gate_passed`/`correct`/`grounded_correct`, or `grounded_correct` ≠ both; two checkpoints for one seed; one checkpoint under two seeds or in both arms (pseudo-replication: by the full `model_id`, and by the adapter hash when the id ends in P-09's `+<run_id>@<adapter sha12>` suffix, matched as `\+[^+@]+@([0-9a-f]{12})$`, so a `repo@revision` pin such as `org/rl-s0@main` is not an adapter hash); an item in two scenarios; a duplicate row; fewer than `min_seeds` seeds (at least 2); a seed missing items; arms on different items or scenarios; `matched` with unequal seed sets; a held-out family missing (unless `require_all_families=False`); Explain rows for one arm only or from other seeds than the review rows; mismatched audit arms or techniques, or an audit arm without a technique; a malformed `heldout_sha256`.
  - Not checked (rows do not carry it): equal training compute, and that the RL rows come from the SFT warm start rather than the exploratory GRPO-from-distillation arm (both are `grpo`). The run manifests carry both; P-07 checks them.
- `expected_item_set_sha256(records)`: the item-set digest `gate1` expects, from the frozen held-out tier-2 file's parsed review records (or their ids). It refuses a record outside the held-out families, a real record, a record that is not a tier-2 review task, an id not ending in `/review`, duplicates and an empty set. No file I/O.
- `gate1(h2_result, h4_results, *, distill_technique, expected_heldout_sha256, expected_item_set_sha256, h4_rule="d13")` → `Gate1Result`, at α = 0.05. `h4_results` = `{1: h4_tier(..., tier=1, target=...), 2: h4_tier(..., tier=2)}`.
  - **Refuses** an H2 result that is not the registered configuration (each departure named), that compares against another arm than the declared `distill_technique`, whose `heldout_sha256` is not `expected_heldout_sha256`, or whose `item_set_sha256` is not `expected_item_set_sha256`. The item-set check is what refuses a subset (a dropped scenario, an incomplete scoring) whatever label it carries. The `--hidden-exact-p 0` set (`sens-v1`) has the same scenario keys and seeds as the primary held-out set and overlaps it in item ids; its item set differs only because its candidate sets differ, so its digest differs as an empirical property of the generator. **P-07 asserts at freeze time that the primary and sensitivity expected item-set digests differ.** The digest binds ids, not content (labels are covered only by `heldout_sha256`). It remains procedural that the records given to `expected_item_set_sha256` are the frozen file's. It does not trust stored numbers: `p_greater`, `p_value`, `ci_low`, `ci_high` and `observed` are recomputed from the bootstrap samples, and `digest` is re-checked. This catches an edited field; no in-process check can stop a caller who rebuilds a consistent forgery. It also refuses H4 tier results not produced by the registered rule: tier 1 not ranked by `macro_f1` (D-17) or not reweighted (`target`), tier 2 not `grounded_correct_rate` or reweighted, no `exact` permutation result, p/τ that differ from it, or τ/p that do not follow from the result's own seed-averaged `sim`/`real` scores (recomputed with `stats.kendall_exact_test`, as `h4_tier` does).
  - H4's member of the Holm family is the intersection-union p, `max(p_tier1, p_tier2)`; `stats.holm([p_H2, p_H4])` gives `p_adjusted`.
  - **H2** is `holds` iff its Holm-adjusted p < α, else `refuted` (the table's conditions are complementary; §Multiplicity gives H2 no separate refutation α). Holm tests H2 at `alpha_effective` = α/2 when its p is the smaller (ties: H2 first), α when H4's null was rejected first (`2 p_H4 < α`), and not at all otherwise. With D-15, H2 therefore needs a one-sided p below α/4 (0.0125) at step 1, below α/2 at step 2. The result gives the matching bound, `lower_bound(1 − alpha_effective/2)` (the two-sided (1 − `alpha_effective`) interval's lower end, the `alpha_effective`/2 quantile), whether it agrees with the p call (they can differ only through the +1 in the p numerator; the p call decides), and `favours_distillation`, a descriptive flag (upper end of the unadjusted two-sided 95% interval < 0), not a refutation test.
  - H4's *null* enters Holm, not τ: H2 is promoted to α whenever H4's member p < α/2, even if H4's verdict is only `partial` (τ < 0.6). That is valid under closed testing.
  - **H4.** `h4_rule="d13"` (default): each tier through `h4.h4_tier_verdict(tau, raw p, α/2)` — Bonferroni over the two tier tests "whose failure would refute" (§Multiplicity, D-13). Holding at α/2 implies H4's Holm-adjusted p < α (`holm_holds`). `h4_rule="holm"`: each tier's `stats.holm([p_H2, p_tier])` p at α, the reading of `h4.py`'s docstring. **Overlap zone:** H2 rejected at Holm step 1, a tier's raw p in [α/2, α), τ ≥ 0.6. Holm's step 2 then holds H4 (the table's holds condition), and `d13` overrides that call and refutes the tier: it moves H4's holds threshold from α to α/2 per tier. Outside the zone the rules agree. Both verdicts are always reported (`h4_verdict_by_rule`, and `holm_holds` next to the `d13` verdict). The default is an open user decision (D-25).
  - `real_testbed_scope` is true iff H4's tier-2 verdict is `holds` under the rule used. `notes` carries D-24's caveat when the comparator is `distill-reasoning`.

## Analysis run (`analysis_run.py`)

Task 1.10 in two phases bound by one ledger (P-07a; plan text quoted in the module docstring and in the record's `plan`):

```sh
# phase 1: score every held-out file once and run every test (Gate 1 not final: audit pending)
ladder-study/.venv/bin/python ladder-study/eval/analysis_run.py score --manifest ladder-study/results/stage1/manifest.json \
  --study-lock ladder-study/STUDY.lock --inputs ladder-study/results/stage1/inputs.json --gate-bin <labelgen at di_agent_commit>
# audit.py sample with the manifest's config.audit draw seed and model seed (per H2 arm that seed's
# analysis-items/<config>.s<seed>.test_sim.items.jsonl and predictions, the frozen tier-2 file, --n 100, --allow-heldout,
# approved rubric), rating; then phase 2: re-derive the draw, recompute the score, recompute every test from
# phase 1's rows (nothing is re-scored), final record
ladder-study/.venv/bin/python ladder-study/eval/analysis_run.py audit --manifest ladder-study/results/stage1/manifest.json \
  --study-lock ladder-study/STUDY.lock --audit-key audit/key.json --blinded audit/rater/blinded.jsonl \
  --flags audit/rater/flags.jsonl [--audit-score audit/result.json] --gate-bin <the same labelgen>
```

- **Where.** Everything is in the study's one results directory `R` = `<STUDY.lock's directory>/results/stage1`, and the analysis manifest must sit under `R`: `R/analysis-ledger.jsonl`, `R/analysis-items/`, `analysis-phase1.json` + `report-phase1.md`, `analysis.json` + `report.md`; each write-once.
- **Score once, per study.** Before any held-out file is read, phase 1 creates `R/analysis-ledger.jsonl` with `O_EXCL`; once any phase 1 has started there, every further phase 1 is refused, whatever the manifest. Every attempt appends a start (input digests; a phase-2 start records the key, blinded, flags and score files' sha256) and an end (completed, or refused at step X after scoring N files, with the message; interrupts are recorded, a SIGKILL leaves a start without an end). Lines are hash-chained (`prev_sha256`). Phase 2 accepts only phase-1 start → completed followed by phase-2 attempts, cross-checks the phase-1 record's digest, inputs and items list against the ledger, re-hashes the items, asserts its recomputed non-audit results equal phase 1's, may be retried after a refusal and is refused once completed. Records hold the STUDY.lock sha256 and the ledger's sha256 at writing. This is **tamper-evident, not tamper-proof**: copying the whole study tree, or deleting the ledger, is not detected here; that residual risk is procedural (the ledger and records are committed with the study's private log). A mechanical failure after scoring burns the run; recovery is a logged deviation.
- **Why two phases.** `audit.py sample` draws from items-out rows of one `(model_id, technique)` plus that run's predictions, so it needs this run's scored rows. The draw seed, the audited model seed and the approved rubric's sha256 are fixed in the analysis manifest's `config.audit` before phase 1. Phase 2 checks the key against them and against phase 1 (arms named exactly `rl` and `distill`, since `audit.sample` draws arm by arm in name order; each arm = H2's arm at that model seed, phase 1's items file and scored predictions, the frozen tier-2 file, n = 100, `allow_heldout`, approved rubric, no real data), re-derives the draw with `audit.sample` (a different item set is refused), recomputes the score with `audit.score` from the key, blinded and flags files (a given score file must equal it) and uses it. Only phase 2 can produce a confirmatory Gate 1.
- **Manifest.** A `track` analysis-run manifest under `R`: `config.h2_comparator` (D-25(a)); `config.audit` `{draw_seed, model_seed, rubric_sha256}`; `selected_configs` = `{config_id: {technique, prompt_variant, base, runs: {seed: {run_id, manifest_sha256}}, exploratory?}}` (a list of ids is refused: it binds nothing); config ids match `[A-Za-z0-9_-]+` (they name files; put a dot such as `qwen3-1.7b` in a field, not in an id) ids differing only by case are refused, and seed keys are canonical integers; datasets = every held-out file read.
- **Inputs spec** (JSON; unknown or missing keys and wrong types refused): `h2_comparator`, `h2_arms` `{rl, distill}`, `gbt_config`, `h4_include_classical` (D-26, required, no default), `h4_rule` (optional, `d13`), `include_exploratory_arms` (optional, false), `d24_tier2_distill_reasoning` (`a` | `b`, required with a tier-2 distill-reasoning configuration, and it must match the runs' recorded `enable_thinking`/`confirmatory`), `datasets` (`test_sim` `{tier1, tier2, snapshots}`, `real` `{candidates, tier2, snapshots}`, `sensitivity` `{tier1, tier2, snapshots}`), `calibrated`, `name_cells` `{simulated, real|null}`, `h1_latency_results` (a Task 2.2 file from `deploy/tier1-latency/latency.py ratios`, `{"task": "2.2", "ratios_by_arm": {"rpi4": {config_id: ratio}, "jetson_8gb": {...}}, "confirmatory": bool, "analysis_manifest": {"sha256"}, ...}`, or null; refused, before the ledger, unless made against this analysis manifest, with a ratio for every tier-1 LLM configuration and a boolean `confirmatory`; the per-arm ratios go to `stats.h1_verdict`, and a non-confirmatory file is labelled so in the preliminary H1 view and the report), `configs`: `{id: {tier, model_class, runs: [{seed, run_dir, test_sim, real, sensitivity}]}}` with each split `{predictions, manifest}` (`sensitivity` may be null except for H2's arms, GBT and the validation-best tier-1 LLM, as pre-registered).
- **Validation file** (`VALIDATION_FILE_RULE`): a validation run's manifest may list more datasets than it scored (`train/classical.py` and `train/prompting.py` record train and val, `train/score_checkpoint.py` val only), so a run's validation file is the one listed dataset, re-hashed to its recorded digest, whose scorable population (tier 1: not tier-0-settled tier-1 review records; tier 2: every record) is exactly the `item_id`s of the run's own predictions file (bound to its summary), each answered once; a dataset answered only in part, or zero or several matching datasets, are refused. Every run of a tier must have the same validation file; no dataset of any run may be a frozen held-out file. `TRAIN_FILE_RULE`: the runs of a tier that record a train file (a dataset, or for a checkpoint run a training dataset in `config.lineage.datasets`, named `tier<t>/train.jsonl`) must record the same train-file digests.
- **Held-out generation manifests** (per predictions file; written by the runners' held-out mode, `train/heldout.py`, P-07b): a finished `track` analysis-run manifest whose datasets are exactly the split's frozen file, `config.predictions_sha256` = the file, the validation run's model_id, technique, seed (same type), tier, prompt_sha256 and student pin, `config.validation_run` = `{run_id, manifest_sha256}`, a boolean `config.confirmatory`, raw `config.calibration`, `config.analysis_manifest.sha256` and `selected_configs_file.sha256` equal to this analysis manifest's (generated under it); required on **both** sides and equal (missing refuses): model_id, technique, prompt_sha256, for an LLM the base and `chat_template.kwargs.enable_thinking`, for a tier-1 LLM `reading`, for a trained technique `adapter.sha256`; and the validation run's `variant`, `decoding`, `chat_template`, `checkpoint_id`, `student`, `letter_rule`, `renderer`, `prompt` where it records them (`HELDOUT_MANIFEST_FIELDS`). D-24 is checked on these too; D-19(ii) holds through the equal `reading`.
- **What it runs**: every file scored once from the hashed bytes (datasets through a temporary copy of exactly those bytes) with `harness.evaluate` (name cells passed; tier 1 also rescaled by its run's `T_all`; forced-choice metrics from raw rows, P(causal) metrics from rescaled ones; bias-corrected ECE per file, cluster = scenario or session; ECE/Brier of tier-2 runs that give probabilities); H2 + audit + Explain (`gate1.h2_test`); H4 per tier on the eligible configurations (`h4.h4_tier`; D-26 decides the classical ones; exploratory arms out unless flagged), the descriptive Brier rank; Gate 1 (`gate1.gate1`) with `gate1_status` (final, confirmatory, every reason: a run with `confirmatory` not true (every runner records it; a missing field counts as not true) — an injected or unpinned gate, D-24 `a`, audit pending); the sensitivity H2 (exploratory, never given to gate1) and GBT vs the validation-best tier-1 LLM on the sensitivity set; the preliminary H1 view on the **real** H1 population (`stats.h1_verdict`, clustered bootstrap sessions → configurations; latency only from a Task 2.2 file) and a simulated descriptive twin; best LLMs and techniques ranked on **validation** (prompt variants collapse into their technique), test scores shown but unused. Each file's harness summary is carried verbatim; `n_forced_choice_changed_by_T_all` is recorded and any non-zero count is noted in the report (no refusal: the plan says nothing).
- **Pins.** STUDY.lock keys (`LOCK_KEYS`, `SNAPSHOT_LOCK_KEYS`): `real_set_candidates_sha256`, `real_set_tier2_tasks_sha256`, `real_set_snapshots_sha256`, plus `sim_test_tier{1,2}_sha256`, `sens_test_tier{1,2}_sha256`, `sim_test_snapshots_sha256`, `sens_test_snapshots_sha256`, which STUDY.lock does not hold yet (a lock-only commit, a logged deviation). Snapshot sets are hashed by the freeze procedure's `find | sort | shasum | shasum` rule. The gate is `train/rollout.labelgen_info` + `require_pinned` (a clean build of `di_agent_commit`), its sha256 re-checked after scoring. Every input is re-hashed after scoring.
- **Refused** (`Refused`, exit 2, the message names the guard; every case has a test in `test_analysis_run.py`): see the list of guards in the module and the test names.
- **Not here (P-07):** figures (`results/stage1/figures/`) and real Explain items (the harness refuses them until it checks them against `real_set_tier2_tasks_sha256`; the real tier-2 file is hashed and only its review tasks are scored). Baselines appear only if selected as configurations.

## Best-model selection (H1, H3)

"Best LLM vs reference" contrasts must not pick the winner on the same data they then test it on.

- `best_vs_reference(metric, candidates, reference, design, select_metric=None, maximize=True)` redoes the argmax over the candidate models inside every resample. `selection_counts` says how often each model won. Use `select_metric` to pick on one metric and compare on another: H1's ΔECE picks the best LLM on macro-F1 and compares its ECE.
  - The maximum over resampled candidates is inflated (`bias` > 0). Read this result with the basic bounds or the re-centred p-values, which subtract that inflation. The percentile bounds would add it, and the test suite shows they give the most false positives.
  - At exact ties among the best models no bootstrap of a maximum is exact.
- `best_vs_reference_validated(metric, val_candidates, test_candidates, test_reference)` selects once on a separate validation set, fixes the model, and runs an ordinary paired bootstrap on test. Selection and evaluation use disjoint data.
- For H3, which takes two argmaxes (best tier-2 LLM, best tier-1 LLM), write a statistic that calls `select_best` for each and pass it to `bootstrap`. `TestBestModelSelection.test_h3_style_two_argmaxes` shows how.
