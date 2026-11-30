# eval — evaluation harness

Scores model predictions against `labelgen` dataset records. Every metric is the one pre-registered in the study plan (`small-models-review-ladder-plan.md`, sections *Labels*, *Primary metrics*, *Falsification thresholds*). The decision semantics follow `semantic-map/go/pkg/autonomy` (`autonomy.go`, `logprobs.go`).

```sh
python3 -m venv ladder-study/.venv
ladder-study/.venv/bin/pip install -r ladder-study/requirements.txt
ladder-study/.venv/bin/python -m unittest discover ladder-study/eval

ladder-study/.venv/bin/python ladder-study/eval/harness.py \
  --dataset ladder-study/data/split/tier1/val.jsonl \
  --predictions runs/gbt-seed0.jsonl \
  --out results/gbt-seed0.json [--items-out results/gbt-seed0.items.jsonl] \
  [--snapshots ladder-study/data/snapshots] [--gate-bin path/to/labelgen] [--level full] [--allow-heldout] \
  [--reweight '{"plain": 0.5, "shared_driver": 0.2, "hidden_exact": 0.1, ...}' | --reweight weights.json]
```

Metrics are reported per `(model_id, technique, seed)`, overall and per stratum. `--items-out` writes one scored row per item. Those rows are the input to the bootstraps in `stats.py`.

**Held-out rule.** Until pre-registration (plan Task 0.11) the harness refuses, with exit code 2, any dataset file with a path component starting with `real`, any record with `source: "real"`, and any evaluated item whose family is `saturation` or `twin`. `--allow-heldout` lifts the refusal. Pass it only after the freeze.

## Files

| File | Holds |
|---|---|
| `metrics.py` | P(causal) and option mass, forced choice with orientation, macro-F1, ECE (15 equal-mass bins), Brier, grounded-correct, Explain tolerance, the correct-outcome table as data, utility, escalation rate, a mirror of `Reviewer.choose` and `Level.permits` |
| `stats.py` | bootstrap engine with IID (paired), clustered (sessions → configurations) and hierarchical (seeds × scenarios, crossed) designs; one-sided percentile and basic bounds; percentile and re-centred p-values for "difference > margin", "difference < margin" and non-inferiority; seed-level paired t-interval with variance components; best-model selection inside the resample or on validation; Kendall τ-b with a one-sided permutation test; Holm |
| `gate.py` | `gate_check(answer, snapshot_path)` → `GateResult(passed, violations)` by calling `labelgen gate -snapshot <path>` (answer JSON on stdin, `{"passed": bool, "violations": [...]}` on stdout, exit 0 either way). Raises `GateUnavailable` until Task 0.8 builds the subcommand. `FakeGate` is for tests. |
| `harness.py` | join, score, aggregate, CLI |
| `SCHEMA.md` | dataset, prediction and items-out record schemas |
| `testdata/labelgen/` | real labelgen records and snapshots for the integration test |

## Definitions

- **Option mass** is di-agent's `Verdict.OptionMass`: the share of the model's first-token probability on the option letters, summed before normalisation. For an undirected candidate it is the minimum over the action and orientation questions. Give either raw letter probabilities (`p_confirm/p_reject/p_defer` with no `option_mass`, plus `orientation_mass` if undirected), or `Verdict.Actions` together with `option_mass`. `option_mass: 0` means the backend answers over the options by construction, and no check applies. A mass below `MIN_OPTION_MASS = 0.5` makes the item a wrong answer.
- **P(causal)** = P(confirm) / (P(confirm) + P(reject)). If both are 0 the value is undefined: the item is wrong for the forced choice and enters calibration at 0.5. `decision_share` = (P(confirm)+P(reject)) / total is reported. Classical models give `p_causal` directly.
- **Macro-F1** is the mean of the two class F1s. It is undefined (NaN, written as `null` in the summary) when the truth holds a single class.
- **Forced choice:** confirm iff P(causal) ≥ 0.5. The truth is positive iff the candidate is causal; an undirected candidate takes the higher-precedence label of its two orders. An undirected confirm asserts the order running from the orientation argmax. di-agent's `argmax` sorts keys, and the first strict maximum wins. The confirm is correct iff that ordered pair is causal. An argmax of `unclear`, or no orientation at all, makes the confirm wrong. Classical models have no orientation of their own. They can pass a deterministic `orientation` (the chosen end id as a string, e.g. from a separate classifier). Without one, every undirected confirm they make is scored wrong (`n_undirected_confirm_without_orientation`). A wrong item goes in the confusion cell opposite its truth.
- **ECE:** 15 equal-mass bins whose edges are value quantiles, and ties are never split.
  - Sort the N values s₁ ≤ … ≤ s_N. The edges are e_k = s_⌈kN/15⌉, k = 1..14.
  - Bin b holds the items with e_{b−1} < p ≤ e_b. An item equal to an edge goes to the lower bin, so items sharing a value always share a bin.
  - The bins depend only on the multiset of values, so permuting the input never changes ECE. With distinct values the bin sizes differ by at most 1. Ties make bins unequal, and coinciding edges leave empty bins, which are dropped (all values equal gives one bin).
  - ECE = Σ (n_b/N)·|ȳ_b − p̄_b|.
- **Grounded-correct (tier 2):** the gate passed **and** the forced choice is correct. For Explain: the gate passed **and** |answer − truth| ≤ tolerance (exact equality for non-numeric answers).
- **Utility:** +1 correct, −1 wrong, −0.3 defer/undecided, from `metrics.OUTCOME_TABLE`. A confirm is judged on the ordered pair it asserts. Under `--level`, an action the level does not permit counts as undecided.
- **Escalation rate:** the share of ladder candidates with `tier_reached = 2`.

## Record schemas

The record schemas are in [`SCHEMA.md`](SCHEMA.md): dataset record, prediction record and items-out record. labelgen's record is canonical. Predictions join on the dataset `id` (`<scenario key>/<candidate_id>`; `candidate_id` alone is not unique). Orientation keys are the record's `from`/`to` property ids. The dataset `seed` is the scenario seed (`scenario_seed` in items-out), kept apart from the prediction's model `seed`. `scenario` is the scenario unit for the hierarchical bootstrap. A record is tier-0 settled iff `tier0.settled`. `gen/split.py` makes the train/val/test files from a labelgen output directory.

`testdata/labelgen/` is 28 tier-1 and 3 tier-0 records copied from real labelgen output of the realistic-name generator (training families only: the first scenarios of churn, confounded, lagged and linear at seeds 1000+ in `semantic-map/go/cmd/labelgen/testdata/scenarios`, seven tier-1 records per family taken round-robin over strata; including undirected pairs causal one way, candidate ids repeated across scenarios and seven strata), with their snapshots. `TestLabelgenFixture` runs `harness.evaluate` on them.

**Strata.** Every summary group reports its metrics per `stratum` (the dataset record's; see SCHEMA.md for how labelgen derives it), and `--reweight '<json>'` adds overall metrics reweighted to a target stratum mix next to the generated mix's, so a different case mix (say on the real testbed) does not masquerade as a ranking change.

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

## Best-model selection (H1, H3)

"Best LLM vs reference" contrasts must not pick the winner on the same data they then test it on.

- `best_vs_reference(metric, candidates, reference, design, select_metric=None, maximize=True)` redoes the argmax over the candidate models inside every resample. `selection_counts` says how often each model won. Use `select_metric` to pick on one metric and compare on another: H1's ΔECE picks the best LLM on macro-F1 and compares its ECE.
  - The maximum over resampled candidates is inflated (`bias` > 0). Read this result with the basic bounds or the re-centred p-values, which subtract that inflation. The percentile bounds would add it, and the test suite shows they give the most false positives.
  - At exact ties among the best models no bootstrap of a maximum is exact.
- `best_vs_reference_validated(metric, val_candidates, test_candidates, test_reference)` selects once on a separate validation set, fixes the model, and runs an ordinary paired bootstrap on test. Selection and evaluation use disjoint data.
- For H3, which takes two argmaxes (best tier-2 LLM, best tier-1 LLM), write a statistic that calls `select_best` for each and pass it to `bootstrap`. `TestBestModelSelection.test_h3_style_two_argmaxes` shows how.
