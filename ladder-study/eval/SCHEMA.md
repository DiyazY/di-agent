# eval — record schemas

The harness reads two JSONL inputs and writes two outputs. labelgen's record
(`semantic-map/go/cmd/labelgen/export.go`, `Record`) is canonical: the harness reads it
as written and adds nothing to it.

## Dataset record (labelgen)

One line per candidate per review, in `<out>/tier1/<family>.jsonl` (candidates tier 0
left open) or `<out>/tier0/<family>.jsonl` (candidates the pinned rules settled), or
in the `train/val/test.jsonl` files `gen/split.py` writes from them.

| Field | Type | Harness use |
|---|---|---|
| `id` | string | **join key**, unique: `<scenario key>/<candidate_id>` |
| `candidate_id` | string | copied to items-out; **not unique**: the same pair recurs across scenarios |
| `scenario` | string | scenario key: the scenario unit of the hierarchical bootstrap, and of the split |
| `family` | string | held-out rule (`saturation`, `twin`); per-family counts |
| `seed` | int | the **scenario** seed. Items-out calls it `scenario_seed`, to keep it apart from the prediction's model `seed` |
| `review_at_seconds`, `cycle` | int | not used |
| `from`, `to` | string | the two property ids. For an undirected candidate, these are the keys of the prediction's `orientation` |
| `undirected` | bool | |
| `label` | string | truth for `from → to`: `composition`, `causal`, `confounded`, `spurious` (`unlabelled` is refused) |
| `label_reverse` | string | truth for `to → from`; present iff `undirected` |
| `stratum` | string | the kind of case (below): per-stratum metrics, `--reweight`. Ground truth like `label`: **never a model input**. Absent on older exports (reported under stratum `none`; `--reweight` then refuses) |
| `tier0` | object | `{settled: bool, rule, action, why}`; `action` ∈ {`confirm`, `associate`}. Settled → not a tier-1/tier-2 item; a ladder record must repeat `action` at tier 0 |
| `snapshot_id` | string | tier-2 gate: `<snapshots>/<snapshot_id>.json`, default `<dataset dir>/../snapshots` |
| `abs_r`, `n_observations`, `p_value`, `p_bar`, `kind`, `direction`, `caveats`, `persistent_windows`, `persistence_pairs`, `persistence_window_size`, `from_property`, `to_property`, `neighbours` | | evidence; model inputs, not used by the harness |
| `renderer`, `rendering` | string | the `text-v2` prompt text; not used by the harness |
| `source` | string, optional | `"real"` → refused before pre-registration (so is any path component starting with `real`); `"sim"` or absent → simulated |
| `domain_sha256`, other new fields | | tolerated, ignored |

Required: `id candidate_id scenario family seed from to undirected label tier0`, and
`label_reverse` when `undirected`. A missing field is a `DataError`.

### Strata

labelgen derives `stratum` (`scripted.StratumOf`) from the generator's `mechanism` tag
of each end (a node property's driver: `total`, `free_idle`, `pod_obvious`,
`pod_alternative`, `hidden_exact`, `hidden_other`, `undriven`; see
`gen/README.md`) and the candidate's label (undirected: the higher-precedence of the two
orders). The first rule that holds decides:

| # | Stratum | Rule |
|---|---|---|
| 1 | `pod_pod` | both ends are subject properties (pod → pod causation is not modelled: never causal) |
| 2 | `composition` | the label is composition |
| 3 | `identity` | a pod's metric and the node's `free_idle` property of that metric (an accounting identity, labelled causal) |
| 4 | `hidden_exact` | an end is hidden-driven and the pair is confounded (the hidden load runs the other end's schedule) |
| 4 | `hidden_other` | an end is hidden-driven and the pair is not confounded |
| 5 | `alternative_driver` | an end is driven by a pod channel other than its usual one |
| 6 | `shared_driver` | the pair is confounded (a shared schedule among pods, no hidden load) |
| 7 | `plain` | everything else |

A scenario without mechanism tags (hand-written) never yields `hidden_*` or
`alternative_driver`.

**Extensions not yet produced by labelgen** (tier-2 tasks, real set). Each one is
optional:

- `tier` (1 or 2, default 1);
- `task` (`review` or `explain`) with `explain_truth` and `explain_tolerance`;
- `session` and `config` (real set: the clustered-bootstrap keys).

## Prediction record

One line per item × model × seed.

```json
{"item_id": "<dataset id>", "model_id": "qwen3-1.7b", "seed": 0, "technique": "lora-sft",
 "tier": 1,
 "p_confirm": 0.6, "p_reject": 0.3, "p_defer": 0.1, "option_mass": 0.93,
 "p_causal": 0.71,
 "orientation": {"<from>": 0.7, "<to>": 0.2, "unclear": 0.1}, "orientation_mass": 0.9,
 "answer": {"...": "tier-2 payload given to the gate; Explain puts its value in answer.value"},
 "ladder_action": "confirm|associate|reject|defer|undecided", "ladder_from": "<from or to>", "tier_reached": 0,
 "latency_ms": 12.5, "peak_mem_mb": 812, "energy_j": 0.4}
```

- `item_id` = the dataset `id`. `(item_id, model_id, technique, seed)` must be unique.
  `seed` is the **model** seed (training or sampling), not the scenario seed.
- LLMs give `p_confirm/p_reject/p_defer`, either as raw letter probabilities or as
  `Verdict.Actions` together with `option_mass`. Classical models give `p_causal`.
- `orientation` covers undirected candidates. It is either a distribution keyed by the
  record's `from`/`to` ids plus `unclear`, or a plain string naming the chosen source end.
  The string form is a deterministic orientation, e.g. from a separate classifier next
  to a classical model. **Without `orientation`, every undirected confirm is scored
  wrong**, and the count is reported as `n_undirected_confirm_without_orientation`.
- `tier: 2` (or the dataset's `tier`) scores the item as a tier-2 review and requires
  `answer`.
- A record with `ladder_action` is scored as a whole-ladder record only.

## Items-out record (`--items-out`)

One scored row per prediction. This is the input to the `stats.py` bootstraps.

| Field | Meaning |
|---|---|
| `item_id`, `candidate_id`, `family`, `scenario`, `scenario_seed` | from the dataset record (`scenario_seed` = dataset `seed`) |
| `model_id`, `technique`, `seed` | from the prediction (`seed` = model seed) |
| `session`, `config` | real-set cluster keys (null on simulated data) |
| `label`, `undirected` | the candidate's label (undirected: higher precedence of the two orders) |
| `stratum` | the dataset record's `stratum` (null if it has none) |
| `kind` | `tier1`, `tier2`, `explain`, `ladder` |
| `p_causal`, `option_mass`, `decision_share`, `low_mass`, `defined` | tier 1/2 |
| `confirm`, `end`, `correct`, `y_true`, `y_pred`, `wrong_orientation`, `no_orientation` | forced choice (tier 1/2) |
| `gate_passed`, `grounded_correct` | tier 2 and explain |
| `action`, `tier_reached`, `outcome`, `utility` | ladder |

Bootstrap keys:

- simulated sets: `HierarchicalDesign(seed, scenario)`;
- real set: `ClusteredDesign(session, config)`;
- seed-level t-interval: `seed_t_interval(..., seeds=seed)`.

## Summary (`--out`)

Per `(model_id, technique, seed)` group, next to the overall blocks (`tier1`,
`tier2_review`, `tier2_explain`, `ladder`, `cost`):

- `strata`: `{stratum: {n, labels, tier1: {n, n_positive, macro_f1, accuracy, brier},
  ladder: {n, utility_mean}}}`, over the generated mix. Rows without a stratum are under
  `none`. A single-class stratum has `macro_f1` null.
- `reweighted` (only with `--reweight`): the overall tier-1 `macro_f1`, `accuracy`,
  `brier` and the ladder `utility_mean`, with each stratum's items weighted so the
  stratum gets its target share: an item of stratum s weighs share(s) / n_s, shares
  normalised over the target strata present. `shares` gives the shares used, `missing`
  the target strata with no items (their weight is spread over the rest), `excluded` the
  item strata the target gives no weight.

`--reweight` takes a JSON object `{stratum: weight}` (non-negative, at least one
positive), inline or as a file path; the top level echoes it as `reweight_target`.
