# eval — record schemas

The harness reads two JSONL inputs (and, for real data, the frozen `candidates.jsonl`)
and writes two outputs. labelgen's record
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
| `family` | string | held-out rule (`saturation`, `twin`; `real` marks a real record); per-family counts |
| `seed` | int | the **scenario** seed. Items-out calls it `scenario_seed`, to keep it apart from the prediction's model `seed` |
| `review_at_seconds`, `cycle` | int | not used |
| `from`, `to` | string | the two property ids. For an undirected candidate, these are the keys of the prediction's `orientation` |
| `undirected` | bool | |
| `label` | string | truth for `from → to`: `composition`, `causal`, `confounded`, `spurious` (`unlabelled` is refused) |
| `label_reverse` | string | truth for `to → from`; present iff `undirected` |
| `stratum` | string | the kind of case (below): descriptive per-stratum metrics, `--reweight-by stratum`. Ground truth like `label`: **never a model input**. Absent on older exports (reported under stratum `none`; `--reweight-by stratum` then refuses) |
| `h1_stratum` | string | the **structural** stratum (below): from the two property ids alone, label- and mechanism-blind, the same function for simulated and real records. Per-`h1_stratum` metrics, `--reweight` (default key). Not a model input (it is a function of `from`/`to`, which are). Absent on older exports (reported under `none`; `--reweight` then refuses) |
| `tier0` | object | `{settled: bool, rule, action, why}`; `action` ∈ {`confirm`, `associate`}. Settled → not a tier-1/tier-2 item; a ladder record must repeat `action` at tier 0 |
| `snapshot_id` | string | tier-2 gate: `<snapshots>/<snapshot_id>.json`, default `<dataset dir>/../snapshots` |
| `abs_r`, `n_observations`, `p_value`, `p_bar`, `kind`, `direction`, `caveats`, `persistent_windows`, `persistence_pairs`, `persistence_window_size`, `from_property`, `to_property`, `neighbours` | | evidence; model inputs, not used by the harness |
| `renderer`, `rendering` | string | the `text-v2` prompt text; not used by the harness |
| `source` | string, optional | `"real"` (any case) marks a real record, refused unless verified against the frozen candidates (README, *Held-out and real-set rule*); `"sim"` or absent → simulated |
| `domain_sha256`, other new fields | | tolerated, ignored |

Required: `id candidate_id scenario family seed from to undirected label tier0`, and
`label_reverse` when `undirected`. A missing field is a `DataError`.

### Structural strata (`h1_stratum`)

labelgen writes `h1_stratum` on every record, simulated (`labelgen export`) and real
(`labelgen export-live`), with `scripted.H1StratumOf`
(`semantic-map/go/internal/scripted/strata.go`); `ladder-study/realset/labels.py`
(`h1_stratum`, `metric_resource`) is its Python port, and both are held to the shared table
`semantic-map/go/internal/scripted/testdata/h1_strata.json`. It reads the ids only:

**End class.** A bare metric is the node's. `<metric>@<kind>:<id>` is a **workload** end
(`pod`) for kinds `pod`, `container`, `unit`; a **node-side** end for device kinds `disk`,
`net`, `cpu` (Netdata's per-disk, per-interface, per-core charts); another subject's
(`subject`) otherwise.

**Resource** of a metric name (`MetricResource`; the first match decides):

| Resource | Names |
|---|---|
| `io` | `*.iowait` (`system.cpu.iowait`, `cpu.cpu.iowait`: CPU idle with I/O pending), `block_io*`, `io_*`, `system.io.*`, `disk.*` |
| `cpu` | `cpu_*` (`cpu_utilization`, `cpu_idle_ratio`, `cpu_pressure_ratio`, `cpu_throttle_ratio`, `cpu_steal_ratio`, `cpu_contention_ratio`), `system.cpu.*`, `cpu.*` |
| `memory` | `memory_*`, `system.ram.*`, `mem.*` |
| `network` | `network_*`, `system.net.*`, `net.*` |
| `other` | anything else (`pod_startup_ms`, `scheduling_latency_ms`, `energy_joules`, hidden `ext_*`); `other` is never the same resource as anything, itself included |

**Stratum** (order of the ends does not matter; the first rule that holds decides):

| # | `h1_stratum` | Rule |
|---|---|---|
| 1 | `identity` | a workload's usage metric (`cpu_utilization`, `memory_utilization`) and a node-side free/idle metric of the same resource (`cpu_idle_ratio`, `system.cpu.idle`; `memory_available_ratio`, `system.ram.free`, `mem.available`): an accounting identity |
| 2 | `other` | an end of another subject kind |
| 3 | `pod_pod_same` / `pod_pod_cross` | both ends workloads; same / different resource |
| 4 | `pod_node_same` / `pod_node_cross` | one workload end, one node-side end; same / different resource |
| 5 | `node_node` | both ends node-side |

Composition pairs (a workload metric and the node metric of the same name) fall in
`pod_node_same`; tier 0 settles them, so they are not tier-1 items. A stratum may hold one
class in a given set (on the real set `pod_pod_cross` does by design); the harness flags
that (`single_class`) rather than reporting an undefined macro-F1 as a result.

### Descriptive strata (`stratum`)

labelgen derives `stratum` (`scripted.StratumOf`) from the generator's `mechanism` tag
of each end (a node property's driver: `total`, `free_idle`, `pod_obvious`,
`pod_alternative`, `hidden_exact`, `hidden_other`, `undriven`; see
`gen/README.md`) and the candidate's label (undirected: the higher-precedence of the two
orders). The first rule that holds decides:

| # | Stratum | Rule |
|---|---|---|
| 1 | `pod_pod_causal` / `pod_pod` | both ends are subject properties; causal (contention) / not causal |
| 2 | `composition` | the label is composition |
| 3 | `identity` | a pod's metric and the node's `free_idle` property of that metric (an accounting identity, labelled causal) |
| 4 | `hidden_exact` | an end is hidden-driven and the pair is confounded (the hidden load runs the other end's schedule) |
| 4 | `hidden_other` | an end is hidden-driven and the pair is not confounded |
| 5 | `alternative_driver` | an end is driven by a pod channel other than its usual one |
| 6 | `shared_driver` | the pair is confounded (a shared schedule among pods, no hidden load) |
| 7 | `plain` | everything else |

A scenario without mechanism tags (hand-written) never yields `hidden_*` or
`alternative_driver`.

**Extensions.** Each one is optional:

- `tier` (1 or 2, default 1) and `task` (`review` or `explain`, default `review`): written
  by `gen/tier2_tasks.py` (below);
- `explain_truth` and `explain_tolerance`, on `task: "explain"`;
- `gate_require` (tier 2): the elements the answer must cite with a number, passed to the
  gate (below);
- `session` and `config` (real set: the clustered-bootstrap keys), with `machine` and
  `label_basis`: written by `realset/labels.py` (`apply_labels`), which also sets `source`
  and `family` to `real`, `scenario` to the session and `id` to `<session>/<candidate_id>`.

## Tier-2 task record (`gen/tier2_tasks.py`)

`<out>/tier2/{train,val,test}.jsonl`, split as `gen/split.py` splits tier 1 (same input,
seed and validation fraction → every scenario in the same set; `saturation` and `twin`
in test only). Every record is `tier: 2` and carries the dataset-record fields above, so
the harness reads it unchanged.

**Review task** (`task: "review"`): one per labelled tier-1 record, the record itself
with

| Field | Meaning |
|---|---|
| `id` | `<tier-1 id>/review` |
| `tier1_id` | the tier-1 record's `id` |
| `registry` | `review`: the tools the model may call |
| `gate_require` | `[{"kind": "property", "id": <from>}, {"kind": "property", "id": <to>}]`: both ends, cited with their values |

This is `review_task(rec)`; a real review task is accepted only when it equals
`review_task` of its frozen tier-1 parent (README, *Held-out and real-set rule*).

The model's input is `rendering` (the reasoning model's prompt) and the tools of
`labelgen tools -snapshot <snapshots>/<snapshot_id>.json -registry review`. Its decision
is its gated `answer` (below): `suggested_action` confirm / reject / defer and, for an
undirected confirm, `from`. `p_confirm/p_reject/p_defer` and `orientation` are optional
for tier 2 and only reported.

**Explain question** (`task: "explain"`): at most one per template per review moment,
anchored to the first tier-1 record (by id) reviewed at that moment, whose
`candidate_id source scenario family seed review_at_seconds cycle from to undirected
label label_reverse stratum h1_stratum tier0 snapshot_id` it copies (the harness's join and
bootstrap keys; `label` is not what the question asks). Real Explain questions are refused
until `STUDY.lock` pins them (README, *Held-out and real-set rule*). The real tier-2 file
(`realset/tier2_real.py`, one file, no split) has the same records; a real Explain question
also copies its anchor's `session config machine label_basis`.

| Field | Meaning |
|---|---|
| `id` | `<snapshot_id>/explain/<template>` |
| `anchor_id` | the anchor record's `id` |
| `registry` | the tool registry that answers it: `explain`, or `review` for `neighbour_max_r` |
| `template` | below |
| `question` | the model's input, with the tools; names what it asks about, never the answer |
| `answer_type` | `number`, `integer` or `string` |
| `explain_truth` | computed from the snapshot, from the fields the tools print |
| `explain_tolerance` | absolute; numbers: 1e-3 (the validator's `Epsilon`), counts 0; strings are compared exactly |
| `gate_require` | what the answer must cite with a number: the asked property (`{"kind": "property", "id"}`), the asked relationship (`{"kind": "edge", "id": <label>, "from", "to"}`), both ends of the anchor candidate (`neighbour_max_r`), or nothing (`subject_count`, a count of the whole map) |

| Template | Asks | Truth from |
|---|---|---|
| `property_value` | the current value of an active property (one of the candidate's ends half the time) | `state.properties[].value` |
| `property_status` | the status of a non-retired property: a quiet (stale or unobservable) one at a moment that has one, an active one otherwise; balanced 50/50 active : quiet | `.status` |
| `relationship_sign` | `+` or `-` for a live relationship, any label (cited by label and ends): a negative one at a moment that has one, a positive one (an association when there is one) otherwise; balanced 50/50 | `relationships[].sign` (`get_edges` `direction`) |
| `relationship_strength` | the effective strength of a live relationship that has one, any label | `relationships[].effective` |
| `subject_count` | the subjects with at least one non-retired property | `state.counts.subjects` |
| `neighbour_max_r` | among the candidates touching either end of the anchor candidate (any status, not itself), the one with the highest \|r\|; skipped on a tie | `candidates[].MIScore` (`get_candidates` `abs_r`) |

Retired properties are not asked about: the validator refuses a citation of one as
current state, so a grounded answer could not pass. A relationship is named in the
question by its ends and label, which is how its citation names it.

**Balance.** For `relationship_sign` and `property_status`, items of the common class are
dropped (largest hash first) until no class holds more than half the template's items
on the batch; a template left with one class is dropped whole (`balance_dropped` in
`tier2.json`). The build then fails if any template with at least 10 items has a
majority answer above 60% (numbers compared to three decimals); `tier2.json` carries
the table (`answer_balance`: n, distinct answers, entropy, majority share).

**Mix.** `--cap TRAIN,VAL,TEST` (the plan: `5000,250,750`) caps each split, review :
Explain in `--ratio` (default `1:1`): reviews in hash order, Explain questions
round-robin over (template, answer class). When one kind is short the other is cut to
keep the ratio, so a short split is under its cap; `tier2.json`'s `mix` records per split
the cap, ratio, wanted, available and taken counts.

## Tool calls (`labelgen tools`)

```sh
labelgen tools -snapshot <snapshots>/<snapshot_id>.json [-registry review|explain]
labelgen tools -schemas [-registry review|explain]     # the tools a replayed model is offered
```

One request per stdin line, one answer per stdout line, in order (each answer is
flushed before the next request is read). `-transcript <file>` also appends every
answered request to `<file>` as `{"tool", "args": "<arguments text>", "registry",
"response": "<the answer line>"}`: the episode's transcript, which the harness passes to
the gate as the prediction's `transcript` (the records as a list, or the file's path).

```json
{"tool": "get_property", "args": {"property": "cpu_utilization@pod:etl-ac"}}
{"tool": "get_property", "args": "{\"property\": \"cpu_utilization@pod:etl-ac\"}"}
{"tool": "explain_property", "args": {"property": "io_pressure_ratio"}, "registry": "explain"}
```

`args` is the arguments object or, as an OpenAI tool call carries it, the arguments text
as a JSON string; `registry` overrides `-registry` (default `review`). The answer line is
the content the live loop would put in the tool message, byte for byte: the tool's JSON
result, or the loop's error object (`{"error": ...}` from the review loop, `{"error": ...,
"hint": ...}` from the Explain loop) for a bad argument, an unknown property or a made-up
tool. A line that is not a request gets `{"error": "labelgen tools: ..."}`.

| Registry | Tools |
|---|---|
| `review` | `get_property`, `get_state`, `get_candidates` (`autonomy.DefaultTools`) |
| `explain` | `get_edges`, `get_peers`, `get_state`, `explain_property`, `get_graph`; `get_cost`, `get_recommend` and `get_history` answer `{"error": "<tool> is not served from a snapshot: <why>"}` |

No answer carries the snapshot's `family`, `scenario`, `seed` or `snapshot_id`.

## Gate answer (`labelgen gate`)

```sh
labelgen gate -snapshot <path> [-task review|explain] [-candidate <candidate_id>] \
    [-require <property>]... [-require-edge '<from>|<to>|<label>']... \
    [-transcript <episode.jsonl>] [-redact]          # one answer on stdin
```

prints `{"passed": bool, "violations": [...]}`, exiting 0 either way (non-zero: a fault
in the call, such as a candidate the snapshot does not have).

```json
{"analysis": "...", "suggested_action": "confirm|reject|defer", "from": "<end>", "citations": [...]}
{"answer": "...", "value": 0.6003, "citations": [...]}
```

The first is a review answer (`autonomy`'s reasoning answer plus citations): its
`suggested_action` and `from` are the decision the harness scores. The second is an
Explain answer, whose `value` the harness compares with `explain_truth`. A citation is
`explain.Citation`: `{"kind": "property", "id": ..., "value": ..., "confidence": ...}`,
`{"kind": "edge", "id": "<label>", "from": ..., "to": ..., "effective": ...,
"established": ..., "ema_weight": ..., "confidence": ..., "n_observations": ...,
"deprecated": bool}`, `{"kind": "proposition" | "construct" | "peer", "id": ...}`. An
edge whose label more than one relationship carries must give `from` and `to` (an
association's in either order). A present `value`, `confidence`, `established` or
`effective` is checked, 0 included.

The rules (`semantic-map/go/cmd/labelgen/gate.go`; the harness turns all of them on for
tier 2):

| Rule | Flag | Fails when |
|---|---|---|
| validator | always | a cited element does not exist, a cited number differs from the map by more than 1e-3, a shared edge label is cited without its ends, a retired element is cited as current, an uncited `Pn` is named |
| grounded | always | no property or edge citation states a number |
| events | always | an event citation is given (never looked up) |
| form | `-task` (inferred when absent; both forms' fields at once fail) | review: `suggested_action` missing or not confirm/reject/defer, or an `answer`/`value` field; Explain: no `value`, or an `analysis`/`suggested_action`/`from` field |
| required | `-require`, `-require-edge`, `-candidate` (both ends) | a required property is not cited with its value, or a required relationship not with its ends (or alone, if its label is unique) and a number |
| decision | `-candidate` | an undirected confirm's `from` is not one of the candidate's ends; a directed confirm's is neither its `from` nor empty |
| tool use | `-transcript` | a citation, or a number cited for it, appears in no response of the episode (replayed by the gate; numbers within max(1e-3, 1e-3·\|x\|), counts exactly); a recorded response differs from the replay |

`-redact` keeps the map's values out of the violations. Violations must never be shown
to a model being trained or evaluated.

## Prediction record

One line per item × model × seed.

```json
{"item_id": "<dataset id>", "model_id": "qwen3-1.7b", "seed": 0, "technique": "lora-sft",
 "tier": 1,
 "p_confirm": 0.6, "p_reject": 0.3, "p_defer": 0.1, "option_mass": 0.93,
 "p_causal": 0.71,
 "orientation": {"<from>": 0.7, "<to>": 0.2, "unclear": 0.1}, "orientation_mass": 0.9,
 "answer": {"...": "tier-2 payload given to the gate; a review's decision, an Explain question's value"},
 "transcript": [{"tool": "get_property", "args": "{\"property\": \"...\"}", "registry": "review", "response": "..."}],
 "ladder_action": "confirm|associate|reject|defer|undecided", "ladder_from": "<from or to>", "tier_reached": 0,
 "latency_ms": 12.5, "peak_mem_mb": 812, "energy_j": 0.4}
```

- `item_id` = the dataset `id`. `(item_id, model_id, technique, seed)` must be unique.
  `seed` is the **model** seed (training or sampling), not the scenario seed.
  `item_id`, `model_id` and `seed` are required.
- On a verified real record, a `tier` that differs from the record's (default 1) is
  refused: the record decides how it is scored.
- A real prediction (README, *Held-out and real-set rule*) needs `--real-candidates`; its
  `item_id` must be a frozen id or `<frozen id>/review`, and a `label`/`label_reverse` it
  carries must equal the frozen candidate's.
- LLMs give `p_confirm/p_reject/p_defer`, either as raw letter probabilities or as
  `Verdict.Actions` together with `option_mass`. Classical models give `p_causal`.
- `orientation` covers undirected candidates. It is either a distribution keyed by the
  record's `from`/`to` ids plus `unclear`, or a plain string naming the chosen source end.
  The string form is a deterministic orientation, e.g. from a separate classifier next
  to a classical model. **Without `orientation`, every undirected confirm is scored
  wrong**, and the count is reported as `n_undirected_confirm_without_orientation`.
- `tier: 2` (or the dataset's `tier`) scores the item as a tier-2 review and requires
  `answer`. The decision is the answer's `suggested_action` (and `from` for an
  undirected confirm), scored under the correct-outcome table: a confirm is correct iff
  the pair it asserts is causal, a reject iff the candidate is not causal, a defer or a
  missing or unknown action never. The p-fields are optional there (reported as
  `brier`).
- `transcript` (tier 2): the episode's tool calls, as `labelgen tools -transcript` writes
  them (a list of the records, or a path to the file). With `--require-transcript`
  (default) a tier-2 prediction without one is gated as an episode that called nothing,
  so every citation fails.
- A record with `ladder_action` is scored as a whole-ladder record only.
- `calibrated` (object), with `p_confirm_raw`/`p_reject_raw` (or `p_causal_raw`): written by `eval/calibrate.py`
  on temperature-scaled records (`map_q`, `apply_T_all`): `{"method": "crossfit" | "T_all", "T", ...}`. Such a
  record is scored as tier 1 (its P(causal) is the scaled one) but a ladder record carrying it is refused: the
  rescaled letters change di-agent's action (`metrics.choose`), so the ladder and H5 take raw verdicts only.

## Items-out record (`--items-out`)

One scored row per prediction. This is the input to the `stats.py` bootstraps.

| Field | Meaning |
|---|---|
| `item_id`, `candidate_id`, `family`, `scenario`, `scenario_seed` | from the dataset record (`scenario_seed` = dataset `seed`) |
| `model_id`, `technique`, `seed` | from the prediction (`seed` = model seed) |
| `session`, `config` | real-set cluster keys (null on simulated data) |
| `label`, `undirected` | the candidate's label (undirected: higher precedence of the two orders) |
| `stratum`, `h1_stratum` | the dataset record's (null if it has none) |
| `name_cell` | the item's metric-name cell (`name_cells.name_cell`: end names `metric@kind` or the node metric, `a -> b` directed, sorted `a <-> b` undirected) |
| `name_cell_mixed`, `name_cell_seen` | with `--name-cells`: whether the training split holds the cell with both classes, and at all; null without |
| `kind` | `tier1`, `tier2`, `explain`, `ladder` |
| `p_causal`, `p_causal_raw`, `option_mass`, `decision_share`, `low_mass`, `defined` | tier 1/2. `p_causal` is the value scored (Brier, ECE, calibration): the plan's rule "An item below `MinOptionMass` gets P(causal) = 0.5" — 0.5 when `low_mass` or not `defined`, else the renormalised P(causal). `p_causal_raw` is the renormalised value itself |
| `confirm`, `end`, `correct`, `y_true`, `y_pred`, `wrong_orientation`, `no_orientation` | forced choice (tier 1); tier 2 has `confirm`, `end`, `correct`, `y_true`, `y_pred` from the answer's decision |
| `action`, `outcome`, `constant_correct` | tier 2: the answer's action (`undecided` if missing or unknown), its outcome, and whether each constant decision (`reject`, `confirm_from`, `confirm_to`) would have been correct |
| `template`, `answer_key` | explain: the template and the truth as the majority baseline compares it |
| `gate_passed`, `grounded_correct` | tier 2 and explain |
| `action`, `tier_reached`, `outcome`, `utility` | ladder |

Bootstrap keys:

- simulated sets: `HierarchicalDesign(seed, scenario)`;
- real set: `ClusteredDesign(session, config)`;
- seed-level t-interval: `seed_t_interval(..., seeds=seed)`.

## Summary (`--out`)

Top level:

| Field | Meaning |
|---|---|
| `min_option_mass`, `thresholds`, `level` | `MIN_OPTION_MASS`, `DEFAULT_THRESHOLDS`, `--level` |
| `allow_heldout`, `require_transcript`, `redact` | the flags the run used |
| `reweight_target`, `reweight_by` | with `--reweight` |
| `name_cells` | with `--name-cells`: `{n_mixed_in_training, n_cells_in_training}` |
| `dataset`, `predictions` | the paths as given |
| `dataset_resolved`, `dataset_sha256` | resolved dataset paths, and `{resolved path: sha256}` of the bytes scored |
| `predictions_resolved`, `predictions_sha256` | the same for the predictions file |
| `groups` | one block per `(model_id, technique, seed)` |

The path and hash fields are written by the CLI only (not by `evaluate`); `track/track.py`
refuses a summary without them.

Each group has `model_id`, `technique`, `seed`, `n`, `families`, `n_scenarios`, and the
blocks below that apply:

- `tier1`: `n`, `n_positive`, `macro_f1`, `ece_15_equal_mass`, `brier`, `accuracy`,
  `n_low_option_mass`, `n_undefined`, `n_wrong_orientation`,
  `n_undirected_confirm_without_orientation`, `mean_option_mass`, `mean_decision_share`
  (raw probabilities: no temperature scaling, no ECE bias correction; an item below `MinOptionMass` or with an
  undefined P(causal) enters Brier and ECE at 0.5, the plan's rule);
- `ladder`: `n`, `level`, `utility_mean`, `utility_total`, `escalation_rate`, `outcomes`,
  `actions`;
- `cost`: `median_latency_ms`, `peak_mem_mb`, `median_energy_j` (null when no prediction
  gives them);
- `tier2_review`: `n`, `grounded_correct_rate`, `gate_pass_rate`, `decision_accuracy`,
  `actions`, `majority_baseline` (`accuracy`, the best constant `decision`, and
  `by_decision`), `n_with_probabilities` (and `brier`, `n_low_option_mass` when any; `brier` follows the same rule
  as tier 1: an item below `MinOptionMass` or with an undefined P(causal) enters it at 0.5);
- `tier2_explain`: `n`, `grounded_correct_rate`, `gate_pass_rate`, `answer_accuracy`,
  `majority_baseline.accuracy` (a constant answer per template), and `by_template`
  with each template's rates and majority baseline;
- `tier2_pooled` (when both are present): the two grounded-correct rates weighted by the
  fixed `weights` (`TIER2_POOL_WEIGHTS`, ½ each), whatever the mix;
- `h1_strata`: `{h1_stratum: {n, labels, tier1: {n, n_positive, single_class, macro_f1,
  accuracy, brier}, ladder: {n, utility_mean}}}`, over the generated mix: the structural
  strata H1 is reported on. `single_class` is true when the stratum's evaluated tier-1
  items are all of one class (its `macro_f1` is then null and it cannot test H1). Rows
  without an `h1_stratum` are under `none`.
- `strata`: the same per descriptive `stratum` (label- and mechanism-defined, so several
  are single-class by construction). Rows without a stratum are under `none`.
- `name_cells` (only with `--name-cells`): `{n_unseen_in_training, mixed: {tier-1 block},
  unmixed: {tier-1 block}}` — tier-1 metrics on the items whose metric-name cell holds both
  classes in the training split (where names alone cannot decide) and on the rest.
- `reweighted` (only with `--reweight`): the overall tier-1 `macro_f1`, `accuracy`,
  `brier` and the ladder `utility_mean`, with each stratum's items weighted so the
  stratum gets its target share: an item of stratum s weighs share(s) / n_s, shares
  normalised over the target strata present. `shares` gives the shares used, `missing`
  the target strata with no items (their weight is spread over the rest), `excluded` the
  item strata the target gives no weight.

`--reweight` takes a JSON object `{stratum: weight}` (non-negative, at least one
positive), inline or as a file path, keyed by `h1_stratum` (default) or, with
`--reweight-by stratum`, by the descriptive stratum; the top level echoes it as
`reweight_target` with `reweight_by`, and each `reweighted` block names its key in `by`.

`--name-cells` takes the file `name_cells.py --split train --split-report <split.json> --train <training split>... [--min-minority N] --out <file>`
writes: every name cell of the training split's tier-1 records with its counts, and the
`mixed` list (cells whose less frequent class holds at least `min_minority` records, default
1). It is computed from training data only (`name_cells.py` refuses held-out families, real
records and any record whose scenario `gen/split.py`'s assignment, recomputed from the split
report, does not put in train); the top level echoes `name_cells: {n_mixed_in_training,
n_cells_in_training}`.
