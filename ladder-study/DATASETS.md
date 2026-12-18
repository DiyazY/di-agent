# Dataset card: simulated review-ladder datasets

**Status:** Draft — published with the study at the end (user decision).

## 1. What the datasets are

These are the simulated datasets for the small-models study of di-agent's review ladder (`ladder-study/README.md`).
Each record is a candidate relationship that the Semantic Map's proposer raised in a synthetic scenario, together with
the evidence the reviewer sees, and the label is known by construction. There are two datasets:

| Dataset | Contents | Use |
|---|---|---|
| `sim-v1` | all seven scenario families; tier-0, tier-1 and tier-2 sets for train, val and test | the study's simulated sets |
| `sens-v1` | the two held-out families only, regenerated without hard-case enrichment (`--hidden-exact-p 0`); test only | the exploratory generator-sensitivity analysis |

**Generator.** `ladder-study/gen/families.py` writes the scenarios. It uses one parameterised template per family and
the Python standard library only, and the same `(family, seed)` always gives the same file. The scenario format is
`semantic-map/go/internal/scripted/scenario.go`. `families.py` writes no labels. `labelgen`
(`semantic-map/go/cmd/labelgen`) runs each scenario through the map, records every candidate at every review moment,
and labels it from the scenario's coupling graph (`scripted.Labels`). `gen/split.py` then splits the labelgen output,
and `gen/tier2_tasks.py` builds the tier-2 tasks from it. `gen/README.md` describes the generator in full.

**Pinned versions.**

| Item | Value | Source |
|---|---|---|
| Study pin | tag `ladder-study-v1`, commit `34027faaf7778205779d8dc819f4661140346ae2` | `STUDY.lock` (`di_agent_commit`) |
| Checkout used for the build | `c854214174c32142503835286f9aad10a989400c` (a descendant of the pin; `ladder-study/gen/` and `semantic-map/domain_spec.json` are identical to the pin's) | the build's `BUILD.txt`, published with the data |
| `labelgen` binary | built from `34027fa`, SHA-256 `6549cc1a6c7f4ac0581e71bf94a2bf754d06082d01b49241e00e4b11d2838455` | `BUILD.txt` |
| Domain spec | `semantic-map/domain_spec.json`, SHA-256 `0e2030e88b111a481198f8ba8c57331069451a39f04791902de89b2e45b8c6f3` | `labelgen/summary.json` (`domain.sha256`) |
| Tier-0 rules, renderer | `composition`, `persistent-correlation`; renderer `text` (`text-v2`) | `STUDY.lock` |

**Rebuilding.** The build recipe, with its commands, is in `ladder-study/README.md` (*Building the simulated datasets*).
It uses the generator defaults with no generation flags, seed 0, 360 scenarios per family, and `labelgen` built from
`di_agent_commit`. The build is deterministic. An independent rebuild gave byte-identical tier-0, tier-1 and tier-2
files and an identical snapshot set. The JSON reports record absolute paths (`source` in `split.json` and `tier2.json`, `domain.path` in
`labelgen/summary.json`), so they match only for the same directories or once those fields are removed
(`ladder-study/README.md`). `sens-v1` uses the same recipe with
`families.py --family saturation` and `--family twin`, `--count 360 --seed 0 --hidden-exact-p 0`. It therefore has the
same scenario seeds as `sim-v1`'s held-out scenarios. The datasets are generated and are not committed:
`ladder-study/.gitignore` ignores `data/`, the generated-output directory, so this card lives beside it as
`ladder-study/DATASETS.md`.

## 2. Families, splits and records

| Family | Shape (summary; `gen/README.md` *Families*) | Role |
|---|---|---|
| `linear` | catalogue couplings, near-linear logistics, 1–2 pods per channel | train / val |
| `confounded` | adds cross-metric shared drivers (one schedule across metrics) | train / val |
| `decoupled` | most derived properties on hidden load, near a pod's period; fast noise pods; heavy on spurious pairs | train / val |
| `churn` | pods depart, return, arrive late, leave for good | train / val |
| `lagged` | derived properties lag their signal by 1–2 ticks | train / val |
| `saturation` | steep logistics (the only non-linear couplings) | **held out: test only** |
| `twin` | the same metric on 2–3 pods running one schedule (the only same-metric shared driver) | **held out: test only** |

The held-out families are structurally new. No training family has steep couplings or same-metric shared drivers, and
`test_training_shared_drivers_are_cross_metric` checks the second point.

**Split** (`gen/split.py`, seed 0, `--val-fraction` 0.05).
- test holds the held-out families only.
- train and val hold the other five families. The split is **by scenario**: all of one scenario's tier-0, tier-1 and
  tier-2 records go to the same set.
- val is about 5% of each training family's scenarios before the cap, chosen as those with the smallest
  `sha256("<seed>:<scenario>")`. The cap then trims whole scenarios, so after it `churn` has 11 val scenarios and
  the other training families 18 each.
- `tier2_tasks.py` recomputes the same assignment, so each tier-2 task lands in the set that holds its scenario.
- `split.py` refuses real records (`source: "real"`, or a path component that starts with `real`).

**A record** is one candidate at one review moment. The `id` is `<scenario>/<candidate_id>`, and the same pair can recur
across scenarios. A record carries the two property ids (`from`, `to`), `undirected`, the label (and `label_reverse`
for an undirected candidate), the two strata, the tier-0 outcome, the evidence fields the model reads (`abs_r`,
`p_value`, persistence, neighbours and others), the `text-v2` `rendering`, and a `snapshot_id` for the map snapshot
that the tier-2 tools read. The field list is in `eval/SCHEMA.md` (*Dataset record*). Records are copied verbatim from
labelgen. Records that come out `unlabelled` are excluded and counted; none came out unlabelled in either dataset.

## 3. Sizes

**Targets.** The plan's sizes are tier-1 train 20 000, val 1 000 and test 2 000 (after tier-0 exclusion), and tier-2
train 5 000, val 250 and test 750. The tier-2 sets are built with
`tier2_tasks.py --cap 5000,250,750 --ratio 3:1,1:1,2:1`. The tier-1 sizes are treated as **caps**.
`split.py --cap` trims a split that is over its target by dropping whole scenarios (largest hash first), so a split
can fall short by less than one scenario's records. Exact counts could only be reached by splitting a scenario across
sets. The generation is deliberately larger than the targets (360 scenarios per family, 2 520 in all), so that every
split reaches its target before the cap trims it.

**Generated** (`labelgen/summary.json`, 360 scenarios per family):

| Family | tier 0 | tier 1 | tier-1 labels causal / confounded / spurious |
|---|---|---|---|
| `churn` | 761 | 3 993 | 1 179 / 1 577 / 1 237 |
| `confounded` | 535 | 5 310 | 831 / 2 899 / 1 580 |
| `decoupled` | 499 | 4 145 | 651 / 1 975 / 1 519 |
| `lagged` | 536 | 4 922 | 703 / 2 049 / 2 170 |
| `linear` | 569 | 5 043 | 904 / 2 452 / 1 687 |
| `saturation` | 466 | 3 430 | 626 / 1 521 / 1 283 |
| `twin` | 1 034 | 6 434 | 1 545 / 3 040 / 1 849 |

**`sim-v1` realised** (`split/split.json`, `tier2/tier2.json`):

| Split | scenarios | tier 0 (settled) | tier 1 | shortfall | tier-1 causal / confounded / spurious | tier 2 review : Explain |
|---|---|---|---|---|---|---|
| train | 1 520 | 2 456 | 19 986 | 14 | 6 060 / 9 309 / 4 617 | 3 750 : 1 250 |
| val | 83 | 128 | 988 | 12 | 311 / 524 / 153 | 125 : 125 |
| test | 134 | 283 | 1 989 | 11 | 649 / 996 / 344 | 500 : 250 |

The cap dropped whole scenarios: train 187, val 7, test 585. The tier-2 sets are exactly at their caps
(`mix.*.short` is false). Tier-1 per split and family:

| Split | family | scenarios | tier 1 | causal / confounded / spurious |
|---|---|---|---|---|
| train | `churn` | 306 | 3 408 | 1 513 / 1 334 / 561 |
| train | `confounded` | 306 | 4 562 | 1 251 / 2 486 / 825 |
| train | `decoupled` | 303 | 3 538 | 988 / 1 692 / 858 |
| train | `lagged` | 298 | 4 123 | 1 022 / 1 707 / 1 394 |
| train | `linear` | 307 | 4 355 | 1 286 / 2 090 / 979 |
| val | `churn` | 11 | 136 | 55 / 61 / 20 |
| val | `confounded` | 18 | 224 | 65 / 127 / 32 |
| val | `decoupled` | 18 | 200 | 63 / 92 / 45 |
| val | `lagged` | 18 | 178 | 50 / 98 / 30 |
| val | `linear` | 18 | 250 | 78 / 146 / 26 |
| test | `saturation` | 56 | 566 | 191 / 284 / 91 |
| test | `twin` | 78 | 1 423 | 458 / 712 / 253 |

Tier-2 review-task labels: train 1 203 / 1 705 / 842, val 40 / 70 / 15 and test 186 / 229 / 85 (causal / confounded /
spurious).

**`sens-v1` realised** (test only; `sens-v1` `split/split.json`, `tier2/tier2.json`, `labelgen/summary.json`):

| | scenarios | tier 0 | tier 1 | shortfall | causal / confounded / spurious | tier 2 review : Explain |
|---|---|---|---|---|---|---|
| generated, `saturation` | 360 | 433 | 3 230 | | 648 / 1 229 / 1 353 | |
| generated, `twin` | 360 | 1 012 | 5 788 | | 1 742 / 2 251 / 1 795 | |
| test (capped) | 145 | 297 | 1 986 | 14 | 763 / 865 / 358 | 500 : 250 |
| — `saturation` | 60 | | 594 | | 213 / 261 / 120 | 164 : 92 |
| — `twin` | 85 | | 1 392 | | 550 / 604 / 238 | 336 : 158 |

The cap dropped 573 scenarios. The tier-2 review labels are 230 / 161 / 109. As the recipe requires, the train and
val splits are empty.

## 4. Labels

The full definitions are in `eval/SCHEMA.md`. In summary:

- **Tier 0.** Candidates that the pinned rules (`composition`, `persistent-correlation`; `STUDY.lock`) settle without a
  model. Each carries `tier0: {settled, rule, action, why}` with `action` ∈ {`confirm`, `associate`}. These records are
  in `tier0/*.jsonl` and are not tier-1 or tier-2 items. In both datasets every settled record is labelled
  `composition`: a pod metric and the node total of the same name.
- **Tier 1.** `label` is the truth for `from → to`: `causal`, `confounded` (a shared driver, visible or hidden) or
  `spurious` (no shared driver; for example, periods that drift apart). Undirected candidates also carry
  `label_reverse` for `to → from`. The study's tier-1 target is binary (causal or not), and an undirected confirm must
  also name the end it runs from (its orientation). A path is causal whatever its sign. Accounting identities are
  labelled causal (see §6). The only pod → pod causation modelled is CPU contention (hog → victim).
- **`stratum`** (descriptive; `scripted.StratumOf`): `pod_pod_causal`, `pod_pod`, `composition`, `identity`,
  `hidden_exact`, `hidden_other`, `alternative_driver`, `shared_driver`, `plain`. The stratum is computed from the
  generator's mechanism tags and the label, so several strata hold only one class by construction (`hidden_exact` is
  all confounded). It is ground truth and never a model input.
- **`h1_stratum`** (structural; `scripted.H1StratumOf`): `identity`, `pod_pod_same`, `pod_pod_cross`, `pod_node_same`,
  `pod_node_cross`, `node_node`, `other`. It is computed from the two property ids alone and is blind to label and
  mechanism. The same function applies to the real set. H1 is reported per `h1_stratum`. The generated per-family
  counts of both strata are in `labelgen/summary.json`.
- **Tier 2** (`gen/tier2_tasks.py`; `eval/SCHEMA.md` *Tier-2 task record*):
  - *Review task.* There is one per labelled tier-1 record. The model reads the `rendering`, may call the review tools
    (`get_property`, `get_state`, `get_candidates`), and answers confirm, reject or defer, naming an end for an
    undirected confirm. Its truth is the tier-1 label. `gate_require` lists both ends, which the answer must cite with
    their values.
  - *Explain question.* There is at most one per template per review moment. Each truth is computed from the snapshot
    and read back through `labelgen tools` in an integration test.

| Template | Asks | Answer type | Tolerance |
|---|---|---|---|
| `property_value` | current value of an active property | number | 1e-3 |
| `property_status` | lifecycle status of a non-retired property (active, stale or unobservable) | string | exact |
| `relationship_sign` | `+` or `-` of a live relationship | string | exact |
| `relationship_strength` | effective strength of a live relationship | number | 1e-3 |
| `subject_count` | subjects with at least one non-retired property | integer | exact (0) |
| `neighbour_max_r` | among candidates touching either end of the anchor (not itself), the one with the highest \|r\| | string (candidate id) | exact |

**Answer balance.** `relationship_sign` and `property_status` are balanced 50/50 by answer class. Items of the common
class are dropped until no class holds more than half, and a template left with a single class is dropped whole. The
build fails if any template with at least 10 items has a majority answer above 60%. Balancing runs on the whole
batch before the mix; the table below is over the items taken, so a template can end above one half
(`property_status` 0.557) while staying under the 60% check. For `sim-v1` (`tier2.json`,
`answer_balance`, over all 1 625 Explain items):

| Template | n | distinct answers | majority share |
|---|---|---|---|
| `property_value` | 211 | 177 | 0.028 |
| `property_status` | 359 | 2 | 0.557 |
| `relationship_sign` | 422 | 2 | 0.500 |
| `relationship_strength` | 210 | 176 | 0.029 |
| `subject_count` | 210 | 9 | 0.233 |
| `neighbour_max_r` | 213 | 179 | 0.028 |

Balancing dropped 18 123 `active` `property_status` items and 14 018 `+` `relationship_sign` items before the mix.
Explain items per split by template (`property_value`, `property_status`, `relationship_sign`,
`relationship_strength`, `subject_count`, `neighbour_max_r`) are: train 156 / 313 / 312 / 156 / 156 / 157, val
19 / 10 / 38 / 19 / 19 / 20, and test 36 / 36 / 72 / 35 / 35 / 36.

## 5. Intended use

- These datasets are for the small-models review-ladder study: training on train, model and checkpoint selection on
  val, and evaluation on test (the held-out families) once. Nothing is fitted or tuned on test, and
  `eval/harness.py` refuses held-out families without `--allow-heldout`.
- `sens-v1` is used only for the exploratory sensitivity analysis. It is not a second test set for headline results.
- The datasets are **not** a benchmark of real systems or of real workloads. Their label mix, hard-case rate and
  family shapes are generator choices.
- The real held-out set (`ladder-study/realset/`) is separate. It is collected on a testbed, frozen and published with
  its own hash, and it is not part of these datasets.

## 6. Known limits

- **Hard-case enrichment is a researcher degree of freedom.** How often a derived property is driven by hidden load
  on a pod's exact period and phase (`--hidden-exact-p`: 0.4 per draw, two draws per scenario, and 0.3 in
  `confounded` and `lagged`; `FAMILY_PARAMS` in `gen/families.py`) was tuned while watching names-only F1. `sens-v1` exists for this reason: it is the same held-out families with the enrichment off.
  Without enrichment the `hidden_exact` stratum does not occur in `sens-v1` (by construction). `sens-v1` differs from
  `sim-v1`'s test set in label mix as well as in enrichment; both mixes are in §3.
- **Simulated, not real telemetry.** The scenarios are parameterised templates with sine or burst patterns, values on
  [0, 1], a single node, and a fixed catalogue of metric names and couplings. How common each hard case is on real
  machines is unknown (`hidden_exact` is a stress stratum).
- **Generator parameters are fixed at the pinned commit:** `FAMILY_PARAMS`, `CONTENTION_P` = 0.5 and
  `ext_weight` = 6 in `decoupled` (1 elsewhere). A different generator version gives a different dataset.
- **Names still carry signal by design.** For example, subject↔subject pairs are causal only through contention, and
  same-metric or same-subject pairs are never causal. The hard cases are concentrated in a few strata
  (`gen/README.md`, *Shortcut diagnostics*).
- **Accounting identities are labelled causal.** `cpu_idle_ratio` and `memory_available_ratio` are `base − Σ` of the
  pods' metric, so a pod's metric → that property is labelled `causal`. These pairs have their own stratum,
  `identity`.
- **Narrow pod → pod causation.** CPU contention is the only modelled subject → subject cause. Other links, such as a
  client driving its server's load, are not modelled. `cpu_throttle_ratio` is not modelled.
- **Single-class strata.** Several descriptive strata, and possibly an `h1_stratum` in a given set, hold one class.
  Per-stratum F1 is undefined there, and the harness flags it (`single_class`).
- **Explain balancing drops items, and can drop a template.** Balancing discards most `active` and `+` items (see
  above). In `sens-v1` the test set has no `property_status` items: the batch held no quiet property, so the template
  was left with one class and dropped whole (`balance_dropped`: all 4 938 items `active`). `sens-v1` test Explain
  therefore covers five templates (`neighbour_max_r` 42, `property_value` 42, `relationship_sign` 84,
  `relationship_strength` 41, `subject_count` 41).
- **Sizes fall slightly short of the plan.** Each tier-1 split falls short of its target by less than one scenario's
  records (see §3).
- **Some scenarios yield no candidates.** `split.json` counts the scenarios that appear in labelgen's tier-0 or tier-1 records (for
  example, 359 of the 360 generated in `confounded`, `lagged`, `linear` and `saturation`, and 358 of 360 for
  `saturation` in `sens-v1`). A scenario with no proposed candidate contributes nothing.
