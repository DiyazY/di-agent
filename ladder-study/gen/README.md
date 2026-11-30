# Scenario-family generator

`families.py` writes synthetic scenarios in the format of
`semantic-map/go/internal/scripted/scenario.go`, one parameterised template per
family. It uses only the Python 3 standard library, and the same `(family, seed)`
always gives the same file. Ground-truth labels are not written here. They come
from each file's coupling graph (`scripted.Labels`), so `expect` holds only the
minimum (`admitted_within_ticks`, plus `stale_`/`retired_within_seconds` for churn).

## Names and the coupling catalogue

Names are realistic and role-consistent (decision 2026-11-29): every name is a
`MetricType` from `pkg/types`, except `cpu_idle_ratio` and `memory_available_ratio`,
which the catalogue lacks (`memory_admission_headroom_ratio` is not used: the map keeps
it out of discovery, `pkg/semmap/map.go`). A node property computes what its name says.
All values are shares of capacity on [0, 1].

**Pods** (`pod:<word>-<hex>`, neutral ids) carry `cpu_utilization`,
`memory_utilization`, `block_io_util`, `network_rx_bps`, `network_tx_bps`; a pod has
one or two of them.

**Channels.** Each scenario's node reports CPU plus one or two of memory, block I/O
and network receive, each as exactly one of:

| Channel | Reported as | Coupling |
|---|---|---|
| CPU | `cpu_utilization` (75%) or `cpu_idle_ratio` (25%) | sum of the pods' `cpu_utilization`, gain +1 (composition) or −1 from a base of 0.85–0.95 (causal, negative) |
| memory | `memory_utilization` (60%) or `memory_available_ratio` (40%) | as CPU, free base 0.70–0.85 |
| block I/O | `block_io_util` (60%) or not reported (40%) | sum; when not reported a derived property reads the pods' sum directly |
| network rx | `network_rx_bps` | sum |

Never both a total and a free/idle sum of one metric: no scenario has two plain sums
of the same subject metric (checked). One other pod metric (often `network_tx_bps`) is
carried by pods but read by nothing.

**Derived node properties**: a logistic of a channel's node signal (read with gain −1
when the channel is reported as free/idle), or `ext`: driven only by **hidden** load
(`"hidden": true` subjects, never emitted: a host backup or another tenant on shared
storage, congestion on the path, a flaky link, a noisy-neighbour VM). Hidden load
carries `ext_<property>` and reaches the property through the **same** near-linear
logistic as a pod channel (`base + Σ ext_<property>`, placed by `place_logistics`), so
a derived property's level does not say what drives it (checked, see *Level parity*).
One driver per property per scenario, with weights:

| Property | Drivers (weight) |
|---|---|
| `cpu_pressure_ratio` | CPU (0.5), ext (0.25) |
| `memory_pressure_ratio` | memory (0.5), block I/O: buffered writes churning page cache, as the testbed's `mem-squeeze` (0.3), ext (0.2) |
| `io_pressure_ratio` | block I/O (0.4), memory: reclaim/refault I/O (0.3), ext (0.3) |
| `network_latency_ms` | network rx (0.4), CPU-bound packet processing (0.3), ext (0.3) |
| `network_loss_ratio` | network rx (0.6), ext (0.4) |
| `cpu_steal_ratio` | ext, or undriven (`none`) |

Receive processing (softirq) as a driver of `cpu_pressure_ratio` was dropped: that CPU
time would also have to appear in the node's CPU total, which sums the pods'
`cpu_utilization` only, so the two would disagree. Any derived property may also be
undriven (`none`, 10%). So a name pair such as
`block_io_util@pod → memory_pressure_ratio` is causal in one scenario and not in
another, as on real machines.

**Gain** (`Coupling.Gain`, json `gain`, `*float64`): absent = +1 (unchanged behaviour);
an explicit 0 is refused by `Validate`. `sum` = `base + gain·Σ`, `logistic` =
`σ(gain·(x − θ)/k)`. Labels ignore it: a path is causal whatever its sign. Used for
free/idle sums and for logistics reading them, so a negative direction is causal about
as often as a positive one.

**Logistics.** Training families only use near-linear ones: θ at or past the top of the
input's range (mirrored for gain −1), k = 0.6–1.2× the range, widened until
r(input, output) ≥ 0.97 over the run (checked). `saturation` uses steep ones (see
below).

## Shared drivers and harder negatives

- **Request-driven pods** (any family): a two-metric pod whose resources run one
  schedule (CPU with network rx, memory with block I/O; 60% of two-metric pods). Its
  second metric is confounded with whatever the first drives.
- **Hidden load on a pod's period and phase** (`hidden_exact`; any family; 40% per
  draw, two draws; 30% in `confounded` and `lagged`): an `ext` property driven by hidden
  load on a pod's pattern, period, burst window and phase (a wall-clock cron firing a
  job in the pod and, at the same minutes, a replica on a neighbour VM). The hidden load
  is present from the scenario start (its `arrive` moved back by whole periods, so it
  may be negative) and never departs: when the pod arrives late, leaves or returns, the
  property does not follow, so the pod's lifecycle is no interventional evidence that it
  is the cause. The pod's natural metric → that property is confounded (the labels'
  "same driver" is phase modulo period over the time both are present), in a cell that
  is causal elsewhere.
- **Plausible spurious**: an `ext` property's hidden period is usually (70%) the
  nearest free period to a pod's: they drift a full cycle apart over the run (globally
  uncorrelated) but hold nearly one phase over the proposer's window.
- **Cross-metric multi-pod groups** only in `confounded`. The **same metric on two pods'
  one schedule** only in `twin` (held out).

## Families

| Family | Shape | Held out |
|---|---|---|
| `linear` | the catalogue above, 1–2 pods per channel, periods 120–720 s | |
| `confounded` | plus a cross-metric shared group (one pod with 2 metrics, or 2–3 pods with different metrics, on one schedule) and sometimes a second | |
| `decoupled` | most derived properties on hidden load (ext weight ×6) with periods nearest a pod of their natural channel (`ext_near_natural`), plus fast noise pods (40–170 s): the spurious-heavy family | |
| `churn` | a pod departs and returns, one arrives late, one leaves for good, constant contributors, a churning unread pod | |
| `lagged` | derived properties lag their signal by 1–2 ticks, totals sometimes by 1–2; slower periods (300–900 s) so the lag keeps the phase | |
| `saturation` | as linear, sines only, but every logistic is steep (k = 3–7% of the input's range, θ at 35–65% of it): flat outside the knee, so correlation fades in the saturated region; global r(input, output) ≤ 0.95 checked | **yes** |
| `twin` | 2–3 pods' same metric (`cpu_utilization` 75%) on one schedule, like the testbed's `twin-a`/`twin-b`: same-metric confounded pairs, which no training family has | **yes** |

**How the held-out families are structurally new.** `saturation` is the only family
with non-linear (steep) couplings; training logistics are near-linear by construction.
`twin` is the only family with a **same-metric** shared driver across subjects
(`same-metric` kind, confounded); training `confounded` uses **cross-metric** shared
drivers only (checked by `test_training_shared_drivers_are_cross_metric`).

**Per-scenario randomisation.** `tick_seconds` ∈ {5, 10, 15}; `duration_seconds` ∈
{5400, 7200}; `noise` ∈ [0.005, 0.03]; pattern sine (⅔) or burst (⅓). Sums are scaled
so every node sum stays in [0, 0.95] (free sums ≥ 0.05).

**No accidental shared drivers.** Every property outside a shared group gets a period
no other has, at most a third of the run, and at least one relative cycle from every
other period over the run (|1/p − 1/q|·duration ≥ 1). After each draw the generator
checks that independent properties have different schedule signatures (`driverSegments`
in `labels.go`: pattern, period, burst window and phase modulo period for a sine or
burst, literal timing otherwise) and noiseless |r| < 0.3, group members identical
signatures and r > 0.99 over their first stretch of joint presence, and the physics
above (`check_physics`). A failed draw is redrawn from the same RNG
stream, so the result stays deterministic.

## Enrichment parameters

How often the hard cases occur is a parameter, not a property of real systems; each
scenario records the values it was drawn with in a top-level `generator` block
(`hidden_exact_p`, `ext_weight`, `derived_weights`). CLI options (defaults: the
family's, `FAMILY_PARAMS`):

| Option | Meaning | Default |
|---|---|---|
| `--hidden-exact-p P` | chance per draw (two draws per scenario) of a derived property on hidden load with a pod's period and phase | 0.4; 0.3 in `confounded`, `lagged` |
| `--ext-weight W` | multiplier on `ext` (hidden load) in the derived-weights table | 1; 6 in `decoupled` |
| `--derived-weights JSON` | `{property: {driver: weight}}` replacing entries of the table above (0 removes a driver); every pod channel but the first listed is an *alternative* driver | the table above |

Realised mix at the defaults (training families, 40 scenarios each, seeds 2000–2039):
of 1 044 derived properties, 22% `pod_obvious`, 11% `pod_alternative`, 16%
`hidden_exact`, 40% `hidden_other`, 11% undriven; 125 of 200 scenarios have
`hidden_exact` load.

## Mechanism tags and strata

Every node property carries a `mechanism` tag (`scripted.Coupling.Mechanism`), ground
truth that never reaches a sample, the map, a rendering or a tool (checked by
`TestMechanismDoesNotLeak` in `cmd/labelgen`):

| Tag | Node property |
|---|---|
| `total` | sum of a pod metric, gain +1 (the node total; composition with the same-name pod metric) |
| `free_idle` | sum with gain −1 (`cpu_idle_ratio`, `memory_available_ratio`) |
| `pod_obvious` | logistic of the property's first (usual) channel |
| `pod_alternative` | logistic of another pod channel |
| `hidden_exact` | logistic of hidden load on a pod's period and phase |
| `hidden_other` | logistic of hidden load on a schedule of its own |
| `undriven` | coupling `none` |

labelgen writes a `stratum` on every record (`scripted.StratumOf`), from the
mechanisms of the candidate's two ends and its label (for an undirected candidate the
higher-precedence of its two labels). The first rule that holds decides:

1. `pod_pod`: both ends are subject properties;
2. `composition`: the label is composition;
3. `identity`: a pod's metric and the node's `free_idle` property of that metric;
4. `hidden_exact`: an end is hidden-driven (`hidden_exact` or `hidden_other`) and the
   pair is confounded, i.e. the hidden load runs the other end's schedule;
   `hidden_other`: an end is hidden-driven and the pair is not confounded;
5. `alternative_driver`: an end is `pod_alternative`;
6. `shared_driver`: the pair is confounded (a request-driven pod's two resources, pods
   on one cron);
7. `plain`: everything else.

The harness reports every metric per stratum and, with `--reweight`, reweighted to a
target stratum mix (`eval/SCHEMA.md`). `hidden_exact` is a stress stratum: how common it
is on real machines is unknown.

## Known properties and limitations

- **Accounting identities are labelled causal.** `cpu_idle_ratio` and
  `memory_available_ratio` are `base − Σ` of the pods' metric, so a pod's metric →
  that property is an identity, labelled `causal` (the proposer calls composition only
  on identical names, and tier 0 is not changed). These pairs are their own stratum,
  `identity`.
- **Pod → pod causation is not modelled.** No subject drives another (no client/server
  coupling), so a subject↔subject pair is confounded or spurious, never causal. These
  pairs are their own stratum, `pod_pod`; a model that learns "two pods are never
  causal" learns a property of the generator.

## Level parity

`check_level_parity` (the corpus-level half of `check_physics`: one scenario has one
driver per name) requires, for every derived name with at least 15 instances of each
driver type in a batch, that the run-mean level of pod-driven and hidden-driven
instances differ by less than 0.05 and that their two-sample KS statistic stays under
its critical value at α = 0.001. `main` runs it over the training scenarios of every
batch it writes, and a test runs it over 60.

## Anonymised condition (exploratory)

`--anonymise` replaces every metric and property name with an opaque alias
(`m<6 hex>`, from the scenario name and the original name): the same name gets the same
alias within a scenario (so a pod metric and its node total still share one and stay
composition) and different aliases across scenarios. Subject ids are already neutral.
For the small names ablation only.

## Shortcut diagnostics (training families only)

40 scenarios per training family, labelgen tier 1, binary target causal vs not; 5-fold
scenario-grouped CV macro-F1. Held-out families and real data were not evaluated.
"Old" is the first generator; "redesign" the realistic-name generator before fix round
2 (seeds 1000–1039); "now" this generator (fresh seeds 2000–2039, 1 834 tier-1 records).

| | old | redesign | now |
|---|---|---|---|
| two-rule shortcut (From subject, To node, From `cpu_utilization`) | 0.920 | 0.518 | 0.526 |
| names-only GBT (from/to metric, roles, kind) | 0.921 | 0.821 | 0.836 |
| names-only logistic regression | 0.920 | 0.719 | 0.704 |
| evidence-only GBT (|r|, p, n, direction, persistence, neighbours, timing, values) | 0.825 | 0.780 | 0.692 |
| evidence-only GBT without the two property values | | 0.618 | 0.642 |
| names + evidence GBT | 0.976 | 0.877 | 0.838 |
| AUC of a derived property's value, pod- vs hidden-driven | | 0.966 | 0.545 |
| AUC of to_value for the label, within mixed names cells | | 0.790 | 0.544 |

The redesign's evidence-only score leaned on a value leak (hidden-driven derived
properties were plain sums at a lower level than pod-driven logistics); with both on one
logistic the leak is gone and evidence-only drops to 0.69. Names-only rises slightly
because removing the softirq driver made `cpu_pressure_ratio` more predictable from its
name. Per stratum (out-of-fold accuracy, names-only GBT / evidence-only GBT):

| Stratum | n | causal share | names | evidence |
|---|---|---|---|---|
| `plain` | 485 | 0.73 | 0.84 | 0.62 |
| `alternative_driver` | 283 | 0.65 | 0.85 | 0.58 |
| `hidden_exact` | 277 | 0 (all confounded) | 0.58 | 0.75 |
| `hidden_other` | 218 | 0 (all spurious) | 0.87 | 0.89 |
| `shared_driver` | 174 | 0 (all confounded) | 0.97 | 0.74 |
| `pod_pod` | 335 | 0 | 1.00 | 0.98 |
| `identity` | 62 | 1 | 1.00 | 0.58 |

Names still carry real meaning (a pod's CPU → node CPU pressure is causal in most
scenarios, subject↔subject pairs are never causal, and `same-metric`/`same-subject`
pairs never are) — by design; the hard cases are concentrated in `hidden_exact`,
`alternative_driver` and `plain`.

## Splitting labelgen output

`split.py` turns one labelgen output directory into the study's tier-1 (and tier-0)
sets. Standard library only.

```bash
python3 ladder-study/gen/split.py --in <labelgen out> --out ladder-study/data/split [--seed 0] [--cap]
#   <out>/tier1/{train,val,test}.jsonl   <out>/tier0/{train,val,test}.jsonl
#   <out>/snapshots -> <in>/snapshots    <out>/split.json (the report, also on stdout)
```

- **test** = the held-out families `saturation` and `twin` only. **train / val** = the
  other families, split **by scenario**: one scenario's candidates (tier 1 and tier 0)
  never straddle two sets.
- **val** = about `--val-fraction` (default 0.05) of each training family's scenarios:
  those with the smallest `sha256("<seed>:<scenario>")`, at least one per family with
  two or more scenarios. Same input and seed → same split, whatever the input order.
- **Targets** (plan, *Simulated data*): tier-1 train 20 000, val 1 000, test 2 000
  (`--train/--val/--test`). The report gives achieved counts and shortfall per set, the
  label mix per set and per family, and per family the tier-1 yield per scenario and
  how many more scenarios the targets need (training families share train + val
  equally; the two held-out families share test). `--cap` trims an over-target set by
  dropping whole scenarios, largest hash first.
- Records labelled `unlabelled` (either order of an undirected pair) are excluded and
  counted. Lines are copied verbatim. A path component starting with `real`, or a
  record with `source: "real"`, is refused: the real set is held out whole.

## Tier-2 tasks

`tier2_tasks.py` builds the tier-2 task set from the same labelgen output directory.
Standard library only.

```bash
python3 ladder-study/gen/tier2_tasks.py --in <labelgen out> --out ladder-study/data [--seed 0] [--val-fraction 0.05] \
    [--cap 5000,250,500] [--ratio 1:1]
#   <out>/tier2/{train,val,test}.jsonl   <out>/tier2/tier2.json (counts, also on stdout)
```

- **Review tasks**: one per labelled tier-1 record (`id = <tier-1 id>/review`). The
  model reads the record's `rendering`, calls the snapshot's review tools
  (`labelgen tools -registry review`) and answers confirm / reject / defer, with the
  end it runs from for an undirected confirm; the harness scores that gated answer.
- **Explain questions**: one per template per review moment, from six templates
  (`property_value`, `property_status`, `relationship_sign`,
  `relationship_strength`, `subject_count`, `neighbour_max_r`) whose answers are
  computed from the snapshot, each with a tolerance (1e-3 for numbers, the validator's
  `Epsilon`; exact otherwise). A question names what it asks about and never the
  answer (checked as it is built); the truth is read from the fields the tools print,
  and an integration test reads every truth back through `labelgen tools`.
  `relationship_sign` and `property_status` are balanced 50/50 by answer class (a
  negative relationship, a quiet property, wherever a moment has one; common-class
  items dropped until no class has more than half), and the build fails if any template
  with 10 or more items has a majority answer above 60% of the batch; `tier2.json`
  carries the table (`answer_balance`).
- **Gate requirements**: every task carries `gate_require`, what its answer must cite
  with a number (a review: both ends; an Explain question: what it asks about). The
  harness passes it to `labelgen gate`; it is never a model input.
- **Split**: `split.py`'s assignment, recomputed from the same input, seed and
  validation fraction, so each scenario's tier-2 tasks land in the set its tier-1
  records do; the held-out families go to test only.
- **Mix**: `--cap TRAIN,VAL,TEST` (the plan's 5 000 / 250 / 500) caps each split at
  review : Explain = `--ratio` (default 1:1), cutting the other kind when one is short
  so the ratio holds; `tier2.json` records per split what was wanted, available and
  taken (`mix`). Without `--cap` every task is kept.

Record fields are in `eval/SCHEMA.md` (*Tier-2 task record*).

## Commands

```bash
# write <out>/<family>/<seed>.json for seeds S..S+N-1
python3 ladder-study/gen/families.py --family all --count 100 --seed 0 --out ladder-study/data/scenarios
python3 ladder-study/gen/families.py --family twin --count 5 --seed 42 --dry-run   # summary only
python3 ladder-study/gen/families.py --family linear --count 40 --seed 1000 --anonymise --out <dir>   # ablation
python3 ladder-study/gen/families.py --family all --count 40 --seed 0 --hidden-exact-p 0.1 --ext-weight 0.5 \
    --derived-weights '{"memory_pressure_ratio": {"block_io_util": 0.1}}' --out <dir>   # less enrichment
python3 ladder-study/gen/split.py --in <labelgen out> --out ladder-study/data/split
python3 -m unittest discover ladder-study/gen
```

`ladder-study/data/` is generated and git-ignored.
