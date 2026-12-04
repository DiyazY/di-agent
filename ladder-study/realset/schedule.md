# Real held-out set: sessions, planted roles, label table, power (plan Task 0.10)

Status: **design, not yet run.** Nothing has been collected; no model has seen testbed
data. The plan's rule holds until pre-registration (Task 0.11): no model is evaluated on any
real-set data. Intermediate numbers (power tables, design-check results, case-study
estimates) are kept with the private study results, not here.

## 1. What the set has to deliver

- Plan *Stop Criterion*: ≥200 labelled candidates, 30–60% positive, ≥2 machine types,
  ≥8 sessions, ≥20 distinct planted configurations, **and** 80% power for the H1 test at a
  true ΔF1 of 0.08 — or 6 weeks of testbed time. Read here as: ≥200 labelled **tier-1**
  candidates; positives counted with the harness rule (an undirected candidate takes the
  higher-precedence label of its two orders); a planted configuration counts only if it
  produced at least one labelled tier-1 item (`labels.py summary`).
- H1 refutation: lower bound of ΔF1 = macro-F1(best LLM) − macro-F1(GBT) > 0.03, clustered
  bootstrap (sessions, then clusters within session; 10 000 resamples), on the **H1
  population** (§5.4). The session count is sized for 80% power at **Holm's first step,
  two-sided** (α = 0.05/5 two-sided: the 0.5% quantile), the strictest level H1 can face.
- The design must not be decidable from structure: the reviewed earlier design was
  predicted perfectly by "pod↔pod negative; pod→node positive iff same resource". Every
  structural cell now holds both classes except one, which is excluded from H1 (§5.4).

**Plan: 4 rehearsal sessions (§7), then a refit of the power model from their counts; the
session count is fixed then (36–40 expected), taken in order from `sessions.json` (45
generated, machine types interleaved).**

## 2. Machines, timetable, validity

| Machine type | Board | Cores | Memory | Disk | Roles |
|---|---|---|---|---|---|
| `rpi4` | Raspberry Pi 4 Model B | 4 × A72 | 8 GB | **SD card (kept)** | all but the disk-writing roles |
| `orin8` | reComputer J4011, Jetson Orin NX 8 GB | 6 × A78AE | 8 GB | NVMe | all |
| `orin16` | reComputer J4012, Jetson Orin NX 16 GB | 8 × A78AE | 16 GB | NVMe | all |

Every node: Ubuntu with cgroup v2 and PSI on, k0s `v1.36.4+k0s.1` single node, Netdata,
the agent at the study's pinned commit with `agent-realset.yaml` (rules only, relief off, no
model). Jetsons: nvpmodel mode and jetson_clocks state pinned (`REALSET_NVPMODEL`,
`REALSET_JETSON_CLOCKS`; the preflight refuses another state and records it).

### 2.1 Timetable (minutes from agent start on a fresh map)

| t | What happens |
|---|---|
| 0–10 | k0s system pods only |
| 10–45 | wave 1: four planted configurations; pods (and host-level units) start at random offsets, gaps of 25–55 s (`offset_s` in the plan); all deleted at 45 |
| 47–82 | wave 2: four new configurations (new pods, new uids) |
| 84–119 | wave 3: four new configurations |
| 119–134 | tail: the last wave's properties go stale (2 min) and retire (10 min) |

134 min + ≈5 min preflight/teardown ≈ 2 h 20 min per session; 40 sessions ≈ 93 h of testbed
time, ≈1.5 weeks with three boards unattended, inside the 6-week cap.

### 2.2 SD card budget (RPi4)

The RPi4 keeps its SD card, so no role that writes to the disk runs there (`io-wave`,
`squeeze`, `writeback` are NVMe-only; `sessions.py` refuses them on an SD node). On the RPi4
the only planted disk writes are the files the readers read: `io-read` writes its file once
(16–32 MB) and reads it with `O_DIRECT` thereafter (reads do not wear flash).

- **Bound: planted writes ≤ 256 MB per RPi4 session** (`SD_WRITE_BOUND_MB`, enforced by
  `sessions.py`). Estimate for the generated sessions: 32–96 MB.
- Non-planted writes (agent journal and snapshot, `capture.jsonl` every 30 s, the capture
  backend's directory, Netdata's database, kubelet) are not planted; estimate 0.3–0.8 GB per
  session. The capture backend's directory is capped at **256 MiB on an SD card**
  (`collect.sh` runs the agent with a per-session copy of the spec, `capture_max_bytes`
  268435456, when the preflight finds `/var/lib/di-agent` on an SD card; 512 MiB elsewhere),
  and at teardown it is moved into the session directory, not copied, so it is not written
  twice. Moved-aside state, journal and capture directories of earlier sessions are kept
  once (the latest), not accumulated. They are **measured** per session: the preflight and the teardown record the
  sectors written to the device under `/var/lib/k0s` (`storage`, `storage_end.json`), and
  `validity.json` warns above 1 GiB per session on an SD card. The rehearsal measures the
  real figure; if it exceeds 1 GiB, the capture moves to a USB drive (logged).
- NVMe (Orin) planted writes, for the record: 18–73 GB per session, rate-limited by pauses
  between blocks (`PAUSE`).

### 2.3 Session validity (`validate.py`, run at teardown)

A session is valid only if: the run reached its end mark and was not a dry run (pinned
binary, the running agent the same build); the agent was healthy at every liveness poll
(10 s), no gap > 30 s, one PID; the capture has no gap > 90 s and ≤ 2% failed `/state`
polls; the journal is continuous (every rotated generation copied, one incarnation, `seq`
increasing across generations, first seq ≤ 100, no jump > 100); every planted pod was
Running within 60 s of its apply and had no restart before its delete; every host-level
unit was active. Two checks narrow the labels without invalidating the session: a host-clock
follower whose own throttled share (cgroup `cpu.stat` `throttled_usec / usage_usec`, read
just before its delete; else the mean of its `cpu_throttle_ratio` in the capture) exceeds
**1%**, or is unmeasured, has its configuration listed in `host_clock_excluded` and its
host-clock items dropped (§5.1); and each contention configuration's realised contention is
measured (§7). **An invalid session is discarded whole and rerun with the same plan into
a new directory; the discard and its reasons are logged in the private log.** No partial
session enters the set. `labels.py apply` and `collect.sh export` refuse an invalid session.

## 3. Planted roles

A **configuration** is a workload set × parameter setting; every (session, configuration)
draws its own parameters (`sessions.py`, seed 20261130). Within a wave, independent periods
are ≥7 s apart, not within 3% of 1:2 or 1:3, and **no planted period is a multiple of 5 s**
(the agent's 5 s ingest, the 30 s capture, Netdata's and the kubelet's 10/15 s
housekeeping); only designed pairs share a clock or sit 2–4 s apart (beat pair).

Workloads are `poc/casestudy/workloads/*.yaml`, parameterised by environment variables (§4).

| Config role | Pods (workload) | What it plants | Parameters drawn | Machines |
|---|---|---|---|---|
| `cycler` | `cycler` | causal: CPU → node CPU | BUSY+IDLE = 50–130 s, limit 1 | all |
| `hog` | `hog` (on/off) | causal: CPU, throttling → node pressure; confounded: throttling ↔ user time | THREADS = cores…cores+2, ON+OFF = 50–130 s, limit min(cores−0.5, 0.75·THREADS) | all |
| `contention` | `victim` (steady, THREADS v, limit v+1: never throttled; CPU request 100m) + `hog` (on/off; CPU request 1 core) | **causal pod→pod**: the hog's CPU → the victim's contention, pressure and CPU share | v = 2–3 / 3–4 / 4–6 (rpi4/orin8/orin16); hog limit ≥ max(cores + 0.5 − v, 1), ≤ cores − 0.5; the requests make the victim's CFS weighted share against the hog, cores·0.1/1.1, far below v (§5: `contention_deficit` ≥ 0.5 core on every generated configuration) | all |
| `mem-wave` | `mem-wave` (tmpfs) | causal: memory → node memory | HOLD+FREE = 80–170 s, MB 200–400 (rpi4, orin8) / 400–800 | all |
| `writeback` | `mem-squeeze` with KEEP | causal: its kept page cache (memory) → node cached/free memory; **confounded cross-resource**: that cache ↔ disk writes (each block written through with `conv=fsync`: the loop drives both) | BUSY+IDLE = 80–170 s, BLOCK 4–8 MB (8–16 on orin16) per second; memory limit = peak + 256 Mi | NVMe |
| `squeeze` | `mem-squeeze` (64 Mi limit) | **causal cross-resource**: reclaim under its limit forces writeback: memory stall → disk writes, node I/O stall | BUSY+IDLE = 80–170 s, BLOCK 96–160 MB, PAUSE 4–8 s | NVMe |
| `io-wave` | `io-wave` (direct writes) | causal: I/O → disk writes, iowait | BUSY+IDLE = 60–140 s, BLOCK 16–32 MB, PAUSE 1 s | NVMe |
| `io-read` | `io-wave` with READ (direct reads) | causal: I/O → disk reads, iowait | BUSY+IDLE = 60–140 s, file 16–32 MB (rpi4) / 64–128 MB | all |
| `noise` | `noise` | spurious decoy against the wave's causal pods | MAXBUSY 4–10 s, MAXIDLE 10–30 s, limit 200m | all |
| `twins` | `twin-a`, `twin-b` on one wall clock | confounded pod↔pod | PERIOD 70–160 s, ON 35–65%, limit 100–300m | all |
| `clock-group` | twins + a clock-mode `mem-wave` or `io-read` | confounded pod↔pod **and pod→node** (the twins cannot move node memory/disk; their clock partner does) | as twins | all |
| `beat-pair` | `cycler` (period P) + `mem-wave` (P + 2…4 s) | spurious pod→node and pod↔pod while the two drift in phase | P 60–140 s | all |
| `host-clock` | `follower` (`twin-a`, one thread, limit 1.5 or 2 cores: unthrottled, checked §2.3) + a **host-level unit** `realset-host-<cfg>` (systemd, outside Kubernetes, not allowlisted for the agent; 2 busy loops held by CPUQuota 20–50% on the follower's wall clock; `RuntimeMaxSec` stops it at the wave's end even without a teardown) | **same-resource non-causal**: follower CPU → node CPU pressure is confounded — the follower's lone thread on free cores stalls nothing; the hidden unit's throttled time is the node's stall | PERIOD 70–160 s, ON 35–65% | all |

Wave templates (each session runs A, B, C once; order rotates by session):

| Template | Slots | Why |
|---|---|---|
| A | contention, clock-group, memory slot, I/O slot | oversubscribed by design (the contention pair) |
| B | host-clock, twins, cycler, memory slot | kept under cores − 0.5 (host quota counted), so the follower has no path into pressure |
| C | beat-pair, noise, hog, I/O slot | the hog wave |

Memory/I/O slots rotate over mem-wave/writeback/squeeze and io-read/io-wave/writeback on NVMe,
and are mem-wave / io-read on the RPi4. Per session: 1 each of contention, host-clock,
clock-group, twins, beat-pair, noise, hog, cycler, plus 4 resource roles.

**PSI mechanism (node pressure from a throttled pod).** On cgroup v2 a task held by its
cgroup's quota is runnable but not running; kernels that count that time as CPU stall
propagate it to the root's `cpu.pressure` "some", so a throttled pod raises node
`cpu_pressure_ratio` with free cores. This is kernel-dependent, so the preflight probes it
on each node (`psi_probe`: two loops at CPUQuota 20%, root "some" stall share against an idle
baseline; `psi_throttle_at_root` if the rise is ≥ 0.3). Labels that rest on it (§5) are
conditional on the probe and carry `label_basis: psi_throttle`; the host-clock role needs
it (without it the follower's pairs are excluded).

## 4. Workload parameters (applied in `poc/casestudy/workloads/`)

Each workload reads its parameters as `${NAME}`, `${NAME:-default}` or `${NAME:+…}`, with
defaults equal to the previous behaviour (no variable set ⇒ the case study and `master.sh`
run exactly as before; checked by tracing old vs new commands with stubbed `dd`, `sleep`,
`timeout`, `date` under `sh` and `dash`). `collect.sh` sets parameters as container
environment variables and refuses one the file does not read (matched exactly, comments
ignored). Kubernetes expands only `$(NAME)`; none of the scripts use that form.

| File | Parameters (default) |
|---|---|
| `cycler.yaml` | BUSY (45), IDLE (45) |
| `hog.yaml` | THREADS (6); ON (unset: steady), OFF (= ON) |
| `victim.yaml` | THREADS (3) |
| `io-wave.yaml` | BUSY (48), IDLE (49), BLOCK_MB (64), PAUSE (none), READ (unset: writes), CLOCK_PERIOD / CLOCK_ON (unset) |
| `mem-squeeze.yaml` | BUSY (86), IDLE (87), BLOCK_MB (256), PAUSE (none), KEEP (unset) |
| `mem-wave.yaml` | MB (400), HOLD (65), FREE (66), CLOCK_PERIOD / CLOCK_ON (unset) |
| `twin-a.yaml`, `twin-b.yaml` | PERIOD (113), ON (56) |
| `noise.yaml` | MAXBUSY (8), MAXIDLE (20) |

Limits and requests are set per pod by `collect.sh`: `cpu_limit`; `cpu_request` (every CPU pod
states one — hog 1 core, victim 100m, cycler 100m, noise/twins/follower 50m — so the label
table knows the CFS weights; `pods.jsonl` records the request as applied); for `MB`, memory = MB + 200 Mi and
`sizeLimit` = MB + 50 Mi; `mem_limit_mi` (writeback) sets the memory limit.

## 5. Label table

Labels are on ordered pairs (A → B), from the plan's definitions: **causal = B is computed
from A through a generating link** (a planted load path, now including cross-resource paths
and pod→pod contention), confounded = a shared driver and no generating link, spurious =
neither. Precedence composition > causal > confounded > spurious; the reverse of a
composition or causal pair is spurious. `labels.py` is this table as code; `test_realset.py`
pins its rows. **Only pairs in this table are labelled; every other pair is dropped**
(counted by `labels.py apply`).

Notation: `X.cpu`, `X.thr`, `X.psi`, `X.cont`, `X.mem`, `X.mpsi`, `X.io` =
`cpu_utilization`, `cpu_throttle_ratio`, `cpu_pressure_ratio`, `cpu_contention_ratio`,
`memory_utilization`, `memory_pressure_ratio`, `io_pressure_ratio` of pod X; bare names are
node properties; `disk.*@disk:<dev>` is node side. A pod's **own metrics**: cycler, noise,
follower `.cpu`; hog, twin `.cpu .thr`; victim `.cpu .cont .psi`; mem-wave, writeback `.mem`;
squeeze `.mpsi`; io-wave, io-read `.io`. Other metrics of a pod are siblings and excluded
(except composition by name). "over" = the wave's CPU demand (Σ min(threads, limit) of its CPU
pods + host quotas) ≥ cores − 0.5. "strong X" = X alone takes at least 0.5 core the victim
wants while it runs, under CFS weighted fair sharing (`labels.contention_deficit`): with
demands d (min(threads, limit)) and weights w (CPU requests, cgroup v2 `cpu.weight`; a pod with
only a limit has request = limit), the victim gets min(d_v, max(cores·w_v/(w_v + w_X), cores −
d_X)) — its weighted share, or what X leaves idle — and strong X ⇔ d_v − that ≥ 0.5, i.e.
both d_v + d_X ≥ cores + 0.5 (oversubscribed) **and** d_v ≥ cores·w_v/(w_v + w_X) + 0.5 (the
victim wants more than its weighted share). The pairwise share is the stricter reading: the
victim's share among every CPU-demanding cgroup of the wave, cores·w_v/Σw, is no larger.
"probe" = `psi_throttle_at_root`.

### 5.1 Pod → node (directed)

| A → B | Label | Condition / why |
|---|---|---|
| any pod metric m → node m | composition | the proposer's rule; tier 0 settles it |
| CPU role `.cpu` → `system.cpu.user` | causal | busy loops are user time |
| hog, twin `.thr` → `system.cpu.user` | **confounded** | throttling and user time are both the pod's own loop; neither computes the other |
| hog, twin `.cpu`/`.thr` → `cpu_pressure_ratio` | causal | probe or over (throttled time / run-queue stall); else excluded |
| cycler `.cpu` → `cpu_pressure_ratio` | causal | over; else excluded (a lone thread on free cores stalls nothing) |
| follower `.cpu` → `cpu_pressure_ratio` | **confounded** (`hidden_exact`) | probe and not over and the follower's own throttled share ≤ 1% (§2.3, `host_clock_excluded`): no path; the hidden host unit on its clock moves node pressure; else excluded |
| victim `.cont`/`.psi` → `system.cpu.user` | **confounded** | contended (some strong X): the contender drives both |
| victim `.cont` → `cpu_pressure_ratio` | causal | contended: the root's stall counts the victim's waiting tasks |
| CPU role → `system.cpu.iowait` | excluded | CPU load displaces iowait (review M4) |
| mem-wave `.mem` → `system.ram.free` | causal (`identity`) | |
| mem-wave `.mem` → `system.ram.used`/`.cached` | causal | the dimension that carries tmpfs (preflight); the other excluded |
| writeback `.mem` → `system.ram.free` | causal | its kept page cache is node memory |
| writeback `.mem` → disk writes (`disk.io.writes`, `system.io.out`, `disk.util.utilization`) | **confounded** | each block is written through with `conv=fsync`: the dd loop writes it to disk and leaves clean, kept cache; nothing dirty is written back from the cache, so the cache does not compute the writes — the loop drives both (review M4) |
| writeback `.mem` → `system.ram.cached`/`.used` | causal | the dimension that carries page cache (preflight probe); the other excluded |
| squeeze `.mpsi` → disk writes, `io_pressure_ratio` | **causal (mem → I/O)** | reclaim under its limit forces writeback; `label_basis: stall_as_load` |
| io-wave `.io` → disk writes, `disk.util.utilization`, `system.cpu.iowait` | causal | `stall_as_load` |
| io-read `.io` → disk reads (`disk.io.reads`, `system.io.in`), `disk.util.utilization`, `system.cpu.iowait` | causal | `stall_as_load` |
| io roles → CPU targets other than iowait | excluded | dd burns CPU |
| memory roles → CPU targets other than `system.cpu.user` | excluded | review M4 (a memory pod's own throttling can reach pressure) |
| own metric → a target of another resource it has no path to | confounded if that target's planted mover in the wave is its clock partner; spurious if the mover is a designed independent partner (beat pair, noise's partners); else excluded | node targets also have unplanted drivers |

### 5.2 Pod ↔ pod (undirected; both orders labelled)

| A ↔ B | Label | Condition / why |
|---|---|---|
| same pod, two metrics; pods of different waves | excluded | pod-internal; never concurrent |
| strong X `.cpu` → victim `.cpu`/`.cont`/`.psi` | **causal** (reverse spurious) | X's CPU takes cycles the victim needs (the victim's share falls, its stall rises); X = the contention hog by design, or any CPU pod strong enough |
| other metrics of a strong X ↔ victim; a CPU pod not strong ↔ victim in an over wave | excluded | throttling cuts both ways; only joint crowding |
| two disk-using pods (io-wave, io-read, writeback, squeeze), any metrics | excluded | one's I/O stalls the other on the shared queue (review M4) |
| one clock: own metrics of both | confounded | one wall-clock schedule |
| one clock: a throttled twin's `.psi` with the partner's own metrics or `.psi` (both orders) | confounded | not over; else excluded (the earlier one-directional row could never label an undirected pair) |
| different configurations, own metrics of both | spurious | except two CPU pods in an over wave: excluded |

### 5.3 Node side ↔ pod (undirected device pairs)

Order node → pod: spurious when pod → node is composition or causal, else the pod → node
label (confounded and spurious are symmetric).

### 5.4 Strata

Two stratum fields per record:

- `stratum` — the `eval/SCHEMA.md` names (`pod_pod_causal`, `pod_pod`, `composition`,
  `identity`, `hidden_exact`, `shared_driver`, `plain`), for reporting comparable with the
  simulated sets. They are label-defined, so several are single-class by construction;
  they are never used to select the H1 population.
- `h1_stratum` — **structural and label-blind**, one function for the simulated and the
  real sets (labelgen's `scripted.H1StratumOf`, written by `export` and `export-live`;
  `labels.h1_stratum` its port, held to a shared table): the ends' classes (workload
  subject, node side incl. disk/net/cpu devices, other subject) and whether the two metrics
  measure the same resource (`metric_resource`: cpu, memory, io, network; iowait is I/O;
  `other` matches nothing): `pod_pod_same`, `pod_pod_cross`, `pod_node_same`,
  `pod_node_cross`, `node_node`, `identity` (a pod's `memory_utilization` and
  `system.ram.free` — free/idle accounting, carved out of `pod_node_same` since 2026-11-30),
  `other`. The `pod_*` cells are exactly the cells of the two-feature rule. Full definition
  and the name → resource table: `eval/SCHEMA.md`.

| `h1_stratum` | Classes by design | In H1 |
|---|---|---|
| `pod_pod_same` | causal (contention), confounded (one clock), spurious | yes |
| `pod_node_same` | causal (load paths), confounded (throttle ↔ user, victim stall ↔ user, follower ↔ pressure) | yes |
| `pod_node_cross` | causal (squeeze), confounded (writeback cache ↔ disk writes, clock partners), spurious (beat, noise) | yes |
| `pod_pod_cross` | negatives only (no cross-resource pod → pod path is planted) | **no — single-class, reported only** |
| `identity` | causal (mem-wave, writeback → `system.ram.free`) | no — reported only |
| `node_node`, `other` | not labelled by the table (no node ↔ node or non-workload truth) | no |

H1 population = tier-1 items whose `h1_stratum` is in `labels.H1_STRATA`. Guard, decided on
label counts only before any model runs: a listed stratum whose minority class is < 5% at
the freeze is dropped from H1 (logged).

### 5.5 Uncertainties and how they are handled

1. **Stall as load.** A pod's I/O (and squeeze's memory) stall stands for its I/O load in
   the causal paths to the disk; recorded as `label_basis: stall_as_load`.
2. **PSI of throttled time** is kernel-dependent: probed per node, labels conditional.
3. **Contention below the bar.** Only a pod strong enough on its own — oversubscription and
   CFS weighted fair share both (§5) — is labelled as the victim's cause; joint crowding by
   weaker pods is excluded, not called non-causal. The weights are the CPU requests; the
   cgroup hierarchy (Guaranteed pods beside the burstable slice) is approximated by them.
   The rehearsal measures whether the designed contention is realised (§7).
8. **Writeback under fsync.** The writeback role's cache and its disk writes are labelled
   confounded, not causal: with `conv=fsync` the writes are the loop's, not the cache's.
   Only reclaim-forced writeback (squeeze) is a causal memory → I/O path.
9. **A throttled follower.** A follower whose own throttled share exceeds 1% could reach root
   PSI itself; its host-clock items are dropped (§2.3).
4. **Noise** is labelled only against pods and resources it cannot touch.
5. **tmpfs and page cache in `system.ram`** differ across Netdata versions: probed per node;
   the unmeasured dimension is excluded.
6. **Arrival steps** are random offsets per pod; arrivals at different times are different
   drivers, as in the simulated labels.
7. **First review only**, as labelgen.

## 6. Baselines, H1 population and sensitivity (proposed wording for Task 0.11)

Proposed text for the pre-registration (Task 0.11 decides; nothing here is pre-registered):

> **Real-set H1 population.** H1 is tested on the tier-1 items of the real set whose
> structural stratum (`h1_stratum`, computed from the candidate's property ids alone) is
> `pod_pod_same`, `pod_node_same` or `pod_node_cross`; each of these contains both classes by
> design. `pod_pod_cross` is single-class by design and is reported, not tested. A listed
> stratum whose minority class is below 5% at the freeze, by label counts alone, is dropped
> from the population before any model is evaluated, and the drop is logged.
>
> **Pre-registered baselines.** Reported next to every H1 result, on the same population
> and with the same clustered bootstrap: (i) the **two-feature rule** — predict negative for
> a pod↔pod candidate and, for a pod→node candidate, positive iff both metrics measure the
> same resource; (ii) a **names-blind GBT** — the H1 reference GBT's architecture and
> training, with every feature derived from property or subject names removed (evidence
> features only); (iii) the majority class. A model that does not beat the two-feature rule
> on a stratum is reported as not exceeding structure there.
>
> **Stratified reporting.** Macro-F1 is reported per `h1_stratum` and per `stratum`, and on
> the items in metric-name cells that contain both classes (names alone cannot decide them).
>
> **Sensitivity analyses** (exploratory, pre-specified): H1 recomputed (a) without items
> whose label rests on `stall_as_load` (I/O or memory pressure standing for I/O load);
> (b) without items resting on `psi_throttle`; (c) without `hidden_exact` items.

## 7. Rehearsal (4 sessions) and the session count

Purpose: measure **yields per role** — labelled H1 tier-1 items per configuration (and per
wave cross cluster), their positive share and over-dispersion — plus storage writes, PSI
probe results, validity-gate behaviour and the time to first proposal. Counts only; no model.
Rehearsal data never enter the real set (session ids `r01`–`r04`, `sessions.json`
`rehearsal`).

| Session | Machine | Wave roles (A / B / C order as generated) | Covers |
|---|---|---|---|
| `r01-rpi4` | rpi4 | contention, clock-group, mem-wave, io-read / host-clock, twins, cycler, mem-wave / beat-pair, noise, hog, io-read | every SD-safe role |
| `r02-orin8` | orin8 | A: writeback, io-wave; B: squeeze; C: io-read (+ the fixed roles) | every role |
| `r03-orin16` | orin16 | A: squeeze, io-read; B: writeback; C: io-wave (+ the fixed roles) | every role |
| `r04-rpi4` | rpi4 | as r01, new parameters | RPi4 repeat (the most different machine) |

Every role runs in ≥2 rehearsal configurations (NVMe-only roles on both Orins; the others on
3–4 sessions, both machine families).

Procedure:

1. Run r01–r04 (`collect.sh run r0k-… <dir>`), validate, export (`collect.sh export`).
   **Contention check:** `validity.json` `stats.contention_delta` — the victim's
   `cpu_contention_ratio` with the hog on (hog CPU ≥ half its peak) less with it off (≤ a
   fifth) — must be ≥ 0.10 for every contention configuration (a warning otherwise). If any
   falls short, the contention parameters (victim threads, hog limit, requests) are revised
   and the sessions regenerated before s01 (logged). The followers' throttled shares
   (`stats.follower_throttled_share`) are read the same way: above 1% on a machine type, the
   follower limit is revised before s01.
2. `labels.py yields --dataset <rehearsal dataset> --out yields.json` (counts only).
3. `power.py refit --yields yields.json --out-dir <private>` refits λ (shrunk toward the
   design values with one pseudo-configuration), π and a pooled negative-binomial dispersion,
   and reports the smallest session count (from 24 to 45, prefixes of `sessions.json`) with
   power ≥ 0.80 two-sided and at Holm step 1 two-sided, each also with the Monte Carlo lower
   bound ≥ 0.80.
4. The session count = the count with power ≥ 0.80 two-sided at unadjusted α (pre-registered
   2026-12-04: H1 is tested alone at Gate 2, so no Holm step applies; rounded up to a multiple of 3, balancing the
   machine types), recorded in the private log with the refit before session s01 runs. If
   the positive share of the H1 population leaves 30–60%, change the templates and regenerate
   with `sessions.py --from-session 1` before s01 (logged).
5. Interim: after every few sessions `labels.py summary` (counts only); if yields fall short,
   sessions are added from `sessions.json` in order; a mix change uses
   `sessions.py --from-session N` (logged). Stop at the fixed count or the 6-week cap; below
   80% at the cap ⇒ H1/H4/H5 real-set results are exploratory (plan).

## 8. Power model (`power.py`)

Logit of "classifier right" = μ_k + role effect + session effect + cluster effect + item
effect, each clustered effect with a classifier-specific part (variance f × the shared
one); role effects fixed per design draw (roles are a fixed design factor), **averaged over
32 design draws, power reported with a 95% Monte Carlo interval** from the spread of the
per-draw powers; μ_A, μ_B set analytically so population macro-F1 is 0.80 (GBT) and 0.88
(LLM). The roles per session are **read from `sessions.json`** (12 configurations + 3 wave
cross clusters per session). Per cluster, H1 items ~ Poisson(λ_role) (negative binomial
after the refit), **zero allowed**, positive with probability π_role. Base variances (logit):
role 1.5, cluster 0.75, session 0.15, item 1.0, f = 0.5; presets bracket them.
Bootstrap: 2 000 resamples per replicate (Holm's 0.5% quantile needs more than 1 000),
12 replicates per design draw.

Design values of λ (H1 items per cluster) and π (positive share), until the refit:

| Role | λ | π | | Role | λ | π |
|---|---|---|---|---|---|---|
| cycler | 1.5 | 1.0 | | noise | 0.3 | 0.0 |
| hog | 3.0 | 0.75 | | twins | 7.0 | 0.40 |
| io-wave | 2.0 | 1.0 | | clock-group | 10.0 | 0.25 |
| io-read | 1.5 | 1.0 | | beat-pair | 2.5 | 0.60 |
| mem-wave | 2.0 | 1.0 | | host-clock | 2.0 | 0.50 |
| squeeze | 2.0 | 1.0 | | contention | 7.0 | 0.65 |
| writeback | 2.5 | 0.35 | | cross (per wave) | 1.5 | 0.05 |

These counts are an upper bound on what the plan's H1 test can achieve with "best LLM"
chosen on validation data; choosing the best LLM inside each resample would need more.
