# Semantic Map

An adaptive behavioral data structure for autonomous edge orchestration agents.

The Semantic Map is the "brain" of an edge agent: a live model of one machine's state — the properties it exhibits, and how they relate. Its *structure* comes from the [Di-Select framework](../di-select/) and five empirical publications: which properties relate, and in which direction, is knowledge one machine's telemetry cannot produce. Every *number* comes from the machine itself. A freshly started agent reports that it does not know what any relationship is worth, and learns on two timescales — what is happening now, and what is normal here — without any labeling or manual tuning.

For design rationale, contract decisions, language strategy, and research connection see **[ARCHITECTURE.md](ARCHITECTURE.md)**.

> **Research context:** Core artifact for Publication P6 — *Semantic Map & Context-Aware Agent Architecture* — part of the dissertation *A Context-Aware Agentic Framework for Decentralized Edge Computing* (Tampere University, Diyaz Yakubov).

---

> **Deploying this?** Read [`OPERATING.md`](../OPERATING.md) first — security posture, footprint, systemd, monitoring.
>
> **Changing code?** Read [`DEVELOPING.md`](../DEVELOPING.md) first — install, the `dev.sh` inner loop, extension recipes, testing, and conventions. This file is the operational reference; that one is the developer guide.

## Table of Contents

- [Quick Start](#quick-start)
- [1. Project Structure](#1-project-structure)
- [2. The Agent API](#2-the-agent-api)
- [3. Running the Edge Daemon](#3-running-the-edge-daemon)
- [4. Compliance Tests](#4-compliance-tests)
- [5. Structural Initialization](#5-structural-initialization)
- [6. Coordination](#6-coordination)
- [7. PoC — Live Multi-VM Demo](#7-poc--live-multi-vm-demo)
- [8. Natural-Language Explain (`/explain`)](#8-natural-language-explain-explain)
- [9. Autonomous Candidate Review (`loops.review.level`)](#9-autonomous-candidate-review--autonomy)

---

## Quick Start

Five commands to see the live ontology end-to-end. Requires Go 1.22+. See [ARCHITECTURE.md §9](ARCHITECTURE.md#9-control-surface) for the design.

```bash
# 1. Start the daemon (edge-minimal profile, in-memory).
# domain.path loads the domain model; without it (and with no domain_spec.json found
# above the working directory) the agent runs with none. persist.file "" keeps the
# map in memory: the agent refuses to start where it cannot write the default,
# /var/lib/di-agent, which usually needs root. node.ui: true serves the console used
# in step 4; the agent is headless without it. See §3.
cd semantic-map/go
printf 'node:\n  ui: true\ndomain:\n  path: ../domain_spec.json\npersist:\n  file: ""\n' > /tmp/agent.yaml
go run ./cmd/agent -config /tmp/agent.yaml &
```

```bash
# 2. Read the backbone over HTTP
curl -s localhost:8080/graph | jq '{constructs:(.constructs|length),
                                    propositions:(.propositions|length),
                                    edges:(.edges|length)}'
# → {"constructs":2,"propositions":2,"edges":2}   with the committed domain_spec.json

curl -s 'localhost:8080/edges?from=RC&to=PS' | jq '.[] | {proposition_id, basis, effective}'
# → one edge, basis "unknown" and no effective value until telemetry arrives
```

```bash
# 3. Drive the agent from the terminal
go run ./cmd/mapctl graph                 # table view of the snapshot
go run ./cmd/mapctl edges --from RC --to PS
go run ./cmd/mapctl deprecate P1 "smoke test"   # soft-delete a proposition
go run ./cmd/mapctl history --since 1h    # audit log entries
go run ./cmd/mapctl reset RC PS           # discard evidence → back to unknown
go run ./cmd/mapctl tune "prioritize performance" # natural-language strength assertion
go run ./cmd/mapctl estimate cpu_pressure_ratio \
  --assume cpu_utilization@pod:<uid>=0.6 --without pod:<uid>   # answer, optionally under hypotheses
# <uid> is a pod's UID as it appears in GET /state — properties are named <metric_type>@<subject>
```

```bash
# 4. Open the operator console (node.ui: true; no external assets — works offline)
open http://localhost:8080/ui/            # macOS; xdg-open on Linux
# → click a property → value, confidence, influences, and "what if" estimates
# → click a relationship → the three strength layers, and which one answers
# → the drawer carries the journal, traced decisions and the discovery queue
```

```bash
# 5. Tear down
kill %1
```

Three surfaces, one daemon: `curl` for inspection, `mapctl` for scripts and headless ops, the browser at `/ui/` for watching the map move and asking it questions. The agent is headless by default; the console is served only when the spec sets `node.ui: true`. On the canvas each workload is folded into one glyph and its relationships bundled, the count on each bundle; click a workload or a bundle to open it, *fold −* on an open box folds it again, and *Fold workloads* turns folding off and on for all of them. Nothing is folded while the filter box holds a search. When `loops.relief.enabled` is on, the console opens on an **Actions** pane (a summary strip of actions, kept, reverted, predictions held, frozen workloads and refused, then each action's workload, before → after, in the action's unit, predicted against observed drop and outcome; a row opens the act and verify decisions behind it and highlights the capped workload and node pressure on the map; a change whose undo the actuator keeps refusing shows `undo failing: <error>` under its outcome and an *undo failing* tile, and a refresh that fails after an earlier one landed says the pane is not current), a **Resources** pane lists the machine (cores, memory, disk) and every consumer the map models — pods, and the units a cgroup collector's `config.units` names, such as the agent's decision model (the agent itself is always `unit:di-agent`, with no `config.units` entry) — with its CPU in cores and memory in bytes, and the rest of the system no subject accounts for, computed when shown; pod boxes carry the workload's name from `GET /workloads` and a `[throttled]` badge (`[throttled (dry-run)]` on the dry-run runtime, which changes nothing) or `[frozen]`, and with relief off the pane says so, asking `/relief` again every tenth poll so an agent restarted with relief on is noticed without a reload. All three speak the same JSON HTTP API.

---

## 1. Project Structure

```
semantic-map/
│
├── domain_spec.json            THE DOMAIN MODEL — constructs, propositions, metric routing,
│                               adjustment policy, tuner intent rules. The daemon loads this
│                               at startup (domain.path) and runs without a domain model when
│                               there is none; no construct or proposition identifier
│                               exists in any binary.
│
│  ── Python layer (the calibration pipeline — a build-time step) ──
│
├── prior_weights.json          Init-pipeline output: which propositions the agent carries, which
│                               it declines, and where it overrides a declared direction. No strengths.
├── requirements.txt            scipy (spearmanr); the pipeline's only outside dependency
├── agent.example.yaml          The agent's spec at its defaults — `agent -print-config`'s output, to copy and edit
│
├── prior_init/                 Structural initialization pipeline (Step 4)
│   ├── pipeline.py             Entry point — reads P1–P5 constants, writes prior_weights.json
│   ├── calibration.py          Construct scoring + per-proposition diagnostics (no strengths)
│   ├── constants.py            Publication constants (J/pod, mJ/op, CIS scores, …)
│   └── loaders.py              CSV / result file loaders
│
│  ── Collector plugins (out-of-process, any language) ───────────
│
├── sdk/python/di_collector.py  Python plugin SDK, stdlib only, one file: serve(setup) speaks wire
│                               protocol v1 on stdin/stdout so a plugin only says what to measure
├── sdk/python/test_di_collector.py  Its unit tests (stdlib unittest; CI runs them)
├── examples/collectors/
│   ├── loadavg/                Example exec plugin on the Python SDK: load1/5/15 per CPU and
│   │   ├── loadavg.py          PSI some avg10 for cpu, memory, io; certified in CI by
│   │   └── README.md           `mapctl collector check` (see §3)
│   └── shell/load1.sh          The shell template from docs/collectors.md §11; certified in CI
│
│  ── Go layer (edge daemon) ──────────────────────────────────────
│
├── deploy/kubernetes/rbac.yaml ServiceAccount, ClusterRole and ClusterRoleBinding the `kubernetes` runtime needs (see §3)
├── deploy/kubernetes/daemonset.yaml One agent per node: its agent.yaml, POD_UID, and the map kept on the node in /var/lib/di-agent (see §3)
│
├── scenarios/                  Scenario files for SystemScript: a synthetic system
│   │                           with known ground truth (subjects on a schedule + a
│   │                           coupled node model), loaded by
│   │                           internal/minimal/tests/scenario_files_test.go
│   ├── linear.json             One subject, sum coupling — counterfactual estimate
│   │                           against a linear ground truth
│   ├── saturation.json         Logistic coupling — counterfactual against a
│   │                           saturating (nonlinear) ground truth
│   ├── churn.json              Subjects arrive, depart and return — admission,
│   │                           staleness and retirement timing
│   ├── confounded.json         One subject drives a node property; a second
│   │                           co-varies with it without driving anything —
│   │                           both are proposed, and the map cannot tell
│   │                           which is the cause
│   └── decoupled.json          A subject the node model never reads — asserts no
│                               discovery candidate is proposed from it
│
└── go/
    ├── go.mod                  Module: github.com/DiyazY/di-agent
    │
    ├── pkg/                    Public packages — importable by agent code
    │   ├── types/types.go      Go equivalents of all Python types
    │   ├── contracts/          The contract surface — five interfaces
    │   │   └── contracts.go    Collector, Ontology, Reasoner, Proposer, Tuner + sentinel errors
    │   ├── stats/              Shared estimator primitives (concrete, NOT a contract)
    │   │   ├── stats.go        PairWindow (dedup'd ring buffer) + Pearson + EffectiveN + FisherPValue —
    │   │   │                   the one estimator statemap and the MI proposer both use
    │   │   ├── stats_test.go   Ring dedup, Pearson, Fisher p-value coverage
    │   │   └── effective_n_test.go  Lag-1 effective sample size: AR(1) false-positive share, clamps, ring order,
    │   │                            BenchmarkFoldWithPValue
    │   ├── ingest/client/      Wire face of the sample boundary for applications
    │   │   ├── client.go       Client.Push — a workload POSTs its own metrics under its own
    │   │   │                   subject, same MetricSample an in-process collector produces
    │   │   └── client_test.go  Push wire-format + EventID determinism coverage
    │   ├── collectors/         Telemetry sources from sources.collectors (concrete, NOT a contract)
    │   │   ├── registry.go     Register(type, Factory) + Build(env, entries) → Supervisor
    │   │   ├── builtin.go      The built-in types: cgroup, netdata, script, each decoding its own config
    │   │   ├── supervisor.go   Supervisor — every member each tick: timeout, fault isolation, backoff,
    │   │   │                   contract enforcement, one owner per node-level type, Status()
    │   │   ├── wire.go         Wire protocol v1 (hello, collect; strict sample decoding) shared by both transports
    │   │   ├── exec.go         ExecCollector — a plugin process speaking the protocol on stdin/stdout
    │   │   ├── http.go         HTTPCollector — a plugin reached over HTTP
    │   │   └── plugin/         plugin.Serve — the exec loop for a plugin written in Go (stdlib + pkg/types only)
    │   ├── peers/              Multi-agent coordination (concrete in v1, NOT a contract)
    │   │   ├── peers.go        Registry + Descriptor + Client (HTTP /cost, /healthz, /offers)
    │   │   └── peers_test.go   Registry + httptest client coverage
    │   ├── admission/          Map-grounded admission: offers, the decision, the outcome tracker (concrete, NOT a contract)
    │   ├── spec/               The agent's one configuration document, agent.yaml (concrete, NOT a contract)
    │   │   ├── spec.go         Spec types + Default(), Parse (defaults overlaid, ${VAR} expanded, unknown keys refused), Load, Validate, Redacted, YAML
    │   │   └── spec_test.go    Defaults, overlay, validation, redaction, round trip
    │   ├── policy/             What the agent may touch: rules over workloads, freeze always wins (concrete, NOT a contract)
    │   ├── runtime/            Runtime contract: the node's workloads and their resources (inventory only); registry + `dry-run` implementation
    │   │   └── kubernetes/     The `kubernetes` runtime: this node's pods; the `cpu.limit` actuator, a pod's CPU limit changed in place through the pod `resize` subresource
    │   ├── actuators/          Actuator contract: one action's Descriptor, Check, Read, Set; registry, the ledger, Acting, DryRun and Static
    │   │   ├── actuators.go    Descriptor + Actuator + Env + Register/Build/Names + ErrGone, ErrInvalidIdentity
    │   │   ├── ledger.go       Entry + Ledger: every change the agent holds and what it replaced; OpenLedger (atomic file) / MemoryLedger
    │   │   ├── acting.go       Acting: Apply (records the original first), Revert, Forget, Held (reconcile against the workloads listed), Unbuilt
    │   │   ├── dryrun.go       DryRun: wraps an actuator so Set changes nothing outside the process
    │   │   ├── memoryhigh.go   The `memory.high` actuator: a pod's cgroup v2 memory.high, a soft cap the kernel enforces by reclaim; Build refuses no cgroup v2, the kubelet managing memory.high (MemoryQoS), a pod memory.high it cannot read, or a tree it cannot write
    │   │   ├── writable_*.go   Whether a directory may be written (access W_OK on unix; nothing to ask elsewhere)
    │   │   └── static.go       Static: an actuator over in-memory values, the stand-in where the runtime is dry-run
    │   ├── facts/              Reading the machine's facts (concrete, NOT a contract)
    │   │   ├── facts.go        Source iface + registry; Load() into the map; the host keys
    │   │   ├── host.go         host: /proc, /sys, /etc/os-release under an optional root
    │   │   └── statfs_*.go     Disk size by statfs, where the platform has it
    │   ├── autonomy/           Autonomous candidate review (concrete, NOT a contract)
    │   │   ├── autonomy.go     Levels, thresholds, the review cycle, the tiers, decision records
    │   │   ├── registry.go     Named parts: backends, rules, tools, renderers; Build() from names
    │   │   ├── rules.go        Tier 0: Rule, composition and persistent-correlation
    │   │   ├── decider.go      Tier 1 systemone: Ollama decision models over /v1/systemone
    │   │   ├── logprobs.go     Tier 1 openai-logprobs: a general model's letter probabilities
    │   │   ├── reasoner.go     Tier 2 openai-tools: a tool-calling model reading the map
    │   │   ├── capture.go      Tier 1 capture: no model; abstains, writes renderings and snapshots
    │   │   ├── snapshot.go     TakeSnapshot: the map the read-only tools read, at one moment
    │   │   ├── tools.go        Tool, and the read-only tools over the map
    │   │   ├── openai.go       The OpenAI-compatible chat client both share
    │   │   └── evidence.go     Renderer, and the candidate's evidence as text
    │   ├── explain/            Natural-language operator surface (concrete, NOT a contract)
    │   │   ├── explainer.go    Explainer iface + Request/Response/Citation/Plan/Verdict/Usage
    │   │   ├── disabled.go     DisabledExplainer — the default; returns ErrNotEnabled
    │   │   ├── tools.go        8 READ-ONLY tools over the facade + Dispatch()
    │   │   ├── validator.go    Deterministic citation validator (Gate 1)
    │   │   ├── planner.go      Plan parse / structural validate / deterministic execute
    │   │   ├── critic.go       Critic verdict parse + prompt assembly (Gate 2)
    │   │   ├── session.go      LRU session store + tool-result cache w/ TTL + invalidation
    │   │   ├── streaming.go    NDJSON Event vocabulary + StreamingExplainer iface
    │   │   └── openai.go       OpenAI-compatible client; planner→answer→critic loop
    │   ├── semmap/
    │   │   ├── map.go          SemanticMap Go facade (includes peer registry + client)
    │   │   └── projection.go   Renders the state model onto the surfaces that predate it:
    │   │                       relationships as EdgeDescriptors (/graph, /edges,
    │   │                       /neighbors, viewer, mapctl), strengths and retirement
    │   │                       onto /propositions, the journal onto /history
    │   ├── statemap/           The state model — what THIS system exhibits (concrete, NOT a contract)
    │   │   ├── property.go     Property + Relationship + Map: kinds, lifecycle, observe, retire
    │   │   ├── learn.go        Paired estimator — relationships learn their own strength
    │   │   ├── query.go        State(Query) + Explain(id) — census-carrying views
    │   │   ├── journal.go      Bounded change log + DecisionBuilder (records inputs as read)
    │   │   ├── facts.go        Fact — what the machine is (OS, CPU, memory, disk), journalled on change
    │   │   ├── persist.go      Versioned, owner-stamped snapshots (atomic write, refuses foreign)
    │   │   └── peer.go         PeerStore — other agents' maps, labelled and never merged
    │   └── profiles/           Profile factory
    │       ├── profiles.go     Build("edge-minimal", cfg) + ontology seeding + peer wire-up (no collectors)
    │       └── state_seed.go   SeedStateMap — spec metrics/constructs → properties; structure only
    │
    ├── internal/               Implementation packages — not importable externally
    │   ├── scripted/           Synthetic collectors for demos, scenarios and tests
    │   ├── testhooks/          Hooks tests set to make production code fail where nothing else can (a ledger save); nil outside a test
    │   │   ├── collector.go    ScriptedCollector — programmable patterns (Constant /
    │   │   │                   Ramp / Step / Sine / Burst / Noisy)
    │   │   ├── collector_test.go
    │   │   ├── scenario.go     Scenario — a synthetic system with known ground
    │   │   │                   truth loaded from a JSON file in scenarios/
    │   │   ├── scenario_test.go
    │   │   ├── system.go       SystemScript — CollectorContract over a Scenario:
    │   │   │                   subjects on a schedule + a coupled node model
    │   │   ├── system_test.go
    │   │   ├── labels.go       Labels — ground truth per ordered property pair from the
    │   │   │                   coupling graph (composition / causal / confounded / spurious)
    │   │   └── labels_test.go
    │   └── minimal/            edge-minimal profile implementations
    │       ├── collector_cgroup.go   CgroupCollector   (cgroups v2, no daemon)
    │       ├── cgroup_recognise.go   Subject recognisers: pod cgroups (systemd + cgroupfs
    │       │                         drivers) and allowlisted system.slice units
    │       ├── collector_netdata.go  NetdataCollector  (Netdata HTTP API v1, include patterns
    │       │                         over chart contexts)
    │       ├── ontology.go     SpecOntology           (the declaration layer: constructs and
    │       │                                           propositions from domain_spec.json. No
    │       │                                           strengths, no history — both live on the
    │       │                                           state model)
    │       ├── reasoner.go     RuleEngineReasoner     (deterministic, blended, skips retired)
    │       ├── proposer.go     DisabledProposer       (no-op)
    │       ├── proposer_mi.go  MICorrelationProposer  (Pearson r + Fisher z p-values on the effective sample size; default via map.proposer.enabled)
    │       ├── budget.go       DerivePairBudget       (the pair budget from memory, CPUs and the tick)
    │       ├── tuner.go        RuleBasedTuner + DisabledTuner (intent rules read from the spec;
    │       │                                           default via map.tuner: true)
    │       └── tests/
    │           ├── compliance_test.go   Runs all Go compliance suites
    │           └── scenarios_test.go    End-to-end narrated scenarios (ColdStart, Convergence,
    │                                    PerKDDecisionsDiffer, DeprecationShrinksGraph,
    │                                    IdempotentReplay, AuditTrailRecordsEverything,
    │                                    CoordinationOffload — 3-agent multi-agent demo,
    │                                    ProposerNaturalDiscovery, OperatorTuneAndAuditTrail)
    │
    ├── compliance/             Go compliance test suites — one per contract
    │   ├── collector.go        RunCollectorCompliance(t, factory); RunCollectorChecks(reporter, factory)
    │   ├── reporter.go         Reporter interface, *testing.T adapter, Recorder for non-test callers
    │   ├── ontology.go         RunOntologyCompliance(t, factory)  — vocabulary + validation
    │   ├── reasoner.go         RunReasonerCompliance(t, factory)
    │   ├── proposer.go         RunProposerCompliance(t, factory)
    │   └── tuner.go            RunTunerCompliance(t, factory)
    │
    ├── pkg/profiles/
    │   ├── build_priors_test.go  Asserts structure arrives and no magnitude does, through Build
    │   └── profiles_test.go      KD validation + prior_weights.json discovery
    │
    ├── cmd/agent/main.go       Daemon binary: calls agentmain.Main()
    │
    ├── pkg/agentmain/          The daemon's body, public so a custom binary can register extra collectors
    │   ├── example_custom_test.go  Example_customCollector: blank-import a collector, call Main()
    │   ├── main.go             Main(): -config / -print-config + spec load + profile build + ListenAndServe
    │   ├── config_route.go     GET /config: the running spec, secrets redacted
    │   ├── collectors_route.go GET /collectors: each configured collector's status
    │   ├── acting.go           /workloads, /policy, /relief*: what the runtime lists, the policy that governs each, and the relief loops with their kill switch; buildActing (each lever's actuator + ledger), buildRelief (one loop per lever, one shared Budget)
    │   ├── actuators_route.go  GET /actuators: each action's descriptor and the changes the ledger holds
    │   ├── requests.go         Runtime pod memory requests: used for contention and to freshness-gate admission headroom
    │   ├── routes.go           registerRoutes + writeError + requireJSON (CSRF guard)
    │   ├── state_routes.go     /state* — query, lifecycle, journal, decisions, estimate
    │   ├── peer_state_routes.go  /state/cluster, /state/peers, /state/where + the peer poll loop
    │   ├── dto.go              Named JSON DTOs (Direction serialized as "+"/"-")
    │   ├── machine.go          The memory and CPUs the agent may use (host, or its cgroup limit)
    │   ├── static.go           //go:embed all:static + staticHandler()
    │   ├── routes_test.go      HTTP integration tests via httptest.NewServer
    │   ├── explain_route_test.go  POST /explain: 501/400/200 + NDJSON streaming
    │   ├── prompts/            Versioned LLM system prompts (loaded at startup)
    │   │   ├── explain-v2.md   Answering agent — graph semantics, tools, response schema
    │   │   ├── planner-v2.md   Planner agent — planning rules + worked examples
    │   │   └── critic-v2.md    Critic agent — what Gate 1 already covers, what only it can catch
    │   └── static/             Embedded operator console — no external assets
    │       ├── index.html      Shell: header, census strip, canvas, inspector, drawer
    │       ├── style.css       Design tokens (sign / status / provenance / ink) + layout
    │       └── js/             ES modules, served from the binary
    │           ├── app.js      Poll loop, census strip, theme, toasts, prompt dialog
    │           ├── api.js      One place that knows the routes and the error shape
    │           ├── model.js    Effective-strength precedence, value history, subjects
    │           ├── force.js    Force-directed layout (hand-rolled; no CDN)
    │           ├── graph.js    SVG canvas: properties, relationships, subject enclosures
    │           ├── charts.js   Sparkline, strength layers, diverging contributions
    │           ├── inspector.js  Property / relationship detail + counterfactual studio
    │           └── drawer.js   Journal, decisions, discovery, subjects, cluster,
    │                           backbone, ask
    │
    ├── cmd/mapctl/             CLI binary — cobra + tablewriter; speaks the daemon's HTTP API
    │   ├── main.go             cmd.Execute()
    │   ├── cmd/                One file per subcommand (graph, edges, history, strength,
    │   │                       deprecate, construct, proposition, reset, candidates,
    │   │                       recommend, simulate, watch, dot, health, peers,
    │   │                       version, tune, completion, collector)
    │   ├── client/             HTTP client + DTOs duplicated (NOT imported) from pkg/agentmain
    │   │   ├── client.go
    │   │   ├── types.go
    │   │   └── client_test.go
    │   └── render/             Output formatters
    │       ├── table.go        tablewriter wrapper honoring --no-color
    │       └── json.go         render.JSON(w, v) for --json mode
    │
    ├── cmd/labelgen/           Labelled-candidate exporter: runs scenarios through the
    │   │                       edge-minimal profile and the autonomy reviewer, records each
    │   │                       candidate at its first review (Evidence, text-v2 rendering,
    │   │                       tier 0 outcome, label) to tier0/ and tier1/ JSONL, later
    │   │                       reviews and re-proposals to reviews/, plus map snapshots
    │   │                       for tier-2 replay; serves the read-only tools and the
    │   │                       groundedness gate from a snapshot
    │   ├── main.go             `labelgen export|export-live|tools|gate` (usage in the file comment)
    │   ├── export.go           Scenario run, capture decider, records, snapshots
    │   ├── exportlive.go       `labelgen export-live`: a live session (journal + capture
    │   │                       backend's directory) to the same records, unlabelled
    │   ├── toolserver.go       SnapshotMap: the map rebuilt from a snapshot
    │   │                       (statemap.Replica), serving the review tools and the
    │   │                       Explain registry through their own code; `labelgen tools`
    │   ├── gate.go             The Explain citation validator over a tier-2 answer's
    │   │                       citations, against a snapshot, plus the study's rules
    │   │                       (numeric grounding, required citations, answer form,
    │   │                       decision binding, tool-use transcript); `labelgen gate`
    │   ├── export_test.go      confounded.json end to end; byte-identical runs over the
    │   │                       generated set; no family name in what a reviewer reads
    │   ├── exportlive_test.go  a scenario run live with the capture backend exports to the
    │   │                       simulated export's records; its snapshots answer as the live
    │   │                       map did; a broken or truncated journal is refused
    │   ├── toolserver_test.go  every served tool, replayed vs live, byte for byte at every
    │   │                       review moment; no study metadata in a response; read-only
    │   ├── gate_test.go        grounded answers pass; fabricated, wrong-valued, bare, retired-
    │   │                       as-live, uncited and event citations fail with a named
    │   │                       violation; required ends, form, decision, transcript, redaction
    │   └── testdata/scenarios/ 30 scenarios from ladder-study/gen, a few per family
    │
    └── cmd/replay/             Parquet replay binary — drives the 225 Netdata
        │                       parquets (P1–P5 dataset) into POST /ingest-sample
        ├── main.go             run / all / probe / list subcommands
        ├── parquet/            Streaming long-format reader over parquet-go v0.25.1
        │   ├── reader.go       Open + Next + Close; 4096-row batched buffer
        │   └── reader_test.go  Synthesized fixture parquets in t.TempDir()
        ├── mapping/            chart_context+metric_id+units → MetricType + normalizer
        │   ├── mapping.go      v1 table (cpu/ram/net) — cross-KD; documented at top
        │   └── mapping_test.go Table-driven (+ negative cases)
        ├── playback/           Tick-grouped replay loop with time-warp speed control
        │   ├── runner.go       Run(ctx, sender, cfg) + deterministic EventID()
        │   └── runner_test.go  httptest.Server-backed Sender; covers EventID
        │                       determinism across two replays (idempotency proof)
        │   ├── runner.go       Build a SemanticMap per KD, stream parquet rows,
        │   │                   snapshot edges. Skips HTTP — driven on pkg/semmap
        │   │                   directly. See top-of-file comment for rationale.
        │   ├── divergence.go   effective (assertion|measured|established|recent); Range,
        │   │                   sample StdDev, sorted by Range desc (most
        │   │                   discriminative first)
        │   ├── output.go       Table / JSON / CSV formatters
        │   ├── runner_test.go  Two synthesized "KDs" diverge as expected; 5-run
        │   │                   averaging differs from single-run snapshot
        │   └── divergence_test.go  Range/StdDev arithmetic, sort order, formula
        └── client/             POST /ingest-sample wrapper + DTOs duplicated
            └── client.go        from pkg/agentmain (same wire-boundary discipline as mapctl)
```

For the architectural rationale behind the multigraph, live ontology, control surface, and per-layer language strategy, see [ARCHITECTURE.md](ARCHITECTURE.md).


> **The Python contract mirror is gone.** `contracts/`, `compliance/`, `map.py`,
> `profiles.py` and `types.py` mirrored the contract surface as ABCs, on the theory that
> the Python definitions were the specification and Go implemented them. Nothing was ever
> built behind the Python side — `cloud-full` does not exist — so the mirror was a second
> definition with no implementation to keep it honest, and it drifted: it still declared
> Storage and Updater after both were deleted from Go, and its Ontology carried a strength
> and an audit log the Go interface had stopped holding. What remains of the Python layer
> is `prior_init/`, which produces `prior_weights.json` and is the one part that was doing
> real work. See ARCHITECTURE.md §4.

---

## 2. The Agent API

Three stable queries across all profiles:

### `GET /cost?task=<type>&node=<id>`

Estimates the cost of executing a task on this node. `node` may be omitted; under the default `ingest-scope=self`, any other node id than this agent's own answers `409`, naming that node's agent when it is a registered peer. The response uses the Go field names, as do `/recommend` and `/simulate`.

```json
{
  "CPUCost": 0.12,
  "ResourceCost": 0.41,
  "EnergyCost": 0,
  "LatencyEstimate": 0.33,
  "Confidence": 0.62,
  "Rationale": "...",
  "GraphPathUsed": ["..."],
  "ResourceSensitivity": 0.58,
  "PressureSensitivity": 0.41,
  "DecisionID": "...",
  "Caveats": null
}
```

### `POST /recommend`

Finds the best peer for task offloading. Answers `409` if no peer qualifies and `502` if a peer query failed. The body is an `OffloadContext` with Go field names; a snake_case key such as `task_type` is ignored, not rejected.

```json
// request
{"TaskType":"pod-scheduling","SourceNodeID":"node_1","DataSizeBytes":2048,"LatencyBudgetMs":500}

// response
{"PeerID":"node_2","ExpectedSavings":0.018,"Rationale":"...","GraphPathUsed":["..."]}
```

### `POST /simulate`

Pre-flight simulation before committing an offload. Read-only — never modifies state.

```json
// request: the wrapper keys are snake_case, the context inside is an OffloadContext
{"context":{"TaskType":"pod-scheduling"},"target_node_id":"node_2"}

// response
{
  "ExpectedLatency": 8.1,
  "ExpectedResourceCost": 0.4,
  "ExpectedEnergy": 0,
  "Confidence": 0.55,
  "GraphPathUsed": ["..."],
  "P95Latency": null,
  "P95ResourceCost": null,
  "RiskFlags": null
}
```

`P95*` is `null` on `edge-minimal` — requires Gaussian descriptors (`edge-standard` upward). An empty `Caveats` or `RiskFlags` is `null`, not `[]`.

### `POST /tasks` · `POST /offers` · `GET /tasks`

Admission. `POST /tasks` submits a workload to any node: it decides from its own map, and on a decline offers it to each registered peer in id order through their `POST /offers` until one accepts. The submitter starts the workload on `accepted_by` under `name`; the agent never starts it.

When a domain has both a map and a usage prediction, the one with the better calibration record decides once each has 5 outcomes, else the map prediction; the decision records this as `basis_chosen_by` (`calibration` or `default`) per domain.

```json
// POST /tasks request (also the POST /offers body, which adds "chain")
{
  "name": "web",
  "image": "nginx:1.27",
  "arch": ["amd64", "arm64"],
  "demand": {
    "cpu":    {"value": 0.5, "source": "declared"},
    "memory": {"value": 268435456, "source": "measured on node_2", "arch": "arm64"}
  }
}

// POST /tasks response: 200 whether or not anyone accepted (accepted_by null)
{
  "at": "2026-11-05T12:00:00Z",
  "name": "web",
  "accepted_by": {"node": "node_2", "url": "http://node_2:8080"},
  "decision_id": "admit-1762344000-7",
  "chain": [
    {"node": "node_1", "url": "", "decision_id": "admit-1762343000-3", "verdict": "decline",
     "reason": "cpu_contention_ratio would reach 0.1420 on the map basis, above exit 0.1000"},
    {"node": "node_2", "url": "http://node_2:8080", "decision_id": "admit-1762344000-7",
     "verdict": "accept", "reason": "every domain stays at or below its exit level"}
  ]
}

// POST /offers response: one hop
{"node": "node_2", "url": "", "decision_id": "admit-1762344000-7", "verdict": "accept", "reason": "…"}

// GET /tasks: this node's recent submissions (newest first, at most 200), its own
// answers counted by verdict (local and for peers), the accepts awaiting an outcome
// (oldest first), the outcomes of the accepts it made (newest first), and admission
// prediction counts plus paired error summaries for the retained outcomes
{
  "submissions": [ /* as POST /tasks returned them */ ],
  "answered": {"accept": 3, "decline": 9, "already_asked": 1},
  "prediction": {
    "decisions": 4, "basis_evaluations": 8, "by_basis": {"map": 3, "usage": 5},
    "accepted": 3, "declined": 1, "changed_by_prediction": 1,
    "outcome_errors": {
      "outcomes": 2, "paired": 3,
      "map": {"mean_absolute_error": 0.012},
      "usage": {"mean_absolute_error": 0.021}
    }
  },
  "pending": [{"name": "api", "accept_id": "admit-1762344000-11", "accepted_at": "…",
               "arrived": true, "subject": "pod:9c1e…"}],
  "outcomes": [
    {"name": "web", "accept_id": "admit-1762344000-7", "outcome_id": "admit-1762344000-9",
     "subject": "pod:3f2a…", "result": "held", "at": "…",
     "lines": [{"domain": "cpu_contention_ratio", "observed_rise": 0.01,
                "map_rise": 0.02, "map_err": 0.01, "usage_rise": 0.03, "usage_err": 0.02, "breached": false}]}
  ]
}
```

- `demand` keys are `cpu` (cores) and `memory` (bytes); `source` is `declared` or `measured on <node>`; `arch` is the GOARCH a measurement was taken on; `capped: true` marks a CPU measurement taken under a relief cap.
- `verdict`: `accept`, `decline` (including `already pending`, `already running here` for a name the runtime lists on this node, and `workload list unavailable: <err>`), `unreachable` (the peer could not be asked, answered a verdict not in this list, or answered without a decision id; `reason` is the error; a peer that timed out, or a submission whose request was cancelled, may have accepted, so the walk stops there and `reason` starts `outcome unknown, walk stopped:` — check that peer's `GET /tasks` before submitting again; a refused connection or failed lookup goes on to the next peer) or `already_asked` (the node is already in the chain; no decision).
- A hop's `url` is empty for the node that answered it locally; otherwise `<url>/state/decisions/<decision_id>` reproduces that node's decision. An outcome's `accept_id` is the accept it judges, whose decision holds both predictions.
- `result`: `held`, `breached`, `confounded` (with `reason`: another workload moved, the admitted workload no longer reporting, a stale reading, or `dropped at the pending cap` when a 33rd accept pushed out the oldest) or `not_arrived`. `observed_rise` is from the accept-time pressure the predictions were made from. Rises and errors, `observed_rise` included, are present on `held` and on `breached` from a reading only, and absent rather than 0 on an unscored line; a domain relief acted on during the window is `breached` with `relief_acted: true` and `peak` (relief's reading when it acted), unscored, even when other workloads moved (relief capping one frees CPU the others take).
- `answered` is the decline rate beside the outcomes: only false accepts can be observed, since a declined workload never runs.
- `outcome_errors.paired` is the shared sample count for both mean absolute errors, counted per domain line with both errors present. `outcomes` counts retained outcomes containing at least one such paired line; one-sided errors are excluded.
- `prediction` counts offers that passed the relief-phase and `statemap.Map.Admit` gates and reached prediction. `basis_evaluations` and `by_basis` count only per-domain map and usage predictions with the inputs needed to calculate them; missing inputs and memory-headroom gates are excluded. `changed_by_prediction` counts a decline only when every failing domain failed because a map or usage projection exceeded its exit threshold. A separate failure from missing inputs or memory headroom excludes the offer, even if another domain's projection also exceeded exit. `outcome_errors` compares map and usage mean absolute errors on the same scored lines from the outcomes currently retained (at most 200); confounded and otherwise unscored lines are excluded. These counters and outcomes are in-memory and reset on restart.
- `400` on a malformed offer (no `name`, an unknown resource, a negative or non-finite value, a field the offer does not have, or data after it) with nothing recorded; decoding is strict because a misspelt `value` would read as a zero demand; `415` without a JSON content type.

### `POST /ingest-sample`

Feed one typed `MetricSample` to the facade's `IngestSample`. The daemon records
the observation as a property, recomputes whatever derives from it, and folds it
into every relationship incident to that property — the same path an in-process
collector uses. A body over 1 MiB answers `413`.

```json
{"node_id":"master","metric_type":"cpu_utilization","value":0.71,
 "timestamp_unix":1703208286,"event_id":"replay:idle_run1:master:system.cpu:idle:0"}
```

`timestamp_unix` omitted or `0` is the time the request arrived.

Five more fields are optional and let a producer describe what it is reporting:

| Field     | Type          | Meaning                                                                 |
| --------- | ------------- | ------------------------------------------------------------------------ |
| `subject` | `str`         | Empty for a node-level reading; `<kind>:<identity>` (e.g. `pod:1234`) to scope it to something other than the node itself |
| `unit`    | `str`         | The unit the value is expressed in                                       |
| `range`   | `[lo, hi]`    | The value's declared bounds                                              |
| `chart`   | `str`         | The series the producer computes together from one reading, as parts of one whole (a stacked Netdata chart, one `/proc/stat` line) — not series that are merely drawn together, such as received and sent. Series of one chart and one subject whose pair reaches \|r\| ≥ 0.99, and holds within its sampling error of it, are an arithmetic group: discovery reports them once instead of proposing them |
| `part_of` | `str`         | On a sample with a subject: the node-level metric type the subject's quantity is summed into (a physical disk's `disk.io.writes` into `system.io.out`). A candidate from it to that type is marked `composition`, as one against the node metric of the same name already is. Send it on every sample it applies to: a sample without it withdraws the declaration. `400` without a subject or when it is not a metric type |

A malformed `subject` (not `<kind>:<identity>` over `[A-Za-z0-9._:-]`) returns `400`.
`metric_type` need not be one of the values the domain specification routes: an
unrouted type, or any sample carrying a non-empty `subject`, is still recorded as a
property and answered `202`, not `400`:

```json
{"recorded": true, "routed": false, "metric_type": "queue_depth", "subject": "pod:1234",
 "note": "scoped readings are not routed: recorded as a property of the subject, not summarised by any construct"}
```

A routed, unscoped sample is acknowledged with `204 No Content`. This is the
public-API entry point for out-of-tree collectors — the parquet replay tool in
particular speaks only this endpoint.

### Pushing application metrics

A workload on the node can be an instrument of its own state. It pushes samples to
the agent under its own subject with a declared unit and range; the map admits them
beside the resource properties the cgroup collector observes for the same subject.

```go
c := client.New("http://127.0.0.1:8080", os.Getenv("NODE_NAME"), "pod:"+os.Getenv("POD_UID"), "app:transcoder")
ack, err := c.Push(ctx, client.Metric{Type: "queue_depth", Unit: "items", Range: [2]float64{0, 100}}, float64(len(queue)), time.Now(), nil)
```

`Push` refuses a malformed subject or metric type, an empty unit or an empty range before
sending, naming the field. The `Ack` says whether a construct summarises the reading
(`Routed`, the 204 case) or it was recorded as a property nothing summarises (202, with
the agent's `Note`) — for a scoped subject always the latter, and for a node-level push
the way a mistyped metric type shows up.

`NODE_NAME` and `POD_UID` come from the downward API (`spec.nodeName`, `metadata.uid`). In Python:

```python
import hashlib, json, time, urllib.request
def push(base, node, subject, source, metric, unit, rng, value):
    at = int(time.time())
    eid = hashlib.sha256(f"{source}|{node}|{subject}|{metric}|{at}".encode()).hexdigest()[:16]
    body = json.dumps({"node_id": node, "metric_type": metric, "value": value, "timestamp_unix": at,
                       "event_id": eid, "subject": subject, "unit": unit, "range": rng}).encode()
    req = urllib.request.Request(base + "/ingest-sample", body, {"Content-Type": "application/json"})
    urllib.request.urlopen(req, timeout=5).read()
```

### `GET /collectors`

Each collector in `sources.collectors`, in list order, with what it has done so far.
Read-only: collectors are configured in the spec, not over HTTP.

```json
{"interval_ms":10000,
 "collectors":[
  {"name":"cgroup","kind":"type","type":"cgroup","state":"ok",
   "last_success_unix":1761160000,"last_error":"","last_error_unix":0,
   "samples":51234,"violations":12,"violation_kinds":{"flood":12},"ownership_drops":0,"restarts":0,
   "backoff_until_unix":0,"available":["cpu_utilization","..."]}]}
```

`kind` is `type` (a built-in), `exec` or `http`; `type` is the built-in's name and empty
otherwise. `state` is `starting` until the first successful collect, `ok` after one,
`unhealthy` when the call succeeded but the collector's source did not answer (its
`Health`; `last_error` is the reason; no backoff, it is asked every tick and is `ok` on
the first healthy answer), and `backoff` after an error, panic or timeout, until `backoff_until_unix` (1 s doubling to
5 min, reset by a success), and `stuck` while a call that outlived its timeout has not
returned — the member is skipped until it does, and its return is then recorded as a
fault at that moment (`backoff`, a fresh `backoff_until_unix`, `last_error` saying how it
ended). `interval_ms` is `sources.interval` in milliseconds. `violations` counts samples dropped for breaking the collector contract (a
malformed or duplicate sample in a plugin's reply, an invalid metric type, subject or
`part_of`, no unit, a foreign `node_id`, a unit or range that changed, an invalid
`available` entry); `ownership_drops` counts node-level samples dropped because an earlier
collector in the list owns that type; `restarts` counts an exec plugin's process restarts,
after a fault or after the plugin exited on its own between ticks.
`violation_kinds` breaks `violations` down by reason; `flood` counts samples beyond the 16384 a member may deliver in one tick — the first 16384 are kept, the rest dropped.
With no collectors configured the list is `[]`.

### `GET /candidates`

Lists Proposer candidate edges pending review. `?status=all` lists every candidate the
proposer has emitted, first-seen first, each with its current `Status` and, when deferred,
its `Reason`; `?status=confirmed`, `rejected` or `deferred` lists one status of them
(`mapctl candidates --status all`). Any other value is `400`. Without the history, a
candidate an operator rejected and one never proposed look the same.

```json
[{"CandidateID":"cpu_utilization@pod:a->cpu_pressure_ratio","FromID":"cpu_utilization@pod:a","ToID":"cpu_pressure_ratio",
  "Direction":0,"MIScore":0.91,"PValue":0.002,"PBar":0.011,"NObservations":40,"DeploymentsSeen":0,"Status":"pending",
  "Undirected":false,"Kind":"","Caveats":null},
 {"CandidateID":"cpu_pressure_ratio<->cpu_utilization","FromID":"cpu_pressure_ratio","ToID":"cpu_utilization",
  "Direction":0,"MIScore":0.88,"PValue":0.004,"PBar":0.011,"NObservations":40,"DeploymentsSeen":0,"Status":"pending",
  "Undirected":true,"Kind":"","Caveats":null}]
```

`Status` is a name — `pending`, `confirmed`, `rejected` or `deferred` — and a deferred
candidate carries `Reason`: `grouped` when an arithmetic group took it over (its pair links
the group, or an end joined a group it does not represent); `bar` when its p-value no
longer clears the corrected bar, because more pairs came to be tested beside it; `weakened`
when its `|r|` fell below the threshold by more than one standard error of Fisher's z
(about 0.82 for the 0.85 default over a full window), so the evidence it was emitted on no
longer holds; a pending candidate inside that margin stays pending and shows its current `|r|`;
`untested` when its pair was displaced from the pair budget, so
its numbers stopped being updated (it re-enters if the pair is tested again and still clears
the threshold); `cap` when the proposer's pending cap deferred it (provisional;
it re-enters when it outranks a pending candidate), `operator` when `/defer` did (it
stands) or `agent` when the agent deferred it (it returns to pending once its evidence
moves). A rejected candidate carries `operator` or `agent` the same way: only an operator's
rejection is permanent for the session; an agent's returns to pending once the sign or kind
changes, or `|r|` moves by more than two standard errors of Fisher's z, since the review.
`Direction` is `0` for positive, `1` for negative: the sign, not the orientation.

`Review` is the latest review, `null` until there is one: `By` (`operator`, `rules`,
`decision-model`, `reasoning-agent`, or `intervention` when the relief loop's own verified
actions created or promoted the relationship the candidate proposed), `Model`, `Tier`, `Action` (`confirm`, `reject`,
`defer`, or `undecided` when no tier was sure enough or the map refused what it settled on: the candidate keeps its status, pending or deferred by the proposer, and is reviewed again when its evidence moves),
`Applied` (false when the autonomy level let the reviewer only suggest), `DecisionID` (the
record at `GET /state/decisions/{id}`; none for an operator), `At`, and the candidate's
`MIScore`, `NObservations`, `Direction` and `Kind` when it was reviewed.
`Association: true` means an approval records symmetric co-variation, not a causal
direction. The discovery fields are `PersistentWindows` (completed consecutive
qualifying windows), `PersistencePairs` (fresh pairs in the current window), and
`PersistenceWindowSize` (pairs per full window). Reviews are reconsidered when the
evidence materially changes or persistence crosses its approval threshold, not after
every additional qualifying window.

`Undirected` is `true` for two node-level properties or two subjects' properties:
correlation does not say which drives the other, so `FromID`/`ToID` are just the pair in
lexicographic order and the id uses `<->`. `Kind` is `composition` when the source is part
of the target by definition (a pod's CPU against node CPU, or a source whose producer declared it `part_of` the target), `same-metric` for two
subjects' readings of one metric, where a shared driver is the likelier explanation, and
`same-subject` for two metrics of one subject (a capped pod's CPU and its throttling),
which often hold together by construction.
`Caveats` lists what the proposer could not check, such as an end with no declared range.
`PValue` is the Fisher p-value of `MIScore` on the window's effective sample size, which
is smaller than `NObservations` when the readings are autocorrelated, so it cannot be
recomputed from `NObservations` alone.
`PBar` is the p-value bar the candidate cleared at its last update: Benjamini–Hochberg at
`map.proposer.fdr` over every pair being tested, so the more pairs are tested the more
evidence a candidate needs. It is `0` when the correction is off.

`GET /state` relationship entries and the edges returned by `GET /graph` and `GET /edges`
include `association: true` for symmetric associations. Such an edge has no causal
orientation or effective strength and is excluded from estimates, counterfactuals,
intervention learning, and actuation. It is separate from the directional relationships
listed under `influenced_by` and `influences` in model tools.

How many pairs are being tested is in `GET /state`, not here: an empty list means only
that no *tested* pair has cleared the threshold.

```json
"discovery": {"budget": 7989, "properties": 39, "eligible_pairs": 741, "tested_pairs": 741, "idle_pairs": 0,
  "tested_by_class": {"node<->node": 36, "subject->node": 270, "subject<->subject": 435},
  "displaced": 0, "groups": [{"chart": "system.cpu", "representative": "user", "members": ["system", "user"]}],
  "fdr": 0.05, "p_bar": 0.0021, "p_values_tested": 741}
```

`budget` is `map.proposer.max_pairs` as resolved at start (`0`: no limit). When
`tested_pairs` is below `eligible_pairs` the budget is rationing: the most variable
properties get pairs first, and `displaced` counts pairs dropped to make room.
`idle_pairs` are tested pairs with an end not observed within the pair window: they still
hold budget, are displaced first, and go when the property retires. `groups` are the
arithmetic groups found; only each `representative` is paired outside its group. `p_bar`
is the bar a candidate's p-value must be at or under now, at false-discovery rate `fdr`
over the `p_values_tested` pairs being tested — arithmetic links aside, and counting a
pair without enough readings yet as a test that found nothing. The block is absent when the
proposer is off.

Review via `POST /candidates/{id}/confirm`, `/reject`, or `/defer`. Confirming an undirected
candidate needs a body naming the end it runs from, `{"from": "cpu_utilization"}`
(`mapctl candidates confirm <id> --from cpu_utilization`); without one, or with a property
that is not an end, the answer is `400` and the candidate keeps its status. A confirmation
whose declaration the map refuses (an opposite-sign edge already there) answers `500` and
puts the candidate back as it was, pending or deferred by the proposer;
a confirmed candidate cannot be rejected or deferred — retire the relationship instead.
`confirm` takes a pending candidate or one the proposer deferred (`cap`, `untested`,
`grouped`, `bar`, `weakened`); one the operator or the agent deferred or rejected, or one
already confirmed, answers `409`. The review loop's rules read the same set, so a
composition candidate withdrawn before a cycle reached it is still confirmed by rule.

### Full endpoint table

The five summaries above are the original control-plane queries. Phase 1 of the control-surface work added 14 endpoints for graph introspection, ontology mutations, candidate review, meta probes, and the embedded UI. All Phase 1 endpoints return JSON on both success and failure; mutation POSTs require `Content-Type: application/json` (lightweight CSRF mitigation — see [ARCHITECTURE.md §9](ARCHITECTURE.md#9-control-surface)). `POST /recommend` and `POST /simulate` require it too, and answer `400` with that JSON error without it.

| Verb | Path                                | Body / params                                            | Since    |
| ---- | ----------------------------------- | -------------------------------------------------------- | -------- |
| POST | `/ingest-sample`                    | `MetricSampleRequest`                                    | replay   |
| GET  | `/cost`                             | `?task=&node=`                                           | existing |
| POST | `/recommend`                        | `OffloadContext`                                         | existing | `409` when no peer qualifies or none are registered; `502` if no peer qualifies and a peer cost query failed |
| POST | `/simulate`                         | `{context, target_node_id}`                              | existing |
| GET  | `/candidates`                       | `?status=all\|pending\|confirmed\|rejected\|deferred` (default pending) | existing |
| GET  | `/graph`                            | —                                                        | Phase 1  |
| GET  | `/edges`                            | `?from=&to=`                                             | Phase 1  |
| GET  | `/constructs`                       | —                                                        | Phase 1  |
| GET  | `/propositions`                     | —                                                        | Phase 1  |
| GET  | `/history`                          | `?since=` (RFC3339 or duration)                          | Phase 1  |
| GET  | `/neighbors`                        | `?node=`                                                 | Phase 1  |
| GET  | `/healthz`                          | —                                                        | Phase 1  |
| GET  | `/version`                          | —                                                        | Phase 1  |
| POST | `/ontology/strength`                | `{proposition_id, strength}`                             | Phase 1  | `404` when the proposition is declared but not modelled here |
| POST | `/ontology/deprecate`               | `{proposition_id, reason}`                               | Phase 1  | `404` likewise |
| POST | `/ontology/construct`               | `{construct_id, name, description}`                      | Phase 1  |
| POST | `/ontology/proposition`             | `{proposition_id, from, to, direction:"+"|"-"}` | Phase 1 |
| POST | `/agent/reset`                      | `{from, to}`                                             | Phase 1  |
| POST | `/agent/tune`                       | `TuneRequest{intent, operator?}`                         | Step 7   | Map natural-language intent to proposition strength adjustments |
| POST | `/candidates/{id}/confirm`          | optional `{from}`; required for an undirected candidate  | Phase 1  |
| POST | `/candidates/{id}/reject`           | path only                                                | Phase 1  |
| POST | `/candidates/{id}/defer`            | path only                                                | Phase 1  |
| GET  | `/config`                           | —                                                        | spec     | The spec the agent runs on (`agent.yaml` over the defaults), secrets shown as `[redacted]`; so are each collector entry's non-empty `config` block and `exec.args`, and an `http.url`'s userinfo and query (its fragment is dropped) |
| GET  | `/collectors`                       | —                                                        | collectors | `{interval_ms, collectors:[…]}`: `sources.interval` in milliseconds and each configured collector's state, counters and declared types, in list order; see [`GET /collectors`](#get-collectors) |
| GET  | `/workloads`                        | — each workload the runtime lists: `subject, name, labels, resources, can, policy`; `resources` by name, `cpu` in cores and `memory` in bytes, each `{request, limit}` (`null` when not set); `can` by action, why that action cannot apply to the workload, `""` when it can; `policy` the effective policy (`frozen`, `frozen_by`, `rule`, `settings`) | runtime  |
| GET  | `/actuators`                        | `?subject=pod:x` optional — each action the agent can take: `action`, `built: true`, `descriptor` (`action, kinds, resource, unit, capacity, min, relieves, usage, describe`) `held`, the ledger's entries this agent manages and gives back (this node's: `action, subject, decision_id, original, original_set, applied, expires, node_id`; `original_set` false: there was no setting to give back; an entry written ahead of its change and not yet settled also has `pending: true`, `set_at` (when it was written; its `settle` runs from then) and, for a further step, `prev_applied`, `prev_set`, `prev_decision_id`, `prev_expires`), and `unmanaged`, the ledger's entries of the action nothing in this agent gives back, each an entry with `why`: another node's (`recorded by node X; this agent is Y; not managed`), never adopted, and, on a dry run on a runtime that can change the system, a real run's changes still in force (`held by a real run and not given back while dry_run is on`). After them, one row per action the ledger holds changes of and no lever runs (relief off, or its lever removed): `action`, `built: false`, `held: []` and those changes under `unmanaged` (`no lever runs for this action`), no `descriptor` and no `can` (OPERATING.md §10). Start logs a warning for every unmanaged entry. With `subject`, `held` and `unmanaged` are that workload's and each built action adds `can` (`""` when it can apply); `404` when the runtime has no such workload | actuators |
| GET  | `/policy`                           | `?subject=pod:x` — the effective policy for one workload, `settings.cooldown` a Go duration (`"10m0s"`) as in `/workloads` and `/config`; `400` without `subject`, `404` when the runtime has no such workload | runtime  |
| GET  | `/relief`                           | — `{"levers": [...]}`, one relief loop per lever in `loops.relief.levers` order, each with its `action`, `phase`, `paused`, `runtime`, `dry_run` (true when the lever decides and records and its actuator changes nothing: `loops.relief.dry_run`, or `runtime.kind: dry-run`), `in_flight`, `actions`, `kept`, `reverted`, `refused`, `predictions_held`, `stuck` (changes in force whose undo the actuator has refused, or whose setting it cannot read; absent when none), `unread` (the ledger's changes whose setting the actuator could not read at the latest reconcile, including the pending entry of a change in flight that has not read back, and a step that never took whose setting cannot be read again before it is settled (with `reconcile_error` set and nothing new applied to that workload until it reads; the lever goes on with the others), each `entry`, `error` and `attempts`: kept untouched, never stepped, retried every tick, and given back from the ledger's record once expired and closed once that reads back as the original, `given_back` true meanwhile; a given-back change that goes through and still does not read back as its original is set again at most 3 more times, waiting twice, four and eight times the loop's interval, then left for an operator, still listed, its `error` saying so (a Set refused outright backs off the same way without counting); one that reads back as another writer's value is closed as `gone`, saying so; absent when none), `reconcile_error` (why the latest reconcile failed — the listing failed or held no workload while this node holds changes, or the ledger could not be saved; while it lasts every change of the lever is listed under `unread` with it, nothing new is applied, and one past its expiry is still given back through its subject; or, with the reconcile otherwise done, why a step that never took could not be read again — only that workload is held; absent otherwise), `cooling` (workloads this lever will not act on before the time given, whichever lever's cooldown that is) | relief   |
| GET  | `/relief/actions`                   | — every lever's actions, newest first by `acted_at` (at most 200 per lever; `entry.action` says which lever), each with its `plan` (`subject, from, to, unit, predicted, estimate_id, basis, rule, effect`: usage `from` and the setting `to`, in `unit`; `effect` the learned factor the prediction was scaled by), `entry` (the ledger's record, as in `/actuators`: `original` is the setting before the agent's first step), `verify_id` (the decision that judged it; absent until verified), observed drop, `outcome` (`kept`, `reverted`, `released`, `expired`, `floored` (the workload's floor rose above the cap, which was given back), `gone`, `manual`, or `not_applied`: the change still read as before once `settle` had passed, never took, and its hourly action was given back), `shares_at_act` (every workload's share when it acted, against which the outcome is checked for confounding), and, for a change whose undo the actuator has refused, `revert_attempts` (refusals since its latest step) and `last_error` (the latest one); the undo is retried every tick and its first refusal is journalled once, as a `relief-stuck-*` decision | relief   |
| POST | `/relief/actions/{id}/revert`       | JSON content type — undo one action in force, on whichever lever holds it, and cool its workload down; outcome `manual`; `404` for an id no lever holds in force | relief   |
| POST | `/relief/pause`                     | JSON content type — every lever stops making changes; verifying, reverting a failed action and expiry go on; journalled as `relief.paused` (and `/relief/resume` as `relief.resumed`) with actor `operator`; answers as `GET /relief` | relief   |
| POST | `/relief/resume`                    | JSON content type — undo pause, on every lever            | relief   |
| GET  | `/groups`                           | —                                                        | groups | The node's topology: `groups` (`id`, `name`, `source`, `members`, `consumers` — whether the map holds the group's sums as `cpu_utilization@group:<name>` and `memory_utilization@group:<name>`) and `parents` (a container's or a `veth`'s pod) |
| GET  | `/autonomy`                         | —                                                        | autonomy | The reviewer's level, models, thresholds and counts (`waiting`: due candidates passed over for an inactive end; `due`: those with active ends, the work a cycle can act on); with `decision.backend: capture`, a `capture` object (`dir` — the capture directory's path on the host —, `reviews`, `snapshots`, `bytes`, `max_bytes`, `full`, `dropped`, `inconsistent`, `errors`, `last_error`); `{"level":"off"}` without one. `GET /state` carries the same status under `autonomy`, `capture` and its host path included |
| GET  | `/peers`                            | —                                                        | Step 4.9 |
| POST | `/peers`                            | `{url, note?}`                                           | Step 4.9 |
| DELETE | `/peers/{id}`                     | path only                                                | Step 4.9 |
| POST | `/peers/{id}/trust`                 | `{value}`                                                | Step 4.9 |
| POST | `/tasks`                            | `Offer` — submit a workload; this node decides, then offers it to each peer in id order until one accepts: `{at, name, accepted_by, decision_id, chain}`, `accepted_by` null when nobody did. See [admission](#post-tasks--post-offers--get-tasks) | Admission |
| POST | `/offers`                           | `Offer` with `chain` — a peer's offer, answered as one hop `{node, url, decision_id, verdict, reason}`; never forwarded | Admission |
| GET  | `/tasks`                            | — `{submissions, answered, pending, outcomes}`: recent submissions with their chains, this node's answers by verdict, its accepts awaiting an outcome, and their outcomes | Admission |
| POST | `/explain`                          | `{question, session_id?, use_planner?, use_critic?, stream?, max_iterations?, max_tool_calls?}` | Explain v1/v2 |
| GET  | `/ui/...`                           | — the web console; only with `node.ui: true`, `404` otherwise | Phase 2B |
| GET  | `/state`                            | `?kind=&status=&min-confidence=&related-to=&id=&subject=` — `kind` and `status` (`active`, `stale`, `unobservable`, `retired`) repeat or take a comma list; an unknown value is `400`. When identity is enabled, `X-Di-State-Challenge` requests an `X-Di-State-Signature` response; a malformed challenge returns `400`. `pace` and `pace_since` say the attention level (`base` or `slow`) and when it last changed. Counts carry `properties_unobservable`, the properties whose collector is down. Carries `discovery`, the pair budget and how far it rationed, and `calibration`, each prediction basis's record (n, mean error, mean absolute error, hit rate) | State model |
| GET  | `/state/properties/{id}`            | path only; `Accept: text/plain` renders the neighbourhood; `410` with `{id, retired_at, forgotten: true}` for a property forgotten after 24 h retired | State model |
| POST | `/state/properties`                 | `Property`                                               | State model |
| DELETE | `/state/properties/{id}`          | `?reason=&actor=` — `reason` required                    | State model |
| GET  | `/state/relationships`              | `?from=&to=` — each relationship carries `regime` and `regime_since` when its recent layer differs from its established one | State model |
| POST | `/state/relationships`              | `Relationship` — `learned` and `intervened` provenance are refused and `composition` is ignored (only a confirmed composition candidate sets it); relationships carry `interventions` (agreed, null, confounded counts) once the agent has acted on them | State model |
| DELETE | `/state/relationships/{id}`       | `?reason=&actor=`                                        | State model |
| POST | `/state/relationships/{id}/strength` | `{strength, actor?, reason}` — `reason` required        | State model |
| GET  | `/state/estimate`                   | `?target=[&id=][&assume=<property>=<value>]*[&without=<subject|property>]*` — answer from the map, optionally under hypotheses (`without=group:<name>` takes every member away); `id` names the decision (default `est-<incarnation>.<n>-<target>`); returns a decision id; `answer.sensitivity_low/high` and each influence's `contribution_low/high` are the point ± one Fisher-z standard error of each learned strength at its window size (whole range under 4 pairs; none for an assertion) | State model |
| GET  | `/state/journal`                    | `?since=&limit=` — events, each with its `seq`, plus `incarnation` and `seq`: the journal's high-water, the last number handed out to an event or a decision-id ticket, so it may exceed the last returned event's `seq`; carries `log: {file, bytes, indexed, corrupt_lines, foreign_lines}` when `persist.file` is set | State model |
| GET  | `/state/decisions`                  | `?kind=&limit=` — `kind` keeps one decision kind          | State model |
| GET  | `/state/decisions/{id}`             | `?chain=1` → `{decision, cites, cited_by}`; `410` only when neither the journal nor the log holds it; `500` when the log indexes it but cannot be read or the line does not verify; a log hit carries `from: "log"` (and `cited_by: null` on a chain: the log has no reverse index). `inputs.pace` is the pace the decision was taken at | State model |
| GET  | `/state/decisions/{id}/explain`     | path only — the decision and the chain it cites as plain text, rendered from the records alone (no model); `410`/`404`/`500` as the JSON route; a log hit ends with `source: log` | State model |
| POST | `/state/sweep`                      | —                                                        | State model |
| GET  | `/state/cluster`                    | — this node and every peer, unmerged                     | Peer state |
| GET  | `/state/peers`                      | — per-peer owner, age, census, last error                | Peer state |
| GET  | `/state/peers/{id}`                 | path only                                                | Peer state |
| POST | `/state/peers/refresh`              | — poll every peer now                                    | Peer state |
| GET  | `/state/where`                      | `?property=` — per-node answers, deliberately not averaged | Peer state |

When `loops.relief.enabled` is false every `/relief*` route is `404` with `relief is not enabled in the spec`. `/workloads`, `/policy` and `/actuators` answer either way, but no actuator is built: `/actuators` lists only the ledger's changes, under `unmanaged` in `built: false` rows (`[]` when it holds none), and each workload's `can` is `{}`. The mutating relief routes refuse a body without `Content-Type: application/json` with `400`, as every other mutating route does.

`POST /explain` returns `200` with an `ExplainResponse`, `422` with `{error, response}` when the answer failed a gate after `max_iterations`, `501` when `explain.provider: none`, and `application/x-ndjson` instead of JSON when `stream:true`. See [§8](#8-natural-language-explain-explain).

JSON error shape for Phase 1 endpoints:

```json
{"error": "Content-Type must be application/json"}
```

The five pre-Phase-1 endpoints keep `http.Error`'s plain-text error body for backward compatibility.

---

## 3. Running the Edge Daemon

**Prerequisites:** Go 1.22+, `linux/arm64` for RPi4.

```bash
# Build for RPi4
cd semantic-map/go
GOOS=linux GOARCH=arm64 go build -ldflags "-s -w" -o agent-arm64 ./cmd/agent   # -s -w strips symbols: advisable on edge devices, since client-go makes the binary roughly 36 MiB without it

# Deploy
scp agent-arm64 pi@192.168.1.x:/usr/local/bin/agent

# Run on RPi4, described by a file (see below)
agent -config /etc/semantic-map/agent.yaml

# Run locally (development): the defaults, with a domain model, the map kept in /tmp
printf 'domain:\n  path: ../domain_spec.json\npersist:\n  file: /tmp/di-agent/state.json\n' > /tmp/agent.yaml
go run ./cmd/agent -config /tmp/agent.yaml
```

The HTTP server reads a request header within 10 s and the whole request within 30 s.

### The agent is described by `agent.yaml`

The agent takes its whole configuration from one YAML document. There are two flags and no others:

| Flag | Meaning |
| ---- | ------- |
| `-config <path>` | The spec file. Empty runs the defaults. |
| `-print-config` | Print the effective spec as YAML (the file over the defaults) and exit. |

The file overlays the defaults, so it names only what it changes. A key the agent does not know is refused at startup, because a misspelt threshold that silently keeps its default is a setting that describes nothing. `${VAR}` in a value is replaced from the environment, so a secret stays out of the file (`explain.api_key: ${EXPLAIN_API_KEY}`). A variable that is not set is refused at startup, naming every one missing, rather than read as empty; one set to the empty string is empty. `$$` is a literal `$`, and any other `$` is kept as written, so a password or a pattern survives. Variables are expanded in values after the file is read, never in keys' structure or comments: what a variable holds is the value it stands for, not more YAML, and a plain value is typed afresh (`enter: ${ENTER}` with `ENTER=0.3` is a number; quote it to keep a string). In a flow mapping (`{api_key: ${KEY}}`) the braces end the value, so quote it there: `{api_key: "${KEY}"}`. This replaces the old `EXPLAIN_API_KEY` fallback, which the agent no longer reads on its own, and the `AUTONOMY_*_API_KEY` variables likewise: name them in `loops.review.decision.api_key` and `loops.review.reasoning.api_key`.

`agent -print-config` prints every setting with its default, and [`agent.example.yaml`](agent.example.yaml) is that output. Copy it and delete what you do not change. A running agent shows the spec it runs on, secrets redacted, at `GET /config`.

```yaml
# agent.yaml: a k0s node polling its local Netdata
node:
  id: node_1
profile:
  kd: k0s
  priors: /etc/semantic-map/prior_weights.json
sources:
  collectors:
    - name: cgroup
      type: cgroup
    - name: netdata
      type: netdata
      config: {url: http://localhost:19999, collapse: false}
loops:
  review:
    level: full
```

Lists are YAML lists, durations are Go durations (`10s`, `2m`, `0s`), and the old `-flag=false` booleans are plain `true`/`false` values. Three lists replace rather than extend their defaults: `sources.collectors` written in the file is the whole set of collectors (naming Netdata alone drops the default cgroup entry); `policy.rules` written in the file **replaces** the default rules (it does not append to them), so copy the default freeze rules from `agent -print-config` before adding your own — at start the agent logs `policy: policy.rules replaces the default rules and has none to freeze where …` for each default freeze rule (the `di-agent/freeze` label, and the critical priority classes) the effective rules no longer cover; `facts` likewise names the fact sources outright (`facts: []` reads none). `loops.relief.levers` replaces its default too, but a lever in it names only what it changes: it starts from the default lever for its action, so `levers: [{action: cpu.limit, enter: 0.4}]` keeps every other `cpu.limit` threshold. A `floor` is per action and not a list: `policy.defaults.floor` and a rule's `floor` name actions, each with `min` (in the action's unit: cores for `cpu.limit`, bytes for `memory.high`), `of_original` (a share of the workload's setting before the agent's first change) or both, and every action and bound one leaves out is the default's, so a rule's `floor: {cpu.limit: {min: 0.5}}` keeps `cpu.limit`'s `of_original: 0.5` and the whole `memory.high` floor. The defaults are `cpu.limit: {min: 0.1, of_original: 0.5}` and `memory.high: {min: 67108864, of_original: 0}`. The keys these replaced, `loops.relief.cpu` and `floor.cpu_cores`, are refused.

Values that cannot be what was meant are refused at startup, every one named. In the policy: an `allow` or `deny` entry or a `floor` key that is not an action (`cpu.limit`, `memory.high`, or `evict`, which no runtime performs and the defaults deny), in the defaults or any rule, since a misspelt deny would deny nothing; a floor bound out of range (`min` below zero, `of_original` outside [0,1]); and a `match.kind` that is not a workload kind (`pod`, `container`, `unit`, `app`), since a misspelt kind would match nothing. In relief, each lever is checked and named by its index (`loops.relief.levers[1].exit`): an empty `action`, two levers with one action, a lever whose action has no default lever (`loops.relief.levers[1] cpu.limt: unknown action (known: cpu.limit, memory.high)`), and, with relief enabled, a lever whose actuator cannot be built on this node (`loops.relief.levers[1] memory.high: memory.high needs cgroup v2: …`) refuse start, as do relief enabled with no lever and a lever whose action has no `policy.defaults.floor`; `expiry` must be longer than `settle`, or a change would be given back before it is judged. `min_effect` is a planning floor: a step whose predicted drop in pressure is below it is not taken. A step is then judged against its own prediction: kept when the observed drop is at least half the predicted one, reverted otherwise; a change taken up after a restart is always kept, as its baseline was read with the cap in force.

### The runtime and the relief loops

The agent changes the system it models only through a `runtime`, and only when `loops.relief.enabled` is true (the default is off). Admission (`POST /tasks`, `POST /offers`) uses the relief levers as its domains and adds no flags: with relief off it declines every offer (`no admission domains`), and dropping a lever from the list drops that domain. Set `node.id` explicitly on every node: cloned VMs share a hostname, and a node whose id is already in an offer's chain answers `already_asked`. It runs one relief loop per lever in `loops.relief.levers`: a lever is an action and the thresholds it acts on, the pressure it relieves being the one its actuator names (`GET /actuators`). The defaults hold two: `cpu.limit`, relieving `cpu_contention_ratio`, and `memory.high`, relieving `memory_contention_ratio`; naming the list in the file replaces it, so `levers: [{action: cpu.limit}]` turns the memory lever off. The actuators are built only while relief is enabled, so with relief off `GET /actuators` lists no built action and `GET /workloads` has an empty `can`. A change the ledger holds for an action no lever runs is not given back by anything: start logs a warning for each, and `GET /actuators` shows it under `unmanaged` in a `built: false` row. So is one another node recorded (a ledger file shared or copied between nodes): it is never adopted, warned of, and shown under `unmanaged`. The loops share one budget: `max_actions_per_hour` is one count for every lever (a rule's own `max_actions_per_hour` is the limit for its workloads, against that one count), and a workload one lever acts on is cooling down for every other lever for its `cooldown`, so two levers never stack changes on one workload; the lever that acted may still step its own change. The action and the hold on the workload are reserved together, in one step, before the change is made, so a lever ticking at the same moment cannot take the workload while the first change is still going through; a change whose Set fails keeps the action and the hold: one that reads back changed is adopted, and any other is left pending, since a request the client gave up on may still land; it is read again every pass, committed if it lands, and settled as `not_applied` once it still reads as before `settle` after it was written (the entry's `set_at`), which gives the action back; meanwhile nothing is planned on its workload. Each lever has at most one action in flight. `runtime.kind` is `dry-run` (changes are recorded in memory and nothing is touched; the default; `cpu.limit` acts there on every workload but the agent's own, limited or not); `kubernetes` acts on this node's pods (below); there `runtime.kubeconfig` is a kubeconfig file (empty means the in-cluster service account) and `runtime.node` is the node's name in Kubernetes, defaulting to `node.id`. What may be touched is `policy`, shown at `GET /workloads` and `GET /policy`.

```yaml
# relief on dry-run: the loop decides, records and verifies; nothing is changed
node:
  id: node_1
runtime:
  kind: dry-run
loops:
  relief:
    enabled: true
    interval: 15s       # how often every lever's loop looks
    # dry_run: true     # unset: a dry run exactly when runtime.kind is dry-run
    levers:
      - action: cpu.limit
        enter: 0.25     # CPU contention (stall less own throttling) that starts relief, held for enter_for
        exit: 0.10      # contention below which stepping stops, held for exit_for; caps stay until expiry
      - action: memory.high
        enter: 0.08     # memory stall of a pod within its request, not limiting itself
        exit: 0.03
        min_effect: 0.01
        step: 0.25      # each step lowers memory.high by a quarter of what the pod uses
actuation:
  ledger: ""            # "": actions.json beside persist.file
policy:
  defaults:
    floor:
      cpu.limit: {min: 0.1, of_original: 0.5}   # never below 0.1 cores, nor half the original limit
      memory.high: {min: 67108864}              # never below 64 MiB
```

The trigger is the node's CPU contention, `cpu_contention_ratio`: the share of time a pod waited for CPU it was owed and another pod held — PSI stall less the pod's own throttling, counted only for a pod getting less than its weighted fair share of the pods' CPUs (a pod past its share waits on its own threads, and capping a neighbour cannot help it) — not CPU utilisation, and not `cpu_pressure_ratio`, which counts a pod held back by its own limit as pressure. A node can be fully used and not contended, and the loop acts only on the waiting. It comes from the cgroup collector with subjects on (the default).

The memory lever's trigger is `memory_contention_ratio`: the worst memory stall (PSI `some`) of a pod promised memory (not BestEffort) that is not limiting itself (its `memory.events` `high` and `max` did not rise; a pod whose `memory.events` delta is unknown is left out) and is within its memory request. It is 0 only when no pod is promised memory or every promised pod was read this window; with some unread only a stall above 0 is reported, since a 0 releases caps. The requests are listed from the runtime at start and every 30s (`memory requests: listed from runtime … every 30s` in the log); a listing that fails keeps the last requests and is logged once. On `dry-run` there are none, and the condition is dropped. `memory.high` acts on a pod using more than its request, by lowering the pod's cgroup v2 `memory.high`: a soft cap the kernel enforces by reclaiming and throttling the pod's allocations, never by killing it, and given back by writing `max`. It is never `memory.max`. On a real runtime it needs cgroup v2 at the cgroup collector's `config.root` and the kubelet's MemoryQoS off, or start is refused; [OPERATING.md, Memory relief](../OPERATING.md#10-memory-relief) has how to check and what is written.

`loops.relief.dry_run` unset is the runtime's say: a dry run exactly when `runtime.kind` is `dry-run`. Set `true` on `kubernetes`, the loops decide, record and verify against the real pods while every actuator is wrapped so that nothing is changed, the ledger is kept in memory, and no outcome is evidence; the on-disk ledger, when it exists, is read without ever being written, so a real run's changes still in force are not taken for the kubelet's (memory.high), are warned of at start, are shown under `unmanaged` at `GET /actuators`, and are not given back until a real run starts again (a corrupt one refuses start); `false` on `dry-run` is refused, since that runtime changes nothing.

Every change the agent holds is in its ledger, shown at `GET /actuators`: the file `actuation.ledger` names, or, left empty (the default), `actions.json` beside `persist.file` (`/var/lib/di-agent/actions.json` when `persist.file` is empty). With relief enabled and not a dry run, a ledger that cannot be written, or holds an invalid entry, refuses start, naming its path; with relief off the agent changes nothing and still shows what the file holds: its valid entries are warned of and listed under `unmanaged`, and each invalid one is named in a start warning by index and reason; keep it on persistent storage, as it is what lets a restarted agent give back what it changed. On a dry run the ledger is in memory.

The hourly limit (`max_actions_per_hour`) survives a restart: changes the agent takes up from the ledger count toward it from the time the journal says they were made, or from the restart when the journal no longer has them. Cooldowns do not, except that a change taken up holds the other levers off its workload for its cooldown from when it was made: they are per process lifetime, so a restarted agent may act on a workload that was cooling down.

Outcomes teach the map — interventions on relationships, each workload's learned effect, candidates settled — only on a runtime that really changes the system, never on `dry-run` (ARCHITECTURE §16, "Learning from outcomes"). At start the agent logs `relief: <action> acting every <interval> through runtime <name>` for each lever, with `, as a dry run` when it is one. Watch it with `curl localhost:8080/relief` and `curl localhost:8080/relief/actions`; stop it making changes with `curl -X POST -H 'Content-Type: application/json' localhost:8080/relief/pause`. Every other lever key is in [`agent.example.yaml`](agent.example.yaml).

#### The `kubernetes` runtime

```bash
# once per cluster: the agent's ServiceAccount (`di-agent`, namespace kube-system), the ClusterRole and the binding
kubectl apply -f deploy/kubernetes/rbac.yaml
# one agent per node; set `image` first, as no image is published
kubectl apply -f deploy/kubernetes/daemonset.yaml
```

The DaemonSet keeps the map on the node, in `/var/lib/di-agent` (a `hostPath`), so it survives the pod being restarted or upgraded; a drain sends SIGTERM and the agent saves before it exits. The node's filesystem is mounted read-only at `/host`, where the agent reads the node's cgroups, pod logs and facts (`facts[].root: /host`), so the map describes the node and not the container. It tolerates every taint, so control-plane and tainted nodes run an agent too, and ships with `loops.relief.enabled: false`. With relief on, the memory lever needs the cgroup tree writable and refuses start on the read-only `/host` mount, except on a dry run (`loops.relief.dry_run: true`), which never writes.

The agent's own pod must carry its UID in `POD_UID`, from the downward API, or the agent refuses to start in-cluster: it is how the agent recognises itself among the pods it may cap.

```yaml
env:
  - name: POD_UID
    valueFrom: {fieldRef: {fieldPath: metadata.uid}}
```

Run from a host with a `kubeconfig` and no `POD_UID`, it starts and logs that its own pod cannot be recognised.

```yaml
node:
  id: worker-1            # a pod with this node name; or set runtime.node
runtime:
  kind: kubernetes
  kubeconfig: ""          # empty: in-cluster; else a kubeconfig path
```

It needs Kubernetes 1.33 or later, where a pod's CPU limit can be changed in place (the `resize` subresource): the container is not restarted. `POD_UID` (above) marks the agent's own pod, which no rule may touch. Every API request times out after 30s, and a relief pass, or a manual revert, gives up on the runtime after `loops.relief.interval` (at least 10s). The role grants `list` on `pods` and `patch` on `pods/resize`, and nothing else; nothing is written to the pod but its limit. Note that `patch` on `pods/resize` is cluster-wide in RBAC: Kubernetes cannot scope it to a node. The agent only ever resizes pods on its own node. A workload is a pod on this node, named by its bare pod name, with `k8s/namespace` as a label. Pods that cannot take a CPU cap are listed with the reason in `GET /workloads` (`can["cpu.limit"]`); see ARCHITECTURE §16.

### The state model

The map holds what the system exhibits and how those properties relate, updated by
every sample, queryable and traceable.

```bash
# what is this system doing right now
# (counts carry properties_active, properties_stale, properties_unobservable, properties_retired, ...)
curl -s localhost:8080/state | jq '.counts'

# what the machine is: OS, CPU, memory, disk, read at startup
curl -s localhost:8080/state | jq -r '.facts[] | "\(.key)\t\(.value) \(.unit // "")"'

# how many property pairs discovery is testing, of how many it could
curl -s localhost:8080/state | jq '.discovery'

# how the map's own predictions have fared, per kind and basis: n outcomes, mean
# signed error (predicted - observed), mean absolute error, share of verdicts right
curl -s localhost:8080/state | jq '.calibration'

# one property, readable in a terminal
curl -s -H 'Accept: text/plain' localhost:8080/state/properties/RC

# every cost answer is grounded in the map and carries its trace
curl -s 'localhost:8080/cost?task=placement' | jq '.ResourceCost, .DecisionID, .Caveats'
curl -s localhost:8080/state/decisions/$(curl -s 'localhost:8080/cost?task=placement' | jq -r .DecisionID) \
  | jq '.revision, .properties_read, .relationships_read'

# the same decision and the chain it rests on, as prose (no model)
curl -s localhost:8080/state/decisions/<id>/explain

# or ask about any property
curl -s 'localhost:8080/state/estimate?target=PS&id=why-slow' | jq '.answer, .influences, .caveats'

# lifecycle
curl -s -X DELETE 'localhost:8080/state/properties/gpu_util?reason=device+removed&actor=me'
curl -s -X POST localhost:8080/state/sweep | jq
curl -s 'localhost:8080/state/journal?limit=10' | jq '.held, .dropped'

# does the graph assert a direction this machine keeps contradicting?
curl -s localhost:8080/state | jq '.counts.relationships_sign_suspect'
curl -s localhost:8080/state \
  | jq '.relationships[] | select(.sign_suspect) | {label, from, to, sign, effective, basis, sign_conflicts, sign_agreements}'
```

**The strength layers.** A relationship reports `recent` (the fast EMA; `/edges`
calls it `ema_weight`), `established` (the long-run learned baseline), `measured` (what
the agent's own interventions on the pair observed: the mean drop in the target per unit
drop in the source), `assertion` (an operator's override), the `effective` value the
agent reasons with, and `basis` naming which layer that came from — assertion, then
measured, then established, then recent. Read `effective`: `recent` is the fastest-moving
layer and answers only when none of the others exists. `effective` and the pointer layers are **absent rather than
zero** when they do not exist, because zero is the claim that a relationship is worth
nothing and absence is not that claim. `strength_se` is a half-width: one Fisher-z standard error of the learned strength at its window size, mapped back to the strength scale (1, the whole range, under 4 pairs; none for an assertion); the interval is the point ± `strength_se`.

```bash
# what each relationship is worth, and on what basis
curl -s localhost:8080/edges \
  | jq '.[] | {proposition_id, basis, effective, measured, established, assertion, ema_weight, n_observations}'

# relationships the agent has no measurement for yet
curl -s localhost:8080/edges | jq '[.[] | select(.basis == "unknown") | .proposition_id]'
```

Nothing seeds a magnitude. A freshly started agent reports `basis: "unknown"` for every
relationship and no `effective` value at all; strengths appear as pairs accumulate.
`established` needs roughly 1000 pairs — about two workloads, or half an hour at 1 Hz —
so it survives restarts by design rather than by accident.

**Sign-suspect relationships.** A relationship whose declared sign the machine
contradicts holds zero strength — the estimator's gate treats a correlation of the
opposite sign as evidence *against* that relationship, which is what lets two opposed
claims over one pair separate. The cost of that design is a reporting ambiguity: zero
strength also describes a relationship on a quiet system, and only one of the two is a
bug. `sign_conflicts`, `sign_agreements` and `sign_suspect` on each relationship, and
`counts.relationships_sign_suspect` in the census, are what tell them apart. A
relationship is flagged when at least 30 pairs have been folded in and 60% or more of
them contradicted its sign; a sign that is merely regime-dependent lands near 50% and
is not flagged, because that is a fact about the system rather than a wrong
declaration. Flagging is not the only effect: once the flag holds over three windows of
pairs (`map.pair_history` each, 180 at the default 60), the agent retires a non-asserted
relationship with `retired_reason` `sign-contradicted`; an asserted one is only flagged,
and so is one with `composition: true` (confirmed from a composition candidate: a part and
its whole need not move the same way, because the other parts move too).
Investigate a flagged relationship as a defect in the specification —
usually a direction inherited from a framework that phrased its outcome in the opposite
polarity to the construct it is now attached to (see ARCHITECTURE §5 on polarity).

Beside `persist.file` the agent keeps `journal.ndjson`: one line per journal event, each with the node id, incarnation, sequence and a sha256 digest; decisions are flushed to disk as they are recorded, everything else within a second; it rotates at 64 MiB keeping one previous generation. A decision the bounded journal has evicted is still answered from it.

`counts.readings_out_of_order` and `counts.readings_future` count readings the map refused: one older than the property's last reading, judged on the agent's monotonic clock, and one more than `map.pair_window` ahead of the agent's clock. A refused reading changes nothing, does not reach discovery, and is not an error to the producer.

A metric the specification never declared still becomes a property: `/ingest-sample`
answers 202 with `routed:false` rather than rejecting it, because a reading the system
produced is not a typo to discard, and the journal records the admission. Silence
marks a property stale (`map.stale_after`) and optionally retires it (`map.retire_after`);
a property whose collector is in backoff or stuck is `unobservable` instead, not stale,
and is never retired while the collector is down; it becomes active on its next
observation. A derived property with no active member is `unobservable` when a member
is, stale otherwise. A property retired for 24 hours is forgotten (kept while a live
relationship still references it): removed from the map and the
snapshot, with a tombstone kept a day more, so an old decision id still resolves to
"retired" and the snapshot stops growing with pod churn. `map.admit: false` closes the
model for a deployment that wants that.

**The pace.** The agent has two attention levels and no setting for them. After ten minutes in which every relief lever is calm, no accept awaits its outcome, no candidate is due for review and no property was admitted, it goes `slow`: collection, review, persist and group refresh run at a quarter of their cadence. An offer (`POST /tasks`, `/offers`), an operator mutation (any request other than GET, HEAD or OPTIONS, a pushed sample `POST /ingest-sample` excepted: that is telemetry) or a newly admitted property returns it to `base` at once, and a loop already sleeping at the slow cadence is woken and resumes at its base interval; a lever leaving calm, a pending accept or a due review does so at the next one-minute check. The change is journalled as `pace.changed` with its reason, and every decision records the pace it was taken at. The sweep keeps wall-clock time, so staleness means the same at both paces; relief, admission tracking and peer polling keep their own cadence. If `sources.interval × 4` would reach `map.stale_after`, the agent logs once at start and never slows. A restart starts at `base`. An unclean exit under `slow` can lose up to four `persist.interval`s; a clean shutdown saves as before.

### One agent per machine

The map is node-local: each agent models the machine it runs on, and its graph holds
that machine's evidence. `node.id` is its identity (falling back to the hostname),
and the default `node.ingest_scope: self` rejects telemetry labelled with another
machine's ID rather than folding it in. Every map is stamped with its owner, so a
property is attributable once state crosses a node boundary, and a snapshot copied
from another host is refused instead of adopted as local history.

Each example below keeps the map in `/var/lib/di-agent/state.json`, the default; run as a user who cannot write there, add `persist: {file: ""}` to keep it in memory, or name a writable path.

```bash
# A deployment: one agent per node, modelling that node
# agent.yaml: node: {id: node_1}
agent -config agent.yaml

# Replaying a whole testbed into one daemon — an aggregate, not a deployment
# agent.yaml: node: {ingest_scope: any}
agent -config agent.yaml
```

`node.ingest_scope: any` exists for exactly that replay case and logs a startup warning:
the resulting edge weights are means over machines that may be different physical
systems. `GET /cost?node=X` returns 409 when X is not this agent, pointing at that
machine's own endpoint when it is a known peer.

### Asking other nodes

A node-local map means any question wider than one machine is a question for other
agents. Each agent fetches its peers' maps (`peers.state_poll`, default 30s) and holds
them under the owner each peer reported.

```bash
# agent.yaml: node: {id: node_1}, peers: {urls: [http://node_2:8080]}
agent -config agent.yaml

# this node and every peer, side by side
curl -s localhost:8080/state/cluster | jq '.cluster.self_id, .cluster.peers | keys, .stale_peers'

# who has this property, and what do they say it is
curl -s 'localhost:8080/state/where?property=cpu_utilization' | jq '.holders'
# → [{"node":"node_1","local":true,"value":0.15,…},
#    {"node":"node_2","local":false,"value":0.88,"age_seconds":1.8,…}]

curl -s localhost:8080/state/peers | jq            # who, when, how much, last error
curl -s -X POST localhost:8080/state/peers/refresh # poll now instead of waiting
```

Peer state is never merged into the local map. A property with the same ID on two
nodes describes two systems, and folding them together would make every "this system"
answer a claim about some union of machines. So answers stay per node and are not
averaged — the reason to ask several nodes is to be able to pick one.

Three failure modes are reported rather than smoothed over. A peer that answered
before and cannot be reached now keeps its last snapshot and is listed under
`unreachable`, because during a partition that snapshot is all this agent has. An
address that never identified itself appears under `silent` and does not become a node,
since inventing one from a URL would put a machine that may not exist into the cluster
view. And a snapshot older than `peers.state_stale` (default 90s) is labelled history
rather than withheld.

### How relationships learn

A relationship advances on a *pair*: both endpoints observed within
`map.pair_window` (default 15s). What it learns is `|r|`, the correlation
magnitude over the last `map.pair_history` pairs, on `[0, 1]`. It is folded twice from the
same pairs: a **recent** estimate at `profile.alpha` (default 0.20, memory ≈ 5 pairs) and an
**established** baseline at `profile.alpha_slow` (default 0.001, memory ≈ 1000 pairs,
bias-corrected). `Effective()` picks between them by authority rather than by arithmetic
— an operator assertion first, else what the agent's interventions measured, else the
established baseline, else the recent estimate, else `unknown` — and `basis` on every
edge names which one answered.
When the recent estimate sits outside the established one's band (two standard errors
of Fisher's z at the pair window's effective size, since the paired values are
smoothed) for a full window of folds running, the edge reports `regime: true` and
`regime_since`, and every decision that reads it carries a "present differs from
established" caveat; a window of folds back inside clears it.

```bash
# agent.yaml
#   profile: {priors: ../prior_weights.json, kd: k0s}
#   map: {pair_window: 15s, pair_support: 8, pair_history: 60}
agent -config agent.yaml
```

Two consequences worth knowing before reading a number off `/edges`:

- **One endpoint moving proves nothing.** A stream that drives `cpu_utilization` and
  nothing else leaves every relationship at `basis: unknown` with confidence 0, however
  long it runs. That is the honest report: the magnitude of a construct is not a
  measurement of how strongly it influences another. The same holds for a *constant*
  endpoint — a correlation over a flat series is undefined, and the estimator declines to
  move rather than reporting a coefficient it did not measure. On this testbed the NUC
  control plane exhibits exactly that: its cpu stall-pressure reads identically zero, so
  nine full workloads leave it with no baseline at all.
- **A contradicted sign is distinguishable from silence, and only because it is
  counted.** A relationship whose declared sign the machine refutes collects pairs, has
  each one rejected at the gate, and holds a strength of zero — which is also what a
  relationship on a quiet system holds. Every relationship therefore carries
  `sign_agreements` and `sign_conflicts`, exposes a conflict share, and is flagged
  `sign_suspect` past 30 pairs at 60% conflict. Once that holds over three windows of
  pairs the agent retires it (`retired_reason` `sign-contradicted`) unless an operator
  asserted it or it is a composition (`composition: true`), in which case it stays active and flagged; a re-declared relationship is
  not retired again while the flag holds, but is if the flag clears and returns; the census of every view reports how many
  relationships the machine persistently refutes. This is not hypothetical: two of the
  four propositions an earlier specification carried sat in that state on every cluster,
  and nothing in the aggregate metrics showed it.

- **Two claims over one pair learn the same number.** Where a specification declares both
  directions over a construct pair, both relationships receive the same pairs and Pearson
  correlation is symmetric, so their magnitudes agree to four decimals. Direction comes
  from the declaration and is not inferred; what the pair gives the Reasoner is a
  sensitivity for each construct's own cost term, not two independent measurements.

`map.pair_window` is a tolerance, not smoothing: collectors sample on independent
grids (`system.*` on 0, 5, 10 …, PSI on 2, 6, 12 …), so without it no pair ever forms.
`map.pair_support` is how many pairs a relationship needs before its strength moves at all
— below that, `n_observations` stays at zero, because confidence has to keep reporting
that nothing has been learned. There was a `-relational` flag here selecting between
this estimator and one that moved an edge on any single sample; only this reading was
defensible, so the choice went. See ARCHITECTURE.md §5 for what it does and does not
claim.

`domain.path` is optional. The daemon carries no constructs, propositions, metric
routes, adjustment bounds or tuner keywords of its own. Without `domain.path` it
searches upward from the working directory for `domain_spec.json`, and if there is
none it runs **without a domain model**: every observed property is still admitted,
subjects are still modelled, relationships are still discovered and estimates still
answered, but nothing is routed into a construct, and `GET /cost`, `POST /recommend`,
`POST /simulate` and `POST /agent/tune` answer `501` saying so. `domain.path: none`
runs without one even when a `domain_spec.json` sits above the working directory — the
search will otherwise find a stray copy in a home directory. The startup log states which
mode the agent is in and, when a model is loaded, the file it came from. A `domain.path` path that does not load is an error,
not a fallback. When you do deploy a specification, treat it as part of the
release: two daemons on the same binary and different specifications are different
agents. The daemon also refuses a stray argument after its flags (a spec path
given without `-config`, or `-print-config false` written with a space), because
Go's `flag` package stops parsing at the first one and would drop it and every
flag after it without a word.

### Replay (Netdata parquet datasets)

`cmd/replay/` drives the dissertation's 225 Netdata parquets
(`multidimensional-analysis/data/raw/{kd}/{test}_runN.parquet` — five KDs ×
nine test types × five runs) into the daemon's `/ingest-sample` endpoint at
a configurable speed. This is how the real-data convergence story is
reproducible from a single command:

```bash
./dev.sh build                                     # also produces /tmp/semantic-map-replay
./dev.sh start

./dev.sh replay list                               # inventory of parquets on disk
./dev.sh replay probe --kd k0s --test idle --run 1 # unique chart_context triples
./dev.sh replay run --kd k0s --test idle --run 1 --speed 0    # max throughput
./dev.sh replay run --kd k0s --test idle --run 1 --speed 60   # 60× compression
./dev.sh replay all --kd k0s --speed 0              # all 9 test types × 5 runs
```

Each row whose `(chart_context, metric_id, units)` matches the v1 mapping
table becomes one HTTP POST to `/ingest-sample`. The `EventID` for a row
is `sha256("replay:" + parquet + ":" + hostname + ":" + chart_context + ":"
+ metric_id + ":" + relative_time)[:16]` — deterministic, so replaying the
same parquet twice cannot inflate `n_observations`. The end-to-end
idempotency proof lives in `cmd/replay/playback/runner_test.go`
(`TestRunner_EventIDsAreDeterministicAcrossRuns`).

Mapping table (cross-KD; see `cmd/replay/mapping/mapping.go` for the
single-row normalizer per triple):

| `chart_context` | `metric_id` | `MetricType` | Normalizer |
| --- | --- | --- | --- |
| `system.cpu` | `idle` | `cpu_utilization` | `1.0 - value/100.0`, clipped to `[0,1]` |
| `system.ram` | `used` | `memory_utilization` | `value / hostRAM`, host total from testbed (master=64 GiB, RPi4=8 GiB) |
| `system.net` | `InOctets` | `network_rx_bps` | `value * 125 / 125e6` — kilobits/s → bytes/s → fraction of a 1 Gbps link |
| `system.net` | `OutOctets` | `network_tx_bps` | `|value| * 125 / 125e6` (Netdata reports outbound as signed-negative) |

Every normalizer lands on `[0,1]`, which is required rather than tidy: the
divergence measure is defined on that interval and an out-of-range value clips,
freezing the affected edge while aggregates keep looking healthy. The reference
capacity (1 Gbps) is a property of the testbed, so a deployment on a different
link must change it or its network-derived weights will not be comparable.

Rows outside the table (Netdata's own `netdata.workers.*` self-monitoring,
disk/inode contexts, per-core `cpu.cpu` channels, …) are silently dropped
by the playback layer. Extending the table later is a contained change in
`cmd/replay/mapping/mapping.go`; the runner and CLI need no edits.

#### Cross-KD compare — removed

`replay compare` built one SemanticMap per distribution in a single process, fed each
its own parquets, and printed a per-edge × per-KD divergence table. It is gone.

The reason is scope rather than mechanics. Cross-distribution comparison is not a goal
of this work — the Semantic Map is about giving one agent a defensible model of one
system — and the tool's own documentation had to open by warning that its table was not
a comparison of Kubernetes distributions, because the parquets are controlled benchmark
runs rather than deployment behaviour. A measurement instrument whose output has to be
labelled "do not read this as what it looks like" is better removed than maintained.

`replay run`, `replay all` and `replay probe` remain: they stream a real dataset into a
running daemon over HTTP, which is how the map gets exercised with telemetry that has
the shape of the real thing.

---

**Reference: every setting, by its path in `agent.yaml`.** Each default is what the flag it replaced defaulted to; `agent -print-config` prints them all.

| Setting               | Default          | Description                                                              |
| ------------------- | ---------------- | ------------------------------------------------------------------------ |
| `profile.name`          | `edge-minimal`   | Deployment profile name                                                  |
| `node.addr`             | `:8080`          | HTTP listen address                                                      |
| `profile.alpha`            | `0.2`            | EMA decay factor                                                         |
| `profile.convergence`      | `500`            | Observations until confidence = 1.0                                      |
| `profile.min_trust`        | `0.5`            | Minimum peer trust score for offloading                                  |
| `profile.priors`           | `""`             | Path to `prior_weights.json` from the initialization pipeline. Supplies structure only — which propositions to instantiate and in which direction |
| `profile.kd`               | `""`             | KD running on this node (`k3s`/`k0s`/`k8s`/`kubeEdge`/`openYurt`). Validated against the artefact's `distributions` list; the daemon refuses to start on a name that is not there. It no longer selects a magnitude — two agents differing only in `profile.kd` answer identically until telemetry arrives. |
| `sources.interval` | `10s`            | How often the autonomous collection loop ticks the collectors in `sources.collectors`; at least `1s`, since timestamps are whole seconds. Set to `0s` to disable the loop (only manual `POST /ingest-sample` then updates the model). |
| `sources.collectors` | `[{name: cgroup, type: cgroup}]` | The ordered list of telemetry collectors. A list in the file replaces the default, it does not add to it; `[]` runs none (only `POST /ingest-sample` then updates the model). Order is ownership priority: a node-level metric type (no subject) is taken from the earliest-listed collector that has emitted it, and the same type from any other collector is dropped and counted (`ownership_drops` in `GET /collectors`); subject-scoped samples have no owner. Every collector runs under a supervisor: one that errors, panics or exceeds its timeout loses only its own samples for that tick and backs off (1 s doubling to 5 min), and a sample that breaks the collector contract is dropped and counted. A member in backoff or stuck marks the properties it last produced `unobservable`; every admitted sample carries the member name as its source. A list the agent cannot build — an unknown type, a config key the collector does not know, a plugin that does not complete its hello (an exec plugin has 30 s, or its `timeout` if longer, to start and answer it, and the same again at each restart) — is refused at startup, naming the entry. |
| `sources.collectors[].name` | — | Instance name, `[A-Za-z0-9._-]+`, unique in the list. It names the collector in the log and in `GET /collectors`. |
| `sources.collectors[].type` | — | A built-in collector: `cgroup`, `netdata` or `script`. Exactly one of `type`, `exec` and `http` per entry. |
| `sources.collectors[].exec` | — | `{command, args}`: an out-of-process plugin the agent starts and speaks wire protocol v1 to on its stdin and stdout; restarted when it exits. |
| `sources.collectors[].http` | — | `{url}`: a plugin reached over HTTP, speaking the same protocol. |
| `sources.collectors[].timeout` | `min(interval/2, 5s)` | The longest one collect may take. Less than `sources.interval`: the supervisor waits it plus 500 ms for an exec or http member, so a timeout at the interval would let one hung plugin stretch every tick past it. |
| `sources.collectors[].config` | — | The collector's own settings. A built-in decodes them strictly (an unknown key is refused); an `exec` or `http` plugin receives them in its hello. |
| `type: cgroup` `config.root` | `/sys/fs/cgroup` | Filesystem root the cgroup collector reads from. On macOS or a node without cgroups v2, leave the cgroup entry out of the list. The agent's `GET /groups` reads cgroups from the first cgroup entry's root. |
| `type: cgroup` `config.subjects` | `true` | Walk pod cgroups (and `config.units`) as subjects: each becomes its own set of properties, admitted on first observation and retired on silence. |
| `type: cgroup` `config.units` | `[]` | A list of globs of systemd units under `system.slice` to model as `unit:<name>` subjects (e.g. `[k0s*.service, containerd.service]`); empty models none. A malformed pattern is refused at startup. A unit whose name needs sanitising to the subject charset gets a short hash suffix so distinct units stay distinct; the `unit` label keeps the true name. |
| `type: cgroup` `config.max_subjects` | `256` | Upper bound on subjects the cgroup walk admits per tick; beyond it the rest are skipped. |
| `type: cgroup` `config.cmd_label` | `false` | Stamp `cmd=<argv0>` from each subject's first process (label only; needs `/proc` visibility, i.e. hostPID or privileged). |
| `type: cgroup` `config.pod_logs` | `/var/log/pods` | The kubelet's pod log directory, one `<namespace>_<name>_<uid>` entry per pod. Each pod subject is labelled `namespace` and `pod` from it, which the console shows instead of the UID; the subject stays `pod:<uid>`. Empty names none; in a container, mount the host's directory. The kubelet's per-container links beside it (`/var/log/containers`) break a pod with more than one container into `container:<uid>.<name>` subjects, each labelled with its pod as `parent`. |
| `type: netdata` `config.url` | required | Base URL of a Netdata daemon to poll for live node metrics (e.g. `http://localhost:19999`). |
| `type: netdata` `config.include` | CPU, memory, I/O, network, disk | A list of `path.Match` patterns over Netdata chart contexts (`system.*`, `disk.io`); each selected chart's dimensions become properties named `<context>.<dimension>`. `*` selects every chart Netdata has. The default is `system.cpu,system.ram,system.io,system.net,disk.io,disk.util,disk.await,net.net,cpu.cpu`; pressure is left out because the cgroup collector reads it, and alone Netdata still supplies the pressure types. |
| `type: netdata` `config.collapse` | `true` | Also emit the node's own types (`cpu_utilization` and the rest) from Netdata's system charts. Set `false` when a cgroup entry is listed before it: the cgroup collector supplies those types, and Netdata measures CPU differently. |
| `type: script` `config.path` | required | Run the synthetic system from this scenario file. Exclusive: a list holding a `script` entry and any other is refused. `sources.interval` must equal the scenario's `tick_seconds` (all seed scenarios use 10s): the script stamps simulated time one tick per collect while the map sweeps on the wall clock, so the daemon refuses to start when they differ, as it does when the file cannot be loaded. |
| `node.id`          | `""`             | Identifier this agent puts on emitted `MetricSample`s and uses in event IDs. Empty falls back to `os.Hostname()`. |
| `map.proposer.enabled`         | `true`           | Enable `MICorrelationProposer` (Fisher z p-values; pairs any two properties — subject → node, node ↔ node, subject ↔ subject — within the pair budget). Set `false` on nodes where ring-buffer overhead is undesirable; the daemon falls back to `DisabledProposer` (no-op). |
| `map.proposer.threshold` | `0.85`         | `\|Pearson r\|` above which the proposer emits a candidate. |
| `map.proposer.min_pairs` | `30`           | Co-observations a pair needs inside the pair window before it can become a candidate — the pace at which structure appears. Each end must also take this many distinct readings (the readings off its commonest value, plus that value once), so a rate at zero but for a few shared spikes is not tested on its spikes. |
| `map.proposer.min_spread` | `0.01`        | Least movement, as a share of its declared range, each end of a pair must show over the window to become a candidate. Correlation is scale-free, so without it a series that barely moves can correlate perfectly. `0` disables it. |
| `map.proposer.fdr` | `0.05`               | Nominal false-discovery rate of the candidate bar (dependent pairs void the formal guarantee; ARCHITECTURE §6): a pair becomes a candidate only when its p-value clears the Benjamini–Hochberg bar at this rate over every pair tested, so the more pairs are tested the more evidence a candidate needs. `0` disables the correction. |
| `map.proposer.max_pairs` | `0`            | How many property pairs discovery tests at once, across every pair class. `0` derives it from the machine at start: 1% of its memory and 1% of each collection tick's CPU, whichever allows fewer (4 096 when memory cannot be read). The resolved number is logged and reported in `GET /state` under `discovery`. |
| `map.tuner`            | `true`           | Enable `RuleBasedTuner`. Set `false` to disable operator tuning entirely; `POST /agent/tune` still accepts requests but returns empty adjustments. |
| `profile.regime`           | `""`             | Dynamics preset (`stable`/`default`/`bursty`/`volatile`). Overrides `profile.alpha` and `profile.convergence` when set. |
| `peers.urls`            | `[]`             | A list of peer agent URLs to register at startup. Additional peers can be added at runtime via `POST /peers`. |

#### Scenario file format

A scenario is JSON with a name, `seed`, `tick_seconds`, `duration_seconds`, optional `noise`, optional `family` (the generated family it belongs to; `labelgen` otherwise uses the file's directory name), optional `generator` (the generator's parameters, kept as provenance and read by nothing), and three blocks:

| Block | Fields |
| --- | --- |
| `node` | one entry per node-level property, `{"coupling": "sum" \| "logistic" \| "none", "base", "of", "theta", "k", "gain"}`. `sum` is `base + gain·Σ` over active subjects of their property `of`; `logistic` is `σ(gain·(x − theta)/k)` where `x` is the node property `of` (or, if `of` names a subject property, `base +` its sum); `none` is `base`, a property nothing drives. `gain` (default +1 when absent; an explicit 0 is refused) is the sign and strength of the drive: −1 makes the property fall as its input rises (free memory, headroom); labels ignore it, since a path is causal whatever its sign. `delay_seconds` (default 0) lags the coupling: the node property follows its input as it was that many seconds earlier. `mechanism` (optional) is the generator's tag for how the property is driven (`total`, `free_idle`, `pod_obvious`, `pod_alternative`, `hidden_exact`, `hidden_other`, `undriven`): ground truth that only `labelgen`'s `stratum` reads, never emitted. |
| `subjects` | `{"id": "<kind>:<identity>", "hidden", "arrive", "depart", "return", "properties": {...}}`; `hidden: true` is load the node feels but no collector attributes (never emitted, no labels, but it counts in every sum over its properties and drives like any subject), times in seconds from the start; `depart` absent means never, `return` revives the same subject; only a hidden subject may have a negative `arrive` (load already running at the start, its schedule's phase counted from then). Each property is `{"pattern": "constant" \| "ramp" \| "sine" \| "burst", "value", "min", "max", "period", "burst_start", "burst_duration", "unit", "range"}` — `constant` holds `value`; `ramp` goes `min → max` over `period` seconds then holds; `sine` oscillates between `min` and `max` with `period`; `burst` is `min` except `max` during `[burst_start, burst_start + burst_duration)`, repeating every `period` when it is positive. Schedules are relative to the subject's arrival or return. Instead of a pattern, a property may be **coupled** to other subjects' properties — how one subject drives another, such as a CPU hog raising a co-located pod's `cpu_contention_ratio` and lowering its `cpu_utilization`: `{"coupling": "sum" \| "logistic", "inputs": ["<metric>@<subject>", ...], "base", "theta", "k", "gain", "delay_seconds", "mechanism", "unit", "range"}`, where `sum` is `base + gain·Σ inputs` and `logistic` is `σ(gain·(base + Σ inputs − theta)/k)`; an input whose subject is absent at the second it is read (`delay_seconds` earlier) contributes nothing, the property exists only while its own subject is present, and `range` clips it. Inputs may name hidden subjects and other coupled properties, but not a cycle; subject properties are computed before node properties, so a node coupling may read a coupled one and a coupled one cannot read a node property. Its `mechanism` (the generator's `contention`, `hidden_exact`, `hidden_other`) is ground truth like a node coupling's, never emitted. For the labels, two subject schedules are one driver when they differ at most in amplitude and offset while both are present: a sine or burst by pattern, period, burst window and phase (start modulo period), anything else by its literal timing; a coupled property has its inputs' drivers over the time its subject is present, and each input → the property (and every path through it) is causal. |
| `expect` | what the runner asserts: `admitted_within_ticks`, `stale_within_seconds`, `retired_within_seconds`; `candidates` (`{"from", "to", "sign", "within_seconds", "reproposed_after_return"}`), `no_candidates_from` (subject ids that must never be proposed), and `counterfactuals` (`{"target", "assume": {"<property>@<subject>": value}, "regime": "linear" \| "saturated", "tolerance", "min_error"}` — `linear` asserts the projection is within `tolerance` of the model's truth, `saturated` asserts it is at least `min_error` off and that the standing slope caveat is present). |

Property names are metric types (`[A-Za-z0-9._-]`); the runner addresses a subject's property as `<property>@<subject>`. The loader validates all of this and refuses a file it cannot run: every `of` must name an existing subject property (or, for `logistic`, a non-logistic node property), a property has a `pattern` or a `coupling` but not both, a coupled property's `inputs` must name existing subject properties (each once, never itself, no cycle) with `k > 0` on a `logistic`, a `linear` counterfactual needs `tolerance > 0` and a `saturated` one `min_error > 0`, its target must be a node property and its `assume` keys must name existing subject properties. Past `duration_seconds` the script emits nothing and logs once that the scenario finished.

See `scenarios/` for five seed scenario files to drive a `script` collector with a known ground truth: `linear` and `saturation` (single-subject couplings, one that extrapolates and one that saturates), `confounded` (one subject drives a node property while another merely co-varies with it — the map proposes both, because correlation alone cannot separate them), `decoupled` (a correlated subject plus an uncorrelated noise subject) and `churn` (a subject that departs and returns, exercising staleness and retirement).

`go run ./cmd/labelgen export -scenarios ../scenarios -out /tmp/labels -split-by-family` exports every candidate those scenarios raise, at the review cycle that first reads it, with its ground-truth label from `scripted.Labels` and its `stratum` (`scripted.StratumOf`: `pod_pod_causal` (both ends subject properties, causal: contention), `pod_pod` (both ends subject properties, not causal), `composition`, `identity`, `hidden_exact`, `hidden_other`, `alternative_driver`, `shared_driver` or `plain`, from the ends' `mechanism` tags and the label) for per-stratum evaluation: `tier0/` holds what the default rules settle, `tier1/` the rest, `reviews/` every later review of a candidate (`review_index`, and `reproposal` when it was forgotten and raised again since), `snapshots/` the map at each review moment. A candidate with an end the scenario does not emit has no label and is only counted. `summary.json` counts per family, tier, label and stratum; it and every record pin the domain spec (`-domain`, default: searched upward) by path and sha256. Scripted samples carry the constant source `system-script`, so a scenario's name or family never reaches a rendering. The same files give byte-identical output.

A live session run with the capture backend (§9) exports to the same records, unlabelled,
from the agent's journal generations and the capture directory; a lost cycle line or a torn
index line is a counted gap, a broken journal a refusal:

```bash
labelgen export-live -session s01 -journal /var/lib/di-agent/journal.ndjson,/var/lib/di-agent/journal.ndjson.1 \
    -capture /var/lib/di-agent/capture -phases phases.jsonl -out /tmp/s01
```

A snapshot replays its review moment. `labelgen tools -snapshot <snapshots>/<id>.json [-registry review|explain]` reads one tool call per line on stdin, `{"tool": "get_property", "args": {"property": "cpu_utilization"}}` (`args` may also be the arguments text as a JSON string, as an OpenAI tool call carries it; an optional `"registry"` overrides the flag), and writes one line per call: the content the live loop would put in the tool message, byte for byte. The `review` registry is the tier-2 tools (`get_property`, `get_state`, `get_candidates`); `explain` is the Explain registry less `get_cost` (it journals a decision), `get_recommend` (it queries peers, then `get_cost`) and `get_history` (the journal's order and revisions follow map iteration, so it differs between runs), which answer with an error saying so. `labelgen tools -schemas [-registry …]` prints the tools a replayed model is offered. The map is rebuilt with `statemap.Replica` and the tools are the daemon's own, so a replay cannot drift from them; `get_candidates` lists by candidate id, live or replayed. `labelgen tools … -transcript <file>` also appends each answered call, with its response, to a JSONL file: the episode's transcript. `labelgen gate -snapshot <path> [-task review|explain] [-candidate <id>] [-require <property>]... [-require-edge <from>|<to>|<label>]... [-transcript <file>] [-redact]` reads a tier-2 answer on stdin and prints `{"passed": bool, "violations": [...]}` (exit 0 either way; non-zero is a fault in the call): the Explain citation validator applied to the answer's citations against the rebuilt map, plus the study's rules — at least one property or edge citation that states a number; each required element (`-require`, `-require-edge`; `-candidate` adds both ends of the reviewed candidate) cited with its value; the answer form `-task` names (a review answer's `suggested_action` is confirm, reject or defer; an Explain answer gives a `value` and no review field); an undirected confirm's `from` is one of the candidate's ends; with `-transcript`, every cited element and number shown by a response the gate obtains by replaying the episode's calls (a review rendering shows both ends' values, so without it an answer copied from the prompt passes having called nothing); and no event citations, which the validator does not look up. `-redact` keeps the map's values out of the violations, which must never be shown to a model. The record and answer formats are in `ladder-study/eval/SCHEMA.md`.

**State model** — the properties this system exhibits, their lifecycle, and what this agent holds about other nodes.

| Setting                    | Default | Meaning                                                                            |
| ------------------------ | ------- | ---------------------------------------------------------------------------------- |
| `map.stale_after`           | `2m`    | Silence after which a property is marked stale. Its last value is kept and labelled: a stale reading is evidence about the past, and silence is not evidence about the present. |
| `map.retire_after`          | `10m`   | Silence after which a property is retired automatically, cascading to relationships that reference it. The default, `10m`, is five default stale windows — long enough that a restarting collector is not mistaken for a departed subject — and does not follow `map.stale_after`. `0` leaves retirement to an operator. Retirement is soft. |
| `map.sweep_interval`        | `0s`    | How often lifecycle transitions are applied. `0` derives an interval from `map.stale_after`. |
| `map.admit`              | `true`  | Admit an observation of an undeclared metric as a new property and journal the admission. `false` refuses it; the default admits it, because a model that cannot represent something new describes the system as it was when someone wrote it down. With no domain model and no restored `persist.file`, nothing is declared, so the agent refuses to start rather than drop every sample. |
| `map.learn`              | `true`  | Learn each relationship from paired observations. `false` disables the paired estimator: every relationship then stays at `basis: unknown` with confidence 0 for the life of the process — an agent that can report levels and nothing about how they relate. |
| `map.pair_window`   | `15s`   | How far apart two observations may be and still count as simultaneous. Collectors sample on independent grids, so without a tolerance no pair ever forms. |
| `map.pair_support`          | `8`     | Pairs a relationship needs before its strength moves at all. Below it the pair is buffered and confidence keeps reporting that nothing has been learned. |
| `map.pair_history`          | `60`    | Recent pairs the estimate is computed over. Older pairs fall out, which is what lets a relationship follow a system whose behaviour changes rather than averaging its whole history. |
| `persist.file`            | `/var/lib/di-agent/state.json` | Path to persist the map and its journal, plus the proposer's discovery checkpoint and the loops' learned state (relief effects and counters, admission outcomes, peer trust and penalty time), restored only on the same `node.id`. The agent checks at start that it can write there and refuses to start if not; `""` keeps everything in memory, so a restart returns the agent to cold start on a system it has already watched. A snapshot naming a different owner is refused. The agent keeps the previous snapshot as `state.json.prev`, falls back to it when `state.json` is unreadable or absent, and starts cold with `restore.failed` as the first journal event when neither is usable; a version or owner mismatch still refuses (the agent exits). To start cold on purpose, delete both `state.json` and `state.json.prev`. Loading a snapshot at start rewrites it at once, to reserve the next incarnation. A file that fails to load is renamed to `<file>.corrupt` (`state.json.corrupt`, `state.json.prev.corrupt`), so no save rotates it over the good `.prev` or overwrites it before it can be inspected. |
| `persist.interval`         | `1m`    | Snapshot cadence when `persist.file` is set. A tick writes only when the map's revision or its journal (a decision is journalled without moving the revision) moved since the last successful save; the shutdown save always writes (synchronously, so this bounds what an unclean exit loses; a shutdown save that fails exits non-zero). The file is compact JSON (`jq` to read it). |
| `map.journal_size`          | `0`     | Change and decision entries held in memory (`0` = default 2000). The journal reports how many it dropped, so an absence is not read as "nothing happened". |
| `facts[].kind`                 | `[{kind: host}]` | Sources of the machine's facts — OS, kernel, CPU model and cores, memory, swap, disk, boot time — read once at startup into the map, and carried by every `GET /state` and every review decision. `facts: []` reads none. A fact read again with a different value is journalled as `fact.changed`. |
| `facts[].root`            | `""`    | Where the machine's filesystem is mounted, for an agent in a container reading its host (such as `/host`). Empty reads the agent's own. |
| `node.ui`                    | `false` | Serve the web console at `/ui/`. The agent is headless by default: it answers its HTTP API and nothing else. `dev.sh`, `poc/casestudy/agent-demo.yaml` and the poc2 chart (`agent.ui`) turn it on; the container's `UI` variable (`true` or `false`) sets it. |
| `node.ingest_scope`          | `self`  | `self` ingests only this machine's samples. `any` aggregates every machine's telemetry into one map — correct for replaying a testbed into a single daemon, wrong for a deployment. |
| `peers.state_poll`       | `30s`   | How often to fetch each peer's map. `0s` disables polling, leaving `GET /state/cluster` to report only what a manual refresh collected. |
| `peers.state_stale`      | `90s`   | How old a peer's snapshot may be before the cluster view marks it history. Nothing is deleted at this age: during a partition the last snapshot is all this agent has about that node. |
| `peers.discovery`        | `false` | Discover Kubernetes peers using the chart's headless Service. Requires `POD_NAMESPACE` and the same HTTP port on all agents. |
| `peers.identity.enabled` | `false` | Require pinned Ed25519 signatures for state polls and discovery probes; this does not authenticate the probed address or later requests. |
| `peers.identity.private_key_file` | `""` | Local Ed25519 PKCS#8 PEM private key file. |
| `peers.identity.pins_file` | `""` | JSON map of node IDs to base64-encoded raw Ed25519 public keys. |

**Explain layer** (all optional; `POST /explain` returns 501 unless `explain.provider` is set). Full walkthrough in [§8](#8-natural-language-explain-explain).

| Setting                      | Default                          | Meaning                                                                 |
| -------------------------- | -------------------------------- | ----------------------------------------------------------------------- |
| `explain.provider`        | `none`                           | `none` (disabled) or `openai-compatible` (Ollama, llama-server, LM Studio, vLLM, hosted OpenAI). |
| `explain.url`             | `http://localhost:11434/v1`      | Base URL of the OpenAI-compatible backend.                              |
| `explain.model`           | `qwen2.5:7b-instruct`            | Model name passed to that backend.                                      |
| `explain.prompt`          | `pkg/agentmain/prompts/explain-v2.md`| Answering-agent system prompt. Required when the provider is enabled.   |
| `explain.planner_prompt`  | `<prompt-dir>/planner-v2.md`     | Planner prompt. A missing *derived* default disables the planning stage with a log line rather than failing startup. |
| `explain.critic_prompt`   | `<prompt-dir>/critic-v2.md`      | Critic prompt. Same degradation semantics as the planner prompt.        |
| `explain.keep_alive`      | `30m`                            | Passed to Ollama-style backends as `keep_alive` so the model stays resident between calls. Empty omits the field. |
| `explain.sessions`        | `true`                           | Enable multi-turn session memory and the session-scoped tool-result cache. |
| `explain.api_key`         | `""`                             | Bearer token for the backend. Write `${EXPLAIN_API_KEY}` to read it from the environment; the agent no longer reads that variable on its own. |

**Autonomous review** (rules alone by default: both model backends are `none`; `decision.backend` turns tier 1 on, `reasoning.backend` tier 2). Full walkthrough in [§9](#9-autonomous-candidate-review--autonomy).

| Setting                       | Default               | Meaning |
| --------------------------- | --------------------- | ------- |
| `groups.label_keys`                  | `[di-agent/group, app.kubernetes.io/part-of]` | Pod labels naming a pod's group, first set wins; a `kube-system` pod with none is in `kube-system`. Label your storage pods `di-agent/group: storage` and the map holds what the storage group uses. |
| `groups.units`                       | `{system: ["*"]}`     | Group name → globs of the units a cgroup collector's `config.units` models. CPU cores, disks and physical NICs are `hardware`, other virtual interfaces `network`, a `veth` is its pod's. |
| `groups.interval`                    | `30s`                 | How often the topology is recomputed; `0` turns grouping off. |
| `loops.review.level`                 | `full`                | `full` (3): the agent decides. The manual modes are `bounded` (2), `rules` (1), `suggest` (0), and `off`. |
| `loops.review.interval`        | `1m`                  | How often the reviewer looks at the queue. |
| `loops.review.per_cycle`       | `10`                  | Candidates reviewed per cycle, strongest first. |
| `loops.review.rules`           | `composition, persistent-correlation` | Tier 0 rules, a list, first match decides; `[composition]` drops the correlation rule; `[]` for none. |
| `loops.review.renderer`        | `text`                | How a candidate's evidence is written for the models. |
| `loops.review.decision.backend` | `none`               | Tier 1 (off by default): `systemone` (Ollama decision models, `/v1/systemone`), `openai-logprobs` (any OpenAI-compatible server returning token log-probabilities: llama.cpp, vLLM, Ollama `/v1`), `capture` (no model: abstains on every candidate, as `none` leaves it, but reviews each one and writes its rendering and each cycle's map snapshot to `capture_dir`, for replaying tier 1 and tier 2 offline; see §9), or `none` — then what rules cannot settle is undecided. |
| `loops.review.decision.capture_dir` | `""`               | `capture` only, required: the directory it writes `index.jsonl` (one line per review: cycle, candidate, snapshot id, time, renderer and rendering; one per cycle with the journal's seq where the previous cycle ended and at its own end) and `snapshots/<id>.json` (`MapSnapshot`, a snapshot format a replayer can serve) to. Set with another backend, the agent warns at startup. |
| `loops.review.decision.capture_max_bytes` | `0` (1 GiB)  | `capture` only: the directory's cap, what an earlier run left counted. At the cap it logs once, writes one `cap` line, stops writing, and counts each review or snapshot not written in `GET /autonomy` `capture.dropped`; reviews go on abstaining. A restart over a directory that already holds the `cap` line starts full, with no second line. |
| `loops.review.decision.url`    | `http://localhost:11434` | Ollama's root for `systemone`; the `/v1` base for `openai-logprobs`. |
| `loops.review.decision.model`  | `tev1:4b`             | Tier 1 model. `nimble-v3:9b-nvfp4` on an Apple-silicon machine with memory to spare. |
| `loops.review.decision.keep_alive` | `""`              | Ollama `keep_alive` for an `openai-logprobs` tier 1 model. |
| `loops.review.decision.reasoning_effort` | `none`      | `reasoning_effort` sent by `openai-logprobs`, so a thinking model answers directly; empty omits it, and a server that refuses it (vLLM accepts only `low`/`medium`/`high`) gets it dropped. |
| `loops.review.reasoning.backend` | `none`              | Tier 2 (off by default): `openai-tools` (any OpenAI-compatible server with tool calling) turns it on, or `none`. Unreachable, it skips only what needs it, each cycle. |
| `loops.review.decision.timeout`  | `5m`                | How long one tier-1 call may take. A decision model on the node's own CPUs scoring a candidate with tier 2's analysis takes minutes; a call past this fails and the candidate waits for the next cycle. |
| `loops.review.reasoning.timeout` | `10m`               | How long one tier-2 analysis may take, tool calls included. |
| `loops.review.reasoning.url`   | `http://localhost:11434/v1` | Tier 2 `/v1` base; it may be another machine. |
| `loops.review.reasoning.model` | `qwen3.8:27b-nvfp4`   | Tier 2 model. |
| `loops.review.reasoning.keep_alive` | `10m`            | Ollama `keep_alive` for the tier 2 model. |
| `loops.review.reasoning.tools` | `get_property,get_state,get_candidates` | Read-only tools the tier 2 model may call, a list. |
| `loops.review.thresholds.confirm`         | `0.85`                | Probability a model tier needs to confirm, and to orient an undirected candidate. |
| `loops.review.thresholds.reject`          | `0.95`                | Probability a model tier needs to reject. |
| `loops.review.thresholds.defer`           | `0.7`                 | Probability a model tier needs to defer. |

### Collector plugins and `mapctl collector check`

A collector in any language is an `exec` plugin (the agent starts it and speaks wire
protocol v1 on its stdin and stdout) or an `http` one (each request is a `POST` of the
same JSON). Two helpers write the loop for you:

| Language | Helper | Shape |
| -------- | ------ | ----- |
| Python | [`sdk/python/di_collector.py`](sdk/python/di_collector.py), stdlib only | `di_collector.serve(setup)`; `setup(hello)` returns `collect(now)`, which returns a list of samples or `(samples, available)`; tests in `sdk/python/test_di_collector.py` |
| Go | `pkg/collectors/plugin` | `plugin.Serve(func(plugin.Hello) (plugin.CollectFunc, error))`; a `CollectFunc` is `func(now time.Time) (samples, available, error)` |

[`examples/collectors/loadavg/`](examples/collectors/loadavg/) is a complete Python plugin. [`docs/collectors.md`](../docs/collectors.md) is the developer guide: the protocol in full,
the producer rules, ownership, security, and Go and shell examples.

A plugin is valid when it passes the collector compliance suite. `mapctl collector check`
runs that suite over it through the agent's own exec or http adapter, with no agent
running — including `NoMalformedSamples` and `NoDuplicateSamplesInBatch`, which fail on
the samples the adapter drops from a reply — plus the protocol checks `HelloRoundTrip`,
`SeqEcho`, `ReplyWithinTimeout`, `UnitRangeStableOverTicks`, `NoForeignNodeID`,
`TimestampNearNow`, `NoUnexpectedRestarts` and `AvailableCoversEmitted`:

```bash
cd semantic-map/go
go run ./cmd/mapctl collector check --exec ../examples/collectors/loadavg/loadavg.py
go run ./cmd/mapctl collector check --exec ./gpu --config gpu.yaml -- --device 0   # plugin arguments after --
go run ./cmd/mapctl collector check --http http://localhost:9100/collect
```

| Flag | Default | Meaning |
| ---- | ------- | ------- |
| `--exec CMD [-- ARGS…]` / `--http URL` | — | The plugin; exactly one. |
| `--config FILE` | none | A YAML mapping sent as the hello's `config`, as an entry's `config` block would be. |
| `--ticks N` | `5` | Collects per protocol check, and per run of the every-batch checks `NoMalformedSamples` and `NoDuplicateSamplesInBatch`. |
| `--interval D` | `10s` | The interval announced in hello, at least 1s. The timeout is the default an entry gets, `min(D/2, 5s)`; `UnitRangeStableOverTicks` spaces its collects `D/10` apart, at least 100 ms. |
| `--node-id ID` | `check` | The node id the agent side announces and stamps. |

It prints `PASS <check>` or `FAIL <check>: <why>` per check, then `certified` (exit 0) or
`not certified (k failed)` (exit 1). Every check starts the plugin afresh; its stderr
is shown. A plugin that does not complete its hello — within 30 s for an exec plugin, as at
agent start — stops the run at `HelloRoundTrip`.
CI certifies the loadavg example this way on Linux.

---

## 4. Compliance Tests

Every contract has a compliance suite. A new implementation is valid if and only if it passes the suite for its contract.

The suites are Go, and they are the only definition of correctness there is. A parallel
set of Python suites over ABC mirrors of the same interfaces used to sit beside them,
described as the authoritative specification; since no Python implementation ever existed
to run them against, what they specified was never checked, and they drifted out of step
with the Go interfaces they mirrored (see §1).

```go
func TestMyOntologyCompliance(t *testing.T) {
    compliance.RunOntologyCompliance(t, func(t *testing.T) contracts.OntologyContract {
        return NewMyOntology(spec)
    })
}

func TestCgroupCollectorCompliance(t *testing.T) {
    compliance.RunCollectorCompliance(t, func(t *testing.T) contracts.CollectorContract {
        return NewCgroupCollector("node_1", "/sys/fs/cgroup")
    })
}
```

```bash
cd go && go test ./...
```

---

## 5. Structural Initialization

Run once to produce the artefact the daemon loads at startup. It declares **which
propositions the agent instantiates and in which direction** — and no magnitude for any
of them:

```bash
# from semantic-map/
python3 -m prior_init.pipeline --root ../../ --out prior_weights.json
```

Both arguments matter and both were wrong in this file until now. The module path is
`prior_init.pipeline` run from inside `semantic-map/`: the documented
`semantic_map.prior_init.pipeline` cannot resolve, because the directory is
`semantic-map` and a hyphen is not a valid Python module name. And `--root` points at the
**mega-research** root rather than at the di-agent checkout, because the pipeline reads
`energy-analysis/results/` and `overhead-decomposition/results/`, which are siblings of
`di-agent/` rather than children of it. Run as written above, the pipeline reproduces the
committed `prior_weights.json` byte for byte — propositions, per-KD edge weights,
construct scores, scope and warnings all identical — which is what makes it a replication
artefact rather than a checked-in number.

The pipeline reads publication constants for the constructs a running cluster exhibits
and writes:

- `agent_edges[]` — the structure of each relationship the agent instantiates:
  `from_id`, `to_id`, `proposition_id`, `direction`. **No strength.** Not per-distribution
  either, because which constructs relate and in which direction is a property of the
  domain rather than of a cluster.
- `propositions[P*]` — per-proposition *diagnostics*: `spearman_rho`, `p_value`,
  `sign_consistent`, `method`, and `would_have_been`, which records the magnitude the
  retired calibration would have emitted so that its exclusion is checkable from the
  artefact rather than only asserted in prose.
- `scope` — `telemetry_constructs`, `agent_propositions`, `excluded_propositions` with a
  reason each, `sign_overrides` with a reason each, and a `rationale`
- `distribution_construct_scores[kd][construct]` — restricted to the constructs in scope,
  informational only
- `constructs` and `warnings`

### Why there is no strength in it

The file used to emit `propositions[P*].prior_strength` and a
`distribution_edge_weights[kd][key].prior_weight` table, and the daemon seeded every
relationship from them, blending each into decisions with weight `(1 − confidence)` —
hardest, that is, exactly when the agent had least evidence to correct it. Three findings
retired that:

1. **The numbers were not measurements of an association.** Each came from a rank
   correlation between construct proxies across five distributions, and for both
   propositions that survive the scoping the pipeline reports `spearman_rho: 0.0`,
   `p_value: 1.0`, and its own *proxy reversal — investigate* warning. The per-cluster
   values came from min-max normalised construct scores over the same five distributions,
   so k0s sat at exactly 0.0 on the resource proxy and k8s at exactly 1.0 **by
   construction**, and a sixth distribution scoring below the current minimum would have
   rescaled every value including those of clusters whose measurements had not changed.
2. **A wrong magnitude is not inert.** Two of the four propositions the graph then carried
   asserted a direction the machine contradicted in 45% to 100% of paired observations.
   Their evidence gate never opened, so their learned strength stayed at zero — while
   their residual prior still entered the cost sum with the declared sign, and subtracted.
3. **The cold-start window they covered is about a minute** at 1 Hz, on an agent that runs
   for weeks.

An earlier version also calibrated all seven Di-Select constructs, including from a
third-party CIS scanner, a GitHub star count, and setup time in human hours. Those were
dropped first, on the same rule one level up: **if there is no measurement, do not
manufacture a score.** Dropping the magnitudes is that rule reaching the last place it had
not been applied.

Propositions are included only when *both* endpoints are constructs this deployment
measures **and** the telemetry does not contradict the declared direction — the same rule
the daemon's specification applies (ARCHITECTURE.md §2). What is declined and what is
overridden is recorded in `scope` rather than applied silently.

### Loading the artefact at startup

The daemon loads the file via `profile.priors`. `profile.kd` names the distribution running on this
node; it is validated against the file's `distributions` list and the daemon refuses to
start if the name is not there.

```bash
# agent.yaml: profile: {priors: /etc/semantic-map/prior_weights.json, kd: k0s}
agent -config agent.yaml
```

**Both agents built with different `profile.kd` values produce identical answers until telemetry
arrives**, which `TestScenario_PerKDAgentsAreIdenticalUntilTheyObserve` asserts directly.
That is the inversion of the old expectation — the scenario used to be called
`PerKDDecisionsDiffer` — and it is the point: nothing distinguishes two agents but what
they measure.

`TestBuildSeedsStructureAndNoMagnitude` asserts the other half for every distribution in
the file and every proposition in the map: structure arrives, `basis` is `unknown`, and
`established`, `assertion` and `effective` are all absent. It also greps the committed
artefact for `prior_strength`, `prior_weight` and `ema_weight` and fails if any is
present — because the artefact carried that table for a while after the daemon had
stopped reading it, and a magnitude nothing reads is worse than an absent one.

Re-run the pipeline if new empirical papers are incorporated, if the KD set
changes, or if `domain_spec.json` changes which propositions are in scope — the
file's `scope` block records what the current artefact covers.

---

## 6. Coordination

Multiple daemons can know about each other, query each other's `/cost`, and offload tasks based on trust-weighted savings. This is the multi-agent layer — the spine of the *decentralized* framework.

### `peers.urls`

Name the peer URLs in the spec at daemon start:

```yaml
# agent.yaml
peers:
  urls: [http://node_1:8080, http://node_2:8080]
```

Each URL is added to the in-memory peer registry with a default trust of `0.5`. The daemon logs `registered N peers: …` on startup. Additional peers can be added at runtime via `POST /peers`.

The poc2 chart can opt into discovery with `agent.discovery: true`. It creates a
headless Service alongside the existing ClusterIP Service and sets the agent's
`peers.discovery` and `POD_NAMESPACE`. The agent resolves the Service every
30 seconds and probes each new address's `/state`; it skips its own reported
node ID and adds other reachable URLs to the same registry. Each node needs a
unique ID, the same HTTP port, and network access to peer addresses. The initial
discovery probe rejects state responses over 8 MiB; subsequent unsigned peer-state
polls do not have this limit. It is Kubernetes-specific; standalone
agents continue to use manual registration.

After three successful DNS polls without an address, a discovery-only peer is
removed. Manual registrations, including a `POST /peers` for an already
discovered URL, are never removed by discovery. DNS errors and empty results
retain the last peers. A discovery-only peer's trust and penalty time are retained
when it expires, and restored if its URL returns.

**Deleting a discovered peer is temporary:** `DELETE /peers/{id}` removes it
now, but discovery can add the URL again on the next poll while DNS still
returns it. `GET /peers` does not identify discovery-owned entries. A fresh
URL starts at trust `0.5` unless saved trust for that URL exists. DNS answers
are unauthenticated, and addresses can be reused: use an isolated, trusted
network.

Optional `peers.identity.enabled` signs peer-state responses when requested and
requires valid signatures for state polls and discovery probes. Provision an
Ed25519 PKCS#8 PEM private key and a JSON object mapping each node ID to its
base64-encoded 32-byte public key, including the local node. Keys must be unique
per node; startup rejects missing or mismatched local pins. Files are loaded at
startup; update and restart nodes to rotate keys. Protect the private file and
distribute pins through a trusted channel. Signed mode rejects unsigned or
unpinned state and verifies a fresh challenge and the request method and target
to prevent replay or substitution of a filtered response. Signing is disabled
by default; ordinary `/state` requests remain
unsigned, and only clients with identity enabled require verification. A valid
response does not authenticate the URL or subsequent requests to it. Strict
discovery can register a relay of a pinned node's response, and `/cost` and
`/offers` requests may then go to that relay. Verification refusals are recorded
as `peer.state.refused` journal events rather than reachability failures. Strict
clients reject state responses larger than 8 MiB; the server returns `500` if
asked to sign one. The chart does not provision keys. This does not encrypt
traffic, authenticate requesters or secure `/cost`, `/offers`, or other endpoints.

### HTTP surface

| Verb | Path | Body / Params | Response |
| --- | --- | --- | --- |
| `GET` | `/peers` | — | `[]PeerDTO{id,url,trust,n_observed,last_seen,last_penalised,note}` |
| `POST` | `/peers` | `{url,note?}` | `200 PeerDTO` (idempotent on URL) |
| `DELETE` | `/peers/{id}` | — | `204` |
| `POST` | `/peers/{id}/trust` | `{value}` | `204` (manual operator override) |
| `POST` | `/tasks` | `Offer` | `200 {at,name,accepted_by,decision_id,chain}` |
| `POST` | `/offers` | `Offer` with `chain` | `200 {node,url,decision_id,verdict,reason}` |
| `GET` | `/tasks` | — | `200 {submissions,answered,pending,outcomes}` |

`/offers` is the peer side: the node answers from its own state map and journals the answer as a decision; `/tasks` walks the peers and keeps the chain. Neither starts any work. See [admission](#post-tasks--post-offers--get-tasks) for the bodies.

These endpoints decide *where work goes*. What a peer knows about its own system travels over `GET /state` and is held apart from local state — see [Asking other nodes](#asking-other-nodes).

### `mapctl peers`

```bash
go run ./cmd/mapctl peers list                      # table view
go run ./cmd/mapctl peers add http://node_1:8080 --note "rpi-1"
go run ./cmd/mapctl peers list
# ┌──────────────┬──────────────────────┬───────┬───┬──────────┬───────┐
# │      ID      │         URL          │ Trust │ N │ LastSeen │  Note │
# ├──────────────┼──────────────────────┼───────┼───┼──────────┼───────┤
# │ a1b2c3d4e5f6 │ http://node_1:8080   │ 0.500 │ 0 │ never    │ rpi-1 │
# └──────────────┴──────────────────────┴───────┴───┴──────────┴───────┘

go run ./cmd/mapctl peers trust a1b2c3d4e5f6 0.9    # manual override
go run ./cmd/mapctl peers remove a1b2c3d4e5f6
```

### How `RecommendPeer` uses peers

For every call, the reasoner:

1. Lists peers from the registry. Empty → `ErrInsufficientTrust` ("no peers registered").
2. Skips any peer below `--min-trust` (default `0.5`), unless the agent itself penalised it under the floor 10 or more minutes ago; a peer an operator set under the floor is not queried again.
3. For each survivor: `GET /cost` on the peer URL; on success `Reward` (+0.05, capped 1.0) and `MarkSeen`, and record `savings = my ResourceCost − peer ResourceCost`; on failure log and skip it. Penalise transport, server and decode failures (−0.05, clamped at 0), but not 4xx responses.
4. Picks the peer maximizing `savings × peer.Trust` — trust-weighted savings.
5. If no peer beats local cost → `ErrPeerCostQuery` if a query failed, otherwise `ErrInsufficientTrust`, with rationale.

Trust dynamics in v1 are simple: default `0.5` on registration; manual override via `POST /peers/{id}/trust`; automatic `-0.05` penalty on transport, server or decode failure and `+0.05` reward on a successful `/cost`; a peer the agent itself pushed under `--min-trust` is queried again after 10 minutes, and recommended only once its reward lifts it back to the floor; one an operator set under it is not. Richer schemes (per-outcome updates after `/offers`, decay over time, signed identities) are deferred.

### Demo scenario

`TestScenario_CoordinationOffload` wires three in-process agents (A idle, B loaded, C medium), cross-registers them, has B call `RecommendPeer`, and asserts A wins. Run with:

```bash
go test -v -run TestScenario_CoordinationOffload ./internal/minimal/tests/...
```

The verbose output narrates pre-flight self-costs, the peer query, the rationale, the offload acceptance, and the trust update.

### v1 scope and security

* No auth on `/peers`, `/tasks` or `/offers` yet. Intended for localhost / lab-network deployment. Production hardening (mTLS, bearer tokens, signed peer identities) is a P7 concern.
* `peers.Registry` and `peers.Client` are concrete types in `pkg/peers/`, **not** a seventh contract. The contract surface stays at six (Collector, Ontology, Reasoner, Proposer, Tuner, Runtime). We promote when a second implementation arrives (e.g. SQLite-backed registry, gossip discovery).

---

## 7. PoC — Live Multi-VM Demo

`poc/` provisions three local VMs (via [Multipass](https://multipass.run/)) and runs the full di-agent stack on each — k0s, Netdata, and di-agent — then demonstrates trust-weighted peer routing under real CPU load. This is the executable proof of the P7 claim.

### Prerequisites

```bash
brew install --cask multipass   # Apple Silicon macOS
```

### Topology

| VM | k0s role | di-agent regime | Workload |
|----|----------|-----------------|---------|
| `diag-1` | single-node | `bursty` (α=0.30, N=200) | heavy (`stress-ng`) |
| `diag-2` | single-node | `stable` (α=0.05, N=1000) | light |
| `diag-3` | single-node | `stable` (α=0.05, N=1000) | idle |

Full peer mesh: each agent registers the other two at trust=0.8.

### Commands

```bash
# One-time setup (~15 min)
make -C poc all

# Apply heavy load to diag-1
make -C poc workload-heavy

# 8-round coordinator demo: cost table → /recommend → trust drain → routing flip
make -C poc demo

# Snapshot /cost from all three agents
make -C poc status

# Remove all VMs
make -C poc teardown
```

### What the demo shows

1. diag-1 under `stress-ng` → the RC level rises and both endpoints vary, so the RC-adjacent relationship starts accumulating pairs → `ResourceCost` rises with the level and confidence climbs.
2. `POST /recommend` on diag-1 → diag-2 recommended (lower cost, trust=0.8, highest trust-weighted savings).
3. Round 4: diag-2 trust set to 0.15 via `POST /peers/diag-2/trust {"value":0.15}` — below min-trust floor 0.5.
4. Rounds 5–8: recommendation flips to diag-3. Trust-weighted routing confirmed on live VMs.

See [ARCHITECTURE.md §12](ARCHITECTURE.md#12-poc-deployment-poc) for the full design rationale.

---

## 8. Natural-Language Explain (`/explain`)

The daemon ships a natural-language operator interface at `POST /explain`. It reads the live graph, calls tools to answer, and returns a **grounded, cited** English response with a deterministic citation validator behind it. Full design in [ARCHITECTURE.md §13](ARCHITECTURE.md#13-natural-language-explain-layer-pkgexplain).

### Enable it

The default is off (`explain.provider: none`), so `POST /explain` returns 501 with instructions until you opt in. To enable, point the daemon at a local OpenAI-compatible backend — Ollama is the smallest starting point:

```bash
# 1. Install and start a local LLM (out of band, one-time)
brew install ollama
ollama serve &                       # runs on :11434 by default
ollama pull qwen2.5:7b-instruct

# 2. Start the daemon with explain.provider: openai-compatible
cd semantic-map/go
cat > /tmp/agent.yaml <<'SPEC'
explain:
  provider: openai-compatible
  url: http://localhost:11434/v1
  model: qwen2.5:7b-instruct
  prompt: pkg/agentmain/prompts/explain-v2.md
persist:
  file: ""
SPEC
go run ./cmd/agent -config /tmp/agent.yaml &

# 3. Ask a question
curl -s -X POST http://localhost:8080/explain \
    -H 'Content-Type: application/json' \
    -d '{"question":"Which edges are driving my ResourceCost?"}' | jq
```

Any backend that speaks the OpenAI `/v1/chat/completions` surface works — `llama-server`, LM Studio, vLLM, or the hosted OpenAI API. Point `explain.url` at its base and set the model name.

### What you get back

```json
{
  "answer": "P10 (PS→RC, direction +) dominates with effective 0.62 from its recent estimate, followed by P3 (RC→PS, direction +) at effective 0.30. Both have 15 observations at confidence 0.03.",
  "citations": [
    {"kind": "edge", "id": "P10", "ema_weight": 0.62, "effective": 0.62, "basis": "recent", "confidence": 0.03, "n_observations": 15},
    {"kind": "edge", "id": "P3",  "ema_weight": 0.30, "effective": 0.30, "basis": "recent", "confidence": 0.03, "n_observations": 15},
    {"kind": "edge", "id": "discovered", "from": "cpu_utilization@pod:web", "to": "cpu_pressure_ratio", "effective": 0.71, "confidence": 0.96}
  ],
  "confidence": "high",
  "proposal": null,
  "tool_trace": [
    {"name": "get_cost",  "arguments": {"node_id":"master","task_type":"pod-scheduling"}, "result_digest": "cost node=master task=pod-scheduling rc=0.6912 conf=0.030"},
    {"name": "get_edges", "arguments": {"to":"RC"}, "result_digest": "edges from= to=RC count=5"}
  ],
  "model_name": "qwen2.5:7b-instruct",
  "prompt_version": "a1b2c3d4e5f6",
  "iterations": 1
}
```

If the LLM asks *"should I…?"* it can also return a `proposal` — a suggested action + endpoint + payload the operator can invoke explicitly. The Explain layer itself **never mutates state**; every action stays a draft.

### What the layer guarantees

- **Groundedness.** Every value the LLM cites is checked against live graph state before the answer leaves the daemon. Fabricated proposition IDs, wrong EMA values, and references to deprecated edges are rejected — the LLM gets a critique and up to two more attempts. See [ARCHITECTURE.md §13](ARCHITECTURE.md#13-natural-language-explain-layer-pkgexplain) for the reflection-loop shape.
- **Which relationship a citation means.** An edge citation's `id` is the relationship's label. A label several relationships carry — every discovered relationship is labelled `discovered`, every association `association` — must be cited with the relationship's ends, `"from"` and `"to"` (as `get_edges` prints them; an association's in either order), or the validator refuses it; a label only one relationship carries may still be cited alone. A cited `0` in any numeric field (`value`, `confidence`, `established`, `effective`, `ema_weight`, `n_observations`, `trust`) is a claim and is checked; leave the field out to make no claim.
- **Read-only.** The LLM's tool set is `get_cost`, `get_edges`, `get_history`, `get_peers`, `get_recommend`, `get_graph`. No mutation tool exists in the registry; the LLM literally cannot call `POST /agent/tune` or `POST /ontology/deprecate`. That preserves the human-judgment anchor from [ARCHITECTURE.md §8](ARCHITECTURE.md#8-connection-to-research).
- **Determinism where it counts.** The reasoner and the state model stay pure Go, and the initialization pipeline is a build-time Python step that touches no node. Explain is on the operator-facing surface, not on the ingestion or reasoning path. All P6 results reported in `research-docs/` use `explain.provider: none`.

### v2 features (opt-in per request)

Everything below is off unless you ask for it. A v1-shaped body still behaves exactly as v1. Design rationale in [ARCHITECTURE.md §14](ARCHITECTURE.md#14-explain-v2--planning-critic-sessions-streaming).

**Planning** — a dedicated planner turn writes a structured plan; Go executes exactly the tools it names.

```bash
curl -s -X POST localhost:8080/explain -H 'Content-Type: application/json' \
  -d '{"question":"Why is my ResourceCost high?","use_planner":true}' | jq '.plan'
```

**Critic** — a second LLM reviews the answer for semantic errors the deterministic validator cannot see (wrong causal reading, direction-sign mistakes, miscalibrated confidence).

```bash
curl -s -X POST localhost:8080/explain -H 'Content-Type: application/json' \
  -d '{"question":"Which edge dominates?","use_critic":true}' | jq '.critic_verdict'
```

**Sessions** — multi-turn conversation plus a session-scoped tool-result cache.

```bash
# Turn 1 — omit session_id to mint one
SID=$(curl -s -X POST localhost:8080/explain -H 'Content-Type: application/json' \
      -d '{"question":"What drives my cost?"}' | jq -r '.session_id')

# Turn 2 — follow up without restating context
curl -s -X POST localhost:8080/explain -H 'Content-Type: application/json' \
  -d "{\"question\":\"And how do my peers compare?\",\"session_id\":\"$SID\"}" | jq -r '.answer'
```

**Streaming** — NDJSON progress events instead of a blocking call.

```bash
curl -N -s -X POST localhost:8080/explain -H 'Content-Type: application/json' \
  -d '{"question":"Why?","use_planner":true,"use_critic":true,"stream":true}' \
  | jq -c '{event, tool, iteration}'
```

Every stream ends in exactly one `final` or `error` event — loop until you see either.

**All four together:**

```bash
curl -N -s -X POST localhost:8080/explain -H 'Content-Type: application/json' \
  -d '{"question":"Should I deprecate P7?","use_planner":true,"use_critic":true,"stream":true}'
```

### Cost accounting

Every response carries a `usage` block so you can see what each feature costs:

```json
{"prompt_tokens":2481,"completion_tokens":193,"total_tokens":2674,
 "wall_clock_ms":4120,"tool_calls":3,"tool_cache_hits":1,"llm_turns":3}
```

`llm_turns` counts planner, answering, critic, and revision turns separately.

### v2 settings

```yaml
explain:
  planner_prompt: ""   # path to the planner prompt; empty is <dir of explain.prompt>/planner-v2.md
  critic_prompt: ""    # path to the critic prompt; empty is <dir of explain.prompt>/critic-v2.md
  keep_alive: 30m      # model residency hint: a big latency win on repeat calls
  sessions: true       # session memory
```

A missing planner or critic prompt disables that stage with a log line rather than failing startup.

---

## 9. Autonomous Candidate Review (`loops.review.level`)

The agent reviews the proposer's candidates itself: `loops.review.level` defaults to `full`, and every
review is a decision record. By default it runs on rules alone: both model backends are `none`, and
`decision.backend` (tier 1) and `reasoning.backend` (tier 2) turn the model tiers on. `suggest` and
`off` are the manual modes, for an operator who wants to decide.

```bash
# A node (8 GB): a decision model only; what it is unsure of waits for its evidence to move.
# agent.yaml: loops.review: {decision: {backend: systemone}}
ollama pull tev1:4b
./agent -config agent.yaml

# A machine with memory to spare: a stronger decision model and a reasoning tier.
# agent.yaml: loops.review: {decision: {backend: systemone, model: "nimble-v3:9b-nvfp4"}, reasoning: {backend: openai-tools}}
ollama pull nimble-v3:9b-nvfp4 && ollama pull qwen3.8:27b-nvfp4
./agent -config agent.yaml

# Any OpenAI-compatible server instead of Ollama (llama.cpp's llama-server, vLLM):
# agent.yaml: loops.review: {decision: {backend: openai-logprobs, url: "http://localhost:8081/v1", model: <model>}}
./agent -config agent.yaml

curl -s localhost:8080/autonomy
curl -s 'localhost:8080/candidates?status=all' | jq '.[] | {CandidateID, Status, Reason, Review}'
curl -s localhost:8080/state/decisions/<Review.DecisionID>
```

A candidate goes up the tiers only as far as it has to:

| Tier | Decider | What it does |
| ---- | ------- | ------------ |
| 0 | rules | `composition` confirms a directed part against its whole. `persistent-correlation` (on by default) accepts candidates as associations after three full qualifying windows of fresh paired observations; it never creates a causal edge. |
| 1 | decision model | One forward pass: a probability for confirm, reject and defer, and for an undirected candidate which end drives the other. The top action is taken when it reaches its threshold. `systemone` asks an Ollama decision model's typed-question endpoint; `openai-logprobs` asks a general model for one lettered answer and reads the distribution off the letters' log-probabilities, undecided when less than half the model's probability fell on any letter. |
| 2 | reasoning model | Reads the map with read-only tools (`get_property`, `get_state`, `get_candidates`) and writes an analysis. The decision model scores the candidate again with the analysis, and that probability is the one compared with the threshold. |
| — | undecided | What no tier was sure of stays in `GET /candidates` with `Review.Action: "undecided"`, and is reviewed again when its evidence moves. A reasoning or decision model that cannot be reached skips only what needs it, for that cycle. |

The level decides who may act:

| Level | Rules act | Model tiers act |
| ----- | --------- | --------------- |
| `suggest` (0) | no | no — every review is recorded as a suggestion (`Review.Applied: false`) |
| `rules` (1) | yes | no |
| `bounded` (2) | yes | confirm and defer; a model's rejection is left undecided |
| `full` (3), the default | yes | yes |

### The default review: rules only

`decision.backend` and `reasoning.backend` are `none` by default, and the rule list is
`composition, persistent-correlation`, so the review loop runs on rules alone: a candidate
no rule settles is recorded `undecided` and reviewed again when its evidence moves. A model
is something an operator adds. Turn a tier on by setting its backend; its URL, model,
timeout and tools already carry values:

```yaml
loops:
  review:
    decision:
      backend: systemone          # tier 1
    reasoning:
      backend: openai-tools       # tier 2
```

### Capturing what a model would be given (`decision.backend: capture`)

`capture` evaluates no model and abstains on every candidate, so the map evolves as with
`none`; unlike `none`, every due candidate is reviewed (recorded `undecided` at tier 1, by
`capture`), as with a model that never reaches a threshold. For each review it appends the
rendering to `capture_dir/index.jsonl`, and once per cycle writes the map's exact snapshot
to `capture_dir/snapshots/`: a snapshot format a replayer can serve, so tier 1 and tier 2
can be replayed against a real system later, offline, without a model running on the node.

It cannot be paired with a reasoning backend: `loops.review.reasoning.backend` must be `none`,
since every review capture abstains on would otherwise escalate to that model. The agent
refuses the configuration at startup.

```yaml
loops:
  review:
    decision: {backend: capture, capture_dir: /var/lib/di-agent/capture, capture_max_bytes: 1073741824}
```

`GET /autonomy` and `GET /state` (under `autonomy`) report `capture`: the directory's path on
the host (`dir`), what was written, dropped at the cap, inconsistent snapshots and errors. A
cycle line carries `seq_from` and `seq`, the journal's sequence numbers when the previous
cycle and this one ended, so a reader can tell a review of a cycle whose line was lost from
one of the next; a failed write is cut back off the index. With `capture_dir` set and
another backend the agent logs a warning at startup: nothing is captured. A snapshot of a
case-study-sized map (372 properties, 606 candidates) is about 0.5 MB and costs about 2.5 ms
on an Apple M5 Pro; a review, 7 µs (`go test -bench Capture ./pkg/autonomy`).

To run without the correlation rule, list only `composition`:

```yaml
loops:
  review:
    rules:
      - composition
```

`persistent-correlation` requires `PersistentWindows >= 3` and no evidence caveats.
Each counted window contains a full proposer buffer of fresh pairs, not another review
of the same observations. Windows do not overlap. The correlation must keep its sign
and candidate kind, meet `map.proposer.threshold`, pass the evidence-count and variation
gates, have a Fisher p-value at most 0.05 — on the window's effective sample size, so
autocorrelated readings are not counted as independent — and clear the multiple-testing
bar when FDR correction is enabled. Missing declared ranges prevent persistence from accumulating
on the property path. A failed gate, sign/kind change, forgotten property, or displaced
pair resets the run. A closer-time replacement partner revises the last pair's evidence
instead of counting as another observation.

`GET /candidates?status=all` exposes `PersistentWindows`, `PersistencePairs`, and
`PersistenceWindowSize`. The discovery drawer shows completed windows (for example
`1/3`), fresh pairs toward the next window, and caveat blockers. Reviews and their
decision records retain the count used. A review becomes outdated when evidence changes
materially or the count crosses the three-window approval threshold; later increments
do not continually reopen it.

Persistent-correlation approvals become **association-only** relationships, with
`association: true` and no claimed driver. They appear as dotted, arrowless graph edges.
They never supply an effective causal strength, enter estimates/counterfactuals or
actuation, or receive intervention updates. A later verified intervention may establish
a separate directional relationship. Model- and operator-approved directional
confirmations remain causal; operator confirmation of an undirected candidate requires
choosing an endpoint. A strength assertion cannot turn an association into a causal edge.

When `persist.file` is set, the same atomic state snapshot also saves the discovery
buffers of pairs with a candidate or a group link, duplicate suppression,
partial-window progress, candidates and completed windows; other tested pairs refill
after a restart. Discovery evidence has its own 24-hour age/gap limit, independent of
`map.stale_after`; matching, fresh checkpoints resume across ordinary restarts.
Changed settings, expired evidence or a backwards clock produce an explicit cold-start
log. A malformed discovery checkpoint is discarded with an error-level log while the
restored map and journal remain available. Long observation gaps beyond 24 hours reset
evidence. Pending reviews survive restart and are reconsidered only when their evidence
becomes outdated. The map snapshot and proposer checkpoint are captured separately;
restore reconciles candidate status against relationships already present in the map.
A clean shutdown saves immediately; an unclean exit can lose up to `persist.interval`
of progress. This checkpoint is separate from the state estimator's raw windows, which
still restart cold. Snapshot format 6 is current. Older versions, including format 5,
are rejected; older binaries cannot load format 6.

This is a statistical acceptance policy, on by default, **not proof of causation**. Directed
confirmations still participate in estimates; associations do not. This feature does
not add probation or automatic retirement of accepted edges. `level: suggest`
records proposed approvals without applying them. `level: rules` alone does not disable
model calls: both model backends are `none` by default, which is rules-only operation.

An agent's rejection or deferral is not final: the pair is still tested, and the candidate
returns to pending, to be reviewed again, once its evidence moves materially or crosses
the persistent-correlation approval threshold. A reviewed candidate is not reviewed again
until then, so the models are not asked the same question every cycle.
A candidate whose end is stale waits, and is counted in the status's `waiting`, not in `due`. The decision record holds the candidate, both
properties as read, the text each model was given, each model's answer, the tool calls,
and the level and thresholds in force. `GET /state` carries the same `autonomy` status, so
a reader of the map can see the level it was shaped under — with the capture backend, its
`capture` counts too, including `capture.dir`, the directory's path on the agent's host.

Every part is chosen by name — the rules, the evidence renderer, each tier's backend, URL
and model, and the reasoning tools — from registries in `pkg/autonomy`. Each tier has its
own URL, so the decision model can run on the node and the reasoning model elsewhere. A
new backend, rule, tool or renderer is a type implementing `Decider`, `Reasoner`, `Rule`,
`Tool` or `Renderer`, registered under a name in an `init` function; nothing else changes.
Bearer tokens for a backend are `loops.review.decision.api_key` and
`loops.review.reasoning.api_key`; write them as `${VAR}` to read them from the
environment and keep them out of the file. The agent reads no variable on its own.

The thresholds are uncalibrated defaults set by what each action costs to undo.
