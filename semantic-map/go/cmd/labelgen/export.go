package main

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io/fs"
	"os"
	"path/filepath"
	"regexp"
	"sort"
	"strings"
	"time"

	"github.com/DiyazY/di-agent/internal/scripted"
	"github.com/DiyazY/di-agent/pkg/autonomy"
	"github.com/DiyazY/di-agent/pkg/domain"
	"github.com/DiyazY/di-agent/pkg/profiles"
	"github.com/DiyazY/di-agent/pkg/semmap"
	"github.com/DiyazY/di-agent/pkg/spec"
	"github.com/DiyazY/di-agent/pkg/statemap"
	"github.com/DiyazY/di-agent/pkg/types"
)

// Options configures an export.
type Options struct {
	Out           string
	SplitByFamily bool
	Domain        *domain.Spec // nil: no domain model, as with domain.path none
	DomainRef     DomainRef    // where Domain came from, recorded in the output
	MaxPairs      int

	// onSnapshot, when set, is called with the live map at each review moment a
	// snapshot is taken, while the map is in the state the snapshot records. Tests
	// use it to compare the live tools with the snapshot-backed ones.
	onSnapshot func(sm *semmap.SemanticMap, id string, snap []byte)
}

// DomainRef pins the domain spec an export ran with: the resolved path ("none"
// without one) and the sha256 of its bytes ("" without one).
type DomainRef struct {
	Path   string `json:"path"`
	SHA256 string `json:"sha256"`
}

// Unlabelled marks an end the scenario does not emit — a property the map derived
// from the domain model, say — for which the generator has no truth. Such records
// are counted in the summary and not written.
const Unlabelled = "unlabelled"

// RecordSource is every record's source: the scripted simulator.
const RecordSource = "sim"

// scriptSource is the source the scripted samples carry, and so what the evidence and
// its renderings say read a property: constant, so no scenario name or family reaches
// them.
const scriptSource = "system-script"

// Record is one candidate as the review loop first saw it.
type Record struct {
	ID              string `json:"id"` // <scenario name>/<candidate id>
	CandidateID     string `json:"candidate_id"`
	Source          string `json:"source"` // RecordSource
	Scenario        string `json:"scenario"`
	Family          string `json:"family"`
	Seed            int64  `json:"seed"`
	ReviewAtSeconds int    `json:"review_at_seconds"`
	Cycle           int    `json:"cycle"`

	From       string `json:"from"`
	To         string `json:"to"`
	Undirected bool   `json:"undirected"`

	// The Evidence the review built, field for field.
	AbsR                  float64          `json:"abs_r"` // CandidateEdge.MIScore
	NObservations         int              `json:"n_observations"`
	PValue                float64          `json:"p_value"`
	PBar                  float64          `json:"p_bar"`
	Kind                  string           `json:"kind"`
	Direction             string           `json:"direction"`
	Caveats               []string         `json:"caveats"`
	PersistentWindows     int              `json:"persistent_windows"`
	PersistencePairs      int              `json:"persistence_pairs"`
	PersistenceWindowSize int              `json:"persistence_window_size"`
	FromProperty          PropertyEvidence `json:"from_property"`
	ToProperty            PropertyEvidence `json:"to_property"`
	Neighbours            []Neighbour      `json:"neighbours"`

	Renderer  string `json:"renderer"`
	Rendering string `json:"rendering"`

	// Label is the truth for From → To; LabelReverse, for an undirected candidate,
	// the truth for To → From, so a chosen orientation can be scored.
	Label        string `json:"label"`
	LabelReverse string `json:"label_reverse,omitempty"`
	// Stratum is the kind of case the pair is (scripted.StratumOf: from the
	// generator's mechanism tags of its ends and its label), for metrics reported per
	// stratum. Ground truth like Label: never a model input.
	Stratum string `json:"stratum"`

	Tier0        Tier0  `json:"tier0"`
	SnapshotID   string `json:"snapshot_id"`
	DomainSHA256 string `json:"domain_sha256"`
}

// ReviewRecord is a review of a candidate after its first, in the Record schema:
// ReviewIndex counts the candidate's reviews from 0 (the first, which is the Record
// in tier0/tier1), and Reproposal says the candidate had left the proposer's history
// — an end retired, say — and was raised again since its previous review.
type ReviewRecord struct {
	Record
	ReviewIndex int  `json:"review_index"`
	Reproposal  bool `json:"reproposal"`
}

// PropertyEvidence is one end of a candidate as the review read it.
type PropertyEvidence struct {
	ID            string      `json:"id"`
	Subject       string      `json:"subject,omitempty"`
	Kind          string      `json:"kind"`
	Unit          string      `json:"unit,omitempty"`
	Range         *[2]float64 `json:"range,omitempty"`
	Value         float64     `json:"value"`
	NObservations int         `json:"n_observations"`
	Status        string      `json:"status"`
	Source        string      `json:"source,omitempty"`
}

// Neighbour is another pending candidate sharing an end, as the renderer lists it.
type Neighbour struct {
	CandidateID   string  `json:"candidate_id"`
	From          string  `json:"from"`
	To            string  `json:"to"`
	Undirected    bool    `json:"undirected"`
	AbsR          float64 `json:"abs_r"`
	NObservations int     `json:"n_observations"`
	Kind          string  `json:"kind"`
	Direction     string  `json:"direction"`
}

// Tier0 is what the configured rules made of the candidate at that review.
type Tier0 struct {
	Settled bool   `json:"settled"`
	Rule    string `json:"rule,omitempty"`
	Action  string `json:"action,omitempty"` // confirm, or associate
	Why     string `json:"why,omitempty"`
}

// Summary counts what an export wrote.
type Summary struct {
	Domain   DomainRef                `json:"domain"`
	Families map[string]*FamilyCounts `json:"families"`
}

type FamilyCounts struct {
	Scenarios   int            `json:"scenarios"`
	Tier0       int            `json:"tier0"`
	Tier1       int            `json:"tier1"`
	Tier0Labels map[string]int `json:"tier0_labels"`
	Tier1Labels map[string]int `json:"tier1_labels"`
	Tier0Strata map[string]int `json:"tier0_strata"`
	Tier1Strata map[string]int `json:"tier1_strata"`
	// Unlabelled counts first reviews left out because an end is not a scenario
	// property; Reviews the later reviews written to reviews/, and
	// UnlabelledReviews the later reviews left out for the same reason.
	Unlabelled        int `json:"unlabelled"`
	Reviews           int `json:"reviews"`
	Reproposals       int `json:"reproposals"`
	UnlabelledReviews int `json:"unlabelled_reviews"`
}

type scenarioFile struct {
	Path     string
	Family   string
	Scenario *scripted.Scenario
}

// scenarioFiles loads the named files and every *.json under the named directories,
// in path order. The family is the scenario's own, or its directory's name.
func scenarioFiles(args []string) ([]scenarioFile, error) {
	seen := map[string]bool{}
	var paths []string
	for _, arg := range args {
		arg = strings.TrimSpace(arg)
		if arg == "" {
			continue
		}
		info, err := os.Stat(arg)
		if err != nil {
			return nil, err
		}
		if !info.IsDir() {
			paths = append(paths, arg)
			continue
		}
		err = filepath.WalkDir(arg, func(p string, d fs.DirEntry, err error) error {
			if err == nil && !d.IsDir() && strings.HasSuffix(p, ".json") {
				paths = append(paths, p)
			}
			return err
		})
		if err != nil {
			return nil, err
		}
	}
	sort.Strings(paths)
	var out []scenarioFile
	for _, p := range paths {
		if seen[p] {
			continue
		}
		seen[p] = true
		sc, err := scripted.LoadScenario(p)
		if err != nil {
			return nil, err
		}
		family := sc.Family
		if family == "" {
			abs, err := filepath.Abs(p)
			if err != nil {
				return nil, err
			}
			family = filepath.Base(filepath.Dir(abs))
		}
		out = append(out, scenarioFile{Path: p, Family: family, Scenario: sc})
	}
	if len(out) == 0 {
		return nil, fmt.Errorf("no scenario files in %s", strings.Join(args, ", "))
	}
	return out, nil
}

// Export runs every scenario and writes the records, snapshots and summary.
func Export(files []scenarioFile, opt Options) (*Summary, error) {
	sum := &Summary{Domain: opt.DomainRef, Families: map[string]*FamilyCounts{}}
	snapshots := map[string][]byte{}
	type fileKey struct{ tier, name string }
	var order []fileKey
	lines := map[fileKey]*bytes.Buffer{}
	write := func(k fileKey, v any) error {
		if lines[k] == nil {
			lines[k] = &bytes.Buffer{}
			order = append(order, k)
		}
		b, err := json.Marshal(v)
		if err != nil {
			return err
		}
		lines[k].Write(b)
		lines[k].WriteByte('\n')
		return nil
	}
	names := map[string]string{}
	for _, sf := range files {
		// A record's id and its snapshots' are keyed by the scenario's name alone.
		if prev, dup := names[sf.Scenario.Name]; dup {
			return nil, fmt.Errorf("%s: scenario name %q is also %s's: names must be distinct", sf.Path, sf.Scenario.Name, prev)
		}
		names[sf.Scenario.Name] = sf.Path
	}
	for _, sf := range files {
		res, err := runScenario(sf, opt)
		if err != nil {
			return nil, fmt.Errorf("%s: %w", sf.Path, err)
		}
		recs, snaps := res.records, res.snapshots
		for id, b := range snaps {
			if prev, dup := snapshots[id]; dup && !bytes.Equal(prev, b) {
				return nil, fmt.Errorf("%s: snapshot %s is also another scenario's: give the scenarios distinct names", sf.Path, id)
			}
			snapshots[id] = b
		}
		fc := sum.Families[sf.Family]
		if fc == nil {
			fc = &FamilyCounts{Tier0Labels: map[string]int{}, Tier1Labels: map[string]int{},
				Tier0Strata: map[string]int{}, Tier1Strata: map[string]int{}}
			sum.Families[sf.Family] = fc
		}
		fc.Scenarios++
		fc.Unlabelled += res.unlabelled
		fc.UnlabelledReviews += res.unlabelledReviews
		name := "candidates"
		if opt.SplitByFamily {
			name = sf.Family
		}
		for _, r := range recs {
			k := fileKey{"tier1", name}
			if r.Tier0.Settled {
				k.tier = "tier0"
				fc.Tier0++
				fc.Tier0Labels[r.Label]++
				fc.Tier0Strata[r.Stratum]++
			} else {
				fc.Tier1++
				fc.Tier1Labels[r.Label]++
				fc.Tier1Strata[r.Stratum]++
			}
			if err := write(k, r); err != nil {
				return nil, err
			}
		}
		for _, r := range res.reviews {
			fc.Reviews++
			if r.Reproposal {
				fc.Reproposals++
			}
			if err := write(fileKey{"reviews", name}, r); err != nil {
				return nil, err
			}
		}
	}
	for _, dir := range []string{"tier0", "tier1", "reviews", "snapshots"} {
		if err := os.MkdirAll(filepath.Join(opt.Out, dir), 0o755); err != nil {
			return nil, err
		}
	}
	for _, k := range order {
		if err := os.WriteFile(filepath.Join(opt.Out, k.tier, safeName(k.name)+".jsonl"), lines[k].Bytes(), 0o644); err != nil {
			return nil, err
		}
	}
	for id, b := range snapshots {
		if err := os.WriteFile(filepath.Join(opt.Out, "snapshots", id+".json"), b, 0o644); err != nil {
			return nil, err
		}
	}
	b, err := json.MarshalIndent(sum, "", "  ")
	if err != nil {
		return nil, err
	}
	return sum, os.WriteFile(filepath.Join(opt.Out, "summary.json"), append(b, '\n'), 0o644)
}

// domainRefOf pins the domain spec at path: its absolute path and the sha256 of its
// bytes.
func domainRefOf(path string) (DomainRef, error) {
	abs, err := filepath.Abs(path)
	if err != nil {
		return DomainRef{}, err
	}
	b, err := os.ReadFile(abs)
	if err != nil {
		return DomainRef{}, err
	}
	h := sha256.Sum256(b)
	return DomainRef{Path: abs, SHA256: hex.EncodeToString(h[:])}, nil
}

// nodeID is the identity of the simulated machine every scenario runs on.
const nodeID = "node"

// runScenario drives one scenario through the stack the daemon assembles — the
// edge-minimal profile over a state model configured from spec.Default(), the
// scripted collector, the lifecycle sweep, and the autonomy reviewer at the default
// level, rules and renderer — on a clock that follows the collector's timestamps.
//
// The reviewer's decision model is captureDecider: it renders the evidence it is
// given and answers nothing, so every candidate no rule settles is left undecided
// and the map evolves as if tier 1 abstained. A candidate's first review is its
// Record; every later review, a re-proposal's included, is a ReviewRecord.
func runScenario(sf scenarioFile, opt Options) (*scenarioResult, error) {
	sc := sf.Scenario
	d := spec.Default()
	start := time.Date(2026, 1, 1, 0, 0, 0, 0, time.UTC)
	now := start
	pairWindowS := int(d.Map.PairWindow / time.Second)
	state := statemap.New(statemap.Config{
		Owner:                   nodeID,
		StaleAfter:              d.Map.StaleAfter,
		RetireAfter:             d.Map.RetireAfter,
		ConvergenceObservations: int(d.Profile.Convergence),
		Alpha:                   d.Profile.Alpha,
		AlphaSlow:               d.Profile.AlphaSlow,
		AdmitUnknown:            d.Map.Admit,
		Learn:                   d.Map.Learn,
		LearnConfig: statemap.LearnConfig{
			PairWindowSeconds: pairWindowS,
			MinSupport:        orDefault(d.Map.PairSupport, 8),
			Window:            orDefault(d.Map.PairHistory, 60),
		},
	}, statemap.NewJournal(d.Map.JournalSize))
	state.SetClock(func() time.Time { return now })
	state.SetMonotonic(func() time.Duration { return now.Sub(start) + time.Second })
	prop := d.Map.Proposer
	minSpread, fdr := prop.MinSpread, prop.FDR
	sm, err := profiles.Build(d.Profile.Name, profiles.Config{
		EMAAlpha: d.Profile.Alpha, EMAAlphaSlow: d.Profile.AlphaSlow, ConvergenceThreshold: d.Profile.Convergence,
		MinTrustScore: d.Profile.MinTrust, NodeID: nodeID,
		UseProposer: prop.Enabled, ProposerThreshold: prop.Threshold, ProposerMinPairs: prop.MinPairs,
		ProposerMinSpread: &minSpread, ProposerFDR: &fdr, ProposerMaxPairs: opt.MaxPairs,
		UseRuleBasedTuner: d.Map.Tuner, DomainSpec: opt.Domain,
		PairWindowSeconds: pairWindowS, PairMinSupport: d.Map.PairSupport, PairWindow: d.Map.PairHistory,
		StateMap: state,
	})
	if err != nil {
		return nil, err
	}

	rv := d.Loops.Review
	level, err := autonomy.ParseLevel(rv.Level)
	if err != nil {
		return nil, err
	}
	cfg, err := autonomy.Build(sm, autonomy.Parts{Renderer: rv.Renderer, Rules: rv.Rules, DecisionBackend: captureBackend})
	if err != nil {
		return nil, err
	}
	dec := cfg.Decider.(*captureDecider)
	cfg.Level, cfg.Interval, cfg.MaxPer = level, rv.Interval, rv.PerCycle
	cfg.Thresholds = autonomy.Thresholds{Confirm: rv.Thresholds.Confirm, Reject: rv.Thresholds.Reject, Defer: rv.Thresholds.Defer}
	cfg.Logf = func(string, ...any) {}
	cfg.Now = func() time.Time { return now }
	rules := cfg.Rules
	var tap func(autonomy.Evidence)
	cfg.Rules = make([]autonomy.Rule, len(rules))
	for i, r := range rules {
		cfg.Rules[i] = tapRule{Rule: r, tap: func(ev autonomy.Evidence) {
			if i == 0 && tap != nil {
				tap(ev)
			}
		}}
	}
	reviewer, err := autonomy.New(sm, cfg)
	if err != nil {
		return nil, err
	}

	collector, err := scripted.NewSystemScript(nodeID, sc, start)
	if err != nil {
		return nil, err
	}
	collector.Logf = func(string, ...any) {}
	collector.SetSourceID(scriptSource)
	labels := scripted.Labels(*sc)
	key := safeName(sc.Name)

	res := &scenarioResult{snapshots: map[string][]byte{}}
	reviews := map[string]int{} // a candidate's reviews so far
	// reviewed is whether the proposer holds a review of the candidate. Every review
	// stamps one, and only forgetting the candidate takes it away, so a candidate
	// reviewed before that holds none now was forgotten and raised again.
	reviewed := map[string]bool{}
	cycle, sec := 0, 0
	review := func() error {
		cycle++
		var captured []*Record
		var later []*ReviewRecord
		var snap []byte
		var snapErr error
		id := fmt.Sprintf("%s.t%06d", key, sec)
		hist, err := sm.CandidateHistory()
		if err != nil {
			return err
		}
		clear(reviewed)
		for _, c := range hist {
			reviewed[c.CandidateID] = c.Review != nil
		}
		tap = func(ev autonomy.Evidence) {
			cid := ev.Candidate.CandidateID
			n := reviews[cid]
			reviews[cid]++
			reproposal := n > 0 && !reviewed[cid]
			reviewed[cid] = true
			r := record(ev, rules, dec.render, labels, sf, opt.DomainRef.SHA256, sec, cycle)
			switch {
			case r.Label == Unlabelled && n == 0:
				res.unlabelled++
			case r.Label == Unlabelled:
				res.unlabelledReviews++
			case n == 0:
				captured = append(captured, r)
			default:
				later = append(later, &ReviewRecord{Record: *r, ReviewIndex: n, Reproposal: reproposal})
			}
		}
		// The first model call of a cycle comes after the rules have settled what they
		// settle, and before any model's answer is recorded: the map tier 1 reads.
		take := func() {
			if snap != nil || snapErr != nil {
				return
			}
			snap, snapErr = snapshotOf(sm, reviewer, sf, id, start, sec, cycle)
			if snapErr == nil && opt.onSnapshot != nil {
				opt.onSnapshot(sm, id, snap)
			}
		}
		dec.onDecide = take
		reviewer.Cycle(context.Background())
		tap, dec.onDecide = nil, nil
		if len(captured) == 0 && len(later) == 0 {
			return nil
		}
		take()
		if snapErr != nil {
			return snapErr
		}
		res.snapshots[id] = snap
		for _, r := range captured {
			r.SnapshotID = id
		}
		for _, r := range later {
			r.SnapshotID = id
		}
		res.records = append(res.records, captured...)
		res.reviews = append(res.reviews, later...)
		return nil
	}

	// The daemon's cadences: the review loop runs a cycle at start and then every
	// interval (the pace may stretch that on a live daemon; here it is fixed), and the
	// sweep runs every half staleness window.
	sweep := sweepEvery(d.Map.SweepInterval, state.StaleAfter())
	nextSweep, nextCycle := sweep, cfg.Interval
	if err := review(); err != nil {
		return nil, err
	}
	ticks := sc.DurationSeconds / sc.TickSeconds
	for i := 1; i <= ticks; i++ {
		samples, err := collector.Collect()
		if err != nil {
			return nil, err
		}
		now = collector.At(int64(i))
		sec = i * sc.TickSeconds
		for _, s := range samples {
			if err := sm.IngestSample(s); err != nil {
				return nil, fmt.Errorf("tick %d: ingest %s: %w", i, s.MetricType, err)
			}
		}
		elapsed := now.Sub(start)
		if elapsed >= nextSweep {
			state.Sweep()
			for nextSweep <= elapsed {
				nextSweep += sweep
			}
		}
		if elapsed >= nextCycle {
			if err := review(); err != nil {
				return nil, err
			}
			for nextCycle <= elapsed {
				nextCycle += cfg.Interval
			}
		}
	}
	return res, nil
}

// scenarioResult is what one scenario produced.
type scenarioResult struct {
	records   []*Record       // first reviews, labelled
	reviews   []*ReviewRecord // later reviews, labelled
	snapshots map[string][]byte
	// unlabelled and unlabelledReviews count the first and later reviews left out
	// because an end is not a scenario property.
	unlabelled, unlabelledReviews int
}

// record builds a candidate's record from the evidence its review built, applying
// the configured rules to it as the reviewer's tier 0 does.
func record(ev autonomy.Evidence, rules []autonomy.Rule, render autonomy.Renderer, labels map[scripted.Pair]scripted.Label,
	sf scenarioFile, domainSHA string, sec, cycle int) *Record {
	c := ev.Candidate
	r := &Record{
		ID: sf.Scenario.Name + "/" + c.CandidateID, CandidateID: c.CandidateID, Source: RecordSource,
		Scenario: sf.Scenario.Name, Family: sf.Family, Seed: sf.Scenario.Seed, DomainSHA256: domainSHA,
		ReviewAtSeconds: sec, Cycle: cycle,
		From: c.FromID, To: c.ToID, Undirected: c.Undirected,
		AbsR: c.MIScore, NObservations: c.NObservations, PValue: c.PValue, PBar: c.PBar,
		Kind: c.Kind, Direction: direction(c.Direction), Caveats: append([]string{}, c.Caveats...),
		PersistentWindows: c.PersistentWindows, PersistencePairs: c.PersistencePairs,
		PersistenceWindowSize: c.PersistenceWindowSize,
		FromProperty:          propertyEvidence(ev.From), ToProperty: propertyEvidence(ev.To),
		Neighbours: []Neighbour{},
		Renderer:   render.Name(), Rendering: render.Render(ev, ""),
		Label: labelOf(labels, c.FromID, c.ToID),
	}
	for _, n := range ev.Neighbours {
		r.Neighbours = append(r.Neighbours, Neighbour{CandidateID: n.CandidateID, From: n.FromID, To: n.ToID,
			Undirected: n.Undirected, AbsR: n.MIScore, NObservations: n.NObservations, Kind: n.Kind,
			Direction: direction(n.Direction)})
	}
	if c.Undirected {
		r.LabelReverse = labelOf(labels, c.ToID, c.FromID)
	}
	if r.Label != Unlabelled && (!c.Undirected || r.LabelReverse != Unlabelled) {
		r.Stratum = string(scripted.StratumOf(*sf.Scenario, c.FromID, c.ToID, scripted.Label(r.Label),
			scripted.Label(r.LabelReverse), c.Undirected))
	}
	for _, rule := range rules {
		if action, why, ok := rule.Apply(ev); ok {
			r.Tier0 = Tier0{Settled: true, Rule: rule.Name(), Action: action, Why: why}
			break
		}
	}
	return r
}

func labelOf(labels map[scripted.Pair]scripted.Label, from, to string) string {
	if l, ok := labels[scripted.Pair{From: from, To: to}]; ok {
		return string(l)
	}
	return Unlabelled
}

func propertyEvidence(p statemap.Property) PropertyEvidence {
	out := PropertyEvidence{ID: p.ID, Subject: p.Subject, Kind: string(p.Kind), Unit: p.Unit, Value: p.Value,
		NObservations: p.NObservations, Status: string(p.Status), Source: p.Source}
	if p.RangeDeclared {
		rng := p.Range
		out.Range = &rng
	}
	return out
}

func direction(d types.Direction) string {
	if d == types.Negative {
		return "negative"
	}
	return "positive"
}

// Snapshot is the map at one review moment: what the read-only reasoning tools
// (get_property, get_state, get_candidates) read, so a replay answers as the live
// tools would have.
type Snapshot struct {
	SnapshotID string `json:"snapshot_id"`
	Scenario   string `json:"scenario"`
	Family     string `json:"family"`
	Seed       int64  `json:"seed"`
	AtSeconds  int    `json:"at_seconds"`
	Cycle      int    `json:"cycle"`
	// State is GET /state?status=active,stale,unobservable,retired: every property
	// whatever its status, since get_property answers for any.
	State StateResponse `json:"state"`
	// Relationships is every relationship, as get_property's endpoint lookups see
	// them, including any whose end the view does not select.
	Relationships []statemap.Relationship `json:"relationships"`
	// Explanations is statemap.Map.Explain for each property in State.
	Explanations map[string]string `json:"explanations"`
	// Candidates is the proposer's whole history, which get_candidates filters.
	Candidates []*types.CandidateEdge `json:"candidates"`
	// Ontology is the domain model's vocabulary as the map reports it, which
	// get_graph lists and the Explain validator checks construct and proposition
	// citations against. Empty lists without a domain model.
	Ontology *SnapshotOntology `json:"ontology"`
}

// SnapshotOntology is semmap's Constructs and Propositions at the review moment.
// Propositions are as the map reports them, with the strength in force and the
// retirement overlaid from the state model. The overlay is idempotent, so a replay
// that overlays them again from the same relationships reports the same.
type SnapshotOntology struct {
	Constructs   []*types.Construct   `json:"constructs"`
	Propositions []*types.Proposition `json:"propositions"`
}

// StateResponse is GET /state's body (agentmain's stateResponse).
type StateResponse struct {
	statemap.StateView
	Discovery *types.DiscoveryCounts `json:"discovery,omitempty"`
	Autonomy  *autonomy.Status       `json:"autonomy,omitempty"`
}

// snapshotOf serialises the map now. Two things are made deterministic that a live
// GET /state would not be: pace_since, which the state model stamps from the wall
// clock when it is built, is the scenario's start (the pace never changes here); and
// the candidate history is sorted by id, where the proposer keeps emission order, so
// a snapshot reads the same whatever order one reading raised its candidates in
// (get_candidates sorts by id too, live or replayed).
//
// The peer registry is not recorded: labelgen registers no peers, and a snapshot of
// a map that had some is refused rather than replayed with an empty registry. Nor is
// the journal, which get_history reads (see notServed in toolserver.go).
func snapshotOf(sm *semmap.SemanticMap, r *autonomy.Reviewer, sf scenarioFile, id string, start time.Time,
	sec, cycle int) ([]byte, error) {
	st := sm.State()
	s := Snapshot{SnapshotID: id, Scenario: sf.Scenario.Name, Family: sf.Family,
		Seed: sf.Scenario.Seed, AtSeconds: sec, Cycle: cycle, Explanations: map[string]string{}}
	s.State.StateView = st.State(statemap.Query{Statuses: []statemap.Status{
		statemap.Active, statemap.Stale, statemap.Unobservable, statemap.Retired}})
	disc, err := sm.Discovery()
	if err != nil {
		return nil, err
	}
	status := r.Status()
	s.State.Discovery, s.State.Autonomy = disc, &status
	s.State.PaceSince = start
	s.Relationships = st.Relationships("", "")
	if s.Relationships == nil {
		s.Relationships = []statemap.Relationship{}
	}
	for _, p := range s.State.Properties {
		if text, err := st.Explain(p.ID); err == nil {
			s.Explanations[p.ID] = text
		}
	}
	if s.Candidates, err = sm.CandidateHistory(); err != nil {
		return nil, err
	}
	sort.SliceStable(s.Candidates, func(i, j int) bool { return s.Candidates[i].CandidateID < s.Candidates[j].CandidateID })
	s.Ontology = &SnapshotOntology{Constructs: []*types.Construct{}, Propositions: []*types.Proposition{}}
	cs, err := sm.Constructs()
	if err != nil {
		return nil, err
	}
	ps, err := sm.Propositions()
	if err != nil {
		return nil, err
	}
	s.Ontology.Constructs = append(s.Ontology.Constructs, cs...)
	s.Ontology.Propositions = append(s.Ontology.Propositions, ps...)
	if list, err := sm.Peers().List(); err != nil {
		return nil, err
	} else if len(list) > 0 {
		return nil, fmt.Errorf("the map has %d peers, which a snapshot does not record", len(list))
	}
	b, err := json.Marshal(s)
	if err != nil {
		return nil, err
	}
	return append(b, '\n'), nil
}

// captureBackend is the decision backend runScenario configures: registered like any
// other, so autonomy.Build hands it the configured renderer.
const captureBackend = "labelgen-capture"

func init() {
	autonomy.RegisterDecider(captureBackend, func(_ autonomy.Spec, r autonomy.Renderer) (autonomy.Decider, error) {
		return &captureDecider{render: r}, nil
	})
}

// captureDecider is a tier 1 that abstains: it renders what it is given, as a real
// backend would, and returns no probabilities, which the reviewer records as
// undecided.
type captureDecider struct {
	render   autonomy.Renderer
	onDecide func()
}

func (*captureDecider) Name() string { return captureBackend }

func (c *captureDecider) Decide(_ context.Context, e autonomy.Evidence, analysis string) (*autonomy.Verdict, error) {
	if c.onDecide != nil {
		c.onDecide()
	}
	return &autonomy.Verdict{Model: captureBackend, Backend: captureBackend, Prompt: c.render.Name(),
		State: c.render.Render(e, analysis), Actions: map[string]float64{}}, nil
}

// tapRule is a configured rule that also hands the evidence of every review to tap.
// The reviewer asks the rules twice: to see whether a candidate is due, with the
// candidate alone, and inside the review, with the Evidence it built; only the second
// names its ends.
type tapRule struct {
	autonomy.Rule
	tap func(autonomy.Evidence)
}

func (t tapRule) Apply(ev autonomy.Evidence) (string, string, bool) {
	if ev.From.ID != "" {
		t.tap(ev)
	}
	return t.Rule.Apply(ev)
}

// sweepEvery is agentmain's: the explicit interval, else half the staleness window,
// floored at five seconds.
func sweepEvery(explicit, staleAfter time.Duration) time.Duration {
	if explicit > 0 {
		return explicit
	}
	if d := staleAfter / 2; d >= 5*time.Second {
		return d
	}
	return 5 * time.Second
}

func orDefault(v, def int) int {
	if v <= 0 {
		return def
	}
	return v
}

var unsafe = regexp.MustCompile(`[^A-Za-z0-9._-]+`)

func safeName(s string) string { return unsafe.ReplaceAllString(s, "_") }

func sortedKeys[V any](m map[string]V) []string {
	out := make([]string, 0, len(m))
	for k := range m {
		out = append(out, k)
	}
	sort.Strings(out)
	return out
}
