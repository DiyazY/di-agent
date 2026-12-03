package autonomy_test

import (
	"bufio"
	"context"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/DiyazY/di-agent/internal/minimal"
	"github.com/DiyazY/di-agent/pkg/autonomy"
	"github.com/DiyazY/di-agent/pkg/semmap"
	"github.com/DiyazY/di-agent/pkg/statemap"
	"github.com/DiyazY/di-agent/pkg/types"
)

// captureRig is a semantic map over a real proposer, fed three properties whose
// pairs it raises as candidates: a composition (cpu@pod:a against cpu), which the
// composition rule settles, and two the rules leave open.
type captureRig struct {
	state *statemap.Map
	sm    *semmap.SemanticMap
	p     *minimal.MICorrelationProposer
	base  time.Time
	i     int
	mu    sync.Mutex
}

func newCaptureRig(t testing.TB) *captureRig {
	t.Helper()
	state := statemap.New(statemap.Config{AdmitUnknown: true}, statemap.NewJournal(0))
	p := minimal.NewMICorrelationProposer(state, 0.9, 6, 12, 0)
	sm := semmap.New(minimal.NewOntologyFromSpec(nil), nil, p, minimal.NewDisabledTuner())
	sm.AttachState(state)
	return &captureRig{state: state, sm: sm, p: p, base: time.Date(2026, 1, 1, 0, 0, 0, 0, time.UTC)}
}

// feed records n readings of each property.
func (r *captureRig) feed(t testing.TB, n int) {
	t.Helper()
	r.mu.Lock()
	defer r.mu.Unlock()
	rng := &[2]float64{0, 1}
	for k := 0; k < n; k++ {
		at := r.base.Add(time.Duration(r.i) * 10 * time.Second)
		x := float64(r.i%12) / 12
		for _, reading := range []types.PropertyReading{
			{ID: "cpu@pod:a", Subject: "pod:a", At: at, Value: x, Range: rng},
			{ID: "mem@pod:a", Subject: "pod:a", At: at, Value: 0.2 + 0.7*x, Range: rng},
			{ID: "cpu", At: at, Value: 0.1 + 0.8*x, Range: rng},
		} {
			if err := r.state.Record(statemap.Observation{ID: reading.ID, Subject: reading.Subject, Value: reading.Value, At: at}); err != nil {
				t.Fatal(err)
			}
			if err := r.p.ObserveProperty(reading); err != nil {
				t.Fatal(err)
			}
		}
		r.i++
	}
}

func (r *captureRig) reviewer(t testing.TB, parts autonomy.Parts) *autonomy.Reviewer {
	t.Helper()
	parts.Rules = []string{"composition", "persistent-correlation"}
	cfg, err := autonomy.Build(r.sm, parts)
	if err != nil {
		t.Fatal(err)
	}
	cfg.Level, cfg.Logf = autonomy.Full, func(string, ...any) {}
	cfg.Now = func() time.Time {
		r.mu.Lock()
		defer r.mu.Unlock()
		return r.base.Add(time.Duration(r.i) * 10 * time.Second)
	}
	rv, err := autonomy.New(r.sm, cfg)
	if err != nil {
		t.Fatal(err)
	}
	return rv
}

func captureParts(dir string, max int64) autonomy.Parts {
	return autonomy.Parts{DecisionBackend: autonomy.CaptureBackend, Decision: autonomy.Spec{Options: map[string]string{
		autonomy.CaptureDirOption: dir, autonomy.CaptureMaxBytesOption: fmt.Sprint(max)}}}
}

func readIndex(t *testing.T, dir string) []autonomy.CaptureLine {
	t.Helper()
	f, err := os.Open(filepath.Join(dir, autonomy.CaptureIndexFile))
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	var out []autonomy.CaptureLine
	sc := bufio.NewScanner(f)
	sc.Buffer(nil, 1<<24)
	for sc.Scan() {
		var l autonomy.CaptureLine
		if err := json.Unmarshal(sc.Bytes(), &l); err != nil {
			t.Fatal(err)
		}
		out = append(out, l)
	}
	return out
}

// TestCaptureAbstainsLikeNone: over the same readings, the capture backend leaves
// the map as no decision backend does — the same statuses, the same relationships —
// and records every candidate the rules leave open as undecided at tier 1.
func TestCaptureAbstainsLikeNone(t *testing.T) {
	none, capt := newCaptureRig(t), newCaptureRig(t)
	rn := none.reviewer(t, autonomy.Parts{})
	rc := capt.reviewer(t, captureParts(t.TempDir(), 0))
	for round := 0; round < 6; round++ {
		none.feed(t, 5)
		capt.feed(t, 5)
		rn.Cycle(context.Background())
		rc.Cycle(context.Background())
	}
	hn, _ := none.sm.CandidateHistory()
	hc, _ := capt.sm.CandidateHistory()
	if len(hn) < 2 || len(hn) != len(hc) {
		t.Fatalf("%d candidates without a backend, %d with capture; want the same, at least 2", len(hn), len(hc))
	}
	// Compared by candidate id, not position: the history's order is the proposer's,
	// which this test does not depend on.
	byID := map[string]*types.CandidateEdge{}
	for _, c := range hc {
		byID[c.CandidateID] = c
	}
	open := 0
	for _, n := range hn {
		c, ok := byID[n.CandidateID]
		if !ok {
			t.Errorf("candidate %s: raised without a backend, not with capture", n.CandidateID)
			continue
		}
		if n.Status != c.Status || n.Reason != c.Reason {
			t.Errorf("candidate %s: %v/%q without a backend, %v/%q with capture", n.CandidateID,
				n.Status, n.Reason, c.Status, c.Reason)
		}
		if c.Status == types.Pending {
			open++
			if rv := c.Review; rv == nil || rv.Action != types.ReviewUndecided || rv.Tier != 1 || rv.Model != autonomy.CaptureBackend {
				t.Errorf("open candidate %s carries review %+v; want undecided at tier 1 by capture", c.CandidateID, rv)
			}
		}
	}
	if open == 0 {
		t.Fatal("no candidate was left open: the test checks nothing about abstaining")
	}
	if a, b := none.state.Relationships("", ""), capt.state.Relationships("", ""); !reflect.DeepEqual(ids(a), ids(b)) {
		t.Errorf("relationships differ: %v without a backend, %v with capture", ids(a), ids(b))
	}
	if s := rc.Status(); s.Applied != rn.Status().Applied || s.Capture == nil || s.Capture.Reviews == 0 {
		t.Errorf("capture status %+v; want the same applied count as without a backend and reviews written", s)
	}
}

func ids(rs []statemap.Relationship) []string {
	out := []string{}
	for _, r := range rs {
		out = append(out, r.ID+"/"+string(r.Provenance))
	}
	return out
}

// TestCaptureRecordsRenderingAndOneSnapshotPerCycle: each review's rendering is the
// renderer's text, verbatim, and the text the decision records; a cycle's reviews
// share one snapshot, which is the map as TakeSnapshot reads it.
func TestCaptureRecordsRenderingAndOneSnapshotPerCycle(t *testing.T) {
	rig := newCaptureRig(t)
	dir := t.TempDir()
	rv := rig.reviewer(t, captureParts(dir, 0))
	rig.feed(t, 30)
	rv.Cycle(context.Background())
	lines := readIndex(t, dir)
	var reviews, cycles []autonomy.CaptureLine
	for _, l := range lines {
		switch l.Kind {
		case "review":
			reviews = append(reviews, l)
		case "cycle":
			cycles = append(cycles, l)
		}
	}
	if len(reviews) < 2 || len(cycles) != 1 {
		t.Fatalf("%d review and %d cycle lines; want at least 2 reviews in one cycle", len(reviews), len(cycles))
	}
	id := cycles[0].SnapshotID
	for _, l := range reviews {
		if l.SnapshotID != id || l.Cycle != 1 || l.Incarnation != rig.state.Incarnation() || l.Renderer != "text-v2" || l.Pass != 1 {
			t.Errorf("review line %+v; want snapshot %s, cycle 1, renderer text-v2", l, id)
		}
	}
	if cycles[0].Seq != rig.state.Journal().Seq() || cycles[0].Reviews < len(reviews) {
		t.Errorf("cycle line %+v; want the journal's seq %d and every review counted", cycles[0], rig.state.Journal().Seq())
	}
	// seq_from: where the cycle began. The cycle's review decisions lie after it.
	if cycles[0].SeqFrom >= cycles[0].Seq {
		t.Errorf("cycle line seq_from %d, seq %d; want the cycle's start before its end", cycles[0].SeqFrom, cycles[0].Seq)
	}
	// The rendering is what the decision recorded as the text tier 1 was given.
	hist, _ := rig.sm.CandidateHistory()
	for _, c := range hist {
		if c.Review == nil || c.Review.Tier != 1 {
			continue
		}
		d, ok := rig.state.Journal().Decision(c.Review.DecisionID)
		if !ok {
			t.Fatalf("no decision %s", c.Review.DecisionID)
		}
		v := d.Inputs["tier1"].(*autonomy.Verdict)
		found := false
		for _, l := range reviews {
			if l.CandidateID == c.CandidateID {
				found = true
				if l.Rendering != v.State || !strings.Contains(l.Rendering, c.FromID) {
					t.Errorf("%s: captured rendering differs from the decision's tier 1 text", c.CandidateID)
				}
			}
		}
		if !found {
			t.Errorf("%s was reviewed at tier 1 and has no review line", c.CandidateID)
		}
	}
	b, err := os.ReadFile(filepath.Join(dir, autonomy.CaptureSnapshotDir, id+".json"))
	if err != nil {
		t.Fatal(err)
	}
	var snap autonomy.CapturedSnapshot
	if err := json.Unmarshal(b, &snap); err != nil {
		t.Fatal(err)
	}
	if !snap.Consistent || snap.Cycle != 1 || snap.SnapshotID != id || len(snap.Candidates) == 0 || len(snap.Explanations) == 0 {
		t.Fatalf("snapshot header %+v; want a consistent cycle-1 snapshot with candidates and explanations", snap.SnapshotID)
	}
	// Taken at the cycle's first model call: after the rules settled what they settle,
	// before any tier 1 review was recorded.
	for _, c := range snap.Candidates {
		if c.Review != nil && c.Review.Tier != 0 {
			t.Errorf("snapshot candidate %s carries a tier %d review: the snapshot was taken after it was recorded",
				c.CandidateID, c.Review.Tier)
		}
	}
	// Serialisation is deterministic: the same map gives the same bytes.
	a1, _ := autonomy.TakeSnapshot(rig.sm, nil)
	a2, _ := autonomy.TakeSnapshot(rig.sm, nil)
	j1, _ := json.Marshal(a1)
	j2, _ := json.Marshal(a2)
	if string(j1) != string(j2) {
		t.Error("two snapshots of an unchanged map differ")
	}
}

// TestCaptureIsCappedAndCounts: at the cap the capture stops writing, says so once
// in the log and once in the index, counts what it did not write, and the reviewer
// goes on abstaining.
func TestCaptureIsCappedAndCounts(t *testing.T) {
	rig := newCaptureRig(t)
	dir := t.TempDir()
	cfg, err := autonomy.Build(rig.sm, captureParts(dir, 600)) // less than one snapshot
	if err != nil {
		t.Fatal(err)
	}
	var logged []string
	var mu sync.Mutex
	cfg.Level = autonomy.Full
	cfg.Logf = func(f string, a ...any) { mu.Lock(); logged = append(logged, fmt.Sprintf(f, a...)); mu.Unlock() }
	rv, err := autonomy.New(rig.sm, cfg)
	if err != nil {
		t.Fatal(err)
	}
	for round := 0; round < 3; round++ {
		rig.feed(t, 12)
		rv.Cycle(context.Background())
	}
	s := rv.Status()
	if s.Capture == nil || !s.Capture.Full || s.Capture.Dropped == 0 || s.Capture.Snapshots != 0 {
		t.Fatalf("capture counts %+v; want full, nothing snapshotted, drops counted", s.Capture)
	}
	if s.Undecided == 0 || s.Errors != 0 {
		t.Fatalf("reviewer status %+v; want undecided reviews and no errors at the cap", s)
	}
	caps := 0
	for _, l := range logged {
		if strings.Contains(l, "reached its cap") {
			caps++
		}
	}
	if caps != 1 {
		t.Errorf("%d cap log lines; want exactly one: %q", caps, logged)
	}
	lines := readIndex(t, dir)
	if len(lines) != 1 || lines[0].Kind != "cap" || lines[0].MaxBytes != 600 {
		t.Errorf("index %+v; want the one cap line", lines)
	}
	if s.Capture.Bytes > 600+256 {
		t.Errorf("%d bytes used against a cap of 600; want at most the cap and one cap line", s.Capture.Bytes)
	}
	// A restart counts what is already there against the cap, and opens full: the
	// index already ends the capture, so it gets no second cap line.
	c, err := autonomy.OpenCapture(dir, 600, nil)
	if err != nil {
		t.Fatal(err)
	}
	if got := c.Counts(); got.Bytes != s.Capture.Bytes || !got.Full {
		t.Errorf("reopened capture %+v; want the %d bytes already written, and full", got, s.Capture.Bytes)
	}
	c.Close()
	for restart := 0; restart < 2; restart++ {
		cfg, err := autonomy.Build(rig.sm, captureParts(dir, 600))
		if err != nil {
			t.Fatal(err)
		}
		cfg.Level = autonomy.Full
		rv, err := autonomy.New(rig.sm, cfg)
		if err != nil {
			t.Fatal(err)
		}
		rig.feed(t, 12)
		rv.Cycle(context.Background())
	}
	if lines := readIndex(t, dir); len(lines) != 1 || lines[0].Kind != "cap" {
		t.Errorf("index after two restarts at the cap %+v; want still the one cap line", lines)
	}
}

// TestCaptureRefusesAReasoningBackend: capture abstains on every review, and an
// abstention goes on to the reasoning model when one is configured, so a capture run
// paired with one would evaluate a model after all. The pairing is refused.
func TestCaptureRefusesAReasoningBackend(t *testing.T) {
	rig := newCaptureRig(t)
	p := captureParts(t.TempDir(), 1<<20)
	p.ReasoningBackend = "openai-tools"
	if _, err := autonomy.Build(rig.sm, p); err == nil || !strings.Contains(err.Error(), "evaluates no model") {
		t.Fatalf("capture with a reasoning backend: %v; want a refusal", err)
	}
}

// TestCaptureDoesNotMutateTheMap: a capture call — rendering, snapshot, index
// line — leaves the map's revision, journal and candidates as they were.
func TestCaptureDoesNotMutateTheMap(t *testing.T) {
	rig := newCaptureRig(t)
	dir := t.TempDir()
	cfg, err := autonomy.Build(rig.sm, captureParts(dir, 0))
	if err != nil {
		t.Fatal(err)
	}
	cfg.Logf = func(string, ...any) {}
	if _, err := autonomy.New(rig.sm, cfg); err != nil {
		t.Fatal(err)
	}
	rig.feed(t, 30)
	pending, _ := rig.sm.PendingCandidates()
	if len(pending) == 0 {
		t.Fatal("no pending candidate")
	}
	from, _ := rig.state.Property(pending[0].FromID)
	to, _ := rig.state.Property(pending[0].ToID)
	ev := autonomy.Evidence{Candidate: *pending[0], From: from, To: to}
	rev, seq := rig.state.Revision(), rig.state.Journal().Seq()
	before, _ := rig.sm.CandidateHistory()
	v, err := cfg.Decider.Decide(context.Background(), ev, "")
	if err != nil || len(v.Actions) != 0 || v.State == "" {
		t.Fatalf("verdict %+v, %v; want no probabilities and the rendering", v, err)
	}
	after, _ := rig.sm.CandidateHistory()
	if rig.state.Revision() != rev || rig.state.Journal().Seq() != seq || !reflect.DeepEqual(before, after) {
		t.Fatal("a capture call changed the map")
	}
	if n, _ := os.ReadDir(filepath.Join(dir, autonomy.CaptureSnapshotDir)); len(n) != 1 {
		t.Fatalf("%d snapshot files; want 1", len(n))
	}
}

// TestCaptureUnderConcurrency runs cycles, readings and status reads at once, for
// the race detector.
func TestCaptureUnderConcurrency(t *testing.T) {
	rig := newCaptureRig(t)
	dir := t.TempDir()
	rv := rig.reviewer(t, captureParts(dir, 0))
	rig.feed(t, 20)
	var wg sync.WaitGroup
	for g := 0; g < 3; g++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for k := 0; k < 5; k++ {
				rv.Cycle(context.Background())
				_ = rv.Status()
			}
		}()
	}
	wg.Add(1)
	go func() {
		defer wg.Done()
		for k := 0; k < 20; k++ {
			rig.feed(t, 1)
		}
	}()
	wg.Wait()
	seen := map[string]bool{}
	for _, l := range readIndex(t, dir) {
		if l.Kind != "cycle" {
			continue
		}
		key := fmt.Sprintf("%d.%d", l.Incarnation, l.Cycle)
		if seen[key] {
			t.Errorf("cycle %s has two cycle lines", key)
		}
		seen[key] = true
		if _, err := os.Stat(filepath.Join(dir, autonomy.CaptureSnapshotDir, l.SnapshotID+".json")); err != nil {
			t.Errorf("cycle %s names snapshot %q: %v", key, l.SnapshotID, err)
		}
	}
	if len(seen) == 0 {
		t.Fatal("no cycle reviewed anything")
	}
}

// TestCaptureNeedsADir: the backend refuses to start without somewhere to write.
func TestCaptureNeedsADir(t *testing.T) {
	rig := newCaptureRig(t)
	if _, err := autonomy.Build(rig.sm, autonomy.Parts{DecisionBackend: autonomy.CaptureBackend}); err == nil {
		t.Fatal("capture without capture_dir was accepted")
	}
	if _, err := autonomy.Build(newFakeMap(t), captureParts(t.TempDir(), 0)); err == nil {
		t.Fatal("capture over a map it cannot snapshot was accepted")
	}
}

// TestCaptureCycleLinesChain: each cycle line's seq_from is where the previous cycle
// ended (a cycle that reviewed nothing writes no line but still moves the start on),
// so a reader can tell a review of a cycle whose line is missing from one of the next.
func TestCaptureCycleLinesChain(t *testing.T) {
	rig := newCaptureRig(t)
	dir := t.TempDir()
	rv := rig.reviewer(t, captureParts(dir, 0))
	var ends []uint64
	for round := 0; round < 5; round++ {
		rig.feed(t, 8)
		rv.Cycle(context.Background())
		ends = append(ends, rig.state.Journal().Seq())
	}
	var cycles []autonomy.CaptureLine
	for _, l := range readIndex(t, dir) {
		if l.Kind == "cycle" {
			cycles = append(cycles, l)
		}
	}
	if len(cycles) < 2 {
		t.Fatalf("%d cycle lines; want at least 2", len(cycles))
	}
	for _, c := range cycles {
		if c.Seq != ends[c.Cycle-1] {
			t.Errorf("cycle %d ends at seq %d; the journal was at %d", c.Cycle, c.Seq, ends[c.Cycle-1])
		}
		if c.Cycle > 1 && c.SeqFrom != ends[c.Cycle-2] {
			t.Errorf("cycle %d: seq_from %d; want the previous cycle's end, %d", c.Cycle, c.SeqFrom, ends[c.Cycle-2])
		}
	}
}

// TestCaptureUnboundEndsCyclesSafely: a capture never bound to a map (built outside
// Build) counts its snapshots as failures and ends its cycles without a panic.
func TestCaptureUnboundEndsCyclesSafely(t *testing.T) {
	rig := newCaptureRig(t)
	cfg, err := autonomy.Build(rig.sm, autonomy.Parts{Rules: []string{"composition", "persistent-correlation"}})
	if err != nil {
		t.Fatal(err)
	}
	c, err := autonomy.OpenCapture(t.TempDir(), 0, plainRenderer{})
	if err != nil {
		t.Fatal(err)
	}
	defer c.Close()
	cfg.Decider, cfg.Level, cfg.Logf = c, autonomy.Full, func(string, ...any) {}
	rv, err := autonomy.New(rig.sm, cfg)
	if err != nil {
		t.Fatal(err)
	}
	rig.feed(t, 30)
	rv.Cycle(context.Background())
	if n := c.Counts(); n.Errors == 0 || n.Snapshots != 0 {
		t.Errorf("unbound capture counts %+v; want failed snapshots counted and none written", n)
	}
}

type plainRenderer struct{}

func (plainRenderer) Name() string { return "plain" }
func (plainRenderer) Render(e autonomy.Evidence, _ string) string {
	return e.Candidate.CandidateID
}
