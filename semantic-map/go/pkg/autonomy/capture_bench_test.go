package autonomy

import (
	"context"
	"fmt"
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/DiyazY/di-agent/internal/minimal"
	"github.com/DiyazY/di-agent/pkg/semmap"
	"github.com/DiyazY/di-agent/pkg/statemap"
	"github.com/DiyazY/di-agent/pkg/types"
)

// benchMap is a map the size of a case-study node's late in a run (run-2026-11-08:
// 372 properties, 32 subjects, 70 relationships, 606 candidates in the history).
type benchMap struct {
	*semmap.SemanticMap
	cands []*types.CandidateEdge
}

func (m benchMap) CandidateHistory() ([]*types.CandidateEdge, error) {
	out := make([]*types.CandidateEdge, len(m.cands))
	for i, c := range m.cands {
		cp := *c
		out[i] = &cp
	}
	return out, nil
}

func newBenchMap(b *testing.B) (benchMap, []string) {
	b.Helper()
	state := statemap.New(statemap.Config{AdmitUnknown: true}, statemap.NewJournal(0))
	sm := semmap.New(minimal.NewOntologyFromSpec(nil), nil, minimal.NewMICorrelationProposer(state, 0.9, 6, 12, 0), minimal.NewDisabledTuner())
	sm.AttachState(state)
	at := time.Date(2026, 1, 1, 0, 0, 0, 0, time.UTC)
	var ids []string
	for s := 0; s < 32; s++ {
		for k := 0; k < 10; k++ {
			ids = append(ids, fmt.Sprintf("metric_%d@pod:workload-%02d", k, s))
		}
	}
	for k := 0; k < 52; k++ {
		ids = append(ids, fmt.Sprintf("node_metric_%02d", k))
	}
	for i, id := range ids {
		subject := ""
		if s, ok := cut(id); ok {
			subject = s
		}
		for n := 0; n < 3; n++ {
			if err := state.Record(statemap.Observation{ID: id, Subject: subject, Value: float64(i%7) / 7, At: at.Add(time.Duration(n) * time.Second)}); err != nil {
				b.Fatal(err)
			}
		}
	}
	for r := 0; r < 70; r++ {
		if err := state.DeclareRelationship(statemap.Relationship{From: ids[r*4], To: ids[320+r%52], Sign: 1,
			Recent: 0.5, Confidence: 0.5, Provenance: statemap.Discovered}); err != nil {
			b.Fatal(err)
		}
	}
	m := benchMap{SemanticMap: sm}
	for c := 0; c < 606; c++ {
		from, to := ids[c%320], ids[320+c%52]
		m.cands = append(m.cands, &types.CandidateEdge{CandidateID: from + "->" + to + fmt.Sprint(c), FromID: from, ToID: to,
			MIScore: 0.9, PValue: 1e-6, NObservations: 60, Status: types.Pending, PBar: 1e-3,
			Caveats: []string{"a caveat"}})
	}
	return m, ids
}

func cut(id string) (string, bool) {
	for i := range id {
		if id[i] == '@' {
			return id[i+1:], true
		}
	}
	return "", false
}

// BenchmarkCaptureSnapshot is the per-cycle cost: reading, serialising and writing
// one snapshot of a case-study-sized map.
func BenchmarkCaptureSnapshot(b *testing.B) {
	m, _ := newBenchMap(b)
	dir := b.TempDir()
	c, err := OpenCapture(dir, 1<<40, textRenderer{})
	if err != nil {
		b.Fatal(err)
	}
	defer c.Close()
	if err := c.bindMap(m); err != nil {
		b.Fatal(err)
	}
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		c.mu.Lock()
		c.snapshot(1, i+1)
		id := c.snapID
		c.mu.Unlock()
		if id == "" {
			b.Fatalf("no snapshot: %+v", c.Counts())
		}
		b.StopTimer()
		if i == 0 {
			if info, err := os.Stat(filepath.Join(dir, CaptureSnapshotDir, id+".json")); err == nil {
				b.ReportMetric(float64(info.Size()), "snapshot-bytes")
			}
		}
		os.Remove(filepath.Join(dir, CaptureSnapshotDir, id+".json"))
		b.StartTimer()
	}
}

// BenchmarkCaptureReview is the per-review cost after the cycle's snapshot:
// rendering the evidence and appending its index line.
func BenchmarkCaptureReview(b *testing.B) {
	m, ids := newBenchMap(b)
	c, err := OpenCapture(b.TempDir(), 1<<40, textRenderer{})
	if err != nil {
		b.Fatal(err)
	}
	defer c.Close()
	if err := c.bindMap(m); err != nil {
		b.Fatal(err)
	}
	from, _ := m.State().Property(ids[0])
	to, _ := m.State().Property(ids[320])
	ev := Evidence{Candidate: *m.cands[0], From: from, To: to, Facts: m.State().Facts()}
	for _, n := range m.cands[1:9] {
		ev.Neighbours = append(ev.Neighbours, *n)
	}
	c.snapTried = true // the cycle's snapshot is BenchmarkCaptureSnapshot's
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		if _, err := c.Decide(context.Background(), ev, ""); err != nil {
			b.Fatal(err)
		}
	}
}
