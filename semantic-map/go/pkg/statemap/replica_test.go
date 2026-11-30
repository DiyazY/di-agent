package statemap

import (
	"encoding/json"
	"strings"
	"testing"
)

// allStatuses selects every property, as a replica's view must.
var allStatuses = Query{Statuses: []Status{Active, Stale, Unobservable, Retired}}

// TestReplicaAnswersAsTheSourceDid: a replica rebuilt from a view and the
// relationships answers State, Relationships and Explain exactly as the source did,
// and building it journals nothing and moves no revision.
func TestReplicaAnswersAsTheSourceDid(t *testing.T) {
	m, c := newTestMap(t, Config{ConvergenceObservations: 10, Alpha: 0.5, AdmitUnknown: true})
	for _, p := range []Property{
		{ID: "cpu", Kind: Observed, Unit: "fraction", Range: [2]float64{0, 1}, RangeDeclared: true},
		{ID: "cpu@pod:a", Kind: Observed, Subject: "pod:a", Range: [2]float64{0, 1}},
		{ID: "load", Kind: Derived, Members: []string{"cpu"}},
	} {
		if err := m.DeclareProperty(p); err != nil {
			t.Fatal(err)
		}
	}
	if err := m.DeclareRelationship(Relationship{From: "cpu@pod:a", To: "cpu", Sign: 1, Provenance: Discovered,
		Label: "discovered"}); err != nil {
		t.Fatal(err)
	}
	for i := 0; i < 5; i++ {
		c.advance(10e9)
		_ = m.Observe("cpu", 0.2+0.1*float64(i), c.now())
		_ = m.Observe("cpu@pod:a", 0.1+0.05*float64(i), c.now())
	}
	view := m.State(allStatuses)
	rels := m.Relationships("", "")
	r, err := Replica(view, rels)
	if err != nil {
		t.Fatal(err)
	}
	same := func(what string, a, b any) {
		t.Helper()
		ja, _ := json.Marshal(a)
		jb, _ := json.Marshal(b)
		if string(ja) != string(jb) {
			t.Errorf("%s differs:\n source  %s\n replica %s", what, ja, jb)
		}
	}
	for _, q := range []Query{{}, allStatuses, {Subject: "pod:a"}, {Kinds: []Kind{Derived}}, {RelatedTo: "cpu"}} {
		same("State", m.State(q), r.State(q))
	}
	same("Relationships", m.Relationships("", "cpu"), r.Relationships("", "cpu"))
	for _, id := range []string{"cpu", "cpu@pod:a", "load"} {
		a, _ := m.Explain(id)
		b, _ := r.Explain(id)
		if a != b {
			t.Errorf("Explain(%s) differs:\n%s\n%s", id, a, b)
		}
	}
	if r.Revision() != m.Revision() || len(r.Journal().Events(0, 0)) != 0 {
		t.Errorf("replica at revision %d with %d journal events; want %d and none",
			r.Revision(), len(r.Journal().Events(0, 0)), m.Revision())
	}
}

// TestReplicaRefusesAPartialView: a view that a filter narrowed is not the whole map,
// and its census says so.
func TestReplicaRefusesAPartialView(t *testing.T) {
	m, _ := newTestMap(t, Config{AdmitUnknown: true})
	for _, id := range []string{"a", "b"} {
		if err := m.DeclareProperty(Property{ID: id, Kind: Observed}); err != nil {
			t.Fatal(err)
		}
	}
	_, err := Replica(m.State(Query{IDs: []string{"a"}}), m.Relationships("", ""))
	if err == nil || !strings.Contains(err.Error(), "not the whole map") {
		t.Fatalf("partial view: %v; want a refusal", err)
	}
}
