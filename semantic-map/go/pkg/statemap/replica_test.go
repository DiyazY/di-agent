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

// replicaSource is a small map with a relationship that has evidence, between an
// observed property of a subject and a node-level one, and a derived property.
func replicaSource(t *testing.T) (*Map, *clock) {
	t.Helper()
	m, c := newTestMap(t, Config{ConvergenceObservations: 10, Alpha: 0.5, AdmitUnknown: true})
	for _, p := range []Property{
		{ID: "cpu", Kind: Observed, Range: [2]float64{0, 1}, RangeDeclared: true},
		{ID: "cpu@pod:a", Kind: Observed, Subject: "pod:a", Range: [2]float64{0, 1}},
		{ID: "load", Kind: Derived, Members: []string{"cpu"}},
	} {
		if err := m.DeclareProperty(p); err != nil {
			t.Fatal(err)
		}
	}
	for _, r := range []Relationship{
		{From: "cpu@pod:a", To: "cpu", Sign: 1, Provenance: Discovered, Label: "discovered"},
		{From: "cpu", To: "load", Sign: 1},
	} {
		if err := m.DeclareRelationship(r); err != nil {
			t.Fatal(err)
		}
	}
	observe(m, c, 5)
	return m, c
}

func observe(m *Map, c *clock, n int) {
	for i := 0; i < n; i++ {
		c.advance(10e9)
		_ = m.Observe("cpu", 0.2+0.1*float64(i%5), c.now())
		_ = m.Observe("cpu@pod:a", 0.1+0.05*float64(i%5), c.now())
		_ = m.ObserveRelationship(RelationshipID("cpu@pod:a", "cpu", "discovered"), 0.8, c.now())
	}
}

// TestReplicaBuildsFromAFullViewWithDerivedEnds: a relationship into a derived
// property is a legitimate end, and a view and relationships of one moment build,
// including after a JSON round trip.
func TestReplicaBuildsFromAFullViewWithDerivedEnds(t *testing.T) {
	m, _ := replicaSource(t)
	view, rels := m.State(allStatuses), m.Relationships("", "")
	if len(view.Relationships) != 2 {
		t.Fatalf("fixture: view carries %d relationships, want 2", len(view.Relationships))
	}
	if _, err := Replica(view, rels); err != nil {
		t.Fatalf("full view refused: %v", err)
	}
	var v2 StateView
	var r2 []Relationship
	jv, _ := json.Marshal(view)
	jr, _ := json.Marshal(rels)
	if err := json.Unmarshal(jv, &v2); err != nil {
		t.Fatal(err)
	}
	if err := json.Unmarshal(jr, &r2); err != nil {
		t.Fatal(err)
	}
	if _, err := Replica(v2, r2); err != nil {
		t.Fatalf("the same moment read back from JSON refused: %v", err)
	}
}

// TestReplicaRefusesRelationshipsFromAnotherMoment: a relationship list taken after
// more evidence arrived has the same count, so the census agrees, but a relationship
// in it differs from the view's copy, and the replica is refused.
func TestReplicaRefusesRelationshipsFromAnotherMoment(t *testing.T) {
	m, c := replicaSource(t)
	view := m.State(allStatuses)
	observe(m, c, 5)
	later := m.Relationships("", "")
	if len(later) != len(view.Relationships) {
		t.Fatalf("fixture: %d relationships later, %d in the view", len(later), len(view.Relationships))
	}
	_, err := Replica(view, later)
	if err == nil || !strings.Contains(err.Error(), "not from the same moment") {
		t.Fatalf("relationships from another moment: %v; want a refusal", err)
	}
}

// TestReplicaRefusesARelationshipWithAMissingEnd: a relationship whose end the view
// does not hold is refused, whether it was added to the list or its end removed from
// a hand-edited view.
func TestReplicaRefusesARelationshipWithAMissingEnd(t *testing.T) {
	m, _ := replicaSource(t)
	view, rels := m.State(allStatuses), m.Relationships("", "")

	extra := append(append([]Relationship(nil), rels...),
		Relationship{ID: RelationshipID("ghost", "cpu", ""), From: "ghost", To: "cpu", Sign: 1, Status: Active})
	_, err := Replica(view, extra)
	if err == nil || !strings.Contains(err.Error(), `holds no property "ghost"`) {
		t.Fatalf("relationship onto a property the view lacks: %v; want a refusal", err)
	}

	edited := m.State(allStatuses)
	var kept []Property
	for _, p := range edited.Properties {
		if p.ID != "cpu@pod:a" {
			kept = append(kept, p)
		}
	}
	edited.Properties = kept
	_, err = Replica(edited, rels)
	if err == nil || !strings.Contains(err.Error(), `holds no property "cpu@pod:a"`) {
		t.Fatalf("a view with a referenced property removed: %v; want a refusal", err)
	}

	missing := m.State(allStatuses)
	_, err = Replica(missing, rels[:1])
	if err == nil || !strings.Contains(err.Error(), "the view carries relationship") {
		t.Fatalf("relationships missing one the view carries: %v; want a refusal", err)
	}
}
