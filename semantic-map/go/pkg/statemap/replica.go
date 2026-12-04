package statemap

import (
	"bytes"
	"encoding/json"
	"fmt"
	"time"
)

// Replica rebuilds a map from a view of another one, so that the map's own read
// methods (State, Property, Relationships, Explain, Census) can answer for a moment
// that has passed. The view must have been taken with every status selected, and
// relationships must be the map's whole Relationships("", "") at the same moment.
//
// It exists for replay: a reasoning model trained or evaluated on recorded review
// moments calls the same tools the daemon gives it, and those tools read a
// *statemap.Map. Rebuilding one from the record, rather than reimplementing each read
// over the record, means a replayed answer goes through the code a live one does, and
// cannot drift from it as that code changes.
//
// A replica is a read model. Building one journals nothing and advances no revision:
// it reports the revision, pace and census the view reported, so its answers are the
// answers the source map gave at that moment. It has no pair windows, no clock of its
// own (now is pinned at the view's pace_since) and an empty journal. Nothing stops a
// caller from writing to it, which would make it a different map; nothing that builds
// one does.
//
// What is verified, and what is not. The view and the relationships are two records
// of one moment, and the replica refuses them when they visibly disagree:
//
//   - Every relationship the view carries must be in relationships under the same ID
//     with the same content (compared as serialised, Interventions included, before
//     the counters move to the pair map). A relationship list taken at another
//     moment differs in some relationship's evidence even when its length is the
//     same, and is refused.
//   - Every relationship's ends must be properties the view holds. A relationship
//     runs between two properties of the map, observed or derived — a construct is a
//     derived property — and the map enforces that: a declaration onto an undeclared
//     property is refused, and the sweep forgets a property only once every
//     relationship on it is retired, and forgets those with it. So in a view taken
//     with every status, the view's own relationships are exactly the ones whose
//     ends it holds, and a relationship outside them has an end the replica could
//     not answer for. (A map restored from a snapshot written before the sweep kept
//     that invariant can hold such a relationship; it is refused here, by name,
//     rather than replayed with a dangling end.)
//   - The census is recomputed from what the replica holds and must equal the one
//     the view carried, since a replica missing the properties a filter left out
//     would answer census questions wrongly and say nothing about it.
//
// Properties come only from the view, and nothing else passed here records them. A
// property a relationship references cannot be removed from a hand-edited view
// without the end check refusing it, but one no relationship references can be
// swapped for another of the same kind and status, and any property's value,
// confidence or range can be changed, without anything here noticing. A caller that
// holds another record of the moment verifies against it: labelgen cross-checks each
// property's Explain against the one recorded live.
func Replica(view StateView, relationships []Relationship) (*Map, error) {
	pinned := view.PaceSince
	m := New(Config{Owner: view.Owner}, nil)
	m.now = func() time.Time { return pinned }
	m.revision = view.Revision
	m.pace, m.paceSince = view.Pace, view.PaceSince
	m.readingsOutOfOrder, m.readingsFuture = view.Counts.ReadingsOutOfOrder, view.Counts.ReadingsFuture
	for _, p := range view.Properties {
		if _, dup := m.properties[p.ID]; dup {
			return nil, fmt.Errorf("replica: property %q appears twice in the view", p.ID)
		}
		c := p.clone()
		m.properties[p.ID] = &c
	}
	given := make(map[string]Relationship, len(relationships))
	for _, r := range relationships {
		if _, dup := given[r.ID]; dup {
			return nil, fmt.Errorf("replica: relationship %q appears twice", r.ID)
		}
		given[r.ID] = r
	}
	for _, v := range view.Relationships {
		r, ok := given[v.ID]
		if !ok {
			return nil, fmt.Errorf("replica: the view carries relationship %q but the relationships "+
				"given do not; pass the map's Relationships(\"\", \"\") from the moment the view was taken", v.ID)
		}
		if !sameRelationship(v, r) {
			return nil, fmt.Errorf("replica: relationship %q differs between the view and the "+
				"relationships given; they are not from the same moment", v.ID)
		}
	}
	for _, r := range relationships {
		for _, end := range []string{r.From, r.To} {
			if _, ok := m.properties[end]; !ok {
				return nil, fmt.Errorf("replica: relationship %q runs from %q to %q, but the view "+
					"holds no property %q, so the replica could not answer for it", r.ID, r.From, r.To, end)
			}
		}
		c := r
		// A view copies the pair's counters onto the relationship the pair maps to;
		// the map keeps them by pair, so they go back there.
		if r.Interventions != nil {
			iv := *r.Interventions
			m.interventions[interventionKey(r.From, r.To)] = &iv
			c.Interventions = nil
		}
		m.relationships[r.ID] = &c
	}
	if len(view.Facts) > 0 {
		m.facts = make(map[string]Fact, len(view.Facts))
	}
	for _, f := range view.Facts {
		m.facts[f.Key] = f.clone()
	}
	for _, e := range view.Calibration {
		m.calibration[CalibrationKey{e.Kind, e.Basis}] = e.Calibration
	}
	if got := m.Census(); got != view.Counts {
		return nil, fmt.Errorf("replica: the view is not the whole map: its census is %+v, "+
			"but the properties and relationships given make %+v; take the view with every "+
			"status and pass every relationship", view.Counts, got)
	}
	return m, nil
}

// sameRelationship reports whether two copies of a relationship say the same thing, as
// a reader of either would see it: compared as serialised, so a copy that went through
// JSON (times without a monotonic reading, the unserialised regime run reset) equals
// the one that did not.
func sameRelationship(a, b Relationship) bool {
	ja, errA := json.Marshal(a)
	jb, errB := json.Marshal(b)
	return errA == nil && errB == nil && bytes.Equal(ja, jb)
}
