package statemap

import (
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
// A view that is not the whole map is refused: its census is recomputed from what
// the replica holds and must equal the one the view carried, since a replica missing
// the properties a filter left out would answer census questions wrongly and say
// nothing about it.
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
	for _, r := range relationships {
		if _, dup := m.relationships[r.ID]; dup {
			return nil, fmt.Errorf("replica: relationship %q appears twice", r.ID)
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
