package autonomy

import (
	"fmt"
	"sort"

	"github.com/DiyazY/di-agent/pkg/peers"
	"github.com/DiyazY/di-agent/pkg/statemap"
	"github.com/DiyazY/di-agent/pkg/types"
)

// SnapshotSource is the map a snapshot reads: the reviewer's Map and the semantic
// map's projections the read-only reasoning tools serve. *semmap.SemanticMap is one.
type SnapshotSource interface {
	Map
	Discovery() (*types.DiscoveryCounts, error)
	Constructs() ([]*types.Construct, error)
	Propositions() ([]*types.Proposition, error)
	Peers() *peers.Registry
}

// MapSnapshot is the map at one review moment: what the read-only reasoning tools
// (get_property, get_state, get_candidates, and the Explain registry's) read, so a
// replay answers as the live tools would have. The capture backend's snapshot files
// carry it.
type MapSnapshot struct {
	// State is GET /state?status=active,stale,unobservable,retired: every property
	// whatever its status, since get_property answers for any.
	State SnapshotState `json:"state"`
	// Relationships is every relationship, as get_property's endpoint lookups see
	// them, including any whose end the view does not select.
	Relationships []statemap.Relationship `json:"relationships"`
	// Explanations is statemap.Map.Explain for each property in State.
	Explanations map[string]string `json:"explanations"`
	// Candidates is the proposer's whole history, which get_candidates filters,
	// sorted by candidate id.
	Candidates []*types.CandidateEdge `json:"candidates"`
	// Ontology is the domain model's vocabulary as the map reports it, which
	// get_graph lists and the Explain validator checks construct and proposition
	// citations against. Empty lists without a domain model.
	Ontology *SnapshotOntology `json:"ontology"`
}

// SnapshotState is GET /state's body (agentmain's stateResponse).
type SnapshotState struct {
	statemap.StateView
	Discovery *types.DiscoveryCounts `json:"discovery,omitempty"`
	Autonomy  *Status                `json:"autonomy,omitempty"`
}

// SnapshotOntology is semmap's Constructs and Propositions at the review moment.
// Propositions are as the map reports them, with the strength in force and the
// retirement overlaid from the state model. The overlay is idempotent, so a replay
// that overlays them again from the same relationships reports the same.
type SnapshotOntology struct {
	Constructs   []*types.Construct   `json:"constructs"`
	Propositions []*types.Proposition `json:"propositions"`
}

// TakeSnapshot reads the map now. status is the reviewer's, reported under
// state.autonomy as GET /state reports it; nil leaves it out. The candidate history
// is sorted by id, where the proposer keeps emission order, so a snapshot reads the
// same whatever order one reading raised its candidates in.
//
// The peer registry is not recorded: a snapshot of a map that has peers is refused
// rather than replayed with an empty registry. Nor is the journal, which get_history
// reads. TakeSnapshot only reads; it changes nothing in the map.
func TakeSnapshot(m SnapshotSource, status *Status) (*MapSnapshot, error) {
	st := m.State()
	if st == nil {
		return nil, fmt.Errorf("the map has no state model to snapshot")
	}
	s := &MapSnapshot{Explanations: map[string]string{}}
	s.State.StateView = st.State(statemap.Query{Statuses: []statemap.Status{
		statemap.Active, statemap.Stale, statemap.Unobservable, statemap.Retired}})
	disc, err := m.Discovery()
	if err != nil {
		return nil, err
	}
	s.State.Discovery, s.State.Autonomy = disc, status
	s.Relationships = st.Relationships("", "")
	if s.Relationships == nil {
		s.Relationships = []statemap.Relationship{}
	}
	for _, p := range s.State.Properties {
		if text, err := st.Explain(p.ID); err == nil {
			s.Explanations[p.ID] = text
		}
	}
	if s.Candidates, err = m.CandidateHistory(); err != nil {
		return nil, err
	}
	sort.SliceStable(s.Candidates, func(i, j int) bool { return s.Candidates[i].CandidateID < s.Candidates[j].CandidateID })
	s.Ontology = &SnapshotOntology{Constructs: []*types.Construct{}, Propositions: []*types.Proposition{}}
	cs, err := m.Constructs()
	if err != nil {
		return nil, err
	}
	ps, err := m.Propositions()
	if err != nil {
		return nil, err
	}
	s.Ontology.Constructs = append(s.Ontology.Constructs, cs...)
	s.Ontology.Propositions = append(s.Ontology.Propositions, ps...)
	if list, err := m.Peers().List(); err != nil {
		return nil, err
	} else if len(list) > 0 {
		return nil, fmt.Errorf("the map has %d peers, which a snapshot does not record", len(list))
	}
	return s, nil
}
