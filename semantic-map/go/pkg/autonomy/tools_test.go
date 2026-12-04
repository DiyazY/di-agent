package autonomy

import (
	"strings"
	"testing"
	"time"

	"github.com/DiyazY/di-agent/pkg/statemap"
	"github.com/DiyazY/di-agent/pkg/types"
)

type toolStateMap struct {
	Map
	state *statemap.Map
}

func (m toolStateMap) State() *statemap.Map { return m.state }

func TestGetPropertySeparatesAssociationsFromInfluences(t *testing.T) {
	state := statemap.New(statemap.Config{AdmitUnknown: true}, statemap.NewJournal(0))
	now := time.Now()
	for _, id := range []string{"tool-source", "tool-target"} {
		if err := state.Record(statemap.Observation{ID: id, Value: 0.5, At: now}); err != nil {
			t.Fatal(err)
		}
	}
	for _, relationship := range []statemap.Relationship{
		{From: "tool-source", To: "tool-target", Label: "causal", Sign: 1},
		{From: "tool-source", To: "tool-target", Label: "association", Sign: -1, Association: true},
	} {
		if err := state.DeclareRelationship(relationship); err != nil {
			t.Fatal(err)
		}
	}
	result, _, err := (getProperty{m: toolStateMap{state: state}}).Call(map[string]string{"property": "tool-source"})
	if err != nil {
		t.Fatal(err)
	}
	payload := result.(map[string]any)
	influences := payload["influences"].([]any)
	associations := payload["associations"].([]any)
	if len(influences) != 1 || len(associations) != 1 {
		t.Fatalf("relationships mixed across output categories: %+v", payload)
	}
	if influence, ok := influences[0].(statemap.Relationship); !ok || influence.Label != "causal" {
		t.Fatalf("directional output is not an influence: %#v", influences[0])
	}
	if association, ok := associations[0].(statemap.Relationship); !ok || !association.Association {
		t.Fatalf("association output is not marked symmetric: %#v", associations[0])
	}
}

// historyMap is a Map whose candidate history is a fixed list, in the given order.
type historyMap struct {
	Map
	hist []*types.CandidateEdge
}

func (m historyMap) CandidateHistory() ([]*types.CandidateEdge, error) { return m.hist, nil }

// TestGetCandidatesOrdersByCandidateID: get_candidates lists a property's candidates
// by candidate id whatever order the proposer emitted them in, and leaves the
// history it was handed in that order.
func TestGetCandidatesOrdersByCandidateID(t *testing.T) {
	mk := func(id, from, to string) *types.CandidateEdge {
		return &types.CandidateEdge{CandidateID: id, FromID: from, ToID: to}
	}
	emitted := []*types.CandidateEdge{
		mk("x<->z", "x", "z"), mk("other<->y", "other", "y"), mk("a->x", "a", "x"), mk("x->m", "x", "m"),
	}
	reversed := []*types.CandidateEdge{emitted[3], emitted[2], emitted[1], emitted[0]}
	var answers [][]string
	for _, hist := range [][]*types.CandidateEdge{emitted, reversed} {
		before := append([]*types.CandidateEdge(nil), hist...)
		result, _, err := (getCandidates{m: historyMap{hist: hist}}).Call(map[string]string{"property": "x"})
		if err != nil {
			t.Fatal(err)
		}
		var ids []string
		for _, row := range result.(map[string]any)["candidates"].([]map[string]any) {
			ids = append(ids, row["candidate"].(string))
		}
		answers = append(answers, ids)
		for i := range hist {
			if hist[i] != before[i] {
				t.Fatal("get_candidates reordered the history it was handed")
			}
		}
	}
	want := []string{"a->x", "x->m", "x<->z"}
	for _, got := range answers {
		if strings.Join(got, ",") != strings.Join(want, ",") {
			t.Errorf("candidates %v; want %v", got, want)
		}
	}
}
