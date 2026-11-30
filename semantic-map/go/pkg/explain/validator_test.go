package explain_test

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"github.com/DiyazY/di-agent/pkg/explain"
	"github.com/DiyazY/di-agent/pkg/statemap"
)

func fp(f float64) *float64 { return &f }

// sharedLabelMap is a map in which two discovered relationships share the label
// "discovered" and two associations share "association", one of them with evidence
// that tells it apart from its twin, one relationship carries a label of its own
// ("causal"), and every property is at a non-zero value.
func sharedLabelMap(t *testing.T) (explain.SemanticMapReader, *statemap.Map) {
	t.Helper()
	r, sm := newTestMap(t)
	state := statemap.New(statemap.Config{AdmitUnknown: true}, statemap.NewJournal(0))
	sm.AttachState(state)
	now := time.Now()
	for _, id := range []string{"a", "b", "c", "d"} {
		if err := state.Record(statemap.Observation{ID: id, Value: 0.5, At: now}); err != nil {
			t.Fatal(err)
		}
	}
	for _, rel := range []statemap.Relationship{
		{From: "a", To: "b", Label: "discovered", Sign: 1, Provenance: statemap.Discovered},
		{From: "c", To: "b", Label: "discovered", Sign: 1, Provenance: statemap.Discovered},
		{From: "a", To: "c", Label: "association", Sign: -1, Association: true, Provenance: statemap.Discovered},
		{From: "b", To: "d", Label: "association", Sign: 1, Association: true, Provenance: statemap.Discovered},
		{From: "d", To: "a", Label: "causal", Sign: 1},
	} {
		if err := state.DeclareRelationship(rel); err != nil {
			t.Fatal(err)
		}
	}
	// a->b accumulates evidence; c->b has none, so the two differ in every number.
	for i := 0; i < 5; i++ {
		if err := state.ObserveRelationship(statemap.RelationshipID("a", "b", "discovered"), 0.8, now); err != nil {
			t.Fatal(err)
		}
	}
	return r, state
}

func relOf(t *testing.T, state *statemap.Map, from, to, label string) statemap.Relationship {
	t.Helper()
	rel, ok := state.Relationship(statemap.RelationshipID(from, to, label))
	if !ok {
		t.Fatalf("no relationship %s->%s:%s", from, to, label)
	}
	return rel
}

func validate(r explain.SemanticMapReader, cites ...explain.Citation) explain.ValidationResult {
	return explain.Validate(r, &explain.ExplainResponse{Answer: "as cited", Citations: cites})
}

func hasIssue(v explain.ValidationResult, want string) bool {
	for _, s := range v.Issues {
		if strings.Contains(s, want) {
			return true
		}
	}
	return false
}

// TestValidateEdgeCitationsByEnds: a label several relationships carry is resolved by
// the cited ends, and refused without them; a unique label still resolves alone.
func TestValidateEdgeCitationsByEnds(t *testing.T) {
	r, state := sharedLabelMap(t)
	ab := relOf(t, state, "a", "b", "discovered")
	if ab.NObservations == 0 {
		t.Fatal("fixture: a->b has no evidence")
	}
	cases := []struct {
		name  string
		cite  explain.Citation
		issue string // "" means valid
	}{
		{"shared label, ends and true values", explain.Citation{Kind: "edge", ID: "discovered", From: "a", To: "b",
			NObservations: ab.NObservations, Confidence: fp(ab.Confidence)}, ""},
		{"shared label, the other relationship's ends and its values", explain.Citation{Kind: "edge",
			ID: "discovered", From: "c", To: "b", Confidence: fp(0)}, ""},
		{"shared label, ends of one and values of the other", explain.Citation{Kind: "edge", ID: "discovered",
			From: "c", To: "b", NObservations: ab.NObservations}, "n_observations"},
		{"shared label, no ends", explain.Citation{Kind: "edge", ID: "discovered",
			NObservations: ab.NObservations}, `2 relationships carry the label "discovered"`},
		{"shared label, one end matching both", explain.Citation{Kind: "edge", ID: "discovered", To: "b"},
			"cite both from and to"},
		{"shared label, one end matching one", explain.Citation{Kind: "edge", ID: "discovered", From: "a",
			NObservations: ab.NObservations}, ""},
		{"shared label, ends no relationship has", explain.Citation{Kind: "edge", ID: "discovered",
			From: "b", To: "a"}, `no relationship from "b" to "a"`},
		{"association, ends in either order", explain.Citation{Kind: "edge", ID: "association",
			From: "c", To: "a", Confidence: fp(0)}, ""},
		{"association, no ends", explain.Citation{Kind: "edge", ID: "association", Confidence: fp(0)},
			`2 relationships carry the label "association"`},
		{"unique label, no ends", explain.Citation{Kind: "edge", ID: "causal", Confidence: fp(0)}, ""},
		{"unique label, its ends", explain.Citation{Kind: "edge", ID: "causal", From: "d", To: "a"}, ""},
		{"unique label, wrong ends", explain.Citation{Kind: "edge", ID: "causal", From: "a", To: "d"},
			`no relationship from "a" to "d" carries the label "causal"`},
		{"unknown label", explain.Citation{Kind: "edge", ID: "P999"}, "no edge with this proposition_id exists"},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			v := validate(r, c.cite)
			if c.issue == "" {
				if !v.IsValid {
					t.Fatalf("want valid; issues %v", v.Issues)
				}
				return
			}
			if v.IsValid || !hasIssue(v, c.issue) {
				t.Fatalf("want an issue containing %q; got valid=%v %v", c.issue, v.IsValid, v.Issues)
			}
		})
	}
}

// TestValidateCitedZeroIsChecked: a cited value or confidence of zero is a claim, not
// an omission, and is checked like any other number; an omitted one is not checked.
func TestValidateCitedZeroIsChecked(t *testing.T) {
	r, state := sharedLabelMap(t)
	p, _ := state.Property("a")
	ab := relOf(t, state, "a", "b", "discovered")
	if p.Value == 0 || ab.Confidence == 0 {
		t.Fatalf("fixture: want a non-zero value (%v) and confidence (%v)", p.Value, ab.Confidence)
	}
	if v := validate(r, explain.Citation{Kind: "property", ID: "a", Value: fp(0)}); v.IsValid ||
		!hasIssue(v, "cited value 0.0000") {
		t.Errorf("value 0 for a property at %v: %+v; want refused", p.Value, v)
	}
	if v := validate(r, explain.Citation{Kind: "property", ID: "a", Confidence: fp(0)}); v.IsValid {
		t.Errorf("confidence 0 for a property at confidence %v accepted", p.Confidence)
	}
	if v := validate(r, explain.Citation{Kind: "edge", ID: "discovered", From: "a", To: "b",
		Confidence: fp(0)}); v.IsValid || !hasIssue(v, "confidence 0.0000") {
		t.Errorf("confidence 0 for an edge at %v: %+v; want refused", ab.Confidence, v)
	}
	if v := validate(r, explain.Citation{Kind: "property", ID: "a", Value: fp(p.Value)}); !v.IsValid {
		t.Errorf("the true value refused: %v", v.Issues)
	}
	if v := validate(r, explain.Citation{Kind: "property", ID: "a"}); !v.IsValid {
		t.Errorf("an omitted value checked: %v", v.Issues)
	}
	// A property truly at zero is citable as zero.
	if err := state.Record(statemap.Observation{ID: "zero", Value: 0, At: time.Now()}); err != nil {
		t.Fatal(err)
	}
	if v := validate(r, explain.Citation{Kind: "property", ID: "zero", Value: fp(0)}); !v.IsValid {
		t.Errorf("a true zero refused: %v", v.Issues)
	}
}

// TestCitationJSON: the wire form distinguishes a cited zero from an omitted field,
// and carries from and to.
func TestCitationJSON(t *testing.T) {
	var c explain.Citation
	if err := json.Unmarshal([]byte(`{"kind":"edge","id":"discovered","from":"a","to":"b","value":0,"confidence":0}`), &c); err != nil {
		t.Fatal(err)
	}
	if c.Value == nil || *c.Value != 0 || c.Confidence == nil || c.From != "a" || c.To != "b" {
		t.Fatalf("decoded %+v", c)
	}
	if !c.HasNumericClaim() {
		t.Error("a cited zero is a numeric claim")
	}
	var bare explain.Citation
	_ = json.Unmarshal([]byte(`{"kind":"property","id":"a"}`), &bare)
	if bare.Value != nil || bare.Confidence != nil || bare.HasNumericClaim() {
		t.Errorf("an omitted value decoded as a claim: %+v", bare)
	}
	b, _ := json.Marshal(bare)
	if strings.Contains(string(b), "value") || strings.Contains(string(b), "confidence") {
		t.Errorf("an omitted value is written: %s", b)
	}
}

// TestExplainLoopResolvesSharedLabels: on the live path, an answer citing a shared
// label without ends goes back to the model with the validator's reason, and the
// revision that names the ends is returned.
func TestExplainLoopResolvesSharedLabels(t *testing.T) {
	r, state := sharedLabelMap(t)
	ab := relOf(t, state, "a", "b", "discovered")
	bad := fmt.Sprintf(`{"answer":"a drives b.","citations":[{"kind":"edge","id":"discovered","n_observations":%d}],"confidence":"high"}`,
		ab.NObservations)
	good := fmt.Sprintf(`{"answer":"a drives b.","citations":[{"kind":"edge","id":"discovered","from":"a","to":"b","n_observations":%d,"confidence":%g},{"kind":"property","id":"a","value":0.5}],"confidence":"high"}`,
		ab.NObservations, ab.Confidence)
	llm := &scriptedLLM{responses: []string{assistantOnly(bad), assistantOnly(good)}}
	srv := httptest.NewServer(llm.handler())
	t.Cleanup(srv.Close)
	exp, err := explain.NewOpenAICompatible(r, explain.OpenAICompatibleConfig{
		BaseURL: srv.URL, Model: "test-model", SystemPrompt: "test prompt", HTTPTimeout: 5 * time.Second,
	})
	if err != nil {
		t.Fatal(err)
	}
	resp, err := exp.Explain(context.Background(), explain.ExplainRequest{Question: "What drives b?"})
	if err != nil {
		t.Fatalf("Explain: %v", err)
	}
	if resp.Iterations != 2 || len(resp.Citations) != 2 || resp.Citations[0].From != "a" {
		t.Fatalf("iterations %d, citations %+v; want the revision naming the ends", resp.Iterations, resp.Citations)
	}
	if !strings.Contains(llm.requestBody(1), "cite its from and to") {
		t.Error("the revision request does not carry the validator's reason")
	}
}
