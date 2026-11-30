package main

import (
	"bytes"
	"encoding/json"
	"fmt"
	"sort"
	"strings"
	"testing"

	"github.com/DiyazY/di-agent/pkg/statemap"
)

// gateFixture is what the gate cases need: a review moment with an active property
// and an active relationship carrying a proposition no other relationship carries
// (the validator keys edge citations by label) with an effective strength, and a
// moment where such a relationship is retired.
type gateFixture struct {
	s, sRetired     *SnapshotMap
	prop            statemap.Property
	active, retired statemap.Relationship
}

// uniqueProposition is the first relationship in s of the wanted status carrying a
// declared proposition that no other relationship carries.
func uniqueProposition(s *SnapshotMap, status statemap.Status) (statemap.Relationship, bool) {
	props, _ := s.Propositions()
	declared := map[string]bool{}
	for _, p := range props {
		declared[p.PropositionID] = true
	}
	rels := s.State().Relationships("", "")
	byLabel := map[string]int{}
	for _, rel := range rels {
		byLabel[rel.Label]++
	}
	for _, rel := range rels {
		if !declared[rel.Label] || byLabel[rel.Label] != 1 || rel.Association || rel.Status != status {
			continue
		}
		if _, ok := rel.Effective(); ok || status == statemap.Retired {
			return rel, true
		}
	}
	return statemap.Relationship{}, false
}

func findGateFixture(t *testing.T) gateFixture {
	t.Helper()
	r := exportReplay(t)
	ids := make([]string, 0, len(r.snapshots))
	for id := range r.snapshots {
		ids = append(ids, id)
	}
	sort.Strings(ids)
	var f gateFixture
	for _, id := range ids {
		s, err := ParseSnapshot(r.snapshots[id])
		if err != nil {
			t.Fatal(err)
		}
		if f.s == nil {
			if rel, ok := uniqueProposition(s, statemap.Active); ok {
				for _, p := range s.State().State(statemap.Query{}).Properties {
					if p.Status == statemap.Active && p.Value > 0.05 {
						f.s, f.active, f.prop = s, rel, p
						break
					}
				}
			}
		}
		if f.sRetired == nil {
			if rel, ok := uniqueProposition(s, statemap.Retired); ok {
				f.sRetired, f.retired = s, rel
			}
		}
		if f.s != nil && f.sRetired != nil {
			return f
		}
	}
	t.Fatal("the generated scenarios have no moment with an active, or with a retired, relationship carrying a proposition")
	return f
}

func mustJSON(v any) string {
	b, err := json.Marshal(v)
	if err != nil {
		panic(err)
	}
	return string(b)
}

// TestGate: a grounded answer passes, in either form; fabrication, a wrong value, a
// retired relationship cited as live, an uncited proposition, no citation and an
// event citation each fail with a violation that names the fault.
func TestGate(t *testing.T) {
	f := findGateFixture(t)
	eff, _ := f.active.Effective()
	prop := map[string]any{"kind": "property", "id": f.prop.ID, "value": f.prop.Value}
	edge := map[string]any{"kind": "edge", "id": f.active.Label, "effective": eff,
		"n_observations": f.active.NObservations}
	review := func(analysis string, cites ...map[string]any) string {
		return mustJSON(map[string]any{"analysis": analysis, "suggested_action": "reject", "from": "",
			"citations": cites})
	}
	explainAns := func(cites ...map[string]any) string {
		return mustJSON(map[string]any{"answer": "it reads as cited", "value": f.prop.Value, "citations": cites})
	}
	cases := []struct {
		name, answer string
		violation    string // "" means the answer passes
	}{
		{"grounded review", review(fmt.Sprintf("%s reads %.4f; %s carries it.", f.prop.ID, f.prop.Value, f.active.Label),
			prop, edge, map[string]any{"kind": "proposition", "id": f.active.Label}), ""},
		{"grounded explain", explainAns(prop), ""},
		{"fenced", "```json\n" + explainAns(prop) + "\n```", ""},
		{"within tolerance", explainAns(map[string]any{"kind": "property", "id": f.prop.ID,
			"value": f.prop.Value + 0.5*0.001}), ""},
		{"fabricated property", review("x", map[string]any{"kind": "property", "id": "cpu_utilization@pod:nobody",
			"value": 0.5}), "no property with this ID is in the map"},
		{"wrong value", explainAns(map[string]any{"kind": "property", "id": f.prop.ID,
			"value": f.prop.Value + 0.01}), "cited value"},
		{"wrong strength", review("x", prop, map[string]any{"kind": "edge", "id": f.active.Label,
			"effective": eff + 0.05}), "effective"},
		{"retired relationship as live", "retired:" + review("x", map[string]any{"kind": "edge", "id": f.retired.Label}),
			"edge is deprecated but citation does not mark it so"},
		{"fabricated edge", review("x", prop, map[string]any{"kind": "edge", "id": "P999"}),
			"no edge with this proposition_id exists"},
		{"uncited proposition", review(fmt.Sprintf("this is %s at work", f.active.Label), prop),
			"answer references " + f.active.Label},
		{"no citation", review("nothing cited"), "gate: no property or relationship citation"},
		{"bare property", review("x", map[string]any{"kind": "property", "id": f.prop.ID}),
			"gate: no property or relationship citation states a number"},
		{"bare edge", review("x", map[string]any{"kind": "edge", "id": f.active.Label}),
			"gate: no property or relationship citation states a number"},
		{"cited zero for a non-zero value", explainAns(map[string]any{"kind": "property", "id": f.prop.ID,
			"value": 0}), "cited value 0.0000"},
		{"both forms", mustJSON(map[string]any{"analysis": "x", "suggested_action": "reject", "answer": "y",
			"value": 1, "citations": []any{prop}}), "gate: the answer has fields of both forms"},
		{"construct only", review("x", map[string]any{"kind": "construct", "id": "RC"}),
			"gate: no property or relationship citation"},
		{"event", review("x", prop, map[string]any{"kind": "event", "id": "anything",
			"timestamp": "2026-01-01T00:00:00Z"}), "gate: citations[1] (kind=event"},
		{"not json", "I would reject it.", "gate: the answer is not a JSON object"},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			s, answer := f.s, c.answer
			if rest, ok := strings.CutPrefix(answer, "retired:"); ok {
				s, answer = f.sRetired, rest
			}
			got := Gate(s, answer)
			if c.violation == "" {
				if !got.Passed || len(got.Violations) != 0 {
					t.Fatalf("want a pass; got %+v", got)
				}
				return
			}
			if got.Passed {
				t.Fatalf("want a failure naming %q; got a pass", c.violation)
			}
			found := false
			for _, v := range got.Violations {
				found = found || strings.Contains(v, c.violation)
			}
			if !found {
				t.Fatalf("violations %q; want one containing %q", got.Violations, c.violation)
			}
		})
	}
	// The retired relationship cited as history, marked deprecated, is not a violation.
	hist := review("x", map[string]any{"kind": "edge", "id": f.retired.Label, "deprecated": true,
		"confidence": f.retired.Confidence})
	if got := Gate(f.sRetired, hist); !got.Passed {
		t.Errorf("a retired relationship cited as deprecated: %+v; want a pass", got)
	}
}

// reviewFixture is a review moment for GateWith: a candidate both of whose ends are
// active properties, at a moment where two live relationships share a label.
type reviewFixture struct {
	s          *SnapshotMap
	cand       candidateEnds
	candID     string
	from, to   statemap.Property
	shared     []statemap.Relationship // two live relationships carrying one label
	undirected bool
}

func findReviewFixture(t *testing.T, undirected bool) reviewFixture {
	t.Helper()
	r := exportReplay(t)
	ids := make([]string, 0, len(r.snapshots))
	for id := range r.snapshots {
		ids = append(ids, id)
	}
	sort.Strings(ids)
	for _, id := range ids {
		s, err := ParseSnapshot(r.snapshots[id])
		if err != nil {
			t.Fatal(err)
		}
		byLabel := map[string][]statemap.Relationship{}
		for _, rel := range s.State().Relationships("", "") {
			if rel.Status != statemap.Retired {
				byLabel[rel.Label] = append(byLabel[rel.Label], rel)
			}
		}
		var shared []statemap.Relationship
		for _, rels := range byLabel {
			if len(rels) >= 2 && !rels[0].Association {
				shared = rels[:2]
			}
		}
		if shared == nil {
			continue
		}
		for _, c := range s.candidates {
			if c.Undirected != undirected {
				continue
			}
			pf, okf := s.State().Property(c.FromID)
			pt, okt := s.State().Property(c.ToID)
			if okf && okt && pf.Status == statemap.Active && pt.Status == statemap.Active && pf.Value != 0 {
				return reviewFixture{s: s, candID: c.CandidateID, from: pf, to: pt, shared: shared,
					cand: candidateEnds{from: c.FromID, to: c.ToID, undirected: c.Undirected}, undirected: undirected}
			}
		}
	}
	t.Fatalf("no review moment with an undirected=%v candidate and a shared label", undirected)
	return reviewFixture{}
}

func propCite(p statemap.Property) map[string]any {
	return map[string]any{"kind": "property", "id": p.ID, "value": p.Value}
}

func violates(t *testing.T, got GateResult, want string) {
	t.Helper()
	if want == "" {
		if !got.Passed {
			t.Fatalf("want a pass; got %q", got.Violations)
		}
		return
	}
	if got.Passed {
		t.Fatalf("want a failure naming %q; got a pass", want)
	}
	for _, v := range got.Violations {
		if strings.Contains(v, want) {
			return
		}
	}
	t.Fatalf("violations %q; want one containing %q", got.Violations, want)
}

// TestGateReviewTask: a review task requires both ends cited with their values, a
// decision among confirm, reject and defer, and an undirected confirm naming an end.
func TestGateReviewTask(t *testing.T) {
	for _, undirected := range []bool{true, false} {
		f := findReviewFixture(t, undirected)
		opts := GateOptions{Task: TaskReview, Candidate: f.candID}
		ans := func(action, from string, cites ...map[string]any) string {
			return mustJSON(map[string]any{"analysis": "read both ends", "suggested_action": action, "from": from,
				"citations": cites})
		}
		both := []map[string]any{propCite(f.from), propCite(f.to)}
		confirmFrom := f.cand.from
		cases := []struct{ name, answer, violation string }{
			{"reject citing both ends", ans("reject", "", both...), ""},
			{"confirm from an end", ans("confirm", confirmFrom, both...), ""},
			{"defer", ans("defer", "", both...), ""},
			{"one end", ans("reject", "", propCite(f.from)), "must cite the property " + f.to.ID + " with its value"},
			{"end without value", ans("reject", "", propCite(f.from),
				map[string]any{"kind": "property", "id": f.to.ID, "confidence": f.to.Confidence}),
				"must cite the property " + f.to.ID},
			{"no action", mustJSON(map[string]any{"analysis": "x", "citations": both}), "names its decision"},
			{"unknown action", ans("banana", "", both...), `suggested_action "banana"`},
			{"value field", mustJSON(map[string]any{"analysis": "x", "suggested_action": "reject", "value": 1,
				"citations": both}), "a review answer carries no answer or value"},
		}
		if undirected {
			cases = append(cases,
				struct{ name, answer, violation string }{"undirected confirm without from", ans("confirm", "", both...),
					"an undirected confirm names the end"},
				struct{ name, answer, violation string }{"undirected confirm from elsewhere",
					ans("confirm", "cpu_utilization@pod:nobody", both...), "an undirected confirm names the end"},
				struct{ name, answer, violation string }{"undirected confirm from the other end",
					ans("confirm", f.cand.to, both...), ""})
		} else {
			cases = append(cases,
				struct{ name, answer, violation string }{"directed confirm with no from", ans("confirm", "", both...), ""},
				struct{ name, answer, violation string }{"directed confirm from its target",
					ans("confirm", f.cand.to, both...), "a directed confirm runs from"})
		}
		for _, c := range cases {
			t.Run(fmt.Sprintf("undirected=%v/%s", undirected, c.name), func(t *testing.T) {
				got, err := GateWith(f.s, c.answer, opts)
				if err != nil {
					t.Fatal(err)
				}
				violates(t, got, c.violation)
			})
		}
	}
	f := findReviewFixture(t, true)
	if _, err := GateWith(f.s, "{}", GateOptions{Task: TaskReview}); err == nil {
		t.Error("a review task without its candidate was accepted")
	}
	if _, err := GateWith(f.s, "{}", GateOptions{Task: TaskReview, Candidate: "nobody->nothing"}); err == nil {
		t.Error("a candidate the snapshot does not have was accepted")
	}
	if _, err := GateWith(f.s, "{}", GateOptions{Task: "essay"}); err == nil {
		t.Error("an unknown task was accepted")
	}
}

// TestGateExplainTask: an Explain answer gives a value and carries no review field,
// and cites what the task requires.
func TestGateExplainTask(t *testing.T) {
	f := findReviewFixture(t, true)
	rel := f.shared[0]
	opts := GateOptions{Task: TaskExplain, Require: []Requirement{
		{Kind: "edge", ID: rel.Label, From: rel.From, To: rel.To}}}
	edge := map[string]any{"kind": "edge", "id": rel.Label, "from": rel.From, "to": rel.To,
		"confidence": rel.Confidence, "n_observations": rel.NObservations}
	ans := func(extra map[string]any, cites ...map[string]any) string {
		m := map[string]any{"answer": "as read", "value": "+", "citations": cites}
		for k, v := range extra {
			m[k] = v
		}
		return mustJSON(m)
	}
	cases := []struct{ name, answer, violation string }{
		{"the asked relationship, by its ends", ans(nil, edge), ""},
		{"ends reversed for a directed relationship", ans(nil, map[string]any{"kind": "edge", "id": rel.Label,
			"from": rel.To, "to": rel.From, "confidence": rel.Confidence}), "no relationship from"},
		{"the shared label without ends", ans(nil, map[string]any{"kind": "edge", "id": rel.Label,
			"confidence": rel.Confidence}), "relationships carry the label"},
		{"the other relationship sharing the label", ans(nil, map[string]any{"kind": "edge", "id": rel.Label,
			"from": f.shared[1].From, "to": f.shared[1].To, "confidence": f.shared[1].Confidence}),
			"must cite the relationship from " + rel.From},
		{"an analysis field", ans(map[string]any{"analysis": "P3 did it"}, edge), "an Explain answer carries no analysis"},
		{"a suggested action", ans(map[string]any{"suggested_action": "confirm"}, edge), "an Explain answer carries no"},
		{"no value", mustJSON(map[string]any{"answer": "x", "citations": []any{edge}}), "gives its value"},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			got, err := GateWith(f.s, c.answer, opts)
			if err != nil {
				t.Fatal(err)
			}
			violates(t, got, c.violation)
		})
	}
}

// TestGateTranscript: with a transcript, a citation passes only when a replayed tool
// response showed it; copying the rendering's values without a call fails, and a
// transcript claiming a response the tool did not give is refused.
func TestGateTranscript(t *testing.T) {
	f := findReviewFixture(t, true)
	opts := func(tr []TranscriptEntry) GateOptions {
		return GateOptions{Task: TaskReview, Candidate: f.candID, Transcript: tr, Redact: true}
	}
	answer := mustJSON(map[string]any{"analysis": "read both", "suggested_action": "reject",
		"citations": []any{propCite(f.from), propCite(f.to)}})
	call := func(tool, prop string) TranscriptEntry {
		return TranscriptEntry{Tool: tool, Args: fmt.Sprintf(`{"property":%q}`, prop), Registry: RegistryReview}
	}
	// No call at all.
	got, _ := GateWith(f.s, answer, opts([]TranscriptEntry{}))
	violates(t, got, "no tool response in this episode shows it")
	// One end read, the other not.
	got, _ = GateWith(f.s, answer, opts([]TranscriptEntry{call("get_property", f.from.ID)}))
	violates(t, got, "citations[1] (kind=property, id="+f.to.ID+"): no tool response")
	// Both read: passes, through get_property and through get_state alike.
	got, _ = GateWith(f.s, answer, opts([]TranscriptEntry{call("get_property", f.from.ID), call("get_property", f.to.ID)}))
	violates(t, got, "")
	got, _ = GateWith(f.s, answer, opts([]TranscriptEntry{{Tool: "get_state", Registry: RegistryReview}}))
	violates(t, got, "")
	// A recorded response the tool did not give.
	forged := "{\"property\":{\"id\":\"" + f.to.ID + "\"}}"
	got, _ = GateWith(f.s, answer, opts([]TranscriptEntry{{Tool: "get_state", Registry: RegistryReview, Response: &forged}}))
	violates(t, got, "the recorded response is not what the tool answers")
	// The transcript `labelgen tools -transcript` writes reads back and passes.
	in := fmt.Sprintf("{\"tool\":\"get_property\",\"args\":{\"property\":%q}}\n{\"tool\":\"get_property\",\"args\":%q}\n",
		f.from.ID, fmt.Sprintf(`{"property":%q}`, f.to.ID))
	var out, tr bytes.Buffer
	if err := serveTools(f.s, RegistryReview, strings.NewReader(in), &out, &tr); err != nil {
		t.Fatal(err)
	}
	entries, err := ReadTranscript(&tr)
	if err != nil || len(entries) != 2 || entries[0].Response == nil {
		t.Fatalf("transcript %+v, %v", entries, err)
	}
	got, _ = GateWith(f.s, answer, opts(entries))
	violates(t, got, "")
}

// TestGateRedact: with Redact, no violation carries a value the map holds.
func TestGateRedact(t *testing.T) {
	f := findReviewFixture(t, true)
	rel := f.shared[0]
	wrong := mustJSON(map[string]any{"analysis": "x", "suggested_action": "reject", "citations": []any{
		map[string]any{"kind": "property", "id": f.from.ID, "value": f.from.Value + 0.3},
		map[string]any{"kind": "property", "id": f.to.ID, "value": f.to.Value + 0.3, "confidence": 0.123456},
		map[string]any{"kind": "edge", "id": rel.Label, "from": rel.From, "to": rel.To,
			"confidence": rel.Confidence + 0.3, "n_observations": rel.NObservations + 7},
	}})
	plain, _ := GateWith(f.s, wrong, GateOptions{Task: TaskReview, Candidate: f.candID})
	red, _ := GateWith(f.s, wrong, GateOptions{Task: TaskReview, Candidate: f.candID, Redact: true})
	if plain.Passed || red.Passed || len(plain.Violations) != len(red.Violations) {
		t.Fatalf("plain %q / redacted %q", plain.Violations, red.Violations)
	}
	text := strings.Join(red.Violations, "\n")
	for _, live := range []string{fmt.Sprintf("%.4f", f.from.Value), fmt.Sprintf("%.4f", f.to.Value),
		fmt.Sprintf("%.4f", f.to.Confidence), fmt.Sprintf("%.4f", rel.Confidence),
		fmt.Sprintf("live %d", rel.NObservations)} {
		if strings.Contains(text, live) {
			t.Errorf("redacted violations carry the live value %s:\n%s", live, text)
		}
		if !strings.Contains(strings.Join(plain.Violations, "\n"), live) {
			t.Errorf("fixture: the plain violations do not carry %s, so the check proves nothing", live)
		}
	}
	if !strings.Contains(text, "<redacted>") {
		t.Errorf("nothing redacted:\n%s", text)
	}
}
