package main

import (
	"bytes"
	"encoding/json"
	"fmt"
	"os"
	"sort"
	"strings"
	"sync"
	"testing"

	"github.com/DiyazY/di-agent/pkg/autonomy"
	"github.com/DiyazY/di-agent/pkg/explain"
	"github.com/DiyazY/di-agent/pkg/semmap"
	"github.com/DiyazY/di-agent/pkg/statemap"
	"github.com/DiyazY/di-agent/pkg/types"
)

// toolCall is one call the comparison makes on both sides.
type toolCall struct{ registry, tool, args string }

// callsFor is a set of calls covering every served tool and argument shape at one
// review moment: every property (retired ones too) by id, every subject, the
// filters get_state takes, both ends of get_edges, an id the map does not hold,
// malformed arguments and a made-up tool.
func callsFor(st *statemap.Map) []toolCall {
	q := func(v any) string { b, _ := json.Marshal(v); return string(b) }
	view := st.State(statemap.Query{Statuses: []statemap.Status{
		statemap.Active, statemap.Stale, statemap.Unobservable, statemap.Retired}})
	calls := []toolCall{
		{RegistryReview, "get_state", ""},
		{RegistryReview, "get_state", "{}"},
		{RegistryReview, "get_property", q(map[string]string{"property": "no_such_property"})},
		{RegistryReview, "get_candidates", q(map[string]string{"property": "no_such_property"})},
		{RegistryReview, "get_property", "{not json"},
		{RegistryReview, "get_property", `{"property": 3}`},
		{RegistryReview, "get_edges", "{}"}, // an Explain tool, not a review one
		{RegistryReview, "set_strength", "{}"},
		{RegistryExplain, "get_state", ""},
		{RegistryExplain, "get_state", `{"status":"retired"}`},
		{RegistryExplain, "get_state", `{"status":"stale"}`},
		{RegistryExplain, "get_state", `{"kind":"derived"}`},
		{RegistryExplain, "get_state", `{"kind":"observed","status":"active","min_confidence":0.1}`},
		{RegistryExplain, "get_edges", ""},
		{RegistryExplain, "get_edges", `{"from":"no_such_property"}`},
		{RegistryExplain, "get_graph", ""},
		{RegistryExplain, "get_peers", "{}"},
		{RegistryExplain, "explain_property", q(map[string]string{"property": "no_such_property"})},
		{RegistryExplain, "explain_property", "{}"},
		{RegistryExplain, "explain_property", "{not json"},
		{RegistryExplain, "set_strength", "{}"},
	}
	subjects := map[string]bool{}
	for _, p := range view.Properties {
		arg := q(map[string]string{"property": p.ID})
		calls = append(calls,
			toolCall{RegistryReview, "get_property", arg},
			toolCall{RegistryReview, "get_candidates", arg},
			toolCall{RegistryExplain, "explain_property", arg},
			toolCall{RegistryExplain, "get_edges", q(map[string]string{"from": p.ID})},
			toolCall{RegistryExplain, "get_edges", q(map[string]string{"to": p.ID})})
		if p.Subject != "" && !subjects[p.Subject] {
			subjects[p.Subject] = true
			calls = append(calls, toolCall{RegistryReview, "get_state", q(map[string]string{"subject": p.Subject})})
		}
	}
	for _, r := range view.Relationships {
		calls = append(calls, toolCall{RegistryExplain, "get_edges", q(map[string]string{"from": r.From, "to": r.To})})
	}
	return calls
}

// liveCall answers a call from the live map, through the same entry points the
// daemon's loops use.
func liveCall(sm *semmap.SemanticMap, c toolCall) string {
	if c.registry == RegistryReview {
		var t autonomy.Tool
		for _, name := range autonomy.DefaultTools {
			if name == c.tool {
				t, _ = autonomy.NewTool(name, sm)
			}
		}
		content, _ := autonomy.CallTool(t, c.tool, c.args)
		return content
	}
	content, _ := explain.CallTool(sm, c.tool, c.args)
	return content
}

// replay is one export of the generated scenarios with every review moment's
// snapshot kept and every served tool compared, live against replayed, at that
// moment.
type replay struct {
	snapshots map[string][]byte // by snapshot id
	family    map[string]string // snapshot id -> family
	scenario  map[string]string // snapshot id -> scenario name
	moments   int
	calls     int
	mismatch  []string
	errs      []string
}

var (
	replayOnce sync.Once
	replayRes  *replay
	replayErr  error
)

func exportReplay(t *testing.T) *replay {
	t.Helper()
	replayOnce.Do(func() {
		files, err := scenarioFiles([]string{generatedScenarios})
		if err != nil {
			replayErr = err
			return
		}
		dom, ref, err := loadDomain("")
		if err != nil {
			replayErr = err
			return
		}
		out, err := os.MkdirTemp("", "labelgen-replay")
		if err != nil {
			replayErr = err
			return
		}
		defer os.RemoveAll(out)
		r := &replay{snapshots: map[string][]byte{}, family: map[string]string{}, scenario: map[string]string{}}
		opt := Options{Out: out, Domain: dom, DomainRef: ref, MaxPairs: 4096}
		opt.onSnapshot = func(sm *semmap.SemanticMap, id string, snap []byte) {
			r.moments++
			r.snapshots[id] = snap
			var meta struct{ Family, Scenario string }
			_ = json.Unmarshal(snap, &meta)
			r.family[id], r.scenario[id] = meta.Family, meta.Scenario
			s, err := ParseSnapshot(snap)
			if err != nil {
				r.errs = append(r.errs, fmt.Sprintf("%s: %v", id, err))
				return
			}
			for _, c := range callsFor(sm.State()) {
				r.calls++
				want := liveCall(sm, c)
				got, err := s.Call(c.registry, c.tool, c.args)
				if err != nil {
					r.errs = append(r.errs, fmt.Sprintf("%s %s %s: %v", id, c.registry, c.tool, err))
					continue
				}
				if got != want {
					r.mismatch = append(r.mismatch, fmt.Sprintf("%s %s %s(%s):\n live   %.300s\n replay %.300s",
						id, c.registry, c.tool, c.args, want, got))
				}
			}
		}
		if _, err := Export(files, opt); err != nil {
			replayErr = err
			return
		}
		replayRes = r
	})
	if replayErr != nil {
		t.Fatal(replayErr)
	}
	return replayRes
}

// TestToolServerMatchesLiveTools: at every review moment of the generated scenarios,
// every served tool answers from the snapshot exactly as it answers from the live map,
// byte for byte, for every property, subject and relationship the map holds.
func TestToolServerMatchesLiveTools(t *testing.T) {
	r := exportReplay(t)
	if r.moments < 20 || r.calls < 1000 {
		t.Fatalf("%d moments, %d calls compared; want the generated scenarios' review moments", r.moments, r.calls)
	}
	for _, e := range r.errs {
		t.Error(e)
	}
	for i, m := range r.mismatch {
		if i == 10 {
			t.Errorf("... and %d more mismatches", len(r.mismatch)-10)
			break
		}
		t.Error(m)
	}
	t.Logf("%d review moments, %d tool calls compared", r.moments, r.calls)
}

// TestToolServerCoversRetirement: the comparison is only as wide as the states it
// sees, so the generated scenarios must hold a retired relationship and a moment
// with candidates of several statuses.
func TestToolServerCoversRetirement(t *testing.T) {
	r := exportReplay(t)
	retiredRel, reviewed := false, false
	for _, b := range r.snapshots {
		var snap Snapshot
		if err := json.Unmarshal(b, &snap); err != nil {
			t.Fatal(err)
		}
		for _, rel := range snap.Relationships {
			retiredRel = retiredRel || rel.Status == statemap.Retired
		}
		for _, c := range snap.Candidates {
			reviewed = reviewed || c.Review != nil
		}
	}
	if !retiredRel || !reviewed {
		t.Fatalf("retired relationship seen %v, reviewed candidate seen %v; want both", retiredRel, reviewed)
	}
}

// TestToolServerHidesStudyMetadata: a snapshot's family, scenario name and id are
// study metadata. No tool response, from either registry, carries them, and neither
// do the tool schemas.
func TestToolServerHidesStudyMetadata(t *testing.T) {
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
		secret := []string{r.family[id], r.scenario[id], id}
		secret = append(secret, families...)
		for _, c := range callsFor(s.State()) {
			got, err := s.Call(c.registry, c.tool, c.args)
			if err != nil {
				t.Fatal(err)
			}
			for _, w := range secret {
				if w != "" && strings.Contains(got, w) {
					t.Fatalf("%s %s(%s) names %q: %.300s", id, c.tool, c.args, w, got)
				}
			}
			if strings.Contains(got, `"family"`) || strings.Contains(got, `"snapshot_id"`) {
				t.Fatalf("%s %s(%s) carries a metadata field: %.300s", id, c.tool, c.args, got)
			}
		}
	}
	for _, reg := range []string{RegistryReview, RegistryExplain} {
		sch, err := ToolSchemas(reg)
		if err != nil {
			t.Fatal(err)
		}
		b, _ := json.Marshal(sch)
		for _, f := range families {
			if bytes.Contains(b, []byte(f)) {
				t.Errorf("%s schemas name family %s", reg, f)
			}
		}
	}
}

// TestToolServerIsReadOnly: review actions are refused, and serving every call leaves
// the rebuilt map as it was.
func TestToolServerIsReadOnly(t *testing.T) {
	r := exportReplay(t)
	var id string
	for k := range r.snapshots {
		if id == "" || k < id {
			id = k
		}
	}
	s, err := ParseSnapshot(r.snapshots[id])
	if err != nil {
		t.Fatal(err)
	}
	if s.ConfirmCandidate("x", "", types.CandidateReview{}) == nil || s.RejectCandidate("x", types.CandidateReview{}) == nil ||
		s.DeferCandidate("x", types.CandidateReview{}) == nil || s.AnnotateCandidate("x", types.CandidateReview{}) == nil {
		t.Fatal("a review action on a snapshot was accepted")
	}
	all := statemap.Query{Statuses: []statemap.Status{statemap.Active, statemap.Stale, statemap.Unobservable, statemap.Retired}}
	before, _ := json.Marshal(s.State().State(all))
	hist0, _ := s.CandidateHistory()
	h0, _ := json.Marshal(hist0)
	for _, c := range callsFor(s.State()) {
		if _, err := s.Call(c.registry, c.tool, c.args); err != nil {
			t.Fatal(err)
		}
	}
	after, _ := json.Marshal(s.State().State(all))
	hist1, _ := s.CandidateHistory()
	h1, _ := json.Marshal(hist1)
	if !bytes.Equal(before, after) || !bytes.Equal(h0, h1) {
		t.Fatal("serving tool calls changed the snapshot's map")
	}
}

// TestToolServerNotServed: the three Explain tools a snapshot cannot answer say why,
// and the replayed schemas leave them out; the review schemas are the reasoner's.
func TestToolServerNotServed(t *testing.T) {
	r := exportReplay(t)
	var s *SnapshotMap
	for _, b := range r.snapshots {
		var err error
		if s, err = ParseSnapshot(b); err != nil {
			t.Fatal(err)
		}
		break
	}
	for tool := range notServed {
		got, err := s.Call(RegistryExplain, tool, `{"node_id":"node","task_type":"pod-scheduling"}`)
		if err != nil || !strings.Contains(got, "is not served from a snapshot") {
			t.Errorf("%s: %q, %v; want the not-served error", tool, got, err)
		}
	}
	names := func(reg string) []string {
		sch, err := ToolSchemas(reg)
		if err != nil {
			t.Fatal(err)
		}
		var out []string
		for _, x := range sch {
			b, _ := json.Marshal(x)
			var f struct {
				Function struct{ Name string } `json:"function"`
			}
			_ = json.Unmarshal(b, &f)
			out = append(out, f.Function.Name)
		}
		return out
	}
	if got := strings.Join(names(RegistryReview), ","); got != strings.Join(autonomy.DefaultTools, ",") {
		t.Errorf("review schemas %s; want %v", got, autonomy.DefaultTools)
	}
	got := names(RegistryExplain)
	if len(got) != len(explain.Schemas())-len(notServed) {
		t.Errorf("explain schemas %v; want the registry less %d", got, len(notServed))
	}
	for _, n := range got {
		if _, ok := notServed[n]; ok {
			t.Errorf("explain schemas offer %s, which a snapshot does not serve", n)
		}
	}
	if _, err := s.Call("other", "get_state", ""); err == nil {
		t.Error("an unknown registry was accepted")
	}
}

// TestServeToolsProtocol: one answer line per request line, the content Call gives;
// args as an object or as the arguments text; a per-line registry; a bad line gets an
// error line and the stream goes on.
func TestServeToolsProtocol(t *testing.T) {
	r := exportReplay(t)
	var s *SnapshotMap
	var prop string
	for _, b := range r.snapshots {
		var err error
		if s, err = ParseSnapshot(b); err != nil {
			t.Fatal(err)
		}
		prop = s.State().State(statemap.Query{}).Properties[0].ID
		break
	}
	arg := fmt.Sprintf(`{"property":%q}`, prop)
	in := strings.Join([]string{
		fmt.Sprintf(`{"tool":"get_property","args":%s}`, arg),
		fmt.Sprintf(`{"tool":"get_property","args":%q}`, arg),
		"",
		fmt.Sprintf(`{"tool":"explain_property","args":%s,"registry":"explain"}`, arg),
		`{"tool":"get_state"}`,
		`not json`,
		`{"args":{}}`,
		`{"tool":"get_state","registry":"nope"}`,
	}, "\n") + "\n"
	var out bytes.Buffer
	if err := serveTools(s, RegistryReview, strings.NewReader(in), &out, nil); err != nil {
		t.Fatal(err)
	}
	lines := strings.Split(strings.TrimSuffix(out.String(), "\n"), "\n")
	if len(lines) != 7 {
		t.Fatalf("%d answer lines for 7 requests:\n%s", len(lines), out.String())
	}
	want := func(reg, tool, args string) string {
		c, err := s.Call(reg, tool, args)
		if err != nil {
			t.Fatal(err)
		}
		return c
	}
	if lines[0] != want(RegistryReview, "get_property", arg) || lines[1] != lines[0] {
		t.Errorf("get_property answers %q / %q", lines[0], lines[1])
	}
	if lines[2] != want(RegistryExplain, "explain_property", arg) {
		t.Errorf("explain_property answer %q", lines[2])
	}
	if lines[3] != want(RegistryReview, "get_state", "") {
		t.Errorf("get_state answer %q", lines[3])
	}
	for i, frag := range map[int]string{4: "not a JSON object", 5: `names no \"tool\"`, 6: "no tool registry"} {
		if !strings.Contains(lines[i], frag) {
			t.Errorf("line %d = %q; want an error containing %q", i, lines[i], frag)
		}
	}
}

// TestParseSnapshotRefusesOldFormat: a snapshot without the ontology predates the
// tool server, and one whose view is not the whole map cannot be replayed.
func TestParseSnapshotRefusesOldFormat(t *testing.T) {
	r := exportReplay(t)
	var b []byte
	for _, v := range r.snapshots {
		b = v
		break
	}
	var m map[string]any
	if err := json.Unmarshal(b, &m); err != nil {
		t.Fatal(err)
	}
	delete(m, "ontology")
	old, _ := json.Marshal(m)
	if _, err := ParseSnapshot(old); err == nil || !strings.Contains(err.Error(), "predates") {
		t.Errorf("snapshot without ontology: %v; want a refusal naming it", err)
	}
	_ = json.Unmarshal(b, &m)
	st := m["state"].(map[string]any)
	st["properties"] = st["properties"].([]any)[1:]
	partial, _ := json.Marshal(m)
	// Dropping a property fails the census, or, when a relationship runs from it, the
	// replica's end check first; either is a refusal.
	if _, err := ParseSnapshot(partial); err == nil ||
		!(strings.Contains(err.Error(), "not the whole map") || strings.Contains(err.Error(), "holds no property")) {
		t.Errorf("partial snapshot: %v; want a refusal", err)
	}
}
