package agentmain

import (
	"bytes"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/DiyazY/di-agent/pkg/contracts"
	"github.com/DiyazY/di-agent/pkg/explain"
	"github.com/DiyazY/di-agent/pkg/profiles"
	"github.com/DiyazY/di-agent/pkg/semmap"
	"github.com/DiyazY/di-agent/pkg/spec"
	"github.com/DiyazY/di-agent/pkg/statemap"
)

func TestPeerCostQueryErrorReturnsBadGateway(t *testing.T) {
	w := httptest.NewRecorder()
	writeReasonerError(w, fmt.Errorf("query: %w", contracts.ErrPeerCostQuery))
	if w.Code != http.StatusBadGateway || !strings.Contains(w.Body.String(), "peer cost query failed") {
		t.Fatalf("status=%d body=%s", w.Code, w.Body.String())
	}
}

func TestCostRejectsForeignNode(t *testing.T) {
	base, sm, cleanup := newTestAgent(t)
	defer cleanup()
	sm.SetIdentity("node-self", false)
	for _, query := range []string{"node=node-other", "node_id=node-other"} {
		resp, err := http.Get(base + "/cost?task=pod-scheduling&" + query)
		if err != nil {
			t.Fatal(err)
		}
		body, err := io.ReadAll(resp.Body)
		resp.Body.Close()
		if err != nil {
			t.Fatal(err)
		}
		if resp.StatusCode != http.StatusConflict || !strings.Contains(string(body), "cannot answer for") {
			t.Fatalf("%s: status=%d body=%s", query, resp.StatusCode, body)
		}
	}
}

// newTestAgent wires a SemanticMap via the edge-minimal profile and returns
// the base URL of an httptest server bound to that map. Tests use it to
// avoid duplicating the agent boot sequence. It is headless, as the default
// spec is; newTestServer takes node.ui.
func newTestAgent(t *testing.T) (baseURL string, sm *semmap.SemanticMap, cleanup func()) {
	return newTestServer(t, false)
}

func newTestServer(t *testing.T, ui bool) (baseURL string, sm *semmap.SemanticMap, cleanup func()) {
	t.Helper()
	sm, err := profiles.Build("edge-minimal", profiles.Config{
		StateMap:             newTestState(t),
		DomainSpec:           mustSpec(t),
		EMAAlpha:             0.2,
		ConvergenceThreshold: 500,
		MinTrustScore:        0.5,
	})
	if err != nil {
		t.Fatalf("profiles.Build: %v", err)
	}
	mux := http.NewServeMux()
	registerRoutes(mux, sm, explain.NewDisabled())
	registerConsole(mux, ui)
	srv := httptest.NewServer(mux)
	return srv.URL, sm, srv.Close
}

// getJSON is a tiny helper that does a GET, asserts 200, and decodes JSON.
func getJSON(t *testing.T, url string, out any) {
	t.Helper()
	resp, err := http.Get(url)
	if err != nil {
		t.Fatalf("GET %s: %v", url, err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != 200 {
		body, _ := io.ReadAll(resp.Body)
		t.Fatalf("GET %s: status=%d body=%s", url, resp.StatusCode, string(body))
	}
	if err := json.NewDecoder(resp.Body).Decode(out); err != nil {
		t.Fatalf("decode %s: %v", url, err)
	}
}

func TestGetGraph_ReturnsSevenConstructsAndFifteenPropositions(t *testing.T) {
	base, _, cleanup := newTestAgent(t)
	defer cleanup()
	var snap GraphSnapshot
	getJSON(t, base+"/graph", &snap)
	if want := len(mustSpec(t).Constructs); len(snap.Constructs) != want {
		t.Errorf("constructs: got %d, want %d", len(snap.Constructs), want)
	}
	if want := len(mustSpec(t).Propositions); len(snap.Propositions) != want {
		t.Errorf("propositions: got %d, want %d", len(snap.Propositions), want)
	}
	if want := len(mustSpec(t).Propositions); len(snap.Edges) != want {
		t.Errorf("edges: got %d, want %d", len(snap.Edges), want)
	}
}

func TestGetGraph_EncodesDirectionAsPlusMinus(t *testing.T) {
	base, _, cleanup := newTestAgent(t)
	defer cleanup()
	var snap GraphSnapshot
	getJSON(t, base+"/graph", &snap)
	for _, p := range snap.Propositions {
		if p.Direction != "+" && p.Direction != "-" {
			t.Errorf("proposition %s: direction=%q, want + or -", p.PropositionID, p.Direction)
		}
	}
	for _, e := range snap.Edges {
		if e.Direction != "+" && e.Direction != "-" {
			t.Errorf("edge %s: direction=%q, want + or -", e.PropositionID, e.Direction)
		}
	}
}

func TestGetEdges_NoFilterReturnsFifteen(t *testing.T) {
	base, _, cleanup := newTestAgent(t)
	defer cleanup()
	var edges []EdgeDTO
	getJSON(t, base+"/edges", &edges)
	if want := len(mustSpec(t).Propositions); len(edges) != want {
		t.Errorf("/edges: got %d, want %d", len(edges), want)
	}
}

// TestGetEdges_FilterByFromTo_ReturnsEveryEdgeOnThePair pins the filter against the
// loaded specification rather than against a remembered pair of proposition IDs. It
// named P2 and P3 literally and required exactly two, which stopped describing the
// shipped model when the graph was scoped down — and did so quietly, because Go's test
// cache does not reliably notice that a specification read at runtime from outside the
// package directory has changed.
func TestGetEdges_FilterByFromTo_ReturnsEveryEdgeOnThePair(t *testing.T) {
	base, _, cleanup := newTestAgent(t)
	defer cleanup()

	spec := mustSpec(t)
	if len(spec.Propositions) == 0 {
		t.Skip("specification declares no propositions")
	}
	first := spec.Propositions[0]
	want := map[string]bool{}
	for _, p := range spec.Propositions {
		if p.FromConstruct == first.FromConstruct && p.ToConstruct == first.ToConstruct {
			want[p.PropositionID] = true
		}
	}

	var edges []EdgeDTO
	getJSON(t, base+"/edges?from="+first.FromConstruct+"&to="+first.ToConstruct, &edges)
	if len(edges) != len(want) {
		t.Fatalf("%s→%s: got %d edges, want %d",
			first.FromConstruct, first.ToConstruct, len(edges), len(want))
	}
	for _, e := range edges {
		if !want[e.PropositionID] {
			t.Errorf("filter returned %s, which the specification does not declare on "+
				"%s→%s", e.PropositionID, first.FromConstruct, first.ToConstruct)
		}
		delete(want, e.PropositionID)
	}
	for id := range want {
		t.Errorf("filter omitted %s, declared on %s→%s",
			id, first.FromConstruct, first.ToConstruct)
	}
}

// /history serves the state model's journal, which is the record of everything that
// happened to the model — including the seeding it did to itself at startup. So these
// tests assert that a mutation appears and that the since filter bounds the window; they
// do not assert a count, because a count is the right assertion for a log of operator
// actions only, and this is not that. The distinction is worth keeping in the test rather
// than only in the comment: the previous version expected exactly one event, which was
// true of the separate ontology log it read before and would silently start passing again
// if the projection were narrowed back to mutations.
func TestGetHistory_RespectsRFC3339Since(t *testing.T) {
	base, sm, cleanup := newTestAgent(t)
	defer cleanup()
	// Future timestamp should return zero events.
	future := time.Now().Add(1 * time.Hour).UTC().Format(time.RFC3339)
	var events []OntologyEventDTO
	getJSON(t, base+"/history?since="+future, &events)
	if len(events) != 0 {
		t.Errorf("future since: got %d events, want 0", len(events))
	}
	// Trigger a mutation, then query with zero time — must include it.
	if err := sm.SetPropositionStrength(firstProp(t), 0.77); err != nil {
		t.Fatal(err)
	}
	getJSON(t, base+"/history", &events)
	if !hasEventKind(events, "proposition_strength_set", firstProp(t)) {
		t.Errorf("no strength-set event for %s in %d journal entries", firstProp(t), len(events))
	}
}

func TestGetHistory_RespectsDurationSince(t *testing.T) {
	base, sm, cleanup := newTestAgent(t)
	defer cleanup()
	if err := sm.SetPropositionStrength(firstProp(t), 0.5); err != nil {
		t.Fatal(err)
	}
	var events []OntologyEventDTO
	getJSON(t, base+"/history?since=1h", &events)
	if !hasEventKind(events, "proposition_strength_set", firstProp(t)) {
		t.Errorf("no strength-set event for %s within the last hour", firstProp(t))
	}
}

// hasEventKind reports whether the journal carries an event of this kind for this target.
func hasEventKind(events []OntologyEventDTO, kind, target string) bool {
	for _, e := range events {
		if e.Kind == kind && (target == "" || strings.Contains(e.TargetID, target)) {
			return true
		}
	}
	return false
}

func TestHealthz_OK(t *testing.T) {
	base, _, cleanup := newTestAgent(t)
	defer cleanup()
	var h HealthResponse
	getJSON(t, base+"/healthz", &h)
	if !h.OK {
		t.Error("/healthz returned ok=false")
	}
}

func TestVersion_ReturnsStructWithCounts(t *testing.T) {
	base, _, cleanup := newTestAgent(t)
	defer cleanup()
	var v VersionResponse
	getJSON(t, base+"/version", &v)
	if v.AgentVersion == "" {
		t.Error("agent_version empty")
	}
	if v.GoVersion == "" {
		t.Error("go_version empty")
	}
	// Counts come from the loaded domain spec rather than from literals, so a
	// change to the graph's scope surfaces as a spec change rather than as a
	// test failure that has to be hand-reconciled.
	spec := mustSpec(t)
	if v.SemmapConstructs != len(spec.Constructs) {
		t.Errorf("semmap_constructs: got %d, want %d", v.SemmapConstructs, len(spec.Constructs))
	}
	if v.SemmapPropositions != len(spec.Propositions) {
		t.Errorf("semmap_propositions: got %d, want %d", v.SemmapPropositions, len(spec.Propositions))
	}
}

func TestGetNeighbors_ReturnsTargetConstructs(t *testing.T) {
	base, _, cleanup := newTestAgent(t)
	defer cleanup()
	// Derive the expectation from the spec: a construct's neighbours are the
	// targets of every proposition it sources.
	spec := mustSpec(t)
	source := spec.Constructs[0].ConstructID
	want := map[string]bool{}
	for _, p := range spec.Propositions {
		if p.FromConstruct == source {
			want[p.ToConstruct] = true
		}
	}
	if len(want) == 0 {
		t.Skipf("construct %s sources no propositions in the spec", source)
	}

	var neighbors []string
	getJSON(t, base+"/neighbors?node="+source, &neighbors)
	got := map[string]bool{}
	for _, n := range neighbors {
		got[n] = true
	}
	for w := range want {
		if !got[w] {
			t.Errorf("%s neighbors missing %s; got %v", source, w, neighbors)
		}
	}
}

// ── shared post helper (used by mutation tests added in step 1.7) ────────────

// postJSON does a POST with Content-Type: application/json and returns the
// response. Tests assert status and decode the body themselves.
func postJSON(t *testing.T, url string, body any) *http.Response {
	t.Helper()
	buf, err := json.Marshal(body)
	if err != nil {
		t.Fatalf("marshal: %v", err)
	}
	req, err := http.NewRequest("POST", url, bytes.NewReader(buf))
	if err != nil {
		t.Fatalf("new request: %v", err)
	}
	req.Header.Set("Content-Type", "application/json")
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatalf("POST %s: %v", url, err)
	}
	return resp
}

// postRaw posts a raw body without setting Content-Type. Used to exercise
// requireJSON's CSRF guard.
func postRaw(t *testing.T, url, body string) *http.Response {
	t.Helper()
	req, _ := http.NewRequest("POST", url, strings.NewReader(body))
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatalf("POST %s: %v", url, err)
	}
	return resp
}

// Pretty-print helper used in failure messages.
func body(resp *http.Response) string {
	b, _ := io.ReadAll(resp.Body)
	resp.Body.Close()
	return fmt.Sprintf("status=%d body=%s", resp.StatusCode, string(b))
}

// ── Mutation tests ───────────────────────────────────────────────────────────

func TestSetStrength_UpdatesAndAppearsInHistory(t *testing.T) {
	base, _, cleanup := newTestAgent(t)
	defer cleanup()
	resp := postJSON(t, base+"/ontology/strength", SetStrengthRequest{
		PropositionID: firstProp(t),
		Strength:      0.95,
	})
	if resp.StatusCode != 204 {
		t.Fatalf("set strength: %s", body(resp))
	}
	resp.Body.Close()

	var props []PropositionDTO
	getJSON(t, base+"/propositions", &props)
	for _, p := range props {
		if p.PropositionID == firstProp(t) {
			if p.PriorStrength != 0.95 {
				t.Errorf("P1 strength after set: got %.3f, want 0.95", p.PriorStrength)
			}
		}
	}

	var events []OntologyEventDTO
	getJSON(t, base+"/history", &events)
	// The target is the relationship's id, which carries the proposition as its label,
	// so the assertion is containment rather than equality: the journal records the
	// object that changed, and for a strength that object is the relationship.
	if !hasEventKind(events, "proposition_strength_set", firstProp(t)) {
		t.Errorf("no strength-set event for %s in %d journal entries", firstProp(t), len(events))
	}
	for _, e := range events {
		if e.Kind == "proposition_strength_set" && e.Detail["reason"] == nil {
			t.Errorf("strength-set event for %s carries no reason; an assertion without a "+
				"stated basis cannot be audited", e.TargetID)
		}
	}
}

func TestDeprecate_FlagsPropositionAndReasonerSkipsIt(t *testing.T) {
	base, sm, cleanup := newTestAgent(t)
	defer cleanup()

	before, err := sm.CostOfAction("pod-scheduling", "node_1")
	if err != nil {
		t.Fatal(err)
	}

	resp := postJSON(t, base+"/ontology/deprecate", DeprecateRequest{
		PropositionID: firstProp(t),
		Reason:        "http test",
	})
	if resp.StatusCode != 204 {
		t.Fatalf("deprecate: %s", body(resp))
	}
	resp.Body.Close()

	var props []PropositionDTO
	getJSON(t, base+"/propositions", &props)
	var p1 *PropositionDTO
	for i := range props {
		if props[i].PropositionID == firstProp(t) {
			p1 = &props[i]
		}
	}
	if p1 == nil {
		t.Fatal("P1 disappeared from /propositions after deprecate (must be soft-delete)")
	}
	if !p1.Deprecated {
		t.Error("P1 not flagged deprecated after POST /ontology/deprecate")
	}
	if p1.DeprecatedReason != "http test" {
		t.Errorf("P1 deprecated_reason: got %q, want \"http test\"", p1.DeprecatedReason)
	}

	after, err := sm.CostOfAction("pod-scheduling", "node_1")
	if err != nil {
		t.Fatal(err)
	}
	if len(after.GraphPathUsed) != len(before.GraphPathUsed)-1 {
		t.Errorf("graph path should shrink by 1 after deprecate; got %d → %d",
			len(before.GraphPathUsed), len(after.GraphPathUsed))
	}
}

func TestAddConstruct_AppearsInConstructs(t *testing.T) {
	base, _, cleanup := newTestAgent(t)
	defer cleanup()
	resp := postJSON(t, base+"/ontology/construct", AddConstructRequest{
		ConstructID: "PR",
		Name:        "Privacy & Data Sovereignty",
		Description: "added by http test",
	})
	if resp.StatusCode != 204 {
		t.Fatalf("add construct: %s", body(resp))
	}
	resp.Body.Close()

	var constructs []ConstructDTO
	getJSON(t, base+"/constructs", &constructs)
	found := false
	for _, c := range constructs {
		if c.ConstructID == "PR" {
			found = true
			if c.Name != "Privacy & Data Sovereignty" {
				t.Errorf("PR name: got %q", c.Name)
			}
		}
	}
	if !found {
		t.Error("PR construct not found after POST /ontology/construct")
	}
}

func TestAddValidatedProposition_AppearsInPropositions(t *testing.T) {
	base, _, cleanup := newTestAgent(t)
	defer cleanup()
	// PS→SC is not in the Di-Select bootstrap; safe to add.
	resp := postJSON(t, base+"/ontology/proposition", AddPropositionRequest{
		PropositionID: "P-http",
		From:          "PS",
		To:            "SC",
		Direction:     "+",
		PriorStrength: 0.42,
	})
	if resp.StatusCode != 204 {
		t.Fatalf("add proposition: %s", body(resp))
	}
	resp.Body.Close()

	var props []PropositionDTO
	getJSON(t, base+"/propositions", &props)
	for _, p := range props {
		if p.PropositionID == "P-http" {
			if p.FromConstruct != "PS" || p.ToConstruct != "SC" {
				t.Errorf("P-http endpoints: from=%s to=%s", p.FromConstruct, p.ToConstruct)
			}
			if p.Direction != "+" {
				t.Errorf("P-http direction: got %q, want +", p.Direction)
			}
			return
		}
	}
	t.Error("P-http proposition not found after POST /ontology/proposition")
}

// TestResetEdge_DiscardsEvidenceAndKeepsThePrior covers the operator action for a
// relationship that learned from a period now known to be unrepresentative — a load
// test, a broken collector. What goes is the evidence; the relationship is still
// asserted to exist, and its prior is still the best available estimate.
func TestResetEdge_DiscardsEvidenceAndKeepsThePrior(t *testing.T) {
	base, sm, cleanup := newTestAgent(t)
	defer cleanup()

	// Give one relation evidence of its own, directly, so the test is about reset
	// rather than about whether pairs happened to form.
	state := sm.State()
	rels := state.Relationships(pairFrom(t), pairTo(t))
	if len(rels) == 0 {
		t.Fatalf("no relationship from %s to %s in the seeded model", pairFrom(t), pairTo(t))
	}
	for i := 0; i < 50; i++ {
		if err := state.ObserveRelationship(rels[0].ID, 0.9, time.Now()); err != nil {
			t.Fatal(err)
		}
	}
	before, _ := state.Relationship(rels[0].ID)
	if before.NObservations == 0 {
		t.Fatal("setup: the relationship recorded no observations")
	}

	resp := postJSON(t, base+"/agent/reset",
		ResetRequest{From: pairFrom(t), To: pairTo(t)})
	if resp.StatusCode != 204 {
		t.Fatalf("reset: %s", body(resp))
	}
	resp.Body.Close()

	var edges []EdgeDTO
	getJSON(t, base+"/edges?from="+pairFrom(t)+"&to="+pairTo(t), &edges)
	if len(edges) == 0 {
		t.Fatalf("no %s→%s edges returned after reset", pairFrom(t), pairTo(t))
	}
	for _, e := range edges {
		if e.NObservations != 0 {
			t.Errorf("edge %s: n_observations=%d after reset; want 0", e.PropositionID, e.NObservations)
		}
		if e.Confidence != 0.0 {
			t.Errorf("edge %s: confidence=%.3f after reset; want 0.0", e.PropositionID, e.Confidence)
		}
		// A reset discards evidence, not the claim: the relationship still exists and
		// still runs in its declared direction. With nothing asserted it now has no
		// strength at all, which is the honest report — the arrangement this replaced
		// left a seeded number standing and called it the estimate.
		if e.Effective != nil {
			t.Errorf("edge %s: effective %.3f after reset; want none, since the evidence "+
				"was discarded and no operator asserted a value",
				e.PropositionID, *e.Effective)
		}
		if e.Basis != "unknown" {
			t.Errorf("edge %s: basis %q after reset, want unknown", e.PropositionID, e.Basis)
		}
	}

	// And the discard is on the record, because "no observations" and "observations
	// thrown away by an operator" are different states of knowledge.
	found := false
	for _, e := range state.Journal().Events(0, 0) {
		if e.Target == rels[0].ID && e.Detail["reset"] == true {
			found = true
		}
	}
	if !found {
		t.Error("the journal holds no record of the reset, so a count of zero cannot be " +
			"told apart from a relationship nothing ever observed")
	}
}

func TestPostWithoutJSONContentType_Returns400(t *testing.T) {
	base, _, cleanup := newTestAgent(t)
	defer cleanup()
	resp := postRaw(t, base+"/ontology/strength", `{"proposition_id":firstProp(t),"strength":0.5}`)
	defer resp.Body.Close()
	if resp.StatusCode != 400 {
		t.Errorf("missing Content-Type: got %d, want 400", resp.StatusCode)
	}
	var er ErrorResponse
	if err := json.NewDecoder(resp.Body).Decode(&er); err != nil {
		t.Fatalf("decode error body: %v", err)
	}
	if !strings.Contains(er.Error, "application/json") {
		t.Errorf("error message %q should mention application/json", er.Error)
	}
}

// /recommend moves peer trust (a reward or a penalty per peer queried), so a
// cross-origin form post must not reach it any more than it reaches a mutation.
func TestRecommendAndSimulateRequireJSON(t *testing.T) {
	base, _, cleanup := newTestAgent(t)
	defer cleanup()
	for _, path := range []string{"/recommend", "/simulate"} {
		resp := postRaw(t, base+path, `{"TaskType":"pod-scheduling"}`)
		if resp.StatusCode != 400 {
			t.Errorf("%s without Content-Type: %s, want 400", path, body(resp))
			continue
		}
		var er ErrorResponse
		if err := json.NewDecoder(resp.Body).Decode(&er); err != nil {
			t.Fatalf("%s: decode error body: %v", path, err)
		}
		resp.Body.Close()
		if !strings.Contains(er.Error, "application/json") {
			t.Errorf("%s: error message %q should mention application/json", path, er.Error)
		}
	}
}

// A forged /recommend must not reach a peer: no /cost query, no trust moved. The
// same request with the header does reach it, carrying the task named by
// TaskType, so the zero is the guard's doing and not a missing peer client.
func TestRecommendWithoutJSONNeverQueriesAPeer(t *testing.T) {
	base, _, cleanup := newTestAgent(t)
	defer cleanup()
	var hits atomic.Int64
	var task atomic.Value
	peer := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		hits.Add(1)
		task.Store(r.URL.Query().Get("task"))
		_ = json.NewEncoder(w).Encode(map[string]float64{"ResourceCost": 0.01})
	}))
	defer peer.Close()
	resp := postJSON(t, base+"/peers", AddPeerRequest{URL: peer.URL})
	resp.Body.Close()

	resp = postRaw(t, base+"/recommend", `{"TaskType":"pod-scheduling"}`)
	resp.Body.Close()
	var list []PeerDTO
	getJSON(t, base+"/peers", &list)
	if resp.StatusCode != 400 || hits.Load() != 0 || len(list) != 1 || list[0].Trust != 0.5 {
		t.Fatalf("without JSON: status %d, %d peer queries, peers %+v; want 400, 0, trust 0.5",
			resp.StatusCode, hits.Load(), list)
	}

	resp = postJSON(t, base+"/recommend", map[string]string{"TaskType": "pod-scheduling"})
	resp.Body.Close()
	if hits.Load() != 1 || task.Load() != "pod-scheduling" {
		t.Fatalf("with JSON: %d peer queries for task %v; want 1 for pod-scheduling", hits.Load(), task.Load())
	}
}

func TestSimulateAnswersAJSONRequest(t *testing.T) {
	base, _, cleanup := newTestAgent(t)
	defer cleanup()
	resp := postJSON(t, base+"/simulate", map[string]any{"context": map[string]string{"TaskType": "pod-scheduling"}})
	if resp.StatusCode != 200 {
		t.Fatalf("POST /simulate: %s", body(resp))
	}
	defer resp.Body.Close()
	var out map[string]any
	if err := json.NewDecoder(resp.Body).Decode(&out); err != nil {
		t.Fatalf("decode: %v", err)
	}
	if _, ok := out["Confidence"]; !ok {
		t.Fatalf("response has no Confidence: %v", out)
	}
}

func TestStaticUI_FollowsNodeUI(t *testing.T) {
	// The console is served exactly when the spec sets node.ui: the default spec
	// is headless, and node.ui: true serves it.
	on, err := spec.Parse([]byte("node: {ui: true}"))
	if err != nil {
		t.Fatalf("spec.Parse: %v", err)
	}
	for _, c := range []struct {
		name string
		ui   bool
		want int
	}{
		{"default", spec.Default().Node.UI, http.StatusNotFound},
		{"node.ui: true", on.Node.UI, http.StatusOK},
	} {
		base, _, cleanup := newTestServer(t, c.ui)
		resp, err := http.Get(base + "/ui/")
		if err != nil {
			t.Fatalf("%s: GET /ui/: %v", c.name, err)
		}
		resp.Body.Close()
		cleanup()
		if resp.StatusCode != c.want {
			t.Errorf("%s: /ui/ status %d, want %d", c.name, resp.StatusCode, c.want)
		}
	}
}

func TestStaticUI_ServesTheModuleTree(t *testing.T) {
	// The console is an ES module tree under /ui/js/, so the embed.FS → /ui/
	// chain has to carry a subdirectory, not just three sibling files. Each
	// module is fetched directly: unlike index.html they are not subject to Go's
	// FileServer canonicalization redirect (/index.html → ./), so they are the
	// simplest probe for "file is embedded and served verbatim".
	//
	// The content type is asserted too. A module served as anything other than
	// JavaScript is rejected by the browser's module loader, which fails as a
	// blank page rather than as a 404 — worth catching here instead of there.
	base, _, cleanup := newTestServer(t, true)
	defer cleanup()

	for _, mod := range []string{
		"app.js", "api.js", "model.js", "force.js", "graph.js",
		"charts.js", "inspector.js", "drawer.js",
	} {
		resp, err := http.Get(base + "/ui/js/" + mod)
		if err != nil {
			t.Fatal(err)
		}
		b, _ := io.ReadAll(resp.Body)
		resp.Body.Close()
		if resp.StatusCode != 200 {
			t.Errorf("%s: status %d", mod, resp.StatusCode)
			continue
		}
		if ct := resp.Header.Get("Content-Type"); !strings.Contains(ct, "javascript") {
			t.Errorf("%s: content type %q, want a javascript type", mod, ct)
		}
		if len(b) == 0 {
			t.Errorf("%s: served empty", mod)
		}
	}

	resp, err := http.Get(base + "/ui/style.css")
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != 200 {
		t.Fatalf("style.css: status %d", resp.StatusCode)
	}
}

// TestStaticUI_HasNoExternalDependency pins the property that makes the console
// usable on the node it was written for.
//
// The previous console pulled its graph library from a CDN, which silently turns
// the operator surface of an offline or air-gapped agent into a blank page. The
// page is whatever the binary embeds; a reviewer adding a <script src="http…">
// should fail here rather than discover it on a disconnected device.
func TestStaticUI_HasNoExternalDependency(t *testing.T) {
	base, _, cleanup := newTestServer(t, true)
	defer cleanup()
	resp, err := http.Get(base + "/ui/")
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	b, _ := io.ReadAll(resp.Body)
	for _, forbidden := range []string{"http://", "https://", "//unpkg.com", "//cdn."} {
		if strings.Contains(string(b), forbidden) {
			t.Errorf("index.html references %q; the console must load only embedded assets", forbidden)
		}
	}
}

func TestStaticUI_ServesIndexHTML(t *testing.T) {
	// Validate that index.html is embedded and at least one of:
	//   (a) returned as 200 with the page body, or
	//   (b) 301-redirected to ./ by Go's FileServer canonicalization.
	// Both responses confirm the file is present in the embed.FS; option (b)
	// is the stdlib's intentional behavior for any URL ending in /index.html
	// and is independent of our handler wiring.
	base, _, cleanup := newTestServer(t, true)
	defer cleanup()
	client := &http.Client{
		CheckRedirect: func(req *http.Request, via []*http.Request) error {
			return http.ErrUseLastResponse
		},
	}
	resp, err := client.Get(base + "/ui/index.html")
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	switch resp.StatusCode {
	case 200:
		b, _ := io.ReadAll(resp.Body)
		body := string(b)
		if !strings.Contains(body, "<title>Semantic Map") {
			t.Errorf("index.html body missing title; got %q", body[:min(len(body), 200)])
		}
	case 301:
		if loc := resp.Header.Get("Location"); loc != "./" {
			t.Errorf("expected canonicalization redirect to ./, got %q", loc)
		}
	default:
		t.Errorf("/ui/index.html: status %d, want 200 or 301", resp.StatusCode)
	}
}

func TestStaticUI_RootServesIndex(t *testing.T) {
	// http.FileServer serves the directory's index.html for "/" requests
	// directly (200 with body), without a redirect. We do NOT install an
	// explicit /ui/{$} → /ui/index.html redirect because that would loop
	// with the stdlib's /index.html → ./ canonicalization.
	base, _, cleanup := newTestServer(t, true)
	defer cleanup()
	client := &http.Client{
		CheckRedirect: func(req *http.Request, via []*http.Request) error {
			return http.ErrUseLastResponse
		},
	}
	resp, err := client.Get(base + "/ui/")
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != 200 {
		t.Errorf("/ui/: status %d, want 200", resp.StatusCode)
	}
}

// ── /ingest-sample (Bridge-routed telemetry) ──────────────────────────────────

// TestIngestSample_RecordsTheMetricAndItsConstruct pins what one sample does now.
//
// It used to assert that every edge touching the routed construct advanced by one
// observation, because the Bridge fanned each sample out to all of them. That is
// exactly the reading that was wrong: a single construct's magnitude is not an
// observation of any relation's strength, so relations now wait for paired
// observations of both endpoints. What one sample must do is update the metric's own
// property and, through it, the construct that summarises the metric.
func TestIngestSample_RecordsTheMetricAndItsConstruct(t *testing.T) {
	base, sm, cleanup := newTestAgent(t)
	defer cleanup()

	resp := postJSON(t, base+"/ingest-sample", MetricSampleRequest{
		NodeID:        "master",
		MetricType:    "cpu_utilization",
		Value:         0.7,
		TimestampUnix: time.Now().Unix(),
		EventID:       "ingest-sample-test-1",
	})
	if resp.StatusCode != 204 {
		t.Fatalf("POST /ingest-sample: %s", body(resp))
	}
	resp.Body.Close()

	metric, ok := sm.State().Property("cpu_utilization")
	if !ok {
		t.Fatal("no property for cpu_utilization after ingesting one")
	}
	if metric.NObservations != 1 || metric.Value != 0.7 {
		t.Errorf("cpu_utilization = %.4f from %d observations; want 0.7 from 1",
			metric.Value, metric.NObservations)
	}

	construct, routed := sm.RoutedConstruct("cpu_utilization")
	if !routed {
		t.Skip("the loaded spec routes cpu_utilization nowhere")
	}
	c, ok := sm.State().Property(construct)
	if !ok {
		t.Fatalf("no property for the routed construct %s", construct)
	}
	if c.Value == 0 {
		t.Errorf("construct %s stayed at zero after its member was observed; a cost "+
			"answer reads the construct, so it would report an idle machine", construct)
	}

	// The relations are deliberately untouched: one endpoint observation is not
	// evidence about an association.
	for _, e := range func() []EdgeDTO {
		var edges []EdgeDTO
		getJSON(t, base+"/edges", &edges)
		return edges
	}() {
		if e.NObservations != 0 {
			t.Errorf("relation %s advanced to n=%d on a single endpoint observation; "+
				"strengths must wait for pairs", e.PropositionID, e.NObservations)
		}
	}
}

// TestIngestSample_UnroutedMetricIsRecordedNotRejected pins the contract that
// replaced a 400. An unrouted metric type is something the system reported: the
// state model records it as a property, because a map that can only represent what
// someone declared in advance describes the system as it was when they wrote it
// down. The response is 202 rather than 204 so a typo is still visible — the caller
// learns the reading was kept but nothing summarises it.
func TestIngestSample_UnroutedMetricIsRecordedNotRejected(t *testing.T) {
	base, _, cleanup := newTestAgent(t)
	defer cleanup()
	resp := postJSON(t, base+"/ingest-sample", MetricSampleRequest{
		NodeID:        "master",
		MetricType:    "bogus_metric",
		Value:         1.0,
		TimestampUnix: time.Now().Unix(),
		EventID:       "ingest-sample-unknown",
	})
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusAccepted {
		t.Errorf("unrouted metric_type: got %d, want 202 (%s)", resp.StatusCode, body(resp))
	}
	if ct := resp.Header.Get("Content-Type"); !strings.HasPrefix(ct, "application/json") {
		t.Errorf("Content-Type: got %q, want application/json", ct)
	}
	var got map[string]any
	if err := json.NewDecoder(resp.Body).Decode(&got); err != nil {
		t.Fatalf("decode body: %v", err)
	}
	if got["routed"] != false {
		t.Errorf("body should report routed=false, got %v", got["routed"])
	}
	if got["metric_type"] != "bogus_metric" {
		t.Errorf("body should name the metric type, got %v", got["metric_type"])
	}
}

func TestIngestSample_RequiresJSON(t *testing.T) {
	base, _, cleanup := newTestAgent(t)
	defer cleanup()
	resp := postRaw(t, base+"/ingest-sample",
		`{"node_id":"master","metric_type":"cpu_utilization","value":0.5,"timestamp_unix":1,"event_id":"x"}`)
	defer resp.Body.Close()
	if resp.StatusCode != 400 {
		t.Errorf("missing Content-Type: got %d, want 400", resp.StatusCode)
	}
	var er ErrorResponse
	if err := json.NewDecoder(resp.Body).Decode(&er); err != nil {
		t.Fatalf("decode error body: %v", err)
	}
	if !strings.Contains(er.Error, "application/json") {
		t.Errorf("error %q should mention application/json", er.Error)
	}
}

// A proposition this agent cannot act on is a client error, not a fault. It used to
// answer 500, which sent an operator looking for a bug in the daemon when the daemon had
// correctly refused their request.
func TestSetStrength_UnknownProposition_Returns404WithErrorJSON(t *testing.T) {
	base, _, cleanup := newTestAgent(t)
	defer cleanup()
	resp := postJSON(t, base+"/ontology/strength", SetStrengthRequest{
		PropositionID: "P-nonexistent",
		Strength:      0.5,
	})
	defer resp.Body.Close()
	if resp.StatusCode != 404 {
		t.Errorf("unknown prop: got %d, want 404", resp.StatusCode)
	}
	if ct := resp.Header.Get("Content-Type"); !strings.HasPrefix(ct, "application/json") {
		t.Errorf("error Content-Type: got %q, want application/json", ct)
	}
	var er ErrorResponse
	if err := json.NewDecoder(resp.Body).Decode(&er); err != nil {
		t.Fatalf("decode error body: %v", err)
	}
	if er.Error == "" {
		t.Error("error body empty")
	}
}

// ── /peers (multi-agent coordination) ───────────────────────────

func TestPeers_AddListRemove(t *testing.T) {
	base, _, cleanup := newTestAgent(t)
	defer cleanup()

	// Initially empty.
	var list []PeerDTO
	getJSON(t, base+"/peers", &list)
	if len(list) != 0 {
		t.Errorf("initial /peers: got %d entries, want 0", len(list))
	}

	// Add one peer.
	resp := postJSON(t, base+"/peers", AddPeerRequest{URL: "http://node_1:8080", Note: "rpi-1"})
	if resp.StatusCode != 200 {
		t.Fatalf("POST /peers: %s", body(resp))
	}
	var added PeerDTO
	if err := json.NewDecoder(resp.Body).Decode(&added); err != nil {
		t.Fatalf("decode added: %v", err)
	}
	resp.Body.Close()
	if added.URL != "http://node_1:8080" {
		t.Errorf("added URL: got %q", added.URL)
	}
	if added.Trust != 0.5 {
		t.Errorf("added trust: got %.3f, want 0.5 default", added.Trust)
	}
	if added.Note != "rpi-1" {
		t.Errorf("added note: got %q", added.Note)
	}

	// List shows it.
	getJSON(t, base+"/peers", &list)
	if len(list) != 1 {
		t.Fatalf("after add, /peers: got %d, want 1", len(list))
	}

	// Re-adding the same URL is idempotent (same ID, no extra row).
	resp = postJSON(t, base+"/peers", AddPeerRequest{URL: "http://node_1:8080", Note: "different"})
	resp.Body.Close()
	getJSON(t, base+"/peers", &list)
	if len(list) != 1 {
		t.Errorf("after duplicate POST, /peers: got %d, want 1 (idempotent on URL)", len(list))
	}

	// Remove via DELETE.
	req, _ := http.NewRequest(http.MethodDelete, base+"/peers/"+added.ID, nil)
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatal(err)
	}
	if resp.StatusCode != 204 {
		t.Errorf("DELETE /peers/{id}: got %d, want 204 (%s)", resp.StatusCode, body(resp))
	}
	resp.Body.Close()

	getJSON(t, base+"/peers", &list)
	if len(list) != 0 {
		t.Errorf("after delete, /peers: got %d, want 0", len(list))
	}
}

func TestPeers_TrustSet(t *testing.T) {
	base, _, cleanup := newTestAgent(t)
	defer cleanup()
	resp := postJSON(t, base+"/peers", AddPeerRequest{URL: "http://node_X:8080"})
	if resp.StatusCode != 200 {
		t.Fatalf("add: %s", body(resp))
	}
	var added PeerDTO
	_ = json.NewDecoder(resp.Body).Decode(&added)
	resp.Body.Close()

	// Override trust.
	resp = postJSON(t, base+"/peers/"+added.ID+"/trust", SetTrustRequest{Value: 0.85})
	if resp.StatusCode != 204 {
		t.Fatalf("trust set: %s", body(resp))
	}
	resp.Body.Close()

	var list []PeerDTO
	getJSON(t, base+"/peers", &list)
	if len(list) != 1 {
		t.Fatalf("list len: %d", len(list))
	}
	if list[0].Trust != 0.85 {
		t.Errorf("trust after override: got %.3f, want 0.85", list[0].Trust)
	}
}

func TestPeers_AddMissingURL_Returns400(t *testing.T) {
	base, _, cleanup := newTestAgent(t)
	defer cleanup()
	resp := postJSON(t, base+"/peers", AddPeerRequest{URL: ""})
	defer resp.Body.Close()
	if resp.StatusCode != 400 {
		t.Errorf("empty URL: got %d, want 400 (%s)", resp.StatusCode, body(resp))
	}
	var er ErrorResponse
	if err := json.NewDecoder(resp.Body).Decode(&er); err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(strings.ToLower(er.Error), "url") {
		t.Errorf("error body should mention url: %q", er.Error)
	}
}

func TestPeers_DeleteUnknownReturns404(t *testing.T) {
	base, _, cleanup := newTestAgent(t)
	defer cleanup()
	req, _ := http.NewRequest(http.MethodDelete, base+"/peers/does-not-exist", nil)
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != 404 {
		t.Errorf("DELETE unknown: got %d, want 404", resp.StatusCode)
	}
}

// newTestState gives a fixture the state model a real daemon always attaches: cost is
// answered from the map, so an agent built without one cannot answer at all.
func newTestState(t *testing.T) *statemap.Map {
	t.Helper()
	// Mirrors the daemon's defaults: admission on, so a metric nobody declared still
	// becomes a property, and a low convergence count so a fixture reaches useful
	// confidence without thousands of samples.
	return statemap.New(statemap.Config{
		ConvergenceObservations: 100,
		AdmitUnknown:            true,
	}, statemap.NewJournal(0))
}

func TestIngestSample_RejectsMalformedSubject(t *testing.T) {
	base, _, cleanup := newTestAgent(t)
	defer cleanup()
	body := `{"metric_type":"cpu_utilization","value":0.1,"timestamp_unix":1,"event_id":"e","subject":"pod/x"}`
	resp, err := http.Post(base+"/ingest-sample", "application/json", strings.NewReader(body))
	if err != nil {
		t.Fatal(err)
	}
	resp.Body.Close()
	if resp.StatusCode != http.StatusBadRequest {
		t.Fatalf("status %d, want 400 for a subject containing '/'", resp.StatusCode)
	}
}

// The body names a source; it is ignored.
func TestIngestSample_CarriesSubjectUnitRangeSource(t *testing.T) {
	base, sm, cleanup := newTestAgent(t)
	defer cleanup()

	body := `{"node_id":"","metric_type":"queue_depth","value":7,"timestamp_unix":1000,
	          "event_id":"e1","subject":"pod:abc","unit":"items","range":[0,100],"source":"app:ingest"}` // a body field naming a source is ignored
	resp, err := http.Post(base+"/ingest-sample", "application/json", strings.NewReader(body))
	if err != nil {
		t.Fatal(err)
	}
	resp.Body.Close()
	if resp.StatusCode != http.StatusAccepted {
		t.Fatalf("status %d, want 202 (scoped samples are never routed)", resp.StatusCode)
	}
	p, ok := sm.State().Property("queue_depth@pod:abc")
	if !ok {
		t.Fatal("scoped property was not admitted under metric_type@subject")
	}
	if p.Subject != "pod:abc" || p.Unit != "items" || p.Range != [2]float64{0, 100} || p.Source != "http" {
		t.Errorf("admitted property %+v; want subject/unit/range stamped from the sample and source http (a caller cannot name itself after a member)", p)
	}
}

// TestIngestSample_RejectsAMetricTypeThatIsNotASegment: a property id is
// metric_type@subject, so an unscoped sample named "cpu_utilization@pod:a" would land
// on the scoped property's id with no conflict recorded.
func TestIngestSample_RejectsAMetricTypeThatIsNotASegment(t *testing.T) {
	base, _, cleanup := newTestAgent(t)
	defer cleanup()
	for _, mt := range []string{"cpu_utilization@pod:a", "a/b", "a b"} {
		body := `{"metric_type":"` + mt + `","value":0.5,"timestamp_unix":1000,"event_id":"e1","unit":"fraction","range":[0,1]}`
		resp, err := http.Post(base+"/ingest-sample", "application/json", strings.NewReader(body))
		if err != nil {
			t.Fatal(err)
		}
		resp.Body.Close()
		if resp.StatusCode != http.StatusBadRequest {
			t.Errorf("metric_type %q: status %d, want 400", mt, resp.StatusCode)
		}
	}
}

// TestIngestSample_EmptyRangeIs400: a range that cannot normalise anything is
// refused at the wire, as the map refuses it.
func TestIngestSample_EmptyRangeIs400(t *testing.T) {
	base, _, cleanup := newTestAgent(t)
	defer cleanup()
	body := `{"metric_type":"queue_depth","value":7,"timestamp_unix":1000,"event_id":"e1","subject":"pod:abc","unit":"items","range":[5,5]}`
	resp, err := http.Post(base+"/ingest-sample", "application/json", strings.NewReader(body))
	if err != nil {
		t.Fatal(err)
	}
	resp.Body.Close()
	if resp.StatusCode != http.StatusBadRequest {
		t.Errorf("empty range: status %d, want 400", resp.StatusCode)
	}
}

// TestIngestSample_PartOfIsANodeTypeOnAScopedSample: part_of names the node-level type
// a subject's quantity is summed into, so it must be a metric type and the sample must
// have a subject; anything else is refused at the wire.
func TestIngestSample_PartOfIsANodeTypeOnAScopedSample(t *testing.T) {
	base, _, cleanup := newTestAgent(t)
	defer cleanup()
	for _, c := range []struct {
		subject, partOf string
		want            int
	}{
		{"disk:sda", "system.io.out", http.StatusAccepted},
		{"", "system.io.out", http.StatusBadRequest},
		{"disk:sda", "system.io.out@disk:sdb", http.StatusBadRequest},
	} {
		body := `{"metric_type":"disk.io.writes","value":7,"timestamp_unix":1000,"event_id":"e-` + c.subject + c.partOf +
			`","subject":"` + c.subject + `","unit":"bytes/s","part_of":"` + c.partOf + `"}`
		resp, err := http.Post(base+"/ingest-sample", "application/json", strings.NewReader(body))
		if err != nil {
			t.Fatal(err)
		}
		resp.Body.Close()
		if resp.StatusCode != c.want {
			t.Errorf("subject %q part_of %q: status %d, want %d", c.subject, c.partOf, resp.StatusCode, c.want)
		}
	}
}

// TestIngestSample_ScopedReadingOfARoutedTypeIs202: a scoped reading of a routed
// metric type is recorded but never routed, and the 202 note says so — a regression
// to 204 would tell the producer its reading reached a construct.
func TestIngestSample_ScopedReadingOfARoutedTypeIs202(t *testing.T) {
	base, _, cleanup := newTestAgent(t)
	defer cleanup()
	body := `{"metric_type":"cpu_utilization","value":0.4,"timestamp_unix":1000,"event_id":"e1","subject":"pod:abc","unit":"fraction","range":[0,1]}`
	resp, err := http.Post(base+"/ingest-sample", "application/json", strings.NewReader(body))
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusAccepted {
		t.Fatalf("scoped routed type: status %d, want 202", resp.StatusCode)
	}
	var ack map[string]any
	if err := json.NewDecoder(resp.Body).Decode(&ack); err != nil {
		t.Fatal(err)
	}
	if ack["routed"] != false || !strings.Contains(ack["note"].(string), "scoped") {
		t.Errorf("202 body %v; want routed:false with a note about scoped readings", ack)
	}
}

func TestIngestSample_WithoutTimestampIsRecordedNow(t *testing.T) {
	base, sm, cleanup := newTestAgent(t)
	defer cleanup()

	resp := postJSON(t, base+"/ingest-sample", MetricSampleRequest{
		NodeID: "master", MetricType: "cpu_utilization", Value: 0.7, EventID: "ingest-no-ts",
	})
	if resp.StatusCode != 204 {
		t.Fatalf("POST /ingest-sample: %s", body(resp))
	}
	resp.Body.Close()

	p, ok := sm.State().Property("cpu_utilization")
	if !ok {
		t.Fatal("no property for cpu_utilization")
	}
	if p.LastObserved.Year() < 2025 || time.Since(p.LastObserved) > 2*time.Second {
		t.Errorf("LastObserved = %v, want about now", p.LastObserved)
	}
}

func TestIngestSample_OldReadingIsCountedNotRecorded(t *testing.T) {
	base, sm, cleanup := newTestAgent(t)
	defer cleanup()

	for i, ts := range []int64{time.Now().Unix(), 1700000000} {
		v := []float64{0.7, 0.1}[i]
		resp := postJSON(t, base+"/ingest-sample", MetricSampleRequest{
			NodeID: "master", MetricType: "cpu_utilization", Value: v,
			TimestampUnix: ts, EventID: fmt.Sprintf("old-reading-%d", i),
		})
		if resp.StatusCode != 204 {
			t.Fatalf("POST %d: %s", i, body(resp))
		}
		resp.Body.Close()
	}

	p, ok := sm.State().Property("cpu_utilization")
	if !ok || p.Value != 0.7 || p.NObservations != 1 {
		t.Errorf("cpu_utilization = %+v; want 0.7 from 1 observation", p)
	}
	// The test agent mounts the ingest routes only; /state is read through the
	// state routes over the same map.
	mux := http.NewServeMux()
	registerStateRoutes(mux, sm.State(), nil, nil, nil)
	srv := httptest.NewServer(mux)
	defer srv.Close()
	var view statemap.StateView
	if code := getState(t, srv.URL+"/state", &view); code != 200 {
		t.Fatalf("GET /state returned %d", code)
	}
	if got := view.Counts.ReadingsOutOfOrder; got != 1 {
		t.Errorf("counts.readings_out_of_order = %d; want 1", got)
	}
}

// TestIngestSample_TrailingDataIsRefused: the cap covers the whole body, so a small
// sample followed by more than 1 MiB of padding is 413, and a second value is 400.
func TestIngestSample_TrailingDataIsRefused(t *testing.T) {
	base, _, cleanup := newTestAgent(t)
	defer cleanup()

	sample := `{"node_id":"master","metric_type":"cpu_utilization","value":1}`
	for _, c := range []struct {
		name string
		body string
		want int
	}{
		{"padding past the cap", sample + strings.Repeat(" ", 1<<20+1), http.StatusRequestEntityTooLarge},
		{"a second value", sample + sample, http.StatusBadRequest},
	} {
		resp, err := http.Post(base+"/ingest-sample", "application/json", strings.NewReader(c.body))
		if err != nil {
			t.Fatal(err)
		}
		resp.Body.Close()
		if resp.StatusCode != c.want {
			t.Errorf("%s answered %d; want %d", c.name, resp.StatusCode, c.want)
		}
	}
}

// TestIngestSample_OversizedBodyIs413: a body over 1 MiB is refused with 413, and an
// ordinary one is still accepted.
func TestIngestSample_OversizedBodyIs413(t *testing.T) {
	base, _, cleanup := newTestAgent(t)
	defer cleanup()

	big := `{"node_id":"master","metric_type":"cpu_utilization","value":1,"labels":{"pad":"` +
		strings.Repeat("a", 1<<20) + `"}}`
	resp, err := http.Post(base+"/ingest-sample", "application/json", strings.NewReader(big))
	if err != nil {
		t.Fatal(err)
	}
	resp.Body.Close()
	if resp.StatusCode != http.StatusRequestEntityTooLarge {
		t.Errorf("oversized body answered %d; want 413", resp.StatusCode)
	}

	small := `{"node_id":"master","metric_type":"cpu_utilization","value":1,"labels":{"pad":"` +
		strings.Repeat("a", 1000) + `"}}`
	resp, err = http.Post(base+"/ingest-sample", "application/json", strings.NewReader(small))
	if err != nil {
		t.Fatal(err)
	}
	resp.Body.Close()
	if resp.StatusCode != 204 && resp.StatusCode != 202 {
		t.Errorf("small body answered %d; want 204 or 202", resp.StatusCode)
	}
}
