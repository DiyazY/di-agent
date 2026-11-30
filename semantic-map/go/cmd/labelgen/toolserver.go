package main

import (
	"bufio"
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"slices"
	"time"

	"github.com/DiyazY/di-agent/pkg/autonomy"
	"github.com/DiyazY/di-agent/pkg/contracts"
	"github.com/DiyazY/di-agent/pkg/explain"
	"github.com/DiyazY/di-agent/pkg/peers"
	"github.com/DiyazY/di-agent/pkg/semmap"
	"github.com/DiyazY/di-agent/pkg/statemap"
	"github.com/DiyazY/di-agent/pkg/types"
)

// The tool server answers a reasoning model's tool calls from a snapshot, as the
// daemon's tools would have answered them at that review moment. It does not
// reimplement the tools: it rebuilds the map the tools read (statemap.Replica, under
// a semmap facade for the projections the Explain tools read) and calls the tools
// themselves — autonomy's registry for the review loop, explain.Dispatch for the
// Explain layer — so a replayed answer is the live answer, byte for byte
// (TestToolServerMatchesLiveTools).
//
// Two registries, since both have a get_state and the two differ:
//
//	review   get_property, get_state, get_candidates (autonomy.DefaultTools): what the
//	         tier 2 reasoning model is given
//	explain  get_edges, get_peers, get_state, explain_property, get_graph: the Explain
//	         registry, less three tools a snapshot cannot serve (notServed)
//
// Everything is read-only: SnapshotMap refuses every review action, and nothing
// here writes to the replica.

// The tool registries a snapshot serves.
const (
	RegistryReview  = "review"
	RegistryExplain = "explain"
)

// notServed are the Explain tools a snapshot does not answer, and why. A call to one
// gets an error object naming the reason: the one place a replay differs from a live
// daemon, and the reason the replayed Explain schemas leave them out.
var notServed = map[string]string{
	"get_cost": "it records a decision in the journal (it is not read-only) and its answer " +
		"carries an id numbered from the journal's sequence, which a snapshot does not reproduce",
	"get_recommend": "it queries peers over the network and, when there are any, falls back on get_cost",
	"get_history": "it reads the journal, whose event order and the revisions it stamps follow map " +
		"iteration in the state model, so its answer differs between runs of one scenario and a " +
		"deterministic snapshot cannot reproduce it",
}

// SnapshotMap is one review moment, rebuilt read-only from its snapshot. It is both
// the autonomy.Map the review tools read and the explain.SemanticMapReader the
// Explain tools and the validator read. The snapshot's study metadata (family,
// scenario, seed, ids, times) is not kept, so no tool can return it.
type SnapshotMap struct {
	state      *statemap.Map
	sem        *semmap.SemanticMap
	candidates []*types.CandidateEdge
}

var (
	_ autonomy.Map              = (*SnapshotMap)(nil)
	_ explain.SemanticMapReader = (*SnapshotMap)(nil)
)

// errReadOnly answers every review action on a snapshot.
var errReadOnly = errors.New("a snapshot is read-only: review actions are not applied to it")

// snapshotFile is the part of a Snapshot the tools read. The metadata fields, and the
// state's discovery and autonomy blocks, are not decoded.
type snapshotFile struct {
	State         *statemap.StateView     `json:"state"`
	Relationships []statemap.Relationship `json:"relationships"`
	Explanations  map[string]string       `json:"explanations"`
	Candidates    []*types.CandidateEdge  `json:"candidates"`
	Ontology      *SnapshotOntology       `json:"ontology"`
}

// LoadSnapshot reads a snapshot file written by labelgen export.
func LoadSnapshot(path string) (*SnapshotMap, error) {
	b, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	s, err := ParseSnapshot(b)
	if err != nil {
		return nil, fmt.Errorf("%s: %w", path, err)
	}
	return s, nil
}

// ParseSnapshot rebuilds the map a snapshot records. The replica's own Explain text
// for every property must equal the one the snapshot recorded, which checks that the
// replica is the map the live tools read rather than an approximation of it.
func ParseSnapshot(b []byte) (*SnapshotMap, error) {
	var f snapshotFile
	if err := json.Unmarshal(b, &f); err != nil {
		return nil, fmt.Errorf("decoding snapshot: %w", err)
	}
	if f.State == nil || f.Relationships == nil || f.Explanations == nil {
		return nil, errors.New("not a labelgen snapshot: state, relationships or explanations missing")
	}
	if f.Ontology == nil {
		return nil, errors.New("snapshot has no ontology: it predates the tool server; export it again")
	}
	st, err := statemap.Replica(*f.State, f.Relationships)
	if err != nil {
		return nil, err
	}
	for _, p := range f.State.Properties {
		text, err := st.Explain(p.ID)
		if err != nil {
			return nil, err
		}
		if want, ok := f.Explanations[p.ID]; !ok || text != want {
			return nil, fmt.Errorf("the rebuilt map explains %s differently from the snapshot: "+
				"the snapshot and this labelgen disagree on the map's format", p.ID)
		}
	}
	ont := &snapshotOntology{constructs: f.Ontology.Constructs, propositions: f.Ontology.Propositions}
	sem := semmap.NewWithPeers(ont, nil, nil, nil, peers.NewRegistry(), nil)
	sem.AttachState(st)
	cands := f.Candidates
	if cands == nil {
		cands = []*types.CandidateEdge{}
	}
	return &SnapshotMap{state: st, sem: sem, candidates: cands}, nil
}

// copyCandidate copies a candidate so a caller cannot change the snapshot's.
func copyCandidate(c *types.CandidateEdge) *types.CandidateEdge {
	out := *c
	out.Caveats = slices.Clone(c.Caveats)
	if c.Review != nil {
		rv := *c.Review
		out.Review = &rv
	}
	return &out
}

// State is the replica the tools read.
func (s *SnapshotMap) State() *statemap.Map { return s.state }

// CandidateHistory is the proposer's history at the review moment, by candidate id.
func (s *SnapshotMap) CandidateHistory() ([]*types.CandidateEdge, error) {
	out := make([]*types.CandidateEdge, 0, len(s.candidates))
	for _, c := range s.candidates {
		out = append(out, copyCandidate(c))
	}
	return out, nil
}

// PendingCandidates is the history's pending candidates.
func (s *SnapshotMap) PendingCandidates() ([]*types.CandidateEdge, error) {
	var out []*types.CandidateEdge
	for _, c := range s.candidates {
		if c.Status == types.Pending {
			out = append(out, copyCandidate(c))
		}
	}
	return out, nil
}

func (*SnapshotMap) ConfirmCandidate(string, string, types.CandidateReview) error { return errReadOnly }
func (*SnapshotMap) RejectCandidate(string, types.CandidateReview) error          { return errReadOnly }
func (*SnapshotMap) DeferCandidate(string, types.CandidateReview) error           { return errReadOnly }
func (*SnapshotMap) AnnotateCandidate(string, types.CandidateReview) error        { return errReadOnly }

// The Explain reader: the graph surfaces are semmap's own projections of the replica.

func (s *SnapshotMap) AllEdges() ([]*types.EdgeDescriptor, error) { return s.sem.AllEdges() }
func (s *SnapshotMap) EdgesByPair(from, to string) ([]*types.EdgeDescriptor, error) {
	return s.sem.EdgesByPair(from, to)
}
func (s *SnapshotMap) Constructs() ([]*types.Construct, error)     { return s.sem.Constructs() }
func (s *SnapshotMap) Propositions() ([]*types.Proposition, error) { return s.sem.Propositions() }
func (s *SnapshotMap) Peers() *peers.Registry                      { return s.sem.Peers() }

func (*SnapshotMap) History(time.Time) ([]*types.OntologyEvent, error) {
	return nil, notServedError("get_history")
}
func (*SnapshotMap) CostOfAction(string, string) (*types.ActionCost, error) {
	return nil, notServedError("get_cost")
}
func (*SnapshotMap) RecommendPeer(*types.OffloadContext) (*types.PeerRecommendation, error) {
	return nil, notServedError("get_recommend")
}

func notServedError(tool string) error {
	return fmt.Errorf("%s is not served from a snapshot: %s", tool, notServed[tool])
}

// Call answers one tool call from the named registry: rawArgs is the arguments text
// as the model emitted it, and the result is what the live loop would put in the
// tool message. A tool the registry does not have is answered as the live loop
// answers a made-up name.
func (s *SnapshotMap) Call(registry, tool, rawArgs string) (string, error) {
	switch registry {
	case RegistryReview:
		var t autonomy.Tool
		if slices.Contains(autonomy.DefaultTools, tool) {
			var err error
			if t, err = autonomy.NewTool(tool, s); err != nil {
				return "", err
			}
		}
		content, _ := autonomy.CallTool(t, tool, rawArgs)
		return content, nil
	case RegistryExplain:
		if _, ok := notServed[tool]; ok {
			b, _ := json.Marshal(map[string]string{"error": notServedError(tool).Error()})
			return string(b), nil
		}
		content, _ := explain.CallTool(s, tool, rawArgs)
		return content, nil
	default:
		return "", fmt.Errorf("no tool registry %q (have %s, %s)", registry, RegistryReview, RegistryExplain)
	}
}

// ToolSchemas are the tools a replayed model is offered, in the OpenAI function-tool
// form both loops send: the review tools as autonomy's reasoner lists them, and the
// Explain registry less the tools a snapshot does not serve.
func ToolSchemas(registry string) ([]any, error) {
	var out []any
	switch registry {
	case RegistryReview:
		for _, name := range autonomy.DefaultTools {
			t, err := autonomy.NewTool(name, nil)
			if err != nil {
				return nil, err
			}
			out = append(out, map[string]any{"type": "function", "function": map[string]any{
				"name": t.Name(), "description": t.Description(), "parameters": t.Parameters(),
			}})
		}
	case RegistryExplain:
		for _, t := range explain.Schemas() {
			if _, ok := notServed[t.Name]; ok {
				continue
			}
			out = append(out, map[string]any{"type": "function", "function": t})
		}
	default:
		return nil, fmt.Errorf("no tool registry %q (have %s, %s)", registry, RegistryReview, RegistryExplain)
	}
	return out, nil
}

// toolRequest is one line of `labelgen tools` input. Args is the arguments object,
// or the arguments text as a JSON string (the form an OpenAI tool call carries).
type toolRequest struct {
	Tool     string          `json:"tool"`
	Args     json.RawMessage `json:"args"`
	Registry string          `json:"registry"`
}

// rawArgs is the arguments text of a request: the object as written, or the string's
// content when args is the arguments text; "" when there are none.
func (req toolRequest) rawArgs() (string, error) {
	a := bytes.TrimSpace(req.Args)
	if len(a) == 0 || bytes.Equal(a, []byte("null")) {
		return "", nil
	}
	if a[0] == '"' {
		var raw string
		if err := json.Unmarshal(a, &raw); err != nil {
			return "", err
		}
		return raw, nil
	}
	return string(a), nil
}

// TranscriptEntry is one line of an episode's transcript: a tool call as it was
// answered. `labelgen tools -transcript` writes one per answered request, and
// `labelgen gate -transcript` reads them back. Args is the arguments text as the
// model emitted it; Registry the registry that answered.
type TranscriptEntry struct {
	Tool     string  `json:"tool"`
	Args     string  `json:"args"`
	Registry string  `json:"registry"`
	Response *string `json:"response,omitempty"`
}

// serveTools answers one request per input line with one line on w: the tool
// message content, or {"error": ...} for a line that is not a request. Blank lines
// are skipped. When transcript is not nil, every answered request is also written to
// it as a TranscriptEntry, response included: the episode's transcript.
func serveTools(s *SnapshotMap, defaultRegistry string, r io.Reader, w, transcript io.Writer) error {
	sc := bufio.NewScanner(r)
	sc.Buffer(nil, 1<<26)
	bw := bufio.NewWriter(w)
	reply := func(line string) error {
		if _, err := bw.WriteString(line + "\n"); err != nil {
			return err
		}
		return bw.Flush() // a caller waits for each answer before sending the next call
	}
	fail := func(err error) error {
		b, _ := json.Marshal(map[string]string{"error": "labelgen tools: " + err.Error()})
		return reply(string(b))
	}
	for sc.Scan() {
		line := bytes.TrimSpace(sc.Bytes())
		if len(line) == 0 {
			continue
		}
		var req toolRequest
		if err := json.Unmarshal(line, &req); err != nil {
			if err := fail(fmt.Errorf("request is not a JSON object: %w", err)); err != nil {
				return err
			}
			continue
		}
		if req.Tool == "" {
			if err := fail(errors.New(`request names no "tool"`)); err != nil {
				return err
			}
			continue
		}
		raw, err := req.rawArgs()
		if err != nil {
			if err := fail(err); err != nil {
				return err
			}
			continue
		}
		registry := req.Registry
		if registry == "" {
			registry = defaultRegistry
		}
		content, err := s.Call(registry, req.Tool, raw)
		if err != nil {
			if err := fail(err); err != nil {
				return err
			}
			continue
		}
		if transcript != nil {
			b, err := json.Marshal(TranscriptEntry{Tool: req.Tool, Args: raw, Registry: registry, Response: &content})
			if err != nil {
				return err
			}
			if _, err := transcript.Write(append(b, '\n')); err != nil {
				return err
			}
		}
		if err := reply(content); err != nil {
			return err
		}
	}
	return sc.Err()
}

// snapshotOntology is the snapshot's vocabulary as an OntologyContract: what semmap
// reads for Constructs and Propositions. It extends nothing.
type snapshotOntology struct {
	constructs   []*types.Construct
	propositions []*types.Proposition
}

var _ contracts.OntologyContract = (*snapshotOntology)(nil)

// Constructs and Propositions return copies, as the live ontology does: semmap
// overlays the strengths in force onto the propositions it is handed.
func (o *snapshotOntology) Constructs() ([]*types.Construct, error) {
	out := make([]*types.Construct, len(o.constructs))
	for i, c := range o.constructs {
		cp := *c
		out[i] = &cp
	}
	return out, nil
}

func (o *snapshotOntology) Propositions() ([]*types.Proposition, error) {
	out := make([]*types.Proposition, len(o.propositions))
	for i, p := range o.propositions {
		cp := *p
		cp.EvidenceSources = slices.Clone(p.EvidenceSources)
		out[i] = &cp
	}
	return out, nil
}

func (o *snapshotOntology) Relationships(constructID string) ([]*types.Proposition, error) {
	all, _ := o.Propositions()
	var out []*types.Proposition
	for _, p := range all {
		if p.FromConstruct == constructID || p.ToConstruct == constructID {
			out = append(out, p)
		}
	}
	return out, nil
}

func (*snapshotOntology) ValidateProposition(string, string, types.Direction) (*types.ValidationResult, error) {
	return nil, contracts.ErrNotImplemented
}
func (*snapshotOntology) AddValidatedProposition(*types.Proposition) error {
	return contracts.ErrNotImplemented
}
func (*snapshotOntology) AddConstruct(*types.Construct) error { return contracts.ErrNotImplemented }
