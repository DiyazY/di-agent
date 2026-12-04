package main

import (
	"bufio"
	"bytes"
	"encoding/json"
	"fmt"
	"io"
	"math"
	"regexp"
	"strconv"
	"strings"

	"github.com/DiyazY/di-agent/pkg/explain"
)

// The gate is the groundedness check of a tier 2 answer in the study's reward and
// metrics. The tier 2 reasoner has no validator of its own — its analysis is free
// text the decision model reads — so the gate applies the one di-agent has, the
// Explain layer's citation validator (explain.Validate), to the citations a tier 2
// answer carries, against the map rebuilt from the review moment's snapshot, and adds
// the rules that make a passing answer one that read the map and committed to a
// decision:
//
//   - grounded: at least one citation of a property or a relationship ("edge") that
//     states a number (explain.Citation.HasNumericClaim). The validator passes an
//     answer with no citations, and a citation that names an element and states
//     nothing about it can only be wrong about the element's existence, so neither
//     may earn the reward;
//   - required (GateOptions.Require; -require, -require-edge): each named property
//     must be cited with its value, each named relationship with at least one number.
//     The validator then checks the number, so a required element passes only when
//     the answer states what the map holds for it. A review task requires both ends of
//     the candidate (-candidate adds them), an Explain task the element it asks about
//     (gen/tier2_tasks.py writes them as gate_require);
//   - form (GateOptions.Task; -task): a review answer carries suggested_action ∈
//     {confirm, reject, defer} and no answer or value; an Explain answer carries a
//     value and no analysis, suggested_action or from. With no task named, an answer
//     with both forms' fields is refused, so the proposition rule always reads the
//     text the answer's form says it reads;
//   - decision (GateOptions.Candidate; -candidate, review only): an undirected confirm
//     names one of the candidate's ends as from; a directed confirm names its from or
//     nothing. The harness scores the decision of this answer, so the citations the
//     gate checked belong to the decision that is scored;
//   - tool use (GateOptions.Transcript; -transcript): every cited element, and every
//     number cited for it, appears in a tool response of the episode — the response
//     the gate itself obtains by replaying each call against the snapshot, so a
//     transcript cannot claim a response the tool did not give. A review rendering
//     shows both ends' values, so without this rule an answer copied from the prompt
//     would pass every other rule having called nothing;
//   - an event citation is refused: the validator only parses its timestamp and never
//     looks the event up, so it would be a citation that can never be wrong.
//
// Answers, one JSON object, optionally in a code fence:
//
//	review   {"analysis": "...", "suggested_action": "confirm|reject|defer",
//	          "from": "<end, for an undirected confirm>", "citations": [...]}
//	explain  {"answer": "...", "value": <the answer>, "citations": [...]}
//
// Citations are explain.Citation. The validator's proposition rule (an answer that
// names Pn must cite it) reads the analysis of a review answer and the answer text of
// an Explain one. Whether the action, the orientation or the value is right is not
// the gate's question: the harness scores that against the labels.
//
// Numbers the gate compares itself (a cited number against a tool response) match
// within max(1e-3, 1e-3·|x|), observation counts exactly; the validator's own
// comparison against the map stays explain.Epsilon, absolute, and both apply.
// Violations name the fault and, with GateOptions.Redact, never a value the map
// holds. They are for the harness and its logs and must never be shown to the model
// being trained or evaluated: a violation fed back can hand it the answer.

// GateResult is `labelgen gate`'s output.
type GateResult struct {
	Passed     bool     `json:"passed"`
	Violations []string `json:"violations"`
}

// The answer forms GateOptions.Task names.
const (
	TaskReview  = "review"
	TaskExplain = "explain"
)

// Requirement is an element an answer must cite with a number: a property (Kind
// "property", ID its id) or a relationship (Kind "edge", ID its label, From and To
// its ends, in either order).
type Requirement struct {
	Kind, ID, From, To string
}

// ParseEdgeRequirement reads -require-edge's "<from>|<to>|<label>".
func ParseEdgeRequirement(s string) (Requirement, error) {
	parts := strings.Split(s, "|")
	if len(parts) != 3 || parts[0] == "" || parts[1] == "" || parts[2] == "" {
		return Requirement{}, fmt.Errorf("edge requirement %q: want <from>|<to>|<label>", s)
	}
	return Requirement{Kind: "edge", From: parts[0], To: parts[1], ID: parts[2]}, nil
}

// GateOptions are the rules beyond the validator's that a caller turns on.
type GateOptions struct {
	// Task is the answer form required: TaskReview, TaskExplain, or "" to infer it.
	Task string
	// Candidate is the reviewed candidate's id (required for TaskReview): its ends are
	// required citations, and a confirm's from is checked against them.
	Candidate string
	// Require are further elements the answer must cite with a number.
	Require []Requirement
	// Transcript is the episode's tool calls; nil turns the tool-use rule off, and an
	// empty transcript is an episode that called nothing.
	Transcript []TranscriptEntry
	// Redact keeps every value the map holds out of the violations.
	Redact bool
}

// ReadTranscript reads a transcript written by `labelgen tools -transcript`: one
// TranscriptEntry per line, blank lines skipped. Args may also be the arguments
// object, as a request line carries it.
func ReadTranscript(r io.Reader) ([]TranscriptEntry, error) {
	sc := bufio.NewScanner(r)
	sc.Buffer(nil, 1<<26)
	out := []TranscriptEntry{}
	for n := 1; sc.Scan(); n++ {
		line := bytes.TrimSpace(sc.Bytes())
		if len(line) == 0 {
			continue
		}
		var raw struct {
			toolRequest
			Response *string `json:"response"`
		}
		if err := json.Unmarshal(line, &raw); err != nil {
			return nil, fmt.Errorf("transcript line %d: %w", n, err)
		}
		if raw.Tool == "" {
			return nil, fmt.Errorf(`transcript line %d names no "tool"`, n)
		}
		args, err := raw.rawArgs()
		if err != nil {
			return nil, fmt.Errorf("transcript line %d: %w", n, err)
		}
		out = append(out, TranscriptEntry{Tool: raw.Tool, Args: args, Registry: raw.Registry, Response: raw.Response})
	}
	return out, sc.Err()
}

// gateAnswer is the part of an answer the gate reads beyond explain.ParseResponse.
type gateAnswer struct {
	Analysis  *string          `json:"analysis"`
	Suggested *string          `json:"suggested_action"`
	From      *string          `json:"from"`
	Answer    *string          `json:"answer"`
	Value     *json.RawMessage `json:"value"`
}

// Gate checks one answer against a snapshot under the validator's rules and the
// grounded, form-inference and event rules only. GateWith turns on the others.
func Gate(s *SnapshotMap, answer string) GateResult {
	r, _ := GateWith(s, answer, GateOptions{}) // no option, no fault
	return r
}

// GateWith checks one answer against a snapshot under opts. An error is a fault in
// the call (an unknown task, a review task without its candidate, a candidate the
// snapshot does not have), not a failed answer.
func GateWith(s *SnapshotMap, answer string, opts GateOptions) (GateResult, error) {
	var violations []string
	add := func(format string, args ...any) { violations = append(violations, fmt.Sprintf(format, args...)) }

	switch opts.Task {
	case "", TaskReview, TaskExplain:
	default:
		return GateResult{}, fmt.Errorf("unknown task %q (want %s or %s)", opts.Task, TaskReview, TaskExplain)
	}
	if opts.Task == TaskReview && opts.Candidate == "" {
		return GateResult{}, fmt.Errorf("a review task names its candidate (-candidate)")
	}
	require := append([]Requirement(nil), opts.Require...)
	var cand *candidateEnds
	if opts.Candidate != "" {
		c, ok := s.candidate(opts.Candidate)
		if !ok {
			return GateResult{}, fmt.Errorf("the snapshot has no candidate %q", opts.Candidate)
		}
		cand = &c
		require = append(require, Requirement{Kind: "property", ID: c.from}, Requirement{Kind: "property", ID: c.to})
	}

	text := explain.StripJSONEnvelope(answer)
	resp, err := explain.ParseResponse(text)
	if err != nil {
		return result([]string{fmt.Sprintf("gate: the answer is not a JSON object: %v", err)}), nil
	}
	var ga gateAnswer
	_ = json.Unmarshal([]byte(text), &ga) // it decoded as a response, so it is an object
	reviewForm := ga.Analysis != nil || ga.Suggested != nil || ga.From != nil
	explainForm := ga.Answer != nil || ga.Value != nil

	task := opts.Task
	if task == "" {
		switch {
		case reviewForm && explainForm:
			add("gate: the answer has fields of both forms (analysis, suggested_action or from, and answer " +
				"or value); a review answer carries no answer or value, an Explain answer no analysis, " +
				"suggested_action or from")
		case reviewForm:
			task = TaskReview
		case explainForm:
			task = TaskExplain
		}
	}
	switch task {
	case TaskReview:
		if explainForm {
			add("gate: a review answer carries no answer or value field")
		}
		action := ""
		if ga.Suggested != nil {
			action = *ga.Suggested
		}
		switch action {
		case "confirm", "reject", "defer":
		case "":
			add("gate: a review answer names its decision: suggested_action is confirm, reject or defer")
		default:
			add("gate: suggested_action %q is not confirm, reject or defer", action)
		}
		from := ""
		if ga.From != nil {
			from = *ga.From
		}
		if action == "confirm" && cand != nil {
			switch {
			case cand.undirected && from != cand.from && from != cand.to:
				add("gate: an undirected confirm names the end it runs from: from is %q or %q", cand.from, cand.to)
			case !cand.undirected && from != "" && from != cand.from:
				add("gate: a directed confirm runs from %q; from names that end or is empty", cand.from)
			}
		}
		resp.Answer = ""
		if ga.Analysis != nil {
			resp.Answer = *ga.Analysis
		}
	case TaskExplain:
		if reviewForm {
			add("gate: an Explain answer carries no analysis, suggested_action or from field")
		}
		if ga.Value == nil || string(bytes.TrimSpace(*ga.Value)) == "null" {
			add("gate: an Explain answer gives its value")
		}
	}

	grounded := false
	for i, c := range resp.Citations {
		switch c.Kind {
		case "property", "edge":
			grounded = grounded || c.HasNumericClaim()
		case "event":
			add("gate: citations[%d] (kind=event, id=%s): the validator does not look events up, so an "+
				"event citation checks nothing; cite the property or relationship instead", i, c.ID)
		}
	}
	if !grounded {
		add("gate: no property or relationship citation states a number: an answer must cite at least " +
			"one property or edge it read with its value, strength, confidence or observation count, so " +
			"that something in it is checked against the map")
	}
	labels := s.labelCounts()
	for _, req := range require {
		if requirementMet(req, resp.Citations, labels) {
			continue
		}
		if req.Kind == "edge" {
			add("gate: the answer must cite the relationship from %s to %s carrying %s, with its ends and "+
				"at least one number (effective, established, ema_weight, confidence or n_observations)",
				req.From, req.To, req.ID)
		} else {
			add("gate: the answer must cite the property %s with its value", req.ID)
		}
	}
	if opts.Transcript != nil {
		violations = append(violations, checkTranscript(s, resp.Citations, opts.Transcript)...)
	}
	issues := explain.Validate(s, resp).Issues
	if opts.Redact {
		for i, v := range issues {
			issues[i] = redact(v)
		}
	}
	return result(append(violations, issues...)), nil
}

func result(violations []string) GateResult {
	if violations == nil {
		violations = []string{}
	}
	return GateResult{Passed: len(violations) == 0, Violations: violations}
}

// liveValue is a value the validator reports the map holding, in its issue texts.
var liveValue = regexp.MustCompile(`(≠ live|the map holds|≠ reported strength) -?[0-9]+(\.[0-9]+)?([eE][-+]?[0-9]+)?`)

// redact removes the values the map holds from a validator issue; the cited value,
// which the answer itself states, stays.
func redact(issue string) string { return liveValue.ReplaceAllString(issue, "$1 <redacted>") }

// candidateEnds is what the decision rule needs of the reviewed candidate.
type candidateEnds struct {
	from, to   string
	undirected bool
}

func (s *SnapshotMap) candidate(id string) (candidateEnds, bool) {
	for _, c := range s.candidates {
		if c.CandidateID == id {
			return candidateEnds{from: c.FromID, to: c.ToID, undirected: c.Undirected}, true
		}
	}
	return candidateEnds{}, false
}

// labelCounts counts the relationships carrying each label: a citation without ends
// names a relationship only when its label is carried by one.
func (s *SnapshotMap) labelCounts() map[string]int {
	out := map[string]int{}
	for _, r := range s.state.Relationships("", "") {
		out[r.Label]++
	}
	return out
}

func requirementMet(req Requirement, cites []explain.Citation, labels map[string]int) bool {
	for _, c := range cites {
		if c.Kind != req.Kind || c.ID != req.ID {
			continue
		}
		switch req.Kind {
		case "property":
			if c.Value != nil {
				return true
			}
		case "edge":
			ends := (c.From == req.From && c.To == req.To) || (c.From == req.To && c.To == req.From) ||
				(c.From == "" && c.To == "" && labels[req.ID] == 1)
			if ends && c.HasNumericClaim() {
				return true
			}
		}
	}
	return false
}

// --- tool use ------------------------------------------------------------------

// claim is one number a citation states, and the fields of a tool response that can
// show it.
type claim struct {
	value float64
	exact bool // an observation count
	keys  []string
}

func claimsOf(c explain.Citation) []claim {
	var out []claim
	// Every numeric field is a pointer: nil is not cited, anything else — a cited 0
	// included — is a claim a tool response must show.
	ptr := func(v *float64, keys ...string) {
		if v != nil {
			out = append(out, claim{value: *v, keys: keys})
		}
	}
	ptr(c.Value, "value")
	ptr(c.Confidence, "confidence")
	ptr(c.Established, "established")
	ptr(c.Effective, "effective", "PriorStrength")
	ptr(c.EMAWeight, "ema_weight", "recent")
	if c.NObservations != nil {
		out = append(out, claim{value: float64(*c.NObservations), exact: true, keys: []string{"n_observations"}})
	}
	ptr(c.Trust, "trust")
	return out
}

// idKeys are the fields of a tool response object that name an element of each kind.
var idKeys = map[string][]string{
	"property":    {"id", "property"},
	"edge":        {"proposition_id", "label"},
	"proposition": {"PropositionID", "proposition_id", "id"},
	"construct":   {"ConstructID", "id"},
	"peer":        {"id", "peer_id"},
}

// toolNumber matches a number in a tool response's text.
var toolNumber = regexp.MustCompile(`-?[0-9]+(\.[0-9]+)?([eE][-+]?[0-9]+)?`)

func near(cited, shown float64, exact bool) bool {
	if exact {
		return cited == shown
	}
	return math.Abs(cited-shown) <= math.Max(1e-3, 1e-3*math.Max(math.Abs(cited), math.Abs(shown)))
}

// evidence is what an episode's tool responses showed: every JSON object in them,
// and every string.
type evidence struct {
	objects []map[string]any
	texts   []string
}

func (ev *evidence) walk(v any) {
	switch x := v.(type) {
	case map[string]any:
		ev.objects = append(ev.objects, x)
		for _, y := range x {
			ev.walk(y)
		}
	case []any:
		for _, y := range x {
			ev.walk(y)
		}
	case string:
		ev.texts = append(ev.texts, x)
	}
}

// shows reports whether a response showed the citation: an object naming the element
// (and, for an edge cited by its ends, those ends) with every cited number in a field
// that carries it, or a text naming the element (and the cited ends) with every cited
// number in it — the property explanation a tool returns, for one.
func (ev *evidence) shows(c explain.Citation) bool {
	claims := claimsOf(c)
	for _, o := range ev.objects {
		named := false
		for _, k := range idKeys[c.Kind] {
			if s, ok := o[k].(string); ok && s == c.ID {
				named = true
			}
		}
		if !named || (c.Kind == "edge" && !objectEnds(o, c.From, c.To)) {
			continue
		}
		ok := true
		for _, cl := range claims {
			found := false
			for _, k := range cl.keys {
				if f, isNum := o[k].(float64); isNum && near(cl.value, f, cl.exact) {
					found = true
				}
			}
			ok = ok && found
		}
		if ok {
			return true
		}
	}
	for _, t := range ev.texts {
		if !strings.Contains(t, c.ID) || (c.From != "" && !strings.Contains(t, c.From)) ||
			(c.To != "" && !strings.Contains(t, c.To)) {
			continue
		}
		var nums []float64
		for _, m := range toolNumber.FindAllString(t, -1) {
			if f, err := strconv.ParseFloat(m, 64); err == nil {
				nums = append(nums, f)
			}
		}
		ok := true
		for _, cl := range claims {
			found := false
			for _, f := range nums {
				found = found || near(cl.value, f, cl.exact)
			}
			ok = ok && found
		}
		if ok {
			return true
		}
	}
	return false
}

func objectEnds(o map[string]any, from, to string) bool {
	f, _ := o["from"].(string)
	t, _ := o["to"].(string)
	match := func(a, b string) bool { return (from == "" || from == a) && (to == "" || to == b) }
	return match(f, t) || match(t, f)
}

// checkTranscript replays the episode's calls against the snapshot and checks that
// each citation was shown by one of the responses. A recorded response that differs
// from the replay is a violation: the transcript is not this snapshot's episode.
func checkTranscript(s *SnapshotMap, cites []explain.Citation, transcript []TranscriptEntry) []string {
	var violations []string
	ev := &evidence{}
	for i, e := range transcript {
		reg := e.Registry
		if reg == "" {
			reg = RegistryReview
		}
		content, err := s.Call(reg, e.Tool, e.Args)
		if err != nil {
			violations = append(violations, fmt.Sprintf("gate: transcript[%d]: %v", i, err))
			continue
		}
		if e.Response != nil && *e.Response != content {
			violations = append(violations, fmt.Sprintf("gate: transcript[%d] (%s): the recorded response is "+
				"not what the tool answers from this snapshot", i, e.Tool))
		}
		var v any
		if json.Unmarshal([]byte(content), &v) == nil {
			ev.walk(v)
		} else {
			ev.texts = append(ev.texts, content)
		}
	}
	for i, c := range cites {
		if c.Kind == "event" {
			continue // refused on its own
		}
		if !ev.shows(c) {
			violations = append(violations, fmt.Sprintf("gate: citations[%d] (kind=%s, id=%s): no tool response "+
				"in this episode shows it with the numbers cited; cite what the tools returned", i, c.Kind, c.ID))
		}
	}
	return violations
}
