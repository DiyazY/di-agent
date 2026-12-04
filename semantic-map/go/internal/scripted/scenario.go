package scripted

import (
	"encoding/json"
	"fmt"
	"math"
	"os"
	"strings"

	"github.com/DiyazY/di-agent/pkg/types"
)

// Scenario is a synthetic system with known ground truth: subjects that arrive, run
// a schedule and leave, and a node model that derives unscoped properties from them
// through a small coupling catalogue. It is data, so a new test case is a new file.
type Scenario struct {
	Name string `json:"name"`
	// Family groups generated scenarios of one shape (linear, twin, lagged, ...) for
	// the label exporter; empty means the exporter names it by the file's directory.
	Family          string              `json:"family,omitempty"`
	Seed            int64               `json:"seed"`
	TickSeconds     int                 `json:"tick_seconds"`
	DurationSeconds int                 `json:"duration_seconds"`
	Noise           float64             `json:"noise"`
	Node            map[string]Coupling `json:"node"`
	Subjects        []SubjectSpec       `json:"subjects"`
	Expect          Expectations        `json:"expect"`
	// Generator is the generator's provenance (the parameters a scenario was drawn
	// with), kept so a file says how it was made. Nothing here reads it.
	Generator json.RawMessage `json:"generator,omitempty"`
}

// Coupling says how one node property follows the subjects.
//
//	sum:      base + gain·Σ over active subjects of their property `of`
//	logistic: σ(gain·(x − theta)/k) where x is the node property `of` (or, if `of`
//	          names a subject property, base + its sum)
//	none:     base — a node property nothing drives
//
// Gain is the sign and strength with which the input drives the node property:
// absent means +1, today's behaviour; −1 makes a sum fall as its subjects rise
// (free memory as pods use more) and a logistic fall as its input rises (headroom
// as memory fills). On a logistic its magnitude only rescales k. An explicit 0 is
// refused: it would make the coupling a constant while the truth table still calls
// its inputs drivers. The labels do not look at it: a path is causal whatever its
// sign. Ignored by none.
//
// DelaySeconds lags the coupling: the node property follows its input as it was
// that many seconds earlier, and before the scenario's first second the input is
// what was present then — nothing, unless a hidden subject arrived before the start.
// 0 is the input as it is now.
//
// Mechanism is the generator's tag for how the property is driven (total,
// free_idle, pod_obvious, pod_alternative, hidden_exact, hidden_other, undriven):
// ground-truth metadata for stratified evaluation (see Stratum). The simulation and
// the labels ignore it, and it must never reach a sample, the map, a rendering or a
// tool's output.
type Coupling struct {
	Coupling     string   `json:"coupling"`
	Base         float64  `json:"base"`
	Theta        float64  `json:"theta"`
	K            float64  `json:"k"`
	Of           string   `json:"of"`
	Gain         *float64 `json:"gain,omitempty"`
	DelaySeconds int      `json:"delay_seconds,omitempty"`
	Mechanism    string   `json:"mechanism,omitempty"`
}

// GainOrDefault is the coupling's gain: +1 when none is set.
func (c Coupling) GainOrDefault() float64 {
	if c.Gain == nil {
		return 1
	}
	return *c.Gain
}

// SubjectSpec is one subject's lifetime and schedule. Times are seconds from the
// scenario start; Depart nil means never; Return revives the same subject.
//
// Hidden marks load the node feels but no collector attributes — a host backup
// job's I/O, a noisy neighbour's steal, congestion on the path to a peer. A hidden
// subject is never emitted, so its properties are not the map's and get no labels,
// but it contributes to every sum over its properties and is a driver like any
// other: a node property it alone drives moves without any emitted cause. Only a
// hidden subject may arrive before the start (Arrive < 0): load that was already
// running, whose schedule's phase counts from then.
type SubjectSpec struct {
	ID         string                  `json:"id"`
	Hidden     bool                    `json:"hidden,omitempty"`
	Arrive     int                     `json:"arrive"`
	Depart     *int                    `json:"depart,omitempty"`
	Return     *int                    `json:"return,omitempty"`
	Properties map[string]PropertySpec `json:"properties"`
}

// PropertySpec is either a load schedule (Pattern) or a coupling to other subjects'
// properties (Coupling), never both.
//
// A schedule runs relative to the subject's arrival (or return):
//
//	constant: Value
//	ramp:     Min → Max over Period seconds, then Max
//	sine:     between Min and Max with Period seconds
//	burst:    Min, except Max during [BurstStart, BurstStart+BurstDuration), repeating
//	          every Period seconds when Period > 0
//
// A coupled property is computed from Inputs, each <metric>@<subject> naming another
// subject property (hidden subjects included, a coupled one too, but no cycle):
//
//	sum:      base + gain·Σ inputs
//	logistic: σ(gain·(base + Σ inputs − theta)/k)
//
// with Gain and DelaySeconds as on a node Coupling: an input absent at the second it
// is read (its subject not present, or before the start) contributes nothing. The
// property exists only while its own subject is present, and Range clips it as it
// clips a schedule. This is how one subject drives another — a CPU hog taking cycles
// a co-located victim needs, so the victim's cpu_contention_ratio rises (a logistic)
// and its cpu_utilization falls (a sum with a negative gain) with the hog's load: the
// labels call each input → the property causal (and every path through it).
// Subject properties are evaluated before node properties, so a node coupling may
// read a coupled subject property; a coupled property cannot read a node property.
//
// Mechanism is the generator's tag for the coupling (contention), ground truth like
// Coupling.Mechanism: ignored by the simulation and the labels, and it must never
// reach a sample, the map, a rendering or a tool's output.
type PropertySpec struct {
	Pattern       string      `json:"pattern"`
	Value         float64     `json:"value"`
	Min           float64     `json:"min"`
	Max           float64     `json:"max"`
	Period        int         `json:"period"`
	BurstStart    int         `json:"burst_start"`
	BurstDuration int         `json:"burst_duration"`
	Unit          string      `json:"unit"`
	Range         *[2]float64 `json:"range,omitempty"`

	Coupling     string   `json:"coupling,omitempty"`
	Inputs       []string `json:"inputs,omitempty"`
	Base         float64  `json:"base,omitempty"`
	Theta        float64  `json:"theta,omitempty"`
	K            float64  `json:"k,omitempty"`
	Gain         *float64 `json:"gain,omitempty"`
	DelaySeconds int      `json:"delay_seconds,omitempty"`
	Mechanism    string   `json:"mechanism,omitempty"`
}

// Coupled reports whether the property is computed from other subjects' properties.
func (p PropertySpec) Coupled() bool { return p.Coupling != "" }

// GainOrDefault is the coupled property's gain: +1 when none is set.
func (p PropertySpec) GainOrDefault() float64 {
	if p.Gain == nil {
		return 1
	}
	return *p.Gain
}

// splitRef splits <metric>@<subject>.
func splitRef(ref string) (metric, subject string, ok bool) {
	metric, subject, ok = strings.Cut(ref, "@")
	return metric, subject, ok && metric != "" && subject != ""
}

// Expectations are the assertions the runner checks against the scenario's truth.
type Expectations struct {
	AdmittedWithinTicks  int                      `json:"admitted_within_ticks"`
	StaleWithinSeconds   int                      `json:"stale_within_seconds"`
	RetiredWithinSeconds int                      `json:"retired_within_seconds"`
	Candidates           []ExpectedCandidate      `json:"candidates"`
	NoCandidatesFrom     []string                 `json:"no_candidates_from"`
	Counterfactuals      []ExpectedCounterfactual `json:"counterfactuals"`
}

type ExpectedCandidate struct {
	From          string `json:"from"`
	To            string `json:"to"`
	Sign          int    `json:"sign"`
	WithinSeconds int    `json:"within_seconds"`
	// ReproposedAfterReturn asserts the loop the lifecycle exists for: the subject
	// departs, the relationship retires with it, and when the subject returns the
	// pair is proposed again — the map does not remember structure a departed
	// subject has not re-earned. Requires the From subject to have a return time.
	ReproposedAfterReturn bool `json:"reproposed_after_return"`
}

// ExpectedCounterfactual compares the map's projection with the model's truth after
// applying Assume. Regime "linear" asserts |error| ≤ Tolerance; "saturated" asserts
// |error| ≥ MinError — the projection is expected to be wrong there — and that the
// standing slope caveat is present.
type ExpectedCounterfactual struct {
	Target    string             `json:"target"`
	Assume    map[string]float64 `json:"assume"`
	Regime    string             `json:"regime"`
	Tolerance float64            `json:"tolerance"`
	MinError  float64            `json:"min_error"`
}

var patterns = map[string]bool{"constant": true, "ramp": true, "sine": true, "burst": true}
var couplings = map[string]bool{"sum": true, "logistic": true, "none": true}
var subjectCouplings = map[string]bool{"sum": true, "logistic": true}

// LoadScenario reads and validates a scenario file.
func LoadScenario(path string) (*Scenario, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	var sc Scenario
	if err := json.Unmarshal(data, &sc); err != nil {
		return nil, fmt.Errorf("%s: %w", path, err)
	}
	if err := sc.Validate(); err != nil {
		return nil, fmt.Errorf("%s: %w", path, err)
	}
	return &sc, nil
}

// Validate checks the scenario is runnable.
func (s *Scenario) Validate() error {
	if s.Name == "" {
		return fmt.Errorf("scenario needs a name")
	}
	if s.TickSeconds <= 0 || s.DurationSeconds <= 0 {
		return fmt.Errorf("tick_seconds and duration_seconds must be positive")
	}
	for _, sub := range s.Subjects {
		if sub.ID == "" || !types.ValidSubject(sub.ID) {
			return fmt.Errorf("subject %q is not <kind>:<identity> over [A-Za-z0-9._:-]", sub.ID)
		}
		if len(sub.Properties) == 0 {
			return fmt.Errorf("subject %s has no properties", sub.ID)
		}
		for name, p := range sub.Properties {
			if !types.ValidMetricType(name) {
				return fmt.Errorf("subject %s property %q is not a metric type over [A-Za-z0-9._-]", sub.ID, name)
			}
			if p.Coupled() {
				if p.Pattern != "" {
					return fmt.Errorf("subject %s property %s: a property has a pattern or a coupling, not both", sub.ID, name)
				}
			} else if !patterns[p.Pattern] {
				return fmt.Errorf("subject %s property %s: unknown pattern %q", sub.ID, name, p.Pattern)
			}
			if p.Range != nil && p.Range[1] <= p.Range[0] {
				return fmt.Errorf("subject %s property %s: empty range", sub.ID, name)
			}
		}
		if sub.Arrive < 0 && !sub.Hidden {
			return fmt.Errorf("subject %s arrives before the start; only hidden load may", sub.ID)
		}
		if sub.Depart != nil && *sub.Depart <= sub.Arrive {
			return fmt.Errorf("subject %s departs before it arrives", sub.ID)
		}
		if sub.Return != nil && (sub.Depart == nil || *sub.Return <= *sub.Depart) {
			return fmt.Errorf("subject %s returns without departing first", sub.ID)
		}
	}
	if err := s.validateSubjectCouplings(); err != nil {
		return err
	}
	// What `of` may name: a subject property (for sum, and for logistic over a sum)
	// or a non-logistic node property (for logistic). A name that matches nothing
	// would make the coupling a constant and the truth table quietly wrong.
	subjectProps := map[string]bool{}
	for _, sub := range s.Subjects {
		for name := range sub.Properties {
			subjectProps[name] = true
		}
	}
	for name, c := range s.Node {
		if !types.ValidMetricType(name) {
			return fmt.Errorf("node property %q is not a metric type over [A-Za-z0-9._-]", name)
		}
		if !couplings[c.Coupling] {
			return fmt.Errorf("node %s: unknown coupling %q", name, c.Coupling)
		}
		if c.Coupling != "none" && c.Of == "" {
			return fmt.Errorf("node %s: coupling %s needs `of`", name, c.Coupling)
		}
		if c.DelaySeconds < 0 {
			return fmt.Errorf("node %s: delay_seconds must not be negative", name)
		}
		if c.Gain != nil && (*c.Gain == 0 || math.IsNaN(*c.Gain) || math.IsInf(*c.Gain, 0)) {
			return fmt.Errorf("node %s: gain must be a finite non-zero number (omit it for +1)", name)
		}
		if c.Coupling == "logistic" && c.K <= 0 {
			return fmt.Errorf("node %s: logistic needs k > 0", name)
		}
		switch c.Coupling {
		case "sum":
			if !subjectProps[c.Of] {
				return fmt.Errorf("node %s: `of` %q names no subject property", name, c.Of)
			}
		case "logistic":
			other, isNode := s.Node[c.Of]
			if !isNode && !subjectProps[c.Of] {
				return fmt.Errorf("node %s: `of` %q names no node or subject property", name, c.Of)
			}
			if isNode && other.Coupling == "logistic" {
				return fmt.Errorf("node %s: logistic over logistic node %q is not supported (its value depends on evaluation order)", name, c.Of)
			}
		}
	}
	for _, c := range s.Expect.Candidates {
		if !c.ReproposedAfterReturn {
			continue
		}
		var returns bool
		for _, sub := range s.Subjects {
			if strings.HasSuffix(c.From, "@"+sub.ID) && sub.Return != nil {
				returns = true
			}
		}
		if !returns {
			return fmt.Errorf("candidate %s->%s expects a re-proposal after return, but its subject never returns", c.From, c.To)
		}
	}
	for _, cf := range s.Expect.Counterfactuals {
		if _, isNode := s.Node[cf.Target]; !isNode {
			return fmt.Errorf("counterfactual target %q is not a node property", cf.Target)
		}
		switch cf.Regime {
		case "linear":
			if cf.Tolerance <= 0 {
				return fmt.Errorf("counterfactual on %s: regime linear needs tolerance > 0", cf.Target)
			}
		case "saturated":
			if cf.MinError <= 0 {
				return fmt.Errorf("counterfactual on %s: regime saturated needs min_error > 0, or the assertion passes vacuously", cf.Target)
			}
		default:
			return fmt.Errorf("counterfactual on %s: regime must be linear or saturated", cf.Target)
		}
		// An override key that names nothing is silently a no-op, and the "truth"
		// then equals the baseline.
		for key := range cf.Assume {
			prop, subject, ok := strings.Cut(key, "@")
			if !ok {
				return fmt.Errorf("counterfactual on %s: assume key %q must be <property>@<subject>", cf.Target, key)
			}
			var found bool
			for _, sub := range s.Subjects {
				if sub.ID == subject {
					_, found = sub.Properties[prop]
				}
			}
			if !found {
				return fmt.Errorf("counterfactual on %s: assume key %q names no subject property", cf.Target, key)
			}
		}
	}
	return nil
}

// validateSubjectCouplings checks every coupled subject property: a known coupling,
// inputs that name existing subject properties (each once, never itself), a finite
// non-zero gain, k > 0 on a logistic, no negative delay, and no cycle — a coupled
// property evaluated from itself would have no value.
func (s *Scenario) validateSubjectCouplings() error {
	props := map[string]PropertySpec{}
	for _, sub := range s.Subjects {
		for name, p := range sub.Properties {
			props[name+"@"+sub.ID] = p
		}
	}
	ids := sortedKeys(props)
	for _, id := range ids {
		p := props[id]
		if !p.Coupled() {
			continue
		}
		if !subjectCouplings[p.Coupling] {
			return fmt.Errorf("subject property %s: unknown coupling %q (sum or logistic)", id, p.Coupling)
		}
		if len(p.Inputs) == 0 {
			return fmt.Errorf("subject property %s: coupling %s needs inputs", id, p.Coupling)
		}
		seen := map[string]bool{}
		for _, in := range p.Inputs {
			if _, _, ok := splitRef(in); !ok {
				return fmt.Errorf("subject property %s: input %q must be <metric>@<subject>", id, in)
			}
			if _, ok := props[in]; !ok {
				return fmt.Errorf("subject property %s: input %q names no subject property", id, in)
			}
			if in == id {
				return fmt.Errorf("subject property %s reads itself", id)
			}
			if seen[in] {
				return fmt.Errorf("subject property %s: input %q listed twice", id, in)
			}
			seen[in] = true
		}
		if p.DelaySeconds < 0 {
			return fmt.Errorf("subject property %s: delay_seconds must not be negative", id)
		}
		if p.Gain != nil && (*p.Gain == 0 || math.IsNaN(*p.Gain) || math.IsInf(*p.Gain, 0)) {
			return fmt.Errorf("subject property %s: gain must be a finite non-zero number (omit it for +1)", id)
		}
		if p.Coupling == "logistic" && p.K <= 0 {
			return fmt.Errorf("subject property %s: logistic needs k > 0", id)
		}
	}
	// Cycles: depth-first over the inputs, grey while on the stack.
	const (
		white = iota
		grey
		black
	)
	colour := map[string]int{}
	var visit func(id string, path []string) error
	visit = func(id string, path []string) error {
		switch colour[id] {
		case grey:
			return fmt.Errorf("subject couplings form a cycle: %s", strings.Join(append(path, id), " -> "))
		case black:
			return nil
		}
		colour[id] = grey
		for _, in := range props[id].Inputs {
			if err := visit(in, append(path, id)); err != nil {
				return err
			}
		}
		colour[id] = black
		return nil
	}
	for _, id := range ids {
		if err := visit(id, nil); err != nil {
			return err
		}
	}
	return nil
}
