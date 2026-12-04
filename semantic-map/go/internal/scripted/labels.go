package scripted

import (
	"fmt"
	"math"
	"sort"
	"strings"
)

// Label is the ground truth for an ordered pair of a scenario's properties, derived
// from the generator's coupling graph rather than from the expect block, which lists
// only what a test checks.
type Label string

const (
	// LabelComposition: To is the total of the metric From is a part of, as the
	// proposer would call it composition — a subject property summed into the node
	// property of the same metric name, lagged or not (a late total is still the
	// total of its parts, and the proposer's kind does not look at time). The
	// scripted collector states no part_of, so the name is the only thing that can
	// make a pair composition: a pod's cpu_utilization summed into node_cpu is
	// causal, not composition.
	LabelComposition Label = "composition"
	// LabelCausal: To is computed from From through any other generating link — a
	// sum into a node property of another name, a logistic, or a chain of couplings,
	// lagged or not.
	LabelCausal Label = "causal"
	// LabelConfounded: no generating path either way, but the two share a driver.
	LabelConfounded Label = "confounded"
	// LabelSpurious: no generating path and no shared driver.
	LabelSpurious Label = "spurious"
)

// Pair is an ordered pair of property names as the agent names them: a subject's
// property is <metric>@<subject>, a node property is its metric alone.
type Pair struct {
	From, To string
}

func (p Pair) String() string { return p.From + "->" + p.To }

// Labels labels every ordered pair of distinct properties the scenario emits, with
// precedence composition > causal > confounded > spurious. A hidden subject's
// properties are not emitted and get no labels, but they are drivers: a node
// property only a hidden subject drives is spurious against every emitted subject.
//
// The generating graph has an edge from each input of a coupling to the property it
// drives: every subject's property `of` into a node sum, and into a node logistic
// over a subject property; the node property `of` into a logistic over it; each of a
// coupled subject property's inputs into it (pod → pod: a hog's CPU into its victim's
// throttling). A property's drivers are the subject schedules it depends on through
// that graph — a scheduled subject property is its own driver; a coupled one has its
// inputs' drivers over the time its subject is present — and two schedules are one
// driver when they differ at most in amplitude and offset while both are present (see
// driverSegments). So a hog's CPU → its victim's throttling is causal, any chain
// through it (into a node property that reads the victim's) is causal, the victim's
// throttling and the node's CPU total are confounded (the hog drives both), and the
// reverse of a causal pair is spurious.
func Labels(s Scenario) map[Pair]Label {
	var props []string
	parents := map[string][]string{} // property → the properties its coupling reads
	composition := map[Pair]bool{}
	drivers := map[string][]driverSeg{}  // property → its drivers' schedule segments
	byMetric := map[string][]string{}    // subject metric → its properties, one per subject
	var coupled []string                 // coupled subject properties
	presence := map[string][]driverSeg{} // coupled subject property → its subject's stretches
	for _, sub := range s.Subjects {
		for _, name := range sortedKeys(sub.Properties) {
			id := name + "@" + sub.ID
			if !sub.Hidden {
				props = append(props, id) // a hidden subject drives, but is not emitted
			}
			byMetric[name] = append(byMetric[name], id)
			ps := sub.Properties[name]
			if ps.Coupled() {
				coupled = append(coupled, id)
				parents[id] = append([]string(nil), ps.Inputs...)
				presence[id] = presenceOf(sub)
				continue
			}
			drivers[id] = driverSegments(sub, ps, s.DurationSeconds)
		}
	}
	nodeNames := sortedKeys(s.Node)
	for _, name := range nodeNames {
		props = append(props, name)
		c := s.Node[name]
		switch c.Coupling {
		case "sum":
			parents[name] = byMetric[c.Of]
			for _, id := range byMetric[c.Of] {
				// The proposer's rule: metricOf(from) == to (part_of is never stated
				// here), whatever the delay, so the label agrees with the kind tier 0
				// settles the pair by.
				if c.Of == name {
					composition[Pair{id, name}] = true
				}
			}
		case "logistic":
			if _, isNode := s.Node[c.Of]; isNode {
				parents[name] = []string{c.Of}
			} else {
				parents[name] = byMetric[c.Of]
			}
		}
	}

	// Ancestors and drivers of coupled subject properties and node properties: the
	// graph is acyclic (Validate), and the walk does not rely on its depth.
	ancestors := map[string]map[string]bool{}
	var walk func(id string, seen map[string]bool) map[string]bool
	walk = func(id string, seen map[string]bool) map[string]bool {
		if a, ok := ancestors[id]; ok {
			return a
		}
		if seen[id] {
			return map[string]bool{} // a cycle Validate should have refused; stop
		}
		seen[id] = true
		a := map[string]bool{}
		d := drivers[id]
		for _, p := range parents[id] {
			a[p] = true
			for q := range walk(p, seen) {
				a[q] = true
			}
			d = append(d, drivers[p]...)
		}
		if win, ok := presence[id]; ok {
			d = within(d, win) // a coupled property is there only while its subject is
		}
		drivers[id] = d
		ancestors[id] = a
		return a
	}
	for _, id := range coupled {
		walk(id, map[string]bool{})
	}
	for _, name := range nodeNames {
		walk(name, map[string]bool{})
	}

	out := make(map[Pair]Label, len(props)*len(props))
	for _, a := range props {
		for _, b := range props {
			if a == b {
				continue
			}
			pair := Pair{a, b}
			switch {
			case composition[pair]:
				out[pair] = LabelComposition
			case ancestors[b][a]:
				out[pair] = LabelCausal
			case !ancestors[a][b] && intersects(drivers[a], drivers[b]):
				out[pair] = LabelConfounded
			default:
				// Including the reverse of a causal pair: a path one way is a
				// generating link, so the pair is not confounded, and it does not
				// run this way.
				out[pair] = LabelSpurious
			}
		}
	}
	return out
}

// driverSeg is one stretch of a subject schedule: its key and the seconds [from, to)
// over which the subject runs it.
type driverSeg struct {
	key      string
	from, to int
}

// driverSegments identifies a subject schedule up to amplitude and offset, stretch by
// stretch, so two schedules are one driver when they share a key over a time both are
// present (intersects).
//
// A periodic schedule — a sine or a burst with a period — is keyed by its pattern,
// period, burst window and phase: the second it started (arrival, or return) modulo
// the period. Two subjects on one wall-clock schedule — the same cron firing a job in
// each — share the key whenever each arrived, and share the driver over the time both
// run it: a pod that churns and an ever-present copy of its schedule share it while
// the pod is there. A schedule restarts at a return, so a returning subject has a
// second stretch, keyed by the return's phase.
//
// Anything else is keyed by its literal timing — pattern, period, burst window,
// arrival, departure and return — over the whole run: a ramp runs once from its
// arrival, and a constant that arrives late or departs is a step whose edges are the
// signal. A constant present from the start that never departs drives nothing — it
// is an offset — and has no segment.
//
// Segments are clipped to the run, [0, duration); a stretch wholly outside it is
// dropped. A duration of 0 leaves them open-ended.
func driverSegments(sub SubjectSpec, ps PropertySpec, duration int) []driverSeg {
	end := duration
	if end <= 0 {
		end = math.MaxInt
	}
	clip := func(seg driverSeg) []driverSeg {
		seg.from = max(seg.from, 0)
		seg.to = min(seg.to, end)
		if seg.from >= seg.to {
			return nil
		}
		return []driverSeg{seg}
	}
	if ps.Pattern == "constant" && sub.Arrive <= 0 && sub.Depart == nil {
		return nil
	}
	burst := "-"
	if ps.Pattern == "burst" {
		burst = fmt.Sprintf("%d+%d", ps.BurstStart, ps.BurstDuration)
	}
	period := 0
	if ps.Pattern != "constant" {
		period = ps.Period
	}
	head := ps.Pattern + "|" + fmt.Sprint(period) + "|" + burst
	if (ps.Pattern == "sine" || ps.Pattern == "burst") && ps.Period > 0 {
		phase := func(t int) string {
			return fmt.Sprintf("%s|phase=%d", head, ((t%ps.Period)+ps.Period)%ps.Period)
		}
		first := driverSeg{key: phase(sub.Arrive), from: sub.Arrive, to: math.MaxInt}
		if sub.Depart != nil {
			first.to = *sub.Depart
		}
		out := clip(first)
		if sub.Return != nil {
			out = append(out, clip(driverSeg{key: phase(*sub.Return), from: *sub.Return, to: math.MaxInt})...)
		}
		return out
	}
	opt := func(v *int) string {
		if v == nil {
			return "-"
		}
		return fmt.Sprint(*v)
	}
	key := strings.Join([]string{head, fmt.Sprint(sub.Arrive), opt(sub.Depart), opt(sub.Return)}, "|")
	return clip(driverSeg{key: key, from: 0, to: math.MaxInt})
}

// presenceOf is the stretches over which a subject is present, as driverSegs without
// a key: [arrive, depart) and, after a return, [return, ∞).
func presenceOf(sub SubjectSpec) []driverSeg {
	first := driverSeg{from: sub.Arrive, to: math.MaxInt}
	if sub.Depart != nil {
		first.to = *sub.Depart
	}
	out := []driverSeg{first}
	if sub.Return != nil {
		out = append(out, driverSeg{from: *sub.Return, to: math.MaxInt})
	}
	return out
}

// within clips each driver segment to each presence stretch, dropping what falls
// outside them all.
func within(segs, win []driverSeg) []driverSeg {
	var out []driverSeg
	for _, d := range segs {
		for _, w := range win {
			c := driverSeg{key: d.key, from: max(d.from, w.from), to: min(d.to, w.to)}
			if c.from < c.to {
				out = append(out, c)
			}
		}
	}
	return out
}

// intersects reports whether two driver sets share a schedule over a time both run it.
func intersects(a, b []driverSeg) bool {
	for _, x := range a {
		for _, y := range b {
			if x.key == y.key && x.from < y.to && y.from < x.to {
				return true
			}
		}
	}
	return false
}

func sortedKeys[V any](m map[string]V) []string {
	out := make([]string, 0, len(m))
	for k := range m {
		out = append(out, k)
	}
	sort.Strings(out)
	return out
}
