package scripted

import "strings"

// Stratum names the kind of case a labelled pair is, for evaluation reported per
// stratum: derived from the generator's mechanism tags of the pair's ends
// (Coupling.Mechanism) and its label, never shown to a reviewer.
type Stratum string

const (
	// StratumPodPod: both ends are subject properties. Subject→subject causation
	// (a client driving its server) is not modelled, so such a pair is confounded
	// (one schedule) or spurious, never causal.
	StratumPodPod Stratum = "pod_pod"
	// StratumComposition: the pair is composition (a pod's metric and the node total
	// of the same name), which tier 0 settles.
	StratumComposition Stratum = "composition"
	// StratumIdentity: a pod's metric and the node's free/idle property of that
	// metric (cpu_idle_ratio, memory_available_ratio: base − Σ). An accounting
	// identity, labelled causal pod → node as the proposer, which calls composition
	// only on identical names, leaves it.
	StratumIdentity Stratum = "identity"
	// StratumHiddenExact: an end is driven by hidden load and the pair is confounded
	// — the hidden load runs the other end's schedule, period and phase.
	StratumHiddenExact Stratum = "hidden_exact"
	// StratumHiddenOther: an end is driven by hidden load on a schedule of its own.
	StratumHiddenOther Stratum = "hidden_other"
	// StratumAlternativeDriver: an end is a derived property driven by a pod channel
	// other than its usual one (memory pressure from block I/O).
	StratumAlternativeDriver Stratum = "alternative_driver"
	// StratumSharedDriver: confounded through a shared schedule among pods (a
	// request-driven pod's two resources, pods on one cron) — no hidden load.
	StratumSharedDriver Stratum = "shared_driver"
	// StratumPlain: everything else — the names usually decide it.
	StratumPlain Stratum = "plain"
)

// Strata lists every stratum, in the precedence StratumOf applies.
var Strata = []Stratum{StratumPodPod, StratumComposition, StratumIdentity, StratumHiddenExact,
	StratumHiddenOther, StratumAlternativeDriver, StratumSharedDriver, StratumPlain}

// Mechanism tags (Coupling.Mechanism) the strata read.
const (
	MechanismFreeIdle       = "free_idle"
	MechanismPodAlternative = "pod_alternative"
	MechanismHiddenExact    = "hidden_exact"
	MechanismHiddenOther    = "hidden_other"
)

// labelRank orders labels as the candidate label takes them: composition > causal >
// confounded > spurious.
var labelRank = map[Label]int{LabelComposition: 3, LabelCausal: 2, LabelConfounded: 1, LabelSpurious: 0}

// StratumOf is the stratum of a candidate between from and to. label is the truth
// for from → to; for an undirected candidate reverse is the truth for to → from and
// the higher of the two is the candidate's label. The first rule that holds decides:
//
//  1. pod_pod: both ends are subject properties;
//  2. composition: the candidate's label is composition;
//  3. identity: one end is a subject property, the other the node's free/idle
//     property (a sum with negative gain) of that subject's metric;
//  4. hidden_exact / hidden_other: an end's mechanism is hidden_exact or
//     hidden_other — hidden_exact when the candidate is confounded (the hidden load
//     shares the other end's schedule), hidden_other otherwise;
//  5. alternative_driver: an end's mechanism is pod_alternative;
//  6. shared_driver: the candidate is confounded;
//  7. plain.
//
// A scenario without mechanism tags (hand-written) skips rules 4 and 5.
func StratumOf(s Scenario, from, to string, label, reverse Label, undirected bool) Stratum {
	cand := label
	if undirected && labelRank[reverse] > labelRank[label] {
		cand = reverse
	}
	subj := func(id string) (metric string, ok bool) {
		m, _, ok := strings.Cut(id, "@")
		return m, ok
	}
	fm, fSubj := subj(from)
	tm, tSubj := subj(to)
	switch {
	case fSubj && tSubj:
		return StratumPodPod
	case cand == LabelComposition:
		return StratumComposition
	}
	freeOf := func(node, metric string) bool {
		c, ok := s.Node[node]
		return ok && c.Coupling == "sum" && c.GainOrDefault() < 0 && c.Of == metric
	}
	if (fSubj && freeOf(to, fm)) || (tSubj && freeOf(from, tm)) {
		return StratumIdentity
	}
	mech := func(id string) string {
		if c, ok := s.Node[id]; ok {
			return c.Mechanism
		}
		return ""
	}
	fMech, tMech := mech(from), mech(to)
	hidden := func(m string) bool { return m == MechanismHiddenExact || m == MechanismHiddenOther }
	switch {
	case hidden(fMech) || hidden(tMech):
		if cand == LabelConfounded {
			return StratumHiddenExact
		}
		return StratumHiddenOther
	case fMech == MechanismPodAlternative || tMech == MechanismPodAlternative:
		return StratumAlternativeDriver
	case cand == LabelConfounded:
		return StratumSharedDriver
	}
	return StratumPlain
}
