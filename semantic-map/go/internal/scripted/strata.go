package scripted

import "strings"

// Stratum names the kind of case a labelled pair is, for evaluation reported per
// stratum: derived from the generator's mechanism tags of the pair's ends
// (Coupling.Mechanism) and its label, never shown to a reviewer.
type Stratum string

const (
	// StratumPodPodCausal: both ends are subject properties and the pair is causal —
	// one subject's property drives the other's through a subject coupling (a CPU hog
	// raising a co-located victim's throttling), directly or along a chain.
	StratumPodPodCausal Stratum = "pod_pod_causal"
	// StratumPodPod: both ends are subject properties and the pair is not causal:
	// confounded (one schedule, or a hog driving the victim and the hog's own second
	// resource) or spurious (independent pods, the reverse of contention, decoy pods
	// that look like contention but are not co-located).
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
var Strata = []Stratum{StratumPodPodCausal, StratumPodPod, StratumComposition, StratumIdentity, StratumHiddenExact,
	StratumHiddenOther, StratumAlternativeDriver, StratumSharedDriver, StratumPlain}

// Mechanism tags (Coupling.Mechanism) the strata read.
const (
	MechanismFreeIdle       = "free_idle"
	MechanismPodAlternative = "pod_alternative"
	MechanismHiddenExact    = "hidden_exact"
	MechanismHiddenOther    = "hidden_other"
	// MechanismContention tags a coupled subject property (PropertySpec.Mechanism):
	// a victim's throttling driven by a co-located hog's CPU. No stratum reads it;
	// the pod_pod / pod_pod_causal split follows the label.
	MechanismContention = "contention"
)

// labelRank orders labels as the candidate label takes them: composition > causal >
// confounded > spurious.
var labelRank = map[Label]int{LabelComposition: 3, LabelCausal: 2, LabelConfounded: 1, LabelSpurious: 0}

// StratumOf is the stratum of a candidate between from and to. label is the truth
// for from → to; for an undirected candidate reverse is the truth for to → from and
// the higher of the two is the candidate's label. The first rule that holds decides:
//
//  1. pod_pod_causal / pod_pod: both ends are subject properties — pod_pod_causal
//     when the candidate is causal, pod_pod otherwise;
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
	case fSubj && tSubj && cand == LabelCausal:
		return StratumPodPodCausal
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

// H1Stratum is a candidate's structural stratum: a function of its two property ids
// alone — the kinds of its ends and whether their metrics measure one resource — so it
// is label-blind, mechanism-blind, and the same for a simulated and a real candidate.
// It selects and reports the H1 population; Stratum, which reads the label and the
// generator's mechanism tags, stays a descriptive breakdown. The Python port is
// ladder-study/realset/labels.py (h1_stratum, metric_resource); the shared table
// testdata/h1_strata.json holds both to one answer.
type H1Stratum string

const (
	// H1PodPodSame: both ends are workload properties of one resource.
	H1PodPodSame H1Stratum = "pod_pod_same"
	// H1PodPodCross: both ends are workload properties, of two resources.
	H1PodPodCross H1Stratum = "pod_pod_cross"
	// H1PodNodeSame: a workload property and a node-side property of one resource.
	H1PodNodeSame H1Stratum = "pod_node_same"
	// H1PodNodeCross: a workload property and a node-side property of two resources.
	H1PodNodeCross H1Stratum = "pod_node_cross"
	// H1NodeNode: both ends are node-side properties.
	H1NodeNode H1Stratum = "node_node"
	// H1Identity: a workload's usage of a resource and the node's free/idle property
	// of that resource (cpu_utilization@pod and cpu_idle_ratio, memory_utilization@pod
	// and memory_available_ratio or system.ram.free): an accounting identity.
	H1Identity H1Stratum = "identity"
	// H1Other: an end of a subject kind that is neither a workload nor a device.
	H1Other H1Stratum = "other"
)

// H1Strata lists every structural stratum.
var H1Strata = []H1Stratum{H1PodPodSame, H1PodPodCross, H1PodNodeSame, H1PodNodeCross, H1NodeNode, H1Identity, H1Other}

// Resources a metric name can measure (MetricResource).
const (
	ResourceCPU     = "cpu"
	ResourceMemory  = "memory"
	ResourceIO      = "io"
	ResourceNetwork = "network"
	ResourceOther   = "other"
)

// resourcePrefixes maps metric-name prefixes to resources, checked in order after the
// iowait rule: the map's own MetricTypes (cpu_*, memory_*, block_io_*, io_*,
// network_*), the simulator's free/idle names (cpu_idle_ratio, memory_available_ratio)
// and Netdata's chart contexts as the netdata collector names them
// (<context>.<dimension>: system.cpu.*, cpu.cpu.* per core, system.ram.*, mem.*,
// system.io.*, disk.*, system.net.*, net.*).
var resourcePrefixes = []struct{ prefix, resource string }{
	{"block_io", ResourceIO}, {"io_", ResourceIO}, {"system.io.", ResourceIO}, {"disk.", ResourceIO},
	{"cpu_", ResourceCPU}, {"system.cpu.", ResourceCPU}, {"cpu.", ResourceCPU},
	{"memory_", ResourceMemory}, {"system.ram.", ResourceMemory}, {"mem.", ResourceMemory},
	{"network_", ResourceNetwork}, {"system.net.", ResourceNetwork}, {"net.", ResourceNetwork},
}

// MetricResource is the resource a metric name measures. iowait (system.cpu.iowait,
// cpu.cpu.iowait) is I/O: CPU time idle with I/O pending. Anything unmatched —
// pod_startup_ms, scheduling_latency_ms, energy_joules, a hidden ext_* — is other,
// and other is never the same resource as anything, itself included.
func MetricResource(metric string) string {
	if strings.HasSuffix(metric, ".iowait") {
		return ResourceIO
	}
	for _, p := range resourcePrefixes {
		if strings.HasPrefix(metric, p.prefix) {
			return p.resource
		}
	}
	return ResourceOther
}

// End classes (EndClass).
const (
	EndWorkload = "pod"     // a workload subject: pod, container, systemd unit
	EndNode     = "node"    // a node property, or a device subject's (disk, interface, core)
	EndSubject  = "subject" // any other subject kind
)

var (
	workloadKinds = map[string]bool{"pod": true, "container": true, "unit": true}
	deviceKinds   = map[string]bool{"disk": true, "net": true, "cpu": true}
)

// EndClass splits a property id into its metric and its class: a bare metric is the
// node's; <metric>@<kind>:<id> is a workload's for kinds pod, container and unit, the
// node side's for device kinds disk, net and cpu (Netdata's per-device charts), and
// another subject's otherwise.
func EndClass(id string) (metric, class string) {
	metric, subject, ok := strings.Cut(id, "@")
	if !ok {
		return metric, EndNode
	}
	kind, _, _ := strings.Cut(subject, ":")
	switch {
	case workloadKinds[kind]:
		return metric, EndWorkload
	case deviceKinds[kind]:
		return metric, EndNode
	}
	return metric, EndSubject
}

// usageMetrics and freeMetrics are the two sides of an accounting identity per
// resource: a workload's usage and the node's free/idle share (base − Σ usage).
var (
	usageMetrics = map[string]string{"cpu_utilization": ResourceCPU, "memory_utilization": ResourceMemory}
	freeMetrics  = map[string]string{"cpu_idle_ratio": ResourceCPU, "system.cpu.idle": ResourceCPU,
		"memory_available_ratio": ResourceMemory, "system.ram.free": ResourceMemory, "mem.available": ResourceMemory}
)

// SameResource reports whether two metrics measure one resource (other matches nothing).
func SameResource(a, b string) bool {
	ra := MetricResource(a)
	return ra != ResourceOther && ra == MetricResource(b)
}

// H1StratumOf is the structural stratum of a candidate between from and to; the order
// of the ends does not matter. The first rule that holds decides:
//
//  1. identity: one end a workload's usage metric, the other a node-side free/idle
//     metric of the same resource;
//  2. other: an end of another subject kind;
//  3. pod_pod_same / pod_pod_cross: both ends workloads;
//  4. pod_node_same / pod_node_cross: one workload end, one node-side end;
//  5. node_node.
func H1StratumOf(from, to string) H1Stratum {
	fm, fc := EndClass(from)
	tm, tc := EndClass(to)
	identity := func(um, uc, nm, nc string) bool {
		r, ok := usageMetrics[um]
		return ok && uc == EndWorkload && nc == EndNode && freeMetrics[nm] == r
	}
	same := SameResource(fm, tm)
	switch {
	case identity(fm, fc, tm, tc) || identity(tm, tc, fm, fc):
		return H1Identity
	case fc == EndSubject || tc == EndSubject:
		return H1Other
	case fc == EndWorkload && tc == EndWorkload && same:
		return H1PodPodSame
	case fc == EndWorkload && tc == EndWorkload:
		return H1PodPodCross
	case (fc == EndWorkload || tc == EndWorkload) && same:
		return H1PodNodeSame
	case fc == EndWorkload || tc == EndWorkload:
		return H1PodNodeCross
	}
	return H1NodeNode
}
