package scripted

import (
	"math"
	"path/filepath"
	"testing"
	"time"
)

func loadSeed(t *testing.T, name string) *Scenario {
	t.Helper()
	sc, err := LoadScenario(filepath.Join("..", "..", "..", "scenarios", name))
	if err != nil {
		t.Fatal(err)
	}
	return sc
}

func wantLabel(t *testing.T, labels map[Pair]Label, from, to string, want Label) {
	t.Helper()
	got, ok := labels[Pair{from, to}]
	if !ok {
		t.Errorf("%s -> %s has no label", from, to)
		return
	}
	if got != want {
		t.Errorf("%s -> %s is %s; want %s", from, to, got, want)
	}
}

func TestLabelsConfounded(t *testing.T) {
	l := Labels(*loadSeed(t, "confounded.json"))
	wantLabel(t, l, "cpu_utilization@pod:a", "pressure", LabelCausal) // cross-metric sum
	// pod:b's io_wait is in no coupling; it shares pod:a's schedule (sine, period 600,
	// from 0), so with pressure and with pod:a it is confounded, either way round.
	wantLabel(t, l, "cpu_utilization@pod:a", "io_wait@pod:b", LabelConfounded)
	wantLabel(t, l, "io_wait@pod:b", "cpu_utilization@pod:a", LabelConfounded)
	wantLabel(t, l, "io_wait@pod:b", "pressure", LabelConfounded)
	// The plan called this composition. The proposer would not: node_cpu is not the
	// metric cpu_utilization and the collector states no part_of, so the pair is a
	// cross-metric sum like pressure.
	wantLabel(t, l, "cpu_utilization@pod:a", "node_cpu", LabelCausal)
	// Two totals of the same subjects: neither computes the other.
	wantLabel(t, l, "node_cpu", "pressure", LabelConfounded)
	wantLabel(t, l, "pressure", "node_cpu", LabelConfounded)
	// The reverse of a generating link is not one.
	wantLabel(t, l, "pressure", "cpu_utilization@pod:a", LabelSpurious)
	if n := len(l); n != 4*3 {
		t.Errorf("%d labelled pairs; want every ordered pair of 4 properties, 12", n)
	}
}

func TestLabelsComposition(t *testing.T) {
	sc := Scenario{Name: "c", TickSeconds: 10, DurationSeconds: 100,
		Node: map[string]Coupling{
			"cpu_utilization": {Coupling: "sum", Of: "cpu_utilization"},
			"lagged_cpu":      {Coupling: "sum", Of: "cpu_utilization", DelaySeconds: 30},
		},
		Subjects: []SubjectSpec{{ID: "pod:a", Properties: map[string]PropertySpec{
			"cpu_utilization": {Pattern: "sine", Min: 0.1, Max: 0.5, Period: 60}}}},
	}
	l := Labels(sc)
	wantLabel(t, l, "cpu_utilization@pod:a", "cpu_utilization", LabelComposition)
	wantLabel(t, l, "cpu_utilization@pod:a", "lagged_cpu", LabelCausal)
}

// TestLabelsLaggedCompositionIsComposition: a same-name total stays composition when
// it is late, as the proposer's kind and tier 0 call it; composition still outranks
// the causal path the sum also is.
func TestLabelsLaggedCompositionIsComposition(t *testing.T) {
	sc := Scenario{Name: "c", TickSeconds: 10, DurationSeconds: 100,
		Node: map[string]Coupling{
			"cpu_utilization": {Coupling: "sum", Of: "cpu_utilization", DelaySeconds: 30},
		},
		Subjects: []SubjectSpec{{ID: "pod:a", Properties: map[string]PropertySpec{
			"cpu_utilization": {Pattern: "sine", Min: 0.1, Max: 0.5, Period: 60}}}},
	}
	l := Labels(sc)
	wantLabel(t, l, "cpu_utilization@pod:a", "cpu_utilization", LabelComposition)
	wantLabel(t, l, "cpu_utilization", "cpu_utilization@pod:a", LabelSpurious)
}

func TestLabelsLaggedChain(t *testing.T) {
	// pod:a → load (sum) → alarm (logistic of load, 60 s later): a transitive, lagged
	// chain. pod:b runs a different schedule and drives only its own node property.
	sc := Scenario{Name: "lag", TickSeconds: 10, DurationSeconds: 600,
		Node: map[string]Coupling{
			"load":  {Coupling: "sum", Base: 0.05, Of: "cpu_utilization", DelaySeconds: 20},
			"alarm": {Coupling: "logistic", Theta: 0.3, K: 0.05, Of: "load", DelaySeconds: 60},
			"disk":  {Coupling: "sum", Of: "io_wait"},
			"idle":  {Coupling: "none", Base: 0.02},
		},
		Subjects: []SubjectSpec{
			{ID: "pod:a", Properties: map[string]PropertySpec{
				"cpu_utilization": {Pattern: "sine", Min: 0.1, Max: 0.5, Period: 300}}},
			{ID: "pod:b", Properties: map[string]PropertySpec{
				"io_wait": {Pattern: "burst", Min: 0.0, Max: 0.4, Period: 200, BurstStart: 50, BurstDuration: 30}}},
		},
	}
	if err := sc.Validate(); err != nil {
		t.Fatal(err)
	}
	l := Labels(sc)
	wantLabel(t, l, "cpu_utilization@pod:a", "load", LabelCausal)
	wantLabel(t, l, "cpu_utilization@pod:a", "alarm", LabelCausal) // transitive
	wantLabel(t, l, "load", "alarm", LabelCausal)
	wantLabel(t, l, "alarm", "load", LabelSpurious)
	wantLabel(t, l, "io_wait@pod:b", "disk", LabelCausal)
	// Spurious: different schedules, no path.
	wantLabel(t, l, "io_wait@pod:b", "alarm", LabelSpurious)
	wantLabel(t, l, "cpu_utilization@pod:a", "disk", LabelSpurious)
	wantLabel(t, l, "cpu_utilization@pod:a", "io_wait@pod:b", LabelSpurious)
	wantLabel(t, l, "disk", "load", LabelSpurious)
	// A property nothing drives shares nothing with anything.
	wantLabel(t, l, "idle", "load", LabelSpurious)
	wantLabel(t, l, "cpu_utilization@pod:a", "idle", LabelSpurious)
}

func TestLabelsSharedDriverUpToAmplitude(t *testing.T) {
	depart, ret := 300, 400
	sine := func(lo, hi float64) PropertySpec {
		return PropertySpec{Pattern: "sine", Min: lo, Max: hi, Period: 120}
	}
	sc := Scenario{Name: "twin", TickSeconds: 10, DurationSeconds: 600,
		Node: map[string]Coupling{"node_cpu": {Coupling: "sum", Of: "cpu_utilization"}},
		Subjects: []SubjectSpec{
			{ID: "pod:twin-a", Arrive: 10, Properties: map[string]PropertySpec{"cpu_utilization": sine(0.1, 0.3)}},
			{ID: "pod:twin-b", Arrive: 10, Properties: map[string]PropertySpec{"memory": sine(0.5, 0.9)}},
			// The same sine shifted in phase by its arrival: not one driver. The same
			// sine with a gap is one while it runs (TestLabelsDriverIsPhaseWhileBothPresent).
			{ID: "pod:late", Arrive: 40, Properties: map[string]PropertySpec{"memory": sine(0.1, 0.3)}},
			{ID: "pod:churn", Arrive: 10, Depart: &depart, Return: &ret,
				Properties: map[string]PropertySpec{"memory": sine(0.1, 0.3)}},
			// A constant present throughout is an offset, not a driver.
			{ID: "pod:flat-a", Properties: map[string]PropertySpec{"memory": {Pattern: "constant", Value: 0.2}}},
			{ID: "pod:flat-b", Properties: map[string]PropertySpec{"memory": {Pattern: "constant", Value: 0.4}}},
		},
	}
	l := Labels(sc)
	wantLabel(t, l, "cpu_utilization@pod:twin-a", "memory@pod:twin-b", LabelConfounded)
	wantLabel(t, l, "memory@pod:twin-b", "node_cpu", LabelConfounded)
	wantLabel(t, l, "memory@pod:late", "memory@pod:twin-b", LabelSpurious)
	wantLabel(t, l, "memory@pod:churn", "memory@pod:twin-b", LabelConfounded)
	wantLabel(t, l, "memory@pod:flat-a", "memory@pod:flat-b", LabelSpurious)
}

// TestLabelsDriverIsPhaseWhileBothPresent: "same driver" is the pattern, period, burst
// window and phase (start modulo period) over a time both subjects run the schedule —
// not their literal arrival or departure. Amplitude and offset stay ignored.
func TestLabelsDriverIsPhaseWhileBothPresent(t *testing.T) {
	burst := func(lo, hi float64) PropertySpec {
		return PropertySpec{Pattern: "burst", Min: lo, Max: hi, Period: 120, BurstStart: 20, BurstDuration: 40}
	}
	at := func(v int) *int { return &v }
	sc := Scenario{Name: "phase", TickSeconds: 10, DurationSeconds: 1200,
		Node: map[string]Coupling{
			"io_pressure_ratio": {Coupling: "logistic", Base: 0.01, Of: "ext_io", Theta: 0.5, K: 0.2},
		},
		Subjects: []SubjectSpec{
			{ID: "pod:a", Arrive: 10, Properties: map[string]PropertySpec{"block_io_util": burst(0.0, 0.3)}},
			// arrives four periods later on the same wall-clock phase (10 + 480)
			{ID: "pod:b", Arrive: 490, Properties: map[string]PropertySpec{"cpu_utilization": burst(0.1, 0.2)}},
			// arrives off phase
			{ID: "pod:c", Arrive: 500, Properties: map[string]PropertySpec{"memory_utilization": burst(0.0, 0.3)}},
			// a different burst window, in phase
			{ID: "pod:d", Arrive: 10, Properties: map[string]PropertySpec{"network_rx_bps": {
				Pattern: "burst", Min: 0, Max: 0.3, Period: 120, BurstStart: 30, BurstDuration: 40}}},
			// churns: present [10, 300) and again from 650, whose phase (650 mod 120 = 50) differs
			{ID: "pod:churn", Arrive: 10, Depart: at(300), Return: at(650),
				Properties: map[string]PropertySpec{"block_io_util": burst(0.05, 0.2)}},
			// on pod:a's phase but only after pod:churn left for its first stretch, and
			// before its return
			{ID: "pod:gap", Arrive: 370, Depart: at(600), Properties: map[string]PropertySpec{"network_tx_bps": burst(0, 0.2)}},
			// on the returning pod's new phase (50), present after the return
			{ID: "pod:after", Arrive: 890, Properties: map[string]PropertySpec{"memory_utilization": burst(0, 0.2)}},
			// hidden load on pod:a's phase, already running at the start, never leaving
			{ID: "ext:cron", Hidden: true, Arrive: 10 - 120,
				Properties: map[string]PropertySpec{"ext_io": burst(0.0, 0.4)}},
		},
	}
	if err := sc.Validate(); err != nil {
		t.Fatal(err)
	}
	l := Labels(sc)
	// same schedule, different arrivals, aligned phase: one driver
	wantLabel(t, l, "block_io_util@pod:a", "cpu_utilization@pod:b", LabelConfounded)
	// misaligned phase, or another burst window: not
	wantLabel(t, l, "block_io_util@pod:a", "memory_utilization@pod:c", LabelSpurious)
	wantLabel(t, l, "block_io_util@pod:a", "network_rx_bps@pod:d", LabelSpurious)
	// a churned pod and the ever-present hidden copy of its schedule: one driver while
	// both are present, so the pod and the property the copy drives are confounded
	wantLabel(t, l, "block_io_util@pod:churn", "io_pressure_ratio", LabelConfounded)
	wantLabel(t, l, "block_io_util@pod:a", "io_pressure_ratio", LabelConfounded)
	wantLabel(t, l, "io_pressure_ratio", "block_io_util@pod:churn", LabelConfounded)
	// in phase, but never present together: not one driver
	wantLabel(t, l, "block_io_util@pod:churn", "network_tx_bps@pod:gap", LabelSpurious)
	wantLabel(t, l, "network_tx_bps@pod:gap", "block_io_util@pod:a", LabelConfounded)
	// a return restarts the schedule: the second stretch has the return's phase
	wantLabel(t, l, "block_io_util@pod:churn", "memory_utilization@pod:after", LabelConfounded)
	wantLabel(t, l, "block_io_util@pod:a", "memory_utilization@pod:after", LabelSpurious)
}

func TestDriverSegments(t *testing.T) {
	at := func(v int) *int { return &v }
	sine := PropertySpec{Pattern: "sine", Min: 0, Max: 1, Period: 100}
	// a stretch outside the run is dropped; one straddling the start is clipped
	segs := driverSegments(SubjectSpec{ID: "ext:x", Hidden: true, Arrive: -30}, sine, 500)
	if len(segs) != 1 || segs[0].from != 0 || segs[0].to != 500 || segs[0].key != "sine|100|-|phase=70" {
		t.Errorf("negative arrival: %+v", segs)
	}
	segs = driverSegments(SubjectSpec{ID: "pod:x", Arrive: 10, Depart: at(200), Return: at(900)}, sine, 500)
	if len(segs) != 1 || segs[0].to != 200 {
		t.Errorf("return after the run: %+v", segs)
	}
	// a constant present throughout is an offset; a late one is a step, keyed literally
	if segs := driverSegments(SubjectSpec{ID: "pod:f", Arrive: -10}, PropertySpec{Pattern: "constant", Value: 1}, 500); segs != nil {
		t.Errorf("offset has segments %+v", segs)
	}
	a := driverSegments(SubjectSpec{ID: "pod:s", Arrive: 100}, PropertySpec{Pattern: "constant", Value: 1}, 500)
	b := driverSegments(SubjectSpec{ID: "pod:t", Arrive: 100}, PropertySpec{Pattern: "constant", Value: 2}, 500)
	c := driverSegments(SubjectSpec{ID: "pod:u", Arrive: 200}, PropertySpec{Pattern: "constant", Value: 1}, 500)
	if !intersects(a, b) || intersects(a, c) {
		t.Errorf("steps: same edges must share, other edges must not")
	}
	// a ramp runs once from its arrival: literal, not modulo
	r1 := driverSegments(SubjectSpec{ID: "pod:r", Arrive: 0}, PropertySpec{Pattern: "ramp", Max: 1, Period: 100}, 500)
	r2 := driverSegments(SubjectSpec{ID: "pod:q", Arrive: 100}, PropertySpec{Pattern: "ramp", Max: 1, Period: 100}, 500)
	if intersects(r1, r2) {
		t.Error("ramps a period apart share a driver")
	}
}

func TestValidateRefusesEarlyPod(t *testing.T) {
	sc := scenarioForTest()
	sc.Subjects[0].Arrive = -10
	if err := sc.Validate(); err == nil {
		t.Error("an emitted subject arriving before the start accepted")
	}
	sc.Subjects[0].Hidden = true
	if err := sc.Validate(); err != nil {
		t.Errorf("hidden load arriving before the start refused: %v", err)
	}
}

func TestLaggedCouplingFollowsInputDelayed(t *testing.T) {
	sc := &Scenario{Name: "lag", TickSeconds: 10, DurationSeconds: 600,
		Node: map[string]Coupling{
			"now":    {Coupling: "sum", Base: 0.1, Of: "cpu_utilization"},
			"later":  {Coupling: "sum", Base: 0.1, Of: "cpu_utilization", DelaySeconds: 50},
			"alarm":  {Coupling: "logistic", Theta: 0.3, K: 0.05, Of: "now", DelaySeconds: 30},
			"direct": {Coupling: "logistic", Theta: 0.3, K: 0.05, Of: "now"},
		},
		Subjects: []SubjectSpec{{ID: "pod:a", Arrive: 100, Properties: map[string]PropertySpec{
			"cpu_utilization": {Pattern: "ramp", Min: 0.0, Max: 0.5, Period: 100}}}},
	}
	s, err := NewSystemScript("sim", sc, time.Unix(0, 0))
	if err != nil {
		t.Fatal(err)
	}
	for _, sec := range []int{0, 50, 120, 150, 200, 260, 400} {
		v := s.NodeValues(sec, nil)
		if want := s.NodeValues(sec-50, nil)["now"]; math.Abs(v["later"]-want) > 1e-12 {
			t.Errorf("sec %d: later=%.4f; want now at sec-50 = %.4f", sec, v["later"], want)
		}
		if want := s.NodeValues(sec-30, nil)["direct"]; math.Abs(v["alarm"]-want) > 1e-12 {
			t.Errorf("sec %d: alarm=%.4f; want the undelayed logistic at sec-30 = %.4f", sec, v["alarm"], want)
		}
	}
	// Before the subject arrived, plus the lag, the lagged property is its base.
	if v := s.NodeValues(140, nil); math.Abs(v["later"]-0.1) > 1e-12 || v["now"] <= 0.1 {
		t.Errorf("at 140: now=%.4f later=%.4f; want now above base and later at base", v["now"], v["later"])
	}
}

func TestValidateRefusesNegativeDelay(t *testing.T) {
	sc := scenarioForTest()
	c := sc.Node["node_cpu"]
	c.DelaySeconds = -10
	sc.Node["node_cpu"] = c
	if err := sc.Validate(); err == nil {
		t.Error("negative delay_seconds accepted")
	}
}
