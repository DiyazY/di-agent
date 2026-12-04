package scripted

import (
	"fmt"
	"math"
	"strings"
	"testing"
	"time"
)

func scenarioForTest() *Scenario {
	depart, ret := 300, 400
	return &Scenario{
		Name: "t", Seed: 7, TickSeconds: 10, DurationSeconds: 600, Noise: 0,
		Node: map[string]Coupling{
			"node_cpu": {Coupling: "sum", Base: 0.1, Of: "cpu_utilization"},
			"pressure": {Coupling: "logistic", Theta: 0.5, K: 0.05, Of: "node_cpu"},
			"idle":     {Coupling: "none", Base: 0.02},
		},
		Subjects: []SubjectSpec{{
			ID: "pod:a", Arrive: 0, Depart: &depart, Return: &ret,
			Properties: map[string]PropertySpec{"cpu_utilization": {Pattern: "constant", Value: 0.3}},
		}},
	}
}

func TestSystemScriptEmitsScopedAndNodeSamplesDeterministically(t *testing.T) {
	start := time.Date(2026, 1, 1, 0, 0, 0, 0, time.UTC)
	a, _ := NewSystemScript("sim", scenarioForTest(), start)
	b, _ := NewSystemScript("sim", scenarioForTest(), start)
	sa, _ := a.Collect()
	sb, _ := b.Collect()
	if len(sa) != 4 || len(sb) != 4 {
		t.Fatalf("tick 1 emitted %d and %d samples; want 4 (one subject property + three node properties)", len(sa), len(sb))
	}
	for i := range sa {
		if sa[i].EventID != sb[i].EventID || sa[i].Value != sb[i].Value || sa[i].TimestampUnix != start.Add(10*time.Second).Unix() {
			t.Errorf("sample %d differs or is mistimed: %+v vs %+v", i, sa[i], sb[i])
		}
	}
	var scoped, node int
	for _, s := range sa {
		if s.Subject == "pod:a" {
			scoped++
			if s.Unit != "fraction" || s.Range == nil {
				t.Errorf("scoped sample lacks declared unit/range: %+v", s)
			}
		} else {
			node++
		}
	}
	if scoped != 1 || node != 3 {
		t.Errorf("scoped=%d node=%d", scoped, node)
	}
}

func TestSystemScriptNodeTruthFollowsCouplings(t *testing.T) {
	s, _ := NewSystemScript("sim", scenarioForTest(), time.Now())
	v := s.NodeValues(100, nil)
	if !nearf(v["node_cpu"], 0.4) || !nearf(v["idle"], 0.02) {
		t.Errorf("node_cpu=%.3f idle=%.3f; want 0.4 and 0.02", v["node_cpu"], v["idle"])
	}
	want := 1 / (1 + math.Exp(-(0.4-0.5)/0.05))
	if !nearf(v["pressure"], want) {
		t.Errorf("pressure=%.4f want %.4f", v["pressure"], want)
	}
	over := s.NodeValues(100, map[string]float64{"cpu_utilization@pod:a": 0.8})
	if !nearf(over["node_cpu"], 0.9) {
		t.Errorf("override ignored: node_cpu=%.3f want 0.9", over["node_cpu"])
	}
}

func TestSystemScriptSubjectLifetime(t *testing.T) {
	s, _ := NewSystemScript("sim", scenarioForTest(), time.Now())
	sub := s.sc.Subjects[0]
	for sec, want := range map[int]bool{0: true, 299: true, 300: false, 399: false, 400: true, 599: true} {
		if got := s.Active(sub, sec); got != want {
			t.Errorf("active at %ds = %v, want %v", sec, got, want)
		}
	}
	if v := s.NodeValues(350, nil); !nearf(v["node_cpu"], 0.1) {
		t.Errorf("while the subject is away node_cpu=%.3f; want the base 0.1", v["node_cpu"])
	}
}

func nearf(a, b float64) bool { return math.Abs(a-b) < 1e-9 }

// TestNewSystemScriptValidatesALiteralScenario: a scenario built in Go bypasses
// LoadScenario, and NodeValues cannot compute a truth for a coupling it does not know.
// The constructor must refuse rather than hand back a script whose truth table is
// silently empty.
func TestNewSystemScriptValidatesALiteralScenario(t *testing.T) {
	sc := scenarioForTest()
	sc.Node["weird"] = Coupling{Coupling: "magic", Of: "cpu_utilization"}
	if _, err := NewSystemScript("sim", sc, time.Now()); err == nil {
		t.Fatal("a scenario with an unknown coupling was accepted")
	}
}

// TestRampAndBurstPatterns: the two patterns no seed scenario uses.
func TestRampAndBurstPatterns(t *testing.T) {
	ramp := PropertySpec{Pattern: "ramp", Min: 0.2, Max: 0.8, Period: 100}
	for _, c := range []struct {
		t    int
		want float64
	}{{0, 0.2}, {50, 0.5}, {100, 0.8}, {250, 0.8}} {
		if got := evalPattern(ramp, c.t); math.Abs(got-c.want) > 1e-9 {
			t.Errorf("ramp at t=%d: %v, want %v", c.t, got, c.want)
		}
	}
	if got := evalPattern(PropertySpec{Pattern: "ramp", Min: 0.2, Max: 0.8}, 0); got != 0.8 {
		t.Errorf("ramp without a period must hold max; got %v", got)
	}
	burst := PropertySpec{Pattern: "burst", Min: 0.1, Max: 0.9, Period: 100, BurstStart: 20, BurstDuration: 30}
	for _, c := range []struct {
		t    int
		want float64
	}{{0, 0.1}, {20, 0.9}, {49, 0.9}, {50, 0.1}, {120, 0.9}, {170, 0.1}} {
		if got := evalPattern(burst, c.t); got != c.want {
			t.Errorf("burst at t=%d: %v, want %v", c.t, got, c.want)
		}
	}
	once := PropertySpec{Pattern: "burst", Min: 0.1, Max: 0.9, BurstStart: 20, BurstDuration: 30}
	if got := evalPattern(once, 120); got != 0.1 {
		t.Errorf("a burst without a period must not repeat; at t=120 got %v", got)
	}
}

// TestSystemScriptSaysWhenTheScenarioIsOver: past duration_seconds the script emits
// nothing, forever, and a live daemon would look like one whose telemetry stopped.
// It says so once.
func TestSystemScriptSaysWhenTheScenarioIsOver(t *testing.T) {
	sc := scenarioForTest()
	sc.DurationSeconds = 30 // three ticks
	s, err := NewSystemScript("sim", sc, time.Now())
	if err != nil {
		t.Fatal(err)
	}
	var lines []string
	s.Logf = func(format string, args ...any) { lines = append(lines, fmt.Sprintf(format, args...)) }
	for i := 0; i < 6; i++ {
		if _, err := s.Collect(); err != nil {
			t.Fatal(err)
		}
	}
	if len(lines) != 1 || !strings.Contains(lines[0], "finished") {
		t.Errorf("logged %v; want exactly one line saying the scenario finished", lines)
	}
}

// TestCouplingGain: an absent gain is +1 (today's behaviour); −1 makes a sum fall as
// its subjects rise and a logistic fall as its input rises.
func TestCouplingGain(t *testing.T) {
	neg := -1.0
	half := 0.5
	sc := scenarioForTest()
	sc.Node["free"] = Coupling{Coupling: "sum", Base: 0.9, Of: "cpu_utilization", Gain: &neg}
	sc.Node["half"] = Coupling{Coupling: "sum", Base: 0.1, Of: "cpu_utilization", Gain: &half}
	sc.Node["headroom"] = Coupling{Coupling: "logistic", Theta: 0.5, K: 0.05, Of: "node_cpu", Gain: &neg}
	s, err := NewSystemScript("sim", sc, time.Now())
	if err != nil {
		t.Fatal(err)
	}
	v := s.NodeValues(100, nil) // pod:a's cpu_utilization is 0.3, node_cpu 0.4
	if !nearf(v["node_cpu"], 0.4) {
		t.Errorf("node_cpu=%.3f with no gain; want 0.4 (gain +1)", v["node_cpu"])
	}
	if !nearf(v["free"], 0.6) || !nearf(v["half"], 0.25) {
		t.Errorf("free=%.3f half=%.3f; want 0.6 and 0.25", v["free"], v["half"])
	}
	if want := 1 / (1 + math.Exp((0.4-0.5)/0.05)); !nearf(v["headroom"], want) {
		t.Errorf("headroom=%.4f want %.4f", v["headroom"], want)
	}
	if !nearf(v["headroom"]+v["pressure"], 1) {
		t.Errorf("a gain of -1 must mirror the logistic: headroom %.4f + pressure %.4f != 1", v["headroom"], v["pressure"])
	}
	up := s.NodeValues(100, map[string]float64{"cpu_utilization@pod:a": 0.5})
	if !(up["free"] < v["free"] && up["headroom"] < v["headroom"]) {
		t.Errorf("negative-gain properties must fall as the subject rises: free %.3f→%.3f headroom %.3f→%.3f",
			v["free"], up["free"], v["headroom"], up["headroom"])
	}
	// Labels ignore the sign: a path is causal whatever it is.
	l := Labels(*sc)
	wantLabel(t, l, "cpu_utilization@pod:a", "free", LabelCausal)
	wantLabel(t, l, "cpu_utilization@pod:a", "headroom", LabelCausal)
	wantLabel(t, l, "node_cpu", "headroom", LabelCausal)
}

func TestCouplingGainJSON(t *testing.T) {
	sc, err := loadFrom(t, strings.Replace(minimalScenario, `"of": "node_cpu"}`, `"of": "node_cpu", "gain": -1}`, 1))
	if err != nil {
		t.Fatal(err)
	}
	if g := sc.Node["pressure"].GainOrDefault(); g != -1 {
		t.Errorf("gain=%v; want -1", g)
	}
	if g := sc.Node["node_cpu"].GainOrDefault(); g != 1 {
		t.Errorf("absent gain=%v; want 1", g)
	}
}

// TestHiddenSubject: load no collector attributes is never emitted, still counts in
// the sums over its properties, and drives like any subject in the labels.
func TestHiddenSubject(t *testing.T) {
	sc := scenarioForTest()
	sc.Node["network_latency_ms"] = Coupling{Coupling: "sum", Base: 0.05, Of: "network_latency_ms"}
	sc.Node["network_loss_ratio"] = Coupling{Coupling: "logistic", Theta: 0.3, K: 0.1, Of: "network_latency_ms"}
	sc.Subjects = append(sc.Subjects,
		SubjectSpec{ID: "ext:link", Hidden: true, Properties: map[string]PropertySpec{
			"network_latency_ms": {Pattern: "sine", Min: 0.1, Max: 0.4, Period: 200}}},
		SubjectSpec{ID: "host:backup", Hidden: true, Properties: map[string]PropertySpec{
			"cpu_utilization": {Pattern: "constant", Value: 0.2}}})
	s, err := NewSystemScript("sim", sc, time.Now())
	if err != nil {
		t.Fatal(err)
	}
	samples, _ := s.Collect()
	for _, x := range samples {
		if x.Subject == "ext:link" || x.Subject == "host:backup" {
			t.Errorf("hidden subject emitted: %+v", x)
		}
	}
	v := s.NodeValues(100, nil)
	if !nearf(v["node_cpu"], 0.6) {
		t.Errorf("node_cpu=%.3f; want 0.1 + 0.3 (pod:a) + 0.2 (hidden)", v["node_cpu"])
	}
	l := Labels(*sc)
	for p := range l {
		if strings.Contains(p.From, "ext:") || strings.Contains(p.To, "ext:") || strings.Contains(p.From, "host:") {
			t.Errorf("hidden property labelled: %v", p)
		}
	}
	wantLabel(t, l, "cpu_utilization@pod:a", "network_latency_ms", LabelSpurious)
	wantLabel(t, l, "network_latency_ms", "network_loss_ratio", LabelCausal)
	wantLabel(t, l, "cpu_utilization@pod:a", "node_cpu", LabelCausal)
	// node_cpu and network_latency_ms: pod:a's constant-with-departure is a driver of
	// node_cpu only, the link's sine of latency only; neither path nor shared driver.
	wantLabel(t, l, "node_cpu", "network_latency_ms", LabelSpurious)
}
