package scripted

import (
	"encoding/json"
	"math"
	"path/filepath"
	"reflect"
	"strings"
	"testing"
	"time"
)

// Pod → pod contention: a subject property coupled to other subjects' properties.

func loadContention(t *testing.T) *Scenario {
	t.Helper()
	sc, err := LoadScenario(filepath.Join("testdata", "contention.json"))
	if err != nil {
		t.Fatal(err)
	}
	return sc
}

func sigmoid(z float64) float64 { return 1 / (1 + math.Exp(-z)) }

func TestCoupledSubjectValueFollowsInputs(t *testing.T) {
	sc := loadContention(t)
	s, err := NewSystemScript("sim", sc, time.Unix(0, 0))
	if err != nil {
		t.Fatal(err)
	}
	for _, sec := range []int{0, 150, 300, 450} {
		hog, ok := s.SubjectValue("pod:hog-1a", "cpu_utilization", sec, nil)
		if !ok {
			t.Fatalf("hog absent at %d", sec)
		}
		got, ok := s.SubjectValue("pod:victim-2b", "cpu_contention_ratio", sec, nil)
		want := sigmoid((0.02 + hog - 0.55) / 0.25)
		if !ok || !nearf(got, want) {
			t.Errorf("victim throttle at %ds = %.4f (ok %v); want σ((0.02+%.3f−0.55)/0.25) = %.4f", sec, got, ok, hog, want)
		}
	}
	// The victim's CPU share falls with the hog: base + gain·hog (sum, gain −0.4).
	for _, sec := range []int{0, 150, 300} {
		hog, _ := s.SubjectValue("pod:hog-1a", "cpu_utilization", sec, nil)
		got, ok := s.SubjectValue("pod:victim-2b", "cpu_utilization", sec, nil)
		if want := 0.3 - 0.4*hog; !ok || !nearf(got, want) {
			t.Errorf("victim share at %ds = %.4f (ok %v); want 0.3−0.4·%.3f = %.4f", sec, got, ok, hog, want)
		}
	}
	// A counterfactual on the hog reaches the victim, and the victim's own override wins.
	over, _ := s.SubjectValue("pod:victim-2b", "cpu_contention_ratio", 100, map[string]float64{"cpu_utilization@pod:hog-1a": 0.9})
	if want := sigmoid((0.02 + 0.9 - 0.55) / 0.25); !nearf(over, want) {
		t.Errorf("override on the hog: victim throttle %.4f, want %.4f", over, want)
	}
	pinned, _ := s.SubjectValue("pod:victim-2b", "cpu_contention_ratio", 100,
		map[string]float64{"cpu_utilization@pod:hog-1a": 0.9, "cpu_contention_ratio@pod:victim-2b": 0.1})
	if pinned != 0.1 {
		t.Errorf("victim's own override ignored: %.4f", pinned)
	}
	// Collect emits the coupled property as the truth plus noise, scoped to the victim.
	samples, _ := s.Collect()
	var found bool
	for _, x := range samples {
		if x.Subject == "pod:victim-2b" && x.MetricType == "cpu_contention_ratio" {
			found = true
			truth, _ := s.SubjectValue("pod:victim-2b", "cpu_contention_ratio", 10, nil)
			if math.Abs(x.Value-truth) > 0.06 {
				t.Errorf("emitted %.4f, truth %.4f (noise 0.01)", x.Value, truth)
			}
		}
		if strings.HasPrefix(x.Subject, "ext:") {
			t.Errorf("hidden subject emitted: %+v", x)
		}
	}
	if !found {
		t.Error("the victim's coupled property was not emitted")
	}
}

func TestCoupledSubjectLifetimeDelayAndChain(t *testing.T) {
	depart, arrive := 300, 100
	sc := &Scenario{Name: "chain", TickSeconds: 10, DurationSeconds: 600,
		Node: map[string]Coupling{
			"cpu_contention_ratio": {Coupling: "sum", Of: "cpu_contention_ratio"},
		},
		Subjects: []SubjectSpec{
			{ID: "pod:hog", Arrive: 0, Depart: &depart, Properties: map[string]PropertySpec{
				"cpu_utilization": {Pattern: "constant", Value: 0.4}}},
			{ID: "pod:v1", Arrive: arrive, Properties: map[string]PropertySpec{
				"cpu_contention_ratio": {Coupling: "sum", Inputs: []string{"cpu_utilization@pod:hog"}, Base: 0.05, DelaySeconds: 20}}},
			{ID: "pod:v2", Arrive: 0, Properties: map[string]PropertySpec{
				"cpu_contention_ratio": {Coupling: "sum", Inputs: []string{"cpu_contention_ratio@pod:v1"}, Base: 0.01,
					Range: &[2]float64{0, 0.2}}}},
		},
	}
	s, err := NewSystemScript("sim", sc, time.Unix(0, 0))
	if err != nil {
		t.Fatal(err)
	}
	cases := []struct {
		sub  string
		sec  int
		want float64
		ok   bool
	}{
		{"pod:v1", 50, 0, false},    // not yet arrived
		{"pod:v1", 200, 0.45, true}, // base + hog
		{"pod:v1", 310, 0.45, true}, // the hog left at 300, read 20 s late
		{"pod:v1", 330, 0.05, true}, // now the delay reaches past the departure
		{"pod:v2", 50, 0.01, true},  // its input's subject is absent: base only
		{"pod:v2", 200, 0.2, true},  // 0.01 + 0.45, clipped to its range
		{"pod:v2", 400, 0.06, true}, // 0.01 + v1's base
		{"pod:hog", 400, 0, false},  // gone
	}
	for _, c := range cases {
		prop := "cpu_contention_ratio"
		if c.sub == "pod:hog" {
			prop = "cpu_utilization"
		}
		got, ok := s.SubjectValue(c.sub, prop, c.sec, nil)
		if ok != c.ok || (ok && !nearf(got, c.want)) {
			t.Errorf("%s at %ds = %.4f (ok %v); want %.4f (ok %v)", c.sub, c.sec, got, ok, c.want, c.ok)
		}
	}
	// A node sum reads coupled subject properties after they are computed.
	if got := s.NodeValues(200, nil)["cpu_contention_ratio"]; !nearf(got, 0.45+0.2) {
		t.Errorf("node throttle sum %.4f; want 0.65", got)
	}
	l := Labels(*sc)
	wantLabel(t, l, "cpu_utilization@pod:hog", "cpu_contention_ratio@pod:v1", LabelCausal)
	wantLabel(t, l, "cpu_utilization@pod:hog", "cpu_contention_ratio@pod:v2", LabelCausal) // a chain of two
	wantLabel(t, l, "cpu_contention_ratio@pod:v1", "cpu_contention_ratio@pod:v2", LabelCausal)
	wantLabel(t, l, "cpu_utilization@pod:hog", "cpu_contention_ratio", LabelCausal) // through the victims into a node sum
	wantLabel(t, l, "cpu_contention_ratio@pod:v2", "cpu_contention_ratio", LabelComposition)
	wantLabel(t, l, "cpu_contention_ratio@pod:v2", "cpu_utilization@pod:hog", LabelSpurious)
}

func TestLabelsContention(t *testing.T) {
	sc := loadContention(t)
	l := Labels(*sc)
	hog, victim := "cpu_utilization@pod:hog-1a", "cpu_contention_ratio@pod:victim-2b"
	wantLabel(t, l, hog, victim, LabelCausal)
	wantLabel(t, l, victim, hog, LabelSpurious) // the reverse of a generating link
	// The hog's request-driven second resource shares its schedule: confounded.
	wantLabel(t, l, "network_rx_bps@pod:hog-1a", victim, LabelConfounded)
	wantLabel(t, l, victim, "network_rx_bps@pod:hog-1a", LabelConfounded)
	// The hog drives both the node's CPU (and its pressure) and the victim's throttling.
	wantLabel(t, l, victim, "cpu_utilization", LabelConfounded)
	wantLabel(t, l, victim, "cpu_pressure_ratio", LabelConfounded)
	wantLabel(t, l, "cpu_utilization", victim, LabelConfounded)
	// The victim's CPU share falls as the hog takes its cycles: computed from the hog
	// (causal), and confounded with the victim's contention (the hog drives both).
	share := "cpu_utilization@pod:victim-2b"
	wantLabel(t, l, hog, share, LabelCausal)
	wantLabel(t, l, share, hog, LabelSpurious)
	wantLabel(t, l, share, victim, LabelConfounded)
	wantLabel(t, l, victim, share, LabelConfounded)
	wantLabel(t, l, share, "cpu_utilization", LabelComposition)
	// Decoys: throttling on a schedule of its own, and throttling a hidden tenant
	// drives — neither is caused by any emitted pod.
	for _, decoy := range []string{"cpu_contention_ratio@pod:decoy-3c", "cpu_contention_ratio@pod:shadow-5e"} {
		wantLabel(t, l, hog, decoy, LabelSpurious)
		wantLabel(t, l, "cpu_utilization@pod:victim-2b", decoy, LabelSpurious)
		wantLabel(t, l, decoy, victim, LabelSpurious)
	}
	for p := range l {
		if strings.Contains(p.From, "ext:") || strings.Contains(p.To, "ext:") {
			t.Errorf("a hidden property is labelled: %s", p)
		}
	}
}

// TestLabelsCoupledPresence: a coupled property shares its input's driver only while
// its own subject is present, so a victim that arrives after the co-scheduled pod
// has left is not confounded with it.
func TestLabelsCoupledPresence(t *testing.T) {
	gone, late := 1000, 1200
	sine := PropertySpec{Pattern: "sine", Min: 0.05, Max: 0.3, Period: 300}
	sc := Scenario{Name: "presence", TickSeconds: 10, DurationSeconds: 3600,
		Subjects: []SubjectSpec{
			{ID: "pod:hog", Arrive: 0, Properties: map[string]PropertySpec{"cpu_utilization": sine}},
			{ID: "pod:twin", Arrive: 0, Depart: &gone, Properties: map[string]PropertySpec{"network_rx_bps": sine}},
			{ID: "pod:early", Arrive: 0, Properties: map[string]PropertySpec{
				"cpu_contention_ratio": {Coupling: "logistic", Inputs: []string{"cpu_utilization@pod:hog"}, Theta: 0.4, K: 0.2}}},
			{ID: "pod:late", Arrive: late, Properties: map[string]PropertySpec{
				"cpu_contention_ratio": {Coupling: "logistic", Inputs: []string{"cpu_utilization@pod:hog"}, Theta: 0.4, K: 0.2}}},
		},
	}
	if err := sc.Validate(); err != nil {
		t.Fatal(err)
	}
	l := Labels(sc)
	wantLabel(t, l, "network_rx_bps@pod:twin", "cpu_contention_ratio@pod:early", LabelConfounded)
	wantLabel(t, l, "network_rx_bps@pod:twin", "cpu_contention_ratio@pod:late", LabelSpurious)
	wantLabel(t, l, "cpu_contention_ratio@pod:early", "cpu_contention_ratio@pod:late", LabelConfounded)
}

func TestStratumPodPodCausal(t *testing.T) {
	sc := loadContention(t)
	l := Labels(*sc)
	hog, victim := "cpu_utilization@pod:hog-1a", "cpu_contention_ratio@pod:victim-2b"
	cases := []struct {
		from, to   string
		undirected bool
		want       Stratum
	}{
		{hog, victim, false, StratumPodPodCausal},
		{victim, hog, false, StratumPodPod},
		{victim, hog, true, StratumPodPodCausal}, // undirected: the higher of the two labels
		{"network_rx_bps@pod:hog-1a", victim, true, StratumPodPod},
		{hog, "cpu_contention_ratio@pod:decoy-3c", true, StratumPodPod},
		{victim, "cpu_utilization", true, StratumSharedDriver},
	}
	for _, c := range cases {
		got := StratumOf(*sc, c.from, c.to, l[Pair{c.from, c.to}], l[Pair{c.to, c.from}], c.undirected)
		if got != c.want {
			t.Errorf("%s -> %s (undirected %v): %s; want %s", c.from, c.to, c.undirected, got, c.want)
		}
	}
	var listed bool
	for _, s := range Strata {
		listed = listed || s == StratumPodPodCausal
	}
	if !listed {
		t.Error("pod_pod_causal is not in Strata")
	}
}

func TestValidateSubjectCouplings(t *testing.T) {
	zero := 0.0
	base := func(props map[string]PropertySpec) *Scenario {
		return &Scenario{Name: "v", TickSeconds: 10, DurationSeconds: 600,
			Subjects: []SubjectSpec{
				{ID: "pod:a", Properties: map[string]PropertySpec{"cpu_utilization": {Pattern: "constant", Value: 0.2}}},
				{ID: "pod:b", Properties: props},
			}}
	}
	in := []string{"cpu_utilization@pod:a"}
	cases := map[string]map[string]PropertySpec{
		"pattern and coupling":  {"cpu_contention_ratio": {Pattern: "sine", Coupling: "sum", Inputs: in}},
		"unknown coupling":      {"cpu_contention_ratio": {Coupling: "none", Inputs: in}},
		"no inputs":             {"cpu_contention_ratio": {Coupling: "sum"}},
		"malformed input":       {"cpu_contention_ratio": {Coupling: "sum", Inputs: []string{"cpu_utilization"}}},
		"unknown input":         {"cpu_contention_ratio": {Coupling: "sum", Inputs: []string{"cpu_utilization@pod:zz"}}},
		"self input":            {"cpu_contention_ratio": {Coupling: "sum", Inputs: []string{"cpu_contention_ratio@pod:b"}}},
		"duplicate input":       {"cpu_contention_ratio": {Coupling: "sum", Inputs: []string{in[0], in[0]}}},
		"negative delay":        {"cpu_contention_ratio": {Coupling: "sum", Inputs: in, DelaySeconds: -10}},
		"zero gain":             {"cpu_contention_ratio": {Coupling: "sum", Inputs: in, Gain: &zero}},
		"logistic without k":    {"cpu_contention_ratio": {Coupling: "logistic", Inputs: in}},
		"cycle of two":          {"x": {Coupling: "sum", Inputs: []string{"y@pod:b"}}, "y": {Coupling: "sum", Inputs: []string{"x@pod:b"}}},
		"cycle through a chain": {"x": {Coupling: "sum", Inputs: []string{"y@pod:b"}}, "y": {Coupling: "sum", Inputs: []string{"z@pod:b"}}, "z": {Coupling: "sum", Inputs: []string{"x@pod:b", in[0]}}},
	}
	for name, props := range cases {
		if err := base(props).Validate(); err == nil {
			t.Errorf("%s: accepted", name)
		}
	}
	ok := base(map[string]PropertySpec{
		"x": {Coupling: "sum", Inputs: []string{"y@pod:b"}},
		"y": {Coupling: "logistic", Inputs: in, K: 0.1},
	})
	if err := ok.Validate(); err != nil {
		t.Errorf("an acyclic chain is refused: %v", err)
	}
	if _, err := NewSystemScript("sim", base(cases["cycle of two"]), time.Now()); err == nil {
		t.Error("NewSystemScript accepted a cycle")
	}
}

// TestSubjectMechanismDoesNotLeak: a coupled property's mechanism tag and its
// coupling parameters are ground truth and reach no sample. The samples are
// identical with the tags stripped, and none names the mechanism, the coupling or
// an input.
func TestSubjectMechanismDoesNotLeak(t *testing.T) {
	tagged := loadContention(t)
	stripped := loadContention(t)
	n := 0
	for i := range stripped.Subjects {
		for name, p := range stripped.Subjects[i].Properties {
			if p.Mechanism != "" {
				n++
			}
			p.Mechanism = ""
			stripped.Subjects[i].Properties[name] = p
		}
	}
	if n == 0 {
		t.Fatal("testdata/contention.json carries no subject mechanism tags")
	}
	start := time.Unix(1_700_000_000, 0)
	a, _ := NewSystemScript("sim", tagged, start)
	b, _ := NewSystemScript("sim", stripped, start)
	if !reflect.DeepEqual(a.AvailableMetrics(), b.AvailableMetrics()) {
		t.Error("available metrics differ once the tags are stripped")
	}
	for tick := 0; tick < 30; tick++ {
		sa, _ := a.Collect()
		sb, _ := b.Collect()
		ja, _ := json.Marshal(sa)
		jb, _ := json.Marshal(sb)
		if string(ja) != string(jb) {
			t.Fatalf("tick %d: samples differ once the tags are stripped", tick+1)
		}
		// quoted: the metric cpu_contention_ratio is not the tag "contention"
		for _, bad := range []string{`"contention"`, "mechanism", "inputs", "coupling", "theta"} {
			if strings.Contains(string(ja), bad) {
				t.Errorf("tick %d: a sample names %q", tick+1, bad)
			}
		}
	}
}
