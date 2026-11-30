package scripted

import "testing"

func TestStratumOf(t *testing.T) {
	neg := -1.0
	sine := func(period int) PropertySpec {
		return PropertySpec{Pattern: "sine", Min: 0.05, Max: 0.3, Period: period}
	}
	sc := Scenario{Name: "strata", TickSeconds: 10, DurationSeconds: 3600,
		Node: map[string]Coupling{
			"cpu_utilization":        {Coupling: "sum", Base: 0.05, Of: "cpu_utilization", Mechanism: "total"},
			"memory_available_ratio": {Coupling: "sum", Base: 0.8, Of: "memory_utilization", Gain: &neg, Mechanism: "free_idle"},
			"cpu_pressure_ratio":     {Coupling: "logistic", Of: "cpu_utilization", Theta: 0.5, K: 0.3, Mechanism: "pod_obvious"},
			"io_pressure_ratio":      {Coupling: "logistic", Of: "memory_utilization", Base: 0.02, Theta: 0.5, K: 0.3, Mechanism: "pod_alternative"},
			"network_loss_ratio":     {Coupling: "logistic", Of: "ext_network_loss_ratio", Base: 0.01, Theta: 0.5, K: 0.3, Mechanism: "hidden_exact"},
			"cpu_steal_ratio":        {Coupling: "logistic", Of: "ext_cpu_steal_ratio", Base: 0.01, Theta: 0.5, K: 0.3, Mechanism: "hidden_other"},
		},
		Subjects: []SubjectSpec{
			// a request-driven pod: CPU and network receive on one schedule
			{ID: "pod:web", Arrive: 0, Properties: map[string]PropertySpec{
				"cpu_utilization": sine(300), "network_rx_bps": sine(300)}},
			{ID: "pod:db", Arrive: 0, Properties: map[string]PropertySpec{"memory_utilization": sine(420)}},
			{ID: "pod:net", Arrive: 0, Properties: map[string]PropertySpec{"network_rx_bps": sine(540)}},
			// hidden load on pod:net's phase; and hidden load of its own
			{ID: "ext:peer", Hidden: true, Arrive: -540, Properties: map[string]PropertySpec{"ext_network_loss_ratio": sine(540)}},
			{ID: "ext:vm", Hidden: true, Arrive: 0, Properties: map[string]PropertySpec{"ext_cpu_steal_ratio": sine(660)}},
		},
	}
	if err := sc.Validate(); err != nil {
		t.Fatal(err)
	}
	l := Labels(sc)
	cases := []struct {
		from, to   string
		undirected bool
		want       Stratum
	}{
		{"cpu_utilization@pod:web", "network_rx_bps@pod:web", true, StratumPodPod},
		{"memory_utilization@pod:db", "cpu_utilization@pod:web", false, StratumPodPod},
		{"cpu_utilization@pod:web", "cpu_utilization", false, StratumComposition},
		{"cpu_utilization", "cpu_utilization@pod:web", true, StratumComposition}, // the reverse order decides
		{"memory_utilization@pod:db", "memory_available_ratio", false, StratumIdentity},
		{"memory_available_ratio", "memory_utilization@pod:db", false, StratumIdentity},
		{"network_rx_bps@pod:net", "network_loss_ratio", false, StratumHiddenExact},
		{"network_rx_bps@pod:web", "network_loss_ratio", false, StratumHiddenOther},
		{"cpu_utilization@pod:web", "cpu_steal_ratio", false, StratumHiddenOther},
		{"memory_utilization@pod:db", "io_pressure_ratio", false, StratumAlternativeDriver},
		{"network_rx_bps@pod:web", "cpu_pressure_ratio", false, StratumSharedDriver},
		{"cpu_utilization@pod:web", "cpu_pressure_ratio", false, StratumPlain},
		{"memory_utilization@pod:db", "cpu_pressure_ratio", false, StratumPlain},
		{"cpu_utilization", "cpu_pressure_ratio", true, StratumPlain},
	}
	for _, c := range cases {
		label, rev := l[Pair{c.from, c.to}], Label("")
		if c.undirected {
			rev = l[Pair{c.to, c.from}]
		}
		if got := StratumOf(sc, c.from, c.to, label, rev, c.undirected); got != c.want {
			t.Errorf("%s -> %s (labels %s/%s): stratum %s; want %s", c.from, c.to, label, rev, got, c.want)
		}
	}
	// Without mechanism tags the hidden and alternative strata are not recognised.
	for name, c := range sc.Node {
		c.Mechanism = ""
		sc.Node[name] = c
	}
	if got := StratumOf(sc, "memory_utilization@pod:db", "io_pressure_ratio", LabelCausal, "", false); got != StratumPlain {
		t.Errorf("untagged alternative driver: %s; want plain", got)
	}
}
