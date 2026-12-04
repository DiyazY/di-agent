package minimal_test

import (
	"encoding/json"
	"fmt"
	"math"
	"math/rand"
	"testing"
	"time"

	"github.com/DiyazY/di-agent/internal/minimal"
	"github.com/DiyazY/di-agent/pkg/types"
)

// TestMICorrelationProposer_Deterministic: the same readings and construct values give
// the same history, candidate for candidate and number for number. The folds a reading
// or construct value triggers, the pairs it admits and the pairs a pass drops once
// followed map iteration; since a fold can move the Benjamini–Hochberg bar and emit a
// candidate, the bar each candidate carried, which candidates passed and in what order
// differed run to run.
func TestMICorrelationProposer_Deterministic(t *testing.T) {
	run := func() string {
		p := minimal.NewMICorrelationProposer(nil, 0.8, 10, 60, 0)
		p.SetLogger(func(string, ...any) {})
		rng := rand.New(rand.NewSource(7))
		start := time.Unix(1_700_000_000, 0)
		rng01 := &[2]float64{0, 1}
		const subjects = 8
		for tick := 0; tick < 300; tick++ {
			at := start.Add(time.Duration(tick) * 10 * time.Second)
			var total float64
			for i := 0; i < subjects; i++ {
				v := 0.05 + 0.04*math.Sin(2*math.Pi*float64(tick)/float64(20+7*i)) + rng.NormFloat64()*0.01
				total += v
				sub := fmt.Sprintf("pod:%d", i)
				_ = p.ObserveProperty(types.PropertyReading{ID: "cpu@" + sub, Subject: sub, Value: v, At: at, Range: rng01})
			}
			for j, id := range []string{"pressure", "load", "steal", "io"} {
				v := math.Min(1, total*float64(j+1)/4+rng.NormFloat64()*0.02)
				_ = p.ObserveProperty(types.PropertyReading{ID: id, Value: v, At: at, Range: rng01})
			}
			for c := 0; c < 4; c++ {
				_ = p.ObserveConstruct(fmt.Sprintf("C%d", c), total*float64(c+1)/8+rng.NormFloat64()*0.01)
			}
		}
		h, err := p.GetHistory()
		if err != nil {
			t.Fatal(err)
		}
		b, err := json.Marshal(h)
		if err != nil {
			t.Fatal(err)
		}
		return string(b)
	}
	want := run()
	if want == "null" || want == "[]" {
		t.Fatal("no candidates; the test needs some to compare")
	}
	for i := 2; i <= 20; i++ {
		if got := run(); got != want {
			t.Fatalf("run %d's history differs from run 1's", i)
		}
	}
}
