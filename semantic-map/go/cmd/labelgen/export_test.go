package main

import (
	"bufio"
	"bytes"
	"encoding/json"
	"io"
	"io/fs"
	"log"
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/DiyazY/di-agent/internal/scripted"
)

func TestMain(m *testing.M) {
	time.Local = time.UTC // as main sets it
	log.SetOutput(io.Discard)
	code := m.Run()
	if generated.dir != "" {
		os.RemoveAll(generated.dir)
	}
	os.Exit(code)
}

func exportConfounded(t *testing.T) (string, *Summary) {
	t.Helper()
	files, err := scenarioFiles([]string{filepath.Join("..", "..", "..", "scenarios", "confounded.json")})
	if err != nil {
		t.Fatal(err)
	}
	dom, ref, err := loadDomain("")
	if err != nil {
		t.Fatal(err)
	}
	out := t.TempDir()
	sum, err := Export(files, Options{Out: out, SplitByFamily: true, Domain: dom, DomainRef: ref, MaxPairs: 4096})
	if err != nil {
		t.Fatal(err)
	}
	return out, sum
}

func readRecords(t *testing.T, path string) []Record {
	t.Helper()
	f, err := os.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	var out []Record
	sc := bufio.NewScanner(f)
	sc.Buffer(nil, 1<<24)
	for sc.Scan() {
		var r Record
		if err := json.Unmarshal(sc.Bytes(), &r); err != nil {
			t.Fatal(err)
		}
		out = append(out, r)
	}
	return out
}

func TestExportConfoundedEndToEnd(t *testing.T) {
	out, sum := exportConfounded(t)
	fc := sum.Families["scenarios"]
	if fc == nil || fc.Scenarios != 1 || fc.Tier1 == 0 {
		t.Fatalf("summary %+v; want one scenario in family \"scenarios\" with tier-1 records", fc)
	}
	recs := readRecords(t, filepath.Join(out, "tier1", "scenarios.jsonl"))
	byID := map[string]Record{}
	for _, r := range recs {
		byID[r.CandidateID] = r
		if r.Tier0.Settled {
			t.Errorf("%s is in tier1 but tier 0 settled it", r.CandidateID)
		}
		if r.Renderer != "text-v2" || r.Rendering == "" || r.SnapshotID == "" {
			t.Errorf("%s: renderer %q, rendering %d bytes, snapshot %q", r.CandidateID, r.Renderer, len(r.Rendering), r.SnapshotID)
		}
		if _, err := os.Stat(filepath.Join(out, "snapshots", r.SnapshotID+".json")); err != nil {
			t.Errorf("%s: %v", r.CandidateID, err)
		}
		if r.Undirected != (r.LabelReverse != "") {
			t.Errorf("%s: undirected=%v but label_reverse=%q", r.CandidateID, r.Undirected, r.LabelReverse)
		}
	}
	for id, want := range map[string]string{
		"cpu_utilization@pod:a->pressure":       "causal",
		"io_wait@pod:b->pressure":               "confounded",
		"cpu_utilization@pod:a<->io_wait@pod:b": "confounded",
	} {
		r, ok := byID[id]
		if !ok {
			t.Errorf("no tier-1 record for %s (have %d records)", id, len(recs))
			continue
		}
		if r.Label != want {
			t.Errorf("%s labelled %s; want %s", id, r.Label, want)
		}
	}
	// The rendering is the renderer's, of the evidence recorded beside it.
	r := byID["cpu_utilization@pod:a->pressure"]
	if !bytes.Contains([]byte(r.Rendering), []byte("Source: cpu_utilization@pod:a — a property of pod:a")) {
		t.Errorf("rendering does not describe the source:\n%s", r.Rendering)
	}

	var snap Snapshot
	b, err := os.ReadFile(filepath.Join(out, "snapshots", r.SnapshotID+".json"))
	if err != nil {
		t.Fatal(err)
	}
	if err := json.Unmarshal(b, &snap); err != nil {
		t.Fatal(err)
	}
	if snap.SnapshotID != r.SnapshotID || len(snap.State.Properties) == 0 || len(snap.Candidates) == 0 ||
		snap.Explanations["cpu_utilization@pod:a"] == "" {
		t.Errorf("snapshot %s lacks what the tools read: %d properties, %d candidates, explanation %q",
			snap.SnapshotID, len(snap.State.Properties), len(snap.Candidates), snap.Explanations["cpu_utilization@pod:a"])
	}
}

// generatedScenarios is a few scenarios of each family from ladder-study/gen, with
// the opaque names it gives them.
const generatedScenarios = "testdata/scenarios"

// families is ladder-study/gen's family names, which must not reach what a reviewer
// reads.
var families = []string{"linear", "saturation", "confounded", "decoupled", "churn", "twin", "lagged"}

func exportGenerated(t *testing.T) (string, *Summary) {
	t.Helper()
	out := t.TempDir()
	sum, err := exportGeneratedTo(out)
	if err != nil {
		t.Fatal(err)
	}
	return out, sum
}

func exportGeneratedTo(out string) (*Summary, error) {
	files, err := scenarioFiles([]string{generatedScenarios})
	if err != nil {
		return nil, err
	}
	dom, ref, err := loadDomain("")
	if err != nil {
		return nil, err
	}
	return Export(files, Options{Out: out, Domain: dom, DomainRef: ref, MaxPairs: 4096})
}

// generated is one export of the generated scenarios, shared by the tests that only
// read it. Under the race detector one export takes ~25 s on a laptop and more on a CI
// runner, and the package has to finish inside CI's 5-minute test timeout.
var generated struct {
	once sync.Once
	dir  string
	sum  *Summary
	err  error
}

func sharedExport(t *testing.T) (string, *Summary) {
	t.Helper()
	generated.once.Do(func() {
		if generated.dir, generated.err = os.MkdirTemp("", "labelgen-export-"); generated.err == nil {
			generated.sum, generated.err = exportGeneratedTo(generated.dir)
		}
	})
	if generated.err != nil {
		t.Fatal(generated.err)
	}
	return generated.dir, generated.sum
}

func outputFiles(t *testing.T, root string) map[string][]byte {
	t.Helper()
	m := map[string][]byte{}
	err := filepath.WalkDir(root, func(p string, d fs.DirEntry, err error) error {
		if err != nil || d.IsDir() {
			return err
		}
		rel, err := filepath.Rel(root, p)
		if err != nil {
			return err
		}
		m[rel], err = os.ReadFile(p)
		return err
	})
	if err != nil {
		t.Fatal(err)
	}
	return m
}

// TestExportIsDeterministic: the proposer's folds, admissions and emissions once
// followed map iteration, so the bar, and from it which candidates passed and when
// they were reviewed, differed between runs over the same scenarios. The shared export
// is run 1; a fresh export is run 2.
func TestExportIsDeterministic(t *testing.T) {
	const runs = 2
	first, _ := sharedExport(t)
	want := outputFiles(t, first)
	if len(want) < 10 {
		t.Fatalf("%d output files; want tiers, reviews, snapshots and a summary", len(want))
	}
	for run := 2; run <= runs; run++ {
		out, _ := exportGenerated(t)
		got := outputFiles(t, out)
		if len(got) != len(want) {
			t.Errorf("run %d wrote %d files; run 1 wrote %d", run, len(got), len(want))
		}
		for name, b := range want {
			if !bytes.Equal(b, got[name]) {
				t.Errorf("run %d: %s differs from run 1", run, name)
			}
		}
	}
}

// explicitFields are the fields that may name a family: the family field of a record
// or snapshot, and a record's ground-truth labels, one of which ("confounded") is
// also a family's name. Neither is shown to a reviewer.
var explicitFields = regexp.MustCompile(`"(family|label|label_reverse)":"[^"]*"`)

// TestExportDoesNotNameTheFamily: nothing a reviewer reads — a rendering, a
// property's source, a snapshot, an Explain text, an id — names the scenario's
// family. Checked over every output byte but the explicit fields and the summary,
// which counts by family and label.
func TestExportDoesNotNameTheFamily(t *testing.T) {
	out, _ := sharedExport(t)
	for name, b := range outputFiles(t, out) {
		if name == "summary.json" {
			continue
		}
		b = explicitFields.ReplaceAll(b, nil)
		for _, f := range families {
			if i := bytes.Index(b, []byte(f)); i >= 0 {
				lo, hi := max(0, i-60), min(len(b), i+60)
				t.Errorf("%s names family %s: ...%s...", name, f, b[lo:hi])
			}
		}
		if strings.Contains(name, "/") {
			for _, f := range families {
				if strings.Contains(name, f) {
					t.Errorf("output file %s names family %s", name, f)
				}
			}
		}
	}
}

// TestExportRecords: every written record is labelled, carries its source, the
// domain's sha256 and an id unique across scenarios; later reviews go to reviews/
// with their index.
func TestExportRecords(t *testing.T) {
	out, sum := sharedExport(t)
	if sum.Domain.SHA256 == "" || !filepath.IsAbs(sum.Domain.Path) {
		t.Fatalf("summary domain %+v; want the resolved path and its sha256", sum.Domain)
	}
	ids := map[string]bool{}
	reviews := 0
	for _, fc := range sum.Families {
		reviews += fc.Reviews
	}
	// The scripted collector emits only scenario properties and the proposer pairs
	// only observed ones, so nothing here is unlabelled in practice; were anything,
	// it would be counted rather than written, which check verifies.
	check := func(r Record, where string) {
		if r.Label == Unlabelled || r.Label == "" || (r.Undirected && (r.LabelReverse == "" || r.LabelReverse == Unlabelled)) {
			t.Errorf("%s: %s written with label %q / %q", where, r.ID, r.Label, r.LabelReverse)
		}
		if r.Stratum == "" {
			t.Errorf("%s: %s has no stratum", where, r.ID)
		}
		if want := string(scripted.H1StratumOf(r.From, r.To)); r.H1Stratum != want {
			t.Errorf("%s: %s h1_stratum %q; want %q", where, r.ID, r.H1Stratum, want)
		}
		if r.Source != RecordSource || r.DomainSHA256 != sum.Domain.SHA256 {
			t.Errorf("%s: %s source %q, domain_sha256 %q", where, r.ID, r.Source, r.DomainSHA256)
		}
		if r.ID != r.Scenario+"/"+r.CandidateID || !strings.HasPrefix(r.Scenario, "s-") {
			t.Errorf("%s: id %q, scenario %q", where, r.ID, r.Scenario)
		}
	}
	for _, tier := range []string{"tier0", "tier1"} {
		path := filepath.Join(out, tier, "candidates.jsonl")
		if _, err := os.Stat(path); err != nil {
			continue
		}
		for _, r := range readRecords(t, path) {
			check(r, tier)
			if ids[r.ID] {
				t.Errorf("%s: id %s is not unique", tier, r.ID)
			}
			ids[r.ID] = true
		}
	}
	f, err := os.Open(filepath.Join(out, "reviews", "candidates.jsonl"))
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	sc := bufio.NewScanner(f)
	sc.Buffer(nil, 1<<24)
	n := 0
	for sc.Scan() {
		var r ReviewRecord
		if err := json.Unmarshal(sc.Bytes(), &r); err != nil {
			t.Fatal(err)
		}
		n++
		check(r.Record, "reviews")
		if r.ReviewIndex < 1 {
			t.Errorf("reviews: %s has review_index %d; the first review is the tier record", r.ID, r.ReviewIndex)
		}
	}
	if n == 0 || n != reviews {
		t.Errorf("%d review lines; summary counts %d", n, reviews)
	}
}

func TestExportSettlesCompositionAtTier0(t *testing.T) {
	// The node total carries the subject's metric name, which is what makes the
	// proposer call the pair composition and the composition rule confirm it.
	dir := t.TempDir()
	sc := `{"name": "comp", "family": "composition", "seed": 9, "tick_seconds": 10, "duration_seconds": 900, "noise": 0.01,
	  "node": {"cpu_utilization": {"coupling": "sum", "base": 0.1, "of": "cpu_utilization"}},
	  "subjects": [{"id": "pod:a", "arrive": 0,
	    "properties": {"cpu_utilization": {"pattern": "sine", "min": 0.1, "max": 0.6, "period": 600}}}]}`
	path := filepath.Join(dir, "comp.json")
	if err := os.WriteFile(path, []byte(sc), 0o644); err != nil {
		t.Fatal(err)
	}
	files, err := scenarioFiles([]string{dir})
	if err != nil {
		t.Fatal(err)
	}
	out := t.TempDir()
	sum, err := Export(files, Options{Out: out, SplitByFamily: true, MaxPairs: 4096})
	if err != nil {
		t.Fatal(err)
	}
	if fc := sum.Families["composition"]; fc == nil || fc.Tier0 == 0 {
		t.Fatalf("summary %+v; want a tier-0 record in family composition", sum.Families)
	}
	var found bool
	for _, r := range readRecords(t, filepath.Join(out, "tier0", "composition.jsonl")) {
		if r.CandidateID != "cpu_utilization@pod:a->cpu_utilization" {
			continue
		}
		found = true
		if r.Kind != "composition" || r.Label != "composition" ||
			r.Tier0 != (Tier0{Settled: true, Rule: "composition", Action: "confirm", Why: r.Tier0.Why}) {
			t.Errorf("record %+v; want kind and label composition, settled by the composition rule", r)
		}
	}
	if !found {
		t.Error("no tier-0 record for cpu_utilization@pod:a->cpu_utilization")
	}
}

// TestMechanismDoesNotLeak: the generator's mechanism tags (Coupling.Mechanism) are
// ground truth for the stratum and must reach nothing a reviewer or a tool reads.
// Exporting the same scenarios with the tags stripped gives byte-identical snapshots
// and records identical but for the stratum, and no output byte but a stratum names
// the field.
func TestMechanismDoesNotLeak(t *testing.T) {
	var paths []string
	for _, fam := range []string{"linear", "decoupled", "churn"} {
		matches, err := filepath.Glob(filepath.Join(generatedScenarios, fam, "*.json"))
		if err != nil || len(matches) == 0 {
			t.Fatalf("%s: %v (%d files)", fam, err, len(matches))
		}
		paths = append(paths, matches[0])
	}
	// Pod -> pod contention: subject properties coupled to another pod's, with their own
	// mechanism tags (the generator draws it inside a family, not as one).
	paths = append(paths, filepath.Join(generatedScenarios, "linear", "1005.json"))
	stripped := t.TempDir()
	tagged, subjectTagged := 0, 0
	for _, p := range paths {
		b, err := os.ReadFile(p)
		if err != nil {
			t.Fatal(err)
		}
		var sc map[string]any
		if err := json.Unmarshal(b, &sc); err != nil {
			t.Fatal(err)
		}
		for _, c := range sc["node"].(map[string]any) {
			if _, ok := c.(map[string]any)["mechanism"]; ok {
				tagged++
			}
			delete(c.(map[string]any), "mechanism")
		}
		// A coupled subject property (contention) carries a mechanism tag too.
		subjects, _ := sc["subjects"].([]any)
		for _, s := range subjects {
			props, _ := s.(map[string]any)["properties"].(map[string]any)
			for _, c := range props {
				if _, ok := c.(map[string]any)["mechanism"]; ok {
					subjectTagged++
				}
				delete(c.(map[string]any), "mechanism")
			}
		}
		out, err := json.Marshal(sc)
		if err != nil {
			t.Fatal(err)
		}
		dir := filepath.Join(stripped, filepath.Base(filepath.Dir(p)))
		if err := os.MkdirAll(dir, 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(dir, filepath.Base(p)), out, 0o644); err != nil {
			t.Fatal(err)
		}
	}
	if tagged == 0 || subjectTagged == 0 {
		t.Fatalf("%d node and %d subject-property mechanism tags; want both (testdata/scenarios/linear/1005.json)",
			tagged, subjectTagged)
	}
	export := func(args []string) map[string][]byte {
		files, err := scenarioFiles(args)
		if err != nil {
			t.Fatal(err)
		}
		out := t.TempDir()
		if _, err := Export(files, Options{Out: out, Domain: nil, DomainRef: DomainRef{Path: "none"}, MaxPairs: 4096}); err != nil {
			t.Fatal(err)
		}
		return outputFiles(t, out)
	}
	with, without := export(paths), export([]string{stripped})
	stratum := regexp.MustCompile(`"stratum":"[^"]*"`)
	strata := map[string]bool{}
	for name, b := range with {
		for _, m := range stratum.FindAll(b, -1) {
			strata[string(m)] = true
		}
		if name == "summary.json" {
			continue // counts by stratum
		}
		if bytes.Contains(stratum.ReplaceAll(b, nil), []byte("mechanism")) {
			t.Errorf("%s names the mechanism field", name)
		}
		if !bytes.Equal(stratum.ReplaceAll(b, nil), stratum.ReplaceAll(without[name], nil)) {
			t.Errorf("%s differs once the mechanism tags are stripped", name)
		}
	}
	if len(with) != len(without) {
		t.Errorf("%d output files with tags, %d without", len(with), len(without))
	}
	if len(strata) < 3 {
		t.Errorf("strata %v; want several", strata)
	}
}
