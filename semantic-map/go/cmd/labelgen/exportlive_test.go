package main

import (
	"bufio"
	"bytes"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"testing"
	"time"

	"github.com/DiyazY/di-agent/pkg/semmap"
	"github.com/DiyazY/di-agent/pkg/spec"
)

// liveStart is runScenario's start: the session's t0.
var liveStart = time.Date(2026, 1, 1, 0, 0, 0, 0, time.UTC)

// liveSession runs one scenario as a live agent with the capture backend would run
// it, writing the journal and the capture directory, and returns their paths.
func liveSession(t *testing.T, sf scenarioFile) (journal, capture string) {
	t.Helper()
	dom, ref, err := loadDomain("")
	if err != nil {
		t.Fatal(err)
	}
	root := t.TempDir()
	run := &liveRun{captureDir: filepath.Join(root, "capture"), journalDir: filepath.Join(root, "persist")}
	if _, err := runScenario(sf, Options{Domain: dom, DomainRef: ref, MaxPairs: 4096, live: run}); err != nil {
		t.Fatal(err)
	}
	return filepath.Join(run.journalDir, "journal.ndjson"), run.captureDir
}

func liveOptions(sf scenarioFile, journal []string, capture, out string) LiveOptions {
	d := spec.Default().Loops.Review
	return LiveOptions{Session: sf.Scenario.Name, Journal: journal, CaptureDir: capture, T0: liveStart,
		Rules: d.Rules, Renderer: d.Renderer, Out: out}
}

func readJSONL[T any](t *testing.T, path string) []T {
	t.Helper()
	f, err := os.Open(path)
	if os.IsNotExist(err) {
		return nil
	}
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	var out []T
	sc := bufio.NewScanner(f)
	sc.Buffer(nil, 1<<24)
	for sc.Scan() {
		var v T
		if err := json.Unmarshal(sc.Bytes(), &v); err != nil {
			t.Fatal(err)
		}
		out = append(out, v)
	}
	return out
}

// comparable is a record with what only a simulated export knows (the source, the
// family and seed, the labels, the stratum, the domain spec) blanked. The structural
// h1_stratum stays: both exports must write the same one.
func comparable(r Record) string {
	r.Source, r.Family, r.Seed, r.Label, r.LabelReverse, r.Stratum, r.DomainSHA256 = "", "", 0, "", "", "", ""
	b, _ := json.Marshal(r)
	return string(b)
}

// TestExportLiveMatchesExport: a scenario run as a live agent with the capture
// backend, exported from its journal and capture directory, gives labelgen
// export's records for the same scenario field for field (but for source, labels
// and the rest only a simulation knows), its later reviews, its snapshot ids, and
// snapshots whose tools answer byte for byte as the live map did at that moment.
func TestExportLiveMatchesExport(t *testing.T) {
	files, err := scenarioFiles([]string{generatedScenarios})
	if err != nil {
		t.Fatal(err)
	}
	dom, ref, err := loadDomain("")
	if err != nil {
		t.Fatal(err)
	}
	// One scenario of each family.
	seen := map[string]bool{}
	var picked []scenarioFile
	for _, sf := range files {
		if !seen[sf.Family] {
			seen[sf.Family] = true
			picked = append(picked, sf)
		}
	}
	compared, snaps, calls := 0, 0, 0
	for _, sf := range picked {
		// The simulated export, with every served tool's live answer at each review moment.
		live := map[string]map[toolCall]string{}
		simOut := t.TempDir()
		opt := Options{Out: simOut, Domain: dom, DomainRef: ref, MaxPairs: 4096}
		opt.onSnapshot = func(sm *semmap.SemanticMap, id string, _ []byte) {
			answers := map[toolCall]string{}
			for _, c := range callsFor(sm.State()) {
				answers[c] = liveCall(sm, c)
			}
			live[id] = answers
		}
		sum, err := Export([]scenarioFile{sf}, opt)
		if err != nil {
			t.Fatal(err)
		}
		fc := sum.Families[sf.Family]
		var sim []Record
		for _, tier := range []string{"tier0", "tier1"} {
			sim = append(sim, readJSONL[Record](t, filepath.Join(simOut, tier, "candidates.jsonl"))...)
		}
		simReviews := readJSONL[ReviewRecord](t, filepath.Join(simOut, "reviews", "candidates.jsonl"))

		journal, capture := liveSession(t, sf)
		out := t.TempDir()
		ls, err := ExportLive(liveOptions(sf, []string{journal}, capture, out))
		if err != nil {
			t.Fatalf("%s: %v", sf.Path, err)
		}
		recs := readJSONL[LiveRecord](t, filepath.Join(out, "records.jsonl"))
		revs := readJSONL[LiveReviewRecord](t, filepath.Join(out, "reviews.jsonl"))
		if len(recs) != len(sim)+fc.Unlabelled || len(revs) != len(simReviews)+fc.UnlabelledReviews {
			t.Errorf("%s: %d records and %d later reviews; the simulated export has %d (+%d unlabelled) and %d (+%d)",
				sf.Path, len(recs), len(revs), len(sim), fc.Unlabelled, len(simReviews), fc.UnlabelledReviews)
		}
		g := ls.Gaps
		if g.ReviewsOutsideCycles+g.MissingSnapshots+g.InconsistentSnapshots+g.Tier1WithoutCapture != 0 {
			t.Errorf("%s: gaps %+v; want none from an in-process run", sf.Path, g)
		}
		if ls.RenderingsChecked["capture"] == 0 || ls.RenderingsChecked["capture"] != ls.RenderingsChecked["journal"] {
			t.Errorf("%s: renderings checked %v; want every tier 1 rendering checked against both", sf.Path, ls.RenderingsChecked)
		}
		byID := map[string]LiveRecord{}
		for _, r := range recs {
			if r.Source != LiveSource || r.Label != Unassigned || r.Session != sf.Scenario.Name || r.Family != LiveFamily {
				t.Errorf("%s: source %q, label %q, session %q, family %q", r.ID, r.Source, r.Label, r.Session, r.Family)
			}
			byID[r.ID] = r
		}
		for _, s := range sim {
			r, ok := byID[s.ID]
			if !ok {
				t.Errorf("%s: no live record", s.ID)
				continue
			}
			compared++
			if a, b := comparable(s), comparable(r.Record); a != b {
				t.Errorf("%s differs:\n sim  %.600s\n live %.600s", s.ID, a, b)
			}
		}
		revByKey := map[string]LiveReviewRecord{}
		for _, r := range revs {
			revByKey[fmt.Sprintf("%s#%d", r.ID, r.ReviewIndex)] = r
		}
		for _, s := range simReviews {
			r, ok := revByKey[fmt.Sprintf("%s#%d", s.ID, s.ReviewIndex)]
			if !ok {
				t.Errorf("%s review %d: no live review", s.ID, s.ReviewIndex)
				continue
			}
			compared++
			if comparable(s.Record) != comparable(r.Record) || s.Reproposal != r.Reproposal {
				t.Errorf("%s review %d differs (reproposal %v / %v)", s.ID, s.ReviewIndex, s.Reproposal, r.Reproposal)
			}
		}
		// Every simulated review moment is a live snapshot, and its tools answer as the
		// live map did.
		for id, answers := range live {
			b, err := os.ReadFile(filepath.Join(out, "snapshots", id+".json"))
			if err != nil {
				t.Errorf("%s: %v", id, err)
				continue
			}
			s, err := ParseSnapshot(b)
			if err != nil {
				t.Errorf("%s: %v", id, err)
				continue
			}
			snaps++
			for c, want := range answers {
				calls++
				got, err := s.Call(c.registry, c.tool, c.args)
				if err != nil || got != want {
					t.Errorf("%s %s %s(%s): live %.200s, captured %.200s (%v)", id, c.registry, c.tool, c.args, want, got, err)
				}
			}
		}
		// The same inputs give the same bytes.
		again := t.TempDir()
		if _, err := ExportLive(liveOptions(sf, []string{journal}, capture, again)); err != nil {
			t.Fatal(err)
		}
		a, b := outputFiles(t, out), outputFiles(t, again)
		if len(a) != len(b) {
			t.Errorf("%s: %d files, then %d", sf.Path, len(a), len(b))
		}
		for name, data := range a {
			if !bytes.Equal(data, b[name]) {
				t.Errorf("%s: %s differs between two exports of the same session", sf.Path, name)
			}
		}
	}
	if compared < 50 || snaps < 5 || calls < 500 {
		t.Fatalf("%d records, %d snapshots, %d tool calls compared; want the scenarios' reviews", compared, snaps, calls)
	}
	t.Logf("%d scenarios: %d records and reviews, %d snapshots, %d tool calls compared", len(picked), compared, snaps, calls)
}

// TestExportLiveNeedsAnUnbrokenJournal: a journal split across two generations
// exports as the whole; one missing a line, missing its oldest generation, or with
// a damaged line is refused.
func TestExportLiveNeedsAnUnbrokenJournal(t *testing.T) {
	files, err := scenarioFiles([]string{generatedScenarios})
	if err != nil {
		t.Fatal(err)
	}
	sf := files[0]
	journal, capture := liveSession(t, sf)
	whole := t.TempDir()
	if _, err := ExportLive(liveOptions(sf, []string{journal}, capture, whole)); err != nil {
		t.Fatal(err)
	}
	raw, err := os.ReadFile(journal)
	if err != nil {
		t.Fatal(err)
	}
	lines := strings.SplitAfter(string(raw), "\n")
	if lines[len(lines)-1] == "" {
		lines = lines[:len(lines)-1]
	}
	if len(lines) < 10 {
		t.Fatalf("%d journal lines", len(lines))
	}
	half := len(lines) / 2
	dir := t.TempDir()
	write := func(name string, ls []string) string {
		p := filepath.Join(dir, name)
		if err := os.WriteFile(p, []byte(strings.Join(ls, "")), 0o644); err != nil {
			t.Fatal(err)
		}
		return p
	}
	cur, old := write("journal.ndjson", lines[half:]), write("journal.ndjson.1", lines[:half])
	split := t.TempDir()
	if _, err := ExportLive(liveOptions(sf, []string{cur, old}, capture, split)); err != nil {
		t.Fatal(err)
	}
	a, b := outputFiles(t, whole), outputFiles(t, split)
	for name, data := range a {
		if name == "summary.json" {
			continue // names the files read
		}
		if !bytes.Equal(data, b[name]) {
			t.Errorf("%s differs when the journal is split across two generations", name)
		}
	}

	refused := func(what string, journal []string, want string) {
		t.Helper()
		_, err := ExportLive(liveOptions(sf, journal, capture, t.TempDir()))
		if err == nil || !strings.Contains(err.Error(), want) {
			t.Errorf("%s: error %v; want one saying %q", what, err, want)
		}
	}
	gap := append(append([]string{}, lines[:half]...), lines[half+1:]...)
	refused("a line missing", []string{write("gap.ndjson", gap)}, "missing")
	refused("the oldest generation missing", []string{cur}, "does not reach back")
	bad := append([]string{}, lines...)
	bad[half] = strings.Replace(bad[half], `"seq":`, `"seq": `, 1)
	refused("a damaged line", []string{write("bad.ndjson", bad)}, "does not verify")
}

// TestJournalContinuityFixtures holds export-live's continuity rule (readJournal,
// verifySequence) to the verdicts in testdata/journals, which the real set's session
// gate (ladder-study/realset/validate.py check_journal) is held to as well: a session
// the gate passes is one export-live accepts.
func TestJournalContinuityFixtures(t *testing.T) {
	cases, err := filepath.Glob(filepath.Join("testdata", "journals", "*"))
	if err != nil || len(cases) == 0 {
		t.Fatalf("no journal fixtures: %v", err)
	}
	for _, dir := range cases {
		b, err := os.ReadFile(filepath.Join(dir, "expect.json"))
		if err != nil {
			t.Fatal(err)
		}
		var want struct {
			ExportLive bool   `json:"export_live"`
			Validate   bool   `json:"validate"`
			Why        string `json:"why"`
		}
		if err := json.Unmarshal(b, &want); err != nil {
			t.Fatal(err)
		}
		if want.Validate && !want.ExportLive {
			t.Errorf("%s: the gate may not pass a journal export-live refuses", dir)
		}
		files, _ := filepath.Glob(filepath.Join(dir, "journal", "journal.ndjson*"))
		// reversed: the generations' order on the command line does not matter
		sort.Sort(sort.Reverse(sort.StringSlice(files)))
		lines, _, err := readJournal(files, "")
		if err == nil {
			_, err = verifySequence(lines)
		}
		if got := err == nil; got != want.ExportLive {
			t.Errorf("%s (%s): export-live accepts: %v (%v); want %v", filepath.Base(dir), want.Why, got, err, want.ExportLive)
		}
	}
}

// TestExportLiveToleratesALostCycleLine: a cycle line the capture lost (the cap, a
// failed write) and a torn line before the last are gaps, not a broken session. The
// lost cycle's reviews fall in no cycle line's range (the next line's seq_from says
// where its own cycle began), so they are counted outside cycles rather than
// attributed to the next cycle, whose review count still matches the journal.
func TestExportLiveToleratesALostCycleLine(t *testing.T) {
	files, err := scenarioFiles([]string{generatedScenarios})
	if err != nil {
		t.Fatal(err)
	}
	sf := files[0]
	journal, capture := liveSession(t, sf)
	whole, err := ExportLive(liveOptions(sf, []string{journal}, capture, t.TempDir()))
	if err != nil {
		t.Fatal(err)
	}
	raw, err := os.ReadFile(filepath.Join(capture, "index.jsonl"))
	if err != nil {
		t.Fatal(err)
	}
	lines := strings.SplitAfter(string(raw), "\n")
	var cycles []int
	lost := 0
	for i, l := range lines {
		if strings.HasPrefix(l, `{"kind":"cycle"`) {
			cycles = append(cycles, i)
		}
	}
	if len(cycles) < 3 {
		t.Fatalf("%d cycle lines; want a few", len(cycles))
	}
	drop := cycles[len(cycles)/2]
	var cl struct {
		SeqFrom uint64 `json:"seq_from"`
		Reviews int    `json:"reviews"`
	}
	if err := json.Unmarshal([]byte(lines[drop]), &cl); err != nil || cl.SeqFrom == 0 || cl.Reviews == 0 {
		t.Fatalf("cycle line %q: seq_from %d, reviews %d (%v); want both", lines[drop], cl.SeqFrom, cl.Reviews, err)
	}
	lost = cl.Reviews
	// the dropped cycle line's place takes a torn line: half a review line, no newline
	// of its own, and the next line after it
	torn := lines[drop-1][:len(lines[drop-1])/2]
	edited := append(append(append([]string{}, lines[:drop]...), torn+"\n"), lines[drop+1:]...)
	dir := filepath.Join(t.TempDir(), "capture")
	if err := os.MkdirAll(filepath.Join(dir, "snapshots"), 0o755); err != nil {
		t.Fatal(err)
	}
	snaps, _ := filepath.Glob(filepath.Join(capture, "snapshots", "*.json"))
	for _, p := range snaps {
		b, _ := os.ReadFile(p)
		if err := os.WriteFile(filepath.Join(dir, "snapshots", filepath.Base(p)), b, 0o644); err != nil {
			t.Fatal(err)
		}
	}
	if err := os.WriteFile(filepath.Join(dir, "index.jsonl"), []byte(strings.Join(edited, "")), 0o644); err != nil {
		t.Fatal(err)
	}
	got, err := ExportLive(liveOptions(sf, []string{journal}, dir, t.TempDir()))
	if err != nil {
		t.Fatalf("a lost cycle line and a torn line refused the session: %v", err)
	}
	if got.Capture.TornLines != 1 || got.Capture.CycleLines != whole.Capture.CycleLines-1 {
		t.Errorf("torn %d, cycle lines %d; want 1 and %d", got.Capture.TornLines, got.Capture.CycleLines, whole.Capture.CycleLines-1)
	}
	if want := whole.Gaps.ReviewsOutsideCycles + lost; got.Gaps.ReviewsOutsideCycles != want {
		t.Errorf("reviews outside cycles %d; want %d (the lost cycle's %d)", got.Gaps.ReviewsOutsideCycles, want, lost)
	}
	if got.Decisions != whole.Decisions {
		t.Errorf("%d decisions read; want %d", got.Decisions, whole.Decisions)
	}
}
