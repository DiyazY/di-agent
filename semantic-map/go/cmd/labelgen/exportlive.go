package main

import (
	"bufio"
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"log"
	"os"
	"path/filepath"
	"regexp"
	"sort"
	"strconv"
	"strings"
	"time"

	"github.com/DiyazY/di-agent/internal/scripted"
	"github.com/DiyazY/di-agent/pkg/autonomy"
	"github.com/DiyazY/di-agent/pkg/spec"
	"github.com/DiyazY/di-agent/pkg/statemap"
	"github.com/DiyazY/di-agent/pkg/types"
)

// export-live turns a live agent's session into labelgen records: the agent's
// durable journal (journal.ndjson and its previous generation) holds every review
// decision with the evidence it read, and the capture backend's directory
// (autonomy.CaptureBackend) holds what tier 1 was given and the exact map at each
// review cycle. A record is rebuilt from the decision exactly as Export builds one
// from the live Evidence, its rendering checked against the captured one and the
// decision's own tier 1 text, its tier 0 outcome checked against the decision's
// answer, and its snapshot_id names the cycle's captured snapshot rewritten as a
// labelgen Snapshot.
//
// Labels are not assigned here: a real system has no coupling graph, and the
// study's label table (ladder-study/realset/labels.py) applies them. Every record
// is written with label "unassigned" and no stratum; its h1_stratum, which reads the
// ids alone (scripted.H1StratumOf), is written as the simulated export writes it.

// LiveSource is every export-live record's source.
const LiveSource = "real"

// LiveFamily is every export-live record's family.
const LiveFamily = "real"

// Unassigned is the label of every export-live record: labels.py assigns them.
const Unassigned = "unassigned"

// LiveOptions configures export-live.
type LiveOptions struct {
	Session    string
	Journal    []string // the journal's generations, in any order: journal.ndjson and journal.ndjson.1
	CaptureDir string   // loops.review.decision.capture_dir
	// Phases is the session's phases.jsonl, whose session start is t0. Empty: T0, or
	// when that is zero too, the first journal event's time.
	Phases   string
	T0       time.Time
	Rules    []string // the pinned tier 0 rules, in order
	Renderer string   // the pinned renderer
	Owner    string   // the agent's node id; empty: the journal's only owner
	Out      string
}

// LiveRecord is a candidate's first review in a live session: labelgen's Record and
// the session it came from. Config, the planted configuration, is labels.py's.
type LiveRecord struct {
	Record
	Session string `json:"session"`
}

// LiveReviewRecord is a later review in a live session.
type LiveReviewRecord struct {
	ReviewRecord
	Session string `json:"session"`
}

// LiveSummary is export-live's summary.json.
type LiveSummary struct {
	Session string       `json:"session"`
	T0      time.Time    `json:"t0"`
	Journal JournalRange `json:"journal"`
	Capture CaptureRange `json:"capture"`
	// Decisions counts the review decisions read; Candidates the distinct candidates.
	Decisions   int `json:"decisions"`
	Candidates  int `json:"candidates"`
	Records     int `json:"records"`
	Reviews     int `json:"reviews"`
	Reproposals int `json:"reproposals"`
	// Tier0 counts first reviews the rules settled, by rule; Tier1 the rest.
	Tier0     map[string]int `json:"tier0"`
	Tier1     int            `json:"tier1"`
	Snapshots int            `json:"snapshots"`
	// RenderingsChecked counts renderings found equal to the captured one
	// (capture) and to the decision's tier 1 text (journal).
	RenderingsChecked map[string]int `json:"renderings_checked"`
	Gaps              LiveGaps       `json:"gaps"`
}

// JournalRange is what the journal held.
type JournalRange struct {
	Files        []string           `json:"files"`
	Owner        string             `json:"owner"`
	Incarnations []IncarnationRange `json:"incarnations"`
	FirstAt      time.Time          `json:"first_at"`
	LastAt       time.Time          `json:"last_at"`
	Lines        int                `json:"lines"`
	ForeignLines int                `json:"foreign_lines"`
	// PartialTail is set when the current generation ends in an incomplete line:
	// an agent stopped mid-write. The event it held is after every complete one.
	PartialTail bool `json:"partial_tail"`
}

// IncarnationRange is one of the agent's lives in the journal: its sequence numbers
// ran unbroken from First to Last, counting the events and the decision-id tickets.
type IncarnationRange struct {
	Incarnation uint64 `json:"incarnation"`
	First       uint64 `json:"first_seq"`
	Last        uint64 `json:"last_seq"`
	Events      int    `json:"events"`
	Tickets     int    `json:"tickets"`
}

// CaptureRange is what the capture directory held.
type CaptureRange struct {
	Dir         string `json:"dir"`
	ReviewLines int    `json:"review_lines"`
	CycleLines  int    `json:"cycle_lines"`
	CapReached  bool   `json:"cap_reached"`
	// TornLines are lines that do not decode before the last one (a write cut short that
	// the agent could not cut back off): skipped, and what they held is a gap.
	TornLines int `json:"torn_lines"`
}

// LiveGaps counts what could not be matched. None of them invalidates the session;
// a broken journal does, and is an error.
type LiveGaps struct {
	// ReviewsOutsideCycles are review decisions in no cycle line's range: after the last
	// cycle line of their incarnation (the agent stopped mid-cycle, or the cap was
	// reached), or in a cycle whose line is missing (a cycle line's seq_from says where
	// its cycle began; the cap or a failed write lost the line before it). Written with
	// cycle 0 and no snapshot.
	ReviewsOutsideCycles int `json:"reviews_outside_cycles"`
	// MissingSnapshots are cycles whose snapshot was not written (cap, error): their
	// records have no snapshot_id.
	MissingSnapshots int `json:"missing_snapshots"`
	// InconsistentSnapshots are snapshots the capture marked as read while the map
	// moved.
	InconsistentSnapshots int `json:"inconsistent_snapshots"`
	// Tier1WithoutCapture are reviews tier 1 saw with no captured rendering.
	Tier1WithoutCapture int `json:"tier1_without_capture"`
}

// journalLine is one line of the journal log (statemap's logLine).
type journalLine struct {
	Owner string `json:"owner"`
	Inc   uint64 `json:"inc"`
	statemap.Event
}

const journalDigestKey = `,"digest":"`

// decodeJournalLine verifies the digest the journal appended to the line (as
// statemap's decodeLine does) and decodes it, numbers in inputs and answers kept as
// written.
func decodeJournalLine(raw []byte) (journalLine, bool) {
	b := bytes.TrimSuffix(raw, []byte("\n"))
	i := bytes.LastIndex(b, []byte(journalDigestKey))
	if i < 0 || len(b) != i+len(journalDigestKey)+64+2 || !bytes.HasSuffix(b, []byte(`"}`)) {
		return journalLine{}, false
	}
	body := make([]byte, 0, i+1)
	body = append(append(body, b[:i]...), '}')
	sum := sha256.Sum256(body)
	if hex.EncodeToString(sum[:]) != string(b[i+len(journalDigestKey):i+len(journalDigestKey)+64]) {
		return journalLine{}, false
	}
	var l journalLine
	dec := json.NewDecoder(bytes.NewReader(body))
	dec.UseNumber()
	if err := dec.Decode(&l); err != nil {
		return journalLine{}, false
	}
	return l, true
}

// readJournal reads and verifies every generation. A line that does not verify is
// an error, but for an incomplete last line of a file, which an agent stopped
// mid-write leaves behind.
func readJournal(paths []string, owner string) ([]journalLine, JournalRange, error) {
	jr := JournalRange{Files: []string{}, Incarnations: []IncarnationRange{}}
	var lines []journalLine
	owners := map[string]int{}
	for _, p := range paths {
		jr.Files = append(jr.Files, filepath.Base(p))
		f, err := os.Open(p)
		if err != nil {
			return nil, jr, err
		}
		r := bufio.NewReaderSize(f, 1<<20)
		n := 0
		for {
			raw, err := r.ReadBytes('\n')
			if err != nil && !errors.Is(err, io.EOF) {
				f.Close()
				return nil, jr, err
			}
			if len(raw) == 0 {
				break
			}
			n++
			eof := errors.Is(err, io.EOF)
			if len(raw) == 1 && raw[0] == '\n' { // the recovery newline after a failed write
				continue
			}
			l, ok := decodeJournalLine(raw)
			if !ok {
				if eof {
					jr.PartialTail = true
					break
				}
				f.Close()
				return nil, jr, fmt.Errorf("%s line %d does not verify: the journal is damaged and the session invalid", p, n)
			}
			owners[l.Owner]++
			lines = append(lines, l)
			if eof {
				break
			}
		}
		f.Close()
	}
	sort.Strings(jr.Files)
	if owner == "" {
		if len(owners) > 1 {
			return nil, jr, fmt.Errorf("the journal holds lines of %d owners (%s): name the agent's with -node",
				len(owners), strings.Join(sortedKeys(owners), ", "))
		}
		for o := range owners {
			owner = o
		}
	}
	jr.Owner = owner
	kept := lines[:0]
	for _, l := range lines {
		if l.Owner != owner {
			jr.ForeignLines++
			continue
		}
		kept = append(kept, l)
	}
	lines = kept
	if len(lines) == 0 {
		return nil, jr, errors.New("the journal holds no lines of the agent")
	}
	sort.SliceStable(lines, func(i, j int) bool {
		if lines[i].Inc != lines[j].Inc {
			return lines[i].Inc < lines[j].Inc
		}
		return lines[i].Seq < lines[j].Seq
	})
	jr.Lines = len(lines)
	jr.FirstAt, jr.LastAt = lines[0].At, lines[0].At
	for _, l := range lines {
		if l.At.Before(jr.FirstAt) {
			jr.FirstAt = l.At
		}
		if l.At.After(jr.LastAt) {
			jr.LastAt = l.At
		}
	}
	return lines, jr, nil
}

// ticketRe finds the "<incarnation>.<n>" a generated decision id carries.
var ticketRe = regexp.MustCompile(`-(\d+)\.(\d+)(?:-|$)`)

// ticketOf is the sequence number a decision id generated in incarnation inc took
// from the journal's counter, or 0 for an id the operator chose.
func ticketOf(id string, inc uint64) uint64 {
	for _, m := range ticketRe.FindAllStringSubmatch(id, -1) {
		if i, err := strconv.ParseUint(m[1], 10, 64); err == nil && i == inc {
			if n, err := strconv.ParseUint(m[2], 10, 64); err == nil {
				return n
			}
		}
	}
	return 0
}

// verifySequence checks that every incarnation's sequence numbers run unbroken: the
// journal hands each number to an event or to a decision id, so every number from
// the incarnation's first to its last must be an event line or the ticket in a
// decision's id. The first incarnation must start at 1: a session starts on a fresh
// map, and a journal that does not reach back to it lost its oldest generation.
// A missing number is a lost event (a failed write, a generation rotated away),
// which invalidates the session. A ticket an id-issuing request took and then
// abandoned (an estimate that failed after naming itself) looks the same; nothing
// in a capture session issues one.
func verifySequence(lines []journalLine) ([]IncarnationRange, error) {
	type incSeqs struct {
		seen          map[uint64]bool
		events, tix   int
		first, last   uint64
		dupFirst, dup uint64
	}
	byInc := map[uint64]*incSeqs{}
	var incs []uint64
	get := func(inc uint64) *incSeqs {
		s := byInc[inc]
		if s == nil {
			s = &incSeqs{seen: map[uint64]bool{}}
			byInc[inc] = s
			incs = append(incs, inc)
		}
		return s
	}
	mark := func(s *incSeqs, n uint64) {
		if s.seen[n] {
			s.dup++
			if s.dupFirst == 0 {
				s.dupFirst = n
			}
		}
		s.seen[n] = true
		if s.first == 0 || n < s.first {
			s.first = n
		}
		if n > s.last {
			s.last = n
		}
	}
	for _, l := range lines {
		s := get(l.Inc)
		mark(s, l.Seq)
		s.events++
		if l.Kind == statemap.EventDecision && l.Decision != nil {
			if n := ticketOf(l.Decision.ID, l.Inc); n > 0 {
				mark(s, n)
				s.tix++
			}
		}
	}
	sort.Slice(incs, func(i, j int) bool { return incs[i] < incs[j] })
	var out []IncarnationRange
	for k, inc := range incs {
		s := byInc[inc]
		if s.dup > 0 {
			return nil, fmt.Errorf("incarnation %d: sequence number %d appears twice (%d duplicates): the journal "+
				"holds two lives under one incarnation", inc, s.dupFirst, s.dup)
		}
		if k == 0 && s.first != 1 {
			return nil, fmt.Errorf("incarnation %d starts at sequence number %d, not 1: the journal does not reach "+
				"back to the start of the session (its oldest generation was rotated away, or the map was restored "+
				"from an earlier run)", inc, s.first)
		}
		var missing []uint64
		count := 0
		for n := s.first; n <= s.last; n++ {
			if !s.seen[n] {
				count++
				if len(missing) < 5 {
					missing = append(missing, n)
				}
			}
		}
		if count > 0 {
			return nil, fmt.Errorf("incarnation %d: %d sequence numbers between %d and %d are missing (first %v): "+
				"events were lost and the session is invalid", inc, count, s.first, s.last, missing)
		}
		out = append(out, IncarnationRange{Incarnation: inc, First: s.first, Last: s.last, Events: s.events, Tickets: s.tix})
	}
	return out, nil
}

// sessionStart reads t0 from phases.jsonl: the line {"phase": "session", "event":
// "start", "t": <unix seconds>}.
func sessionStart(path string) (time.Time, error) {
	f, err := os.Open(path)
	if err != nil {
		return time.Time{}, err
	}
	defer f.Close()
	sc := bufio.NewScanner(f)
	sc.Buffer(nil, 1<<20)
	for sc.Scan() {
		var l struct {
			T     json.Number `json:"t"`
			Phase string      `json:"phase"`
			Event string      `json:"event"`
		}
		if json.Unmarshal(sc.Bytes(), &l) != nil || l.Phase != "session" || l.Event != "start" {
			continue
		}
		sec, frac, _ := strings.Cut(l.T.String(), ".")
		s, err := strconv.ParseInt(sec, 10, 64)
		if err != nil {
			return time.Time{}, fmt.Errorf("%s: session start t %q: %w", path, l.T, err)
		}
		var ns int64
		if frac != "" {
			frac = (frac + "000000000")[:9]
			if ns, err = strconv.ParseInt(frac, 10, 64); err != nil {
				return time.Time{}, fmt.Errorf("%s: session start t %q: %w", path, l.T, err)
			}
		}
		return time.Unix(s, ns).UTC(), nil
	}
	if err := sc.Err(); err != nil {
		return time.Time{}, err
	}
	return time.Time{}, fmt.Errorf("%s has no session start line", path)
}

// captureIndex is the capture directory's index, keyed for lookup.
type captureIndex struct {
	renderings map[reviewKey]autonomy.CaptureLine
	cycles     map[uint64][]autonomy.CaptureLine // by incarnation, in cycle order
	rng        CaptureRange
}

type reviewKey struct {
	inc       uint64
	cycle     int
	candidate string
}

func readCapture(dir string) (*captureIndex, error) {
	f, err := os.Open(filepath.Join(dir, autonomy.CaptureIndexFile))
	if err != nil {
		return nil, err
	}
	defer f.Close()
	ci := &captureIndex{renderings: map[reviewKey]autonomy.CaptureLine{}, cycles: map[uint64][]autonomy.CaptureLine{},
		rng: CaptureRange{Dir: filepath.Base(dir)}}
	r := bufio.NewReaderSize(f, 1<<20)
	n := 0
	for {
		raw, err := r.ReadBytes('\n')
		if err != nil && !errors.Is(err, io.EOF) {
			return nil, err
		}
		if len(bytes.TrimSpace(raw)) == 0 {
			if err != nil {
				break
			}
			continue
		}
		n++
		var l autonomy.CaptureLine
		if jerr := json.Unmarshal(raw, &l); jerr != nil {
			if errors.Is(err, io.EOF) {
				break // an incomplete last line: the agent stopped mid-write
			}
			// A torn line before the last (a short write the agent could not cut back
			// off): skipped and counted; what it held is a gap, not a broken session.
			ci.rng.TornLines++
			continue
		}
		switch l.Kind {
		case "review":
			ci.rng.ReviewLines++
			if l.Pass == 1 {
				k := reviewKey{l.Incarnation, l.Cycle, l.CandidateID}
				if _, dup := ci.renderings[k]; dup {
					return nil, fmt.Errorf("%s line %d: candidate %s has two first-pass renderings in incarnation %d cycle %d",
						autonomy.CaptureIndexFile, n, l.CandidateID, l.Incarnation, l.Cycle)
				}
				ci.renderings[k] = l
			}
		case "cycle":
			ci.rng.CycleLines++
			ci.cycles[l.Incarnation] = append(ci.cycles[l.Incarnation], l)
		case "cap":
			ci.rng.CapReached = true
		}
		if err != nil {
			break
		}
	}
	for inc, cs := range ci.cycles {
		sort.SliceStable(cs, func(i, j int) bool { return cs[i].Cycle < cs[j].Cycle })
		for i := range cs {
			if cs[i].SeqFrom > cs[i].Seq {
				return nil, fmt.Errorf("%s: incarnation %d cycle %d begins at seq %d after it ends (%d)",
					autonomy.CaptureIndexFile, inc, cs[i].Cycle, cs[i].SeqFrom, cs[i].Seq)
			}
			if i > 0 && (cs[i].Cycle == cs[i-1].Cycle || cs[i].Seq < cs[i-1].Seq || cs[i].SeqFrom < cs[i-1].Seq) {
				return nil, fmt.Errorf("%s: incarnation %d cycles %d and %d are out of order (seq %d, %d)",
					autonomy.CaptureIndexFile, inc, cs[i-1].Cycle, cs[i].Cycle, cs[i-1].Seq, cs[i].Seq)
			}
		}
	}
	return ci, nil
}

// cycleOf is the cycle line of the cycle a review decision committed at (inc, seq)
// belongs to: the first whose end seq is at or after it, provided its cycle began
// before it (seq_from < seq). A review before that line's seq_from was committed in a
// cycle whose line is missing: no cycle (a gap), not the next one. A line without
// seq_from (0) reaches back to the previous line, as lines written before it existed.
func (ci *captureIndex) cycleOf(inc, seq uint64) (autonomy.CaptureLine, bool) {
	cs := ci.cycles[inc]
	i := sort.Search(len(cs), func(i int) bool { return cs[i].Seq >= seq })
	if i == len(cs) || (cs[i].SeqFrom > 0 && seq <= cs[i].SeqFrom) {
		return autonomy.CaptureLine{}, false
	}
	return cs[i], true
}

// liveReview is one review decision, rebuilt.
type liveReview struct {
	line      journalLine
	ev        autonomy.Evidence
	answer    map[string]any
	tier1     *autonomy.Verdict
	cycleLine autonomy.CaptureLine
	inCycle   bool
}

// remarshal decodes a recorded input (generic JSON) into its type.
func remarshal(v any, out any) error {
	b, err := json.Marshal(v)
	if err != nil {
		return err
	}
	return json.Unmarshal(b, out)
}

// rebuildReview is the Evidence a review decision read, as the reviewer built it.
func rebuildReview(l journalLine) (*liveReview, error) {
	d := l.Decision
	r := &liveReview{line: l, answer: d.Answer}
	if err := remarshal(d.Inputs["candidate"], &r.ev.Candidate); err != nil {
		return nil, fmt.Errorf("decision %s: candidate: %w", d.ID, err)
	}
	if r.ev.Candidate.CandidateID == "" {
		return nil, fmt.Errorf("decision %s records no candidate", d.ID)
	}
	if nb, ok := d.Inputs["neighbours"]; ok && nb != nil {
		if err := remarshal(nb, &r.ev.Neighbours); err != nil {
			return nil, fmt.Errorf("decision %s: neighbours: %w", d.ID, err)
		}
	}
	for _, p := range d.PropertiesRead {
		switch p.ID {
		case r.ev.Candidate.FromID:
			r.ev.From = p
		case r.ev.Candidate.ToID:
			r.ev.To = p
		}
	}
	r.ev.Facts = d.FactsRead
	if t1, ok := d.Inputs["tier1"]; ok && t1 != nil {
		r.tier1 = &autonomy.Verdict{}
		if err := remarshal(t1, r.tier1); err != nil {
			return nil, fmt.Errorf("decision %s: tier1: %w", d.ID, err)
		}
	}
	return r, nil
}

// checkTier0 holds the rules' outcome on the rebuilt evidence against what the
// decision says tier 0 did.
func checkTier0(id string, t Tier0, answer map[string]any) error {
	by, _ := answer["by"].(string)
	model, _ := answer["model"].(string)
	assoc, _ := answer["association"].(bool)
	applied := by == types.ReviewerRules && model != ""
	if applied != t.Settled {
		return fmt.Errorf("decision %s: the pinned rules settle it: %v; the decision says a rule applied: %v (by %q, model %q)",
			id, t.Settled, applied, by, model)
	}
	if !applied {
		return nil
	}
	want := types.ReviewConfirm
	if assoc {
		want = types.ReviewAssociate
	}
	if t.Rule != model || t.Action != want {
		return fmt.Errorf("decision %s: the pinned rules give %s by %s; the decision says %s by %s", id, t.Action, t.Rule, want, model)
	}
	return nil
}

// ExportLive writes a live session's records, later reviews, snapshots and summary.
func ExportLive(opt LiveOptions) (*LiveSummary, error) {
	if opt.Session == "" || len(opt.Journal) == 0 || opt.CaptureDir == "" || opt.Out == "" {
		return nil, errors.New("export-live needs a session, the journal, the capture directory and an output directory")
	}
	if info, err := os.Stat(opt.CaptureDir); err != nil || !info.IsDir() {
		return nil, fmt.Errorf("-capture %s is not the capture backend's directory (loops.review.decision.capture_dir)", opt.CaptureDir)
	}
	render, err := autonomy.NewRenderer(opt.Renderer)
	if err != nil {
		return nil, err
	}
	var rules []autonomy.Rule
	if cfg, err := autonomy.Build(nil, autonomy.Parts{Renderer: opt.Renderer, Rules: opt.Rules}); err != nil {
		return nil, err
	} else {
		rules = cfg.Rules
	}
	lines, jr, err := readJournal(opt.Journal, opt.Owner)
	if err != nil {
		return nil, err
	}
	if jr.Incarnations, err = verifySequence(lines); err != nil {
		return nil, err
	}
	ci, err := readCapture(opt.CaptureDir)
	if err != nil {
		return nil, err
	}
	t0 := opt.T0
	if opt.Phases != "" {
		if t0, err = sessionStart(opt.Phases); err != nil {
			return nil, err
		}
	} else if t0.IsZero() {
		t0 = jr.FirstAt
	}
	sum := &LiveSummary{Session: opt.Session, T0: t0.UTC(), Journal: jr, Capture: ci.rng, Tier0: map[string]int{},
		RenderingsChecked: map[string]int{"capture": 0, "journal": 0}}
	sum.Journal.FirstAt, sum.Journal.LastAt = jr.FirstAt.UTC(), jr.LastAt.UTC()

	// Every review decision, rebuilt and placed in its cycle.
	var reviews []*liveReview
	perCycle := map[reviewKey]int{} // (inc, cycle) -> reviews found, candidate empty
	for _, l := range lines {
		if l.Kind != statemap.EventDecision || l.Decision == nil || l.Decision.Kind != "review" ||
			!strings.HasPrefix(l.Decision.ID, "review-") {
			continue
		}
		r, err := rebuildReview(l)
		if err != nil {
			return nil, err
		}
		r.cycleLine, r.inCycle = ci.cycleOf(l.Inc, l.Seq)
		if r.inCycle {
			perCycle[reviewKey{l.Inc, r.cycleLine.Cycle, ""}]++
		} else {
			sum.Gaps.ReviewsOutsideCycles++
		}
		reviews = append(reviews, r)
	}
	sum.Decisions = len(reviews)
	for inc, cs := range ci.cycles {
		for _, c := range cs {
			if got := perCycle[reviewKey{inc, c.Cycle, ""}]; got != c.Reviews {
				return nil, fmt.Errorf("incarnation %d cycle %d: the capture counted %d reviews, the journal holds %d: "+
					"the capture directory and the journal are not of one run", inc, c.Cycle, c.Reviews, got)
			}
		}
	}

	// A later incarnation's cycles are numbered after the earlier ones'.
	offset := map[uint64]int{}
	next := 0
	for _, ir := range jr.Incarnations {
		offset[ir.Incarnation] = next
		if cs := ci.cycles[ir.Incarnation]; len(cs) > 0 {
			next += cs[len(cs)-1].Cycle
		}
	}

	// Each cycle's snapshot, rewritten as a labelgen Snapshot.
	key := safeName(opt.Session)
	snapshots := map[string][]byte{}  // export id -> file
	snapIDs := map[reviewKey]string{} // (inc, cycle) -> export id
	snapshotFor := func(inc uint64, c autonomy.CaptureLine) (string, error) {
		k := reviewKey{inc, c.Cycle, ""}
		if id, ok := snapIDs[k]; ok {
			return id, nil
		}
		if c.SnapshotID == "" {
			sum.Gaps.MissingSnapshots++
			snapIDs[k] = ""
			return "", nil
		}
		b, err := os.ReadFile(filepath.Join(opt.CaptureDir, autonomy.CaptureSnapshotDir, c.SnapshotID+".json"))
		if errors.Is(err, os.ErrNotExist) {
			sum.Gaps.MissingSnapshots++
			snapIDs[k] = ""
			return "", nil
		}
		if err != nil {
			return "", err
		}
		var cs autonomy.CapturedSnapshot
		if err := json.Unmarshal(b, &cs); err != nil {
			return "", fmt.Errorf("snapshot %s: %w", c.SnapshotID, err)
		}
		if cs.Incarnation != inc || cs.Cycle != c.Cycle {
			return "", fmt.Errorf("snapshot %s is of incarnation %d cycle %d, not %d/%d", c.SnapshotID, cs.Incarnation, cs.Cycle, inc, c.Cycle)
		}
		if !cs.Consistent {
			sum.Gaps.InconsistentSnapshots++
		}
		sec := int(cs.At.Sub(t0) / time.Second)
		id := fmt.Sprintf("%s.t%06d", key, sec)
		out, err := json.Marshal(Snapshot{SnapshotID: id, Scenario: opt.Session, Family: LiveFamily,
			AtSeconds: sec, Cycle: c.Cycle + offset[inc], MapSnapshot: cs.MapSnapshot})
		if err != nil {
			return "", err
		}
		out = append(out, '\n')
		if prev, dup := snapshots[id]; dup && !bytes.Equal(prev, out) {
			return "", fmt.Errorf("two cycles' snapshots both fall at %d s (%s)", sec, id)
		}
		snapshots[id] = out
		snapIDs[k] = id
		return id, nil
	}

	var records []*LiveRecord
	var later []*LiveReviewRecord
	count := map[string]int{}
	for _, r := range reviews {
		l, c := r.line, r.ev.Candidate
		cycle, snapID := 0, ""
		if r.inCycle {
			cycle = r.cycleLine.Cycle + offset[l.Inc]
			if snapID, err = snapshotFor(l.Inc, r.cycleLine); err != nil {
				return nil, err
			}
		}
		rec := Record{
			ID: opt.Session + "/" + c.CandidateID, CandidateID: c.CandidateID, Source: LiveSource,
			Scenario: opt.Session, Family: LiveFamily, Seed: 0,
			ReviewAtSeconds: int(l.Decision.At.Sub(t0) / time.Second), Cycle: cycle,
			From: c.FromID, To: c.ToID, Undirected: c.Undirected,
			AbsR: c.MIScore, NObservations: c.NObservations, PValue: c.PValue, PBar: c.PBar,
			Kind: c.Kind, Direction: direction(c.Direction), Caveats: append([]string{}, c.Caveats...),
			PersistentWindows: c.PersistentWindows, PersistencePairs: c.PersistencePairs,
			PersistenceWindowSize: c.PersistenceWindowSize,
			FromProperty:          propertyEvidence(r.ev.From), ToProperty: propertyEvidence(r.ev.To),
			Neighbours: []Neighbour{},
			Renderer:   render.Name(), Rendering: render.Render(r.ev, ""),
			Label: Unassigned, SnapshotID: snapID, H1Stratum: string(scripted.H1StratumOf(c.FromID, c.ToID)),
		}
		for _, n := range r.ev.Neighbours {
			rec.Neighbours = append(rec.Neighbours, Neighbour{CandidateID: n.CandidateID, From: n.FromID, To: n.ToID,
				Undirected: n.Undirected, AbsR: n.MIScore, NObservations: n.NObservations, Kind: n.Kind,
				Direction: direction(n.Direction)})
		}
		for _, rule := range rules {
			if action, why, ok := rule.Apply(r.ev); ok {
				rec.Tier0 = Tier0{Settled: true, Rule: rule.Name(), Action: action, Why: why}
				break
			}
		}
		if err := checkTier0(l.Decision.ID, rec.Tier0, r.answer); err != nil {
			return nil, err
		}
		if r.tier1 != nil {
			if r.tier1.State != rec.Rendering {
				return nil, fmt.Errorf("decision %s: the rendering of the recorded evidence differs from the text tier 1 "+
					"was given: the renderer is not the one the agent ran (%s)", l.Decision.ID, render.Name())
			}
			sum.RenderingsChecked["journal"]++
			if cl, ok := ci.renderings[reviewKey{l.Inc, r.cycleLine.Cycle, c.CandidateID}]; ok && r.inCycle {
				if cl.Renderer != render.Name() || cl.Rendering != rec.Rendering {
					return nil, fmt.Errorf("decision %s: the captured rendering (%s) differs from the rendering of the "+
						"recorded evidence (%s)", l.Decision.ID, cl.Renderer, render.Name())
				}
				sum.RenderingsChecked["capture"]++
			} else {
				sum.Gaps.Tier1WithoutCapture++
			}
		}
		n := count[c.CandidateID]
		count[c.CandidateID]++
		if n == 0 {
			records = append(records, &LiveRecord{Record: rec, Session: opt.Session})
			if rec.Tier0.Settled {
				sum.Tier0[rec.Tier0.Rule]++
			} else {
				sum.Tier1++
			}
			continue
		}
		// Every review cites the candidate's previous one, which the proposer keeps
		// until it forgets the candidate; a later review that cites none is of a
		// candidate forgotten and raised again.
		rr := &LiveReviewRecord{ReviewRecord: ReviewRecord{Record: rec, ReviewIndex: n, Reproposal: len(l.Decision.Cites) == 0},
			Session: opt.Session}
		if rr.Reproposal {
			sum.Reproposals++
		}
		later = append(later, rr)
	}
	sum.Candidates, sum.Records, sum.Reviews, sum.Snapshots = len(count), len(records), len(later), len(snapshots)

	sort.SliceStable(records, func(i, j int) bool { return records[i].ID < records[j].ID })
	sort.SliceStable(later, func(i, j int) bool {
		if later[i].ID != later[j].ID {
			return later[i].ID < later[j].ID
		}
		return later[i].ReviewIndex < later[j].ReviewIndex
	})
	if err := os.MkdirAll(filepath.Join(opt.Out, "snapshots"), 0o755); err != nil {
		return nil, err
	}
	if err := writeJSONL(filepath.Join(opt.Out, "records.jsonl"), records); err != nil {
		return nil, err
	}
	if err := writeJSONL(filepath.Join(opt.Out, "reviews.jsonl"), later); err != nil {
		return nil, err
	}
	for _, id := range sortedKeys(snapshots) {
		if err := os.WriteFile(filepath.Join(opt.Out, "snapshots", id+".json"), snapshots[id], 0o644); err != nil {
			return nil, err
		}
	}
	b, err := json.MarshalIndent(sum, "", "  ")
	if err != nil {
		return nil, err
	}
	return sum, os.WriteFile(filepath.Join(opt.Out, "summary.json"), append(b, '\n'), 0o644)
}

func exportLive(args []string) {
	fs := flag.NewFlagSet("export-live", flag.ExitOnError)
	d := spec.Default().Loops.Review
	session := fs.String("session", "", "session id: the records' scenario and session, and their id prefix")
	journal := fs.String("journal", "", "the agent's journal generations, comma-separated: journal.ndjson and journal.ndjson.1")
	capture := fs.String("capture", "", "the capture backend's directory (loops.review.decision.capture_dir)")
	phases := fs.String("phases", "", "phases.jsonl, whose session start is t0 (default: the first journal event)")
	node := fs.String("node", "", "the agent's node id (default: the journal's only owner)")
	rules := fs.String("rules", strings.Join(d.Rules, ","), "the tier 0 rules the agent ran, in order")
	renderer := fs.String("renderer", d.Renderer, "the evidence renderer the agent ran")
	out := fs.String("out", "", "output directory")
	_ = fs.Parse(args)
	if *session == "" || *journal == "" || *capture == "" || *out == "" {
		fs.Usage()
		os.Exit(2)
	}
	log.SetOutput(io.Discard)
	opt := LiveOptions{Session: *session, CaptureDir: *capture, Phases: *phases, Owner: *node,
		Rules: splitList(*rules), Renderer: *renderer, Out: *out}
	opt.Journal = splitList(*journal)
	sum, err := ExportLive(opt)
	if err != nil {
		fatal(err)
	}
	fmt.Printf("%s: %d review decisions, %d records (%d tier 1), %d later reviews, %d snapshots\n",
		sum.Session, sum.Decisions, sum.Records, sum.Tier1, sum.Reviews, sum.Snapshots)
}

func splitList(s string) []string {
	var out []string
	for _, p := range strings.Split(s, ",") {
		if p = strings.TrimSpace(p); p != "" {
			out = append(out, p)
		}
	}
	return out
}

func writeJSONL[T any](path string, rows []T) error {
	var buf bytes.Buffer
	for _, r := range rows {
		b, err := json.Marshal(r)
		if err != nil {
			return err
		}
		buf.Write(b)
		buf.WriteByte('\n')
	}
	return os.WriteFile(path, buf.Bytes(), 0o644)
}
