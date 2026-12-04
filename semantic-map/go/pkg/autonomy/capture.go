package autonomy

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"os"
	"path/filepath"
	"reflect"
	"sort"
	"strconv"
	"sync"
	"sync/atomic"
	"time"

	"github.com/DiyazY/di-agent/pkg/types"
)

// The capture backend is a tier 1 that evaluates no model and always abstains, so
// every candidate it is asked about is left undecided, as with no decision model.
// What it adds is a record of what a model would have been given: for every review,
// the evidence rendering, verbatim, and once per review cycle an exact snapshot of
// the map (MapSnapshot: what the read-only reasoning tools read), a snapshot format a
// replayer can serve: tier 1 and tier 2 can be replayed against a real system later,
// offline, without a model ever running on the node.
//
// Unlike decision.backend none, every due candidate is reviewed, as it would be with
// a model that never reaches a threshold: the review is recorded undecided at tier 1,
// and the candidate is reviewed again when its evidence moves. The map evolves as an
// abstaining tier 1 leaves it.
//
// Layout of capture_dir:
//
//	index.jsonl              append-only, one JSON object per line:
//	                           {"kind":"review", inc, cycle, candidate_id, snapshot_id, at,
//	                            pass, renderer, rendering}       one per Decide call
//	                           {"kind":"cycle", inc, cycle, snapshot_id, seq_from, seq, at,
//	                            reviews}                         one per cycle that reviewed
//	                           {"kind":"cap", at, bytes, max_bytes}   once, when the cap is reached
//	snapshots/<id>.json      CapturedSnapshot, one per cycle that reviewed
//
// A cycle line's seq is the journal's sequence number when the cycle ended, and its
// seq_from the number when the previous cycle ended (or when the capture was bound to
// the reviewer): every review decision the cycle committed lies after seq_from and at
// or before seq. A reader assigns tier 0 reviews (which never reach a Decider) to
// their cycle this way, and a review in no cycle line's range belongs to a cycle whose
// line was not written (the cap, a failed write): a gap, not a different cycle.
//
// A failed or short write of an index line is cut back off the file, so a later line
// never follows half of one; a reader still skips a line it cannot decode.

// CaptureBackend names the capture backend.
const CaptureBackend = "capture"

// DefaultCaptureMaxBytes is the capture directory's cap when none is configured.
const DefaultCaptureMaxBytes = int64(1 << 30)

// Spec.Options keys the capture backend reads.
const (
	CaptureDirOption      = "capture_dir"
	CaptureMaxBytesOption = "capture_max_bytes"
)

// CaptureIndexFile and CaptureSnapshotDir are the capture directory's layout.
const (
	CaptureIndexFile   = "index.jsonl"
	CaptureSnapshotDir = "snapshots"
)

// captureConsistencyTries is how many times a snapshot is taken again when the map
// moved while it was being read (ingestion runs beside the reviewer).
const captureConsistencyTries = 5

func init() {
	RegisterDecider(CaptureBackend, func(s Spec, r Renderer) (Decider, error) {
		dir := s.Options[CaptureDirOption]
		if dir == "" {
			return nil, errors.New("no capture_dir named")
		}
		max := DefaultCaptureMaxBytes
		if v := s.Options[CaptureMaxBytesOption]; v != "" && v != "0" {
			n, err := strconv.ParseInt(v, 10, 64)
			if err != nil || n < 0 {
				return nil, fmt.Errorf("capture_max_bytes %q is not a non-negative number of bytes", v)
			}
			max = n
		}
		return OpenCapture(dir, max, r)
	})
}

// CaptureCounts is what GET /autonomy reports of the capture backend under
// "capture".
type CaptureCounts struct {
	Dir       string `json:"dir"`
	Reviews   int64  `json:"reviews"`   // renderings written
	Snapshots int64  `json:"snapshots"` // snapshots written
	Bytes     int64  `json:"bytes"`     // the directory's size, what was there at open included
	MaxBytes  int64  `json:"max_bytes"`
	// Full is set once the cap is reached; from then on nothing more is written and
	// every review and snapshot not written is counted in Dropped.
	Full    bool  `json:"full"`
	Dropped int64 `json:"dropped"`
	// Inconsistent counts snapshots written although the map kept moving through
	// every try; they carry "consistent": false.
	Inconsistent int64 `json:"inconsistent"`
	// Errors counts writes and snapshots that failed; LastError is the latest.
	Errors    int64  `json:"errors"`
	LastError string `json:"last_error,omitempty"`
}

// CapturedSnapshot is a snapshot file in capture_dir/snapshots: where and when it
// was taken, then the map, which a replayer serves the read-only tools from.
type CapturedSnapshot struct {
	SnapshotID  string    `json:"snapshot_id"`
	Node        string    `json:"node"`
	Incarnation uint64    `json:"incarnation"`
	Cycle       int       `json:"cycle"`
	At          time.Time `json:"at"`
	// Seq is the journal's sequence number when the snapshot was read.
	Seq uint64 `json:"seq"`
	// Consistent is whether the map's revision and candidate history were the same
	// before and after the read: the snapshot is one moment, not a blend of two.
	Consistent bool `json:"consistent"`
	MapSnapshot
}

// CaptureLine is one line of capture_dir/index.jsonl. Kind says which fields are set.
type CaptureLine struct {
	Kind        string    `json:"kind"` // review, cycle or cap
	Incarnation uint64    `json:"inc,omitempty"`
	Cycle       int       `json:"cycle,omitempty"`
	CandidateID string    `json:"candidate_id,omitempty"`
	SnapshotID  string    `json:"snapshot_id,omitempty"`
	At          time.Time `json:"at"`
	// Pass is 1 for a candidate's first scoring in a review, 2 for the scoring of a
	// reasoning model's analysis.
	Pass      int    `json:"pass,omitempty"`
	Renderer  string `json:"renderer,omitempty"`
	Rendering string `json:"rendering,omitempty"`
	// SeqFrom, Seq and Reviews are a cycle line's: the journal's sequence number when
	// the previous cycle ended (0: from the journal's start) and at the end of this one,
	// and how many reviews the cycle recorded.
	SeqFrom uint64 `json:"seq_from,omitempty"`
	Seq     uint64 `json:"seq,omitempty"`
	Reviews int    `json:"reviews,omitempty"`
	// Bytes and MaxBytes are a cap line's.
	Bytes    int64 `json:"bytes,omitempty"`
	MaxBytes int64 `json:"max_bytes,omitempty"`
}

// Capture is the capture backend's Decider. Build binds it to the map and New to
// the reviewer; Decide is serialised by the reviewer's cycle and guarded here too.
type Capture struct {
	dir    string
	max    int64
	render Renderer

	mu     sync.Mutex
	src    SnapshotSource
	rev    *Reviewer
	logf   func(string, ...any)
	now    func() time.Time
	index  *os.File
	cycle  int    // the cycle the per-cycle fields below belong to
	snapID string // that cycle's snapshot, "" until taken
	// snapTried is whether that cycle's snapshot was attempted: one that failed or was
	// dropped is not tried again for every later review of the cycle.
	snapTried bool
	// reviewedBefore is the reviewer's Reviewed count when that cycle began.
	reviewedBefore int
	// fromSeq is the journal's sequence number when the previous cycle ended: the next
	// cycle line's seq_from.
	fromSeq uint64

	bytes                                           atomic.Int64
	reviews, snapshots, dropped, inconsistent, errs atomic.Int64
	full                                            atomic.Bool
	lastErr                                         atomic.Value // string
}

// OpenCapture opens (creating) a capture directory capped at max bytes, counting
// what an earlier run left there against the cap. An index that already holds the cap
// line opens full, so a restart neither writes past the cap nor adds a second cap
// line; a directory over the cap without one (the cap lowered between runs) writes
// its single cap line on the first write it refuses.
func OpenCapture(dir string, max int64, r Renderer) (*Capture, error) {
	if err := os.MkdirAll(filepath.Join(dir, CaptureSnapshotDir), 0o755); err != nil {
		return nil, err
	}
	var size int64
	err := filepath.WalkDir(dir, func(_ string, d fs.DirEntry, err error) error {
		if err != nil || d.IsDir() {
			return err
		}
		info, err := d.Info()
		if err == nil {
			size += info.Size()
		}
		return err
	})
	if err != nil {
		return nil, err
	}
	capped, err := indexHasCap(filepath.Join(dir, CaptureIndexFile))
	if err != nil {
		return nil, err
	}
	f, err := os.OpenFile(filepath.Join(dir, CaptureIndexFile), os.O_WRONLY|os.O_APPEND|os.O_CREATE, 0o644)
	if err != nil {
		return nil, err
	}
	c := &Capture{dir: dir, max: max, render: r, index: f, logf: func(string, ...any) {}, now: time.Now}
	c.bytes.Store(size)
	c.full.Store(capped)
	return c, nil
}

// indexHasCap reports whether an index an earlier run wrote ends that run's capture:
// whether it holds the cap line. A missing index has none; a torn line is skipped.
func indexHasCap(path string) (bool, error) {
	data, err := os.ReadFile(path)
	if errors.Is(err, fs.ErrNotExist) {
		return false, nil
	}
	if err != nil {
		return false, err
	}
	for _, line := range bytes.Split(data, []byte{'\n'}) {
		var l struct {
			Kind string `json:"kind"`
		}
		if json.Unmarshal(line, &l) == nil && l.Kind == "cap" {
			return true, nil
		}
	}
	return false, nil
}

func (*Capture) Name() string { return CaptureBackend }

// bindMap is called by Build: the capture backend snapshots the map it reviews.
func (c *Capture) bindMap(m Map) error {
	src, ok := m.(SnapshotSource)
	if !ok {
		c.Close()
		return errors.New("the capture backend needs a semantic map to snapshot")
	}
	c.mu.Lock()
	c.src = src
	c.mu.Unlock()
	return nil
}

// bindReviewer is called by New: the reviewer's status numbers the cycles, and its
// log and clock are the capture's.
func (c *Capture) bindReviewer(r *Reviewer) {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.rev, c.logf, c.now = r, r.cfg.Logf, r.cfg.Now
	c.reviewedBefore = r.status.Reviewed
	c.fromSeq = c.journalSeq()
}

// journalSeq is the map's journal sequence number, 0 when the capture is bound to no
// map. c.mu is held.
func (c *Capture) journalSeq() uint64 {
	if c.src == nil {
		return 0
	}
	st := c.src.State()
	if st == nil {
		return 0
	}
	return st.Journal().Seq()
}

// Counts reports what has been written and dropped.
func (c *Capture) Counts() CaptureCounts {
	out := CaptureCounts{Dir: c.dir, Reviews: c.reviews.Load(), Snapshots: c.snapshots.Load(),
		Bytes: c.bytes.Load(), MaxBytes: c.max, Full: c.full.Load(), Dropped: c.dropped.Load(),
		Inconsistent: c.inconsistent.Load(), Errors: c.errs.Load()}
	if s, ok := c.lastErr.Load().(string); ok {
		out.LastError = s
	}
	return out
}

// Close closes the index file.
func (c *Capture) Close() error {
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.index == nil {
		return nil
	}
	err := c.index.Close()
	c.index = nil
	return err
}

// Decide records the rendering, snapshotting the map first if this is the cycle's
// first call, and abstains: no probabilities, which the reviewer records as
// undecided. A failure to write is logged and counted, never returned, so a full
// or broken disk never stops the review loop.
func (c *Capture) Decide(_ context.Context, e Evidence, analysis string) (*Verdict, error) {
	text := c.render.Render(e, analysis)
	c.mu.Lock()
	defer c.mu.Unlock()
	inc, cycle := c.position(false)
	pass := 1
	if analysis != "" {
		pass = 2
	}
	if !c.snapTried {
		c.snapshot(inc, cycle)
	}
	line := CaptureLine{Kind: "review", Incarnation: inc, Cycle: cycle, CandidateID: e.Candidate.CandidateID,
		SnapshotID: c.snapID, At: c.now(), Pass: pass, Renderer: c.render.Name(), Rendering: text}
	if c.writeLine(line) {
		c.reviews.Add(1)
	}
	return &Verdict{Model: CaptureBackend, Backend: CaptureBackend, Prompt: c.render.Name(), State: text,
		Actions: map[string]float64{}}, nil
}

// endCycle is called by the reviewer when a cycle ends. A cycle that reviewed
// without asking the Decider (tier 0 settled all it reviewed) is snapshotted now, so
// every cycle that reviewed has its snapshot, and gets its cycle line.
func (c *Capture) endCycle() {
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.rev == nil {
		return
	}
	inc, cycle := c.position(true)
	reviewed := c.rev.Status().Reviewed
	n := reviewed - c.reviewedBefore
	seq := c.journalSeq() // 0 when bound to no map: snapshot counts that as a failure
	if n > 0 {
		if !c.snapTried {
			c.snapshot(inc, cycle)
		}
		c.writeLine(CaptureLine{Kind: "cycle", Incarnation: inc, Cycle: cycle, SnapshotID: c.snapID,
			SeqFrom: c.fromSeq, Seq: seq, At: c.now(), Reviews: n})
	}
	c.reviewedBefore, c.fromSeq = reviewed, seq
	c.cycle, c.snapID, c.snapTried = 0, "", false
}

// position is the journal's incarnation and the cycle under way (ended: the one
// that just ended), resetting the per-cycle fields when the cycle is a new one.
// c.mu is held.
func (c *Capture) position(ended bool) (uint64, int) {
	var inc uint64
	if c.src != nil && c.src.State() != nil {
		inc = c.src.State().Incarnation()
	}
	cycle := 0
	if c.rev != nil {
		cycle = c.rev.Status().Cycles
		if !ended {
			cycle++ // Cycles counts the cycles finished; this one is not
		}
	}
	if cycle != c.cycle {
		c.cycle, c.snapID, c.snapTried = cycle, "", false
	}
	return inc, cycle
}

// snapshot writes the map's snapshot for this cycle and sets c.snapID, or counts
// why it could not. c.mu is held.
func (c *Capture) snapshot(inc uint64, cycle int) {
	c.snapTried = true
	if c.src == nil {
		c.fail(errors.New("not bound to a map"))
		return
	}
	if c.full.Load() {
		c.dropped.Add(1)
		return
	}
	id := fmt.Sprintf("i%d.c%06d", inc, cycle)
	var status *Status
	if c.rev != nil {
		s := c.rev.Status()
		status = &s
	}
	st := c.src.State()
	var snap CapturedSnapshot
	for try := 0; try < captureConsistencyTries; try++ {
		rev, seq := st.Revision(), st.Journal().Seq()
		ms, err := TakeSnapshot(c.src, status)
		if err != nil {
			c.fail(fmt.Errorf("snapshot %s: %w", id, err))
			return
		}
		snap = CapturedSnapshot{SnapshotID: id, Node: ms.State.Owner, Incarnation: inc, Cycle: cycle, At: c.now(),
			Seq: seq, MapSnapshot: *ms}
		if st.Revision() == rev && ms.State.Revision == rev && c.sameCandidates(ms.Candidates) {
			snap.Consistent = true
			break
		}
	}
	if !snap.Consistent {
		c.inconsistent.Add(1)
		c.logf("autonomy: capture: snapshot %s: the map moved through %d reads; written marked inconsistent",
			id, captureConsistencyTries)
	}
	b, err := json.Marshal(snap)
	if err != nil {
		c.fail(fmt.Errorf("snapshot %s: %w", id, err))
		return
	}
	b = append(b, '\n')
	if !c.reserve(int64(len(b))) {
		return
	}
	path := filepath.Join(c.dir, CaptureSnapshotDir, id+".json")
	if _, err := os.Stat(path); err == nil {
		// A snapshot id names an incarnation and a cycle, and the journal never reuses
		// an incarnation; one already here is from a map this directory was not kept
		// with. It is not overwritten.
		c.bytes.Add(-int64(len(b)))
		c.fail(fmt.Errorf("snapshot %s already exists in %s: the capture directory belongs to another map", id, c.dir))
		return
	}
	tmp := path + ".tmp"
	if err := os.WriteFile(tmp, b, 0o644); err != nil {
		os.Remove(tmp)
		c.bytes.Add(-int64(len(b)))
		c.fail(fmt.Errorf("snapshot %s: %w", id, err))
		return
	}
	if err := os.Rename(tmp, path); err != nil {
		os.Remove(tmp)
		c.bytes.Add(-int64(len(b)))
		c.fail(fmt.Errorf("snapshot %s: %w", id, err))
		return
	}
	c.snapshots.Add(1)
	c.snapID = id
}

// sameCandidates reports whether the proposer's history is still what the snapshot
// read.
func (c *Capture) sameCandidates(read []*types.CandidateEdge) bool {
	now, err := c.src.CandidateHistory()
	if err != nil {
		return false
	}
	sort.SliceStable(now, func(i, j int) bool { return now[i].CandidateID < now[j].CandidateID })
	return reflect.DeepEqual(now, read)
}

// writeLine appends one index line, and reports whether it was written. c.mu is held.
func (c *Capture) writeLine(l CaptureLine) bool {
	if c.full.Load() {
		c.dropped.Add(1)
		return false
	}
	b, err := json.Marshal(l)
	if err != nil {
		c.fail(err)
		return false
	}
	b = append(b, '\n')
	if !c.reserve(int64(len(b))) {
		return false
	}
	if c.index == nil {
		c.bytes.Add(-int64(len(b)))
		c.fail(errors.New("index closed"))
		return false
	}
	if err := c.appendIndex(b); err != nil {
		c.bytes.Add(-int64(len(b)))
		c.fail(fmt.Errorf("index: %w", err))
		return false
	}
	return true
}

// appendIndex appends one line to the index. A failed or short write is cut back off
// (the file truncated to its size before the write), so the next line does not
// follow a torn one. c.mu is held and c.index is open.
func (c *Capture) appendIndex(b []byte) error {
	info, statErr := c.index.Stat()
	k, err := c.index.Write(b)
	if err == nil && k == len(b) {
		return nil
	}
	if err == nil {
		err = io.ErrShortWrite
	}
	if k > 0 && statErr == nil {
		if terr := c.index.Truncate(info.Size()); terr != nil {
			return fmt.Errorf("%w; cutting the torn line off failed: %v", err, terr)
		}
	}
	return err
}

// reserve counts n bytes against the cap. At the cap it writes the one cap line (the
// only write allowed past it), logs, and from then on everything is dropped and
// counted. c.mu is held.
func (c *Capture) reserve(n int64) bool {
	if c.bytes.Load()+n <= c.max {
		c.bytes.Add(n)
		return true
	}
	c.full.Store(true)
	c.dropped.Add(1)
	at := c.bytes.Load()
	if b, err := json.Marshal(CaptureLine{Kind: "cap", At: c.now(), Bytes: at, MaxBytes: c.max}); err == nil && c.index != nil {
		line := append(b, '\n')
		if err := c.appendIndex(line); err == nil {
			c.bytes.Add(int64(len(line)))
		}
	}
	c.logf("autonomy: capture: %s reached its cap of %d bytes (%d used); no further renderings or snapshots "+
		"are written, and each one not written is counted in GET /autonomy capture.dropped", c.dir, c.max, at)
	return false
}

// fail logs and counts a write or snapshot that failed. c.mu is held.
func (c *Capture) fail(err error) {
	c.errs.Add(1)
	c.lastErr.Store(err.Error())
	c.logf("autonomy: capture: %v", err)
}
