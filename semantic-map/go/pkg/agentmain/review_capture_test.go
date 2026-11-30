package agentmain

import (
	"bytes"
	"log"
	"strings"
	"sync"
	"testing"

	"github.com/DiyazY/di-agent/pkg/autonomy"
	"github.com/DiyazY/di-agent/pkg/profiles"
	"github.com/DiyazY/di-agent/pkg/spec"
)

var (
	captureSpecOnce sync.Once
	captureSpecGot  autonomy.Spec
)

// TestACaptureReviewerIsBuiltFromTheSpec: backend capture needs the directory it
// writes to and its cap. The spec accepted both, but buildReviewer passed the backend
// only reasoning_effort, so an agent configured for capture refused to start ("no
// capture_dir named"). Both settings reach the backend, and the reviewer builds.
func TestACaptureReviewerIsBuiltFromTheSpec(t *testing.T) {
	// Registered once per process: -count=N runs the test again in the same one.
	captureSpecOnce.Do(func() {
		autonomy.RegisterDecider("capture-spec", func(s autonomy.Spec, _ autonomy.Renderer) (autonomy.Decider, error) {
			captureSpecGot = s
			return timeoutDecider{}, nil
		})
	})
	captureSpecGot = autonomy.Spec{}
	sm, err := profiles.Build("edge-minimal", profiles.Config{StateMap: newTestState(t)})
	if err != nil {
		t.Fatal(err)
	}
	opt := spec.Default().Loops.Review
	opt.Decision.Backend, opt.Decision.CaptureDir, opt.Decision.CaptureMaxBytes = "capture-spec", "/var/lib/di-agent/capture", 1<<20
	if _, err := buildReviewer(sm, opt); err != nil {
		t.Fatal(err)
	}
	got := captureSpecGot
	if got.Options[autonomy.CaptureDirOption] != "/var/lib/di-agent/capture" || got.Options[autonomy.CaptureMaxBytesOption] != "1048576" {
		t.Fatalf("backend options %v; want capture_dir and capture_max_bytes from the spec", got.Options)
	}

	opt.Decision.Backend, opt.Decision.CaptureDir = "capture", t.TempDir()
	if _, err := buildReviewer(sm, opt); err != nil {
		t.Fatalf("an agent configured for capture: %v", err)
	}
}

// TestCaptureDirWithAnotherBackendWarns: capture_dir with a backend other than capture
// is ignored by that backend; the agent says so at startup rather than capturing
// nothing in silence.
func TestCaptureDirWithAnotherBackendWarns(t *testing.T) {
	var buf bytes.Buffer
	prev, flags := log.Writer(), log.Flags()
	log.SetOutput(&buf)
	defer func() { log.SetOutput(prev); log.SetFlags(flags) }()
	sm, err := profiles.Build("edge-minimal", profiles.Config{StateMap: newTestState(t)})
	if err != nil {
		t.Fatal(err)
	}
	opt := spec.Default().Loops.Review
	opt.Decision.Backend, opt.Decision.CaptureDir = "none", "/var/lib/di-agent/capture"
	if _, err := buildReviewer(sm, opt); err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(buf.String(), "nothing is captured") {
		t.Errorf("no startup warning; log: %q", buf.String())
	}
	buf.Reset()
	opt.Decision.CaptureDir = ""
	if _, err := buildReviewer(sm, opt); err != nil {
		t.Fatal(err)
	}
	if strings.Contains(buf.String(), "capture_dir") {
		t.Errorf("a warning without capture_dir: %q", buf.String())
	}
}
