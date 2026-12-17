package admission

import (
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"
	"time"
)

func TestReservationLedgerSurvivesReopen(t *testing.T) {
	path := filepath.Join(t.TempDir(), "reservations.json")
	ledger, err := OpenReservationLedger(path, "node-a")
	if err != nil {
		t.Fatal(err)
	}
	entries := []Reservation{{Name: "web", DecisionID: "admit-1", CPUCores: 1.5,
		MemoryBytes: 64 << 20, AcceptedAt: time.Date(2026, 12, 17, 0, 0, 0, 0, time.UTC)}}
	if err := ledger.Replace(entries); err != nil {
		t.Fatal(err)
	}
	entries[0].CPUCores = 3
	reopened, err := OpenReservationLedger(path, "node-a")
	if err != nil {
		t.Fatal(err)
	}
	got, err := reopened.Snapshot()
	if err != nil || len(got) != 1 || got[0].CPUCores != 1.5 {
		t.Fatalf("reopened reservations: %+v, %v", got, err)
	}
	got[0].CPUCores = 4
	again, err := reopened.Snapshot()
	if err != nil || again[0].CPUCores != 1.5 {
		t.Fatalf("snapshot changed ledger: %+v, %v", again, err)
	}
	if err := reopened.Replace(nil); err != nil {
		t.Fatal(err)
	}
	empty, err := OpenReservationLedger(path, "node-a")
	if err != nil {
		t.Fatal(err)
	}
	got, err = empty.Snapshot()
	if err != nil || len(got) != 0 {
		t.Fatalf("released reservations: %+v, %v", got, err)
	}
}

func TestReservationLedgerRefusesInvalidState(t *testing.T) {
	path := filepath.Join(t.TempDir(), "reservations.json")
	for _, contents := range []string{
		`{"version":1,"node_id":"other","reservations":[]}`,
		`{"version":1,"node_id":"node-a"}`,
		`{"version":1,"node_id":"node-a","reservations":[]} {}`,
		`{"version":1,"node_id":"node-a","reservations":[{}]}`,
		`{"version":2,"node_id":"node-a","reservations":[]}`,
		`{`,
	} {
		if err := os.WriteFile(path, []byte(contents), 0o600); err != nil {
			t.Fatal(err)
		}
		if _, err := OpenReservationLedger(path, "node-a"); err == nil {
			t.Errorf("accepted invalid ledger %s", contents)
		}
	}
}

func TestReservationLedgerRejectsDuplicateAndInvalidWrites(t *testing.T) {
	ledger, err := OpenReservationLedger(filepath.Join(t.TempDir(), "reservations.json"), "node-a")
	if err != nil {
		t.Fatal(err)
	}
	entry := Reservation{Name: "web", DecisionID: "admit-1", CPUCores: 1,
		AcceptedAt: time.Date(2026, 12, 17, 0, 0, 0, 0, time.UTC)}
	other := entry
	other.Name = "api"
	for _, entries := range [][]Reservation{
		{{Name: "web", DecisionID: "admit-1", CPUCores: -1, AcceptedAt: entry.AcceptedAt}},
		{entry, entry},
		{entry, other},
	} {
		if err := ledger.Replace(entries); err == nil {
			t.Errorf("accepted invalid reservations: %+v", entries)
		}
	}
	if err := ledger.Replace([]Reservation{entry}); err != nil {
		t.Fatalf("invalid input disabled the ledger: %v", err)
	}
}

func TestReservationLedgerFailsClosedAfterWriteFailure(t *testing.T) {
	dir := filepath.Join(t.TempDir(), "ledger")
	if err := os.Mkdir(dir, 0o700); err != nil {
		t.Fatal(err)
	}
	path := filepath.Join(dir, "reservations.json")
	ledger, err := OpenReservationLedger(path, "node-a")
	if err != nil {
		t.Fatal(err)
	}
	entry := Reservation{Name: "web", DecisionID: "admit-1", CPUCores: 1,
		AcceptedAt: time.Date(2026, 12, 17, 0, 0, 0, 0, time.UTC)}
	if err := ledger.Replace([]Reservation{entry}); err != nil {
		t.Fatal(err)
	}
	if err := os.Rename(dir, dir+"-moved"); err != nil {
		t.Fatal(err)
	}
	if err := ledger.Replace(nil); err == nil {
		t.Fatal("write to missing directory succeeded")
	}
	if err := os.Rename(dir+"-moved", dir); err != nil {
		t.Fatal(err)
	}
	if _, err := ledger.Snapshot(); err == nil || !strings.Contains(err.Error(), "disabled") {
		t.Fatalf("failed ledger returned a usable snapshot: %v", err)
	}
	if err := ledger.Replace(nil); err == nil || !strings.Contains(err.Error(), "disabled") {
		t.Fatalf("failed ledger accepted another write: %v", err)
	}
	reopened, err := OpenReservationLedger(path, "node-a")
	if err != nil {
		t.Fatal(err)
	}
	got, err := reopened.Snapshot()
	if err != nil || !reflect.DeepEqual(got, []Reservation{entry}) {
		t.Fatalf("previous durable reservation was lost: %+v, %v", got, err)
	}
}
