package admission

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"os"
	"path/filepath"
	"runtime"
	"slices"
	"sync"
	"syscall"
	"time"
)

// Reservation records an accepted offer whose demand may not yet be observed.
type Reservation struct {
	Name        string    `json:"name"`
	DecisionID  string    `json:"decision_id"`
	CPUCores    float64   `json:"cpu_cores"`
	MemoryBytes float64   `json:"memory_bytes"`
	AcceptedAt  time.Time `json:"accepted_at"`
}

type reservationFile struct {
	Version      int           `json:"version"`
	NodeID       string        `json:"node_id"`
	Reservations []Reservation `json:"reservations"`
}

// ReservationLedger persists reservations before an acceptance can be returned.
// A write failure disables further writes for this process because the on-disk
// result may be ambiguous after a rename.
type ReservationLedger struct {
	mu           sync.Mutex
	path, nodeID string
	reservations []Reservation
	writeErr     error
}

// OpenReservationLedger opens a node-local ledger. A missing file starts empty;
// an unreadable, invalid or foreign ledger is refused.
func OpenReservationLedger(path, nodeID string) (*ReservationLedger, error) {
	if path == "" || nodeID == "" {
		return nil, errors.New("reservation ledger requires a path and node ID")
	}
	l := &ReservationLedger{path: path, nodeID: nodeID}
	data, err := os.ReadFile(path)
	if errors.Is(err, os.ErrNotExist) {
		return l, nil
	}
	if err != nil {
		return nil, fmt.Errorf("reservation ledger %s: %w", path, err)
	}
	var f reservationFile
	decoder := json.NewDecoder(bytes.NewReader(data))
	decoder.DisallowUnknownFields()
	if err := decoder.Decode(&f); err != nil {
		return nil, fmt.Errorf("reservation ledger %s: decode: %w", path, err)
	}
	if err := decoder.Decode(new(any)); err != io.EOF {
		return nil, fmt.Errorf("reservation ledger %s: unexpected trailing data", path)
	}
	if f.Version != 1 || f.NodeID != nodeID || f.Reservations == nil {
		return nil, fmt.Errorf("reservation ledger %s: incompatible version or node ID", path)
	}
	if err := validateReservations(f.Reservations); err != nil {
		return nil, fmt.Errorf("reservation ledger %s: %w", path, err)
	}
	l.reservations = slices.Clone(f.Reservations)
	return l, nil
}

func validateReservations(entries []Reservation) error {
	if len(entries) > PendingCap {
		return fmt.Errorf("too many reservations: %d exceeds %d", len(entries), PendingCap)
	}
	names, decisions := map[string]bool{}, map[string]bool{}
	for _, e := range entries {
		if e.Name == "" || e.DecisionID == "" || e.AcceptedAt.IsZero() ||
			math.IsNaN(e.CPUCores) || math.IsInf(e.CPUCores, 0) || e.CPUCores < 0 ||
			math.IsNaN(e.MemoryBytes) || math.IsInf(e.MemoryBytes, 0) || e.MemoryBytes < 0 ||
			(e.CPUCores == 0 && e.MemoryBytes == 0) {
			return fmt.Errorf("invalid reservation for %q", e.Name)
		}
		if names[e.Name] || decisions[e.DecisionID] {
			return fmt.Errorf("duplicate reservation for %q or decision %q", e.Name, e.DecisionID)
		}
		names[e.Name], decisions[e.DecisionID] = true, true
	}
	return nil
}

// Snapshot returns the last successfully persisted set, or an error after a write failure.
func (l *ReservationLedger) Snapshot() ([]Reservation, error) {
	l.mu.Lock()
	defer l.mu.Unlock()
	if l.writeErr != nil {
		return nil, fmt.Errorf("reservation ledger disabled after write failure: %w", l.writeErr)
	}
	return slices.Clone(l.reservations), nil
}

// Replace persists the complete set atomically before making it visible.
// Callers must serialize any read-modify-write capacity check with this call.
func (l *ReservationLedger) Replace(entries []Reservation) error {
	l.mu.Lock()
	defer l.mu.Unlock()
	if l.writeErr != nil {
		return fmt.Errorf("reservation ledger disabled after write failure: %w", l.writeErr)
	}
	if err := validateReservations(entries); err != nil {
		return err
	}
	if entries == nil {
		entries = []Reservation{}
	}
	b, err := json.Marshal(reservationFile{Version: 1, NodeID: l.nodeID, Reservations: entries})
	if err != nil {
		return fmt.Errorf("reservation ledger %s: encode: %w", l.path, err)
	}
	if err := writeReservations(l.path, b); err != nil {
		l.writeErr = err
		return err
	}
	l.reservations = slices.Clone(entries)
	return nil
}

func writeReservations(path string, data []byte) error {
	dir := filepath.Dir(path)
	tmp, err := os.CreateTemp(dir, ".reservations-*")
	if err != nil {
		return fmt.Errorf("reservation ledger %s: %w", path, err)
	}
	defer os.Remove(tmp.Name())
	if _, err = tmp.Write(data); err == nil {
		err = tmp.Sync()
	}
	if closeErr := tmp.Close(); err == nil {
		err = closeErr
	}
	if err == nil {
		err = os.Rename(tmp.Name(), path)
	}
	if err != nil {
		return fmt.Errorf("reservation ledger %s: %w", path, err)
	}
	if runtime.GOOS == "windows" {
		return nil
	}
	d, err := os.Open(dir)
	if err != nil {
		return fmt.Errorf("reservation ledger %s: open directory: %w", path, err)
	}
	err = d.Sync()
	if closeErr := d.Close(); err == nil {
		err = closeErr
	}
	if err != nil && !errors.Is(err, syscall.EINVAL) {
		return fmt.Errorf("reservation ledger %s: sync directory: %w", path, err)
	}
	return nil
}
