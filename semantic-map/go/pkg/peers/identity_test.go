package peers

import (
	"context"
	"crypto/ed25519"
	"crypto/rand"
	"crypto/x509"
	"encoding/base64"
	"encoding/json"
	"encoding/pem"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync/atomic"
	"testing"
	"time"
)

func testIdentity(t *testing.T, name string) *Identity {
	t.Helper()
	pub, private, err := ed25519.GenerateKey(rand.Reader)
	if err != nil {
		t.Fatal(err)
	}

	der, err := x509.MarshalPKCS8PrivateKey(private)
	if err != nil {
		t.Fatal(err)
	}
	dir := t.TempDir()
	privateFile, pinsFile := filepath.Join(dir, "private.pem"), filepath.Join(dir, "pins.json")
	if err := os.WriteFile(privateFile, pem.EncodeToMemory(&pem.Block{Type: "PRIVATE KEY", Bytes: der}), 0600); err != nil {
		t.Fatal(err)
	}
	pins, err := json.Marshal(map[string]string{name: base64.StdEncoding.EncodeToString(pub)})
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(pinsFile, pins, 0600); err != nil {
		t.Fatal(err)
	}
	identity, err := LoadIdentity(privateFile, pinsFile, name)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := LoadIdentity(privateFile, pinsFile, "different"); err == nil {
		t.Fatal("accepted private key without matching local pin")
	}
	duplicate, err := json.Marshal(map[string]string{name: base64.StdEncoding.EncodeToString(pub),
		"other": base64.StdEncoding.EncodeToString(pub)})
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(pinsFile, duplicate, 0600); err != nil {
		t.Fatal(err)
	}
	if _, err := LoadIdentity(privateFile, pinsFile, name); err == nil {
		t.Fatal("accepted shared public key for different node IDs")
	}
	return identity
}

func TestStrictStateRejectsOversizedErrorResponse(t *testing.T) {
	identity := testIdentity(t, "node-a")
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.WriteHeader(http.StatusBadGateway)
		_, _ = w.Write([]byte(strings.Repeat("x", MaxSignedStateBytes+1)))
	}))
	defer server.Close()
	client := NewClient(time.Second)
	client.SetIdentity(identity)
	if _, err := client.State(context.Background(), server.URL); err == nil || !strings.Contains(err.Error(), "oversized") {
		t.Fatalf("oversized error response: %v", err)
	}
}

func TestSignedStateVerification(t *testing.T) {
	identity := testIdentity(t, "node-a")
	first, err := NewStateChallenge()
	if err != nil {
		t.Fatal(err)
	}
	second, err := NewStateChallenge()
	if err != nil {
		t.Fatal(err)
	}
	data := []byte(`{"owner":"node-a"}`)
	signature, err := identity.Sign(first, data)
	if err != nil {
		t.Fatal(err)
	}
	if err := identity.Verify("node-a", first, signature, data); err != nil {
		t.Fatal(err)
	}
	for _, tc := range []struct {
		owner, challenge, signature string
		body                        []byte
	}{
		{"node-a", second, signature, data},
		{"node-a", first, "", data},
		{"node-a", first, signature, []byte(`{"owner":"node-b"}`)},
		{"node-b", first, signature, data},
	} {
		if err := identity.Verify(tc.owner, tc.challenge, tc.signature, tc.body); err == nil {
			t.Fatalf("accepted invalid signed state: %+v", tc)
		}
	}
}

func TestClientRequiresSignatureWhenIdentityEnabled(t *testing.T) {
	identity := testIdentity(t, "node-a")
	data := []byte(`{"owner":"node-a"}`)
	var signed atomic.Bool
	signed.Store(true)
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if signed.Load() {
			signature, err := identity.Sign(r.Header.Get(StateChallengeHeader), data)
			if err != nil {
				t.Error(err)
				http.Error(w, "bad challenge", http.StatusBadRequest)
				return
			}
			w.Header().Set(StateSignatureHeader, signature)
		}
		_, _ = w.Write(data)
	}))
	defer server.Close()
	client := NewClient(time.Second)
	client.SetIdentity(identity)
	if state, err := client.State(context.Background(), server.URL); err != nil || state.PeerID != "node-a" {
		t.Fatalf("signed fetch: state=%+v err=%v", state, err)
	}
	signed.Store(false)
	if _, err := client.State(context.Background(), server.URL); err == nil {
		t.Fatal("strict client accepted unsigned state")
	}
	if _, err := NewClient(time.Second).State(context.Background(), server.URL); err != nil {
		t.Fatalf("unsigned compatibility: %v", err)
	}
}
