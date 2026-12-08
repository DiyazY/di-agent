package peers

import (
	"context"
	"crypto/ecdsa"
	"crypto/ed25519"
	"crypto/elliptic"
	"crypto/rand"
	"crypto/x509"
	"encoding/base64"
	"encoding/json"
	"encoding/pem"
	"errors"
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
	return identity
}

func TestLoadIdentityRejectsInvalidFiles(t *testing.T) {
	pub, private, err := ed25519.GenerateKey(rand.Reader)
	if err != nil {
		t.Fatal(err)
	}
	der, err := x509.MarshalPKCS8PrivateKey(private)
	if err != nil {
		t.Fatal(err)
	}
	otherKey, err := ecdsa.GenerateKey(elliptic.P256(), rand.Reader)
	if err != nil {
		t.Fatal(err)
	}
	otherDER, err := x509.MarshalPKCS8PrivateKey(otherKey)
	if err != nil {
		t.Fatal(err)
	}
	key := pem.EncodeToMemory(&pem.Block{Type: "PRIVATE KEY", Bytes: der})
	other := pem.EncodeToMemory(&pem.Block{Type: "PRIVATE KEY", Bytes: otherDER})
	encoded := base64.StdEncoding.EncodeToString(pub)
	for _, tc := range []struct {
		name string
		key  []byte
		pins string
		self string
	}{
		{"wrong key type", other, `{"node-a":"` + encoded + `"}`, "node-a"},
		{"trailing data", append(append([]byte{}, key...), []byte("extra")...), `{"node-a":"` + encoded + `"}`, "node-a"},
		{"bad base64", key, `{"node-a":"!"}`, "node-a"},
		{"wrong length", key, `{"node-a":"AA=="}`, "node-a"},
		{"empty name", key, `{"node-a":"` + encoded + `"," ":"` + encoded + `"}`, "node-a"},
		{"bad json", key, `{`, "node-a"},
		{"missing self", key, `{"node-a":"` + encoded + `"}`, "node-b"},
		{"duplicate key", key, `{"node-a":"` + encoded + `","node-b":"` + encoded + `"}`, "node-a"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			dir := t.TempDir()
			keyFile, pinsFile := filepath.Join(dir, "key.pem"), filepath.Join(dir, "pins.json")
			if err := os.WriteFile(keyFile, tc.key, 0600); err != nil {
				t.Fatal(err)
			}
			if err := os.WriteFile(pinsFile, []byte(tc.pins), 0600); err != nil {
				t.Fatal(err)
			}
			if _, err := LoadIdentity(keyFile, pinsFile, tc.self); err == nil {
				t.Fatal("invalid identity accepted")
			}
		})
	}
}

func TestStrictStateRejectsOversizedErrorResponse(t *testing.T) {
	identity := testIdentity(t, "node-a")
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.WriteHeader(http.StatusBadGateway)
		_, _ = w.Write([]byte(strings.Repeat("x", MaxSignedStateBytes+1)))
	}))
	defer server.Close()
	client := NewStateClient(time.Second, identity)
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
	signature, err := identity.Sign(first, "GET", "/state", data)
	if err != nil {
		t.Fatal(err)
	}
	if err := identity.Verify("node-a", first, "GET", "/state", signature, data); err != nil {
		t.Fatal(err)
	}
	for _, target := range []string{"/state?id=none", "/other"} {
		if err := identity.Verify("node-a", first, "GET", target, signature, data); err == nil {
			t.Fatalf("signature accepted for target %s", target)
		}
	}
	if err := identity.Verify("node-a", first, "POST", "/state", signature, data); err == nil {
		t.Fatal("signature accepted for another method")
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
		if err := identity.Verify(tc.owner, tc.challenge, "GET", "/state", tc.signature, tc.body); err == nil {
			t.Fatalf("accepted invalid signed state: %+v", tc)
		}

	}
}

func TestStrictStateRejectsReplayRedirectAndOversize(t *testing.T) {
	identity := testIdentity(t, "node-a")
	data := []byte(`{"owner":"node-a"}`)
	var savedSignature string
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if savedSignature == "" {
			var err error
			savedSignature, err = identity.Sign(r.Header.Get(StateChallengeHeader), r.Method, r.URL.RequestURI(), data)
			if err != nil {
				t.Error(err)
				http.Error(w, "bad challenge", http.StatusBadRequest)
				return
			}
		}
		w.Header().Set(StateSignatureHeader, savedSignature)
		_, _ = w.Write(data)
	}))
	defer server.Close()
	client := NewStateClient(time.Second, identity)
	if _, err := client.State(context.Background(), server.URL); err != nil {
		t.Fatal(err)
	}
	if _, err := client.State(context.Background(), server.URL); !errors.Is(err, ErrUnverifiedState) {
		t.Fatalf("replayed response: %v", err)
	}
	var redirected atomic.Bool
	destination := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		redirected.Store(true)
		w.WriteHeader(http.StatusOK)
	}))
	defer destination.Close()
	redirect := httptest.NewServer(http.RedirectHandler(destination.URL, http.StatusFound))
	defer redirect.Close()
	if _, err := client.State(context.Background(), redirect.URL); err == nil || redirected.Load() {
		t.Fatalf("redirect followed or accepted: %v", err)
	}
	oversize := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		_, _ = w.Write([]byte(strings.Repeat("x", MaxSignedStateBytes+1)))
	}))
	defer oversize.Close()
	if _, err := client.State(context.Background(), oversize.URL); !errors.Is(err, ErrUnverifiedState) || !strings.Contains(err.Error(), "size limit") {
		t.Fatalf("oversized response: %v", err)
	}
}

func TestClientRequiresSignatureWhenIdentityEnabled(t *testing.T) {
	identity := testIdentity(t, "node-a")
	data := []byte(`{"owner":"node-a"}`)
	var signed atomic.Bool
	signed.Store(true)
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if signed.Load() {
			signature, err := identity.Sign(r.Header.Get(StateChallengeHeader), r.Method, r.URL.RequestURI(), data)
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
	client := NewStateClient(time.Second, identity)
	if state, err := client.State(context.Background(), server.URL); err != nil || state.PeerID != "node-a" {
		t.Fatalf("signed fetch: state=%+v err=%v", state, err)
	}
	signed.Store(false)
	if _, err := client.State(context.Background(), server.URL); !errors.Is(err, ErrUnverifiedState) || !strings.Contains(err.Error(), "verify:") {
		t.Fatalf("strict client accepted unsigned state or misreported it: %v", err)
	}
	if _, err := NewClient(time.Second).State(context.Background(), server.URL); err != nil {
		t.Fatalf("unsigned compatibility: %v", err)
	}
	noOwner := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		_, _ = w.Write([]byte(`{}`))
	}))
	defer noOwner.Close()
	if _, err := client.State(context.Background(), noOwner.URL); !errors.Is(err, ErrUnverifiedState) || !strings.Contains(err.Error(), "naming no owner") {
		t.Fatalf("missing owner: %v", err)
	}
}
