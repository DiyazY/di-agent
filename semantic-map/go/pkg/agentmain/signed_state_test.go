package agentmain

import (
	"context"
	"crypto/ed25519"
	"crypto/rand"
	"crypto/x509"
	"encoding/base64"
	"encoding/json"
	"encoding/pem"
	"net"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/DiyazY/di-agent/pkg/peers"
	"github.com/DiyazY/di-agent/pkg/statemap"
)

func TestSignedStateRouteAndPeerFetch(t *testing.T) {
	public, private, err := ed25519.GenerateKey(rand.Reader)
	if err != nil {
		t.Fatal(err)
	}
	otherPublic, otherPrivate, err := ed25519.GenerateKey(rand.Reader)
	if err != nil {
		t.Fatal(err)
	}
	der, err := x509.MarshalPKCS8PrivateKey(private)
	if err != nil {
		t.Fatal(err)
	}
	otherDER, err := x509.MarshalPKCS8PrivateKey(otherPrivate)
	if err != nil {
		t.Fatal(err)
	}
	dir := t.TempDir()
	keyFile, pinsFile := filepath.Join(dir, "key.pem"), filepath.Join(dir, "pins.json")
	if err := os.WriteFile(keyFile, pem.EncodeToMemory(&pem.Block{Type: "PRIVATE KEY", Bytes: der}), 0600); err != nil {
		t.Fatal(err)
	}
	otherKeyFile := filepath.Join(dir, "other-key.pem")
	if err := os.WriteFile(otherKeyFile, pem.EncodeToMemory(&pem.Block{Type: "PRIVATE KEY", Bytes: otherDER}), 0600); err != nil {
		t.Fatal(err)
	}
	pins, err := json.Marshal(map[string]string{
		"node-a": base64.StdEncoding.EncodeToString(public),
		"node-b": base64.StdEncoding.EncodeToString(otherPublic),
	})
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(pinsFile, pins, 0600); err != nil {
		t.Fatal(err)
	}
	identity, err := peers.LoadIdentity(keyFile, pinsFile, "node-a")
	if err != nil {
		t.Fatal(err)
	}
	otherIdentity, err := peers.LoadIdentity(otherKeyFile, pinsFile, "node-b")
	if err != nil {
		t.Fatal(err)
	}
	state := statemap.New(statemap.Config{Owner: "node-a", AdmitUnknown: true}, statemap.NewJournal(0))
	mux := http.NewServeMux()
	registerStateRoutes(mux, state, nil, nil, identity)
	server := httptest.NewServer(mux)
	defer server.Close()
	client := peers.NewClient(time.Second)
	client.SetIdentity(otherIdentity)
	got, err := client.State(context.Background(), server.URL)
	if err != nil || got.PeerID != "node-a" {
		t.Fatalf("signed state: %+v, %v", got, err)
	}
	host, port, err := net.SplitHostPort(server.Listener.Addr().String())
	if err != nil {
		t.Fatal(err)
	}
	registry := peers.NewRegistry()
	discovery, err := newPeerDiscovery(registry, "node-b", "lab", net.JoinHostPort("", port), otherIdentity)
	if err != nil {
		t.Fatal(err)
	}
	discovery.lookup = func(context.Context, string) ([]net.IPAddr, error) {
		return []net.IPAddr{{IP: net.ParseIP(host)}}, nil
	}
	if err := discovery.poll(context.Background()); err != nil {
		t.Fatal(err)
	}
	found, err := registry.List()
	if err != nil || len(found) != 1 {
		t.Fatalf("signed discovery: %+v, %v", found, err)
	}
	for _, tc := range []struct {
		name, owner string
		sign        bool
	}{
		{name: "unsigned", owner: "node-a"},
		{name: "unpinned", owner: "node-c", sign: true},
		{name: "wrong pinned key", owner: "node-b", sign: true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				body := []byte(`{"owner":"` + tc.owner + `"}`)
				if tc.sign {
					signature, err := identity.Sign(r.Header.Get(peers.StateChallengeHeader), body)
					if err != nil {
						t.Error(err)
						http.Error(w, "bad challenge", http.StatusBadRequest)
						return
					}
					w.Header().Set(peers.StateSignatureHeader, signature)
				}
				_, _ = w.Write(body)
			}))
			defer server.Close()
			host, port, err := net.SplitHostPort(server.Listener.Addr().String())
			if err != nil {
				t.Fatal(err)
			}
			registry := peers.NewRegistry()
			discovery, err := newPeerDiscovery(registry, "node-b", "lab", net.JoinHostPort("", port), otherIdentity)
			if err != nil {
				t.Fatal(err)
			}
			discovery.lookup = func(context.Context, string) ([]net.IPAddr, error) {
				return []net.IPAddr{{IP: net.ParseIP(host)}}, nil
			}
			if err := discovery.poll(context.Background()); err == nil {
				t.Fatal("strict discovery accepted invalid state")
			}
			found, err := registry.List()
			if err != nil || len(found) != 0 {
				t.Fatalf("invalid peer registered: %+v, %v", found, err)
			}
		})
	}
	request := httptest.NewRequest(http.MethodGet, "/state", nil)
	request.Header.Set(peers.StateChallengeHeader, "invalid")
	response := httptest.NewRecorder()
	mux.ServeHTTP(response, request)
	if response.Code != http.StatusBadRequest {
		t.Fatalf("invalid challenge returned %d", response.Code)
	}
}
