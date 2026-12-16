package agentmain

import (
	"context"
	"errors"
	"net"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"github.com/DiyazY/di-agent/pkg/peers"
	"github.com/DiyazY/di-agent/pkg/statemap"
)

func TestDiscoveredPeersFeedPeerStatePoll(t *testing.T) {
	listener, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	server := httptest.NewUnstartedServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_, _ = w.Write([]byte(`{"owner":"node-b"}`))
	}))
	server.Listener.Close()
	server.Listener = listener
	server.Start()
	defer server.Close()
	_, port, err := net.SplitHostPort(listener.Addr().String())
	if err != nil {
		t.Fatal(err)
	}
	for _, owner := range []string{"node-a", "node-b"} {
		registry := peers.NewRegistry()
		d, err := newPeerDiscovery(registry, owner, "lab", net.JoinHostPort("", port), nil)
		if err != nil {
			t.Fatal(err)
		}
		d.lookup = func(context.Context, string) ([]net.IPAddr, error) {
			return []net.IPAddr{{IP: net.ParseIP("127.0.0.1")}}, nil
		}
		if err := d.poll(context.Background()); err != nil {
			t.Fatal(err)
		}
		if owner == "node-b" {
			list, err := registry.List()
			if err != nil || len(list) != 0 {
				t.Fatalf("self was registered: %+v, %v", list, err)
			}
			continue
		}
		store := statemap.NewPeerStore(owner, time.Minute)
		fetcher := &peerStateFetcher{registry: registry, store: store, client: peers.NewClient(time.Second)}
		if ok, failed := fetcher.fetchAll(context.Background()); ok != 1 || failed != 0 {
			t.Fatalf("%s: fetched %d, failed %d", owner, ok, failed)
		}
		if _, ok := store.Peer("node-b"); !ok {
			t.Fatalf("%s did not collect node-b", owner)
		}
	}
}

func TestDiscoveryPreservesTrustAcrossExpiry(t *testing.T) {
	for _, tc := range []struct {
		name     string
		trust    float64
		penalty  time.Time
		operator bool
	}{
		{name: "penalty", trust: .45, penalty: time.Date(2026, 1, 2, 3, 4, 5, 0, time.UTC)},
		{name: "operator override", trust: .2, operator: true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			registry := peers.NewRegistry()
			d, err := newPeerDiscovery(registry, "self", "lab", ":8080", nil)
			if err != nil {
				t.Fatal(err)
			}
			addresses := []net.IPAddr{{IP: net.ParseIP("127.0.0.2")}}
			d.lookup = func(context.Context, string) ([]net.IPAddr, error) { return addresses, nil }
			d.probe = func(_ context.Context, address string) (string, error) { return address, nil }
			ctx := context.Background()
			if err := d.poll(ctx); err != nil {
				t.Fatal(err)
			}
			peer, err := registry.GetByURL("http://127.0.0.2:8080")
			if err != nil || peer == nil {
				t.Fatalf("discovered peer: %+v, %v", peer, err)
			}
			if tc.operator {
				err = registry.SetTrust(peer.ID, tc.trust)
			} else {
				err = registry.Penalise(peer.ID, tc.penalty)
			}
			if err != nil {
				t.Fatal(err)
			}
			addresses = []net.IPAddr{{IP: net.ParseIP("127.0.0.1")}}
			for range discoveryMisses {
				if err := d.poll(ctx); err != nil {
					t.Fatal(err)
				}
			}
			if got, err := registry.Get(peer.ID); err != nil || got != nil {
				t.Fatalf("expired peer: %+v, %v", got, err)
			}
			saved := registry.Trusts()[peer.ID]
			if saved.Trust != tc.trust || !saved.LastPenalised.Equal(tc.penalty) {
				t.Fatalf("saved trust: %+v", saved)
			}
			restored := peers.NewRegistry()
			restored.RestoreTrust(registry.Trusts())
			restoredPeer, err := restored.AddDiscovered(peer.URL)
			if err != nil || restoredPeer.Trust != tc.trust || !restoredPeer.LastPenalised.Equal(tc.penalty) {
				t.Fatalf("trust after restart: %+v, %v", restoredPeer, err)
			}
			addresses = []net.IPAddr{{IP: net.ParseIP("127.0.0.2")}}
			if err := d.poll(ctx); err != nil {
				t.Fatal(err)
			}
			got, err := registry.Get(peer.ID)
			if err != nil || got == nil || got.Trust != tc.trust || !got.LastPenalised.Equal(tc.penalty) {
				t.Fatalf("rediscovered peer: %+v, %v", got, err)
			}
		})
	}
}

func TestPeerDiscoveryReconcilesAndProtectsManualPeers(t *testing.T) {
	registry := peers.NewRegistry()
	d, err := newPeerDiscovery(registry, "self", "lab", ":8080", nil)
	if err != nil {
		t.Fatal(err)
	}
	addresses := []net.IPAddr{{IP: net.ParseIP("127.0.0.1")}, {IP: net.ParseIP("127.0.0.2")},
		{IP: net.ParseIP("127.0.0.3")}, {IP: net.ParseIP("127.0.0.2")}}
	var lookupErr error
	d.lookup = func(context.Context, string) ([]net.IPAddr, error) { return addresses, lookupErr }
	d.probe = func(_ context.Context, url string) (string, error) {
		if strings.Contains(url, "127.0.0.1") {
			return "self", nil
		}
		return url, nil
	}
	ctx := context.Background()
	if err := d.poll(ctx); err != nil {
		t.Fatal(err)
	}
	list, _ := registry.List()
	if len(list) != 2 || list[0].Trust != .5 || list[1].Trust != .5 {
		t.Fatalf("unexpected discovered peers: %+v", list)
	}
	manual, err := registry.Add("http://127.0.0.2:8080", "")
	if err != nil {
		t.Fatal(err)
	}
	if err := registry.SetTrust(manual.ID, .9); err != nil {
		t.Fatal(err)
	}
	addresses = addresses[:1]
	lookupErr = errors.New("DNS unavailable")
	for range discoveryMisses + 1 {
		if err := d.poll(ctx); err == nil {
			t.Fatal("DNS failure was not reported")
		}
	}
	list, _ = registry.List()
	if len(list) != 2 {
		t.Fatal("DNS failure removed peers")
	}
	lookupErr = nil
	for range discoveryMisses {
		if err := d.poll(ctx); err != nil {
			t.Fatal(err)
		}
	}
	list, _ = registry.List()
	if len(list) != 1 || list[0].URL != manual.URL || list[0].Trust != .9 {
		t.Fatalf("departure lost manual peer or retained discovered peer: %+v", list)
	}
	addresses = append(addresses, net.IPAddr{IP: net.ParseIP("127.0.0.3")})
	if err := d.poll(ctx); err != nil {
		t.Fatal(err)
	}
	list, _ = registry.List()
	if len(list) != 2 {
		t.Fatal("returning peer not rediscovered")
	}
}

func TestPeerDiscoveryProbeRejectsRedirectAndOversizedState(t *testing.T) {
	d, err := newPeerDiscovery(peers.NewRegistry(), "self", "lab", ":8080", nil)
	if err != nil {
		t.Fatal(err)
	}

	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/state":
			http.Redirect(w, r, "/redirected", http.StatusFound)
		default:
			t.Error("redirect followed")
		}
	}))
	defer server.Close()
	if _, err := d.probe(context.Background(), server.URL); err == nil {
		t.Fatal("redirect accepted")
	}
	large := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_, _ = w.Write([]byte(strings.Repeat("x", discoveryMaxState+1)))
	}))
	defer large.Close()
	if _, err := d.probe(context.Background(), large.URL); err == nil {
		t.Fatal("oversized response accepted")
	}
}

func TestPeerDiscoveryRequiresNamespaceAndPort(t *testing.T) {
	for _, input := range []struct {
		self, namespace, address string
	}{
		{"", "lab", ":8080"},
		{"node", "", ":8080"},
		{"node", "lab", ":0"},
		{"node", "lab", "localhost"},
	} {
		if _, err := newPeerDiscovery(peers.NewRegistry(), input.self, input.namespace, input.address, nil); err == nil {
			t.Fatalf("invalid discovery config accepted: %+v", input)
		}
	}
}
