package agentmain

import (
	"context"
	"errors"
	"net"
	"net/http"
	"net/http/httptest"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/DiyazY/di-agent/pkg/peers"
	"github.com/DiyazY/di-agent/pkg/statemap"
)

func TestDiscoveredPeersFeedPeerStatePoll(t *testing.T) {
	first, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	port := first.Addr().(*net.TCPAddr).Port
	second, err := net.Listen("tcp", net.JoinHostPort("127.0.0.2", strconv.Itoa(port)))
	if err != nil {
		first.Close()
		t.Fatal(err)
	}
	for i, listener := range []net.Listener{first, second} {
		owner := []string{"node-a", "node-b"}[i]
		server := httptest.NewUnstartedServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			_, _ = w.Write([]byte(`{"owner":"` + owner + `"}`))
		}))
		server.Listener.Close()
		server.Listener = listener
		server.Start()
		t.Cleanup(server.Close)
	}
	for _, owner := range []string{"node-a", "node-b"} {
		registry := peers.NewRegistry()
		d, err := newPeerDiscovery(registry, owner, "lab", net.JoinHostPort("", strconv.Itoa(port)), nil)
		if err != nil {
			t.Fatal(err)
		}
		d.lookup = func(context.Context, string) ([]net.IPAddr, error) {
			return []net.IPAddr{{IP: net.ParseIP("127.0.0.1")}, {IP: net.ParseIP("127.0.0.2")}}, nil
		}
		if err := d.poll(context.Background()); err != nil {
			t.Fatal(err)
		}
		other := "node-a"
		if owner == other {
			other = "node-b"
		}
		store := statemap.NewPeerStore(owner, time.Minute)
		fetcher := &peerStateFetcher{registry: registry, store: store, client: peers.NewClient(time.Second)}
		if ok, failed := fetcher.fetchAll(context.Background()); ok != 1 || failed != 0 {
			t.Fatalf("%s: fetched %d, failed %d", owner, ok, failed)
		}
		if _, ok := store.Peer(other); !ok {
			t.Fatalf("%s did not collect %s", owner, other)
		}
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
