package agentmain

import (
	"context"
	"crypto/ed25519"
	"crypto/rand"
	"crypto/x509"
	"encoding/base64"
	"encoding/json"
	"encoding/pem"
	"errors"
	"flag"
	"fmt"
	"net"
	"net/http"
	"net/http/httptest"
	"net/http/httputil"
	"net/url"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/DiyazY/di-agent/pkg/peers"
	"github.com/DiyazY/di-agent/pkg/statemap"
)

func TestSignedStateStartupPoll(t *testing.T) {
	const configEnv = "DI_SIGNED_STATE_TEST_CONFIG"
	if config := os.Getenv(configEnv); config != "" {
		flag.CommandLine = flag.NewFlagSet("agent", flag.ExitOnError)
		os.Args = []string{"agent", "-config", config}
		Main()
		return
	}
	public, private, err := ed25519.GenerateKey(rand.Reader)
	if err != nil {
		t.Fatal(err)
	}
	der, err := x509.MarshalPKCS8PrivateKey(private)
	if err != nil {
		t.Fatal(err)
	}
	dir := t.TempDir()
	keyFile, pinsFile := filepath.Join(dir, "key.pem"), filepath.Join(dir, "pins.json")
	if err := os.WriteFile(keyFile, pem.EncodeToMemory(&pem.Block{Type: "PRIVATE KEY", Bytes: der}), 0600); err != nil {
		t.Fatal(err)
	}
	pins, err := json.Marshal(map[string]string{"local": base64.StdEncoding.EncodeToString(public)})
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(pinsFile, pins, 0600); err != nil {
		t.Fatal(err)
	}
	challenges := make(chan string, 1)
	peer := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		select {
		case challenges <- r.Header.Get(peers.StateChallengeHeader):
		default:
		}
		_, _ = w.Write([]byte(`{"owner":"remote"}`))
	}))
	defer peer.Close()
	listener, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	addr := listener.Addr().String()
	if err := listener.Close(); err != nil {
		t.Fatal(err)
	}
	config := fmt.Sprintf("node: {id: local, addr: %s}\npersist: {file: ''}\nsources: {interval: 0s}\npeers:\n  urls: [%s]\n  state_poll: 1s\n  identity: {enabled: true, private_key_file: %s, pins_file: %s}\n",
		strconv.Quote(addr), strconv.Quote(peer.URL), strconv.Quote(keyFile), strconv.Quote(pinsFile))
	configFile := filepath.Join(dir, "agent.yaml")
	if err := os.WriteFile(configFile, []byte(config), 0600); err != nil {
		t.Fatal(err)
	}
	executable, err := os.Executable()
	if err != nil {
		t.Fatal(err)
	}
	ctx, cancel := context.WithTimeout(context.Background(), 20*time.Second)
	cmd := exec.CommandContext(ctx, executable, "-test.run=^TestSignedStateStartupPoll$")
	cmd.Env = append(os.Environ(), configEnv+"="+configFile)
	logFile, err := os.Create(filepath.Join(dir, "agent.log"))
	if err != nil {
		t.Fatal(err)
	}
	cmd.Stdout, cmd.Stderr = logFile, logFile
	if err := cmd.Start(); err != nil {
		cancel()
		logFile.Close()
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := cmd.Process.Signal(os.Interrupt); err != nil {
			t.Logf("stop agent: %v", err)
		}
		if err := cmd.Wait(); err != nil {
			t.Errorf("agent exit: %v", err)
		}
		cancel()
		logFile.Close()
		if t.Failed() {
			if data, err := os.ReadFile(filepath.Join(dir, "agent.log")); err == nil {
				t.Logf("agent output:\n%s", data)
			}
		}
	})
	select {
	case challenge := <-challenges:
		if challenge == "" {
			t.Fatal("configured agent polled without a challenge")
		}
	case <-time.After(10 * time.Second):
		t.Fatal("configured agent did not poll peer")
	}
	httpClient := &http.Client{Timeout: time.Second}
	deadline := time.Now().Add(5 * time.Second)
	for time.Now().Before(deadline) {
		resp, err := httpClient.Get("http://" + addr + "/state/journal")
		if err == nil {
			var body struct {
				Events []statemap.Event `json:"events"`
			}
			decodeErr := json.NewDecoder(resp.Body).Decode(&body)
			resp.Body.Close()
			if decodeErr == nil {
				for _, event := range body.Events {
					if event.Kind == statemap.EventPeerStateRefused {
						return
					}
				}
			}
		}
		time.Sleep(50 * time.Millisecond)
	}
	t.Fatal("configured agent did not journal the unverified response")
}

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
	client := peers.NewStateClient(time.Second, otherIdentity)
	got, err := client.State(context.Background(), server.URL)
	if err != nil || got.PeerID != "node-a" {
		t.Fatalf("signed state: %+v, %v", got, err)
	}
	target, err := url.Parse(server.URL)
	if err != nil {
		t.Fatal(err)
	}
	proxy := httputil.NewSingleHostReverseProxy(target)
	proxyServer := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		r.URL.RawQuery = "id=none"
		proxy.ServeHTTP(w, r)
	}))
	defer proxyServer.Close()
	if _, err := client.State(context.Background(), proxyServer.URL); !errors.Is(err, peers.ErrUnverifiedState) {
		t.Fatalf("filtered state relayed as full state: %v", err)
	}

	local := statemap.New(statemap.Config{Owner: "node-b"}, statemap.NewJournal(0))
	pollRegistry := peers.NewRegistry()
	if _, err := pollRegistry.Add(server.URL, "node-a"); err != nil {
		t.Fatal(err)
	}
	store := statemap.NewPeerStore("node-b", time.Minute)
	fetcher := newPeerStateFetcher(pollRegistry, store, local, otherIdentity)
	if ok, failed := fetcher.fetchAll(context.Background()); ok != 1 || failed != 0 {
		t.Fatalf("signed poll: ok=%d failed=%d", ok, failed)
	}
	if _, ok := store.Peer("node-a"); !ok {
		t.Fatal("signed poll did not store peer state")
	}

	wrongMux := http.NewServeMux()
	registerStateRoutes(wrongMux, state, nil, nil, otherIdentity)
	wrongServer := httptest.NewServer(wrongMux)
	defer wrongServer.Close()
	wrongRegistry := peers.NewRegistry()
	if _, err := wrongRegistry.Add(wrongServer.URL, "node-a"); err != nil {
		t.Fatal(err)
	}
	wrongStore := statemap.NewPeerStore("node-b", time.Minute)
	wrongFetcher := newPeerStateFetcher(wrongRegistry, wrongStore, local, otherIdentity)
	if ok, failed := wrongFetcher.fetchAll(context.Background()); ok != 0 || failed != 1 {
		t.Fatalf("wrong-key poll: ok=%d failed=%d", ok, failed)
	}
	view := wrongStore.View(statemap.StateView{})
	if len(view.Peers) != 0 || len(view.Silent) != 0 {
		t.Fatalf("unverified state was stored or marked unreachable: %+v", view)
	}
	var refused int
	for _, event := range local.Journal().Events(0, 0) {
		if event.Kind == statemap.EventPeerUnreachable {
			t.Fatal("verification failure journalled as unreachable")
		}
		if event.Kind == statemap.EventPeerStateRefused {
			refused++
		}
	}
	if refused != 1 {
		t.Fatalf("got %d refusal events, want 1", refused)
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
					signature, err := identity.Sign(r.Header.Get(peers.StateChallengeHeader), r.Method, r.URL.RequestURI(), body)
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
	largeState := statemap.New(statemap.Config{Owner: strings.Repeat("a", peers.MaxSignedStateBytes)}, statemap.NewJournal(0))
	largeMux := http.NewServeMux()
	registerStateRoutes(largeMux, largeState, nil, nil, identity)
	challenge, err := peers.NewStateChallenge()
	if err != nil {
		t.Fatal(err)
	}
	largeRequest := httptest.NewRequest(http.MethodGet, "/state", nil)
	largeRequest.Header.Set(peers.StateChallengeHeader, challenge)
	largeResponse := httptest.NewRecorder()
	largeMux.ServeHTTP(largeResponse, largeRequest)
	if largeResponse.Code != http.StatusInternalServerError || largeResponse.Header().Get(peers.StateSignatureHeader) != "" {
		t.Fatalf("oversized signed response: status=%d", largeResponse.Code)
	}
}
