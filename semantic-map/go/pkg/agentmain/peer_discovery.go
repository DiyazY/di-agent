package agentmain

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log"
	"net"
	"net/http"
	"strconv"
	"strings"
	"time"

	"github.com/DiyazY/di-agent/pkg/peers"
)

const (
	discoveryInterval = 30 * time.Second
	discoveryTimeout  = 5 * time.Second
	discoveryMisses   = 3
	discoveryMaxState = 8 << 20
)

type peerDiscovery struct {
	registry *peers.Registry
	self     string
	host     string
	port     string
	lookup   func(context.Context, string) ([]net.IPAddr, error)
	probe    func(context.Context, string) (string, error)
	misses   map[string]int
}

func newPeerDiscovery(registry *peers.Registry, self, namespace, addr string, identity ...*peers.Identity) (*peerDiscovery, error) {
	if self == "" || namespace == "" {
		return nil, errors.New("peer discovery requires a node ID and POD_NAMESPACE")
	}
	_, port, err := net.SplitHostPort(addr)
	if err != nil {
		return nil, fmt.Errorf("peer discovery node address: %w", err)
	}
	n, err := strconv.Atoi(port)
	if err != nil || n < 1 || n > 65535 {
		return nil, errors.New("peer discovery requires a concrete HTTP port")
	}
	resolver := &net.Resolver{PreferGo: true, StrictErrors: true}
	client := &http.Client{Timeout: discoveryTimeout, Transport: &http.Transport{Proxy: nil},
		CheckRedirect: func(*http.Request, []*http.Request) error { return http.ErrUseLastResponse }}
	discovery := &peerDiscovery{
		registry: registry, self: self, host: "di-agent-discovery." + namespace + ".svc",
		port: port, lookup: resolver.LookupIPAddr, misses: make(map[string]int),
		probe: func(ctx context.Context, address string) (string, error) {
			req, err := http.NewRequestWithContext(ctx, http.MethodGet, address+"/state", nil)
			if err != nil {
				return "", err
			}
			resp, err := client.Do(req)
			if err != nil {
				return "", err
			}
			defer resp.Body.Close()
			if resp.StatusCode != http.StatusOK {
				return "", fmt.Errorf("state returned HTTP %d", resp.StatusCode)
			}
			data, err := io.ReadAll(io.LimitReader(resp.Body, discoveryMaxState+1))
			if err != nil {
				return "", err
			}
			if len(data) > discoveryMaxState {
				return "", errors.New("state response exceeds discovery limit")
			}
			var state struct {
				Owner string `json:"owner"`
			}
			if err := json.Unmarshal(data, &state); err != nil {
				return "", err
			}
			if strings.TrimSpace(state.Owner) == "" {
				return "", errors.New("state has no owner")
			}
			return state.Owner, nil
		},
	}
	if len(identity) > 0 && identity[0] != nil {
		stateClient := peers.NewClientWithHTTPClient(client)
		stateClient.SetIdentity(identity[0])
		discovery.probe = func(ctx context.Context, address string) (string, error) {
			state, err := stateClient.State(ctx, address)
			if err != nil {
				return "", err
			}
			return state.PeerID, nil
		}
	}
	return discovery, nil
}

func (d *peerDiscovery) poll(ctx context.Context) error {
	lookupCtx, cancel := context.WithTimeout(ctx, discoveryTimeout)
	addresses, err := d.lookup(lookupCtx, d.host)
	cancel()
	if err != nil {
		return fmt.Errorf("resolve %s: %w", d.host, err)
	}
	if len(addresses) == 0 {
		return errors.New("discovery DNS returned no addresses")
	}
	present := make(map[string]bool, len(addresses))
	var errs []error
	for _, address := range addresses {
		if ctx.Err() != nil {
			return ctx.Err()
		}
		if address.IP == nil || address.Zone != "" {
			return errors.New("discovery DNS returned an invalid address")
		}
		url := "http://" + net.JoinHostPort(address.IP.String(), d.port)
		if present[url] {
			continue
		}
		present[url] = true
		if _, known := d.misses[url]; known {
			d.misses[url] = 0
			peer, err := d.registry.GetByURL(url)
			if err != nil {
				errs = append(errs, err)
				continue
			}
			if peer != nil {
				continue
			}
		}
		probeCtx, cancel := context.WithTimeout(ctx, discoveryTimeout)
		owner, err := d.probe(probeCtx, url)
		cancel()
		if err != nil {
			errs = append(errs, fmt.Errorf("probe %s: %w", url, err))
			continue
		}
		if owner == d.self {
			continue
		}
		if _, err := d.registry.AddDiscovered(url); err != nil {
			errs = append(errs, fmt.Errorf("register %s: %w", url, err))
			continue
		}
		d.misses[url] = 0
	}
	for url, misses := range d.misses {
		if present[url] {
			continue
		}
		misses++
		if misses >= discoveryMisses {
			d.registry.RemoveDiscovered(url)
			delete(d.misses, url)
		} else {
			d.misses[url] = misses
		}
	}
	return errors.Join(errs...)
}

func (d *peerDiscovery) run(ctx context.Context) {
	for {
		if err := d.poll(ctx); err != nil && ctx.Err() == nil {
			log.Printf("peer discovery: %v", err)
		}
		timer := time.NewTimer(discoveryInterval)
		select {
		case <-ctx.Done():
			timer.Stop()
			return
		case <-timer.C:
		}
	}
}
