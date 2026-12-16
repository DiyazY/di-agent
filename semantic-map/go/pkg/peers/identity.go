package peers

import (
	"crypto/ed25519"
	"crypto/rand"
	"crypto/x509"
	"encoding/base64"
	"encoding/binary"
	"encoding/json"
	"encoding/pem"
	"errors"
	"fmt"
	"os"
	"strings"
)

const (
	StateChallengeHeader = "X-Di-State-Challenge"
	StateSignatureHeader = "X-Di-State-Signature"
	MaxSignedStateBytes  = 8 << 20
)

// Identity signs local state and verifies state against operator-pinned keys.
type Identity struct {
	private ed25519.PrivateKey
	pins    map[string]ed25519.PublicKey
}

// LoadIdentity reads a PKCS#8 PEM private key and a JSON map of node IDs to
// base64-encoded Ed25519 public keys. The local ID must also be pinned.
func LoadIdentity(privatePath, pinsPath, self string) (*Identity, error) {
	raw, err := os.ReadFile(privatePath)
	if err != nil {
		return nil, fmt.Errorf("read signing key: %w", err)
	}
	block, rest := pem.Decode(raw)
	if block == nil || block.Type != "PRIVATE KEY" || len(strings.TrimSpace(string(rest))) != 0 {
		return nil, errors.New("signing key must be a single PKCS#8 PEM private key")
	}
	key, err := x509.ParsePKCS8PrivateKey(block.Bytes)
	if err != nil {
		return nil, fmt.Errorf("parse signing key: %w", err)
	}
	private, ok := key.(ed25519.PrivateKey)
	if !ok {
		return nil, errors.New("signing key must be Ed25519")
	}
	raw, err = os.ReadFile(pinsPath)
	if err != nil {
		return nil, fmt.Errorf("read pinned keys: %w", err)
	}
	var pins map[string]string
	if err := json.Unmarshal(raw, &pins); err != nil {
		return nil, fmt.Errorf("parse pinned keys: %w", err)
	}
	result := &Identity{private: private, pins: make(map[string]ed25519.PublicKey, len(pins))}
	keyOwners := make(map[string]string, len(pins))
	for name, encoded := range pins {
		key, err := base64.StdEncoding.DecodeString(encoded)
		if strings.TrimSpace(name) == "" || err != nil || len(key) != ed25519.PublicKeySize {
			return nil, fmt.Errorf("invalid pinned public key for node %q", name)
		}
		if other, ok := keyOwners[string(key)]; ok {
			return nil, fmt.Errorf("nodes %q and %q share a pinned key", other, name)
		}
		keyOwners[string(key)] = name
		result.pins[name] = ed25519.PublicKey(key)
	}
	if self == "" || !private.Public().(ed25519.PublicKey).Equal(result.pins[self]) {
		return nil, errors.New("local node ID must be pinned to the signing key")
	}
	return result, nil
}

func stateMessage(challenge, method, target string, body []byte) ([]byte, error) {
	nonce, err := base64.StdEncoding.DecodeString(challenge)
	if err != nil || len(nonce) != 32 {
		return nil, errors.New("invalid state challenge")
	}
	message := append([]byte("di-agent/state/v1\x00"), nonce...)
	message = binary.BigEndian.AppendUint64(message, uint64(len(method)))
	message = append(message, method...)
	message = binary.BigEndian.AppendUint64(message, uint64(len(target)))
	message = append(message, target...)
	return append(message, body...), nil
}

func NewStateChallenge() (string, error) {
	nonce := make([]byte, 32)
	if _, err := rand.Read(nonce); err != nil {
		return "", err
	}
	return base64.StdEncoding.EncodeToString(nonce), nil
}

func (i *Identity) Sign(challenge, method, target string, body []byte) (string, error) {
	message, err := stateMessage(challenge, method, target, body)
	if err != nil {
		return "", err
	}
	return base64.StdEncoding.EncodeToString(ed25519.Sign(i.private, message)), nil
}

func (i *Identity) Verify(owner, challenge, method, target, signature string, body []byte) error {
	key, ok := i.pins[owner]
	if !ok {
		return fmt.Errorf("node %q is not pinned", owner)
	}
	message, err := stateMessage(challenge, method, target, body)
	if err != nil {
		return err
	}
	sig, err := base64.StdEncoding.DecodeString(signature)
	if err != nil || !ed25519.Verify(key, message, sig) {
		return errors.New("invalid state signature")
	}
	return nil
}
