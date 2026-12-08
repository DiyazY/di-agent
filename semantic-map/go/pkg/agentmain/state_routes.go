package agentmain

import (
	"encoding/json"
	"fmt"
	"io"
	"log"
	"math"
	"net/http"
	"slices"
	"strconv"
	"strings"
	"time"

	"github.com/DiyazY/di-agent/pkg/autonomy"
	"github.com/DiyazY/di-agent/pkg/explain"
	"github.com/DiyazY/di-agent/pkg/peers"
	"github.com/DiyazY/di-agent/pkg/statemap"
	"github.com/DiyazY/di-agent/pkg/types"
)

// stateResponse is GET /state: the view, and how far discovery was rationed. The
// census counts the whole map; Discovery counts the pairs the proposer could and
// did test, which no filter narrows.
type stateResponse struct {
	statemap.StateView
	Discovery *types.DiscoveryCounts `json:"discovery,omitempty"`
	// Autonomy is the level, models and thresholds the agent reviews candidates
	// under, so a reader of the map can see who shaped it.
	Autonomy *autonomy.Status `json:"autonomy,omitempty"`
}

// registerStateRoutes exposes the state model: what the system exhibits, how its
// properties relate, and why the agent answered as it did.
//
// The surface is deliberately query-shaped rather than dump-shaped. An operator
// debugging a decision asks "what did it think was going on", and the answer needs
// to be one request naming a property, not a graph export they then have to read.
//
// discovery, when non-nil, supplies the proposer's rationing counts for GET /state:
// an empty candidate list means nothing only if the pairs were actually tested.
func registerStateRoutes(mux *http.ServeMux, sm *statemap.Map, discovery func() (*types.DiscoveryCounts, error),
	autonomyOf func() *autonomy.Status, identity *peers.Identity) {
	if sm == nil {
		return
	}

	// GET /state — the current system. No arguments answers the common question;
	// filters narrow it.
	//
	//   ?kind=observed|derived         (repeatable, or comma-separated)
	//   ?status=active|stale|unobservable|retired   (repeatable, or comma-separated)
	//   ?min-confidence=0.5
	//   ?related-to=<property>         one-hop neighbourhood
	//   ?id=<property>                 (repeatable)
	//   ?subject=<kind>:<identity>     one subject's properties (the census still counts all)
	mux.HandleFunc("GET /state", func(w http.ResponseWriter, r *http.Request) {
		q := statemap.Query{
			IDs:       r.URL.Query()["id"],
			RelatedTo: r.URL.Query().Get("related-to"),
			Subject:   r.URL.Query().Get("subject"),
		}
		// An unrecognised value is refused rather than matched against nothing: an
		// empty selection reads as "there are none", which is the one answer a typo
		// must not be able to produce.
		kinds, err := enumParam(r, "kind", statemap.Observed, statemap.Derived)
		if err != nil {
			writeError(w, http.StatusBadRequest, err.Error())
			return
		}
		q.Kinds = kinds
		statuses, err := enumParam(r, "status", statemap.Active, statemap.Stale, statemap.Unobservable, statemap.Retired)
		if err != nil {
			writeError(w, http.StatusBadRequest, err.Error())
			return
		}
		q.Statuses = statuses
		if v := r.URL.Query().Get("min-confidence"); v != "" {
			f, err := strconv.ParseFloat(v, 64)
			if err != nil {
				writeError(w, http.StatusBadRequest, "min-confidence must be a number")
				return
			}
			q.MinConfidence = f
		}
		view := stateResponse{StateView: sm.State(q)}
		if discovery != nil {
			d, err := discovery()
			if err != nil {
				writeError(w, http.StatusInternalServerError, err.Error())
				return
			}
			view.Discovery = d
		}
		if autonomyOf != nil {
			view.Autonomy = autonomyOf()
		}
		if identity == nil || r.Header.Get(peers.StateChallengeHeader) == "" {
			writeJSON(w, view)
			return
		}
		data, err := json.Marshal(view)
		if err != nil {
			writeError(w, http.StatusInternalServerError, "cannot encode state")
			return
		}
		data = append(data, '\n')
		if len(data) > peers.MaxSignedStateBytes {
			log.Printf("state: signed response exceeds %d bytes", peers.MaxSignedStateBytes)
			writeError(w, http.StatusInternalServerError, "signed state response exceeds size limit")
			return
		}
		signature, err := identity.Sign(r.Header.Get(peers.StateChallengeHeader), r.Method, r.URL.RequestURI(), data)
		if err != nil {
			writeError(w, http.StatusBadRequest, err.Error())
			return
		}
		w.Header().Set("Content-Type", "application/json")
		w.Header().Set(peers.StateSignatureHeader, signature)
		if _, err := w.Write(data); err != nil {
			log.Printf("state: writing signed response: %v", err)
		}
	})

	// GET /state/properties/{id} — one property, or its explanation as text when
	// Accept asks for it. The text form exists so a human can read the answer in a
	// terminal without a client to render JSON.
	mux.HandleFunc("GET /state/properties/{id}", func(w http.ResponseWriter, r *http.Request) {
		id := r.PathValue("id")
		// A property the sweep forgot answers 410, not 404: it existed, and a
		// decision that read it still names it.
		if at, gone := sm.Forgotten(id); gone {
			w.Header().Set("Content-Type", "application/json")
			w.WriteHeader(http.StatusGone)
			_ = json.NewEncoder(w).Encode(map[string]any{"id": id, "retired_at": at, "forgotten": true})
			return
		}
		if strings.Contains(r.Header.Get("Accept"), "text/plain") {
			out, err := sm.Explain(id)
			if err != nil {
				writeError(w, http.StatusNotFound, err.Error())
				return
			}
			w.Header().Set("Content-Type", "text/plain; charset=utf-8")
			_, _ = w.Write([]byte(out))
			return
		}
		p, ok := sm.Property(id)
		if !ok {
			writeError(w, http.StatusNotFound, "no property "+id)
			return
		}
		writeJSON(w, map[string]any{
			"property":      p,
			"relationships": sm.Relationships("", id),
			"influences":    sm.Relationships(id, ""),
			"revision":      sm.Revision(),
		})
	})

	// POST /state/properties — declare a property. The explicit path for a
	// collector that knows what it will report; observation alone also admits.
	mux.HandleFunc("POST /state/properties", func(w http.ResponseWriter, r *http.Request) {
		if err := requireJSON(r); err != nil {
			writeError(w, http.StatusBadRequest, err.Error())
			return
		}
		var p statemap.Property
		if err := json.NewDecoder(r.Body).Decode(&p); err != nil {
			writeError(w, http.StatusBadRequest, err.Error())
			return
		}
		if err := sm.DeclareProperty(p); err != nil {
			writeError(w, http.StatusBadRequest, err.Error())
			return
		}
		w.WriteHeader(http.StatusNoContent)
	})

	// DELETE /state/properties/{id}?reason=... — retire a property.
	//
	// A reason is required. Retirement is a claim that something stopped being part
	// of the system, and a claim with no stated basis is not auditable.
	mux.HandleFunc("DELETE /state/properties/{id}", func(w http.ResponseWriter, r *http.Request) {
		reason := r.URL.Query().Get("reason")
		if reason == "" {
			writeError(w, http.StatusBadRequest,
				"reason is required: a retirement with no stated basis cannot be audited")
			return
		}
		actor := r.URL.Query().Get("actor")
		if actor == "" {
			actor = "operator"
		}
		if err := sm.RetireProperty(r.PathValue("id"), reason, actor); err != nil {
			writeError(w, http.StatusNotFound, err.Error())
			return
		}
		w.WriteHeader(http.StatusNoContent)
	})

	// GET /state/relationships?from=&to=
	mux.HandleFunc("GET /state/relationships", func(w http.ResponseWriter, r *http.Request) {
		writeJSON(w, map[string]any{
			"relationships": sm.Relationships(r.URL.Query().Get("from"), r.URL.Query().Get("to")),
			"revision":      sm.Revision(),
		})
	})

	// POST /state/relationships — declare a relationship between two properties.
	mux.HandleFunc("POST /state/relationships", func(w http.ResponseWriter, r *http.Request) {
		if err := requireJSON(r); err != nil {
			writeError(w, http.StatusBadRequest, err.Error())
			return
		}
		var rel statemap.Relationship
		if err := json.NewDecoder(r.Body).Decode(&rel); err != nil {
			writeError(w, http.StatusBadRequest, err.Error())
			return
		}
		if err := sm.DeclareRelationship(rel); err != nil {
			writeError(w, http.StatusBadRequest, err.Error())
			return
		}
		w.WriteHeader(http.StatusNoContent)
	})

	// DELETE /state/relationships/{id}?reason=...
	mux.HandleFunc("DELETE /state/relationships/{id}", func(w http.ResponseWriter, r *http.Request) {
		reason := r.URL.Query().Get("reason")
		if reason == "" {
			writeError(w, http.StatusBadRequest, "reason is required")
			return
		}
		actor := r.URL.Query().Get("actor")
		if actor == "" {
			actor = "operator"
		}
		if err := sm.RetireRelationship(r.PathValue("id"), reason, actor); err != nil {
			writeError(w, http.StatusNotFound, err.Error())
			return
		}
		w.WriteHeader(http.StatusNoContent)
	})

	// POST /state/relationships/{id}/strength — the operator assertion path.
	mux.HandleFunc("POST /state/relationships/{id}/strength", func(w http.ResponseWriter, r *http.Request) {
		if err := requireJSON(r); err != nil {
			writeError(w, http.StatusBadRequest, err.Error())
			return
		}
		var body struct {
			Strength float64 `json:"strength"`
			Actor    string  `json:"actor"`
			Reason   string  `json:"reason"`
		}
		if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
			writeError(w, http.StatusBadRequest, err.Error())
			return
		}
		if body.Reason == "" {
			writeError(w, http.StatusBadRequest,
				"reason is required: an assertion overrides what the system showed, so "+
					"the record needs to say on what basis")
			return
		}
		if body.Actor == "" {
			body.Actor = "operator"
		}
		if err := sm.AssertRelationshipStrength(r.PathValue("id"), body.Strength,
			body.Actor, body.Reason); err != nil {
			writeError(w, http.StatusNotFound, err.Error())
			return
		}
		rel, _ := sm.Relationship(r.PathValue("id"))
		eff, known := rel.Effective()
		resp := map[string]any{
			"relationship": rel,
			"basis":        rel.Basis(),
			"note": "an assertion outranks both learned layers and takes effect in " +
				"full; the learned estimates are kept beside it so what was measured " +
				"stays readable",
		}
		if known {
			resp["effective"] = eff
		} else {
			resp["effective"] = nil
		}
		writeJSON(w, resp)
	})

	// GET /state/journal?since=<revision>&limit=N — the change record.
	mux.HandleFunc("GET /state/journal", func(w http.ResponseWriter, r *http.Request) {
		since, _ := strconv.ParseUint(r.URL.Query().Get("since"), 10, 64)
		limit, _ := strconv.Atoi(r.URL.Query().Get("limit"))
		held, dropped, oldest := sm.Journal().Stats()
		body := map[string]any{
			"events":      sm.Journal().Events(since, limit),
			"revision":    sm.Revision(),
			"incarnation": sm.Journal().Incarnation(),
			"seq":         sm.Journal().Seq(),
			// Reporting the window explicitly stops a caller from reading an absence
			// as evidence that nothing happened.
			"held":            held,
			"dropped":         dropped,
			"oldest_revision": oldest,
		}
		if stats, ok := sm.Journal().LogStats(); ok {
			body["log"] = stats
		}
		writeJSON(w, body)
	})

	// GET /state/decisions?kind=&limit=N and GET /state/decisions/{id}[?chain=1] — the trace.
	mux.HandleFunc("GET /state/decisions", func(w http.ResponseWriter, r *http.Request) {
		limit, _ := strconv.Atoi(r.URL.Query().Get("limit"))
		if limit <= 0 {
			limit = 20
		}
		writeJSON(w, map[string]any{
			"decisions": sm.Journal().Decisions(limit, r.URL.Query().Get("kind")),
			"revision":  sm.Revision(),
		})
	})

	mux.HandleFunc("GET /state/decisions/{id}", func(w http.ResponseWriter, r *http.Request) {
		var body any
		var from string
		var ok bool
		var err error
		if r.URL.Query().Get("chain") == "1" {
			body, from, ok, err = resolveChain(sm.Journal(), r.PathValue("id"))
		} else {
			body, from, ok, err = resolveDecision(sm.Journal(), r.PathValue("id"))
		}
		if err != nil {
			writeError(w, http.StatusInternalServerError, err.Error())
			return
		}
		if !ok {
			writeDecisionMiss(w, sm, r.PathValue("id"))
			return
		}
		if from == "log" {
			// Say where the answer came from: a log hit was evicted from memory.
			raw, err := json.Marshal(body)
			var m map[string]any
			if err == nil {
				err = json.Unmarshal(raw, &m)
			}
			if err != nil {
				writeError(w, http.StatusInternalServerError, err.Error())
				return
			}
			m["from"] = "log"
			body = m
		}
		writeJSON(w, body)
	})

	// GET /state/decisions/{id}/explain — the decision and its chain as plain text,
	// rendered from the records alone, so a node with no model can still say why.
	mux.HandleFunc("GET /state/decisions/{id}/explain", func(w http.ResponseWriter, r *http.Request) {
		chain, from, ok, err := resolveChain(sm.Journal(), r.PathValue("id"))
		if err != nil {
			writeError(w, http.StatusInternalServerError, err.Error())
			return
		}
		if !ok {
			writeDecisionMiss(w, sm, r.PathValue("id"))
			return
		}
		text := explain.Narrate(*chain.Decision, chain.Cites)
		if from == "log" {
			text = strings.TrimRight(text, "\n") + "\nsource: log\n"
		}
		w.Header().Set("Content-Type", "text/plain; charset=utf-8")
		_, _ = io.WriteString(w, text)
	})

	// GET /state/estimate?target=<property>[&id=…][&assume=<property>=<value>]*[&without=<subject|property>]*
	//
	// Answers FROM the map and records the answer with the state that produced it —
	// and, when the question is a counterfactual, with what was supposed. See
	// statemap.Map.Estimate for the arithmetic and the standing caveats.
	mux.HandleFunc("GET /state/estimate", func(w http.ResponseWriter, r *http.Request) {
		q := r.URL.Query()
		target := q.Get("target")
		if target == "" {
			writeError(w, http.StatusBadRequest, "target is required: name the property to estimate")
			return
		}
		for _, x := range q["without"] {
			if x == "" {
				writeError(w, http.StatusBadRequest, "without must name a subject or a property")
				return
			}
		}
		if id := q.Get("id"); id != "" {
			if _, used := sm.Journal().Decision(id); used {
				writeError(w, http.StatusConflict, "decision id "+id+" is already used; choose another or omit id")
				return
			}
		}
		req := statemap.EstimateRequest{ID: q.Get("id"), Target: target, Without: q["without"]}
		for _, a := range q["assume"] {
			key, val, ok := strings.Cut(a, "=")
			if !ok || key == "" {
				writeError(w, http.StatusBadRequest, "assume must be <property>=<value>: "+a)
				return
			}
			f, err := strconv.ParseFloat(val, 64)
			if err != nil || math.IsNaN(f) || math.IsInf(f, 0) {
				writeError(w, http.StatusBadRequest, "assume value must be a finite number: "+a)
				return
			}
			if req.Assume == nil {
				req.Assume = map[string]float64{}
			}
			req.Assume[key] = f
		}
		res := sm.Estimate(req)
		if res.Err != "" {
			writeErrorWithBody(w, http.StatusNotFound, map[string]any{
				"error": res.Err, "decision_id": res.DecisionID, "caveats": res.Caveats,
			})
			return
		}
		writeJSON(w, res)
	})

	// POST /state/sweep — apply lifecycle transitions now.
	//
	// Exposed because staleness is time-based and an operator inspecting a quiet
	// system should not have to wait for a timer to see the map admit that its
	// properties have gone quiet.
	mux.HandleFunc("POST /state/sweep", func(w http.ResponseWriter, r *http.Request) {
		stale, retired := sm.Sweep()
		writeJSON(w, map[string]any{
			"stale": stale, "retired": retired,
			"revision": sm.Revision(), "at": time.Now().UTC(),
		})
	})
}

// writeErrorWithBody emits a JSON error carrying extra fields, used where the
// failure itself is worth tracing.
func writeErrorWithBody(w http.ResponseWriter, status int, body map[string]any) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	_ = json.NewEncoder(w).Encode(body)
}

// enumParam reads a query parameter that takes values from a closed set, repeated
// (?status=a&status=b) or comma-separated (?status=a,b), and refuses any value
// outside the set.
func enumParam[T ~string](r *http.Request, name string, allowed ...T) ([]T, error) {
	var out []T
	for _, raw := range r.URL.Query()[name] {
		for _, v := range strings.Split(raw, ",") {
			v = strings.TrimSpace(v)
			if v == "" {
				continue
			}
			if !slices.Contains(allowed, T(v)) {
				return nil, fmt.Errorf("%s=%q is not one of %v", name, v, allowed)
			}
			out = append(out, T(v))
		}
	}
	return out, nil
}

// writeDecisionMiss answers a decision neither the journal nor its log holds. 410
// rather than 404 when the journal has dropped entries: the decision may well have
// happened and been evicted by the bound before the log existed or past what it
// keeps, and a caller has to be able to tell that from one that never existed.
func writeDecisionMiss(w http.ResponseWriter, sm *statemap.Map, id string) {
	held, dropped, oldest := sm.Journal().Stats()
	if dropped > 0 {
		writeError(w, http.StatusGone, "decision "+id+
			" is not held; the journal holds "+strconv.Itoa(held)+
			" entries from revision "+strconv.FormatUint(oldest, 10)+
			" and has dropped "+strconv.FormatUint(dropped, 10))
		return
	}
	writeError(w, http.StatusNotFound, "no decision "+id)
}
