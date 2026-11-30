// Command labelgen exports labelled relationship candidates from scripted scenarios,
// for training and evaluating the models that review them.
//
// Usage:
//
//	labelgen export -scenarios <dir-or-file>[,<dir-or-file>...] -out <dir> [-split-by-family]
//	                [-domain <domain_spec.json|none>] [-max-pairs N]
//
// Each scenario runs through the scripted collector, the edge-minimal profile the
// daemon builds (the real proposer), and the real autonomy reviewer at the default
// level, rules and renderer. A candidate is recorded at the cycle that first reviews
// it, with the Evidence that review built, its text-v2 rendering, the tier 0 outcome,
// the ground-truth label from the scenario's coupling graph (scripted.Labels), and the
// pair's stratum (scripted.StratumOf, from the generator's mechanism tags) for
// per-stratum evaluation.
// Output:
//
//	<out>/tier0/*.jsonl          candidates the tier 0 rules settled at that review
//	<out>/tier1/*.jsonl          the rest: what the deployed tier 1 would receive
//	<out>/reviews/*.jsonl        every later review of a candidate, re-proposals included
//	<out>/snapshots/<id>.json    the map at each review moment, for tier-2 replay
//	<out>/summary.json           the domain spec's path and sha256; counts per family,
//	                             tier, label and stratum
//
// A candidate with an end the scenario does not emit has no ground truth: it is
// counted in the summary and not written. Scripted samples carry a constant source,
// so a scenario's name reaches the output only in the scenario and id fields.
//
// The same scenario files give byte-identical output.
//
// Exporting a live agent's session run with decision backend capture (exportlive.go):
//
//	labelgen export-live -session <id> -journal <journal.ndjson[,journal.ndjson.1]>
//	                     -capture <capture_dir> [-phases <phases.jsonl>] -out <dir>
//
// writes <out>/records.jsonl (first reviews, sorted by id, label "unassigned"),
// <out>/reviews.jsonl, <out>/snapshots/<id>.json and <out>/summary.json. A journal
// whose sequence numbers do not run unbroken from the session's start is an error.
//
// Replaying a review moment (toolserver.go, gate.go):
//
//	labelgen tools -snapshot <snapshot.json> [-registry review|explain] [-transcript <out.jsonl>]
//	labelgen tools -schemas [-registry review|explain]
//	labelgen gate -snapshot <snapshot.json> [-task review|explain] [-candidate <id>]
//	              [-require <property>]... [-require-edge <from>|<to>|<label>]...
//	              [-transcript <episode.jsonl>] [-redact]      # the answer JSON on stdin
//
// tools reads one tool call per line on stdin, {"tool": ..., "args": {...}} with an
// optional "registry", and writes one line per call on stdout: the content the live
// loop would put in the tool message, byte for byte; -transcript also appends each
// answered call with its response to a file, the episode's transcript. -schemas
// prints the tools a replayed model is offered. gate prints {"passed": bool,
// "violations": [...]} and exits 0 whether or not the answer passed; a non-zero exit
// is a fault in the call. gate.go lists the rules each flag turns on.
package main

import (
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"log"
	"os"
	"strings"
	"time"

	"github.com/DiyazY/di-agent/internal/minimal"
	"github.com/DiyazY/di-agent/pkg/domain"
)

const usage = `usage:
  labelgen export -scenarios <dir-or-files> -out <dir> [-split-by-family] [-domain <path|none>] [-max-pairs N]
  labelgen export-live -session <id> -journal <journal.ndjson[,journal.ndjson.1]> -capture <capture_dir>
                       [-phases <phases.jsonl>] [-node <id>] -out <dir>
  labelgen tools -snapshot <snapshot.json> [-registry review|explain] [-transcript <out.jsonl>]   (tool calls on stdin)
  labelgen tools -schemas [-registry review|explain]
  labelgen gate -snapshot <snapshot.json> [-task review|explain] [-candidate <id>] [-require <property>]...
                [-require-edge <from>|<to>|<label>]... [-transcript <episode.jsonl>] [-redact]   (answer JSON on stdin)`

func main() {
	if len(os.Args) < 2 {
		fmt.Fprintln(os.Stderr, usage)
		os.Exit(2)
	}
	// Times in the output are rendered in the local zone; UTC keeps the output the
	// same wherever the command runs.
	time.Local = time.UTC
	switch os.Args[1] {
	case "export":
		export(os.Args[2:])
	case "export-live":
		exportLive(os.Args[2:])
	case "tools":
		tools(os.Args[2:])
	case "gate":
		gate(os.Args[2:])
	default:
		fmt.Fprintln(os.Stderr, usage)
		os.Exit(2)
	}
}

func tools(args []string) {
	fs := flag.NewFlagSet("tools", flag.ExitOnError)
	snapshot := fs.String("snapshot", "", "snapshot file written by labelgen export")
	registry := fs.String("registry", RegistryReview, "tool registry for calls that name none: review or explain")
	schemas := fs.Bool("schemas", false, "print the tools a replayed model is offered, and exit")
	transcript := fs.String("transcript", "", "also append every answered call, with its response, to this "+
		"file: the episode's transcript for `labelgen gate -transcript`")
	_ = fs.Parse(args)
	log.SetOutput(io.Discard)
	if *schemas {
		out, err := ToolSchemas(*registry)
		if err != nil {
			fatal(err)
		}
		b, err := json.MarshalIndent(out, "", "  ")
		if err != nil {
			fatal(err)
		}
		fmt.Println(string(b))
		return
	}
	if *snapshot == "" {
		fs.Usage()
		os.Exit(2)
	}
	if _, err := ToolSchemas(*registry); err != nil {
		fatal(err)
	}
	s, err := LoadSnapshot(*snapshot)
	if err != nil {
		fatal(err)
	}
	var tw io.Writer
	if *transcript != "" {
		f, err := os.OpenFile(*transcript, os.O_CREATE|os.O_WRONLY|os.O_APPEND, 0o644)
		if err != nil {
			fatal(err)
		}
		defer f.Close()
		tw = f
	}
	if err := serveTools(s, *registry, os.Stdin, os.Stdout, tw); err != nil {
		fatal(err)
	}
}

// multiFlag is a repeatable string flag.
type multiFlag []string

func (m *multiFlag) String() string     { return strings.Join(*m, ",") }
func (m *multiFlag) Set(v string) error { *m = append(*m, v); return nil }

func gate(args []string) {
	fs := flag.NewFlagSet("gate", flag.ExitOnError)
	snapshot := fs.String("snapshot", "", "snapshot file written by labelgen export")
	task := fs.String("task", "", "the answer form required: review or explain (empty: inferred)")
	candidate := fs.String("candidate", "", "the reviewed candidate's id (review): its ends are required "+
		"citations and a confirm's from is checked against them")
	transcript := fs.String("transcript", "", "the episode's tool calls, as `labelgen tools -transcript` writes "+
		"them: every cited element and number must appear in a response")
	redactFlag := fs.Bool("redact", false, "keep the values the map holds out of the violations")
	var reqProps, reqEdges multiFlag
	fs.Var(&reqProps, "require", "a property the answer must cite with its value (repeatable)")
	fs.Var(&reqEdges, "require-edge", "a relationship <from>|<to>|<label> the answer must cite with its ends "+
		"and a number (repeatable)")
	_ = fs.Parse(args)
	log.SetOutput(io.Discard)
	if *snapshot == "" || fs.NArg() > 0 {
		fs.Usage()
		os.Exit(2)
	}
	opts := GateOptions{Task: *task, Candidate: *candidate, Redact: *redactFlag}
	for _, id := range reqProps {
		opts.Require = append(opts.Require, Requirement{Kind: "property", ID: id})
	}
	for _, e := range reqEdges {
		req, err := ParseEdgeRequirement(e)
		if err != nil {
			fatal(err)
		}
		opts.Require = append(opts.Require, req)
	}
	if *transcript != "" {
		f, err := os.Open(*transcript)
		if err != nil {
			fatal(err)
		}
		opts.Transcript, err = ReadTranscript(f)
		f.Close()
		if err != nil {
			fatal(err)
		}
	}
	s, err := LoadSnapshot(*snapshot)
	if err != nil {
		fatal(err)
	}
	answer, err := io.ReadAll(os.Stdin)
	if err != nil {
		fatal(err)
	}
	res, err := GateWith(s, string(answer), opts)
	if err != nil {
		fatal(err)
	}
	b, err := json.Marshal(res)
	if err != nil {
		fatal(err)
	}
	fmt.Println(string(b))
}

func export(args []string) {
	fs := flag.NewFlagSet("export", flag.ExitOnError)
	scenarios := fs.String("scenarios", "", "scenario files or directories (searched recursively for *.json), comma-separated")
	out := fs.String("out", "", "output directory")
	split := fs.Bool("split-by-family", false, "write one JSONL file per family instead of one per tier")
	domainPath := fs.String("domain", "", `domain_spec.json; empty searches upward from the working directory, "none" runs without one`)
	maxPairs := fs.Int("max-pairs", minimal.FallbackPairBudget,
		"the proposer's pair budget; fixed rather than derived from this machine, so output does not depend on it")
	verbose := fs.Bool("v", false, "keep the agent's own log lines (the proposer's, for one)")
	_ = fs.Parse(args)
	if !*verbose {
		log.SetOutput(io.Discard)
	}
	if *scenarios == "" || *out == "" {
		fs.Usage()
		os.Exit(2)
	}
	files, err := scenarioFiles(strings.Split(*scenarios, ","))
	if err != nil {
		fatal(err)
	}
	dom, ref, err := loadDomain(*domainPath)
	if err != nil {
		fatal(err)
	}
	sum, err := Export(files, Options{Out: *out, SplitByFamily: *split, Domain: dom, DomainRef: ref, MaxPairs: *maxPairs})
	if err != nil {
		fatal(err)
	}
	for _, fam := range sortedKeys(sum.Families) {
		c := sum.Families[fam]
		fmt.Printf("%-16s scenarios=%d tier0=%d tier1=%d\n", fam, c.Scenarios, c.Tier0, c.Tier1)
	}
}

// loadDomain resolves -domain as the daemon resolves domain.path, except that a
// missing spec is an error: what the map seeds changes what it proposes, so a
// dataset should not depend on where the command happened to run. The resolved path
// and the spec's sha256 are returned for the output to record, since the default
// search finds whichever spec the checkout holds.
func loadDomain(path string) (*domain.Spec, DomainRef, error) {
	switch path {
	case "none":
		return nil, DomainRef{Path: "none"}, nil
	case "":
		found, err := domain.FindSpec("")
		if err != nil {
			return nil, DomainRef{}, fmt.Errorf("%w; pass -domain <path> or -domain none", err)
		}
		path = found
	}
	ref, err := domainRefOf(path)
	if err != nil {
		return nil, DomainRef{}, err
	}
	spec, err := domain.Load(ref.Path)
	return spec, ref, err
}

func fatal(err error) {
	fmt.Fprintln(os.Stderr, "labelgen:", err)
	os.Exit(1)
}
