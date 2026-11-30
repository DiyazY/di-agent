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
package main

import (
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

func main() {
	if len(os.Args) < 2 || os.Args[1] != "export" {
		fmt.Fprintln(os.Stderr, "usage: labelgen export -scenarios <dir-or-files> -out <dir> [-split-by-family]")
		os.Exit(2)
	}
	fs := flag.NewFlagSet("export", flag.ExitOnError)
	scenarios := fs.String("scenarios", "", "scenario files or directories (searched recursively for *.json), comma-separated")
	out := fs.String("out", "", "output directory")
	split := fs.Bool("split-by-family", false, "write one JSONL file per family instead of one per tier")
	domainPath := fs.String("domain", "", `domain_spec.json; empty searches upward from the working directory, "none" runs without one`)
	maxPairs := fs.Int("max-pairs", minimal.FallbackPairBudget,
		"the proposer's pair budget; fixed rather than derived from this machine, so output does not depend on it")
	verbose := fs.Bool("v", false, "keep the agent's own log lines (the proposer's, for one)")
	_ = fs.Parse(os.Args[2:])
	if !*verbose {
		log.SetOutput(io.Discard)
	}
	// Times in the output are rendered in the local zone; UTC keeps the output the
	// same wherever the command runs.
	time.Local = time.UTC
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
