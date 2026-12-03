// Command domsum fills {{DOMAIN}} in a di-agent prompt the way agentmain.withDomain does
// (domain.Load + Spec.PromptSummary), for the pilot's Explain runs:
//
//	cd ladder-study/pilot/domsum && GOFLAGS=-mod=mod go run . <domain_spec.json> <prompt.md> > filled.md
package main

import (
	"fmt"
	"os"
	"strings"

	"github.com/DiyazY/di-agent/pkg/domain"
)

func main() {
	dom, err := domain.Load(os.Args[1])
	if err != nil {
		panic(err)
	}
	p, _ := os.ReadFile(os.Args[2])
	fmt.Print(strings.ReplaceAll(string(p), "{{DOMAIN}}", dom.PromptSummary()))
}
