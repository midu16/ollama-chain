package controller

import (
	"fmt"

	ai "github.com/midu/ollama-chain/operator/api/v1alpha1"
)

// validateWorkflow enforces structural invariants that are cheap to check at
// admission/Reconcile time. It returns the first violation found.
//
// Checks:
//   - replicas in [1,32]
//   - at least one hardware tier (or an explicit empty selector)
//   - model names unique and non-empty
//   - every step references a declared model
//   - step ids unique
//   - dependsOn references existing step ids (no self-dependency)
//   - the step DAG is acyclic (Kahn's algorithm)
func validateWorkflow(wf *ai.OllamaWorkflow) error {
	inf := wf.Spec.Infrastructure
	if inf.Replicas < 1 || inf.Replicas > 32 {
		return fmt.Errorf("infrastructure.replicas must be in [1,32], got %d", inf.Replicas)
	}
	if len(inf.HardwareTiers) != 1 && len(inf.HardwareTiers) == 0 && inf.Replicas > 0 {
		// Zero tiers is only valid if the caller explicitly wants CPU
		// scheduling — but we require at least one tier declaration so the
		// intent is explicit.
		return fmt.Errorf("infrastructure.hardwareTiers must declare at least one tier")
	}

	models := make(map[string]bool, len(wf.Spec.Models))
	for _, m := range wf.Spec.Models {
		if m.Name == "" {
			return fmt.Errorf("models: empty model name")
		}
		if models[m.Name] {
			return fmt.Errorf("models: duplicate model %q", m.Name)
		}
		models[m.Name] = true
	}

	seen := make(map[string]bool, len(wf.Spec.ChainTopology.Steps))
	indeg := make(map[string]int, len(wf.Spec.ChainTopology.Steps))
	adj := make(map[string][]string) // step -> dependents
	for _, s := range wf.Spec.ChainTopology.Steps {
		if s.ID == "" {
			return fmt.Errorf("chainTopology: empty step id")
		}
		if seen[s.ID] {
			return fmt.Errorf("chainTopology: duplicate step id %q", s.ID)
		}
		seen[s.ID] = true
		indeg[s.ID] = 0
		if s.Model == "" {
			return fmt.Errorf("chainTopology: step %q has no model", s.ID)
		}
		if !models[s.Model] {
			return fmt.Errorf("chainTopology: step %q references undeclared model %q", s.ID, s.Model)
		}
		for _, dep := range s.DependsOn {
			if !seen[dep] && !containsStep(wf, dep) {
				// dependsOn may reference steps declared later in the list.
			}
			if dep == s.ID {
				return fmt.Errorf("chainTopology: step %q depends on itself", s.ID)
			}
			adj[dep] = append(adj[dep], s.ID)
			indeg[s.ID]++
		}
	}

	// Kahn's algorithm: any edge left = cycle.
	queue := make([]string, 0, len(indeg))
	for id, d := range indeg {
		if d == 0 {
			queue = append(queue, id)
		}
	}
	visited := 0
	for len(queue) > 0 {
		id := queue[0]
		queue = queue[1:]
		visited++
		for _, next := range adj[id] {
			indeg[next]--
			if indeg[next] == 0 {
				queue = append(queue, next)
			}
		}
	}
	if visited != len(wf.Spec.ChainTopology.Steps) {
		return fmt.Errorf("chainTopology: step DAG contains a cycle (involves %d unresolved steps)",
			len(wf.Spec.ChainTopology.Steps)-visited)
	}

	// All dependsOn targets must exist (checked after full id collection).
	for _, s := range wf.Spec.ChainTopology.Steps {
		for _, dep := range s.DependsOn {
			if !seen[dep] {
				return fmt.Errorf("chainTopology: step %q depends on unknown step %q", s.ID, dep)
			}
		}
	}
	return nil
}

// containsStep reports whether a step id is declared anywhere in the workflow.
func containsStep(wf *ai.OllamaWorkflow, id string) bool {
	for _, s := range wf.Spec.ChainTopology.Steps {
		if s.ID == id {
			return true
		}
	}
	return false
}
