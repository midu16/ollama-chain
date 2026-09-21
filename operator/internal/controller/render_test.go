package controller

import (
	"testing"

	ai "github.com/midu/ollama-chain/operator/api/v1alpha1"
	corev1 "k8s.io/api/core/v1"
	"k8s.io/apimachinery/pkg/api/resource"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
)

// fixture mirrors the KubeCon demo CRD example.
func fixture() *ai.OllamaWorkflow {
	return &ai.OllamaWorkflow{
		ObjectMeta: metav1.ObjectMeta{Name: "customer-support-chain", Namespace: "ai"},
		Spec: ai.OllamaWorkflowSpec{
			Infrastructure: ai.InfrastructureSpec{
				Replicas: 2,
				HardwareTiers: []ai.HardwareTier{
					{
						Name:         "amd-ryzen-ai",
						NodeSelector: map[string]string{"accelerator": "amd-ryzen-ai"},
						Resources: corev1.ResourceRequirements{
							Limits: corev1.ResourceList{
								"amd.com/gpu":         resource.MustParse("1"),
								corev1.ResourceMemory: resource.MustParse("16Gi"),
							},
						},
					},
				},
			},
			Models: []ai.ModelSpec{
				{Name: "llama3:8b-instruct-q4", Source: "registry.ollama.ai/library/llama3"},
				{Name: "nomic-embed-text", Source: "registry.ollama.ai/library/nomic-embed-text"},
			},
			ChainTopology: ai.ChainTopology{
				Steps: []ai.ChainStep{
					{ID: "step-1-embed", Action: "embed_document", Model: "nomic-embed-text"},
					{
						ID: "step-2-summarize", Action: "generate_summary",
						Model:     "llama3:8b-instruct-q4",
						DependsOn: []string{"step-1-embed"},
						Parameters: map[string]string{
							"temperature": "0.3",
							"max_tokens":  "500",
						},
					},
				},
			},
		},
	}
}

func TestValidateWorkflow_AcceptsValidSpec(t *testing.T) {
	if err := validateWorkflow(fixture()); err != nil {
		t.Fatalf("expected valid, got: %v", err)
	}
}

func TestValidateWorkflow_CycleRejected(t *testing.T) {
	wf := fixture()
	steps := wf.Spec.ChainTopology.Steps
	steps[0].DependsOn = []string{"step-2-summarize"} // closes a cycle
	wf.Spec.ChainTopology.Steps = steps
	if err := validateWorkflow(wf); err == nil {
		t.Fatal("expected cycle error")
	}
}

func TestValidateWorkflow_UndeclaredModel(t *testing.T) {
	wf := fixture()
	wf.Spec.ChainTopology.Steps[0].Model = "gpt-2"
	if err := validateWorkflow(wf); err == nil {
		t.Fatal("expected undeclared-model error")
	}
}

func TestValidateWorkflow_SelfDependency(t *testing.T) {
	wf := fixture()
	wf.Spec.ChainTopology.Steps[0].DependsOn = []string{"step-1-embed"}
	if err := validateWorkflow(wf); err == nil {
		t.Fatal("expected self-dependency error")
	}
}

func TestRenderStatefulSet_Topology(t *testing.T) {
	wf := fixture()
	tier := wf.Spec.Infrastructure.HardwareTiers[0]
	sts := renderStatefulSet(wf, tier, "ollama:latest", "quay.io/midu/ollama-chain:latest")

	if sts.Name != "customer-support-chain-chain" {
		t.Fatalf("bad name: %s", sts.Name)
	}
	// 2 init containers (one per model) + ollama + chain.
	if got := len(sts.Spec.Template.Spec.InitContainers); got != 2 {
		t.Fatalf("want 2 init containers, got %d", got)
	}
	if got := len(sts.Spec.Template.Spec.Containers); got != 2 {
		t.Fatalf("want 2 containers, got %d", got)
	}
	// Node selector passes the accelerator tier through.
	if got := sts.Spec.Template.Spec.NodeSelector["accelerator"]; got != "amd-ryzen-ai" {
		t.Fatalf("bad nodeSelector: %v", sts.Spec.Template.Spec.NodeSelector)
	}
	// GPU limit lands on the ollama container (tier resources).
	found := false
	for _, c := range sts.Spec.Template.Spec.Containers {
		if c.Name == "ollama" {
			gpu := c.Resources.Limits["amd.com/gpu"]
			if gpu.Value() != 1 {
				t.Fatalf("want 1 amd.com/gpu, got %v", gpu.String())
			}
			found = true
		}
	}
	if !found {
		t.Fatal("ollama container missing")
	}
	// Every container is non-root with dropped privileges.
	for _, c := range sts.Spec.Template.Spec.Containers {
		if c.SecurityContext == nil || c.SecurityContext.RunAsUser == nil || *c.SecurityContext.RunAsUser == 0 {
			t.Fatalf("container %s must run non-root", c.Name)
		}
		if c.SecurityContext != nil && c.SecurityContext.Capabilities == nil {
			t.Fatalf("container %s must drop capabilities", c.Name)
		}
	}
	// Per-replica model PVC via volumeClaimTemplates.
	if got := len(sts.Spec.VolumeClaimTemplates); got != 1 {
		t.Fatalf("want 1 volumeClaimTemplate, got %d", got)
	}
}

func TestInitContainerName(t *testing.T) {
	for in, want := range map[string]string{
		"llama3:8b-instruct-q4": "prefetch-llama3-8b-instruct-q4",
		"Nomic-Embed-Text!":     "prefetch-nomic-embed-text-",
	} {
		if got := initContainerName(in); got != want {
			t.Errorf("initContainerName(%q) = %q, want %q", in, got, want)
		}
	}
}
