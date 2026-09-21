// Package v1alpha1 contains API Schema definitions for the ai.midu.io v1alpha1
// API group — the OllamaWorkflow custom resource.
//
// +kubebuilder:object:generate=true
// +groupName=ai.midu.io
package v1alpha1

import (
	corev1 "k8s.io/api/core/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
)

// HardwareTier describes one node tier the workflow may be scheduled onto.
// Multiple tiers form a fallback ladder: the controller orders them by the
// "tier" name (lowest index = most capable accelerator) and binds workloads
// to the first tier with capacity.
type HardwareTier struct {
	// Tier name, used as pod label ai.midu.io/accelerator-tier.
	// +optional
	Name string `json:"name,omitempty"`

	// NodeSelector constrains scheduling, e.g. accelerator=amd-ryzen-ai.
	NodeSelector map[string]string `json:"nodeSelector,omitempty"`

	// Resources applied to the chain container (limits/requests).
	// +optional
	Resources corev1.ResourceRequirements `json:"resources,omitempty"`
}

// ModelSpec declares a model to pre-fetch into each worker's PVC.
type ModelSpec struct {
	// Local model name, e.g. llama3:8b-instruct-q4.
	Name string `json:"name"`

	// Pull source, e.g. registry.ollama.ai/library/llama3.
	// +optional
	Source string `json:"source,omitempty"`

	// Tags to pull when Source is a repository, e.g. ["8b-instruct-q4"].
	// +optional
	Tags []string `json:"tags,omitempty"`
}

// ChainStep is one node in the workflow DAG. A step waits for all of its
// DependsOn steps before executing.
type ChainStep struct {
	// Unique step id within the workflow, e.g. step-1-embed.
	ID string `json:"id"`

	// Action, e.g. embed_document, generate_summary, classify.
	Action string `json:"action"`

	// Model used by this step (must exist in spec.models).
	Model string `json:"model"`

	// Step ids that must complete before this step starts.
	// +optional
	DependsOn []string `json:"dependsOn,omitempty"`

	// Free-form action parameters (temperature, max_tokens, ...).
	// +optional
	Parameters map[string]string `json:"parameters,omitempty"`
}

// InfrastructureSpec controls replica count and hardware placement.
type InfrastructureSpec struct {
	// Number of chain statefulset replicas.
	// +kubebuilder:validation:Minimum=1
	// +kubebuilder:validation:Maximum=32
	Replicas int32 `json:"replicas"`

	// Ordered fallback tiers, best accelerator first.
	HardwareTiers []HardwareTier `json:"hardwareTiers"`

	// ChainContainerImage is the ollama-chain image the workers run.
	// +optional
	ChainContainerImage string `json:"chainContainerImage,omitempty"`

	// OllamaServiceName of the shared in-namespace ollama API (per Pod or
	// headless service on the StatefulSet). Default: ollama.
	// +optional
	OllamaServiceName string `json:"ollamaServiceName,omitempty"`

	// ModelStorage is the size of the per-replica model cache PVC.
	// Default: 20Gi.
	// +optional
	ModelStorage string `json:"modelStorage,omitempty"`
}

// OllamaWorkflowSpec is the desired state of an OllamaWorkflow.
type OllamaWorkflowSpec struct {
	Infrastructure InfrastructureSpec `json:"infrastructure"`
	Models         []ModelSpec        `json:"models"`
	ChainTopology  ChainTopology      `json:"chainTopology"`
}

// ChainTopology is the DAG of chain steps.
type ChainTopology struct {
	Steps []ChainStep `json:"steps"`
}

// OllamaWorkflowPhase is the observed lifecycle phase.
type OllamaWorkflowPhase string

const (
	PhasePending      OllamaWorkflowPhase = "Pending"
	PhaseProvisioning OllamaWorkflowPhase = "Provisioning"
	PhaseReady        OllamaWorkflowPhase = "Ready"
	PhaseDegraded     OllamaWorkflowPhase = "Degraded"
	PhaseFailed       OllamaWorkflowPhase = "Failed"
)

// OllamaWorkflowStatus is the observed state.
type OllamaWorkflowStatus struct {
	// +optional
	Phase OllamaWorkflowPhase `json:"phase,omitempty"`

	// Replicas currently ready.
	// +optional
	ReadyReplicas int32 `json:"readyReplicas,omitempty"`

	// Models confirmed present on the worker PVCs.
	// +optional
	ModelsPrefetched []string `json:"modelsPrefetched,omitempty"`

	// Human-readable condition summary.
	// +optional
	Conditions []metav1.Condition `json:"conditions,omitempty"`

	// ObservedGeneration of the spec last reconciled.
	// +optional
	ObservedGeneration int64 `json:"observedGeneration,omitempty"`
}

// +kubebuilder:object:root=true
// +kubebuilder:subresource:status
// +kubebuilder:subresource:scale:specpath=.spec.infrastructure.replicas,statuspath=.status.readyReplicas
// +kubebuilder:printcolumn:name="Phase",type=string,JSONPath=`.status.phase`
// +kubebuilder:printcolumn:name="Ready",type=integer,JSONPath=`.status.readyReplicas`
// +kubebuilder:printcolumn:name="Age",type=date,JSONPath=`.metadata.creationTimestamp`

// OllamaWorkflow is the Schema for the ollamaworkflows API.
type OllamaWorkflow struct {
	metav1.TypeMeta   `json:",inline"`
	metav1.ObjectMeta `json:"metadata,omitempty"`

	Spec   OllamaWorkflowSpec   `json:"spec"`
	Status OllamaWorkflowStatus `json:"status,omitempty"`
}

// +kubebuilder:object:root=true

// OllamaWorkflowList contains a list of OllamaWorkflow.
type OllamaWorkflowList struct {
	metav1.TypeMeta `json:",inline"`
	metav1.ListMeta `json:"metadata,omitempty"`
	Items           []OllamaWorkflow `json:"items"`
}

func init() {
	// Register types with the controller-runtime scheme.
	SchemeBuilder.Register(&OllamaWorkflow{}, &OllamaWorkflowList{})
}
