// Package controller — renderer.go
//
// Pure, stateless renderers for child objects owned by an OllamaWorkflow.
// They are isolated from the reconciler so each builder can be unit-tested
// against fixture workflows without a running cluster (see render_test.go).
package controller

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"strconv"

	ai "github.com/midu/ollama-chain/operator/api/v1alpha1"

	appsv1 "k8s.io/api/apps/v1"
	corev1 "k8s.io/api/core/v1"
	"k8s.io/apimachinery/pkg/api/resource"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/util/intstr"
)

const (
	// labelApp marks every object owned by a workflow with the workflow
	// name; it doubles as the default field selector.
	labelApp  = "ai.midu.io/workflow"
	chainPort = 8080
)

var revHistory = int32(5)

// podLabels returns the stable selector labels for all workflow objects.
func podLabels(wf *ai.OllamaWorkflow) map[string]string {
	return map[string]string{
		labelApp: wf.Name,
		"app":    wf.Name + "-chain",
	}
}

// topologyConfig is the payload whose hash labels the workload, so a
// topology change in the CR always produces a new revision.
type topologyConfig struct {
	WorkflowName string `json:"workflow"`
	Steps        []ai.ChainStep
	Models       []ai.ModelSpec
}

// configHash fingerprints the full desired topology (DAG + models).
func configHash(wf *ai.OllamaWorkflow) string {
	cfg := topologyConfig{
		WorkflowName: wf.Name,
		Steps:        wf.Spec.ChainTopology.Steps,
		Models:       wf.Spec.Models,
	}
	b, _ := json.Marshal(cfg)
	sum := sha256.Sum256(b)
	// 8 hex chars: enough entropy to bust caches, short enough for a
	// label value.
	return hex.EncodeToString(sum[:4])
}

// renderStatefulSet builds the worker StatefulSet for one hardware tier.
//
// Pod topology:
//
//	init containers (one per declared model, sequential, order preserved):
//	  spin up a throwaway `ollama serve` rooted at the model PVC, pull the
//	  model, verify, exit 0. Model layers persist on the PVC across pod
//	  restarts, so re-scheduling makes the pull a fast no-op — cold starts
//	  stay cheap even for 8B+ models.
//
//	container "ollama":
//	  the persistent inference API server; mounts /models (PVC); binds
//	  127.0.0.1:11434 intentionally — the Service only publishes the chain
//	  port, so inference is never reachable directly from the network.
//	  Tier resources (limit of amd.com/gpu / memory) are applied here.
//
//	container "chain":
//	  the ollama-chain HTTP job server (SSE + /api/health); talks to the
//	  co-located ollama over loopback.
func renderStatefulSet(wf *ai.OllamaWorkflow, tier ai.HardwareTier, ollamaImage, chainImage string) *appsv1.StatefulSet {
	replicas := wf.Spec.Infrastructure.Replicas
	modelStorage := wf.Spec.Infrastructure.ModelStorage
	if modelStorage == "" {
		modelStorage = defaultModelPVC
	}

	// ---- init containers: model pre-fetch ------------------------------
	var initContainers []corev1.Container
	for i := range wf.Spec.Models {
		m := wf.Spec.Models[i]
		initContainers = append(initContainers,
			// restartPolicy=Always is unavailable on init containers; we
			// emulate bounded retries inside the shell script below.
			prefetchContainer(m, ollamaImage))
	}

	// ---- shared security settings (least privilege) --------------------
	runAsUser := int64(1001) // UBI appuser; never root
	readOnlyRootfs := true
	allowPrivEsc := false
	nonRoot := true
	fsGroup := int64(1001)
	grace := int64(30)

	// ---- ollama container ----------------------------------------------
	intPort := intstr.FromInt(ollamaPort)
	ollamaContainer := corev1.Container{
		Name:  "ollama",
		Image: ollamaImage,
		Command: []string{
			// OLLAMA_HOST loopback-only: inference is reachable solely via
			// the chain container inside this pod.
			"sh", "-c",
			`export OLLAMA_HOST=127.0.0.1:` + strconv.Itoa(ollamaPort) +
				` OLLAMA_MODELS=/models; exec ollama serve`,
		},
		Ports: []corev1.ContainerPort{
			{Name: "ollama", ContainerPort: ollamaPort, Protocol: corev1.ProtocolTCP},
		},
		VolumeMounts: []corev1.VolumeMount{{Name: volumeModels, MountPath: "/models"}},
		Env: []corev1.EnvVar{
			{Name: "FINOPS_HARDWARE_TIER", Value: tierName(tier, wf)},
		},
		Resources: tier.Resources, // e.g. limits: {amd.com/gpu: 1, memory: 16Gi}
		SecurityContext: &corev1.SecurityContext{
			RunAsUser:                &runAsUser,
			RunAsNonRoot:             &nonRoot,
			ReadOnlyRootFilesystem:   &readOnlyRootfs,
			AllowPrivilegeEscalation: &allowPrivEsc,
			Capabilities: &corev1.Capabilities{
				Drop: []corev1.Capability{corev1.Capability("ALL")},
			},
			SeccompProfile: &corev1.SeccompProfile{Type: corev1.SeccompProfileTypeRuntimeDefault},
		},
		LivenessProbe: &corev1.Probe{
			ProbeHandler:        corev1.ProbeHandler{TCPSocket: &corev1.TCPSocketAction{Port: intPort}},
			InitialDelaySeconds: 20,
			PeriodSeconds:       20,
			FailureThreshold:    3,
		},
		ReadinessProbe: &corev1.Probe{
			ProbeHandler:        corev1.ProbeHandler{TCPSocket: &corev1.TCPSocketAction{Port: intPort}},
			InitialDelaySeconds: 5,
			PeriodSeconds:       10,
		},
	}

	// ---- chain container ------------------------------------------------
	chainPortInt := intstr.FromInt(chainPort)
	chainContainer := corev1.Container{
		Name:  "chain",
		Image: chainImage,
		// Entrypoint override: run only the chain HTTP server (the image's
		// default entrypoint is the same binary).
		Command:      []string{"ollama-chain-server"},
		Args:         []string{"--host", "0.0.0.0", "--port", strconv.Itoa(chainPort)},
		Ports:        []corev1.ContainerPort{{Name: "chain", ContainerPort: int32(chainPort), Protocol: corev1.ProtocolTCP}},
		VolumeMounts: nil, // chain needs no model storage; keeps pod spec minimal
		Env: []corev1.EnvVar{
			// Same pod network namespace -> loopback reaches ollama.
			{Name: "OLLAMA_API_BASE", Value: "http://127.0.0.1:" + strconv.Itoa(ollamaPort)},
			{Name: "OLLAMA_CHAIN_WORKFLOW", Value: wf.Name},
			{Name: "OLLAMA_CHAIN_TOPOLOGY_HASH", Value: configHash(wf)},
			{Name: "FINOPS_HARDWARE_TIER", Value: tierName(tier, wf)},
			{Name: "OTEL_SERVICE_NAME", Value: wf.Name + "-chain"},
		},
		Resources: corev1.ResourceRequirements{
			Requests: corev1.ResourceList{
				corev1.ResourceCPU:    resource.MustParse("250m"),
				corev1.ResourceMemory: resource.MustParse("512Mi"),
			},
			Limits: corev1.ResourceList{
				corev1.ResourceMemory: resource.MustParse("1Gi"),
			},
		},
		SecurityContext: &corev1.SecurityContext{
			RunAsUser:                &runAsUser,
			RunAsNonRoot:             &nonRoot,
			ReadOnlyRootFilesystem:   &readOnlyRootfs,
			AllowPrivilegeEscalation: &allowPrivEsc,
			Capabilities: &corev1.Capabilities{
				Drop: []corev1.Capability{corev1.Capability("ALL")},
			},
			SeccompProfile: &corev1.SeccompProfile{Type: corev1.SeccompProfileTypeRuntimeDefault},
		},
		LivenessProbe: &corev1.Probe{
			ProbeHandler:        corev1.ProbeHandler{TCPSocket: &corev1.TCPSocketAction{Port: chainPortInt}},
			InitialDelaySeconds: 30,
			PeriodSeconds:       15,
			FailureThreshold:    3,
		},
		ReadinessProbe: &corev1.Probe{
			ProbeHandler:        corev1.ProbeHandler{TCPSocket: &corev1.TCPSocketAction{Port: chainPortInt}},
			InitialDelaySeconds: 5,
			PeriodSeconds:       10,
		},
	}

	labels := podLabels(wf)
	labels["ai.midu.io/config-hash"] = configHash(wf)
	labels["ai.midu.io/accelerator-tier"] = tierName(tier, wf)

	return &appsv1.StatefulSet{
		ObjectMeta: metav1.ObjectMeta{
			Name:      wf.Name + "-chain",
			Namespace: wf.Namespace,
			Labels:    labels,
		},
		Spec: appsv1.StatefulSetSpec{
			Replicas:             &replicas,
			Selector:             &metav1.LabelSelector{MatchLabels: podLabels(wf)},
			ServiceName:          wf.Name + "-chain",
			RevisionHistoryLimit: &revHistory,
			Template: corev1.PodTemplateSpec{
				ObjectMeta: metav1.ObjectMeta{Labels: labels},
				Spec: corev1.PodSpec{
					InitContainers: initContainers,
					Containers:     []corev1.Container{ollamaContainer, chainContainer},
					// Workers are data-plane only: no service account,
					// no token automount.
					AutomountServiceAccountToken: &[]bool{false}[0],
					// Hardware placement: nodeAffinity-style tiering is
					// expressed via nodeSelector (accelerator=amd-ryzen-ai).
					NodeSelector:                  tier.NodeSelector,
					ImagePullSecrets:              []corev1.LocalObjectReference{{Name: "quay-registry"}},
					TerminationGracePeriodSeconds: &grace,
					SecurityContext: &corev1.PodSecurityContext{
						RunAsNonRoot: &nonRoot,
						FSGroup:      &fsGroup,
						SeccompProfile: &corev1.SeccompProfile{
							Type: corev1.SeccompProfileTypeRuntimeDefault,
						},
					},
				},
			},
			// Per-replica model cache: stateful identity + local storage is
			// the whole point — each worker keeps its models on-node.
			VolumeClaimTemplates: []corev1.PersistentVolumeClaim{{
				ObjectMeta: metav1.ObjectMeta{Name: volumeModels},
				Spec: corev1.PersistentVolumeClaimSpec{
					AccessModes: []corev1.PersistentVolumeAccessMode{corev1.ReadWriteOnce},
					Resources: corev1.VolumeResourceRequirements{
						Requests: corev1.ResourceList{
							corev1.ResourceStorage: resource.MustParse(modelStorage),
						},
					},
				},
			}},
		},
	}
}

const volumeModels = "models"

// prefetchContainer builds the init container pulling one model into /models.
//
// Pattern (per model, sequential):
//
//	ollama serve &   # throwaway server rooted at the PVC
//	wait for ready
//	ollama pull <model>
//	kill server
//
// Bounded retries (3x) absorb transient registry hiccups; the pod still
// restarts cleanly afterwards because the PVC keeps whatever was pulled.
func prefetchContainer(m ai.ModelSpec, image string) corev1.Container {
	target := m.Name
	if m.Source != "" {
		target = m.Source
		if len(m.Tags) > 0 {
			target += ":" + m.Tags[0]
		}
	}

	runAsUser := int64(1001)
	readOnlyRootfs := true
	allowPrivEsc := false
	nonRoot := true

	return corev1.Container{
		Name:  initContainerName(m.Name),
		Image: image,
		Command: []string{"sh", "-c", `set -eu
OLLAMA_HOST=127.0.0.1:11434 OLLAMA_MODELS=/models ollama serve &
SERVER_PID=$!
trap 'kill $SERVER_PID 2>/dev/null || true' EXIT
attempt=0
until ollama pull ` + target + `; do
  attempt=$((attempt + 1))
  [ $attempt -ge 3 ] && exit 1
  sleep $((attempt * 5))
done
# Verify residency so a truncated pull cannot poison the chain.
ollama list | grep -q "^` + m.Name + `\b"
`},
		// Wait until the throwaway server answers before pulling.
		// (The retry loop above covers readiness races: the first pull
		// attempt against a not-yet-ready server fails fast and retries.)
		Env: []corev1.EnvVar{
			{Name: "OLLAMA_MODELS", Value: "/models"},
		},
		VolumeMounts: []corev1.VolumeMount{{Name: volumeModels, MountPath: "/models"}},
		Resources: corev1.ResourceRequirements{
			Requests: corev1.ResourceList{
				corev1.ResourceCPU:    resource.MustParse("100m"),
				corev1.ResourceMemory: resource.MustParse("256Mi"),
			},
		},
		SecurityContext: &corev1.SecurityContext{
			RunAsUser:                &runAsUser,
			RunAsNonRoot:             &nonRoot,
			ReadOnlyRootFilesystem:   &readOnlyRootfs,
			AllowPrivilegeEscalation: &allowPrivEsc,
			Capabilities: &corev1.Capabilities{
				Drop: []corev1.Capability{corev1.Capability("ALL")},
			},
		},
	}
}

// initContainerName maps a model name to a valid RFC 1123 container name.
func initContainerName(model string) string {
	var b []byte
	for _, r := range model {
		switch {
		case (r >= 'a' && r <= 'z') || (r >= '0' && r <= '9'):
			b = append(b, byte(r))
		case r >= 'A' && r <= 'Z':
			b = append(b, byte(r)+('a'-'A'))
		default:
			b = append(b, '-')
		}
	}
	name := string(b)
	if len(name) > 52 {
		name = name[:52]
	}
	return "prefetch-" + name
}

// tierName derives a stable, label-safe identifier for a hardware tier.
func tierName(t ai.HardwareTier, wf *ai.OllamaWorkflow) string {
	if t.Name != "" {
		return t.Name
	}
	if v, ok := t.NodeSelector["accelerator"]; ok {
		return v
	}
	return "default"
}
