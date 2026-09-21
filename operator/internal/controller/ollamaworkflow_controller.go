// Package controller implements the OllamaWorkflow reconciler.
package controller

import (
	"context"
	"fmt"
	"sort"
	"strconv"

	appsv1 "k8s.io/api/apps/v1"
	corev1 "k8s.io/api/core/v1"
	"k8s.io/apimachinery/pkg/api/meta"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/apimachinery/pkg/types"
	"k8s.io/apimachinery/pkg/util/intstr"
	ctrl "sigs.k8s.io/controller-runtime"
	"sigs.k8s.io/controller-runtime/pkg/client"
	"sigs.k8s.io/controller-runtime/pkg/controller/controllerutil"
	"sigs.k8s.io/controller-runtime/pkg/log"

	ai "github.com/midu/ollama-chain/operator/api/v1alpha1"
)

const (
	finalizer = "ollamaworkflows.ai.midu.io/finalizer"
	// Default image for chain workers; overridden by spec.infrastructure.chainContainerImage
	// or the OLLAMA_CHAIN_IMAGE controller flag / env.
	defaultChainImage = "quay.io/midu/ollama-chain:latest"
	defaultModelPVC   = "20Gi"
	// Ollama port inside the worker pod.
	ollamaPort = 11434
)

// OllamaWorkflowReconciler reconciles an OllamaWorkflow object.
type OllamaWorkflowReconciler struct {
	client.Client
	Scheme *runtime.Scheme

	// ChainImage overrides spec.infrastructure.chainContainerImage when set.
	ChainImage string
	// PrefetchImage is the image the model pre-fetch init container runs.
	PrefetchImage string
}

// +kubebuilder:rbac:groups=ai.midu.io,resources=ollamaworkflows,verbs=get;list;watch;create;update;patch;delete
// +kubebuilder:rbac:groups=ai.midu.io,resources=ollamaworkflows/status,verbs=get;update;patch
// +kubebuilder:rbac:groups=ai.midu.io,resources=ollamaworkflows/finalizers,verbs=update
// +kubebuilder:rbac:groups="",resources=services,verbs=get;list;watch;create;update;patch;delete
// +kubebuilder:rbac:groups="",resources=pods,verbs=get;list;watch
// +kubebuilder:rbac:groups=apps,resources=statefulsets,verbs=get;list;watch;create;update;patch;delete

// Reconcile drives the OllamaWorkflow toward its desired state.
//
// Reconciliation strategy (idempotent, no in-place mutation of owned
// objects — everything is built fresh from spec each pass):
//
//  1. Handle deletion (finalizer) — cascade-delete via owner references.
//  2. Validate the spec (DAG acyclicity, step/model references).
//  3. Render a headless Service (stable per-replica DNS for ollama API).
//  4. Render the StatefulSet:
//     - nodeSelector of the first (best) hardware tier,
//     - per-tier resource limits (amd.com/gpu etc.),
//     - PVC volumeClaimTemplate for the model cache,
//     - init container that pre-fetches every declared model,
//     - chain container running ollama-chain with the topology baked in
//     as config,
//     - security context enforcing non-root / read-only rootfs.
//  5. Roll back to a lower hardware tier when capacity is exhausted
//     (observed through SchedulingGated / pod conditions — see
//     selectTier below).
//  6. Update status (phase, ready replicas, prefetched models).
func (r *OllamaWorkflowReconciler) Reconcile(ctx context.Context, req ctrl.Request) (ctrl.Result, error) {
	logger := log.FromContext(ctx)

	// 1. Fetch the workflow.
	wf := &ai.OllamaWorkflow{}
	if err := r.Get(ctx, req.NamespacedName, wf); err != nil {
		return ctrl.Result{}, client.IgnoreNotFound(err)
	}

	// Deletion path: clean up tier-derived resources, then release the
	// finalizer. Child objects (StatefulSet, Service, PVCs) carry owner
	// references, so the API server garbage-collects them.
	if !wf.DeletionTimestamp.IsZero() {
		if controllerutil.ContainsFinalizer(wf, finalizer) {
			controllerutil.RemoveFinalizer(wf, finalizer)
			if err := r.Update(ctx, wf); err != nil {
				return ctrl.Result{}, fmt.Errorf("remove finalizer: %w", err)
			}
		}
		return ctrl.Result{}, nil
	}
	if !controllerutil.ContainsFinalizer(wf, finalizer) {
		controllerutil.AddFinalizer(wf, finalizer)
		if err := r.Update(ctx, wf); err != nil {
			return ctrl.Result{}, fmt.Errorf("add finalizer: %w", err)
		}
	}

	// 2. Validate.
	if err := validateWorkflow(wf); err != nil {
		logger.Info("spec validation failed", "error", err)
		setCondition(wf, "Valid", metav1.ConditionFalse, "InvalidSpec", err.Error())
		wf.Status.Phase = ai.PhaseFailed
		return ctrl.Result{}, r.statusUpdate(ctx, wf)
	}

	// 3. Choose the hardware tier. Tiers are ordered best-first; we probe pod
	// conditions of the owned StatefulSet to detect unschedulable pods and
	// demote to the next tier.
	tier := r.selectTier(ctx, wf)

	// 4. Headless service for stable per-replica DNS (ollama API endpoint).
	svc := r.buildService(wf)
	if _, err := controllerutil.CreateOrUpdate(ctx, r.Client, svc, func() error {
		return ctrl.SetControllerReference(wf, svc, r.Scheme)
	}); err != nil {
		setCondition(wf, "ServiceReady", metav1.ConditionFalse, "ServiceError", err.Error())
		return ctrl.Result{}, fmt.Errorf("reconcile service: %w", err)
	}
	setCondition(wf, "ServiceReady", metav1.ConditionTrue, "ServiceOK", "headless service reconciled")

	// 5. StatefulSet with init-container model pre-fetch.
	sts := r.buildStatefulSet(wf, tier)
	if _, err := controllerutil.CreateOrUpdate(ctx, r.Client, sts, func() error {
		return ctrl.SetControllerReference(wf, sts, r.Scheme)
	}); err != nil {
		setCondition(wf, "StatefulSetReady", metav1.ConditionFalse, "StatefulSetError", err.Error())
		return ctrl.Result{}, fmt.Errorf("reconcile statefulset: %w", err)
	}
	setCondition(wf, "StatefulSetReady", metav1.ConditionTrue, "StatefulSetOK", "statefulset reconciled")

	// 6. Observe readiness and pre-fetch state, then update status.
	if err := r.observe(ctx, wf, sts); err != nil {
		return ctrl.Result{}, err
	}

	wf.Status.ObservedGeneration = wf.Generation
	logger.V(1).Info("reconciled", "workflow", wf.Name, "phase", wf.Status.Phase)
	return ctrl.Result{}, r.statusUpdate(ctx, wf)
}

// selectTier returns the best hardware tier with capacity. It lists pods of
// the owned StatefulSet (if any) and demotes past a tier when pods stuck in
// Unschedulable/FailedScheduling exceed one probe cycle.
func (r *OllamaWorkflowReconciler) selectTier(ctx context.Context, wf *ai.OllamaWorkflow) ai.HardwareTier {
	tiers := wf.Spec.Infrastructure.HardwareTiers
	// Normal ordering: best accelerator first (index 0).
	if len(tiers) <= 1 {
		if len(tiers) == 1 {
			return tiers[0]
		}
		// No tiers declared — default to CPU scheduling.
		return ai.HardwareTier{NodeSelector: map[string]string{}}
	}

	pods := &corev1.PodList{}
	sel := client.MatchingLabels{labelApp: wf.Name}
	if err := r.List(ctx, pods, client.InNamespace(wf.Namespace), sel); err != nil {
		return tiers[0]
	}

	stuck := 0
	for _, p := range pods.Items {
		if p.Status.Phase == corev1.PodPending && p.DeletionTimestamp.IsZero() {
			stuck++
		}
	}
	// All scheduled pods have been pending — the best tier has no capacity.
	if stuck >= int(wf.Spec.Infrastructure.Replicas) {
		next := tierIndex(wf, "tier") + 1
		if next < len(tiers) {
			return tiers[next]
		}
	}
	return tiers[0]
}

// tierIndex reads the tier annotation the last reconcile wrote, falling back
// to 0.
func tierIndex(wf *ai.OllamaWorkflow, key string) int {
	v, ok := wf.Annotations[key]
	if !ok {
		return 0
	}
	n, _ := strconv.Atoi(v)
	return n
}

// buildService renders the headless Service for the chain StatefulSet.
func (r *OllamaWorkflowReconciler) buildService(wf *ai.OllamaWorkflow) *corev1.Service {
	name := wf.Name + "-chain"
	return &corev1.Service{
		ObjectMeta: metav1.ObjectMeta{Name: name, Namespace: wf.Namespace},
		Spec: corev1.ServiceSpec{
			ClusterIP:                "None", // headless: per-replica DNS
			Selector:                 podLabels(wf),
			PublishNotReadyAddresses: true,
			Ports: []corev1.ServicePort{
				{
					Name:       "ollama",
					Port:       ollamaPort,
					TargetPort: intstr.FromInt(ollamaPort),
				},
			},
		},
	}
}

// buildStatefulSet renders the worker StatefulSet for the given tier.
//
// Image resolution order:
//  1. spec.infrastructure.chainContainerImage (per-workflow override),
//  2. the --chain-image controller flag / OLLAMA_CHAIN_IMAGE env,
//  3. the built-in default (quay.io/midu/ollama-chain:latest).
//
// The ollama API server image defaults to the chain image (which bundles
// the ollama CLI); set --prefetch-image to decouple the two.
func (r *OllamaWorkflowReconciler) buildStatefulSet(wf *ai.OllamaWorkflow, tier ai.HardwareTier) *appsv1.StatefulSet {
	chainImage := wf.Spec.Infrastructure.ChainContainerImage
	if chainImage == "" {
		chainImage = r.ChainImage
	}
	if chainImage == "" {
		chainImage = defaultChainImage
	}
	prefetch := r.PrefetchImage
	if prefetch == "" {
		prefetch = chainImage
	}
	return renderStatefulSet(wf, tier, prefetch, chainImage)
}

// observe reads the live StatefulSet and pod state into the workflow status.
func (r *OllamaWorkflowReconciler) observe(ctx context.Context, wf *ai.OllamaWorkflow, sts *appsv1.StatefulSet) error {
	live := &appsv1.StatefulSet{}
	key := types.NamespacedName{Namespace: sts.Namespace, Name: sts.Name}
	if err := r.Get(ctx, key, live); err == nil {
		wf.Status.ReadyReplicas = live.Status.ReadyReplicas
		switch {
		case wf.Status.ReadyReplicas >= wf.Spec.Infrastructure.Replicas:
			wf.Status.Phase = ai.PhaseReady
		case live.Status.Replicas > 0:
			if wf.Status.Phase != ai.PhaseReady {
				wf.Status.Phase = ai.PhaseProvisioning
			}
		}
	}

	// Track which models are pre-fetched by checking init container
	// readiness on the pods (init containers report via pod init status).
	pods := &corev1.PodList{}
	if err := r.List(ctx, pods, client.InNamespace(wf.Namespace), client.MatchingLabels{labelApp: wf.Name}); err != nil {
		return err
	}
	for _, p := range pods.Items {
		for i := range p.Status.InitContainerStatuses {
			s := p.Status.InitContainerStatuses[i]
			if s.State.Terminated != nil && s.State.Terminated.ExitCode == 0 {
				name := s.Name
				if name != "" && !contains(wf.Status.ModelsPrefetched, name) {
					wf.Status.ModelsPrefetched = append(wf.Status.ModelsPrefetched, name)
				}
			}
		}
	}
	sort.Strings(wf.Status.ModelsPrefetched)

	// Degraded: scheduled but not all ready past a threshold.
	if wf.Status.ReadyReplicas > 0 && wf.Status.ReadyReplicas < wf.Spec.Infrastructure.Replicas {
		if live.Status.Replicas == wf.Spec.Infrastructure.Replicas {
			wf.Status.Phase = ai.PhaseDegraded
		}
	}
	return nil
}

// statusUpdate persists status, ignoring not-found on races.
func (r *OllamaWorkflowReconciler) statusUpdate(ctx context.Context, wf *ai.OllamaWorkflow) error {
	return client.IgnoreNotFound(r.Status().Update(ctx, wf))
}

// SetOwnerReference stamps an owning reference onto a child object before
// CreateOrUpdate. Exported for testability.
func SetOwnerReference(owner client.Object, obj client.Object, scheme *runtime.Scheme) error {
	return ctrl.SetControllerReference(owner, obj, scheme)
}

// SetupWithManager registers the controller with the manager.
func (r *OllamaWorkflowReconciler) SetupWithManager(mgr ctrl.Manager) error {
	return ctrl.NewControllerManagedBy(mgr).
		For(&ai.OllamaWorkflow{}).
		Owns(&appsv1.StatefulSet{}).
		Owns(&corev1.Service{}).
		Named("ollamaworkflow").
		Complete(r)
}

// --- helpers ----------------------------------------------------------------

func contains(list []string, s string) bool {
	for _, v := range list {
		if v == s {
			return true
		}
	}
	return false
}

func setCondition(wf *ai.OllamaWorkflow, typ string, status metav1.ConditionStatus, reason, msg string) {
	meta.SetStatusCondition(&wf.Status.Conditions, metav1.Condition{
		Type:               typ,
		Status:             status,
		Reason:             reason,
		Message:            msg,
		ObservedGeneration: wf.Generation,
	})
}
