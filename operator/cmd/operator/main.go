// Package main — entrypoint of the ollama-chain Kubernetes operator.
//
// Deploy as a Deployment in the operator namespace with a RoleBinding to
// the "ollama-chain-operator" service account (see config/rbac.yaml).
package main

import (
	"flag"
	"os"

	"k8s.io/apimachinery/pkg/runtime"
	utilruntime "k8s.io/apimachinery/pkg/util/runtime"
	clientgoscheme "k8s.io/client-go/kubernetes/scheme"
	ctrl "sigs.k8s.io/controller-runtime"
	"sigs.k8s.io/controller-runtime/pkg/healthz"
	"sigs.k8s.io/controller-runtime/pkg/log/zap"
	metricsserver "sigs.k8s.io/controller-runtime/pkg/metrics/server"

	ai "github.com/midu/ollama-chain/operator/api/v1alpha1"
	"github.com/midu/ollama-chain/operator/internal/controller"
)

var (
	scheme   = runtime.NewScheme()
	setupLog = ctrl.Log.WithName("setup")
)

func init() {
	utilruntime.Must(clientgoscheme.AddToScheme(scheme))
	utilruntime.Must(ai.AddToScheme(scheme))
}

func main() {
	var metricsAddr, probeAddr string
	var chainImage, prefetchImage string
	var enableLeaderElection bool

	flag.StringVar(&metricsAddr, "metrics-bind-address", ":8443", "metrics endpoint")
	flag.StringVar(&probeAddr, "health-probe-bind-address", ":8081", "health/probe endpoint")
	flag.StringVar(&chainImage, "chain-image", envOr("OLLAMA_CHAIN_IMAGE", ""), "default chain worker image (overrides CR when CR leaves it empty)")
	flag.StringVar(&prefetchImage, "prefetch-image", "", "init-container image for model pre-fetch (default: chain image)")
	flag.BoolVar(&enableLeaderElection, "leader-elect", false, "enable leader election for HA operators")
	flag.Parse()

	ctrl.SetLogger(zap.New(zap.UseDevMode(false)))

	mgr, err := ctrl.NewManager(ctrl.GetConfigOrDie(), ctrl.Options{
		Scheme:                 scheme,
		Metrics:                metricsserver.Options{BindAddress: metricsAddr},
		HealthProbeBindAddress: probeAddr,
		LeaderElection:         enableLeaderElection,
		LeaderElectionID:       "ollama-chain-operator.ai.midu.io",
	})
	if err != nil {
		setupLog.Error(err, "unable to start manager")
		os.Exit(1)
	}

	r := &controller.OllamaWorkflowReconciler{
		Client:        mgr.GetClient(),
		Scheme:        mgr.GetScheme(),
		ChainImage:    chainImage,
		PrefetchImage: prefetchImage,
	}
	if err := r.SetupWithManager(mgr); err != nil {
		setupLog.Error(err, "unable to create controller", "controller", "OllamaWorkflow")
		os.Exit(1)
	}
	if err := mgr.AddHealthzCheck("healthz", healthz.Ping); err != nil {
		setupLog.Error(err, "unable to set up health check")
		os.Exit(1)
	}
	if err := mgr.AddReadyzCheck("readyz", healthz.Ping); err != nil {
		setupLog.Error(err, "unable to set up ready check")
		os.Exit(1)
	}

	setupLog.Info("starting manager")
	if err := mgr.Start(ctrl.SetupSignalHandler()); err != nil {
		setupLog.Error(err, "manager exited with error")
		os.Exit(1)
	}
}

func envOr(key, def string) string {
	if v := os.Getenv(key); v != "" {
		return v
	}
	return def
}
