# Declarative FinOps for Edge AI Workloads

Self-hosted large language model inference is finally viable on commodity
hardware — Ryzen AI NPU nodes, edge boxes, and OpenShift worker pools — but
running it at scale without blowing the budget is still a black art.
This talk presents **ollama-chain**, a declarative, Kubernetes-native
sovereign AI orchestrator that turns "run my model chain on my hardware"
into a YAML file.

We introduce the `OllamaWorkflow` CRD (apiGroup `ai.midu.io`): a versioned,
validated DAG of inference steps — embedding, summarization, routing,
generation — bound to explicit **hardware tiers**. A lightweight Go operator
reconciles each workflow into a StatefulSet of co-located `ollama` +
`ollama-chain` pods: per-replica model-cache PVCs, init-container model
pre-fetching that makes cold starts cheap on 8B+ models, GPU/NPU limits
(`amd.com/gpu`) on the accelerator tier, and automatic demotion down the
tier ladder when capacity is exhausted.

The differentiator is **FinOps-native observability**. Every inference is
wrapped in OpenTelemetry: time-to-first-token histograms, tokens-per-second
counters, and cost-to-serve counters exported to Prometheus/Grafana. The
result is a board-ready comparison of per-token cost for self-hosted chains
versus commercial APIs — including idle-capex amortization modeled per
hardware tier — so procurement is an engineering decision, not a sales
call.

The stack is production-hardened: UBI9-based, rootless, non-root,
capability-dropped containers built and signed via GitHub Actions / Quay.io
(SBOM + provenance), least-privilege RBAC, and secure defaults on every
pod. We walk through a live customer-support chain on OpenShift + AMD
Ryzen AI edge nodes, show the cost dashboard, and propose a community
direction: first-class FinOps semantics in the cloud-native AI stack.

**Audience**: platform engineers, SREs, and AI workloads maintainers who
have ever answered "why are we paying per token?" with a wince.
