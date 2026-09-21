"""FinOps instrumentation for ollama-chain inferences.

Wraps Ollama chat calls with OpenTelemetry spans and metrics so self-hosted
inference can be compared cost-for-cost against commercial APIs:

Metrics (all exported via OTLP to Prometheus / Grafana):
    finops.time_to_first_token_seconds   Histogram — TTFT per request
    finops.tokens_generated              Counter   — output tokens (rate -> tokens/s)
    finops.tokens_generated_per_second   Gauge     — per-request throughput
    finops.inference_cost_usd            Counter   — estimated $ served

The module degrades gracefully: if the ``opentelemetry`` packages are not
installed (``pip install ollama-chain[otel]``), every instrument is a no-op
and the code path is identical to the uninstrumented app.

Activation:
    OTEL_EXPORTER_OTLP_ENDPOINT   — OTLP collector address (OTel SDK required)
    OTEL_SERVICE_NAME             — defaults to ``ollama-chain``
    FINOPS_PRICING_JSON           — model pricing, e.g.
            '{"llama3:8b-instruct-q4": {"input_per_1k": 0, "output_per_1k": 0}}'
"""

from __future__ import annotations

import json
import os
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any

# ---------------------------------------------------------------------------
# OpenTelemetry imports — optional so the app runs without the extra deps.
# ---------------------------------------------------------------------------
try:
    from opentelemetry import metrics as _otel_metrics
    from opentelemetry import trace as _otel_trace
    from opentelemetry.sdk.resources import Resource as _Resource

    HAS_OTEL_SDK = True
except ImportError:  # pragma: no cover - exercised only in slim installs
    _otel_metrics = None
    _otel_trace = None
    _Resource = None
    HAS_OTEL_SDK = False


# ---------------------------------------------------------------------------
# Instrument names (stable — do not rename, dashboards key on these)
# ---------------------------------------------------------------------------
_METER_NAME = "ollama-chain.finops"
_M_TTFT = "finops.time_to_first_token_seconds"
_M_TOKENS = "finops.tokens_generated"
_M_TPS = "finops.tokens_generated_per_second"
_M_COST = "finops.inference_cost_usd"
_M_ERRORS = "finops.inference_errors_total"

# Attribute keys
_ATTR_MODEL = "model"
_ATTR_STEP = "chain.step"
_ATTR_CHAIN = "chain.name"
_ATTR_PROVIDER = "provider.ollama"
_ATTR_HARDWARE_TIER = "finops.hardware_tier"

# Default pricing: self-hosted serving is $0.00 per token (amortized capex is
# out of scope for OTel counters; compute it in Grafana from tokens x tier cost).
_PRICING: dict[str, dict[str, float]] = {}


# ---------------------------------------------------------------------------
# Pricing
# ---------------------------------------------------------------------------
def load_pricing(env: str = "FINOPS_PRICING_JSON") -> None:
    """Load per-model pricing into the module-level table.

    Expected JSON shape::

        {"<model>": {"input_per_1k": 0.0005, "output_per_1k": 0.0015}}

    Missing models default to $0 (self-hosted).
    """
    global _PRICING
    raw = os.environ.get(env, "").strip()
    if not raw:
        return
    try:
        parsed = json.loads(raw)
        if isinstance(parsed, dict):
            _PRICING = parsed
    except json.JSONDecodeError:
        # Misconfigured pricing must never break inference; log-and-continue.
        import logging

        logging.getLogger("ollama_chain.finops").warning(
            "%s is not valid JSON; falling back to zero pricing", env
        )


def estimate_cost(model: str, prompt_tokens: int, completion_tokens: int) -> float:
    """USD cost of a completed request under the loaded pricing table."""
    price = _PRICING.get(model)
    if not price:
        return 0.0
    return prompt_tokens / 1000.0 * price.get(
        "input_per_1k", 0.0
    ) + completion_tokens / 1000.0 * price.get("output_per_1k", 0.0)


# ---------------------------------------------------------------------------
# Result object
# ---------------------------------------------------------------------------
@dataclass
class FinOpsResult:
    """Per-request telemetry snapshot, useful for tests and the API server."""

    model: str
    prompt: str
    completion: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    time_to_first_token_s: float = 0.0
    total_time_s: float = 0.0
    tokens_per_second: float = 0.0
    cost_usd: float = 0.0
    attributes: dict[str, Any] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return self.completion != "" or self.completion_tokens > 0


# ---------------------------------------------------------------------------
# Instrument registry — one process-wide instance, created lazily.
# ---------------------------------------------------------------------------
class FinOps:
    """Central registry of OTel instruments.

    Safe to call ``get()`` repeatedly; the underlying meters/tracer are
    process singletons. When the OTel SDK is absent, every method reduces to
    a no-op and the public API keeps working.
    """

    _instance: FinOps | None = None

    @classmethod
    def get(cls) -> FinOps:
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def __init__(self) -> None:
        self._available = HAS_OTEL_SDK
        self._tracer = None
        self._meter = None
        if not self._available:
            return

        service = os.environ.get("OTEL_SERVICE_NAME", "ollama-chain")
        resource = _Resource.create(
            {
                "service.name": service,
                "service.version": self._version(),
                "finops.provider": "ollama-self-hosted",
            }
        )
        # If the app process has not bootstrapped a provider (e.g. the CLI
        # path), create a default SDK provider so metrics are not dropped.
        if _otel_trace.get_tracer_provider() is _otel_trace.NoOpTracerProvider():
            from opentelemetry.sdk.trace import TracerProvider

            _otel_trace.set_tracer_provider(TracerProvider(resource=resource))
        if _otel_metrics.get_meter_provider() is _otel_metrics.NoOpMeterProvider():
            from opentelemetry.sdk.metrics import MeterProvider

            _otel_metrics.set_meter_provider(MeterProvider(resource=resource))

        self._tracer = _otel_trace.get_tracer(_METER_NAME)
        self._meter = _otel_metrics.get_meter(_METER_NAME)

        self._ttft = self._meter.create_histogram(
            name=_M_TTFT,
            unit="s",
            description="Time from request dispatch to first generated token",
            explicit_bucket_boundaries_advice=(
                0.01,
                0.025,
                0.05,
                0.1,
                0.25,
                0.5,
                1,
                2.5,
                5,
                10,
                30,
            ),
        )
        self._tokens = self._meter.create_counter(
            name=_M_TOKENS,
            unit="token",
            description="Output tokens generated (rate per window = throughput)",
        )
        self._tps = self._meter.create_observable_gauge(
            name=_M_TPS,
            unit="token/s",
            description="Tokens per second for the most recent completed request",
        )
        # (model, tps) of the most recent request; one observation per model.
        self._tps_state: list[tuple[str, float]] = []
        self._tps.add_callback(self._tps_callback)
        self._cost = self._meter.create_counter(
            name=_M_COST,
            unit="usd",
            description="Estimated cost of self-hosted inference",
        )
        self._errors = self._meter.create_counter(
            name=_M_ERRORS,
            unit="1",
            description="Inference requests that failed",
        )

    @staticmethod
    def _version() -> str:
        try:
            from importlib.metadata import version

            return version("ollama-chain")
        except ImportError:
            return "unknown"

    def _tps_callback(self, options: Any) -> Iterator[Any]:
        from opentelemetry.metrics import Observation

        seen: dict[str, float] = {}
        for model, tps in self._tps_state:
            seen[model] = tps  # keep latest per model
        for model, tps in seen.items():
            yield Observation(tps, {_ATTR_MODEL: model})

    # -- recording helpers ---------------------------------------------------
    def record_request(
        self,
        model: str,
        *,
        ttft_s: float,
        prompt_tokens: int,
        completion_tokens: int,
        generation_s: float,
        cost_usd: float = 0.0,
        error: bool = False,
        extra_attrs: dict[str, Any] | None = None,
    ) -> None:
        """Record one completed (or failed) inference request."""
        attrs = {_ATTR_MODEL: model, **dict(extra_attrs or {})}
        if not self._available:
            return
        if error:
            self._errors.add(1, attrs)
            return
        self._ttft.record(ttft_s, attrs)
        self._tokens.add(max(completion_tokens, 0), attrs)
        tps = completion_tokens / generation_s if generation_s > 0 else 0.0
        self._tps_state.append((model, tps))
        self._tps_state = self._tps_state[-16:]  # bound memory
        if cost_usd:
            self._cost.add(cost_usd, attrs)

    # -- span factory ---------------------------------------------------------
    @contextmanager
    def span(
        self,
        name: str,
        attributes: dict[str, Any] | None = None,
    ) -> Iterator[Any]:
        if not self._available:
            yield None
            return
        with self._tracer.start_as_current_span(name, attributes=attributes or {}) as s:
            yield s


# ---------------------------------------------------------------------------
# High-level wrapper: instrumented chat call
# ---------------------------------------------------------------------------
def instrumented_chat(
    model: str,
    messages: list[dict],
    *,
    step: str = "chain",
    chain: str = "",
    hardware_tier: str = "",
    options: dict | None = None,
    chat_fn=None,
) -> FinOpsResult:
    """Run one Ollama chat call wrapped in a FinOps span + metrics.

    Parameters
    ----------
    chat_fn:
        Optional callable ``fn(model, messages, options) -> dict`` returning
        an Ollama chat response. Defaults to ``ollama_chat_with_retry`` from
        ``ollama_chain.common``. Injectable for tests and for alternate
        transports (HTTP/SSE in the server path).

    TTFT is measured as wall-clock time from call start to the first token.
    For non-streaming calls this approximates total latency (documented
    limit; the SSE server path should use ``instrumented_stream_chat``).
    """
    fin = FinOps.get()
    attrs = {
        _ATTR_MODEL: model,
        _ATTR_STEP: step,
        _ATTR_PROVIDER: True,
    }
    if chain:
        attrs[_ATTR_CHAIN] = chain
    if hardware_tier:
        attrs[_ATTR_HARDWARE_TIER] = hardware_tier

    with fin.span(f"ollama.chat::{model}", attrs):
        t_start = time.perf_counter()
        try:
            if chat_fn is None:
                from .common import chat_with_retry

                chat_fn = chat_with_retry
            response = chat_fn(model, messages, options=options or {})
        except Exception:
            fin.record_request(
                model,
                ttft_s=0.0,
                prompt_tokens=0,
                completion_tokens=0,
                generation_s=time.perf_counter() - t_start,
                error=True,
                extra_attrs=attrs,
            )
            raise

    t_total = time.perf_counter() - t_start
    msg = response.get("message", {})
    prompt_tokens = response.get("prompt_eval_count", 0)
    completion_tokens = response.get("eval_count", msg.get("tokens", 0))
    # Prefer the server-reported eval time (excludes queue/network).
    generation_s = response.get("eval_duration", 0) / 1e9 or t_total
    ttft_s = response.get("load_duration", 0) / 1e9 or t_total

    cost = estimate_cost(model, prompt_tokens, completion_tokens)
    fin.record_request(
        model,
        ttft_s=min(ttft_s, t_total),
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        generation_s=generation_s,
        cost_usd=cost,
        extra_attrs=attrs,
    )
    return FinOpsResult(
        model=model,
        prompt="",
        completion=msg.get("content", ""),
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        time_to_first_token_s=min(ttft_s, t_total),
        total_time_s=t_total,
        tokens_per_second=(
            completion_tokens / generation_s if generation_s > 0 else 0.0
        ),
        cost_usd=cost,
        attributes=attrs,
    )


# ---------------------------------------------------------------------------
# Process bootstrap — call once at server startup.
# ---------------------------------------------------------------------------
def setup(exporter_endpoint: str | None = None) -> bool:
    """Initialize the OTel SDK + OTLP exporter.

    Returns True when instrumentation is active, False when running
    no-op (OTel packages not installed).
    """
    fin = FinOps.get()
    if not fin._available:
        return False
    endpoint = exporter_endpoint or os.environ.get("OTEL_EXPORTER_OTLP_ENDPOINT")
    if endpoint and HAS_OTEL_SDK:
        try:
            from opentelemetry.exporter.otlp.proto.grpc.metric_exporter import (
                OTLPMetricExporter,
            )
            from opentelemetry.sdk.metrics.export import PeriodicExportingMetricReader

            provider = _otel_metrics.get_meter_provider()
            provider.add_metric_reader(
                PeriodicExportingMetricReader(OTLPMetricExporter(endpoint=endpoint))
            )
        except ImportError:
            # OTLP exporter not installed; metrics still visible in-process.
            pass
    load_pricing()
    return True
