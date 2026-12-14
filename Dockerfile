# syntax=docker/dockerfile:1
# =============================================================================
# ollama-chain — Sovereign AI orchestration platform
# Base: Red Hat UBI 9 Python 3.11 (registrar-friendly, no subscription req.)
# Built for rootless Podman and standard Docker builds.
# =============================================================================

# --- Build stage -------------------------------------------------------------
FROM registry.access.redhat.com/ubi9/python-311:latest AS builder
ENV PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONDONTWRITEBYTECODE=1

# scapy requires libpcap at runtime for live packet capture.
RUN dnf install -y --setopt=install_weak_deps=False libpcap \
    && dnf clean all -y && rm -rf /var/cache/dnf

WORKDIR /build

# Install only third-party deps first to maximize layer caching.
COPY pyproject.toml README.md ./
COPY ollama_chain ./ollama_chain
RUN pip wheel --no-deps -w /wheels . \
    && pip download ollama scapy ddgs aiohttp PyYAML --dest /wheels

# --- Runtime stage -----------------------------------------------------------
FROM registry.access.redhat.com/ubi9/python-311:latest AS runtime
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PATH="/opt/app/bin:${PATH}"

# libpcap (scapy) + ca-certificates for outbound TLS to the Ollama registry.
# No debuginfo, weak deps, or doc packages — keeps the image small and the
# attack surface minimal.
RUN dnf install -y --setopt=installweakdeps=False \
        libpcap \
        ca-certificates \
    && dnf clean all -y && rm -rf /var/cache/dnf \
    # UBI ships a non-privileged 'appuser' (uid 1001) — we adopt it.
    && chown -R appuser:appuser /opt/app

WORKDIR /opt/app

# Configuration file (declares port, HTTPS certificate, providers and models).
COPY --chown=appuser:appuser ollama-chain.yaml ./

# Install wheels as the non-root user so file ownership is correct.
COPY --from=builder --chown=appuser:appuser /wheels ./wheels
RUN pip install --no-cache-dir --no-index --find-links ./wheels \
        ./wheels/ollama_chain-*.whl \
        ./wheels/ollama-*.whl \
        ./wheels/scapy-*.whl \
        ./wheels/ddgs-*.whl \
        ./wheels/aiohttp-*.whl \
        ./wheels/PyYAML-*.whl \
    && rm -rf ./wheels \
    && pip check \
    && chown -R appuser:appuser /opt/app /usr/local/lib/python3.11/site-packages

# Drop to least-privilege runtime identity. UBI appuser is non-root by design.
USER 1001:0

# Default to the HTTPS job server; the CLI remains available for local runs.
# The server binds to 0.0.0.0:8092 inside the pod/container over HTTPS.
EXPOSE 8092

# Liveness/readiness: the process is healthy while /api/health answers 200.
# Self-signed certificate is trusted locally for the health check.
HEALTHCHECK --interval=30s --timeout=3s --start-period=10s --retries=3 \
    CMD python -c "import ssl,urllib.request,sys; ctx=ssl._create_unverified_context(); sys.exit(0 if urllib.request.urlopen('https://127.0.0.1:8092/api/health', timeout=2, context=ctx).status==200 else 1)" || exit 1

ENTRYPOINT ["ollama-chain-server"]
CMD ["--host", "0.0.0.0", "--port", "8092"]
