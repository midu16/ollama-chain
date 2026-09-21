# syntax=docker/dockerfile:1
# ollama-chain operator — static Go binary on UBI9 init (tiny, no CA store
# needed at runtime for in-cluster HTTPS; ca-certificates kept for OTel).
FROM registry.access.redhat.com/ubi9/ubi-init:latest

COPY --chown=1001:0 bin/ollama-chain-operator /usr/local/bin/ollama-chain-operator

USER 1001:0
ENTRYPOINT ["/usr/local/bin/ollama-chain-operator"]
