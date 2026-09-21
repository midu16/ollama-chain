"""Tests for the FinOps instrumentation module.

These tests exercise the no-op path (OTel SDK not required) and the
injection path for ``chat_fn`` so the metric-capture logic is verified
without a live Ollama server or collector.
"""

from __future__ import annotations

import json

import pytest

from ollama_chain import finops


def _fake_chat(
    model: str, messages: list[dict], options: dict | None = None, **_: object
) -> dict:
    """Minimal Ollama-shaped chat response for injection."""
    return {
        "message": {"role": "assistant", "content": "hello"},
        "prompt_eval_count": 12,
        "eval_count": 40,
        "eval_duration": 2_000_000_000,  # 2 s -> 20 tok/s
        "load_duration": 100_000_000,  # 0.1 s
    }


def test_instrumented_chat_no_op_records_metrics(tmp_path) -> None:
    res = finops.instrumented_chat(
        "llama3:8b-instruct-q4",
        [{"role": "user", "content": "hi"}],
        step="step-2-summarize",
        chain="customer-support-chain",
        hardware_tier="amd-ryzen-ai",
        chat_fn=_fake_chat,
    )
    assert res.ok
    assert res.completion == "hello"
    assert res.completion_tokens == 40
    assert res.prompt_tokens == 12
    # eval_duration 2s, 40 tokens -> 20 tok/s
    assert res.tokens_per_second == pytest.approx(20.0)
    # Non-streaming call: TTFT is bounded above by load_duration (0.1s)
    # and above by 0 — the exact value depends on measured wall time.
    assert 0 < res.time_to_first_token_s <= 0.1
    assert res.attributes["chain.step"] == "step-2-summarize"


def test_instrumented_chat_error_path(tmp_path) -> None:
    def boom(model: str, messages: list[dict], **_: object):
        raise RuntimeError("boom")

    with pytest.raises(RuntimeError):
        finops.instrumented_chat(
            "llama3", [{"role": "user", "content": "x"}], chat_fn=boom
        )
    # no exception from the recording path is required; just ensure the
    # module is still usable.
    assert finops.FinOps.get() is not None


def test_estimate_cost_with_pricing(monkeypatch) -> None:
    monkeypatch.setattr(
        finops,
        "_PRICING",
        {
            "llama3": {
                "input_per_1k": 0.0005,
                "output_per_1k": 0.0015,
            }
        },
    )
    cost = finops.estimate_cost("llama3", prompt_tokens=1000, completion_tokens=1000)
    assert cost == pytest.approx(0.0005 + 0.0015)
    assert finops.estimate_cost("unknown-model", 100, 100) == 0.0


def test_load_pricing_from_env(monkeypatch, tmp_path) -> None:
    path = tmp_path / "pricing.json"
    path.write_text(json.dumps({"m": {"input_per_1k": 1, "output_per_1k": 2}}))
    monkeypatch.setenv("FINOPS_PRICING_JSON", str(path.read_text()))
    finops.load_pricing()
    assert "m" in finops._PRICING
    # clean up global state
    finops._PRICING = {}


def test_load_pricing_bad_json_is_safe(monkeypatch) -> None:
    monkeypatch.setenv("FINOPS_PRICING_JSON", "{not json")
    # must not raise
    finops.load_pricing()
    finops._PRICING = {}
