"""Shared utilities used by both chains and the agent."""

import json
import sys
import time
import urllib.request
from functools import lru_cache

import ollama as ollama_client

from . import config as _config

SOURCE_GUIDANCE = (
    "When making factual claims, reference authoritative public sources such as: "
    "official documentation (e.g. Red Hat, kernel.org, Mozilla MDN, Microsoft Docs), "
    "standards bodies (IEEE, IETF RFCs, ISO, W3C, NIST), "
    "peer-reviewed publications, and official project repositories. "
    "Format inline references as: [Source: <name>, <url or identifier>]. "
    "If you are uncertain about a claim and cannot back it with a source, say so explicitly.\n\n"
    "IMPORTANT: You MUST include a '## Sources' section at the end of your answer "
    "that lists every referenced source with its name and URL or identifier."
)

_SOURCE_MARKERS = (
    "## sources", "## references", "**sources**", "**references**",
    "### sources", "### references",
)

_RETRYABLE_FRAGMENTS = ("EOF", "eof", "connection", "timeout", "reset", "broken pipe")
MAX_RETRIES = 3
RETRY_BASE_DELAY = 2  # seconds; doubles each attempt

_DEFAULT_KEEP_ALIVE = "15m"


# ---------------------------------------------------------------------------
# Model capability detection
# ---------------------------------------------------------------------------

@lru_cache(maxsize=64)
def model_supports_thinking(model: str) -> bool:
    """Check whether *model* supports thinking / chain-of-thought mode.

    Queries `ollama.show()` for the ``capabilities`` list and caches the
    result (up to 64 models).  Falls back to name-based heuristics if
    the API call fails.
    """
    try:
        info = ollama_client.show(model)
        caps = getattr(info, "capabilities", None) or []
        return "thinking" in caps
    except Exception:
        name = model.lower().split(":")[0]
        return any(f in name for f in ("qwen3", "deepseek-r1", "qwq"))


def _load_technical_terms():
    """Load technical terms for model capability detection."""
    return [
        "model", "parameters", "quantization", "family", "size",
        "capabilities", "completion", "tools", "thinking", "image"
    ]


# ---------------------------------------------------------------------------
# Ollama call helpers
# ---------------------------------------------------------------------------

def _chat_with_provider(
    model: str,
    messages: list[dict],
    base_url: str,
    keep_alive: str = _DEFAULT_KEEP_ALIVE,
    options: dict | None = None,
) -> dict:
    """Chat against a single provider endpoint.

    Endpoints whose base URL ends with ``/v1`` are treated as
    OpenAI-compatible (``POST {base_url}/chat/completions``); anything else
    is treated as an Ollama API endpoint via ``ollama.Client(host=...)``.
    The return shape is normalised to ``{"message": {"content": ...}}`` so
    callers do not need to know which backend answered.
    """
    base_url = base_url.rstrip("/")
    if base_url.endswith("/v1"):
        return _openai_chat_completions(model, messages, base_url, options)
    client = ollama_client.Client(host=base_url)
    kwargs: dict = {
        "model": model,
        "messages": messages,
        "keep_alive": keep_alive,
    }
    if options:
        kwargs["options"] = options
    return client.chat(**kwargs)


def _openai_chat_completions(
    model: str,
    messages: list[dict],
    base_url: str,
    options: dict | None = None,
    timeout: int = 120,
) -> dict:
    """OpenAI-compatible chat (e.g. @ai-sdk/openai-compatible providers)."""
    url = base_url + "/chat/completions"
    payload: dict = {"model": model, "messages": messages, "stream": False}
    if options:
        payload.update(options)
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        method="POST",
        headers={
            "Content-Type": "application/json",
            "Authorization": "Bearer ollama-chain",
        },
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    choice = (body.get("choices") or [{}])[0]
    message = choice.get("message", {}) or {}
    return {"message": {"content": message.get("content", "") or ""}}


def chat_with_retry(
    model: str,
    messages: list[dict],
    *,
    retries: int = MAX_RETRIES,
    keep_alive: str = _DEFAULT_KEEP_ALIVE,
    options: dict | None = None,
    base_url: str | None = None,
) -> dict:
    """Call the configured provider for *model* with automatic retry.

    When *base_url* is not given it is resolved from the configuration file
    (the model's provider endpoint).  When neither is available, the local
    Ollama daemon at the default address is used — the historical behaviour.
    """
    if base_url is None:
        base_url = _config.base_url_for_model(None, model)
    last_err = None
    for attempt in range(1, retries + 1):
        try:
            if base_url:
                return _chat_with_provider(
                    model, messages, base_url,
                    keep_alive=keep_alive, options=options,
                )
            kwargs: dict = {
                "model": model,
                "messages": messages,
                "keep_alive": keep_alive,
            }
            if options:
                kwargs["options"] = options
            return ollama_client.chat(**kwargs)
        except Exception as e:
            last_err = e
            err_text = str(e).lower()
            retryable = any(frag in err_text for frag in _RETRYABLE_FRAGMENTS)
            if not retryable or attempt == retries:
                raise
            delay = RETRY_BASE_DELAY * (2 ** (attempt - 1))
            print(
                f"[ollama] Transient error (attempt {attempt}/{retries}): {e} "
                f"— retrying in {delay}s...",
                file=sys.stderr,
            )
            time.sleep(delay)
    raise last_err  # unreachable, keeps type checkers happy


def sanitize_messages(messages: list[dict]) -> list[dict]:
    """Merge consecutive messages that share the same role.

    Ollama (and many chat-format models) expects strictly alternating
    user/assistant turns.  Adjacent entries with the same role are
    concatenated.  Entries missing role or content are skipped.
    """
    if not messages:
        return messages
    valid = [m for m in messages if m.get("role") and m.get("content")]
    if not valid:
        return []
    merged: list[dict] = [valid[0].copy()]
    for msg in valid[1:]:
        if msg["role"] == merged[-1]["role"]:
            merged[-1]["content"] += "\n\n" + msg["content"]
        else:
            merged.append(msg.copy())
    return merged


def unload_model(model: str):
    """Tell Ollama to unload a model from memory immediately."""
    try:
        ollama_client.generate(model=model, prompt="", keep_alive=0)
    except Exception:
        pass


def unload_all_models(models: list[str]):
    """Unload all specified models from Ollama to free system memory."""
    seen: set[str] = set()
    for model in models:
        if model not in seen:
            seen.add(model)
            unload_model(model)


def ask(
    prompt: str,
    model: str,
    thinking: bool = False,
    temperature: float | None = None,
    base_url: str | None = None,
) -> str:
    """Send a prompt to an Ollama model and return the response text.

    *thinking*: when ``True`` and the model supports chain-of-thought,
    the model is allowed to reason internally before answering.  When
    ``False``, thinking-capable models receive ``/no_think`` to skip
    the reasoning step.  Models without thinking support are never sent
    the directive — it would just waste context tokens.

    *temperature*: override the model's default sampling temperature.
    Lower values (0.3-0.4) improve factual accuracy; higher values
    (0.7-0.9) encourage creativity.
    """
    if not prompt or not prompt.strip():
        return ""
    if not model:
        raise ValueError("model name is required")

    can_think = model_supports_thinking(model)
    if can_think and not thinking:
        prompt = "/no_think\n" + prompt

    options: dict | None = None
    if temperature is not None:
        options = {"temperature": temperature}

    response = chat_with_retry(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        options=options,
        base_url=base_url,
    )
    content = response.get("message", {}).get("content", "")
    if "꽁" in content:
        end = content.find("꽁")
        if end != -1:
            content = content[end + len("꽁"):].strip()
    return content


# ---------------------------------------------------------------------------
# Prompt formatting helpers (Gap 6)
# ---------------------------------------------------------------------------

def format_prompt_section(title: str, body: str) -> str:
    """Format a named section for inclusion in an LLM prompt."""
    return f"=== {title.upper()} ===\n{body}"


def build_structured_prompt(
    sections: list[tuple[str, str]],
    instructions: str = "",
) -> str:
    """Build a multi-section prompt from (title, body) pairs.

    Produces a cleanly-formatted prompt with clear section boundaries
    that helps the LLM parse distinct information blocks.
    """
    parts: list[str] = []
    for title, body in sections:
        if body and body.strip():
            parts.append(format_prompt_section(title, body))
    if instructions:
        parts.append(f"\n{instructions}")
    return "\n\n".join(parts)


def ensure_sources(answer: str, query: str, model: str) -> str:
    """Append a Sources section if the answer lacks one.

    Runs a lightweight LLM follow-up only when no sources section is
    detected, keeping the extra call to a minimum.
    """
    if any(m in answer.lower() for m in _SOURCE_MARKERS):
        return answer
    try:
        sources = ask(
            f"The following answer was provided for the question: {query[:500]}\n\n"
            f"{answer[:3000]}\n\n"
            f"List the authoritative sources that back the claims in this answer. "
            f"Output ONLY a '## Sources' section with numbered entries. "
            f"Each entry: source name, URL or identifier.",
            model=model,
        )
        if sources.strip():
            return f"{answer}\n\n{sources}"
    except Exception:
        pass
    return answer
