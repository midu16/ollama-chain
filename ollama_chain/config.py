"""YAML configuration for ollama-chain.

The configuration file (``ollama-chain.yaml`` by default, overridable via the
``OLLAMA_CHAIN_CONFIG`` environment variable or ``--config``) is the **single
source of truth** for:

* the server bind address / port,
* HTTPS and the self-signed TLS certificate used for *all* communication,
* the providers (Ollama or OpenAI-compatible endpoints) and the exact models
  that may be scheduled on each one.

Only models declared under ``providers[*].models`` may be used by the server,
the CLI, or any internal workflow.  Auto-discovery of every model in the local
Ollama daemon is **deprecated**: it only runs as a fallback when no
configuration file is present.
"""

from __future__ import annotations

import datetime
import ipaddress
import os
import ssl
from dataclasses import dataclass
from pathlib import Path

import yaml
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from cryptography.x509.oid import NameOID

DEFAULT_CONFIG_PATH = "ollama-chain.yaml"
ENV_CONFIG_PATH = "OLLAMA_CHAIN_CONFIG"

_DEFAULT_SERVER = {
    "host": "127.0.0.1",
    "port": 8585,
    "https": False,
    "ssl_cert": "certs/ollama-chain.crt",
    "ssl_key": "certs/ollama-chain.key",
}

_CERT_VALIDITY_DAYS = 365
_CERT_HOSTNAMES = ("localhost", "127.0.0.1")

_CONFIG: OllamaChainConfig | None = None
_CONFIG_PATH: Path | None = None


@dataclass(frozen=True)
class ModelConfig:
    """A single schedulable model declared inside a provider."""

    name: str  # human readable display name


@dataclass(frozen=True)
class ProviderConfig:
    """One provider endpoint with the models allowed to run on it."""

    id: str          # provider key, e.g. "ollama-igpu"
    npm: str         # ai-sdk package, e.g. "@ai-sdk/openai-compatible"
    name: str        # human readable name
    base_url: str    # endpoint base URL, trailing slash stripped
    models: dict[str, ModelConfig]  # model id -> display name


@dataclass(frozen=True)
class ServerConfig:
    host: str
    port: int
    https: bool
    ssl_cert: str
    ssl_key: str


@dataclass(frozen=True)
class OllamaChainConfig:
    server: ServerConfig
    providers: dict[str, ProviderConfig]
    config_path: Path
    raw: dict


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def _resolve_config_path(path: str | Path | None) -> Path | None:
    """Resolve the config file to load: explicit arg > env var > default."""
    if path is not None:
        return Path(path)
    env = os.environ.get(ENV_CONFIG_PATH)
    if env:
        return Path(env)
    default = Path(DEFAULT_CONFIG_PATH)
    return default if default.exists() else None


def load_config(path: str | Path | None = None) -> OllamaChainConfig | None:
    """Load and validate the YAML configuration.

    Returns ``None`` when no config file is found (backward-compatible
    discovery mode).  Raises ``ValueError`` when a file exists but is
    malformed or incomplete.
    """
    global _CONFIG, _CONFIG_PATH
    cfg_path = _resolve_config_path(path)
    if cfg_path is None or not cfg_path.exists():
        _CONFIG = None
        _CONFIG_PATH = None
        return None

    with open(cfg_path, "r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"Config file {cfg_path} must contain a mapping at the top level")

    server_raw = raw.get("server") or {}
    server = ServerConfig(
        host=str(server_raw.get("host", _DEFAULT_SERVER["host"])),
        port=int(server_raw.get("port", _DEFAULT_SERVER["port"])),
        https=bool(server_raw.get("https", _DEFAULT_SERVER["https"])),
        ssl_cert=str(server_raw.get("ssl_cert", _DEFAULT_SERVER["ssl_cert"])),
        ssl_key=str(server_raw.get("ssl_key", _DEFAULT_SERVER["ssl_key"])),
    )

    providers_raw = raw.get("providers") or {}
    if not isinstance(providers_raw, dict):
        raise ValueError("'providers' must be a mapping of provider id -> provider config")

    providers: dict[str, ProviderConfig] = {}
    for pid, prov in providers_raw.items():
        pid = str(pid)
        if not isinstance(prov, dict):
            raise ValueError(f"Provider '{pid}' must be a mapping")
        options = prov.get("options") or {}
        if not isinstance(options, dict):
            raise ValueError(f"Provider '{pid}' 'options' must be a mapping")
        base_url = options.get("baseURL") or options.get("base_url")
        if not base_url:
            raise ValueError(f"Provider '{pid}' is missing 'options.baseURL'")
        base_url = str(base_url).rstrip("/")

        models_raw = prov.get("models") or {}
        if not isinstance(models_raw, dict):
            raise ValueError(f"Provider '{pid}' 'models' must be a mapping")
        models: dict[str, ModelConfig] = {}
        for model_id, mdef in models_raw.items():
            model_id = str(model_id)
            if isinstance(mdef, dict):
                display = str(mdef.get("name", model_id))
            elif isinstance(mdef, str):
                display = mdef
            else:
                display = model_id
            models[model_id] = ModelConfig(name=display)

        if not models:
            raise ValueError(f"Provider '{pid}' declares no models")

        providers[pid] = ProviderConfig(
            id=pid,
            npm=str(prov.get("npm", "")),
            name=str(prov.get("name", pid)),
            base_url=base_url,
            models=models,
        )

    if not providers:
        raise ValueError("Configuration declares no providers")

    cfg = OllamaChainConfig(
        server=server,
        providers=providers,
        config_path=cfg_path,
        raw=raw,
    )
    _CONFIG = cfg
    _CONFIG_PATH = cfg_path
    return cfg


def config_path() -> Path | None:
    """Path of the config file that was loaded, or ``None``."""
    return _CONFIG_PATH


def active_config() -> OllamaChainConfig | None:
    """Currently loaded config, or ``None`` when running in discovery mode."""
    return _CONFIG


# ---------------------------------------------------------------------------
# Self-signed TLS certificate
# ---------------------------------------------------------------------------

def _cert_paths(config: OllamaChainConfig) -> tuple[Path, Path]:
    """Resolve cert/key paths relative to the config file's directory."""
    base = config.config_path.parent
    return base / config.server.ssl_cert, base / config.server.ssl_key


def generate_self_signed_cert(
    cert_path: Path,
    key_path: Path,
    hostnames: tuple[str, ...] = _CERT_HOSTNAMES,
) -> tuple[Path, Path]:
    """Generate a self-signed RSA-2048 certificate + private key (PEM).

    The certificate is valid for ``_CERT_VALIDITY_DAYS`` days and carries a
    SAN covering ``localhost`` and ``127.0.0.1`` plus any extra hostnames.
    The private key is written with mode 0600.
    """
    san_entries = []
    for h in hostnames:
        try:
            san_entries.append(x509.IPAddress(ipaddress.IPv4Address(h)))
        except ValueError:
            san_entries.append(x509.DNSName(h))

    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    subject = issuer = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "ollama-chain")])
    now = datetime.datetime.now(datetime.timezone.utc)

    builder = (
        x509.CertificateBuilder()
        .subject_name(subject)
        .issuer_name(issuer)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now)
        .not_valid_after(now + datetime.timedelta(days=_CERT_VALIDITY_DAYS))
        .add_extension(x509.SubjectAlternativeName(san_entries), critical=False)
    )
    cert = builder.sign(private_key=key, algorithm=hashes.SHA256())

    cert_path.parent.mkdir(parents=True, exist_ok=True)
    cert_path.write_bytes(cert.public_bytes(serialization.Encoding.PEM))
    key_path.write_bytes(
        key.private_bytes(
            encoding=serialization.Encoding.PEM,
            format=serialization.PrivateFormat.PKCS8,
            encryption_algorithm=serialization.NoEncryption(),
        )
    )
    os.chmod(key_path, 0o600)
    return cert_path, key_path


def ensure_ssl_context(config: OllamaChainConfig) -> ssl.SSLContext | None:
    """Build an SSL context when HTTPS is enabled.

    If the configured certificate or key is missing, a self-signed
    certificate is generated on first run so the server can start
    immediately over HTTPS.
    """
    if not config.server.https:
        return None

    cert_path, key_path = _cert_paths(config)
    if not cert_path.exists() or not key_path.exists():
        print(
            f"[tls] Certificate not found ({cert_path}) — generating "
            f"self-signed TLS certificate for HTTPS...",
            flush=True,
        )
        generate_self_signed_cert(cert_path, key_path)
        print(f"[tls] Self-signed certificate written to {cert_path}", flush=True)

    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    ctx.load_cert_chain(str(cert_path), str(key_path))
    return ctx


# ---------------------------------------------------------------------------
# Model / provider resolution (the policy: nothing outside these models)
# ---------------------------------------------------------------------------

def provider_for_model(
    config: OllamaChainConfig | None, model_name: str
) -> ProviderConfig | None:
    """Return the provider that declares *model_name*, or ``None``."""
    cfg = config or _CONFIG
    if cfg is None:
        return None
    for provider in cfg.providers.values():
        if model_name in provider.models:
            return provider
    return None


def base_url_for_model(
    config: OllamaChainConfig | None, model_name: str
) -> str | None:
    """Return the provider base URL for *model_name*, or ``None``."""
    provider = provider_for_model(config, model_name)
    return provider.base_url if provider is not None else None


def configured_model_names(config: OllamaChainConfig | None = None) -> list[str]:
    """Flat list of every model id allowed by the configuration.

    Order: provider declaration order, then model declaration order.
    Duplicates across providers are suppressed (first declaration wins).
    """
    cfg = config or _CONFIG
    if cfg is None:
        return []
    names: list[str] = []
    seen: set[str] = set()
    for provider in cfg.providers.values():
        for model_id in provider.models:
            if model_id not in seen:
                seen.add(model_id)
                names.append(model_id)
    return names


def is_configured_model(config: OllamaChainConfig | None, model_name: str) -> bool:
    """True when *model_name* is declared in the configuration."""
    cfg = config or _CONFIG
    if cfg is None:
        return True  # discovery mode: no restriction
    return model_name in {m for p in cfg.providers.values() for m in p.models}
