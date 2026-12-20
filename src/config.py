"""Configuration and secret access.

The API key is read only from the environment (TensorTonic's Gradium tab or a
local env var). It is wrapped in `Secret`, whose repr never shows the value.
The Gradium endpoint is a constant: it is never taken from user input.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Mapping

from .contracts import Mode

GRADIUM_BASE_URL = "https://api.gradium.ai/api/"   # fixed, official, TLS
API_KEY_ENV = "GRADIUM_API_KEY"
MODE_ENV = "FRAUDVOICE_MODE"
_DOTENV_ALLOWED = {API_KEY_ENV, MODE_ENV, "FRAUDVOICE_CREDIT_BUDGET"}


class Secret:
    """Holds a credential; never prints it."""
    __slots__ = ("_value",)

    def __init__(self, value: str) -> None:
        if not value or not value.strip():
            raise ValueError("empty secret")
        self._value = value.strip()

    def reveal(self) -> str:
        return self._value

    def __repr__(self) -> str:
        return "Secret(****)"

    __str__ = __repr__

    def __eq__(self, other: object) -> bool:  # avoid accidental comparisons leaking via errors
        return isinstance(other, Secret) and other._value == self._value

    def __hash__(self) -> int:
        return hash(("Secret", len(self._value)))

    def __reduce__(self):  # refuse pickling
        raise TypeError("Secret cannot be serialised")


@dataclass(frozen=True)
class Limits:
    max_duration_s: float = 120.0
    min_duration_s: float = 0.5
    max_file_bytes: int = 25 * 1024 * 1024
    max_channels: int = 2
    min_sample_rate: int = 8_000
    max_sample_rate: int = 48_000
    max_concurrent_analyses: int = 1


@dataclass(frozen=True)
class GradiumSettings:
    base_url: str = GRADIUM_BASE_URL
    request_timeout_s: float = 60.0
    max_retries: int = 2
    backoff_base_s: float = 1.0
    session_credit_budget: int = 5_000
    tts_max_chars: int = 600
    tts_credits_per_char: float = 1.0     # docs.gradium.ai/guides/credits
    stt_credits_per_second: float = 2.0   # docs.gradium.ai/guides/credits
    stt_sample_rate: int = 24_000         # SDK requires 24 kHz for numpy PCM input
    tts_output_format: str = "wav"        # 48 kHz 16-bit mono per docs
    language: str = "en"


@dataclass(frozen=True)
class AcousticSettings:
    sample_rate: int = 16_000
    window_samples: int = 64_600          # AASIST nb_samp
    hop_samples: int = 32_300             # 50 % overlap


@dataclass(frozen=True)
class Config:
    mode: Mode = Mode.OFFLINE
    limits: Limits = field(default_factory=Limits)
    gradium: GradiumSettings = field(default_factory=GradiumSettings)
    acoustic: AcousticSettings = field(default_factory=AcousticSettings)
    project_root: Path = field(default_factory=lambda: Path(__file__).resolve().parent.parent)

    @property
    def artifacts_dir(self) -> Path:
        return self.project_root / "artifacts"


def load_config(env: Mapping[str, str] | None = None, mode: Mode | str | None = None) -> Config:
    env = os.environ if env is None else env
    raw_mode = mode if mode is not None else env.get(MODE_ENV, Mode.OFFLINE.value)
    try:
        parsed = Mode(raw_mode.upper() if isinstance(raw_mode, str) else raw_mode)
    except ValueError as exc:
        raise ValueError(f"unknown mode; expected one of {[m.value for m in Mode]}") from exc
    cfg = Config(mode=parsed)
    budget = env.get("FRAUDVOICE_CREDIT_BUDGET")
    if budget:
        value = int(budget)
        if not 0 <= value <= 145_000:
            raise ValueError("credit budget out of range")
        cfg = replace(cfg, gradium=replace(cfg.gradium, session_credit_budget=value))
    return cfg


def get_api_key(env: Mapping[str, str] | None = None) -> Secret | None:
    env = os.environ if env is None else env
    value = env.get(API_KEY_ENV, "")
    return Secret(value) if value.strip() else None


def load_dotenv(path: Path, env: dict | None = None) -> int:
    """Load allow-listed keys from a local .env file into `env` (default os.environ).

    Never overrides an existing value and never prints anything. Returns the
    number of keys loaded. Development convenience only; TensorTonic supplies
    the key through its own secret tab.
    """
    env = os.environ if env is None else env
    if not path.is_file() or path.stat().st_size > 16_384:
        return 0
    loaded = 0
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key in _DOTENV_ALLOWED and value and not env.get(key):
            env[key] = value
            loaded += 1
    return loaded
