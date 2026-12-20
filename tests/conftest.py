"""Shared fixtures. All audio here is synthetic test signal generated in code;
no real recordings are used."""
from __future__ import annotations

import struct
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.audio import encode_wav_pcm16  # noqa: E402
from src.config import Config  # noqa: E402


def speechlike(seconds: float = 3.0, sr: int = 16_000, seed: int = 0, level: float = 0.3,
               noise: float = 0.0) -> np.ndarray:
    """Bursts of harmonic tone with pauses, roughly like syllables, plus optional noise."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(seconds * sr)) / sr
    f0 = 140 + 30 * np.sin(2 * np.pi * 0.5 * t)
    phase = 2 * np.pi * np.cumsum(f0) / sr
    voice = sum(np.sin(k * phase) / k for k in range(1, 6))
    envelope = (np.sin(2 * np.pi * 3.0 * t) > 0.2).astype(float)   # ~3 syllables/s with gaps
    x = level * voice / np.max(np.abs(voice)) * envelope
    if noise:
        x = x + noise * rng.standard_normal(len(t))
    return np.clip(x, -1, 1).astype(np.float32)


def wav_bytes(x: np.ndarray, sr: int = 16_000) -> bytes:
    return encode_wav_pcm16(x, sr)


def raw_wav(samples: bytes, *, tag: int = 1, channels: int = 1, sr: int = 16_000, bits: int = 16,
            block_align: int | None = None, data_size: int | None = None) -> bytes:
    ba = block_align if block_align is not None else channels * bits // 8
    ds = len(samples) if data_size is None else data_size
    fmt = b"fmt " + struct.pack("<IHHIIHH", 16, tag, channels, sr, sr * ba, ba, bits)
    data = b"data" + struct.pack("<I", ds) + samples
    body = b"WAVE" + fmt + data
    return b"RIFF" + struct.pack("<I", len(body)) + body


@pytest.fixture
def config(tmp_path: Path) -> Config:
    return Config(project_root=tmp_path)
