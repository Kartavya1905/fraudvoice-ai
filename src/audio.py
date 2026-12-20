"""Audio ingestion: WAV validation, bounded decoding, preprocessing, quality
assessment and windowing.

The decoder is written here (numpy only) so it can enforce limits before any
sample is decoded and needs no native codec library. Only uncompressed PCM
(8/16/24/32-bit integer) and 32-bit float WAV are accepted.
"""
from __future__ import annotations

import io
import math
import struct
import uuid
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

from .config import AcousticSettings, Config, Limits
from .contracts import AudioInput, AudioMetadata, ErrorCode, QualityStatus, SourceType
from .security import GatewayError, resolve_safe_path

_PCM = 1
_FLOAT = 3
_EXTENSIBLE = 0xFFFE
_SUBFORMAT_PCM = b"\x01\x00\x00\x00\x00\x00\x10\x00\x80\x00\x00\xaa\x00\x38\x9b\x71"
_SUBFORMAT_FLOAT = b"\x03\x00\x00\x00\x00\x00\x10\x00\x80\x00\x00\xaa\x00\x38\x9b\x71"
MAX_CHUNKS = 64
STREAMING_SIZE = 0xFFFFFFFF

FRAME_S = 0.02
SILENCE_DBFS = -45.0
CLIP_LEVEL = 0.999


class AudioValidationError(GatewayError):
    def __init__(self, reason: str) -> None:
        super().__init__(ErrorCode.INVALID_AUDIO, reason)
        self.reason = reason


@dataclass(frozen=True)
class WavHeader:
    format_tag: int       # 1 = PCM, 3 = float
    channels: int
    sample_rate: int
    bits_per_sample: int
    block_align: int
    data_offset: int
    data_size: int

    @property
    def frames(self) -> int:
        return self.data_size // self.block_align

    @property
    def duration_s(self) -> float:
        return self.frames / self.sample_rate


def parse_wav_header(data: bytes, limits: Limits) -> WavHeader:
    """Check signature, chunk structure and limits without decoding samples."""
    if not isinstance(data, (bytes, bytearray)):
        raise AudioValidationError("Audio must be provided as bytes.")
    if len(data) > limits.max_file_bytes:
        raise AudioValidationError("File is larger than the size limit.")
    if len(data) < 44:
        raise AudioValidationError("File is too small to be a WAV file.")
    if data[0:4] != b"RIFF" or data[8:12] != b"WAVE":
        raise AudioValidationError("Not a WAV file (RIFF/WAVE signature missing). Only WAV is supported.")

    pos, fmt, data_chunk, chunks = 12, None, None, 0
    while pos + 8 <= len(data):
        chunks += 1
        if chunks > MAX_CHUNKS:
            raise AudioValidationError("Too many chunks in WAV file.")
        cid = data[pos:pos + 4]
        (size,) = struct.unpack("<I", data[pos + 4:pos + 8])
        body = pos + 8
        if cid == b"fmt ":
            if size < 16 or body + size > len(data):
                raise AudioValidationError("Malformed fmt chunk.")
            fmt = (body, size)
        elif cid == b"data":
            if size == STREAMING_SIZE:
                # Streaming WAV (used by Gradium TTS): size unknown, data runs to end of file.
                # File-size and duration limits below still apply.
                size = len(data) - body
                data_chunk = (body, size)
                break
            if body + size > len(data):
                raise AudioValidationError("Truncated WAV: data chunk is shorter than declared.")
            data_chunk = (body, size)
            if fmt is not None:
                break
        if body + size > len(data):
            raise AudioValidationError("Truncated WAV chunk.")
        pos = body + size + (size & 1)
    if fmt is None:
        raise AudioValidationError("WAV fmt chunk missing.")
    if data_chunk is None:
        raise AudioValidationError("WAV data chunk missing.")

    fbody, fsize = fmt
    tag, channels, rate, _byte_rate, block_align, bits = struct.unpack("<HHIIHH", data[fbody:fbody + 16])
    if tag == _EXTENSIBLE:
        if fsize < 40:
            raise AudioValidationError("Malformed extensible fmt chunk.")
        sub = data[fbody + 24:fbody + 40]
        tag = _PCM if sub == _SUBFORMAT_PCM else _FLOAT if sub == _SUBFORMAT_FLOAT else -1
    if tag not in (_PCM, _FLOAT):
        raise AudioValidationError("Compressed or unsupported WAV encoding.")
    if tag == _PCM and bits not in (8, 16, 24, 32):
        raise AudioValidationError("Unsupported PCM bit depth.")
    if tag == _FLOAT and bits != 32:
        raise AudioValidationError("Unsupported float bit depth.")
    if not 1 <= channels <= limits.max_channels:
        raise AudioValidationError("Unsupported channel count.")
    if not limits.min_sample_rate <= rate <= limits.max_sample_rate:
        raise AudioValidationError("Unsupported sample rate.")
    if block_align != channels * bits // 8:
        raise AudioValidationError("Inconsistent WAV block alignment.")

    header = WavHeader(tag, channels, rate, bits, block_align, data_chunk[0], data_chunk[1])
    if header.frames == 0:
        raise AudioValidationError("WAV file contains no audio samples.")
    if header.duration_s > limits.max_duration_s:
        raise AudioValidationError("Recording is longer than the duration limit.")
    if header.duration_s < limits.min_duration_s:
        raise AudioValidationError("Recording is too short to analyse.")
    return header


def decode_wav(data: bytes, limits: Limits) -> tuple[np.ndarray, WavHeader]:
    """Return float32 samples shaped (frames, channels) in [-1, 1]."""
    h = parse_wav_header(data, limits)
    raw = memoryview(data)[h.data_offset:h.data_offset + h.frames * h.block_align]
    if h.format_tag == _FLOAT:
        x = np.frombuffer(raw, dtype="<f4").astype(np.float32)
        if not np.all(np.isfinite(x)):
            raise AudioValidationError("Float WAV contains NaN or infinite samples.")
        x = np.clip(x, -1.0, 1.0)
    elif h.bits_per_sample == 8:
        x = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    elif h.bits_per_sample == 16:
        x = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    elif h.bits_per_sample == 24:
        b = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3).astype(np.int32)
        v = b[:, 0] | (b[:, 1] << 8) | (b[:, 2] << 16)
        v = np.where(v & 0x800000, v - 0x1000000, v)
        x = v.astype(np.float32) / 8388608.0
    else:
        x = np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2147483648.0
    return x.reshape(-1, h.channels), h


def to_mono(x: np.ndarray) -> np.ndarray:
    return x.mean(axis=1).astype(np.float32) if x.ndim == 2 else x.astype(np.float32)


def resample(x: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    if sr_in == sr_out:
        return x.astype(np.float32, copy=True)
    g = math.gcd(sr_in, sr_out)
    return np.clip(resample_poly(x, sr_out // g, sr_in // g), -1.0, 1.0).astype(np.float32)


def float_to_pcm16(x: np.ndarray) -> np.ndarray:
    return (np.clip(x, -1.0, 1.0) * 32767.0).round().astype(np.int16)


def encode_wav_pcm16(x: np.ndarray, sample_rate: int) -> bytes:
    """Encode mono float samples as a 16-bit PCM WAV file."""
    pcm = float_to_pcm16(to_mono(x) if x.ndim == 2 else x).tobytes()
    buf = io.BytesIO()
    buf.write(b"RIFF" + struct.pack("<I", 36 + len(pcm)) + b"WAVE")
    buf.write(b"fmt " + struct.pack("<IHHIIHH", 16, _PCM, 1, sample_rate, sample_rate * 2, 2, 16))
    buf.write(b"data" + struct.pack("<I", len(pcm)) + pcm)
    return buf.getvalue()


# --------------------------------------------------------------------------- quality
@dataclass(frozen=True)
class QualityReport:
    status: QualityStatus
    rms_dbfs: float
    peak: float
    clipping_ratio: float
    silence_ratio: float
    speech_seconds: float
    snr_estimate_db: float
    notes: tuple[str, ...]


def _dbfs(v: np.ndarray | float) -> np.ndarray | float:
    return 20.0 * np.log10(np.maximum(v, 1e-10))


def assess_quality(x: np.ndarray, sr: int) -> QualityReport:
    duration = len(x) / sr
    frame = max(1, int(sr * FRAME_S))
    n = len(x) // frame
    frames = x[: n * frame].reshape(n, frame) if n else x.reshape(1, -1)
    frame_db = _dbfs(np.sqrt(np.mean(frames.astype(np.float64) ** 2, axis=1)))
    voiced = frame_db > SILENCE_DBFS
    silence_ratio = float(1.0 - voiced.mean())
    speech_s = float(voiced.sum() * frame / sr)
    rms_db = float(_dbfs(float(np.sqrt(np.mean(x.astype(np.float64) ** 2)))))
    peak = float(np.max(np.abs(x))) if len(x) else 0.0
    clipping = float(np.mean(np.abs(x) >= CLIP_LEVEL)) if len(x) else 0.0
    snr = float(np.percentile(frame_db, 90) - np.percentile(frame_db, 10)) if len(frame_db) > 1 else 0.0

    notes: list[str] = []
    status = QualityStatus.GOOD
    if speech_s < 0.5 or peak < 1e-4:
        status = QualityStatus.UNUSABLE
        notes.append("Almost no audible speech was found (silent or near-silent recording).")
    else:
        poor, fair = [], []
        if clipping > 0.01:
            poor.append("Heavy clipping (distorted, too loud).")
        elif clipping > 0.001:
            fair.append("Some clipping.")
        if silence_ratio > 0.8:
            poor.append("Mostly silence.")
        if rms_db < -40:
            poor.append("Very low recording level.")
        if speech_s < 1.5:
            poor.append("Very little speech (under 1.5 s).")
        if snr < 10:
            poor.append("High background noise relative to speech.")
        elif snr < 20:
            fair.append("Noticeable background noise.")
        if duration < 2.0:
            fair.append("Short recording.")
        if poor:
            status = QualityStatus.POOR
        elif fair:
            status = QualityStatus.FAIR
        notes.extend(poor + fair)
    return QualityReport(status, rms_db if math.isfinite(rms_db) else -200.0, peak, min(clipping, 1.0),
                         min(max(silence_ratio, 0.0), 1.0), speech_s, snr, tuple(notes))


# --------------------------------------------------------------------------- windows
@dataclass(frozen=True)
class Window:
    index: int
    start_s: float
    end_s: float
    samples: np.ndarray


def tile_pad(x: np.ndarray, length: int) -> np.ndarray:
    """Same rule as AASIST's official `pad()`: truncate, or repeat the clip to fill."""
    if len(x) >= length:
        return x[:length]
    reps = int(length / max(len(x), 1)) + 1
    return np.tile(x, reps)[:length]


def make_windows(x: np.ndarray, sr: int, settings: AcousticSettings) -> list[Window]:
    w, hop = settings.window_samples, settings.hop_samples
    if len(x) <= w:
        return [Window(0, 0.0, len(x) / sr, tile_pad(x, w))]
    starts = list(range(0, len(x) - w + 1, hop))
    if starts[-1] + w < len(x):
        starts.append(len(x) - w)  # cover the tail
    return [Window(i, s / sr, (s + w) / sr, x[s:s + w]) for i, s in enumerate(starts)]


# --------------------------------------------------------------------------- entry points
def load_audio_bytes(data: bytes, source_type: SourceType, config: Config, audio_id: str | None = None) -> AudioInput:
    """Validate, decode and assess audio. The source bytes are never modified."""
    samples, h = decode_wav(data, config.limits)
    mono = to_mono(samples)
    q = assess_quality(mono, h.sample_rate)
    meta = AudioMetadata(
        audio_id=audio_id or uuid.uuid4().hex[:12], source_type=source_type,
        duration_seconds=round(h.duration_s, 4), sample_rate=h.sample_rate, channels=h.channels,
        file_size=len(data), detected_format=f"WAV/{'FLOAT' if h.format_tag == _FLOAT else 'PCM'}{h.bits_per_sample}",
        clipping_ratio=q.clipping_ratio, silence_ratio=q.silence_ratio, rms_dbfs=round(q.rms_dbfs, 2),
        speech_seconds=round(q.speech_seconds, 3), quality_status=q.status, quality_notes=q.notes)
    return AudioInput(metadata=meta, samples=mono, sample_rate=h.sample_rate)


def load_audio_file(base_dir: Path, relative_name: str, source_type: SourceType, config: Config) -> AudioInput:
    """Load a WAV from inside `base_dir` only; size is checked before reading."""
    path = resolve_safe_path(base_dir, relative_name)
    if not path.is_file():
        raise AudioValidationError("Audio file not found.")
    if path.stat().st_size > config.limits.max_file_bytes:
        raise AudioValidationError("File is larger than the size limit.")
    return load_audio_bytes(path.read_bytes(), source_type, config, audio_id=path.stem[:40])


def prepare_representations(audio: AudioInput, config: Config) -> AudioInput:
    """Add model-specific copies without touching the decoded source samples.

    - 'acoustic': float32 mono at 16 kHz, no denoising (keeps spoofing artefacts).
    - 'stt_pcm16': int16 mono at 24 kHz, the format the Gradium SDK requires.
    """
    acoustic = resample(audio.samples, audio.sample_rate, config.acoustic.sample_rate)
    stt = float_to_pcm16(resample(audio.samples, audio.sample_rate, config.gradium.stt_sample_rate))
    audio.representations = {"acoustic": acoustic, "stt_pcm16": stt}
    return audio
