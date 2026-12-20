import struct

import numpy as np
import pytest

from src.audio import (AudioValidationError, assess_quality, decode_wav, load_audio_bytes, load_audio_file,
                       make_windows, prepare_representations, tile_pad)
from src.config import Config, Limits
from src.contracts import QualityStatus, SourceType
from src.security import GatewayError
from tests.conftest import raw_wav, speechlike, wav_bytes


def test_valid_wav_loads(config):
    audio = load_audio_bytes(wav_bytes(speechlike(3.0)), SourceType.DEMO_CACHED, config)
    m = audio.metadata
    assert m.sample_rate == 16_000 and m.channels == 1
    assert m.duration_seconds == pytest.approx(3.0, abs=1e-3)
    assert m.detected_format == "WAV/PCM16"
    assert m.quality_status in (QualityStatus.GOOD, QualityStatus.FAIR)


@pytest.mark.parametrize("bits", [8, 16, 24, 32])
def test_pcm_bit_depths_decode_to_same_signal(bits, config):
    x = speechlike(1.0)
    if bits == 8:
        payload = (np.round(x * 127) + 128).astype(np.uint8).tobytes()
    elif bits == 16:
        payload = (x * 32767).astype("<i2").tobytes()
    elif bits == 24:
        v = (x * 8388607).astype(np.int32)
        payload = b"".join(struct.pack("<i", int(s))[:3] for s in v)
    else:
        payload = (x.astype(np.float64) * 2147483647).astype("<i4").tobytes()
    out, h = decode_wav(raw_wav(payload, bits=bits), config.limits)
    assert h.bits_per_sample == bits
    assert np.max(np.abs(out[:, 0] - x)) < 0.02


def test_float_wav_and_stereo(config):
    x = speechlike(1.0)
    stereo = np.stack([x, x], axis=1).astype("<f4").tobytes()
    audio = load_audio_bytes(raw_wav(stereo, tag=3, channels=2, bits=32), SourceType.DEMO_CACHED, config)
    assert audio.metadata.channels == 2 and audio.samples.ndim == 1
    assert np.allclose(audio.samples, x, atol=1e-6)


def test_float_nan_rejected(config):
    x = np.full(16_000, np.nan, dtype="<f4").tobytes()
    with pytest.raises(AudioValidationError, match="NaN"):
        decode_wav(raw_wav(x, tag=3, bits=32), config.limits)


@pytest.mark.parametrize("blob,reason", [
    (b"ID3\x03" + b"\x00" * 100, "signature"),
    (b"OggS" + b"\x00" * 100, "signature"),
    (b"RIFF\x00\x00\x00\x00AVI " + b"\x00" * 100, "signature"),
    (b"short", "too small"),
])
def test_non_wav_rejected(blob, reason, config):
    with pytest.raises(AudioValidationError, match=reason):
        load_audio_bytes(blob, SourceType.CUSTOM, config)


def test_truncated_wav_rejected(config):
    good = wav_bytes(speechlike(2.0))
    with pytest.raises(AudioValidationError, match="Truncated"):
        load_audio_bytes(good[: len(good) // 2], SourceType.CUSTOM, config)


def test_streaming_wav_size_marker_accepted(config):
    # Gradium TTS returns RIFF and data sizes of 0xFFFFFFFF (streaming); data runs to EOF.
    x = speechlike(2.0)
    payload = (x * 32767).astype("<i2").tobytes()
    blob = bytearray(raw_wav(payload, data_size=0xFFFFFFFF))
    blob[4:8] = struct.pack("<I", 0xFFFFFFFF)
    out, h = decode_wav(bytes(blob), config.limits)
    assert h.frames == len(x) and h.duration_s == pytest.approx(2.0)
    # the marker does not bypass limits
    with pytest.raises(AudioValidationError, match="duration limit"):
        decode_wav(bytes(blob), Limits(max_duration_s=1.0))


def test_compressed_encoding_rejected(config):
    with pytest.raises(AudioValidationError, match="unsupported"):
        decode_wav(raw_wav(b"\x00" * 32000, tag=0x55), config.limits)   # MP3-in-WAV tag


def test_inconsistent_block_align_rejected(config):
    with pytest.raises(AudioValidationError, match="alignment"):
        decode_wav(raw_wav(b"\x00" * 32000, block_align=4), config.limits)


def test_missing_data_chunk_rejected(config):
    fmt = b"fmt " + struct.pack("<IHHIIHH", 16, 1, 1, 16000, 32000, 2, 16)
    blob = b"RIFF" + struct.pack("<I", 4 + len(fmt) + 30) + b"WAVE" + fmt + b"LIST" + struct.pack("<I", 22) + b"\x00" * 22
    with pytest.raises(AudioValidationError, match="data chunk missing"):
        decode_wav(blob, config.limits)


def test_oversized_file_rejected():
    cfg = Config(limits=Limits(max_file_bytes=10_000))
    with pytest.raises(AudioValidationError, match="size limit"):
        load_audio_bytes(wav_bytes(speechlike(1.0)), SourceType.CUSTOM, cfg)


def test_too_long_rejected_before_decoding():
    cfg = Config(limits=Limits(max_duration_s=2.0))
    with pytest.raises(AudioValidationError, match="duration limit"):
        load_audio_bytes(wav_bytes(speechlike(3.0)), SourceType.CUSTOM, cfg)


def test_declared_huge_duration_rejected_without_allocation(config):
    # header claims 1 hour but file is tiny -> truncated, never decoded
    with pytest.raises(AudioValidationError):
        decode_wav(raw_wav(b"\x00" * 1000, data_size=16_000 * 2 * 3600), config.limits)


def test_too_short_rejected(config):
    with pytest.raises(AudioValidationError, match="too short"):
        load_audio_bytes(wav_bytes(speechlike(0.2)), SourceType.CUSTOM, config)


@pytest.mark.parametrize("sr", [4000, 96000])
def test_sample_rate_limits(sr, config):
    with pytest.raises(AudioValidationError, match="sample rate"):
        decode_wav(raw_wav(b"\x00" * sr * 2, sr=sr), config.limits)


def test_too_many_channels_rejected(config):
    with pytest.raises(AudioValidationError, match="channel"):
        decode_wav(raw_wav(b"\x00" * 6 * 16000, channels=3), config.limits)


def test_silent_audio_unusable(config):
    audio = load_audio_bytes(wav_bytes(np.zeros(32_000, dtype=np.float32)), SourceType.CUSTOM, config)
    assert audio.metadata.quality_status is QualityStatus.UNUSABLE
    assert audio.metadata.silence_ratio == 1.0


def test_clipped_audio_poor():
    x = np.clip(speechlike(3.0, level=1.0) * 4, -1, 1)
    assert assess_quality(x, 16_000).status is QualityStatus.POOR


def test_noisy_audio_degrades():
    clean = assess_quality(speechlike(3.0), 16_000)
    noisy = assess_quality(speechlike(3.0, noise=0.15), 16_000)
    assert noisy.snr_estimate_db < clean.snr_estimate_db
    assert noisy.status in (QualityStatus.POOR, QualityStatus.FAIR)


def test_quiet_audio_poor():
    q = assess_quality(speechlike(3.0, level=0.02), 16_000)
    assert q.status is QualityStatus.POOR and any("low recording level" in n for n in q.notes)
    assert assess_quality(speechlike(3.0, level=0.003), 16_000).status is QualityStatus.UNUSABLE


def test_representations_do_not_modify_source():
    cfg = Config()
    src = wav_bytes(speechlike(2.0, sr=48_000), sr=48_000)
    before = bytes(src)
    audio = load_audio_bytes(src, SourceType.DEMO_CACHED, cfg)
    original = audio.samples.copy()
    prepare_representations(audio, cfg)
    assert src == before and np.array_equal(audio.samples, original)
    assert len(audio.representations["acoustic"]) == 32_000
    stt = audio.representations["stt_pcm16"]
    assert stt.dtype == np.int16 and len(stt) == 48_000


def test_windows_cover_audio_with_timestamps():
    cfg = Config()
    x = speechlike(10.0)
    wins = make_windows(x, 16_000, cfg.acoustic)
    assert all(len(w.samples) == 64_600 for w in wins)
    assert wins[0].start_s == 0.0 and wins[-1].end_s == pytest.approx(10.0)
    short = make_windows(speechlike(1.0), 16_000, cfg.acoustic)
    assert len(short) == 1 and len(short[0].samples) == 64_600


def test_tile_pad_matches_aasist_rule():
    x = np.arange(5, dtype=np.float32)
    assert tile_pad(x, 12).tolist() == [0, 1, 2, 3, 4, 0, 1, 2, 3, 4, 0, 1]
    assert tile_pad(np.arange(20.0), 12).tolist() == list(range(12))


def test_load_audio_file_rejects_traversal(tmp_path, config):
    (tmp_path / "ok.wav").write_bytes(wav_bytes(speechlike(1.0)))
    assert load_audio_file(tmp_path, "ok.wav", SourceType.DEMO_CACHED, config).metadata.audio_id == "ok"
    for bad in ["../secret.wav", "..\\x.wav", "C:/Windows/win.ini", "/etc/passwd", "a/../../b.wav"]:
        with pytest.raises(GatewayError):
            load_audio_file(tmp_path, bad, SourceType.CUSTOM, config)
