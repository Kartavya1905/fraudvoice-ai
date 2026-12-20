"""Extract a small, speaker-split LibriSpeech test-clean subset from a PARTIAL
archive (first 60 MB of the official openslr tarball, fetched with an HTTP
range request).

Safety: streams the tar, accepts only member names matching the LibriSpeech
layout (no absolute paths, no '..', regular files only), caps each member and
the total, and never runs anything from the archive. The truncated tail is
expected and handled.

Usage: python -I scripts/prepare_librispeech.py <partial.tar.gz> <out_dir>
"""
from __future__ import annotations

import csv
import hashlib
import io
import re
import sys
import tarfile
import zlib
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402  (dev-time FLAC decoding only)

from src.audio import encode_wav_pcm16, resample  # noqa: E402

FLAC = re.compile(r"^LibriSpeech/test-clean/(\d+)/(\d+)/(\1-\2-\d{4})\.flac$")
TRANS = re.compile(r"^LibriSpeech/test-clean/(\d+)/(\d+)/\1-\2\.trans\.txt$")
MAX_MEMBER = 8 * 1024 * 1024
MAX_TOTAL = 150 * 1024 * 1024
PER_SPEAKER = 5
MIN_S, MAX_S = 3.0, 15.0
MIN_CHARS, MAX_CHARS = 60, 220


def main(archive: Path, out_dir: Path) -> int:
    audio: dict[str, tuple[str, bytes]] = {}
    transcripts: dict[str, str] = {}
    total = 0
    truncated = False
    try:
        with tarfile.open(archive, mode="r|gz") as tar:
            for m in tar:
                name = m.name
                if not m.isfile() or m.size > MAX_MEMBER:
                    continue
                fm, tm = FLAC.match(name), TRANS.match(name)
                if not (fm or tm):
                    continue
                total += m.size
                if total > MAX_TOTAL:
                    break
                fh = tar.extractfile(m)
                if fh is None:
                    continue
                data = fh.read()
                if len(data) != m.size:
                    truncated = True
                    break
                if fm:
                    audio[fm.group(3)] = (fm.group(1), data)
                else:
                    for line in data.decode("utf-8").splitlines():
                        uid, _, text = line.partition(" ")
                        transcripts[uid] = text.strip()
    except (EOFError, tarfile.ReadError, zlib.error, OSError):
        truncated = True

    by_speaker: dict[str, list[tuple[str, np.ndarray, float, str]]] = defaultdict(list)
    for uid in sorted(audio):
        spk, blob = audio[uid]
        text = transcripts.get(uid)
        if not text or not MIN_CHARS <= len(text) <= MAX_CHARS or len(by_speaker[spk]) >= PER_SPEAKER:
            continue
        x, sr = sf.read(io.BytesIO(blob), dtype="float32")
        dur = len(x) / sr
        if not MIN_S <= dur <= MAX_S:
            continue
        by_speaker[spk].append((uid, resample(x, sr, 16_000), dur, text))

    speakers = sorted(s for s, v in by_speaker.items() if v)
    split = {s: ("dev" if i % 2 == 0 else "test") for i, s in enumerate(speakers)}
    wav_dir = out_dir / "wav"
    wav_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for spk in speakers:
        for uid, x16, dur, text in by_speaker[spk]:
            wav = encode_wav_pcm16(x16, 16_000)
            (wav_dir / f"{uid}.wav").write_bytes(wav)
            rows.append({"utt_id": uid, "speaker": spk, "split": split[spk], "label": "bonafide",
                         "duration_s": round(dur, 3), "transcript": text,
                         "wav_sha256": hashlib.sha256(wav).hexdigest()})
    with open(out_dir / "librispeech_subset.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"archive truncated as expected: {truncated}; flac seen: {len(audio)}; transcripts: {len(transcripts)}")
    print(f"selected {len(rows)} utterances from {len(speakers)} speakers; "
          f"dev speakers {[s for s in speakers if split[s]=='dev']}, test speakers {[s for s in speakers if split[s]=='test']}")
    return 0


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1]), Path(sys.argv[2])))
