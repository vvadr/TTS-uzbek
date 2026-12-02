"""Helpers every stage uses: input recordings, JSON and wav files, metadata, the 10 ms grid."""
import json
import os
import subprocess
from pathlib import Path

import numpy as np
import soundfile as sf

RES = 100  # frames per second of the common grid (10 ms) the stages line their curves up on
UNKNOWN = "unknown"  # speaker name of speech Nemotron gave to nobody (04): chunks <num>_<i>_unknown.wav, speaker <num>_unknown


# ------------------------------------------------------------------------------------------------- inputs
def recordings(C):
    """{"001": path, ...}: the wavs of C.AUDIO_DIR that C.AUDIOS picks, numbered in sorted order.
    Stops when one is missing or is not C.SAMPLE_RATE (nothing is resampled, so it would not be real 48 kHz)."""
    wavs = sorted(C.AUDIO_DIR.glob("*.wav"))
    if C.AUDIOS is not None:
        missing = sorted(set(C.AUDIOS) - {p.name for p in wavs})
        assert not missing, f"AUDIOS names wavs that are not in {C.AUDIO_DIR}: {missing}"
        wavs = [p for p in wavs if p.name in C.AUDIOS]
    bad = [f"{p.name} ({sf.info(str(p)).samplerate} Hz)" for p in wavs if sf.info(str(p)).samplerate != C.SAMPLE_RATE]
    if bad:
        raise ValueError(f"not {C.SAMPLE_RATE} Hz (download them again at {C.SAMPLE_RATE} Hz): {bad}")
    return {f"{i:03d}": p for i, p in enumerate(wavs, 1)}


def describe(C):
    recs = recordings(C)
    print(f"run {C.RUN!r}: {C.BASE}")
    for num, p in recs.items():
        print(f"  {num}  {p.name}  {sf.info(str(p)).duration / 60:.1f} min")
    return recs


# ------------------------------------------------------------------------------------------------- files
def load_json(path, default=None):
    path = Path(path)
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else default


def save_json(path, obj, indent=1, readable=False):
    """Writes atomically: an interrupted run never leaves half a file. readable: small lists and objects on one line
    (metadata.json), else plain JSON (the caches)."""
    from .metadata import dumps
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(dumps(obj) if readable else json.dumps(obj, ensure_ascii=False, indent=indent), encoding="utf-8")
    os.replace(tmp, path)


def read_mono(path):
    """(samples as float32, sample rate); several channels are averaged."""
    x, sr = sf.read(str(path), dtype="float32", always_2d=True)
    return x.mean(axis=1), sr


def write_wav(path, x, sr, subtype="PCM_24"):
    """Writes atomically; a peak above full scale is scaled down rather than clipped."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    peak = float(np.abs(x).max()) if len(x) else 0.0
    if peak > 0.999 and subtype.startswith("PCM"):
        x = x * (0.999 / peak)
    tmp = path.with_name(path.stem + ".tmp.wav")
    sf.write(str(tmp), x, sr, subtype=subtype)
    os.replace(tmp, path)


def wav16(src, dst):
    """A 16 kHz mono copy of src for a model that needs it (the copy is never kept as data)."""
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(src), "-ar", "16000", "-ac", "1",
                    "-c:a", "pcm_s16le", str(dst)], check=True)


def resample16(x, sr):
    """A 16 kHz copy of samples x, for a model (the 48 kHz audio itself is never resampled)."""
    import torch
    import torchaudio.functional as AF
    return AF.resample(torch.from_numpy(np.ascontiguousarray(x)), sr, 16000).numpy()


# ------------------------------------------------------------------------------------------------- metadata
def load_metadata(C, path=None):
    """metadata.json of the dataset (or path), with the lists of older runs as labelled fields."""
    from .metadata import upgrade
    path = path or C.DATASET / "metadata.json"
    meta = load_json(path)
    assert meta is not None, f"no {path}: run 04_chunk first"
    for c in meta["chunks"]:
        upgrade(c)
    return meta


def save_metadata(C, meta, path=None):
    """Saves metadata.json in reading order, with its field guide and summary (tts_data/metadata.py)."""
    from .metadata import layout
    save_json(path or C.DATASET / "metadata.json", layout(C, meta), readable=True)


def chunk_key(c):
    """What a cached model result belongs to: the chunk's file and its place in the recording.
    If 04 cuts again, a chunk with the same name but other bounds is processed again."""
    return f"{c['file']}@{c['start']:.3f}-{c['end']:.3f}"


def geometric_mean(values, floor=0.01):
    vals = [max(float(v), floor) for v in values if v is not None]
    return round(float(np.exp(np.mean(np.log(vals)))), 3) if vals else None


# ------------------------------------------------------------------------------------------------- the 10 ms grid
def to_grid(curve, frame_sec, n):
    """A curve of frames frame_sec long ([frames] or [rows, frames]) as n values on the 10 ms grid: each grid frame
    takes the value of the frame its middle falls in."""
    curve = np.asarray(curve, dtype=np.float32)
    if curve.shape[-1] == 0:
        return np.zeros(curve.shape[:-1] + (n,), np.float32)
    idx = np.minimum(((np.arange(n) + 0.5) / RES / frame_sec).astype(int), curve.shape[-1] - 1)
    return curve[..., idx]


def runs(mask):
    """[(start, end), ...]: every run of True in a 1-D boolean array (end exclusive)."""
    d = np.diff(np.r_[0, np.asarray(mask, dtype=np.int8), 0])
    return list(zip(np.flatnonzero(d == 1).tolist(), np.flatnonzero(d == -1).tolist()))


def read_rttm(path):
    """[(start, end, speaker), ...] sorted by start."""
    out = []
    for line in Path(path).read_text().splitlines():
        p = line.split()
        if len(p) >= 8 and p[0] == "SPEAKER":
            s = float(p[3])
            out.append((s, s + float(p[4]), p[7]))
    return sorted(out)


def write_rttm(turns, file_id, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text("".join(f"SPEAKER {file_id} 1 {s:.3f} {e - s:.3f} <NA> <NA> {spk} <NA> <NA>\n"
                           for s, e, spk in turns))
    os.replace(tmp, path)
