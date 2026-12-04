"""
Small helpers that every stage uses.

    - which recordings to process
    - reading and writing JSON and wav files
    - reading and writing metadata.json
    - the "10 ms grid": every model gives its results in its own time steps (Nemotron 10 ms, SAVA 40 ms, ...),
      so we put all of them on the same grid of 10 ms frames before comparing them.
"""

import json
import os
import subprocess
from pathlib import Path

import numpy as np
import soundfile as sf


# The common grid has 100 frames per second, so one frame = 10 ms.
FRAMES_PER_SECOND = 100

# The speaker name of speech that Nemotron gave to nobody.
# Its chunks are named <recording>_<number>_unknown.wav and their speaker is "<recording>_unknown".
UNKNOWN = "unknown"

# The diarization models by their config.py names (DIARIZER, SPEAKER_CHECKER), as texts call them.
MODEL_NAMES = {"nemotron": "Nemotron", "diarizen": "DiariZen"}


def diarizer_name(config):
    """The model that diarized the recordings in 03 (config.DIARIZER), for texts: "Nemotron" or "DiariZen"."""
    return MODEL_NAMES[config.DIARIZER]


def checker_name(config):
    """The model that checks the training chunks in 11 (config.SPEAKER_CHECKER), for texts."""
    return MODEL_NAMES[config.SPEAKER_CHECKER]


# ======================================================================================================================
# Which recordings to process
# ======================================================================================================================

def recordings(config):
    """
    The recordings to process, numbered: {"001": path, "002": path, ...}.

    They are the wav files of config.AUDIO_DIR that config.AUDIOS names (or all of them when AUDIOS is None),
    numbered in sorted order. Stops with an error when a file is missing or is not config.SAMPLE_RATE.
    """
    all_wavs = sorted(config.AUDIO_DIR.glob("*.wav"))

    # Keep only the files that config.AUDIOS names.
    if config.AUDIOS is not None:
        names_on_disk = [wav.name for wav in all_wavs]
        missing = sorted(name for name in config.AUDIOS if name not in names_on_disk)
        assert not missing, f"AUDIOS names wavs that are not in {config.AUDIO_DIR}: {missing}"

        all_wavs = [wav for wav in all_wavs if wav.name in config.AUDIOS]

    # Every file must already have the right sample rate: we never resample the audio we keep.
    wrong_rate = []
    for wav in all_wavs:
        rate = sf.info(str(wav)).samplerate
        if rate != config.SAMPLE_RATE:
            wrong_rate.append(f"{wav.name} ({rate} Hz)")

    if wrong_rate:
        raise ValueError(f"not {config.SAMPLE_RATE} Hz (download them again at {config.SAMPLE_RATE} Hz): {wrong_rate}")

    # Number them 001, 002, ...
    numbered = {}
    for number, wav in enumerate(all_wavs, start=1):
        numbered[f"{number:03d}"] = wav

    return numbered


def describe(config):
    """Prints which recordings this run uses, and returns them (see recordings())."""
    recs = recordings(config)

    print(f"run {config.RUN!r}: {config.BASE}")
    for number, path in recs.items():
        minutes = sf.info(str(path)).duration / 60
        print(f"  {number}  {path.name}  {minutes:.1f} min")

    return recs


# ======================================================================================================================
# Files
# ======================================================================================================================

def load_json(path, default=None):
    """The content of a JSON file, or `default` when the file does not exist."""
    path = Path(path)

    if not path.exists():
        return default

    return json.loads(path.read_text(encoding="utf-8"))


def save_json(path, data, indent=1, readable=False):
    """
    Writes data to a JSON file.

    It writes to a temporary file first and then renames it, so a run that is interrupted never leaves half a file.
    readable=True writes small lists and objects on one line (for metadata.json); otherwise plain JSON (the caches).
    """
    from .metadata import dumps

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    if readable:
        text = dumps(data)
    else:
        text = json.dumps(data, ensure_ascii=False, indent=indent)

    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    os.replace(temporary, path)


def read_mono(path):
    """
    Reads a wav file. Returns (samples, sample_rate); the samples are float32.
    A file with several channels is turned into one channel (their average).
    """
    samples, sample_rate = sf.read(str(path), dtype="float32", always_2d=True)
    mono = samples.mean(axis=1)
    return mono, sample_rate


def write_wav(path, samples, sample_rate, subtype="PCM_24"):
    """
    Writes a wav file (through a temporary file, like save_json).

    A sample above full scale would be clipped in a PCM file, so then the whole file is turned down a little instead.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    if len(samples) > 0:
        peak = float(np.abs(samples).max())
    else:
        peak = 0.0

    if peak > 0.999 and subtype.startswith("PCM"):
        samples = samples * (0.999 / peak)

    temporary = path.with_name(path.stem + ".tmp.wav")
    sf.write(str(temporary), samples, sample_rate, subtype=subtype)
    os.replace(temporary, path)


def wav16(source, destination):
    """Makes a 16 kHz mono copy of a wav file with ffmpeg, for a model that needs it (the copy is not kept as data)."""
    command = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-i", str(source),
        "-ar", "16000",          # 16 kHz
        "-ac", "1",              # one channel
        "-c:a", "pcm_s16le",     # 16-bit wav
        str(destination),
    ]
    subprocess.run(command, check=True)


def resample16(samples, sample_rate):
    """A 16 kHz copy of some samples, for a model. (The 48 kHz audio itself is never resampled.)"""
    import torch
    import torchaudio.functional as audio_functions

    tensor = torch.from_numpy(np.ascontiguousarray(samples))
    return audio_functions.resample(tensor, sample_rate, 16000).numpy()


# ======================================================================================================================
# metadata.json
# ======================================================================================================================

def load_metadata(config, path=None):
    """
    Reads metadata.json (of config.DATASET, or the file `path`).

    Chunks saved by older versions of the pipeline have some fields as plain lists;
    they are turned into the labelled form here (see metadata.upgrade).
    """
    from .metadata import upgrade

    if path is None:
        path = config.DATASET / "metadata.json"

    meta = load_json(path)
    assert meta is not None, f"no {path}: run 08_chunk first"

    for chunk in meta["chunks"]:
        upgrade(chunk)

    return meta


def save_metadata(config, meta, path=None):
    """
    Saves metadata.json (of config.DATASET, or the file `path`), laid out to be read by a person:
    a field guide and a summary first, every chunk in a fixed order (see scripts/metadata.py).
    """
    from .metadata import layout

    if path is None:
        path = config.DATASET / "metadata.json"

    save_json(path, layout(config, meta), readable=True)


def chunk_key(chunk):
    """
    The name a cached model result is stored under: the chunk's file and where it is in the recording.
    If 05 cuts again and a chunk keeps its name but gets other start / end times, it gets a new key,
    so the later stages process it again.
    """
    return f"{chunk['file']}@{chunk['start']:.3f}-{chunk['end']:.3f}"


def geometric_mean(values, floor=0.01):
    """
    The geometric mean of some scores, rounded to 3 decimals (None values are skipped).
    Each value counts as at least `floor`, so one score of 0 makes the mean small but not 0.
    """
    kept = []
    for value in values:
        if value is not None:
            kept.append(max(float(value), floor))

    if not kept:
        return None

    return round(float(np.exp(np.mean(np.log(kept)))), 3)


# ======================================================================================================================
# The 10 ms grid
# ======================================================================================================================

def to_grid(curve, frame_sec, n_frames):
    """
    Puts a model's curve on the 10 ms grid.

    curve: the model's values, one per frame of `frame_sec` seconds (a 1-D array, or 2-D: one row per speaker).
    Returns n_frames values: each 10 ms frame takes the value of the model frame that its middle falls in.
    """
    curve = np.asarray(curve, dtype=np.float32)

    # An empty curve: zeros.
    if curve.shape[-1] == 0:
        return np.zeros(curve.shape[:-1] + (n_frames,), np.float32)

    # The middle of grid frame i is at (i + 0.5) / 100 seconds; that time is in model frame (time / frame_sec).
    middle_seconds = (np.arange(n_frames) + 0.5) / FRAMES_PER_SECOND
    model_frame = (middle_seconds / frame_sec).astype(int)

    # Never past the model's last frame.
    model_frame = np.minimum(model_frame, curve.shape[-1] - 1)

    return curve[..., model_frame]


def runs(mask):
    """
    Every run of True in a list of True / False values, as [(start, end), ...] with `end` not included.
    Example: [False, True, True, False, True] -> [(1, 3), (4, 5)]
    """
    values = np.asarray(mask, dtype=np.int8)

    # Put a 0 before and after, then look where the value goes up (a run starts) and down (a run ends).
    padded = np.concatenate([[0], values, [0]])
    steps = np.diff(padded)

    starts = np.flatnonzero(steps == 1).tolist()
    ends = np.flatnonzero(steps == -1).tolist()

    return list(zip(starts, ends))


def read_rttm(path):
    """
    Reads an RTTM file (the diarization's list of speaker turns).
    Returns [(start_seconds, end_seconds, speaker), ...] sorted by start.
    """
    turns = []

    for line in Path(path).read_text().splitlines():
        parts = line.split()

        # A turn line looks like: SPEAKER <file> 1 <start> <duration> <NA> <NA> <speaker> <NA> <NA>
        # <file> is the recording's name, and a name can hold spaces ("ICHKARIDA 1 QISM O'ZBEK TILIDA"), so the
        # numbers are counted from the END of the line, where the 7 fields after the name always are
        # (fixed 2026-12-04: counted from the start, a name with spaces put "QISM" where the start time should be).
        if len(parts) >= 10 and parts[0] == "SPEAKER":
            start = float(parts[-7])
            duration = float(parts[-6])
            speaker = parts[-3]
            turns.append((start, start + duration, speaker))

    return sorted(turns)


def write_rttm(turns, file_id, path):
    """Writes speaker turns [(start_seconds, end_seconds, speaker), ...] as an RTTM file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    lines = []
    for start, end, speaker in turns:
        lines.append(f"SPEAKER {file_id} 1 {start:.3f} {end - start:.3f} <NA> <NA> {speaker} <NA> <NA>\n")

    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text("".join(lines))
    os.replace(temporary, path)
