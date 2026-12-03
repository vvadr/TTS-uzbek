"""
01: the voice of every whole recording, by the Inworld Voice Isolator (offline checkpoint, 48 kHz in and out).

What it writes for every recording: config.CLEAN_DIR/<name>.wav, float32, the same length and sample rate as the
original. Step 02 diarizes it, and the chunks of step 07 are cut from it.

What the isolator removed (original - clean) is not saved: step 07 measures it per chunk (the denoise score).
"""

import time

import numpy as np

from .. import common
from . import config as denoise_config      # this step's settings (denoise/config.py)


def load_model(config):
    from inworld import voice_isolation

    return voice_isolation.VoiceIsolator(denoise_config.ISOLATOR_MODEL, device=config.DEVICE,
                                         precision=denoise_config.ISOLATOR_PRECISION,
                                         offline_passes=denoise_config.ISOLATOR_PASSES)


def voice_share(original, clean):
    """The share of the original's energy that the isolator kept as voice: clean / (clean + removed)."""
    kept = float(np.sum(clean.astype(np.float64) ** 2))
    removed = float(np.sum((original - clean).astype(np.float64) ** 2))
    return kept / max(kept + removed, 1e-12)


def run(config, recs):
    """Isolates the voice of every recording of recs that has no clean wav yet (all of them with config.FORCE)."""
    config.CLEAN_DIR.mkdir(parents=True, exist_ok=True)

    to_do = {}
    for number, path in recs.items():
        if config.FORCE or not (config.CLEAN_DIR / path.name).exists():
            to_do[number] = path

    print(f"{len(recs) - len(to_do)} recordings denoised before, {len(to_do)} to go")

    if not to_do:
        return

    isolator = load_model(config)
    print(f"Voice Isolator on {isolator.device}, precision {isolator.precision}, {isolator.sample_rate} Hz")
    assert isolator.sample_rate == config.SAMPLE_RATE, "the isolator works at another rate than the recordings"

    for number, path in to_do.items():
        original, sample_rate = common.read_mono(path)
        started = time.time()

        clean = isolator.isolate(original, sample_rate, chunk_seconds=denoise_config.ISOLATOR_CHUNK_SEC,
                                 overlap_seconds=denoise_config.ISOLATOR_OVERLAP_SEC)
        clean = np.asarray(clean, dtype=np.float32)
        assert len(clean) == len(original), (path.name, len(clean), len(original))

        common.write_wav(config.CLEAN_DIR / path.name, clean, sample_rate, subtype="FLOAT")

        seconds_taken = time.time() - started
        audio_seconds = len(original) / sample_rate
        print(f"{number} {path.name}: {audio_seconds / 60:.1f} min in {seconds_taken:.0f} s "
              f"({audio_seconds / max(seconds_taken, 1e-9):.0f}x real time); "
              f"voice share of the energy {voice_share(original, clean):.3f}")
