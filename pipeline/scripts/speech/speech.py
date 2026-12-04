"""
09 (the last stage): where someone speaks, by Inworld SAVA, on the denoised recording (a 16 kHz copy, because the model needs it).

What it writes for every recording: config.SPEECH_DIR/<name>.npz with
    speech      the probability of speech in every 40 ms frame (music, laughs, coughs and typing count as not speech)
    turn        the probability that the speaker's turn has ended, in every frame
    frame_sec   0.04

Until 2026-12-02 chunking cut at the pauses of these curves. Since then this is the last stage (08), and
chunking (07) cuts at DiariZen's turns instead.
"""

import time

import numpy as np

from .. import common
from . import config as speech_config      # this step's settings (speech/config.py)


def load_model(config):
    from inworld import sava

    return sava.load(speech_config.SAVA_MODEL, device=config.DEVICE)


def run(config, recs):
    """SAVA's curves of every recording of recs that has none yet (all of them with config.FORCE). Needs step 01."""
    from inworld import sava

    config.SPEECH_DIR.mkdir(parents=True, exist_ok=True)

    missing = [path.name for path in recs.values() if not (config.CLEAN_DIR / path.name).exists()]
    assert not missing, f"no denoised recording for {missing}: run 01_denoise first"

    to_do = {}
    for number, path in recs.items():
        if config.FORCE or not (config.SPEECH_DIR / f"{path.stem}.npz").exists():
            to_do[number] = path

    print(f"{len(recs) - len(to_do)} recordings done before, {len(to_do)} to go")

    if not to_do:
        return

    model = load_model(config)

    for number, path in to_do.items():
        clean, sample_rate = common.read_mono(config.CLEAN_DIR / path.name)
        started = time.time()

        curves = sava.run(model, sava.audio.to_model_rate(clean, sample_rate))

        np.savez_compressed(config.SPEECH_DIR / f"{path.stem}.npz",
                            speech=curves.speech.astype(np.float16),
                            turn=curves.turn.astype(np.float16),
                            frame_sec=sava.FRAME_SECONDS)

        # A short report.
        is_speech = curves.speech >= speech_config.SPEECH_THRESHOLD
        if is_speech.any():
            mean_where_speech = float(curves.speech[is_speech].mean())
        else:
            mean_where_speech = 0.0

        speech_minutes = is_speech.sum() * sava.FRAME_SECONDS / 60
        total_minutes = len(is_speech) * sava.FRAME_SECONDS / 60
        print(f"{number} {path.name}: {time.time() - started:.0f} s; speech {speech_minutes:.1f} of {total_minutes:.1f} "
              f"min; mean P(speech) where speech {mean_where_speech:.3f}")
