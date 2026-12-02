"""03: where someone speaks, by Inworld SAVA, on the denoised recording (a 16 kHz copy, as the model needs).

Per recording: C.SPEECH_DIR/<name>.npz with
  speech     P(speech) of every 40 ms frame (music, laughs, coughs and typing count as not speech)
  turn       P(the speaker's turn has ended) at every frame
  frame_sec  0.04
04 cuts the chunks at the pauses of these curves and scores every chunk with them.
"""
import time

import numpy as np

from . import common


def load_model(C):
    from inworld import sava
    return sava.load(C.SAVA_MODEL, device=C.DEVICE)


def run(C, recs):
    """SAVA curves of every recording of recs that has none yet (all of them with C.FORCE). Needs 02's clean wavs."""
    from inworld import sava
    C.SPEECH_DIR.mkdir(parents=True, exist_ok=True)
    missing = [p.name for p in recs.values() if not (C.CLEAN_DIR / p.name).exists()]
    assert not missing, f"no denoised recording for {missing}: run 01_denoise first"
    todo = {num: p for num, p in recs.items() if C.FORCE or not (C.SPEECH_DIR / f"{p.stem}.npz").exists()}
    print(f"{len(recs) - len(todo)} recordings done before, {len(todo)} to go")
    if not todo:
        return
    model = load_model(C)
    for num, path in todo.items():
        x, sr = common.read_mono(C.CLEAN_DIR / path.name)
        t0 = time.time()
        curves = sava.run(model, sava.audio.to_model_rate(x, sr))
        np.savez_compressed(C.SPEECH_DIR / f"{path.stem}.npz", speech=curves.speech.astype(np.float16),
                            turn=curves.turn.astype(np.float16), frame_sec=sava.FRAME_SECONDS)
        sp = curves.speech >= C.SPEECH_THRESHOLD
        mean_sp = float(curves.speech[sp].mean()) if sp.any() else 0.0
        print(f"{num} {path.name}: {time.time() - t0:.0f} s; speech {sp.sum() * sava.FRAME_SECONDS / 60:.1f} of "
              f"{len(sp) * sava.FRAME_SECONDS / 60:.1f} min; mean P(speech) where speech {mean_sp:.3f}")
