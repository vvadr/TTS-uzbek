"""01: the voice of every whole recording, by the Inworld Voice Isolator (offline checkpoint, 48 kHz in and out).

Per recording: C.CLEAN_DIR/<name>.wav, float32, the same length and rate as the original. 02 diarizes it and the chunks of
04 are cut from it. What the isolator removed (original - clean) is not stored: 04 measures it per chunk (the denoise score).
"""
import time

import numpy as np

from . import common


def load_model(C):
    from inworld import voice_isolation
    return voice_isolation.VoiceIsolator(C.ISOLATOR_MODEL, device=C.DEVICE, precision=C.ISOLATOR_PRECISION)


def voice_share(x, v):
    """Share of the original's energy that the isolator kept as voice: clean / (clean + removed)."""
    kept, removed = float(np.sum(v.astype(np.float64) ** 2)), float(np.sum((x - v).astype(np.float64) ** 2))
    return kept / max(kept + removed, 1e-12)


def run(C, recs):
    """Isolates the voice of every recording of recs that has no clean wav yet (all of them with C.FORCE)."""
    C.CLEAN_DIR.mkdir(parents=True, exist_ok=True)
    todo = {num: p for num, p in recs.items() if C.FORCE or not (C.CLEAN_DIR / p.name).exists()}
    print(f"{len(recs) - len(todo)} recordings denoised before, {len(todo)} to go")
    if not todo:
        return
    isolator = load_model(C)
    print(f"Voice Isolator on {isolator.device}, precision {isolator.precision}, {isolator.sample_rate} Hz")
    assert isolator.sample_rate == C.SAMPLE_RATE, "the isolator works at another rate than the recordings"
    for num, path in todo.items():
        x, sr = common.read_mono(path)
        t0 = time.time()
        v = np.asarray(isolator.isolate(x, sr, chunk_seconds=C.ISOLATOR_CHUNK_SEC,
                                        overlap_seconds=C.ISOLATOR_OVERLAP_SEC), dtype=np.float32)
        assert len(v) == len(x), (path.name, len(v), len(x))
        common.write_wav(C.CLEAN_DIR / path.name, v, sr, subtype="FLOAT")
        took = time.time() - t0
        print(f"{num} {path.name}: {len(x) / sr / 60:.1f} min in {took:.0f} s ({len(x) / sr / max(took, 1e-9):.0f}x real time); "
              f"voice share of the energy {voice_share(x, v):.3f}")
