"""02: who speaks when, by Nemotron 3 Diarization, on 01's denoised recording (C.DIAR_ON_CLEAN; else the original),
as a 16 kHz copy, as the model needs. Without the music of a drama it finds more of the speech (002: 83% of SAVA's
speech instead of 75%) and more of the quick exchanges between two people.

Per recording, in C.DIAR_DIR:
  <name>.rttm        the speaker turns (start, duration, speaker_k), after NeMo's own post-processing
  <name>.probs.npz   probs [speakers, frames]: the model's probability that each speaker talks in each frame,
                     frame_sec (as NeMo returns them: 10 ms), speakers ["speaker_0", ...] in the order of the rows,
                     audio ("clean" or "original": what the model heard)
04 labels the speech with them and uses the probabilities as the diarization score of every chunk.
"""
import gc
import tempfile
import time
from pathlib import Path

import numpy as np
import soundfile as sf

from . import common


def load_model(C):
    import torch
    from nemo.collections.asr.models import SortformerEncLabelModel
    model = SortformerEncLabelModel.from_pretrained(C.DIAR_MODEL).eval().to(torch.device(C.DEVICE))
    for k, v in C.DIAR_STREAMING.items():
        setattr(model.sortformer_modules, k, v)
    model.sortformer_modules._check_streaming_parameters()
    return model


def source(C, path):
    """The recording Nemotron hears: ("clean", 01's denoised wav) or ("original", path)."""
    return ("clean", C.CLEAN_DIR / path.name) if C.DIAR_ON_CLEAN else ("original", path)


def done(C, path):
    """True when the RTTM and probabilities of path exist and come from the audio C asks for."""
    z = C.DIAR_DIR / f"{path.stem}.probs.npz"
    if not (C.DIAR_DIR / f"{path.stem}.rttm").exists() or not z.exists():
        return False
    with np.load(z) as d:
        return (str(d["audio"]) if "audio" in d.files else "original") == source(C, path)[0]


def frame_seconds(model):
    """Length of one output frame: the model's output subsampling (in 10 ms feature frames) x 10 ms."""
    factor = getattr(model, "output_subsampling_factor", None) or model.encoder.subsampling_factor
    return factor * 0.01


def diarize_one(model, path):
    """(turns [(start, end, speaker)], probs [speakers, frames], frame_sec) of one recording."""
    with tempfile.TemporaryDirectory() as tmp:
        x16 = Path(tmp) / "audio.wav"
        common.wav16(path, x16)
        segments, preds = model.diarize(audio=[str(x16)], batch_size=1, include_tensor_outputs=True, verbose=False)
    turns = sorted((float(s), float(e), spk) for s, e, spk in (line.split() for line in segments[0]))
    p = preds[0].float().cpu().numpy()
    probs = p.reshape(-1, p.shape[-1]).T                    # [speakers, frames]
    return turns, probs, frame_seconds(model)


def stats(turns, probs, frame_sec, threshold):
    speakers = sorted({k for *_, k in turns})
    active = probs >= threshold
    lines = [f"{len(speakers)} speakers, speech {active.any(0).sum() * frame_sec / 60:.1f} min, "
             f"overlap {(active.sum(0) >= 2).sum() * frame_sec / 60:.1f} min"]
    for spk in speakers:
        sec = sum(e - s for s, e, k in turns if k == spk)
        lines.append(f"    {spk}: {sec / 60:5.1f} min in {sum(k == spk for *_, k in turns)} turns")
    return "\n".join(lines)


def run(C, recs):
    """Diarizes every recording of recs ({"001": path}) that has no RTTM yet, or one made from the other audio
    (all of them with C.FORCE)."""
    import torch
    C.DIAR_DIR.mkdir(parents=True, exist_ok=True)
    missing = [p.name for p in recs.values() if C.DIAR_ON_CLEAN and not (C.CLEAN_DIR / p.name).exists()]
    assert not missing, f"no denoised recording for {missing}: run 01_denoise first (or set DIAR_ON_CLEAN = False)"
    todo = {num: p for num, p in recs.items() if C.FORCE or not done(C, p)}
    print(f"{len(recs) - len(todo)} recordings diarized before, {len(todo)} to go "
          f"({'clean' if C.DIAR_ON_CLEAN else 'original'} audio)")
    if not todo:
        return
    model = load_model(C)
    for num, path in todo.items():
        t0 = time.time()
        audio, src = source(C, path)
        turns, probs, frame_sec = diarize_one(model, src)
        duration = sf.info(str(path)).duration
        n_spk = probs.shape[0]
        np.savez_compressed(C.DIAR_DIR / f"{path.stem}.probs.npz", probs=probs.astype(np.float16),
                            frame_sec=frame_sec, speakers=np.array([f"speaker_{k}" for k in range(n_spk)]),
                            audio=audio)
        common.write_rttm(turns, "_".join(path.stem.split()), C.DIAR_DIR / f"{path.stem}.rttm")
        print(f"{num} {path.name}: {time.time() - t0:.0f} s; {probs.shape[1]} frames of {frame_sec * 1000:.0f} ms "
              f"= {probs.shape[1] * frame_sec / 60:.1f} min (audio {duration / 60:.1f} min)")
        print("    " + stats(turns, probs, frame_sec, C.DIAR_THRESHOLD))
    del model
    gc.collect()
    torch.cuda.empty_cache()
