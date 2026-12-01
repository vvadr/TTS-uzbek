"""
02: who speaks when, by NVIDIA Nemotron 3 Diarization.

It listens to step 01's denoised recording (config.DIAR_ON_CLEAN; otherwise the original), as a 16 kHz copy because the
model needs 16 kHz. Without the music of a drama it finds more of the speech (in 002: 83% of the speech instead of 75%)
and more of the quick exchanges between two people.

What it writes for every recording, in config.DIAR_DIR:

    <name>.rttm         the speaker turns (start, duration, speaker_k), after NeMo's own clean-up
    <name>.probs.npz    probs      [speakers, frames]: the probability that each speaker talks in each frame
                        frame_sec  the length of a frame (NeMo gives 10 ms)
                        speakers   ["speaker_0", ...], in the order of the rows of probs
                        audio      "clean" or "original": what the model heard

Step 04 uses these to label the speech, and the probabilities as the diarization score of every chunk.
"""

import gc
import tempfile
import time
from pathlib import Path

import numpy as np
import soundfile as sf

from . import common


def load_model(config):
    """Nemotron, on config.DEVICE, with the streaming settings of config.DIAR_STREAMING."""
    import torch
    from nemo.collections.asr.models import SortformerEncLabelModel

    model = SortformerEncLabelModel.from_pretrained(config.DIAR_MODEL)
    model = model.eval().to(torch.device(config.DEVICE))

    for name, value in config.DIAR_STREAMING.items():
        setattr(model.sortformer_modules, name, value)
    model.sortformer_modules._check_streaming_parameters()

    return model


def source(config, path):
    """The recording Nemotron hears: ("clean", step 01's denoised wav) or ("original", the input wav)."""
    if config.DIAR_ON_CLEAN:
        return "clean", config.CLEAN_DIR / path.name
    return "original", path


def done(config, path):
    """True when the RTTM and the probabilities of this recording exist, made from the audio config asks for."""
    probs_file = config.DIAR_DIR / f"{path.stem}.probs.npz"
    rttm_file = config.DIAR_DIR / f"{path.stem}.rttm"

    if not rttm_file.exists() or not probs_file.exists():
        return False

    with np.load(probs_file) as saved:
        # Files from before "audio" was saved were made from the original.
        if "audio" in saved.files:
            heard = str(saved["audio"])
        else:
            heard = "original"

    return heard == source(config, path)[0]


def frame_seconds(model):
    """The length of one output frame: the model's output step (in 10 ms feature frames) x 10 ms."""
    factor = getattr(model, "output_subsampling_factor", None) or model.encoder.subsampling_factor
    return factor * 0.01


def diarize_one(model, path):
    """Diarizes one recording. Returns (turns [(start, end, speaker)], probs [speakers, frames], frame_sec)."""
    with tempfile.TemporaryDirectory() as folder:
        audio_16k = Path(folder) / "audio.wav"
        common.wav16(path, audio_16k)

        segments, predictions = model.diarize(audio=[str(audio_16k)], batch_size=1, include_tensor_outputs=True,
                                              verbose=False)

    # Every segment is a line "start end speaker".
    turns = []
    for line in segments[0]:
        start, end, speaker = line.split()
        turns.append((float(start), float(end), speaker))
    turns.sort()

    # The probabilities come as [frames, speakers]; we keep them as [speakers, frames].
    predicted = predictions[0].float().cpu().numpy()
    probs = predicted.reshape(-1, predicted.shape[-1]).T

    return turns, probs, frame_seconds(model)


def stats(turns, probs, frame_sec, threshold):
    """A few lines about one recording's diarization: speakers, minutes of speech and overlap, turns per speaker."""
    speakers = sorted({speaker for _, _, speaker in turns})
    talking = probs >= threshold

    speech_minutes = talking.any(0).sum() * frame_sec / 60
    overlap_minutes = (talking.sum(0) >= 2).sum() * frame_sec / 60
    lines = [f"{len(speakers)} speakers, speech {speech_minutes:.1f} min, overlap {overlap_minutes:.1f} min"]

    for speaker in speakers:
        seconds = sum(end - start for start, end, who in turns if who == speaker)
        n_turns = sum(1 for _, _, who in turns if who == speaker)
        lines.append(f"    {speaker}: {seconds / 60:5.1f} min in {n_turns} turns")

    return "\n".join(lines)


def run(config, recs):
    """
    Diarizes every recording of recs ({"001": path, ...}) that has no RTTM yet, or one made from the other audio
    (all of them with config.FORCE).
    """
    import torch

    config.DIAR_DIR.mkdir(parents=True, exist_ok=True)

    if config.DIAR_ON_CLEAN:
        missing = [path.name for path in recs.values() if not (config.CLEAN_DIR / path.name).exists()]
        assert not missing, f"no denoised recording for {missing}: run 01_denoise first (or set DIAR_ON_CLEAN = False)"

    to_do = {}
    for number, path in recs.items():
        if config.FORCE or not done(config, path):
            to_do[number] = path

    if config.DIAR_ON_CLEAN:
        heard = "clean"
    else:
        heard = "original"
    print(f"{len(recs) - len(to_do)} recordings diarized before, {len(to_do)} to go ({heard} audio)")

    if not to_do:
        return

    model = load_model(config)

    for number, path in to_do.items():
        started = time.time()

        audio, audio_path = source(config, path)
        turns, probs, frame_sec = diarize_one(model, audio_path)

        n_speakers = probs.shape[0]
        np.savez_compressed(config.DIAR_DIR / f"{path.stem}.probs.npz",
                            probs=probs.astype(np.float16),
                            frame_sec=frame_sec,
                            speakers=np.array([f"speaker_{k}" for k in range(n_speakers)]),
                            audio=audio)

        file_id = "_".join(path.stem.split())
        common.write_rttm(turns, file_id, config.DIAR_DIR / f"{path.stem}.rttm")

        duration = sf.info(str(path)).duration
        print(f"{number} {path.name}: {time.time() - started:.0f} s; {probs.shape[1]} frames of {frame_sec * 1000:.0f} ms "
              f"= {probs.shape[1] * frame_sec / 60:.1f} min (audio {duration / 60:.1f} min)")
        print("    " + stats(turns, probs, frame_sec, config.DIAR_THRESHOLD))

    # Free the GPU memory.
    del model
    gc.collect()
    torch.cuda.empty_cache()
