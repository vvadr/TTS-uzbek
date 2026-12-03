"""
02: who speaks when, by DiariZen (BUT-FIT), on 01's denoised recordings.

What it writes for every recording: config.DIAR_DIR/<name>.rttm, one line per speaker turn:
    SPEAKER <name> 1 <start seconds> <duration seconds> <NA> <NA> speaker_<k> <NA> <NA>
The speakers are numbered by how much they talk: speaker_0 the most, then speaker_1, speaker_2, ...
Two turns of different speakers may overlap in time: two people talking at once.

How DiariZen works:
    1. A window of DIARIZEN_SEG_SEC seconds slides over the recording, moving by DIARIZEN_STEP of its length.
       In every window, a WavLM + Conformer model says which of up to 4 voices talk at every moment.
    2. Every voice of every window gets a voice fingerprint, made from the moments where it talks alone.
    3. Clustering (AHC first, then VBx) joins the voices of all the windows into the speakers of the whole recording.
    4. Every moment gets the speakers of the windows that cover it, and the moments become turns.

The model works at 16 kHz: it gets a 16 kHz copy of the denoised recording (not kept). The 48 kHz audio is not changed.
DiariZen's weights are CC BY-NC 4.0: research and non-commercial use only.
"""

import contextlib
import io
import os
from pathlib import Path

import numpy as np


def load_model(diarize_config):
    """
    DiariZen with the settings of diarize_config (scripts/diarize/config.py).
    It runs on the GPU by itself when torch can use one. The first time, it downloads its two models (about 300 MB).
    """
    # A notebook kernel sets MPLBACKEND to a plotting backend that DiariZen's matplotlib import may not find.
    # DiariZen plots nothing, so the plain "agg" backend is enough.
    os.environ["MPLBACKEND"] = "agg"

    # On the Spark's ARM CPU, torch can't do a matrix product whose output has size 1, and DiariZen has one.
    # With this setting such products go to another library. It only matters when DiariZen runs on the CPU.
    os.environ.setdefault("TORCH_MKLDNN_MATMUL_MIN_DIM", "2")

    import torch
    import torchaudio

    # pyannote 3.1.1 (inside DiariZen) imports torchaudio.AudioMetaData, which torchaudio 2.9 removed.
    # pyannote never uses it when it diarizes, so a stand-in with the same fields is enough to let it import.
    if not hasattr(torchaudio, "AudioMetaData"):
        from dataclasses import dataclass

        @dataclass
        class AudioMetaData:
            sample_rate: int
            num_frames: int
            num_channels: int
            bits_per_sample: int = 0
            encoding: str = ""

        torchaudio.AudioMetaData = AudioMetaData

    from huggingface_hub import hf_hub_download, snapshot_download
    from diarizen.pipelines.inference import DiariZenPipeline

    # torch loads checkpoints in a safe mode: plain data only, unless a class is on an allow-list.
    # The voice-fingerprint checkpoint stores these four plain classes. Allowing exactly these keeps the safe mode.
    from pyannote.audio.core.task import Problem, Resolution, Specifications
    torch.serialization.add_safe_globals([torch.torch_version.TorchVersion, Specifications, Problem, Resolution])

    # Download (the first time) or find in the cache the two models.
    model_folder = snapshot_download(repo_id=diarize_config.DIARIZEN_MODEL)
    embedding_file = hf_hub_download(repo_id=diarize_config.DIARIZEN_EMBEDDING, filename="pytorch_model.bin")

    # The settings, in the shape DiariZen wants (its own command-line program builds the same two dictionaries).
    inference_settings = {
        "seg_duration": diarize_config.DIARIZEN_SEG_SEC,
        "segmentation_step": diarize_config.DIARIZEN_STEP,
        "batch_size": diarize_config.DIARIZEN_BATCH,
        "apply_median_filtering": diarize_config.DIARIZEN_MEDIAN_FILTER,
    }

    # VBx clustering: the method behind all of DiariZen's published results.
    clustering_settings = {
        "method": "VBxClustering",
        "min_speakers": diarize_config.DIARIZEN_MIN_SPEAKERS,
        "max_speakers": diarize_config.DIARIZEN_MAX_SPEAKERS,
        "ahc_criterion": diarize_config.DIARIZEN_AHC_CRITERION,
        "ahc_threshold": diarize_config.DIARIZEN_AHC_THRESHOLD,
        "Fa": diarize_config.DIARIZEN_FA,
        "Fb": diarize_config.DIARIZEN_FB,
        "lda_dim": diarize_config.DIARIZEN_LDA_DIM,
        "max_iters": diarize_config.DIARIZEN_MAX_ITERS,
    }

    settings = {
        "inference": {"args": inference_settings},
        "clustering": {"args": clustering_settings},
    }

    # DiariZen prints its whole configuration while it loads: keep that out of the notebook.
    with contextlib.redirect_stdout(io.StringIO()):
        model = DiariZenPipeline(diarizen_hub=Path(model_folder), embedding_model=embedding_file,
                                 config_parse=settings)

    return model


def device_name():
    """Where DiariZen runs: it takes the GPU by itself when torch can use one."""
    import torch

    if torch.cuda.is_available():
        return "GPU (" + torch.cuda.get_device_name(0) + ")"
    return "CPU"


def diarize(model, wav_16k_path):
    """
    The speaker turns of one 16 kHz wav file: [(start_seconds, end_seconds, "speaker_<k>"), ...], sorted by start.
    The speakers are numbered by how much they talk: speaker_0 the most, then speaker_1, ... (see number_speakers).
    """
    # DiariZen prints three progress lines per file: keep them out of the notebook.
    with contextlib.redirect_stdout(io.StringIO()):
        annotation = model(str(wav_16k_path), sess_name="recording")

    turns = []
    for segment, _, speaker in annotation.itertracks(yield_label=True):
        turns.append((round(segment.start, 3), round(segment.end, 3), f"speaker_{speaker}"))

    turns.sort()
    return number_speakers(turns)


def number_speakers(turns):
    """
    Gives the speakers new names in order: speaker_0 talks the most, speaker_1 the second most, and so on.
    DiariZen's own numbers come from its clustering and follow no order (in 001 the main voice was speaker_6).
    Doing it twice gives the same names, so it can also be used on turns read back from an RTTM file.
    """
    # How many seconds every speaker talks, and when they talk for the first time.
    seconds_talking = {}
    first_start = {}
    for start, end, speaker in turns:
        if speaker not in seconds_talking:
            seconds_talking[speaker] = 0.0
            first_start[speaker] = start
        seconds_talking[speaker] += end - start
        first_start[speaker] = min(first_start[speaker], start)

    # The most speech first. Two speakers with the same time: the one who talks first comes first.
    speakers_in_order = sorted(seconds_talking, key=lambda speaker: (-seconds_talking[speaker], first_start[speaker]))

    # The new name of every speaker.
    new_names = {}
    for number, speaker in enumerate(speakers_in_order):
        new_names[speaker] = f"speaker_{number}"

    # The same turns, with the new names.
    renamed_turns = []
    for start, end, speaker in turns:
        renamed_turns.append((start, end, new_names[speaker]))

    return renamed_turns


def speaker_summary(turns):
    """
    Minutes and number of turns of every speaker: {speaker: {"minutes": ..., "turns": ...}},
    the speaker with the most speech first.
    """
    summary = {}
    for start, end, speaker in turns:
        if speaker not in summary:
            summary[speaker] = {"minutes": 0.0, "turns": 0}
        summary[speaker]["minutes"] += (end - start) / 60
        summary[speaker]["turns"] += 1

    speakers_by_minutes = sorted(summary, key=lambda speaker: summary[speaker]["minutes"], reverse=True)

    sorted_summary = {}
    for speaker in speakers_by_minutes:
        sorted_summary[speaker] = summary[speaker]
    return sorted_summary


def speech_and_overlap_minutes(turns):
    """
    Minutes in which at least one speaker talks (speech) and in which two or more talk at once (overlap).
    Counted on a grid of 10 ms frames.
    """
    frames_per_second = 100

    if not turns:
        return 0.0, 0.0

    # How many speakers talk in every 10 ms frame.
    last_end = max(end for _, end, _ in turns)
    speakers_talking = np.zeros(int(np.ceil(last_end * frames_per_second)) + 1, dtype=np.int32)

    for start, end, _ in turns:
        first_frame = int(round(start * frames_per_second))
        end_frame = int(round(end * frames_per_second))
        speakers_talking[first_frame:end_frame] += 1

    speech_minutes = np.count_nonzero(speakers_talking >= 1) / frames_per_second / 60
    overlap_minutes = np.count_nonzero(speakers_talking >= 2) / frames_per_second / 60
    return speech_minutes, overlap_minutes
