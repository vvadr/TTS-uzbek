"""
DiariZen (BUT-FIT): who speaks when. Used by 02 when it is config.DIARIZER (whole recordings) and by 08 when it is
config.SPEAKER_CHECKER (one chunk at a time). Its settings are the DIARIZEN_ values of diarize/config.py.

It runs in the project's one venv (.venv), with its own copy of pyannote-audio 3.1.1 (installed from the DiariZen
folder), on the GPU: DiariZen picks the GPU by itself when torch can use one.

How it works: a window of DIARIZEN_SEG_SEC seconds slides over the audio (moving by DIARIZEN_STEP of its length);
in every window a WavLM + Conformer model says which of up to 4 local speakers talk in every frame; a voice
fingerprint of every local speaker is made; VBx clustering then joins the local speakers of all the windows into the
speakers of the whole file.
"""

import contextlib
import io
import os
from pathlib import Path

from .. import common
from . import config as diarize_config      # the DIARIZEN_ settings (diarize/config.py)


def settings(config):
    """
    DiariZen's settings from diarize/config.py, in the shape DiariZen wants: its own command-line program
    (diarizen/pipelines/inference.py) builds the same two dictionaries.
    """
    inference_args = {
        "seg_duration": diarize_config.DIARIZEN_SEG_SEC,
        "segmentation_step": diarize_config.DIARIZEN_STEP,
        "batch_size": diarize_config.DIARIZEN_BATCH,
        "apply_median_filtering": diarize_config.DIARIZEN_MEDIAN_FILTER,
    }

    clustering_args = {
        "method": diarize_config.DIARIZEN_CLUSTERING,
        "min_speakers": diarize_config.DIARIZEN_MIN_SPEAKERS,
        "max_speakers": diarize_config.DIARIZEN_MAX_SPEAKERS,
    }

    # Each clustering method reads its own settings.
    if diarize_config.DIARIZEN_CLUSTERING == "VBxClustering":
        clustering_args["ahc_criterion"] = diarize_config.DIARIZEN_AHC_CRITERION
        clustering_args["ahc_threshold"] = diarize_config.DIARIZEN_AHC_THRESHOLD
        clustering_args["Fa"] = diarize_config.DIARIZEN_FA
        clustering_args["Fb"] = diarize_config.DIARIZEN_FB
        clustering_args["lda_dim"] = diarize_config.DIARIZEN_LDA_DIM
        clustering_args["max_iters"] = diarize_config.DIARIZEN_MAX_ITERS
    else:
        clustering_args["ahc_threshold"] = diarize_config.DIARIZEN_AHC_THRESHOLD
        clustering_args["min_cluster_size"] = diarize_config.DIARIZEN_MIN_CLUSTER_SIZE

    return {
        "model": diarize_config.DIARIZEN_MODEL,
        "embedding": diarize_config.DIARIZEN_EMBEDDING,
        "inference": {"args": inference_args},
        "clustering": {"args": clustering_args},
    }


def load_model(config):
    """DiariZen with the settings of diarize/config.py. The first time, it downloads its two models (about 300 MB)."""
    # A notebook kernel sets MPLBACKEND to a plotting backend this venv may not have; DiariZen imports matplotlib,
    # which would then stop with an error. We plot nothing, so the plain "agg" backend is enough.
    os.environ["MPLBACKEND"] = "agg"

    # On the Spark's ARM CPU, torch's oneDNN library can't do a matrix product whose output has size 1 ("could not
    # create a primitive descriptor for a matmul primitive"), and DiariZen has one: the layer that mixes WavLM's
    # layers (Linear(25 -> 1)). With this setting, products with a side smaller than 2 go to OpenBLAS instead; all the
    # others still use oneDNN. It only matters on the CPU, and has to be set before torch's first product.
    os.environ.setdefault("TORCH_MKLDNN_MATMUL_MIN_DIM", "2")

    import torch
    import torchaudio

    # pyannote 3.1.1 imports torchaudio.AudioMetaData (the result of the old torchaudio.info), which torchaudio 2.9
    # removed. pyannote only fills one in when it prepares training data, never when it diarizes, so a stand-in with
    # the same fields is enough to let it import.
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

    # torch 2.6 and later load checkpoints in a safe mode (weights_only=True): plain data only, unless a class is on
    # an allow-list. pyannote's voice-fingerprint checkpoint stores four plain classes: torch's version number and the
    # description of its task. Allowing exactly these keeps the safe mode (weights_only=False would let a checkpoint
    # file run code).
    from pyannote.audio.core.task import Problem, Resolution, Specifications
    torch.serialization.add_safe_globals([torch.torch_version.TorchVersion, Specifications, Problem, Resolution])

    # The two models: DiariZen itself and the voice-fingerprint model (the same two lines as in
    # DiariZenPipeline.from_pretrained, which takes no settings).
    model_folder = snapshot_download(repo_id=diarize_config.DIARIZEN_MODEL)
    embedding_model = hf_hub_download(repo_id=diarize_config.DIARIZEN_EMBEDDING, filename="pytorch_model.bin")

    wanted = settings(config)
    config_parse = {"inference": wanted["inference"], "clustering": wanted["clustering"]}

    # DiariZen prints its whole configuration while it loads: keep that out of the notebook.
    with contextlib.redirect_stdout(io.StringIO()):
        model = DiariZenPipeline(diarizen_hub=Path(model_folder), embedding_model=embedding_model,
                                 config_parse=config_parse)

    return model


def device_name():
    """Where DiariZen runs: it picks the GPU by itself when this venv's torch can use one."""
    import torch

    if torch.cuda.is_available():
        return "GPU: " + torch.cuda.get_device_name(0)
    return "CPU"


def diarize_file(model, wav_path, folder):
    """
    DiariZen's turns in one wav file (a chunk or a whole recording): [[start, end, speaker], ...] in seconds from the
    file's start, sorted by start. Speakers are named speaker_0, speaker_1, ... by DiariZen's own numbering.
    `folder` is a temporary folder for the 16 kHz copy.
    """
    # DiariZen's model works at 16 kHz: give it a 16 kHz copy (not kept).
    copy_16k = Path(folder) / "diarizen_16k.wav"
    common.wav16(wav_path, copy_16k)

    # DiariZen prints three progress lines per file: keep them out of the notebook.
    with contextlib.redirect_stdout(io.StringIO()):
        result = model(str(copy_16k), sess_name="file")

    turns = []
    for turn, _, speaker in result.itertracks(yield_label=True):
        turns.append([round(turn.start, 3), round(turn.end, 3), f"speaker_{speaker}"])

    turns.sort()
    return turns
