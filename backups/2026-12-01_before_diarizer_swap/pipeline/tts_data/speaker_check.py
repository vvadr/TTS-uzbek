"""
08: DiariZen listens to every chunk of the training set on its own, and flags the chunks in which it hears two or more
speakers. It changes no audio and no manifest: a flagged chunk stays in train.txt / val.txt. Deciding what to do with
the flagged chunks is up to you.

It runs in its own venv, .venv-diarizen: DiariZen needs numpy 1.26 and its own copy of pyannote-audio 3.1.1, which
clash with the other venvs. On the Spark that venv has torch 2.8.0+cu129: the oldest torch whose CUDA (12.9) can build
GPU code for the GB10, so DiariZen runs on the GPU, about 0.35 s per chunk (576 chunks in about 3 min). DiariZen's own
torch 2.1.1 has no GPU build for the Spark: on its CPU it takes about 5 s per chunk (kept as .venv-diarizen-cpu).
A chunk up to SPEAKER_CHECK_SEG_SEC long is one DiariZen window.

For every chunk of config.DATASET_TRAIN:
    1. a 16 kHz copy of the chunk goes to DiariZen (its model works at 16 kHz);
    2. DiariZen says who talks when inside the chunk. Its turns are kept in config.CACHE_DIR/speaker_check.json, so a
       rerun only checks new chunks. The cache is emptied when a DiariZen setting changes, or with FORCE;
    3. scores.speakers:  count     how many speakers talk for at least SPEAKER_CHECK_MIN_SEC seconds
                         seconds   {speaker: seconds} of every speaker DiariZen heard (DiariZen's own names,
                                   which have nothing to do with the chunk's speaker name)
                         conf      the share of that time that belongs to the main voice:
                                   1 = one voice only; 0.6 = 40% of the time is someone else
                         flagged   True when count is 2 or more
       scores.speakers is not part of the overall confidence (CONFIDENCE_PARTS) and no guardrail uses it.

What it writes:
    dataset_train/metadata.json   scores.speakers of every chunk; a flagged chunk's notes say what DiariZen heard
    dataset/metadata.json         the same scores for the same chunks
    dataset_train/flagged_speakers.csv   the flagged chunks, the most mixed first
"""

import contextlib
import csv
import io
import os
import tempfile
import time
from pathlib import Path

from tqdm.auto import tqdm

from . import common


# ======================================================================================================================
# DiariZen
# ======================================================================================================================

def settings(config):
    """
    DiariZen's settings from config.py, in the shape DiariZen wants: its own command-line program
    (diarizen/pipelines/inference.py) builds the same two dictionaries.
    """
    inference_args = {
        "seg_duration": config.SPEAKER_CHECK_SEG_SEC,
        "segmentation_step": config.SPEAKER_CHECK_STEP,
        "batch_size": config.SPEAKER_CHECK_BATCH,
        "apply_median_filtering": config.SPEAKER_CHECK_MEDIAN_FILTER,
    }

    clustering_args = {
        "method": config.SPEAKER_CHECK_CLUSTERING,
        "min_speakers": config.SPEAKER_CHECK_MIN_SPEAKERS,
        "max_speakers": config.SPEAKER_CHECK_MAX_SPEAKERS,
    }

    # Each clustering method reads its own settings.
    if config.SPEAKER_CHECK_CLUSTERING == "VBxClustering":
        clustering_args["ahc_criterion"] = config.SPEAKER_CHECK_AHC_CRITERION
        clustering_args["ahc_threshold"] = config.SPEAKER_CHECK_AHC_THRESHOLD
        clustering_args["Fa"] = config.SPEAKER_CHECK_FA
        clustering_args["Fb"] = config.SPEAKER_CHECK_FB
        clustering_args["lda_dim"] = config.SPEAKER_CHECK_LDA_DIM
        clustering_args["max_iters"] = config.SPEAKER_CHECK_MAX_ITERS
    else:
        clustering_args["ahc_threshold"] = config.SPEAKER_CHECK_AHC_THRESHOLD
        clustering_args["min_cluster_size"] = config.SPEAKER_CHECK_MIN_CLUSTER_SIZE

    return {
        "model": config.SPEAKER_CHECK_MODEL,
        "embedding": config.SPEAKER_CHECK_EMBEDDING,
        "inference": {"args": inference_args},
        "clustering": {"args": clustering_args},
    }


def load_model(config):
    """DiariZen with the settings of config.py. The first time, it downloads its two models (about 300 MB)."""
    # A notebook kernel sets MPLBACKEND to a plotting backend this venv may not have; DiariZen imports matplotlib,
    # which would then stop with an error. We plot nothing, so the plain "agg" backend is enough.
    os.environ["MPLBACKEND"] = "agg"

    # On the Spark's ARM CPU, torch 2.1.1's oneDNN library can't do a matrix product whose output has size 1
    # ("could not create a primitive descriptor for a matmul primitive"), and DiariZen has one: the layer that mixes
    # WavLM's layers (Linear(25 -> 1)). With this setting, products with a side smaller than 2 go to OpenBLAS instead;
    # all the others still use oneDNN. It has to be set before torch does its first matrix product.
    os.environ.setdefault("TORCH_MKLDNN_MATMUL_MIN_DIM", "2")

    import torch
    from huggingface_hub import hf_hub_download, snapshot_download
    from diarizen.pipelines.inference import DiariZenPipeline

    # torch 2.6 and later load checkpoints in a safe mode (weights_only=True): plain data only, unless a class is on
    # an allow-list. pyannote's voice-fingerprint checkpoint stores four plain classes: torch's version number and the
    # description of its task. Allowing exactly these keeps the safe mode (weights_only=False would let a checkpoint
    # file run code). torch 2.1.1 (the CPU venv) has no allow-list and no safe mode by default, so it skips this.
    if hasattr(torch.serialization, "add_safe_globals"):
        from pyannote.audio.core.task import Problem, Resolution, Specifications
        torch.serialization.add_safe_globals([torch.torch_version.TorchVersion, Specifications, Problem, Resolution])

    # The two models: DiariZen itself and the voice-fingerprint model (the same two lines as in
    # DiariZenPipeline.from_pretrained, which takes no settings).
    model_folder = snapshot_download(repo_id=config.SPEAKER_CHECK_MODEL)
    embedding_model = hf_hub_download(repo_id=config.SPEAKER_CHECK_EMBEDDING, filename="pytorch_model.bin")

    wanted = settings(config)
    config_parse = {"inference": wanted["inference"], "clustering": wanted["clustering"]}

    # DiariZen prints its whole configuration while it loads: keep that out of the notebook.
    with contextlib.redirect_stdout(io.StringIO()):
        model = DiariZenPipeline(diarizen_hub=Path(model_folder), embedding_model=embedding_model,
                                 config_parse=config_parse)

    return model


def diarize_chunk(model, chunk_path, folder):
    """DiariZen's turns inside one chunk: [[start, end, speaker], ...], in seconds from the chunk's start."""
    # DiariZen's model works at 16 kHz: give it a 16 kHz copy (in a temporary folder, not kept).
    copy_16k = Path(folder) / "chunk_16k.wav"
    common.wav16(chunk_path, copy_16k)

    # DiariZen prints three progress lines per file: keep them out of the notebook.
    with contextlib.redirect_stdout(io.StringIO()):
        result = model(str(copy_16k), sess_name="chunk")

    turns = []
    for turn, _, speaker in result.itertracks(yield_label=True):
        turns.append([round(turn.start, 3), round(turn.end, 3), f"speaker_{speaker}"])

    return turns


# ======================================================================================================================
# The score
# ======================================================================================================================

def speaker_score(config, turns):
    """scores.speakers of one chunk, made from DiariZen's turns (see the top of this file)."""
    # Seconds of every speaker DiariZen heard.
    seconds_of_speaker = {}
    for start, end, speaker in turns:
        seconds_of_speaker[speaker] = seconds_of_speaker.get(speaker, 0.0) + (end - start)

    # The speakers that talk long enough to count.
    counted = []
    for speaker, seconds in seconds_of_speaker.items():
        if seconds >= config.SPEAKER_CHECK_MIN_SEC:
            counted.append(speaker)

    # conf: the main voice's share of all the time DiariZen gave to someone. None when it heard nobody.
    total_seconds = sum(seconds_of_speaker.values())
    if total_seconds > 0:
        conf = round(max(seconds_of_speaker.values()) / total_seconds, 3)
    else:
        conf = None

    # The longest speaker first.
    rounded = {}
    for speaker in sorted(seconds_of_speaker, key=seconds_of_speaker.get, reverse=True):
        rounded[speaker] = round(seconds_of_speaker[speaker], 2)

    return {"conf": conf, "count": len(counted), "seconds": rounded, "flagged": len(counted) >= 2}


def heard(speakers_score):
    """What DiariZen heard, in words: "speaker_0 3.1 s, speaker_1 0.8 s"."""
    parts = []
    for speaker, seconds in speakers_score["seconds"].items():
        parts.append(f"{speaker} {seconds} s")
    return ", ".join(parts)


# ======================================================================================================================
# Running the stage
# ======================================================================================================================

def check_chunks(config, chunks, cache, cache_path):
    """Runs DiariZen on every chunk that is not in the cache yet, and adds its turns to the cache."""
    to_do = []
    for chunk in chunks:
        if common.chunk_key(chunk) not in cache["turns"]:
            to_do.append(chunk)

    print(f"{len(chunks) - len(to_do)} chunks checked before, {len(to_do)} to go "
          f"({sum(chunk['duration'] for chunk in to_do) / 60:.1f} min of audio)")

    if not to_do:
        return

    started = time.time()
    model = load_model(config)

    # DiariZen picks the GPU by itself when this venv's torch can use one (the GPU venv), otherwise the CPU.
    import torch
    if torch.cuda.is_available():
        device = "GPU: " + torch.cuda.get_device_name(0)
    else:
        device = "CPU"
    print(f"DiariZen loaded in {time.time() - started:.0f} s (on the {device})")

    started = time.time()
    with tempfile.TemporaryDirectory() as folder:
        for number, chunk in enumerate(tqdm(to_do, desc="DiariZen")):
            key = common.chunk_key(chunk)
            cache["turns"][key] = diarize_chunk(model, config.DATASET_TRAIN / chunk["file"], folder)

            # Save the cache now and then, so an interrupted run keeps most of its work.
            if (number + 1) % 50 == 0:
                common.save_json(cache_path, cache)

    common.save_json(cache_path, cache)

    seconds_taken = time.time() - started
    print(f"checked {len(to_do)} chunks in {seconds_taken / 60:.1f} min "
          f"({seconds_taken / len(to_do):.2f} s per chunk)")


def write_flagged_csv(config, chunks):
    """dataset_train/flagged_speakers.csv: the flagged chunks, the most mixed (lowest conf) first."""
    flagged = []
    for chunk in chunks:
        if chunk["scores"]["speakers"]["flagged"]:
            flagged.append(chunk)

    flagged.sort(key=lambda chunk: chunk["scores"]["speakers"]["conf"])

    with open(config.DATASET_TRAIN / "flagged_speakers.csv", "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["file", "speaker", "duration", "split", "speakers heard", "main voice share",
                         "seconds per speaker", "text"])
        for chunk in flagged:
            speakers_score = chunk["scores"]["speakers"]
            writer.writerow([chunk["file"], chunk["speaker"], chunk["duration"], chunk["split"],
                             speakers_score["count"], speakers_score["conf"], heard(speakers_score), chunk["text"]])

    return flagged


def run(config):
    """Checks every chunk of the training set with DiariZen and writes the results (see the top of this file)."""
    train_meta_path = config.DATASET_TRAIN / "metadata.json"
    assert train_meta_path.exists(), f"no {train_meta_path}: run 07_finalize first"

    train_meta = common.load_metadata(config, path=train_meta_path)
    chunks = train_meta["chunks"]
    print(f"{config.DATASET_TRAIN.name}: {len(chunks)} chunks, "
          f"{sum(chunk['duration'] for chunk in chunks) / 60:.1f} min")

    # 1. The cache: DiariZen's turns per chunk, made with the settings saved next to them.
    cache_path = config.CACHE_DIR / "speaker_check.json"
    wanted = settings(config)
    cache = common.load_json(cache_path, default=None)
    if config.FORCE or cache is None or cache.get("settings") != wanted:
        cache = {"settings": wanted, "turns": {}}

    # 2. DiariZen on the chunks it has not checked yet.
    check_chunks(config, chunks, cache, cache_path)

    # 3. The score of every chunk.
    for chunk in chunks:
        chunk["scores"]["speakers"] = speaker_score(config, cache["turns"][common.chunk_key(chunk)])

    # The settings this check used, saved with the scores.
    check_settings = dict(wanted)
    check_settings["SPEAKER_CHECK_MIN_SEC"] = config.SPEAKER_CHECK_MIN_SEC
    train_meta["speaker_check_settings"] = check_settings
    common.save_metadata(config, train_meta, path=train_meta_path)

    # 4. dataset/metadata.json: the same scores for the same chunks. Chunks that are not in the training set lose a
    #    score an earlier run may have left on them.
    score_of_key = {}
    for chunk in chunks:
        score_of_key[common.chunk_key(chunk)] = chunk["scores"]["speakers"]

    meta = common.load_metadata(config)
    for chunk in meta["chunks"]:
        key = common.chunk_key(chunk)
        if key in score_of_key:
            chunk["scores"]["speakers"] = score_of_key[key]
        else:
            chunk["scores"].pop("speakers", None)
    meta["speaker_check_settings"] = check_settings
    common.save_metadata(config, meta)

    # 5. The list of flagged chunks, and a summary.
    flagged = write_flagged_csv(config, chunks)
    summary(config, chunks, flagged)


def summary(config, chunks, flagged):
    """Prints how many chunks were flagged, how many speakers DiariZen heard, and the flagged chunks per speaker."""
    flagged_minutes = sum(chunk["duration"] for chunk in flagged) / 60
    all_minutes = sum(chunk["duration"] for chunk in chunks) / 60
    print(f"\nflagged: {len(flagged)} of {len(chunks)} chunks ({flagged_minutes:.1f} of {all_minutes:.1f} min): "
          f"DiariZen hears two or more speakers for at least {config.SPEAKER_CHECK_MIN_SEC} s each")

    # How many speakers DiariZen heard, over all chunks.
    chunks_with_count = {}
    for chunk in chunks:
        count = chunk["scores"]["speakers"]["count"]
        chunks_with_count[count] = chunks_with_count.get(count, 0) + 1
    for count in sorted(chunks_with_count):
        print(f"  {count} speaker(s): {chunks_with_count[count]} chunks")

    # Per speaker of the training set (Nemotron's names): how many of their chunks are flagged.
    print(f"{'speaker':16} {'chunks':>7} {'flagged':>8}")
    for speaker in sorted({chunk["speaker"] for chunk in chunks}):
        theirs = 0
        theirs_flagged = 0
        for chunk in chunks:
            if chunk["speaker"] == speaker:
                theirs += 1
                if chunk["scores"]["speakers"]["flagged"]:
                    theirs_flagged += 1
        print(f"{speaker:16} {theirs:7d} {theirs_flagged:8d}")

    print(f"the flagged chunks: {config.DATASET_TRAIN / 'flagged_speakers.csv'}")
