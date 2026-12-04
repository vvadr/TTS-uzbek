"""
11: config.SPEAKER_CHECKER (Nemotron or DiariZen) listens to every chunk of the training set on its own, and flags the
chunks in which it hears two or more speakers. It changes no audio and no manifest: a flagged chunk stays in
train.txt / val.txt. Deciding what to do with the flagged chunks is up to you.

The checker should be the model that did NOT diarize in 02 (config.DIARIZER): a second opinion. Both run on the GPU on
the Spark (DiariZen took about 0.35 s per chunk there). A chunk up to DIARIZEN_SEG_SEC long is one DiariZen window.

For every chunk of config.DATASET_TRAIN:
    1. the checker says who talks when inside the chunk (each model gets a 16 kHz copy). Its turns are kept in
       config.CACHE_DIR/speaker_check.json, so a rerun only checks new chunks. The cache is emptied when the checker or
       one of its settings changes, or with FORCE;
    2. scores.speakers:  by        the checker: "Nemotron" or "DiariZen"
                         count     how many speakers talk for at least SPEAKER_CHECK_MIN_SEC seconds
                         seconds   {speaker: seconds} of every speaker the checker heard (its own names, which have
                                   nothing to do with the chunk's speaker name)
                         conf      the share of that time that belongs to the main voice:
                                   1 = one voice only; 0.6 = 40% of the time is someone else
                         flagged   True when count is 2 or more
       scores.speakers is not part of the overall confidence (CONFIDENCE_PARTS) and no guardrail uses it.

What it writes:
    dataset_train/metadata.json   scores.speakers of every chunk; a flagged chunk's notes say what the checker heard
    dataset/metadata.json         the same scores for the same chunks
    dataset_train/flagged_speakers.csv   the flagged chunks, the most mixed first
"""

import csv
import tempfile
import time

from tqdm.auto import tqdm

from .. import common
# The settings: this step's own (speaker_check/config.py), and the checkers' settings (diarize/config.py).
from . import config as speaker_check_config
from ..diarize import config as diarize_config


# ======================================================================================================================
# The checker: Nemotron or DiariZen
# ======================================================================================================================

def settings(config):
    """The checker and its settings. The cache is only reused when these are the same."""
    if config.SPEAKER_CHECKER == "diarizen":
        from ..diarize import diarizen
        wanted = {"checker": "diarizen"}
        wanted.update(diarizen.settings(config))
        return wanted

    return {"checker": "nemotron", "model": diarize_config.DIAR_MODEL, "streaming": diarize_config.DIAR_STREAMING}


def load_checker(config):
    """The checker's model, and where it runs."""
    import torch

    if config.SPEAKER_CHECKER == "diarizen":
        from ..diarize import diarizen
        model = diarizen.load_model(config)
    else:
        from ..diarize import diarize
        model = diarize.load_model(config)

    if torch.cuda.is_available():
        device = "GPU: " + torch.cuda.get_device_name(0)
    else:
        device = "CPU"

    return model, device


def turns_in_chunk(config, model, chunk_path, folder):
    """The checker's turns inside one chunk: [[start, end, speaker], ...], in seconds from the chunk's start."""
    if config.SPEAKER_CHECKER == "diarizen":
        from ..diarize import diarizen
        return diarizen.diarize_file(model, chunk_path, folder)

    # Nemotron: the same call as in 02, on the chunk instead of the whole recording (it makes its own 16 kHz copy).
    from ..diarize import diarize
    nemotron_turns, _, _ = diarize.diarize_one(model, chunk_path)

    turns = []
    for start, end, speaker in nemotron_turns:
        turns.append([round(start, 3), round(end, 3), speaker])
    return turns


# ======================================================================================================================
# The score
# ======================================================================================================================

def speaker_score(config, turns):
    """scores.speakers of one chunk, made from the checker's turns (see the top of this file)."""
    # Seconds of every speaker the checker heard.
    seconds_of_speaker = {}
    for start, end, speaker in turns:
        seconds_of_speaker[speaker] = seconds_of_speaker.get(speaker, 0.0) + (end - start)

    # The speakers that talk long enough to count.
    counted = []
    for speaker, seconds in seconds_of_speaker.items():
        if seconds >= speaker_check_config.SPEAKER_CHECK_MIN_SEC:
            counted.append(speaker)

    # conf: the main voice's share of all the time the checker gave to someone. None when it heard nobody.
    total_seconds = sum(seconds_of_speaker.values())
    if total_seconds > 0:
        conf = round(max(seconds_of_speaker.values()) / total_seconds, 3)
    else:
        conf = None

    # The longest speaker first.
    rounded = {}
    for speaker in sorted(seconds_of_speaker, key=seconds_of_speaker.get, reverse=True):
        rounded[speaker] = round(seconds_of_speaker[speaker], 2)

    return {"by": common.checker_name(config), "conf": conf, "count": len(counted), "seconds": rounded,
            "flagged": len(counted) >= 2}


def heard(speakers_score):
    """What the checker heard, in words: "speaker_0 3.1 s, speaker_1 0.8 s"."""
    parts = []
    for speaker, seconds in speakers_score["seconds"].items():
        parts.append(f"{speaker} {seconds} s")
    return ", ".join(parts)


# ======================================================================================================================
# Running the stage
# ======================================================================================================================

def check_chunks(config, chunks, cache, cache_path):
    """Runs the checker on every chunk that is not in the cache yet, and adds its turns to the cache."""
    name = common.checker_name(config)

    to_do = []
    for chunk in chunks:
        if common.chunk_key(chunk) not in cache["turns"]:
            to_do.append(chunk)

    print(f"{name}: {len(chunks) - len(to_do)} chunks checked before, {len(to_do)} to go "
          f"({sum(chunk['duration'] for chunk in to_do) / 60:.1f} min of audio)")

    if not to_do:
        return

    started = time.time()
    model, device = load_checker(config)
    print(f"{name} loaded in {time.time() - started:.0f} s (on the {device})")

    started = time.time()
    with tempfile.TemporaryDirectory() as folder:
        for number, chunk in enumerate(tqdm(to_do, desc=name)):
            key = common.chunk_key(chunk)
            cache["turns"][key] = turns_in_chunk(config, model, config.DATASET_TRAIN / chunk["file"], folder)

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
        writer.writerow(["file", "speaker", "duration", "split", "checked by", "speakers heard", "main voice share",
                         "seconds per speaker", "text"])
        for chunk in flagged:
            speakers_score = chunk["scores"]["speakers"]
            writer.writerow([chunk["file"], chunk["speaker"], chunk["duration"], chunk["split"], speakers_score["by"],
                             speakers_score["count"], speakers_score["conf"], heard(speakers_score), chunk["text"]])

    return flagged


def run(config):
    """Checks every chunk of the training set with the checker and writes the results (see the top of this file)."""
    train_meta_path = config.DATASET_TRAIN / "metadata.json"
    assert train_meta_path.exists(), f"no {train_meta_path}: run 09_finalize first"

    train_meta = common.load_metadata(config, path=train_meta_path)
    chunks = train_meta["chunks"]
    print(f"{config.DATASET_TRAIN.name}: {len(chunks)} chunks, "
          f"{sum(chunk['duration'] for chunk in chunks) / 60:.1f} min; diarized by {common.diarizer_name(config)}, "
          f"checked by {common.checker_name(config)}")

    # 1. The cache: the checker's turns per chunk, made with the settings saved next to them.
    cache_path = config.CACHE_DIR / "speaker_check.json"
    wanted = settings(config)
    cache = common.load_json(cache_path, default=None)
    if config.FORCE or cache is None or cache.get("settings") != wanted:
        cache = {"settings": wanted, "turns": {}}

    # 2. The checker on the chunks it has not checked yet.
    check_chunks(config, chunks, cache, cache_path)

    # 3. The score of every chunk.
    for chunk in chunks:
        chunk["scores"]["speakers"] = speaker_score(config, cache["turns"][common.chunk_key(chunk)])

    # The settings this check used, saved with the scores.
    check_settings = dict(wanted)
    check_settings["SPEAKER_CHECK_MIN_SEC"] = speaker_check_config.SPEAKER_CHECK_MIN_SEC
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
    """Prints how many chunks were flagged, how many speakers the checker heard, and the flagged chunks per speaker."""
    flagged_minutes = sum(chunk["duration"] for chunk in flagged) / 60
    all_minutes = sum(chunk["duration"] for chunk in chunks) / 60
    print(f"\nflagged: {len(flagged)} of {len(chunks)} chunks ({flagged_minutes:.1f} of {all_minutes:.1f} min): "
          f"{common.checker_name(config)} hears two or more speakers for at least "
          f"{speaker_check_config.SPEAKER_CHECK_MIN_SEC} s each")

    # How many speakers the checker heard, over all chunks.
    chunks_with_count = {}
    for chunk in chunks:
        count = chunk["scores"]["speakers"]["count"]
        chunks_with_count[count] = chunks_with_count.get(count, 0) + 1
    for count in sorted(chunks_with_count):
        print(f"  {count} speaker(s): {chunks_with_count[count]} chunks")

    # Per speaker of the training set (the DIARIZER's names): how many of their chunks are flagged.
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
