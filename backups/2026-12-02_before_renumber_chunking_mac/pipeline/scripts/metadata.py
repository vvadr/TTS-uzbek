"""
How metadata.json looks, so that a person can read it.

    - At the top: "about" (one paragraph), "fields" (what every field means) and "summary" (counts).
    - Every chunk lists its most useful fields first, and gets three extra fields made from its scores:
        time      where it is in the recording, as minutes:seconds
        weakest   the two stages with the lowest score (where to look when its confidence is low)
        notes     facts about the chunk in plain words ("no text", "vocal burst for 0.4 s", ...)
    - Small lists and objects are written on one line.

Every stage saves metadata.json through layout() below (via common.save_metadata), so all of this is made again
from the data at every save.
"""

import json
from collections import Counter

import numpy as np

from . import common

# The steps' settings that the field guide quotes (each step's config.py).
from .diarize import config as diarize_config
from .chunking import config as chunking_config
from .asr import config as asr_config
from .align import config as align_config
from .finalize import config as finalize_config
from .speaker_check import config as speaker_check_config


# The order of the top-level fields of metadata.json.
TOP_ORDER = [
    "about", "fields", "summary", "sample_rate", "recordings", "chunk_settings", "final_settings",
    "speaker_check_settings", "chunks",
]

# The order of the fields of every chunk.
CHUNK_ORDER = [
    "file", "text", "speaker", "speaker_before_merge", "duration", "confidence", "weakest", "notes", "split", "excluded", "recording",
    "time", "start", "end", "cut", "gain_db", "text_asr", "scores",
]

# The chunk fields that layout() makes itself (they are made again at every save).
MADE_BY_LAYOUT = ["time", "weakest", "notes"]

ABOUT = (
    "Uzbek (Latin) TTS chunks cut from the recordings below: each is one speaker's speech, 48 kHz mono, with "
    "everything that is not speech (breaths, laughs, noise, music) silenced. Every stage scored every chunk from 0 "
    "(unsure) to 1 (sure) in 'scores', and 'confidence' combines them; only the chunks that pass every guardrail are in "
    "the training set ('split'), the others say why in 'excluded'. 'fields' explains every field; 'summary' counts the "
    "chunks."
)


# ======================================================================================================================
# Older layouts
# ======================================================================================================================

def upgrade(chunk):
    """
    Older versions of the pipeline saved some fields as plain lists. This turns them into labelled fields:
        cut                  ["pause", "pause"]          ->  {"start": "pause", "end": "pause"}
        boundaries.edge_db   [-34.6, -30.9]              ->  {"start": -34.6, "end": -30.9}
        align.numbers        [["100", "yuz", 2]]         ->  [{"written": "100", "said": "yuz", "readings_tried": 2}]
        bursts.regions       [[0.06, 0.44, 0.707]]       ->  [{"start": 0.06, "end": 0.44, "probability": 0.707}]
    The chunk is changed in place, and returned.
    """
    if isinstance(chunk.get("cut"), list):
        start_cut, end_cut = chunk["cut"]
        chunk["cut"] = {"start": start_cut, "end": end_cut}

    scores = chunk.get("scores", {})

    edge_db = scores.get("boundaries", {}).get("edge_db")
    if isinstance(edge_db, list):
        scores["boundaries"]["edge_db"] = {"start": edge_db[0], "end": edge_db[1]}

    numbers = scores.get("align", {}).get("numbers")
    if numbers and isinstance(numbers[0], list):
        labelled = []
        for written, said, tried in numbers:
            labelled.append({"written": written, "said": said, "readings_tried": tried})
        scores["align"]["numbers"] = labelled

    regions = scores.get("bursts", {}).get("regions")
    if regions and isinstance(regions[0], list):
        labelled = []
        for start, end, probability in regions:
            labelled.append({"start": start, "end": end, "probability": probability})
        scores["bursts"]["regions"] = labelled

    return chunk


# ======================================================================================================================
# The field guide
# ======================================================================================================================

def minutes_seconds(seconds):
    """486.68 -> "08:06.68"."""
    minutes, rest = divmod(float(seconds), 60)
    return f"{int(minutes):02d}:{rest:05.2f}"


def fields(config):
    """The field guide: every field and score in plain words, with the settings this run used."""
    guide = {}

    guide["file"] = "the chunk's wav, relative to this folder: mono, 48 kHz"
    guide["text"] = "what is said, for training: the ASR transcript with numbers and symbols written as words (06)"
    diarizer = common.diarizer_name(config)
    guide["speaker"] = (
        f"<recording>_speaker_<k>: a voice {diarizer} (02) told apart in that recording (the same person in two "
        f"recordings gets two names); <recording>_unknown: speech {diarizer} gave to nobody"
    )
    guide["speaker_before_merge"] = (
        f"the name {diarizer} gave the speaker, when 07 joined it into another speaker of the recording because their "
        f"average voices are at least {finalize_config.MERGE_SPEAKERS_MIN_COSINE} close (one person, two "
        "names); the chunk's file name keeps the old name"
    )
    guide["duration"] = "seconds"
    guide["confidence"] = (
        "0-1: how sure the pipeline is about the chunk as a whole, the geometric mean of the stages' conf "
        f"({', '.join(finalize_config.CONFIDENCE_PARTS)}); one stage near 0 pulls it down a lot. Sort or filter by it"
    )
    guide["weakest"] = "the two stages with the lowest conf, lowest first: where to look when confidence is low"
    guide["notes"] = (
        "facts about the chunk in words (no text, unknown speaker, laugh or cough, numbers rewritten, ...); "
        "empty = nothing special"
    )
    guide["split"] = (
        "train / val: the manifest (train.txt, val.txt) the chunk is in; null: it failed a guardrail (see excluded) "
        "and is not in the training set"
    )
    guide["excluded"] = (
        "why the chunk is not in the training set, one reason per failed guardrail (scripts/finalize/config.py); "
        "empty: it passed every check"
    )
    guide["recording"] = "the recording it was cut from (see 'recordings')"
    guide["time"] = "where it is in the recording, minutes:seconds (start and end: the same in seconds)"
    guide["cut"] = (
        "why the chunk starts / ends there: start or end = the recording's start / end; speaker = another speaker "
        f"talks before / after; long_pause = a pause over {chunking_config.MAX_PAUSE_SEC} s; pause = a shorter "
        f"pause, picked to keep chunks under {chunking_config.MAX_CHUNK_SEC} s; forced = a cut inside speech (no pause "
        "within reach)"
    )
    guide["gain_db"] = (
        f"dB 07 changed the chunk's loudness by, to bring it to {finalize_config.TARGET_LUFS} LUFS "
        "(only chunks in the training set)"
    )
    guide["text_asr"] = "the transcript as the ASR wrote it (05), before numbers became words"
    guide["scores"] = "what every stage measured; each has a conf from 0 (unsure, a problem) to 1 (sure, fine)"
    guide["scores.diarization"] = (
        f"{diarizer} (02), who speaks. conf: its mean probability that this speaker talks during the chunk's speech "
        "(DiariZen gives 1 or 0 per frame, so with it: the share of the speech it gives to this speaker; 0 for "
        "unknown); other: the same for the likeliest other speaker; overlap_sec: time two or more speakers talk at "
        f"once (probability >= {diarize_config.DIAR_THRESHOLD})"
    )
    guide["scores.speech"] = (
        "SAVA, speech or not. conf: its mean speech probability over the chunk's speech; share: the part of the chunk "
        "that is speech (the rest is pauses, breaths, sounds)"
    )
    guide["scores.boundaries"] = (
        "the cuts. conf: how silent the first and last 10 ms are once the non-speech is muted (1: both in silence, 0: "
        "cut through speech); edge_db: their level in dB under the recording's speech level (start, end; "
        f"-{chunking_config.SILENCE_DB} or lower = silence); turn_end: SAVA's probability that the speaker had "
        "finished at the end"
    )
    guide["scores.denoise"] = (
        "Voice Isolator. conf: the share of the original sound it kept as voice during the chunk's speech (low: much "
        "noise or music was under the speech); snr_db: kept voice vs removed sound, in dB"
    )
    guide["scores.asr"] = (
        "Whisper (the ASR server). conf: mean word probability; min_word: the least sure word's; words: how many; "
        f"loop: a word or phrase said more than {asr_config.MAX_REPEATS} times in a row (Whisper stuck)"
    )
    guide["scores.align"] = (
        "MMS, does the text match the audio. conf: mean letter probability of the text on the audio; min_word: the "
        "worst word's; numbers: each number or symbol, how it was said, and how many readings were tried; fillers: "
        "filler words in the text; unreadable: characters a TTS front end can't read"
    )
    guide["scores.bursts"] = (
        "Vocal Burst Locator: laughs, coughs, sneezes, sighs, gasps, cries, screams. conf: 1 - the highest burst "
        f"probability; max: that probability; sec: time at or over {align_config.BURST_THRESHOLD}; regions: where, in "
        "seconds from the chunk's start"
    )
    guide["scores.speaker"] = (
        "TitaNet, does the voice match the speaker. conf: closeness (cosine) to the speaker's average voice (0 for "
        "unknown); other: closeness to the nearest other speaker of the recording; nearest: that speaker"
    )
    guide["scores.speakers"] = (
        f"{common.checker_name(config)} (08), listening to this chunk alone: how many people talk in it. by: the "
        "model; count: speakers it hears for at "
        f"least {speaker_check_config.SPEAKER_CHECK_MIN_SEC} s; seconds: each one's time (the checker's own names, not "
        "the chunk's speaker); conf: the main voice's share of that time (1 = one voice); flagged: count of 2 or more "
        "(the chunk stays in the training set; dataset_train/flagged_speakers.csv lists them). Not part of confidence"
    )
    guide["recordings"] = (
        "every input recording: file, duration (seconds and minutes), speech_min (minutes SAVA calls speech), "
        "speech_level_db (median level of its speech, dBFS), speakers (minutes of chunks each)"
    )
    guide["chunk_settings, final_settings, speaker_check_settings"] = (
        "the settings the chunks were made and checked with (explained in each step's config.py in pipeline/scripts/)"
    )

    return guide


# ======================================================================================================================
# The fields made from the scores: weakest, notes, summary
# ======================================================================================================================

def weakest(config, chunk, how_many=2):
    """The `how_many` stages with the lowest conf, lowest first: {"speaker": 0.12, "align": 0.4}."""
    found = []
    for stage in finalize_config.CONFIDENCE_PARTS:
        conf = chunk.get("scores", {}).get(stage, {}).get("conf")
        if conf is not None:
            found.append((stage, conf))

    found.sort(key=lambda stage_and_conf: stage_and_conf[1])

    return dict(found[:how_many])


def notes(config, chunk):
    """Facts about a chunk in plain words, taken from its fields and scores."""
    scores = chunk.get("scores", {})
    out = []

    if chunk["speaker"].endswith("_" + common.UNKNOWN):
        out.append(f"speaker unknown: {common.diarizer_name(config)} gave this speech to nobody")

    if "text" in chunk and not chunk["text"]:
        out.append("no text: the ASR heard no words")

    for side in ("start", "end"):
        if chunk["cut"][side] == "forced":
            out.append(f"{side} is cut inside speech (no pause within reach)")

    overlap = scores.get("diarization", {}).get("overlap_sec")
    if overlap:
        out.append(f"two or more speakers at once for {overlap} s")

    if scores.get("asr", {}).get("loop"):
        out.append("Whisper loop: a word or phrase repeats")

    align = scores.get("align", {})

    if align.get("numbers"):
        pairs = []
        for number in align["numbers"]:
            pairs.append(f"{number['written']} -> {number['said']}")
        out.append("numbers as words: " + ", ".join(pairs))

    if align.get("fillers"):
        out.append("filler words: " + " ".join(align["fillers"]))

    if align.get("unreadable"):
        out.append("characters a TTS front end can't read: " + " ".join(align["unreadable"]))

    burst_seconds = scores.get("bursts", {}).get("sec")
    if burst_seconds:
        out.append(f"vocal burst (laugh, cough, sigh, ...) for {burst_seconds} s")

    speakers = scores.get("speakers", {})
    if speakers.get("flagged"):
        parts = []
        for speaker, seconds in speakers["seconds"].items():
            parts.append(f"{speaker} {seconds} s")
        out.append(f"{speakers.get('by', 'DiariZen')} hears {speakers['count']} speakers: " + ", ".join(parts))

    return out


def total_minutes(chunks):
    return round(sum(chunk["duration"] for chunk in chunks) / 60, 1)


def summary(chunks):
    """Counts for the top of metadata.json: chunks, minutes, train / val, why chunks were left out, per speaker."""
    out = {}
    out["chunks"] = len(chunks)
    out["minutes"] = total_minutes(chunks)

    if any("text" in chunk for chunk in chunks):
        out["with_text"] = sum(1 for chunk in chunks if chunk.get("text"))

    # After 07: how many chunks are in train, in val, and left out.
    if any("split" in chunk for chunk in chunks):
        out["train"] = sum(1 for chunk in chunks if chunk.get("split") == "train")
        out["val"] = sum(1 for chunk in chunks if chunk.get("split") == "val")
        out["left_out"] = sum(1 for chunk in chunks if chunk.get("split") is None)
        out["training_minutes"] = total_minutes([chunk for chunk in chunks if chunk.get("split")])

    # Why chunks were left out: every reason looks like "too short: 0.6 s < 1.0 s"; we count the part before ":".
    if any(chunk.get("excluded") for chunk in chunks):
        reasons = Counter()
        for chunk in chunks:
            for reason in chunk.get("excluded", []):
                reasons[reason.split(":")[0]] += 1
        out["left_out_because"] = dict(reasons.most_common())

    confidences = [chunk["confidence"] for chunk in chunks if chunk.get("confidence") is not None]
    if confidences:
        out["confidence_median"] = round(float(np.median(confidences)), 3)

    # Per speaker.
    speakers = {}
    for speaker in sorted({chunk["speaker"] for chunk in chunks}):
        theirs = [chunk for chunk in chunks if chunk["speaker"] == speaker]

        speakers[speaker] = {"chunks": len(theirs), "minutes": total_minutes(theirs)}

        their_confidences = [chunk["confidence"] for chunk in theirs if chunk.get("confidence") is not None]
        if their_confidences:
            speakers[speaker]["confidence_median"] = round(float(np.median(their_confidences)), 3)

    out["speakers"] = speakers

    return out


# ======================================================================================================================
# Putting it together
# ======================================================================================================================

def in_order(fields_of_something, order):
    """The same fields, the ones named in `order` first (in that order), then all the others."""
    ordered = {}

    for name in order:
        if name in fields_of_something:
            ordered[name] = fields_of_something[name]

    for name, value in fields_of_something.items():
        if name not in ordered:
            ordered[name] = value

    return ordered


def layout(config, meta):
    """metadata.json ready to save: the guide and the summary at the top, every chunk with time, weakest and notes."""
    chunks = []

    for chunk in meta.get("chunks", []):
        # A copy of the chunk without the fields this function makes (they are made again below).
        chunk = {name: value for name, value in chunk.items() if name not in MADE_BY_LAYOUT}
        upgrade(chunk)

        start = minutes_seconds(chunk["start"])
        end = minutes_seconds(chunk["end"])
        chunk["time"] = f"{start}-{end}"
        chunk["weakest"] = weakest(config, chunk)
        chunk["notes"] = notes(config, chunk)

        chunks.append(in_order(chunk, CHUNK_ORDER))

    result = {}
    result["about"] = ABOUT
    result["fields"] = fields(config)
    result["summary"] = summary(chunks)

    for name, value in meta.items():
        if name not in ("about", "fields", "summary", "chunks"):
            result[name] = value

    result["chunks"] = chunks

    return in_order(result, TOP_ORDER)


def dumps(data, width=118, indent=2, level=0):
    """
    JSON text that a person can read: a list or an object that fits in `width` characters stays on one line;
    a longer one gets one item per line.
    """
    one_line = json.dumps(data, ensure_ascii=False)

    is_container = isinstance(data, (dict, list))
    fits = len(one_line) + indent * level <= width

    if not is_container or not data or fits:
        return one_line

    inner_indent = " " * (indent * (level + 1))
    outer_indent = " " * (indent * level)

    lines = []
    if isinstance(data, dict):
        for key, value in data.items():
            key_text = json.dumps(key, ensure_ascii=False)
            lines.append(f"{inner_indent}{key_text}: {dumps(value, width, indent, level + 1)}")
        return "{\n" + ",\n".join(lines) + "\n" + outer_indent + "}"

    for value in data:
        lines.append(f"{inner_indent}{dumps(value, width, indent, level + 1)}")
    return "[\n" + ",\n".join(lines) + "\n" + outer_indent + "]"
