"""
07: speaker scores, one overall confidence, the guardrails, loudness and the manifests -> config.DATASET_TRAIN.

What happens, in order:

    1. TitaNet makes a "voice fingerprint" (an embedding) of every chunk; they are kept in config.CACHE_DIR/speakers.npz.
       Speakers of the same recording whose average voices are at least MERGE_SPEAKERS_MIN_COSINE close are joined into
       one (merge_speakers(): a diarizer can give one person two names); a joined chunk keeps its old name in
       "speaker_before_merge" (and its file name).
       A speaker's average voice = the duration-weighted mean of their chunks of at least MIN_EMB_SEC
       (without the chunk being scored: "leave one out").
       scores.speaker:  conf    = how close the chunk's voice is to its speaker's average voice (cosine, 0-1);
                                  0 for the "unknown" speaker of step 04, which is no one voice and has no average
                        other   = how close it is to the nearest other speaker of the same recording
                        nearest = that speaker

    2. confidence = the geometric mean of the "conf" of the stages in CONFIDENCE_PARTS (each counted as at least 0.01).

    3. The guardrails (finalize/config.py): a chunk goes into the training set only when it passes every check (guardrails()).
       A chunk that fails gets its reasons in "excluded", and stays in dataset/ (and in dataset_train/excluded.csv).

    4. dataset_train/ gets only the chunks that pass:
           chunks/*.wav     brought to TARGET_LUFS (never above PEAK_DBFS), 16-bit, 48 kHz
           train.txt        "chunks/<file>.wav|text|speaker" (VAL_SHARE of each speaker's chunks of 1.5-15 s go to val)
           val.txt
           metadata.json    their scores
           confidence.csv   least sure first
           excluded.csv     the chunks left out, and why

    5. dataset/metadata.json keeps every chunk, with its split (train / val / null) and its reasons.
"""

import csv
import os
import random
import re
import shutil
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import soundfile as sf
from tqdm.auto import tqdm

from .. import common
from . import config as finalize_config      # this step's settings (finalize/config.py)


# Whisper starts the line of a second speaker with a dash (– or —).
TWO_SPEAKERS = re.compile(r"(?:^|\s)[–—](?=\s|\w)")

# What a low score of each stage means, in words (used in the reasons).
MEANING = {
    "diarization": "the diarization unsure who speaks",   # guardrails() names the model (config.DIARIZER)
    "speech": "SAVA unsure it is speech",
    "boundaries": "an edge cuts through speech",
    "denoise": "much noise or music under the speech",
    "asr": "Whisper unsure of the words",
    "align": "the text does not match the audio",
    "speaker": "the voice does not match the speaker",
}

# The guardrail settings of finalize/config.py (saved in metadata.json with the training set).
GUARDRAILS = [
    "MIN_TRAIN_SEC", "MAX_OVERLAP_SEC", "MIN_DIAR_CONF", "MIN_SPEECH_CONF", "MIN_BOUNDARY_CONF", "MIN_DENOISE_CONF",
    "MIN_ASR_CONF", "MIN_ALIGN_CONF", "MAX_BURST_PROB", "MIN_SPEAKER_CONF", "MIN_CONFIDENCE",
]


# ======================================================================================================================
# The guardrails
# ======================================================================================================================

def guardrails(config, chunk):
    """
    Why a chunk may NOT go into the training set: ["reason: detail", ...].
    An empty list means it passed every check.
    """
    scores = chunk["scores"]
    reasons = []

    is_unknown = chunk["speaker"].endswith("_" + common.UNKNOWN)

    # ----- always checked -----
    if not chunk.get("text"):
        reasons.append("no text: the ASR heard no words")

    if is_unknown:
        reasons.append(f"speaker unknown: {common.diarizer_name(config)} gave this speech to nobody")

    # ----- checks with a setting -----
    if finalize_config.MIN_TRAIN_SEC is not None and chunk["duration"] < finalize_config.MIN_TRAIN_SEC:
        reasons.append(f"too short: {chunk['duration']} s < {finalize_config.MIN_TRAIN_SEC} s")

    overlap = scores["diarization"]["overlap_sec"]
    if finalize_config.MAX_OVERLAP_SEC is not None and overlap > finalize_config.MAX_OVERLAP_SEC:
        reasons.append(f"two speakers at once: {overlap} s")

    # ----- always checked -----
    if TWO_SPEAKERS.search(chunk.get("text") or ""):
        reasons.append("two speakers in the transcript: a dash")

    if scores.get("asr", {}).get("loop"):
        reasons.append("Whisper loop: a word or phrase repeats")

    align = scores.get("align", {})

    if align.get("fillers"):
        reasons.append("filler words: " + " ".join(align["fillers"]))

    if align.get("unreadable"):
        reasons.append("unreadable characters: " + " ".join(align["unreadable"]))

    # ----- checks with a setting -----
    bursts = scores.get("bursts", {})
    if finalize_config.MAX_BURST_PROB is not None and bursts.get("max", 0.0) >= finalize_config.MAX_BURST_PROB:
        reasons.append(f"vocal burst left in the speech: probability {bursts['max']}")

    # ----- always checked: the voice is closer to another speaker than to its own -----
    speaker = scores.get("speaker", {})
    if not is_unknown and speaker.get("other") is not None and speaker.get("conf") is not None:
        if speaker["other"] > speaker["conf"]:
            reasons.append(f"voice closer to another speaker: {speaker['nearest']} {speaker['other']} > own "
                           f"{speaker['conf']}")

    # ----- the minimum score of every stage -----
    minimums = [
        ("diarization", finalize_config.MIN_DIAR_CONF),
        ("speech", finalize_config.MIN_SPEECH_CONF),
        ("boundaries", finalize_config.MIN_BOUNDARY_CONF),
        ("denoise", finalize_config.MIN_DENOISE_CONF),
        ("asr", finalize_config.MIN_ASR_CONF),
        ("align", finalize_config.MIN_ALIGN_CONF),
        ("speaker", finalize_config.MIN_SPEAKER_CONF),
    ]

    for stage, minimum in minimums:
        if minimum is None:
            continue

        # For "unknown", these two are 0 by definition, and "speaker unknown" already says why.
        if is_unknown and stage in ("diarization", "speaker"):
            continue

        # What a low score means, in words; the diarization's names the model that diarized.
        meaning = MEANING[stage]
        if stage == "diarization":
            meaning = f"{common.diarizer_name(config)} unsure who speaks"

        conf = scores.get(stage, {}).get("conf")
        if conf is None or conf < minimum:
            reasons.append(f"{meaning}: {stage} {conf} < {minimum}")

    if finalize_config.MIN_CONFIDENCE is not None and (chunk.get("confidence") or 0.0) < finalize_config.MIN_CONFIDENCE:
        reasons.append(f"low confidence: {chunk.get('confidence')} < {finalize_config.MIN_CONFIDENCE}")

    return reasons


# ======================================================================================================================
# Speakers: TitaNet
# ======================================================================================================================

def embeddings(config, chunks):
    """{chunk key: voice fingerprint (a unit vector)} of every chunk: from the cache, plus TitaNet for the new ones."""
    import torch

    cache_path = config.CACHE_DIR / "speakers.npz"

    known = {}
    if cache_path.exists() and not config.FORCE:
        saved = np.load(cache_path)
        for key, embedding in zip(saved["keys"], saved["embs"]):
            known[str(key)] = embedding

    # The chunks without a fingerprint yet, shortest first (so a batch holds chunks of similar length).
    to_do = [chunk for chunk in chunks if common.chunk_key(chunk) not in known]
    to_do.sort(key=lambda chunk: chunk["duration"])

    minutes_to_do = sum(chunk["duration"] for chunk in to_do) / 60
    print(f"voice embeddings: {len(chunks) - len(to_do)} cached, {len(to_do)} to compute ({minutes_to_do:.1f} min of audio)")

    if to_do:
        from nemo.collections.asr.models import EncDecSpeakerLabelModel

        device = torch.device(config.DEVICE)
        titanet = EncDecSpeakerLabelModel.from_pretrained(finalize_config.SPEAKER_MODEL).eval().to(device)

        # Batches of up to 64 chunks or 300 s of audio.
        batches = []
        current = []
        for chunk in to_do:
            current_seconds = sum(other["duration"] for other in current)
            if current and (len(current) == 64 or current_seconds + chunk["duration"] > 300):
                batches.append(current)
                current = []
            current.append(chunk)
        batches.append(current)

        with torch.inference_mode():
            for batch in tqdm(batches, desc="TitaNet"):
                audios = []
                for chunk in batch:
                    samples, sample_rate = sf.read(str(config.DATASET / chunk["file"]), dtype="float32")
                    audios.append(common.resample16(samples, sample_rate))

                # All the chunks of the batch in one tensor, padded with zeros (each at least 0.5 s).
                lengths = torch.tensor([max(len(audio), 8000) for audio in audios], device=device)
                signal = torch.zeros(len(audios), int(lengths.max()), device=device)
                for i, audio in enumerate(audios):
                    signal[i, :len(audio)] = torch.from_numpy(audio)

                _, batch_embeddings = titanet.forward(input_signal=signal, input_signal_length=lengths)
                batch_embeddings = torch.nn.functional.normalize(batch_embeddings.float(), dim=-1).cpu().numpy()

                for chunk, embedding in zip(batch, batch_embeddings):
                    known[common.chunk_key(chunk)] = embedding

        # Save the cache (through a temporary file).
        keys = sorted(known)
        temporary = cache_path.with_name("speakers.tmp.npz")
        np.savez(temporary, keys=np.array(keys), embs=np.stack([known[key] for key in keys]))
        os.replace(temporary, cache_path)

    found = {}
    for chunk in chunks:
        found[common.chunk_key(chunk)] = known[common.chunk_key(chunk)]
    return found


def cosine(embedding, average):
    """
    How close a voice (a unit vector) is to an average voice (not normalized): the cosine of the angle between them.
    None when the average is empty.
    """
    norm = float(np.linalg.norm(average))
    if norm > 1e-6:
        return float(embedding @ average) / norm
    return None


def average_voice(config, chunks, fingerprints, speaker):
    """The duration-weighted sum of a speaker's fingerprints, over their chunks of at least MIN_EMB_SEC (or None)."""
    total = None
    for chunk in chunks:
        if chunk["speaker"] == speaker and chunk["duration"] >= finalize_config.MIN_EMB_SEC:
            weighted = fingerprints[common.chunk_key(chunk)] * chunk["duration"]
            if total is None:
                total = weighted
            else:
                total = total + weighted
    return total


def merge_speakers(config, chunks, fingerprints):
    """
    Joins the speakers of the same recording whose average voices are at least MERGE_SPEAKERS_MIN_COSINE close
    (a diarizer gave one person two names). Changes chunk["speaker"] in place; the old name goes to
    "speaker_before_merge". Returns the merges: [(recording, kept name, joined name, cosine), ...].
    """
    # Start from the diarizer's own names every time, so a changed setting gives a fresh result.
    for chunk in chunks:
        if "speaker_before_merge" in chunk:
            chunk["speaker"] = chunk.pop("speaker_before_merge")

    if finalize_config.MERGE_SPEAKERS_MIN_COSINE is None:
        return []

    # Every speaker that has an average voice ("unknown" is no one voice).
    speakers = []
    for chunk in chunks:
        speaker = chunk["speaker"]
        if speaker not in speakers and not speaker.endswith("_" + common.UNKNOWN):
            speakers.append(speaker)

    totals = {}
    seconds = {}
    for speaker in speakers:
        total = average_voice(config, chunks, fingerprints, speaker)
        if total is not None:
            totals[speaker] = total
            seconds[speaker] = sum(chunk["duration"] for chunk in chunks if chunk["speaker"] == speaker)

    # Join the closest pair of the same recording, again and again, while it is close enough.
    merges = []
    new_name = {}
    while True:
        best = None
        names = sorted(totals)
        for i, first in enumerate(names):
            for second in names[i + 1:]:
                if first[:3] != second[:3]:          # "001_speaker_0"[:3] = the recording
                    continue
                closeness = cosine(totals[first] / np.linalg.norm(totals[first]), totals[second])
                if best is None or closeness > best[0]:
                    best = (closeness, first, second)

        if best is None or best[0] < finalize_config.MERGE_SPEAKERS_MIN_COSINE:
            break

        # The speaker with more speech keeps its name.
        closeness, first, second = best
        if seconds[first] >= seconds[second]:
            kept, joined = first, second
        else:
            kept, joined = second, first

        totals[kept] = totals[kept] + totals.pop(joined)
        seconds[kept] = seconds[kept] + seconds.pop(joined)
        merges.append((kept[:3], kept, joined, round(closeness, 3)))

        # Every name that pointed at the joined speaker now points at the kept one.
        new_name[joined] = kept
        for old, name in new_name.items():
            if name == joined:
                new_name[old] = kept

    for chunk in chunks:
        if chunk["speaker"] in new_name:
            chunk["speaker_before_merge"] = chunk["speaker"]
            chunk["speaker"] = new_name[chunk["speaker"]]

    return merges


def print_merges(merges, chunks):
    """Which speakers were joined, and how many chunks changed name."""
    changed = sum(1 for chunk in chunks if "speaker_before_merge" in chunk)
    print(f"speakers joined as one voice: {len(merges)} merges, {changed} chunks renamed")
    for recording, kept, joined, closeness in merges:
        print(f"    {joined} -> {kept} (cosine {closeness})")


def speaker_scores(config, chunks, fingerprints):
    """Sets scores.speaker of every chunk (see the top of this file)."""
    # The names of the "unknown" speakers: they are no one voice, so they get no average voice.
    unknown = {chunk["speaker"] for chunk in chunks if chunk["speaker"].endswith("_" + common.UNKNOWN)}

    # Every speaker's duration-weighted sum of the fingerprints of their long chunks.
    total = defaultdict(float)
    for chunk in chunks:
        if chunk["duration"] >= finalize_config.MIN_EMB_SEC and chunk["speaker"] not in unknown:
            total[chunk["speaker"]] = total[chunk["speaker"]] + fingerprints[common.chunk_key(chunk)] * chunk["duration"]

    for chunk in chunks:
        fingerprint = fingerprints[common.chunk_key(chunk)]
        speaker = chunk["speaker"]

        # How close it is to its own speaker's average voice, without the chunk itself.
        if speaker in unknown:
            own = 0.0
        else:
            own = None

        if speaker in total:
            if chunk["duration"] >= finalize_config.MIN_EMB_SEC:
                without_this_chunk = total[speaker] - fingerprint * chunk["duration"]
            else:
                without_this_chunk = total[speaker] - 0
            own = cosine(fingerprint, without_this_chunk)

        # How close it is to every other speaker of the same recording (the first 3 characters: "001").
        others = {}
        for other_speaker, other_total in total.items():
            if other_speaker != speaker and other_speaker[:3] == speaker[:3]:
                closeness = cosine(fingerprint, other_total)
                if closeness is not None:
                    others[other_speaker] = closeness

        if others:
            nearest = max(others, key=others.get)
        else:
            nearest = None

        if own is None:
            conf = None
        else:
            conf = round(min(max(own, 0.0), 1.0), 3)

        if nearest:
            other = round(others[nearest], 3)
        else:
            other = None

        chunk["scores"]["speaker"] = {"conf": conf, "other": other, "nearest": nearest}


# ======================================================================================================================
# Loudness
# ======================================================================================================================

def normalize(config, chunk, out_folder):
    """Writes the chunk at TARGET_LUFS (never above PEAK_DBFS) as a 16-bit wav. Returns the gain in dB."""
    import pyloudnorm

    samples, sample_rate = sf.read(str(config.DATASET / chunk["file"]), dtype="float32")
    assert sample_rate == config.SAMPLE_RATE, (chunk["file"], sample_rate)        # never resampled

    # BS.1770 loudness needs at least 400 ms of audio.
    if len(samples) >= 0.4 * sample_rate:
        loudness = pyloudnorm.Meter(sample_rate).integrated_loudness(samples)
    else:
        loudness = -np.inf

    peak = float(np.abs(samples).max()) or 1e-9

    if np.isfinite(loudness):
        gain = finalize_config.TARGET_LUFS - loudness
    else:
        gain = 0.0

    # No sample above PEAK_DBFS.
    gain = min(gain, finalize_config.PEAK_DBFS - 20 * np.log10(peak))

    louder = np.clip(samples * np.float32(10 ** (gain / 20)), -1.0, 1.0)
    sf.write(str(out_folder / chunk["file"]), louder, sample_rate, subtype="PCM_16")

    return round(float(gain), 2)


# ======================================================================================================================
# Running the stage
# ======================================================================================================================

def run(config):
    meta = common.load_metadata(config)
    chunks = meta["chunks"]

    missing = Counter()
    for chunk in chunks:
        for stage in finalize_config.CONFIDENCE_PARTS:
            if stage != "speaker" and stage not in chunk["scores"]:
                missing[stage] += 1
    if missing:
        print(f"WARNING: chunks without some stage scores (run 05 and 06 first?): {dict(missing)}")

    # 1. Voice fingerprints, the speakers that are one voice joined, then the speaker scores.
    fingerprints = embeddings(config, chunks)
    merges = merge_speakers(config, chunks, fingerprints)
    print_merges(merges, chunks)
    speaker_scores(config, chunks, fingerprints)

    # 2. and 3. Confidence and guardrails.
    for chunk in chunks:
        stage_confs = [chunk["scores"].get(stage, {}).get("conf") for stage in finalize_config.CONFIDENCE_PARTS]
        chunk["confidence"] = common.geometric_mean(stage_confs)
        chunk["excluded"] = guardrails(config, chunk)
        chunk.pop("gain_db", None)

    passed = [chunk for chunk in chunks if not chunk["excluded"]]

    # Train / val: VAL_SHARE of every speaker's chunks of 1.5-15 s go to val.
    rng = random.Random(finalize_config.SEED)
    val = set()
    for speaker in sorted({chunk["speaker"] for chunk in passed}):
        theirs = [chunk for chunk in passed if chunk["speaker"] == speaker]
        fitting = sorted(chunk["file"] for chunk in theirs if 1.5 <= chunk["duration"] <= 15)
        how_many = min(round(finalize_config.VAL_SHARE * len(theirs)), len(fitting))
        val |= set(rng.sample(fitting, how_many))

    for chunk in chunks:
        if chunk["excluded"]:
            chunk["split"] = None
        elif chunk["file"] in val:
            chunk["split"] = "val"
        else:
            chunk["split"] = "train"

    # 4. The training set, written into a temporary folder first.
    temporary = config.DATASET_TRAIN.with_name(config.DATASET_TRAIN.name + ".tmp")
    shutil.rmtree(temporary, ignore_errors=True)
    (temporary / "chunks").mkdir(parents=True)

    # Loudness: 8 chunks at the same time.
    with ThreadPoolExecutor(8) as pool:
        gains = pool.map(lambda chunk: normalize(config, chunk, temporary), passed)
        for chunk, gain in zip(passed, tqdm(gains, total=len(passed), desc="loudness")):
            chunk["gain_db"] = gain

    settings = {
        "TARGET_LUFS": finalize_config.TARGET_LUFS,
        "PEAK_DBFS": finalize_config.PEAK_DBFS,
        "VAL_SHARE": finalize_config.VAL_SHARE,
        "SEED": finalize_config.SEED,
        "MIN_EMB_SEC": finalize_config.MIN_EMB_SEC,
        "MERGE_SPEAKERS_MIN_COSINE": finalize_config.MERGE_SPEAKERS_MIN_COSINE,
        "CONFIDENCE_PARTS": finalize_config.CONFIDENCE_PARTS,
    }
    for name in GUARDRAILS:
        settings[name] = getattr(finalize_config, name)

    training_meta = {name: value for name, value in meta.items() if name != "chunks"}
    training_meta["chunks"] = passed
    training_meta["final_settings"] = settings
    common.save_metadata(config, training_meta, path=temporary / "metadata.json")

    for split in ("train", "val"):
        lines = []
        for chunk in passed:
            if chunk["split"] == split:
                text = chunk["text"].replace("|", " ")
                lines.append(f"{chunk['file']}|{text}|{chunk['speaker']}\n")
        (temporary / f"{split}.txt").write_text("".join(lines), encoding="utf-8")

    def confidence_or_minus_one(chunk):
        if chunk["confidence"] is None:
            return -1
        return chunk["confidence"]

    with open(temporary / "confidence.csv", "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["file", "speaker", "duration", "confidence", *finalize_config.CONFIDENCE_PARTS, "text"])
        for chunk in sorted(passed, key=confidence_or_minus_one):
            stage_confs = [chunk["scores"].get(stage, {}).get("conf") for stage in finalize_config.CONFIDENCE_PARTS]
            writer.writerow([chunk["file"], chunk["speaker"], chunk["duration"], chunk["confidence"], *stage_confs,
                             chunk["text"]])

    with open(temporary / "excluded.csv", "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["file (in ../dataset/)", "speaker", "duration", "confidence", "reasons", "text"])
        left_out = [chunk for chunk in chunks if chunk["excluded"]]
        for chunk in sorted(left_out, key=lambda chunk: chunk["file"]):
            writer.writerow([chunk["file"], chunk["speaker"], chunk["duration"], chunk["confidence"],
                             "; ".join(chunk["excluded"]), chunk.get("text", "")])

    # The finished folder replaces the old training set.
    shutil.rmtree(config.DATASET_TRAIN, ignore_errors=True)
    os.replace(temporary, config.DATASET_TRAIN)

    # 5. dataset/metadata.json: every chunk, with its split and reasons.
    meta["final_settings"] = settings
    common.save_metadata(config, meta)

    summary(config, chunks)


def minutes(chunks):
    return sum(chunk["duration"] for chunk in chunks) / 60


def summary(config, chunks):
    """Prints what went into the training set, why the rest was left out, and the minutes per speaker."""
    passed = [chunk for chunk in chunks if not chunk["excluded"]]

    n_train = sum(1 for chunk in chunks if chunk["split"] == "train")
    n_val = sum(1 for chunk in chunks if chunk["split"] == "val")
    print(f"\n{config.DATASET_TRAIN.name}: {len(passed)} of {len(chunks)} chunks pass the guardrails, "
          f"{minutes(passed):.1f} of {minutes(chunks):.1f} min, {config.SAMPLE_RATE} Hz; train {n_train}, val {n_val}")

    # Every reason looks like "too short: 0.6 s < 1.0 s": count the part before ":".
    reasons = Counter()
    only_reason = Counter()
    for chunk in chunks:
        for reason in chunk["excluded"]:
            reasons[reason.split(":")[0]] += 1
        if len(chunk["excluded"]) == 1:
            only_reason[chunk["excluded"][0].split(":")[0]] += 1

    print(f"left out: {len(chunks) - len(passed)} chunks, {minutes(chunks) - minutes(passed):.1f} min. Reasons "
          "(a chunk may have several; 'only' = the chunk's one reason, so relaxing it would let the chunk in):")
    for reason, count in reasons.most_common():
        print(f"  {reason:42} {count:4d} chunks, only {only_reason.get(reason, 0):3d}")

    confidences = np.array([chunk["confidence"] for chunk in passed if chunk["confidence"] is not None])
    if len(confidences):
        print(f"confidence of the training set, percentiles 5/25/50/75: "
              f"{np.round(np.percentile(confidences, [5, 25, 50, 75]), 3)}")

    print(f"{'speaker':16} {'train min':>9} {'chunks':>7} {'left out':>9} {'median confidence':>18}")
    for speaker in sorted({chunk["speaker"] for chunk in chunks}):
        theirs = [chunk for chunk in passed if chunk["speaker"] == speaker]
        left_out = sum(1 for chunk in chunks if chunk["speaker"] == speaker and chunk["excluded"])
        their_confidences = [chunk["confidence"] for chunk in theirs if chunk["confidence"] is not None]

        if their_confidences:
            median = np.median(their_confidences)
        else:
            median = float("nan")

        print(f"{speaker:16} {minutes(theirs):9.1f} {len(theirs):7d} {left_out:9d} {median:18.3f}")

    print(f"the chunks left out and why: {config.DATASET_TRAIN / 'excluded.csv'}")
