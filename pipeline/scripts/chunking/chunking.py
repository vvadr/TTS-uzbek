"""
08: cut the recordings into chunks. (The old logic of 2026-11-30, until 08 is rewritten to cut around the
    words of 07 and the sounds of 04.)

    DiariZen (step 02) says WHO speaks WHEN: its turns are the speech.
    The chunks are cut out of the denoised recording (step 01), at its quietest moments.
    (SAVA, the speech / non-speech model, runs at the end of the pipeline now: step 08.)

Everything here works on a grid of 10 ms "frames" (100 frames = 1 second).

How a recording is cut, step by step (each step is one function below; the notebook 07_chunk calls them):

    0. inputs           DiariZen's turns (02's RTTM) on the 10 ms grid: 1 where a speaker talks, 0 elsewhere.

    1. find_speech      Which frames are speech: the frames where DiariZen has somebody talking.
                        Pauses shorter than MIN_PAUSE_SEC are filled in; "speech" shorter than MIN_SPEECH_SEC is dropped.

    2. label_speakers   Who speaks in every speech frame: of the speakers DiariZen has talking there, the first one.
                        A frame where DiariZen has nobody (a short pause that step 1 filled in) takes the speaker of the
                        nearest frame where it has somebody.
                        A change of speaker shorter than MIN_SPEAKER_SEC is ignored (the diarization flickering).

    3. find_stretches   A stretch is one speaker's speech, across its pauses, until the speaker changes
                        (or a pause of ALWAYS_CUT_PAUSE_SEC or more, when that is set).

    4. split_stretch    A stretch longer than MAX_CHUNK_SEC is cut, from its start, but ONLY at a pause of
                        MAX_PAUSE_SEC or more: the best one that keeps the piece at most MAX_CHUNK_SEC long, and when
                        there is none, the first one after that. A pause's score = its length in seconds
                        + QUIET_WEIGHT x how silent its quietest moment is. No piece is left shorter than MIN_CHUNK_SEC.
                        With no such pause at all, the stretch is not cut (never inside speech, never at a short pause).

    5. place_edges      Where every chunk starts and ends exactly. Pauses are not always silent (in a close-miked
                        podcast the breaths are almost as loud as speech), so an edge goes out from the chunk's speech
                        to the first silent frame of the clean audio (SILENCE_DB under the speech level), past a breath
                        if needed but at most MAX_EDGE_SEC, and keeps up to EDGE_PAD_SEC of that silence. With no silent
                        frame within reach it goes to the quietest frame. Two chunks that share a pause each stay on
                        their side of its quietest frame. Where one chunk ends and the next begins with no pause
                        (a change of speaker, a forced cut), the cut moves to the quietest frame within CUT_SEARCH_SEC.

"level" below means: the loudness of the clean audio in every 10 ms frame (smoothed over 30 ms), in dB under the
recording's median speech level. (metadata.json: recordings.<number>.speech_level_db is that median, in dBFS.)

The scores of every chunk, each with a "conf" from 0 to 1:

    diarization  conf: the share of the chunk's speech frames where DiariZen has the chunk's speaker talking;
                 other: the highest such share of any other speaker; overlap_sec: time with 2+ speakers at once
    boundaries   conf: the lower of (1 - is its first or last 10 ms speech) and how silent its louder edge is
                 (0 at speech level, 1 at SILENCE_DB under it);
                 edge_db: {start, end} level of the first and last 10 ms
    denoise      conf: the share of the original sound that the Voice Isolator kept as voice, in the chunk's speech;
                 snr_db: kept voice / removed sound, in dB

Every chunk also has cut = {start, end}, how it starts and ends:
    start / end = the recording's start / end; speaker = another speaker before / after; pause = a pause of
    MAX_PAUSE_SEC or more, where one speaker's speech longer than MAX_CHUNK_SEC was cut; long_pause = a pause of
    ALWAYS_CUT_PAUSE_SEC or more (only when that is set). (Until 2026-12-03 there was also "forced", a cut inside
    speech: it is not made any more.)
"""

from collections import Counter

import numpy as np

from .. import common
from ..common import FRAMES_PER_SECOND

# This step's settings (chunking/config.py).
from . import config as chunking_config


# The speaker number we use for speech that the diarization gave to nobody.
UNKNOWN_SPEAKER = -2

# speech_prob is 1 where DiariZen has somebody talking and 0 elsewhere, so any threshold between 0 and 1 is the same.
SPEECH_THRESHOLD = 0.5


# ======================================================================================================================
# Small helpers
# ======================================================================================================================

def frames(seconds):
    """How many 10 ms frames `seconds` is (at least 1)."""
    return max(1, int(round(seconds * FRAMES_PER_SECOND)))


def speaker_order(name):
    """
    Sorts speaker names by their number, not as text: speaker_2 before speaker_10 (and "001_speaker_2" before
    "001_speaker_10"). A name without a number at the end (such as "001_unknown") comes last.
    """
    last_part = name.split("_")[-1]
    if last_part.isdigit():
        return (0, int(last_part))
    return (1, 0)


def loudness(samples, sample_rate, n_frames):
    """
    The level of every 10 ms frame of the audio in dB (0 dB = full scale), smoothed over 30 ms.
    Returns n_frames values.
    """
    samples_per_frame = sample_rate // FRAMES_PER_SECOND
    full_frames = min(n_frames, len(samples) // samples_per_frame)

    # The power (mean of the squared samples) of every full frame.
    # (einsum multiplies every row by itself and adds it up, without making a big copy of the audio.)
    rows = samples[:full_frames * samples_per_frame].reshape(full_frames, samples_per_frame)
    power = np.zeros(n_frames)
    power[:full_frames] = np.einsum("ij,ij->i", rows, rows, dtype=np.float64) / samples_per_frame

    # The last frame, if the audio ends in the middle of it.
    leftover = samples[full_frames * samples_per_frame:]
    if full_frames < n_frames and len(leftover) > 0:
        power[full_frames] = float(np.mean(leftover.astype(np.float64) ** 2))

    # Smooth over 3 frames (30 ms), then turn the power into dB.
    power = np.convolve(power, np.ones(3) / 3, mode="same")

    return 10 * np.log10(power + 1e-10)


def speech_samples(is_speech, samples_per_frame, n_samples):
    """
    True for every sample of a chunk that lies in a speech frame (is_speech has one value per frame of the chunk).
    Returns n_samples values. The denoise score is measured on these samples only.
    """
    is_speech_sample = np.repeat(np.asarray(is_speech, dtype=bool), samples_per_frame)
    is_speech_sample = np.pad(is_speech_sample, (0, max(0, n_samples - len(is_speech_sample))))[:n_samples]
    return is_speech_sample


def level_db(samples):
    """The level of some samples in dB (0 dB = full scale)."""
    if len(samples) == 0:
        return -100.0

    power = float(np.mean(np.square(samples, dtype=np.float64)))
    return 10 * np.log10(power + 1e-10)


def how_silent(level, silence_db):
    """
    How silent a level is (in dB under the speech level), from 0 to 1:
    0 = as loud as speech (or louder), 1 = silence_db or more under it.
    """
    return float(np.clip(-float(level) / silence_db, 0.0, 1.0))


def find_edge(level, side, speech_edge, limit, pad, silence_db):
    """
    Where one edge of a chunk goes (step 5).

    side "end":    the speech ends at frame speech_edge (that frame is no longer speech).
                   We look at the frames speech_edge ... limit-1. Returns the chunk's end frame.
    side "start":  the speech starts at frame speech_edge.
                   We look at the frames limit ... speech_edge-1, nearest the speech first. Returns the chunk's first frame.

    Going away from the speech, the edge goes to the first silent frame, plus up to `pad` frames of the silence after it.
    With no silent frame at all, it goes to the quietest frame.
    """
    if side == "end":
        looked_at = level[speech_edge:max(limit, speech_edge)]
    else:
        looked_at = level[min(limit, speech_edge):speech_edge][::-1]      # reversed: nearest the speech first

    if len(looked_at) == 0:
        return speech_edge

    is_silent = looked_at <= -silence_db

    if is_silent.any():
        first_silent = int(np.argmax(is_silent))

        # How long the silence lasts from there: until the first frame that is not silent.
        not_silent_later = np.flatnonzero(~is_silent[first_silent:])
        if len(not_silent_later) > 0:
            silence_length = int(not_silent_later[0])
        else:
            silence_length = len(looked_at) - first_silent

        steps_away = first_silent + min(pad, silence_length)
    else:
        steps_away = int(np.argmin(looked_at))

    if side == "end":
        return speech_edge + steps_away

    return speech_edge - steps_away


# ======================================================================================================================
# Steps 1-3: speech, speakers, stretches
# ======================================================================================================================

def find_speech(speech_prob, threshold, min_speech, min_pause):
    """
    Step 1: True for every frame that is speech.
    Pauses shorter than min_pause frames are filled in; speech shorter than min_speech frames is dropped.
    """
    is_speech = speech_prob >= threshold

    # Fill in the short pauses inside speech (not at the very start or end of the recording).
    for start, end in common.runs(~is_speech):
        is_inside = start > 0 and end < len(is_speech)
        if is_inside and end - start < min_pause:
            is_speech[start:end] = True

    # Drop the short bits of "speech".
    for start, end in common.runs(is_speech):
        if end - start < min_speech:
            is_speech[start:end] = False

    return is_speech


def smooth_labels(labels, min_run):
    """
    Removes speaker flicker: a run of one label shorter than min_run frames takes the label of its longer neighbour.
    The shortest run is fixed first, again and again, until every run is long enough (or only one run is left).
    """
    labels = labels.copy()

    while True:
        # Where the label changes, so where every run starts and ends.
        changes = np.flatnonzero(np.diff(labels)) + 1
        if len(changes) == 0:
            return labels

        starts = np.concatenate([[0], changes])
        ends = np.concatenate([changes, [len(labels)]])
        lengths = ends - starts

        shortest = int(np.argmin(lengths))
        if lengths[shortest] >= min_run:
            return labels

        # Its longer neighbour (on a tie, the one before it).
        if shortest > 0:
            length_before = lengths[shortest - 1]
        else:
            length_before = -1

        if shortest + 1 < len(lengths):
            length_after = lengths[shortest + 1]
        else:
            length_after = -1

        if length_before >= length_after:
            neighbour = shortest - 1
        else:
            neighbour = shortest + 1

        labels[starts[shortest]:ends[shortest]] = labels[starts[neighbour]]


def nearest_known_frames(start, end, known):
    """
    For every frame from `start` to `end - 1`: the nearest frame in that range where `known` is True.
    When one before and one after are equally near, the one before wins.
    """
    count = end - start

    # The last known frame at or before every frame (None: there is none yet).
    known_before = [None] * count
    latest = None
    for i in range(count):
        if known[start + i]:
            latest = start + i
        known_before[i] = latest

    # The first known frame at or after every frame (None: there is none).
    known_after = [None] * count
    soonest = None
    for i in range(count - 1, -1, -1):
        if known[start + i]:
            soonest = start + i
        known_after[i] = soonest

    nearest = []
    for i in range(count):
        frame = start + i
        before = known_before[i]
        after = known_after[i]

        if before is None:
            nearest.append(after)
        elif after is None:
            nearest.append(before)
        elif after - frame < frame - before:
            nearest.append(after)
        else:
            nearest.append(before)

    return np.array(nearest)


def label_speakers(probs, active, is_speech, min_run):
    """
    Step 2: the speaker of every frame. A speaker number for speech, UNKNOWN_SPEAKER for speech the diarization gave to
    nobody, -1 for frames that are not speech.

    probs:  [speakers, frames]  the probability that each speaker talks (DiariZen: 1 or 0).
    active: [speakers, frames]  True where the RTTM (DiariZen's list of turns) has that speaker talking.
    """
    # The best speaker of every frame. A speaker the RTTM has talking always beats one it hasn't:
    # True counts as 1, which is more than any probability. Where two talk at once, the lower number wins.
    best = np.argmax(probs + active, axis=0)

    # The frames where the RTTM has somebody talking.
    known = active.any(axis=0)

    labels = np.full(len(is_speech), -1, np.int32)

    for start, end in common.runs(is_speech):
        if not known[start:end].any():
            labels[start:end] = UNKNOWN_SPEAKER
            continue

        # Every frame takes the best speaker of the nearest frame where the RTTM has somebody.
        nearest = nearest_known_frames(start, end, known)
        labels[start:end] = smooth_labels(best[nearest], min_run)

    return labels


def find_stretches(is_speech, labels, always_cut_pause=None):
    """
    Step 3: [(speaker, [(start, end), ...]), ...], one speaker's runs of speech, in order.
    A new stretch starts where the speaker changes; the pauses of one speaker stay inside the stretch.
    always_cut_pause (frames, or None): a pause at least this long also starts a new stretch.
    """
    stretches = []

    for start, end in common.runs(is_speech):
        piece = labels[start:end]

        # Inside one run of speech, the speaker may change: split it there.
        changes = np.flatnonzero(np.diff(piece)) + 1
        part_starts = np.concatenate([[0], changes])
        part_ends = np.concatenate([changes, [end - start]])

        for part_start, part_end in zip(part_starts, part_ends):
            speaker = int(piece[part_start])
            run_start = start + int(part_start)
            run_end = start + int(part_end)

            # Same speaker as the stretch before: the stretch goes on, whatever the pause
            # (unless the pause is at least always_cut_pause, when that is set).
            if stretches:
                last_speaker, last_runs = stretches[-1]
                pause = run_start - last_runs[-1][1]

                pause_always_cuts = always_cut_pause is not None and pause >= always_cut_pause

                if last_speaker == speaker and not pause_always_cuts:
                    last_runs.append((run_start, run_end))
                    continue

            stretches.append((speaker, [(run_start, run_end)]))

    return stretches


# ======================================================================================================================
# Step 4: cutting long stretches
# ======================================================================================================================

def split_stretch(speech_runs, level, max_len, min_len, cut_pause):
    """
    Step 4: cuts one stretch that is longer than max_len frames, but only at pauses of at least cut_pause frames.

    speech_runs: the stretch's runs of speech [(start, end), ...]; the pauses are the gaps between them.
    Returns [(start, end, how_it_starts, how_it_ends), ...]. "edge" means: decided later, in plan().

    It goes from the start: while what is left is longer than max_len, it ends the piece at a pause of at least
    cut_pause frames that leaves at least min_len after it:
        - the best such pause between min_len and max_len further on (the piece stays at most max_len long);
        - when there is none, the first such pause further on (the piece is then longer than max_len);
        - when there is no such pause at all, it stops: the rest stays one piece, however long.
    """
    assert max_len >= 2 * min_len, "MAX_CHUNK_SEC - 2 x MAX_EDGE_SEC must be at least 2 x MIN_CHUNK_SEC"

    start = speech_runs[0][0]
    end = speech_runs[-1][1]

    # The pauses inside the stretch that are long enough to cut at: (pause start, pause end).
    pauses = []
    for (_, run_end), (next_run_start, _) in zip(speech_runs, speech_runs[1:]):
        if next_run_start - run_end >= cut_pause:
            pauses.append((run_end, next_run_start))

    def pause_score(pause):
        pause_start, pause_end = pause

        length_seconds = (pause_end - pause_start) / FRAMES_PER_SECOND
        silence = how_silent(level[pause_start:pause_end].min(), chunking_config.SILENCE_DB)

        score = length_seconds + chunking_config.QUIET_WEIGHT * silence

        # On a tie, the later pause wins.
        return score, pause_start

    pieces = []
    how_it_starts = "edge"

    while end - start > max_len:
        # The long pauses where this piece could end: after start, and leaving at least min_len after them.
        in_reach = []          # ... that keep the piece at most max_len long
        further_on = []        # ... that make it longer (used only when there is none in reach)
        for pause in pauses:
            piece_length = pause[0] - start
            length_left_after = end - pause[1]

            if piece_length < min_len or length_left_after < min_len:
                continue

            if piece_length <= max_len:
                in_reach.append(pause)
            else:
                further_on.append(pause)

        if in_reach:
            pause_start, pause_end = max(in_reach, key=pause_score)
        elif further_on:
            pause_start, pause_end = further_on[0]          # the first one: the piece gets as little too long as can be
        else:
            break                                           # no long pause left: the rest is not cut

        pieces.append((start, pause_start, how_it_starts, "pause"))
        start = pause_end
        how_it_starts = "pause"

    pieces.append((start, end, how_it_starts, "edge"))

    return pieces


# ======================================================================================================================
# Step 5: the exact edges, and the whole plan of one recording
# ======================================================================================================================

def place_edges(chunks, level, n_frames):
    """
    Step 5: sets "start_frame" and "end_frame" of every planned chunk, at quiet moments.
    `chunks` are in order and their speech does not overlap.
    """
    pad = int(round(chunking_config.EDGE_PAD_SEC * FRAMES_PER_SECOND))
    reach = frames(chunking_config.MAX_EDGE_SEC)
    search = frames(chunking_config.CUT_SEARCH_SEC)
    silence_db = chunking_config.SILENCE_DB

    for i, chunk in enumerate(chunks):
        is_first = i == 0
        is_last = i == len(chunks) - 1

        if is_first:
            limit = max(0, chunk["speech_start"] - reach)
            chunk["start_frame"] = find_edge(level, "start", chunk["speech_start"], limit, pad, silence_db)

        if is_last:
            limit = min(n_frames, chunk["speech_end"] + reach)
            chunk["end_frame"] = find_edge(level, "end", chunk["speech_end"], limit, pad, silence_db)
            break

        following = chunks[i + 1]

        if following["speech_start"] <= chunk["speech_end"]:
            # No pause between the two chunks: cut at the quietest frame near the change.
            lowest = max(chunk["start_frame"] + 1, chunk["speech_end"] - search)
            highest = min(following["speech_end"] - 1, following["speech_start"] + search)

            if highest > lowest:
                cut = lowest + int(np.argmin(level[lowest:highest + 1]))
            else:
                cut = lowest

            chunk["end_frame"] = cut
            following["start_frame"] = cut

        else:
            # A pause between them: each chunk's edge stays on its side of the pause's quietest frame.
            pause = level[chunk["speech_end"]:following["speech_start"]]
            quietest = chunk["speech_end"] + int(np.argmin(pause))

            limit = min(quietest, chunk["speech_end"] + reach)
            chunk["end_frame"] = find_edge(level, "end", chunk["speech_end"], limit, pad, silence_db)

            limit = max(quietest, following["speech_start"] - reach)
            following["start_frame"] = find_edge(level, "start", following["speech_start"], limit, pad, silence_db)


def speech_around(is_speech):
    """
    Two lists, one value per frame:
        last_speech[f]  the last speech frame at or before f (-1: none)
        next_speech[f]  the first speech frame at or after f (n_frames: none)
    """
    n_frames = len(is_speech)

    last_speech = [-1] * n_frames
    latest = -1
    for frame in range(n_frames):
        if is_speech[frame]:
            latest = frame
        last_speech[frame] = latest

    next_speech = [n_frames] * n_frames
    soonest = n_frames
    for frame in range(n_frames - 1, -1, -1):
        if is_speech[frame]:
            soonest = frame
        next_speech[frame] = soonest

    return last_speech, next_speech


def plan(speech_prob, probs, active, db):
    """
    Plans the chunks of one recording (steps 1-5), on the 10 ms grid. Its inputs come from inputs() and loudness().

    Returns (chunks, is_speech, level):
        chunks     [{speaker, speech_start, speech_end, pause_after, cut, start_frame, end_frame}, ...]
                   start_frame..end_frame is the chunk, speech_start..speech_end its speech
        is_speech  True for every speech frame (step 1)
        level      every frame's level in dB under the recording's median speech level
    """
    n_frames = len(speech_prob)

    is_speech = find_speech(speech_prob, SPEECH_THRESHOLD, frames(chunking_config.MIN_SPEECH_SEC),
                            frames(chunking_config.MIN_PAUSE_SEC))

    # Every frame's level, relative to the recording's typical (median) speech level.
    if is_speech.any():
        level = db - np.median(db[is_speech])
    else:
        level = db - db.max()

    labels = label_speakers(probs, active, is_speech, frames(chunking_config.MIN_SPEAKER_SEC))

    # A long chunk is cut only at a pause at least this long (frames).
    cut_pause = frames(chunking_config.MAX_PAUSE_SEC)

    # A pause at least this long always ends a chunk (frames); None = never.
    if chunking_config.ALWAYS_CUT_PAUSE_SEC is None:
        always_cut_pause = None
    else:
        always_cut_pause = frames(chunking_config.ALWAYS_CUT_PAUSE_SEC)

    # The edges (step 5) may add up to `reach` frames on each side, so the speech of a chunk may be at most
    # MAX_CHUNK_SEC minus twice that.
    reach = frames(chunking_config.MAX_EDGE_SEC)
    max_len = frames(chunking_config.MAX_CHUNK_SEC) - 2 * reach
    min_len = frames(chunking_config.MIN_CHUNK_SEC)

    last_speech, next_speech = speech_around(is_speech)

    chunks = []

    for speaker, speech_runs in find_stretches(is_speech, labels, always_cut_pause):
        pieces = split_stretch(speech_runs, level, max_len, min_len, cut_pause)

        for speech_start, speech_end, how_it_starts, how_it_ends in pieces:

            # The speech just before and just after this chunk.
            if speech_start > 0:
                speech_before = last_speech[speech_start - 1]        # -1: no speech before it
            else:
                speech_before = -1

            if speech_end < n_frames:
                speech_after = next_speech[speech_end]               # n_frames: no speech after it
            else:
                speech_after = n_frames

            pause_after = speech_after - speech_end

            # Name the cuts that split_stretch left as "edge": the edges of a stretch. A stretch ends where another
            # speaker talks next, or (only with ALWAYS_CUT_PAUSE_SEC) at a pause that long.
            if how_it_starts == "edge":
                if speech_before < 0:
                    how_it_starts = "start"
                elif labels[speech_before] != speaker:
                    how_it_starts = "speaker"
                else:
                    how_it_starts = "long_pause"

            if how_it_ends == "edge":
                if speech_after >= n_frames:
                    how_it_ends = "end"
                elif labels[speech_after] != speaker:
                    how_it_ends = "speaker"
                else:
                    how_it_ends = "long_pause"

            chunks.append({
                "speaker": speaker,
                "speech_start": speech_start,
                "speech_end": speech_end,
                "pause_after": pause_after,
                "cut": [how_it_starts, how_it_ends],
            })

    place_edges(chunks, level, n_frames)

    return chunks, is_speech, level


# ======================================================================================================================
# Scores
# ======================================================================================================================

def scores(chunk, is_speech, speech_prob, probs, original, clean, is_speech_sample, edge_db):
    """
    The diarization, boundaries and denoise scores of one planned chunk (see the top of this file).

    original, clean:   the chunk's samples in the original and in the denoised recording
    is_speech_sample:  True for every sample of the chunk that is speech (speech_samples())
    edge_db:           [start, end] level of the chunk's first and last 10 ms, under the recording's speech level
    """
    start = chunk["start_frame"]
    end = chunk["end_frame"]
    speaker = chunk["speaker"]

    # ----- diarization -----
    speech_frames = start + np.flatnonzero(is_speech[start:end])

    if len(speech_frames) > 0:
        mean_prob = probs[:, speech_frames].mean(axis=1)          # every speaker's mean probability
    else:
        mean_prob = np.zeros(probs.shape[0])

    if speaker == UNKNOWN_SPEAKER:
        diarization_conf = 0.0
        other_speaker = float(mean_prob.max())
    else:
        diarization_conf = float(mean_prob[speaker])
        if probs.shape[0] > 1:
            other_speaker = float(np.delete(mean_prob, speaker).max())
        else:
            other_speaker = 0.0

    # Frames where two or more speakers talk at once (DiariZen's probabilities are 1 or 0).
    two_or_more_talking = (probs[:, start:end] >= 0.5).sum(axis=0) >= 2
    overlap_frames = int(two_or_more_talking.sum())

    # ----- boundaries -----
    edge_speech = float(max(speech_prob[start], speech_prob[end - 1]))
    boundaries_conf = min(1.0 - edge_speech, how_silent(max(edge_db), chunking_config.SILENCE_DB))

    # ----- denoise (measured on the speech samples only) -----
    original_speech = original[is_speech_sample].astype(np.float64)
    clean_speech = clean[is_speech_sample].astype(np.float64)

    kept = float(np.sum(clean_speech ** 2))
    removed = float(np.sum((original_speech - clean_speech) ** 2))

    denoise_conf = kept / max(kept + removed, 1e-12)
    snr_db = 10 * np.log10(max(kept, 1e-12) / max(removed, 1e-12))

    return {
        "diarization": {
            "conf": round(diarization_conf, 3),
            "other": round(other_speaker, 3),
            "overlap_sec": round(overlap_frames / FRAMES_PER_SECOND, 2),
        },
        "boundaries": {
            "conf": round(boundaries_conf, 3),
            "edge_db": {"start": round(float(edge_db[0]), 1), "end": round(float(edge_db[1]), 1)},
        },
        "denoise": {
            "conf": round(denoise_conf, 3),
            "snr_db": round(snr_db, 1),
        },
    }


def fade(samples, n_samples):
    """Fades the first and last n_samples in and out (changes `samples` itself, and returns it)."""
    n_samples = min(n_samples, len(samples) // 2)

    if n_samples > 0:
        ramp = np.linspace(0.0, 1.0, n_samples, dtype=np.float32)
        samples[:n_samples] *= ramp
        samples[-n_samples:] *= ramp[::-1]

    return samples


# ======================================================================================================================
# What the notebook 07_chunk calls around the steps
# ======================================================================================================================

def inputs(config, path, n_frames):
    """
    Who speaks when in one recording, from 02's RTTM (DiariZen), all on the 10 ms grid of n_frames:
        speech_prob  [frames]            1 where DiariZen has somebody talking, 0 elsewhere
        probs        [speakers, frames]  1 where DiariZen has that speaker talking, 0 elsewhere
        active       [speakers, frames]  the same, as True / False
        speakers     the speaker names, in their order: speaker_0, speaker_1, ...
    """
    turns = common.read_rttm(config.DIAR_DIR / f"{path.stem}.rttm")

    # The speaker names of the RTTM, in their order (speaker_0 talks the most, see 02).
    names = set()
    for _, _, speaker in turns:
        names.add(speaker)
    speakers = sorted(names, key=speaker_order)

    # Nobody found at all: one silent speaker, so that the rest still works.
    if not speakers:
        speakers = ["speaker_0"]

    # active[speaker, frame] = True where the RTTM has that speaker talking.
    active = np.zeros((len(speakers), n_frames), bool)

    for start, end, speaker in turns:
        first = max(0, round(start * FRAMES_PER_SECOND))
        last = min(n_frames, round(end * FRAMES_PER_SECOND))
        active[speakers.index(speaker), first:last] = True

    probs = active.astype(np.float32)
    speech_prob = active.any(axis=0).astype(np.float32)

    return speech_prob, probs, active, speakers


def check_inputs(config, recs):
    """Stops with a clear message when an earlier step has not been run."""
    for path in recs.values():
        needed = [
            (config.CLEAN_DIR / path.name, "01_denoise"),
            (config.DIAR_DIR / f"{path.stem}.rttm", "02_diarize"),
        ]
        for file, step in needed:
            assert file.exists(), f"no {file}: run {step} first"


def settings():
    """The settings the chunks are made with (chunking/config.py), saved in metadata.json next to them."""
    names = ["MIN_SPEECH_SEC", "MIN_PAUSE_SEC", "MIN_SPEAKER_SEC", "MAX_PAUSE_SEC", "MAX_CHUNK_SEC",
             "ALWAYS_CUT_PAUSE_SEC", "MIN_CHUNK_SEC",
             "QUIET_WEIGHT", "SILENCE_DB", "EDGE_PAD_SEC", "MAX_EDGE_SEC", "CUT_SEARCH_SEC", "FADE_SEC"]

    values = {}
    for name in names:
        values[name] = getattr(chunking_config, name)
    return values


def summary(rows):
    """Prints how many chunks were made, how long they are, how they were cut, and their scores."""
    if not rows:
        print("no chunks")
        return

    durations = np.array([row["duration"] for row in rows])
    print(f"\n{len(rows)} chunks, {durations.sum() / 3600:.2f} h; length percentiles 10/50/90: "
          f"{np.round(np.percentile(durations, [10, 50, 90]), 1)} s, longest {durations.max():.1f} s")

    print("how chunks start:", dict(Counter(row["cut"]["start"] for row in rows)))
    print("how chunks end:  ", dict(Counter(row["cut"]["end"] for row in rows)))

    for stage in ("diarization", "boundaries", "denoise"):
        confs = np.array([row["scores"][stage]["conf"] for row in rows])
        print(f"{stage:12} conf percentiles 5/25/50: {np.round(np.percentile(confs, [5, 25, 50]), 3)}")
