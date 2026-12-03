"""
04: cut the recordings into chunks.

    SAVA (step 03) says WHEN someone speaks. Nemotron (step 02) says WHO speaks.
    The chunks are cut out of the denoised recording (step 01), at its quietest moments.

Everything here works on a grid of 10 ms "frames" (100 frames = 1 second).

How a recording is cut, step by step (each step is one function below):

    1. find_speech      Which frames are speech: SAVA's speech probability >= SPEECH_THRESHOLD.
                        Pauses shorter than MIN_PAUSE_SEC are filled in; "speech" shorter than MIN_SPEECH_SEC is dropped.

    2. label_speakers   Who speaks in every speech frame: of the speakers Nemotron's RTTM has talking there, the most
                        probable one. A frame where the RTTM has nobody takes the speaker of the nearest frame (in the
                        same piece of speech) where it has somebody. A piece of speech where it has nobody at all is
                        "unknown" (its chunks are named <recording>_unknown).
                        A change of speaker shorter than MIN_SPEAKER_SEC is ignored (the diarization flickering).

    3. find_stretches   A stretch is one speaker's speech, until the speaker changes or a pause is longer than
                        MAX_PAUSE_SEC.

    4. split_stretch    A stretch longer than MAX_CHUNK_SEC is cut, from its start, at the best pause within reach.
                        A pause's score = its length in seconds + TURN_WEIGHT x SAVA's end-of-turn probability
                        + QUIET_WEIGHT x how silent its quietest moment is. No piece is left shorter than
                        MIN_CHUNK_SEC. With no pause within reach, the cut goes to the quietest frame ("forced").

    5. place_edges      Where every chunk starts and ends exactly. SAVA's pauses are not always silent (in a close-miked
                        podcast the breaths are almost as loud as speech), so an edge goes out from the chunk's speech
                        to the first silent frame of the clean audio (SILENCE_DB under the speech level), past a breath
                        if needed but at most MAX_EDGE_SEC, and keeps up to EDGE_PAD_SEC of that silence. With no silent
                        frame within reach it goes to the quietest frame. Two chunks that share a pause each stay on
                        their side of its quietest frame. Where one chunk ends and the next begins with no pause
                        (a change of speaker, a forced cut), the cut moves to the quietest frame within CUT_SEARCH_SEC.

    6. run (muting)     MUTE_NON_SPEECH: inside every chunk, everything step 1 does not call speech is silenced, with
                        MUTE_RAMP_SEC fades: breaths, laughs, coughs, noise, music. The chunk keeps its length.

"level" below means: the loudness of the clean audio in every 10 ms frame (smoothed over 30 ms), in dB under the
recording's median speech level. (metadata.json: recordings.<number>.speech_level_db is that median, in dBFS.)

The scores of every chunk, each with a "conf" from 0 to 1:

    diarization  conf: Nemotron's mean probability of the chunk's speaker over its speech frames (0 for "unknown");
                 other: the highest such mean of any other speaker; overlap_sec: time with 2+ speakers >= DIAR_THRESHOLD
    speech       conf: SAVA's mean speech probability over the chunk's speech frames;
                 share: speech frames / all its frames
    boundaries   conf: the lower of (1 - the higher speech probability of its first and last 10 ms) and how silent its
                 louder edge is after the muting (0 at speech level, 1 at SILENCE_DB under it);
                 edge_db: {start, end} level of the edges after the muting;
                 turn_end: SAVA's end-of-turn probability after its last speech
    denoise      conf: the share of the original sound that the Voice Isolator kept as voice, in the chunk's speech;
                 snr_db: kept voice / removed sound, in dB

Every chunk also has cut = {start, end}, how it starts and ends:
    start / end = the recording's start / end; speaker = another speaker before / after; long_pause = a pause over
    MAX_PAUSE_SEC; pause = a shorter pause; forced = a cut inside speech.
"""

import shutil
from collections import Counter

import numpy as np

from .. import common
from ..diarize import diarize
from ..common import FRAMES_PER_SECOND

# The settings: this step's own (chunking/config.py), and the ones of 02 and 03 that 04 also reads.
from . import config as chunking_config
from ..diarize import config as diarize_config
from ..speech import config as speech_config


# The speaker number we use for speech that Nemotron gave to nobody.
UNKNOWN_SPEAKER = -2


# ======================================================================================================================
# Small helpers
# ======================================================================================================================

def frames(seconds):
    """How many 10 ms frames `seconds` is (at least 1)."""
    return max(1, int(round(seconds * FRAMES_PER_SECOND)))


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


def keep_mask(is_speech, samples_per_frame, n_samples, ramp_samples):
    """
    The volume of every sample of a chunk when its non-speech is silenced (step 6):
    1 in its speech frames, 0 elsewhere, with a smooth ramp of `ramp_samples` between them (so there are no clicks).
    Returns n_samples values.
    """
    # One value per sample: 1.0 in a speech frame, 0.0 elsewhere.
    volume = np.repeat(np.asarray(is_speech, dtype=np.float32), samples_per_frame)
    volume = np.pad(volume, (0, max(0, n_samples - len(volume))))[:n_samples]

    # The ramps: every value becomes the average of the `ramp_samples` values around it (a moving average).
    # A running sum makes this fast: the sum of a window = running_sum[window end] - running_sum[window start].
    if ramp_samples > 1 and n_samples > 0:
        pad_before = ramp_samples // 2
        pad_after = ramp_samples - pad_before
        padded = np.pad(volume, (pad_before, pad_after))

        running_sum = np.concatenate([[0.0], np.cumsum(padded, dtype=np.float64)])
        window_sums = running_sum[ramp_samples:ramp_samples + n_samples] - running_sum[:n_samples]
        volume = window_sums / ramp_samples

    return volume.astype(np.float32)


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
    Step 2: the speaker of every frame. A speaker number for speech, UNKNOWN_SPEAKER for speech Nemotron gave to nobody,
    -1 for frames that are not speech.

    probs:  [speakers, frames]  Nemotron's probability that each speaker talks.
    active: [speakers, frames]  True where Nemotron's RTTM (its final list of turns) has that speaker talking.
    """
    # The best speaker of every frame. A speaker the RTTM has talking always beats one it hasn't:
    # True counts as 1, which is more than any probability.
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


def find_stretches(is_speech, labels, max_pause):
    """
    Step 3: [(speaker, [(start, end), ...]), ...], one speaker's runs of speech, in order.
    A new stretch starts where the speaker changes, or after a pause longer than max_pause frames.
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

            # Same speaker as the stretch before, after a short enough pause: the stretch goes on.
            if stretches:
                last_speaker, last_runs = stretches[-1]
                pause = run_start - last_runs[-1][1]

                if last_speaker == speaker and pause <= max_pause:
                    last_runs.append((run_start, run_end))
                    continue

            stretches.append((speaker, [(run_start, run_end)]))

    return stretches


# ======================================================================================================================
# Step 4: cutting long stretches
# ======================================================================================================================

def split_stretch(speech_runs, level, turn_prob, max_len, min_len, config):
    """
    Step 4: cuts one stretch into pieces of at most max_len frames.

    speech_runs: the stretch's runs of speech [(start, end), ...]; the pauses are the gaps between them.
    Returns [(start, end, how_it_starts, how_it_ends), ...]. "edge" means: decided later, in plan().

    It goes from the start: while what is left is too long, it ends the piece at the best pause that is between
    min_len and max_len further on and leaves at least min_len after it, or at a forced cut.
    """
    assert max_len >= 2 * min_len, "MAX_CHUNK_SEC - 2 x MAX_EDGE_SEC must be at least 2 x MIN_CHUNK_SEC"

    start = speech_runs[0][0]
    end = speech_runs[-1][1]

    # The pauses inside the stretch: (pause start, pause end).
    pauses = []
    for (_, run_end), (next_run_start, _) in zip(speech_runs, speech_runs[1:]):
        pauses.append((run_end, next_run_start))

    def pause_score(pause):
        pause_start, pause_end = pause

        length_seconds = (pause_end - pause_start) / FRAMES_PER_SECOND
        turn_ended = float(turn_prob[pause_start:pause_end + 1].max())
        silence = how_silent(level[pause_start:pause_end].min(), chunking_config.SILENCE_DB)

        score = length_seconds + chunking_config.TURN_WEIGHT * turn_ended + chunking_config.QUIET_WEIGHT * silence

        # On a tie, the later pause wins.
        return score, pause_start

    pieces = []
    how_it_starts = "edge"

    while end - start > max_len:
        # The pauses where this piece could end.
        in_reach = []
        for pause in pauses:
            piece_length = pause[0] - start
            length_left_after = end - pause[1]

            if min_len <= piece_length <= max_len and length_left_after >= min_len:
                in_reach.append(pause)

        if in_reach:
            pause_start, pause_end = max(in_reach, key=pause_score)

            pieces.append((start, pause_start, how_it_starts, "pause"))
            start = pause_end
            how_it_starts = "pause"

        else:
            # No pause in reach: cut at the quietest frame.
            lowest = start + min_len
            highest = min(start + max_len, end - min_len)
            cut = lowest + int(np.argmin(level[lowest:highest + 1]))

            pieces.append((start, cut, how_it_starts, "forced"))
            start = cut
            how_it_starts = "forced"

    pieces.append((start, end, how_it_starts, "edge"))

    return pieces


# ======================================================================================================================
# Step 5: the exact edges, and the whole plan of one recording
# ======================================================================================================================

def place_edges(chunks, level, n_frames, config):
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


def plan(config, speech_prob, turn_prob, probs, active, db):
    """
    Plans the chunks of one recording (steps 1-5), on the 10 ms grid.

    Returns (chunks, is_speech, level):
        chunks     [{speaker, speech_start, speech_end, pause_after, cut, start_frame, end_frame}, ...]
                   start_frame..end_frame is the chunk, speech_start..speech_end its speech
        is_speech  True for every speech frame (step 1)
        level      every frame's level in dB under the recording's median speech level
    """
    n_frames = len(speech_prob)

    is_speech = find_speech(speech_prob, speech_config.SPEECH_THRESHOLD, frames(chunking_config.MIN_SPEECH_SEC),
                            frames(chunking_config.MIN_PAUSE_SEC))

    # Every frame's level, relative to the recording's typical (median) speech level.
    if is_speech.any():
        level = db - np.median(db[is_speech])
    else:
        level = db - db.max()

    labels = label_speakers(probs, active, is_speech, frames(chunking_config.MIN_SPEAKER_SEC))

    max_pause = frames(chunking_config.MAX_PAUSE_SEC)

    # The edges (step 5) may add up to `reach` frames on each side, so the speech of a chunk may be at most
    # MAX_CHUNK_SEC minus twice that.
    reach = frames(chunking_config.MAX_EDGE_SEC)
    max_len = frames(chunking_config.MAX_CHUNK_SEC) - 2 * reach
    min_len = frames(chunking_config.MIN_CHUNK_SEC)

    last_speech, next_speech = speech_around(is_speech)

    chunks = []

    for speaker, speech_runs in find_stretches(is_speech, labels, max_pause):
        pieces = split_stretch(speech_runs, level, turn_prob, max_len, min_len, config)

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

            pause_before = speech_start - speech_before - 1
            pause_after = speech_after - speech_end

            # Name the cuts that split_stretch left as "edge".
            if how_it_starts == "edge":
                if speech_before < 0:
                    how_it_starts = "start"
                elif labels[speech_before] != speaker and pause_before <= max_pause:
                    how_it_starts = "speaker"
                else:
                    how_it_starts = "long_pause"

            if how_it_ends == "edge":
                if speech_after >= n_frames:
                    how_it_ends = "end"
                elif labels[speech_after] != speaker and pause_after <= max_pause:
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

    place_edges(chunks, level, n_frames, config)

    return chunks, is_speech, level


# ======================================================================================================================
# Scores
# ======================================================================================================================

def scores(chunk, config, is_speech, speech_prob, turn_prob, probs, original, clean, keep, edge_db):
    """
    The diarization, speech, boundaries and denoise scores of one planned chunk (see the top of this file).

    original, clean:  the chunk's samples in the original and in the denoised recording
    keep:             the muting volume of every sample (1 = speech, kept)
    edge_db:          [start, end] level of the muted chunk's first and last 10 ms, under the recording's speech level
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

    two_or_more_talking = (probs[:, start:end] >= diarize_config.DIAR_THRESHOLD).sum(axis=0) >= 2
    overlap_frames = int(two_or_more_talking.sum())

    # ----- speech -----
    if len(speech_frames) > 0:
        speech_conf = round(float(speech_prob[speech_frames].mean()), 3)
    else:
        speech_conf = 0.0

    speech_share = round(len(speech_frames) / max(end - start, 1), 3)

    # ----- boundaries -----
    # SAVA's end-of-turn probability from the chunk's last speech frame into the pause after it.
    speech_end = chunk["speech_end"]
    turn_until = min(len(turn_prob), speech_end + min(chunk["pause_after"], frames(chunking_config.MAX_PAUSE_SEC)) + 1)
    turn_end = float(turn_prob[speech_end - 1:turn_until].max())

    edge_speech = float(max(speech_prob[start], speech_prob[end - 1]))
    boundaries_conf = min(1.0 - edge_speech, how_silent(max(edge_db), chunking_config.SILENCE_DB))

    # ----- denoise (measured on the speech samples only) -----
    is_kept = keep >= 0.5
    original_speech = original[is_kept].astype(np.float64)
    clean_speech = clean[is_kept].astype(np.float64)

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
        "speech": {
            "conf": speech_conf,
            "share": speech_share,
        },
        "boundaries": {
            "conf": round(boundaries_conf, 3),
            "edge_db": {"start": round(float(edge_db[0]), 1), "end": round(float(edge_db[1]), 1)},
            "turn_end": round(turn_end, 3),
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
# Running the stage
# ======================================================================================================================

def inputs(config, path, n_frames):
    """
    The model results of one recording, all on the 10 ms grid of n_frames:
    SAVA's speech and end-of-turn probabilities, Nemotron's probabilities, the RTTM's turns, and the speaker names.
    """
    sava = np.load(config.SPEECH_DIR / f"{path.stem}.npz")
    nemotron = np.load(config.DIAR_DIR / f"{path.stem}.probs.npz")

    speech_prob = common.to_grid(sava["speech"], float(sava["frame_sec"]), n_frames)
    turn_prob = common.to_grid(sava["turn"], float(sava["frame_sec"]), n_frames)

    speakers = [str(name) for name in nemotron["speakers"]]
    probs = common.to_grid(nemotron["probs"], float(nemotron["frame_sec"]), n_frames)

    # Nobody found at all: one silent speaker, so that the rest still works.
    if not speakers:
        speakers = ["speaker_0"]
        probs = np.zeros((1, n_frames), np.float32)

    # active[speaker, frame] = True where the RTTM has that speaker talking.
    active = np.zeros((len(speakers), n_frames), bool)

    for start, end, speaker in common.read_rttm(config.DIAR_DIR / f"{path.stem}.rttm"):
        if speaker in speakers:
            first = max(0, round(start * FRAMES_PER_SECOND))
            last = min(n_frames, round(end * FRAMES_PER_SECOND))
            active[speakers.index(speaker), first:last] = True

    return speech_prob, turn_prob, probs, active, speakers


def check_inputs(config, recs):
    """Stops with a clear message when an earlier step has not been run."""
    for path in recs.values():
        needed = [
            (config.CLEAN_DIR / path.name, "01_denoise"),
            (config.DIAR_DIR / f"{path.stem}.probs.npz", "02_diarize"),
            (config.SPEECH_DIR / f"{path.stem}.npz", "03_speech"),
        ]
        for file, step in needed:
            assert file.exists(), f"no {file}: run {step} first"

        assert diarize.done(config, path), (
            f"{path.name} was diarized from the other audio than DIAR_ON_CLEAN = {diarize_config.DIAR_ON_CLEAN} asks "
            "for: run 02_diarize first"
        )


def run(config, recs):
    """Cuts every recording into chunks: config.DATASET/chunks/*.wav and config.DATASET/metadata.json, made anew."""
    check_inputs(config, recs)

    # Chunks are quick to cut, so they are always made from scratch.
    chunk_folder = config.DATASET / "chunks"
    shutil.rmtree(chunk_folder, ignore_errors=True)
    chunk_folder.mkdir(parents=True)

    rows = []
    recordings = {}

    for number, path in recs.items():
        original, sample_rate = common.read_mono(path)
        clean, clean_rate = common.read_mono(config.CLEAN_DIR / path.name)

        same_audio = sample_rate == clean_rate == config.SAMPLE_RATE and len(original) == len(clean)
        assert same_audio, (path.name, sample_rate, clean_rate, len(original), len(clean))

        n_frames = int(np.ceil(len(original) / sample_rate * FRAMES_PER_SECOND))
        samples_per_frame = sample_rate // FRAMES_PER_SECOND

        speech_prob, turn_prob, probs, active, speakers = inputs(config, path, n_frames)
        db = loudness(clean, sample_rate, n_frames)

        planned, is_speech, level = plan(config, speech_prob, turn_prob, probs, active, db)

        if is_speech.any():
            speech_level = float(np.median(db[is_speech]))
        else:
            speech_level = 0.0

        recordings[number] = {
            "file": path.name,
            "duration": round(len(original) / sample_rate, 3),
            "duration_min": round(len(original) / sample_rate / 60, 1),
            "speech_min": round(is_speech.sum() / FRAMES_PER_SECOND / 60, 2),
            "speech_level_db": round(speech_level, 1),
        }

        for i, chunk in enumerate(planned):
            if chunk["speaker"] == UNKNOWN_SPEAKER:
                speaker_name = common.UNKNOWN
            else:
                speaker_name = speakers[chunk["speaker"]]

            file_name = f"chunks/{number}_{i:04d}_{speaker_name}.wav"

            first_sample = chunk["start_frame"] * samples_per_frame
            end_sample = chunk["end_frame"] * samples_per_frame
            samples = clean[first_sample:end_sample].copy()

            # Step 6: silence everything that is not speech.
            if chunking_config.MUTE_NON_SPEECH:
                keep = keep_mask(is_speech[chunk["start_frame"]:chunk["end_frame"]], samples_per_frame, len(samples),
                                 int(chunking_config.MUTE_RAMP_SEC * sample_rate))
            else:
                keep = np.ones(len(samples), np.float32)

            samples *= keep

            # How loud the first and last 10 ms are now, under the recording's speech level.
            edge_db = [
                level_db(samples[:samples_per_frame]) - speech_level,
                level_db(samples[-samples_per_frame:]) - speech_level,
            ]

            samples = fade(samples, int(chunking_config.FADE_SEC * sample_rate))
            common.write_wav(config.DATASET / file_name, samples, sample_rate, subtype="PCM_24")

            chunk_scores = scores(chunk, config, is_speech, speech_prob, turn_prob, probs,
                                  original[first_sample:end_sample], clean[first_sample:end_sample], keep, edge_db)

            rows.append({
                "file": file_name,
                "recording": number,
                "speaker": f"{number}_{speaker_name}",
                "start": round(chunk["start_frame"] / FRAMES_PER_SECOND, 3),
                "end": round(chunk["end_frame"] / FRAMES_PER_SECOND, 3),
                "duration": round(len(samples) / sample_rate, 3),
                "cut": {"start": chunk["cut"][0], "end": chunk["cut"][1]},
                "scores": chunk_scores,
            })

        # Minutes of chunks per speaker of this recording.
        this_recording = [row for row in rows if row["recording"] == number]
        minutes_per_speaker = {}
        for speaker in sorted({row["speaker"] for row in this_recording}):
            seconds = sum(row["duration"] for row in this_recording if row["speaker"] == speaker)
            minutes_per_speaker[speaker] = round(seconds / 60, 2)
        recordings[number]["speakers"] = minutes_per_speaker

        total_minutes = sum(row["duration"] for row in this_recording) / 60
        print(f"{number} {path.name}: {len(this_recording)} chunks, {total_minutes:.1f} min "
              f"(speech {recordings[number]['speech_min']:.1f} min), speakers (min): {minutes_per_speaker}")

    # The settings the chunks were made with, saved next to them.
    settings = {"SPEECH_THRESHOLD": speech_config.SPEECH_THRESHOLD}
    for name in ["MIN_SPEECH_SEC", "MIN_PAUSE_SEC", "MIN_SPEAKER_SEC", "MAX_PAUSE_SEC", "MAX_CHUNK_SEC",
                 "MIN_CHUNK_SEC", "TURN_WEIGHT", "QUIET_WEIGHT", "SILENCE_DB", "EDGE_PAD_SEC", "MAX_EDGE_SEC",
                 "CUT_SEARCH_SEC", "MUTE_NON_SPEECH", "MUTE_RAMP_SEC"]:
        settings[name] = getattr(chunking_config, name)
    settings["DIAR_THRESHOLD"] = diarize_config.DIAR_THRESHOLD
    settings["DIAR_ON_CLEAN"] = diarize_config.DIAR_ON_CLEAN

    meta = {
        "sample_rate": config.SAMPLE_RATE,
        "recordings": recordings,
        "chunk_settings": settings,
        "chunks": rows,
    }
    common.save_metadata(config, meta)

    summary(rows)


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

    for stage in ("diarization", "speech", "boundaries", "denoise"):
        confs = np.array([row["scores"][stage]["conf"] for row in rows])
        print(f"{stage:12} conf percentiles 5/25/50: {np.round(np.percentile(confs, [5, 25, 50]), 3)}")
