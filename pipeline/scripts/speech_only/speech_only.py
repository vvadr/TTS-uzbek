"""
02 speech only: 01's denoised recording with the parts where nobody speaks cut out, the speech joined into one shorter
recording. Every later step (03 diarize on) uses it as the recording.

What it writes for every recording, in config.SPEECH_ONLY_DIR:
    <name>.wav    the speech-only recording: 48 kHz float, like 01's (not resampled, nothing made louder)
    <name>.json   the map from the speech-only recording back to the denoised one (the same times as the original):
                      recording, number, settings      the settings it was made with (other settings: 02 makes it again)
                      denoised_sec, speech_only_sec    how long the recording was and is
                      silero_sec, second_model_sec     the speech Silero hears, and the second model (SAVA)
                      speech_sec                       the speech either of them hears (what is kept, with its margins)
                      sounds_named, kept_sounds        how many stretches outside the speech AST named, and the
                                                       non-verbal sounds kept whole: start, end (denoised recording),
                                                       kind, prob
                      cut_count, cut_sec, longest_cut  how many pauses were cut out or shortened, their total, the longest
                      parts                            every kept part, in order: start, end (seconds in the denoised
                                                       recording) and speech_only_start (where it starts in the new one)
                  to_denoised_time() turns a time of any later step into the time in the denoised (and the original)
                  recording, so every chunk can be found again in the video.

How, step by step (one function each; the notebook 02_speech_only calls them in this order):
    1. speech_segments   Silero hears a 16 kHz copy of the denoised recording: where somebody speaks (SILERO_*).
       second_model_speech_segments   SAVA (SECOND_MODEL) hears it too; either_speech: a moment is speech when either
                         model hears speech, so a word one model misses is not cut out.
    1b. sounds_to_keep   (KEEP_SOUNDS) the audible stretches outside the speech, found and named as 04 does (AST);
                         the ones that are surely a laugh, cough, sigh... (SOUND_KINDS_TO_KEEP, SOUND_MIN_PROB) are
                         kept whole, like speech.
    2. parts_to_keep     Every stretch of speech with KEEP_AROUND_SPEECH_SEC of the recording before and after it;
                         parts that touch are joined. A pause up to twice that stays whole; a longer one is shortened.
    3. join_parts        The parts cut out of the 48 kHz recording, each faded in and out over FADE_MS, one after the
                         other: the speech-only recording, and its map (the parts).
"""

import numpy as np
import torch

from . import config as speech_only_config      # this step's settings (speech_only/config.py)

# Silero hears 16 kHz audio.
MODEL_RATE = 16000


# ======================================================================================================================
# Step 1: where the speech is
# ======================================================================================================================

def load_silero():
    """Silero VAD (the silero-vad package; a small model that runs on the CPU)."""
    from silero_vad import load_silero_vad

    return load_silero_vad()


def speech_segments(silero_model, audio_16k):
    """Step 1: where Silero hears speech in the 16 kHz audio, as [(start, end), ...] in seconds."""
    from silero_vad import get_speech_timestamps

    timestamps = get_speech_timestamps(
        torch.from_numpy(audio_16k),
        silero_model,
        threshold=speech_only_config.SILERO_THRESHOLD,
        sampling_rate=MODEL_RATE,
        min_speech_duration_ms=speech_only_config.SILERO_MIN_SPEECH_MS,
        min_silence_duration_ms=speech_only_config.SILERO_MIN_SILENCE_MS,
        speech_pad_ms=speech_only_config.SILERO_PAD_MS,
    )

    segments = []
    for stamp in timestamps:
        segments.append((stamp["start"] / MODEL_RATE, stamp["end"] / MODEL_RATE))

    return segments


def load_second_model(device):
    """The second model, SECOND_MODEL (Inworld SAVA), or None when it is not used."""
    if speech_only_config.SECOND_MODEL is None:
        return None

    from inworld import sava

    return sava.load(speech_only_config.SECOND_MODEL, device=device)


def second_model_speech_segments(second_model, audio, sample_rate):
    """
    Step 1, the second model: where SAVA hears speech, as [(start, end), ...] in seconds.
    audio: the 48 kHz recording (SAVA makes its own 16 kHz copy). A 40 ms frame is speech at SAVA_THRESHOLD or more.
    """
    from inworld import sava
    from .. import common

    curves = sava.run(second_model, sava.audio.to_model_rate(audio, sample_rate))
    is_speech = curves.speech >= speech_only_config.SAVA_THRESHOLD

    segments = []
    for first_frame, end_frame in common.runs(is_speech):
        segments.append((first_frame * sava.FRAME_SECONDS, end_frame * sava.FRAME_SECONDS))

    return segments


def either_speech(first_segments, second_segments):
    """
    The moments that either list calls speech, as one list [(start, end), ...] in time order: segments that overlap
    or touch become one.
    """
    all_segments = sorted(list(first_segments) + list(second_segments))

    joined = []
    for start, end in all_segments:
        if joined and start <= joined[-1][1]:
            joined[-1][1] = max(joined[-1][1], end)
        else:
            joined.append([start, end])

    segments = []
    for start, end in joined:
        segments.append((start, end))
    return segments


# ======================================================================================================================
# Step 1b: the non-verbal sounds kept whole, even far from speech (KEEP_SOUNDS)
# ======================================================================================================================

def load_sound_namer(config):
    """04's sound namer, AST: (extractor, model), or (None, None) when KEEP_SOUNDS is False."""
    if not speech_only_config.KEEP_SOUNDS:
        return None, None

    from ..sounds import sounds

    return sounds.load_ast(config)


def sound_places(audio_16k, speech):
    """
    The audible stretches outside the speech that may hold a sound, found the way 04 finds them (pause_places,
    join_and_keep, with 04's settings). Each is a dict with start, end (seconds) and loudest_db (its loudest 10 ms,
    in dB under the recording's speech level).
    """
    import math

    from ..common import FRAMES_PER_SECOND
    from ..sounds import sounds

    # How loud every 10 ms is, which 10 ms are speech, and the recording's typical speech level.
    level = sounds.levels_db(audio_16k)
    is_speech = sounds.speech_mask(speech, len(level))
    speech_level = sounds.speech_level_db(level, is_speech)

    # The audible parts of the pauses, joined and kept as 04 does.
    places = sounds.join_and_keep(sounds.pause_places(level, speech_level, is_speech))

    # How loud each one is at its loudest (04's tag rules read it).
    for place in places:
        first_frame = int(place["start"] * FRAMES_PER_SECOND)
        end_frame = max(first_frame + 1, int(math.ceil(place["end"] * FRAMES_PER_SECOND)))
        place["loudest_db"] = round(float(level[first_frame:end_frame].max()) - speech_level, 1)

    return places


def is_inside_a_part(start, end, parts):
    """True when start..end lies entirely inside one of the parts [(start, end), ...]."""
    for part_start, part_end in parts:
        if part_start <= start and end <= part_end:
            return True
    return False


def sounds_to_keep(ast_extractor, ast_model, audio_16k, speech, duration):
    """
    Step 1b: the non-verbal sounds to keep whole, even far from speech.

    Only the stretches that the speech parts (parts_to_keep) would not keep whole are named: the others stay anyway.
    AST names each one as in 04 (it hears it 3 times); a stretch is kept when its most likely kind is one of
    SOUND_KINDS_TO_KEEP with at least SOUND_MIN_PROB.

    Returns (kept_sounds, named_count): kept_sounds = [{"start", "end", "kind", "prob"}, ...] in seconds of the
    denoised recording, in time order; named_count = how many stretches AST named.
    """
    from ..sounds import sounds

    # The stretches that would be cut, fully or partly (a long laugh right after speech is partly kept).
    speech_parts = parts_to_keep(speech, duration)
    to_name = []
    for place in sound_places(audio_16k, speech):
        if not is_inside_a_part(place["start"], place["end"], speech_parts):
            to_name.append(place)

    # AST names them (it fills kind, kind_prob, guess, ... as in 04).
    if to_name:
        sounds.name_sounds(ast_extractor, ast_model, audio_16k, to_name)

    # Keep the ones that are surely a non-verbal sound of a kind we keep.
    kept_sounds = []
    for place in to_name:
        if place["guess"] in speech_only_config.SOUND_KINDS_TO_KEEP and \
                place["kind_prob"] >= speech_only_config.SOUND_MIN_PROB:
            kept_sounds.append({
                "start": round(place["start"], 3),
                "end": round(place["end"], 3),
                "kind": place["guess"],
                "prob": place["kind_prob"],
            })

    return kept_sounds, len(to_name)


# ======================================================================================================================
# Step 2: what to keep
# ======================================================================================================================

def parts_to_keep(speech, duration):
    """
    Step 2: the parts of the recording to keep, [(start, end), ...] in seconds, in time order.
    Every stretch of speech gets KEEP_AROUND_SPEECH_SEC before and after it (never past the recording's start or end);
    parts that touch or overlap become one part.
    """
    margin = speech_only_config.KEEP_AROUND_SPEECH_SEC

    parts = []
    for speech_start, speech_end in speech:
        part_start = max(0.0, speech_start - margin)
        part_end = min(duration, speech_end + margin)

        # Touches the part before it: the pause between them is short, it stays whole.
        if parts and part_start <= parts[-1][1]:
            parts[-1][1] = max(parts[-1][1], part_end)
        else:
            parts.append([part_start, part_end])

    kept = []
    for part_start, part_end in parts:
        kept.append((part_start, part_end))
    return kept


# ======================================================================================================================
# Step 3: the speech-only recording
# ======================================================================================================================

def join_parts(audio, sample_rate, parts):
    """
    Step 3: the parts cut out of the recording and put one after the other, each faded in at its start and out at its
    end over FADE_MS (so a join makes no click).

    audio:  the denoised recording (48 kHz samples, float32); parts: parts_to_keep().
    Returns (speech_only_audio, the_map). the_map: [{"start", "end", "speech_only_start"}, ...] in seconds, exact to
    the sample: where every part was in the denoised recording, and where it starts in the speech-only one.
    """
    fade_samples = int(round(speech_only_config.FADE_MS / 1000 * sample_rate))

    pieces = []
    the_map = []
    position = 0          # where the next part starts in the speech-only recording, in samples

    for part_start, part_end in parts:
        first_sample = int(round(part_start * sample_rate))
        end_sample = min(len(audio), int(round(part_end * sample_rate)))
        piece = audio[first_sample:end_sample].copy()

        # Fade in at the start and out at the end (a part shorter than two fades gets shorter fades).
        fade = min(fade_samples, len(piece) // 2)
        if fade > 0:
            ramp = np.linspace(0.0, 1.0, fade, dtype=np.float32)
            piece[:fade] = piece[:fade] * ramp
            piece[-fade:] = piece[-fade:] * ramp[::-1]

        pieces.append(piece)
        the_map.append({
            "start": round(first_sample / sample_rate, 6),
            "end": round(end_sample / sample_rate, 6),
            "speech_only_start": round(position / sample_rate, 6),
        })
        position += len(piece)

    if pieces:
        speech_only_audio = np.concatenate(pieces)
    else:
        speech_only_audio = np.zeros(0, dtype=np.float32)

    return speech_only_audio, the_map


def cut_out_pauses(parts, duration):
    """
    The stretches of the denoised recording that were cut out (between, before and after the parts):
    [(start, end), ...] in seconds.
    """
    cut_out = []
    previous_end = 0.0

    for part_start, part_end in parts:
        if part_start > previous_end:
            cut_out.append((previous_end, part_start))
        previous_end = part_end

    if duration > previous_end:
        cut_out.append((previous_end, duration))

    return cut_out


# ======================================================================================================================
# The map: times of the speech-only recording <-> times of the denoised (= original) recording
# ======================================================================================================================

def to_denoised_time(seconds, the_map):
    """
    A time in the speech-only recording -> the same moment in the denoised recording (and in the original: 01 keeps
    every time). the_map: the "parts" of config.SPEECH_ONLY_DIR/<name>.json.
    """
    for part in the_map:
        part_length = part["end"] - part["start"]
        if part["speech_only_start"] <= seconds <= part["speech_only_start"] + part_length:
            return part["start"] + (seconds - part["speech_only_start"])

    # After the last part (rounding): the end of the last part.
    return the_map[-1]["end"] if the_map else seconds


def to_speech_only_time(seconds, the_map):
    """
    A time in the denoised recording -> the same moment in the speech-only recording.
    A moment that was cut out gets the join where it was (the start of the next kept part).
    """
    for part in the_map:
        if seconds < part["start"]:
            return part["speech_only_start"]
        if seconds <= part["end"]:
            return part["speech_only_start"] + (seconds - part["start"])

    # After the last part: the end of the speech-only recording.
    if not the_map:
        return 0.0
    last = the_map[-1]
    return last["speech_only_start"] + (last["end"] - last["start"])


# ======================================================================================================================
# What 02 leaves out (the "left out" cell at the end of 02_speech_only, scripts/dropped.py)
# ======================================================================================================================

def what_02_left_out(saved, n_frames):
    """
    Where 02 cut the denoised recording out. saved: config.SPEECH_ONLY_DIR/<name>.json.
    Returns {reason: mask}, True for every 10 ms (n_frames of them, on the denoised recording's times) that was cut out.
    """
    from ..dropped import mask_of

    kept_spans = []
    for part in saved["parts"]:
        kept_spans.append((part["start"], part["end"]))

    return {"no speech near (cut out)": ~mask_of(kept_spans, n_frames)}


def settings():
    """This step's settings (speech_only/config.py), saved in every <name>.json: other values make 02 run again."""
    names = ["SILERO_THRESHOLD", "SILERO_MIN_SPEECH_MS", "SILERO_MIN_SILENCE_MS", "SILERO_PAD_MS",
             "SECOND_MODEL", "SAVA_THRESHOLD", "KEEP_SOUNDS", "SOUND_KINDS_TO_KEEP", "SOUND_MIN_PROB",
             "KEEP_AROUND_SPEECH_SEC", "FADE_MS"]

    values = {}
    for name in names:
        values[name] = getattr(speech_only_config, name)
    return values


def speech_seconds(speech):
    """How many seconds the (start, end) segments add up to."""
    total = 0.0
    for start, end in speech:
        total += end - start
    return total

