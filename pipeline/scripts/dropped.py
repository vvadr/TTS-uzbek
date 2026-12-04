"""
What a stage leaves out of the recording, to look at and listen to: the "left out" cells at the end of 01, 02, 03, 05, 06.

A stage keeps some stretches of the recording (02: the speech; 03: its files; 05: its pieces; 06: the pieces it has words for).
Everything else it left out. The stage's own code says WHERE it left something out and WHY (one True/False mask per
reason, on a grid of 10 ms frames: common.FRAMES_PER_SECOND); this file says WHAT each left-out stretch is and plays it.

What a left-out stretch is (Silero and the level, with 04's settings: scripts/sounds/config.py):
    speech    Silero hears speech there: the stage lost speech
    sound     no speech, but audible: at most AUDIBLE_DB under the recording's speech level
              (breaths, laughs, coughs, music, noise)
    silence   quieter than that

Used by the notebooks like this:
    heard = dropped.speech_and_level(speech_only_path)                   # Silero + the level of every 10 ms
    reasons = diarize.what_03_left_out(saved, len(heard["level"]))       # the stage's own: {reason: mask}
    stretches = dropped.left_out_stretches(reasons, heard)
    dropped.print_summary(stretches, heard)
    dropped.listen(stretches, ["speech", "sound"], 5, [("speech only", speech_only_path)], context_sec=1.0)
"""

import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf

from . import common
from .common import FRAMES_PER_SECOND
from .sounds import config as sounds_config
from .sounds import sounds

# The three kinds of left-out audio, in the order they are printed.
KINDS = ["speech", "sound", "silence"]


# ======================================================================================================================
# What Silero hears, and how loud every 10 ms is
# ======================================================================================================================

def speech_and_level(audio_path, speech=None, silero=None):
    """
    What Silero hears and how loud every 10 ms is, in one recording (it hears a 16 kHz copy, which is not kept).

    speech: Silero's speech when it is already known: [(start, end), ...] in seconds (04 saves it as the "speech" of
            config.SOUNDS_DIR/<name>.json). None = Silero hears the recording now, with 04's settings.
    silero: Silero's model, when it is already loaded (sounds.load_silero()). None = it is loaded here.

    Returns a dict:
        speech         Silero's speech, [(start, end), ...] in seconds
        level          the level of every 10 ms, in dB (sounds.levels_db)
        is_speech      True for every 10 ms inside Silero's speech
        speech_level   the recording's typical speech level: the median level of its speech (dB)
        is_audible     True for every 10 ms at most AUDIBLE_DB under the speech level
    """
    # The 16 kHz copy, read into memory.
    with tempfile.TemporaryDirectory() as folder:
        copy_16k = Path(folder) / "16k.wav"
        common.wav16(audio_path, copy_16k)
        audio_16k, _ = sf.read(copy_16k, dtype="float32")

    # Silero's speech, unless it is already known.
    if speech is None:
        if silero is None:
            silero = sounds.load_silero()
        speech = sounds.speech_segments(silero, audio_16k)

    # The level of every 10 ms, and which 10 ms are speech and which are audible.
    level = sounds.levels_db(audio_16k)
    is_speech = sounds.speech_mask(speech, len(level))
    speech_level = sounds.speech_level_db(level, is_speech)
    is_audible = level >= speech_level - sounds_config.AUDIBLE_DB

    return {
        "speech": speech,
        "level": level,
        "is_speech": is_speech,
        "speech_level": speech_level,
        "is_audible": is_audible,
    }


def mask_of(spans, n_frames):
    """True for every 10 ms frame inside one of the spans: [(start, end), ...] in seconds."""
    mask = np.zeros(n_frames, dtype=bool)

    for start, end in spans:
        first_frame = max(0, int(round(start * FRAMES_PER_SECOND)))
        end_frame = min(n_frames, int(round(end * FRAMES_PER_SECOND)))
        mask[first_frame:end_frame] = True

    return mask


# ======================================================================================================================
# The left-out stretches: where, why, and what they are
# ======================================================================================================================

def left_out_stretches(reasons, heard):
    """
    Every left-out stretch of the recording, with what it is.

    reasons: {reason: mask}, from the stage's own code: True for every 10 ms the stage left out for that reason.
    heard:   speech_and_level() of the recording.

    Returns [{"reason", "kind", "start", "end", "seconds", "loudest_db"}, ...] in time order. Each stretch is one kind
    only (a left-out gap that holds a word at its edge gives a "speech" stretch and a "silence" stretch).
    loudest_db: the loudest 10 ms of the stretch, in dB under (-) or over (+) the recording's speech level.
    """
    level = heard["level"]
    n_frames = len(level)

    stretches = []

    for reason, mask in reasons.items():
        mask = mask[:n_frames]

        # The stage's left-out frames, split into the three kinds.
        is_speech = heard["is_speech"][:len(mask)]
        is_audible = heard["is_audible"][:len(mask)]
        of_kind = {
            "speech": mask & is_speech,
            "sound": mask & ~is_speech & is_audible,
            "silence": mask & ~is_speech & ~is_audible,
        }

        # Every run of frames of one kind is one stretch.
        for kind, kind_mask in of_kind.items():
            for first_frame, end_frame in common.runs(kind_mask):
                stretches.append({
                    "reason": reason,
                    "kind": kind,
                    "start": first_frame / FRAMES_PER_SECOND,
                    "end": end_frame / FRAMES_PER_SECOND,
                    "seconds": (end_frame - first_frame) / FRAMES_PER_SECOND,
                    "loudest_db": round(float(level[first_frame:end_frame].max() - heard["speech_level"]), 1),
                })

    stretches.sort(key=lambda stretch: stretch["start"])
    return stretches


def print_summary(stretches, heard, title="left out"):
    """How much was left out, for every reason and kind: how many stretches and how many seconds."""
    recording_seconds = len(heard["level"]) / FRAMES_PER_SECOND
    speech_seconds = heard["is_speech"].sum() / FRAMES_PER_SECOND

    # The total, and how much of it is speech.
    left_out_seconds = sum(stretch["seconds"] for stretch in stretches)
    lost_speech_seconds = sum(stretch["seconds"] for stretch in stretches if stretch["kind"] == "speech")
    print(f"{title}: {left_out_seconds / 60:.2f} min of the {recording_seconds / 60:.1f} min recording "
          f"({100 * left_out_seconds / max(recording_seconds, 1e-9):.1f}%); speech in it: {lost_speech_seconds:.1f} s "
          f"({100 * lost_speech_seconds / max(speech_seconds, 1e-9):.2f}% of Silero's {speech_seconds / 60:.1f} min)")

    # One line per reason and kind.
    reasons = []
    for stretch in stretches:
        if stretch["reason"] not in reasons:
            reasons.append(stretch["reason"])

    for reason in reasons:
        print(f"    {reason}:")

        for kind in KINDS:
            of_kind = [stretch for stretch in stretches if stretch["reason"] == reason and stretch["kind"] == kind]
            if not of_kind:
                continue

            seconds = sum(stretch["seconds"] for stretch in of_kind)
            longest = max(stretch["seconds"] for stretch in of_kind)
            print(f"        {kind:8s} {len(of_kind):5d} stretches  {seconds:8.1f} s   longest {longest:.2f} s")


# ======================================================================================================================
# Listening
# ======================================================================================================================

def read_part(path, start, end):
    """The audio of a wav file from start to end (seconds), one channel, at the file's own rate: (samples, rate)."""
    sample_rate = sf.info(str(path)).samplerate
    samples, _ = sf.read(str(path), start=int(start * sample_rate), stop=int(end * sample_rate), dtype="float32",
                         always_2d=True)
    return samples.mean(axis=1), sample_rate


def listen(stretches, kinds, how_many, players, context_sec=1.0, reasons=None, louder_db=0.0):
    """
    Plays the longest left-out stretches of every kind in kinds, how_many of each.

    players:     [(label, wav path), ...]: the recordings to play the stretch from (01: the original and the denoised one)
    context_sec: seconds of the recording played before and after the stretch, to hear it where it was
    reasons:     only the stretches left out for these reasons (None = all)
    louder_db:   play every player this many dB louder (0 = the real level). The same for all players, so they can
                 still be compared by ear. For a quiet recording: ICHKARIDA's speech is at -36 dBFS, 20 makes it normal.

    For every stretch: the stretch alone (from the first player's recording), then the stretch with context_sec
    around it from every recording.
    """
    if louder_db:
        print(f"(every player is played {louder_db:+.0f} dB louder than the recording; what goes past full scale is clipped)")

    for kind in kinds:

        # The stretches of this kind, the longest first.
        of_kind = []
        for stretch in stretches:
            if stretch["kind"] != kind:
                continue
            if reasons is not None and stretch["reason"] not in reasons:
                continue
            of_kind.append(stretch)
        of_kind.sort(key=lambda stretch: -stretch["seconds"])

        seconds = sum(stretch["seconds"] for stretch in of_kind)
        print()
        print(f"========== {kind}: {len(of_kind)} stretches, {seconds:.1f} s; playing the {min(how_many, len(of_kind))} "
              f"longest ==========")

        for stretch in of_kind[:how_many]:
            play_stretch(stretch, players, context_sec, louder_db)


def play_stretch(stretch, players, context_sec, louder_db=0.0):
    """One left-out stretch: alone, then with context_sec around it from every recording of players."""
    from IPython.display import Audio, display

    start = stretch["start"]
    end = stretch["end"]

    # How much louder every player plays (1 = the real level).
    gain = 10 ** (louder_db / 20)

    # Where the stretch is inside the player with context (the context is shorter at the recording's start).
    context_start = max(0.0, start - context_sec)
    context_end = end + context_sec

    print(f"{recording_time(start)}-{recording_time(end)} ({stretch['seconds']:.2f} s)   {stretch['reason']}   "
          f"loudest {stretch['loudest_db']:+.1f} dB vs speech   with context it is "
          f"{start - context_start:.2f}-{end - context_start:.2f} s of the player")

    # The stretch alone, from the first recording.
    label, path = players[0]
    samples, sample_rate = read_part(path, start, end)
    print(f"    alone ({label}):")
    display(Audio(np.clip(samples * gain, -1, 1), rate=sample_rate, normalize=False))

    # The stretch with context, from every recording.
    for label, path in players:
        samples, sample_rate = read_part(path, context_start, context_end)
        print(f"    with {context_sec:.1f} s around it ({label}):")
        display(Audio(np.clip(samples * gain, -1, 1), rate=sample_rate, normalize=False))


def recording_time(seconds):
    """A time in the recording as minutes:seconds, e.g. 125.4 -> "2:05.40"."""
    minutes = int(seconds // 60)
    return f"{minutes}:{seconds - 60 * minutes:05.2f}"
