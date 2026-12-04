"""
05 turns: the pieces the ASR hears. One speaker each, cut only in pauses, with CONTEXT_SEC on each side (0: none).

Why: 08 cuts the final chunks around the words, so the words must be known first (06 the ASR, 07 the alignment).
The ASR hears one speaker's turn at a time (03, DiariZen), and Whisper hears at most 30 s: a longer turn is cut.

How, step by step (one function each; the notebook 05_turns calls make_pieces, which calls them in this order):

    1. (03)              03's diarized pieces (config.DIARIZED_DIR/<name>.json): one speaker each, in speaking order,
                         the same speaker's turns in a row joined, trimmed to Silero's speech.
    2. pauses_inside     Silero's pauses inside a piece (04 saved Silero's speech: config.SOUNDS_DIR/<name>.json),
                         at least MIN_PAUSE_SEC long.
    3. split_piece       A piece longer than MAX_PIECE_SEC is cut, from its start, only in pauses: in the longest pause
                         that leaves the part MIN_PIECE_SEC to MAX_PIECE_SEC long (and at least MIN_PIECE_SEC after it),
                         at the pause's quietest 10 ms; with none, in the first pause after that; with no pause left,
                         the rest stays whole (longer than MAX_PIECE_SEC).
    4. add_context       Every piece gets CONTEXT_SEC of the recording on each side (never past its start or end).
    5. overlap_seconds   How long another speaker also talks inside the piece (DiariZen's turns, 03's RTTM).

The result, config.TURNS_DIR/<name>.json:
    settings   the settings of turns/config.py it was made with
    pieces     one entry per piece, in time order:
               index                        its number in the recording: 0, 1, 2, ...
               speaker                      03's speaker
               start, end                   the piece in the recording (seconds): the words inside belong to it
               context_start, context_end   what the ASR hears: the piece and up to CONTEXT_SEC on each side
               cut_start, cut_end           how each edge was made: "turn" (03's edge: another speaker talks, or the
                                            recording starts / ends) or "pause" (cut in a pause of a longer turn)
               from_file                    03's diarized file the piece comes from
               inside                       True for a short turn inside another speaker's speech (03)
               overlap_sec                  seconds another speaker also talks inside the piece (DiariZen)
"""

import numpy as np

from ..common import FRAMES_PER_SECOND

# This step's settings (turns/config.py).
from . import config as turns_config


# ======================================================================================================================
# Steps 2-5
# ======================================================================================================================

def pauses_inside(piece_start, piece_end, speech):
    """
    Step 2: Silero's pauses inside a piece, at least MIN_PAUSE_SEC long: [(start, end), ...] in seconds.
    speech: Silero's speech in the whole recording, [(start, end), ...] in time order.
    """
    # Silero's speech inside the piece.
    inside = []
    for start, end in speech:
        if end > piece_start and start < piece_end:
            inside.append((max(start, piece_start), min(end, piece_end)))

    # The gaps between them.
    pauses = []
    for (_, end_before), (start_after, _) in zip(inside, inside[1:]):
        if start_after - end_before >= turns_config.MIN_PAUSE_SEC:
            pauses.append((end_before, start_after))

    return pauses


def quietest_moment(level, start, end):
    """The middle of the quietest 10 ms between start and end (seconds). level: the dB of every 10 ms (04's levels_db)."""
    first_frame = int(np.ceil(start * FRAMES_PER_SECOND))
    end_frame = min(len(level), int(np.floor(end * FRAMES_PER_SECOND)))

    if end_frame <= first_frame:
        return (start + end) / 2

    quietest_frame = first_frame + int(np.argmin(level[first_frame:end_frame]))
    return (quietest_frame + 0.5) / FRAMES_PER_SECOND


def split_piece(start, end, pauses, level):
    """
    Step 3: cuts one piece into parts of at most MAX_PIECE_SEC (see the top of this file).
    Returns [(part_start, part_end, how_it_starts, how_it_ends), ...]. "turn" marks the piece's own two edges.
    """
    parts = []
    position = start
    how_it_starts = "turn"

    while end - position > turns_config.MAX_PIECE_SEC:
        # Where this part may end: at least MIN_PIECE_SEC after its start and at least MIN_PIECE_SEC before the end
        # of the piece; best at most MAX_PIECE_SEC after its start.
        earliest = position + turns_config.MIN_PIECE_SEC
        latest = position + turns_config.MAX_PIECE_SEC
        last_possible = end - turns_config.MIN_PIECE_SEC

        # The pauses where this part may end, each cut at its quietest moment: in reach (the part stays at most
        # MAX_PIECE_SEC long), and further on (the part gets longer: used only when none is in reach).
        in_reach = []
        further_on = []
        for pause_start, pause_end in pauses:
            cut = quietest_moment(level, pause_start, pause_end)
            if cut < earliest or cut > last_possible:
                continue
            if cut <= latest:
                in_reach.append((pause_end - pause_start, cut))
            else:
                further_on.append(cut)

        if in_reach:
            _, cut = max(in_reach)              # the longest pause (on a tie, the later one)
        elif further_on:
            cut = min(further_on)               # the first pause after: the part gets as little too long as can be
        else:
            break                               # no pause left: the rest stays whole, however long

        parts.append((position, cut, how_it_starts, "pause"))
        position = cut
        how_it_starts = "pause"

    parts.append((position, end, how_it_starts, "turn"))

    return parts


def add_context(start, end, duration):
    """Step 4: what the ASR hears: the piece and up to CONTEXT_SEC on each side, inside the recording (seconds)."""
    context_start = max(0.0, start - turns_config.CONTEXT_SEC)
    context_end = min(duration, end + turns_config.CONTEXT_SEC)
    return context_start, context_end


def overlap_seconds(start, end, speaker, turns):
    """Step 5: seconds in which another speaker also talks between start and end (DiariZen's turns, as in 03)."""
    overlap = 0.0
    for turn_start, turn_end, turn_speaker in turns:
        if turn_speaker != speaker and turn_start < end and turn_end > start:
            overlap += min(turn_end, end) - max(turn_start, start)
    return overlap


# ======================================================================================================================
# The pieces of one recording
# ======================================================================================================================

def make_pieces(diarized_pieces, speech, level, turns, duration):
    """
    The pieces of one recording, in time order (steps 2-5; see the top of this file for their fields).

    diarized_pieces:  03's pieces (the "pieces" of config.DIARIZED_DIR/<name>.json)
    speech:           Silero's speech in the whole recording (the "speech" of config.SOUNDS_DIR/<name>.json)
    level:            the dB of every 10 ms of the speech-only recording (sounds.levels_db)
    turns:            DiariZen's turns (03's RTTM)
    duration:         the recording's length in seconds
    """
    pieces = []

    for diarized in diarized_pieces:
        pauses = pauses_inside(diarized["start"], diarized["end"], speech)
        parts = split_piece(diarized["start"], diarized["end"], pauses, level)

        for part_start, part_end, how_it_starts, how_it_ends in parts:
            context_start, context_end = add_context(part_start, part_end, duration)

            pieces.append({
                "index": 0,
                "speaker": diarized["speaker"],
                "start": round(part_start, 3),
                "end": round(part_end, 3),
                "context_start": round(context_start, 3),
                "context_end": round(context_end, 3),
                "cut_start": how_it_starts,
                "cut_end": how_it_ends,
                "from_file": diarized["file"],
                "inside": diarized["inside"],
                "overlap_sec": round(overlap_seconds(part_start, part_end, diarized["speaker"], turns), 2),
            })

    # In time order (a piece inside another speaker's speech comes after the piece it is inside), numbered.
    pieces.sort(key=lambda piece: (piece["start"], piece["end"]))
    for index, piece in enumerate(pieces):
        piece["index"] = index

    return pieces


def settings():
    """The settings the pieces were made with (turns/config.py), saved next to them."""
    names = ["ASR_WINDOW_SEC", "CONTEXT_SEC", "MAX_PIECE_SEC", "MIN_PIECE_SEC", "MIN_PAUSE_SEC"]

    values = {}
    for name in names:
        values[name] = getattr(turns_config, name)
    return values


# ======================================================================================================================
# What 05 leaves out (the "left out" cell at the end of 05_turns, scripts/dropped.py)
# ======================================================================================================================

def what_05_left_out(diarized_pieces, pieces, n_frames):
    """
    Where 05's pieces leave out audio that 03's files hold. 05 only cuts 03's pieces in pauses, so this should be
    nowhere; the cell checks it.

    diarized_pieces: 03's pieces (config.DIARIZED_DIR/<name>.json); pieces: 05's (config.TURNS_DIR/<name>.json).
    Returns {reason: mask}, True for every 10 ms (n_frames of them) in a file of 03 and in no piece of 05.
    """
    from ..dropped import mask_of

    spans_03 = []
    for piece in diarized_pieces:
        spans_03.append((piece["start"], piece["end"]))

    spans_05 = []
    for piece in pieces:
        spans_05.append((piece["start"], piece["end"]))

    return {"in 03's files, in no piece of 05": mask_of(spans_03, n_frames) & ~mask_of(spans_05, n_frames)}
