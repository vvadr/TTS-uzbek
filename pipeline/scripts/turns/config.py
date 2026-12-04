"""
The settings of 05 turns (scripts/turns/turns.py): the pieces the ASR hears.

05 takes 03's diarized pieces (one speaker each, in speaking order, the same speaker's turns in a row joined, trimmed to
Silero's speech) and makes them fit the ASR: Whisper hears 30 s at a time. A piece longer than MAX_PIECE_SEC is cut,
but only in a pause; a piece without a pause stays whole, however long (the user, 2026-12-03: "just cut in the long
pause, if it doesnt contain it, just leave it"; the ASR server cuts long audio into windows by itself).
05 writes no audio: 06 cuts the pieces out of the speech-only recording when it sends them.

The settings that all steps share (folders, SAMPLE_RATE, FORCE) are in pipeline/config.py.
"""


# ----- How long a piece may be -----

# Whisper hears at most this many seconds at once.
ASR_WINDOW_SEC = 30.0

# Seconds of the recording added on each side of every piece, for the ASR to hear (the pieces then overlap).
# 0 since 2026-12-03 evening (the user: "dont make it overlapping"): every moment is in one piece only.
# (It was 1.5 s, the checklist's "alignment with 1.5 s of context".)
CONTEXT_SEC = 0.0

# A piece longer than this is cut in a pause (with its context it then fits in one Whisper window).
MAX_PIECE_SEC = ASR_WINDOW_SEC - 2 * CONTEXT_SEC

# When a long piece is cut, no part is left shorter than this (seconds): a very short part gives the ASR little to go on.
# (A short turn on its own stays as it is: a "mhm" of 0.5 s is one piece.)
MIN_PIECE_SEC = 5.0

# ----- Where a long piece is cut -----

# A long piece is cut in the longest pause that keeps the part at most MAX_PIECE_SEC long, at the quietest 10 ms of that
# pause; with none, in the first pause after that (the part is then longer than MAX_PIECE_SEC); with no pause at all,
# not at all (in 001 an ad talks 34 s without a pause: it stays one piece). Never inside speech.
# A pause is a gap between two pieces of Silero's speech (saved by 04), at least this many seconds long.
MIN_PAUSE_SEC = 0.1
