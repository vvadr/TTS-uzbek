"""
The settings of 04 turns (scripts/turns/turns.py): the pieces the ASR hears.

04 takes 02's diarized pieces (one speaker each, in speaking order, the same speaker's turns in a row joined, trimmed to
Silero's speech) and makes them fit the ASR: Whisper hears at most 30 s at a time. A piece longer than MAX_PIECE_SEC is
cut at its longest pause, and every piece gets CONTEXT_SEC of the recording on each side, so that a word cut at an edge
is still heard whole. 04 writes no audio: 05 cuts the pieces out of the denoised recording when it sends them.

The settings that all steps share (folders, SAMPLE_RATE, FORCE) are in pipeline/config.py.
"""


# ----- How long a piece may be -----

# Whisper hears at most this many seconds at once.
ASR_WINDOW_SEC = 30.0

# Seconds of the recording added on each side of every piece. The ASR (05) and the alignment (06) hear them, so a word
# at the edge of a piece is heard whole; 07 keeps only the words inside the piece. 1.5 s, as the checklist asks
# ("alignment with 1.5 s of context").
CONTEXT_SEC = 1.5

# The longest a piece may be without its context: with its context it then fits in one Whisper window
# (27 + 1.5 + 1.5 = 30 s).
MAX_PIECE_SEC = ASR_WINDOW_SEC - 2 * CONTEXT_SEC

# When a long piece is cut, no part is left shorter than this (seconds): a very short part gives the ASR little to go on.
# (A short turn on its own stays as it is: a "mhm" of 0.5 s is one piece.)
MIN_PIECE_SEC = 5.0

# ----- Where a long piece is cut -----

# A long piece is cut in the longest pause that keeps the part at most MAX_PIECE_SEC long, at the quietest 10 ms of that
# pause. A pause is a gap between two pieces of Silero's speech (saved by 03), at least this many seconds long.
MIN_PAUSE_SEC = 0.1

# With no such pause (in 001 the host once talks 34 s without a pause of 0.1 s), the cut goes to the quietest 10 ms of
# the last this many seconds before MAX_PIECE_SEC. It may then fall inside a word: the context on both sides still lets
# the ASR hear that word whole.
QUIET_SEARCH_SEC = 5.0
