"""
The settings of 08 chunking (scripts/chunking/chunking.py): where the recordings are cut.

The speech is DiariZen's turns (02). Silencing what is not speech (breaths, laughs, noise) is not done here any more:
it belongs to the speech stage (SAVA), which is now the last stage of the pipeline (08).
The settings that all steps share (folders, SAMPLE_RATE, the REVIEW_ settings of the examples) are in pipeline/config.py.
"""


# ----- Speech and pauses -----

# Speech shorter than this (between two pauses) is treated as a pause: clicks, lip noise.
MIN_SPEECH_SEC = 0.12

# A pause shorter than this (inside speech) is treated as speech.
MIN_PAUSE_SEC = 0.08

# Inside continuous speech, a change of speaker shorter than this is ignored (the diarization flickering).
MIN_SPEAKER_SEC = 0.3

# ----- Chunk length: when one speaker's speech is cut (the user's rule, 2026-12-03) -----
# A change of speaker always ends a chunk. One speaker's speech stays in ONE chunk, across its pauses, and is cut only
# when BOTH are true: it is longer than MAX_CHUNK_SEC, and it has a pause of at least MAX_PAUSE_SEC to cut at.
# Without such a pause it is not cut at all (no cut inside speech, no cut at a short pause): the chunk is then longer
# than MAX_CHUNK_SEC.

# The longest a chunk should be. Longer speech of one speaker is cut at its best pause of MAX_PAUSE_SEC or more
# (best = the longest and quietest, that leaves the chunk at most this long; when there is none, the first one after).
MAX_CHUNK_SEC = 30.0

# A long chunk is cut only at a pause at least this long. Shorter pauses never cut a chunk.
MAX_PAUSE_SEC = 2.0

# A pause at least this long ends the chunk even when the chunk is short (seconds). None = never: only MAX_CHUNK_SEC
# decides, so a short chunk may hold a long silence (in the series, up to ~20 s between two lines of one actor).
ALWAYS_CUT_PAUSE_SEC = None

# When long speech is cut, no piece is left shorter than this. (A short turn on its own stays as it is.)
MIN_CHUNK_SEC = 1.0

# ----- Choosing cut points -----

# How the best pause for a cut is chosen. Each pause gets a score:
#     its length in seconds
#   + QUIET_WEIGHT x  how silent its quietest moment is (0 = as loud as speech, 1 = SILENCE_DB under it)
QUIET_WEIGHT = 1.0

# This many dB under the recording's typical speech level counts as silence.
# (Pauses are not always silent: in a close-miked podcast the breaths are almost as loud as speech.)
SILENCE_DB = 30.0

# ----- Chunk edges and fades -----

# A chunk's edge goes out from its speech to the first silent moment, and keeps up to this much of the silence.
EDGE_PAD_SEC = 0.2

# ...but an edge goes at most this far from the speech to find silence (for example past a breath).
# With no silence that close, it goes to the quietest moment there.
MAX_EDGE_SEC = 0.6

# Where one chunk ends and the next begins with no pause between them (a change of speaker),
# the cut moves to the quietest moment this close to it.
CUT_SEARCH_SEC = 0.15

# Fade in / fade out at the start and end of every chunk, against clicks.
FADE_SEC = 0.01
