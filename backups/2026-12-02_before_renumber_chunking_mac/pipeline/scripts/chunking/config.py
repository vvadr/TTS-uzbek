"""
The settings of 04 chunking (scripts/chunking/chunking.py): where the recordings are cut.

04 also reads SPEECH_THRESHOLD (scripts/speech/config.py: which 40 ms frames are speech) and DIAR_THRESHOLD and
DIAR_ON_CLEAN (scripts/diarize/config.py).
"""


# ----- Speech and pauses -----

# Speech shorter than this (between two pauses) is treated as a pause: clicks, lip noise.
MIN_SPEECH_SEC = 0.12

# A pause shorter than this (inside speech) is treated as speech.
MIN_PAUSE_SEC = 0.08

# Inside continuous speech, a change of speaker shorter than this is ignored (the diarization flickering).
MIN_SPEAKER_SEC = 0.3

# A pause longer than this always ends a chunk. So no chunk holds a pause longer than this.
MAX_PAUSE_SEC = 1.0

# ----- Chunk length -----

# The longest a chunk may be. Longer speech is cut at its best pause.
MAX_CHUNK_SEC = 20.0

# When long speech is cut, no piece is left shorter than this. (A short turn on its own stays as it is.)
MIN_CHUNK_SEC = 1.0

# ----- Choosing cut points -----

# How the best pause for a cut is chosen. Each pause gets a score:
#     its length in seconds
#   + TURN_WEIGHT  x  SAVA's probability that the speaker's turn ended there
#   + QUIET_WEIGHT x  how silent its quietest moment is (0 = as loud as speech, 1 = SILENCE_DB under it)
TURN_WEIGHT = 1.0
QUIET_WEIGHT = 1.0

# This many dB under the recording's typical speech level counts as silence.
# (SAVA's pauses are not always silent: in a close-miked podcast the breaths are almost as loud as speech.)
SILENCE_DB = 30.0

# ----- Chunk edges and fades -----

# A chunk's edge goes out from its speech to the first silent moment, and keeps up to this much of the silence.
EDGE_PAD_SEC = 0.2

# ...but an edge goes at most this far from the speech to find silence (for example past a breath).
# With no silence that close, it goes to the quietest moment there.
MAX_EDGE_SEC = 0.6

# Where one chunk ends and the next begins with no pause between them (a change of speaker, a forced cut),
# the cut moves to the quietest moment this close to it.
CUT_SEARCH_SEC = 0.15

# Fade in / fade out at the start and end of every chunk, against clicks.
FADE_SEC = 0.01

# ----- Silencing non-speech -----

# True:  inside every chunk, everything that is not speech is silenced (breaths, laughs, coughs, noise, music),
#        exactly like 03's "speech" player plays it. The chunk keeps its length.
# False: the chunk stays as it was cut.
MUTE_NON_SPEECH = True

# Fade in / fade out at the edges of every silenced part, against clicks.
MUTE_RAMP_SEC = 0.01
