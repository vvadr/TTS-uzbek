"""
The settings of 08 speech, the last stage (scripts/speech/speech.py): Inworld SAVA, where the speech is.

SPEECH_THRESHOLD is read by 08 (its report) and the players. Chunking (03) no longer reads it.
"""


# The model: for every 40 ms, the probability of speech and the probability that the speaker's turn has ended.
SAVA_MODEL = "inworld/sava"

# A 40 ms frame is speech when SAVA's speech probability is at least this.
SPEECH_THRESHOLD = 0.5
