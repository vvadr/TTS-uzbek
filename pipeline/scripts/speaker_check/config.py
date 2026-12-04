"""
The settings of 11 speaker check (scripts/speaker_check/speaker_check.py).

11: pipeline/config.py's SPEAKER_CHECKER listens to every chunk of dataset_train/ on its own and flags the chunks in
which it hears two or more speakers. A flagged chunk stays in train.txt / val.txt, gets a note in metadata.json and a
line in dataset_train/flagged_speakers.csv.

The checker's own settings (Nemotron's DIAR_ and DiariZen's DIARIZEN_ settings) are in scripts/diarize/config.py:
02 and 10 use the same ones.
"""


# ----- When a chunk is flagged -----

# A speaker counts only when the SPEAKER_CHECKER hears them for at least this many seconds inside the chunk.
# Two or more such speakers = flagged. (Shorter bits are often a breath or a click given to someone else.)
SPEAKER_CHECK_MIN_SEC = 0.3
