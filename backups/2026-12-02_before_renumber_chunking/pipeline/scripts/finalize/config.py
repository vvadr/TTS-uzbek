"""
The settings of 07 finalize (scripts/finalize/finalize.py): TitaNet, the guardrails, loudness, train / val.
"""


# ======================================================================================================================
# The training set: TitaNet, loudness, train / val
# ======================================================================================================================

# ----- Speaker verification -----

# TitaNet (NVIDIA): a "voice fingerprint" of every chunk, to check that its voice matches its speaker.
SPEAKER_MODEL = "nvidia/speakerverification_en_titanet_large"

# Chunks shorter than this don't count towards a speaker's average voice.
MIN_EMB_SEC = 2.0

# ----- Merging the speakers that are one voice -----

# A diarizer can give one person two names, and 07 then joins them. Nemotron's name for the host of oziga changed
# after an hour (speaker_0 became speaker_5); DiariZen split the voices of the serial into many fragments.
# Two speakers of the same recording are joined when their average voices (TitaNet, chunks of at least MIN_EMB_SEC)
# are at least this close (cosine); the one with more speech keeps its name. Measured on 2026-12-01: the two halves
# of one speaker's chunks are 0.85-1.0 apart, different people up to 0.65. None = never join.
MERGE_SPEAKERS_MIN_COSINE = 0.8

# ----- Loudness -----

# Every training chunk is brought to this loudness (ITU-R BS.1770)...
TARGET_LUFS = -23.0

# ...without any sample going above this.
PEAK_DBFS = -1.0

# ----- Train and validation split -----

# The share of each speaker's chunks that goes to val.txt (the rest goes to train.txt).
VAL_SHARE = 0.02

# The random seed of the train / val split (the same seed gives the same split).
SEED = 0

# ----- Overall confidence -----

# The stage scores whose average (geometric mean) is a chunk's "confidence".
CONFIDENCE_PARTS = [
    "diarization",
    "speech",
    "boundaries",
    "denoise",
    "asr",
    "align",
    "bursts",
    "speaker",
]


# ======================================================================================================================
# The guardrails: what may go into the training set
# ======================================================================================================================
#
# train.txt, val.txt and dataset_train/ get only the chunks that pass EVERY check:
# clean speech of one known speaker, with text that matches it.
#
# A chunk that fails stays in dataset/. Its reasons are written in its "excluded" field (metadata.json)
# and in dataset_train/excluded.csv.
#
# Always checked (no setting):
#     it has text, its speaker is known, no Whisper loop, no filler words, no characters a TTS can't read,
#     no second speaker in the transcript (Whisper's dash), and its voice is not closer to another speaker than to its own.
#
# The checks below can be turned off with None.

# ----- Duration and overlapping speakers -----

# Shorter chunks (a word or two) are left out.
MIN_TRAIN_SEC = 1.0

# Seconds two speakers may talk at the same time (measured by Nemotron, at DIAR_THRESHOLD).
MAX_OVERLAP_SEC = 0.0

# ----- Stage confidence thresholds -----

# Nemotron's average probability that the chunk's speaker is the one talking.
MIN_DIAR_CONF = 0.5

# SAVA's average speech probability over the chunk's speech (low: unclear speech, shouting, singing).
MIN_SPEECH_CONF = 0.7

# Under this, an edge of the chunk cuts through speech.
MIN_BOUNDARY_CONF = 0.5

# Under this, the Voice Isolator removed more than it kept under the speech (music or noise: the voice may sound damaged).
MIN_DENOISE_CONF = 0.5

# Whisper's average word probability.
MIN_ASR_CONF = 0.7

# How well the text matches the audio (MMS).
MIN_ALIGN_CONF = 0.5

# The highest probability of a laugh, cough, sigh... left inside the speech.
MAX_BURST_PROB = 0.5

# TitaNet: how close the voice is to its speaker's average voice.
MIN_SPEAKER_CONF = 0.3

# ----- Overall confidence threshold -----

# The overall confidence. None = not checked.
MIN_CONFIDENCE = None
