"""
The settings of 02 diarize (scripts/diarize/): who speaks when.

Two models can diarize, and pipeline/config.py's DIARIZER picks the one 02 uses:
    Nemotron 3 Diarization (NVIDIA)   the DIAR_ settings below          (diarize.py)
    DiariZen (BUT-FIT)                the DIARIZEN_ settings below      (diarizen.py)
08 speaker check uses the other one (pipeline/config.py's SPEAKER_CHECKER) with these same settings, on one chunk at a
time. 04 chunking also reads DIAR_THRESHOLD and DIAR_ON_CLEAN.
"""


# ======================================================================================================================
# Nemotron 3 Diarization
# ======================================================================================================================

# ----- Model and input -----

# The model: up to 8 speakers, and it can hear two people talking at once.
DIAR_MODEL = "nvidia/Nemotron-3-Diarization"

# True:  Nemotron listens to 01's denoised recording. Without the music it finds more of the speech
#        (in 002: 83% of the speech instead of 75%).
# False: it listens to the original recording.
# If you change this, 02 diarizes again by itself.
DIAR_ON_CLEAN = True

# ----- Streaming -----

# The model's streaming settings, counted in frames of 80 ms (12.5 frames = 1 second).
# Since 2026-12-01 they are set for the best result, not for a short delay (the model card's values were
# 340 / 40 / 40 / 300 / 264, about 30 s of latency). Bigger chunks give each decision more context and a bigger
# speaker memory remembers more of every voice. Together they hold 600 + 40 + 80 + 500 = 1220 frames (98 s),
# just under the 105 s sessions the model was trained on: going further would take it past what it has seen.
DIAR_STREAMING = dict(
    chunk_len=600,                # frames the model processes at once (48 s)
    chunk_right_context=40,       # frames it looks ahead after each chunk (3.2 s)
    fifo_len=80,                  # recent frames kept in a queue between chunks (6.4 s)
    spkcache_update_period=600,   # frames moved into the speaker memory at a time: NeMo needs chunk_len..chunk_len + fifo_len
    spkcache_len=500,             # frames the speaker memory holds, the model's memory of every voice (40 s)
)

# ----- Speaker detection -----

# A speaker counts as talking in a frame when the model's probability is at least this.
# Two speakers at once above it = "overlap". (DiariZen gives no probabilities: as the DIARIZER, its turns become
# 1 where a speaker talks and 0 elsewhere, so any threshold counts its turns as they are.)
DIAR_THRESHOLD = 0.8


# ======================================================================================================================
# DiariZen
# ======================================================================================================================
#
# Used wherever DiariZen runs: in 02 when it is the DIARIZER (whole recordings), in 08 when it is the SPEAKER_CHECKER
# (one chunk at a time). DiariZen runs on the GPU (about 0.35 s per chunk on the Spark).

# ----- DiariZen's models -----

# The DiariZen model (WavLM-Large pruned to 20% + Conformer, then VBx clustering).
# Its weights are CC BY-NC 4.0: research and academic use only.
DIARIZEN_MODEL = "BUT-FIT/diarizen-wavlm-large-s80-md"

# The voice-fingerprint model DiariZen uses to tell the voices apart.
DIARIZEN_EMBEDDING = "pyannote/wespeaker-voxceleb-resnet34-LM"

# ----- DiariZen's settings (set for the best result, not for speed: 2026-12-01) -----

# Seconds of audio DiariZen looks at in one window: the 16 s its model was made for.
# A chunk (08) up to that long is one window (about 0.35 s on the Spark's GPU); a recording (02) is many.
DIARIZEN_SEG_SEC = 16

# How far the window moves each time, as a share of the window: 0.025 = every 0.4 s (DiariZen's default is 0.1).
# Smaller = every moment is judged by more windows; only chunks longer than one window get slower.
DIARIZEN_STEP = 0.025

# How many windows are processed together. It changes speed and memory, not the result.
DIARIZEN_BATCH = 32

# True = smooth DiariZen's speech decisions over time, so very short flickers disappear.
DIARIZEN_MEDIAN_FILTER = True

# How the speakers of the windows are joined: "VBxClustering" (DiariZen's default) or "AgglomerativeClustering".
DIARIZEN_CLUSTERING = "VBxClustering"

# The fewest and the most speakers DiariZen may find in one recording (02) or one chunk (08).
DIARIZEN_MIN_SPEAKERS = 1
DIARIZEN_MAX_SPEAKERS = 20

# How close two voices must be to start in the same group. Higher = fewer groups, so fewer speakers.
# This and the three below are DiariZen's tuned values: changing them changes how many speakers it finds,
# not how well it listens.
DIARIZEN_AHC_THRESHOLD = 0.6

# VBxClustering only: the first grouping rule, how much the voice evidence counts (Fa), how strongly the number of
# speakers is held down (Fb), and the size each voice fingerprint is shrunk to before comparing.
DIARIZEN_AHC_CRITERION = "distance"
DIARIZEN_FA = 0.07
DIARIZEN_FB = 0.8
DIARIZEN_LDA_DIM = 128

# VBxClustering only: the most refinement rounds VBx may run (DiariZen's default is 20).
DIARIZEN_MAX_ITERS = 50

# AgglomerativeClustering only: groups with fewer windows than this do not count as a speaker.
DIARIZEN_MIN_CLUSTER_SIZE = 13
