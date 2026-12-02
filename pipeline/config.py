"""
All the settings of the pipeline, in one place.

Every notebook starts with `import config as C`, so a setting is read as `C.SAMPLE_RATE`, `C.MAX_CHUNK_SEC`, and so on.
After you change something here, run the first cell of the notebook again (it reloads this file).

What the pipeline makes:
    - Every stage gives every chunk a score from 0 (unsure) to 1 (sure) for what it checked.
      07 combines them into one number per chunk: "confidence".
    - The training set holds CLEAN SPEECH ONLY:
        04 silences everything inside a chunk that is not speech (breaths, laughs, noise, music),
        07 lets a chunk into train / val only when it passes every guardrail (at the end of this file).
      Chunks that fail stay in dataset/, with the reasons written next to them.
"""

import os
from pathlib import Path


# ======================================================================================================================
# Which recordings, and where everything goes
# ======================================================================================================================

# ----- Run and input recordings -----

# Name of this run. Everything the pipeline makes goes into runs/<RUN>/.
# None puts it in the project root instead.
#   "test"           the main dataset: Nemotron diarizes (02), DiariZen checks (08)
#   "diarizen_main"  the same two recordings with the roles swapped (2026-12-01): DiariZen diarizes, Nemotron checks
# To run another run without editing this file, put TTS_RUN=<name> before the command:
#   TTS_RUN=diarizen_main scripts/run_pipeline.sh 07 08
RUN = os.environ.get("TTS_RUN", "test")

# The wav files of data/raw_audios/ to use. They are numbered 001, 002, ... in this sorted order.
# None = every wav in the folder.
AUDIOS = [
    "oziga_ishonchi_pastlar_bu_X8HMbORv14U.wav",
    "shaytanat_qism_milliy_serial_AsthRnnwvD4.wav",
]

# ----- Audio and execution -----

# Every input wav must have this sample rate. No stage changes the rate of the audio it keeps.
SAMPLE_RATE = 48000

# Where the models run: "cuda" (the GPU) or "cpu".
DEVICE = "cuda"

# False: a notebook skips the work it has already done (its output files exist).
# True:  the notebook you run does all of its work again.
FORCE = False


# ----- folders (you normally don't change these) -----

# The project folder: the first folder above this file that holds pyproject.toml.
ROOT = next(folder for folder in Path(__file__).resolve().parents if (folder / "pyproject.toml").exists())

# The folder of this run.
if RUN is None:
    BASE = ROOT
else:
    BASE = ROOT / "runs" / RUN

AUDIO_DIR = ROOT / "data" / "raw_audios"      # the input recordings (shared by every run)
OUTPUTS = BASE / "outputs"                    # what the stages make on the way

CLEAN_DIR = OUTPUTS / "clean"                 # 01: <name>.wav, the denoised recording (48 kHz)
DIAR_DIR = OUTPUTS / "diarization"            # 02: <name>.rttm and <name>.probs.npz (who speaks when)
SPEECH_DIR = OUTPUTS / "speech"               # 03: <name>.npz, SAVA's speech and end-of-turn curves
CACHE_DIR = OUTPUTS / "cache"                 # 05-07: model results per chunk, so a rerun only does what is new

DATASET = BASE / "dataset"                    # 04-06: chunks/*.wav and metadata.json (every chunk)
DATASET_TRAIN = BASE / "dataset_train"        # 07: the training set (clean chunks only) with train.txt / val.txt
LOG_DIR = BASE / "logs"                       # scripts/run_pipeline.sh and full.ipynb write the log of each step here

# ----- Which diarization model does what -----

# DIARIZER:        who diarizes the recordings in 02; its speakers become the chunks' speakers.
# SPEAKER_CHECKER: who checks every chunk of the training set for a second speaker in 08 (it only flags).
# Each is "nemotron" or "diarizen". They follow the run, so that a run is always made the same way.
if RUN == "diarizen_main":
    DIARIZER = "diarizen"
    SPEAKER_CHECKER = "nemotron"
else:
    DIARIZER = "nemotron"
    SPEAKER_CHECKER = "diarizen"

# ----- The venv of every step (made from the two choices above) -----

# Steps that must run in .venv-nemo (NeMo needs Python 3.12): 07 (TitaNet), and 02 / 08 when Nemotron does them.
NEMO_STEPS = ["07"]

# Steps that must run in .venv-diarizen (DiariZen needs numpy 1.26 and its own pyannote-audio 3.1.1).
# Every other step runs in .venv-denoise.
DIARIZEN_STEPS = []

if DIARIZER == "nemotron":
    NEMO_STEPS.append("02")
else:
    DIARIZEN_STEPS.append("02")

if SPEAKER_CHECKER == "nemotron":
    NEMO_STEPS.append("08")
else:
    DIARIZEN_STEPS.append("08")


# ======================================================================================================================
# 01 denoise: Inworld Voice Isolator
# ======================================================================================================================

# ----- Model and precision -----

# The model (offline checkpoint "voice-isolator-v1", 48 kHz in and out).
ISOLATOR_MODEL = "inworld/voice-isolator"

# "auto" = bf16 on the GPU (the precision the model was trained in); "fp32" = full precision.
# fp32 since 2026-12-01: the best quality the model can give, slower than bf16.
ISOLATOR_PRECISION = "fp32"

# ----- Processing windows -----

# A long recording is processed in windows of this many seconds. None = the model's default (12 s).
ISOLATOR_CHUNK_SEC = None

# Seconds of crossfade between those windows. None = the model's default (2 s).
ISOLATOR_OVERLAP_SEC = None


# ======================================================================================================================
# 02 diarization (who speaks when): NVIDIA Nemotron 3 Diarization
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
# 03 speech detection: Inworld SAVA
# ======================================================================================================================

# The model: for every 40 ms, the probability of speech and the probability that the speaker's turn has ended.
SAVA_MODEL = "inworld/sava"


# ======================================================================================================================
# 04 chunks: where the recordings are cut
# ======================================================================================================================

# ----- Speech and pauses -----

# A 40 ms frame is speech when SAVA's speech probability is at least this.
SPEECH_THRESHOLD = 0.5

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


# ======================================================================================================================
# 05 transcription: the ASR servers (fine-tuned Whisper)
# ======================================================================================================================

# ----- Servers and language -----

# The servers, in order. A job that fails on the first one goes to the next one.
ASR_SERVERS = ["http://192.168.1.71:8201", "http://192.168.1.71:8199"]

# The language sent to the server.
ASR_LANGUAGE = "uz"

# ----- Requests and retries -----

# How many times one chunk is tried on one server before the next server.
ASR_TRIES = 3

# How many chunks are sent at the same time. (The server works on 4 at a time; the rest wait in its queue.)
ASR_WORKERS = 8

# Seconds one job may take, its wait in the server's queue included.
ASR_TIMEOUT_SEC = 3600

# Every how many seconds we ask the server whether a job is done.
ASR_POLL_SEC = 1.0

# ----- Repeated text -----

# A word or phrase said more often than this in a row is marked as a "Whisper loop".
MAX_REPEATS = 3


# ======================================================================================================================
# 06 text and alignment: MMS and the Vocal Burst Locator
# ======================================================================================================================

# ----- Text alignment -----

# MMS (Meta, wav2vec2): it checks that the text matches the audio, and picks how each number was said.
MMS_MODEL = "facebook/mms-1b-all"

# Its Uzbek (Latin) adapter.
MMS_LANG = "uzb-script_latin"

# ----- Vocal bursts -----

# The Vocal Burst Locator: laughs, coughs, sneezes, sighs, gasps, cries, screams.
BURST_REPO = "laion/vocalburst-locator"

# Its v2 checkpoint: one probability every 20 ms.
BURST_FILE = "model_v2.pt"

# A 20 ms frame is part of a vocal burst at this probability (the model card's value).
BURST_THRESHOLD = 0.5


# ======================================================================================================================
# 07 training set: TitaNet, loudness, train / val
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
# 07 guardrails: what may go into the training set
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


# ======================================================================================================================
# 08 speaker check, and DiariZen's settings
# ======================================================================================================================
#
# 08: SPEAKER_CHECKER (above) listens to every chunk of dataset_train/ on its own and flags the chunks in which it
# hears two or more speakers. A flagged chunk stays in train.txt / val.txt, gets a note in metadata.json and a line in
# dataset_train/flagged_speakers.csv.
#
# The DIARIZEN_ settings below are used wherever DiariZen runs: in 02 when it is the DIARIZER (whole recordings), in
# 08 when it is the SPEAKER_CHECKER (one chunk at a time). Nemotron's settings are in the 02 section.
# DiariZen runs in .venv-diarizen: on the Spark that is torch 2.8.0+cu129, on the GPU (0.35 s per chunk). DiariZen's
# own torch 2.1.1 only runs on the CPU there (about 5 s per chunk); that venv is kept as .venv-diarizen-cpu.

# ----- DiariZen's models -----

# The DiariZen model (WavLM-Large pruned to 20% + Conformer, then VBx clustering).
# Its weights are CC BY-NC 4.0: research and academic use only.
DIARIZEN_MODEL = "BUT-FIT/diarizen-wavlm-large-s80-md"

# The voice-fingerprint model DiariZen uses to tell the voices apart.
DIARIZEN_EMBEDDING = "pyannote/wespeaker-voxceleb-resnet34-LM"

# ----- When a chunk is flagged -----

# A speaker counts only when the SPEAKER_CHECKER hears them for at least this many seconds inside the chunk.
# Two or more such speakers = flagged. (Shorter bits are often a breath or a click given to someone else.)
SPEAKER_CHECK_MIN_SEC = 0.3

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


# ======================================================================================================================
# The before / after players at the end of every notebook
# ======================================================================================================================

# ----- Number of examples -----

# How many examples each notebook plays (also in outputs/review/<stage>/index.html).
REVIEW_N = 4

# ----- Example duration and context -----

# 01-03: length of the pieces of the recordings that are played, in seconds.
REVIEW_SEC = 6.0

# 04: seconds of the recording played before and after a chunk.
REVIEW_CONTEXT_SEC = 1.5

# 04-07: only chunks up to this long are picked as examples (keeps the notebooks small).
REVIEW_MAX_SEC = 12.0
