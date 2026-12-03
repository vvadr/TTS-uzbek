"""
The settings that every step shares: which run, which recordings, the folders, the device, and the players.

Every step's own settings are in its folder, next to its code:
    scripts/video/config.py           00  the videos
    scripts/denoise/config.py         01  the Inworld Voice Isolator
    scripts/diarize/config.py         02  Nemotron and DiariZen (08 uses them too)
    scripts/speech/config.py          03  Inworld SAVA (SPEECH_THRESHOLD is also used by 04)
    scripts/chunking/config.py        04  where the recordings are cut
    scripts/asr/config.py             05  the ASR servers
    scripts/align/config.py           06  MMS and the Vocal Burst Locator
    scripts/finalize/config.py        07  TitaNet, loudness, train / val, and the guardrails
    scripts/speaker_check/config.py   08  when a chunk is flagged

Every notebook starts with `import config as C` (this file) and imports its step's config.py, so a setting is read as
`C.SAMPLE_RATE` here and `chunking_config.MAX_CHUNK_SEC` in a step. After you change a setting, run the first cell of
the notebook again (it reloads both).

What the pipeline makes:
    - Every stage gives every chunk a score from 0 (unsure) to 1 (sure) for what it checked.
      07 combines them into one number per chunk: "confidence".
    - The training set holds CLEAN SPEECH ONLY:
        04 silences everything inside a chunk that is not speech (breaths, laughs, noise, music),
        07 lets a chunk into train / val only when it passes every guardrail (scripts/finalize/config.py).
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
#   TTS_RUN=diarizen_main .venv/bin/python scripts/run_notebook.py --save pipeline/07_finalize.ipynb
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
    BASE = ROOT / "run" / RUN

AUDIO_DIR = ROOT / "data" / "raw_audios"      # the input recordings (shared by every run)
OUTPUTS = BASE / "outputs"                    # what the stages make on the way

CLEAN_DIR = OUTPUTS / "denoised"                 # 01: <name>.wav, the denoised recording (48 kHz)
DIAR_DIR = OUTPUTS / "diarization"            # 02: <name>.rttm and <name>.probs.npz (who speaks when)
SPEECH_DIR = OUTPUTS / "speech"               # 03: <name>.npz, SAVA's speech and end-of-turn curves
CACHE_DIR = OUTPUTS / "cache"                 # 05-07: model results per chunk, so a rerun only does what is new

DATASET = BASE / "dataset"                    # 04-06: chunks/*.wav and metadata.json (every chunk)
DATASET_TRAIN = BASE / "dataset_train"        # 07: the training set (clean chunks only) with train.txt / val.txt
LOG_DIR = BASE / "logs"                       # full.ipynb writes the log of each step here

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

# Every step runs in the project's one venv, .venv (Python 3.12, docs/environments.md): it has both models.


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
