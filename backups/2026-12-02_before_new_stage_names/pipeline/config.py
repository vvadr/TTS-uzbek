"""
The settings that every step shares: which run, which recordings, the folders, the device, and the players.

Every step's own settings are in its folder, next to its code:
    scripts/video/config.py           00  the videos
    scripts/denoise/config.py         01  the Inworld Voice Isolator
    scripts/diarize/config.py         02  DiariZen
    scripts/sounds/config.py          --  laughs, breaths, sighs, coughs and their tags (sounds.ipynb; gets its number
                                          when the chunking is rewritten around it)
    scripts/chunking/config.py        03  where the recordings are cut
    scripts/asr/config.py             04  the ASR servers
    scripts/align/config.py           05  MMS and the Vocal Burst Locator
    scripts/finalize/config.py        06  TitaNet, loudness, train / val, and the guardrails
    scripts/speaker_check/config.py   07  when a chunk is flagged (Nemotron)
    scripts/speech/config.py          08  Inworld SAVA, the last stage since 2026-12-02

Every notebook starts with `import config` (this file; `import config as C` in the older ones) and imports its
step's config.py, so a setting is read as `config.SAMPLE_RATE` here and `chunking_config.MAX_CHUNK_SEC` in a step.
After you change a setting, run the first cell of the notebook again (it reloads both).

What the pipeline makes:
    - Every stage gives every chunk a score from 0 (unsure) to 1 (sure) for what it checked.
      06 combines them into one number per chunk: "confidence".
    - The training set holds CLEAN SPEECH ONLY:
        08 (speech, the last stage) silences everything inside a chunk that is not speech (breaths, laughs, noise),
        06 lets a chunk into train / val only when it passes every guardrail (scripts/finalize/config.py).
      Chunks that fail stay in dataset/, with the reasons written next to them.
"""

import os
from pathlib import Path


# ======================================================================================================================
# Which recordings, and where everything goes
# ======================================================================================================================

# ----- Run and input recordings -----

# Name of this run. Everything the pipeline makes goes into run/<RUN>/.
# None puts it in the project root instead.
#   "test"   the main dataset: the two recordings below
# To run another run without editing this file, put TTS_RUN=<name> before the command:
#   TTS_RUN=<name> .venv/bin/python scripts/run_notebook.py --save pipeline/03_chunk.ipynb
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

def best_device():
    """The best place on this machine to run models: "cuda" (an NVIDIA GPU: the Spark), "mps" (a Mac's GPU) or "cpu"."""
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


# Where the models run. best_device() picks the best this machine has, so the same file works on the Spark and the Mac.
# To choose yourself, write "cuda", "mps" or "cpu" instead.
DEVICE = best_device()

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
DIAR_DIR = OUTPUTS / "diarization"            # 02: <name>.rttm, DiariZen's speaker turns (who speaks when)
SOUNDS_DIR = OUTPUTS / "sounds"               # sounds: <name>.json, every laugh, breath, sigh, cough... and Silero's speech
CACHE_DIR = OUTPUTS / "cache"                 # 04-07: model results per chunk, so a rerun only does what is new
SPEECH_DIR = OUTPUTS / "speech"               # 08: <name>.npz, SAVA's speech and end-of-turn curves

DATASET = BASE / "dataset"                    # 03-05: chunks/*.wav and metadata.json (every chunk)
DATASET_TRAIN = BASE / "dataset_train"        # 06: the training set (clean chunks only) with train.txt / val.txt
LOG_DIR = BASE / "logs"                       # full.ipynb writes the log of each step here

# ----- Which diarization model does what -----

# DIARIZER:        who diarizes the recordings in 02; its speakers become the chunks' speakers.
# SPEAKER_CHECKER: who checks every chunk of the training set for a second speaker in 07 (it only flags).
# Since 2026-12-02: DiariZen diarizes, Nemotron only flags suspicious chunks.
DIARIZER = "diarizen"
SPEAKER_CHECKER = "nemotron"

# Every step runs in the project's one venv, .venv (Python 3.12, docs/environments.md): it has both models.


# ======================================================================================================================
# The before / after players at the end of every notebook
# ======================================================================================================================

# ----- Number of examples -----

# How many examples each notebook plays (also in outputs/review/<stage>/index.html).
REVIEW_N = 4

# ----- Example duration and context -----

# 01-02 and 08: length of the pieces of the recordings that are played, in seconds.
REVIEW_SEC = 6.0

# 03: seconds of the recording shown before and after a sample chunk.
REVIEW_CONTEXT_SEC = 1.5

# 03-07: only chunks up to this long are picked as samples (keeps the notebooks small).
REVIEW_MAX_SEC = 12.0
