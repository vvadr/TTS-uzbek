"""
The settings that every step shares: which run, which recordings, the folders, the device, and the players.

Every step's own settings are in its folder, next to its code:
    scripts/video/config.py           00  the videos (optional)
    scripts/denoise/config.py         01  the Inworld Voice Isolator
    scripts/speech_only/config.py     02  speech only: the parts without speech cut out, the speech joined
    scripts/diarize/config.py         03  DiariZen: who speaks when
    scripts/sounds/config.py          04  laughs, breaths, sighs, coughs... and their tags ([laughs], [breathes], ...)
    scripts/turns/config.py           05  turns: the pieces the ASR hears (one speaker each, at most 27 s, with context)
    scripts/asr/config.py             06  the ASR servers: the text, every word with its time and probability
    scripts/align/config.py           07  MMS: when each word is said
    scripts/chunking/config.py        08  the final chunks, cut around the words and the sounds
    scripts/speech/config.py          09  speech or not: chunks without speech are dropped
    scripts/finalize/config.py        10  TitaNet, loudness, train / val, and the guardrails
    scripts/speaker_check/config.py   11  when a chunk is flagged (Nemotron)

The order since 2026-12-04 (02 speech only added; the steps after it moved up by one). 00-06 are written in the new
style; 07-11 are still the old code of an older order (it cut the chunks first: 08_chunk, then 06_transcribe, 07_align,
10_finalize, 11_speaker_check, 09_speech), until each is rewritten. From 03 on, every step uses 02's speech-only
recording (SPEECH_ONLY_DIR) and its times: 02's <name>.json maps them back to the original recording.

Every notebook starts with `import config` (this file; `import config as C` in the older ones) and imports its
step's config.py, so a setting is read as `config.SAMPLE_RATE` here and `chunking_config.MAX_CHUNK_SEC` in a step.
After you change a setting, run the first cell of the notebook again (it reloads both).

What the pipeline makes:
    - Every stage gives every chunk a score from 0 (unsure) to 1 (sure) for what it checked.
      10 combines them into one number per chunk: "confidence".
    - The training set holds speech AND the sounds the speakers make (breaths, sighs, coughs, laughs), each with a tag
      in the text (04, scripts/sounds/config.py). 09 drops the chunks without speech; 10 lets a chunk into
      train / val only when it passes every guardrail (scripts/finalize/config.py).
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
#   TTS_RUN=<name> .venv/bin/python scripts/run_notebook.py --save pipeline/03_sounds.ipynb
RUN = os.environ.get("TTS_RUN", "test")

# The wav files of data/raw_audios/ to use. They are numbered 001, 002, ... in this sorted order.
# None = every wav in the folder.
AUDIOS = [
    "ICHKARIDA 1 QISM O'ZBEK TILIDA.wav",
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
SPEECH_ONLY_DIR = OUTPUTS / "speech_only"       # 02: <name>.wav, the speech-only recording (what 03 on use), and <name>.json, its map to the denoised one
DIAR_DIR = OUTPUTS / "diarization"            # 03: <name>.diarizen.rttm (DiariZen's turns), <name>.rttm (the same, speakers that are one voice joined: what later steps read), <name>.merges.json
DIARIZED_DIR = OUTPUTS / "diarized"            # 03: <name>/<number>_<index>_<speaker>.wav, the speaker turns as audio (in order, same speaker in a row joined), and <name>.json, their list
SOUNDS_DIR = OUTPUTS / "sounds"               # 04: <name>.json, every laugh, breath, sigh, cough... and Silero's speech
TURNS_DIR = OUTPUTS / "turns"                 # 05: <name>.json, the pieces the ASR hears (no audio)
ASR_DIR = OUTPUTS / "asr"                     # 06: <name>.json (the text, the words) and <name>/*.wav (every piece)
CACHE_DIR = OUTPUTS / "cache"                 # 07-11 (old code): model results per chunk, for reruns
SPEECH_DIR = OUTPUTS / "speech"               # 09 (old code): <name>.npz, SAVA's speech and end-of-turn curves

DATASET = BASE / "dataset"                    # 08 (and 06-07 in the old code): chunks/*.wav and metadata.json
DATASET_TRAIN = BASE / "dataset_train"        # 10: the training set (the chunks that pass) with train.txt / val.txt
LOG_DIR = BASE / "logs"                       # full.ipynb writes the log of each step here

# ----- Which diarization model does what -----

# DIARIZER:        who diarizes the recordings in 03; its speakers become the chunks' speakers.
# SPEAKER_CHECKER: who checks every chunk of the training set for a second speaker in 11 (it only flags).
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

# 01-03 and 09: length of the pieces of the recordings that are played, in seconds.
REVIEW_SEC = 6.0

# 08: seconds of the recording shown before and after a sample chunk.
REVIEW_CONTEXT_SEC = 1.5

# 06-11: only chunks up to this long are picked as samples (keeps the notebooks small).
REVIEW_MAX_SEC = 12.0
