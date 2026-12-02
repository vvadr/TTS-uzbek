"""Every path and hyperparameter of the pipeline. Each notebook imports this file: after a change, run its first cell again.

Every stage adds its model scores to the chunks' metadata, each with a 0-1 "conf"; 07 combines them into one
"confidence". The training set holds clean speech only: 04 silences what is not speech inside every chunk, and 07 lets
into train / val only the chunks that pass every guardrail (at the end); the rest stay in dataset/ with their reasons.
"""
from pathlib import Path

# ----------------------------------------------------------------------------------------------- run and inputs
RUN = "test"                  # every output goes to runs/<RUN>/ (None = the project root)
AUDIOS = [                    # wavs of data/raw_audios/ to process, numbered 001, 002, ... in this sorted order; None = all
    "neyrobiologiya_va_qaysi_kunlik_WqD84GbTcBM.wav",
    "shaytanat_qism_milliy_serial_AsthRnnwvD4.wav",
]
SAMPLE_RATE = 48000           # every input wav must have this rate; no stage resamples the audio it keeps
DEVICE = "cuda"               # torch device of every model ("cuda" or "cpu")
FORCE = False                 # True = the notebook you run redoes its work even where its outputs exist

# ----------------------------------------------------------------------------------------------- folders (follow RUN)
ROOT = next(p for p in Path(__file__).resolve().parents if (p / "pyproject.toml").exists())
BASE = ROOT if RUN is None else ROOT / "runs" / RUN
AUDIO_DIR = ROOT / "data" / "raw_audios"      # input recordings, shared by every run
OUTPUTS = BASE / "outputs"
DIAR_DIR = OUTPUTS / "diarization"            # 02: <name>.rttm and <name>.probs.npz (speaker probabilities)
CLEAN_DIR = OUTPUTS / "clean"                 # 01: <name>.wav, the denoised recording (48 kHz)
SPEECH_DIR = OUTPUTS / "speech"               # 03: <name>.npz, SAVA's speech and end-of-turn curves
CACHE_DIR = OUTPUTS / "cache"                 # 05-07: model results per chunk, so a rerun only does what is new
DATASET = BASE / "dataset"                    # 04-06: chunks/*.wav (denoised, 48 kHz) and metadata.json
DATASET_TRAIN = BASE / "dataset_train"        # 07: the training set (one loudness) with train.txt / val.txt
LOG_DIR = BASE / "logs"                       # scripts/run_pipeline.sh and full.ipynb write the log of each step here
NEMO_STEPS = ["02", "07"]     # steps that run in .venv-nemo (NeMo needs Python 3.12); the others run in .venv-denoise

# ----------------------------------------------------------------------------------------------- 01 denoise
ISOLATOR_MODEL = "inworld/voice-isolator"     # Inworld Voice Isolator, offline checkpoint voice-isolator-v1, 48 kHz
ISOLATOR_PRECISION = "auto"   # "auto" = bf16 on the GPU (the precision it was trained in); "fp32" = full precision
ISOLATOR_CHUNK_SEC = None     # window length a long recording is processed in; None = the model's default (12 s)
ISOLATOR_OVERLAP_SEC = None   # crossfade between those windows; None = the model's default (2 s)

# ----------------------------------------------------------------------------------------------- 02 diarization
DIAR_MODEL = "nvidia/Nemotron-3-Diarization"  # Nemotron 3 Diarization: up to 8 speakers, overlapping speech
DIAR_ON_CLEAN = True          # True = Nemotron hears 01's denoised recording (music and noise gone: it finds more of the
                              # speech, 83% instead of 75% in 002); False = the original. A change redoes 02 by itself
DIAR_STREAMING = dict(        # its streaming settings, in 80 ms frames (the model card's values, ~30 s latency)
    chunk_len=340,            # frames the model processes at once
    chunk_right_context=40,   # frames of look-ahead after each chunk
    fifo_len=40,              # recent frames kept in a queue between chunks
    spkcache_update_period=300,  # frames between updates of the speaker cache (NeMo uses at least chunk_len: 340)
    spkcache_len=264,         # frames the speaker cache holds (the model's memory of every voice)
)
DIAR_THRESHOLD = 0.8          # a speaker counts as talking in a frame at this probability (2 or more = overlap)

# ----------------------------------------------------------------------------------------------- 03 speech detection
SAVA_MODEL = "inworld/sava"   # Inworld SAVA: P(speech) and P(turn ended) every 40 ms (it hears a 16 kHz copy)

# ----------------------------------------------------------------------------------------------- 04 chunks
SPEECH_THRESHOLD = 0.5        # a 40 ms frame is speech when SAVA's speech probability is at least this
MIN_SPEECH_SEC = 0.12         # speech shorter than this between two pauses is treated as a pause (clicks, lip noise)
MIN_PAUSE_SEC = 0.08          # a pause shorter than this inside speech is treated as speech
MIN_SPEAKER_SEC = 0.3         # inside continuous speech, a change of speaker shorter than this is ignored (overlap flicker)
MAX_PAUSE_SEC = 1.0           # a longer pause always ends a chunk, so no chunk holds a pause longer than this
MAX_CHUNK_SEC = 20.0          # longest chunk; longer speech is cut at its best pause
MIN_CHUNK_SEC = 1.0           # cutting long speech never leaves a piece shorter than this (shorter turns stay as they are)
TURN_WEIGHT = 1.0             # choosing a cut: a pause scores its length in seconds + TURN_WEIGHT x SAVA's end-of-turn probability
QUIET_WEIGHT = 1.0            # ...+ QUIET_WEIGHT x how silent its quietest point is (0 at speech level, 1 at SILENCE_DB under it)
SILENCE_DB = 30.0             # this many dB under the recording's median speech level counts as silence (choosing a cut, and
                              # the boundaries score); SAVA's pauses are not always silent: breaths are nearly as loud as speech
EDGE_PAD_SEC = 0.2            # silence kept at a chunk's edge: an edge goes out from the speech to the first silent frame and
                              # keeps up to this much of the silence there
MAX_EDGE_SEC = 0.6            # ...but goes at most this far from the speech to find silence (past a breath); with no silence
                              # that close, it goes to the quietest frame (never past the quietest frame of a shared pause)
CUT_SEARCH_SEC = 0.15         # where one chunk ends and the next begins with no pause (a change of speaker, a forced cut), the cut
                              # moves to the quietest frame this close to it
FADE_SEC = 0.01               # fade in / out at the chunk edges, against clicks
MUTE_NON_SPEECH = True        # inside every chunk, silence what SAVA calls not speech (breaths, laughs, coughs, noise, music),
                              # as 03's "speech" player plays it; the chunk keeps its length. False = the chunk as cut
MUTE_RAMP_SEC = 0.01          # fade in / out at the edges of every silenced part, against clicks

# ----------------------------------------------------------------------------------------------- 05 transcription
ASR_SERVERS = ["http://192.168.1.71:8201", "http://192.168.1.71:8199"]  # fine-tuned Whisper; a failing job goes to the next
ASR_LANGUAGE = "uz"           # language sent to the server
ASR_TRIES = 3                 # tries of one chunk on one server before the next server
ASR_WORKERS = 8               # chunks in flight at once (the server decodes 4 at a time, the rest wait in its queue)
ASR_TIMEOUT_SEC = 3600        # seconds one job may take, its wait in the server's queue included
ASR_POLL_SEC = 1.0            # how often to ask the server whether a job is done
MAX_REPEATS = 3               # a word or phrase said more often than this in a row is flagged as a Whisper loop (flag only)

# ----------------------------------------------------------------------------------------------- 06 text and alignment
MMS_MODEL = "facebook/mms-1b-all"             # CTC model: forced alignment, and which reading of a number fits the audio
MMS_LANG = "uzb-script_latin"                 # its Uzbek (Latin) adapter
BURST_REPO = "laion/vocalburst-locator"       # Vocal Burst Locator: laugh, cough, sneeze, sigh, gasp, cry, scream
BURST_FILE = "model_v2.pt"                    # its v2 checkpoint, one probability per 20 ms
BURST_THRESHOLD = 0.5         # a 20 ms frame belongs to a vocal burst at this probability (the model card's value)

# ----------------------------------------------------------------------------------------------- 07 training set
SPEAKER_MODEL = "nvidia/speakerverification_en_titanet_large"  # TitaNet voice embeddings
MIN_EMB_SEC = 2.0             # chunks shorter than this don't count towards a speaker's average voice
TARGET_LUFS = -23.0           # loudness every training chunk is brought to (ITU-R BS.1770)
PEAK_DBFS = -1.0              # ...without any sample going above this
VAL_SHARE = 0.02              # share of each speaker's chunks that goes to val.txt
SEED = 0                      # random seed of the train / val split
CONFIDENCE_PARTS = [          # stage scores whose geometric mean is a chunk's overall "confidence"
    "diarization", "speech", "boundaries", "denoise", "asr", "align", "bursts", "speaker",
]

# ----------------------------------------------------------------------------------------------- 07 guardrails
# train.txt, val.txt and dataset_train/ get only the chunks that pass every check: clean speech of one known speaker,
# with text that matches it. A chunk that fails stays in dataset/, with its reasons in "excluded" (metadata.json) and in
# dataset_train/excluded.csv. Always checked: it has text, its speaker is known, no Whisper loop, no filler words, no
# characters a TTS front end can't read, no second speaker in the transcript (Whisper's dash), and its voice is not
# closer to another speaker than to its own. None turns a check below off.
MIN_TRAIN_SEC = 1.0           # shorter chunks (a word or two) are left out
MAX_OVERLAP_SEC = 0.0         # time two speakers may talk at once (Nemotron, at DIAR_THRESHOLD)
MIN_DIAR_CONF = 0.5           # Nemotron's mean probability of the chunk's speaker during its speech
MIN_SPEECH_CONF = 0.7         # SAVA's mean speech probability over the chunk's speech (unclear speech, shouting, singing)
MIN_BOUNDARY_CONF = 0.5       # under it, an edge of the chunk cuts through speech
MIN_DENOISE_CONF = 0.5        # under it, the isolator removed more than it kept under the speech (music or noise: artifacts)
MIN_ASR_CONF = 0.7            # Whisper's mean word probability
MIN_ALIGN_CONF = 0.5          # how well the text matches the audio (MMS mean letter probability)
MAX_BURST_PROB = 0.5          # a laugh, cough, sigh... left inside the speech (the Vocal Burst Locator's highest probability)
MIN_SPEAKER_CONF = 0.3        # TitaNet: closeness of the voice to its speaker's average voice
MIN_CONFIDENCE = None         # the overall confidence; None = not checked

# ----------------------------------------------------------------------------------------------- review players
REVIEW_N = 4                  # examples each notebook plays at its end (also in outputs/review/<stage>/index.html)
REVIEW_SEC = 6.0              # 01-03: length of the excerpts of the recordings, in seconds
REVIEW_CONTEXT_SEC = 1.5      # 04: seconds of the recording played before and after a chunk
REVIEW_MAX_SEC = 12.0         # 04-07: only chunks up to this long are picked as examples (keeps the notebooks small)
