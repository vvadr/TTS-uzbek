"""
The settings of 05 transcribe (scripts/asr/asr.py): the ASR servers (your fine-tuned Whisper, faster-whisper 1.6).

05 sends every piece of 04 (the piece with its context) to the servers, and keeps the text and every word with its time
and its probability. The settings that all steps share (folders, FORCE) are in pipeline/config.py.
"""


# ----- Servers -----

# The servers, in order: the same model and API on both. A piece that fails on the first one goes to the next one.
ASR_SERVERS = ["http://192.168.1.71:8201", "http://192.168.1.71:8199"]

# How many times a piece is tried on one server before the next server gets it (a server sometimes fails a job).
ASR_TRIES = 3

# How many pieces are sent at the same time. Each server works on 4 at once and queues the rest.
ASR_WORKERS = 8

# Seconds a piece may take (waiting in the queue included) before it counts as failed.
ASR_TIMEOUT_SEC = 600

# Seconds between two questions "is it done?" to the server.
ASR_POLL_SEC = 0.5

# ----- Language -----

# The language of the dataset: the text is always written in it.
ASR_LANGUAGE = "uz"

# True: Whisper first says which language it hears ("auto"; the servers know uz, kk and ru). When that is not
# ASR_LANGUAGE, the piece is sent again with ASR_LANGUAGE, and what Whisper heard is kept ("detected"): a flag for
# Russian (or Kazakh) speech. False: every piece is sent with ASR_LANGUAGE only, and nothing is flagged.
# Whisper picks one language for the whole piece, so a few Russian words inside Uzbek speech are not flagged this way.
DETECT_LANGUAGE = True

# ----- Loops -----

# A word or phrase said more than this many times in a row counts as a Whisper loop ("shu shu shu shu").
MAX_REPEATS = 3
