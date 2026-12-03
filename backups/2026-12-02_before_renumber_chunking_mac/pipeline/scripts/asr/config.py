"""
The settings of 05 transcription (scripts/asr/asr.py): the ASR servers (fine-tuned Whisper).
"""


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
