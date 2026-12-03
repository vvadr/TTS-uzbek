"""
The settings of 05 transcription (scripts/asr/asr.py): the ASR servers (fine-tuned Whisper).
"""


# ----- Servers and language -----

# The servers, in order. A job that fails on the first one goes to the next one.
ASR_SERVERS = ["http://192.168.1.71:8201", "http://192.168.1.71:8199"]


ASR_LANGUAGE = "uz"


ASR_TRIES = 3

ASR_WORKERS = 8

ASR_TIMEOUT_SEC = 3600

ASR_POLL_SEC = 1.0

MAX_REPEATS = 3
