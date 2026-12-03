"""
The settings of 01 denoise (scripts/denoise/denoise.py): the Inworld Voice Isolator.

The settings that all steps share (folders, RUN, SAMPLE_RATE, DEVICE, FORCE) are in pipeline/config.py.
"""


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

DEVICE = "cuda"