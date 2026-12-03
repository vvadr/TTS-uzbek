"""
The settings of 01 denoise (scripts/denoise/denoise.py): the Inworld Voice Isolator.

Set on 2026-12-02 for the best result the model can give, not for speed (the user: "maximum, we have no problem with the
hardware and time"). Where "more" would take the model outside what it was trained on, the setting stays at the
trained value, and its comment says why.

The settings that all steps share (folders, RUN, SAMPLE_RATE, DEVICE, FORCE) are in pipeline/config.py.
"""


# ----- Model and precision -----

# The model (offline checkpoint "voice-isolator-v1", 48 kHz in and out).
ISOLATOR_MODEL = "inworld/voice-isolator"

# "auto" = bf16 on the GPU (the precision the model was trained in); "fp32" = full precision.
# fp32 since 2026-12-01: the best quality the model can give, slower than bf16. (On a Mac it is always fp32.)
ISOLATOR_PRECISION = "fp32"

# How many times the model runs: 2 runs it again over its own output, and so on. Each run costs one more full pass.
# 1, the released model's own count: a second pass removes more, also the breaths, sighs and coughs that the dataset
# now keeps (03 sounds), and it denoises audio that is already clean, which the model was not trained on.
ISOLATOR_PASSES = 1

# ----- Processing windows -----

# A long recording is processed in windows of this many seconds. 8 s is the length the model was trained on (its own
# default): a longer window gives it more audio at once than it ever saw in training, so longer is not better.
ISOLATOR_CHUNK_SEC = 8.0

# Seconds two windows overlap; their two results are crossfaded there. 4 s is the most the model allows (half the
# window): every moment is then denoised twice, in two windows with different audio around it, and the two results
# are blended. Its default is 2 s. 4 s costs about 1.5 times the time of 2 s.
ISOLATOR_OVERLAP_SEC = 4.0

# Not used: the models run on pipeline/config.py's DEVICE, which picks the machine by itself (cuda, mps or cpu).
DEVICE = "cuda"
