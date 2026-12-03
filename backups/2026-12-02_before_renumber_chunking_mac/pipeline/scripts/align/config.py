"""
The settings of 06 text and alignment (scripts/align/align.py): MMS and the Vocal Burst Locator.
"""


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
