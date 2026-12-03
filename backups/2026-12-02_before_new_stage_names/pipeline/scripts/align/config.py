"""
The settings of 05 text and alignment (scripts/align/align.py): MMS and the Vocal Burst Locator.
"""


# ----- Text alignment -----

# MMS (Meta, wav2vec2): it checks that the text matches the audio, and picks how each number was said.
MMS_MODEL = "facebook/mms-1b-all"

# Its Uzbek (Latin) adapter.
MMS_LANG = "uzb-script_latin"



BURST_REPO = "laion/vocalburst-locator"


BURST_FILE = "model_v2.pt"

# A 20 ms frame is part of a vocal burst at this probability (the model card's value).
BURST_THRESHOLD = 0.5
