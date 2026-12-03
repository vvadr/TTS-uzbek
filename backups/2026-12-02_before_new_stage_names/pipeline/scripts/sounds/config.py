"""
The settings of the sounds stage (scripts/sounds/sounds.py): every laugh, breath, sigh, cough... in the recordings,
where it is and what it is, so that the chunks can keep it and the text can get a tag for it ([laughs], [breathes]).

Everything the stage decides is set here: change a tag, a kind or a threshold in this file, then run the notebook again.
The settings that all steps share (folders, SAMPLE_RATE, DEVICE, FORCE) are in pipeline/config.py.
"""


# ----- The tags -----

# The tag written into the text for each kind of sound.
# A kind that is not in this list gets no tag: the stage still finds it and lists it, but the text will not mention it.
TAGS = {
    "laugh": "[laughs]",
    "breath": "[breathes]",
    "sigh": "[sighs]",
    "cough": "[coughs]",
}

# ----- The kinds of sound, and the AST (AudioSet) labels that count as each -----

# AST gives a probability for each of its 527 AudioSet labels; a kind's probability is the highest of its labels.
# To merge two kinds, put their labels in one list. To split a kind, give the labels their own kind.
KIND_LABELS = {
    "laugh": ["Laughter", "Giggle", "Snicker", "Belly laugh", "Chuckle, chortle", "Baby laughter"],
    # AST calls most in-breaths between phrases "Gasp" (AudioSet's label for a sharp in-breath), so it counts as a breath.
    "breath": ["Breathing", "Gasp", "Pant", "Wheeze"],
    "sigh": ["Sigh"],
    "cough": ["Cough", "Throat clearing"],
    "sneeze": ["Sneeze"],
    "sniff": ["Sniff", "Snort"],
    "cry": ["Crying, sobbing", "Whimper"],
    "scream": ["Screaming"],
    "hum": ["Humming"],
    "groan": ["Groan", "Grunt"],
}

# A sound gets a kind only when AST gives that kind at least this probability. Below it, the kind is "unknown"
# (the stage keeps AST's best guess next to it, in "guess").
KIND_MIN_PROB = 0.2

# ----- Where to look: the Vocal Burst Locator -----

# The model (LAION, Apache-2.0): every 20 ms, the probability of a laugh, cough, sneeze, sigh, gasp, cry or scream.
# It does not look for breaths: those are found in the pauses (below).
BURST_REPO = "laion/vocalburst-locator"
BURST_FILE = "model_v2.pt"

# A 20 ms frame is part of a burst at this probability or more (the model card's value).
BURST_THRESHOLD = 0.5

# The model hears 30 s at a time. Each 30 s window starts this many seconds after the one before it, so the windows
# overlap and nothing is missed at their edges. (Where windows overlap, their probabilities are averaged.)
BURST_HOP_SEC = 20.0

# How many 30 s windows the model hears at once (more = faster, but more memory).
BURST_BATCH = 8

# ----- Where to look: the audible parts of the pauses -----

# Silero VAD says where somebody speaks. Speech is this probability or more (Silero's default).
SILERO_THRESHOLD = 0.5

# Speech shorter than this is not speech for Silero (its default is 250 ms; shorter keeps short words).
SILERO_MIN_SPEECH_MS = 100

# A pause shorter than this does not end Silero's speech (its default).
SILERO_MIN_SILENCE_MS = 100

# Silero adds this much to both sides of its speech (its default). More = word endings stay out of the pauses.
SILERO_PAD_MS = 30

# In a pause, a 10 ms frame is "audible" when it is less than this many dB under the recording's speech level.
# Breaths are often 20-40 dB under speech; the denoised audio is near silence elsewhere.
AUDIBLE_DB = 40.0

# ----- Shaping the places that may hold a sound -----

# Two pieces of one place closer than this are joined into one (a laugh is several bursts in a row).
JOIN_GAP_SEC = 0.1

# Places shorter than this are dropped (the old run had many 20-40 ms "bursts" that were nothing).
MIN_SOUND_SEC = 0.1

# Places longer than this are dropped: no breath or laugh lasts so long (music, noise, a long hum).
MAX_SOUND_SEC = 8.0

# ----- Naming the sounds: AST -----

# AST: the Audio Spectrogram Transformer, trained on AudioSet (527 kinds of sound).
AST_MODEL = "MIT/ast-finetuned-audioset-10-10-0.4593"

# AST hears each place with this much audio added on both sides.
AST_CONTEXT_SEC = 0.1

# How many places AST hears at once (more = faster, but more memory).
AST_BATCH = 16

# ----- Whose sound it is -----

# A sound outside DiariZen's turns belongs to the nearest turn's speaker, when that turn is at most this far away.
# Further away, it belongs to nobody ("away from speech").
NEAR_TURN_SEC = 1.0
