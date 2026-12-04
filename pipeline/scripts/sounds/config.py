"""
The settings of 04 sounds (scripts/sounds/sounds.py): every laugh, breath, sigh, cough... in the recordings,
where it is and what it is, so that the chunks can keep it and the text can get a tag for it ([laughs], [breathes]).

Everything the stage decides is set here: change a tag, a kind or a threshold in this file, then run the notebook again.

Set on 2026-12-02 for the best result, not for speed (the user: "maximum, we have no problem with the hardware and
time"): the settings that only cost time are at their limit (BURST_HOP_SEC, AST_CONTEXTS_SEC). The thresholds decide
WHAT counts as a sound (BURST_THRESHOLD, AUDIBLE_DB, KIND_MIN_PROB, the lengths): for them "more" is not "better".

Strict since 2026-12-03 (the user: "dont make the configs of the sound very sensitive ... so that the tags will be
hearable and reliable"; in the evening: "not include where the conf scores are below 60 percentage or some very hearable
threshold"): a sound gets a kind only when AST is at least 60% sure (KIND_MIN_PROB; this is the sound's "conf"), and a
tag only when it is also very easy to hear, long enough and not speech-like (the TAG_* settings). The places are still
found as before (BURST_THRESHOLD, AUDIBLE_DB): they only say where AST listens. A sound without a tag stays in the
list, with the reason.
Measured on the 14:40 run of both recordings (max settings): the old values gave 1274 tags (11.1 min), these give
257 (2.9 min): 216 breaths, 37 sighs, 4 coughs; the evening values (conf 0.6, loudest -20 dB) give 57 (0.9 min):
41 breaths, 13 sighs, 3 coughs, and no laugh (no laugh reaches conf 0.6).
Tags kept on that run, by KIND_MIN_PROB (rows) and TAG_MIN_LOUDEST_DB (columns):
                 -30 dB   -25 dB   -20 dB   -15 dB
    0.5            257      215      142       93
    0.6             85       74       57       39
    0.7              8        8        8        7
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
# (the stage keeps AST's best guess next to it, in "guess"). This probability is the sound's "conf".
# Was 0.2 until 2026-12-03 morning (1274 tags), 0.5 until the evening (257 tags with the TAG_* settings of then).
KIND_MIN_PROB = 0.6

# ----- When a sound gets its tag (all must hold; otherwise "tag" is null and "no_tag_because" says why) -----

# Very easy to hear: its loudest 10 ms at most this many dB under the recording's speech level.
# (Breaths named by AST: half are louder than -21 dB, 1 in 10 quieter than -29 dB.) Was -30 until the evening of
# 2026-12-03 (the user: "some very hearable threshold"): -20 keeps only the louder half of the breaths.
TAG_MIN_LOUDEST_DB = -20.0

# Long enough to hear: at least this many seconds.
TAG_MIN_SEC = 0.2

# Not a word: AST's probability for "Speech" at most this. Above it, the sound is probably a short word or a filler,
# and a tag there would sit on top of speech. (08 also gives the words priority over the sounds.)
TAG_MAX_SPEECH_PROB = 0.5

# ----- Where to look: the Vocal Burst Locator -----

# The model (LAION, Apache-2.0): every 20 ms, the probability of a laugh, cough, sneeze, sigh, gasp, cry or scream.
# It does not look for breaths: those are found in the pauses (below).
BURST_REPO = "laion/vocalburst-locator"
BURST_FILE = "model_v2.pt"

# A 20 ms frame is part of a burst at this probability or more (the model card's value).
BURST_THRESHOLD = 0.5

# The model hears 30 s at a time. Each 30 s window starts this many seconds after the one before it, so the windows
# overlap. Every 20 ms gets the weighted average of all the windows that heard it, a window's middle counting the most
# (at its edges the model hears only one side of a sound). 1 s = every moment is heard by 30 windows, each time with
# other audio around it: the most this model can give. (It was 20 s: 1 or 2 windows. 1 s takes about 20x longer.)
BURST_HOP_SEC = 1.0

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
# Breaths are often 20-40 dB under speech; the speech-only audio is near silence elsewhere.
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

# AST hears each place several times, with this much audio added on both sides (in seconds), and the probabilities
# of the hearings are averaged: an answer that holds with and without the audio around the sound is surer.
# (It was [0.1]: one hearing.) Each extra number costs one more hearing of every place.
AST_CONTEXTS_SEC = [0.0, 0.1, 0.3]

# How many places AST hears at once (more = faster, but more memory).
AST_BATCH = 16

# ----- Whose sound it is -----

# A sound outside DiariZen's turns belongs to the nearest turn's speaker, when that turn is at most this far away.
# Further away, it belongs to nobody ("away from speech").
NEAR_TURN_SEC = 1.0
