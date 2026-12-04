"""
The settings of 02 speech only (scripts/speech_only/speech_only.py): the parts of 01's denoised recording where nobody
speaks are cut out, and the speech is joined into one shorter recording, which every later step (03 on) uses.

The user's decision (2026-12-04): "after denoising we need one more step which is dropping where there is no speech",
cut out and joined, with a short natural pause left at every join.

What is cut out goes for good: music and noise without speech, long silences, and also the laughs, breaths and sighs
that are further than KEEP_AROUND_SPEECH_SEC from any speech (04 sounds only finds the ones that are kept).

The settings that all steps share (folders, RUN, SAMPLE_RATE, FORCE) are in pipeline/config.py.
"""


# ----- Where the speech is: Silero VAD -----
# Silero hears a 16 kHz copy of 01's denoised recording (the 48 kHz recording is not resampled).
# These are the values 04 sounds uses too (SILERO_* in scripts/sounds/config.py), so both steps hear the same speech.

# Speech is this probability or more (Silero's default).
SILERO_THRESHOLD = 0.5

# Speech shorter than this is not speech for Silero (its default is 250 ms; shorter keeps short words like "ha").
SILERO_MIN_SPEECH_MS = 100

# A pause shorter than this does not end Silero's speech (its default).
SILERO_MIN_SILENCE_MS = 100

# Silero adds this much to both sides of its speech (its default).
SILERO_PAD_MS = 30

# ----- A second model: Inworld SAVA -----
# Set to the maximum on 2026-12-04 (the user: "we have no issue with device and time. set the config to maximum").
# Silero itself has nothing to turn up: it already hears every 32 ms of the 16 kHz copy, and its values above decide
# what counts as speech, so they stay at its tuned defaults (as on 2026-12-02: the thresholds that decide what counts
# are not changed for "maximum"). What more time buys is a second model that hears the recording too: a moment is kept
# when EITHER model hears speech, so a word that one model misses is not cut out.
# On ICHKARIDA, SAVA heard 16.5 s of speech (148 bits, the longest 1.3 s) that Silero missed and 02 would have cut;
# it costs about 5 s per 43 min on the Mac's GPU.

# The second model (Inworld SAVA, 16 kHz, a speech probability every 40 ms). None = Silero only.
SECOND_MODEL = "inworld/sava"

# A 40 ms frame is speech for SAVA when its speech probability is at least this (SAVA's own threshold, as in 09).
SAVA_THRESHOLD = 0.5

# ----- What is kept around the speech -----

# Seconds of the recording kept before and after every stretch of speech. A pause between two stretches of speech that
# is shorter than twice this stays whole; a longer one is shortened to twice this (this much after the speech before
# it, and this much before the speech after it). What is kept is the real pause, so a join sounds like a pause.
# 0.3: a pause of at most 0.6 s, the length of a normal pause between two sentences. A breath right next to the speech
# stays; a breath, laugh or noise further away is cut out.
KEEP_AROUND_SPEECH_SEC = 0.3

# ----- Non-verbal sounds kept whole, even far from speech -----
# Added on 2026-12-04 (the user: "the obvious coughs, laughter, and other non verbal fillers like these must be kept
# even if they were heard outside of the speech"). Neither Silero nor SAVA calls a laugh or a cough speech, so without
# this a laugh in a pause is cut out, and a long laugh right after speech is cut short (only KEEP_AROUND_SPEECH_SEC of
# it would stay). With it, 02 finds the audible stretches outside the speech and names them the way 04 does (04's
# code and settings: AUDIBLE_DB, JOIN_GAP_SEC, MIN_SOUND_SEC, MAX_SOUND_SEC, KIND_LABELS and AST_* in
# scripts/sounds/config.py; AST hears every stretch 3 times), and keeps every stretch that is surely one of
# SOUND_KINDS_TO_KEEP whole, with KEEP_AROUND_SPEECH_SEC before and after it. 04 then finds and tags them again.
# A stretch longer than 04's MAX_SOUND_SEC (8 s) is never named (04: no laugh or breath lasts so long), so it is cut.

# True = keep the named sounds too; False = speech only.
KEEP_SOUNDS = True

# The kinds that are kept: all the kinds 04 can name (its KIND_LABELS), every non-verbal sound a person makes.
SOUND_KINDS_TO_KEEP = ["laugh", "cough", "sigh", "breath", "sneeze", "sniff", "cry", "scream", "hum", "groan"]

# "Obvious": AST must be at least this sure of the kind. The same bar as 04's KIND_MIN_PROB, so what 02 keeps is
# what 04 is sure of.
SOUND_MIN_PROB = 0.6

# ----- The joins -----

# Every kept part fades in at its start and fades out at its end over this many milliseconds, so a join makes no click.
# The fades fall in the kept pause (KEEP_AROUND_SPEECH_SEC), not in the speech. 0 = no fades.
FADE_MS = 10
