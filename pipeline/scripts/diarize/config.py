"""
The settings of 03 diarize (scripts/diarize/diarize.py): DiariZen (BUT-FIT), who speaks when.

03 diarizes 02's speech-only recordings (01's denoised recording with the parts without speech cut out): without the
music, the noise and the long silences, the voices are easier to tell apart. All its times are the speech-only
recording's (02's <name>.json maps them back to the original).
Nemotron does not diarize any more: it only flags suspicious chunks at the end of the pipeline.
The settings that all steps share (folders, RUN, SAMPLE_RATE, FORCE) are in pipeline/config.py.

Set on 2026-12-02 for the best result DiariZen can give, not for speed:
    - the best model (v2) and the longest window it was trained on;
    - the settings that only cost time at their limit (VBx rounds, the voice fingerprint size);
    - the settings that decide how many speakers DiariZen finds (window step, AHC threshold, Fa, Fb) at the values
      DiariZen's authors tuned them to: for these, "more" is not "better" (see DIARIZEN_STEP).
DiariZen also runs at full precision: pyannote turns off the GPU's faster, less exact TF32 maths.
"""


# ----- Models -----

# The diarization model: WavLM Large (pruned from 316.6M to 63.3M parameters) + 4 Conformer layers, 16 kHz.
# v2 (2025-12) is DiariZen's best model: better than v1 on 5 of its 8 test sets, e.g. VoxConverse (YouTube-like
# audio) 9.1% errors instead of 9.2%, and it hears up to 4 people talking at once (v1: 2).
# Its weights are CC BY-NC 4.0: research and non-commercial use only.
DIARIZEN_MODEL = "BUT-FIT/diarizen-wavlm-large-s80-md-v2"

# The voice-fingerprint model. It has to be this one: VBx compares fingerprints through the PLDA model that comes
# with DIARIZEN_MODEL, and that PLDA was trained on this model's fingerprints.
DIARIZEN_EMBEDDING = "pyannote/wespeaker-voxceleb-resnet34-LM"

# ----- Windows -----

# Seconds of audio the model looks at in one window: 16 s is what it was trained on, the longest it knows.
DIARIZEN_SEG_SEC = 16

# How far the window moves each time, as a share of the window: 0.1 = every 1.6 s, so every moment is heard by
# 10 windows. This is DiariZen's own value, the one its clustering settings were tuned with.
# Not smaller: the windows overlap more, but every window also adds voice fingerprints, and VBx then finds more
# speakers than there are. On 2026-12-01, 0.025 (every 0.4 s, with the v1 model) gave 20 speakers in the podcast
# and 124 in the drama.
DIARIZEN_STEP = 0.1

# How many windows the GPU works on at once. It changes only the speed and the memory, not the result.
DIARIZEN_BATCH = 32

# True = smooth the model's decisions over 11 frames, so that very short flickers disappear (DiariZen's default).
DIARIZEN_MEDIAN_FILTER = True

# ----- Clustering: joining the voices of all windows into the speakers of the recording -----

# First grouping (AHC): two voices start in the same group when their fingerprints are closer than this distance.
# Lower = more groups. DiariZen's tuned value, the same on all of its test sets.
DIARIZEN_AHC_CRITERION = "distance"
DIARIZEN_AHC_THRESHOLD = 0.6

# VBx, which refines the groups: Fa = how much the voice evidence counts, Fb = how strongly the number of speakers
# is held down. DiariZen's tuned values.
DIARIZEN_FA = 0.07
DIARIZEN_FB = 0.8

# The size the fingerprints are shrunk to before VBx compares them: 128 is the most (the PLDA has 128 dimensions).
DIARIZEN_LDA_DIM = 128

# The most rounds VBx may run. VBx stops by itself when a round improves it by less than 0.0001,
# so a large number means "until it has converged" (DiariZen's default stops it after 20).
DIARIZEN_MAX_ITERS = 1000

# The fewest and the most speakers. VBx does not use the fewest; the most only caps how many people talk at the same
# moment (the model hears at most 4), so 20 means no limit. The number of speakers is decided by VBx.
DIARIZEN_MIN_SPEAKERS = 1
DIARIZEN_MAX_SPEAKERS = 20

# ----- Joining the speakers that are one voice (TitaNet, right after DiariZen) -----
# DiariZen can give one person two names (in 001 on 2026-12-03: speaker_0 talks 101 min, 13 others 8 s to 2.2 min each,
# and 64 of their pieces sit between two pieces of speaker_0). Every switch between two names of one person would be a
# false cut later (05, 08), so the names are joined here, before anything is cut:
#   1. every speaker's voice is measured (TitaNet) where they talk alone, and averaged;
#   2. the two speakers of the recording with the closest average voices are joined, when they are at least
#      MERGE_SPEAKERS_MIN_COSINE close; again and again, until no pair is that close;
#   3. the speakers are numbered again by how much they talk (speaker_0 the most).
# DiariZen's own turns stay in <name>.diarizen.rttm; <name>.rttm gets the joined speakers (what 04 and 08 read), and
# <name>.merges.json what was joined, how close, and the closest pairs that were not joined (to check by ear).

# The voice model: NVIDIA TitaNet (the one 10 uses), a voice fingerprint of 16 kHz speech.
SPEAKER_MODEL = "nvidia/speakerverification_en_titanet_large"

# Two speakers are joined when their average voices are at least this close (cosine, 1 = the same voice).
# Measured on 2026-12-01 with TitaNet: the two halves of one speaker's chunks are 0.85-1.0 apart, different people
# up to 0.65. None = never join (the speakers stay as DiariZen named them).
MERGE_SPEAKERS_MIN_COSINE = 0.8

# A voice is measured only where the speaker talks alone (no other speaker at the same moment), in pieces of at least
# this many seconds: shorter pieces give an unsure fingerprint. A speaker with no such piece is not compared.
VOICE_MIN_SEC = 1.0

# A longer stretch of talking alone is measured in pieces of at most this many seconds (equal parts).
VOICE_MAX_SEC = 10.0

# ----- The diarized audio: one file per speaker turn (the last cells of 03_diarize) -----
# The turns are cut out of 02's speech-only recording, in the order the speakers talk, and numbered in that order:
# <number>_<index>_<speaker>.wav. Two or more turns of the same speaker in a row are joined into one file.

# Two turns of the same speaker in a row are joined (with the pause between them) when that pause is at most this many
# seconds. None = always: only another speaker ends a file, however long the pause.
JOIN_MAX_GAP_SEC = None

# Another speaker's turn that lies entirely inside the current speaker's speech (someone says "mhm" while they talk):
# False = it does not end the current speaker's file; it gets a file of its own (both files then hold that moment).
# True  = it ends the current speaker's file, which goes on in a new file after it.
INSIDE_TURN_SPLITS = False

# ----- Trimming the diarized audio with Silero VAD (before the files are written) -----
# Silero hears the whole speech-only recording once, with the settings of 04 (SILERO_* in scripts/sounds/config.py), so
# both steps hear the same speech. Each file is trimmed to its speech: the silence before its first speech and after
# its last speech is cut off. The pauses INSIDE a file stay (cutting them out would glue speech together).
# Changing a setting here makes the next run of the cell write the files again.

# True = trim every file to its speech; False = write DiariZen's turns as they are.
TRIM_TO_SPEECH = True

# At most this much of the silence next to the speech is kept, on each side (seconds). The cut goes to the quietest
# 10 ms within it, so it falls in silence, not in the end of a word or a breath.
TRIM_MARGIN_SEC = 0.15

# A file in which Silero hears no speech at all is not written (DiariZen's short flickers: 7 files in 001, 31 in 002).
DROP_NO_SPEECH = True
