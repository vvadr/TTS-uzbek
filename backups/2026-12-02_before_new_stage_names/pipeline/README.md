# Pipeline: raw audio -> training dataset

Every step has its own folder in `scripts/`: its code (`<step>.py`) and its settings (`config.py`, a comment next to
each). The settings all steps share (run, recordings, folders, device, players) are in this folder's `config.py`. The
notebooks only call the code.

    scripts/video/          00  video.py          config.py: which files are videos
    scripts/denoise/        01  denoise.py        config.py: the Inworld Voice Isolator
    scripts/diarize/        02  diarize.py        config.py: Nemotron and DiariZen (08 uses them too)
                                diarizen.py
    scripts/speech/         03  speech.py         config.py: SAVA, SPEECH_THRESHOLD (also used by 04)
    scripts/chunking/       04  chunking.py       config.py: where the recordings are cut
    scripts/asr/            05  asr.py            config.py: the ASR servers
    scripts/align/          06  align.py          config.py: MMS, the Vocal Burst Locator
    scripts/finalize/       07  finalize.py       config.py: TitaNet, loudness, train / val, the guardrails
    scripts/speaker_check/  08  speaker_check.py  config.py: when a chunk is flagged
    scripts/                    common.py, text.py, review.py, metadata.py, steps.py (shared by the steps)

Every stage adds its model scores to the chunks' metadata, each with a 0–1 `conf`, and 07 combines them into one
`confidence`.

**The training set is clean speech only** (the user's rule, 2026-11-30): 04 silences everything inside a chunk that
SAVA calls not speech (breaths, laughs, coughs, noise, music), as 03's "speech" player plays it; 07 lets into
`dataset_train/` only the chunks that pass every guardrail (below). The others stay in `dataset/` with their reasons.

Every step runs in the project's one venv, `.venv` (see `docs/environments.md`).

| # | notebook | model | makes (in `runs/<RUN>/`) |
|---|---|---|---|
| 00 | `00_video_to_wav` | ffmpeg | `data/raw_audios/*.wav` from `data/videos/` (optional) |
| 01 | `01_denoise` | Inworld Voice Isolator (48 kHz) | `outputs/clean/<name>.wav`: the whole recording, denoised |
| 02 | `02_diarize` | `DIARIZER`: Nemotron 3 Diarization or DiariZen, on the denoised recording | `outputs/diarization/<name>.rttm`, `<name>.probs.npz` (speaker probabilities, 10 ms) |
| 03 | `03_speech` | Inworld SAVA | `outputs/speech/<name>.npz`: P(speech) and P(turn ended) every 40 ms |
| 04 | `04_chunk` | — | `dataset/chunks/*.wav` cut from the clean recording at the quietest points of SAVA's pauses, what is not speech silenced; `dataset/metadata.json` |
| 05 | `05_transcribe` | ASR servers (Whisper) | text and word probabilities |
| 06 | `06_align` | MMS-1b-all, Vocal Burst Locator v2 | numbers as words, text/audio alignment, vocal bursts |
| 07 | `07_finalize` | TitaNet | **`dataset_train/`**: only the chunks that pass the guardrails, one loudness, `train.txt` / `val.txt`, `confidence.csv`, `excluded.csv` |
| 08 | `08_speaker_check` | `SPEAKER_CHECKER`: the other model, on the GPU | flags the training chunks in which DiariZen hears 2+ speakers: `scores.speakers`, a note, `dataset_train/flagged_speakers.csv` (nothing is removed) |

**48 kHz only:** the input wavs must be 48 kHz (the stages stop otherwise) and no stage resamples the audio it keeps;
models that need 16 kHz get a copy. YouTube's Opus audio is 48 kHz: decode it without resampling.

## Install (on the Spark)

    cd ~/projects/tts
    ~/.local/bin/uv venv .venv --python 3.12
    ~/.local/bin/uv pip install --python .venv/bin/python --extra-index-url https://download.pytorch.org/whl/cu130 \
        --index-strategy unsafe-best-match -r requirements-spark.txt
    ~/.local/bin/uv pip install --python .venv/bin/python --no-deps -e ~/projects/DiariZen -e ~/projects/DiariZen/pyannote-audio

It makes `.venv` with every package at its tested version (`requirements-spark.txt`), the Inworld packages included
(details: `docs/environments.md`).
Their weights (`inworld/voice-isolator` offline checkpoint, 256 MB; `inworld/sava`, 51 MB) download on first use,
without a login. Check: `.venv/bin/voice-isolate-doctor` and `.venv/bin/sava-doctor`.

## Run

In VS Code (kernel: `.venv`), either open **`full.ipynb`** and run all cells (each cell runs one step, 01 to 08, as its
own program, shows its output as it comes and then its players), or run the numbered notebooks in order. Headless on
the Spark, inside tmux, one notebook at a time (`--save` writes what it prints into the notebook):

    cd ~/projects/tts && tmux new -s pipeline
    .venv/bin/python scripts/run_notebook.py --save pipeline/04_chunk.ipynb

Each stage skips what it has done (01-03 per recording; 05-07 per chunk, cached in `outputs/cache/`; 02 also redoes a
recording diarized from the other audio when `DIAR_ON_CLEAN` changes). Set
`FORCE = True` in `pipeline/config.py` to redo the stage you run. 04 always cuts anew (it takes seconds); after it, run
05, 06 and 07 again: chunks whose bounds did not change come from the cache.

## Before / after players

Every notebook (01–07) ends with a review cell that plays examples, at their real level:

| # | players |
|---|---|
| 01 | original \| clean \| removed, where the Voice Isolator removed the most |
| 02 | who is who: a piece of every speaker's longest turn |
| 03 | clean \| what SAVA calls speech \| what it calls not speech, where the most sound is not speech |
| 04 | the recording around a chunk (±1.5 s) \| the chunk with what is not speech silenced, for each kind of cut |
| 05 | chunks with their transcripts, the least sure first |
| 06 | text before \| after numbers became words; chunk \| vocal burst; the worst alignments |
| 07 | training chunks as cut \| at the training loudness; the least confident training chunks; chunks left out and why |
| 08 | the training chunks where DiariZen hears two or more speakers, the most mixed first |

They are embedded in the notebook as FLAC (a few MB per notebook), in VS Code and in a headless run
(`scripts/run_notebook.py` puts them in), and also written to `outputs/review/<stage>/index.html`. `REVIEW_*` in
`pipeline/config.py` sets how many and how long.

## Chunks (04)

1. Speech = SAVA's P(speech) ≥ `SPEECH_THRESHOLD`, pauses under `MIN_PAUSE_SEC` filled, speech under `MIN_SPEECH_SEC` ignored.
2. Speaker of each speech frame from Nemotron: the most probable of the speakers its RTTM has there; speech it has nobody in
   takes the speaker of the nearest labelled speech of the same run; a run with nobody at all is `unknown`
   (`<num>_unknown`, diarization and speaker conf 0). Flicker under `MIN_SPEAKER_SEC` smoothed.
3. A chunk is one speaker's speech; it ends where the speaker changes or at a pause over `MAX_PAUSE_SEC`.
4. Longer than `MAX_CHUNK_SEC`: cut at the best pause in reach (length + `TURN_WEIGHT` x end-of-turn probability +
   `QUIET_WEIGHT` x how silent it is), no piece under `MIN_CHUNK_SEC`. No pause in reach: a `forced` cut at the quietest frame.
5. Edges go to silence, measured on the clean audio (`SILENCE_DB` under the recording's speech level), not to SAVA's
   pause: SAVA calls breaths "not speech", and in a close-miked podcast they are nearly as loud as speech. An edge goes out
   from the speech to the first silent frame (past a breath, at most `MAX_EDGE_SEC`) and keeps up to `EDGE_PAD_SEC` of the
   silence; with none in reach, the quietest frame. Chunks never cross the quietest frame of a pause they share. With no
   pause between two chunks (speaker change, forced cut) the cut moves to the quietest frame within `CUT_SEARCH_SEC`.
6. `MUTE_NON_SPEECH`: inside the chunk, everything that step 1 does not call speech is silenced (`MUTE_RAMP_SEC` fades):
   breaths, laughs, coughs, noise, music. The chunk keeps its length; 05–07 hear only its speech.

## Guardrails (07)

A chunk goes into `dataset_train/` (and `train.txt` / `val.txt`) only when it passes every check. Always: it has text,
its speaker is known (not `unknown`), no Whisper loop, no filler words in the text, no characters a TTS front end
can't read, no second speaker in the transcript (Whisper's dash), and its voice is not closer to another speaker than to
its own. With limits in `scripts/finalize/config.py` (`None` turns one off): at least `MIN_TRAIN_SEC` long; at most `MAX_OVERLAP_SEC` of
two speakers at once; `MIN_DIAR_CONF`, `MIN_SPEECH_CONF`, `MIN_BOUNDARY_CONF` (no edge cuts through speech),
`MIN_DENOISE_CONF` (no music or noise under the speech), `MIN_ASR_CONF`, `MIN_ALIGN_CONF` (the text matches the audio),
`MAX_BURST_PROB` (no laugh or cough left inside the speech), `MIN_SPEAKER_CONF`, `MIN_CONFIDENCE`.

Every chunk left out keeps its reasons in `excluded` (`dataset/metadata.json`) and in `dataset_train/excluded.csv`; 07
prints how many chunks each reason left out, and how many had only that reason (relaxing it would let them in).

## metadata.json

`dataset/metadata.json` has every chunk; `dataset_train/metadata.json` only the training chunks. Both read on their
own: a guide to every field (`fields`) and a summary come first, and every chunk starts with what matters most.

    {"about": "...", "fields": {"file": "...", "scores.align": "...", ...},
     "summary": {"chunks", "minutes", "train", "val", "left_out", "training_minutes", "left_out_because": {...},
                 "speakers": {"001_speaker_0": {"chunks", "minutes", "confidence_median"}, ...}},
     "sample_rate": 48000,
     "recordings": {"001": {"file", "duration", "duration_min", "speech_min", "speech_level_db", "speakers"}},
     "chunk_settings": {...}, "final_settings": {...},
     "chunks": [{
        "file": "chunks/001_0039_speaker_0.wav",
        "text": "Yuz foizli ko'ngil ...",            # numbers as words
        "speaker": "001_speaker_0", "duration": 17.25, "confidence": 0.934,
        "weakest": {"bursts": 0.81, "boundaries": 0.851},    # the two lowest stage scores
        "notes": ["numbers as words: 100 -> yuz"],           # facts in words
        "split": "train", "excluded": [],                    # or null and the reasons
        "recording": "001", "time": "08:06.68-08:23.93", "start": 486.68, "end": 503.93,
        "cut": {"start": "pause", "end": "pause"}, "gain_db": 5.8, "text_asr": "100 foizli ko'ngil ...",
        "scores": {
          "diarization": {"conf", "other", "overlap_sec"},                    # 04, Nemotron
          "speech":      {"conf", "share"},                                   # 04, SAVA
          "boundaries":  {"conf", "edge_db": {"start", "end"}, "turn_end"},   # 04, the edges after the muting
          "denoise":     {"conf", "snr_db"},                                  # 04, under the speech
          "asr":         {"conf", "min_word", "words", "loop"},               # 05, Whisper
          "align":       {"conf", "min_word", "numbers": [{"written", "said", "readings_tried"}], "fillers", "unreadable"},
          "bursts":      {"conf", "max", "sec", "regions": [{"start", "end", "probability"}]},  # 06
          "speaker":     {"conf", "other", "nearest"}}}]}                     # 07, TitaNet

Small lists and objects stay on one line. The layout is made by `scripts/metadata.py` at every save.
What each score means is in the docstring of its module (`scripts/chunking/chunking.py`, `asr/asr.py`, `align/align.py`,
`finalize/finalize.py`).

`old/` has the notebooks of the previous pipeline (until 2026-11-30), for reference; they are not run.
