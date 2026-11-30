# Pipeline: raw audio -> training dataset

Every setting is in `config.py`, with a comment next to it. The code is in `tts_data/`, one module per stage; the
notebooks only call it. Nothing is dropped, cut out or relabelled by a rule: every stage adds its model scores to the
chunks' metadata, each with a 0–1 `conf`, and 07 combines them into one `confidence`. You filter by them
(`MIN_CONFIDENCE` in `config.py`, or `dataset_train/confidence.csv`).

| # | notebook | venv | model | makes (in `runs/<RUN>/`) |
|---|---|---|---|---|
| 00 | `00_video_to_wav` | `.venv-denoise` | ffmpeg | `data/raw_audios/*.wav` from `data/videos/` (optional) |
| 01 | `01_denoise` | `.venv-denoise` | Inworld Voice Isolator (48 kHz) | `outputs/clean/<name>.wav`: the whole recording, denoised |
| 02 | `02_diarize` | **`.venv-nemo`** | Nemotron 3 Diarization, on the denoised recording | `outputs/diarization/<name>.rttm`, `<name>.probs.npz` (speaker probabilities, 10 ms) |
| 03 | `03_speech` | `.venv-denoise` | Inworld SAVA | `outputs/speech/<name>.npz`: P(speech) and P(turn ended) every 40 ms |
| 04 | `04_chunk` | `.venv-denoise` | — | `dataset/chunks/*.wav` cut from the clean recording at the quietest points of SAVA's pauses, `dataset/metadata.json` |
| 05 | `05_transcribe` | `.venv-denoise` | ASR servers (Whisper) | text and word probabilities |
| 06 | `06_align` | `.venv-denoise` | MMS-1b-all, Vocal Burst Locator v2 | numbers as words, text/audio alignment, vocal bursts |
| 07 | `07_finalize` | **`.venv-nemo`** | TitaNet | **`dataset_train/`**: one loudness, `train.txt` / `val.txt`, `confidence.csv` |

**48 kHz only:** the input wavs must be 48 kHz (the stages stop otherwise) and no stage resamples the audio it keeps;
models that need 16 kHz get a copy. Get YouTube audio with `scripts/download_48k.py`.

## Install (done on the Spark on 2026-11-30, with the weights; to redo it)

    cd ~/projects/tts
    ~/.local/bin/uv pip install --python .venv-denoise/bin/python --no-deps inworld-voice-isolation==1.0.0 inworld-sava==1.0.0

Their other dependencies (torch, torchaudio, numpy, soundfile, soxr, safetensors, huggingface-hub) are already in
`.venv-denoise`; `--no-deps` keeps the pinned torch and numpy. The weights (`inworld/voice-isolator` offline
checkpoint, 256 MB; `inworld/sava`, 51 MB) download on first use, without a login. Check: `.venv-denoise/bin/voice-isolate-doctor` and
`.venv-denoise/bin/sava-doctor`.

## Run

In VS Code: open a notebook, pick its venv as the kernel, run all cells. Headless on the Spark, inside tmux:

    cd ~/projects/tts && tmux new -s pipeline
    scripts/run_pipeline.sh              # 01 to 07; or e.g. scripts/run_pipeline.sh 04 05 06 07
    # logs: runs/<RUN>/logs/<step>.log

Each stage skips what it has done (01-03 per recording; 05-07 per chunk, cached in `outputs/cache/`; 02 also redoes a
recording diarized from the other audio when `DIAR_ON_CLEAN` changes). Set
`FORCE = True` in `config.py` to redo the stage you run. 04 always cuts anew (it takes seconds); after it, run
05, 06 and 07 again: chunks whose bounds did not change come from the cache.

## Before / after players

Every notebook (01–07) ends with a review cell that plays examples, at their real level:

| # | players |
|---|---|
| 01 | original \| clean \| removed, where the Voice Isolator removed the most |
| 02 | who is who: a piece of every speaker's longest turn |
| 03 | clean \| what SAVA calls speech \| what it calls not speech, where the most sound is not speech |
| 04 | the recording around a chunk (±1.5 s) \| the chunk, for each kind of cut (forced cuts first) |
| 05 | chunks with their transcripts, the least sure first |
| 06 | text before \| after numbers became words; chunk \| vocal burst; the worst alignments |
| 07 | chunk as cut \| at the training loudness; the least confident chunks |

They are embedded in the notebook as FLAC (a few MB per notebook), in VS Code and in a headless run
(`scripts/run_notebook.py` puts them in), and also written to `outputs/review/<stage>/index.html`. `REVIEW_*` in
`config.py` sets how many and how long.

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

## metadata.json

`dataset/metadata.json` (and `dataset_train/metadata.json`, which adds `gain_db` and `split`):

    {"sample_rate": 48000,
     "recordings": {"001": {"file", "duration", "speech_min", "speech_level_db", "speakers": {speaker: minutes}}},
     "chunk_settings": {...},
     "chunks": [{
        "file": "chunks/001_0000_speaker_0.wav", "recording": "001", "speaker": "001_speaker_0",
        "start": 0.62, "end": 14.1, "duration": 13.48, "cut": ["start", "pause"],
        "text": "... numbers as words ...", "text_asr": "... as the ASR wrote it ...",
        "scores": {
          "diarization": {"conf", "other", "overlap_sec"},      # 04, Nemotron
          "speech":      {"conf", "share"},                     # 04, SAVA
          "boundaries":  {"conf", "edge_db", "turn_end"},       # 04, level of the audio and SAVA at the chunk edges
          "denoise":     {"conf", "snr_db"},                    # 04, voice share kept by the Voice Isolator
          "asr":         {"conf", "min_word", "words", "loop"}, # 05, Whisper word probabilities
          "align":       {"conf", "min_word", "numbers", "fillers", "unreadable"},  # 06, MMS
          "bursts":      {"conf", "max", "sec", "regions"},     # 06, Vocal Burst Locator
          "speaker":     {"conf", "other", "nearest"}},         # 07, TitaNet
        "confidence": 0.87}]}

What each score means is in the docstring of its module (`tts_data/chunking.py`, `asr.py`, `align.py`, `finalize.py`).

`old/` has the notebooks of the previous pipeline (until 2026-11-30), for reference; they are not run.
