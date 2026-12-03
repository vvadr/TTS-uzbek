# AGENTS.md: Uzbek TTS dataset project

Read this first. Details are in `docs/`. Keep it current: when something here stops being true, fix it here.

## What this project is
This repo builds a **text-to-speech training dataset in Uzbek (Latin script)** from YouTube podcasts and videos. Long recordings go in; short, clean, transcribed, single-speaker chunks come out.
- Language: Uzbek, Latin alphabet (`o'`, `g'` written with the ASCII apostrophe). Speakers code-switch into Russian and English words, written in Latin letters.
- Sources: about 30 podcasts (the main dataset, 38 h after cleaning) plus test runs on new audio (`runs/<name>/`).
- Goal: the training set `dataset_train/` with 48 kHz wavs (48 kHz from input to output, never resampled) of **clean speech only**, one loudness, numbers written as words, a confidence score per stage for every chunk, and `train.txt` / `val.txt` manifests (`chunks/x.wav|text|speaker`).

## Machines
| Machine | Role |
|---|---|
| **Mac** (this checkout) | Editing, git, and small tests. The project `.venv` (Python 3.12, NeMo) can run diarization. The main dataset's raw audio and the 02 outputs live here. |
| **DGX Spark** `ssh intern@192.168.1.88`, `~/projects/tts` | Where the pipeline runs: aarch64, NVIDIA GB10 GPU, CUDA 13, 119 GB unified memory. **The GPU is shared** with other people's jobs (for example a 26 GB Gemma kernel). |
| **ASR servers** `http://192.168.1.71:8201` (first) and `:8199` (backup) | Fine-tuned Whisper (CTranslate2) behind a FastAPI job queue, the same API on both ports. 05 sends chunks to 8201, and a job that fails there goes to 8199. See `docs/environments.md`. |

## The pipeline (`pipeline/`, v2 since 2026-11-30, run in order; every step runs in `.venv`)
| # | Notebook | Model | Makes |
|---|---|---|---|
| 00 | `00_video_to_wav` | ffmpeg | `data/raw_audios/*.wav` from `data/videos/` (optional) |
| 01 | `01_denoise` | Inworld Voice Isolator, whole recordings, 48 kHz | `outputs/clean/<name>.wav` |
| 02 | `02_diarize` | `DIARIZER`: Nemotron 3 Diarization (`runs/test`) or DiariZen (`runs/diarizen_main`), on the denoised recording | `outputs/diarization/<name>.rttm` + `.probs.npz` (DiariZen: 0/1 per 10 ms) |
| 03 | `03_speech` | Inworld SAVA (speech + end of turn, 40 ms) | `outputs/speech/<name>.npz` |
| 04 | `04_chunk` | — | `dataset/`: chunks cut from the clean recording at the silences of SAVA's pauses, speaker from Nemotron |
| 05 | `05_transcribe` | ASR servers, with word probabilities | text + `scores.asr` |
| 06 | `06_align` | MMS-1b-all, Vocal Burst Locator v2 | numbers as words, `scores.align`, `scores.bursts` |
| 07 | `07_finalize` | TitaNet | **`dataset_train/`**: `scores.speaker`, overall `confidence`, one loudness, manifests |
| 08 | `08_speaker_check` | `SPEAKER_CHECKER`: the other model (DiariZen in `runs/test`, Nemotron in `runs/diarizen_main`), on the GPU, each training chunk on its own | `scores.speakers`, a note and `dataset_train/flagged_speakers.csv` for chunks with 2+ speakers (**flags only**: they stay in train/val) |

- **Clean speech only, strict guardrails (the user's rule since 2026-11-30 evening; it replaces "score only"):** "train must contain clean speech as it was displayed in the player". 04 silences everything inside a chunk that SAVA calls not speech (`MUTE_NON_SPEECH`: breaths, laughs, noise, music), as 03's "speech" player plays it. 07 lets into `dataset_train/` and the manifests only chunks that pass every guardrail (`scripts/finalize/config.py`: text, known speaker, no fillers, no second speaker, no burst, no cut through speech, text matches audio, voice matches speaker, ≥ 1 s, ...); the rest stay in `dataset/` with their reasons (`excluded`, `dataset_train/excluded.csv`). Every stage still writes its scores (`scores.<stage>.conf`, `confidence`).
- **metadata.json reads on its own** (`scripts/metadata.py`): a field guide (`fields`) and a summary at the top; every chunk has `time`, `weakest`, `notes`, labelled `cut` / `edge_db` / `numbers` / `regions`.
- **Code layout (since 2026-12-02, the user's design, started with 01):** every step has its own folder `pipeline/scripts/<step>/` with its code (`<step>.py`, a `run()` function) and its settings (`config.py`, one comment per hyperparameter): `video` 00, `denoise` 01, `diarize` 02 (Nemotron `diarize.py` + DiariZen `diarizen.py`, both diarizers' settings), `speech` 03 (also `SPEECH_THRESHOLD`), `chunking` 04, `asr` 05, `align` 06, `finalize` 07 (with the guardrails), `speaker_check` 08. Shared code stays in `pipeline/scripts/` (`common`, `text`, `review`, `metadata`, `steps`). `pipeline/config.py` keeps only what all steps share (`RUN`, `AUDIOS`, folders, `SAMPLE_RATE`, `DEVICE`, `FORCE`, `DIARIZER` / `SPEAKER_CHECKER`, the players' `REVIEW_*`). In the code, `config` is `pipeline/config.py` and `<step>_config` a step's settings (`chunking_config.MAX_CHUNK_SEC`); a step that reads another step's settings imports that step's `config.py` (04 reads 02's and 03's). The notebooks are code-only: `from scripts.<step> import config as <step>_config, <step>`, then `<step>.run(C)`. Note: `pipeline/scripts/` (the pipeline's code) is not the top-level `scripts/` (shell and helper scripts). `RUN = "test"` is **the dataset**: the 2 recordings at 48 kHz (the user wants only these two).
- **Run headless on the Spark**, inside tmux: `scripts/run_pipeline.sh [01 02 ...]`. It runs each notebook as its own program in `.venv` (so each step's models leave the GPU when it ends) and writes the printed output into the notebooks. Logs: `runs/<RUN>/logs/`. **`pipeline/full.ipynb`** does the same from VS Code: one cell per step (`scripts/steps.py`), with the output and players shown in it.
- **Review:** every notebook ends with before/after players (`scripts/review.py`), embedded in the notebook (also in headless runs) and written to `outputs/review/<stage>/index.html`.
- **Chunk edges go to silence measured on the clean audio, not to SAVA's pauses** (fixed 2026-11-30): SAVA calls breaths "not speech", and in 001 (close-miked podcast) they are nearly as loud as speech, so cutting inside SAVA's pauses cut through breaths and the next chunk started with a fragment. Speech Nemotron gives to nobody is `<num>_unknown`, never an arbitrary speaker.
- **Settings since 2026-12-01 (the user: "use it at its maximum"):** `DIAR_STREAMING` 600/40/80/600/500 (98 s in view, under the 105 s Nemotron was trained on), `ISOLATOR_PRECISION = "fp32"`, and 08's DiariZen at 16 s windows, step 0.025, 50 VBx iterations. Nemotron stays the diarization; DiariZen only checks at the end (the user's choice: each chunk on its own).
- **Which model does what (2026-12-01):** `pipeline/config.py` has `DIARIZER` (02) and `SPEAKER_CHECKER` (08), each `"nemotron"` or `"diarizen"`. `runs/test` (the main dataset) = Nemotron diarizes, DiariZen checks. `runs/diarizen_main` = the swap, made the same evening to compare; it reused `runs/test`'s denoised wavs (hard links) and caches. `DIARIZER` / `SPEAKER_CHECKER` follow `RUN` (an `if` in `pipeline/config.py`); the default run is `test`, and `TTS_RUN=diarizen_main scripts/run_pipeline.sh ...` runs the other without editing `pipeline/config.py`. **07 joins speakers that are one voice** (`MERGE_SPEAKERS_MIN_COSINE = 0.8`, TitaNet average voices; same person 0.85–1.0, different people up to 0.65): it fixed Nemotron's label drift in oziga (speaker_5 -> speaker_0, 0.992) and 12 DiariZen fragments; a joined chunk keeps its old name in `speaker_before_merge` and in its file name. After the merge: `runs/test` 76.0 min / 691 chunks / 14 speakers, `runs/diarizen_main` 88.0 min / 801 chunks / 43 speakers. DiariZen's settings are the `DIARIZEN_*` values of `scripts/diarize/config.py` (shared code: `scripts/diarize/diarizen.py`).
- **Resume:** 01–03 skip recordings they have done (02 redoes one diarized from the other audio when `DIAR_ON_CLEAN` changes, or by the other model when `DIARIZER` changes); 05–08 cache per chunk in `outputs/cache/` (keyed by file and bounds; 08 also empties its cache when a DiariZen setting changes); 04 always cuts anew. `FORCE = True` in `pipeline/config.py` redoes the stage you run.
- `pipeline/old/` keeps the v1 notebooks (4 diarization systems, DFN3/MossFormer2, Silero, filler cutting, voting) for reference. `docs/pipeline.md`, `docs/beginner/`, `docs/data.md` still describe v1.

## Environment (Spark): one venv, `.venv`
- **One venv for everything (the user's wish, 2026-12-02: "make it one .venv"):** `~/projects/tts/.venv`, Python 3.12, torch 2.14.1+cu130 (GPU), numpy 2.5, transformers 5.24, NeMo at git `f47ddde24`, the Inworld Voice Isolator and SAVA 1.0.0, DiariZen (`~/projects/DiariZen`, editable) with its own pyannote-audio 3.1.1, torchcodec, and what StoRM / BUDDy import. Every step, `full.ipynb`, the test notebooks and the VS Code kernel use it. **Don't make new venvs**: add packages to `.venv`.
- Made by `scripts/make_venv.sh` from `requirements-spark.txt` (every package at its tested version). Before `.venv` replaced them, every model ran in its old venv and in `.venv` on the same 30 s and gave identical output (Isolator, SAVA, Nemotron, DiariZen, TitaNet, burst locator, loudness); MMS differed by at most 0.001 in 2–3 of 40 chunks' scores (transformers 4.57 -> 5.24). The old venvs (`.venv-denoise`, `.venv-nemo`, `.venv-diarizen`, `.venv-diarizen-cpu`) moved to `backups/2026-12-02_old_venvs/`.
- DiariZen needs two fixes in `scripts/diarize/diarizen.py`: a stand-in for `torchaudio.AudioMetaData` (gone since torchaudio 2.9; pyannote 3.1.1 imports it) and 4 classes on torch's safe-load allow-list. torchaudio 2.11 reads files only through torchcodec (installed). DiariZen's weights are CC BY-NC 4.0 (research only).
- **Install with uv, never pip:** `~/.local/bin/uv pip install --python .venv/bin/python -c requirements-spark.txt ...` (the constraints keep torch, numpy and NeMo where they are), then refresh `requirements-spark.txt` with `uv pip freeze`. Inside an activated venv, `pip` points at conda base. **Don't run `uv sync` / `uv run` on the Spark**: they would rebuild `.venv` from `pyproject.toml`, which describes the Mac's venv.
- Models are cached in `~/.cache/huggingface` (shared with other people's projects; delete only this project's models). pyannote models need a Hugging Face login, which the Spark doesn't have.
- More: `docs/environments.md`.

## Rules for agents
- **48 kHz from input to output.** The input wavs must be 48 kHz: every stage stops on any other rate (`common.recordings`). No step resamples the audio it keeps; models that need 16 kHz (Nemotron, SAVA, MMS, the burst locator, TitaNet) get a copy. Get YouTube audio with `scripts/download_48k.py` (Opus at 48 kHz). The `stt_data_collection` downloader writes 24 kHz on purpose, for its own corpus: don't use its wavs, and don't change its config.
- **Don't touch the main dataset by accident.** Test new audio with `RUN = "<name>"`. Chunk names repeat across runs (`001_0000_speaker_0.wav`), so a run pointed at the main folders can overwrite them. 04 deletes `dataset/chunks/` and 07 `dataset_train/` of its run before writing them anew.
- **Back up before overwriting** notebooks, datasets or venvs (`~/projects/tts/backups/<date>_<what>/` on the Spark). Do self-tests in temporary folders that you delete afterwards, never in the real outputs. On 2026-11-30 at 15:03 `runs/test/` and all of `backups/` on the Spark were deleted (not by Claude; cause unknown): every older backup named in `docs/` is gone.
- **Before anything heavy, say so first.** A model run over real audio, GPU work, or anything longer than a couple of minutes: say what runs, on how much data, for how long, and why. By default the user writes and runs the heavy steps themselves; on 2026-11-27 they asked for the whole test run to be run for them.
- Use real chunks from the dataset for examples, not synthetic audio.
- The audio is real people's voices. Keep datasets private and never upload them anywhere public. Don't put the user's personal details into requests to outside services.
- Code style: notebooks hold no notes and no settings, only calls into `pipeline/scripts/`; a step's settings live in its `pipeline/scripts/<step>/config.py` (shared ones in `pipeline/config.py`), each with a comment above it; every stage prints counts and hours; what each score means is in its module's docstring.
- **Write for a junior reader** (the user is a junior and asked for it, 2026-11-30): plain loops instead of clever one-liners, long descriptive names (`speech_start`, not `s0`), a comment before every block, blank lines between steps, one function per step named after what it does. When rewriting code for readability, prove the outputs are unchanged (old vs new on the same inputs) before replacing it.
- Files that are not in git: `data/`, `outputs/`, `dataset*/`, `runs/`, `.venv*` (see `.gitignore`). Commit only when asked.

## Where to read more
- `docs/beginner/`: the whole pipeline explained for a beginner, step by step, with the code explained (start with its `README.md`).
- `pipeline/README.md`: pipeline v2: install, run, chunking, the `metadata.json` format with every score.
- `docs/pipeline.md`: pipeline v1 (until 2026-11-30): every step, what it dropped or fixed and why.
- `docs/data.md`: folder layout and the `metadata.json` / manifest formats.
- `docs/environments.md`: venvs, install commands, models, the ASR server.
- `docs/history.md`: decisions, what was tried and rejected, and why.
- `docs/results.md`: what each run produced (chunks and hours per stage).
- `docs/changes.md`: the changes of 2026-11-27 in short, with code.
