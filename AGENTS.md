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

## The pipeline (`pipeline/`, v2 since 2026-11-30, run in order)
| # | Notebook | Kernel (Spark) | Model | Makes |
|---|---|---|---|---|
| 00 | `00_video_to_wav` | `.venv-denoise` | ffmpeg | `data/raw_audios/*.wav` from `data/videos/` (optional) |
| 01 | `01_denoise` | `.venv-denoise` | Inworld Voice Isolator, whole recordings, 48 kHz | `outputs/clean/<name>.wav` |
| 02 | `02_diarize` | `.venv-nemo` or `.venv-diarizen` | `DIARIZER`: Nemotron 3 Diarization (`runs/test`) or DiariZen (`runs/diarizen_main`), on the denoised recording | `outputs/diarization/<name>.rttm` + `.probs.npz` (DiariZen: 0/1 per 10 ms) |
| 03 | `03_speech` | `.venv-denoise` | Inworld SAVA (speech + end of turn, 40 ms) | `outputs/speech/<name>.npz` |
| 04 | `04_chunk` | `.venv-denoise` | — | `dataset/`: chunks cut from the clean recording at the silences of SAVA's pauses, speaker from Nemotron |
| 05 | `05_transcribe` | `.venv-denoise` | ASR servers, with word probabilities | text + `scores.asr` |
| 06 | `06_align` | `.venv-denoise` | MMS-1b-all, Vocal Burst Locator v2 | numbers as words, `scores.align`, `scores.bursts` |
| 07 | `07_finalize` | `.venv-nemo` | TitaNet | **`dataset_train/`**: `scores.speaker`, overall `confidence`, one loudness, manifests |
| 08 | `08_speaker_check` | `.venv-diarizen` or `.venv-nemo` | `SPEAKER_CHECKER`: the other model (DiariZen in `runs/test`, Nemotron in `runs/diarizen_main`), on the GPU, each training chunk on its own | `scores.speakers`, a note and `dataset_train/flagged_speakers.csv` for chunks with 2+ speakers (**flags only**: they stay in train/val) |

- **Clean speech only, strict guardrails (the user's rule since 2026-11-30 evening; it replaces "score only"):** "train must contain clean speech as it was displayed in the player". 04 silences everything inside a chunk that SAVA calls not speech (`MUTE_NON_SPEECH`: breaths, laughs, noise, music), as 03's "speech" player plays it. 07 lets into `dataset_train/` and the manifests only chunks that pass every guardrail (`config.py`, 07 guardrails: text, known speaker, no fillers, no second speaker, no burst, no cut through speech, text matches audio, voice matches speaker, ≥ 1 s, ...); the rest stay in `dataset/` with their reasons (`excluded`, `dataset_train/excluded.csv`). Every stage still writes its scores (`scores.<stage>.conf`, `confidence`).
- **metadata.json reads on its own** (`tts_data/metadata.py`): a field guide (`fields`) and a summary at the top; every chunk has `time`, `weakest`, `notes`, labelled `cut` / `edge_db` / `numbers` / `regions`.
- **Code layout:** every setting is in `pipeline/config.py` (paths, `RUN`, `AUDIOS`, one comment per hyperparameter). The code is in `pipeline/tts_data/`, one module per stage; the notebooks are code-only and just call `<module>.run(C)`. `RUN = "test"` is **the dataset**: the 2 recordings at 48 kHz (the user wants only these two).
- **Run headless on the Spark**, inside tmux: `scripts/run_pipeline.sh [01 02 ...]`. It picks each notebook's venv and writes the printed output into the notebooks. Logs: `runs/<RUN>/logs/`. **`pipeline/full.ipynb`** does the same from VS Code: one cell per step (`tts_data/steps.py`), each in its own venv (`NEMO_STEPS`, `DIARIZEN_STEPS` in `config.py`), with the output and players shown in it.
- **Review:** every notebook ends with before/after players (`tts_data/review.py`), embedded in the notebook (also in headless runs) and written to `outputs/review/<stage>/index.html`.
- **Chunk edges go to silence measured on the clean audio, not to SAVA's pauses** (fixed 2026-11-30): SAVA calls breaths "not speech", and in 001 (close-miked podcast) they are nearly as loud as speech, so cutting inside SAVA's pauses cut through breaths and the next chunk started with a fragment. Speech Nemotron gives to nobody is `<num>_unknown`, never an arbitrary speaker.
- **Settings since 2026-12-01 (the user: "use it at its maximum"):** `DIAR_STREAMING` 600/40/80/600/500 (98 s in view, under the 105 s Nemotron was trained on), `ISOLATOR_PRECISION = "fp32"`, and 08's DiariZen at 16 s windows, step 0.025, 50 VBx iterations. Nemotron stays the diarization; DiariZen only checks at the end (the user's choice: each chunk on its own).
- **Which model does what (2026-12-01):** `config.py` has `DIARIZER` (02) and `SPEAKER_CHECKER` (08), each `"nemotron"` or `"diarizen"`; `NEMO_STEPS` / `DIARIZEN_STEPS` (the venvs) follow from them. `runs/test` (the main dataset) = Nemotron diarizes, DiariZen checks. `runs/diarizen_main` = the swap, made the same evening to compare; it reused `runs/test`'s denoised wavs (hard links) and caches. `DIARIZER` / `SPEAKER_CHECKER` follow `RUN` (an `if` in `config.py`); the default run is `test`, and `TTS_RUN=diarizen_main scripts/run_pipeline.sh ...` runs the other without editing `config.py`. **07 joins speakers that are one voice** (`MERGE_SPEAKERS_MIN_COSINE = 0.8`, TitaNet average voices; same person 0.85–1.0, different people up to 0.65): it fixed Nemotron's label drift in oziga (speaker_5 -> speaker_0, 0.992) and 12 DiariZen fragments; a joined chunk keeps its old name in `speaker_before_merge` and in its file name. After the merge: `runs/test` 76.0 min / 691 chunks / 14 speakers, `runs/diarizen_main` 88.0 min / 801 chunks / 43 speakers. DiariZen's settings are the `DIARIZEN_*` values (shared code: `tts_data/diarizen.py`).
- **Resume:** 01–03 skip recordings they have done (02 redoes one diarized from the other audio when `DIAR_ON_CLEAN` changes, or by the other model when `DIARIZER` changes); 05–08 cache per chunk in `outputs/cache/` (keyed by file and bounds; 08 also empties its cache when a DiariZen setting changes); 04 always cuts anew. `FORCE = True` in `config.py` redoes the stage you run.
- `pipeline/old/` keeps the v1 notebooks (4 diarization systems, DFN3/MossFormer2, Silero, filler cutting, voting) for reference. `docs/pipeline.md`, `docs/beginner/`, `docs/data.md` still describe v1.

## Environments (Spark)
- `.venv-denoise`: Python 3.11, torch 2.14.1+cu130, numpy 1.26, transformers 4.57, plus `inworld-voice-isolation` and `inworld-sava` 1.0.0 (installed 2026-11-30 with `--no-deps`, nothing else changed; their weights are cached). Used for 00, 01 and 03–06.
- `.venv-nemo`: Python 3.12 (NeMo needs ≥ 3.12), torch 2.14.1+cu130, NeMo at git `f47ddde24` (the same commit as the Mac), transformers 5.x, pyloudnorm. Used for 02 and 07.
- `.venv-diarizen`: Python 3.10, **torch 2.8.0+cu129 on the GPU** (DiariZen pins 2.1.1, which has no GPU build for the Spark; 2.8.0+cu129 is the oldest torch whose CUDA can build kernels for the GB10's sm_121), torchaudio 2.8.0, numpy 1.26.4, DiariZen at `~/projects/DiariZen` (installed editable) with its bundled pyannote-audio 3.1.1. Made 2026-12-01; used for whichever of 02 / 08 DiariZen does (0.35 s per chunk in 08). The first, CPU-only version (torch 2.1.1, ~5 s per chunk) is kept as `.venv-diarizen-cpu`. **Never install DiariZen into another venv**: its pins clash with NeMo and the Inworld packages. Its weights are CC BY-NC 4.0 (research only). The Mac has the same venv for `test/diarize.ipynb`.
- **Install with uv, never pip:** `~/.local/bin/uv pip install --python <venv>/bin/python ...`. Inside an activated venv, `pip` points at conda base. Pin torch, torchaudio and numpy so they are not upgraded.
- Models are cached in `~/.cache/huggingface` (shared with other people's projects; delete only this project's models). pyannote models need a Hugging Face login, which the Spark doesn't have.
- Full install commands of v1: `docs/environments.md`.

## Rules for agents
- **48 kHz from input to output.** The input wavs must be 48 kHz: every stage stops on any other rate (`common.recordings`). No step resamples the audio it keeps; models that need 16 kHz (Nemotron, SAVA, MMS, the burst locator, TitaNet) get a copy. Get YouTube audio with `scripts/download_48k.py` (Opus at 48 kHz). The `stt_data_collection` downloader writes 24 kHz on purpose, for its own corpus: don't use its wavs, and don't change its config.
- **Don't touch the main dataset by accident.** Test new audio with `RUN = "<name>"`. Chunk names repeat across runs (`001_0000_speaker_0.wav`), so a run pointed at the main folders can overwrite them. 04 deletes `dataset/chunks/` and 07 `dataset_train/` of its run before writing them anew.
- **Back up before overwriting** notebooks, datasets or venvs (`~/projects/tts/backups/<date>_<what>/` on the Spark). Do self-tests in temporary folders that you delete afterwards, never in the real outputs. On 2026-11-30 at 15:03 `runs/test/` and all of `backups/` on the Spark were deleted (not by Claude; cause unknown): every older backup named in `docs/` is gone.
- **Before anything heavy, say so first.** A model run over real audio, GPU work, or anything longer than a couple of minutes: say what runs, on how much data, for how long, and why. By default the user writes and runs the heavy steps themselves; on 2026-11-27 they asked for the whole test run to be run for them.
- Use real chunks from the dataset for examples, not synthetic audio.
- The audio is real people's voices. Keep datasets private and never upload them anywhere public. Don't put the user's personal details into requests to outside services.
- Code style: notebooks hold no notes and no settings, only calls into `pipeline/tts_data/`; settings live in `pipeline/config.py`, each with a comment above it; every stage prints counts and hours; what each score means is in its module's docstring.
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
