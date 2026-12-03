# Environments, models and servers

## DGX Spark (`ssh intern@192.168.1.88`, project at `~/projects/tts`)
- aarch64, NVIDIA GB10, CUDA 13.1, 119 GB of memory that CPU and GPU share.
- **Shared.** Other people's jobs run on the same GPU, for example a 26 GB Gemma notebook kernel of the same user account and another user's TTS training. Check `nvidia-smi` before heavy runs. Shut down notebook kernels you no longer need: each idle kernel keeps its models in GPU memory.
- An external T7 SSD is mounted by another user, and `intern` can't write to it.
- `uv` is at `~/.local/bin/uv`. Long runs go inside `tmux`, so they survive a closed terminal.

### `.venv`: the one venv (Python 3.12), since 2026-12-02
Every pipeline step, `full.ipynb`, the test notebooks (`test/*.ipynb`) and the VS Code kernel run in `~/projects/tts/.venv`.
Before, there were four (`.venv-denoise` 3.11, `.venv-nemo` 3.12, `.venv-diarizen` 3.10 with torch 2.8, and its CPU
version); the user asked for one ("make it one .venv"). They are kept in `backups/2026-12-02_old_venvs/`.

Made with (from the project folder; move an old `.venv` to `backups/` first):
```
~/.local/bin/uv venv .venv --python 3.12
~/.local/bin/uv pip install --python .venv/bin/python --extra-index-url https://download.pytorch.org/whl/cu130 \
    --index-strategy unsafe-best-match -r requirements-spark.txt
~/.local/bin/uv pip install --python .venv/bin/python --no-deps -e ~/projects/DiariZen -e ~/projects/DiariZen/pyannote-audio
```
The second line installs `requirements-spark.txt` (every package at its tested version; torch, torchaudio and
torchcodec from PyTorch's cu130 index), the third DiariZen and its pyannote-audio 3.1.1 from `~/projects/DiariZen`
(`git clone https://github.com/BUTSpeechFIT/DiariZen.git ~/projects/DiariZen` first). A test rebuild with these commands
gave exactly the same package list. (They were `scripts/make_venv.sh`, which the user removed on 2026-12-02.)

What is in it, and why these versions:
- **Python 3.12**, because NeMo needs ≥ 3.12. **torch 2.14.1+cu130**: older torch (2.5) doesn't support the GB10.
- **The packages of the old `.venv-nemo` at the same versions** (NeMo at git `f47ddde24`, the same commit as the Mac's
  `pyproject.toml`; numpy 2.5.5; transformers 5.24.1; pyloudnorm, dover-lap), then everything else added with those
  pinned: the Inworld Voice Isolator and SAVA 1.0.0, DiariZen's packages at the versions `.venv-diarizen` ran with
  (pyannote.core 5.0.0, pyannote.database 5.1.3, pyannote.metrics 3.2.1, pyannote.pipeline 3.0.1, speechbrain 1.1.2,
  accelerate 1.6.0, ...), torchcodec 0.17, and what StoRM / BUDDy import (pytorch-lightning, torch-ema, nara-wpe,
  torchcde, hydra-core, pesq, pystoi, pydub, plotly, ninja, gdown).
- **Proof that nothing changed:** before the switch, every model ran in its old venv and in `.venv` on the same 30 s
  of 002 (300–330 s) through the pipeline's own code. Identical output (difference 0): Voice Isolator, SAVA (speech and
  turn), Nemotron (turns and probabilities), DiariZen (turns, although its torch went from 2.8 to 2.14), TitaNet,
  the burst locator, loudness. MMS (transformers 4.57 -> 5.24): on 40 real chunks the texts were identical and the
  scores equal in 37–38 of 40, the others 0.001 apart (rounding).
- **DiariZen in this venv** (both handled in `pipeline/scripts/diarize/diarizen.py`):
  - pyannote 3.1.1 imports `torchaudio.AudioMetaData`, which torchaudio 2.9 removed; it is only used when pyannote
    prepares training data, so a stand-in class with the same fields lets it import.
  - torch ≥ 2.6 loads checkpoints with `weights_only=True`; the four plain classes pyannote's checkpoint stores
    (TorchVersion, Specifications, Problem, Resolution) are put on the allow-list instead of turning that off.
  - torchaudio 2.11 reads audio files only through torchcodec (installed; it uses the system's FFmpeg).
  - On the CPU (not used), torch's oneDNN can't do DiariZen's Linear(25 -> 1) on the Spark's ARM CPU;
    `TORCH_MKLDNN_MATMUL_MIN_DIM=2` sends those products to OpenBLAS.
  - DiariZen imports matplotlib: a notebook kernel's `MPLBACKEND` (inline backend) makes it fail, so `MPLBACKEND=agg`
    is set first.
- **Adding a package:** `~/.local/bin/uv pip install --python .venv/bin/python -c requirements-spark.txt <package>`
  (the constraints keep everything that is there), then `uv pip freeze --python .venv/bin/python` into
  `requirements-spark.txt` (without the two `-e` lines). **No pip:** after `source .venv/bin/activate`, `pip` is conda
  base's.
- **Don't run `uv sync` or `uv run` on the Spark:** they would rebuild `.venv` from `pyproject.toml`, which describes
  the Mac's venv (torch 2.15, MPS).
- Models (downloaded on first use, no login): DiariZen `BUT-FIT/diarizen-wavlm-large-s80-md` (278 MB, **CC BY-NC 4.0**:
  research only) and `pyannote/wespeaker-voxceleb-resnet34-LM` (27 MB); the Inworld weights; the rest in the table below.

### Dereverberation test (`test/denoise.ipynb`, 2026-12-02)
StoRM and BUDDy (both Uni Hamburg, 16 kHz in and out) on a small part of a recording. Not part of the pipeline.
- Code: `git clone https://github.com/sp-uhh/storm ~/projects/storm` (MIT) and
  `git clone https://github.com/sp-uhh/buddy ~/projects/buddy` (no licence file). The notebook adds them to `sys.path`.
- Checkpoints (Google Drive links in the READMEs), downloaded with `.venv/bin/gdown <file id> -O <path>`:
  `~/projects/storm/checkpoints/storm_wsj0_reverb_epoch237.ckpt` (StoRM, WSJ0+Reverb, 1.08 GB, id
  `1EMGSMANdHoxsxy4yBlru7_Rcyi57n2kF`) and `~/projects/buddy/checkpoints/VCTK_16k_4s_time-190000.pt` (BUDDy, VCTK,
  444 MB, id `1j-BHDqiKxbEfpDUpc1GHZXeoHIA1nIal`).
- Both repos compile a small CUDA op (`upfirdn2d`) on first import with the Spark's nvcc 13.0 (cached in
  `~/.cache/torch_extensions`).
- Speed on the GB10, 30 s of audio: StoRM 105 s (50 steps + corrector, up to 7 GB), BUDDy 465 s (201 steps, up to
  36 GB of GPU memory).
- The test notebooks were run with a real `.venv` kernel (nbclient) so that their players and figures were saved;
  `scripts/run_notebook.py` keeps only printed text and the pipeline's review players.

### VS Code
Select Kernel → Python Environments → `.venv (3.12.16)`. When a script has rewritten a notebook (`run_notebook.py
--save`), reload it with "File: Revert File" before you edit it, so you don't save the old copy over it.

## Mac
- **Since 2026-12-02 evening the pipeline runs on the Mac** (the Spark's GPU was busy). One `.venv`, made like the Spark's:
  ```
  uv venv .venv --python 3.12
  grep -v -E '^(cuda-|nvidia-|triton==)' requirements-spark.txt | sed -E 's/\+cu130//' > /tmp/requirements-mac-input.txt
  echo 'silero-vad==6.2.3' >> /tmp/requirements-mac-input.txt
  uv pip install --python .venv/bin/python -r /tmp/requirements-mac-input.txt
  uv pip install --python .venv/bin/python --no-deps -e ../DiariZen -e ../DiariZen/pyannote-audio
  ```
  The result is in `requirements-mac.txt` (torch 2.14.1 with MPS, transformers 5.24.1, NeMo `f47ddde24`, pyannote-audio 3.1.1 for DiariZen, Inworld Voice Isolator and SAVA, silero-vad 6.2.3, nbclient). `uv pip check`: no conflicts. Every pipeline module imports, and DiariZen v2 loads. The old `.venv-unified` (pyannote 4.1.1, transformers 4.57) and `.venv-diarizen` (Python 3.10) are in `backups/2026-12-02_old_venvs_mac/`. Don't run `uv sync`: `pyproject.toml` describes an older venv.
- `pipeline/config.py` picks the device by itself (`best_device()`: `cuda`, else `mps`, else `cpu`).
- Models copied from the Spark's cache on 12-02: vocal burst locator, MMS-1b-all, DiariZen v2, SAVA, TitaNet. Note: the Spark's cache keeps big files in the shared `~/.cache/huggingface/hub/blobs/<2 chars>/<hash>`, linked from `models--*/blobs/`; copying a model folder alone leaves broken links.
- New YouTube audio must be 48 kHz mono wavs in the Spark's `data/raw_audios/`. `scripts/download_48k.py` did that (with the `stt_data_collection` project's venv, cookies and PO token server); the user removed it on 2026-12-02, a copy is in `backups/2026-12-02_removed_scripts/ on the Mac`. That project's own downloader writes 24 kHz, which this pipeline refuses.

## Models
| Used in | Model | Where it comes from |
|---|---|---|
| 01 | `nvidia/Nemotron-3-Diarization`, `nvidia/diar_streaming_sortformer_4spk-v2`, `-v2.1` | Hugging Face, no login |
| 01 | `vad_multilingual_marblenet`, `titanet_large` (NeMo `ClusteringDiarizer`) | NVIDIA NGC, no login; config in `pipeline/configs/diar_infer_general.yaml` (from the NeMo repo at the same commit) |
| 02 | fine-tuned Whisper (CTranslate2) | the ASR servers, `http://192.168.1.71:8201` and `:8199` |
| 03 | AST `MIT/ast-finetuned-audioset-10-10-0.4593` (music detection), DeepFilterNet3, MossFormer2_SE_48K (ClearerVoice, 212 MB; 03 moves it to the GPU itself, because ClearVoice cannot read the GB10's free memory and picks the CPU) | HF / pip / `~/.cache/clearvoice` |
| 04 | Silero VAD | pip package |
| 05, 06 | `facebook/mms-1b-all` + `uzb-script_latin` adapter (forced alignment, 20 ms frames) | HF |
| 05 | AST (laugh / cough / breath), Vocal Burst Locator v2 `laion/vocalburst-locator` `model_v2.pt` | HF |
| 06 | TitaNet-large `nvidia/speakerverification_en_titanet_large` | HF |

Not available: pyannote `speaker-diarization-3.1` and `community-1` are gated behind a Hugging Face login, which the Spark doesn't have.

## ASR server
Two servers with the same API (FastAPI "Faster Whisper API" 1.6.0, 4 workers, `POST /jobs`, `GET /jobs/{id}`, `GET /health`), both reporting `model_path: /models/ft_model`:
- `http://192.168.1.71:8201`, the first choice (the user's instruction of 2026-11-27);
- `http://192.168.1.71:8199`, the backup.

02 sends every chunk with `language=uz` to the first server that answers `/health` with `ready`. A job that fails is sent again, `TRIES` (3) times per server, then to the next one; 02 prints how many chunks each server transcribed. When other people's jobs fill a queue, 02 waits. Details: `src/transcribe.md`.

**Known faults (2026-11-27):**
- Jobs can fail with `parallel_for failed: cudaErrorInvalidDevice: invalid device ordinal` while `/health` still says `ready`: 8199 failed every job from 12:32 to 14:20, and 8201 failed 3 of 8 jobs at 14:32.
- The two give almost the same text: on 12 test chunks, 7 were identical and 5 differed by a period or one word (8201 `Diqqat bering`, 8199 `Diqqat bering.`).
- (`scripts/wait_for_asr.sh`, which waited until one of them worked, was removed on 2026-12-02; a copy is in `backups/2026-12-02_removed_scripts/ on the Mac`.)
