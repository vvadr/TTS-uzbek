# How to run it, and the helper scripts explained

## The whole process, from a YouTube link to the dataset

```bash
# 1. On the Mac: download the audio at 48 kHz (Docker Desktop must be running)
cd ~/Documents/IT/projects/stt_data_collection && make pot-up
.venv/bin/python ~/Documents/IT/projects/tts/scripts/download_48k.py --opus-only ~/Downloads/opus48k \
    'https://youtu.be/XXXXXXXXXXX' 'https://youtu.be/YYYYYYYYYYY'

# 2. Copy the downloads to the Spark and decode them to wav (48 kHz, mono)
rsync -av ~/Downloads/opus48k/*.webm intern@192.168.1.88:projects/tts/data/source_opus/
ssh intern@192.168.1.88
cd ~/projects/tts
for f in data/source_opus/*.webm; do n=$(basename "$f" .webm); [ -e "data/raw_audios/$n.wav" ] || \
  ffmpeg -v error -i "$f" -ac 1 -c:a pcm_s16le "data/raw_audios/$n.wav"; done

# 3. Choose the run folder: edit RUN and AUDIOS in pipeline/pipeline_paths.py

# 4. Run all steps inside tmux, so it keeps running when you close the terminal
tmux new -s pipeline
scripts/run_pipeline.sh                 # 01 to 06; or e.g. scripts/run_pipeline.sh 05 06
# leave tmux: Ctrl-b, then d.   Come back: tmux attach -t pipeline.   Never press Ctrl-C there.

# 5. Watch the progress
tail -3 runs/<RUN>/logs/pipeline.log    # "done: ..." = finished; "FAILED: ..." = stopped there
```

**If a step fails:** read its log (`runs/<RUN>/logs/05.log`, for example), fix the problem, then start again
from that step: `scripts/run_pipeline.sh 05 06`. The finished steps don't run again, and the failed step
continues from its cache.

**If the machine crashes:** the same. On 2026-11-28 the Spark crashed during 06; running `scripts/run_pipeline.sh 06`
again continued from the cached `text.json` and finished in 4 minutes.

**Don't save a pipeline notebook in VS Code while the run is writing it:** the run writes each notebook's output
into it, and a save from VS Code could put an older copy back.

---

## `pipeline/pipeline_paths.py`: where every step reads and writes

```python
RUN = "test"
AUDIOS = [
    "neyrobiologiya_va_qaysi_kunlik_WqD84GbTcBM.wav",
    "shaytanat_qism_milliy_serial_AsthRnnwvD4.wav",
]
DIARIZATION = "nemotron"
SAMPLE_RATE = 48000

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "pyproject.toml").exists())
BASE = ROOT if RUN is None else ROOT / "runs" / RUN
OUTPUTS = BASE / "outputs"
DATASET = BASE / "dataset"                      # 02 -> 03
DATASET_CLEAN = BASE / "dataset_clean"          # 03 -> 04 (in place) -> 05
DATASET_NOFILLERS = BASE / "dataset_nofillers"  # 05 step 4
DATASET_FINAL = BASE / "dataset_final"          # 05 step 5: sentence chunks
DATASET_TRAIN = BASE / "dataset_train"          # 06: the training set
```
- `ROOT` = the project folder. The code goes up from this file's folder until it finds `pyproject.toml`.
- `BASE` = where this run lives: `runs/test/`. Every notebook builds its folders from `BASE`, so changing
  `RUN` moves **everything** of a run at once. A test (`RUN = "test"`) can never overwrite the real dataset.
- `AUDIOS`: the list of wavs of `data/raw_audios/` this run takes (now the 2 recordings); `None` = all of them.
- `DIARIZATION`: which diarization system 02 cuts by.

It also has the 48 kHz check that 01 and 02 run first:
```python
def check_sample_rate(wavs):
    """Stops when an input wav is not SAMPLE_RATE: the pipeline never resamples, so it would not be real 48 kHz."""
    import soundfile as sf
    bad = [f"{p.name} ({sf.info(str(p)).samplerate} Hz)" for p in wavs if sf.info(str(p)).samplerate != SAMPLE_RATE]
    if bad:
        raise ValueError(f"{len(bad)} of {len(wavs)} input wavs are not {SAMPLE_RATE} Hz, and the pipeline does not "
                         f"resample: download them again at {SAMPLE_RATE} Hz. " + "; ".join(bad))
    print(f"all {len(wavs)} input wavs are {SAMPLE_RATE} Hz")
```
`sf.info` reads only the file's header (fast). Any file that isn't 48 kHz goes into `bad`, and `raise` stops
the notebook with their names.

---

## `scripts/download_48k.py`: YouTube → 48 kHz audio

```python
opts = build_ydl_opts(str(out / "%(id)s.%(ext)s"), str(out / "archive.txt"), load_config("config.yaml"))
for key in ("postprocessors", "postprocessor_args", "download_archive"):
    opts.pop(key, None)                    # no conversion to 24 kHz, no shared archive
opts["format"] = "251"                     # Opus at 48 kHz
opts["cookiefile"] = str(Path(".venv/youtube_cookies.txt").resolve())
...
with yt_dlp.YoutubeDL(opts) as ydl:
    info = ydl.extract_info(f"https://www.youtube.com/watch?v={vid}", download=True)
assert info.get("asr") == 48000, f"{info.get('asr')} Hz"
```
- It reuses the download settings of your other project `stt_data_collection` (`build_ydl_opts`): the token
  server that YouTube requires, the cookies, the JavaScript runtime.
- But it **removes** that project's conversion step, which turns everything into 24 kHz (that project needs
  24 kHz for itself; we don't touch its config).
- `format = "251"` asks YouTube for its Opus audio stream, which is 48 kHz.
- `asr` is the "audio sample rate" YouTube reports; the script refuses anything that isn't 48 kHz.
- With `--opus-only` it keeps the small `.webm` file and you decode it on the Spark (step 2 above); without it,
  it decodes to wav right away with `ffmpeg -ac 1` (mono, no `-ar`, so no resampling).
- One failed video doesn't stop the others; the end prints `done: N downloaded, M failed: <ids>`.

---

## `scripts/run_pipeline.sh`: run the steps one after another

```bash
kernel() {   # NeMo needs Python 3.12 (.venv-nemo); the denoise models need numpy < 2 (.venv-denoise)
  case "$1" in
    01|06) echo .venv-nemo ;;
    *) echo .venv-denoise ;;
  esac
}

steps=("$@")
[ ${#steps[@]} -eq 0 ] && steps=(01 02 03 04 05 06)
...
for s in "${steps[@]}"; do
  nb=$(ls pipeline/"$s"_*.ipynb)
  k=$(kernel "$s")
  echo "[$(date '+%F %T')] $nb  ($k)  log: $base/logs/$s.log"
  if ! "$k/bin/python" scripts/run_notebook.py --save "$nb" > "$base/logs/$s.log" 2>&1; then
    echo "[$(date '+%F %T')] FAILED: $nb, see $base/logs/$s.log"
    exit 1
  fi
done
echo "[$(date '+%F %T')] done: ${steps[*]}"
```
- `kernel` picks the Python environment for a step: 01 and 06 → `.venv-nemo`, the others → `.venv-denoise`.
- With no arguments it runs 01 to 06; with arguments (`05 06`) only those.
- For each step: find the notebook file, run it with `run_notebook.py`, and write everything it prints into
  `logs/<step>.log`.
- `if ! ...; then ... exit 1`: if a step fails, print `FAILED` and **stop**. The next steps would only work on
  broken input.

---

## `scripts/run_notebook.py`: run a notebook without opening Jupyter

```python
book = json.load(open(nb, encoding="utf-8"))
where = [k for k, c in enumerate(book["cells"]) if c["cell_type"] == "code"]
cells = ["".join(book["cells"][k]["source"]) for k in where]
...
g = {"__name__": "__main__"}
for i, src in enumerate(cells, 1):
    stamp(f"cell {i}/{len(cells)}: {first[:80]}")
    tee = Tee(sys.stdout)
    real, sys.stdout = sys.stdout, tee
    try:
        exec(compile(src, f"{nb.name} cell {i}", "exec"), g)
    ...
    if args.save:
        save(i - 1, tee.buf.getvalue(), i)
```
- A notebook file (`.ipynb`) is just JSON: a list of cells, each with its text. The script reads it and takes
  the code cells.
- It runs them one by one with `exec`, all in the same dictionary `g`, so a variable made in cell 2 is
  there in cell 5, exactly like in Jupyter.
- `Tee` is a small helper that prints to the terminal **and** keeps a copy.
- With `--save`, after every cell that copy is written into the notebook as the cell's output, so when you open
  the notebook later you see what the run printed.
- `--set NAME=VALUE` changes one setting of the config cell for this run only, without editing the notebook:
  `run_notebook.py --set 'ONLY=["030"]' pipeline/02_chunk_transcribe.ipynb`.

---

## `scripts/wait_for_asr.sh`: wait until the ASR server works again

If the ASR servers are down, start the pipeline with:
```bash
scripts/wait_for_asr.sh <a short wav> && scripts/run_pipeline.sh 02 03 04 05 06
```
Every 5 minutes it sends the short wav to each server (8201, then 8199). As soon as one finishes the job, it
exits successfully, and `&&` starts the pipeline. `&&` means "run the next command only if this one succeeded".

---

## `pipeline/00_video_to_wav.ipynb`: if your source is a video file

```python
subprocess.run(["ffmpeg", "-loglevel", "error", "-i", str(video), "-vn", "-ac", "1", "-c:a", "pcm_s16le", str(wav)], check=True)
sr = sf.info(str(wav)).samplerate
print("saved:", wav.name, f"{sr} Hz" + ("" if sr == 48000 else "  <- NOT 48 kHz: 01 and 02 will stop on it"))
```
**ffmpeg** is a command-line tool that converts any audio or video format.
- `-vn`: no video;
- `-ac 1`: mono;
- `-c:a pcm_s16le`: 16-bit wav.

There is no `-ar`, so the sample rate stays what the video has. If it isn't 48 kHz, the notebook tells you,
because 01 and 02 will refuse it.
