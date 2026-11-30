# Step 02: Cut into chunks and transcribe

Notebook: `pipeline/02_chunk_transcribe.ipynb` · environment: `.venv-denoise` · time: 2.7 min for the 2 recordings (mostly waiting for the ASR server)

## In one sentence
Using the timeline from 01, it cuts every podcast into short pieces where one person talks (**chunks**, at most
29.5 s), and sends each chunk to the speech-recognition server to get its exact text.

## Why we need it
A TTS model learns from short examples (a few seconds to ~30 s), each with one speaker and its text. A 2-hour
podcast is neither short nor single-speaker, and it has no text. This step makes the first version of the
examples.

**Why "transcribe every chunk on its own"?** The text must match the audio of *that* file exactly. If we
transcribed the whole podcast and then cut the text by time, words near the cuts would land in the wrong
chunk. Transcribing each chunk separately means: what Whisper hears in this file = its text.

## In and out
- **In:** the 48 kHz wavs and the Nemotron timeline (`outputs/diarization/<podcast>/nemotron/<podcast>.rttm`).
- **Work files:** `outputs/chunks/<podcast>/`: `turns.json`, `short/`, `short_text.json`, `wavs/`,
  `chunks.json`, `text.json`.
- **Out:** `dataset/chunks/*.wav` (48 kHz) and `dataset/metadata.json`.

## How it works, step by step

### Step 1: Turns
A **turn** is a stretch where one person talks, from when they start to when someone else starts.
- The timeline is turned into a grid of 10 ms boxes. Each box says: silence, speaker X, or "overlap" (two at once).
- Boxes of the same speaker that follow each other become one turn, including the short pauses between their words.
- A pause longer than **3 s** ends a turn. Only **0.5 s** of it is kept on each side; the rest (silence,
  music between topics) is thrown away.
- Two turns are cut apart at the **quietest 10 ms** of the gap between them, so no word is cut in half.

### Step 2: Transcribe the short turns
Turns shorter than 1 s are sent to the ASR server first, just to count their words.

### Step 3: Omit, merge, split
- **Omitted:** short turns with fewer than 3 words, like "ha", "mm", "xo'p". These are the *other* person
  saying "yes, I'm listening". They are not useful examples.
- **Merged:** when such an interruption cuts a speaker in two (A talks, B says "ha", A goes on), B's "ha" is cut
  out and A's two parts become **one** chunk, joined with a 20 ms crossfade (the end of one part fades out
  while the next fades in, so there is no click). A's sentence usually continues across the "ha".
- **Split:** a chunk longer than 29.5 s is cut at its **longest pauses**, into as few pieces as possible.
  Why 29.5 s? Whisper listens to 30 s at a time; a longer chunk would be split by Whisper itself.

### Step 4: Transcribe every chunk
Every chunk is sent to the ASR server (fine-tuned Whisper for Uzbek). The server has a job queue: we send a
file, get a job id, ask every second whether it is done, then read the text. 8 chunks are in flight at once.
- Two servers are known: port **8201** first, **8199** as a backup. A job that fails is sent again (3 times per
  server), then to the next server.
- A short turn that stayed a chunk on its own already has its text from step 2: it is reused, not sent again.

### Step 5: Build the dataset
- **Omitted:** chunks with an empty text (no speech heard), and **Whisper loops**: Whisper sometimes gets stuck
  and writes the same word again and again ("shu shu shu shu"). More than 3 repeats in a row = a loop.
- A small text fix: `bo 'ladi` → `bo'ladi` (the ASR sometimes puts a space before the apostrophe).
- The chunks are copied to `dataset/chunks/` with the podcast number in front (`001_0000_speaker_0.wav`).
  They are **not resampled**: the input is 48 kHz and so is the output.

## The code, explained
The code is copied from the notebook. Where a snippet is shortened, `...` marks the lines left out.

### From timeline to a grid of 10 ms boxes
```python
RES = 100                    # grid: frames per second (10 ms)
SILENCE, OVERLAP = -1, -2    # frame labels; 0, 1, 2, ... = index of the one speaker talking

def frame_labels(segments, n):
    speakers = sorted({spk for *_, spk in segments})
    active = np.zeros((len(speakers), n), dtype=bool)
    for s, e, spk in segments:
        active[speakers.index(spk), max(0, round(s * RES)):min(n, round(e * RES))] = True
    count = active.sum(axis=0)
    labels = np.full(n, SILENCE, dtype=np.int16)
    labels[count > 1] = OVERLAP
    if speakers:
        one = count == 1
        labels[one] = active[:, one].argmax(axis=0)
    return speakers, labels
```
- `active` is a table: one row per speaker, one column per 10 ms. A segment "speaker_1 from 12.34 s to
  15.55 s" sets row speaker_1, columns 1234 to 1555, to `True`.
- `count` = how many people talk in each column.
- `labels` = one number per column: −1 silence, −2 overlap, or the index of the one speaker. Every later decision
  works on this simple list.

### Cutting at the quietest moment
```python
def quietest(power, lo, hi):
    """Time (s) of the quietest moment between lo and hi."""
    a, b = max(0, math.ceil(lo * RES)), min(len(power), math.floor(hi * RES) + 1)
    if b <= a:
        return (lo + hi) / 2
    p = power[a:b]
    near = np.flatnonzero(p <= p.min() * 10 ** 0.1 + 1e-12)
    best = near[np.argmin(np.abs(near - ((lo + hi) / 2 * RES - a)))]
    return float(min(max((a + best + 0.5) / RES, lo), hi))
```
- `power` is how loud the audio is in every 10 ms box (measured on the real audio, not on the timeline).
- `near`: all the boxes within 1 dB of the quietest one (`10 ** 0.1` is 1 dB in power).
- Of those, it takes the one **nearest the middle** of the gap. So in a silent pause, the cut lands in the
  middle of the pause, not right after the last word.

### Omit and merge
```python
def merge_groups(turns, omitted):
    groups, last = [], None
    for i, t in enumerate(turns):
        if i in omitted:
            continue
        if (last is not None and i > last + 1 and turns[last]["speaker"] == t["speaker"]
                and all(turns[k]["end"] == turns[k + 1]["start"] for k in range(last, i))):
            groups[-1][1].append((t["start"], t["end"]))
        else:
            groups.append([t["speaker"], [(t["start"], t["end"])]])
        last = i
    return groups
```
Read it as: go through the turns in order and skip the omitted ones. If this turn has the **same speaker** as
the last kept turn, and only omitted turns were between them (`i > last + 1`), and they touch in time (no long
pause), add this turn as another **part** of the same group. Otherwise start a new group. A group with two parts
becomes one chunk made of two pieces of audio.

### Sending a chunk to the ASR server, with retries
```python
API = ["http://192.168.1.71:8201", "http://192.168.1.71:8199"]
TRIES = 3

def transcribe(path):
    errors = []
    for url in servers:                     # the servers of API that answered /health with "ready"
        for _ in range(TRIES):
            try:
                text = " ".join(extract_text(wait(url, submit(url, path))).split())
                ...
                return text
            except Exception as e:
                errors.append(f"{url}: {type(e).__name__}: {e}")
    raise RuntimeError(...)
```
- `submit` uploads the wav and gets a job id; `wait` asks the server every second until the job is
  `completed` or `failed`; `extract_text` takes the text out of the answer.
- Two loops: for each server, try up to 3 times. The first success returns the text. If everything fails, the
  chunk is reported as failed and the cell can be run again to retry only the failed ones.
- `" ".join(text.split())` turns any run of spaces or newlines into one space.

### Finding Whisper loops
```python
def is_loop(text):
    if re.search(rf"([^\W\d_]{{1,2}}[{APOSTROPHES}-]?)\1{{5,}}", text, re.IGNORECASE):
        return True                             # one sound repeated into a long run: "O'o'o'o'o'o'o'"
    words = [w.strip(".,!?…:;\"«»“”()[]-").lower() for w in text.split()]
    words = [w for w in words if w]
    for n in range(1, 5):                       # phrases of 1 to 4 words
        for i in range(len(words) - n * (MAX_REPEATS + 1) + 1):
            unit = words[i:i + n]
            if all(words[i + r * n:i + (r + 1) * n] == unit for r in range(1, MAX_REPEATS + 1)):
                return True
    return False
```
The first check (a regular expression) catches one or two letters repeated 6 or more times, like
"O'o'o'o'o'o'o'". Then, for every phrase length (1 to 4 words) and every position, it checks whether the same phrase comes again
`MAX_REPEATS` (3) more times right after it. "shu shu shu shu" = the 1-word phrase "shu" 4 times → a loop.

### Never resampling
```python
OUT_SR = P.SAMPLE_RATE  # 48 kHz, the rate of the input: chunks are copied, never resampled
x, sr = sf.read(src, dtype="float32", always_2d=True)
assert sr == OUT_SR, f"{src}: {sr} Hz, the input must be {OUT_SR} Hz (nothing is resampled)"
```
`assert` stops the program if the condition is false. Here it guarantees that a chunk is never secretly
converted to another sample rate.

## Settings you can change
| Setting | Now | What it does |
|---|---|---|
| `MAX_PAUSE_SEC` | 3.0 | A longer pause ends a turn. |
| `EDGE_SEC` | 0.5 | Silence kept on each side of a long pause. |
| `SHORT_SEC` | 1.0 | Turns shorter than this are checked for being an interjection. |
| `MIN_WORDS` | 3 | A short turn with fewer words is omitted ("ha", "mm"). 2 = keep two-word answers. |
| `MAX_CHUNK_SEC` | 29.5 | Longest chunk. |
| `JOIN_FADE_SEC` | 0.02 | Crossfade where an interruption was cut out. |
| `API`, `TRIES` | 8201, 8199; 3 | ASR servers and retries. |
| `MAX_REPEATS` | 3 | More repeats in a row = Whisper loop. |

## How to check its work
- The notebook prints, per podcast: turns, omitted, chunks, minutes, median and longest chunk.
- Its last cell plays 5 random chunks with their text: listen and read along.

## Numbers from your dataset (the 2 recordings)

| | The talk | The drama |
|---|---|---|
| turns | 1 (one person talking the whole time) | 408 |
| short interjections omitted | — | 34 |
| chunks | 88 (median 29.5 s: one long monologue, cut at pauses) | 367 (median 3.7 s: short lines) |
| chunks joined across an interruption | — | 13 |

- **Transcription:** 36 short turns and 452 chunks were sent to the ASR server; all were done by 8201, with
  0 failures. 3 chunks reused their text from step 2.
- **Omitted at the end:** 15 empty transcripts and 4 Whisper loops.
- **Result: 436 chunks, 80.6 min**, from 110.8 min of raw audio. Almost all of the 30 min removed is from the
  drama: music, effects and silence between lines.
