# Step 04: Remove chunks without speech

Notebook: `pipeline/04_remove_non_speech.ipynb` · environment: `.venv-denoise` · time: 10 seconds for the 2 recordings

## In one sentence
A small model (Silero VAD) checks every chunk for actual human speech, and chunks with (almost) none are moved
out of the dataset.

## Why we need it
Sometimes a chunk has a text but almost no speech: a lone "Hm." with 1 second of silence around it, or a
music jingle where Whisper "heard" a word. Such a chunk teaches the model that the text "Hm." sounds like
silence. It is safer to remove it.

**VAD** means *Voice Activity Detection*: "is someone speaking right now, yes or no?" It's the same kind of
detector your phone uses to know when you stopped talking to the voice assistant.

## In and out
- **In and out:** `dataset_clean/` from 03. This step works **in place**: removed wavs move to
  `dataset_clean/no_speech/`, and `metadata.json` is written again without them.
- **Nothing is deleted:** the full list from before is kept in `dataset_clean/metadata.all.json`, so the step
  can be undone.
- **Work file:** `outputs/speech_check/dataset_clean_scores.json`.

## How it works, step by step
1. **Score:** Silero looks at every chunk in pieces of 32 ms and gives each piece a speech probability (0 to 1).
   A piece with probability ≥ 0.5 counts as speech. The chunk's **speech time** = the number of such pieces × 32 ms.
2. **Verdict:** each chunk gets one label:
   - **no speech:** less than 0.3 s of speech in total → removed;
   - **mostly not speech:** speech on less than 20% of the chunk → removed;
   - **text longer than speech:** more than 25 letters per second of speech. Nobody speaks that fast, so part of
     the text is probably not in the audio (a Whisper mistake). These are **only listed**, not removed, unless
     you set `REMOVE_TEXT_MISMATCH = True`;
   - **ok:** everything else.
3. **Remove:** the wavs of removed chunks move to `no_speech/`.

## The code, explained
The code is copied from the notebook. Where a snippet is shortened, `...` marks the lines left out.

### Scoring one chunk
```python
FRAME_SEC = 512 / 16000   # Silero looks at 32 ms frames of 16 kHz audio
local = threading.local()   # one Silero model per thread: the model keeps state between frames

def score(c):
    try:
        if not hasattr(local, "model"):
            local.model = load_silero_vad()
        x, sr = sf.read(wav_path(c), dtype="float32")
        x = AF.resample(torch.from_numpy(x), sr, 16000)
        with torch.no_grad():
            p = local.model.audio_forward(x[None], 16000)[0].numpy()
        return c["file"], dict(duration=c["duration"], threshold=THRESHOLD,
                               speech=round(float((p >= THRESHOLD).sum() * FRAME_SEC), 2),
                               max_prob=round(float(p.max()), 3)), None
    except Exception as e:
        return c["file"], None, repr(e)
```
- 4 chunks are scored at the same time (4 **threads**). Each thread loads its own copy of Silero
  (`threading.local()`), because the model remembers what it heard in the previous frame and two chunks must
  not mix.
- The chunk is read, a 16 kHz copy is made for Silero (Silero only works at 16 kHz; the file stays 48 kHz).
- `p` = one speech probability per 32 ms. `(p >= THRESHOLD).sum()` = how many frames are speech;
  `× FRAME_SEC` = seconds of speech.
- If anything goes wrong with one chunk, it returns the error instead of crashing the whole run.

### The verdict
```python
if s["speech"] < MIN_SPEECH_SEC:
    verdict[c["file"]] = "no speech"
elif s["speech"] / c["duration"] < MIN_SPEECH_RATIO:
    verdict[c["file"]] = "mostly not speech"
elif n_chars(c["text"]) / s["speech"] > MAX_CHARS_PER_SEC:
    verdict[c["file"]] = "text longer than speech"
else:
    verdict[c["file"]] = "ok"
```
The checks go in order; the first one that matches decides. `n_chars` counts only letters and digits (no
spaces or punctuation).

## Settings you can change
| Setting | Now | What it does |
|---|---|---|
| `THRESHOLD` | 0.5 | Speech probability for a 32 ms frame to count as speech. Changing it = a new scan. |
| `MIN_SPEECH_SEC` | 0.3 | Less speech than this = "no speech". |
| `MIN_SPEECH_RATIO` | 0.2 | Speech on less than this share of the chunk = "mostly not speech". |
| `MAX_CHARS_PER_SEC` | 25 | More letters per second of speech = "text longer than speech". |
| `REMOVE_TEXT_MISMATCH` | `False` | `True` = remove those too. |

To undo everything: set `MIN_SPEECH_SEC = MIN_SPEECH_RATIO = 0` and run steps 2–3 of the notebook again.

## How to check its work
The notebook prints the worst chunks of each verdict with their text, and a cell plays a few of them. Examples
from your dataset: `Xo'p` (1.1 s, only 0.3 s of speech), `Ha, yaxshi.` (3.7 s, only 0.7 s of speech).

## Numbers from your dataset (the 2 recordings)
- **2 no speech + 3 mostly not speech = 5 chunks removed** (0.4 min), all from the drama.
- 1 chunk listed as "text longer than speech" (kept; 06 checks text against audio more precisely).
- Result: 412 chunks, 79.4 min. Time: 10 seconds.
