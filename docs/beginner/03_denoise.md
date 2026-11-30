# Step 03: Denoise, removing music and noise

Notebook: `pipeline/03_denoise.ipynb` · environment: `.venv-denoise` · time: 3.6 min for the 2 recordings

## In one sentence
It finds the chunks that have music or noise behind the voice, and cleans only those with a denoising model;
clean chunks are left exactly as they are.

## Why we need it
Some podcasts have background music, a hum, room echo or street noise. A TTS model trained on that would
learn to *produce* that noise. But cleaning has a cost too: a denoiser can slightly damage a voice. So we clean
**only** the chunks that need it.

Think of it like washing clothes: you wash the dirty ones, not the whole wardrobe, because washing also wears
the fabric a little.

## In and out
- **In:** `dataset/` from 02 (it is never changed).
- **Work files:** `outputs/denoise/scores.json` (measurements), `flagged.json` (categories),
  `samples/index.html` (before/after to listen to).
- **Out:** `dataset_clean/`: same chunks, the noisy and music ones replaced by cleaned versions.

## How it works, step by step

### 1. Scan: measure every chunk
Every chunk gets two numbers:
- **music:** how sure the **AST** model is that there is music, from 0 to 1, taken from the chunk's most
  musical 10 seconds. AST knows 527 kinds of sounds (music, laughter, dog, car...); we read only "Music".
- **background (dB):** how loud the steady background is *in the pauses between words*, compared with the
  speech. To find the pauses, the denoiser DeepFilterNet3 cleans a copy; where its clean copy is almost silent
  (30 dB below the speech), that's a pause. Then the background is measured in the **original** at those
  moments.
  - A clean studio podcast: about −50 dB or lower (the background is very quiet).
  - A noisy one: about −30 dB.

### 2. Find: put every chunk in a category
- music ≥ 0.2 → **music**;
- otherwise background ≥ −35 dB → **noisy**;
- everything else → **clean**.
- A chunk with almost no pauses (under 0.3 s) gets its speaker's typical background instead (same microphone,
  same room).

### 3. Samples: before/after to listen to
6 music and 6 noisy chunks, from mild to strong, each saved as the original, DeepFilterNet3 and MossFormer2
versions, with spectrograms (pictures of the sound: time left-right, pitch bottom-top, loudness as color).
Open `outputs/denoise/samples/index.html`.

### 4. Denoise
- **music** chunks → **MossFormer2_SE_48K** (from Alibaba's ClearerVoice-Studio): good at pulling a voice out
  of music;
- **noisy** chunks → **DeepFilterNet3**: fast and good at steady noise (hum, hiss, room);
- **clean** chunks → not touched. They are **hard links**: the same file appears in two folders but is stored
  on the disk only once, so it takes no extra space.

Both models work at **48 kHz themselves**, so nothing is resampled. (Before 2026-11-27 the music model was
MossFormerGAN, which only works at 16 kHz: every music chunk went 48 → 16 → 48 kHz and lost its high sounds.)

**Safety check:** a chunk where the model removed *more* energy than it kept is left out. That happens when
there was almost no speech (a lone "hm", or only music): the model "cleans away" everything.

## The code, explained
The code is copied from the notebook. Where a snippet is shortened, `...` marks the lines left out.

### Music probability
```python
def music_prob(x48, n=160000):
    """AudioSet "Music" probability of the chunk's most musical 10 s window."""
    x = AF.resample(torch.from_numpy(x48), SR, 16000).numpy()
    starts = [0] if len(x) <= n else [*range(0, len(x) - n, n), len(x) - n]
    feats = ast_fe([x[s:s + n] for s in starts], sampling_rate=16000, return_tensors="pt")["input_values"]
    with torch.inference_mode():
        return float(torch.sigmoid(ast(feats.to(dev)).logits[:, MUSIC]).max())
```
- AST was trained on 16 kHz audio, so it gets a **16 kHz copy** (`AF.resample`). This copy is only for
  measuring; the stored chunk stays 48 kHz.
- `n=160000` = 10 s at 16 kHz. A long chunk is cut into 10 s windows (`starts`).
- `ast(...)` gives a score for each of the 527 sound classes; `sigmoid` turns a score into a probability
  (0 to 1); `[:, MUSIC]` takes the "Music" one; `.max()` takes the most musical window.

### Background noise in the pauses
```python
def pause_frames(d):
    """Frames where DeepFilterNet3's output d is PAUSE_GAP_DB below its speech level (its loud frames)."""
    dd = frame_db(d)
    return dd < np.percentile(dd, 90) - PAUSE_GAP_DB

def background(v, pause):
    """Steady background of v in the pause frames (their quiet end), dB relative to v's speech level."""
    vd = frame_db(v)
    return round(float(np.percentile(vd[pause], 20) - np.percentile(vd, 90)), 1) if pause.any() else None
```
- `frame_db` = loudness of every 20 ms of audio, in dB.
- "Speech level" = the 90th percentile of loudness (a loud-ish frame, typical of speech).
- `pause_frames`: frames of the **cleaned** copy (`d`) that are 30 dB quieter than its speech. In a clean copy,
  those are real pauses.
- `background`: in the **original** (`v`), at those pause frames, take the 20th percentile (the quiet end, so a
  laugh or a breath in a pause doesn't count) and subtract the speech level. Result: e.g. −42 dB.

### Running a model
```python
def mossformer2(x):
    """MossFormer2_SE_48K on a 48 kHz chunk, as ClearVoice runs it (chunks over 20 s: 4 s windows, 3 s apart)."""
    with torch.no_grad():
        y = np.asarray(decode_one_audio(mf2.model, mf2.device, x[None, :], mf2.args), dtype=np.float32).reshape(-1)
    ...
    return np.pad(y, (0, max(0, len(x) - len(y))))[:len(x)]

def run_model(name, x):
    """48 kHz chunk -> denoised 48 kHz chunk. Both models work at 48 kHz: nothing is resampled."""
    return dfn3(x) if name == "dfn3" else mossformer2(x)
```
- `torch.no_grad()` tells PyTorch "we are only using the model, not training it": faster, less memory.
- `x[None, :]` adds a "batch" dimension (models expect a list of inputs, here a list of one).
- The last line makes the output exactly as long as the input (pad with zeros or cut), so the chunk's length
  never changes.

### Did the model remove too much?
```python
def removed_db(x, v):
    """Energy the model took out of x, relative to what it kept: above 0 = it removed more than it kept."""
    return round(float(10 * np.log10(max(((x - v) ** 2).sum(), 1e-12) / max((v ** 2).sum(), 1e-12))), 1)
```
- `x - v` = what the model removed; `v` = what it kept. `(... ** 2).sum()` = energy.
- `10 * log10(removed / kept)` in dB: −10 dB = it removed a tenth of what it kept (normal); above 0 = it removed
  more than it kept → the chunk is left out (`MAX_REMOVED_DB = 0.0`).

### Clean chunks take no space
```python
if not model:
    try:
        os.link(src, dst)                 # unchanged chunk: a hard link, no extra disk space
    except OSError:
        shutil.copy2(src, dst)
```
`os.link` creates a hard link; if the disk doesn't allow it, it falls back to a normal copy.

## Settings you can change
| Setting | Now | What it does |
|---|---|---|
| `MUSIC_MIN` | 0.2 | Music probability that makes a chunk "music". Lower = more chunks cleaned. |
| `NOISY_DB` | −35 | Background level that makes a chunk "noisy". −40 = stricter (more chunks cleaned). |
| `USE` | music → `mossformer2`, noisy → `dfn3` | Which model for which category; `None` = keep the original. |
| `MAX_REMOVED_DB` | 0.0 | Leave out chunks where the model removed more than it kept. |
| `N_SAMPLES` | 6 | Before/after samples per category. |

## How to check its work
Open `outputs/denoise/samples/index.html` and listen to before / dfn3 / mossformer2. Look at the
spectrograms: noise is a grey haze between the bright speech lines; after cleaning the haze should be gone and
the speech lines should stay.

## Numbers from your dataset (the 2 recordings)
- **Categories:**
  - **126 clean** (48 min): almost all of the talk;
  - **111 noisy** (11 min);
  - **199 music** (22 min): the drama has a music bed under many lines.
- **Denoised:** 182 chunks with MossFormer2 and 109 with DeepFilterNet3; the 126 clean chunks were kept as
  they were.
- **Left out** because the model removed more than it kept: **19 chunks**.
- **Result:** 417 chunks, 79.7 min. Time: 3.6 minutes.
