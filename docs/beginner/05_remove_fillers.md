# Step 05: Remove fillers, then cut at sentence ends

Notebook: `pipeline/05_remove_fillers.ipynb` · environment: `.venv-denoise` · time: 9 min for the 2 recordings
(the longest step)

## In one sentence
It finds every "eee", "mmm", laugh, cough and stray sound in every chunk and cuts it out of the audio (and out
of the text, if it was written there); then it re-cuts the chunks so that each one starts and ends at the
boundaries of whole sentences.

## Why we need it
People don't speak like a book. They say "eee...", "mmm", laugh, cough, sigh. A TTS model trained on that
would add random "eee"s and laughs to the sentences it reads. We want clean, fluent speech.

And 02 had to cut long speech every 29.5 s, often **in the middle of a sentence**. A TTS model learns the
melody of a sentence (how the voice goes down at a full stop, up at a question). Half sentences teach it the
wrong melody.

## In and out
- **In:** `dataset_clean/` (after 03 and 04), not changed.
- **Work files:** `outputs/fillers/`:
  - `analysis.json`: what was found in every chunk;
  - `report.json`;
  - `review/index.html`: before/after to listen to;
  - `dropped/<reason>/`;
  - `words.json`: word times for step 5;
  - `sentences/index.html`.
- **Out:**
  - `dataset_nofillers/`: the chunks with fillers cut (steps 1–4);
  - `dataset_final/`: the sentence chunks (step 5), the input of 06.

## The key idea: forced alignment
To cut out an "eee" without cutting a word, we must know **exactly when each word is said**.

**MMS** (Meta's Massively Multilingual Speech model, with its Uzbek adapter) listens to the audio and, every
20 ms, gives a probability for every letter: "now it's probably `a`, maybe `o`...". We already know the text.
**Forced alignment** finds the best way to place the letters of the text on that timeline, in order. Result:
every word gets a start and an end time.

It's like karaoke: the lyrics are known; alignment is what makes each word light up at the right moment.

Everything that is **sound** but not covered by any word is a candidate for cutting: that's where the "eee", the
laugh or the cough is.

## How it works, step by step

### 1. Analyse (cached in `analysis.json`, so it can resume)
For every chunk:
- **align** the text to the audio (MMS) → word times;
- **written fillers:** filler words that Whisper *did* write (`hm`, `mhm`, `a-a`, `ee`, `mmm`, `aha`...): their
  piece of audio is between the neighbouring words;
- **unwritten sounds:** stretches of sound (or of a vocal burst) that no word covers, at least 0.2 s long.
  For each one it measures:
  - the **Vocal Burst Locator**'s probability (a model that hears laughs, coughs, sighs, sneezes, even quiet ones);
  - **AST**'s probability of laughter, cough, breathing;
  - what **MMS hears** there by itself (without the text): letters? "eee"? nothing?
  - **pitch steadiness (pYIN):** an "eeee" or "mmmm" is one steady tone; speech moves up and down.

### 2. Decide: what kind of sound is it?
Each unwritten sound gets a type (see the code below):

| Type | What it is | Cut? |
|---|---|---|
| `burst` / `laugh` / `cough` | a vocal burst, named by AST when possible | yes |
| `filler` | "eee", "mmm", a long steady vowel | yes |
| `speech` | real words that the text doesn't have (often the other person's "ha") | yes |
| `other` | voiced sound without words | yes |
| `breath` | a breath | **no**: breathing is natural in speech |
| `word_edge` | a short bit touching a word: most likely the end of that word | **no** |

Then each chunk is:
- **dropped:**
  - only fillers in the text (`filler_only`);
  - the text can't be aligned (`align_failed`);
  - 0.5 s or more of untranscribed speech (`untranscribed_speech`): the text is missing words, so text and
    audio don't match;
  - shorter than 1 s after cutting;
- **edited:** sounds cut out of the audio, and written fillers also removed from the text;
- **kept** as it is.

**How a cut sounds:** if you just glue the audio before and after an "eee", the words crash into each other.
So a cut inside a chunk is replaced by a short pause: 40% of the cut's length, between 0.10 and 0.35 s, filled
with the chunk's **own room tone** (its quietest background), not digital silence, so it sounds natural.

### 3. Review: `outputs/fillers/review/index.html`
Before/after players for examples of each type, and the detected sound by itself.

### 4. Build `dataset_nofillers/`
Unchanged chunks are hard links (no extra space); edited ones are new wavs. The metadata keeps what was cut.

### 5. Sentence chunks → `dataset_final/`
1. **Align again** the final audio and text (cached in `words.json`), to get exact pauses between words.
2. **Join:** chunks of the same speaker that follow each other directly in the podcast (one starts where the
   other ended) and were denoised the same way are joined into one long piece.
3. **Cut at sentence ends:** wherever a sentence ends (`.` `!` `?` `…`) and is followed by a pause of at least
   **0.5 s**, the piece is cut. Never inside a sentence.
4. **Too long** (over 30 s): cut at the sentence end with the longest pause (at least 0.15 s). If there is no
   such sentence end (very long speech without a stop), the old cuts from 02 are kept.
5. **Too short** (under 1 s): joined to its neighbour, or left out.
6. **Edges:** at most 0.2 s of silence before the first word and after the last word.

## The code, explained
The code is copied from the notebook. Where a snippet is shortened, `...` marks the lines left out.

### Forced alignment
```python
def align(em, units):
    """Start / end frame and mean probability of every unit (word) via CTC forced alignment."""
    toks = torch.tensor([[VOCAB[ch] for u in units for ch in u]], dtype=torch.int32)
    al, sc = AF.forced_align(em[None], toks, blank=BLANK)
    spans = AF.merge_tokens(al[0], sc[0].exp())
    out, k = [], 0
    for u in units:
        sp = spans[k:k + len(u)]
        k += len(u)
        out.append((sp[0].start, sp[-1].end))
    return out, float(sc[0].exp().mean())
```
- `em` (emissions) = MMS's letter probabilities, one row per 20 ms.
- `toks` = the text as a list of letter numbers (`VOCAB` maps each letter to its number).
- `AF.forced_align` (from torchaudio) finds the best path of those letters through time. `BLANK` is a special
  "no new letter here" symbol that CTC models use between letters.
- `merge_tokens` groups the 20 ms frames into one span per letter.
- The loop collects, for each word (`unit`), the start of its first letter and the end of its last letter.
- The mean probability is a quality score: low = the text doesn't fit the audio well.

### What MMS hears by itself
```python
def heard(em, a, b):
    """What MMS hears in frames a..b by itself (greedy CTC): '' when it hears no letters."""
    out, prev = [], None
    for i in em[a:b].argmax(-1).tolist():
        if i != prev and i != BLANK:
            out.append(INV[i])
        prev = i
    return "".join(out).replace("|", " ").strip()
```
For every 20 ms frame, take the most likely letter (`argmax`). Repeated letters in a row count once, blanks are
skipped (the CTC rule). `INV` turns numbers back into letters; `|` is the word separator. Result: e.g. `"eee"`,
`"ha"`, or `""` (no letters).

### Naming a sound
```python
def gap_type(g):
    group, p = max(((k, g[k]) for k in GROUPS), key=lambda kv: kv[1])
    if g["burst"] >= BURST_MIN:                       # the locator hears a vocal burst; AST names it when it can
        return group if p >= AST_MIN else "burst"
    if p >= AST_MIN:
        return group
    h = re.sub(r"[^a-z']", "", g["heard"])
    if len(h) >= MIN_HEARD_LETTERS:                  # MMS hears letters here by itself
        return "filler" if FILLER.fullmatch(h) else "speech"
    if g["voiced"] < 0.3:
        return "breath"
    if g["voiced"] >= 0.6 and g["segs"] <= 1 and g["pitch_st"] is not None and g["pitch_st"] <= MAX_PITCH_ST:
        return "filler"                               # one steady voiced sound: ee, mm, a-a, a drawn-out vowel
    return "word_edge" if g["touches"] and g["e"] - g["s"] < 0.4 else "other"
```
Read it as a list of questions, asked in order; the first "yes" decides:
1. `group, p`: which of AST's groups (laugh, cough, breath) is most likely, and how likely.
2. Does the burst locator hear a burst? → `laugh`/`cough`/`breath` if AST agrees, else `burst`.
3. Is AST sure it's a laugh/cough/breath? → that.
4. Does MMS hear 3 or more letters? → `filler` if they look like "eee"/"mmm"/"hm" (`FILLER` is a pattern),
   otherwise `speech` (words the text lacks).
5. Is it mostly unvoiced (less than 30% of it has a pitch)? → `breath`.
6. Is it one steady voiced tone (pitch moves less than 2.5 semitones)? → `filler`.
7. Short and touching a word? → `word_edge` (kept). Otherwise → `other`.

### Cutting and filling with room tone
```python
def room_tone(x, n):
    """The quietest n samples of x (the chunk's own background), for the pauses left by cuts."""
    if len(x) <= n:
        return np.zeros(n, np.float32)
    hop = max(1, n // 4)
    starts = range(0, len(x) - n, hop)
    s = min(starts, key=lambda i: float(np.mean(x[i:i + n] ** 2)))
    return x[s:s + n].copy()

def splice(x, cuts):
    """x without the [start, end] seconds in cuts; a cut inside x leaves a short pause of room tone."""
    ...                                      # merge cuts that touch each other into regions
    tone = room_tone(x, int(PAUSE_SEC[1] * SR))
    pieces, pos = [], 0
    for s, e in regions:
        a, b = int(s * SR), int(e * SR)
        pieces.append(x[pos:a])              # the audio before the cut
        if a > 0 and b < len(x):             # a cut inside the chunk (not at its start or end)...
            pieces.append(tone[:int(np.clip(0.4 * (e - s), *PAUSE_SEC) * SR)])   # ...gets a short pause
        pos = b
    pieces.append(x[pos:])                   # the audio after the last cut
    ...                                      # 10 ms fades at every join, against clicks
    return np.concatenate(pieces)
```
- `room_tone` slides a window over the chunk and picks the quietest stretch: that is the room's own background.
- `splice` keeps the audio between the cuts. For a cut inside the chunk it inserts room tone, 40% as long as
  the cut (`0.4 * (e - s)`), but never shorter than 0.10 s or longer than 0.35 s (`np.clip`). A cut at the very
  start or end of the chunk just removes the sound.
- `* SR` turns seconds into sample positions (48,000 per second).

### The decision for one chunk
```python
if only_fillers(c["text"]):
    decision[f] = dict(action="drop", reason="filler_only")
...
else:
    typed = [(g, gap_type(g)) for g in r["gaps"]]
    untranscribed = sum(g["e"] - g["s"] for g, t in typed if t == "speech")
    cuts = [(s, e, "written") for s, e, _ in r["written"]] + [(g["s"], g["e"], t) for g, t in typed if t in CUT_TYPES]
    text = drop_fillers(c["text"]) if r["written"] else c["text"]
    if untranscribed >= MIN_UNTRANSCRIBED_SEC:
        decision[f] = dict(action="drop", reason="untranscribed_speech", ...)
    elif cuts:
        removed = sum(e - s for s, e, _ in cuts)
        decision[f] = dict(action="edit", cuts=cuts, text=text, ...)
        if not text or c["duration"] - removed < MIN_SEC:
            decision[f] = dict(action="drop", reason="too_short_after_cut")
    else:
        decision[f] = dict(action="keep", ...)
```
- `typed`: every unwritten sound with its type.
- `untranscribed`: total seconds of sounds typed `speech` (words missing from the text).
- `cuts`: the written fillers plus every unwritten sound whose type is in `CUT_TYPES`.
- Then: too much untranscribed speech → drop; something to cut → edit (unless too short afterwards); else keep.

The decision step is fast and does not run any model (the analysis is cached), so you can change a setting and
run it again in seconds.

## Settings you can change
| Setting | Now | What it does |
|---|---|---|
| `CUT_TYPES` | filler, burst, laugh, cough, speech, other | Which sound types are cut. `breath` is kept. |
| `MAX_PITCH_ST` | 2.5 | A filler's pitch moves less than this (semitones). |
| `MIN_HEARD_LETTERS` | 3 | MMS must hear this many letters to call a sound words. |
| `BURST_MIN`, `AST_MIN` | 0.5, 0.2 | How sure the burst locator / AST must be. |
| `MIN_UNTRANSCRIBED_SEC` | 0.5 | This much speech missing from the text → drop the chunk. |
| `MIN_SEC` | 1.0 | Drop a chunk shorter than this after cutting. |
| `PAUSE_SEC` | 0.10–0.35 | Length limits of the room-tone pause left by a cut. |
| `SPLIT_PAUSE_SEC` | 0.5 | Step 5: a sentence end followed by this much pause is always a cut. |
| `MAX_CHUNK_SEC` | 30 | Step 5: longest chunk. |
| `MIN_CHUNK_SEC` | 1.0 | Step 5: shortest chunk. |
| `EDGE_SILENCE_SEC` | 0.2 | Step 5: silence kept at each end of a chunk. |

## How to check its work
- `outputs/fillers/review/index.html`: before / after / the cut sound, for every type. Listen for: was a word cut?
  Is the "eee" gone? Does the pause sound natural?
- `outputs/fillers/sentences/index.html`: joined chunks before and after the sentence cuts.

## Numbers from your dataset (the 2 recordings)
- **Sounds found:**

  | Sound | Count |
  |---|---|
  | breaths (kept) | 682 |
  | fillers | 97 |
  | word edges (kept) | 68 |
  | other | 56 |
  | bursts | 12 |
  | untranscribed words | 6 |
  | coughs | 3 |
  | laughs | 2 |
- **Cut from the audio:**

  | Sound | Count | Time |
  |---|---|---|
  | fillers | 94 | 0.8 min |
  | other sounds | 55 | 0.5 min |
  | written fillers | 23 | 0.4 min |
  | bursts | 12 | 0.1 min |
  | untranscribed bits | 5 | |
  | coughs | 3 | |
  | laughs | 2 | |

  21 texts were changed (written fillers removed).
- **Chunks:**

  | Outcome | Chunks | Minutes |
  |---|---|---|
  | kept as they were | 292 | 38 |
  | edited | 118 | 41 |
  | dropped | 2 | |

  Why they were dropped: 1 for untranscribed speech, 1 too short after cutting.
- **Result of steps 1–4:** 410 chunks, 77.7 min.
- **Step 5:**
  - 410 → **604 sentence chunks, 71.7 min**;
  - chunks ending at a sentence end: 66% → **90%**;
  - median length 6.1 s → 3.6 s;
  - 97 chunks were joined into 5 groups before cutting (mostly the talk's long monologue);
  - 24 short pieces were left out (21 s);
  - the 6 min removed here is mostly silence trimmed at the chunk edges.
- **Time:** 9 minutes.
