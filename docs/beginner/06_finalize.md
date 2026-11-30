# Step 06: Finalize, the training set

Notebook: `pipeline/06_finalize.ipynb` · environment: `.venv-nemo` · time: about 4 min for the 2 recordings

## In one sentence
It checks every sentence chunk one last time (is it really one speaker? does the text match the audio?),
writes numbers as words, gives every speaker one id across all podcasts, makes every chunk equally loud, and
writes the final dataset with its `train.txt` / `val.txt` lists.

## Why we need it
After 05 the chunks are clean, but four problems are left:
1. **Speaker mistakes:** diarization (01) is not perfect. A chunk labelled "speaker_0" may really be
   speaker_1, or contain both.
2. **Numbers:** Whisper writes "100", but the person said "yuz". A TTS model reads letters; it can't know how to
   say "100" in Uzbek (yuz? bir yuz? yuzinchi?). The text must say exactly what is spoken.
3. **The same person in several podcasts** has a different label in each (labels are per podcast). For the TTS
   model, one person should be one speaker id.
4. **Loudness:** some podcasts are recorded loud, some quiet. The model should not learn "this speaker is quiet".

## In and out
- **In:** `dataset_final/` from 05 (not changed), plus the diarizations of 01 and the work files of 02 and 05
  (to follow each chunk back to the original timeline).
- **Work files:** `outputs/train/`:
  - `text.json`: the text step's results, cached;
  - `speakers.npz`: the voice fingerprints, cached;
  - `asr.json`: what the ASR server hears in every final chunk, with word probabilities (for the confidence scores), cached;
  - `report.json`;
  - `review/index.html`;
  - `dropped/<reason>/`.
- **Out: `dataset_train/`, the dataset to train on:**
  - `chunks/*.wav`: 48 kHz, −23 LUFS;
  - `metadata.json`: everything about every chunk;
  - `train.txt` and `val.txt`: lines of `chunks/<name>.wav|text|speaker`;
  - `confidence.csv`: every chunk's overall confidence, least sure first.

## How it works, step by step

### 1. Diarization check: do the other systems agree?
Every final chunk is traced back to its place in the original podcast. That is not trivial, because the audio
was cut three times since 01:
- 02 cut out interruptions;
- 05 cut out fillers and left room-tone pauses;
- 05 step 5 joined and re-cut chunks.

The notebook replays the same cuts on the diarization timelines, so it knows what each of the four systems
heard inside each chunk.

Then the three systems other than Nemotron **vote**:
- **agree:** it hears this chunk as the same person it hears the rest of that speaker's speech as;
- **mixed:** it hears *another* speaker alone for 0.5 s or more inside the chunk.

Nemotron also gives the **overlap**: how long two people talk *at the same time* inside the chunk.

### 2. Text: numbers as words, and does the text match the audio?
- Every number or symbol gets its **possible readings**:
  - `2024` → "ikki ming yigirma to'rt";
  - `5-sinf` → "beshinchi sinf";
  - `5ta` → "beshta";
  - `2,5` → "ikki butun besh" or "ikki yarim";
  - `10-15` → "o'n o'n besh" or "o'ndan o'n beshgacha";
  - `5%` → "besh foiz";
  - `$100` → "yuz dollar".
- **MMS listens** to the chunk and picks the reading that fits the audio best (the same forced alignment as in
  05). So the text says what the person actually said.
- **align_prob:** after the final text is chosen, it is aligned to the audio once more. The average letter
  probability (0 to 1) says how well text and audio match. Low = Whisper made a mistake, or the text has words
  the audio doesn't.

### 2b. One confidence score: how sure are we about each chunk?
A **confidence score** is a number from 0 to 1 that says how much we can trust something. Every chunk gets
**one** `confidence`: how sure we are that **both its text and its speaker are right**. It is built from five
checks:

| Check | Question | How it is measured |
|---|---|---|
| `asr` | How sure is Whisper of the words? | The ASR server transcribes the final chunk again and gives a probability for every word: their average. |
| `asr_match` | Does a second transcription agree with our text? | 1 − WER (word error rate) between the fresh transcript and our text. |
| `align` | Does our text fit the audio? | MMS forced alignment, the same as `align_prob`. |
| `voice` | Does the voice sound like its speaker? | TitaNet: cosine similarity to the speaker's average voice. |
| `diarization` | Do the diarization systems hear this speaker? | The share of the other 3 systems that agree. |

```
text       = geometric mean of asr, asr_match, align    ("is the text right?")
speaker    = average of voice and diarization            ("is the speaker right?")
confidence = text × speaker                              ("are both right?")
```
- **Why a geometric mean for the text:** if any one check fails (say Whisper hears nothing: 0), the text score
  falls far down. A wrong word is a real problem, even if the other checks look fine.
- **Why an average for the speaker:** the two speaker checks often disagree on short chunks. One of them alone
  shouldn't throw a chunk out.
- **Why multiply:** a chunk is only good if the text **and** the speaker are right. 0.9 × 0.9 = 0.81, but
  0.9 × 0.3 = 0.27.

The five checks (and `asr_min_word`, Whisper's least sure word) are kept in `confidence_parts`, so you can see
*why* a chunk scored low. Nothing is dropped because of the confidence unless you set `MIN_CONFIDENCE`.

### 3. Speakers: a voice fingerprint for every chunk
- **TitaNet** turns a chunk into an **embedding**: a list of 192 numbers that describes the voice (not the
  words). Two chunks of the same person have similar lists; different people have different lists. "Similar"
  is measured with **cosine similarity** (1 = identical direction, 0 = unrelated).
- Each speaker label gets an **average voice**, made only from its chunks that the diarization systems
  confirmed and that are at least 2 s long.
- **Same person:** labels whose average voices are at least 0.70 similar get **one speaker id** (`spk000`,
  `spk001`...). This works across podcasts (a host in several episodes) and inside one podcast (a person the
  diarization split in two).

### 4. Decide: fix where possible, drop only what can't be fixed
**Dropped**, in this order:
- `unreadable`: characters a TTS can't read (leftover Cyrillic letters, other symbols);
- `bad_alignment`: align_prob below 0.40 (the text doesn't match the audio);
- `overlap`: two people talk at once for 0.5 s or more;
- `mixed_speakers`: most systems hear another speaker alone inside the chunk.

**Doubted** chunks (most systems hear someone other than the label says) are not dropped right away: **the
voice decides**:
- still closest to its own speaker's average voice → **kept**;
- at least 0.05 closer to another speaker of the same podcast → **relabeled** to that speaker, and kept;
- too close to call → dropped as `uncertain_speaker`.

Small speakers (even 1 minute) are kept.

### 5. Build `dataset_train/`
- **Loudness:** every chunk is set to −23 LUFS (the broadcast standard). If that would push a peak above
  −1 dBFS (distortion), it stays a bit quieter instead.
- **48 kHz:** nothing is resampled.
- **Train / validation:** 2% of each speaker's chunks (only chunks of 1.5–15 s) go to `val.txt`. The model
  trains on `train.txt` and is tested on `val.txt`, which it has never heard, to see whether it really learned
  or only memorized.

## The code, explained
The code is copied from the notebook. Where a snippet is shortened, `...` marks the lines left out.

### The vote of every system for one chunk
```python
def check(c):
    num, own = c["speaker"][:3], c["speaker"][4:]          # "001_speaker_0" -> "001", "speaker_0"
    ...
    out = dict(votes=0, agree=0, mixed=0, dom={}, other_sec={}, overlap_sec=0.0)
    for s, parts in per.items():
        m = np.concatenate(parts, axis=1)
        if s == REF:
            out["overlap_sec"] = round(float((m.sum(0) >= 2).sum()) / RES, 2)
            continue
        if s not in voters or not m.shape[0] or m.any(0).sum() < 0.3 * RES:
            continue                                        # the system hears (almost) nothing here: no vote
        dom = int(m.sum(1).argmax())
        other = float(((m.sum(0) == 1) & ~m[dom]).sum()) / RES
        out["votes"] += 1
        out["agree"] += int(system_labels[num, s][dom] == main[num, s].get(own))
        out["mixed"] += int(other >= MIN_OTHER_SEC)
    return out
```
- `m` = a table for one system inside this chunk: one row per speaker label, one column per 10 ms; `True` = talking.
- For Nemotron (`REF`): count the columns where 2 or more people talk → `overlap_sec`.
- A system that hears less than 0.3 s of speech in the chunk doesn't vote.
- `dom` = the speaker this system hears most in the chunk.
- `other` = seconds where someone **other** than `dom` talks alone.
- **agree:** `main[num, s]` is a translation table between labels ("Nemotron's speaker_0 is mostly this
  system's speaker_2"). The system agrees when its `dom` is the translation of the chunk's label.

### Picking the reading of a number that the audio supports
```python
def normalize(c):
    ms = list(EXPR.finditer(c["text"]))              # every number / symbol in the text
    ...
    em = emissions(read16(src / c["file"]))         # MMS letter probabilities of this chunk
    cands = [list(dict.fromkeys(readings(m))) for m in ms]
    pick = [0] * len(ms)
    for i, cs in enumerate(cands):                  # each number in turn: the reading that fits the audio best
        if len(cs) > 1:
            def loglik(k):
                r = ctc(em, render(c["text"], ms, cands, pick[:i] + [k] + pick[i + 1:]))
                return -math.inf if r is None else float(r[1].sum())
            pick[i] = max(range(len(cs)), key=loglik)
    text = render(c["text"], ms, cands, pick)
    r = ctc(em, text)
    prob = ... mean letter probability of r ...
```
- `EXPR` is a regular expression (a text pattern) that finds numbers, percentages, prices, ranges, ordinals.
- `readings(m)` lists every way that number could be said.
- For every number with more than one reading, it builds the full sentence with each reading (`render`),
  aligns it to the audio (`ctc`), and keeps the reading with the highest **log-likelihood** (a score of how well
  the letters fit the audio; higher = better).
- The final text is aligned once more, and its mean letter probability is `align_prob`.

### The overall confidence
First, what the ASR server heard (step 2b):
```python
asr_score[c["file"]] = dict(asr=round(float(np.mean(probs)), 3) if probs else 0.0,
                            asr_min_word=round(float(min(probs)), 3) if probs else 0.0,
                            asr_match=round(max(0.0, 1 - wer(ours, norm_words(r["text"]))), 3))
```
- `probs` = the probability of every word the ASR heard (cached in `outputs/train/asr.json`). Their mean is
  `asr`, the minimum is `asr_min_word`. If Whisper hears no words at all, both are 0.
- `ours` is our text **before** numbers were written as words, because Whisper writes "100", not "yuz".
- `wer` is the word error rate: the smallest number of words to change, add or delete to turn one text into the
  other, divided by the number of words (0 = identical). It is the classic "edit distance", computed row by row
  in a table.

Then, in step 4, once every chunk's final speaker is known:
```python
def confidence(f):
    d, a, lab = diar.get(f), asr_score.get(f, {}), label_of[f]
    dia = None
    if d and d["votes"]:                                     # the systems that hear the FINAL label (after a relabel)
        dia = sum(dl == main[lab[:3], s].get(lab[4:]) for s, dl in d["dom"].items()) / d["votes"]
    parts = dict(asr=a.get("asr"), asr_min_word=a.get("asr_min_word"), asr_match=a.get("asr_match"),
                 align=texts[f]["align_prob"], voice=round(sim(f, lab), 3),
                 diarization=None if dia is None else round(dia, 2))
    tx = [v for v in (parts["asr"], parts["asr_match"], parts["align"]) if v is not None]
    text = math.exp(sum(math.log(max(v, 0.01)) for v in tx) / len(tx)) if tx else 1.0
    sp = [min(max(parts["voice"], 0.0), 1.0)] + ([dia] if dia is not None else [])
    return round(text * sum(sp) / len(sp), 3), parts
```
- `lab` is the chunk's **final** speaker label: after a relabel, the new one. Both speaker checks use it.
- `dia`: for each diarization system, `d["dom"]` is the speaker it hears most in the chunk; `main` translates
  between the systems' labels. `dia` = the share of systems that hear the final speaker.
- `text`: the geometric mean, computed as `exp(mean(log(x)))`. `max(v, 0.01)` keeps a 0 from breaking the
  logarithm, while still pulling the result far down.
- `sp`: the voice similarity (kept between 0 and 1) and `dia`; their average is the speaker score.
- It returns the overall number, `text × speaker`, and the parts.

### The decision for one chunk (shortened)
```python
if UNREADABLE.search(t["text"]):
    decision[f] = "unreadable"
elif t["align_prob"] is None or t["align_prob"] < MIN_ALIGN_PROB:
    decision[f] = "bad_alignment"
elif d and d["overlap_sec"] >= MAX_OVERLAP_SEC:
    decision[f] = "overlap"
elif d and d["mixed"] >= need:
    decision[f] = "mixed_speakers"
elif d and d["votes"] - d["agree"] >= need:              # most systems doubt the label: the voice decides
    cands = [l for l in labels if l[:3] == num]
    if c["duration"] >= MIN_EMB_SEC:
        best = max(cands, key=lambda l: sim(f, l))
        new = None if best == c["speaker"] else best if sim(f, best) >= sim_own[f] + RELABEL_MARGIN else "?"
    else:
        ...                                              # too short for the voice: the systems must agree on who
    if new is None:
        decision[f] = "keep"                             # the voice is still its own label's
        doubted_kept.add(f)
    elif new != "?" and RELABEL:
        label_of[f], relabeled[f] = new, c["speaker"]
        decision[f] = "keep"
    else:
        decision[f] = "uncertain_speaker"
else:
    decision[f] = "keep"
```
- `need` = a majority of the voting systems (2 of 3).
- `sim(f, l)` = cosine similarity between this chunk's voice and speaker `l`'s average voice.
- `cands` = the speaker labels of the same podcast.
- `best` = the one whose voice is closest. If that's its own label: keep. If it's another speaker and clearly
  closer (by `RELABEL_MARGIN`): relabel, and remember the old label. Otherwise: uncertain, dropped.
- A chunk under 2 s (`MIN_EMB_SEC`) is too short for a reliable voice fingerprint; then it is relabeled only
  if most systems agree on one other speaker.

### Making every chunk equally loud, without distortion
```python
def build(c):
    x, sr = sf.read(src / c["file"], dtype="float32")
    loud = pyloudnorm.Meter(sr).integrated_loudness(x)
    gain = TARGET_LUFS - loud if np.isfinite(loud) else 0.0
    peak = float(np.abs(x).max()) or 1e-9
    gain = min(gain, PEAK_DBFS - 20 * np.log10(peak))        # never above PEAK_DBFS
    y = x * np.float32(10 ** (gain / 20))
    assert sr == OUT_SR, (c["file"], sr)                     # never resampled
    y = np.clip(y, -1.0, 1.0)
    sf.write(tmp / c["file"], y, OUT_SR, subtype="PCM_16")
```
- Measure the chunk's loudness (LUFS). `gain` = how many dB to add (or remove) to reach −23.
- But the loudest sample, after the gain, must stay at or below −1 dBFS: `PEAK_DBFS - 20*log10(peak)` is the
  most gain allowed. Take the smaller of the two.
- `10 ** (gain / 20)` turns dB into a multiplier (+6 dB ≈ ×2). Every sample is multiplied by it.
- Written as 16-bit wav at 48 kHz, into a temporary folder; the whole folder replaces the old
  `dataset_train/` only at the end, so a crash can never leave a half-written dataset.

## Settings you can change
| Setting | Now | What it does |
|---|---|---|
| `MIN_OTHER_SEC` | 0.5 | Another speaker alone this long = the system votes "mixed". |
| `MERGE_SIM` | 0.70 | Labels with voices this similar become one speaker id. Higher = fewer merges. |
| `MIN_ALIGN_PROB` | 0.40 | Texts that match their audio worse are dropped. |
| `MAX_OVERLAP_SEC` | 0.5 | This much overlap drops the chunk. |
| `MIN_CONFIDENCE` | `None` | e.g. 0.3: drop chunks whose overall confidence is lower. `None` = only score, drop nothing. |
| `ASR` | 8201, 8199 | The ASR servers used for the confidence scores. |
| `RELABEL`, `RELABEL_MARGIN` | `True`, 0.05 | Relabel doubted chunks whose voice is clearly someone else's. |
| `MIN_SPEAKER_MIN` | 0 | Drop speakers with less than this many minutes (0 = keep everyone). |
| `TARGET_LUFS`, `PEAK_DBFS` | −23, −1 | Loudness target and peak limit. |
| `VAL_SHARE` | 0.02 | Share of each speaker's chunks for validation. |

The decide and build cells take only minutes (everything slow is cached), so you can change these and run
the last cells again.

## How to check its work
- `outputs/train/review/index.html`: players for merged speakers, relabeled chunks, mixed and near-miss chunks.
  **Listen to the relabeled ones:** they were moved by the voice model alone.
- `outputs/train/dropped/<reason>/`: every dropped chunk, by reason.
- `dataset_train/confidence.csv`: every chunk with its confidence, **least sure first**. Open it in Excel,
  LibreOffice or Google Sheets and listen to the top of the list.
- `dataset_train/metadata.json`, per chunk:
  - `speaker`: the final id;
  - `speaker_label`: the podcast label;
  - `speaker_label_before`: when relabeled;
  - `diarization`: e.g. `"3/3"` = all 3 systems agreed;
  - `text_original`: when numbers were written out;
  - `align_prob`, `overlap_sec`, `gain_db`, `split`;
  - `confidence` (one number, 0–1) and `confidence_parts` (the checks it is made of).

## Numbers from your dataset (the 2 recordings)
- **Diarization check:**

  | | Chunks |
  |---|---|
  | checked | 604 |
  | all 3 systems agree with the label | 243 |
  | most systems doubt the label (almost all from the drama) | 183 |
  | overlap of 0.5 s or more | 3 |

- **Text:** numbers written as words in 31 texts, e.g. `100` → "yuz", `40` → "qirq", `100%` → "yuz foiz",
  `45gacha` → "qirq beshgacha".
- **Speakers:** 9 labels: 1 in the talk, 8 in the drama. No two voices were similar enough to merge, so there
  are 9 speaker ids.
- **Decisions:**

  | Decision | Chunks | Minutes |
  |---|---|---|
  | **kept** | **506** | **66.0** |
  | of them relabeled | 69 | 4.2 |
  | of them doubted, but the voice confirmed the label | 38 | |
  | uncertain speaker (dropped) | 55 | 2.7 |
  | bad alignment (dropped) | 31 | 1.1 |
  | mixed speakers (dropped) | 10 | 1.6 |
  | overlap (dropped) | 2 | 0.2 |

- **Result: 506 chunks, 66.0 min, 48 kHz, 9 speakers; 495 train + 11 validation.**
- **Loudness:** −23 LUFS. 75 chunks stay a little quieter, to keep their peaks below −1 dBFS.
- **Time:** about 4 minutes, plus about 2 minutes for the ASR confidence (604 chunks at about 2.5 per second).

### Confidence of the 506 chunks

| | Chunks | Median confidence | Below 0.3 | Below 0.5 | Text part (median) | Speaker part (median) |
|---|---|---|---|---|---|---|
| the talk | 146 | **0.89** | 1 | 1 | 0.93 | 0.96 |
| the drama | 360 | **0.52** | 59 | 172 | 0.86 | 0.65 |
| all | 506 | 0.64 | 60 | 173 | | |

- **The talk is very reliable.** In the drama, the text is mostly fine; the doubt is about **who** speaks
  (8 actors, short lines, music).
- **The 60 chunks below 0.3** (3.4 min): 38 are low because of the speaker, 6 because of the text, 16 because of
  both.
- **The least sure chunks:** "A? Ha." (0.005) and "Tushundingmi?" (0.016), where Whisper hears no words at all,
  and short lines like "Mana, Olmaota-da." (0.03).
- **The text checks also find real mistakes in our text.** In one drama chunk ours says "Qulolmayapsizmi", and
  the fresh transcript has "Uxlolmayapsizmi" ("can't you sleep?"), which fits the next line, "uxlolmayman".

### Where the losses are
Almost everything 06 drops comes from the **drama**: 8 actors, short lines and background music make it hard
to be sure who speaks. The talk loses almost nothing.

The 69 relabeled chunks are also all from the drama. They were moved by the voice model alone, so listen to
them on the review page before you train.
