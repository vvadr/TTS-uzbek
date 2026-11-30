# Step 01: Diarization, "who speaks when?"

Notebook: `pipeline/01_diarization.ipynb` · environment: `.venv-nemo` · time: 3.5 min for the 2 recordings (about 2 min per hour of audio)

## In one sentence
For every podcast, a model listens to the whole recording and writes a timeline: which speaker talks from
which second to which second.

## Why we need it
A TTS example must have **one speaker**. A podcast has 2–4. Before we can cut it into examples, we must know
where one person stops and the next one starts, and which pieces belong to the same person.

Think of a transcript of a meeting where every line starts with a name: "Ali: ... / Vali: ... / Ali: ...".
Diarization writes those names, but for audio, and without knowing the real names: it calls them
`speaker_0`, `speaker_1`, and so on.

## In and out
- **In:** `data/raw_audios/*.wav`: the long recordings, 48 kHz.
- **Out:** `runs/test/outputs/diarization/<podcast>/<system>/`:
  - `<podcast>.rttm`: the timeline (one line per piece of speech, see basics.md);
  - `stats.json`: speakers, minutes of speech, minutes of silence, overlap;
  - `timeline.png`: a picture of the timeline.
- `agreement.json` per podcast: how much the systems agree with each other.

## How it works, step by step
1. **Check the input:** every wav must be 48 kHz. If not, the notebook stops with a list of the bad files.
2. **Make a temporary 16 kHz copy** of the podcast. Diarization models were trained on 16 kHz audio; this copy
   is only for listening and is deleted afterwards. The 48 kHz original is never changed.
3. **Run four diarization systems** on the copy:
   - **Nemotron-3-Diarization** (NVIDIA): up to 8 speakers. **This is the one we trust most (the
     "reference")**; 02 cuts the audio using its timeline.
   - **Sortformer v2** and **Sortformer v2.1** (NVIDIA): older models, up to 4 speakers.
   - **Clustering** (NeMo's ClusteringDiarizer): a different method. It cuts the speech into small windows,
     makes a voice fingerprint (TitaNet) of each, and groups similar fingerprints together. We give it
     Nemotron's speech regions and number of speakers as a starting point ("guided").
4. **Consensus:** a tool called DOVER-Lap combines the four timelines by voting. It is only for comparison.
5. **Agreement:** for every two systems, a number from 0 to 1 that says how much they split the speech the
   same way. 1.0 = exactly the same.

**Why four systems, if 02 uses only one?** Because no model is perfect. In 06, every final chunk is checked
against the other three: if most of them hear a different person, the chunk is suspicious. Four opinions are
better than one.

## The code, explained

### The settings (config cell)
```python
METHODS = ["nemotron", "sortformer_v2", "sortformer_v2_1", "clustering"]
MAX_SPEAKERS = 8        # clustering without a guide: the most speakers it looks for
GUIDE = "nemotron"      # clustering takes its speech regions and speaker count from this system
DOVER_STD = 0.1         # DOVER-Lap smoothing (s) before voting
```
- `METHODS`: the systems to run, in this order. Nemotron must come before clustering, because clustering
  uses Nemotron's result.
- `GUIDE`: which system guides the clustering. Without a guide, the clustering heard the music in a TV series
  as speech and called everybody one person.

### Running one system
```python
def run_system(method, wav16, tmp_dir, guide=None):
    if method in SORTFORMER:
        segments = sortformer(method).diarize(audio=[str(wav16)], batch_size=1)
        return sorted((float(s), float(e), spk) for s, e, spk in (line.split() for line in segments[0]))
    ...
    cfg.diarizer.oracle_vad = True                                 # speech regions from the guide
    cfg.diarizer.clustering.parameters.oracle_num_speakers = True  # and its number of speakers
    ClusteringDiarizer(cfg=cfg).diarize()
```
- For a Sortformer-type model (Nemotron is one too): load the model, call `.diarize()` on the 16 kHz file.
  It returns lines like `"12.34 15.55 speaker_0"`; the code turns each into a tuple
  `(start, end, speaker)` and sorts them by time.
- For clustering: it builds a settings object (`cfg`) from a NeMo config file, turns on the "guided" mode
  (`oracle_vad` = take the speech regions from the guide; `oracle_num_speakers` = take the number of speakers
  from the guide), and runs it.
- `sortformer(method)` keeps only **one** model in GPU memory at a time and frees the previous one, because the
  GPU is shared with other people.

### Measuring agreement
```python
def agreement(turns_a, turns_b, n):
    sa, aa = activity(turns_a, n)
    sb, ab = activity(turns_b, n)
    both = (aa.sum(0) == 1) & (ab.sum(0) == 1)
    co = np.zeros((len(sa), len(sb)))
    np.add.at(co, (aa.argmax(0)[both], ab.argmax(0)[both]), 1)
    return round(float((co.max(0).sum() + co.max(1).sum()) / 2 / both.sum()), 3)
```
In plain words:
1. `activity` turns a timeline into a table: one row per speaker, one column per 10 ms. A cell is `True`
   when that speaker talks then.
2. `both`: the 10 ms moments where **each** system hears exactly one person.
3. `co` counts, for every pair (speaker of A, speaker of B), how many such moments they share.
4. Every speaker of A is matched with the speaker of B it shares the most time with, and the other way round.
   The share of time that falls on those best matches is the agreement.

This "many-to-one" matching is fair to the 4-speaker models: if one of them puts two actors into one label,
that is not counted as a mistake.

### Writing the timeline safely
```python
def write_rttm(turns, name, path):
    tmp = path.with_suffix(".rttm.tmp")
    with open(tmp, "w") as f:
        for s, e, spk in turns:
            f.write(f"SPEAKER {file_id} 1 {s:.3f} {e - s:.3f} <NA> <NA> {spk} <NA> <NA>\n")
    os.replace(tmp, path)
```
It writes to a temporary file first and renames it at the end. If the machine crashes in the middle, there is
never half an RTTM file. You will see this "write `.tmp`, then rename" pattern in every notebook.

## Settings you can change
| Setting | Now | What it does |
|---|---|---|
| `METHODS` | 4 systems | Fewer systems = faster, but 06 has fewer opinions to check with. |
| `GUIDE` | `"nemotron"` | `None` = the clustering finds speech and speakers itself (worse on music). |
| `FORCE` | `False` | `True` = run again even if an RTTM already exists. |
| `ONLY` | `None` | e.g. `[3, 5]`: only these audios. |

## How to check its work
- Look at `timeline.png` of a podcast: each row is a speaker, each bar is when they talk.
- Read the agreement table the notebook prints. Near 1.0 = the systems agree. Low values (0.4–0.6) mean the
  speaker labels are uncertain (in the test run: a TV series with 8 actors and music).

## Numbers from your dataset (the 2 recordings)
- 2 recordings, 110.8 min, 0 failures, 3.5 minutes.
- **The talk:** every system hears 1 speaker and 42.6 min of speech, and they all agree (1.0).
- **The drama:** Nemotron hears 8 speakers and 21.3 min of speech, out of 67.7 min. The 4-speaker Sortformer
  models hear 4 speakers. The systems agree only 0.47–0.80. With 8 actors and music, who-is-who is genuinely
  hard, which is why 06 checks every chunk again.
