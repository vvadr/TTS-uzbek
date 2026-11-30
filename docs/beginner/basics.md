# The basics you need first

## 1. What is digital audio?

Sound is air that moves back and forth very fast. A microphone measures that movement. A computer stores the
measurements as a long list of numbers.

- **Sample:** one measurement, a number between −1 and +1 (how far the air is pushed at that moment).
- **Sample rate:** how many measurements per second. **48 kHz** = 48,000 samples every second.
  So 1 second of our audio is a list of 48,000 numbers, and 1 hour is 172,800,000 numbers.
- **Mono:** one list (one microphone channel). **Stereo** is two lists (left and right). We use mono: a TTS
  model needs one voice, not a left and a right ear.
- **16-bit:** each number is stored with 16 bits (2 bytes). Enough for clean speech.
- **wav:** the simplest audio file: a short header, then the samples one after the other, not compressed.
  1 hour of 48 kHz mono 16-bit wav ≈ 330 MB.
- **Opus / webm:** a *compressed* format, like mp3. YouTube sends audio as Opus. It is about 10 times smaller
  than wav, because it throws away details the ear barely hears. We download Opus, then **decode** it to wav.

### Why 48 kHz matters

A sample rate can only hold sounds up to **half** of it (this is called the Nyquist limit):
- 48 kHz audio can hold sounds up to 24 kHz: all of human hearing (up to ~20 kHz);
- 24 kHz audio can hold sounds only up to 12 kHz.

High sounds (8–20 kHz) are the "s", "sh", "ch", the breath and the "air" of a voice. Without them a voice
sounds dull, like a phone call.

**Comparison with photos:** 48 kHz is a big, sharp photo; 24 kHz is a small photo. You can make a small photo
bigger (that is *upsampling*), but it does not get sharper: the details were never there. That is why this
project downloads the original 48 kHz audio from YouTube and **never resamples** (never changes the sample
rate of the audio it keeps). The first version of the data was 24 kHz and had nothing above 12 kHz; the
re-downloaded 48 kHz audio has real sound up to 20 kHz.

### Loudness: dB and LUFS

- **dB (decibel)** measures how loud something is *compared to* something else. −20 dB = 10 times quieter
  (in amplitude). "The background is −35 dB" means: the noise is 35 dB quieter than the speech.
- **LUFS** is loudness *as the ear hears it* (a standard called ITU-R BS.1770). 06 makes every chunk −23 LUFS,
  so no example is much louder or quieter than another.
- **dBFS / peak:** the loudest single sample. 0 dBFS is the maximum a file can hold; above it the sound
  "clips" (breaks). We keep every peak at or below −1 dBFS.

## 2. What is a "model"?

A **model** is a program that learned a skill from many examples, instead of being written by hand.
Inside it is a big neural network: millions of numbers ("weights") that were adjusted during training.

We **don't train** any model in this pipeline. We only **use** models that other people already trained and
published (for free, on Hugging Face or NVIDIA NGC). Each one does one job:

| Model | Its job | Used in |
|---|---|---|
| Nemotron-3-Diarization, Sortformer v2 / v2.1 | who speaks when | 01 |
| TitaNet | what a voice sounds like (a "voice fingerprint") | 01, 06 |
| Whisper (fine-tuned for Uzbek, on our ASR server) | speech → text | 02 |
| AST (Audio Spectrogram Transformer) | what kind of sound: music, laughter, cough... | 03, 05 |
| DeepFilterNet3, MossFormer2_SE_48K | remove noise or music from speech | 03 |
| Silero VAD | is this speech or not? | 04 |
| MMS (Massively Multilingual Speech), Uzbek adapter | which letter is said at which moment | 05, 06 |
| Vocal Burst Locator | laughs, coughs, sighs | 05 |

Running a model on audio is called **inference**. It needs a lot of calculation, so it runs on a **GPU**
(a graphics card, which can do thousands of calculations at once).

## 3. The machines

| Machine | What it is for |
|---|---|
| **Your Mac** | Editing code, git, downloading from YouTube (it has the cookies). |
| **DGX Spark** (`ssh intern@192.168.1.88`) | A powerful NVIDIA computer with a GPU. **The pipeline runs here.** Other people use it too, so the GPU is shared. |
| **ASR server** (`192.168.1.71`, ports 8201 and 8199) | Another computer that only does one thing: speech → text with our fine-tuned Whisper. 02 sends it the chunks over the network. |

**tmux** is a program on the Spark that keeps a job running after you close the terminal or your laptop.
The pipeline always runs inside tmux.

## 4. Two Python environments

A **venv** (virtual environment) is a folder with its own Python and its own libraries. We need two, because
some libraries can't live together:

- `.venv-denoise` (Python 3.11): for 02, 03, 04, 05. The denoise libraries need an old numpy (< 2).
- `.venv-nemo` (Python 3.12): for 01 and 06. NVIDIA's NeMo needs Python 3.12 and a new numpy.

`scripts/run_pipeline.sh` picks the right one for each step automatically.

## 5. How the code is organized

- **Notebooks** (`pipeline/*.ipynb`): each step is a Jupyter notebook. A notebook is a list of **cells**:
  text cells (explanations) and code cells (Python), run from top to bottom.
- **The config cell:** the second or third code cell of every notebook holds all its settings, in CAPITAL
  letters, each with a short comment. To change how a step behaves, you change a value there, not the code
  below it.
- **`pipeline/pipeline_paths.py`**: one small file that tells every notebook where to read and write.
  `RUN = "test"` means: everything goes into `runs/test/`. So one run (for example `RUN = "other"`) can never
  overwrite the real dataset.
- **Resuming:** every slow step saves its work as it goes (files like `analysis.json`, `text.json`). If the
  machine crashes, running the step again continues where it stopped instead of starting over. That is exactly
  what saved us when the Spark crashed during 06 on 2026-11-28.
- **Review pages:** most steps write an `index.html` with audio players, so you can *listen* to what the step
  did (open it in a browser).

## 6. The file formats you will see

**`metadata.json`**: the list of chunks of a dataset folder. Simplified:
```json
{
  "sample_rate": 48000,
  "podcasts": {"001": "afsus_qilmaslik_uchun_bugun_Ww1RrOeTq78"},
  "chunks": [
    {"file": "chunks/001_0001_speaker_1-0.wav", "speaker": "spk006",
     "text": "Ochib varaqlaganda uyalib qolmaslik kerak.", "duration": 2.41}
  ]
}
```
- `file`: where the wav is, inside that folder;
- `speaker`: who speaks (a label, not a real name);
- `text`: what is said;
- `duration`: length in seconds.

**Chunk names** like `001_0001_speaker_1-0.wav`:
- `001`: the podcast number (from `podcasts` in metadata.json);
- `0001`: the chunk number in that podcast (from 02);
- `speaker_1`: the speaker label the diarization gave;
- `-0`: the sentence piece number (from 05 step 5).

**RTTM** (from 01): one line per piece of speech:
```
SPEAKER afsus_qilmaslik_uchun_bugun_Ww1RrOeTq78 1 12.340 3.210 <NA> <NA> speaker_0 <NA> <NA>
```
It means: "speaker_0 talks from 12.340 s, for 3.210 s".

**Manifest** `train.txt` / `val.txt` (from 06): one line per chunk, `file|text|speaker`. This is the format
most TTS training programs read (it is called the LJSpeech / VITS style):
```
chunks/001_0001_speaker_1-0.wav|Ochib varaqlaganda uyalib qolmaslik kerak.|spk006
```

**JSON** is just a text format for lists and dictionaries; Python reads it with `json.load`.
