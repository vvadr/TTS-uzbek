# The TTS dataset pipeline, explained for beginners

> **This page describes pipeline v1 (until 2026-11-30).** The current pipeline (Nemotron only, Inworld Voice Isolator and SAVA, score only) is in `pipeline/README.md`; v1's notebooks are in `pipeline/old/`.

This folder explains, in simple words, what this project does and how its code works. You don't need to know
machine learning or audio to read it. Start here, then read the files in order.

## What are we building?

We want to train a **TTS model** (text-to-speech): a program that gets a sentence in Uzbek and *speaks* it,
in a natural human voice.

To learn this, a TTS model needs **examples**: thousands of short recordings of one person saying one sentence,
each with the exact text of what is said. For example:

| audio file | text | speaker |
|---|---|---|
| `chunks/001_0001_speaker_1-0.wav` | Ochib varaqlaganda uyalib qolmaslik kerak. | spk006 |
| `chunks/001_0002_speaker_0-0.wav` | Hayotingizni oxirida afsus qilmang. Buning uchun nima qilish kerak? | spk010 |

This table is the **dataset**. The model listens to every file, reads its text, and slowly learns how letters
turn into sounds, and how each speaker's voice sounds.

The examples must be **clean**:
- every recording has **one person** talking;
- no music, no noise, no "eee", "mmm", laughs or coughs;
- the text matches the audio **exactly**, word for word;
- every file has the same loudness and the same audio quality (48 kHz).

Every mistake in the examples, the model learns too. If a recording has music behind the voice, the model
learns to make music. If the text says "100" but the person says "yuz", the model gets confused.

## Where does the audio come from?

From Uzbek **podcasts and videos on YouTube**. A podcast is 30 minutes to 3 hours of 1–4 people talking. That is
great material, but it is not a dataset yet: it is long, several people talk, there is intro music, people say
"eee", laugh, talk over each other, and there is no text.

So the **pipeline** turns long recordings into clean examples. A pipeline is a chain of steps: the output of one
step is the input of the next.

## The pipeline in one picture

```
YouTube podcast (1-3 hours, several people, no text)
   │
   │  download (scripts/download_48k.py)            → one long .wav per podcast, 48 kHz
   ▼
01  Diarization       "who speaks when?"            → a timeline: speaker A 0:00-0:12, speaker B 0:12-0:15, ...
   ▼
02  Chunk + transcribe cut into short pieces,       → chunks (≤ 30 s, one speaker) + their text
                       turn speech into text
   ▼
03  Denoise           remove music and noise        → cleaner chunks
   ▼
04  Remove non-speech throw away chunks that        → only chunks with real speech
                       have no speech in them
   ▼
05  Remove fillers    cut out "eee", "mmm", laughs, → clean chunks, cut at the ends of sentences
                       coughs; cut at sentence ends
   ▼
06  Finalize          check speakers again, write   → dataset_train/: the dataset to train on
                       numbers as words, same loudness,
                       split into train / validation
```

Each step is one **Jupyter notebook** in the folder `pipeline/` (`01_diarization.ipynb`, `02_chunk_transcribe.ipynb`, ...).

## What came out

The dataset is made from **2 recordings**, downloaded from YouTube at 48 kHz:
- `neyrobiologiya_va_qaysi_kunlik` (43.1 min): a talk with 1 speaker, clean;
- `shaytanat_qism_milliy_serial` (67.7 min): a TV drama episode with 8 actors, background music and sound
  effects.

| | minutes of audio | pieces |
|---|---|---|
| the 2 recordings at 48 kHz | 110.8 min | 2 long files |
| after 02 (chunks with text) | 80.6 min | 436 chunks |
| after 03 and 04 (denoised, non-speech removed) | 79.4 min | 412 chunks |
| after 05 (fillers cut, sentence chunks) | 71.7 min | 604 chunks |
| **after 06: the training set** | **66.0 min** | **506 chunks, 9 speakers** |

The talk kept 42.1 of its 43.1 minutes (98%). The drama kept 24.0 of 67.7 (35%): most of it is music, effects
and silence between lines, which are not speech.

The result is on the DGX Spark in `~/projects/tts/runs/test/dataset_train/`.

## Read in this order

1. [basics.md](basics.md): the few ideas you need first (what digital audio is, sample rate, what a "model" is,
   the machines, the file formats).
2. [01_diarization.md](01_diarization.md): who speaks when.
3. [02_chunk_transcribe.md](02_chunk_transcribe.md): cutting into chunks and getting the text.
4. [03_denoise.md](03_denoise.md): removing music and noise.
5. [04_remove_non_speech.md](04_remove_non_speech.md): removing chunks without speech.
6. [05_remove_fillers.md](05_remove_fillers.md): removing "eee", laughs, coughs; sentence chunks.
7. [06_finalize.md](06_finalize.md): the last checks and the training set.
8. [running.md](running.md): how to run everything, and the helper scripts explained.
9. [glossary.md](glossary.md): every technical word, in one place.

Every step file has the same parts:
- **In one sentence**;
- **Why we need it** (the problem, often with an everyday comparison);
- **In and out** (which folders it reads and writes);
- **How it works, step by step**;
- **The code, explained** (the important pieces of real code, line by line);
- **Settings you can change**;
- **How to check its work**;
- **Numbers from your dataset** (the 2 recordings).

The more technical docs, for when you know the basics, are one folder up: `docs/pipeline.md`, `docs/data.md`,
`docs/environments.md`, `docs/history.md`, `docs/results.md`.
