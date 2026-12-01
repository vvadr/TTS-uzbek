# Results of the runs

## The dataset: `runs/test`, 2 recordings, 110.8 min of raw audio
**The current result is pipeline v2 (2026-11-30), at the end of this file:** `runs/test/dataset_train/` on the Spark, 952 chunks, 77.9 min, 48 kHz, score only (nothing dropped). Versions 1-3 below are pipeline v1.
A full run of 33 recordings (`runs/main48k`, 41.6 h → 29.9 h) was made on 2026-11-27/30 and deleted on 2026-11-30: the user wants only these 2 recordings.
- `neyrobiologiya_va_qaysi_kunlik` (43.1 min): a podcast monologue, 1 speaker, clean.
- `shaytanat_qism_milliy_serial` (67.7 min): a TV drama episode with 8+ actors, a music bed and sound effects.

### Diarization agreement (01, 2026-11-27)
Many-to-one agreement with Nemotron, the reference (1.0 = the same split of the speech):

| System | Podcast: speakers | Podcast: agreement | Series: speakers | Series: speech | Series: agreement |
|---|---|---|---|---|---|
| nemotron | 1 | — | 8 | 22.7 min | — |
| sortformer_v2 | 1 | 1.0 | 4 | 23.1 min | 0.57 |
| sortformer_v2_1 | 1 | 1.0 | 4 | 24.0 min | 0.42 |
| clustering (guided) | 1 | 1.0 | 8 | 22.7 min | 0.64 |
| consensus (DOVER-Lap) | 1 | 1.0 | 8 | 23.6 min | 0.69 |

- **Unguided clustering** heard the series as 1 speaker with 39.1 min of "speech", because its VAD took the music for speech.
- **The first consensus**, built with the unguided clustering and greedy label mapping, had 4 speakers.
- **On the 48 kHz audio** (version 3): the podcast is the same; on the series, Nemotron has 8 speakers in 21.3 min of speech, and the systems agree 0.47–0.80.
- **Reading:** the podcast's speaker is certain. The series' speaker labels are uncertain for about half of its speech, so 06 checks every chunk and lets the voice decide where the systems doubt.

### Version 1 (2026-11-26): Nemotron only, before the diarization check
110.8 min → **68.4 min** (62%) in `dataset_train/`: 517 chunks, 7 speakers. That `dataset_train` is kept in `~/projects/tts/backups/2026-11-27_before_diar_ensemble/dataset_train_v1/`.

| Stage | Removed | Left |
|---|---|---|
| raw audio | — | 110.8 min |
| 01–02: outside speech turns (music, effects, pauses > 3 s); 43 short interjections, 15 empty transcripts, 2 Whisper loops | 28.7 min | 82.1 min, 430 chunks |
| 03: 22 chunks where the denoiser removed more than it kept | 1.2 min | 80.9 min |
| 04: 4 without speech, 2 mostly not speech | 0.3 min | 80.6 min |
| 05: 2 chunks dropped, 1.3 min of fillers / bursts / coughs / laughs cut from 120 chunks | 1.7 min | 78.9 min, 400 chunks |
| 05 step 5: silence at the edges trimmed to 0.2 s, 15 pieces < 1 s | 5.8 min | 73.1 min, 596 chunks |
| 06: wrong speaker 25, text ≠ audio 38, speakers < 1 min 14, overlap 2 | 4.7 min | **68.4 min, 517 chunks** |

- **Per audio:** the podcast kept 42.1 of 43.1 min (98%); the series kept 26.4 of 67.7 min (39%).
- **Speech:** about 8 min was dropped for quality (≈ 10% of the speech); the rest of the loss is music and silence.

### Version 2 (2026-11-27): 4 diarization systems, check with relabeling, small speakers kept, text from ASR 8201
From the 24 kHz audio (now in `backups/2026-11-27_test_v2_24k/`): 110.8 min → **68.2 min** (62%), 503 chunks, 8 speakers, 493 train / 10 val. The run took 34 min (02 at 14:45 → 06 at 15:19). An earlier pass on the 8199 text, stopped in 05, is kept in `backups/2026-11-27_test_asr8199/`.

| Stage | Removed | Left |
|---|---|---|
| raw audio | — | 110.8 min |
| 01–02: outside speech turns (music, effects, pauses > 3 s); 44 short interjections, 13 empty transcripts, 3 Whisper loops | 28.7 min | 82.1 min, 430 chunks |
| 03: 22 chunks where the denoiser removed more than it kept | 1.3 min | 80.9 min, 408 chunks |
| 04: 7 chunks with too little speech | 0.4 min | 80.5 min, 401 chunks |
| 05: 2 chunks dropped (filler only, untranscribed speech); fillers, bursts, laughs and coughs cut | 1.8 min | 78.7 min, 399 chunks |
| 05 step 5: silence at the edges trimmed to 0.2 s, 14 pieces < 1 s | 5.8 min | 72.9 min, 589 chunks |
| 06: text ≠ audio 41 (1.5 min), uncertain speaker 34 (1.8 min), mixed speakers 9 (1.2 min), overlap 2 (0.3 min) | 4.7 min | **68.2 min, 503 chunks** |

**Per audio:** the podcast kept 42.1 of 43.1 min (98%); the series kept 26.1 of 67.7 min (39%).

**Speech vs silence:** the speech dropped for quality (03 to 06) is about 8 min. The rest of the loss is music, effects and silence: 28.7 min in 01–02 and 5.8 min in step 5.

**06 diarization check:**
- 589 chunks were checked against clustering, Sortformer v2 and v2.1.
- For 163 of them, most systems disagree with the speaker label. Those 163 ended up as:

  | Outcome | Chunks |
  |---|---|
  | kept: the voice confirms the label | 49 |
  | **relabeled** to the speaker whose voice they are closer to | 66 (4.6 min) |
  | dropped as `uncertain_speaker` | 34 |
  | dropped earlier for another reason | the rest |
- The relabels are decided by TitaNet alone and have not been checked by ear. Listen to `outputs/train/review/index.html`. With `RELABEL = False`, these chunks would be dropped instead.
- 9 chunks dropped as mixed speakers, 2 for overlap.

**Compared with v1:**
- The total is the same (68.2 vs 68.4 min).
- Small speakers are now kept: `002_speaker_0` has 0.4 min.
- Wrong-speaker chunks are now relabeled or dropped as uncertain, depending on how clear the voice is, instead of all being dropped.
- The text comes from ASR 8201; v1's came from 8199. The two differ on 2.4% of the words on the podcast and 8.9% on the series (see `docs/changes.md`).

**Speakers in `dataset_train/`:**

| Speaker | Min | Chunks | Labels |
|---|---|---|---|
| spk000 | 42.1 | 145 | 001_speaker_0 |
| spk001 | 5.2 | 86 | 002_speaker_2, 002_speaker_4 |
| spk002 | 7.4 | 88 | 002_speaker_1 |
| spk003 | 5.9 | 67 | 002_speaker_6 |
| spk004 | 2.3 | 45 | 002_speaker_3 |
| spk005 | 1.6 | 25 | 002_speaker_5 |
| spk006 | 3.3 | 40 | 002_speaker_7 |
| spk007 | 0.4 | 7 | 002_speaker_0 |

### Version 3 (2026-11-27): 48 kHz from input to output
The same two videos, downloaded again as YouTube's Opus at 48 kHz (content up to 20 kHz); 01–06 run again from scratch, with MossFormer2_SE_48K for music. 110.8 min → **66.0 min** (60%) in `dataset_train/`: 506 chunks, 9 speakers, 495 train / 11 val. **Every wav is 48 kHz**: all 506 were checked, and none was resampled. The run took 23 min (15:57 → 16:20); 03 took 3.6 min instead of 17.

| Stage | Removed | Left |
|---|---|---|
| raw audio (48 kHz) | — | 110.8 min |
| 01–02: outside speech turns (music, effects, pauses > 3 s); 34 short interjections, 15 empty transcripts | 30.2 min | 80.6 min, 436 chunks |
| 03: 19 chunks where the denoiser removed more than it kept | 0.9 min | 79.7 min, 417 chunks |
| 04: 5 chunks with too little speech | 0.4 min | 79.4 min, 412 chunks |
| 05: 2 chunks dropped; fillers, bursts, laughs and coughs cut | 1.6 min | 77.7 min, 410 chunks |
| 05 step 5: silence at the edges trimmed to 0.2 s, short pieces | 6.1 min | 71.7 min, 604 chunks |
| 06: uncertain speaker 55 (2.7 min), text ≠ audio 31 (1.1 min), mixed speakers 10 (1.6 min), overlap 2 (0.2 min) | 5.6 min | **66.0 min, 506 chunks** |

**Per audio:** the podcast kept 42.1 of 43.1 min (98%); the series kept 24.0 of 67.7 min (35%).

**High band:** the 12–20 kHz level relative to 1–4 kHz is a median of −19.7 dB on the podcast and −42.9 dB on the series, where denoising takes out the music bed. The 24 kHz version had nothing above 12 kHz.

**Compared with version 2 (24 kHz):** 2.2 min less.
- In 01–02, 1.5 min less: on the 48 kHz copy, Nemotron hears 21.3 min of speech in the series instead of 22.7.
- In 06, 0.9 min less: 55 uncertain speakers instead of 34.
- 69 chunks were relabeled (4.2 min), against 66.
- `002_speaker_4` stays its own speaker: the voices were not merged this time.

## Pipeline v2 (2026-11-30, 14:29-14:37 on the Spark, with the chunk-edge fix)
01 denoise and 03 SAVA were the user's run of 13:08-13:56 (Voice Isolator 3x real time: 828 s for 001, 1301 s for 002).
02 Nemotron on the clean audio, 04-07 rerun after the fix (see history.md). Score only: every chunk is kept, with its scores.

| | 001 podcast | 002 drama | total |
|---|---|---|---|
| SAVA speech | 38.3 of 43.1 min | 26.9 of 67.7 min | |
| chunks (first v2 run, broken edges) | 211 | 792 | 1003, 77.7 min |
| **chunks now** | **226, 42.4 min** | **726, 35.5 min** | **952, 77.9 min** |
| length 10/50/90 % | 3.8 / 11.9 / 17.8 s | 0.8 / 2.0 / 6.5 s | longest 19.4 s |
| edges at a pause within 10 dB of speech (first run → now) | 60% → 2% | speaker changes 25% → 9% | |
| speakers | 1 (+1 `unknown` chunk) | 8 + `002_unknown` (87 chunks, 2.6 min) | |
| empty transcripts (not in the manifests) | 0 | 70 (83 before) | |
| transcripts with a dash (two people) | 0 | 36 (42 before) | |

- `train.txt` 865, `val.txt` 17 chunks; all 952 wavs 48 kHz 16-bit at -23 LUFS.
- Medians of the stage confs: diarization 0.79, speech 0.97, boundaries 0.79 (now measures the level at the edges, so it
  is stricter than the first run's 0.91), denoise 0.98, asr 0.96, align 0.76, bursts 0.79, speaker 0.51; confidence
  median 0.72 (`unknown` chunks: 0.16-0.18).
- Time: 02 0.4 min, 04 0.1 min, 05 4.1 min (all 952 by 8201), 06 2.9 min, 07 0.2 min.
- The first v2 run (1003 chunks) and its code are in `backups/2026-11-30_before_chunk_fix/` on the Spark.

## Clean speech only, strict guardrails (2026-11-30, 15:29-16:12 on the Spark, tmux)
All of 01-07 from scratch (the earlier outputs had been deleted), with non-speech muted inside the chunks (04) and the
07 guardrails at their first settings. 01 denoise 35.4 min (001 828 s, 002 1294 s), 02 0.4, 03 0.1, 04 0.1,
05 4.0 (all 952 by 8201), 06 2.9, 07 0.2 min.

| | chunks | minutes |
|---|---|---|
| cut by 04 | 952 | 77.9 |
| **pass every guardrail: `dataset_train/`** | **283 (train 277, val 6)** | **27.4** |
| left out (reasons in `dataset_train/excluded.csv`) | 669 | 50.5 |

- Training minutes per speaker: 001_speaker_0 14.4; 002: speaker_5 3.3, speaker_1 2.4, speaker_4 2.1, speaker_2 1.7,
  speaker_7 1.5, speaker_6 1.0, speaker_3 0.8, speaker_0 0.3. Confidence of the training set: median 0.856.
- Reasons (chunks; in brackets, chunks with only that reason): voice closer to another speaker 221 (56), vocal burst
  left in the speech 213 (85), an edge cuts through speech 202 (70), text does not match the audio 188 (13), voice does
  not match the speaker 151 (9), too short 137 (14), Whisper unsure 116 (2), speaker unknown 88 (22), Nemotron unsure
  78 (14), no text 77, much noise or music under the speech 54 (5), SAVA unsure 53, two speakers in the transcript 42
  (10), filler words 15 (3), two speakers at once 15, Whisper loop 1.
- 001 (the podcast, one speaker) keeps 79 of 225 chunks: the burst and edge guardrails remove most of the rest.
- The rewritten (beginner) code redid 04-07 from this run's caches: all 953 + 288 files byte-identical.
