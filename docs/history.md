# History: what was built, tried and decided

Newest first. Each entry says *why*, so the decision isn't reopened without a reason.

## 2026-11-30: confidence scores for every chunk
- **The user's request:** apply confidence scores to every chunk.
- **What was already there:** `align_prob` (MMS text–audio fit, which drops chunks below 0.40) and the diarization votes. Whisper's own word probabilities were never requested (`word_probs=false` in 02).
- **New in 06, step 2b:** the ASR server transcribes every final chunk again with word probabilities, cached in `outputs/train/asr.json`.
  - At first every chunk got six separate scores. The user asked for **one overall score**, so `confidence` became text × speaker, where text = the geometric mean of `asr`, `asr_match` and `align`, and speaker = the mean of `voice` and `diarization`.
  - The parts are kept in `confidence_parts`, and `dataset_train/confidence.csv` lists the chunks least sure first.
  - Nothing is dropped unless `MIN_CONFIDENCE` is set.
  - The `diarization` part uses the final label; the first version had used the label from before relabeling.
- **Why scoring the final chunk:** after 05 and 06 the final audio and text differ from what 02 transcribed (fillers cut, sentence cuts), so scores from 02 would not fit.
- **The 2-recording dataset:**
  - overall confidence median: the talk 0.89, the drama 0.52;
  - 60 chunks are below 0.3, 59 of them from the drama, mostly for speaker doubt;
  - one real text error found: "Qulolmayapsizmi" where the fresh transcript has "Uxlolmayapsizmi".

## 2026-11-30: only the 2 recordings
- **What happened:** after the 48 kHz change, I asked whether to download the main dataset again and the user answered "do full", so I downloaded 31 more podcasts at 48 kHz and ran the full pipeline on 33 recordings (`runs/main48k`, 41.6 h → 29.9 h).
- **What the user wanted:** only the 2 recordings that were already there.
- **Deleted on 2026-11-30:** the 31 extra wavs and their Opus downloads, and `runs/main48k/`.
- **What is left:** the dataset is `runs/test/` (2 recordings, 48 kHz), and `pipeline_paths.py` is back to `RUN = "test"`. `docs/beginner/` uses its numbers.
- **What the full run showed:**
  - in interviews, 06's overlap rule was the biggest loss (4 h of 34.7 h);
  - the Spark crashed during 06 on 2026-11-28 and three more times on 2026-11-29 and 30, with no job of ours running (cause unknown).

## 2026-11-27: 48 kHz from input to output
- **The user's request:** keep 48 kHz at all times, because features get lost by resampling, and report any input that is not 48 kHz.
- **Found:**
  - All input was below 48 kHz: the test run's 2 audios and 32 of the main dataset's at 24 kHz, 3 at 44.1 kHz.
  - The `stt_data_collection` downloader fetches YouTube's Opus at 48 kHz but converts it to 24 kHz on purpose, for its own corpus, and deletes the original.
  - Inside the pipeline:
    - 02 upsampled to 48 kHz;
    - 03 sent music chunks 48 → 16 → 48 kHz through MossFormerGAN;
    - 06 downsampled to 24 kHz.
- **Changed:**
  - `pipeline_paths.SAMPLE_RATE = 48000` and `check_sample_rate` (01 and 02 stop on another rate).
  - 00 keeps the video's rate and makes the audio mono.
  - 02 and 06 never resample.
  - 03 uses **MossFormer2_SE_48K** (ClearerVoice) for music instead of MossFormerGAN_SE_16K:
    - it works at 48 kHz itself;
    - it is about 6 times faster on the Spark's GPU;
    - it removed about as much as DeepFilterNet3 on 6 music chunks.
  - `scripts/download_48k.py` downloads format 251 and decodes it to 48 kHz mono, with no resampling.
- **Result:**
  - The test run's audios were downloaded again: 48 kHz, with content up to 20 kHz (the 24 kHz files stopped at 12 kHz).
  - The whole test run was redone from 01. The 24 kHz run is in `backups/2026-11-27_test_v2_24k/`.
- **Not used:** MossFormer2_SR_48K (super-resolution). It would invent the 12–24 kHz band of 24 kHz files instead of recovering it.

## 2026-11-27: several diarization systems, consensus chunking, fix instead of drop
- **01** runs four diarization systems:
  - Nemotron-3-Diarization;
  - streaming Sortformer 4spk v2;
  - streaming Sortformer 4spk v2.1;
  - NeMo's clustering diarizer (MarbleNet VAD + TitaNet + spectral clustering).

  **DOVER-Lap** combines them into a `consensus`. pyannote was not available: its models need a Hugging Face login.
- **Reference:** the plan was to cut by the consensus. On the test series (a drama, 8+ actors, music) that failed:
  - the 4-speaker models merged actors;
  - the unguided clustering called everything one speaker, because its VAD took the music for speech (39 min instead of 23);
  - the consensus came out with 4 speakers.

  So **02 keeps cutting by Nemotron** (`DIARIZATION = "nemotron"`), the only system built for 8 speakers.
- **Clustering is guided:** it takes Nemotron's speech regions and speaker count, and TitaNet clustering decides who is who.
- **Agreement:** measured many-to-one, so merging isn't punished. 1.0 on the podcast, 0.42–0.84 on the series, so the series' speaker labels are genuinely uncertain.
- **06** checks every final chunk against the other three systems:
  - **Mixed speakers:** a majority hears another speaker alone inside the chunk, and it is dropped.
  - **Doubted label:** a majority doubts the label. Then the voice decides: TitaNet on the *denoised* chunk, against speaker voices averaged over confirmed chunks only. The chunk is kept, relabeled, or dropped only when the voice is too close to call.
  - **Small speakers** are kept (`MIN_SPEAKER_MIN = 0`).
- Why: the user found the dataset shrank too aggressively (test run: 110.8 → 68.4 min). Most of that was music and silence, but about 8 min of speech was dropped, and part of it could be fixed instead.
- `scripts/run_pipeline.sh` runs 01–06 headless, each notebook with its kernel; `run_notebook.py --save` writes the printed output into the notebooks.

## 2026-11-26: the `pipeline/` folder, 05 step 5, 06
- **Folder:** the notebooks to run were copied into `pipeline/`, numbered 00–06 in run order. `src/data_preprocessing/` keeps the older copies with the main run's outputs.
- **Paths and repeats:**
  - `pipeline_paths.py` (`RUN`, `AUDIOS`) keeps test runs apart from the main dataset. Before it, running 08 on new audio would have deleted the main `dataset_clean` (same chunk names).
  - Repeated work removed:
    - 02 reuses the step-2 text of short turns instead of sending them to the ASR server again (179 chunks; 178 came back identical);
    - 05 no longer runs Silero, which it never used;
    - dropped chunks are hard links, not copies.
- **`.venv-nemo`:** Python 3.12 for NeMo (01, later 06). NeMo needs ≥ 3.12, and `.venv-denoise` must stay on numpy < 2.
- **05 step 5, sentence chunks:** 02 cut turns longer than 29.5 s at a pause, often mid-sentence, and about 30% of chunks ended mid-sentence. Step 5 joins a speaker's consecutive chunks and cuts only at sentence ends with a pause ≥ 0.5 s. Long speech without such a pause keeps its old cuts. On the test run, chunks ending a sentence went from 70% to 90%.
- **06 finalize:**
  - numbers and symbols written as Uzbek words, with MMS picking the reading the audio matches;
  - the text–audio match (`align_prob`);
  - TitaNet speaker merge and check;
  - −23 LUFS, 24 kHz, and `train.txt` / `val.txt`.
- **Vocal Burst Locator v2** (LAION) was added to 05 to find laughs, coughs, sneezes and sighs, including quiet ones; AST names them. Breaths are kept.
- **GigaAM** (v3 and Multilingual) was tried as an ASR that keeps fillers. It dropped most of them, wrote "mhm" in Cyrillic, and v3 is Russian-only. It was rejected and deleted.
- **Kaggle** was considered: its limits (T4/P100, ~30 GPU h a week, 20 GB output) fit 05, but moving 12 GB each way costs more than it saves. Not used.

## 2026-11-26: 09 non-speech, fillers
- **09** (now 04) scores chunks with Silero VAD and moves out those with < 0.3 s speech, or speech on < 20% of the chunk.
- **Fillers** ("hm", "a-a", "ee", "mhm"), written or not, should not be learned by the TTS:
  - `scripts/flag_fillers.py` listed the written ones (67 filler-only, 530 with fillers);
  - 10 (now 05) does it properly: MMS forced alignment, then each unwritten sound between words is typed by what MMS hears in it, pitch steadiness (pYIN), AST and the burst locator;
  - fillers are cut from audio *and* text, and filler-only chunks are dropped.

## 2026-11-25: denoising (08, now 03)
- Measured per chunk: AST "Music" probability, and the steady background in the pauses (DeepFilterNet3 finds the pauses). DNSMOS was rejected by the user (download).
- Before/after samples of DeepFilterNet3 and MossFormerGAN. The user chose **MossFormerGAN for music** (below 7 kHz, DFN3 above) and **DeepFilterNet3 for noisy** chunks.
- Main dataset: 9,736 chunks, 38.4 h. 8,040 kept their original audio, 1,290 went through DFN3 and 406 through MossFormerGAN. It ran on the Spark (~2.6 h), and `dataset/` there was deleted afterwards.
- Lessons:
  - MossFormerGAN's `torch.angle` fails on MPS, so its forward pass was rewritten without complex numbers;
  - the MPS cache grows unless emptied after each chunk;
  - DFN3 removes a lone "hm", so chunks where a model removed more than it kept are left out.

## 2026-11-20 to 24: chunking and transcription
- **Diarization:** NeMo Nemotron-3-Diarization (streaming Sortformer).
- **First chunking** (`05_chunks` + `06_dataset`) cut by diarization plus old word alignments. It was replaced by `07_chunk_transcribe_dataset` (now 02), which:
  - transcribes every chunk on its own, so its text is exactly what is in its wav;
  - merges a speaker's turn across short interruptions;
  - drops Whisper loops and empty transcripts.
- **Mel-Band RoFormer** vocal separation + dereverb (`chunk_clean.ipynb`) was tried and **dropped**: 32 of 36 suspicious chunks came out practically unchanged, at ~1.7 h of compute. Don't propose source separation again without a new reason.

## Still open
- The main dataset hasn't been through 05 (finished) and 06. Its 02 outputs (`outputs/chunks/`) and RTTMs are on the Mac, and 06's diarization check needs them on the Spark. Its diarization would also need the new systems (01) for the consensus check.
- **Transcription errors** beyond what `align_prob` catches. Option: a second ASR to compare against.
- **pyannote** as a fifth diarization system, if a Hugging Face login is added.

## 2026-11-30: pipeline v2 (score only, Nemotron, Inworld models)
- **Why:** an audit of v1's chunking found that 02's `split_points` forced the smallest number of pieces, so long turns were cut on a fixed 29.5 s grid. The podcast was one 2,583 s turn: 85 of its 88 chunks were exactly 29.5 s, none of the 87 cuts was in a pause, and 73 of 146 podcast training chunks (25.8 min) kept a mid-word cut inside, with a volume dip at the join and broken words ("Choyingizni dam Leng", "informatsiya atsiya"). Other findings: split candidates came only from diarization gaps (25 in 43 min); "short" turns were judged with their surrounding pauses; pauses up to 3 s stayed inside chunks; cached turns did not record which diarization made them.
- **What the user asked for:** only Nemotron 3 Diarization; Inworld Voice Isolator for denoising; Inworld SAVA for speech / non-speech; the Vocal Burst Locator; a confidence score at every stage in the metadata; no decision making (score only: nothing dropped, cut out, relabelled or merged by rules); clean code (settings in `pipeline/config.py`, code in `pipeline/tts_data/`, notebooks without notes).
- **Design:** the Voice Isolator runs on whole recordings (no chunk-edge artifacts, no music/noise classification); SAVA runs on the clean recording and gives the pauses and end-of-turn probabilities the chunker cuts at; Nemotron (on the original audio) gives the speaker and its frame probabilities. Chunks end at speaker changes and pauses over 1 s, and long speech is cut at its best pause without a forced piece count.
- **Checked before choosing:** both Inworld packages are pure Python (`torch>=2.1`), Apache-2.0 for code and weights, weights on Hugging Face without a login, and they install into `.venv-denoise` with `--no-deps` without changing torch or numpy. SAVA gives only P(speech) and P(turn ended), no class names for music or laughter.
- v1's outputs of the test run: `backups/2026-11-30_before_rechunk/` on the Spark; v1's notebooks: `pipeline/old/`.

## 2026-11-30 (afternoon): chunk edges fixed, diarization on the clean audio
- **What was wrong** in the first v2 run (the user: "chunks are completely wrong"):
  - **001 (podcast):** SAVA's pauses are not silent. In the clean audio they are only 11 dB under speech (the original is just as loud there, so the Voice Isolator kept them as voice), unvoiced, and the ASR finds no words in them: breaths of a close-miked speaker. 04 put every edge 0.2 s into a pause (or at its middle) without looking at the audio, so 71% of the cuts inside long speech were within 10 dB of speech level, through a breath, and the next chunk started with a fragment ("I hozirgi", "Da, iyundan").
  - **002 (drama):** the original has loud music between the lines (-9.6 dB under speech; the clean audio is silent there). Nemotron, run on the original, gave a speaker to only 75% of SAVA's speech. The rest was labelled with the argmax of near-zero probabilities, usually `speaker_0` (24 chunks, median confidence 0.07; the real speaker_0 has 0.2 min). 166 chunks had no diarized speaker at all; 42 transcripts have Whisper's dash for a second speaker.
- **Fix (04):** edges go to silence measured on the clean audio (`SILENCE_DB` under the speech level): from the speech out to the first silent frame (past a breath, at most `MAX_EDGE_SEC`), keeping up to `EDGE_PAD_SEC` of it; a cut with no pause moves to the quietest frame within `CUT_SEARCH_SEC`; forced cuts go to the quietest frame; the pause chosen to split long speech also scores its silence (`QUIET_WEIGHT`). Speech Nemotron gives to nobody takes the nearest labelled speaker of the same run, or is `<num>_unknown`. The boundaries score now includes the level at the edges (`edge_db`).
  - Dry run on the same inputs: 001 pause edges within 10 dB of speech 60% -> 2% (median -9 -> -30 dB); 002 speaker-change edges 25% -> 11%.
- **Diarization on the clean audio** (`DIAR_ON_CLEAN`, notebooks renumbered: 01 denoise, 02 diarize): 002 coverage of SAVA's speech 75% -> 83%; of the 42 two-speaker transcripts, Nemotron sees two speakers in 10 instead of 1. 001 is unchanged (one speaker).
- `scripts/run_notebook.py` now puts the review players into the notebook in headless runs too.
- Backup of the first run, its code and notebooks: `backups/2026-11-30_before_chunk_fix/` on the Spark.
- Code check after the run (the user: "if there is any error with the code, update"): a chunk whose speech starts at
  the recording's first frame got start -1 (its audio sliced from the end of the recording); fixed (not hit by the 2
  recordings: their first chunks start at 0.68 s and 16.24 s). 04 now stops when the diarization was made from the
  other audio than `DIAR_ON_CLEAN` asks for; `diarize.run` no longer fails with no recordings. Checked with a fuzz test
  of 04's plan (400 random recordings: bounds, no overlap, length limit, scores 0-1) and unit checks of text, asr,
  finalize (unknown speaker), diarize and run_notebook.

## 2026-11-30 (evening): clean speech only, strict guardrails, readable metadata
- **15:02:59-15:03:19: `runs/test/` and all of `backups/` on the Spark were deleted** (not by Claude, whose commands only
  read; cause unknown). The raw audios and the code survived; the run must be redone from 01 (~45 min). The v1 outputs,
  the first v2 run and the `.venv-denoise` package list from before the Inworld install are lost.
- **What the user found:** 03's "speech" player (the clean audio with what SAVA calls not speech muted) sounded perfectly
  clean, but the training chunks were not: score only had never removed anything. Measured before the deletion: inside
  the training chunks, 001 had 3.7 min of audible non-speech (breaths, a median 5 dB under speech) and 002 1.6 min
  (laughs, effects); 20 chunks had a filler in the text; 07 raised 22 quiet chunks by more than 15 dB.
- **The user's rule:** "strict guardrails meaning that train must contain clean speech as it was displayed in the player".
  - 04 silences what SAVA calls not speech inside every chunk (`MUTE_NON_SPEECH`, 10 ms fades); 05-07 hear only speech.
    The boundaries score is measured after the muting, the denoise score under the speech.
  - 07 guardrails (`config.py`): text, known speaker, no Whisper loop, no fillers, no unreadable characters, no second
    speaker in the transcript, voice not closer to another speaker, >= 1 s, no overlap, no burst left in the speech, and
    minimum confs for diarization 0.5, speech 0.7, boundaries 0.5, denoise 0.5, asr 0.7, align 0.5, speaker 0.3.
    `dataset_train/` holds only the chunks that pass; the others keep their reasons (`excluded`, `excluded.csv`).
  - Not handled: fillers that Whisper did not write and SAVA calls speech (no way to find them yet).
- **Readable metadata** (`tts_data/metadata.py`): field guide and summary at the top; per chunk `time`, `weakest`, `notes`;
  labelled `cut`, `edge_db`, `numbers`, `regions`; small objects on one line.
- Checked without real data (it was deleted): the chunking fuzz test, unit checks, and 07 end to end on made-up chunks
  (each guardrail gives its reason, `dataset_train/` holds only passing chunks, the player page is made).

## 2026-11-30 (evening): the code rewritten for a junior reader, same results
- The user (a junior) asked for "the whole code like a beginner but the same outcomes", with more spaces and blank lines.
  `pipeline/config.py`, every module of `pipeline/tts_data/`, `scripts/run_notebook.py` and `scripts/run_pipeline.sh`
  were rewritten: a plain-English docstring per module (what it does, what it writes), one function per step with a
  descriptive name (`find_speech`, `label_speakers`, `split_stretch`, `place_edges`, ...), long variable names, plain
  loops, comments before blocks. `RES` is now `common.FRAMES_PER_SECOND`. The notebooks did not change.
- Proof that nothing else changed (the old code kept as a reference copy):
  - config: all 75 settings identical;
  - chunking: old vs new plans and scores identical on 400 random recordings (22,908 chunks);
  - text: identical on 20,000 random texts, 5,000 loop tests and every number up to 3,000;
  - 04 -> 05 -> 06 -> 07 and every player on a made-up run (models replaced by stand-ins): all 116 files identical
    (asr.json only in key order, the made-up float wavs only in their header timestamp).
- Also fixed on the way: review.denoise made an unused 1 GB copy of each recording.
