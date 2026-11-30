# Glossary

Every technical word used in these docs, in simple terms. Alphabetical.

| Word | Meaning |
|---|---|
| **Alignment (forced alignment)** | Finding *when* each word or letter of a known text is said in the audio. Like karaoke: the lyrics are known, alignment makes each word light up at the right moment. Used in 05 and 06. |
| **align_prob** | A score from 0 to 1 for how well a text matches its audio (the average letter probability of the alignment). Below 0.40, 06 drops the chunk. |
| **AST** | Audio Spectrogram Transformer: a model that recognises 527 kinds of sounds (music, laughter, cough, dog...). Used in 03 and 05. |
| **ASR** | Automatic Speech Recognition: speech → text. Our ASR is a Whisper model fine-tuned for Uzbek, running on a separate server. |
| **Burst (vocal burst)** | A short non-speech sound a person makes: laugh, cough, sigh, sneeze, gasp. |
| **Cache** | Results saved to a file, so they aren't computed again (`analysis.json`, `text.json`, `speakers.npz`). |
| **Chunk** | One short piece of audio (up to 30 s) with one speaker: one example for the TTS model. |
| **Clustering** | Grouping similar things. In diarization: grouping pieces of speech with similar voices into one speaker. |
| **Confidence score** | A number from 0 to 1 that says how much we can trust something. Every final chunk has one `confidence`: how sure we are that both its text and its speaker are right (see 06). |
| **Cosine similarity** | A number that says how similar two embeddings are: 1 = same direction (same voice), 0 = unrelated. |
| **Crossfade** | Joining two pieces of audio by fading one out while the next fades in (20 ms), so there is no click. |
| **CTC** | A way speech models output letters: a probability per letter every 20 ms, plus a "blank" for "no new letter". MMS is a CTC model. |
| **dB (decibel)** | A unit for "how much louder or quieter". −20 dB = 10 times quieter in amplitude; −6 dB ≈ half. |
| **dBFS** | dB relative to the loudest value a file can store (0 dBFS). We keep peaks ≤ −1 dBFS. |
| **Denoising** | Removing noise or music from speech with a model (DeepFilterNet3, MossFormer2). |
| **Diarization** | "Who speaks when": splitting a recording into who-talks-from-when-to-when. |
| **DOVER-Lap** | A tool that combines several diarization results by voting (the "consensus"). |
| **Embedding** | A list of numbers that describes something (here: a voice) so that similar things have similar lists. TitaNet gives 192 numbers per chunk. |
| **Filler** | A sound that is not a word: "eee", "mmm", "a-a", "hm". |
| **GPU** | A graphics card. It does thousands of calculations at once, so models run on it much faster than on the CPU. |
| **Hard link** | The same file shown in two folders but stored once on disk. Used for chunks that don't change. |
| **Hugging Face** | A website where people publish trained models; our models download from it. |
| **Inference** | Using a trained model on new data (not training it). |
| **kHz** | Kilohertz = thousand per second. 48 kHz = 48,000 samples per second. |
| **LUFS** | Loudness as people hear it (standard ITU-R BS.1770). Every final chunk is −23 LUFS. |
| **Manifest** | The list file a TTS trainer reads: one line per example, `file|text|speaker` (`train.txt`, `val.txt`). |
| **metadata.json** | The list of chunks of a folder, with file, speaker, text, duration and more. |
| **MMS** | Meta's Massively Multilingual Speech model; with its Uzbek adapter, it gives letter probabilities every 20 ms. Used for alignment in 05 and 06. |
| **Model** | A program that learned a skill from examples (a neural network with millions of numbers inside). |
| **Mono / stereo** | One audio channel / two (left and right). We use mono. |
| **Nemotron** | NVIDIA's diarization model, up to 8 speakers. Our reference diarization. |
| **Notebook (.ipynb)** | A file of cells (text and code) run from top to bottom. Each pipeline step is one. |
| **Nyquist limit** | A sample rate can only hold sounds up to half of it: 48 kHz → up to 24 kHz. |
| **Opus / webm** | A compressed audio format (like mp3). YouTube sends audio as Opus in a `.webm` file, at 48 kHz. |
| **Overlap** | Two people talking at the same time. |
| **Pipeline** | A chain of steps, each one's output is the next one's input. |
| **pYIN** | An algorithm that finds the pitch (how high the voice is) over time. Used in 05 to recognise steady "eee"s. |
| **Resampling** | Changing the sample rate. Upsampling (24 → 48 kHz) can't add the missing high sounds; this project never resamples the audio it keeps. |
| **Room tone** | The quiet background sound of a room. 05 uses a chunk's own room tone to fill the pause where it cut something. |
| **RTTM** | The text format of a diarization timeline: one line per piece of speech (who, start, length). |
| **Sample / sample rate** | One measurement of the sound / how many per second. |
| **Silero VAD** | A small model that says whether a 32 ms piece of audio is speech. Used in 04. |
| **Sortformer** | NVIDIA's family of diarization models; Nemotron is one, v2 and v2.1 are older 4-speaker versions. |
| **Spectrogram** | A picture of sound: time left to right, pitch bottom to top, loudness as colour. |
| **The Spark (DGX Spark)** | The NVIDIA computer where the pipeline runs (`ssh intern@192.168.1.88`). |
| **TitaNet** | NVIDIA's model that turns a piece of speech into a voice embedding (a "voice fingerprint"). |
| **tmux** | A program that keeps a job running on the Spark after you disconnect. |
| **TTS** | Text-to-speech: a model that reads text aloud. What this dataset is for. |
| **Turn** | A stretch where one person talks before another one starts. |
| **Validation set** | A small part of the dataset (`val.txt`, 2%) the model never trains on; used to test it. |
| **VAD** | Voice Activity Detection: "is someone speaking now?" |
| **venv** | A virtual environment: a folder with its own Python and libraries. We use `.venv-denoise` and `.venv-nemo`. |
| **wav** | An uncompressed audio file: a header, then the samples. |
| **WER (word error rate)** | How different two texts are: the words you must change, add or delete to turn one into the other, per word. 0 = identical. `asr_match` = 1 − WER. |
| **Whisper** | OpenAI's speech-recognition model. Ours is fine-tuned for Uzbek and runs on the ASR server. |
| **Whisper loop** | A Whisper mistake: it gets stuck and writes the same word many times ("shu shu shu shu"). 02 removes those chunks. |
