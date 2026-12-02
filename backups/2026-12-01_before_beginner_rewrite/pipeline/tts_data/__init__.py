"""The code of the pipeline notebooks. Each stage is one module with a run(C, ...) function; C is config.py.

common     inputs, files, metadata, the 10 ms grid
denoise    01: Inworld Voice Isolator on whole recordings
diarize    02: Nemotron 3 Diarization (on the denoised recordings) -> RTTM + speaker probabilities
speech     03: Inworld SAVA speech / end-of-turn curves
chunking   04: chunks cut at the quietest points of the pauses, with diarization, speech, boundary and denoise scores
asr        05: transcription by the ASR server, with word probabilities
text       numbers and symbols as Uzbek words, fillers, Whisper loops
align      06: MMS reading choice and forced alignment, Vocal Burst Locator
finalize   07: TitaNet speaker scores, overall confidence, loudness, manifests
review     before / after players at the end of every notebook (01-07)
metadata   how metadata.json reads: field guide, summary, notes
steps      full.ipynb: every step in its own venv, from one notebook
video      00: audio of videos as wavs (optional)
"""
