"""
The code of the pipeline. The notebooks only call it.

Every step has its own folder: its code (<step>.py, with a run() function) and its settings (config.py). The settings
that all steps share (run, recordings, folders, device) are in pipeline/config.py; in the notebooks it is `C`.

    video/          00: the audio of videos as wav files (optional)
    denoise/        01: Inworld Voice Isolator on the whole recordings
    diarize/        02: who speaks when: Nemotron 3 Diarization (diarize.py) or DiariZen (diarizen.py, also used by 08)
    speech/         03: Inworld SAVA: where the speech is, and where a speaker's turn ends
    chunking/       04: cuts the chunks at the quietest moments, silences what is not speech, first scores
    asr/            05: the text of every chunk, from the ASR servers, with word probabilities
    align/          06: MMS (numbers as words, does the text match the audio) and the Vocal Burst Locator
    finalize/       07: TitaNet speaker scores, overall confidence, the guardrails, loudness, train / val
    speaker_check/  08: a second diarization model flags the training chunks with 2+ speakers

Shared by the steps:
    common     small helpers: the recordings, files, metadata.json, the 10 ms grid
    text       numbers and symbols as Uzbek words, filler words, Whisper loops
    review     the before / after players at the end of every notebook
    metadata   how metadata.json looks: field guide, summary, notes
    steps      full.ipynb: every step as its own program, from one notebook
"""
