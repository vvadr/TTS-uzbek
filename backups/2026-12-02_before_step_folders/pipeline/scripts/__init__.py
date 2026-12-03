"""
The code of the pipeline. The notebooks only call it.

Every stage is one module with a run() function. In the notebooks, `C` is config.py (all the settings).

    common     small helpers: the recordings, files, metadata.json, the 10 ms grid
    denoise    01: Inworld Voice Isolator on the whole recordings
    diarize    02: Nemotron 3 Diarization (on the denoised recordings) -> who speaks when
    speech     03: Inworld SAVA: where the speech is, and where a speaker's turn ends
    chunking   04: cuts the chunks at the quietest moments, silences what is not speech, first scores
    asr        05: the text of every chunk, from the ASR servers, with word probabilities
    text       numbers and symbols as Uzbek words, filler words, Whisper loops
    align      06: MMS (numbers as words, does the text match the audio) and the Vocal Burst Locator
    finalize   07: TitaNet speaker scores, overall confidence, the guardrails, loudness, train / val
    review     the before / after players at the end of every notebook
    metadata   how metadata.json looks: field guide, summary, notes
    steps      full.ipynb: every step in its own venv, from one notebook
    video      00: the audio of videos as wav files (optional)
"""
