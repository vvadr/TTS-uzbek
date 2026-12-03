"""
The code of the pipeline. The notebooks call it.

Every step has its own folder: its code (<step>.py) and its settings (config.py). The settings that all steps share
(run, recordings, folders, device) are in pipeline/config.py; in the notebooks it is `config` (`C` in the older ones).
Since 2026-12-02 the notebooks of 01-05 do the work cell by cell and call the small functions of <step>.py; the later
steps still have a run() function (the old code, in the old order), until they are rewritten the same way.

    video/          00: the audio of videos as wav files (optional)
    denoise/        01: Inworld Voice Isolator on the whole recordings
    diarize/        02: who speaks when: DiariZen, then TitaNet joins the speakers that are one voice
    sounds/         03: every laugh, breath, sigh, cough... (Vocal Burst Locator, Silero VAD, AST) and its tag
    turns/          04: the pieces the ASR hears: 02's turns, the long ones cut, with context on each side
    asr/            05: the text of every piece, from the ASR servers, every word with its time and probability
    align/          06: MMS (when each word is said, numbers as words, does the text match the audio)
    chunking/       07: the final chunks (old code: cuts at the quietest moments; to be cut around words and sounds)
    speech/         08: speech or not (old code: Inworld SAVA)
    finalize/       09: TitaNet speaker scores, overall confidence, the guardrails, loudness, train / val
    speaker_check/  10: Nemotron flags the training chunks with 2+ speakers

Shared by the steps:
    common     small helpers: the recordings, files, metadata.json, the 10 ms grid
    text       numbers and symbols as Uzbek words, filler words, Whisper loops
    review     the before / after players at the end of every notebook
    metadata   how metadata.json looks: field guide, summary, notes
    steps      full.ipynb: every step as its own program, from one notebook
"""
