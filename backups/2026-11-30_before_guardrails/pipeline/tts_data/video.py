"""00 (optional): the audio of every video in data/videos/ as a mono wav in data/raw_audios/, at the video's own rate.

Nothing is resampled. The pipeline needs C.SAMPLE_RATE (48 kHz): a video with other audio is reported, and the
stages stop on it; find a 48 kHz source for it instead (scripts/download_48k.py for YouTube).
"""
import subprocess

import soundfile as sf

VIDEO_TYPES = {".mp4", ".mkv", ".mov", ".webm"}


def run(C):
    videos = sorted(p for p in (C.ROOT / "data" / "videos").glob("*") if p.suffix.lower() in VIDEO_TYPES)
    C.AUDIO_DIR.mkdir(parents=True, exist_ok=True)
    print(f"{len(videos)} videos")
    for video in videos:
        wav = C.AUDIO_DIR / f"{video.stem}.wav"
        if not wav.exists():
            subprocess.run(["ffmpeg", "-loglevel", "error", "-i", str(video), "-vn", "-ac", "1", "-c:a", "pcm_s16le",
                            str(wav)], check=True)
        sr = sf.info(str(wav)).samplerate
        print(f"  {wav.name}: {sr} Hz" + ("" if sr == C.SAMPLE_RATE else f"  <- not {C.SAMPLE_RATE} Hz: the stages stop on it"))
