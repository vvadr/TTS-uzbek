"""
00 (optional): the audio of every video in data/videos/ as a mono wav in data/raw_audios/, at the video's own rate.

Nothing is resampled. The pipeline needs config.SAMPLE_RATE (48 kHz): a video with other audio is reported, and the
stages stop on it. Find a 48 kHz source for it instead (scripts/download_48k.py for YouTube).
"""

import subprocess

import soundfile as sf

from . import config as video_config      # this step's settings (video/config.py)


def run(config):
    video_folder = config.ROOT / "data" / "videos"
    videos = sorted(path for path in video_folder.glob("*") if path.suffix.lower() in video_config.VIDEO_TYPES)

    config.AUDIO_DIR.mkdir(parents=True, exist_ok=True)
    print(f"{len(videos)} videos")

    for video in videos:
        wav = config.AUDIO_DIR / f"{video.stem}.wav"

        if not wav.exists():
            command = [
                "ffmpeg", "-loglevel", "error",
                "-i", str(video),
                "-vn",                   # no video
                "-ac", "1",              # one channel
                "-c:a", "pcm_s16le",     # 16-bit wav (at the video's own sample rate)
                str(wav),
            ]
            subprocess.run(command, check=True)

        rate = sf.info(str(wav)).samplerate
        if rate == config.SAMPLE_RATE:
            print(f"  {wav.name}: {rate} Hz")
        else:
            print(f"  {wav.name}: {rate} Hz  <- not {config.SAMPLE_RATE} Hz: the stages stop on it")
