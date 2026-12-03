"""
The before / after players at the end of every notebook.

Every notebook's last cell calls one function of this file. It picks a few examples, writes them as FLAC files into
config.OUTPUTS/review/<stage>/, writes an index.html page that plays them, and shows the same page in the notebook.
(In a headless run, scripts/run_notebook.py puts the page into the notebook.)
The players keep the real level (nothing is made louder or quieter), so before and after can be compared by ear.

    01 denoise     original | clean | removed, where the Voice Isolator removed the most
    02 diarize     who is who: a piece of every speaker's longest turn (the audio config.DIARIZER heard)
    03 speech      clean | what SAVA calls speech | what it calls not speech, where most of the sound is not speech
    04 chunk       the recording around a chunk | the chunk (what is not speech silenced), for each kind of cut
    05 transcribe  a chunk and its transcript: the least sure ones, and some at random
    06 align       the text before | after numbers became words; chunks with a vocal burst | the burst; worst alignments
    07 finalize    training chunks: as cut | at the training loudness; the least confident ones; chunks left out and why
    08 speakers    the training chunks where config.SPEAKER_CHECKER hears two or more speakers, the most mixed first
"""

import base64
import html
import os
import random
import shutil
from collections import defaultdict
from pathlib import Path

import numpy as np
import soundfile as sf

from . import common

# The steps' settings that the players use (each step's config.py).
from .diarize import config as diarize_config
from .speech import config as speech_config
from .chunking import config as chunking_config
from .finalize import config as finalize_config


# ======================================================================================================================
# The page of players
# ======================================================================================================================

class Page:
    """One page of examples. add() one example at a time, then show()."""

    def __init__(self, config, stage, title):
        self.folder = config.OUTPUTS / "review" / stage

        # A fresh folder for this page.
        shutil.rmtree(self.folder, ignore_errors=True)
        self.folder.mkdir(parents=True)

        self.title = title
        self.sample_rate = config.SAMPLE_RATE
        self.examples = []          # [(heading, text, [(label, file name), ...]), ...]

    def add(self, heading, players, text=""):
        """One example: players [(label, samples), ...] side by side, under a heading and an optional text."""
        files = []

        for label, samples in players:
            file_name = f"{len(self.examples):02d}_{len(files)}.flac"

            samples = np.clip(np.asarray(samples, dtype=np.float32), -1.0, 1.0)
            sf.write(str(self.folder / file_name), samples, self.sample_rate, format="FLAC", subtype="PCM_16")

            files.append((label, file_name))

        self.examples.append((heading, text, files))

    def html(self, embed):
        """
        The page as HTML.
        embed=True puts the audio inside the page (for the notebook); embed=False links the FLAC files (index.html).
        """
        def audio_source(file_name):
            if not embed:
                return file_name
            data = base64.b64encode((self.folder / file_name).read_bytes()).decode()
            return "data:audio/flac;base64," + data

        body = []
        for heading, text, files in self.examples:
            cells = ""
            for label, file_name in files:
                cells += (f"<td><b>{html.escape(label)}</b><br>"
                          f"<audio controls preload='none' src='{audio_source(file_name)}'></audio></td>")

            part = f"<h4>{html.escape(heading)}</h4>"
            if text:
                part += f"<p>{html.escape(text)}</p>"
            part += f"<table><tr>{cells}</tr></table>"

            body.append(part)

        if not body:
            body = ["<p>no examples</p>"]

        style = ("<style>.rv td{padding:2px 14px 2px 0;vertical-align:top}.rv h4{margin:14px 0 2px}"
                 ".rv p{margin:0 0 4px;white-space:pre-wrap;color:#444}</style>")

        return style + f"<div class='rv'><h3>{html.escape(self.title)}</h3>{''.join(body)}</div>"

    def show(self):
        """Writes index.html, and shows the page in the notebook."""
        page = (f"<!DOCTYPE html><meta charset='utf-8'><title>{html.escape(self.title)}</title>"
                f"<body style='font-family:system-ui;margin:24px'>{self.html(embed=False)}")
        (self.folder / "index.html").write_text(page, encoding="utf-8")

        print(f"{len(self.examples)} examples; also in {self.folder / 'index.html'}")

        # In a headless run, scripts/run_notebook.py tells us (RUN_NOTEBOOK_HTML) where to leave the page for it.
        headless_folder = os.environ.get("RUN_NOTEBOOK_HTML")
        if headless_folder:
            number = len(list(Path(headless_folder).glob("*.html")))
            (Path(headless_folder) / f"{number:03d}.html").write_text(self.html(embed=True), encoding="utf-8")
            return

        # In a notebook: show it there.
        try:
            from IPython import get_ipython
            from IPython.display import HTML, display
        except ImportError:
            return

        if get_ipython() is not None:
            display(HTML(self.html(embed=True)))


# ======================================================================================================================
# Helpers
# ======================================================================================================================

def excerpt(path, start, end, sample_rate):
    """Seconds start ... end of a wav file, as one channel."""
    first = max(0, int(start * sample_rate))
    last = max(1, int(end * sample_rate))
    samples, _ = sf.read(str(path), start=first, stop=last, dtype="float32", always_2d=True)
    return samples.mean(axis=1)


def chunk_audio(folder, chunk):
    """The samples of a chunk's wav file."""
    samples, _ = sf.read(str(folder / chunk["file"]), dtype="float32")
    return samples


def mmss(seconds):
    """486.7 -> "8:06.7"."""
    return f"{int(seconds // 60)}:{seconds % 60:04.1f}"


def spread(lists, n):
    """The first n items, taking one from each list in turn (so the examples are spread over recordings or kinds)."""
    picked = []

    longest = max((len(items) for items in lists), default=0)
    for i in range(longest):
        for items in lists:
            if i < len(items):
                picked.append(items[i])

    return picked[:n]


def confs(chunk, stages=None):
    """The conf of every stage of a chunk as one line: "diarization 0.9 · speech 0.97 · ..."."""
    scores = chunk["scores"]

    if stages is None:
        stages = scores

    parts = []
    for stage in stages:
        if stage in scores and scores[stage].get("conf") is not None:
            parts.append(f"{stage} {scores[stage]['conf']}")

    return " · ".join(parts)


def short(config, chunks):
    """Only the chunks up to REVIEW_MAX_SEC long (keeps the notebooks small)."""
    return [chunk for chunk in chunks if chunk["duration"] <= config.REVIEW_MAX_SEC]


# ======================================================================================================================
# 01-03: the recordings
# ======================================================================================================================

def diarize(config, recs):
    page = Page(config, "02_diarize", f"Who is who: a piece of every speaker's longest turn (the audio "
                                      f"{common.diarizer_name(config)} heard)")

    for number, path in recs.items():
        if diarize_config.DIAR_ON_CLEAN:
            heard = config.CLEAN_DIR / path.name
        else:
            heard = path

        # Every speaker's turns, and how long they talk in total.
        turns = defaultdict(list)
        for start, end, speaker in common.read_rttm(config.DIAR_DIR / f"{path.stem}.rttm"):
            turns[speaker].append((start, end))

        total_seconds = {}
        for speaker, their_turns in turns.items():
            total_seconds[speaker] = sum(end - start for start, end in their_turns)

        # The speakers who talk the most first; for each, a REVIEW_SEC piece from the middle of their longest turn.
        for speaker in sorted(turns, key=lambda speaker: -total_seconds[speaker]):
            start, end = max(turns[speaker], key=lambda turn: turn[1] - turn[0])

            piece_start = max(start, (start + end) / 2 - config.REVIEW_SEC / 2)
            piece_end = min(end, piece_start + config.REVIEW_SEC)

            heading = f"{number} {speaker}: {total_seconds[speaker] / 60:.1f} min in {len(turns[speaker])} turns"
            label = f"{mmss(piece_start)}-{mmss(piece_end)}"
            page.add(heading, [(label, excerpt(heard, piece_start, piece_end, config.SAMPLE_RATE))])

    page.show()


def denoise(config, recs):
    page = Page(config, "01_denoise", "Original | clean | removed, where the Voice Isolator removed the most "
                                      "(among the windows with at least the median voice energy)")
    per_recording = []

    for number, path in recs.items():
        original, sample_rate = common.read_mono(path)
        clean, _ = common.read_mono(config.CLEAN_DIR / path.name)

        # Cut both into windows of REVIEW_SEC.
        window = int(config.REVIEW_SEC * sample_rate)
        n_windows = len(original) // window

        clean_windows = clean[:n_windows * window].reshape(n_windows, window).astype(np.float64)

        # The energy the isolator kept (the clean voice) and removed (original - clean), per window.
        kept = (clean_windows ** 2).sum(1)
        removed = ((original[:n_windows * window] - clean[:n_windows * window])
                   .reshape(n_windows, window).astype(np.float64) ** 2).sum(1)
        share_kept = kept / np.maximum(kept + removed, 1e-12)

        # Only windows with speech in them (not pauses or music only): at least the median voice energy.
        has_voice = kept >= np.median(kept)

        # The windows where the isolator kept the least (so removed the most), first.
        worst = []
        for i in np.argsort(share_kept):
            if has_voice[i]:
                worst.append(i)
        worst = worst[:config.REVIEW_N]

        examples = []
        for i in worst:
            examples.append((number, path, i * config.REVIEW_SEC, share_kept[i],
                             original[i * window:(i + 1) * window].copy(), clean[i * window:(i + 1) * window].copy()))
        per_recording.append(examples)

    for number, path, seconds, share, original_part, clean_part in spread(per_recording, config.REVIEW_N):
        page.add(f"{number} {path.name} at {mmss(seconds)}: the isolator kept {share:.0%} of the energy as voice",
                 [("original", original_part), ("clean", clean_part), ("removed", original_part - clean_part)])

    page.show()


def speech(config, recs):
    page = Page(config, "03_speech", "Clean | what SAVA calls speech | what it calls not speech, where the most sound "
                                     f"is not speech (P(speech) < {speech_config.SPEECH_THRESHOLD})")
    per_recording = []

    for number, path in recs.items():
        clean, sample_rate = common.read_mono(config.CLEAN_DIR / path.name)

        sava = np.load(config.SPEECH_DIR / f"{path.stem}.npz")
        frame_sec = float(sava["frame_sec"])
        speech_prob = sava["speech"].astype(np.float32)

        samples_per_frame = int(round(frame_sec * sample_rate))
        n_frames = min(len(speech_prob), len(clean) // samples_per_frame)

        # The level of every SAVA frame, in dB.
        frames_of_audio = clean[:n_frames * samples_per_frame].reshape(n_frames, samples_per_frame).astype(np.float64)
        db = 10 * np.log10((frames_of_audio ** 2).mean(1) + 1e-12)

        # Frames with sound (within 30 dB of the loud parts) that SAVA does not call speech.
        is_not_speech = speech_prob[:n_frames] < speech_config.SPEECH_THRESHOLD
        sound_not_speech = is_not_speech & (db >= np.percentile(db, 90) - 30)

        # Count them in windows of REVIEW_SEC.
        frames_per_window = int(config.REVIEW_SEC / frame_sec)
        n_windows = n_frames // frames_per_window
        count = sound_not_speech[:n_windows * frames_per_window].reshape(n_windows, frames_per_window).sum(1)

        examples = []
        most_first = [i for i in np.argsort(-count) if count[i] > 0][:config.REVIEW_N]

        for i in most_first:
            first_sample = i * frames_per_window * samples_per_frame
            end_sample = (i + 1) * frames_per_window * samples_per_frame

            # 1 where SAVA says speech, 0 elsewhere, with 10 ms ramps (no clicks).
            window_prob = speech_prob[i * frames_per_window:(i + 1) * frames_per_window]
            frame_is_speech = window_prob >= speech_config.SPEECH_THRESHOLD
            mask = np.repeat(frame_is_speech.astype(np.float32), samples_per_frame)
            ramp = sample_rate // 100
            mask = np.convolve(mask, np.ones(ramp) / ramp, mode="same")

            examples.append((number, path, first_sample / sample_rate, count[i] * frame_sec,
                             clean[first_sample:end_sample].copy(), mask))

        per_recording.append(examples)

    for number, path, seconds, not_speech_seconds, samples, mask in spread(per_recording, config.REVIEW_N):
        page.add(f"{number} {path.name} at {mmss(seconds)}: {not_speech_seconds:.1f} s of sound that SAVA does not call "
                 "speech",
                 [("clean", samples), ("speech", samples * mask), ("not speech", samples * (1 - mask))])

    page.show()


# ======================================================================================================================
# 04-07: the chunks
# ======================================================================================================================

def chunks(config):
    meta = common.load_metadata(config)
    page = Page(config, "04_chunk", f"The clean recording around a chunk ({config.REVIEW_CONTEXT_SEC} s before and "
                                    "after) | the chunk, for each kind of cut")

    # A few chunks of every kind of cut (forced cuts first), shuffled.
    rng = random.Random(finalize_config.SEED)
    per_kind = []
    for kind in ["forced", "speaker", "pause", "long_pause", "start", "end"]:
        of_this_kind = [chunk for chunk in short(config, meta["chunks"])
                        if kind in (chunk["cut"]["start"], chunk["cut"]["end"])]
        rng.shuffle(of_this_kind)
        per_kind.append(of_this_kind)

    seen = set()
    for chunk in spread(per_kind, 3 * config.REVIEW_N):
        if chunk["file"] in seen or len(seen) >= config.REVIEW_N:
            continue
        seen.add(chunk["file"])

        recording = config.CLEAN_DIR / meta["recordings"][chunk["recording"]]["file"]
        context = config.REVIEW_CONTEXT_SEC

        heading = (f"{chunk['file']} ({mmss(chunk['start'])}-{mmss(chunk['end'])}, {chunk['duration']:.1f} s): "
                   f"starts at a {chunk['cut']['start']} cut, ends at a {chunk['cut']['end']} cut")

        if chunking_config.MUTE_NON_SPEECH:
            chunk_label = "chunk, not speech silenced"
        else:
            chunk_label = "chunk"

        around = excerpt(recording, chunk["start"] - context, chunk["end"] + context, config.SAMPLE_RATE)
        page.add(heading, [(f"recording ±{context} s", around), (chunk_label, chunk_audio(config.DATASET, chunk))],
                 text=confs(chunk))

    page.show()


def texts(config):
    transcribed = [chunk for chunk in common.load_metadata(config)["chunks"] if "asr" in chunk["scores"]]
    transcribed = short(config, transcribed)

    page = Page(config, "05_transcribe", "Chunks and their transcripts: the least sure first (Whisper's mean word "
                                         "probability), then some at random")

    least_sure = sorted(transcribed, key=lambda chunk: chunk["scores"]["asr"]["conf"])[:config.REVIEW_N]
    the_rest = [chunk for chunk in transcribed if chunk not in least_sure]

    picked = least_sure[:max(1, config.REVIEW_N // 2)]
    picked += random.Random(finalize_config.SEED).sample(the_rest, min(config.REVIEW_N // 2, len(the_rest)))

    for chunk in picked:
        asr = chunk["scores"]["asr"]

        heading = f"{chunk['file']}: asr conf {asr['conf']}, least sure word {asr['min_word']}"
        if asr["loop"]:
            heading += ", LOOP"

        page.add(heading, [("chunk", chunk_audio(config.DATASET, chunk))], text=chunk["text_asr"] or "(empty)")

    page.show()


def align(config):
    aligned = [chunk for chunk in common.load_metadata(config)["chunks"] if "align" in chunk["scores"]]
    aligned = short(config, aligned)

    page = Page(config, "06_align", "Numbers as words (before | after), vocal bursts (chunk | burst), and the worst "
                                    "text/audio alignments")

    # Numbers that became words.
    with_numbers = [chunk for chunk in aligned if chunk["scores"]["align"]["numbers"]]
    for chunk in with_numbers[:config.REVIEW_N]:
        pairs = [(number["written"], number["said"]) for number in chunk["scores"]["align"]["numbers"]]
        page.add(f"{chunk['file']}: numbers {pairs}", [("chunk", chunk_audio(config.DATASET, chunk))],
                 text=f"before: {chunk['text_asr']}\nafter:  {chunk['text']}")

    # The strongest vocal bursts, with the burst itself (±0.3 s).
    with_bursts = [chunk for chunk in aligned if chunk["scores"]["bursts"]["regions"]]
    with_bursts.sort(key=lambda chunk: -chunk["scores"]["bursts"]["max"])

    for chunk in with_bursts[:config.REVIEW_N]:
        samples = chunk_audio(config.DATASET, chunk)
        bursts = chunk["scores"]["bursts"]

        loudest = max(bursts["regions"], key=lambda region: region["probability"])
        start, end = loudest["start"], loudest["end"]

        sample_rate = config.SAMPLE_RATE
        burst = samples[max(0, int((start - 0.3) * sample_rate)):int((end + 0.3) * sample_rate)]

        page.add(f"{chunk['file']}: burst probability {bursts['max']}, {bursts['sec']} s of burst, loudest at "
                 f"{start}-{end} s",
                 [("chunk", samples), ("burst ±0.3 s", burst)], text=chunk["text"])

    # The worst alignments (the text matches the audio least).
    for chunk in sorted(aligned, key=lambda chunk: chunk["scores"]["align"]["conf"])[:config.REVIEW_N]:
        alignment = chunk["scores"]["align"]
        page.add(f"{chunk['file']}: align conf {alignment['conf']}, worst word {alignment['min_word']}",
                 [("chunk", chunk_audio(config.DATASET, chunk))], text=chunk["text"] or "(empty)")

    page.show()


def finalize(config):
    # Every chunk, with its split and reasons (from dataset/metadata.json).
    all_chunks = short(config, common.load_metadata(config)["chunks"])
    in_training = [chunk for chunk in all_chunks if chunk.get("split")]

    page = Page(config, "07_finalize", f"Training chunks as cut | at {finalize_config.TARGET_LUFS} LUFS (the biggest "
                                       "gain changes), the least confident training chunks, then chunks the "
                                       "guardrails left out and why")

    # The biggest loudness changes: as cut | at the training loudness.
    for chunk in sorted(in_training, key=lambda chunk: -abs(chunk["gain_db"]))[:config.REVIEW_N]:
        page.add(f"{chunk['file']}: gain {chunk['gain_db']:+.1f} dB",
                 [("as cut", chunk_audio(config.DATASET, chunk)), ("training", chunk_audio(config.DATASET_TRAIN, chunk))],
                 text=chunk["text"])

    # The least confident chunks of the training set.
    with_confidence = [chunk for chunk in in_training if chunk["confidence"] is not None]
    for chunk in sorted(with_confidence, key=lambda chunk: chunk["confidence"])[:config.REVIEW_N]:
        page.add(f"{chunk['file']}: confidence {chunk['confidence']} ({chunk['speaker']}, {chunk['duration']:.1f} s), "
                 "in the training set",
                 [("training", chunk_audio(config.DATASET_TRAIN, chunk))], text=f"{confs(chunk)}\n{chunk['text']}")

    # One example of every reason (the first reason of a chunk) for leaving chunks out.
    left_out = [chunk for chunk in all_chunks if chunk.get("excluded")]
    reasons_shown = set()

    for chunk in sorted(left_out, key=lambda chunk: chunk["file"]):
        reason = chunk["excluded"][0].split(":")[0]
        if reason in reasons_shown or len(reasons_shown) >= config.REVIEW_N:
            continue
        reasons_shown.add(reason)

        page.add(f"{chunk['file']}: left out ({chunk['speaker']}, {chunk['duration']:.1f} s)",
                 [("as cut", chunk_audio(config.DATASET, chunk))],
                 text="; ".join(chunk["excluded"]) + f"\n{chunk.get('text', '')}")

    page.show()


# ======================================================================================================================
# 08: the speaker check
# ======================================================================================================================

def speaker_check(config):
    """The training chunks where the checker (config.SPEAKER_CHECKER) hears two or more speakers, most mixed first."""
    chunks = common.load_metadata(config, path=config.DATASET_TRAIN / "metadata.json")["chunks"]

    flagged = []
    for chunk in short(config, chunks):
        if chunk["scores"].get("speakers", {}).get("flagged"):
            flagged.append(chunk)
    flagged.sort(key=lambda chunk: chunk["scores"]["speakers"]["conf"])

    page = Page(config, "08_speaker_check", f"Training chunks where {common.checker_name(config)} hears two or more "
                                            "speakers, the most mixed first")

    # Three times the usual number of examples: listening to them is the point of this step.
    for chunk in flagged[:config.REVIEW_N * 3]:
        speakers_score = chunk["scores"]["speakers"]

        parts = []
        for speaker, seconds in speakers_score["seconds"].items():
            parts.append(f"{speaker} {seconds} s")

        page.add(f"{chunk['file']}: {speakers_score.get('by', 'DiariZen')} hears {speakers_score['count']} speakers "
                 f"({chunk['speaker']}, {chunk['duration']:.1f} s, main voice {speakers_score['conf']:.0%})",
                 [("training", chunk_audio(config.DATASET_TRAIN, chunk))],
                 text=", ".join(parts) + f"\n{chunk['text']}")

    page.show()
