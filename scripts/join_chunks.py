"""
Joins consecutive training chunks of the same speaker into longer clips. A joined clip longer than MAX_SEC is split at
its long pauses; a joined clip longer than MAX_SEC without a long pause is left as it is.

Run it from the project folder, with the project's venv:

    .venv/bin/python scripts/join_chunks.py --dry-run          # only shows what it would do
    .venv/bin/python scripts/join_chunks.py                    # the run of config.py (runs/test)
    TTS_RUN=diarizen_main .venv/bin/python scripts/join_chunks.py

Options:
    --max-sec 30           a joined clip longer than this is split at its long pauses (if it has any)
    --long-pause-sec 1.0   a gap between two chunks longer than this is a long pause (default: MAX_PAUSE_SEC of
                           pipeline/scripts/chunking/config.py,
                           the pipeline's own "long pause": 04 always ends a chunk there, so there is never a pause
                           this long inside a chunk; long pauses are only the gaps between chunks)
    --max-gap-sec          never join across a gap longer than this (default: no limit). Without it, two chunks with
                           a long silence between them are joined when the clip stays under --max-sec.
    --dry-run              print the plan, write nothing

When two training chunks are "consecutive": in the recording nothing lies between them (no chunk that was left out,
no chunk of another speaker), they have the same speaker (after 07's merge) and the same split (train / val).

How a group of consecutive chunks becomes clips:
    up to --max-sec long                  one clip
    longer, with long pauses              split at long pauses: the pieces between long pauses are taken in order,
                                          and a new clip starts at a long pause when the next piece would make the
                                          clip longer than --max-sec (so the clips stay as long as possible)
    longer, without a long pause          one clip, as it is (it is never cut inside speech)

The audio: the chunks' own wavs from dataset_train/chunks (clean, at the training loudness), with silence of the real
gap length between them (the sound of the gap is not speech, and the pipeline silences what is not speech anyway).

What it writes (dataset_train/ is not changed). It deletes and rewrites dataset_joined/ every time:
    runs/<RUN>/dataset_joined/chunks/<first chunk>_x<number of chunks>.wav   48 kHz, 16-bit, mono
    runs/<RUN>/dataset_joined/train.txt, val.txt   "chunks/<file>.wav|text|speaker", like dataset_train
    runs/<RUN>/dataset_joined/joined.json          every clip: its chunks, where it is, its length, why it was split
"""

import argparse
import shutil
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

# The pipeline's settings and helpers (pipeline/config.py, pipeline/scripts/).
PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "pipeline"))
import config as C                      # noqa: E402
from scripts import common              # noqa: E402
from scripts.chunking import config as chunking_config   # noqa: E402  (04's settings: MAX_PAUSE_SEC)


# ======================================================================================================================
# Step 1: the groups of consecutive chunks
# ======================================================================================================================

def all_chunks_in_order(config):
    """Every chunk of the run (also the ones left out), sorted by recording and time."""
    chunks = common.load_metadata(config)["chunks"]
    chunks.sort(key=lambda chunk: (chunk["recording"], chunk["start"]))
    return chunks


def is_training_chunk(chunk):
    """True when the chunk is in train.txt or val.txt."""
    return chunk.get("split") in ("train", "val")


def can_join(previous, current, max_gap_sec):
    """True when `current` can be joined to `previous` (they are already next to each other in the recording)."""
    if not is_training_chunk(previous) or not is_training_chunk(current):
        return False
    if previous["recording"] != current["recording"]:
        return False
    if previous["speaker"] != current["speaker"]:
        return False
    if previous["split"] != current["split"]:
        return False

    gap = current["start"] - previous["end"]
    if max_gap_sec is not None and gap > max_gap_sec:
        return False

    return True


def find_groups(chunks, max_gap_sec):
    """
    The training chunks in groups of consecutive chunks (see the top of this file). `chunks` must be every chunk of
    the run in time order: a chunk that was left out, or one of another speaker, between two chunks ends the group.
    """
    groups = []
    current_group = []

    for chunk in chunks:
        if current_group and can_join(current_group[-1], chunk, max_gap_sec):
            current_group.append(chunk)
            continue

        # The chunk does not continue the group: close the group, and start a new one if the chunk is for training.
        if current_group:
            groups.append(current_group)
            current_group = []
        if is_training_chunk(chunk):
            current_group = [chunk]

    if current_group:
        groups.append(current_group)

    return groups


# ======================================================================================================================
# Step 2: split the groups that are too long at their long pauses
# ======================================================================================================================

def length_of(clip):
    """Seconds from the start of the clip's first chunk to the end of its last (the gaps count)."""
    return clip[-1]["end"] - clip[0]["start"]


def pieces_between_long_pauses(group, long_pause_sec):
    """The group cut at every gap longer than long_pause_sec: [[chunk, ...], ...]."""
    pieces = [[group[0]]]
    for previous, current in zip(group, group[1:]):
        gap = current["start"] - previous["end"]
        if gap > long_pause_sec:
            pieces.append([current])
        else:
            pieces[-1].append(current)
    return pieces


def split_group(group, max_sec, long_pause_sec):
    """
    The clips of one group, and why: (clips, reason). clips = [[chunk, ...], ...].
    reason: "short enough", "split at long pauses" or "too long, no long pause: kept".
    """
    if length_of(group) <= max_sec:
        return [group], "short enough"

    pieces = pieces_between_long_pauses(group, long_pause_sec)
    if len(pieces) == 1:
        return [group], "too long, no long pause: kept"

    # Take the pieces in order; start a new clip at a long pause when the next piece would make the clip too long.
    clips = [pieces[0]]
    for piece in pieces[1:]:
        if length_of(clips[-1] + piece) <= max_sec:
            clips[-1] = clips[-1] + piece
        else:
            clips.append(piece)

    return clips, "split at long pauses"


# ======================================================================================================================
# Step 3: write the clips
# ======================================================================================================================

def clip_audio(config, clip):
    """The clip's samples: the chunks' training wavs, with silence of the real gap length between them."""
    parts = []
    sample_rate = None

    for number, chunk in enumerate(clip):
        samples, rate = sf.read(str(config.DATASET_TRAIN / chunk["file"]), dtype="float32")
        if sample_rate is None:
            sample_rate = rate
        assert rate == sample_rate == config.SAMPLE_RATE, f"{chunk['file']}: {rate} Hz"

        # Silence for the gap before this chunk (none before the first one).
        if number > 0:
            gap = max(0.0, chunk["start"] - clip[number - 1]["end"])
            parts.append(np.zeros(int(round(gap * sample_rate)), dtype=np.float32))

        parts.append(samples)

    return np.concatenate(parts), sample_rate


def clip_name(clip):
    """The clip's file name: the first chunk's name and how many chunks it holds, e.g. 001_0094_speaker_0_x3.wav."""
    first = Path(clip[0]["file"]).stem
    return f"chunks/{first}_x{len(clip)}.wav"


def clip_record(clip, name, reason):
    """What joined.json says about one clip."""
    texts = []
    for chunk in clip:
        texts.append(chunk["text"])

    flagged = False
    for chunk in clip:
        if chunk.get("scores", {}).get("speakers", {}).get("flagged"):
            flagged = True

    return {
        "file": name,
        "text": " ".join(texts),
        "speaker": clip[0]["speaker"],
        "split": clip[0]["split"],
        "recording": clip[0]["recording"],
        "start": clip[0]["start"],
        "end": clip[-1]["end"],
        "duration": round(length_of(clip), 3),
        "chunks": [chunk["file"] for chunk in clip],
        "group": reason,
        "flagged_by_08": flagged,
    }


def write_everything(config, records_and_clips, out_folder):
    """Writes the wavs, train.txt, val.txt and joined.json into a temporary folder, then puts it in place."""
    temporary = out_folder.with_name(out_folder.name + ".tmp")
    shutil.rmtree(temporary, ignore_errors=True)
    (temporary / "chunks").mkdir(parents=True)

    for record, clip in records_and_clips:
        samples, sample_rate = clip_audio(config, clip)
        common.write_wav(temporary / record["file"], samples, sample_rate, subtype="PCM_16")

    for split in ("train", "val"):
        lines = []
        for record, clip in records_and_clips:
            if record["split"] == split:
                text = record["text"].replace("|", " ")
                lines.append(f"{record['file']}|{text}|{record['speaker']}\n")
        (temporary / f"{split}.txt").write_text("".join(lines), encoding="utf-8")

    records = [record for record, clip in records_and_clips]
    common.save_json(temporary / "joined.json", {"clips": records})

    shutil.rmtree(out_folder, ignore_errors=True)
    temporary.rename(out_folder)


# ======================================================================================================================
# Running it
# ======================================================================================================================

def summary(groups, records, max_sec):
    """Counts: chunks, groups, clips, how the long groups were handled, minutes and lengths."""
    chunk_count = 0
    speech_seconds = 0.0
    for group in groups:
        for chunk in group:
            chunk_count += 1
            speech_seconds += chunk["duration"]
    speech_minutes = speech_seconds / 60

    clip_minutes = sum(record["duration"] for record in records) / 60

    reasons = {}
    for record in records:
        reasons[record["group"]] = reasons.get(record["group"], 0) + 1

    lengths = np.array([record["duration"] for record in records])
    print(f"{chunk_count} training chunks ({speech_minutes:.1f} min) in {len(groups)} groups of consecutive chunks "
          f"-> {len(records)} clips ({clip_minutes:.1f} min with the gaps)")
    print(f"clips by how their group was handled (max {max_sec} s): {reasons}")
    print(f"clips that hold more than one chunk: {sum(1 for record in records if len(record['chunks']) > 1)}")
    print(f"clip length percentiles 10/50/90: {np.round(np.percentile(lengths, [10, 50, 90]), 1)} s, "
          f"longest {lengths.max():.1f} s; longer than {max_sec} s: {int((lengths > max_sec).sum())}")


def main():
    parser = argparse.ArgumentParser(description="Join consecutive training chunks of the same speaker.")
    parser.add_argument("--max-sec", type=float, default=30.0)
    parser.add_argument("--long-pause-sec", type=float, default=chunking_config.MAX_PAUSE_SEC)
    parser.add_argument("--max-gap-sec", type=float, default=None)
    parser.add_argument("--dry-run", action="store_true")
    arguments = parser.parse_args()

    print(f"run {C.RUN!r}: {C.BASE}  (speakers by {common.diarizer_name(C)}, after 07's merge)")
    print(f"max {arguments.max_sec} s, long pause > {arguments.long_pause_sec} s, max gap {arguments.max_gap_sec}")

    # 1. The groups of consecutive training chunks.
    chunks = all_chunks_in_order(C)
    groups = find_groups(chunks, arguments.max_gap_sec)

    # 2. The clips of every group.
    records_and_clips = []
    for group in groups:
        clips, reason = split_group(group, arguments.max_sec, arguments.long_pause_sec)
        for clip in clips:
            records_and_clips.append((clip_record(clip, clip_name(clip), reason), clip))

    summary(groups, [record for record, clip in records_and_clips], arguments.max_sec)

    if arguments.dry_run:
        print("dry run: nothing written")
        return

    # 3. The files.
    out_folder = C.BASE / "dataset_joined"
    write_everything(C, records_and_clips, out_folder)
    print(f"written: {out_folder} (chunks/, train.txt, val.txt, joined.json)")


if __name__ == "__main__":
    main()
