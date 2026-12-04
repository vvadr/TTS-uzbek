"""
03: who speaks when, by DiariZen (BUT-FIT), on 02's speech-only recordings (their times, not the original's).

What it writes for every recording, in config.DIAR_DIR:
    <name>.diarizen.rttm   DiariZen's turns, one line per speaker turn:
                           SPEAKER <name> 1 <start seconds> <duration seconds> <NA> <NA> speaker_<k> <NA> <NA>
    <name>.rttm            the same turns after the speakers that are one voice were joined (join_same_voices):
                           what every later step reads (04, 08)
    <name>.merges.json     what was joined: every DiariZen speaker and its final name, the joins with their cosine,
                           and the closest pairs that were not joined (to check by ear)
The speakers are numbered by how much they talk: speaker_0 the most, then speaker_1, speaker_2, ...
Two turns of different speakers may overlap in time: two people talking at once.

Joining the speakers that are one voice (MERGE_SPEAKERS_MIN_COSINE, VOICE_MIN_SEC, VOICE_MAX_SEC):
    DiariZen can give one person two names. TitaNet measures every speaker's voice where they talk alone
    (solo_pieces, voice_totals); the closest two speakers are joined while they are close enough (join_same_voices).

Its last cells also write the turns as audio (join_turns), config.DIARIZED_DIR:
    <name>/<number>_<index>_<speaker>.wav   one file per piece, cut out of the speech-only recording (48 kHz), numbered
                                           in the order the speakers talk; the same speaker's turns in a row are
                                           joined into one piece (JOIN_MAX_GAP_SEC, INSIDE_TURN_SPLITS)
    <name>.json                            the list of the pieces: file, start, end, duration, speaker, turns,
                                           longest_pause, inside, overlap_sec (on the turn before trimming), and
                                           speech_sec, cut_at_start, cut_at_end (trim_to_speech); "dropped": the
                                           pieces with no speech, not written
Before they are written, the pieces are trimmed to Silero's speech (trim_to_speech: TRIM_TO_SPEECH, TRIM_MARGIN_SEC,
DROP_NO_SPEECH); the pauses inside a piece stay.

How DiariZen works:
    1. A window of DIARIZEN_SEG_SEC seconds slides over the recording, moving by DIARIZEN_STEP of its length.
       In every window, a WavLM + Conformer model says which of up to 4 voices talk at every moment.
    2. Every voice of every window gets a voice fingerprint, made from the moments where it talks alone.
    3. Clustering (AHC first, then VBx) joins the voices of all the windows into the speakers of the whole recording.
    4. Every moment gets the speakers of the windows that cover it, and the moments become turns.

The model works at 16 kHz: it gets a 16 kHz copy of the speech-only recording (not kept). The 48 kHz audio is not changed.
DiariZen's weights are CC BY-NC 4.0: research and non-commercial use only.
"""

import contextlib
import io
import os
from pathlib import Path

import numpy as np

from .. import common


def load_model(diarize_config):
    """
    DiariZen with the settings of diarize_config (scripts/diarize/config.py).
    It runs on the GPU by itself when torch can use one. The first time, it downloads its two models (about 300 MB).
    """
    # A notebook kernel sets MPLBACKEND to a plotting backend that DiariZen's matplotlib import may not find.
    # DiariZen plots nothing, so the plain "agg" backend is enough.
    os.environ["MPLBACKEND"] = "agg"

    # On the Spark's ARM CPU, torch can't do a matrix product whose output has size 1, and DiariZen has one.
    # With this setting such products go to another library. It only matters when DiariZen runs on the CPU.
    os.environ.setdefault("TORCH_MKLDNN_MATMUL_MIN_DIM", "2")

    import torch
    import torchaudio

    # pyannote 3.1.1 (inside DiariZen) imports torchaudio.AudioMetaData, which torchaudio 2.9 removed.
    # pyannote never uses it when it diarizes, so a stand-in with the same fields is enough to let it import.
    if not hasattr(torchaudio, "AudioMetaData"):
        from dataclasses import dataclass

        @dataclass
        class AudioMetaData:
            sample_rate: int
            num_frames: int
            num_channels: int
            bits_per_sample: int = 0
            encoding: str = ""

        torchaudio.AudioMetaData = AudioMetaData

    from huggingface_hub import hf_hub_download, snapshot_download
    from diarizen.pipelines.inference import DiariZenPipeline

    # torch loads checkpoints in a safe mode: plain data only, unless a class is on an allow-list.
    # The voice-fingerprint checkpoint stores these four plain classes. Allowing exactly these keeps the safe mode.
    from pyannote.audio.core.task import Problem, Resolution, Specifications
    torch.serialization.add_safe_globals([torch.torch_version.TorchVersion, Specifications, Problem, Resolution])

    # Download (the first time) or find in the cache the two models.
    model_folder = snapshot_download(repo_id=diarize_config.DIARIZEN_MODEL)
    embedding_file = hf_hub_download(repo_id=diarize_config.DIARIZEN_EMBEDDING, filename="pytorch_model.bin")

    # The settings, in the shape DiariZen wants (its own command-line program builds the same two dictionaries).
    inference_settings = {
        "seg_duration": diarize_config.DIARIZEN_SEG_SEC,
        "segmentation_step": diarize_config.DIARIZEN_STEP,
        "batch_size": diarize_config.DIARIZEN_BATCH,
        "apply_median_filtering": diarize_config.DIARIZEN_MEDIAN_FILTER,
    }

    # VBx clustering: the method behind all of DiariZen's published results.
    clustering_settings = {
        "method": "VBxClustering",
        "min_speakers": diarize_config.DIARIZEN_MIN_SPEAKERS,
        "max_speakers": diarize_config.DIARIZEN_MAX_SPEAKERS,
        "ahc_criterion": diarize_config.DIARIZEN_AHC_CRITERION,
        "ahc_threshold": diarize_config.DIARIZEN_AHC_THRESHOLD,
        "Fa": diarize_config.DIARIZEN_FA,
        "Fb": diarize_config.DIARIZEN_FB,
        "lda_dim": diarize_config.DIARIZEN_LDA_DIM,
        "max_iters": diarize_config.DIARIZEN_MAX_ITERS,
    }

    settings = {
        "inference": {"args": inference_settings},
        "clustering": {"args": clustering_settings},
    }

    # DiariZen prints its whole configuration while it loads: keep that out of the notebook.
    with contextlib.redirect_stdout(io.StringIO()):
        model = DiariZenPipeline(diarizen_hub=Path(model_folder), embedding_model=embedding_file,
                                 config_parse=settings)

    return model


def device_name():
    """Where DiariZen runs: it takes the GPU by itself when torch can use one."""
    import torch

    if torch.cuda.is_available():
        return "GPU (" + torch.cuda.get_device_name(0) + ")"
    return "CPU"


def diarize(model, wav_16k_path):
    """
    The speaker turns of one 16 kHz wav file: [(start_seconds, end_seconds, "speaker_<k>"), ...], sorted by start.
    The speakers are numbered by how much they talk: speaker_0 the most, then speaker_1, ... (see number_speakers).
    """
    # DiariZen prints three progress lines per file: keep them out of the notebook.
    with contextlib.redirect_stdout(io.StringIO()):
        annotation = model(str(wav_16k_path), sess_name="recording")

    turns = []
    for segment, _, speaker in annotation.itertracks(yield_label=True):
        turns.append((round(segment.start, 3), round(segment.end, 3), f"speaker_{speaker}"))

    turns.sort()
    return number_speakers(turns)


def number_speakers(turns):
    """
    Gives the speakers new names in order: speaker_0 talks the most, speaker_1 the second most, and so on.
    DiariZen's own numbers come from its clustering and follow no order (in 001 the main voice was speaker_6).
    Doing it twice gives the same names, so it can also be used on turns read back from an RTTM file.
    """
    new_names = speaker_numbers(turns)

    # The same turns, with the new names.
    renamed_turns = []
    for start, end, speaker in turns:
        renamed_turns.append((start, end, new_names[speaker]))

    return renamed_turns


def speaker_numbers(turns):
    """The new name of every speaker of the turns, in order of speech time: {old name: "speaker_<k>"}."""
    # How many seconds every speaker talks, and when they talk for the first time.
    seconds_talking = {}
    first_start = {}
    for start, end, speaker in turns:
        if speaker not in seconds_talking:
            seconds_talking[speaker] = 0.0
            first_start[speaker] = start
        seconds_talking[speaker] += end - start
        first_start[speaker] = min(first_start[speaker], start)

    # The most speech first. Two speakers with the same time: the one who talks first comes first.
    speakers_in_order = sorted(seconds_talking, key=lambda speaker: (-seconds_talking[speaker], first_start[speaker]))

    # The new name of every speaker.
    new_names = {}
    for number, speaker in enumerate(speakers_in_order):
        new_names[speaker] = f"speaker_{number}"

    return new_names


def speaker_summary(turns):
    """
    Minutes and number of turns of every speaker: {speaker: {"minutes": ..., "turns": ...}},
    the speaker with the most speech first.
    """
    summary = {}
    for start, end, speaker in turns:
        if speaker not in summary:
            summary[speaker] = {"minutes": 0.0, "turns": 0}
        summary[speaker]["minutes"] += (end - start) / 60
        summary[speaker]["turns"] += 1

    speakers_by_minutes = sorted(summary, key=lambda speaker: summary[speaker]["minutes"], reverse=True)

    sorted_summary = {}
    for speaker in speakers_by_minutes:
        sorted_summary[speaker] = summary[speaker]
    return sorted_summary


def speech_and_overlap_minutes(turns):
    """
    Minutes in which at least one speaker talks (speech) and in which two or more talk at once (overlap).
    Counted on a grid of 10 ms frames.
    """
    frames_per_second = 100

    if not turns:
        return 0.0, 0.0

    # How many speakers talk in every 10 ms frame.
    last_end = max(end for _, end, _ in turns)
    speakers_talking = np.zeros(int(np.ceil(last_end * frames_per_second)) + 1, dtype=np.int32)

    for start, end, _ in turns:
        first_frame = int(round(start * frames_per_second))
        end_frame = int(round(end * frames_per_second))
        speakers_talking[first_frame:end_frame] += 1

    speech_minutes = np.count_nonzero(speakers_talking >= 1) / frames_per_second / 60
    overlap_minutes = np.count_nonzero(speakers_talking >= 2) / frames_per_second / 60
    return speech_minutes, overlap_minutes


# ======================================================================================================================
# Joining the speakers that are one voice (TitaNet), right after DiariZen
# ======================================================================================================================

def load_voice_model(diarize_config, device):
    """TitaNet (NVIDIA NeMo): a voice fingerprint of a piece of 16 kHz speech. The first time, it downloads the model."""
    import logging
    from nemo.utils import logging as nemo_logging

    # NeMo prints its whole configuration while it loads: keep only its errors.
    nemo_logging.setLevel(logging.ERROR)

    from nemo.collections.asr.models import EncDecSpeakerLabelModel

    model = EncDecSpeakerLabelModel.from_pretrained(diarize_config.SPEAKER_MODEL)
    return model.eval().to(device)


def merge_settings(diarize_config):
    """The settings the speakers are joined with (saved in <name>.merges.json: a change makes the notebook join again)."""
    names = ["SPEAKER_MODEL", "MERGE_SPEAKERS_MIN_COSINE", "VOICE_MIN_SEC", "VOICE_MAX_SEC"]

    values = {}
    for name in names:
        values[name] = getattr(diarize_config, name)
    return values


def solo_pieces(turns, diarize_config):
    """
    Where every speaker talks alone (nobody else at the same moment), as the pieces their voice is measured on:
    {speaker: [(start, end), ...]} in seconds.
    A stretch of talking alone shorter than VOICE_MIN_SEC is left out; one longer than VOICE_MAX_SEC is cut into equal
    parts of at most VOICE_MAX_SEC.
    """
    frames_per_second = 100

    if not turns:
        return {}

    # How many speakers talk in every 10 ms frame, and where every speaker talks.
    last_end = max(end for _, end, _ in turns)
    n_frames = int(np.ceil(last_end * frames_per_second)) + 1

    speakers_talking = np.zeros(n_frames, dtype=np.int32)
    is_talking = {}
    for start, end, speaker in turns:
        first_frame = int(round(start * frames_per_second))
        end_frame = int(round(end * frames_per_second))

        speakers_talking[first_frame:end_frame] += 1

        if speaker not in is_talking:
            is_talking[speaker] = np.zeros(n_frames, dtype=bool)
        is_talking[speaker][first_frame:end_frame] = True

    # Every speaker's stretches of talking alone, cut into pieces.
    pieces = {}
    for speaker, talking in is_talking.items():
        pieces[speaker] = []
        alone = talking & (speakers_talking == 1)

        for first_frame, end_frame in common.runs(alone):
            stretch_start = first_frame / frames_per_second
            stretch_length = (end_frame - first_frame) / frames_per_second

            if stretch_length < diarize_config.VOICE_MIN_SEC:
                continue

            # Equal parts of at most VOICE_MAX_SEC.
            part_count = int(np.ceil(stretch_length / diarize_config.VOICE_MAX_SEC))
            part_length = stretch_length / part_count

            for part in range(part_count):
                part_start = stretch_start + part * part_length
                pieces[speaker].append((round(part_start, 3), round(part_start + part_length, 3)))

    return pieces


def voice_totals(voice_model, audio_16k, pieces_of_speaker, batch_size=32):
    """
    Every speaker's voice: the fingerprints (TitaNet, each a unit vector) of their solo pieces, added up, each weighted
    by its length in seconds. Returns ({speaker: that sum}, {speaker: seconds measured}).
    The sums are not normalized, so the sums of two speakers can simply be added when they are joined.
    """
    import torch

    sample_rate = 16000
    device = voice_model.device

    # Every piece with its speaker, shortest first (so a batch holds pieces of similar length).
    all_pieces = []
    for speaker, pieces in pieces_of_speaker.items():
        for start, end in pieces:
            all_pieces.append((end - start, start, end, speaker))
    all_pieces.sort()

    totals = {}
    seconds = {}

    with torch.inference_mode():
        for batch_start in range(0, len(all_pieces), batch_size):
            batch = all_pieces[batch_start:batch_start + batch_size]

            audios = []
            for _, start, end, _ in batch:
                audios.append(audio_16k[int(start * sample_rate):int(end * sample_rate)])

            # The pieces of the batch in one tensor, padded with zeros; TitaNet is told every piece's real length.
            lengths = torch.tensor([len(audio) for audio in audios], device=device)
            signal = torch.zeros(len(audios), int(lengths.max()), device=device)
            for i, audio in enumerate(audios):
                signal[i, :len(audio)] = torch.from_numpy(audio)

            _, fingerprints = voice_model.forward(input_signal=signal, input_signal_length=lengths)
            fingerprints = torch.nn.functional.normalize(fingerprints.float(), dim=-1).cpu().numpy()

            # Add every fingerprint to its speaker's sum, weighted by the piece's length.
            for (length, _, _, speaker), fingerprint in zip(batch, fingerprints):
                if speaker not in totals:
                    totals[speaker] = np.zeros(len(fingerprint), dtype=np.float64)
                    seconds[speaker] = 0.0
                totals[speaker] += fingerprint * length
                seconds[speaker] += length

    return totals, seconds


def voice_closeness(first_total, second_total):
    """How close two voices are: the cosine of their summed fingerprints (1 = the same voice, 0 = unrelated)."""
    return float(first_total @ second_total / (np.linalg.norm(first_total) * np.linalg.norm(second_total)))


def closest_pairs(voices):
    """Every pair of the voices {name: summed fingerprints} with how close they are, closest first: [(cosine, a, b), ...]."""
    names = sorted(voices)

    pairs = []
    for i, first in enumerate(names):
        for second in names[i + 1:]:
            pairs.append((voice_closeness(voices[first], voices[second]), first, second))

    pairs.sort(reverse=True)
    return pairs


def seconds_together(turns, first_group, second_group):
    """Seconds in which a speaker of first_group and a speaker of second_group talk at the same moment (DiariZen)."""
    frames_per_second = 100

    last_end = max(end for _, end, _ in turns)
    n_frames = int(np.ceil(last_end * frames_per_second)) + 1

    first_talks = np.zeros(n_frames, dtype=bool)
    second_talks = np.zeros(n_frames, dtype=bool)
    for start, end, speaker in turns:
        first_frame = int(round(start * frames_per_second))
        end_frame = int(round(end * frames_per_second))

        if speaker in first_group:
            first_talks[first_frame:end_frame] = True
        elif speaker in second_group:
            second_talks[first_frame:end_frame] = True

    return np.count_nonzero(first_talks & second_talks) / frames_per_second


def join_overlapping(turns):
    """The turns, with the turns of one speaker that overlap joined into one (after two speakers became one)."""
    spans_of_speaker = {}
    for start, end, speaker in sorted(turns):
        spans = spans_of_speaker.setdefault(speaker, [])

        if spans and start < spans[-1][1]:
            spans[-1][1] = max(spans[-1][1], end)
        else:
            spans.append([start, end])

    joined = []
    for speaker, spans in spans_of_speaker.items():
        for start, end in spans:
            joined.append((start, end, speaker))

    return sorted(joined)


def join_same_voices(turns, totals, diarize_config):
    """
    Joins the speakers that are one voice: the closest two (voice_closeness of their summed fingerprints) while they
    are at least MERGE_SPEAKERS_MIN_COSINE close. The one with more speech keeps its name. Then the speakers are
    numbered again by speech time (speaker_0 the most).

    turns:   DiariZen's turns [(start, end, speaker), ...]
    totals:  every speaker's summed fingerprints (voice_totals). A speaker without any is never joined.
    Returns (turns, joins, closest_not_joined, final_names):
        turns               the turns with the final names
        joins               [{"kept", "joined", "cosine", "together_sec"}, ...] in the order they were made, with
                            DiariZen's names; together_sec = how long DiariZen has both talking at the same moment
        closest_not_joined  the 5 closest pairs left after the joins, closest first (the same fields, "first" and
                            "second" instead of "kept" and "joined"): the ones to check by ear
        final_names         {DiariZen's name: its final name}
    """
    # Every DiariZen speaker's speech time.
    speech_seconds = {}
    for start, end, speaker in turns:
        speech_seconds[speaker] = speech_seconds.get(speaker, 0.0) + (end - start)

    # The groups, each named after its speaker with the most speech: who is in it, its voice, its speech time.
    members = {}
    voices = {}
    group_seconds = {}
    for speaker, total in totals.items():
        members[speaker] = [speaker]
        voices[speaker] = total.copy()
        group_seconds[speaker] = speech_seconds[speaker]

    # Join the closest two groups, again and again, while they are close enough.
    joins = []
    while diarize_config.MERGE_SPEAKERS_MIN_COSINE is not None:
        pairs = closest_pairs(voices)
        if not pairs or pairs[0][0] < diarize_config.MERGE_SPEAKERS_MIN_COSINE:
            break

        cosine, first, second = pairs[0]

        # The group with more speech keeps its name.
        if group_seconds[first] >= group_seconds[second]:
            kept, joined = first, second
        else:
            kept, joined = second, first

        together = seconds_together(turns, members[kept], members[joined])
        joins.append({"kept": kept, "joined": joined, "cosine": round(cosine, 3), "together_sec": round(together, 1)})

        members[kept] = members[kept] + members.pop(joined)
        voices[kept] = voices[kept] + voices.pop(joined)
        group_seconds[kept] = group_seconds[kept] + group_seconds.pop(joined)

    # The closest pairs that were not joined.
    closest_not_joined = []
    for cosine, first, second in closest_pairs(voices)[:5]:
        together = seconds_together(turns, members[first], members[second])
        closest_not_joined.append({"first": first, "second": second, "cosine": round(cosine, 3),
                                   "together_sec": round(together, 1)})

    # Every DiariZen name -> the name of its group (a speaker that was never measured stays itself).
    group_of = {}
    for speaker in speech_seconds:
        group_of[speaker] = speaker
    for group, names in members.items():
        for name in names:
            group_of[name] = group

    # The turns with the group names; the turns of one person that now overlap become one turn.
    joined_turns = []
    for start, end, speaker in turns:
        joined_turns.append((start, end, group_of[speaker]))
    joined_turns = join_overlapping(joined_turns)

    # Numbered again by speech time.
    numbers = speaker_numbers(joined_turns)

    final_turns = []
    for start, end, speaker in joined_turns:
        final_turns.append((start, end, numbers[speaker]))

    final_names = {}
    for speaker in speech_seconds:
        final_names[speaker] = numbers[group_of[speaker]]

    return final_turns, joins, closest_not_joined, final_names


# ======================================================================================================================
# The diarized audio: the speaker turns, in order, with the same speaker in a row joined (the last cells of 03)
# ======================================================================================================================

def join_turns(turns, diarize_config):
    """
    The speakers in the order they talk, as pieces to cut out of the recording: two or more turns of the same speaker
    in a row become one piece.

    turns: [(start, end, speaker), ...] sorted by start (as common.read_rttm gives them).
    Returns [{"start", "end", "speaker", "turns", "longest_pause", "inside"}, ...] sorted by start:
        turns          how many of DiariZen's turns the piece joins
        longest_pause  the longest pause between those turns, in seconds (0 for a single turn)
        inside         True for a turn that lies inside another speaker's speech (it overlaps that piece)

    Going through the turns in time order:
        - a turn of the speaker of the current piece is added to it, with the pause before it
          (unless that pause is longer than JOIN_MAX_GAP_SEC, when that is set: then it starts a new piece);
        - a turn of another speaker that lies entirely inside the current speaker's speech (a "mhm" while they talk)
          gets a piece of its own, and the current piece goes on (unless INSIDE_TURN_SPLITS is True);
        - any other turn of another speaker ends the current piece and starts a new one.
    Then, in time order, two pieces in a row of the same speaker are joined too, when nobody else talks between them
    (join_neighbours): e.g. two "mhm" inside A's speech with only A's pause between them.
    A piece inside A's speech can still be followed by a piece of the same speaker when A talks between them:
    they are two turns, not one, and stay two files.
    """
    # In time order (read_rttm already gives them so; sorting again costs nothing).
    turns = sorted(turns)

    pieces = []
    current = None

    for start, end, speaker in turns:

        # The first turn starts the first piece.
        if current is None:
            current = {"start": start, "end": end, "speaker": speaker, "turns": 1, "longest_pause": 0.0, "inside": False}
            continue

        # The same speaker again: join it to the current piece, when the pause before it is short enough.
        if speaker == current["speaker"]:
            pause = max(0.0, start - current["end"])
            pause_too_long = diarize_config.JOIN_MAX_GAP_SEC is not None and pause > diarize_config.JOIN_MAX_GAP_SEC

            if not pause_too_long:
                current["end"] = max(current["end"], end)
                current["turns"] += 1
                current["longest_pause"] = max(current["longest_pause"], pause)
                continue

        # Another speaker, entirely inside the current speaker's speech: a piece of its own; the current piece goes on.
        elif end <= current["end"] and not diarize_config.INSIDE_TURN_SPLITS:
            pieces.append({"start": start, "end": end, "speaker": speaker, "turns": 1, "longest_pause": 0.0,
                           "inside": True})
            continue

        # Otherwise the current piece ends here, and this turn starts the next one.
        pieces.append(current)
        current = {"start": start, "end": end, "speaker": speaker, "turns": 1, "longest_pause": 0.0, "inside": False}

    if current is not None:
        pieces.append(current)

    # In time order (a piece inside another one comes right after the one it is inside),
    # with the same speaker's pieces in a row joined.
    pieces.sort(key=lambda piece: (piece["start"], piece["end"]))
    pieces = join_neighbours(pieces, turns, diarize_config)

    # How many seconds of each piece another speaker also talks (from DiariZen's turns).
    for piece in pieces:
        overlap = 0.0
        for start, end, speaker in turns:
            if speaker != piece["speaker"] and start < piece["end"] and end > piece["start"]:
                overlap += min(end, piece["end"]) - max(start, piece["start"])
        piece["overlap_sec"] = round(overlap, 2)

        piece["start"] = round(piece["start"], 3)
        piece["end"] = round(piece["end"], 3)
        piece["longest_pause"] = round(piece["longest_pause"], 2)

    return pieces


def join_neighbours(pieces, turns, diarize_config):
    """
    Joins two pieces in a row (pieces sorted by start) of the same speaker into one, with the pause between them,
    when no other speaker talks in that pause (DiariZen's turns) and the pause is not longer than JOIN_MAX_GAP_SEC
    (when that is set). The joined piece is "inside" only when both were.
    """
    joined = []

    for piece in pieces:
        if joined and joined[-1]["speaker"] == piece["speaker"]:
            last = joined[-1]
            pause = max(0.0, piece["start"] - last["end"])
            pause_too_long = diarize_config.JOIN_MAX_GAP_SEC is not None and pause > diarize_config.JOIN_MAX_GAP_SEC

            # Does another speaker talk in the pause between the two pieces?
            someone_else_talks = False
            for start, end, speaker in turns:
                if speaker != piece["speaker"] and start < piece["start"] and end > last["end"]:
                    someone_else_talks = True
                    break

            if not pause_too_long and not someone_else_talks:
                last["end"] = max(last["end"], piece["end"])
                last["turns"] += piece["turns"]
                last["longest_pause"] = max(last["longest_pause"], piece["longest_pause"], pause)
                last["inside"] = last["inside"] and piece["inside"]
                continue

        joined.append(dict(piece))

    return joined


def trim_to_speech(pieces, speech, level, diarize_config):
    """
    Trims every piece to its speech (Silero), before it is written. The pauses inside a piece stay.

    speech: Silero's speech in the whole recording, [(start, end), ...] in seconds (sounds.speech_segments).
    level:  the level of every 10 ms of the recording, in dB (sounds.levels_db).
    Returns (kept, dropped): dropped = the pieces with no Silero speech in them (only when DROP_NO_SPEECH).

    At each end, at most TRIM_MARGIN_SEC of the silence next to the speech is kept: the cut goes to the quietest
    10 ms between the speech and TRIM_MARGIN_SEC away from it. A piece never grows: the cut stays inside it, so no
    other speaker's audio comes in. Every kept piece gets:
        speech_sec     seconds of Silero speech in it
        cut_at_start   seconds cut off at its start (its DiariZen turn started that much earlier)
        cut_at_end     seconds cut off at its end
    """
    frames_per_second = 100
    margin_frames = int(round(diarize_config.TRIM_MARGIN_SEC * frames_per_second))

    kept = []
    dropped = []

    for piece in pieces:

        # Silero's speech inside this piece: where it starts first, where it ends last, and how much there is.
        first_speech = None
        last_speech = None
        speech_seconds = 0.0
        for start, end in speech:
            if end <= piece["start"] or start >= piece["end"]:
                continue

            start = max(start, piece["start"])
            end = min(end, piece["end"])

            if first_speech is None:
                first_speech = start
            last_speech = end
            speech_seconds += end - start

        # No speech at all: drop it (or keep it untouched).
        if first_speech is None:
            if diarize_config.DROP_NO_SPEECH:
                dropped.append(piece)
            else:
                piece["speech_sec"] = 0.0
                piece["cut_at_start"] = 0.0
                piece["cut_at_end"] = 0.0
                kept.append(piece)
            continue

        piece_first_frame = int(np.ceil(piece["start"] * frames_per_second))
        piece_end_frame = min(len(level), int(np.floor(piece["end"] * frames_per_second)))

        # The new start: the start of the quietest 10 ms in the margin before the first speech.
        speech_frame = int(round(first_speech * frames_per_second))
        lowest = max(piece_first_frame, speech_frame - margin_frames)
        if lowest < speech_frame:
            quietest = lowest + int(np.argmin(level[lowest:speech_frame]))
            new_start = max(piece["start"], quietest / frames_per_second)
        else:
            new_start = piece["start"]

        # The new end: the end of the quietest 10 ms in the margin after the last speech.
        speech_frame = int(round(last_speech * frames_per_second))
        highest = min(piece_end_frame, speech_frame + margin_frames)
        if speech_frame < highest:
            quietest = speech_frame + int(np.argmin(level[speech_frame:highest]))
            new_end = min(piece["end"], (quietest + 1) / frames_per_second)
        else:
            new_end = piece["end"]

        piece["cut_at_start"] = round(new_start - piece["start"], 3)
        piece["cut_at_end"] = round(piece["end"] - new_end, 3)
        piece["start"] = round(new_start, 3)
        piece["end"] = round(new_end, 3)
        piece["speech_sec"] = round(speech_seconds, 2)
        kept.append(piece)

    return kept, dropped


# ======================================================================================================================
# What 03 leaves out (the "left out" cell at the end of 03_diarize, scripts/dropped.py)
# ======================================================================================================================

def what_03_left_out(saved, n_frames):
    """
    Where 03's files leave the recording out, and why. saved: config.DIARIZED_DIR/<name>.json (the files' list).

    Returns {reason: mask}, True for every 10 ms (n_frames of them) that is in no file, for one of three reasons:
        "nobody talks (DiariZen)"   no DiariZen turn there
        "trimmed off an edge"       inside a turn of DiariZen, but trim_to_speech cut it off (next to Silero's speech)
        "piece with no speech"      a whole piece dropped because Silero hears no speech in it (DROP_NO_SPEECH)
    """
    from ..dropped import mask_of

    # What the files hold.
    file_spans = []
    for piece in saved["pieces"]:
        file_spans.append((piece["start"], piece["end"]))
    in_a_file = mask_of(file_spans, n_frames)

    # The pieces before trim_to_speech cut their edges (a file made without trimming has no cut_at_*).
    spans_before_trim = []
    for piece in saved["pieces"]:
        spans_before_trim.append((piece["start"] - piece.get("cut_at_start", 0.0),
                                  piece["end"] + piece.get("cut_at_end", 0.0)))
    in_a_piece_before_trim = mask_of(spans_before_trim, n_frames)

    # The pieces dropped whole.
    dropped_spans = []
    for piece in saved.get("dropped", []):
        dropped_spans.append((piece["start"], piece["end"]))
    in_a_dropped_piece = mask_of(dropped_spans, n_frames)

    # Every left-out 10 ms gets one reason: trimmed first, then dropped, else nobody talks there.
    left_out = ~in_a_file
    trimmed = left_out & in_a_piece_before_trim
    dropped_whole = left_out & in_a_dropped_piece & ~trimmed
    nobody_talks = left_out & ~trimmed & ~dropped_whole

    return {
        "nobody talks (DiariZen)": nobody_talks,
        "trimmed off an edge": trimmed,
        "piece with no speech": dropped_whole,
    }
