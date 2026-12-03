"""Score a diarization against a hand-labelled reference: the diarization error rate (DER).

DER = (missed speech + false alarm + speaker confusion) / total speech in the reference.
  - missed speech:    the reference has speech, the model has none
  - false alarm:      the model has speech, the reference has none
  - speaker confusion: both have speech, but the model gives it to the wrong speaker
Speaker names do not matter: SPEAKER_00 is matched to "alice" automatically, whichever way round it fits best.

You need two RTTM files (one line per speaker turn: SPEAKER <uri> 1 <start> <duration> <NA> <NA> <name> <NA> <NA>):
  - the reference: labelled by a person, for example in Audacity, for a stretch of audio
  - the hypothesis: what the model made, for example outputs/diarization/<name>.rttm (stage 02) or the file that
    test/diarize.ipynb saves

Run it from the project folder, with the project venv:

    .venv-unified/bin/python scripts/evaluate_der.py <reference.rttm> <hypothesis.rttm> [options]

Options:
    --collar 0.25         seconds ignored around every turn boundary (people disagree on exact boundaries; 0.25 is the
                          usual value, so say which one you used when you report a DER)
    --count-overlap       also score the moments where two people talk at once (by default they are skipped)
    --excerpt-start 300   the reference covers only a stretch of the recording: its start and end in seconds, as in the
    --excerpt-end 900     recording. The hypothesis is cut to that stretch and moved so it starts at 0, because the
                          reference is expected to start at 0 (as Audacity writes it when you label a cut excerpt).
    --per-speaker         also print how many seconds of each reference speaker were given to which model speaker

Example, a reference labelled on seconds 300-900 of a recording, scored against the stage-02 diarization:
    .venv-unified/bin/python scripts/evaluate_der.py reference.rttm "outputs/diarization/<name>.rttm" \
        --excerpt-start 300 --excerpt-end 900
"""
import argparse
from pathlib import Path

from pyannote.core import Segment
from pyannote.database.util import load_rttm
from pyannote.metrics.diarization import DiarizationErrorRate


def read_one_annotation(rttm_path):
    """Read an RTTM file that holds one recording and return its turns (an Annotation)."""
    annotations_by_recording = load_rttm(str(rttm_path))

    # An RTTM file can hold several recordings. Scoring only makes sense for one, so stop if there are more.
    if len(annotations_by_recording) != 1:
        recording_names = sorted(annotations_by_recording)
        raise SystemExit(
            f"{rttm_path} holds {len(annotations_by_recording)} recordings {recording_names}; expected exactly 1."
        )

    return next(iter(annotations_by_recording.values()))


def cut_to_excerpt(hypothesis, excerpt_start, excerpt_end):
    """Keep only the turns inside [excerpt_start, excerpt_end] and move them so that excerpt_start becomes 0."""
    excerpt_segment = Segment(excerpt_start, excerpt_end)

    # mode="intersection" cuts a turn that crosses the border instead of dropping it or keeping it whole.
    cut_hypothesis = hypothesis.crop(excerpt_segment, mode="intersection")

    # Move every turn earlier by excerpt_start, so the times match a reference that starts at 0.
    moved_hypothesis = cut_hypothesis.empty()
    for turn, track_name, speaker in cut_hypothesis.itertracks(yield_label=True):
        moved_turn = Segment(turn.start - excerpt_start, turn.end - excerpt_start)
        moved_hypothesis[moved_turn, track_name] = speaker

    return moved_hypothesis


def seconds_per_speaker_pair(reference, hypothesis):
    """For each reference speaker, how many seconds the model gave to each of its own speakers (a confusion table)."""
    seconds_by_pair = {}

    for reference_speaker in reference.labels():
        reference_turns = reference.label_timeline(reference_speaker)

        for hypothesis_speaker in hypothesis.labels():
            hypothesis_turns = hypothesis.label_timeline(hypothesis_speaker)

            # The overlap of the two timelines is the time both say "this speaker is talking".
            shared_seconds = reference_turns.crop(hypothesis_turns, mode="intersection").duration()
            if shared_seconds > 0:
                seconds_by_pair[(reference_speaker, hypothesis_speaker)] = shared_seconds

    return seconds_by_pair


def main():
    parser = argparse.ArgumentParser(description="Diarization error rate of a hypothesis against a reference.")
    parser.add_argument("reference_rttm", type=Path, help="turns labelled by a person")
    parser.add_argument("hypothesis_rttm", type=Path, help="turns made by the model")
    parser.add_argument("--collar", type=float, default=0.25, help="seconds ignored around each boundary")
    parser.add_argument("--count-overlap", action="store_true", help="also score overlapping speech")
    parser.add_argument("--excerpt-start", type=float, default=None, help="start of the reference, in seconds")
    parser.add_argument("--excerpt-end", type=float, default=None, help="end of the reference, in seconds")
    parser.add_argument("--per-speaker", action="store_true", help="print the speaker confusion table")
    arguments = parser.parse_args()

    # Step 1: read both files.
    reference = read_one_annotation(arguments.reference_rttm)
    hypothesis = read_one_annotation(arguments.hypothesis_rttm)

    # Step 2: if the reference covers only a stretch of the recording, cut the hypothesis to the same stretch.
    only_one_border_given = (arguments.excerpt_start is None) != (arguments.excerpt_end is None)
    if only_one_border_given:
        raise SystemExit("Give both --excerpt-start and --excerpt-end, or neither.")
    if arguments.excerpt_start is not None:
        hypothesis = cut_to_excerpt(hypothesis, arguments.excerpt_start, arguments.excerpt_end)

    # Step 3: score only the part of the audio the reference covers. Its first and last turn mark that part.
    scored_region = reference.get_timeline().extent()

    # Step 4: compute the error rate. skip_overlap=True is the default here: moments with two speakers are not scored.
    metric = DiarizationErrorRate(collar=arguments.collar, skip_overlap=not arguments.count_overlap)
    details = metric(reference, hypothesis, uem=scored_region, detailed=True)

    # Step 5: print the result in seconds and in percent of the reference speech.
    total_seconds = details["total"]
    print(f"scored region        : {scored_region.start:.1f} s to {scored_region.end:.1f} s")
    print(f"reference speakers   : {len(reference.labels())}   model speakers: {len(hypothesis.labels())}")
    print(f"collar               : {arguments.collar} s   overlap scored: {arguments.count_overlap}")
    print(f"reference speech     : {total_seconds:.1f} s")
    for error_name in ["missed detection", "false alarm", "confusion"]:
        error_seconds = details[error_name]
        error_percent = 100 * error_seconds / total_seconds if total_seconds > 0 else 0.0
        print(f"{error_name:<21}: {error_seconds:6.1f} s  ({error_percent:.1f} %)")
    print(f"DIARIZATION ERROR RATE: {100 * details['diarization error rate']:.1f} %")

    # Step 6 (optional): who was mixed up with whom.
    if arguments.per_speaker:
        print("\nreference speaker -> model speaker: seconds in both")
        seconds_by_pair = seconds_per_speaker_pair(reference, hypothesis)
        for (reference_speaker, hypothesis_speaker), shared_seconds in sorted(seconds_by_pair.items()):
            print(f"  {reference_speaker:<14} -> {hypothesis_speaker:<14} {shared_seconds:7.1f} s")


if __name__ == "__main__":
    main()
