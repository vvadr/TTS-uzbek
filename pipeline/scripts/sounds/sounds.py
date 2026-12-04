"""
04 sounds: every laugh, breath, sigh, cough... in a recording, where it is and what it is.

Why: the TTS should learn these sounds together with a tag in the text ([laughs], [breathes], ...). So the chunks must
keep them, and the text must say where they are. This stage finds them once, in the whole speech-only recording (step 02),
and saves them; the later stages look them up by time.

How, step by step (one function each; the notebook calls them in this order):

    1. speech_segments   Silero VAD: where somebody speaks, as (start, end) in seconds.
    2. BurstLocator      The Vocal Burst Locator: the probability of a laugh, cough, sneeze, sigh, gasp, cry or scream,
                         every 20 ms. It does not look for breaths.
    3. find_places       The places that may hold a sound:
                           "burst"  where the locator's probability is BURST_THRESHOLD or more,
                           "pause"  the audible parts of Silero's pauses (less than AUDIBLE_DB under the speech level).
                                    Breaths are found this way.
                           "both"   a burst and an audible pause that overlap: one place.
    4. name_sounds       AST (AudioSet labels) hears every place (once per AST_CONTEXTS_SEC, averaged) and names it:
                         the kind (KIND_LABELS) with the highest probability, when it is KIND_MIN_PROB or more;
                         otherwise "unknown".
       tag_for           The tag, only for a sound that is sure and easy to hear: a kind in TAGS, its loudest 10 ms
                         at least TAG_MIN_LOUDEST_DB against speech, at least TAG_MIN_SEC long, and AST's "Speech"
                         at most TAG_MAX_SPEECH_PROB.
    5. who_and_where     Whose sound it is: DiariZen's speaker at that moment ("in a turn"), or the speaker of the nearest
                         turn ("next to a turn", at most NEAR_TURN_SEC away), or nobody ("away from speech").

The results, config.SOUNDS_DIR/<name>.json:
    sounds:  one entry per place, in time order:
             start, end        seconds in the recording
             found_by          "burst", "pause" or "both"
             burst_prob        the locator's highest probability there (0 for a pause)
             loudest_db        its loudest 10 ms against the speech level, in dB (-20 = quieter than speech, +5 = louder)
             kind              laugh, breath, sigh, ... or "unknown"
             kind_prob         AST's probability for that kind (for "unknown": for its best guess)
             conf              how sure the stage is of the sound and its tag, 0 to 1: the same number as kind_prob
                               (a tag needs at least KIND_MIN_PROB); 08 writes it next to the tag in the chunk
             guess             AST's best kind, even when it is under KIND_MIN_PROB
             tag               the text tag (TAGS), or null when the sound gets none (see tag_for)
             no_tag_because    null when it has a tag; else why not: "kind not sure", "kind has no tag",
                               "too quiet", "too short" or "sounds like speech"
             speech_prob       AST's probability that it is speech
             ast_top           AST's 3 most likely labels, with their probabilities
             speaker, place    whose sound it is, and where (see step 5)
    speech:  Silero's speech segments [[start, end], ...]
"""

import math

import numpy as np
import torch

from .. import common
from ..common import FRAMES_PER_SECOND

# This step's settings (sounds/config.py).
from . import config as sounds_config


# The models hear 16 kHz audio (a copy; the 48 kHz recording itself is never changed).
MODEL_RATE = 16000


# ======================================================================================================================
# Loading the models
# ======================================================================================================================

def load_silero():
    """Silero VAD (speech or not). It runs on the CPU: it is small and fast."""
    from silero_vad import load_silero_vad

    return load_silero_vad()


def load_ast(config):
    """AST and its feature extractor: they name a sound with AudioSet's labels."""
    from transformers import ASTFeatureExtractor, ASTForAudioClassification

    extractor = ASTFeatureExtractor.from_pretrained(sounds_config.AST_MODEL)
    model = ASTForAudioClassification.from_pretrained(sounds_config.AST_MODEL)
    model.eval().to(config.DEVICE)

    return extractor, model


class BurstLocator(torch.nn.Module):
    """
    Vocal Burst Locator v2 (laion/vocalburst-locator, Apache-2.0): a Whisper-small encoder and a small head that gives
    a burst probability every 20 ms of a 30 s window. Built as in the repository's inference.py; model_v2.pt holds all
    the weights (the names whisper, proj, temporal and out must stay as they are, because the weights are stored by
    these names). The same model as in the old 05 align stage; here it hears whole recordings.
    """

    def __init__(self, config, whisper_id="openai/whisper-small"):
        super().__init__()

        from huggingface_hub import hf_hub_download
        from transformers import WhisperConfig, WhisperFeatureExtractor, WhisperModel

        self.whisper = WhisperModel(WhisperConfig.from_pretrained(whisper_id))

        width = self.whisper.config.d_model
        hidden = max(256, width // 2)

        self.proj = torch.nn.Sequential(
            torch.nn.Linear(width, hidden), torch.nn.GELU(), torch.nn.Dropout(0.1))
        self.temporal = torch.nn.Sequential(
            torch.nn.Conv1d(hidden, hidden, kernel_size=7, padding=3), torch.nn.GELU(), torch.nn.Dropout(0.1))
        self.out = torch.nn.Linear(hidden, 1)

        weights = torch.load(hf_hub_download(sounds_config.BURST_REPO, sounds_config.BURST_FILE), map_location="cpu")
        self.load_state_dict(weights, strict=True)

        self.feature_extractor = WhisperFeatureExtractor.from_pretrained(whisper_id)
        self.device_name = torch.device(config.DEVICE)
        self.eval().to(self.device_name)

    def forward(self, input_features):
        hidden = self.proj(self.whisper.encoder(input_features=input_features).last_hidden_state)
        hidden = self.temporal(hidden.permute(0, 2, 1)).permute(0, 2, 1)
        return self.out(hidden).squeeze(-1)

    @torch.inference_mode()
    def probs(self, audio_16k):
        """
        The burst probability of every 20 ms of 16 kHz audio of any length.
        The model hears 30 s windows that start every BURST_HOP_SEC. Every 20 ms gets the weighted average of the
        windows that heard it: a window's middle counts the most, its edges little (there the model hears only one
        side of a sound).
        """
        samples_per_frame = 320                       # 20 ms at 16 kHz
        window = 30 * MODEL_RATE                      # 30 s
        hop = int(sounds_config.BURST_HOP_SEC * MODEL_RATE)
        hop = max(samples_per_frame, hop - hop % samples_per_frame)     # a whole number of frames

        n_frames = math.ceil(len(audio_16k) / samples_per_frame)

        # Where the windows start. The last one ends at (or just after) the end of the audio.
        window_starts = list(range(0, max(len(audio_16k) - window, 0) + 1, hop))
        if window_starts[-1] + window < len(audio_16k):
            last_start = math.ceil((len(audio_16k) - window) / samples_per_frame) * samples_per_frame
            window_starts.append(last_start)

        # How much each 20 ms of a window counts: a bell curve, 1 in the middle of the window, near 0 at its edges.
        # (The small 0.01 keeps the first and last moments of the recording, which only a window's edge hears.)
        frames_per_window = window // samples_per_frame
        frame_weights = np.hanning(frames_per_window) + 0.01

        probability_sum = np.zeros(n_frames)
        weight_sum = np.zeros(n_frames)

        for batch_start in range(0, len(window_starts), sounds_config.BURST_BATCH):
            batch = window_starts[batch_start:batch_start + sounds_config.BURST_BATCH]

            pieces = []
            for start in batch:
                pieces.append(audio_16k[start:start + window])

            features = self.feature_extractor(pieces, sampling_rate=MODEL_RATE, return_tensors="pt").input_features
            probabilities = torch.sigmoid(self(features.to(self.device_name))).float().cpu().numpy()

            # Add each window's probabilities to the frames it covers.
            for start, piece, piece_probabilities in zip(batch, pieces, probabilities):
                first_frame = start // samples_per_frame
                frame_count = math.ceil(len(piece) / samples_per_frame)
                frame_count = min(frame_count, n_frames - first_frame, len(piece_probabilities))

                weights = frame_weights[:frame_count]
                probability_sum[first_frame:first_frame + frame_count] += piece_probabilities[:frame_count] * weights
                weight_sum[first_frame:first_frame + frame_count] += weights

        return probability_sum / np.maximum(weight_sum, 1e-9)


# ======================================================================================================================
# Step 1: speech (Silero), and the level of the audio
# ======================================================================================================================

def speech_segments(silero_model, audio_16k):
    """Step 1: where Silero hears speech, as [(start, end), ...] in seconds."""
    from silero_vad import get_speech_timestamps

    timestamps = get_speech_timestamps(
        torch.from_numpy(audio_16k),
        silero_model,
        threshold=sounds_config.SILERO_THRESHOLD,
        sampling_rate=MODEL_RATE,
        min_speech_duration_ms=sounds_config.SILERO_MIN_SPEECH_MS,
        min_silence_duration_ms=sounds_config.SILERO_MIN_SILENCE_MS,
        speech_pad_ms=sounds_config.SILERO_PAD_MS,
    )

    segments = []
    for stamp in timestamps:
        segments.append((stamp["start"] / MODEL_RATE, stamp["end"] / MODEL_RATE))

    return segments


def speech_mask(segments, n_frames):
    """True for every 10 ms frame inside one of the (start, end) segments."""
    mask = np.zeros(n_frames, bool)

    for start, end in segments:
        first = max(0, round(start * FRAMES_PER_SECOND))
        last = min(n_frames, round(end * FRAMES_PER_SECOND))
        mask[first:last] = True

    return mask


def levels_db(audio_16k):
    """The level of every 10 ms of the audio, in dB (0 dB = full scale)."""
    samples_per_frame = MODEL_RATE // FRAMES_PER_SECOND
    n_frames = len(audio_16k) // samples_per_frame

    rows = audio_16k[:n_frames * samples_per_frame].reshape(n_frames, samples_per_frame).astype(np.float64)
    power = np.mean(rows ** 2, axis=1)

    return 10 * np.log10(power + 1e-10)


def speech_level_db(level, is_speech):
    """The recording's typical speech level: the median level of the frames Silero calls speech."""
    if is_speech.any():
        return float(np.median(level[is_speech]))

    return float(np.max(level))


def speech_minutes(segments):
    """How many minutes the (start, end) segments add up to."""
    total = 0.0
    for start, end in segments:
        total += end - start
    return total / 60


# ======================================================================================================================
# Step 3: the places that may hold a sound
# ======================================================================================================================

def join_and_keep(places):
    """
    Joins places (sorted by start) that are closer than JOIN_GAP_SEC, then keeps the ones from MIN_SOUND_SEC to
    MAX_SOUND_SEC long. Each place is a dict with start, end, found_by and burst_prob.
    """
    joined = []

    for place in places:
        if joined and place["start"] - joined[-1]["end"] < sounds_config.JOIN_GAP_SEC:
            last = joined[-1]
            last["end"] = max(last["end"], place["end"])
            last["burst_prob"] = max(last["burst_prob"], place["burst_prob"])
            if last["found_by"] != place["found_by"]:
                last["found_by"] = "both"
        else:
            joined.append(dict(place))

    kept = []
    for place in joined:
        length = place["end"] - place["start"]
        if sounds_config.MIN_SOUND_SEC <= length <= sounds_config.MAX_SOUND_SEC:
            kept.append(place)

    return kept


def burst_places(burst_probabilities):
    """The places where the locator's probability is BURST_THRESHOLD or more (20 ms frames)."""
    frame_sec = 0.02
    is_burst = burst_probabilities >= sounds_config.BURST_THRESHOLD

    places = []
    for start, end in common.runs(is_burst):
        places.append({
            "start": start * frame_sec,
            "end": end * frame_sec,
            "found_by": "burst",
            "burst_prob": float(burst_probabilities[start:end].max()),
        })

    return places


def pause_places(level, speech_level, is_speech):
    """The audible parts of Silero's pauses: 10 ms frames that are not speech and less than AUDIBLE_DB under speech."""
    is_audible = level >= speech_level - sounds_config.AUDIBLE_DB

    places = []
    for start, end in common.runs(is_audible & ~is_speech):
        places.append({
            "start": start / FRAMES_PER_SECOND,
            "end": end / FRAMES_PER_SECOND,
            "found_by": "pause",
            "burst_prob": 0.0,
        })

    return places


def find_places(burst_probabilities, level, speech_level, is_speech):
    """Step 3: every place that may hold a sound (bursts and audible pauses, joined), in time order."""
    places = burst_places(burst_probabilities) + pause_places(level, speech_level, is_speech)
    places.sort(key=lambda place: place["start"])

    places = join_and_keep(places)

    # How loud each place is at its loudest, under the speech level.
    for place in places:
        first = int(place["start"] * FRAMES_PER_SECOND)
        last = max(first + 1, int(math.ceil(place["end"] * FRAMES_PER_SECOND)))
        place["loudest_db"] = round(float(level[first:last].max()) - speech_level, 1)
        place["start"] = round(place["start"], 2)
        place["end"] = round(place["end"], 2)
        place["burst_prob"] = round(place["burst_prob"], 3)

    return places


# ======================================================================================================================
# Steps 4 and 5: what each sound is, and whose it is
# ======================================================================================================================

@torch.inference_mode()
def name_sounds(ast_extractor, ast_model, audio_16k, places):
    """Step 4: AST hears every place and names it (fills kind, kind_prob, guess, tag, speech_prob, ast_top)."""
    labels = ast_model.config.id2label

    # The label numbers of every kind.
    label_number = {}
    for number, name in labels.items():
        label_number[name] = number

    kind_numbers = {}
    for kind, names in sounds_config.KIND_LABELS.items():
        kind_numbers[kind] = [label_number[name] for name in names]

    speech_number = label_number["Speech"]

    for batch_start in range(0, len(places), sounds_config.AST_BATCH):
        batch = places[batch_start:batch_start + sounds_config.AST_BATCH]

        # AST hears every place once for each context of AST_CONTEXTS_SEC (audio added on both sides);
        # the probabilities of the hearings are averaged.
        probabilities = 0.0
        for context_sec in sounds_config.AST_CONTEXTS_SEC:
            context = int(context_sec * MODEL_RATE)

            pieces = []
            for place in batch:
                first = max(0, int(place["start"] * MODEL_RATE) - context)
                last = min(len(audio_16k), int(place["end"] * MODEL_RATE) + context)
                pieces.append(audio_16k[first:last])

            features = ast_extractor(pieces, sampling_rate=MODEL_RATE, return_tensors="pt").input_values
            logits = ast_model(features.to(ast_model.device)).logits
            probabilities = probabilities + torch.sigmoid(logits).float().cpu().numpy()

        probabilities = probabilities / len(sounds_config.AST_CONTEXTS_SEC)

        for place, label_probabilities in zip(batch, probabilities):

            # The kind with the highest probability.
            best_kind = "unknown"
            best_probability = 0.0
            for kind, numbers in kind_numbers.items():
                kind_probability = float(label_probabilities[numbers].max())
                if kind_probability > best_probability:
                    best_kind = kind
                    best_probability = kind_probability

            if best_probability >= sounds_config.KIND_MIN_PROB:
                place["kind"] = best_kind
            else:
                place["kind"] = "unknown"

            place["kind_prob"] = round(best_probability, 3)
            place["conf"] = round(best_probability, 3)
            place["guess"] = best_kind
            place["speech_prob"] = round(float(label_probabilities[speech_number]), 3)
            place["tag"], place["no_tag_because"] = tag_for(place)

            # AST's 3 most likely labels, whatever they are.
            top_numbers = np.argsort(label_probabilities)[::-1][:3]
            place["ast_top"] = []
            for number in top_numbers:
                place["ast_top"].append([labels[int(number)], round(float(label_probabilities[number]), 3)])


def tag_for(place):
    """
    The tag of one named sound, only when it is sure and easy to hear (the user, 2026-12-03: "tags hearable and
    reliable"). Returns (tag, None), or (None, the first reason it gets no tag).
    """
    length = place["end"] - place["start"]

    if place["kind"] == "unknown":
        return None, "kind not sure"

    if place["kind"] not in sounds_config.TAGS:
        return None, "kind has no tag"

    if place["loudest_db"] < sounds_config.TAG_MIN_LOUDEST_DB:
        return None, "too quiet"

    if length < sounds_config.TAG_MIN_SEC:
        return None, "too short"

    if place["speech_prob"] > sounds_config.TAG_MAX_SPEECH_PROB:
        return None, "sounds like speech"

    return sounds_config.TAGS[place["kind"]], None


def who_and_where(places, turns):
    """
    Step 5: whose sound each place is, from DiariZen's turns [(start, end, speaker), ...]:
        "in a turn"          a speaker DiariZen has talking at the middle of the sound
        "next to a turn"     no one talks there; the nearest turn is at most NEAR_TURN_SEC away: its speaker
        "away from speech"   no turn that close: speaker None
    """
    for place in places:
        middle = (place["start"] + place["end"]) / 2

        place["speaker"] = None
        place["place"] = "away from speech"

        # Inside a turn?
        for turn_start, turn_end, speaker in turns:
            if turn_start <= middle < turn_end:
                place["speaker"] = speaker
                place["place"] = "in a turn"
                break

        if place["speaker"] is not None:
            continue

        # Next to a turn?
        nearest_distance = sounds_config.NEAR_TURN_SEC
        for turn_start, turn_end, speaker in turns:
            distance = max(turn_start - place["end"], place["start"] - turn_end, 0.0)
            if distance <= nearest_distance:
                nearest_distance = distance
                place["speaker"] = speaker
                place["place"] = "next to a turn"


# ======================================================================================================================
# What the notebook prints
# ======================================================================================================================

def kind_table(places):
    """{kind: (how many, seconds)}, the kinds with tags first (in TAGS order), then the others, then "unknown"."""
    counts = {}
    for place in places:
        kind = place["kind"]
        if kind not in counts:
            counts[kind] = [0, 0.0]
        counts[kind][0] += 1
        counts[kind][1] += place["end"] - place["start"]

    order = list(sounds_config.TAGS) + list(sounds_config.KIND_LABELS) + ["unknown"]

    table = {}
    for kind in order:
        if kind in counts and kind not in table:
            table[kind] = (counts[kind][0], counts[kind][1])

    return table


def print_kinds(places, indent="    "):
    """
    One line per kind: how many, how long, how many found by each way, and how many got the tag
    (and why the others did not).
    """
    for kind, (count, seconds) in kind_table(places).items():
        found = {"burst": 0, "pause": 0, "both": 0}
        with_tag = 0
        why_not = {}
        for place in places:
            if place["kind"] != kind:
                continue

            found[place["found_by"]] += 1

            if place.get("tag"):
                with_tag += 1
            elif kind in sounds_config.TAGS:
                reason = place.get("no_tag_because") or "?"
                why_not[reason] = why_not.get(reason, 0) + 1

        if kind in sounds_config.TAGS:
            tag = f"{sounds_config.TAGS[kind]} on {with_tag}"
            if why_not:
                tag += "; no tag: " + ", ".join(f"{reason} {number}" for reason, number in why_not.items())
        else:
            tag = "no tag"

        print(f"{indent}{kind:8s} {count:5d}  {seconds / 60:5.1f} min   "
              f"(burst {found['burst']}, pause {found['pause']}, both {found['both']})   {tag}")


def settings():
    """The settings the sounds were found with, saved next to them."""
    names = ["TAGS", "KIND_LABELS", "KIND_MIN_PROB", "BURST_THRESHOLD", "BURST_HOP_SEC", "SILERO_THRESHOLD",
             "SILERO_MIN_SPEECH_MS", "SILERO_MIN_SILENCE_MS", "SILERO_PAD_MS", "AUDIBLE_DB", "JOIN_GAP_SEC",
             "MIN_SOUND_SEC", "MAX_SOUND_SEC", "AST_MODEL", "AST_CONTEXTS_SEC", "NEAR_TURN_SEC",
             "TAG_MIN_LOUDEST_DB", "TAG_MIN_SEC", "TAG_MAX_SPEECH_PROB"]

    values = {}
    for name in names:
        values[name] = getattr(sounds_config, name)
    return values
