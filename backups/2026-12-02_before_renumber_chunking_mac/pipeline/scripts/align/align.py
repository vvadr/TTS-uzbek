"""
06: numbers as words, how well the text matches the audio, and vocal bursts. It needs the text of step 05.

For every chunk (the models get a 16 kHz copy; the chunk itself is not changed):

    - MMS (a speech model that gives, every 20 ms, the probability of every letter) listens to the chunk.
      Every number or symbol in the text gets all its possible readings (text.readings), and MMS keeps the one
      that fits the audio best. "text" becomes the text with those words.
    - Forced alignment: MMS lines the text up with the audio, letter by letter. How sure it is of every letter
      tells how well the text matches the audio.
    - The Vocal Burst Locator gives, every 20 ms, the probability of a laugh, cough, sneeze, sigh, gasp, cry or scream.

The results are kept in config.CACHE_DIR/align.json, so a second run only does the chunks that are new.

What it adds to every chunk of metadata.json:
    text            the transcript with numbers and symbols as words (text_asr keeps step 05's)
    scores.align    conf: the mean letter probability of the alignment (low = the text does not match the audio);
                    min_word: the worst word's; numbers: [{written, said, readings_tried}, ...];
                    fillers: filler words in the text; unreadable: characters a TTS front end can't read
    scores.bursts   conf: 1 - the highest burst probability; max: that probability;
                    sec: time at or above BURST_THRESHOLD; regions: [{start, end, probability}, ...]
                    (seconds from the chunk's start, and the mean probability there)
"""

import math
import time

import numpy as np
import soundfile as sf
import torch
from tqdm.auto import tqdm

from .. import common
from .. import text as T
from ..metadata import upgrade
from . import config as align_config      # this step's settings (align/config.py)


# ======================================================================================================================
# MMS: letters every 20 ms
# ======================================================================================================================

class MMS:
    """facebook/mms-1b-all with its Uzbek (Latin) adapter: the probability of every letter, every 20 ms."""

    def __init__(self, config):
        from transformers import AutoProcessor, Wav2Vec2ForCTC

        self.device = torch.device(config.DEVICE)

        self.processor = AutoProcessor.from_pretrained(align_config.MMS_MODEL, target_lang=align_config.MMS_LANG)

        # ignore_mismatched_sizes: the model is stored with its English output layer; the Uzbek adapter replaces it.
        model = Wav2Vec2ForCTC.from_pretrained(align_config.MMS_MODEL, target_lang=align_config.MMS_LANG,
                                               ignore_mismatched_sizes=True)
        self.model = model.eval().to(self.device)

        self.vocab = self.processor.tokenizer.get_vocab()          # letter -> its number in the model
        self.blank = self.processor.tokenizer.pad_token_id         # the "no letter here" symbol
        self.letters = set("abcdefghijklmnopqrstuvwxyz'") & set(self.vocab)

    @torch.inference_mode()
    def emissions(self, audio_16k):
        """The log-probability of every letter in every 20 ms frame of the audio: [frames, letters]."""
        features = self.processor.feature_extractor(audio_16k, sampling_rate=16000, return_tensors="pt")
        logits = self.model(features.input_values.to(self.device)).logits.float()
        return torch.log_softmax(logits, -1)[0].cpu()

    def spoken(self, word):
        """The letters of a word that MMS knows (no punctuation, no digits): "Bo‘ladi," -> "bo'ladi"."""
        word = word.lower().translate(T.APOS)
        return "".join(letter for letter in word if letter in self.letters)

    def force_align(self, emissions, text):
        """
        Lines the text up with the audio.
        Returns (letters per word, the letter of every frame, the score of every frame),
        or None when the text has no letters, or is too long for the audio.
        """
        import torchaudio.functional as audio_functions

        words = []
        for token in text.split():
            letters = self.spoken(token)
            if letters:
                words.append(letters)

        letter_ids = [self.vocab[letter] for word in words for letter in word]
        if not letter_ids:
            return None

        try:
            alignment, frame_scores = audio_functions.forced_align(
                emissions[None], torch.tensor([letter_ids], dtype=torch.int32), blank=self.blank)
        except Exception:
            return None

        letters_per_word = [len(word) for word in words]
        return letters_per_word, alignment[0], frame_scores[0]

    def loglik(self, emissions, text):
        """How well a text fits the audio, as one number (higher = better)."""
        aligned = self.force_align(emissions, text)
        if aligned is None:
            return -math.inf
        return float(aligned[2].sum())

    def scores(self, emissions, text):
        """The mean letter probability of the alignment, and that of the worst word."""
        import torchaudio.functional as audio_functions

        aligned = self.force_align(emissions, text)
        if aligned is None:
            return {"conf": 0.0, "min_word": 0.0}

        letters_per_word, alignment, frame_scores = aligned

        # One probability per letter: its frames merged.
        letter_spans = audio_functions.merge_tokens(alignment, frame_scores.exp())
        letter_probs = np.array([span.score for span in letter_spans])

        # The mean letter probability of every word.
        word_ends = np.cumsum(letters_per_word)
        word_probs = []
        for n_letters, word_end in zip(letters_per_word, word_ends):
            word_probs.append(letter_probs[word_end - n_letters:word_end].mean())

        return {"conf": round(float(letter_probs.mean()), 3), "min_word": round(float(min(word_probs)), 3)}

    def numbers_as_words(self, emissions, text):
        """
        The text with every number / symbol written as the reading that fits the audio best.
        Returns (new text, [[written, said, readings tried], ...]).
        """
        matches = list(T.EXPR.finditer(text))
        if not matches:
            return text, []

        # Every reading of every number (each reading only once).
        candidates = [list(dict.fromkeys(T.readings(match))) for match in matches]

        # One number at a time: try each of its readings, with the other numbers as picked so far.
        picked = [0] * len(matches)

        for i, readings_of_it in enumerate(candidates):
            if len(readings_of_it) <= 1:
                continue

            best_score = None
            for choice in range(len(readings_of_it)):
                trial = picked[:i] + [choice] + picked[i + 1:]
                score = self.loglik(emissions, T.render(text, matches, candidates, trial))

                if best_score is None or score > best_score:
                    best_score = score
                    picked[i] = choice

        new_text = T.render(text, matches, candidates, picked)

        found = []
        for i, match in enumerate(matches):
            found.append([match.group(), candidates[i][picked[i]], len(candidates[i])])

        return new_text, found


# ======================================================================================================================
# The Vocal Burst Locator
# ======================================================================================================================

class BurstLocator(torch.nn.Module):
    """
    Vocal Burst Locator v2 (laion/vocalburst-locator, Apache-2.0): a Whisper-small encoder and a small head that gives
    a burst probability every 20 ms of a 30 s window. Built as in the repository's inference.py; model_v2.pt holds all
    the weights (the names whisper, proj, temporal and out must stay as they are, because the weights are stored by
    these names).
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

        weights = torch.load(hf_hub_download(align_config.BURST_REPO, align_config.BURST_FILE), map_location="cpu")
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
        """The burst probability of every 20 ms of 16 kHz audio, worked out in windows of 30 s."""
        samples_per_frame = 320                   # 20 ms at 16 kHz
        window = 480000                           # 30 s at 16 kHz
        n_frames = math.ceil(len(audio_16k) / samples_per_frame)

        parts = []
        for start in range(0, max(len(audio_16k), 1), window):
            piece = audio_16k[start:start + window]

            features = self.feature_extractor(piece, sampling_rate=16000, return_tensors="pt").input_features
            probabilities = torch.sigmoid(self(features.to(self.device_name)))[0].float().cpu().numpy()

            # The model always gives 30 s of frames; keep the frames of this piece.
            parts.append(probabilities[:math.ceil(len(piece) / samples_per_frame)])

        if parts:
            all_probs = np.concatenate(parts)
        else:
            all_probs = np.zeros(0, np.float32)

        # Exactly n_frames values.
        return np.pad(all_probs, (0, max(0, n_frames - len(all_probs))))[:n_frames]


def burst_scores(probabilities, threshold, frame_sec=0.02):
    """scores.bursts of one chunk (see the top of this file); regions as [[start, end, mean probability], ...]."""
    is_burst = probabilities >= threshold

    regions = []
    for start, end in common.runs(is_burst):
        regions.append([round(start * frame_sec, 2), round(end * frame_sec, 2),
                        round(float(probabilities[start:end].mean()), 3)])

    if len(probabilities) > 0:
        highest = float(probabilities.max())
    else:
        highest = 0.0

    return {
        "conf": round(1.0 - highest, 3),
        "max": round(highest, 3),
        "sec": round(is_burst.sum() * frame_sec, 2),
        "regions": regions,
    }


# ======================================================================================================================
# Running the stage
# ======================================================================================================================

def analyse(mms, locator, config, chunk):
    """Numbers as words, the alignment and the vocal bursts of one chunk."""
    samples, sample_rate = sf.read(str(config.DATASET / chunk["file"]), dtype="float32")
    audio_16k = common.resample16(samples, sample_rate)

    emissions = mms.emissions(audio_16k)
    new_text, numbers = mms.numbers_as_words(emissions, chunk["text_asr"])

    align = mms.scores(emissions, new_text)
    align["numbers"] = numbers
    align["fillers"] = T.fillers(new_text)
    align["unreadable"] = sorted(set(T.UNREADABLE.findall(new_text)))

    bursts = burst_scores(locator.probs(audio_16k), align_config.BURST_THRESHOLD)

    return {"text": new_text, "align": align, "bursts": bursts}


def cache_key(chunk):
    """The cache name of a chunk's result: its chunk key and its text (a new text is analysed again)."""
    return common.chunk_key(chunk) + "|" + chunk["text_asr"]


def run(config):
    """Analyses every chunk of metadata.json that has text and is not in the cache yet (all of them with config.FORCE)."""
    meta = common.load_metadata(config)
    cache_path = config.CACHE_DIR / "align.json"

    if config.FORCE:
        cache = {}
    else:
        cache = common.load_json(cache_path, {})

    with_text = [chunk for chunk in meta["chunks"] if "text_asr" in chunk]
    if len(with_text) < len(meta["chunks"]):
        print(f"WARNING: {len(meta['chunks']) - len(with_text)} chunks have no text yet (run 05_transcribe): skipped")

    to_do = [chunk for chunk in with_text if cache_key(chunk) not in cache]

    minutes_to_do = sum(chunk["duration"] for chunk in to_do) / 60
    print(f"{len(with_text) - len(to_do)} chunks analysed before, {len(to_do)} to go ({minutes_to_do:.1f} min of audio)")

    if to_do:
        mms = MMS(config)
        locator = BurstLocator(config)
        started = time.time()

        try:
            for count, chunk in enumerate(tqdm(to_do, unit="chunk"), start=1):
                cache[cache_key(chunk)] = analyse(mms, locator, config, chunk)

                # Save the cache now and then, so an interruption loses little.
                if count % 100 == 0:
                    common.save_json(cache_path, cache)
        finally:
            common.save_json(cache_path, cache)

        print(f"done in {(time.time() - started) / 60:.1f} min")

    # Write the results into metadata.json.
    for chunk in with_text:
        result = cache.get(cache_key(chunk))
        if result:
            chunk["text"] = result["text"]
            chunk["scores"]["align"] = dict(result["align"])
            chunk["scores"]["bursts"] = dict(result["bursts"])
            upgrade(chunk)                     # the cache keeps lists; metadata.json gets labelled fields

    common.save_metadata(config, meta)

    # What was done.
    done = [chunk for chunk in with_text if "align" in chunk["scores"]]
    if done:
        for stage in ("align", "bursts"):
            confs = np.array([chunk["scores"][stage]["conf"] for chunk in done])
            print(f"{stage:7} conf percentiles 5/25/50: {np.round(np.percentile(confs, [5, 25, 50]), 3)}")

        with_numbers = sum(1 for chunk in done if chunk["scores"]["align"]["numbers"])
        with_fillers = sum(1 for chunk in done if chunk["scores"]["align"]["fillers"])
        with_unreadable = sum(1 for chunk in done if chunk["scores"]["align"]["unreadable"])
        with_burst = sum(1 for chunk in done if chunk["scores"]["bursts"]["sec"] > 0)
        print(f"texts with numbers or symbols said as words: {with_numbers}; with fillers: {with_fillers}; "
              f"with unreadable characters: {with_unreadable}; with a vocal burst: {with_burst}")
