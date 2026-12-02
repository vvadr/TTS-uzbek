"""06: numbers as words, how well the text matches the audio, and vocal bursts. Needs 05's text.

Per chunk (16 kHz copies for the models; the chunk itself is not changed):
- MMS (CTC, Uzbek Latin adapter) hears the chunk. Every number or symbol in the text gets its possible readings
  (text.readings) and MMS keeps the one that fits the audio best; text becomes the text with those words.
- Forced alignment of that text to MMS's letter probabilities.
- The Vocal Burst Locator v2 gives every 20 ms a probability of a laugh, cough, sneeze, sigh, gasp, cry or scream.
Results are cached in C.CACHE_DIR/align.json. Adds to every chunk of metadata.json:
  text            the transcript with numbers and symbols as words (text_asr keeps 05's)
  scores.align    conf: mean letter probability of the alignment (low = the text does not match the audio);
                  min_word: the worst word's; numbers: [{written, said, readings_tried}, ...];
                  fillers: filler words in the text; unreadable: characters a TTS front end can't read
  scores.bursts   conf: 1 - the highest burst probability; max: that probability;
                  sec: time at or above BURST_THRESHOLD; regions: [{start, end, probability}, ...] (seconds in the
                  chunk, mean probability)
"""
import math
import time

import numpy as np
import soundfile as sf
import torch
from tqdm.auto import tqdm

from . import common, text as T
from .metadata import upgrade


class MMS:
    """facebook/mms-1b-all with the Uzbek (Latin) adapter: letter probabilities every 20 ms."""

    def __init__(self, C):
        from transformers import AutoProcessor, Wav2Vec2ForCTC
        self.dev = torch.device(C.DEVICE)
        self.processor = AutoProcessor.from_pretrained(C.MMS_MODEL, target_lang=C.MMS_LANG)
        self.model = Wav2Vec2ForCTC.from_pretrained(C.MMS_MODEL, target_lang=C.MMS_LANG,
                                                    ignore_mismatched_sizes=True).eval().to(self.dev)
        self.vocab = self.processor.tokenizer.get_vocab()
        self.blank = self.processor.tokenizer.pad_token_id
        self.letters = set("abcdefghijklmnopqrstuvwxyz'") & set(self.vocab)

    @torch.inference_mode()
    def emissions(self, x16):
        iv = self.processor.feature_extractor(x16, sampling_rate=16000, return_tensors="pt").input_values.to(self.dev)
        return torch.log_softmax(self.model(iv).logits.float(), -1)[0].cpu()

    def spoken(self, word):
        """The letters of a word that MMS knows (no punctuation, no digits)."""
        return "".join(ch for ch in word.lower().translate(T.APOS) if ch in self.letters)

    def force_align(self, em, text):
        """(tokens per word, alignment, frame scores), or None when the text has no letters or doesn't fit the audio."""
        import torchaudio.functional as AF
        words = [w for w in (self.spoken(t) for t in text.split()) if w]
        toks = [self.vocab[ch] for w in words for ch in w]
        if not toks:
            return None
        try:
            al, sc = AF.forced_align(em[None], torch.tensor([toks], dtype=torch.int32), blank=self.blank)
        except Exception:
            return None
        return [len(w) for w in words], al[0], sc[0]

    def loglik(self, em, text):
        r = self.force_align(em, text)
        return -math.inf if r is None else float(r[2].sum())

    def scores(self, em, text):
        """Mean letter probability of the alignment, and that of the worst word."""
        import torchaudio.functional as AF
        r = self.force_align(em, text)
        if r is None:
            return dict(conf=0.0, min_word=0.0)
        sizes, al, sc = r
        spans = AF.merge_tokens(al, sc.exp())
        letter = np.array([s.score for s in spans])
        ends = np.cumsum(sizes)
        per_word = [letter[e - n:e].mean() for n, e in zip(sizes, ends)]
        return dict(conf=round(float(letter.mean()), 3), min_word=round(float(min(per_word)), 3))

    def numbers_as_words(self, em, text):
        """(text with every number / symbol as the reading MMS finds most likely, [[written, said, tried], ...])."""
        ms = list(T.EXPR.finditer(text))
        if not ms:
            return text, []
        cands = [list(dict.fromkeys(T.readings(m))) for m in ms]
        pick = [0] * len(ms)
        for i, cs in enumerate(cands):          # one number at a time, the others as picked so far
            if len(cs) > 1:
                pick[i] = max(range(len(cs)), key=lambda k: self.loglik(em, T.render(text, ms, cands,
                                                                                      pick[:i] + [k] + pick[i + 1:])))
        return T.render(text, ms, cands, pick), [[m.group(), cands[i][pick[i]], len(cands[i])] for i, m in enumerate(ms)]


class BurstLocator(torch.nn.Module):
    """Vocal Burst Locator v2 (laion/vocalburst-locator, Apache-2.0): a Whisper-small encoder and a small head, one
    burst probability per 20 ms of a 30 s window. Built as in the repo's inference.py; model_v2.pt holds all weights."""

    def __init__(self, C, whisper_id="openai/whisper-small"):
        super().__init__()
        from huggingface_hub import hf_hub_download
        from transformers import WhisperConfig, WhisperFeatureExtractor, WhisperModel
        self.whisper = WhisperModel(WhisperConfig.from_pretrained(whisper_id))
        d_model = self.whisper.config.d_model
        hidden = max(256, d_model // 2)
        self.proj = torch.nn.Sequential(torch.nn.Linear(d_model, hidden), torch.nn.GELU(), torch.nn.Dropout(0.1))
        self.temporal = torch.nn.Sequential(torch.nn.Conv1d(hidden, hidden, kernel_size=7, padding=3),
                                            torch.nn.GELU(), torch.nn.Dropout(0.1))
        self.out = torch.nn.Linear(hidden, 1)
        state = torch.load(hf_hub_download(C.BURST_REPO, C.BURST_FILE), map_location="cpu")
        self.load_state_dict(state, strict=True)
        self.fe = WhisperFeatureExtractor.from_pretrained(whisper_id)
        self.dev = torch.device(C.DEVICE)
        self.eval().to(self.dev)

    def forward(self, input_features):
        h = self.proj(self.whisper.encoder(input_features=input_features).last_hidden_state)
        h = self.temporal(h.permute(0, 2, 1)).permute(0, 2, 1)
        return self.out(h).squeeze(-1)

    @torch.inference_mode()
    def probs(self, x16):
        """Burst probability of every 20 ms of x16 (16 kHz), in 30 s windows."""
        n = math.ceil(len(x16) / 320)
        out = []
        for s in range(0, max(len(x16), 1), 480000):
            feats = self.fe(x16[s:s + 480000], sampling_rate=16000, return_tensors="pt").input_features.to(self.dev)
            out.append(torch.sigmoid(self(feats))[0].float().cpu().numpy()[:math.ceil(len(x16[s:s + 480000]) / 320)])
        p = np.concatenate(out) if out else np.zeros(0, np.float32)
        return np.pad(p, (0, max(0, n - len(p))))[:n]


def burst_scores(p, threshold, frame_sec=0.02):
    on = p >= threshold
    regions = [[round(a * frame_sec, 2), round(b * frame_sec, 2), round(float(p[a:b].mean()), 3)]
               for a, b in common.runs(on)]
    top = float(p.max()) if len(p) else 0.0
    return dict(conf=round(1.0 - top, 3), max=round(top, 3), sec=round(on.sum() * frame_sec, 2), regions=regions)


def analyse(mms, locator, C, c):
    x, sr = sf.read(str(C.DATASET / c["file"]), dtype="float32")
    x16 = common.resample16(x, sr)
    em = mms.emissions(x16)
    text, nums = mms.numbers_as_words(em, c["text_asr"])
    align = dict(mms.scores(em, text), numbers=nums, fillers=T.fillers(text),
                 unreadable=sorted(set(T.UNREADABLE.findall(text))))
    return dict(text=text, align=align, bursts=burst_scores(locator.probs(x16), C.BURST_THRESHOLD))


def run(C):
    """Analyses every chunk of metadata.json that has text and is not in the cache (all of them with C.FORCE)."""
    meta = common.load_metadata(C)
    cache_path = C.CACHE_DIR / "align.json"
    cache = {} if C.FORCE else common.load_json(cache_path, {})
    have = [c for c in meta["chunks"] if "text_asr" in c]
    if len(have) < len(meta["chunks"]):
        print(f"WARNING: {len(meta['chunks']) - len(have)} chunks have no text yet (run 05_transcribe): skipped")
    key = lambda c: common.chunk_key(c) + "|" + c["text_asr"]   # new text = analysed again
    todo = [c for c in have if key(c) not in cache]
    print(f"{len(have) - len(todo)} chunks analysed before, {len(todo)} to go "
          f"({sum(c['duration'] for c in todo) / 60:.1f} min of audio)")
    if todo:
        mms, locator = MMS(C), BurstLocator(C)
        t0 = time.time()
        try:
            for k, c in enumerate(tqdm(todo, unit="chunk"), 1):
                cache[key(c)] = analyse(mms, locator, C, c)
                if k % 100 == 0:
                    common.save_json(cache_path, cache)
        finally:
            common.save_json(cache_path, cache)
        print(f"done in {(time.time() - t0) / 60:.1f} min")
    for c in have:
        r = cache.get(key(c))
        if r:
            c["text"] = r["text"]
            c["scores"]["align"], c["scores"]["bursts"] = dict(r["align"]), dict(r["bursts"])
            upgrade(c)                                     # the cache's lists as labelled fields
    common.save_metadata(C, meta)
    done = [c for c in have if "align" in c["scores"]]
    if done:
        for stage in ("align", "bursts"):
            v = np.array([c["scores"][stage]["conf"] for c in done])
            print(f"{stage:7} conf percentiles 5/25/50: {np.round(np.percentile(v, [5, 25, 50]), 3)}")
        print(f"texts with numbers or symbols said as words: {sum(bool(c['scores']['align']['numbers']) for c in done)}; "
              f"with fillers: {sum(bool(c['scores']['align']['fillers']) for c in done)}; "
              f"with unreadable characters: {sum(bool(c['scores']['align']['unreadable']) for c in done)}; "
              f"with a vocal burst: {sum(c['scores']['bursts']['sec'] > 0 for c in done)}")
