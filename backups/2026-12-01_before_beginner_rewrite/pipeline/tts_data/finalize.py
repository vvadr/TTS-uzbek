"""07: speaker scores, one overall confidence, the guardrails, loudness and manifests -> C.DATASET_TRAIN.

- TitaNet gives every chunk a voice embedding (cached in C.CACHE_DIR/speakers.npz). A speaker's average voice is the
  duration-weighted mean of its chunks of at least MIN_EMB_SEC, without the chunk being scored (leave one out).
  scores.speaker: conf = cosine of the chunk's voice to its speaker's average voice (clipped to 0-1); 0 for the
                  "unknown" speaker of 04, which is no one voice and has no average;
                  other = the highest cosine to another speaker of the same recording; nearest = that speaker.
- confidence = geometric mean of the "conf" of the stages in CONFIDENCE_PARTS (each floored at 0.01).
- Guardrails (config.py): a chunk goes into the training set only when it passes every check (guardrails()); a chunk
  that fails gets its reasons in "excluded" and stays in dataset/ (and in dataset_train/excluded.csv).
- dataset_train/ holds only the chunks that pass: each brought to TARGET_LUFS (never above PEAK_DBFS), 16-bit 48 kHz;
  train.txt / val.txt "chunks/<file>.wav|text|speaker" (VAL_SHARE of each speaker's chunks of 1.5-15 s go to val);
  metadata.json with their scores; confidence.csv, least sure first; excluded.csv, the chunks left out and why.
- dataset/metadata.json keeps every chunk, with its split (train / val / null) and its reasons.
"""
import csv
import os
import random
import re
import shutil
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import soundfile as sf
from tqdm.auto import tqdm

from . import common

TWO_SPEAKERS = re.compile(r"(?:^|\s)[–—](?=\s|\w)")   # Whisper starts another speaker's line with a dash
MEANING = {"diarization": "Nemotron unsure who speaks", "speech": "SAVA unsure it is speech",
           "boundaries": "an edge cuts through speech", "denoise": "much noise or music under the speech",
           "asr": "Whisper unsure of the words", "align": "the text does not match the audio",
           "speaker": "the voice does not match the speaker"}


# ------------------------------------------------------------------------------------------------- guardrails
def guardrails(C, c):
    """Why chunk c may not go into the training set: ["reason: detail", ...]; empty when it passes every check."""
    s, why = c["scores"], []
    unknown = c["speaker"].endswith("_" + common.UNKNOWN)
    if not c.get("text"):
        why.append("no text: the ASR heard no words")
    if unknown:
        why.append("speaker unknown: Nemotron gave this speech to nobody")
    if C.MIN_TRAIN_SEC is not None and c["duration"] < C.MIN_TRAIN_SEC:
        why.append(f"too short: {c['duration']} s < {C.MIN_TRAIN_SEC} s")
    if C.MAX_OVERLAP_SEC is not None and s["diarization"]["overlap_sec"] > C.MAX_OVERLAP_SEC:
        why.append(f"two speakers at once: {s['diarization']['overlap_sec']} s")
    if TWO_SPEAKERS.search(c.get("text") or ""):
        why.append("two speakers in the transcript: a dash")
    if s.get("asr", {}).get("loop"):
        why.append("Whisper loop: a word or phrase repeats")
    al = s.get("align", {})
    if al.get("fillers"):
        why.append("filler words: " + " ".join(al["fillers"]))
    if al.get("unreadable"):
        why.append("unreadable characters: " + " ".join(al["unreadable"]))
    b = s.get("bursts", {})
    if C.MAX_BURST_PROB is not None and b.get("max", 0.0) >= C.MAX_BURST_PROB:
        why.append(f"vocal burst left in the speech: probability {b['max']}")
    sp = s.get("speaker", {})
    if not unknown and sp.get("other") is not None and sp.get("conf") is not None and sp["other"] > sp["conf"]:
        why.append(f"voice closer to another speaker: {sp['nearest']} {sp['other']} > own {sp['conf']}")
    for stage, limit in [("diarization", C.MIN_DIAR_CONF), ("speech", C.MIN_SPEECH_CONF),
                         ("boundaries", C.MIN_BOUNDARY_CONF), ("denoise", C.MIN_DENOISE_CONF),
                         ("asr", C.MIN_ASR_CONF), ("align", C.MIN_ALIGN_CONF), ("speaker", C.MIN_SPEAKER_CONF)]:
        if limit is None or (unknown and stage in ("diarization", "speaker")):
            continue
        v = s.get(stage, {}).get("conf")
        if v is None or v < limit:
            why.append(f"{MEANING[stage]}: {stage} {v} < {limit}")
    if C.MIN_CONFIDENCE is not None and (c.get("confidence") or 0.0) < C.MIN_CONFIDENCE:
        why.append(f"low confidence: {c.get('confidence')} < {C.MIN_CONFIDENCE}")
    return why


# ------------------------------------------------------------------------------------------------- speakers
def embeddings(C, chunks):
    """{chunk key: unit voice embedding}, from the cache plus TitaNet on the chunks not in it."""
    import torch
    path = C.CACHE_DIR / "speakers.npz"
    have = {}
    if path.exists() and not C.FORCE:
        z = np.load(path)
        have = {str(k): e for k, e in zip(z["keys"], z["embs"])}
    todo = sorted((c for c in chunks if common.chunk_key(c) not in have), key=lambda c: c["duration"])
    print(f"voice embeddings: {len(chunks) - len(todo)} cached, {len(todo)} to compute "
          f"({sum(c['duration'] for c in todo) / 60:.1f} min of audio)")
    if todo:
        from nemo.collections.asr.models import EncDecSpeakerLabelModel
        dev = torch.device(C.DEVICE)
        titanet = EncDecSpeakerLabelModel.from_pretrained(C.SPEAKER_MODEL).eval().to(dev)
        batches, cur = [], []
        for c in todo:                         # batches of similar length, up to 64 chunks or 300 s of audio
            if cur and (len(cur) == 64 or sum(x["duration"] for x in cur) + c["duration"] > 300):
                batches.append(cur)
                cur = []
            cur.append(c)
        batches.append(cur)
        with torch.inference_mode():
            for batch in tqdm(batches, desc="TitaNet"):
                xs = [common.resample16(*sf.read(str(C.DATASET / c["file"]), dtype="float32")) for c in batch]
                lens = torch.tensor([max(len(x), 8000) for x in xs], device=dev)   # at least 0.5 s (zeros after)
                sig = torch.zeros(len(xs), int(lens.max()), device=dev)
                for i, x in enumerate(xs):
                    sig[i, :len(x)] = torch.from_numpy(x)
                _, emb = titanet.forward(input_signal=sig, input_signal_length=lens)
                emb = torch.nn.functional.normalize(emb.float(), dim=-1).cpu().numpy()
                for c, e in zip(batch, emb):
                    have[common.chunk_key(c)] = e
        keys = sorted(have)
        tmp = path.with_name("speakers.tmp.npz")
        np.savez(tmp, keys=np.array(keys), embs=np.stack([have[k] for k in keys]))
        os.replace(tmp, path)
    return {common.chunk_key(c): have[common.chunk_key(c)] for c in chunks}


def cosine(e, v):
    """Cosine of unit vector e to the (unnormalized) average voice v; None when v is empty."""
    norm = float(np.linalg.norm(v))
    return float(e @ v) / norm if norm > 1e-6 else None


def speaker_scores(C, chunks, E):
    """scores.speaker of every chunk (see the module doc)."""
    total = defaultdict(float)                 # speaker -> duration-weighted sum of its long chunks' embeddings
    unknown = {c["speaker"] for c in chunks if c["speaker"].endswith("_" + common.UNKNOWN)}
    for c in chunks:
        if c["duration"] >= C.MIN_EMB_SEC and c["speaker"] not in unknown:
            total[c["speaker"]] = total[c["speaker"]] + E[common.chunk_key(c)] * c["duration"]
    for c in chunks:
        e, spk = E[common.chunk_key(c)], c["speaker"]
        own = 0.0 if spk in unknown else None
        if spk in total:                       # its own speaker's average, without the chunk itself
            own = cosine(e, total[spk] - (e * c["duration"] if c["duration"] >= C.MIN_EMB_SEC else 0))
        others = {s: cosine(e, v) for s, v in total.items() if s != spk and s[:3] == spk[:3]}
        others = {s: v for s, v in others.items() if v is not None}
        near = max(others, key=others.get) if others else None
        c["scores"]["speaker"] = dict(conf=None if own is None else round(min(max(own, 0.0), 1.0), 3),
                                      other=round(others[near], 3) if near else None, nearest=near)


# ------------------------------------------------------------------------------------------------- loudness
def normalize(C, c, out_dir):
    """Writes chunk c at TARGET_LUFS (never above PEAK_DBFS) as 16-bit; returns the gain in dB."""
    import pyloudnorm
    x, sr = sf.read(str(C.DATASET / c["file"]), dtype="float32")
    assert sr == C.SAMPLE_RATE, (c["file"], sr)                     # never resampled
    loud = pyloudnorm.Meter(sr).integrated_loudness(x) if len(x) >= 0.4 * sr else -np.inf  # BS.1770 needs 400 ms
    peak = float(np.abs(x).max()) or 1e-9
    gain = C.TARGET_LUFS - loud if np.isfinite(loud) else 0.0
    gain = min(gain, C.PEAK_DBFS - 20 * np.log10(peak))
    y = np.clip(x * np.float32(10 ** (gain / 20)), -1.0, 1.0)
    sf.write(str(out_dir / c["file"]), y, sr, subtype="PCM_16")
    return round(float(gain), 2)


# ------------------------------------------------------------------------------------------------- run
GUARDRAILS = ["MIN_TRAIN_SEC", "MAX_OVERLAP_SEC", "MIN_DIAR_CONF", "MIN_SPEECH_CONF", "MIN_BOUNDARY_CONF",
              "MIN_DENOISE_CONF", "MIN_ASR_CONF", "MIN_ALIGN_CONF", "MAX_BURST_PROB", "MIN_SPEAKER_CONF", "MIN_CONFIDENCE"]


def run(C):
    meta = common.load_metadata(C)
    chunks = meta["chunks"]
    missing = Counter(s for c in chunks for s in C.CONFIDENCE_PARTS if s != "speaker" and s not in c["scores"])
    if missing:
        print(f"WARNING: chunks without some stage scores (run 05 and 06 first?): {dict(missing)}")
    speaker_scores(C, chunks, embeddings(C, chunks))
    for c in chunks:
        c["confidence"] = common.geometric_mean([c["scores"].get(s, {}).get("conf") for s in C.CONFIDENCE_PARTS])
        c["excluded"] = guardrails(C, c)
        c.pop("gain_db", None)
    listed = [c for c in chunks if not c["excluded"]]
    rng, val = random.Random(C.SEED), set()
    for spk in sorted({c["speaker"] for c in listed}):
        mine = [c for c in listed if c["speaker"] == spk]
        fits = sorted(c["file"] for c in mine if 1.5 <= c["duration"] <= 15)
        val |= set(rng.sample(fits, min(round(C.VAL_SHARE * len(mine)), len(fits))))
    for c in chunks:
        c["split"] = None if c["excluded"] else "val" if c["file"] in val else "train"

    tmp = C.DATASET_TRAIN.with_name(C.DATASET_TRAIN.name + ".tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    (tmp / "chunks").mkdir(parents=True)
    with ThreadPoolExecutor(8) as pool:
        for c, gain in zip(listed, tqdm(pool.map(lambda c: normalize(C, c, tmp), listed), total=len(listed),
                                        desc="loudness")):
            c["gain_db"] = gain
    settings = dict(TARGET_LUFS=C.TARGET_LUFS, PEAK_DBFS=C.PEAK_DBFS, VAL_SHARE=C.VAL_SHARE, SEED=C.SEED,
                    MIN_EMB_SEC=C.MIN_EMB_SEC, CONFIDENCE_PARTS=C.CONFIDENCE_PARTS,
                    **{k: getattr(C, k) for k in GUARDRAILS})
    common.save_metadata(C, dict({k: v for k, v in meta.items() if k != "chunks"}, chunks=listed,
                                 final_settings=settings), path=tmp / "metadata.json")
    for split in ("train", "val"):
        (tmp / f"{split}.txt").write_text("".join(f"{c['file']}|{c['text'].replace('|', ' ')}|{c['speaker']}\n"
                                                  for c in listed if c["split"] == split), encoding="utf-8")
    with open(tmp / "confidence.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["file", "speaker", "duration", "confidence", *C.CONFIDENCE_PARTS, "text"])
        for c in sorted(listed, key=lambda c: c["confidence"] if c["confidence"] is not None else -1):
            w.writerow([c["file"], c["speaker"], c["duration"], c["confidence"],
                        *[c["scores"].get(s, {}).get("conf") for s in C.CONFIDENCE_PARTS], c["text"]])
    with open(tmp / "excluded.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["file (in ../dataset/)", "speaker", "duration", "confidence", "reasons", "text"])
        for c in sorted((c for c in chunks if c["excluded"]), key=lambda c: c["file"]):
            w.writerow([c["file"], c["speaker"], c["duration"], c["confidence"], "; ".join(c["excluded"]),
                        c.get("text", "")])
    shutil.rmtree(C.DATASET_TRAIN, ignore_errors=True)
    os.replace(tmp, C.DATASET_TRAIN)
    meta["final_settings"] = settings
    common.save_metadata(C, meta)              # dataset/metadata.json: every chunk, with its split and reasons
    summary(C, chunks)


def summary(C, chunks):
    listed = [c for c in chunks if not c["excluded"]]
    minutes = lambda rows: sum(c["duration"] for c in rows) / 60
    print(f"\n{C.DATASET_TRAIN.name}: {len(listed)} of {len(chunks)} chunks pass the guardrails, {minutes(listed):.1f} of "
          f"{minutes(chunks):.1f} min, {C.SAMPLE_RATE} Hz; train {sum(c['split'] == 'train' for c in chunks)}, "
          f"val {sum(c['split'] == 'val' for c in chunks)}")
    reasons = Counter(r.split(":")[0] for c in chunks for r in c["excluded"])
    alone = Counter(c["excluded"][0].split(":")[0] for c in chunks if len(c["excluded"]) == 1)
    print(f"left out: {len(chunks) - len(listed)} chunks, {minutes(chunks) - minutes(listed):.1f} min. Reasons "
          "(a chunk may have several; 'only' = the chunk's one reason, so relaxing it would let the chunk in):")
    for r, k in reasons.most_common():
        print(f"  {r:42} {k:4d} chunks, only {alone.get(r, 0):3d}")
    conf = np.array([c["confidence"] for c in listed if c["confidence"] is not None])
    if len(conf):
        print(f"confidence of the training set, percentiles 5/25/50/75: {np.round(np.percentile(conf, [5, 25, 50, 75]), 3)}")
    print(f"{'speaker':16} {'train min':>9} {'chunks':>7} {'left out':>9} {'median confidence':>18}")
    for spk in sorted({c["speaker"] for c in chunks}):
        mine = [c for c in listed if c["speaker"] == spk]
        cs = [c["confidence"] for c in mine if c["confidence"] is not None]
        print(f"{spk:16} {minutes(mine):9.1f} {len(mine):7d} "
              f"{sum(1 for c in chunks if c['speaker'] == spk and c['excluded']):9d} "
              f"{np.median(cs) if cs else float('nan'):18.3f}")
    print(f"the chunks left out and why: {C.DATASET_TRAIN / 'excluded.csv'}")
