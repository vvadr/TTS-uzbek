"""07: speaker scores, one overall confidence, loudness and manifests -> C.DATASET_TRAIN.

- TitaNet gives every chunk a voice embedding (cached in C.CACHE_DIR/speakers.npz). A speaker's average voice is the
  duration-weighted mean of its chunks of at least MIN_EMB_SEC, without the chunk being scored (leave one out).
  scores.speaker: conf = cosine of the chunk's voice to its speaker's average voice (clipped to 0-1); 0 for the
                  "unknown" speaker of 04, which is no one voice and has no average;
                  other = the highest cosine to another speaker of the same recording; nearest = that speaker.
- confidence = geometric mean of the "conf" of the stages in CONFIDENCE_PARTS (each floored at 0.01).
- Every chunk is brought to TARGET_LUFS (never above PEAK_DBFS) and written as 16-bit 48 kHz.
- train.txt / val.txt: "chunks/<file>.wav|text|speaker" for every chunk with text (and confidence >= MIN_CONFIDENCE
  when it is set); VAL_SHARE of each speaker's chunks of 1.5-15 s go to val.
- metadata.json keeps every chunk with all its scores; confidence.csv lists them, least sure first.
Nothing is dropped or relabelled.
"""
import csv
import os
import random
import shutil
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import soundfile as sf
from tqdm.auto import tqdm

from . import common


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
def run(C):
    meta = common.load_metadata(C)
    chunks = meta["chunks"]
    missing = Counter(s for c in chunks for s in C.CONFIDENCE_PARTS if s != "speaker" and s not in c["scores"])
    if missing:
        print(f"WARNING: chunks without some stage scores (run 05 and 06 first?): {dict(missing)}")
    speaker_scores(C, chunks, embeddings(C, chunks))
    for c in chunks:
        c["confidence"] = common.geometric_mean([c["scores"].get(s, {}).get("conf") for s in C.CONFIDENCE_PARTS])

    tmp = C.DATASET_TRAIN.with_name(C.DATASET_TRAIN.name + ".tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    (tmp / "chunks").mkdir(parents=True)
    with ThreadPoolExecutor(8) as pool:
        gains = dict(zip((c["file"] for c in chunks),
                         tqdm(pool.map(lambda c: normalize(C, c, tmp), chunks), total=len(chunks), desc="loudness")))
    listed = [c for c in chunks if c.get("text") and (C.MIN_CONFIDENCE is None or (c["confidence"] or 0) >= C.MIN_CONFIDENCE)]
    rng, val = random.Random(C.SEED), set()
    for spk in sorted({c["speaker"] for c in listed}):
        mine = [c for c in listed if c["speaker"] == spk]
        fits = sorted(c["file"] for c in mine if 1.5 <= c["duration"] <= 15)
        val |= set(rng.sample(fits, min(round(C.VAL_SHARE * len(mine)), len(fits))))
    in_list = {c["file"] for c in listed}
    rows = []
    for c in chunks:
        split = ("val" if c["file"] in val else "train") if c["file"] in in_list else None
        rows.append(dict(c, gain_db=gains[c["file"]], split=split))
    common.save_json(tmp / "metadata.json", dict(
        {k: v for k, v in meta.items() if k != "chunks"}, chunks=rows,
        final_settings=dict(TARGET_LUFS=C.TARGET_LUFS, PEAK_DBFS=C.PEAK_DBFS, VAL_SHARE=C.VAL_SHARE, SEED=C.SEED,
                            MIN_EMB_SEC=C.MIN_EMB_SEC, CONFIDENCE_PARTS=C.CONFIDENCE_PARTS,
                            MIN_CONFIDENCE=C.MIN_CONFIDENCE)))
    for split in ("train", "val"):
        (tmp / f"{split}.txt").write_text("".join(f"{r['file']}|{r['text'].replace('|', ' ')}|{r['speaker']}\n"
                                                  for r in rows if r["split"] == split), encoding="utf-8")
    with open(tmp / "confidence.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["file", "speaker", "duration", "confidence", *C.CONFIDENCE_PARTS, "text"])
        for r in sorted(rows, key=lambda r: r["confidence"] if r["confidence"] is not None else -1):
            w.writerow([r["file"], r["speaker"], r["duration"], r["confidence"],
                        *[r["scores"].get(s, {}).get("conf") for s in C.CONFIDENCE_PARTS], r.get("text", "")])
    shutil.rmtree(C.DATASET_TRAIN, ignore_errors=True)
    os.replace(tmp, C.DATASET_TRAIN)
    common.save_metadata(C, meta)              # dataset/metadata.json gets the speaker scores and confidence too
    summary(C, rows)


def summary(C, rows):
    d = np.array([r["duration"] for r in rows])
    conf = np.array([r["confidence"] for r in rows if r["confidence"] is not None])
    print(f"\n{C.DATASET_TRAIN.name}: {len(rows)} chunks, {d.sum() / 3600:.2f} h, {C.SAMPLE_RATE} Hz; "
          f"train {sum(r['split'] == 'train' for r in rows)}, val {sum(r['split'] == 'val' for r in rows)}, "
          f"not in the manifests {sum(r['split'] is None for r in rows)} (no text"
          + (f" or confidence < {C.MIN_CONFIDENCE}" if C.MIN_CONFIDENCE is not None else "") + ")")
    if len(conf):
        print(f"confidence percentiles 5/25/50/75: {np.round(np.percentile(conf, [5, 25, 50, 75]), 3)}")
    for s in C.CONFIDENCE_PARTS:
        v = np.array([r["scores"][s]["conf"] for r in rows if r["scores"].get(s, {}).get("conf") is not None])
        if len(v):
            print(f"  {s:12} conf percentiles 5/25/50: {np.round(np.percentile(v, [5, 25, 50]), 3)}")
    print(f"{'speaker':16} {'minutes':>8} {'chunks':>7} {'median confidence':>18}")
    for spk in sorted({r["speaker"] for r in rows}):
        mine = [r for r in rows if r["speaker"] == spk]
        cs = [r["confidence"] for r in mine if r["confidence"] is not None]
        print(f"{spk:16} {sum(r['duration'] for r in mine) / 60:8.1f} {len(mine):7d} "
              f"{np.median(cs) if cs else float('nan'):18.3f}")
    print(f"least sure first: {C.DATASET_TRAIN / 'confidence.csv'}")
