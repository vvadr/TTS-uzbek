"""04: chunks. SAVA says when someone speaks, Nemotron says who; the chunks are cut from the denoised recording, at its
quietest points.

1. Speech: frames where SAVA's P(speech) >= SPEECH_THRESHOLD; pauses under MIN_PAUSE_SEC are filled in, speech under
   MIN_SPEECH_SEC is left out.
2. Speaker of every speech frame: of the speakers Nemotron's RTTM has talking there, the most probable one. A frame the
   RTTM has nobody in takes the speaker of the nearest frame of the same run of speech that it has somebody in; a run
   of speech it has nobody in at all is "unknown" (its chunks are named <recording>_unknown). Inside continuous speech,
   a speaker for less than MIN_SPEAKER_SEC takes the label of the longer neighbour (overlap flicker).
3. Stretches: one speaker's speech, until the speaker changes or a pause is longer than MAX_PAUSE_SEC.
4. A stretch longer than MAX_CHUNK_SEC is cut, from its start, at the best pause within reach: a pause scores its
   length in seconds + TURN_WEIGHT x SAVA's highest end-of-turn probability in it + QUIET_WEIGHT x how silent its
   quietest point is. No piece is left under MIN_CHUNK_SEC. With no pause within reach, the cut goes to the quietest
   frame there (a "forced" cut).
5. Edges. SAVA's pauses are not always silent (in a close-miked podcast the breaths are nearly as loud as speech), so
   every edge goes out from the chunk's speech to the first silent frame of the clean audio (SILENCE_DB under the
   speech level), past a breath if need be but at most MAX_EDGE_SEC, and keeps up to EDGE_PAD_SEC of that silence.
   With no silent frame within reach it goes to the quietest frame there. Two chunks that share a pause each stay on
   their side of its quietest frame. Where one chunk ends and the next begins with no pause (a change of speaker, a
   forced cut), the cut moves to the quietest frame within CUT_SEARCH_SEC.
6. MUTE_NON_SPEECH: inside the chunk, everything SAVA calls not speech (step 1) is silenced, with MUTE_RAMP_SEC fades:
   breaths, laughs, coughs, noise, music. The chunk keeps its length and rhythm; 05-07 hear only its speech.
"Level" is the energy of the clean audio in 10 ms frames, smoothed over 30 ms, in dB under the recording's median
level of speech (recordings.<num>.speech_level_db in metadata.json is that median, in dBFS).

Scores of every chunk, each with a 0-1 "conf":
  diarization  conf: Nemotron's mean probability of the chunk's speaker over its speech frames (0 for "unknown");
               other: the highest such mean of any other speaker; overlap_sec: time with 2+ speakers >= DIAR_THRESHOLD
  speech       conf: SAVA's mean P(speech) over the chunk's speech frames; share: speech frames / all its frames
  boundaries   conf: the lower of (1 - the higher P(speech) of the chunk's first and last 10 ms) and how silent its
               louder edge is, after the muting (0 at speech level, 1 at SILENCE_DB under it); edge_db: {start, end}
               level of the edges after the muting; turn_end: SAVA's end-of-turn probability after its last speech
  denoise      conf: share of the original's energy the isolator kept as voice in the chunk's speech; snr_db: voice /
               removed
Every chunk also has cut = {start, end}: how it starts and ends: start / end (of the recording), speaker (another
speaker before / after), long_pause (a pause over MAX_PAUSE_SEC), pause (a shorter pause), forced (a cut inside speech).
"""
import shutil
from collections import Counter

import numpy as np

from . import common, diarize
from .common import RES

UNKNOWN = -2      # speaker index of speech Nemotron has nobody in


def frames(sec):
    return max(1, int(round(sec * RES)))


def loudness(v, sr, n):
    """Level of every 10 ms frame of v in dBFS (mean square, smoothed over 30 ms): n values."""
    hop = sr // RES
    m = min(n, len(v) // hop)
    rows = v[:m * hop].reshape(m, hop)
    e = np.zeros(n)
    e[:m] = np.einsum("ij,ij->i", rows, rows, dtype=np.float64) / hop
    if m < n and len(v) > m * hop:
        e[m] = float(np.mean(v[m * hop:].astype(np.float64) ** 2))
    e = np.convolve(e, np.ones(3) / 3, mode="same")
    return 10 * np.log10(e + 1e-10)


def keep_mask(speech_seg, hop, n, ramp):
    """Gain of every sample of a chunk (n samples): 1 in its speech frames, 0 elsewhere, with linear ramps of ramp samples."""
    m = np.repeat(np.asarray(speech_seg, dtype=np.float32), hop)
    m = np.pad(m, (0, max(0, n - len(m))))[:n]
    if ramp > 1 and n:
        c = np.concatenate([[0.0], np.cumsum(np.pad(m, (ramp // 2, ramp - ramp // 2)), dtype=np.float64)])
        m = (c[ramp:ramp + n] - c[:n]) / ramp          # a moving average: the ramps
    return m.astype(np.float32)


def db_of(y):
    """Level of samples y in dBFS (mean square)."""
    return 10 * np.log10(float(np.mean(np.square(y, dtype=np.float64))) + 1e-10) if len(y) else -100.0


def silent(db, silence_db):
    """How silent a level (dB under the speech level) is: 0 at speech level or louder, 1 at silence_db under it."""
    return float(np.clip(-float(db) / silence_db, 0.0, 1.0))


def edge(level, side, speech_edge, limit, pad, silence_db):
    """Where an edge goes (step 5). side "end": the speech ends at frame speech_edge (exclusive), the frames
    speech_edge..limit-1 are looked at, returns the chunk's end b. side "start": the speech starts at frame
    speech_edge, the frames limit..speech_edge-1 are looked at (nearest the speech first), returns the chunk's start a."""
    seg = level[speech_edge:max(limit, speech_edge)] if side == "end" else level[min(limit, speech_edge):speech_edge][::-1]
    if not len(seg):
        return speech_edge
    quiet = seg <= -silence_db
    if quiet.any():
        i = int(np.argmax(quiet))                  # the first silent frame
        run = np.flatnonzero(~quiet[i:])           # ...and the silence after it, up to pad frames
        k = i + min(pad, int(run[0]) if len(run) else len(seg) - i)
    else:
        k = int(np.argmin(seg))                    # no silence: the quietest frame
    return speech_edge + k if side == "end" else speech_edge - k


# ------------------------------------------------------------------------------------------------- 1-3
def speech_mask(p, threshold, min_speech, min_pause):
    """Speech frames: p >= threshold, pauses under min_pause frames filled in, speech under min_speech left out."""
    m = p >= threshold
    for a, b in common.runs(~m):
        if a > 0 and b < len(m) and b - a < min_pause:
            m[a:b] = True
    for a, b in common.runs(m):
        if b - a < min_speech:
            m[a:b] = False
    return m


def smooth(seg, min_run):
    """seg with every run of one label shorter than min_run frames given its longer neighbour's label, shortest first."""
    seg = seg.copy()
    while True:
        change = np.flatnonzero(np.diff(seg)) + 1
        if not len(change):
            return seg
        starts, ends = np.r_[0, change], np.r_[change, len(seg)]
        lens = ends - starts
        i = int(np.argmin(lens))
        if lens[i] >= min_run:
            return seg
        left = lens[i - 1] if i > 0 else -1
        right = lens[i + 1] if i + 1 < len(lens) else -1
        j = i - 1 if left >= right else i + 1
        seg[starts[i]:ends[i]] = seg[starts[j]]


def speaker_labels(probs, active, speech, min_run):
    """Speaker index of every speech frame, -1 elsewhere, UNKNOWN in a run of speech the RTTM has nobody in (step 2)."""
    best = np.argmax(probs + active, axis=0)       # a speaker the RTTM has talking beats any that it hasn't
    known = active.any(axis=0)
    lab = np.full(len(speech), -1, np.int32)
    for a, b in common.runs(speech):
        k = np.flatnonzero(known[a:b])             # frames of this run the RTTM has somebody in
        if not len(k):
            lab[a:b] = UNKNOWN
            continue
        t = np.arange(b - a)
        nxt = k[np.minimum(np.searchsorted(k, t), len(k) - 1)]                # nearest such frame at or after t
        prv = k[np.maximum(np.searchsorted(k, t, side="right") - 1, 0)]       # ... at or before t
        near = np.where(nxt - t < t - prv, nxt, prv)
        lab[a:b] = smooth(best[a:b][near], min_run)
    return lab


def stretches(speech, lab, max_pause):
    """[(speaker, [(start, end), ...]), ...]: one speaker's runs of speech, in order. A new stretch starts where the
    speaker changes or after a pause longer than max_pause frames."""
    out = []
    for a, b in common.runs(speech):
        seg = lab[a:b]
        change = np.flatnonzero(np.diff(seg)) + 1
        for s, e in zip(np.r_[0, change], np.r_[change, b - a]):
            k, s, e = int(seg[s]), a + int(s), a + int(e)
            if out and out[-1][0] == k and s - out[-1][1][-1][1] <= max_pause:
                out[-1][1].append((s, e))
            else:
                out.append((k, [(s, e)]))
    return out


# ------------------------------------------------------------------------------------------------- 4
def split(rs, level, turn_p, max_len, min_len, C):
    """Pieces [(start, end, start_cut, end_cut)] of one stretch (its speech runs rs), none longer than max_len frames.
    Goes from the start: while the rest is too long, it ends the piece at the best pause between min_len and max_len
    further on that leaves at least min_len after it (a later one on a tie), or at a forced cut (step 4)."""
    assert max_len >= 2 * min_len, "MAX_CHUNK_SEC - 2 x MAX_EDGE_SEC must be at least 2 x MIN_CHUNK_SEC"
    s, end = rs[0][0], rs[-1][1]
    gaps = [(b, a2) for (_, b), (a2, _) in zip(rs, rs[1:])]   # the pauses inside the stretch: (start, end)
    pieces, kind = [], "edge"

    def score(g):
        return ((g[1] - g[0]) / RES + C.TURN_WEIGHT * float(turn_p[g[0]:g[1] + 1].max())
                + C.QUIET_WEIGHT * silent(level[g[0]:g[1]].min(), C.SILENCE_DB), g[0])

    while end - s > max_len:
        reach = [g for g in gaps if min_len <= g[0] - s <= max_len and end - g[1] >= min_len]
        if reach:
            g0, g1 = max(reach, key=score)
            pieces.append((s, g0, kind, "pause"))
            s, kind = g1, "pause"
        else:
            lo, hi = s + min_len, min(s + max_len, end - min_len)
            t = lo + int(np.argmin(level[lo:hi + 1]))
            pieces.append((s, t, kind, "forced"))
            s, kind = t, "forced"
    pieces.append((s, end, kind, "edge"))
    return pieces


# ------------------------------------------------------------------------------------------------- 5 + scores
def edges(chunks, level, n, C):
    """Sets a..b, the frames of every planned chunk, at quiet points (step 5). chunks are in order and don't overlap."""
    pad, reach, search = int(round(C.EDGE_PAD_SEC * RES)), frames(C.MAX_EDGE_SEC), frames(C.CUT_SEARCH_SEC)
    for i, ch in enumerate(chunks):
        if i == 0:
            ch["a"] = edge(level, "start", ch["s0"], max(0, ch["s0"] - reach), pad, C.SILENCE_DB)
        if i == len(chunks) - 1:
            ch["b"] = edge(level, "end", ch["s1"], min(n, ch["s1"] + reach), pad, C.SILENCE_DB)
            break
        nx = chunks[i + 1]
        if nx["s0"] <= ch["s1"]:                   # no pause in between: the quietest frame near the cut
            lo, hi = max(ch["a"] + 1, ch["s1"] - search), min(nx["s1"] - 1, nx["s0"] + search)
            ch["b"] = nx["a"] = lo + int(np.argmin(level[lo:hi + 1])) if hi > lo else lo
        else:                                      # a pause: each side up to its quietest frame m
            m = ch["s1"] + int(np.argmin(level[ch["s1"]:nx["s0"]]))
            ch["b"] = edge(level, "end", ch["s1"], min(m, ch["s1"] + reach), pad, C.SILENCE_DB)
            nx["a"] = edge(level, "start", nx["s0"], max(m, nx["s0"] - reach), pad, C.SILENCE_DB)


def plan(C, speech_p, turn_p, probs, active, db):
    """Chunks of one recording on the 10 ms grid: [dict(spk, a, b, s0, s1, cut)], a..b the chunk, s0..s1 its speech;
    also the speech mask, and the level (db under the median level of speech)."""
    n = len(speech_p)
    speech = speech_mask(speech_p, C.SPEECH_THRESHOLD, frames(C.MIN_SPEECH_SEC), frames(C.MIN_PAUSE_SEC))
    level = db - (np.median(db[speech]) if speech.any() else db.max())
    lab = speaker_labels(probs, active, speech, frames(C.MIN_SPEAKER_SEC))
    max_pause, reach = frames(C.MAX_PAUSE_SEC), frames(C.MAX_EDGE_SEC)   # edges add at most reach on each side
    idx = np.arange(n)
    last = np.maximum.accumulate(np.where(speech, idx, -1))                 # last speech frame at or before t
    nxt = np.minimum.accumulate(np.where(speech, idx, n)[::-1])[::-1]       # first speech frame at or after t
    out = []
    for k, rs in stretches(speech, lab, max_pause):
        for s0, s1, c0, c1 in split(rs, level, turn_p, frames(C.MAX_CHUNK_SEC) - 2 * reach, frames(C.MIN_CHUNK_SEC), C):
            prev = int(last[s0 - 1]) if s0 > 0 else -1                      # speech before the chunk (-1: none)
            after = int(nxt[s1]) if s1 < n else n                           # speech after the chunk (n: none)
            gap0, gap1 = s0 - prev - 1, after - s1
            if c0 == "edge":
                c0 = ("start" if prev < 0 else "speaker" if lab[prev] != k and gap0 <= max_pause else "long_pause")
            if c1 == "edge":
                c1 = ("end" if after >= n else "speaker" if lab[after] != k and gap1 <= max_pause else "long_pause")
            out.append(dict(spk=k, s0=s0, s1=s1, gap1=gap1, cut=[c0, c1]))
    edges(out, level, n, C)
    return out, speech, level


def scores(ch, C, speech, speech_p, turn_p, probs, xx, vv, keep, edge_db):
    """The diarization, speech, boundaries and denoise scores of one planned chunk (see the module doc). xx, vv: the
    chunk's samples in the original and the clean recording; keep: the muting gain; edge_db: [start, end] level of the
    muted chunk's first and last 10 ms, under the recording's speech level."""
    a, b, k = ch["a"], ch["b"], ch["spk"]
    sp = a + np.flatnonzero(speech[a:b])
    mean = probs[:, sp].mean(axis=1) if len(sp) else np.zeros(probs.shape[0])
    if k == UNKNOWN:
        conf, other = 0.0, float(mean.max())
    else:
        conf, other = float(mean[k]), float(np.delete(mean, k).max()) if probs.shape[0] > 1 else 0.0
    overlap = int(((probs[:, a:b] >= C.DIAR_THRESHOLD).sum(axis=0) >= 2).sum())
    s1 = ch["s1"]
    after = min(len(turn_p), s1 + min(ch["gap1"], frames(C.MAX_PAUSE_SEC)) + 1)
    w = keep >= 0.5                                                   # the chunk's speech samples
    xx, vv = xx[w].astype(np.float64), vv[w].astype(np.float64)
    kept, removed = float(np.sum(vv ** 2)), float(np.sum((xx - vv) ** 2))
    edge_conf = min(1.0 - float(max(speech_p[a], speech_p[b - 1])), silent(max(edge_db), C.SILENCE_DB))
    return {
        "diarization": dict(conf=round(conf, 3), other=round(other, 3), overlap_sec=round(overlap / RES, 2)),
        "speech": dict(conf=round(float(speech_p[sp].mean()), 3) if len(sp) else 0.0,
                       share=round(len(sp) / max(b - a, 1), 3)),
        "boundaries": dict(conf=round(edge_conf, 3), edge_db=dict(start=round(float(edge_db[0]), 1),
                                                                  end=round(float(edge_db[1]), 1)),
                           turn_end=round(float(turn_p[s1 - 1:after].max()), 3)),
        "denoise": dict(conf=round(kept / max(kept + removed, 1e-12), 3),
                        snr_db=round(10 * np.log10(max(kept, 1e-12) / max(removed, 1e-12)), 1)),
    }


def fade(y, n):
    n = min(n, len(y) // 2)
    if n:
        ramp = np.linspace(0.0, 1.0, n, dtype=np.float32)
        y[:n] *= ramp
        y[-n:] *= ramp[::-1]
    return y


# ------------------------------------------------------------------------------------------------- run
def inputs(C, path, n):
    """SAVA curves, Nemotron probabilities and RTTM activity of one recording, all on the 10 ms grid of n frames."""
    sv = np.load(C.SPEECH_DIR / f"{path.stem}.npz")
    dz = np.load(C.DIAR_DIR / f"{path.stem}.probs.npz")
    speech_p = common.to_grid(sv["speech"], float(sv["frame_sec"]), n)
    turn_p = common.to_grid(sv["turn"], float(sv["frame_sec"]), n)
    speakers = [str(s) for s in dz["speakers"]]
    probs = common.to_grid(dz["probs"], float(dz["frame_sec"]), n)
    if not speakers:                                    # nobody found: one silent speaker, so the code still runs
        speakers, probs = ["speaker_0"], np.zeros((1, n), np.float32)
    active = np.zeros((len(speakers), n), bool)
    for s, e, spk in common.read_rttm(C.DIAR_DIR / f"{path.stem}.rttm"):
        if spk in speakers:
            active[speakers.index(spk), max(0, round(s * RES)):min(n, round(e * RES))] = True
    return speech_p, turn_p, probs, active, speakers


def run(C, recs):
    """Cuts every recording of recs into chunks: C.DATASET/chunks/*.wav and C.DATASET/metadata.json, made anew."""
    for path in recs.values():
        for need, step in [(C.CLEAN_DIR / path.name, "01_denoise"), (C.DIAR_DIR / f"{path.stem}.probs.npz", "02_diarize"),
                           (C.SPEECH_DIR / f"{path.stem}.npz", "03_speech")]:
            assert need.exists(), f"no {need}: run {step} first"
        assert diarize.done(C, path), (f"{path.name} was diarized from the other audio than DIAR_ON_CLEAN = "
                                       f"{C.DIAR_ON_CLEAN} asks for: run 02_diarize first")
    wav_dir = C.DATASET / "chunks"
    shutil.rmtree(wav_dir, ignore_errors=True)            # chunks are cheap to cut: always made anew
    wav_dir.mkdir(parents=True)
    rows, recordings = [], {}
    for num, path in recs.items():
        x, sr = common.read_mono(path)
        v, sr_v = common.read_mono(C.CLEAN_DIR / path.name)
        assert sr == sr_v == C.SAMPLE_RATE and len(x) == len(v), (path.name, sr, sr_v, len(x), len(v))
        n = int(np.ceil(len(x) / sr * RES))
        speech_p, turn_p, probs, active, speakers = inputs(C, path, n)
        db = loudness(v, sr, n)
        planned, speech, level = plan(C, speech_p, turn_p, probs, active, db)
        speech_db, hop = (float(np.median(db[speech])) if speech.any() else 0.0), sr // RES
        recordings[num] = dict(file=path.name, duration=round(len(x) / sr, 3), duration_min=round(len(x) / sr / 60, 1),
                               speech_min=round(speech.sum() / RES / 60, 2),
                               speech_level_db=round(speech_db, 1))
        for i, ch in enumerate(planned):
            who = common.UNKNOWN if ch["spk"] == UNKNOWN else speakers[ch["spk"]]
            name = f"chunks/{num}_{i:04d}_{who}.wav"
            i0, i1 = ch["a"] * hop, ch["b"] * hop
            y = v[i0:i1].copy()
            keep = (keep_mask(speech[ch["a"]:ch["b"]], hop, len(y), int(C.MUTE_RAMP_SEC * sr)) if C.MUTE_NON_SPEECH
                    else np.ones(len(y), np.float32))
            y *= keep                                                     # step 6: only the speech is heard
            edge_db = [db_of(y[:hop]) - speech_db, db_of(y[-hop:]) - speech_db]
            y = fade(y, int(C.FADE_SEC * sr))
            common.write_wav(C.DATASET / name, y, sr, subtype="PCM_24")
            rows.append(dict(file=name, recording=num, speaker=f"{num}_{who}", start=round(ch["a"] / RES, 3),
                             end=round(ch["b"] / RES, 3), duration=round(len(y) / sr, 3),
                             cut=dict(start=ch["cut"][0], end=ch["cut"][1]),
                             scores=scores(ch, C, speech, speech_p, turn_p, probs, x[i0:i1], v[i0:i1], keep, edge_db)))
        mine = [r for r in rows if r["recording"] == num]
        recordings[num]["speakers"] = {s: round(sum(r["duration"] for r in mine if r["speaker"] == s) / 60, 2)
                                       for s in sorted({r["speaker"] for r in mine})}   # speaker -> minutes of chunks
        print(f"{num} {path.name}: {len(mine)} chunks, {sum(r['duration'] for r in mine) / 60:.1f} min "
              f"(speech {recordings[num]['speech_min']:.1f} min), speakers (min): {recordings[num]['speakers']}")
    settings = {k: getattr(C, k) for k in ("SPEECH_THRESHOLD", "MIN_SPEECH_SEC", "MIN_PAUSE_SEC", "MIN_SPEAKER_SEC",
                                           "MAX_PAUSE_SEC", "MAX_CHUNK_SEC", "MIN_CHUNK_SEC", "TURN_WEIGHT",
                                           "QUIET_WEIGHT", "SILENCE_DB", "EDGE_PAD_SEC", "MAX_EDGE_SEC", "CUT_SEARCH_SEC",
                                           "MUTE_NON_SPEECH", "MUTE_RAMP_SEC", "DIAR_THRESHOLD", "DIAR_ON_CLEAN")}
    common.save_metadata(C, dict(sample_rate=C.SAMPLE_RATE, recordings=recordings, chunk_settings=settings, chunks=rows))
    summary(rows)


def summary(rows):
    if not rows:
        print("no chunks")
        return
    d = np.array([r["duration"] for r in rows])
    print(f"\n{len(rows)} chunks, {d.sum() / 3600:.2f} h; length percentiles 10/50/90: "
          f"{np.round(np.percentile(d, [10, 50, 90]), 1)} s, longest {d.max():.1f} s")
    print("how chunks start:", dict(Counter(r["cut"]["start"] for r in rows)))
    print("how chunks end:  ", dict(Counter(r["cut"]["end"] for r in rows)))
    for stage in ("diarization", "speech", "boundaries", "denoise"):
        c = np.array([r["scores"][stage]["conf"] for r in rows])
        print(f"{stage:12} conf percentiles 5/25/50: {np.round(np.percentile(c, [5, 25, 50]), 3)}")
