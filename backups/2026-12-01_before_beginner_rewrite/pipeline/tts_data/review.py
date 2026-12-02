"""Before / after players at the end of every notebook. They are shown in the notebook (embedded FLAC, so VS Code
plays them; in a headless run, scripts/run_notebook.py puts them into the notebook) and written to
C.OUTPUTS/review/<stage>/index.html with the files (for browsers).
Players keep the real level (nothing is normalized), so before and after can be compared by ear.

01 denoise     original | clean | removed, where the Voice Isolator removed the most
02 diarize     who is who: a piece of every speaker's longest turn (the audio Nemotron heard)
03 speech      clean | what SAVA calls speech | what it calls not speech, where most sound is not speech
04 chunk       the recording around a chunk | the chunk (what is not speech silenced), for each kind of cut
05 transcribe  a chunk and its transcript: the least sure ones, and some at random
06 align       the text before | after numbers became words; chunks with a vocal burst | the burst; worst alignments
07 finalize    training chunks: as cut | at the training loudness; the least confident ones; chunks left out and why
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


# ------------------------------------------------------------------------------------------------- the page
class Page:
    def __init__(self, C, stage, title):
        self.dir = C.OUTPUTS / "review" / stage
        shutil.rmtree(self.dir, ignore_errors=True)
        self.dir.mkdir(parents=True)
        self.title, self.sr, self.rows = title, C.SAMPLE_RATE, []

    def add(self, heading, players, text=""):
        """One example: players [(label, samples)] side by side, under a heading and an optional text."""
        cells = []
        for label, y in players:
            name = f"{len(self.rows):02d}_{len(cells)}.flac"
            y = np.clip(np.asarray(y, dtype=np.float32), -1.0, 1.0)
            sf.write(str(self.dir / name), y, self.sr, format="FLAC", subtype="PCM_16")
            cells.append((label, name))
        self.rows.append((heading, text, cells))

    def html(self, embed):
        def src(name):
            if not embed:
                return name
            return "data:audio/flac;base64," + base64.b64encode((self.dir / name).read_bytes()).decode()
        body = []
        for heading, text, cells in self.rows:
            tds = "".join(f"<td><b>{html.escape(label)}</b><br><audio controls preload='none' src='{src(name)}'></audio></td>"
                          for label, name in cells)
            body.append(f"<h4>{html.escape(heading)}</h4>" + (f"<p>{html.escape(text)}</p>" if text else "")
                        + f"<table><tr>{tds}</tr></table>")
        return ("<style>.rv td{padding:2px 14px 2px 0;vertical-align:top}.rv h4{margin:14px 0 2px}"
                ".rv p{margin:0 0 4px;white-space:pre-wrap;color:#444}</style>"
                f"<div class='rv'><h3>{html.escape(self.title)}</h3>{''.join(body) or '<p>no examples</p>'}</div>")

    def show(self):
        (self.dir / "index.html").write_text(
            f"<!DOCTYPE html><meta charset='utf-8'><title>{html.escape(self.title)}</title>"
            f"<body style='font-family:system-ui;margin:24px'>{self.html(embed=False)}", encoding="utf-8")
        print(f"{len(self.rows)} examples; also in {self.dir / 'index.html'}")
        out = os.environ.get("RUN_NOTEBOOK_HTML")       # set by scripts/run_notebook.py: it adds the players to the notebook
        if out:
            (Path(out) / f"{len(list(Path(out).glob('*.html'))):03d}.html").write_text(self.html(embed=True), encoding="utf-8")
            return
        try:
            from IPython import get_ipython
            from IPython.display import HTML, display
        except ImportError:
            return
        if get_ipython() is not None:                  # in a notebook (not in a headless run)
            display(HTML(self.html(embed=True)))


# ------------------------------------------------------------------------------------------------- helpers
def excerpt(path, start, end, sr):
    """Seconds start..end of a wav, mono."""
    y, _ = sf.read(str(path), start=max(0, int(start * sr)), stop=max(1, int(end * sr)), dtype="float32", always_2d=True)
    return y.mean(axis=1)


def chunk_audio(folder, c):
    return sf.read(str(folder / c["file"]), dtype="float32")[0]


def mmss(sec):
    return f"{int(sec // 60)}:{sec % 60:04.1f}"


def spread(lists, n):
    """The first n items taking one from each list in turn (examples spread over recordings or kinds)."""
    out = []
    for i in range(max((len(x) for x in lists), default=0)):
        out += [x[i] for x in lists if i < len(x)]
    return out[:n]


def confs(c, stages=None):
    s = c["scores"]
    return " · ".join(f"{k} {s[k]['conf']}" for k in (stages or s) if k in s and s[k].get("conf") is not None)


def short(C, chunks):
    return [c for c in chunks if c["duration"] <= C.REVIEW_MAX_SEC]


# ------------------------------------------------------------------------------------------------- 01-03 (recordings)
def diarize(C, recs):
    page = Page(C, "02_diarize", "Who is who: a piece of every speaker's longest turn (the audio Nemotron heard)")
    for num, path in recs.items():
        src = C.CLEAN_DIR / path.name if C.DIAR_ON_CLEAN else path
        turns = defaultdict(list)
        for s, e, k in common.read_rttm(C.DIAR_DIR / f"{path.stem}.rttm"):
            turns[k].append((s, e))
        for k in sorted(turns, key=lambda k: -sum(e - s for s, e in turns[k])):
            s, e = max(turns[k], key=lambda t: t[1] - t[0])
            a = max(s, (s + e) / 2 - C.REVIEW_SEC / 2)
            b = min(e, a + C.REVIEW_SEC)
            page.add(f"{num} {k}: {sum(e - s for s, e in turns[k]) / 60:.1f} min in {len(turns[k])} turns",
                     [(f"{mmss(a)}-{mmss(b)}", excerpt(src, a, b, C.SAMPLE_RATE))])
    page.show()


def denoise(C, recs):
    page = Page(C, "01_denoise", "Original | clean | removed, where the Voice Isolator removed the most "
                                 "(among the windows with at least the median voice energy)")
    lists = []
    for num, path in recs.items():
        x, sr = common.read_mono(path)
        v, _ = common.read_mono(C.CLEAN_DIR / path.name)
        w = int(C.REVIEW_SEC * sr)
        m = len(x) // w
        kept = (v[:m * w].reshape(m, w).astype(np.float64) ** 2).sum(1)
        removed = ((x[:m * w] - v[:m * w]).reshape(m, w).astype(np.float64) ** 2).sum(1)
        share = kept / np.maximum(kept + removed, 1e-12)
        voiced = kept >= np.median(kept)               # windows with speech in them, not pauses or music only
        order = [i for i in np.argsort(share) if voiced[i]][:C.REVIEW_N]
        lists.append([(num, path, i * C.REVIEW_SEC, share[i], x[i * w:(i + 1) * w].copy(), v[i * w:(i + 1) * w].copy())
                      for i in order])
    for num, path, t, sh, xx, vv in spread(lists, C.REVIEW_N):
        page.add(f"{num} {path.name} at {mmss(t)}: the isolator kept {sh:.0%} of the energy as voice",
                 [("original", xx), ("clean", vv), ("removed", xx - vv)])
    page.show()


def speech(C, recs):
    page = Page(C, "03_speech", "Clean | what SAVA calls speech | what it calls not speech, where the most sound "
                                f"is not speech (P(speech) < {C.SPEECH_THRESHOLD})")
    lists = []
    for num, path in recs.items():
        v, sr = common.read_mono(C.CLEAN_DIR / path.name)
        z = np.load(C.SPEECH_DIR / f"{path.stem}.npz")
        fs, p = float(z["frame_sec"]), z["speech"].astype(np.float32)
        hop = int(round(fs * sr))
        m = min(len(p), len(v) // hop)
        db = 10 * np.log10((v[:m * hop].reshape(m, hop).astype(np.float64) ** 2).mean(1) + 1e-12)
        other = (p[:m] < C.SPEECH_THRESHOLD) & (db >= np.percentile(db, 90) - 30)   # sound, but not speech
        per = int(C.REVIEW_SEC / fs)
        k = m // per
        score = other[:k * per].reshape(k, per).sum(1)
        items = []
        for i in [i for i in np.argsort(-score) if score[i] > 0][:C.REVIEW_N]:
            a, b = i * per * hop, (i + 1) * per * hop
            mask = np.repeat((p[i * per:(i + 1) * per] >= C.SPEECH_THRESHOLD).astype(np.float32), hop)
            mask = np.convolve(mask, np.ones(sr // 100) / (sr // 100), mode="same")   # 10 ms ramps: no clicks
            items.append((num, path, a / sr, score[i] * fs, v[a:b].copy(), mask))
        lists.append(items)
    for num, path, t, sec, y, mask in spread(lists, C.REVIEW_N):
        page.add(f"{num} {path.name} at {mmss(t)}: {sec:.1f} s of sound that SAVA does not call speech",
                 [("clean", y), ("speech", y * mask), ("not speech", y * (1 - mask))])
    page.show()


# ------------------------------------------------------------------------------------------------- 04-07 (chunks)
def chunks(C):
    meta = common.load_metadata(C)
    page = Page(C, "04_chunk", f"The clean recording around a chunk ({C.REVIEW_CONTEXT_SEC} s before and after) | "
                               "the chunk, for each kind of cut")
    rng = random.Random(C.SEED)
    groups = []
    for kind in ["forced", "speaker", "pause", "long_pause", "start", "end"]:
        g = [c for c in short(C, meta["chunks"]) if kind in (c["cut"]["start"], c["cut"]["end"])]
        rng.shuffle(g)
        groups.append(g)
    seen = set()
    for c in spread(groups, 3 * C.REVIEW_N):
        if c["file"] in seen or len(seen) >= C.REVIEW_N:
            continue
        seen.add(c["file"])
        path = C.CLEAN_DIR / meta["recordings"][c["recording"]]["file"]
        ctx = C.REVIEW_CONTEXT_SEC
        page.add(f"{c['file']} ({mmss(c['start'])}-{mmss(c['end'])}, {c['duration']:.1f} s): "
                 f"starts at a {c['cut']['start']} cut, ends at a {c['cut']['end']} cut",
                 [(f"recording ±{ctx} s", excerpt(path, c["start"] - ctx, c["end"] + ctx, C.SAMPLE_RATE)),
                  ("chunk, not speech silenced" if C.MUTE_NON_SPEECH else "chunk", chunk_audio(C.DATASET, c))],
                 text=confs(c))
    page.show()


def texts(C):
    done = short(C, [c for c in common.load_metadata(C)["chunks"] if "asr" in c["scores"]])
    page = Page(C, "05_transcribe", "Chunks and their transcripts: the least sure first (Whisper's mean word "
                                    "probability), then some at random")
    least = sorted(done, key=lambda c: c["scores"]["asr"]["conf"])[:C.REVIEW_N]
    rest = [c for c in done if c not in least]
    pick = least[:max(1, C.REVIEW_N // 2)] + random.Random(C.SEED).sample(rest, min(C.REVIEW_N // 2, len(rest)))
    for c in pick:
        a = c["scores"]["asr"]
        page.add(f"{c['file']}: asr conf {a['conf']}, least sure word {a['min_word']}" + (", LOOP" if a["loop"] else ""),
                 [("chunk", chunk_audio(C.DATASET, c))], text=c["text_asr"] or "(empty)")
    page.show()


def align(C):
    done = short(C, [c for c in common.load_metadata(C)["chunks"] if "align" in c["scores"]])
    page = Page(C, "06_align", "Numbers as words (before | after), vocal bursts (chunk | burst), and the worst "
                               "text/audio alignments")
    for c in [c for c in done if c["scores"]["align"]["numbers"]][:C.REVIEW_N]:
        page.add(f"{c['file']}: numbers {[(n['written'], n['said']) for n in c['scores']['align']['numbers']]}",
                 [("chunk", chunk_audio(C.DATASET, c))], text=f"before: {c['text_asr']}\nafter:  {c['text']}")
    bursts = sorted((c for c in done if c["scores"]["bursts"]["regions"]), key=lambda c: -c["scores"]["bursts"]["max"])
    for c in bursts[:C.REVIEW_N]:
        y, b = chunk_audio(C.DATASET, c), c["scores"]["bursts"]
        loudest = max(b["regions"], key=lambda r: r["probability"])
        s, e = loudest["start"], loudest["end"]
        sr = C.SAMPLE_RATE
        page.add(f"{c['file']}: burst probability {b['max']}, {b['sec']} s of burst, loudest at {s}-{e} s",
                 [("chunk", y), ("burst ±0.3 s", y[max(0, int((s - 0.3) * sr)):int((e + 0.3) * sr)])], text=c["text"])
    for c in sorted(done, key=lambda c: c["scores"]["align"]["conf"])[:C.REVIEW_N]:
        a = c["scores"]["align"]
        page.add(f"{c['file']}: align conf {a['conf']}, worst word {a['min_word']}",
                 [("chunk", chunk_audio(C.DATASET, c))], text=c["text"] or "(empty)")
    page.show()


def finalize(C):
    chunks = short(C, common.load_metadata(C)["chunks"])            # every chunk, with its split and reasons
    listed = [c for c in chunks if c.get("split")]
    page = Page(C, "07_finalize", f"Training chunks as cut | at {C.TARGET_LUFS} LUFS (the biggest gain changes), the "
                                  "least confident training chunks, then chunks the guardrails left out and why")
    for c in sorted(listed, key=lambda c: -abs(c["gain_db"]))[:C.REVIEW_N]:
        page.add(f"{c['file']}: gain {c['gain_db']:+.1f} dB",
                 [("as cut", chunk_audio(C.DATASET, c)), ("training", chunk_audio(C.DATASET_TRAIN, c))], text=c["text"])
    for c in sorted((c for c in listed if c["confidence"] is not None), key=lambda c: c["confidence"])[:C.REVIEW_N]:
        page.add(f"{c['file']}: confidence {c['confidence']} ({c['speaker']}, {c['duration']:.1f} s), in the training set",
                 [("training", chunk_audio(C.DATASET_TRAIN, c))], text=f"{confs(c)}\n{c['text']}")
    out, seen = [c for c in chunks if c.get("excluded")], set()
    for c in sorted(out, key=lambda c: c["file"]):                 # one example of each first reason
        why = c["excluded"][0].split(":")[0]
        if why in seen or len(seen) >= C.REVIEW_N:
            continue
        seen.add(why)
        page.add(f"{c['file']}: left out ({c['speaker']}, {c['duration']:.1f} s)",
                 [("as cut", chunk_audio(C.DATASET, c))], text="; ".join(c["excluded"]) + f"\n{c.get('text', '')}")
    page.show()
