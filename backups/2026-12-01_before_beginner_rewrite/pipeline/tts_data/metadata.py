"""How metadata.json reads: a field guide and a summary at the top, and every chunk with its main fields first, its
time as minutes:seconds, the stages that pulled its confidence down ("weakest") and plain-word notes.

Every stage saves metadata.json through layout() (common.save_metadata; 07 for dataset_train), so the guide, the summary,
"time", "weakest" and "notes" are made again from the data at every save. They describe the scores; nothing is decided
by them.
"""
import json

import numpy as np

from collections import Counter

from . import common

TOP = ["about", "fields", "summary", "sample_rate", "recordings", "chunk_settings", "final_settings", "chunks"]
CHUNK = ["file", "text", "speaker", "duration", "confidence", "weakest", "notes", "split", "excluded", "recording",
         "time", "start", "end", "cut", "gain_db", "text_asr", "scores"]
DERIVED = {"time", "weakest", "notes"}


def upgrade(c):
    """c with the lists of older runs as labelled fields (cut, edge_db, numbers, regions); c is changed in place."""
    if isinstance(c.get("cut"), list):
        c["cut"] = dict(start=c["cut"][0], end=c["cut"][1])
    s = c.get("scores", {})
    if isinstance(s.get("boundaries", {}).get("edge_db"), list):
        e = s["boundaries"]["edge_db"]
        s["boundaries"]["edge_db"] = dict(start=e[0], end=e[1])
    if s.get("align", {}).get("numbers") and isinstance(s["align"]["numbers"][0], list):
        s["align"]["numbers"] = [dict(written=w, said=x, readings_tried=n) for w, x, n in s["align"]["numbers"]]
    if s.get("bursts", {}).get("regions") and isinstance(s["bursts"]["regions"][0], list):
        s["bursts"]["regions"] = [dict(start=a, end=b, probability=p) for a, b, p in s["bursts"]["regions"]]
    return c


def mmss(sec):
    m, s = divmod(float(sec), 60)
    return f"{int(m):02d}:{s:05.2f}"


def fields(C):
    """The field guide: every field and score in plain words, with the settings the run used."""
    return {
        "file": "the chunk's wav, relative to this folder: mono, 48 kHz",
        "text": "what is said, for training: the ASR transcript with numbers and symbols written as words (06)",
        "speaker": "<recording>_speaker_<k>: a voice Nemotron told apart in that recording (the same person in two "
                   "recordings gets two names); <recording>_unknown: speech Nemotron gave to nobody",
        "duration": "seconds",
        "confidence": "0-1: how sure the pipeline is about the chunk as a whole, the geometric mean of the stages' conf "
                      f"({', '.join(C.CONFIDENCE_PARTS)}); one stage near 0 pulls it down a lot. Sort or filter by it",
        "weakest": "the two stages with the lowest conf, lowest first: where to look when confidence is low",
        "notes": "facts about the chunk in words (no text, unknown speaker, laugh or cough, numbers rewritten, ...); "
                 "empty = nothing special",
        "split": "train / val: the manifest (train.txt, val.txt) the chunk is in; null: it failed a guardrail "
                 "(see excluded) and is not in the training set",
        "excluded": "why the chunk is not in the training set, one reason per failed guardrail (config.py, 07 "
                    "guardrails); empty: it passed every check",
        "recording": "the recording it was cut from (see 'recordings')",
        "time": "where it is in the recording, minutes:seconds (start and end: the same in seconds)",
        "cut": "why the chunk starts / ends there: start or end = the recording's start / end; speaker = another speaker "
               f"talks before / after; long_pause = a pause over {C.MAX_PAUSE_SEC} s; pause = a shorter pause, picked "
               f"to keep chunks under {C.MAX_CHUNK_SEC} s; forced = a cut inside speech (no pause within reach)",
        "gain_db": "dB 07 changed the chunk's loudness by, to bring it to "
                   f"{getattr(C, 'TARGET_LUFS', -23.0)} LUFS (only chunks in the training set)",
        "text_asr": "the transcript as the ASR wrote it (05), before numbers became words",
        "scores": "what every stage measured; each has a conf from 0 (unsure, a problem) to 1 (sure, fine)",
        "scores.diarization": "Nemotron, who speaks. conf: its mean probability that this speaker talks during the "
                              "chunk's speech (0 for unknown); other: the same for the likeliest other speaker; "
                              f"overlap_sec: time two or more speakers talk at once (probability >= {C.DIAR_THRESHOLD})",
        "scores.speech": "SAVA, speech or not. conf: its mean speech probability over the chunk's speech; share: the part "
                         "of the chunk that is speech (the rest is pauses, breaths, sounds)",
        "scores.boundaries": "the cuts. conf: how silent the first and last 10 ms are once the non-speech is muted (1: "
                             "both in silence, 0: cut through speech); edge_db: their level in dB under the recording's "
                             "speech level (start, end; "
                             f"-{C.SILENCE_DB} or lower = silence); turn_end: SAVA's probability that the speaker had "
                             "finished at the end",
        "scores.denoise": "Voice Isolator. conf: the share of the original sound it kept as voice during the chunk's "
                          "speech (low: much noise or music was under the speech); snr_db: kept voice vs removed sound, "
                          "in dB",
        "scores.asr": "Whisper (the ASR server). conf: mean word probability; min_word: the least sure word's; words: how "
                      f"many; loop: a word or phrase said more than {C.MAX_REPEATS} times in a row (Whisper stuck)",
        "scores.align": "MMS, does the text match the audio. conf: mean letter probability of the text on the audio; "
                        "min_word: the worst word's; numbers: each number or symbol, how it was said, and how many "
                        "readings were tried; fillers: filler words in the text; unreadable: characters a TTS front "
                        "end can't read",
        "scores.bursts": "Vocal Burst Locator: laughs, coughs, sneezes, sighs, gasps, cries, screams. conf: 1 - the "
                         f"highest burst probability; max: that probability; sec: time at or over {C.BURST_THRESHOLD}; "
                         "regions: where, in seconds from the chunk's start",
        "scores.speaker": "TitaNet, does the voice match the speaker. conf: closeness (cosine) to the speaker's average "
                          "voice (0 for unknown); other: closeness to the nearest other speaker of the recording; "
                          "nearest: that speaker",
        "recordings": "every input recording: file, duration (seconds and minutes), speech_min (minutes SAVA calls "
                      "speech), speech_level_db (median level of its speech, dBFS), speakers (minutes of chunks each)",
        "chunk_settings, final_settings": "the config.py values the chunks were made with (explained in config.py)",
    }


def weakest(C, c, n=2):
    confs = [(k, c["scores"][k]["conf"]) for k in C.CONFIDENCE_PARTS
             if c.get("scores", {}).get(k, {}).get("conf") is not None]
    return dict(sorted(confs, key=lambda kv: kv[1])[:n])


def notes(C, c):
    s, out = c.get("scores", {}), []
    if c["speaker"].endswith("_" + common.UNKNOWN):
        out.append("speaker unknown: Nemotron gave this speech to nobody")
    if "text" in c and not c["text"]:
        out.append("no text: the ASR heard no words")
    for side in ("start", "end"):
        if c["cut"][side] == "forced":
            out.append(f"{side} is cut inside speech (no pause within reach)")
    if s.get("diarization", {}).get("overlap_sec"):
        out.append(f"two or more speakers at once for {s['diarization']['overlap_sec']} s")
    if s.get("asr", {}).get("loop"):
        out.append("Whisper loop: a word or phrase repeats")
    al = s.get("align", {})
    if al.get("numbers"):
        out.append("numbers as words: " + ", ".join(f"{n['written']} -> {n['said']}" for n in al["numbers"]))
    if al.get("fillers"):
        out.append("filler words: " + " ".join(al["fillers"]))
    if al.get("unreadable"):
        out.append("characters a TTS front end can't read: " + " ".join(al["unreadable"]))
    if s.get("bursts", {}).get("sec"):
        out.append(f"vocal burst (laugh, cough, sigh, ...) for {s['bursts']['sec']} s")
    return out


def summary(chunks):
    out = dict(chunks=len(chunks), minutes=round(sum(c["duration"] for c in chunks) / 60, 1))
    if any("text" in c for c in chunks):
        out["with_text"] = sum(bool(c.get("text")) for c in chunks)
    if any("split" in c for c in chunks):
        for name, value in (("train", "train"), ("val", "val"), ("left_out", None)):
            out[name] = sum(c.get("split") == value for c in chunks)
        out["training_minutes"] = round(sum(c["duration"] for c in chunks if c.get("split")) / 60, 1)
    if any(c.get("excluded") for c in chunks):
        out["left_out_because"] = dict(Counter(r.split(":")[0] for c in chunks for r in c.get("excluded", [])).most_common())
    conf = [c["confidence"] for c in chunks if c.get("confidence") is not None]
    if conf:
        out["confidence_median"] = round(float(np.median(conf)), 3)
    speakers = {}
    for spk in sorted({c["speaker"] for c in chunks}):
        mine = [c for c in chunks if c["speaker"] == spk]
        cs = [c["confidence"] for c in mine if c.get("confidence") is not None]
        speakers[spk] = dict(chunks=len(mine), minutes=round(sum(c["duration"] for c in mine) / 60, 1))
        if cs:
            speakers[spk]["confidence_median"] = round(float(np.median(cs)), 3)
    out["speakers"] = speakers
    return out


def layout(C, meta):
    """meta in reading order, with the guide, the summary and every chunk's time, weakest and notes made anew."""
    chunks = []
    for c in meta.get("chunks", []):
        c = upgrade({k: v for k, v in c.items() if k not in DERIVED})
        c.update(time=f"{mmss(c['start'])}-{mmss(c['end'])}", weakest=weakest(C, c), notes=notes(C, c))
        chunks.append({k: c[k] for k in CHUNK if k in c} | {k: v for k, v in c.items() if k not in CHUNK})
    rest = {k: v for k, v in meta.items() if k not in ("about", "fields", "summary", "chunks")}
    head = dict(about="Uzbek (Latin) TTS chunks cut from the recordings below: each is one speaker's speech, 48 kHz "
                      "mono, with everything that is not speech (breaths, laughs, noise, music) silenced. Every stage "
                      "scored every chunk from 0 (unsure) to 1 (sure) in 'scores', and 'confidence' combines them; only "
                      "the chunks that pass every guardrail are in the training set ('split'), the others say why in "
                      "'excluded'. 'fields' explains every field; 'summary' counts the chunks.",
                fields=fields(C), summary=summary(chunks))
    rest["chunks"] = chunks
    return head | {k: rest[k] for k in TOP if k in rest} | {k: v for k, v in rest.items() if k not in TOP}


def dumps(obj, width=118, indent=2, level=0):
    """JSON that a person can read: a list or object that fits in width characters stays on one line."""
    one = json.dumps(obj, ensure_ascii=False)
    if not isinstance(obj, (dict, list)) or not obj or len(one) + indent * level <= width:
        return one
    pad, end = " " * (indent * (level + 1)), " " * (indent * level)
    if isinstance(obj, dict):
        items = [f"{pad}{json.dumps(k, ensure_ascii=False)}: {dumps(v, width, indent, level + 1)}" for k, v in obj.items()]
        return "{\n" + ",\n".join(items) + "\n" + end + "}"
    return "[\n" + ",\n".join(f"{pad}{dumps(v, width, indent, level + 1)}" for v in obj) + "\n" + end + "]"
