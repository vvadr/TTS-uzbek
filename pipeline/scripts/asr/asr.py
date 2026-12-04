"""
06 transcribe: the text of every piece of 05, from your fine-tuned Whisper on the ASR servers, with the time and the
probability of every word.

How it talks to a server (its API, faster-whisper 1.6):
    1. POST /jobs with the wav file, the language and word_probs=true   -> the server answers with a job id
    2. GET /jobs/<job id> every ASR_POLL_SEC seconds                    -> until the job is "completed" (or "failed")
    3. the finished job holds the text, every word with its start, end and probability, and the language with its
       probability ("auto": the language Whisper heard)

How a piece is sent (send_all, transcribe): its audio with its context (05: context_start..context_end), as a 16 kHz
copy of the speech-only recording. With DETECT_LANGUAGE, first with "auto"; when Whisper hears another language than
ASR_LANGUAGE, again with ASR_LANGUAGE (the text is always written in ASR_LANGUAGE). A piece that fails is tried
ASR_TRIES times on each server, in the order of ASR_SERVERS.

The results, config.ASR_DIR/<name>.json:
    settings   the settings of asr/config.py they were made with
    servers    what every server said about itself when the run started (/health: its model, ...)
    pieces     one entry per piece of 05, in time order:
               index, speaker, start, end, context_start, context_end    as in 05
               file          the piece's audio, inside config.ASR_DIR: <name>/<number>_<index>_<speaker>.wav (48 kHz,
                             the speech-only recording from start to end; 06's cell before the players writes it)
               text          the transcript of everything the ASR heard (the piece and its context)
               words         [[word, start, end, probability], ...]: every word of "text", with its start and end in
                             seconds of the recording (Whisper's times: 07 makes them exact). Only with KEEP_WORDS:
                             otherwise save drops it (text_piece and scores are made from it before)
               text_piece    the words whose middle is inside start..end: the piece's own text, before 07 and 08
               language      the language the text is written in (ASR_LANGUAGE)
               detected      what Whisper heard with "auto": {"language", "probability"}; null without DETECT_LANGUAGE
               flagged       True when Whisper heard another language than ASR_LANGUAGE
               server        the server that did it
               scores        conf      the mean probability of the piece's own words (0 for a piece without words)
                             min_word  the probability of its least sure word
                             words     how many words it has
                             loop      True when a word or phrase repeats more than MAX_REPEATS times in a row
    failed     the pieces that failed this time: [{"index", "error"}, ...] (the next run tries them again)
"""

import io
import json
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib import error, parse, request

import numpy as np
import soundfile as sf
from tqdm.auto import tqdm

from .. import common
from .. import text as T

# This step's settings (asr/config.py).
from . import config as asr_config


# The models hear 16 kHz audio: the servers get a 16 kHz copy (the 48 kHz recording itself is never changed).
MODEL_RATE = 16000

# The job statuses that mean "finished" and "failed".
DONE = {"completed", "done", "finished", "succeeded", "success"}
FAILED = {"failed", "error", "cancelled", "canceled"}


# ======================================================================================================================
# Talking to a server
# ======================================================================================================================

def http_json(url, data=None, headers=None, timeout=60):
    """Sends a request (GET, or POST when data is given). Returns (status code, the answer as a dict)."""
    req = request.Request(url, data=data, headers=headers or {})

    try:
        with request.urlopen(req, timeout=timeout) as response:
            body = response.read() or b"{}"
            return response.status, json.loads(body)

    except error.HTTPError as http_error:
        # The server answered with an error code: return its message too.
        body = http_error.read().decode("utf-8", "replace")
        try:
            return http_error.code, json.loads(body)
        except json.JSONDecodeError:
            return http_error.code, {"detail": body}


def health(url):
    """What the server says about itself (/health), or None when it does not answer."""
    try:
        status, answer = http_json(f"{url}/health", timeout=10)
    except (error.URLError, TimeoutError, ConnectionError, OSError, ValueError):
        return None

    if status != 200:
        return None
    return answer


def wav_bytes(audio_16k, start, end):
    """The audio from start to end (seconds) of a 16 kHz recording, as the bytes of a 16-bit wav file."""
    samples = audio_16k[int(start * MODEL_RATE):int(end * MODEL_RATE)]

    buffer = io.BytesIO()
    sf.write(buffer, samples, MODEL_RATE, subtype="PCM_16", format="WAV")
    return buffer.getvalue()


def form_body(fields, wav):
    """The body of a form upload with some text fields and the wav file (what a browser sends for a form)."""
    boundary = uuid.uuid4().hex

    body = b""
    for name, value in fields.items():
        body += f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n{value}\r\n'.encode()

    file_header = (f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="audio.wav"\r\n'
                   f"Content-Type: audio/wav\r\n\r\n")
    body += file_header.encode() + wav + f"\r\n--{boundary}--\r\n".encode()

    return body, f"multipart/form-data; boundary={boundary}"


def send(url, wav, language):
    """Transcribes one wav (its bytes) on one server, in `language` ("auto" = Whisper picks). Returns the finished job."""
    fields = {"language": language, "word_probs": "true", "min_probability": "0.0"}
    body, content_type = form_body(fields, wav)

    # 1. Send the job.
    status, answer = http_json(f"{url}/jobs", data=body, headers={"Content-Type": content_type}, timeout=300)
    job = answer.get("job_id") or answer.get("id")

    if status not in (200, 201, 202) or not job:
        raise RuntimeError(f"submit HTTP {status}: {answer}")

    # 2. Ask every ASR_POLL_SEC seconds whether it is done.
    deadline = time.monotonic() + asr_config.ASR_TIMEOUT_SEC

    while time.monotonic() < deadline:
        time.sleep(asr_config.ASR_POLL_SEC)

        status, answer = http_json(f"{url}/jobs/{parse.quote(str(job))}", timeout=30)

        if status == 404:
            raise RuntimeError(f"job {job} not found (the server restarted?)")

        state = str(answer.get("status", "")).lower()

        if state in FAILED:
            raise RuntimeError(f"job {job} failed: {answer.get('error') or answer}")

        # 3. Done.
        if state in DONE:
            return answer

    raise TimeoutError(f"job {job} not finished after {asr_config.ASR_TIMEOUT_SEC} s")


def transcribe(servers, wav):
    """
    One piece (its wav bytes): with DETECT_LANGUAGE first "auto", then ASR_LANGUAGE when Whisper heard another language.
    Tries ASR_TRIES times on each server, in order. Returns (server, finished job, detected or None).
    """
    errors = []

    for url in servers:
        for _ in range(asr_config.ASR_TRIES):
            try:
                if not asr_config.DETECT_LANGUAGE:
                    return url, send(url, wav, asr_config.ASR_LANGUAGE), None

                answer = send(url, wav, "auto")
                detected = {
                    "language": answer.get("language"),
                    "probability": round(float(answer.get("language_probability") or 0.0), 3),
                }

                # Another language: the text must still be written in ASR_LANGUAGE.
                if answer.get("language") != asr_config.ASR_LANGUAGE:
                    answer = send(url, wav, asr_config.ASR_LANGUAGE)

                return url, answer, detected

            except Exception as problem:        # the server sometimes fails a job (cudaErrorInvalidDevice): try again
                errors.append(f"{url}: {type(problem).__name__}: {problem}")

    raise RuntimeError(errors[-1] if errors else "no server")


def send_all(servers, audio_16k, pieces):
    """
    Sends the pieces (05's, with their context) ASR_WORKERS at a time. Yields (piece, server, job, detected, error) as
    they finish; for a piece that failed, server, job and detected are None and error says why.
    """
    pool = ThreadPoolExecutor(asr_config.ASR_WORKERS)

    try:
        jobs = {}
        for piece in pieces:
            wav = wav_bytes(audio_16k, piece["context_start"], piece["context_end"])
            job = pool.submit(transcribe, servers, wav)
            jobs[job] = piece

        for job in tqdm(as_completed(jobs), total=len(jobs), unit="piece"):
            piece = jobs[job]
            try:
                url, answer, detected = job.result()
                yield piece, url, answer, detected, None
            except Exception as problem:
                yield piece, None, None, None, str(problem)

    finally:
        pool.shutdown(wait=False, cancel_futures=True)


# ======================================================================================================================
# The result of one piece
# ======================================================================================================================

def words_of(answer, offset):
    """
    Every word of a finished job: [[word, start, end, probability], ...], the times in seconds of the recording
    (offset = where the audio sent starts). A word that starts with an apostrophe or a hyphen and then a letter is joined
    to the word before it: the ASR writes "bo 'ladi", "2021 -yildan" and "turasiz -da" as two words each, and the text
    needs "bo'ladi", "2021-yildan" (07 reads it "ikki ming yigirma birinchi yildan") and "turasiz-da".
    (An en dash "–" stays a word of its own: Whisper starts a second speaker's line with it.)
    """
    words = []

    for word in answer.get("words") or []:
        spelled = str(word.get("word", "")).strip()
        if not spelled:
            continue

        start = round(float(word.get("start", 0.0)) + offset, 3)
        end = round(float(word.get("end", 0.0)) + offset, 3)
        probability = round(float(word.get("probability", 0.0)), 4)

        # "'ladi" after "bo", "-yildan" after "2021": one word, with the end of the second and the lower probability.
        joins_the_word_before = len(spelled) > 1 and (spelled[0] in T.APOSTROPHES or spelled[0] == "-")
        joins_the_word_before = joins_the_word_before and spelled[1].isalpha()
        if joins_the_word_before and words:
            last = words[-1]
            last[0] = last[0] + spelled
            last[2] = end
            last[3] = min(last[3], probability)
            continue

        words.append([spelled, start, end, probability])

    return words


def piece_result(piece, url, answer, detected):
    """Everything 06 keeps of one piece (see the top of this file)."""
    words = words_of(answer, piece["context_start"])

    # The text: the words in a row (the same words the server's text has). Without words: the server's own text.
    if words:
        spelled = []
        for word in words:
            spelled.append(word[0])
        text = T.clean(" ".join(spelled))
    else:
        text = T.clean(str(answer.get("text") or ""))

    # The piece's own words: their middle is inside the piece (the others belong to the context).
    own_words = []
    for word in words:
        middle = (word[1] + word[2]) / 2
        if piece["start"] <= middle < piece["end"]:
            own_words.append(word)

    own_spelled = []
    probabilities = []
    for word in own_words:
        own_spelled.append(word[0])
        probabilities.append(word[3])
    text_piece = T.clean(" ".join(own_spelled))

    if probabilities:
        conf = round(float(np.mean(probabilities)), 3)
        min_word = round(float(min(probabilities)), 3)
    else:
        conf = 0.0
        min_word = 0.0

    flagged = detected is not None and detected["language"] != asr_config.ASR_LANGUAGE

    return {
        "index": piece["index"],
        "speaker": piece["speaker"],
        "start": piece["start"],
        "end": piece["end"],
        "context_start": piece["context_start"],
        "context_end": piece["context_end"],
        "text": text,
        "words": words,
        "text_piece": text_piece,
        "language": asr_config.ASR_LANGUAGE,
        "detected": detected,
        "flagged": flagged,
        "server": url,
        "scores": {
            "conf": conf,
            "min_word": min_word,
            "words": len(own_words),
            "loop": T.is_loop(text_piece, asr_config.MAX_REPEATS),
        },
    }


def piece_key(piece):
    """The name a piece's result is kept under: its speaker and times. A piece that 05 makes again unchanged keeps it."""
    return (f"{piece['speaker']}@{piece['start']:.3f}-{piece['end']:.3f}"
            f"|{piece['context_start']:.3f}-{piece['context_end']:.3f}")


def save(json_path, recording, number, pieces, results, failed, servers):
    """
    Writes config.ASR_DIR/<name>.json (see the top of this file): the results in the order of 05's pieces.
    results: {piece_key: result}; failed: [{"index", "error"}, ...]; servers: {url: its /health answer}.
    """
    ordered = []
    for piece in pieces:
        result = results.get(piece_key(piece))
        if result is not None:
            result["index"] = piece["index"]          # 05 may have numbered the pieces anew
            result["file"] = piece_file(Path(recording).stem, number, piece)

            # Without KEEP_WORDS the words (Whisper's time and probability of every word) are not saved.
            if not asr_config.KEEP_WORDS:
                result.pop("words", None)
            ordered.append(result)

    common.save_json(json_path, {
        "recording": recording,
        "number": number,
        "settings": settings(),
        "servers": servers,
        "pieces": ordered,
        "failed": failed,
    })


# ======================================================================================================================
# Every piece as audio
# ======================================================================================================================

def piece_file(recording_stem, number, piece):
    """Where a piece's audio is, inside config.ASR_DIR: <name>/<number>_<index>_<speaker>.wav (named like 03's)."""
    return f"{recording_stem}/{number}_{piece['index']:04d}_{piece['speaker']}.wav"


def sample_range(start, end, sample_rate):
    """The first sample and the end sample (not included) of start..end seconds."""
    first_sample = int(round(start * sample_rate))
    end_sample = int(round(end * sample_rate))
    return first_sample, end_sample


def piece_audio_is_written(wav_path, start, end):
    """True when wav_path is there and exactly as long as the piece start..end (then it need not be written again)."""
    if not wav_path.exists():
        return False

    info = sf.info(wav_path)
    first_sample, end_sample = sample_range(start, end, info.samplerate)
    return info.frames == end_sample - first_sample


def write_piece_audio(recording_path, start, end, wav_path):
    """
    Writes one piece as its own wav: the recording (02's speech-only one) from start to end (seconds), as it is: the same sample rate
    (48 kHz) and sample format, not resampled, not made louder.
    """
    info = sf.info(recording_path)
    first_sample, end_sample = sample_range(start, end, info.samplerate)

    samples, sample_rate = sf.read(recording_path, start=first_sample, stop=end_sample, dtype="float32")
    sf.write(wav_path, samples, sample_rate, subtype=info.subtype)


def settings():
    """
    The settings that change the text (asr/config.py), saved next to it: other values make 06 send everything again.
    (MAX_REPEATS only marks loops: it is used when a piece's result is made.)
    """
    names = ["ASR_LANGUAGE", "DETECT_LANGUAGE"]

    values = {}
    for name in names:
        values[name] = getattr(asr_config, name)
    return values


# ======================================================================================================================
# What 06 leaves out (the "left out" cell at the end of 06_transcribe, scripts/dropped.py)
# ======================================================================================================================

def what_06_left_out(pieces, saved, is_speech):
    """
    Where 06 has no text for the audio of 05's pieces.

    pieces:    05's pieces (config.TURNS_DIR/<name>.json)
    saved:     06's results (config.ASR_DIR/<name>.json)
    is_speech: True for every 10 ms of Silero's speech (dropped.speech_and_level(...)["is_speech"])

    Returns {reason: mask}, True for every 10 ms:
        "no result (failed or not sent yet)"   a piece of 05 with no result in saved
        "no word in the piece"                 the ASR wrote no word of the piece (scores.words is 0)
        "speech between the words"             only when the words are saved (KEEP_WORDS): Silero speech inside a
                                               piece that no word's time covers (most of it is Whisper's word times
                                               being a little short; the long stretches are words Whisper skipped)
    """
    from ..dropped import mask_of

    n_frames = len(is_speech)

    # The results, found by their piece's start and end.
    result_of = {}
    for result in saved["pieces"]:
        result_of[(round(result["start"], 3), round(result["end"], 3))] = result

    no_result_spans = []
    no_word_spans = []
    with_words_spans = []
    word_spans = []

    for piece in pieces:
        result = result_of.get((round(piece["start"], 3), round(piece["end"], 3)))

        if result is None:
            no_result_spans.append((piece["start"], piece["end"]))
        elif result["scores"]["words"] == 0:
            no_word_spans.append((piece["start"], piece["end"]))
        else:
            with_words_spans.append((piece["start"], piece["end"]))
            for word in result.get("words") or []:
                word_spans.append((word[1], word[2]))

    reasons = {
        "no result (failed or not sent yet)": mask_of(no_result_spans, n_frames),
        "no word in the piece": mask_of(no_word_spans, n_frames),
    }

    # The speech between the words, only when the words were saved.
    if word_spans:
        in_a_word = mask_of(word_spans, n_frames)
        reasons["speech between the words"] = mask_of(with_words_spans, n_frames) & is_speech & ~in_a_word

    return reasons
