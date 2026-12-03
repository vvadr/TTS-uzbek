"""
05: the text of every chunk, written by your fine-tuned Whisper on the ASR servers, with a probability for every word.

How it talks to a server (its API):
    1. POST /jobs with the wav file          -> the server answers with a job id
    2. GET /jobs/<job id> every second       -> until the job's status is "done" (or "failed")
    3. the finished job holds the text and every word with its probability

The results are kept in config.CACHE_DIR/asr.json ({chunk key: {"text", "words": [[word, probability], ...]}}),
so a second run only sends the chunks that are new.

What it adds to every chunk of metadata.json:
    text, text_asr   the transcript ("bo 'ladi" -> "bo'ladi"); step 06 may rewrite "text", "text_asr" keeps this one
    scores.asr       conf: the mean word probability; min_word: the least sure word's; words: how many;
                     loop: True when a word or phrase repeats more than MAX_REPEATS times in a row (a Whisper loop)
"""

import json
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from urllib import error, parse, request

import numpy as np
from tqdm.auto import tqdm

from .. import common
from .. import text as T
from . import config as asr_config      # this step's settings (asr/config.py)


# The job statuses that mean "finished" and "failed" (servers spell them differently).
DONE = {"done", "completed", "complete", "succeeded", "success", "finished"}
FAILED = {"failed", "error", "errored", "cancelled", "canceled"}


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


def ready(url):
    """True when the server answers /health with status "ready"."""
    try:
        status, answer = http_json(f"{url}/health", timeout=10)
        return status == 200 and answer.get("status") == "ready"
    except (error.URLError, TimeoutError, ConnectionError, OSError, ValueError):
        return False


def multipart(fields, path):
    """The body of a form upload with some text fields and the wav file (what a browser sends for a form)."""
    boundary = uuid.uuid4().hex

    body = b""
    for name, value in fields.items():
        body += f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n{value}\r\n'.encode()

    file_header = (f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="audio.wav"\r\n'
                   f"Content-Type: audio/wav\r\n\r\n")
    body += file_header.encode() + path.read_bytes() + f"\r\n--{boundary}--\r\n".encode()

    return body, f"multipart/form-data; boundary={boundary}"


def parse_result(answer):
    """{"text", "words": [[word, probability], ...]} from a finished job, wherever the server put them."""
    # Some servers put the result under "result", some at the top level.
    if isinstance(answer.get("result"), dict):
        result = answer["result"]
    else:
        result = answer

    if isinstance(result.get("segments"), list):
        segments = result["segments"]
    else:
        segments = []

    # The text: the "text" field, or else the text of all segments joined.
    if isinstance(result.get("text"), str) and result["text"].strip():
        text = result["text"]
    else:
        segment_texts = []
        for segment in segments:
            if isinstance(segment, dict):
                segment_texts.append(segment.get("text", "").strip())
        text = " ".join(segment_texts)

    # The words: the "words" field, or else the words of all segments.
    words = result.get("words")
    if not words:
        words = []
        for segment in segments:
            if isinstance(segment, dict):
                words.extend(segment.get("words") or [])

    word_list = []
    for word in words:
        if isinstance(word, dict) and str(word.get("word", "")).strip():
            word_list.append([str(word.get("word", "")).strip(), round(float(word.get("probability", 0.0)), 4)])

    return {"text": " ".join(text.split()), "words": word_list}


def transcribe_once(config, url, path):
    """Transcribes one wav file on one server. Raises an error when the job fails or takes too long."""
    fields = {"language": asr_config.ASR_LANGUAGE, "word_probs": "true", "min_probability": "0.0"}
    body, content_type = multipart(fields, path)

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

        # 3. Done: read the text and the words.
        if state in DONE:
            return parse_result(answer)

    raise TimeoutError(f"job {job} not finished after {asr_config.ASR_TIMEOUT_SEC} s")


def transcribe(config, servers, path):
    """Tries ASR_TRIES times on each server, in order. Returns (the server that did it, the result)."""
    errors = []

    for url in servers:
        for _ in range(asr_config.ASR_TRIES):
            try:
                return url, transcribe_once(config, url, path)
            except Exception as problem:        # the server sometimes fails a job (cudaErrorInvalidDevice): try again
                errors.append(f"{url}: {type(problem).__name__}: {problem}")

    if errors:
        raise RuntimeError(errors[-1])
    raise RuntimeError("no server")


def asr_scores(result, max_repeats):
    """scores.asr of one chunk (see the top of this file)."""
    probabilities = [probability for _, probability in result["words"]]

    if probabilities:
        conf = round(float(np.mean(probabilities)), 3)
        min_word = round(float(min(probabilities)), 3)
    else:
        conf = 0.0
        min_word = 0.0

    return {
        "conf": conf,
        "min_word": min_word,
        "words": len(probabilities),
        "loop": T.is_loop(result["text"], max_repeats),
    }


# ======================================================================================================================
# Running the stage
# ======================================================================================================================

def run(config):
    """Transcribes every chunk of metadata.json that is not in the cache yet (all of them with config.FORCE)."""
    meta = common.load_metadata(config)
    cache_path = config.CACHE_DIR / "asr.json"

    if config.FORCE:
        cache = {}
    else:
        cache = common.load_json(cache_path, {})

    to_send = [chunk for chunk in meta["chunks"] if common.chunk_key(chunk) not in cache]

    minutes_to_send = sum(chunk["duration"] for chunk in to_send) / 60
    print(f"{len(meta['chunks']) - len(to_send)} chunks transcribed before, {len(to_send)} to send "
          f"({minutes_to_send:.1f} min of audio)")

    failed = {}            # file -> why it failed
    done_by = {}           # server -> how many chunks it did
    lock = threading.Lock()

    if to_send:
        servers = [url for url in asr_config.ASR_SERVERS if ready(url)]
        assert servers, f"no ASR server is ready: {asr_config.ASR_SERVERS}"
        print("ASR servers ready:", servers)

        # Send ASR_WORKERS chunks at the same time.
        pool = ThreadPoolExecutor(asr_config.ASR_WORKERS)
        try:
            jobs = {}
            for chunk in to_send:
                job = pool.submit(transcribe, config, servers, config.DATASET / chunk["file"])
                jobs[job] = chunk

            finished = tqdm(as_completed(jobs), total=len(jobs), unit="chunk")
            for count, job in enumerate(finished, start=1):
                chunk = jobs[job]
                try:
                    url, result = job.result()
                    cache[common.chunk_key(chunk)] = result
                    with lock:
                        done_by[url] = done_by.get(url, 0) + 1
                except Exception as problem:
                    failed[chunk["file"]] = str(problem)

                # Save the cache now and then, so an interruption loses little.
                if count % 50 == 0:
                    common.save_json(cache_path, cache)

        finally:
            pool.shutdown(wait=False, cancel_futures=True)
            common.save_json(cache_path, cache)

        print("transcribed by:", done_by)

    # Write the results into metadata.json.
    for chunk in meta["chunks"]:
        result = cache.get(common.chunk_key(chunk))
        if result is None:
            continue

        chunk["text"] = T.clean(result["text"])
        chunk["text_asr"] = chunk["text"]
        chunk.setdefault("scores", {})["asr"] = asr_scores(result, asr_config.MAX_REPEATS)

    common.save_metadata(config, meta)

    # What was done.
    with_text = [chunk for chunk in meta["chunks"] if "asr" in chunk.get("scores", {})]

    message = f"metadata.json: {len(with_text)} of {len(meta['chunks'])} chunks have text; failed now: {len(failed)}"
    if failed:
        message += " (run again to retry them)"
    print(message)

    for file, why in list(failed.items())[:10]:
        print("  ", file, why)

    if with_text:
        confs = np.array([chunk["scores"]["asr"]["conf"] for chunk in with_text])
        empty = sum(1 for chunk in with_text if not chunk["text"])
        loops = sum(1 for chunk in with_text if chunk["scores"]["asr"]["loop"])
        print(f"asr conf percentiles 5/25/50: {np.round(np.percentile(confs, [5, 25, 50]), 3)}; "
              f"empty texts: {empty}; loops: {loops}")
