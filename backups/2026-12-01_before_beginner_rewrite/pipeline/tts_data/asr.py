"""05: the text of every chunk, by the fine-tuned Whisper on the ASR servers, with a probability for every word.

Results are cached in C.CACHE_DIR/asr.json (chunk key -> {"text", "words": [[word, probability], ...]}), so a rerun
sends only new chunks. Adds to every chunk of metadata.json:
  text, text_asr   the transcript ("bo 'ladi" -> "bo'ladi"); 06 may rewrite text, text_asr keeps this one
  scores.asr       conf: mean word probability; min_word: the least sure word's; words: how many;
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

from . import common, text as T

DONE = {"done", "completed", "complete", "succeeded", "success", "finished"}
FAILED = {"failed", "error", "errored", "cancelled", "canceled"}


def http_json(url, data=None, headers=None, timeout=60):
    req = request.Request(url, data=data, headers=headers or {})
    try:
        with request.urlopen(req, timeout=timeout) as resp:
            return resp.status, json.loads(resp.read() or b"{}")
    except error.HTTPError as e:
        body = e.read().decode("utf-8", "replace")
        try:
            return e.code, json.loads(body)
        except json.JSONDecodeError:
            return e.code, {"detail": body}


def ready(url):
    try:
        status, js = http_json(f"{url}/health", timeout=10)
        return status == 200 and js.get("status") == "ready"
    except (error.URLError, TimeoutError, ConnectionError, OSError, ValueError):
        return False


def multipart(fields, path):
    boundary = uuid.uuid4().hex
    body = b"".join(f'--{boundary}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode()
                    for k, v in fields.items())
    body += (f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="audio.wav"\r\n'
             f"Content-Type: audio/wav\r\n\r\n").encode() + path.read_bytes() + f"\r\n--{boundary}--\r\n".encode()
    return body, f"multipart/form-data; boundary={boundary}"


def parse_result(js):
    """{"text", "words"} from a finished job, whatever level the server puts them at."""
    res = js.get("result") if isinstance(js.get("result"), dict) else js
    segs = res.get("segments") if isinstance(res.get("segments"), list) else []
    if isinstance(res.get("text"), str) and res["text"].strip():
        text = res["text"]
    else:
        text = " ".join(s.get("text", "").strip() for s in segs if isinstance(s, dict))
    words = res.get("words") or [w for s in segs if isinstance(s, dict) for w in s.get("words") or []]
    words = [[str(w.get("word", "")).strip(), round(float(w.get("probability", 0.0)), 4)]
             for w in words if isinstance(w, dict) and str(w.get("word", "")).strip()]
    return {"text": " ".join(text.split()), "words": words}


def transcribe_once(C, url, path):
    """One job on one server. Raises when it fails."""
    body, ctype = multipart({"language": C.ASR_LANGUAGE, "word_probs": "true", "min_probability": "0.0"}, path)
    status, js = http_json(f"{url}/jobs", data=body, headers={"Content-Type": ctype}, timeout=300)
    job = js.get("job_id") or js.get("id")
    if status not in (200, 201, 202) or not job:
        raise RuntimeError(f"submit HTTP {status}: {js}")
    deadline = time.monotonic() + C.ASR_TIMEOUT_SEC
    while time.monotonic() < deadline:
        time.sleep(C.ASR_POLL_SEC)
        status, js = http_json(f"{url}/jobs/{parse.quote(str(job))}", timeout=30)
        if status == 404:
            raise RuntimeError(f"job {job} not found (the server restarted?)")
        state = str(js.get("status", "")).lower()
        if state in FAILED:
            raise RuntimeError(f"job {job} failed: {js.get('error') or js}")
        if state in DONE:
            return parse_result(js)
    raise TimeoutError(f"job {job} not finished after {C.ASR_TIMEOUT_SEC} s")


def transcribe(C, servers, path):
    """C.ASR_TRIES tries on each server, in order."""
    errors = []
    for url in servers:
        for _ in range(C.ASR_TRIES):
            try:
                return url, transcribe_once(C, url, path)
            except Exception as e:  # the server sometimes fails a job (cudaErrorInvalidDevice): try again
                errors.append(f"{url}: {type(e).__name__}: {e}")
    raise RuntimeError(errors[-1] if errors else "no server")


def asr_scores(r, max_repeats):
    probs = [p for _, p in r["words"]]
    return dict(conf=round(float(np.mean(probs)), 3) if probs else 0.0,
                min_word=round(float(min(probs)), 3) if probs else 0.0,
                words=len(probs), loop=T.is_loop(r["text"], max_repeats))


def run(C):
    """Transcribes every chunk of metadata.json that is not in the cache (all of them with C.FORCE)."""
    meta = common.load_metadata(C)
    cache_path = C.CACHE_DIR / "asr.json"
    cache = {} if C.FORCE else common.load_json(cache_path, {})
    todo = [c for c in meta["chunks"] if common.chunk_key(c) not in cache]
    print(f"{len(meta['chunks']) - len(todo)} chunks transcribed before, {len(todo)} to send "
          f"({sum(c['duration'] for c in todo) / 60:.1f} min of audio)")
    failed, used, lock = {}, {}, threading.Lock()
    if todo:
        servers = [u for u in C.ASR_SERVERS if ready(u)]
        assert servers, f"no ASR server is ready: {C.ASR_SERVERS}"
        print("ASR servers ready:", servers)
        pool = ThreadPoolExecutor(C.ASR_WORKERS)
        try:
            futures = {pool.submit(transcribe, C, servers, C.DATASET / c["file"]): c for c in todo}
            for k, fut in enumerate(tqdm(as_completed(futures), total=len(futures), unit="chunk"), 1):
                c = futures[fut]
                try:
                    url, r = fut.result()
                    cache[common.chunk_key(c)] = r
                    with lock:
                        used[url] = used.get(url, 0) + 1
                except Exception as e:
                    failed[c["file"]] = str(e)
                if k % 50 == 0:
                    common.save_json(cache_path, cache)
        finally:
            pool.shutdown(wait=False, cancel_futures=True)
            common.save_json(cache_path, cache)
        print("transcribed by:", used)
    for c in meta["chunks"]:
        r = cache.get(common.chunk_key(c))
        if r is None:
            continue
        c["text"] = c["text_asr"] = T.clean(r["text"])
        c.setdefault("scores", {})["asr"] = asr_scores(r, C.MAX_REPEATS)
    common.save_metadata(C, meta)
    done = [c for c in meta["chunks"] if "asr" in c.get("scores", {})]
    print(f"metadata.json: {len(done)} of {len(meta['chunks'])} chunks have text; failed now: {len(failed)}"
          + (" (run again to retry them)" if failed else ""))
    for f, why in list(failed.items())[:10]:
        print("  ", f, why)
    if done:
        conf = np.array([c["scores"]["asr"]["conf"] for c in done])
        print(f"asr conf percentiles 5/25/50: {np.round(np.percentile(conf, [5, 25, 50]), 3)}; "
              f"empty texts: {sum(not c['text'] for c in done)}; loops: {sum(c['scores']['asr']['loop'] for c in done)}")
