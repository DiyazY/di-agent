"""HTTP client for the Tampere AIC API (Open WebUI in front of LiteLLM/vLLM and an Ollama
proxy), with the same ``post(path, body, timeout)`` shape as ``ollama_client.post`` so the
tier-1 and tier-2 runners take it unchanged.

    AIC_BASE_URL   from the environment or ~/.config/aic/env (chat at <base>/chat/completions)
    API key        macOS keychain, service ``aic-api-key`` (never printed, logged or written;
                   scrubbed from every error text)

Load policy for the shared university service: at most ``AIC_MAX_CONCURRENCY`` (default 4)
requests in flight across *all* processes on this machine (one ``flock`` slot file per
request, so separate runner processes share one cap); exponential backoff with jitter on
429, 5xx, timeouts and connection errors (``Retry-After`` honoured), capped retries; one
log line per attempt (model, status, latency, tokens) when a log path is given.

Request mapping (what the probes established):

* vLLM models (``Qwen3.8-27B-AIC``, ``Gemma-4-26B-A4B-it-AIC``): logprobs and tools work;
  thinking is switched with ``chat_template_kwargs.enable_thinking`` (LiteLLM rejects
  ``reasoning_effort``, so it is always dropped).
* Ollama-proxied models (``Deepseek-r1-8b``, ``Llama3.1-8b``, ``Phi4-14b``): no logprobs, no
  tools; those fields are refused here rather than silently sent.
* Ollama-only fields (``keep_alive``) are dropped.
* Every vLLM request carries ``max_tokens`` (the caller's, else 4096 with thinking off and
  12288 with thinking on), and a response whose ``usage.completion_tokens`` exceeds it
  stops the whole process at once (exit 3): a server that ignores the cap must not be fed.

Ollama-proxied models are disabled (``ALLOW_OLLAMA_PROXY``): their proxy does not enforce
``max_tokens``, so no request is sent to them.
"""

from __future__ import annotations

import fcntl
import json
import os
import random
import socket
import subprocess
import threading
import time
import urllib.error
import urllib.request

from ollama_client import HTTPError

MODELS = {
    "Qwen3.8-27B-AIC": {"kind": "vllm"},
    "Gemma-4-26B-A4B-it-AIC": {"kind": "vllm"},
    # sampled-answer baselines: max_tokens bounds the load (a reasoning model needs room to think)
    "Deepseek-r1-8b": {"kind": "ollama", "max_tokens": 3072, "think_tags": True},
    "Llama3.1-8b": {"kind": "ollama", "max_tokens": 32},
    "Phi4-14b": {"kind": "ollama", "max_tokens": 32},
}

ALLOW_OLLAMA_PROXY = False
DEFAULT_MAX_TOKENS = {False: 4096, True: 12288}

RETRY_CODES = {408, 409, 425, 429, 500, 502, 503, 504, 520, 522, 524}

_key: str | None = None
_key_lock = threading.Lock()
_log_lock = threading.Lock()


def base_url() -> str:
    b = os.environ.get("AIC_BASE_URL")
    if not b:
        p = os.path.expanduser("~/.config/aic/env")
        with open(p) as f:
            env = dict(ln.strip().split("=", 1) for ln in f if "=" in ln and not ln.lstrip().startswith("#"))
        b = env["AIC_BASE_URL"]
    return b.strip().rstrip("/")


def _api_key() -> str:
    global _key
    with _key_lock:
        if _key is None:
            _key = subprocess.run(["security", "find-generic-password", "-a", os.environ["USER"], "-s",
                                   "aic-api-key", "-w"], capture_output=True, text=True, check=True).stdout.strip()
        return _key


def scrub(text: str) -> str:
    k = _key
    if k and text:
        text = text.replace(k, "<redacted>")
    return text


def kind(model: str) -> str:
    return MODELS.get(model, {}).get("kind", "vllm")


class Slot:
    """One of N machine-wide request slots (flock on N files; per open file description,
    so it also excludes threads of the same process)."""

    def __init__(self, n: int | None = None, directory: str | None = None):
        self.n = n or int(os.environ.get("AIC_MAX_CONCURRENCY", "4"))
        self.dir = directory or os.environ.get("AIC_SLOTS_DIR") or os.path.expanduser("~/.cache/aic-slots")
        os.makedirs(self.dir, exist_ok=True)
        self.fd = None

    def __enter__(self):
        while True:
            for i in range(self.n):
                fd = os.open(os.path.join(self.dir, f"slot-{i}.lock"), os.O_CREAT | os.O_RDWR, 0o600)
                try:
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    self.fd = fd
                    return self
                except BlockingIOError:
                    os.close(fd)
            time.sleep(0.05 + random.random() * 0.1)

    def __exit__(self, *exc):
        fcntl.flock(self.fd, fcntl.LOCK_UN)
        os.close(self.fd)
        self.fd = None


def prepare(body: dict, thinking: bool) -> dict:
    """The request body as the AIC API takes it (see the module docstring)."""
    b = {k: v for k, v in body.items() if k not in ("keep_alive", "reasoning_effort")}
    m = b.get("model", "")
    if kind(m) == "vllm":
        b["chat_template_kwargs"] = {**(b.get("chat_template_kwargs") or {}), "enable_thinking": bool(thinking)}
        b.setdefault("max_tokens", DEFAULT_MAX_TOKENS[bool(thinking)])
    else:
        if not ALLOW_OLLAMA_PROXY:
            raise SystemExit(f"{m}: Ollama-proxied AIC models are disabled (proxy ignores max_tokens)")
        for f in ("logprobs", "top_logprobs", "tools"):
            if b.get(f):
                raise ValueError(f"{m} does not support {f} on the AIC API")
            b.pop(f, None)
        if "max_tokens" not in b and MODELS.get(m, {}).get("max_tokens"):
            b["max_tokens"] = MODELS[m]["max_tokens"]
    return b


def _log(path, rec):
    if not path:
        return
    with _log_lock, open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, sort_keys=True) + "\n")


def make_post(thinking: bool = False, log_path: str | None = None, max_retries: int = 6, tag: str = "",
              stats: dict | None = None):
    """A ``post(path, body, timeout)`` for the runners. ``stats`` (optional dict) collects
    request/retry/failure counts."""
    base = base_url()
    st = stats if stats is not None else {}
    st_lock = threading.Lock()

    def bump(k, n=1):
        with st_lock:
            st[k] = st.get(k, 0) + n

    def post(path: str, body: dict, timeout: float = 600, base_override: str | None = None) -> dict:
        p = "/chat/completions" if path.endswith("/chat/completions") else path
        b = prepare(body, thinking)
        data = json.dumps(b).encode()
        last = None
        for attempt in range(max_retries + 1):
            req = urllib.request.Request(base + p, data=data, method="POST",
                                         headers={"Content-Type": "application/json",
                                                  "Authorization": "Bearer " + _api_key()})
            status, wait, err_body = None, None, ""
            t0 = time.time()
            with Slot():
                t = time.perf_counter()
                try:
                    with urllib.request.urlopen(req, timeout=timeout) as r:
                        raw = r.read()
                        status = r.status
                except urllib.error.HTTPError as e:
                    status = e.code
                    err_body = scrub(e.read().decode(errors="replace"))[:500]
                    ra = e.headers.get("Retry-After") if e.headers else None
                    if ra and ra.strip().isdigit():
                        wait = min(float(ra), 120.0)
                except (urllib.error.URLError, socket.timeout, TimeoutError, ConnectionError, OSError) as e:
                    status = "neterr"
                    err_body = scrub(f"{type(e).__name__}: {e}")[:300]
                dt = time.perf_counter() - t
            bump("attempts")
            if status == 200:
                try:
                    resp = json.loads(raw)
                except json.JSONDecodeError:
                    status, err_body = "badjson", scrub(raw[:300].decode(errors="replace"))
                else:
                    u = resp.get("usage") or {}
                    cap = b.get("max_tokens")
                    over = cap is not None and (u.get("completion_tokens") or 0) > cap
                    _log(log_path, {"over_max_tokens": over, "max_tokens": cap, "t": round(t0, 3), "tag": tag, "model": b.get("model"), "status": 200,
                                    "attempt": attempt, "latency_s": round(dt, 3),
                                    "prompt_tokens": u.get("prompt_tokens"),
                                    "completion_tokens": u.get("completion_tokens")})
                    if over:
                        msg = (f"STOP: {b.get('model')} returned {u.get('completion_tokens')} completion tokens "
                               f"> max_tokens {cap}; the server ignores the cap")
                        _log(log_path, {"t": round(time.time(), 3), "tag": tag, "fatal": msg})
                        os.write(2, (msg + "\n").encode())
                        os._exit(3)
                    bump("ok")
                    if attempt:
                        bump("succeeded_after_retry")
                    return resp
            _log(log_path, {"t": round(t0, 3), "tag": tag, "model": b.get("model"), "status": status,
                            "attempt": attempt, "latency_s": round(dt, 3), "error": err_body[:200]})
            last = (status, err_body)
            retryable = status in RETRY_CODES or status in ("neterr", "badjson")
            if not retryable or attempt == max_retries:
                break
            bump("retries")
            time.sleep(wait if wait is not None else min(60.0, 2.0 * 2 ** attempt) * (0.5 + random.random()))
        bump("failed")
        code = last[0] if isinstance(last[0], int) else 0
        raise HTTPError(code, f"{last[0]}: {last[1]}")

    return post
