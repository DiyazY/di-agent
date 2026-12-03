"""Minimal HTTP client for Ollama: the OpenAI-compatible /v1 surface (as autonomy/openai.go
speaks it), the decision endpoint /v1/systemone (autonomy.SystemOne), and memory probes.
Standard library only, so the runners can be tested with a fake transport."""

from __future__ import annotations

import json
import re
import subprocess
import time
import urllib.error
import urllib.request

BASE = "http://localhost:11434"


class HTTPError(RuntimeError):
    def __init__(self, code: int, body: str):
        super().__init__(f"HTTP {code}: {body[:300]}")
        self.code, self.body = code, body


def post(path: str, body: dict, timeout: float = 600, base: str = BASE) -> dict:
    req = urllib.request.Request(base + path, data=json.dumps(body).encode(), method="POST",
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read())
    except urllib.error.HTTPError as e:
        raise HTTPError(e.code, e.read().decode(errors="replace")) from None


def get(path: str, timeout: float = 30, base: str = BASE) -> dict:
    with urllib.request.urlopen(base + path, timeout=timeout) as r:
        return json.loads(r.read())


def unload_all(base: str = BASE) -> None:
    """Unload every resident model (one model at a time keeps the Mac usable)."""
    try:
        for m in get("/api/ps", base=base).get("models", []):
            post("/api/generate", {"model": m["name"], "keep_alive": 0}, timeout=120, base=base)
    except Exception:
        pass
    for _ in range(30):
        try:
            if not get("/api/ps", base=base).get("models"):
                return
        except Exception:
            return
        time.sleep(1)


def resident(base: str = BASE) -> list[dict]:
    try:
        return [{"name": m["name"], "size_mb": round(m.get("size", 0) / 2**20),
                 "size_vram_mb": round(m.get("size_vram", 0) / 2**20), "context_length": m.get("context_length")}
                for m in get("/api/ps", base=base).get("models", [])]
    except Exception:
        return []


def system_memory() -> dict:
    """Unified memory in use (MB): wired + active + compressed pages, from vm_stat; plus
    the summed RSS of Ollama runner processes."""
    out = {}
    try:
        vm = subprocess.run(["vm_stat"], capture_output=True, text=True, timeout=10).stdout
        page = int(re.search(r"page size of (\d+)", vm).group(1))
        val = {k.strip(): int(v.strip().rstrip(".")) for k, v in
               (ln.split(":", 1) for ln in vm.splitlines()[1:] if ":" in ln) if v.strip().rstrip(".").isdigit()}
        used = val.get("Pages wired down", 0) + val.get("Pages active", 0) + val.get("Pages occupied by compressor", 0)
        out["used_mb"] = round(used * page / 2**20)
    except Exception:
        pass
    try:
        ps = subprocess.run(["ps", "-axo", "rss=,command="], capture_output=True, text=True, timeout=10).stdout
        rss = sum(int(ln.split(None, 1)[0]) for ln in ps.splitlines() if "ollama" in ln and "runner" in ln)
        out["runner_rss_mb"] = round(rss / 1024)
    except Exception:
        pass
    return out


class MemSampler:
    """Keeps the peak of system_memory() over the samples it is asked to take."""

    def __init__(self):
        self.peak: dict = {}
        self.models: list = []

    def sample(self, base: str = BASE) -> None:
        m = system_memory()
        for k, v in m.items():
            self.peak[k] = max(self.peak.get(k, 0), v)
        r = resident(base)
        if r:
            self.models = r
