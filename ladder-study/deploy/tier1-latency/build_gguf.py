"""Build a GGUF Q8_0 of a tier-1 HF checkpoint at the pinned llama.cpp (backlog P-03; plan Task 2.2 "GGUF Q8_0").

    python ladder-study/deploy/tier1-latency/build_gguf.py --checkpoint <hf checkpoint dir> \
        --llama-cpp <llama.cpp checkout at LLAMA_CPP.lock> --python <llama.cpp>/.venv-convert/bin/python --out <dir>

Steps: (1) refuse unless the checkout's HEAD is ``LLAMA_CPP.lock``'s commit and its tracked files are unmodified;
(2) refuse unless ``--python`` can import the converter's dependencies (``sentencepiece``, ``torch``, ``numpy``,
``transformers``; the converter imports ``sentencepiece`` even for a BPE tokenizer such as Qwen3's). That interpreter
is a venv built from the checkout's ``requirements/requirements-convert_hf_to_gguf.txt``; this script installs nothing;
(3) ``<checkout>/convert_hf_to_gguf.py <checkpoint> --outtype f16`` (it finds ``gguf-py`` in the checkout;
``NO_LOCAL_GGUF`` is removed from its environment); (4) ``<checkout>/build/bin/llama-quantize <f16> <q8> Q8_0``.

Recorded in ``<out>/build.json``: the lock, the checkout HEAD, the sha256 of every checkpoint file, of the f16 and
Q8_0 outputs, of ``llama-quantize``, the converter interpreter's path, version and ``pip freeze`` sha256 (and the
freeze itself), both commands and their exit codes; each command's output goes to ``convert.log`` / ``quantize.log``.
Everything is built in a temporary directory next to ``--out`` and renamed into place at the end; an existing
``--out`` is refused; a refusal exits 2 with a message and leaves nothing behind.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
LOCK = HERE / "LLAMA_CPP.lock"
CONVERTER_DEPS = ("sentencepiece", "torch", "numpy", "transformers")


class Refused(RuntimeError):
    pass


def read_lock(path=LOCK) -> dict:
    out = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line and not line.startswith("#") and ":" in line:
            k, v = line.split(":", 1)
            out[k.strip()] = v.strip()
    return out


def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git(checkout: Path, *args) -> str:
    p = subprocess.run(["git", "-C", str(checkout), *args], capture_output=True, text=True)
    if p.returncode != 0:
        raise Refused(f"git {' '.join(args)} in {checkout} failed: {p.stderr.strip()}")
    return p.stdout.strip()


def check_checkout(checkout: Path, lock: dict) -> str:
    head = git(checkout, "rev-parse", "HEAD")
    if head != lock["commit"]:
        raise Refused(f"llama.cpp checkout {checkout} is at {head}, not LLAMA_CPP.lock's {lock['commit']} "
                      f"(tag {lock.get('tag')}); check out the pin")
    dirty = git(checkout, "status", "--porcelain", "--untracked-files=no")
    if dirty:
        raise Refused(f"llama.cpp checkout {checkout} has modified tracked files: {dirty.splitlines()[:3]}")
    return head


def check_python(python: str) -> dict:
    code = ("import importlib, json, sys; missing = [m for m in %r if importlib.util.find_spec(m) is None]; "
            "print(json.dumps({'missing': missing, 'version': sys.version.split()[0]}))" % (CONVERTER_DEPS,))
    try:
        p = subprocess.run([python, "-c", "import importlib.util; " + code], capture_output=True, text=True)
    except OSError as e:
        raise Refused(f"--python {python} cannot be run: {e}") from e
    if p.returncode != 0:
        raise Refused(f"--python {python} failed: {p.stderr.strip()[-300:]}")
    info = json.loads(p.stdout.strip().splitlines()[-1])
    if info["missing"]:
        raise Refused(f"--python {python} lacks the converter's dependencies {info['missing']}; give the venv built "
                      "from the checkout's requirements/requirements-convert_hf_to_gguf.txt (this script installs "
                      "nothing)")
    fr = subprocess.run([python, "-m", "pip", "freeze"], capture_output=True, text=True)
    freeze = fr.stdout if fr.returncode == 0 else None
    return {"path": str(Path(python).absolute()), "version": info["version"], "pip_freeze": freeze,
            "pip_freeze_sha256": hashlib.sha256(freeze.encode()).hexdigest() if freeze is not None else None}


def checkpoint_hashes(ckpt: Path) -> dict:
    files = sorted(p for p in ckpt.rglob("*") if p.is_file() and not any(x.startswith(".") for x in p.relative_to(ckpt).parts))
    if not files:
        raise Refused(f"checkpoint {ckpt} holds no files")
    return {str(p.relative_to(ckpt)): sha256(p) for p in files}


def run_cmd(argv: list[str], log: Path, env=None) -> int:
    with open(log, "wb") as f:
        return subprocess.run(argv, stdout=f, stderr=subprocess.STDOUT, env=env).returncode


def build(checkpoint: str, llama_cpp: str, python: str, out: str, quantize: str | None = None) -> dict:
    out_p = Path(out)
    if out_p.exists():
        raise Refused(f"{out_p} exists; choose another --out")
    ckpt, lc = Path(checkpoint), Path(llama_cpp)
    if not (ckpt / "config.json").is_file():
        raise Refused(f"--checkpoint {ckpt} is not an HF checkpoint directory (no config.json)")
    lock = read_lock()
    head = check_checkout(lc, lock)
    py = check_python(python)
    qbin = Path(quantize) if quantize else lc / "build" / "bin" / "llama-quantize"
    if not qbin.is_file():
        raise Refused(f"llama-quantize not found at {qbin}; build llama.cpp at the pin first (README)")
    hashes = checkpoint_hashes(ckpt)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix=".build-gguf-", dir=out_p.parent))
    try:
        f16, q8 = tmp / "model-f16.gguf", tmp / "model-Q8_0.gguf"
        conv = [py["path"], str(lc / "convert_hf_to_gguf.py"), str(ckpt.resolve()), "--outtype", "f16",
                "--outfile", str(f16)]
        env = {k: v for k, v in os.environ.items() if k != "NO_LOCAL_GGUF"}
        rc = run_cmd(conv, tmp / "convert.log", env)
        if rc != 0 or not f16.is_file():
            raise Refused(f"convert_hf_to_gguf.py exited {rc}: "
                          f"{(tmp / 'convert.log').read_bytes()[-1500:].decode('utf-8', 'replace')}")
        quant = [str(qbin), str(f16), str(q8), "Q8_0"]
        rq = run_cmd(quant, tmp / "quantize.log")
        if rq != 0 or not q8.is_file():
            raise Refused(f"llama-quantize exited {rq}: "
                          f"{(tmp / 'quantize.log').read_bytes()[-1500:].decode('utf-8', 'replace')}")
        record = {"task": "P-03 (plan Task 2.2: GGUF Q8_0)", "built_at": datetime.now(timezone.utc).isoformat(),
                  "llama_cpp_lock": lock, "llama_cpp_checkout": str(lc.resolve()), "llama_cpp_head": head,
                  "checkpoint": str(ckpt.resolve()), "checkpoint_sha256": hashes,
                  "converter_python": py, "llama_quantize": {"path": str(qbin.resolve()), "sha256": sha256(qbin)},
                  "commands": {"convert": {"argv": conv, "exit": rc, "log": "convert.log"},
                               "quantize": {"argv": quant, "exit": rq, "log": "quantize.log"}},
                  "outputs": {"f16": {"file": f16.name, "sha256": sha256(f16)},
                              "q8_0": {"file": q8.name, "sha256": sha256(q8)}}}
        (tmp / "build.json").write_text(json.dumps(record, indent=1, sort_keys=True), encoding="utf-8")
        if out_p.exists():
            raise Refused(f"{out_p} appeared during the build; nothing kept")
        os.rename(tmp, out_p)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    return record


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--checkpoint", required=True, help="HF checkpoint directory (config, safetensors, tokenizer)")
    ap.add_argument("--llama-cpp", required=True, help="llama.cpp checkout at LLAMA_CPP.lock, built (build/bin)")
    ap.add_argument("--python", required=True,
                    help="interpreter of the venv built from requirements/requirements-convert_hf_to_gguf.txt")
    ap.add_argument("--out", required=True)
    ap.add_argument("--quantize", help="llama-quantize binary (default <llama-cpp>/build/bin/llama-quantize)")
    a = ap.parse_args(argv)
    try:
        rec = build(a.checkpoint, a.llama_cpp, a.python, a.out, a.quantize)
    except Refused as e:
        print(f"build_gguf: {e}", file=sys.stderr)
        return 2
    print(json.dumps(rec["outputs"], sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
