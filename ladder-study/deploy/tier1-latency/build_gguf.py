"""Build a GGUF Q8_0 of a tier-1 HF checkpoint at the pinned llama.cpp (backlog P-03; plan Task 2.2 "GGUF Q8_0").

    python ladder-study/deploy/tier1-latency/build_gguf.py --checkpoint <hf checkpoint dir> \
        --llama-cpp <llama.cpp checkout at LLAMA_CPP.lock> --python <llama.cpp>/.venv-convert/bin/python --out <dir> \
        [--tokenizer-from <the base student's pinned Hub snapshot>] [--outtype q8_0|f16]

Steps:

1. Refuse unless the checkout's HEAD is ``LLAMA_CPP.lock``'s commit and ``git status`` (tracked and untracked files,
   ignored ones aside) is clean.
2. Refuse unless ``--python`` can import the converter's dependencies (``sentencepiece``, ``torch``, ``numpy``,
   ``transformers``; the converter imports ``sentencepiece`` even for a BPE tokenizer such as Qwen3's) and ``pip freeze``
   runs. That interpreter is a venv built from the checkout's ``requirements/requirements-convert_hf_to_gguf.txt``; this
   script installs nothing.
3. ``--tokenizer-from <dir>``: the checkpoint is staged as a temporary directory holding a link to each of its files
   except the tokenizer files (``TOKENIZER_FILES``), plus copies of the tokenizer files of ``<dir>``; weights and config
   are untouched. For a fine-tuned or merged student saved by the train venv (whose tokenizer_config.json the
   converter venv's transformers cannot read), ``<dir>`` is the base student's pinned Hub snapshot. ``tokenizer_pinned``
   (``tokenizer_pin``) is true only when the tokenizer files come from ``models--<org>--<name>/snapshots/<revision>``
   with ``<org>/<name>@<revision>`` a STUDY.lock student pin (with or without ``--tokenizer-from``), that pin is the
   checkpoint's own base (merge.json's base, or the base snapshot itself), and every tokenizer file built hashes to
   ``PINNED_SNAPSHOTS.json``'s entry for the pin; otherwise false with ``tokenizer_not_pinned_because``.
   ``latency.py`` treats a build with ``tokenizer_pinned: false`` as not confirmatory.
3b. Provenance (``provenance``, recorded as ``provenance``): a checkpoint holding ``merge.json``
   (``train/merge_adapter.py``) must have it in canonical form (``merge_canonical``) with the training run_id,
   training manifest sha256, adapter sha256 and base repo/revision, every file going into the build other than
   ``merge.json`` and the tokenizer files must hash exactly to its ``files`` (no file missing or extra), and its base
   must be a STUDY.lock student pin (refused otherwise). It must also carry the weight-check record
   (``has_weight_check``: ``check.weights`` with ``modules_checked`` > 0 and the rule, written since P-03d); without
   it the checkpoint builds as ``kind: "unverified"``, ``confirmatory: false`` (``NO_WEIGHT_CHECK_WHY``). Otherwise
   it is recorded as ``kind: "merged"`` with ``merge_json_sha256`` and the whole record, confirmatory only when
   ``merge.json`` says so. A checkpoint that is a pinned Hub snapshot
   (``snapshot_pin``) is ``kind: "base"`` with its repo and revision; the files a load reads (``model_files``: not
   tokenizer, not documentation, ``DOC_WHY``) must hash exactly to ``PINNED_SNAPSHOTS.json``'s entry for the pin (refused otherwise: a directory shaped like the Hub cache is not the
   pinned weights), and without an entry it is ``confirmatory: false`` (bound by its path only). Anything else builds as ``kind: "unverified"``,
   ``confirmatory: false`` with the reason (``UNVERIFIED_WHY``); ``latency.py`` lists a non-confirmatory provenance
   among its reasons and ``latency.py ratios`` refuses it.
4. ``<checkout>/convert_hf_to_gguf.py <checkpoint> --outtype f16`` (it finds ``gguf-py`` in the checkout;
   ``NO_LOCAL_GGUF`` is removed from its environment). Every checkpoint file is re-hashed afterwards; a change since
   it was hashed and its provenance decided is refused.
5. ``<checkout>/build/bin/llama-quantize <f16> <q8> Q8_0``; refused unless the version line its log prints names the
   lock commit (the binary has no ``--version``). Its sha256 is recorded; when ``LLAMA_CPP.lock`` carries
   ``llama_quantize_sha256`` (one platform's build) another binary is refused. ``--outtype f16`` stops after step 4 (``quant_type: F16``; tests
   only: latency.py refuses it).

Recorded in ``<out>/build.json``: the lock, the checkout HEAD, ``quant_type``, the sha256 of every checkpoint file
(as staged), ``tokenizer_files`` (name -> sha256 of the tokenizer files that went into the build), ``tokenizer_from``,
``tokenizer_pinned``, the f16 (and Q8_0) sha256, ``llama-quantize``'s sha256 and version line, the converter
interpreter's path, version and ``pip freeze`` (and its sha256), both commands and their exit codes; each command's
output goes to ``convert.log`` / ``quantize.log``. Everything is built in a temporary directory next to ``--out`` and
renamed into place at the end; an existing ``--out`` is refused; a refusal exits 2 with a message and leaves nothing.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
LOCK = HERE / "LLAMA_CPP.lock"
STUDY_LOCK = HERE.parent.parent / "STUDY.lock"
CONVERTER_DEPS = ("sentencepiece", "torch", "numpy", "transformers")
TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt", "special_tokens_map.json",
                   "added_tokens.json", "chat_template.jinja", "chat_template.json", "tokenizer.model")
OUTTYPES = ("q8_0", "f16")
PINNED_SNAPSHOTS = HERE / "PINNED_SNAPSHOTS.json"


class Refused(RuntimeError):
    pass


def read_lock(path=LOCK) -> dict:
    out = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line and not line.startswith("#") and ":" in line and not line[0].isspace():
            k, v = line.split(":", 1)
            out[k.strip()] = re.sub(r"\s+#.*$", "", v).strip()
    return out


def student_revisions(path=STUDY_LOCK) -> dict[str, set[str]]:
    """{40-hex revision: {repos pinned at it}} of STUDY.lock's ``student_*`` pins."""
    pins: dict[str, set[str]] = {}
    for k, v in read_lock(path).items():
        m = re.fullmatch(r"([A-Za-z0-9._-]+/[A-Za-z0-9._-]+)@([0-9a-f]{40})", v)
        if k.startswith("student_") and m:
            pins.setdefault(m.group(2), set()).add(m.group(1))
    return pins


def snapshot_pin(d: Path, pins: dict[str, set[str]]) -> tuple[str, str] | None:
    """``(repo, revision)`` when ``d`` is the Hub cache directory ``models--<org>--<name>/snapshots/<revision>`` of a
    STUDY.lock student pin ``<org>/<name>@<revision>`` (repository and revision both match); else None."""
    d = Path(os.path.abspath(d))
    if d.parent.name != "snapshots":
        return None
    for repo in sorted(pins.get(d.name, ())):
        if d.parent.parent.name == "models--" + repo.replace("/", "--"):
            return repo, d.name
    return None


def is_pinned_snapshot(d: Path, pins: dict[str, set[str]]) -> bool:
    return snapshot_pin(d, pins) is not None


MERGE_NAME = "merge.json"  # train/merge_adapter.MERGE_NAME
MERGE_FIELDS = (("training", "run_id"), ("training", "manifest_sha256"), ("training", "adapter_sha256"),
                ("base", "repo"), ("base", "revision"))
WEIGHT_RULE_PREFIX = "every LoRA-targeted Linear"  # train/merge_adapter.WEIGHT_CHECK_RULE starts so (a test binds them)
NO_WEIGHT_CHECK_WHY = ("merge.json carries no weight-check record (check.weights with modules_checked > 0 and the "
                       "rule of train/merge_adapter.py since P-03d): written by merge code that checked logits only, "
                       "so the merged weights are not verified against the adapter")
UNVERIFIED_WHY = ("the checkpoint is neither a merged checkpoint with merge.json (train/merge_adapter.py) nor a "
                  "STUDY.lock-pinned Hub snapshot: nothing ties its weights to a training run or a base pin")


DOC_WHY = ("documentation files (LICENSE*, *.md) are not read by from_pretrained or the converter, and a cache filled by "
           "from_pretrained does not hold them, so a base snapshot is compared on the files a load reads: every pinned "
           "non-tokenizer, non-documentation file present with its pinned sha256, and no other such file present")


def is_documentation(name: str) -> bool:
    return name.startswith("LICENSE") or name.endswith(".md")


def model_files(files: dict) -> dict:
    """``{name: sha256}`` of the files a base load reads (``DOC_WHY``): no tokenizer, documentation or merge.json."""
    return {n: h for n, h in files.items()
            if n not in TOKENIZER_FILES and not is_documentation(n) and n != "merge.json"}


def pinned_files(repo: str, revision: str, path=None) -> dict | None:
    """``{file: sha256}`` of the student snapshot ``repo@revision`` in ``PINNED_SNAPSHOTS.json``, or None."""
    data = json.loads(Path(path or PINNED_SNAPSHOTS).read_text(encoding="utf-8"))
    e = data.get(f"{repo}@{revision}")
    return dict(e["files"]) if isinstance(e, dict) and isinstance(e.get("files"), dict) else None


def tokenizer_pin(tok_src: Path, tok: dict, base: tuple[str, str] | None, pins: dict[str, set[str]]) -> tuple:
    """(tokenizer_pinned, why not): the tokenizer files come from a STUDY.lock student snapshot (path rule), that
    snapshot is the checkpoint's own base when the provenance names one (``base``: (repo, revision)), and every
    tokenizer file that went into the build hashes to ``PINNED_SNAPSHOTS.json``'s entry for it."""
    pin = snapshot_pin(tok_src, pins)
    if pin is None:
        return False, "the tokenizer files are not from a STUDY.lock student's Hub snapshot"
    if base is not None and pin != base:
        return False, f"the tokenizer snapshot {pin[0]}@{pin[1]} is not the checkpoint's base {base[0]}@{base[1]}"
    want = pinned_files(*pin)
    if want is None:
        return False, f"PINNED_SNAPSHOTS.json has no file hashes for {pin[0]}@{pin[1]}"
    bad = sorted(n for n in tok if want.get(n) != tok[n])
    if bad or not tok:
        return False, f"tokenizer files {bad or 'none'} do not hash to the pinned snapshot's files"
    return True, None


def merge_canonical(record: dict) -> bytes:
    """``train/merge_adapter.canonical_bytes``: the bytes merge.json is written as."""
    return json.dumps(record, indent=1, sort_keys=True).encode("utf-8")


def has_weight_check(rec: dict) -> bool:
    """merge.json carries train/merge_adapter.py's weight-check record (P-03d): ``check.weights`` with a positive
    integer ``modules_checked`` and the weight-check rule."""
    check = rec.get("check")
    w = check.get("weights") if isinstance(check, dict) else None
    if not isinstance(w, dict):
        return False
    n, rule = w.get("modules_checked"), w.get("rule")
    return (isinstance(n, int) and not isinstance(n, bool) and n > 0 and isinstance(rule, str)
            and rule.startswith(WEIGHT_RULE_PREFIX))


def provenance(ckpt: Path, staged_hashes: dict, pins: dict[str, set[str]]) -> dict:
    """Where the checkpoint's weights come from (module docstring, step 3b). ``staged_hashes``: the sha256 of every
    file that goes into the build (``checkpoint_hashes`` of the staged or given directory)."""
    mj = ckpt / MERGE_NAME
    if mj.is_file():
        raw = mj.read_bytes()
        try:
            rec = json.loads(raw)
        except ValueError as e:
            raise Refused(f"{mj} is not JSON ({e})") from e
        if not isinstance(rec, dict) or raw != merge_canonical(rec):
            raise Refused(f"{mj} is not the canonical JSON train/merge_adapter.py writes; its digest could not be "
                          "reproduced from the build record")
        missing = [".".join(f) for f in MERGE_FIELDS
                   if not isinstance(rec.get(f[0]), dict) or not isinstance(rec[f[0]].get(f[1]), str)]
        if missing or not isinstance(rec.get("files"), dict) or not rec["files"]:
            raise Refused(f"{mj} lacks {missing or ['files']}; not a merge record")
        have = {n: h for n, h in staged_hashes.items() if n != MERGE_NAME and n not in TOKENIZER_FILES}
        want = rec["files"]
        if have != want:
            diff = sorted(n for n in set(have) | set(want) if have.get(n) != want.get(n))
            raise Refused(f"merged checkpoint {ckpt}: its files do not hash to {MERGE_NAME}'s record: {diff}")
        base = rec["base"]
        if base["repo"] not in pins.get(base["revision"], ()):
            raise Refused(f"{mj}: base {base['repo']}@{base['revision']} is not a STUDY.lock student pin")
        if not has_weight_check(rec):
            return {"kind": "unverified", "merge_json_sha256": hashlib.sha256(raw).hexdigest(), "confirmatory": False,
                    "not_confirmatory_because": [NO_WEIGHT_CHECK_WHY]}
        why = list(rec.get("not_confirmatory_because") or [])
        if rec.get("confirmatory") is not True:
            why = [f"the merge is not confirmatory: {r}" for r in why] or ["merge.json does not say confirmatory"]
        return {"kind": "merged", "merge_json_sha256": hashlib.sha256(raw).hexdigest(), "merge": rec,
                "confirmatory": not why, "not_confirmatory_because": why}
    pin = snapshot_pin(ckpt, pins)
    if pin:
        want = pinned_files(*pin)
        if want is None:
            return {"kind": "base", "repo": pin[0], "revision": pin[1], "confirmatory": False,
                    "not_confirmatory_because": [f"PINNED_SNAPSHOTS.json has no file hashes for {pin[0]}@{pin[1]}: "
                                                 "the snapshot's weights are bound to the pin by its path only"]}
        have, want = model_files(staged_hashes), model_files(want)
        if have != want:
            diff = sorted(n for n in set(have) | set(want) if have.get(n) != want.get(n))
            raise Refused(f"checkpoint {ckpt} is shaped like the pinned snapshot {pin[0]}@{pin[1]} but its files do "
                          f"not hash to PINNED_SNAPSHOTS.json's: {diff}")
        return {"kind": "base", "repo": pin[0], "revision": pin[1], "confirmatory": True,
                "not_confirmatory_because": [], "pinned_files_checked": sorted(want), "compare_rule": DOC_WHY}
    return {"kind": "unverified", "confirmatory": False, "not_confirmatory_because": [UNVERIFIED_WHY]}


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
    dirty = git(checkout, "status", "--porcelain", "--untracked-files=normal")
    if dirty:
        raise Refused(f"llama.cpp checkout {checkout} is not clean: {dirty.splitlines()[:3]}")
    return head


def check_python(python: str) -> dict:
    code = ("import importlib.util, json, sys; missing = [m for m in %r if importlib.util.find_spec(m) is None]; "
            "print(json.dumps({'missing': missing, 'version': sys.version.split()[0]}))" % (CONVERTER_DEPS,))
    try:
        p = subprocess.run([python, "-c", code], capture_output=True, text=True)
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
    if fr.returncode != 0 or not fr.stdout.strip():
        raise Refused(f"`{python} -m pip freeze` failed (exit {fr.returncode}); the converter environment must be "
                      f"recordable: {fr.stderr.strip()[-300:]}")
    return {"path": str(Path(python).absolute()), "version": info["version"], "pip_freeze": fr.stdout,
            "pip_freeze_sha256": hashlib.sha256(fr.stdout.encode()).hexdigest()}


def checkpoint_hashes(ckpt: Path) -> dict:
    files = sorted(p for p in ckpt.rglob("*")
                   if p.is_file() and not any(x.startswith(".") for x in p.relative_to(ckpt).parts))
    if not files:
        raise Refused(f"checkpoint {ckpt} holds no files")
    return {str(p.relative_to(ckpt)): sha256(p) for p in files}


def tokenizer_files(d: Path) -> dict:
    return {n: sha256(d / n) for n in TOKENIZER_FILES if (d / n).is_file()}


def stage_checkpoint(ckpt: Path, tok_from: Path, into: Path) -> Path:
    """A copy of ``ckpt`` with the tokenizer files of ``tok_from``: links to every non-tokenizer file of ``ckpt``
    (weights and config untouched), copies of ``tok_from``'s tokenizer files."""
    if not tokenizer_files(tok_from):
        raise Refused(f"--tokenizer-from {tok_from} holds none of {TOKENIZER_FILES}")
    staged = into / "checkpoint"
    staged.mkdir()
    for p in sorted(ckpt.iterdir()):
        if p.name in TOKENIZER_FILES or p.name.startswith("."):
            continue
        if p.is_dir():
            raise Refused(f"checkpoint {ckpt} holds a directory {p.name}; stage it by hand")
        os.symlink(p.resolve(), staged / p.name)
    for n in TOKENIZER_FILES:
        if (tok_from / n).is_file():
            shutil.copyfile(tok_from / n, staged / n)
    return staged


def run_cmd(argv: list[str], log: Path, env=None) -> int:
    with open(log, "wb") as f:
        return subprocess.run(argv, stdout=f, stderr=subprocess.STDOUT, env=env).returncode


def quantize_version(log_text: str, lock: dict) -> str:
    """The version line llama-quantize printed; refused unless it names the lock commit."""
    m = re.search(r"^version: .*commit ([0-9a-f]{7,40}).*$", log_text, re.M)
    if not m or not lock["commit"].startswith(m.group(1)):
        raise Refused(f"llama-quantize reports {m.group(0) if m else 'no version line'}, not LLAMA_CPP.lock's commit "
                      f"{lock['commit']}; rebuild it at the pin")
    return m.group(0)


def build(checkpoint: str, llama_cpp: str, python: str, out: str, quantize: str | None = None,
          tokenizer_from: str | None = None, outtype: str = "q8_0") -> dict:
    out_p = Path(out)
    if out_p.exists():
        raise Refused(f"{out_p} exists; choose another --out")
    if outtype not in OUTTYPES:
        raise Refused(f"--outtype must be one of {OUTTYPES}")
    ckpt, lc = Path(checkpoint), Path(llama_cpp)
    if not (ckpt / "config.json").is_file():
        raise Refused(f"--checkpoint {ckpt} is not an HF checkpoint directory (no config.json)")
    lock = read_lock()
    head = check_checkout(lc, lock)
    py = check_python(python)
    qbin = Path(quantize) if quantize else lc / "build" / "bin" / "llama-quantize"
    if outtype == "q8_0" and not qbin.is_file():
        raise Refused(f"llama-quantize not found at {qbin}; build llama.cpp at the pin first (README)")
    out_p.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix=".build-gguf-", dir=out_p.parent))
    stage = Path(tempfile.mkdtemp(prefix="build-gguf-stage-")) if tokenizer_from else None
    try:
        tok_src = Path(tokenizer_from) if tokenizer_from else ckpt
        src = stage_checkpoint(ckpt, tok_src, stage) if tokenizer_from else ckpt
        hashes = checkpoint_hashes(src)
        pins = student_revisions()
        prov = provenance(ckpt, hashes, pins)
        tok = tokenizer_files(src)
        base = ((prov["merge"]["base"]["repo"], prov["merge"]["base"]["revision"]) if prov["kind"] == "merged"
                else (prov["repo"], prov["revision"]) if prov["kind"] == "base" else None)
        tok_pinned, tok_why = tokenizer_pin(tok_src, tok, base, pins)
        f16, q8 = tmp / "model-f16.gguf", tmp / "model-Q8_0.gguf"
        conv = [py["path"], str(lc / "convert_hf_to_gguf.py"), str(src.resolve()), "--outtype", "f16",
                "--outfile", str(f16)]
        env = {k: v for k, v in os.environ.items() if k != "NO_LOCAL_GGUF"}
        rc = run_cmd(conv, tmp / "convert.log", env)
        if rc != 0 or not f16.is_file():
            raise Refused(f"convert_hf_to_gguf.py exited {rc}: "
                          f"{(tmp / 'convert.log').read_bytes()[-1500:].decode('utf-8', 'replace')}")
        again = checkpoint_hashes(src)
        if again != hashes:
            changed = sorted(n for n in set(again) | set(hashes) if again.get(n) != hashes.get(n))
            raise Refused(f"checkpoint files changed while they were converted: {changed}; the GGUF is not the "
                          "recorded checkpoint")
        outputs = {"f16": {"file": f16.name, "sha256": sha256(f16)}}
        commands = {"convert": {"argv": conv, "exit": rc, "log": "convert.log"}}
        quant = None
        if outtype == "q8_0":
            qargv = [str(qbin), str(f16), str(q8), "Q8_0"]
            rq = run_cmd(qargv, tmp / "quantize.log")
            if rq != 0 or not q8.is_file():
                raise Refused(f"llama-quantize exited {rq}: "
                              f"{(tmp / 'quantize.log').read_bytes()[-1500:].decode('utf-8', 'replace')}")
            qsha = sha256(qbin)
            if lock.get("llama_quantize_sha256") and qsha != lock["llama_quantize_sha256"]:
                raise Refused(f"llama-quantize {qbin} has sha256 {qsha}, not LLAMA_CPP.lock's llama_quantize_sha256 "
                              f"{lock['llama_quantize_sha256']}")
            quant = {"path": str(qbin.resolve()), "sha256": qsha,
                     "sha256_pinned": bool(lock.get("llama_quantize_sha256")),
                     "version": quantize_version((tmp / "quantize.log").read_bytes().decode("utf-8", "replace"),
                                                 lock)}
            outputs["q8_0"] = {"file": q8.name, "sha256": sha256(q8)}
            commands["quantize"] = {"argv": qargv, "exit": rq, "log": "quantize.log"}
        record = {"task": "P-03 (plan Task 2.2: GGUF Q8_0)", "built_at": datetime.now(timezone.utc).isoformat(),
                  "quant_type": "Q8_0" if outtype == "q8_0" else "F16",
                  "llama_cpp_lock": lock, "llama_cpp_checkout": str(lc.resolve()), "llama_cpp_head": head,
                  "checkpoint": str(ckpt.resolve()), "checkpoint_sha256": hashes,
                  "tokenizer_files": tok,
                  "tokenizer_from": str(Path(tokenizer_from).absolute()) if tokenizer_from else None,
                  "tokenizer_pinned": tok_pinned, "tokenizer_not_pinned_because": tok_why,
                  "provenance": prov,
                  "converter_python": py, "llama_quantize": quant, "commands": commands, "outputs": outputs}
        (tmp / "build.json").write_text(json.dumps(record, indent=1, sort_keys=True), encoding="utf-8")
        if out_p.exists():
            raise Refused(f"{out_p} appeared during the build; nothing kept")
        os.rename(tmp, out_p)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    finally:
        if stage is not None:
            shutil.rmtree(stage, ignore_errors=True)
    return record


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--checkpoint", required=True, help="HF checkpoint directory (config, safetensors, tokenizer)")
    ap.add_argument("--llama-cpp", required=True, help="llama.cpp checkout at LLAMA_CPP.lock, built (build/bin)")
    ap.add_argument("--python", required=True,
                    help="interpreter of the venv built from requirements/requirements-convert_hf_to_gguf.txt")
    ap.add_argument("--out", required=True)
    ap.add_argument("--quantize", help="llama-quantize binary (default <llama-cpp>/build/bin/llama-quantize)")
    ap.add_argument("--tokenizer-from", help="take the tokenizer files from this directory (the base student's "
                                             "pinned Hub snapshot) instead of the checkpoint's")
    ap.add_argument("--outtype", choices=OUTTYPES, default="q8_0", help="f16: tests only (not deployable)")
    a = ap.parse_args(argv)
    try:
        rec = build(a.checkpoint, a.llama_cpp, a.python, a.out, a.quantize, a.tokenizer_from, a.outtype)
    except Refused as e:
        print(f"build_gguf: {e}", file=sys.stderr)
        return 2
    except (OSError, ValueError, TypeError, KeyError, AttributeError) as e:
        print(f"build_gguf: {type(e).__name__}: {e}", file=sys.stderr)  # a refusal, not a traceback
        return 2
    print(json.dumps(rec["outputs"], sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
