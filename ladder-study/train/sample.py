"""Task 1.7's preference samples, drawn from the Task 1.5 SFT checkpoint on the train split.

    python ladder-study/train/sample.py --config <dpo config.json> \
        [--samples-per-prompt K] [--temperature T] [--max-new-tokens N] \
        [--labelgen <bin> --snapshots <dir> [--explain-prompt <explain-v2 filled .md>]]   # tier 2
    python ladder-study/train/sample.py --config <dpo config.json> --record-lost-attempt <id> --gpu-hours <h>

Plan, Task 1.7: preference pairs are "checker-passing correct vs checker-failing or wrong
samples from that model" -- the Task 1.5 gold-label SFT checkpoint the DPO arm continues.
The config is the DPO arm's own (``technique: dpo``), read with ``sampling=True``: its
``preference_samples`` names the file this script writes (it must not exist yet; the same
path rules as for DPO), its ``warm_start_adapter`` the SFT run, verified by
``loop.check_warm_start`` before any model work (finished ``sft`` run only, never distill;
same tier, seed, student pin, LoRA, cap and train bytes; adapter hash verified). The adapter
is loaded for inference, and every sample's ``source_adapter_sha256`` is
``loop.adapter_sha256`` of the adapter files actually loaded (hashed before and after the
load, which must agree), never copied from the manifest.

Draws: for every train item -- tier 1: each decider question of each trainable record
(``rollout.tier1_units``); tier 2: each review and Explain task -- ``K`` samples
(``--samples-per-prompt``), each seeded from (seed, item, question, draw). Tier 1 is one
turn, scored as the decider reads it (``rollout.tier1_outcome`` on the first generated token,
recorded as ``first_token``; no gate, ``gate_passed``
null; an unreadable completion is ``undecided`` there, and DPO rejects it under D-18's
gate-step reading, see ``train/dpo.py``). Tier 2 is one tool-loop episode
against its own ``labelgen tools`` process (``rollout.run_tier2``), scored by
``eval/harness.py::score_item`` with the redacted ``labelgen gate`` (``rollout.score_tier2``:
gate verdict and outcome only, never the violations). The gate must be the pinned release
(``rollout.require_pinned``, before any model work; tests opt out with the injected
``allow_unpinned_gate``, recorded as ``gate_pinned: false``, which DPO refuses), and the
binary and its tool schemas are verified again before the samples are written.
``--snapshots`` and ``--explain-prompt`` pass ``config.check_input_path``. The file is
``train/dpo.py``'s preference-samples schema, which holds every episode as the loop ran it
(budget-exhausted episodes with the loop's "No more tool calls" turn, episodes without an
answer, empty tier-1 completions); the one draw it cannot hold, a ``<think>`` tag in content,
fails the sampling at that draw (so few hours are spent on it; the attempt is failed and
charged; ``allow_drops`` is a test-only injected override). A sampling that drew no item
(the cap spent on setup) or wrote no sample is failed too, never finished.

Budget. Plan, Matched budget: the cap is per arm, so every sampling attempt is the DPO arm's
cost. Before the clock starts the sampler appends a ``started`` event to the arm's ledger in
the SFT run directory (``dpo.begin_sampling``: refused while the arm has an attempt that
never ended, or a finished one -- no best-of-N), and when it stops an ``ended`` event
(finished or failed, with its GPU-hours). The clock (``GpuBudget.from_config``: cap − warm
start) starts before the model is loaded; items are drawn one at a time through
``budget.run_steps``, so sampling stops at the cap. The sampling record next to the samples
file (``dpo.sampling_record_path``: ``<samples>.sampling.json``) holds its GPU-hours, the
samples' sha256, the adapter hash, seed, tier, ``gate_pinned``, the generation settings and
the counts. ``dpo.py`` charges the sum of the ledger's ended attempts. An attempt that died
without its ended event (a crash, a kill) blocks the arm until its hours are recorded with
``--record-lost-attempt <id> --gpu-hours <h>`` (h > 0; refused while that attempt's pid is
alive on its host). ``--labelgen`` is resolved once (realpath): the file hashed, verified
and executed is the same one.

Defaults the plan does not fix (unregistered; recorded in the sampling record): K = 4
samples per prompt, temperature 1.0 (the policy's own distribution, no top-k / top-p), at
most 16 new tokens per turn at tier 1 (the decider reads one letter) and 1024 at tier 2.

Device: the config's ``device`` (``config.resolve_device``, before the ledger or any model
work), the model placed there; the record's ``device`` block is the loop manifest's, and
the warm start must share the device class (``loop.check_warm_start``).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Optional

import rollout as RO  # noqa: E402  (puts train/, pilot/ and eval/ on sys.path)
import distill  # noqa: E402
import dpo as D  # noqa: E402
import gate as G  # noqa: E402
import loop as L  # noqa: E402
import sft  # noqa: E402
from budget import GpuBudget, run_steps  # noqa: E402
from config import (TIER1_MAX_NEW_TOKENS, ConfigError, TrainConfig, check_input_path, load_config,  # noqa: E402
                    resolve_device, seed_everything)

SAMPLES_PER_PROMPT = 4
TEMPERATURE = 1.0
MAX_NEW_TOKENS = {1: TIER1_MAX_NEW_TOKENS, 2: 1024}


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def load_adapter(model, warm: L.WarmStart):
    """The base model with the SFT adapter loaded for inference, and the hash of the files
    loaded (computed from them, before and after the load)."""
    import peft
    before = L.adapter_sha256(warm.adapter_dir)
    if before != warm.adapter_sha256:
        raise L.WarmStartError(f"{warm.adapter_dir}: the adapter changed after it was checked")
    model = peft.PeftModel.from_pretrained(model, warm.adapter_dir, is_trainable=False)
    after = L.adapter_sha256(warm.adapter_dir)
    if after != before:
        raise L.WarmStartError(f"{warm.adapter_dir}: the adapter changed while it was loaded")
    return model, after


def draw(cfg: TrainConfig, *, samples_per_prompt: int = SAMPLES_PER_PROMPT, temperature: float = TEMPERATURE,
         max_new_tokens: Optional[int] = None, labelgen: Optional[str] = None, snapshots: Optional[str] = None,
         explain_prompt: Optional[str] = None, model=None, tokenizer=None, gate=None,
         clock: Callable[[], float] = time.monotonic, allow_unpinned_gate: bool = False,
         allow_drops: bool = False) -> dict:
    """Draw and write the samples file and its sampling record; returns the record.
    ``allow_unpinned_gate`` and ``allow_drops`` are for tests only (injected, never flags)."""
    if cfg.technique != "dpo":
        raise ConfigError(f"sample.py draws a dpo config's preference samples, not {cfg.technique}'s")
    if isinstance(samples_per_prompt, bool) or not isinstance(samples_per_prompt, int) or samples_per_prompt < 1:
        raise ValueError(f"samples_per_prompt must be an integer >= 1, got {samples_per_prompt!r}")
    if max_new_tokens is None:
        max_new_tokens = MAX_NEW_TOKENS[cfg.tier]
    if isinstance(max_new_tokens, bool) or not isinstance(max_new_tokens, int) or max_new_tokens < 1:
        raise ValueError(f"max_new_tokens must be an integer >= 1, got {max_new_tokens!r}")
    if not (isinstance(temperature, (int, float)) and not isinstance(temperature, bool) and temperature > 0):
        raise ValueError(f"temperature must be > 0, got {temperature!r}")
    if (model is None) != (tokenizer is None):
        raise ValueError("inject model and tokenizer together, or neither")
    if cfg.n_gpus != 1:
        raise ValueError(f"n_gpus={cfg.n_gpus}: sampling runs on one device")
    device = resolve_device(cfg.device)  # an unavailable or unknown device: refused before any model work
    out = Path(cfg.preference_samples)
    side = D.sampling_record_path(out)
    if out.exists() or side.exists():
        raise FileExistsError(f"{out} or {side} exists; samples are never overwritten")
    if cfg.tier == 2:
        if not (labelgen and snapshots):
            raise ConfigError("tier-2 sampling needs --labelgen and --snapshots")
        check_input_path(snapshots, "the snapshots directory", is_dir=True)
    hashes: dict = {}
    recs = sft.read_records(cfg, hashes)
    warm = L.check_warm_start(cfg, hashes, device)
    record = {"status": "failed", "seed": cfg.seed, "tier": cfg.tier, "samples_per_prompt": samples_per_prompt,
              "temperature": float(temperature), "max_new_tokens": max_new_tokens, "thinking": False,
              "warm_start": warm.record(), "student": cfg.student, "student_checkpoint_id": cfg.student_pin.repo,
              "student_checkpoint_revision": cfg.student_pin.revision,
              "train_data": {k: hashes[k] for k in sorted(hashes)}, "n_gpus": cfg.n_gpus,
              "cap_gpu_hours": cfg.cap_gpu_hours, "warm_start_gpu_hours": cfg.warm_start_gpu_hours,
              "generation": "pure temperature sampling, seeded per (seed, item, question, draw, turn)",
              "gate_pinned": None, "device": L.device_record(cfg.device, device, None)}
    if device == "mps":
        record["budget_note"] = L.MPS_BUDGET_NOTE
    lg = None
    if cfg.tier == 1:
        units = [(rec, q, f"{rec['id']}#{q}") for rec, q in RO.tier1_units(recs)]
    else:
        labelgen = os.path.realpath(labelgen)  # resolved once: every process runs the file hashed and verified
        lg = RO.labelgen_info(labelgen)
        record["gate_pinned"] = RO.require_pinned(lg, allow_unpinned_gate)
        record["labelgen"] = lg
        record["snapshots"] = str(Path(snapshots).resolve())
        units = [(RO.tier2_prompt(r, explain_prompt, labelgen, snapshots), None, r["id"]) for r in recs]
        record["registries"] = {reg: sorted(t["function"]["name"] for t in RO.offered_tools(labelgen, reg))
                                for reg in sorted({u[0].registry for u in units})}
        gate = gate or G.LabelgenGate(labelgen)
    if not units:
        raise ValueError("no train items to sample")
    # the ledger's started event, before the clock and any generation (refuses an unended or finished attempt)
    attempt = D.begin_sampling(cfg, warm.adapter_sha256, out)
    record["attempt"] = attempt
    budget = GpuBudget.from_config(cfg, clock=clock)
    budget.start()
    record["started_at"] = _now_iso()
    seed_everything(cfg.seed)
    rows: list[dict] = []
    counts = {"drawn": 0, "written": 0, "dropped": {"think_tag": 0}}
    done, stopped_by = 0, "error"
    body = None
    try:
        if model is None:
            model, tokenizer = L.load_student(cfg, device)
        else:  # under auto the class is cuda-or-cpu either way (an injected mps model is refused here)
            device = L.injected_device(cfg, model, device)
            record["device"]["resolved"] = device
            if cfg.device != "auto":
                model = L.place(model, device)
        record["device"]["dtype"] = L.base_dtype(model)
        model, adapter_hash = load_adapter(model, warm)
        policy = RO.HfPolicy(model, tokenizer, temperature, max_new_tokens)

        def one(n: int) -> None:
            unit, question, key = units[n - 1]
            for k in range(samples_per_prompt):
                seed = RO.derive_seed(cfg.seed, "sample", key, k)
                counts["drawn"] += 1
                if cfg.tier == 1:
                    row = _tier1_row(policy, tokenizer, unit, question, k, seed, counts)
                else:
                    row = _tier2_row(policy, tokenizer, unit, k, seed, labelgen, snapshots, gate, cfg, counts)
                if row is None and not allow_drops:
                    # fail at the first such draw: no further hours are spent on a sampling that cannot finish
                    raise D.SampleError(f"draw {counts['drawn']} ({key}, sample {k}): {distill.THINK_TAG} in content; "
                                        f"{counts['dropped']['think_tag']} such draw(s) of {counts['drawn']} drawn. A "
                                        "sampling that drops draws does not finish (the dropped set would bias the "
                                        "pairs); DPO samples are drawn thinking off -- D-19(ii) (2026-12-28) puts thinking "
                                        "on only for evaluating the reasoning-distilled tier-1 model, letter read by "
                                        "tier1_llm.parse_letter after </think>, reported as its own condition")
                if row is not None:
                    row.update(source_adapter_sha256=adapter_hash, seed=cfg.seed)
                    rows.append(row)

        done, stopped_by = run_steps(one, budget, len(units))
        counts["written"] = len(rows)
        if lg is not None:
            RO.verify_labelgen(lg, record["registries"])  # the gate used is the one recorded
        if done == 0 or not rows:
            # like loop.run's NoStepsError: a sampling with nothing drawn is failed (hours charged), never finished
            raise D.SampleError(f"the sampling drew {done} of {len(units)} items and wrote {len(rows)} samples "
                                f"(stopped by {stopped_by}); it is failed, not finished")
        body = "".join(json.dumps(r, sort_keys=True, ensure_ascii=False) + "\n" for r in rows).encode("utf-8")
        tmp = out.with_name(out.name + ".tmp")
        tmp.write_bytes(body)
        try:
            os.link(tmp, out)  # never overwrites, even racing
        finally:
            tmp.unlink()
        record.update(status="finished", samples_sha256=hashlib.sha256(body).hexdigest(),
                      source_adapter_sha256=adapter_hash)
    finally:
        budget.charge()
        record.update(ended_at=_now_iso(), gpu_hours=budget.elapsed_gpu_hours, wall_time_seconds=budget.wall_seconds,
                      run_cap_gpu_hours=budget.run_cap_gpu_hours, overran=budget.overran, items=len(units),
                      items_done=done, stopped_by=stopped_by, counts=counts)
        if record["status"] == "finished":
            D.write_sampling_record(out, record)
            D.end_sampling(cfg, warm.adapter_sha256, attempt, "finished", budget.elapsed_gpu_hours, out,
                           record["samples_sha256"])
        else:
            D.end_sampling(cfg, warm.adapter_sha256, attempt, "failed", budget.elapsed_gpu_hours)
    return record


def _tier1_row(policy, tokenizer, rec, question, k, seed, counts) -> Optional[dict]:
    turn = RO.tier1_turn(policy, tokenizer, rec, question, seed)
    text = turn.text
    if distill.THINK_TAG in text:
        counts["dropped"]["think_tag"] += 1
        return None
    return {"item_id": rec["id"], "tier": 1, "question": question, "sample": k, "completion": text,
            "first_token": turn.first_token, "gate_passed": None,
            "outcome": RO.tier1_outcome(rec, question, text, turn.first_token)}


def _tier2_row(policy, tokenizer, prompt, k, seed, labelgen, snapshots, gate, cfg, counts) -> Optional[dict]:
    ep = RO.run_tier2(policy, tokenizer, prompt, labelgen, seed)
    if any(distill.THINK_TAG in (m.get("content") or "") for m in ep.messages):
        counts["dropped"]["think_tag"] += 1
        return None
    passed, outcome = RO.score_tier2(ep.prediction(cfg.student_pin.repo, cfg.seed), prompt.rec, gate, snapshots)
    return {"item_id": prompt.item_id, "tier": 2, "sample": k, "messages": list(ep.messages),
            "tools": list(prompt.tools), "gate_passed": passed, "outcome": outcome}


def main(argv=None, **inject) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", required=True, help="the DPO arm's config; preference_samples is written")
    ap.add_argument("--samples-per-prompt", type=int, default=SAMPLES_PER_PROMPT)
    ap.add_argument("--temperature", type=float, default=TEMPERATURE)
    ap.add_argument("--max-new-tokens", type=int, help="per turn (default: 16 at tier 1, 1024 at tier 2)")
    ap.add_argument("--labelgen", help="tier 2: labelgen built at STUDY.lock's di_agent_commit (tools + gate)")
    ap.add_argument("--snapshots", help="tier 2: the snapshots directory of the train tasks")
    ap.add_argument("--explain-prompt", help="tier 2 with Explain tasks: the filled explain-v2 prompt")
    ap.add_argument("--record-lost-attempt", metavar="ATTEMPT",
                    help="record the GPU-hours of a sampling attempt that started and never ended (a crash), then exit")
    ap.add_argument("--gpu-hours", type=float, help="with --record-lost-attempt: the hours that attempt spent")
    a = ap.parse_args(argv)
    if a.record_lost_attempt:
        if a.gpu_hours is None:
            ap.error("--record-lost-attempt needs --gpu-hours")
        cfg = load_config(a.config, sampling=not Path(json.loads(Path(a.config).read_text())
                                                      .get("preference_samples") or "").exists())
        # bookkeeping, not model work: the class check uses the config's device without requiring it here
        warm = L.check_warm_start(cfg, device=cfg.device if cfg.device != "auto" else None)
        D.record_lost_attempt(cfg, warm.adapter_sha256, a.record_lost_attempt, a.gpu_hours)
        print(f"recorded attempt {a.record_lost_attempt}: failed, {a.gpu_hours} GPU-h charged to the DPO arm")
        return 0
    cfg = load_config(a.config, sampling=True)
    if a.explain_prompt:
        check_input_path(a.explain_prompt, "the explain prompt")
    explain = Path(a.explain_prompt).read_text(encoding="utf-8") if a.explain_prompt else None
    rec = draw(cfg, samples_per_prompt=a.samples_per_prompt, temperature=a.temperature,
               max_new_tokens=a.max_new_tokens, labelgen=a.labelgen, snapshots=a.snapshots, explain_prompt=explain,
               **inject)
    print(f"{rec['counts']['written']} of {rec['counts']['drawn']} draws written ({rec['items_done']} of "
          f"{rec['items']} items, stopped by {rec['stopped_by']}); {rec['gpu_hours']:.4f} GPU-h, charged to the DPO "
          f"arm; {cfg.preference_samples}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
