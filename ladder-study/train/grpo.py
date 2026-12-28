"""Task 1.8: GRPO from the Task 1.5 gold-label SFT checkpoint of the same seed, tiers 1 and 2.

    python ladder-study/train/grpo.py --config <config.json> --out <run dir> \
        --labelgen <labelgen binary> --snapshots <snapshots dir> \
        [--explain-prompt <explain-v2 filled .md>] [--run-id ID] [--dump-dir <dir>]      # tier 2
    python ladder-study/train/grpo.py --config <config.json> --out <run dir> \
        [--run-id ID] [--dump-dir <dir>]                                                  # tier 1

Plan, Task 1.8: "GRPO from the Task 1.5 gold-label SFT checkpoint of the same seed,
pre-registered reward, within the reduced cap; 5 seeds. Every 50 steps: dump 20 samples
to results/stage1/rl_samples/." RL reward (Stage 1 design): gate fail → −1; gate pass →
+1 correct, −1 wrong, −0.3 defer; a critic LLM is never part of the reward; the gate is
frozen at the pinned release. The reward is ``train/reward.py`` and nothing else:
``rl_reward`` at tier 2, ``rl_reward_tier1`` at tier 1.

**Tier 1** follows decision D-18 (2026-12-28): "tier 1 uses the frozen +1/−1/−0.3 reward
with the gate step read as 'a parseable decision letter' (unparseable → −1); stated as the
reading of the frozen reward, not a change." A prompt is one decider question of a train
record (``rollout.tier1_units``: the action question, and for an undirected candidate the
orientation question, tier-0-settled records skipped -- as ``sft.build`` forms them, the
prompt ``sft.decide_messages``); a completion is one generated turn
(``rollout.tier1_turn``: thinking off, at most ``max_new_tokens`` ≤ 16 new tokens,
``config.TIER1_MAX_NEW_TOKENS``); its reward ``rl_reward_tier1`` (no readable letter → −1;
else +1 gold, −0.3 the action question's defer, −1 any other letter). There is no labelgen
gate or tool server at tier 1: ``--labelgen``, ``--snapshots`` and ``--explain-prompt`` are
refused there (a run must not record a gate it never used). Everything else -- warm start,
budget, advantage, reference, loss, dumps, log, manifest -- is the tier-2 procedure below,
with one turn per completion.

The config names the SFT run (``warm_start_adapter``, verified by
``loop.check_warm_start``) and its GPU-hours (``warm_start_gpu_hours``); the run's cap is
cap − warm start (``loop.run``). The policy continues from that adapter (trainable). One
step, all inside the budget clock (``loop.run`` → ``budget.run_steps``):

1. ``cfg.batch`` prompts (train records, seeded epochs, ``loop.batch_order``), and for each
   ``grpo_group_size`` (G) completions (tier 1: one decider turn each, above): tier-2
   episodes against one ``labelgen tools`` process each (``rollout.run_tier2``), sampled at
   ``grpo_temperature``, at most ``max_new_tokens`` per turn, every draw seeded from (seed,
   step, prompt, completion, turn);
2. each episode's reward ``rl_reward(prediction, record, gate, snapshots)`` (the pinned
   ``labelgen gate``, redacted, transcript required); tier 1: ``rl_reward_tier1``;
3. group-relative advantages: (reward − group mean) / (group std + ``ADV_EPS``), std the
   population std of the group; a group whose rewards are all equal gets advantage 0 for
   every completion (exactly 0, not 0/eps);
4. the reference's log-probabilities of every generated token: the frozen SFT adapter
   (the weights as loaded, kept aside and swapped in for this pass, ``reference``);
5. one AdamW update on the loss (log-probabilities, policy and reference, at the sampling
   temperature: logits / ``grpo_temperature``), the mean over completions of the mean over the
   completion's generated tokens of ``−A · π/π_old + β · KL`` with ``π/π_old`` = 1 in value
   (one update per batch of rollouts, so the PPO clip is inactive and omitted) and the k3
   estimator ``KL = exp(ρ − π) − (ρ − π) − 1`` of DeepSeekMath's GRPO (``β`` =
   ``grpo_kl_coef``). Tokens are only the policy's own generated tokens: system, user, tool
   messages and the template's turn headers are context, never trained on.

Every ``sample_dump_every`` steps (50), ``sample_dump_n`` (20) completions go to
``<dump dir>/rl_samples/<run id>/step_<N>.jsonl`` via ``samples.SampleDumper`` (prompt id,
the episode after the prompt, reward -- no gate violation ever exists here to dump).
``grpo_log.jsonl`` in the run directory has each step's mean reward and its zero-variance
group count. Tier 2 only: the gate must be the pinned release: ``build`` refuses a ``--labelgen`` that is
not a clean build of STUDY.lock's ``di_agent_commit`` before any model work (tests opt out
with an injected ``allow_unpinned_gate``, recorded as ``gate_pinned: false``), and every
step ends by re-hashing the binary and re-reading its tool schemas (a change fails the
run). ``--snapshots`` and ``--explain-prompt`` pass the held-out path refusal of
``config.check_input_path``. The manifest records the config (G, temperature, KL coefficient, max new
tokens), and under ``data`` the labelgen path, sha256 and build revision, the registries
and their tools, the snapshots directory and the reward; at tier 1 ``data`` names the D-18
reading as the reward and counts the prompts by question, with no gate fields.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional, Sequence

import rollout as RO  # noqa: E402  (puts train/, pilot/ and eval/ on sys.path)
import distill  # noqa: E402
import gate as G  # noqa: E402
import loop as L  # noqa: E402
import reward as RW  # noqa: E402
import samples as S  # noqa: E402
import sft  # noqa: E402
from config import ConfigError, TrainConfig, check_input_path, load_config  # noqa: E402

ADV_EPS = 1e-4  # not fixed by the plan: the std guard of TRL's GRPO
GRPO_LOG = "grpo_log.jsonl"
REWARD = "train/reward.py::rl_reward (gate fail -1; pass: +1 correct, -1 wrong, -0.3 undecided; Explain +1/-1)"
REWARD_TIER1 = ("D-18 tier-1 reading: train/reward.py::rl_reward_tier1 (no decision letter in the first generated "
                "token as tier1_llm.letter_probs reads it -1; readable: +1 correct, -1 wrong, -0.3 the action question's defer)")
ADVANTAGE = f"(r - group mean) / (group population std + {ADV_EPS}); equal rewards -> 0"
LOSS = "mean over completions of mean over generated tokens of -A*ratio + kl_coef*k3 KL; one update per batch of " \
       "rollouts (no clip)"
REFERENCE = "the frozen warm start (SFT adapter as loaded), swapped in for each reference pass"


@dataclass(frozen=True)
class Tier1Prompt:
    """One decider question of one tier-1 train record."""
    rec: dict
    question: str

    @property
    def item_id(self) -> str:
        return f"{self.rec['id']}#{self.question}"


def build_tier1(cfg: TrainConfig, read_hashes: dict | None = None) -> tuple[list, dict]:
    """(tier-1 prompts, data report); raises before any model work."""
    hashes = {} if read_hashes is None else read_hashes
    recs = sft.read_records(cfg, hashes)
    warm = L.check_warm_start(cfg, hashes)
    prompts = [Tier1Prompt(rec, q) for rec, q in RO.tier1_units(recs)]
    if not prompts:
        raise ValueError("no tier-1 training prompts (every record settled by tier 0?)")
    rep = {"prompts": len(prompts), "by_question": dict(Counter(p.question for p in prompts)),
           "records": len({p.rec["id"] for p in prompts}), "reward": REWARD_TIER1, "decision": RW.D18,
           "advantage": ADVANTAGE, "loss": LOSS, "reference": REFERENCE,
           "generation": "pure temperature sampling, thinking off, one decider turn, seeded per (seed, step, prompt, "
                         "completion)",
           "warm_start_adapter_sha256": warm.adapter_sha256}
    return prompts, rep


def build(cfg: TrainConfig, explain_prompt: Optional[str], labelgen: Optional[str], snapshots: Optional[str],
          read_hashes: dict | None = None, allow_unpinned_gate: bool = False) -> tuple[list, dict]:
    """(prompts, data report); raises before any model work. Tier 1: ``build_tier1`` (no
    gate; labelgen, snapshots and the explain prompt must be None). Tier 2: the gate must
    be the pinned release (``rollout.require_pinned``); ``allow_unpinned_gate`` is for
    tests only."""
    if cfg.technique != "grpo":
        raise ConfigError(f"grpo.py runs grpo configs, not {cfg.technique}")
    if cfg.tier == 1:
        given = [n for n, v in (("labelgen", labelgen), ("snapshots", snapshots), ("explain prompt", explain_prompt))
                 if v is not None]
        if given:
            raise ConfigError(f"tier-1 GRPO has no gate, tool server or Explain task (D-18); {given} not used")
        return build_tier1(cfg, read_hashes)
    if not labelgen or not snapshots:
        raise ConfigError("tier-2 GRPO needs --labelgen (the pinned gate and tool server) and --snapshots")
    check_input_path(snapshots, "the snapshots directory", is_dir=True)
    hashes = {} if read_hashes is None else read_hashes
    recs = sft.read_records(cfg, hashes)
    warm = L.check_warm_start(cfg, hashes)
    lg = RO.labelgen_info(labelgen)
    gate_pinned = RO.require_pinned(lg, allow_unpinned_gate)
    prompts = [RO.tier2_prompt(r, explain_prompt, labelgen, snapshots) for r in recs]
    if not prompts:
        raise ValueError("no tier-2 training prompts")
    regs = sorted({p.registry for p in prompts})
    rep = {"prompts": len(prompts), "by_task": dict(Counter(p.rec.get("task", "review") for p in prompts)),
           "registries": {r: sorted(t["function"]["name"] for t in RO.offered_tools(labelgen, r)) for r in regs},
           "labelgen": lg, "gate_pinned": gate_pinned, "snapshots": str(Path(snapshots).resolve()),
           "reward": REWARD, "advantage": ADVANTAGE, "loss": LOSS, "reference": REFERENCE,
           "generation": "pure temperature sampling, thinking off, seeded per (seed, step, prompt, completion, turn)",
           "warm_start_adapter_sha256": warm.adapter_sha256}
    return prompts, rep


# --- the objective ------------------------------------------------------------------------

def group_advantages(rewards: Sequence[float], eps: float = ADV_EPS) -> list[float]:
    """(r − mean) / (population std + eps); all-equal rewards → exactly 0 each."""
    rs = [float(r) for r in rewards]
    if not rs:
        raise ValueError("an empty group")
    if max(rs) == min(rs):
        return [0.0] * len(rs)
    mean = sum(rs) / len(rs)
    std = math.sqrt(sum((r - mean) ** 2 for r in rs) / len(rs))
    return [(r - mean) / (std + eps) for r in rs]


def turn_logprobs(model, turn: RO.Turn, temperature: float = 1.0):
    """log p(token) of each generated token of one turn, given its context, under the
    sampling distribution (logits / temperature), so the update is on-policy for any T."""
    torch = L.torch
    device = next(model.parameters()).device
    ids = torch.tensor([list(turn.context_ids) + list(turn.gen_ids)], device=device)
    n = len(turn.context_ids)
    logits = model(input_ids=ids).logits[0, n - 1:-1].float() / temperature
    gen = ids[0, n:]
    return torch.log_softmax(logits, dim=-1).gather(-1, gen.unsqueeze(-1)).squeeze(-1)


def episode_logprobs(model, turns: Sequence[RO.Turn], temperature: float = 1.0):
    return L.torch.cat([turn_logprobs(model, t, temperature) for t in turns])


def completion_loss(lp, ref_lp, advantage: float, kl_coef: float):
    """GRPO's per-completion loss, the mean over its tokens (module docstring)."""
    torch = L.torch
    ratio = torch.exp(lp - lp.detach())
    d = ref_lp - lp
    kl = torch.exp(d) - d - 1
    return (-advantage * ratio + kl_coef * kl).mean()


def trainable_state(model) -> dict:
    return {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}


@contextlib.contextmanager
def reference(model, state: dict):
    """The model with ``state`` (the SFT adapter's weights) in its trainable parameters,
    restored on exit; no gradient."""
    torch = L.torch
    params = dict(model.named_parameters())
    saved = {n: params[n].detach().clone() for n in state}
    try:
        with torch.no_grad():
            for n, v in state.items():
                params[n].copy_(v)
            yield model
    finally:
        with torch.no_grad():
            for n, v in saved.items():
                params[n].copy_(v)


@dataclass
class Env:
    labelgen: Optional[str]  # tier 1: None (no gate, no tool server)
    snapshots: Optional[str]
    gate: Optional[Callable]
    dumper: S.SampleDumper
    log_path: Path
    model_id: str
    labelgen_info: Optional[dict] = None
    registries: tuple = ()


def draw(policy, tokenizer, p, cfg: TrainConfig, env: Env, seed: int) -> tuple[tuple, str, float]:
    """One completion of prompt ``p``: (its turns, its text after the prompt, its reward)."""
    if cfg.tier == 1:
        turn = RO.tier1_turn(policy, tokenizer, p.rec, p.question, seed)
        r = RW.rl_reward_tier1({"item_id": p.item_id, "question": p.question, "completion": turn.text,
                                "first_token": turn.first_token}, p.rec)
        return (turn,), turn.text, r
    e = RO.run_tier2(policy, tokenizer, p, env.labelgen, seed)
    return tuple(e.turns), e.completion_text(), RW.rl_reward(e.prediction(env.model_id, cfg.seed), p.rec, env.gate,
                                                            env.snapshots)


def grpo_step(model, tokenizer, prompts: Sequence, cfg: TrainConfig, env: Env) -> Callable[[int], float]:
    """``make_step`` for ``loop.run`` (module docstring)."""
    L.require_torch()
    torch = L.torch
    ref_state = trainable_state(model)  # the policy as loaded is the warm start
    if not ref_state:
        raise ValueError("the policy has no trainable parameters")
    policy = RO.HfPolicy(model, tokenizer, cfg.grpo_temperature, cfg.max_new_tokens)
    order = L.batch_order(len(prompts), cfg.batch, cfg.seed)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=cfg.lr)
    G_ = cfg.grpo_group_size
    T = cfg.grpo_temperature

    def step(n: int) -> float:
        idx = next(order)
        eps, rewards, advs, dumps = [], [], [], []
        zero_groups = 0
        for j, i in enumerate(idx):
            p = prompts[i]
            group = [draw(policy, tokenizer, p, cfg, env, RO.derive_seed(cfg.seed, "grpo", n, j, g)) for g in range(G_)]
            rs = [r for _, _, r in group]
            a = group_advantages(rs)
            zero_groups += all(x == 0.0 for x in a)
            eps += [turns for turns, _, _ in group]
            rewards += rs
            advs += a
            dumps += [S.RlSample(p.item_id, text, r) for _, text, r in group]
        with reference(model, ref_state):
            model.eval()
            ref = [episode_logprobs(model, turns, T).detach() for turns in eps]
        model.train()
        total = 0.0
        for turns, a, r_lp in zip(eps, advs, ref):
            loss = completion_loss(episode_logprobs(model, turns, T), r_lp, a, cfg.grpo_kl_coef) / len(eps)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"step {n}: non-finite loss {loss.item()}")
            loss.backward()
            total += float(loss.detach())
        opt.step()
        opt.zero_grad(set_to_none=True)
        if env.labelgen_info is not None:
            RO.verify_labelgen(env.labelgen_info, env.registries)  # the gate used is the one recorded, or the run fails
        env.dumper.maybe_dump(n, dumps)
        with open(env.log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps({"step": n, "reward_mean": sum(rewards) / len(rewards), "groups": len(idx),
                                "zero_variance_groups": zero_groups, "completions": len(eps)}) + "\n")
        return total

    return step


def main(argv=None, **inject) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--labelgen", help="tier 2: labelgen built at STUDY.lock's di_agent_commit (tools + gate)")
    ap.add_argument("--snapshots", help="tier 2: the snapshots directory of the tier-2 train tasks")
    ap.add_argument("--explain-prompt", help="the filled explain-v2 prompt (tier 2 with Explain tasks)")
    ap.add_argument("--run-id")
    ap.add_argument("--dump-dir", help="where rl_samples/ goes (default: --out); plan: results/stage1/")
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    if cfg.tier == 1:
        return _main_tier1(cfg, a, inject)
    if not a.labelgen or not a.snapshots:
        raise ConfigError("tier-2 GRPO needs --labelgen (the pinned gate and tool server) and --snapshots")
    if a.explain_prompt:
        check_input_path(a.explain_prompt, "the explain prompt")
    explain = Path(a.explain_prompt).read_text(encoding="utf-8") if a.explain_prompt else None
    hashes: dict = {}
    # resolved once: the tool server, the schemas and the gate all run this file, the one hashed and verified
    a.labelgen = os.path.realpath(a.labelgen)
    prompts, rep = build(cfg, explain, a.labelgen, a.snapshots, read_hashes=hashes,
                         allow_unpinned_gate=inject.pop("allow_unpinned_gate", False))  # tests only
    run_id = a.run_id or L.default_run_id(cfg)
    gate = inject.pop("gate", None) or G.LabelgenGate(a.labelgen)  # tests may inject a FakeGate
    env = Env(a.labelgen, a.snapshots, gate,
              S.SampleDumper(a.dump_dir or a.out, run_id, cfg.seed, cfg.sample_dump_every, cfg.sample_dump_n),
              Path(a.out) / GRPO_LOG, cfg.student_pin.repo, rep["labelgen"], tuple(rep["registries"]))
    wrap = inject.pop("wrap_step", None)  # tests wrap grpo_step

    def make_step(model, tok, data, c):
        step = grpo_step(model, tok, data, c, env)
        return wrap(step) if wrap else step

    res = L.run(cfg, a.out, prompts, make_step=make_step, run_id=run_id, prompt_text=distill.prompt_text(cfg, explain),
                data_report=rep, read_hashes=hashes, **inject)
    print(f"{len(prompts)} prompts; {res.steps} steps, stopped by {res.stopped_by}; manifest {res.manifest_path}")
    return 0


def _main_tier1(cfg: TrainConfig, a, inject: dict) -> int:
    hashes: dict = {}
    prompts, rep = build(cfg, a.explain_prompt, a.labelgen, a.snapshots, read_hashes=hashes)
    for k in ("allow_unpinned_gate", "gate"):
        if inject.pop(k, None):
            raise ConfigError(f"tier-1 GRPO has no gate; {k} does not apply")
    run_id = a.run_id or L.default_run_id(cfg)
    env = Env(None, None, None,
              S.SampleDumper(a.dump_dir or a.out, run_id, cfg.seed, cfg.sample_dump_every, cfg.sample_dump_n),
              Path(a.out) / GRPO_LOG, cfg.student_pin.repo)
    wrap = inject.pop("wrap_step", None)

    def make_step(model, tok, data, c):
        step = grpo_step(model, tok, data, c, env)
        return wrap(step) if wrap else step

    res = L.run(cfg, a.out, prompts, make_step=make_step, run_id=run_id, prompt_text=distill.prompt_text(cfg, None),
                data_report=rep, read_hashes=hashes, **inject)
    print(f"{len(prompts)} prompts; {res.steps} steps, stopped by {res.stopped_by}; manifest {res.manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
