"""Test helper: a tiny random causal LM and an offline tokenizer, no download.

``TRAIN_STACK`` says whether torch, transformers, peft and tokenizers are installed
(they are in ``.venv-train``, not in the main ``.venv``); tests that need them skip
with ``SKIP_REASON`` otherwise. ``tiny(texts)`` returns ``(model, tokenizer)``: a
word-level tokenizer trained on ``texts`` with a Qwen3-like chat template (thinking
on/off, the final assistant turn rendered with a think block, tool schemas and tool calls), and a 2-layer ``Qwen3ForCausalLM`` with hidden
size 32 and random weights. Every chat element is whitespace-delimited, so the span
encoding in ``loop.encode`` tokenizes the same apart and whole.
"""

from __future__ import annotations

import importlib.util
import os

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

TRAIN_STACK = all(importlib.util.find_spec(m) is not None for m in ("torch", "transformers", "peft", "tokenizers"))
SKIP_REASON = ("torch/transformers/peft not installed in this interpreter; run these tests in ladder-study/.venv-train "
               "(pip install -r ladder-study/requirements-train.txt)")

SPECIALS = ["<unk>", "<pad>", "<|im_start|>", "<|im_end|>", "<think>", "</think>", "<tool_call>", "</tool_call>",
            "<tools>", "</tools>"]

# Like Qwen3's: an assistant turn after the last user message is rendered with a think
# block when it is the final message (empty without reasoning) or carries reasoning, and
# bare otherwise; turns before the last user message never show reasoning.
CHAT_TEMPLATE = (
    "{% set ns = namespace(last_user=-1) %}{% for m in messages %}{% if m.role == 'user' %}"
    "{% set ns.last_user = loop.index0 %}{% endif %}{% endfor %}"
    "{% if tools %}<tools> {% for t in tools %}{{ t.function.name }} {% endfor %}</tools> {% endif %}"
    "{% for m in messages %}<|im_start|> {{ m.role }} "
    "{% if m.role == 'assistant' and loop.index0 > ns.last_user and (loop.last or m.reasoning_content) %}"
    "<think> {% if m.reasoning_content %}{{ m.reasoning_content }} {% endif %}</think> {% endif %}"
    "{{ m.content }} "
    "{% if m.tool_calls %}{% for tc in m.tool_calls %}<tool_call> {{ tc.function.name }} {{ tc.function.arguments }} "
    "</tool_call> {% endfor %}{% endif %}<|im_end|> {% endfor %}"
    "{% if add_generation_prompt %}<|im_start|> assistant "
    "{% if enable_thinking is defined and not enable_thinking %}<think> </think> {% endif %}{% endif %}"
)


def tokenizer_for(texts):
    from tokenizers import Tokenizer, models, pre_tokenizers, trainers
    from transformers import PreTrainedTokenizerFast
    tok = Tokenizer(models.WordLevel(unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tok.train_from_iterator(list(texts) + ["user assistant system tool"],
                            trainers.WordLevelTrainer(special_tokens=SPECIALS, min_frequency=1))
    t = PreTrainedTokenizerFast(tokenizer_object=tok, unk_token="<unk>", pad_token="<pad>", eos_token="<|im_end|>")
    t.chat_template = CHAT_TEMPLATE
    return t


def corpus(conversations):
    """Every message text and tool name of the conversations (the tokenizer's vocabulary)."""
    import json
    out = []
    for c in conversations:
        for m in c.messages:
            out += [m.get("content") or "", m.get("reasoning_content") or ""]
            for tc in m.get("tool_calls") or []:
                out += [tc["function"]["name"], tc["function"]["arguments"]
                        if isinstance(tc["function"]["arguments"], str) else json.dumps(tc["function"]["arguments"])]
        for t in c.tools or ():
            out.append(t["function"]["name"])
    return out


def tiny(texts, seed: int = 0):
    import torch
    from transformers import Qwen3Config, Qwen3ForCausalLM
    tok = tokenizer_for(texts)
    torch.manual_seed(seed)
    cfg = Qwen3Config(vocab_size=len(tok), hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, head_dim=8, max_position_embeddings=2048,
                      pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id, bos_token_id=None,
                      tie_word_embeddings=False)
    return Qwen3ForCausalLM(cfg), tok
