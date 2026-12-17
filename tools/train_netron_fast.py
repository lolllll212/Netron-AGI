#!/usr/bin/env python3
"""Train and quantize Netron-Fast-0.8B on a single CUDA GPU.

Pipeline:
1. Rank-32 LoRA SFT on ``Qwen/Qwen3.5-0.8B`` or ``Qwen/Qwen3-0.6B`` with
   assistant-only loss masking.
2. Merge the SFT adapter, save ``sft_merged``, then train a fresh LoRA adapter
   with one epoch of turn-level DPO (``lr=5e-6``, ``beta=0.1``) against a frozen
   copy of the SFT model.
3. Merge the DPO adapter, export GGUF via llama.cpp, and quantize to ``Q8_0``
   (primary local target) and ``Q4_K_M``.

Validation loss is scored strictly over the assistant response tokens
(``root_cause`` + tool-call JSON, excluding the prompt and the trailing EOS
token).  Both nats/token and bits-per-byte are reported so a tokenizer change
between Qwen3.5-0.8B and Qwen3-0.6B cannot skew the comparison.

The module imports without torch/transformers/peft installed.  Those packages
are imported lazily inside :func:`train`; pure helpers are unit-tested without
the GPU stack.

Example::

    python tools/train_netron_fast.py \
        --sft tmp-live/harvest/sft.jsonl \
        --dpo tmp-live/harvest/dpo.jsonl \
        --output-dir tmp-live/train-netron-fast \
        --llama-cpp-dir /opt/llama.cpp
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import shutil
import subprocess
import sys
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

TRAINER_SCHEMA = 1
DEFAULT_MODEL = "Qwen/Qwen3.5-0.8B"
DEFAULT_TARGET_MODULES = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)
DEFAULT_SFT_TARGET = (1000, 2500)
DEFAULT_DPO_TARGET = (500, 1000)
MAX_VALIDATION_NATS = 0.80
IGNORE_INDEX = -100


@dataclass(frozen=True, slots=True)
class TrainingConfig:
    model: str = DEFAULT_MODEL
    sft_epochs: float = 2.0
    sft_lr: float = 1e-4
    sft_batch_size: int = 1
    grad_accum: int = 8
    max_seq_len: int = 4096
    validation_fraction: float = 0.1
    lora_r: int = 32
    lora_alpha: int = 64
    lora_dropout: float = 0.05
    dpo_epochs: float = 1.0
    dpo_lr: float = 5e-6
    dpo_beta: float = 0.1
    seed: int = 0
    dtype: str = "bfloat16"
    device: str = "cuda"
    gradient_checkpointing: bool = True
    log_every: int = 10
    max_sft_steps: int | None = None
    max_dpo_steps: int | None = None


def _require_mapping(value: Any, label: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{label} must be a JSON object")
    return value


def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    """Load non-empty JSONL rows, failing closed on malformed data."""

    source = Path(path)
    if not source.is_file():
        raise ValueError(f"JSONL file not found: {source}")
    records: list[dict[str, Any]] = []
    for line_number, line in enumerate(source.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            value = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{source}:{line_number} is not valid JSON: {exc}") from exc
        if not isinstance(value, dict):
            raise ValueError(f"{source}:{line_number} must be a JSON object")
        records.append(value)
    return records


def canonical_action_json(action: Mapping[str, Any]) -> str:
    """Serialize an action exactly as the solver's canonical JSON policy does."""

    if not isinstance(action, Mapping):
        raise ValueError("action must be a JSON object")
    return json.dumps(action, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _validate_action_shape(action: Any, label: str) -> dict[str, Any]:
    action = dict(_require_mapping(action, label))
    if not isinstance(action.get("root_cause"), str):
        raise ValueError(f"{label}.root_cause must be text")
    if not isinstance(action.get("actions"), list):
        raise ValueError(f"{label}.actions must be a list")
    if not isinstance(action.get("done"), bool):
        raise ValueError(f"{label}.done must be a boolean")
    return action


def load_sft_records(path: str | Path) -> list[dict[str, Any]]:
    """Load and canonicalize SFT rows: prompt messages plus one assistant action."""

    records: list[dict[str, Any]] = []
    for index, raw in enumerate(load_jsonl(path)):
        messages = raw.get("messages")
        if not isinstance(messages, list) or len(messages) < 2:
            raise ValueError(f"SFT row {index} needs prompt + assistant messages")
        if not all(isinstance(message, Mapping) for message in messages):
            raise ValueError(f"SFT row {index} messages must be objects")
        if messages[-1].get("role") != "assistant":
            raise ValueError(f"SFT row {index} must end with an assistant turn")
        assistant = messages[-1].get("content")
        if not isinstance(assistant, str):
            raise ValueError(f"SFT row {index} assistant content must be text")
        try:
            action = json.loads(assistant)
        except json.JSONDecodeError as exc:
            raise ValueError(f"SFT row {index} assistant content is not JSON") from exc
        action = _validate_action_shape(action, f"SFT row {index} action")
        assistant_text = canonical_action_json(action)
        normalized_messages = [dict(message) for message in messages]
        normalized_messages[-1]["content"] = assistant_text
        record = dict(raw)
        record["messages"] = normalized_messages
        record["assistant_text"] = assistant_text
        records.append(record)
    return records


def load_dpo_records(path: str | Path) -> list[dict[str, Any]]:
    """Load exact-prefix turn-level DPO pairs with canonical action text."""

    records: list[dict[str, Any]] = []
    for index, raw in enumerate(load_jsonl(path)):
        messages = raw.get("prompt_messages")
        if not isinstance(messages, list) or not messages:
            raise ValueError(f"DPO row {index} needs prompt_messages")
        if not all(isinstance(message, Mapping) for message in messages):
            raise ValueError(f"DPO row {index} prompt_messages must be objects")
        chosen = _validate_action_shape(raw.get("chosen_action"), f"DPO row {index} chosen_action")
        rejected = _validate_action_shape(
            raw.get("rejected_action"),
            f"DPO row {index} rejected_action",
        )
        if chosen == rejected:
            raise ValueError(f"DPO row {index} chosen and rejected actions are identical")
        record = dict(raw)
        record["chosen_text"] = canonical_action_json(chosen)
        record["rejected_text"] = canonical_action_json(rejected)
        records.append(record)
    return records


def _token_ids(tokenizer: Any, text: str) -> list[int]:
    encoded = tokenizer(text, add_special_tokens=False)
    ids = encoded["input_ids"] if isinstance(encoded, Mapping) else encoded.input_ids
    if ids and isinstance(ids[0], (list, tuple)):
        if len(ids) != 1:
            raise ValueError("tokenizer returned multiple sequences for one string")
        ids = ids[0]
    return [int(item) for item in ids]


def _chat_prompt_text(tokenizer: Any, messages: Sequence[Mapping[str, Any]]) -> str:
    try:
        text = tokenizer.apply_chat_template(
            list(messages),
            tokenize=False,
            add_generation_prompt=True,
        )
    except (AttributeError, TypeError, ValueError) as exc:
        raise ValueError("tokenizer has no usable chat template") from exc
    if not isinstance(text, str) or not text:
        raise ValueError("chat template returned empty prompt text")
    return text


def assemble_example(
    prompt_ids: Sequence[int],
    assistant_ids: Sequence[int],
    *,
    max_seq_len: int | None = None,
    assistant_label_count: int | None = None,
    ignore_index: int = IGNORE_INDEX,
) -> dict[str, Any]:
    """Assemble prompt + assistant tokens with assistant-only labels.

    When the sequence is too long, only the left side of the prompt is dropped;
    the full assistant response is always kept.  ``assistant_label_count`` can
    exclude trailing tokens such as EOS from the loss without removing them from
    the model input.
    """

    prompt = [int(item) for item in prompt_ids]
    assistant = [int(item) for item in assistant_ids]
    if not assistant:
        raise ValueError("assistant response tokenized to nothing")
    label_count = len(assistant) if assistant_label_count is None else int(assistant_label_count)
    if not 0 <= label_count <= len(assistant):
        raise ValueError("assistant_label_count is out of range")
    if max_seq_len is not None:
        if max_seq_len < 1:
            raise ValueError("max_seq_len must be positive")
        if len(assistant) > max_seq_len:
            raise ValueError("assistant response alone exceeds max_seq_len")
        keep = max_seq_len - len(assistant)
        prompt = prompt[-keep:] if keep > 0 else []
    input_ids = [*prompt, *assistant]
    labels = [ignore_index] * len(prompt)
    labels.extend(assistant[:label_count])
    labels.extend([ignore_index] * (len(assistant) - label_count))
    return {
        "input_ids": input_ids,
        "labels": labels,
        "attention_mask": [1] * len(input_ids),
        "prompt_tokens": len(prompt),
        "assistant_tokens": len(assistant),
        "scored_assistant_tokens": label_count,
    }


def _assistant_ids(tokenizer: Any, assistant_text: str) -> list[int]:
    ids = _token_ids(tokenizer, assistant_text)
    eos_id = getattr(tokenizer, "eos_token_id", None)
    if isinstance(eos_id, int) and (not ids or ids[-1] != eos_id):
        ids.append(eos_id)
    return ids


def encode_sft_example(
    tokenizer: Any,
    messages: Sequence[Mapping[str, Any]],
    *,
    max_seq_len: int | None = None,
    assistant_text: str | None = None,
    score_eos: bool = True,
) -> dict[str, Any]:
    """Tokenize one SFT turn, masking every prompt token from the loss."""

    if not messages:
        raise ValueError("messages cannot be empty")
    if assistant_text is None:
        assistant_text = messages[-1].get("content")
    if not isinstance(assistant_text, str) or not assistant_text:
        raise ValueError("assistant_text must be non-empty text")
    prompt_text = _chat_prompt_text(tokenizer, messages[:-1])
    prompt_ids = _token_ids(tokenizer, prompt_text)
    assistant_ids = _assistant_ids(tokenizer, assistant_text)
    label_count = len(assistant_ids)
    eos_id = getattr(tokenizer, "eos_token_id", None)
    if not score_eos and assistant_ids and assistant_ids[-1] == eos_id:
        label_count -= 1
    example = assemble_example(
        prompt_ids,
        assistant_ids,
        max_seq_len=max_seq_len,
        assistant_label_count=label_count,
    )
    example.update(
        {
            "prompt_text": prompt_text,
            "assistant_text": assistant_text,
            "target_bytes": len(assistant_text.encode("utf-8")),
        }
    )
    return example


def encode_dpo_pair(
    tokenizer: Any,
    prompt_messages: Sequence[Mapping[str, Any]],
    chosen_action: Mapping[str, Any],
    rejected_action: Mapping[str, Any],
    *,
    max_seq_len: int | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Tokenize a chosen/rejected turn pair against the same prompt prefix."""

    if not prompt_messages:
        raise ValueError("prompt_messages cannot be empty")
    prompt_text = _chat_prompt_text(tokenizer, prompt_messages)
    prompt_ids = _token_ids(tokenizer, prompt_text)
    chosen_text = canonical_action_json(chosen_action)
    rejected_text = canonical_action_json(rejected_action)
    chosen = assemble_example(
        prompt_ids,
        _assistant_ids(tokenizer, chosen_text),
        max_seq_len=max_seq_len,
    )
    rejected = assemble_example(
        prompt_ids,
        _assistant_ids(tokenizer, rejected_text),
        max_seq_len=max_seq_len,
    )
    chosen["target_bytes"] = len(chosen_text.encode("utf-8"))
    rejected["target_bytes"] = len(rejected_text.encode("utf-8"))
    return chosen, rejected


def loss_metrics(total_nats: float, target_tokens: int, target_bytes: int) -> dict[str, Any]:
    """Convert summed assistant NLL into nats/token, PPL, and bits-per-byte."""

    if not math.isfinite(total_nats) or total_nats < 0:
        raise ValueError("total_nats must be finite and non-negative")
    if type(target_tokens) is not int or target_tokens < 1:
        raise ValueError("target_tokens must be a positive integer")
    if type(target_bytes) is not int or target_bytes < 1:
        raise ValueError("target_bytes must be a positive integer")
    nats_per_token = total_nats / target_tokens
    try:
        ppl = math.exp(nats_per_token)
    except OverflowError:
        ppl = math.inf
    log2 = math.log(2)
    return {
        "total_nats": total_nats,
        "target_tokens": target_tokens,
        "target_bytes": target_bytes,
        "nats_per_token": nats_per_token,
        "bits_per_token": nats_per_token / log2,
        "ppl": ppl,
        "bits_per_byte": total_nats / (log2 * target_bytes),
    }


def dpo_loss_from_logps(
    policy_chosen: float,
    policy_rejected: float,
    reference_chosen: float,
    reference_rejected: float,
    *,
    beta: float = 0.1,
) -> float:
    """Standard DPO loss for one pair, numerically stable in log space."""

    if not math.isfinite(beta) or beta <= 0:
        raise ValueError("beta must be finite and positive")
    margin = (policy_chosen - policy_rejected) - (reference_chosen - reference_rejected)
    z = -beta * margin
    return max(z, 0.0) + math.log1p(math.exp(-abs(z)))


def split_records(
    records: Sequence[dict[str, Any]],
    *,
    validation_fraction: float,
    seed: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Deterministically split records into train/validation lists."""

    if not 0 < validation_fraction < 1:
        raise ValueError("validation_fraction must be between 0 and 1")
    values = list(records)
    if len(values) < 2:
        return values, list(values)
    shuffled = list(values)
    random.Random(seed).shuffle(shuffled)
    validation_count = max(1, round(len(shuffled) * validation_fraction))
    return shuffled[validation_count:], shuffled[:validation_count]


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def _import_training_stack() -> dict[str, Any]:
    try:
        import torch
        import torch.nn.functional as functional
        from peft import LoraConfig, get_peft_model
        from transformers import (
            AutoModelForCausalLM,
            AutoTokenizer,
            get_cosine_schedule_with_warmup,
        )
    except ImportError as exc:  # pragma: no cover - exercised on the GPU host
        raise RuntimeError(
            "training requires torch, transformers, peft, and accelerate; "
            "install them in the cloud GPU environment"
        ) from exc
    return {
        "torch": torch,
        "F": functional,
        "LoraConfig": LoraConfig,
        "get_peft_model": get_peft_model,
        "AutoModelForCausalLM": AutoModelForCausalLM,
        "AutoTokenizer": AutoTokenizer,
        "get_cosine_schedule_with_warmup": get_cosine_schedule_with_warmup,
    }


def _torch_dtype(torch: Any, name: str) -> Any:
    mapping = {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }
    try:
        return mapping[name]
    except KeyError as exc:
        raise ValueError(f"unsupported dtype: {name!r}") from exc


def _resolve_device(torch: Any, requested: str, *, allow_cpu: bool) -> str:
    if requested == "auto":
        requested = "cuda" if torch.cuda.is_available() else "cpu"
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for Netron-Fast training (no GPU visible)")
    if requested == "cpu" and not allow_cpu:
        raise RuntimeError("refusing CPU training; pass --allow-cpu only for a smoke run")
    if requested not in {"cpu", "cuda"} and not requested.startswith("cuda:"):
        raise ValueError(f"unsupported device: {requested!r}")
    return requested


def _load_tokenizer(AutoTokenizer: Any, model_name: str) -> Any:
    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    return tokenizer


def _load_model(
    AutoModelForCausalLM: Any,
    torch: Any,
    model_name: str,
    *,
    dtype: str,
    device: str,
) -> Any:
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=_torch_dtype(torch, dtype),
        low_cpu_mem_usage=True,
    )
    model.to(device)
    model.config.use_cache = False
    return model


def _apply_lora(
    model: Any,
    *,
    LoraConfig: Any,
    get_peft_model: Any,
    config: TrainingConfig,
    target_modules: Sequence[str],
    gradient_checkpointing: bool,
) -> Any:
    lora_config = LoraConfig(
        r=config.lora_r,
        lora_alpha=config.lora_alpha,
        lora_dropout=config.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=list(target_modules),
    )
    model = get_peft_model(model, lora_config)
    if gradient_checkpointing:
        model.gradient_checkpointing_enable()
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()
    return model


def _collate_examples(
    torch: Any,
    examples: Sequence[Mapping[str, Any]],
    *,
    pad_token_id: int,
    device: str,
) -> dict[str, Any]:
    if not examples:
        raise ValueError("cannot collate an empty batch")
    width = max(len(example["input_ids"]) for example in examples)
    input_ids: list[list[int]] = []
    labels: list[list[int]] = []
    attention: list[list[int]] = []
    for example in examples:
        pad = width - len(example["input_ids"])
        input_ids.append([*example["input_ids"], *([pad_token_id] * pad)])
        labels.append([*example["labels"], *([IGNORE_INDEX] * pad)])
        attention.append([*example["attention_mask"], *([0] * pad)])
    return {
        "input_ids": torch.tensor(input_ids, dtype=torch.long, device=device),
        "labels": torch.tensor(labels, dtype=torch.long, device=device),
        "attention_mask": torch.tensor(attention, dtype=torch.long, device=device),
    }


def _assistant_loss(
    torch: Any,
    F: Any,
    model: Any,
    examples: Sequence[Mapping[str, Any]],
    *,
    pad_token_id: int,
    device: str,
    batch_size: int = 1,
) -> dict[str, Any]:
    total_nats = 0.0
    target_tokens = 0
    target_bytes = 0
    model.eval()
    with torch.no_grad():
        for start in range(0, len(examples), batch_size):
            batch_examples = examples[start : start + batch_size]
            batch = _collate_examples(
                torch,
                batch_examples,
                pad_token_id=pad_token_id,
                device=device,
            )
            outputs = model(**batch)
            logits = outputs.logits[:, :-1, :]
            labels = batch["labels"][:, 1:]
            losses = F.cross_entropy(
                logits.reshape(-1, logits.shape[-1]),
                labels.reshape(-1),
                ignore_index=IGNORE_INDEX,
                reduction="none",
            )
            mask = labels.reshape(-1) != IGNORE_INDEX
            total_nats += float(losses[mask].sum().item())
            target_tokens += int(mask.sum().item())
            target_bytes += sum(int(example["target_bytes"]) for example in batch_examples)
    return loss_metrics(total_nats, target_tokens, target_bytes)


def _sequence_logprobs(torch: Any, F: Any, model: Any, batch: Mapping[str, Any]) -> Any:
    outputs = model(
        input_ids=batch["input_ids"],
        attention_mask=batch["attention_mask"],
    )
    logits = outputs.logits[:, :-1, :]
    labels = batch["labels"][:, 1:]
    log_probs = F.log_softmax(logits, dim=-1)
    safe_labels = labels.clamp(min=0)
    gathered = log_probs.gather(-1, safe_labels.unsqueeze(-1)).squeeze(-1)
    return (gathered * (labels != IGNORE_INDEX)).sum(dim=-1)


def _batches(indices: Sequence[int], size: int) -> list[list[int]]:
    return [list(indices[start : start + size]) for start in range(0, len(indices), size)]


def _train_sft(
    model: Any,
    examples: Sequence[Mapping[str, Any]],
    tokenizer: Any,
    config: TrainingConfig,
    *,
    stack: Mapping[str, Any],
    device: str,
) -> dict[str, Any]:
    if not examples:
        raise ValueError("cannot train SFT on an empty dataset")
    torch = stack["torch"]
    optimizer = torch.optim.AdamW(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        lr=config.sft_lr,
        weight_decay=0.0,
    )
    batches_per_epoch = max(1, math.ceil(len(examples) / config.sft_batch_size))
    optimizer_steps = math.ceil(batches_per_epoch / config.grad_accum)
    total_steps = max(1, int(optimizer_steps * config.sft_epochs))
    if config.max_sft_steps is not None:
        total_steps = min(total_steps, config.max_sft_steps)
    warmup_steps = max(1, int(total_steps * 0.03))
    scheduler = stack["get_cosine_schedule_with_warmup"](
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps,
    )
    rng = random.Random(config.seed)
    model.train()
    step = 0
    micro = 0
    pending = 0
    total_loss = 0.0
    total_tokens = 0
    started = time.perf_counter()
    indices = list(range(len(examples)))

    def finish_step() -> None:
        nonlocal pending, step
        torch.nn.utils.clip_grad_norm_(
            [parameter for parameter in model.parameters() if parameter.requires_grad],
            1.0,
        )
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)
        pending = 0
        step += 1
        if config.log_every and step % config.log_every == 0:
            print(
                json.dumps(
                    {
                        "stage": "sft",
                        "step": step,
                        "total_steps": total_steps,
                        "loss": round(total_loss / max(1, total_tokens), 6),
                        "lr": scheduler.get_last_lr()[0],
                    }
                ),
                flush=True,
            )

    while step < total_steps:
        rng.shuffle(indices)
        for batch_indices in _batches(indices, config.sft_batch_size):
            if step >= total_steps:
                break
            batch_examples = [examples[index] for index in batch_indices]
            batch = _collate_examples(
                torch,
                batch_examples,
                pad_token_id=int(tokenizer.pad_token_id),
                device=device,
            )
            outputs = model(**batch)
            loss = outputs.loss
            (loss / config.grad_accum).backward()
            micro += 1
            pending += 1
            total_loss += float(loss.item()) * len(batch_examples)
            total_tokens += len(batch_examples)
            if pending >= config.grad_accum:
                finish_step()
        if pending and step < total_steps:
            finish_step()
    return {
        "steps": step,
        "micro_batches": micro,
        "mean_loss": total_loss / max(1, total_tokens),
        "elapsed_s": round(time.perf_counter() - started, 3),
    }


def _train_dpo(
    policy: Any,
    reference: Any,
    pairs: Sequence[tuple[Mapping[str, Any], Mapping[str, Any]]],
    tokenizer: Any,
    config: TrainingConfig,
    *,
    stack: Mapping[str, Any],
    device: str,
) -> dict[str, Any]:
    if not pairs:
        raise ValueError("cannot train DPO on an empty dataset")
    torch = stack["torch"]
    F = stack["F"]
    optimizer = torch.optim.AdamW(
        [parameter for parameter in policy.parameters() if parameter.requires_grad],
        lr=config.dpo_lr,
        weight_decay=0.0,
    )
    batches_per_epoch = max(1, len(pairs))
    optimizer_steps = math.ceil(batches_per_epoch / config.grad_accum)
    total_steps = max(1, int(optimizer_steps * config.dpo_epochs))
    if config.max_dpo_steps is not None:
        total_steps = min(total_steps, config.max_dpo_steps)
    warmup_steps = max(1, int(total_steps * 0.03))
    scheduler = stack["get_cosine_schedule_with_warmup"](
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps,
    )
    rng = random.Random(config.seed + 1)
    policy.train()
    reference.eval()
    reference.requires_grad_(False)
    step = 0
    micro = 0
    pending = 0
    total_loss = 0.0
    correct = 0
    total_pairs = 0
    started = time.perf_counter()
    indices = list(range(len(pairs)))

    def finish_step() -> None:
        nonlocal pending, step
        torch.nn.utils.clip_grad_norm_(
            [parameter for parameter in policy.parameters() if parameter.requires_grad],
            1.0,
        )
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)
        pending = 0
        step += 1
        if config.log_every and step % config.log_every == 0:
            print(
                json.dumps(
                    {
                        "stage": "dpo",
                        "step": step,
                        "total_steps": total_steps,
                        "loss": round(total_loss / max(1, total_pairs), 6),
                        "reward_accuracy": round(correct / max(1, total_pairs), 4),
                        "lr": scheduler.get_last_lr()[0],
                    }
                ),
                flush=True,
            )

    while step < total_steps:
        rng.shuffle(indices)
        for index in indices:
            if step >= total_steps:
                break
            chosen, rejected = pairs[index]
            batch = _collate_examples(
                torch,
                [chosen, rejected],
                pad_token_id=int(tokenizer.pad_token_id),
                device=device,
            )
            policy_logps = _sequence_logprobs(torch, F, policy, batch)
            with torch.no_grad():
                reference_logps = _sequence_logprobs(torch, F, reference, batch)
            policy_chosen, policy_rejected = policy_logps[0], policy_logps[1]
            reference_chosen, reference_rejected = reference_logps[0], reference_logps[1]
            margin = (policy_chosen - policy_rejected) - (reference_chosen - reference_rejected)
            loss = -F.logsigmoid(config.dpo_beta * margin).mean()
            (loss / config.grad_accum).backward()
            micro += 1
            pending += 1
            total_loss += float(loss.item())
            correct += int((margin > 0).item())
            total_pairs += 1
            if pending >= config.grad_accum:
                finish_step()
        if pending and step < total_steps:
            finish_step()
    return {
        "steps": step,
        "micro_batches": micro,
        "mean_loss": total_loss / max(1, total_pairs),
        "reward_accuracy": correct / max(1, total_pairs),
        "elapsed_s": round(time.perf_counter() - started, 3),
    }


def _save_merged(model: Any, tokenizer: Any, path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)
    merged = model.merge_and_unload() if hasattr(model, "merge_and_unload") else model
    merged.save_pretrained(path, safe_serialization=True)
    tokenizer.save_pretrained(path)


def _find_executable(directory: Path, name: str) -> Path | None:
    candidates = [
        directory / name,
        directory / f"{name}.exe",
        directory / "build" / "bin" / name,
        directory / "build" / "bin" / f"{name}.exe",
        directory / "build" / "bin" / "Release" / name,
        directory / "build" / "bin" / "Release" / f"{name}.exe",
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    found = shutil.which(name)
    return Path(found) if found else None


def _run_command(command: Sequence[str], *, cwd: Path | None = None) -> None:
    completed = subprocess.run(
        list(command),
        cwd=str(cwd) if cwd else None,
        capture_output=True,
        text=True,
        check=False,
    )
    if completed.returncode != 0:
        detail = (completed.stderr or completed.stdout or "")[-2000:]
        raise RuntimeError(f"command failed ({completed.returncode}): {' '.join(command)}\n{detail}")


def _export_gguf(
    merged_dir: Path,
    output_dir: Path,
    *,
    llama_cpp_dir: Path,
    quant_types: Sequence[str],
) -> dict[str, Any]:
    convert_script = llama_cpp_dir / "convert_hf_to_gguf.py"
    if not convert_script.is_file():
        raise ValueError(f"llama.cpp conversion script not found: {convert_script}")
    quantize = _find_executable(llama_cpp_dir, "llama-quantize")
    if quantize is None:
        raise ValueError(f"llama-quantize not found under {llama_cpp_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    f16_path = output_dir / "netron-fast-F16.gguf"
    _run_command(
        [
            sys.executable,
            str(convert_script),
            str(merged_dir),
            "--outfile",
            str(f16_path),
            "--outtype",
            "f16",
        ]
    )
    artifacts: dict[str, Any] = {
        "f16": str(f16_path),
        "f16_bytes": f16_path.stat().st_size,
        "quantize_binary": str(quantize),
        "quantized": {},
    }
    for quant_type in quant_types:
        target = output_dir / f"netron-fast-{quant_type}.gguf"
        _run_command(
            [
                str(quantize),
                str(f16_path),
                str(target),
                quant_type,
            ]
        )
        artifacts["quantized"][quant_type] = {
            "path": str(target),
            "bytes": target.stat().st_size,
        }
    return artifacts


def _dataset_targets(
    sft_count: int,
    dpo_count: int,
) -> dict[str, Any]:
    return {
        "sft": {
            "count": sft_count,
            "target": list(DEFAULT_SFT_TARGET),
            "met": DEFAULT_SFT_TARGET[0] <= sft_count <= DEFAULT_SFT_TARGET[1],
        },
        "dpo": {
            "count": dpo_count,
            "target": list(DEFAULT_DPO_TARGET),
            "met": DEFAULT_DPO_TARGET[0] <= dpo_count <= DEFAULT_DPO_TARGET[1],
        },
    }


def train(
    args: argparse.Namespace,
    *,
    stack: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Run SFT, DPO, merge, validation, and GGUF export."""

    config = TrainingConfig(
        model=args.model,
        sft_epochs=args.sft_epochs,
        sft_lr=args.sft_lr,
        sft_batch_size=args.sft_batch_size,
        grad_accum=args.grad_accum,
        max_seq_len=args.max_seq_len,
        validation_fraction=args.validation_fraction,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        dpo_epochs=args.dpo_epochs,
        dpo_lr=args.dpo_lr,
        dpo_beta=args.dpo_beta,
        seed=args.seed,
        dtype=args.dtype,
        device=args.device,
        gradient_checkpointing=not args.no_gradient_checkpointing,
        log_every=args.log_every,
        max_sft_steps=args.max_sft_steps,
        max_dpo_steps=args.max_dpo_steps,
    )
    if not 0 < config.validation_fraction < 1:
        raise ValueError("--validation-fraction must be between 0 and 1")
    if config.grad_accum < 1:
        raise ValueError("--grad-accum must be positive")
    if config.sft_batch_size < 1:
        raise ValueError("--sft-batch-size must be positive")
    if config.max_seq_len < 64:
        raise ValueError("--max-seq-len must be at least 64")
    if config.lora_r < 1:
        raise ValueError("--lora-r must be positive")
    if config.dpo_beta <= 0:
        raise ValueError("--dpo-beta must be positive")
    if config.dpo_lr != 5e-6:
        print(
            f"warning: DPO learning rate is {config.dpo_lr}, expected 5e-6",
            file=sys.stderr,
        )
    if config.dpo_beta != 0.1:
        print(f"warning: DPO beta is {config.dpo_beta}, expected 0.1", file=sys.stderr)

    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    validation_report_path = (
        Path(args.validation_report).resolve()
        if args.validation_report
        else output_dir / "validation_report.json"
    )
    training_summary_path = (
        Path(args.training_summary).resolve()
        if args.training_summary
        else output_dir / "training_summary.json"
    )

    if not args.skip_gguf:
        if not args.llama_cpp_dir:
            raise ValueError("--llama-cpp-dir (or LLAMA_CPP_DIR) is required unless --skip-gguf")
        llama_cpp_dir = Path(args.llama_cpp_dir).resolve()
        if not llama_cpp_dir.is_dir():
            raise ValueError(f"llama.cpp directory not found: {llama_cpp_dir}")
    else:
        llama_cpp_dir = None

    stack = stack or _import_training_stack()
    torch = stack["torch"]
    AutoModelForCausalLM = stack["AutoModelForCausalLM"]
    AutoTokenizer = stack["AutoTokenizer"]
    device = _resolve_device(torch, config.device, allow_cpu=args.allow_cpu)
    random.seed(config.seed)
    torch.manual_seed(config.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(config.seed)

    sft_records = load_sft_records(args.sft)
    dpo_records = load_dpo_records(args.dpo)
    if args.max_sft_examples is not None:
        sft_records = sft_records[: args.max_sft_examples]
    if args.max_dpo_examples is not None:
        dpo_records = dpo_records[: args.max_dpo_examples]
    if not sft_records:
        raise ValueError("SFT dataset is empty")
    if not dpo_records:
        raise ValueError("DPO dataset is empty")
    if args.validation_sft:
        validation_records = load_sft_records(args.validation_sft)
        training_records = sft_records
    else:
        training_records, validation_records = split_records(
            sft_records,
            validation_fraction=config.validation_fraction,
            seed=config.seed,
        )
    if not validation_records:
        validation_records = list(training_records)

    tokenizer = _load_tokenizer(AutoTokenizer, config.model)
    pad_token_id = int(tokenizer.pad_token_id)
    validation_examples = [
        encode_sft_example(
            tokenizer,
            record["messages"],
            max_seq_len=config.max_seq_len,
            assistant_text=record["assistant_text"],
            score_eos=False,
        )
        for record in validation_records
    ]
    training_examples = [
        encode_sft_example(
            tokenizer,
            record["messages"],
            max_seq_len=config.max_seq_len,
            assistant_text=record["assistant_text"],
        )
        for record in training_records
    ]
    dpo_pairs = [
        encode_dpo_pair(
            tokenizer,
            record["prompt_messages"],
            record["chosen_action"],
            record["rejected_action"],
            max_seq_len=config.max_seq_len,
        )
        for record in dpo_records
    ]

    summary: dict[str, Any] = {
        "schema": TRAINER_SCHEMA,
        "created_at": datetime.now(UTC).isoformat(),
        "model": config.model,
        "output_dir": str(output_dir),
        "device": device,
        "datasets": {
            "sft": str(Path(args.sft).resolve()),
            "sft_records": len(sft_records),
            "sft_train": len(training_records),
            "sft_validation": len(validation_records),
            "validation_sft": str(Path(args.validation_sft).resolve()) if args.validation_sft else None,
            "dpo": str(Path(args.dpo).resolve()),
            "dpo_pairs": len(dpo_records),
            "targets": _dataset_targets(len(sft_records), len(dpo_records)),
        },
        "config": {
            "sft_epochs": config.sft_epochs,
            "sft_lr": config.sft_lr,
            "sft_batch_size": config.sft_batch_size,
            "grad_accum": config.grad_accum,
            "max_seq_len": config.max_seq_len,
            "lora_r": config.lora_r,
            "lora_alpha": config.lora_alpha,
            "lora_dropout": config.lora_dropout,
            "dpo_epochs": config.dpo_epochs,
            "dpo_lr": config.dpo_lr,
            "dpo_beta": config.dpo_beta,
            "dtype": config.dtype,
            "seed": config.seed,
        },
        "warnings": [],
    }
    if not summary["datasets"]["targets"]["sft"]["met"]:
        summary["warnings"].append("SFT count is outside the 1,000-2,500 target")
    if not summary["datasets"]["targets"]["dpo"]["met"]:
        summary["warnings"].append("DPO count is outside the 500-1,000 target")

    timings: dict[str, float] = {}
    started = time.perf_counter()

    base_model = _load_model(
        AutoModelForCausalLM,
        torch,
        config.model,
        dtype=config.dtype,
        device=device,
    )
    timings["base_validation_start"] = round(time.perf_counter() - started, 3)
    base_metrics = _assistant_loss(
        torch,
        stack["F"],
        base_model,
        validation_examples,
        pad_token_id=pad_token_id,
        device=device,
    )
    print(json.dumps({"stage": "base_validation", **base_metrics}), flush=True)

    sft_model = _apply_lora(
        base_model,
        LoraConfig=stack["LoraConfig"],
        get_peft_model=stack["get_peft_model"],
        config=config,
        target_modules=args.target_modules,
        gradient_checkpointing=config.gradient_checkpointing,
    )
    sft_stats = _train_sft(
        sft_model,
        training_examples,
        tokenizer,
        config,
        stack=stack,
        device=device,
    )
    sft_metrics = _assistant_loss(
        torch,
        stack["F"],
        sft_model,
        validation_examples,
        pad_token_id=pad_token_id,
        device=device,
    )
    print(json.dumps({"stage": "sft_validation", **sft_metrics}), flush=True)
    sft_adapter_dir = output_dir / "sft_adapter"
    sft_model.save_pretrained(sft_adapter_dir)
    sft_merged_dir = output_dir / "sft_merged"
    _save_merged(sft_model, tokenizer, sft_merged_dir)
    del sft_model, base_model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    policy = _load_model(
        AutoModelForCausalLM,
        torch,
        str(sft_merged_dir),
        dtype=config.dtype,
        device=device,
    )
    reference = _load_model(
        AutoModelForCausalLM,
        torch,
        str(sft_merged_dir),
        dtype=config.dtype,
        device=device,
    )
    reference.eval()
    reference.requires_grad_(False)
    policy = _apply_lora(
        policy,
        LoraConfig=stack["LoraConfig"],
        get_peft_model=stack["get_peft_model"],
        config=config,
        target_modules=args.target_modules,
        gradient_checkpointing=config.gradient_checkpointing,
    )
    dpo_stats = _train_dpo(
        policy,
        reference,
        dpo_pairs,
        tokenizer,
        config,
        stack=stack,
        device=device,
    )
    dpo_adapter_dir = output_dir / "dpo_adapter"
    policy.save_pretrained(dpo_adapter_dir)
    final_merged_dir = output_dir / "final_merged"
    _save_merged(policy, tokenizer, final_merged_dir)
    del policy, reference
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    final_model = _load_model(
        AutoModelForCausalLM,
        torch,
        str(final_merged_dir),
        dtype=config.dtype,
        device=device,
    )
    final_metrics = _assistant_loss(
        torch,
        stack["F"],
        final_model,
        validation_examples,
        pad_token_id=pad_token_id,
        device=device,
    )
    print(json.dumps({"stage": "final_validation", **final_metrics}), flush=True)
    del final_model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    validation = {
        "base": base_metrics,
        "sft": sft_metrics,
        "final": final_metrics,
        "max_nats_per_token": MAX_VALIDATION_NATS,
        "final_gate_passed": final_metrics["nats_per_token"] <= MAX_VALIDATION_NATS,
        "validation_examples": len(validation_examples),
        "assistant_only": True,
        "score_eos": False,
    }
    _write_json(validation_report_path, {"schema": TRAINER_SCHEMA, "validation": validation})

    gguf: dict[str, Any]
    if args.skip_gguf:
        gguf = {"status": "skipped"}
    else:
        assert llama_cpp_dir is not None
        gguf = {
            "status": "running",
            "llama_cpp_dir": str(llama_cpp_dir),
            "artifacts": _export_gguf(
                final_merged_dir,
                Path(args.gguf_out_dir).resolve() if args.gguf_out_dir else output_dir / "gguf",
                llama_cpp_dir=llama_cpp_dir,
                quant_types=args.quant_types,
            ),
        }
        gguf["status"] = "ok"

    timings["total_s"] = round(time.perf_counter() - started, 3)
    summary.update(
        {
            "paths": {
                "sft_adapter": str(sft_adapter_dir),
                "sft_merged": str(sft_merged_dir),
                "dpo_adapter": str(dpo_adapter_dir),
                "final_merged": str(final_merged_dir),
                "validation_report": str(validation_report_path),
                "training_summary": str(training_summary_path),
            },
            "sft": sft_stats,
            "dpo": dpo_stats,
            "validation": validation,
            "gguf": gguf,
            "timings_s": timings,
        }
    )
    _write_json(training_summary_path, summary)
    return summary


def _split_csv(value: str) -> list[str]:
    items = [item.strip() for item in value.replace(" ", ",").split(",") if item.strip()]
    if not items:
        raise argparse.ArgumentTypeError("expected at least one value")
    return items


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--sft", required=True, help="SFT JSONL exported by the harvester")
    parser.add_argument("--dpo", required=True, help="turn-level DPO JSONL")
    parser.add_argument("--validation-sft", default=None, help="optional held-out SFT JSONL")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--sft-epochs", type=float, default=2.0)
    parser.add_argument("--sft-lr", type=float, default=1e-4)
    parser.add_argument("--sft-batch-size", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--max-seq-len", type=int, default=4096)
    parser.add_argument("--validation-fraction", type=float, default=0.1)
    parser.add_argument("--lora-r", type=int, default=32)
    parser.add_argument("--lora-alpha", type=int, default=64)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument(
        "--target-modules",
        type=_split_csv,
        default=list(DEFAULT_TARGET_MODULES),
        help="comma-separated LoRA projection names",
    )
    parser.add_argument("--dpo-epochs", type=float, default=1.0)
    parser.add_argument("--dpo-lr", type=float, default=5e-6)
    parser.add_argument("--dpo-beta", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--dtype", choices=("bfloat16", "float16", "float32"), default="bfloat16")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--allow-cpu", action="store_true")
    parser.add_argument("--no-gradient-checkpointing", action="store_true")
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--max-sft-steps", type=int, default=None)
    parser.add_argument("--max-dpo-steps", type=int, default=None)
    parser.add_argument("--max-sft-examples", type=int, default=None)
    parser.add_argument("--max-dpo-examples", type=int, default=None)
    parser.add_argument("--llama-cpp-dir", default=os.environ.get("LLAMA_CPP_DIR"))
    parser.add_argument("--gguf-out-dir", default=None)
    parser.add_argument(
        "--quant-types",
        type=_split_csv,
        default=["Q8_0", "Q4_K_M"],
        help="llama-quantize output types (default: Q8_0,Q4_K_M)",
    )
    parser.add_argument("--skip-gguf", action="store_true")
    parser.add_argument("--validation-report", default=None)
    parser.add_argument("--training-summary", default=None)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    for name in ("sft_epochs", "dpo_epochs", "sft_lr", "dpo_lr"):
        value = getattr(args, name)
        if not math.isfinite(value) or value <= 0:
            parser.error(f"--{name.replace('_', '-')} must be finite and positive")
    if args.max_sft_examples is not None and args.max_sft_examples < 1:
        parser.error("--max-sft-examples must be positive")
    if args.max_dpo_examples is not None and args.max_dpo_examples < 1:
        parser.error("--max-dpo-examples must be positive")
    if args.max_sft_steps is not None and args.max_sft_steps < 1:
        parser.error("--max-sft-steps must be positive")
    if args.max_dpo_steps is not None and args.max_dpo_steps < 1:
        parser.error("--max-dpo-steps must be positive")
    if args.log_every < 0:
        parser.error("--log-every must be non-negative")
    if args.device not in {"auto", "cpu", "cuda"} and not args.device.startswith("cuda:"):
        parser.error("--device must be auto, cpu, cuda, or cuda:N")
    try:
        summary = train(args)
    except (ValueError, OSError, RuntimeError) as exc:
        print(f"training failed: {exc}", file=sys.stderr)
        return 2
    compact = {
        "training_summary": summary["paths"]["training_summary"],
        "validation_report": summary["paths"]["validation_report"],
        "model": summary["model"],
        "datasets": summary["datasets"],
        "sft": summary["sft"],
        "dpo": summary["dpo"],
        "validation": summary["validation"],
        "gguf": summary["gguf"],
        "warnings": summary["warnings"],
    }
    print(json.dumps(compact, indent=2, sort_keys=True, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
