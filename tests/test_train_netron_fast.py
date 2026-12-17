"""Contract tests for the Netron-Fast SFT/DPO trainer helpers (no torch needed)."""

from __future__ import annotations

import json
import math

import pytest
from tools import train_netron_fast as train_mod
from tools.train_netron_fast import (
    IGNORE_INDEX,
    assemble_example,
    canonical_action_json,
    dpo_loss_from_logps,
    encode_dpo_pair,
    encode_sft_example,
    load_dpo_records,
    load_sft_records,
    loss_metrics,
    main,
    split_records,
)


class FakeTokenizer:
    eos_token_id = 2
    pad_token_id = 0

    def __init__(self) -> None:
        self.template_calls = 0

    def apply_chat_template(self, messages, *, tokenize=False, add_generation_prompt=True):
        assert tokenize is False
        self.template_calls += 1
        rendered = "".join(f"<{message['role']}>{message['content']}" for message in messages)
        if add_generation_prompt:
            rendered += "<assistant>"
        return rendered

    def __call__(self, text, *, add_special_tokens=False):
        assert add_special_tokens is False
        return {"input_ids": [ord(char) for char in text]}


def _write_jsonl(path, rows):
    path.write_text(
        "".join(json.dumps(row) + "\n" for row in rows),
        encoding="utf-8",
    )
    return path


def _action(root_cause="bug", actions=None, done=True):
    return {
        "root_cause": root_cause,
        "actions": actions if actions is not None else [],
        "done": done,
    }


def test_canonical_action_json_matches_solver_export_policy():
    action = {"root_cause": "x", "done": True, "actions": [{"tool": "read_lines"}]}
    assert canonical_action_json(action) == (
        '{"actions":[{"tool":"read_lines"}],"done":true,"root_cause":"x"}'
    )
    with pytest.raises(ValueError, match="JSON object"):
        canonical_action_json([])


def test_load_sft_records_canonicalizes_assistant_and_fails_closed(tmp_path):
    action = _action("fix target.py")
    messages = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "fix it"},
        {"role": "assistant", "content": json.dumps(action)},
    ]
    path = _write_jsonl(
        tmp_path / "sft.jsonl",
        [{"messages": messages, "prefix_sha256": "a" * 64, "run_id": "run-1"}],
    )
    records = load_sft_records(path)
    assert len(records) == 1
    assert records[0]["assistant_text"] == canonical_action_json(action)
    assert records[0]["messages"][-1]["content"] == canonical_action_json(action)
    assert records[0]["prefix_sha256"] == "a" * 64

    bad_role = _write_jsonl(
        tmp_path / "bad_role.jsonl",
        [{"messages": [{"role": "user", "content": "x"}]}],
    )
    with pytest.raises(ValueError, match="assistant"):
        load_sft_records(bad_role)

    bad_json = _write_jsonl(
        tmp_path / "bad_json.jsonl",
        [{"messages": [{"role": "user", "content": "x"}, {"role": "assistant", "content": "nope"}]}],
    )
    with pytest.raises(ValueError, match="not JSON"):
        load_sft_records(bad_json)

    bad_shape = _write_jsonl(
        tmp_path / "bad_shape.jsonl",
        [
            {
                "messages": [
                    {"role": "user", "content": "x"},
                    {"role": "assistant", "content": json.dumps({"root_cause": "x"})},
                ]
            }
        ],
    )
    with pytest.raises(ValueError, match="actions"):
        load_sft_records(bad_shape)

    with pytest.raises(ValueError, match="not found"):
        load_sft_records(tmp_path / "missing.jsonl")


def test_load_dpo_records_requires_distinct_canonical_actions(tmp_path):
    prompt = [{"role": "system", "content": "sys"}, {"role": "user", "content": "fix"}]
    chosen = _action("right", [{"tool": "run_verification"}])
    rejected = _action("wrong", [{"tool": "read_lines"}])
    path = _write_jsonl(
        tmp_path / "dpo.jsonl",
        [
            {
                "prefix_sha256": "b" * 64,
                "prompt_messages": prompt,
                "chosen_action": chosen,
                "rejected_action": rejected,
                "rejection_stage": "V6",
            }
        ],
    )
    records = load_dpo_records(path)
    assert records[0]["chosen_text"] == canonical_action_json(chosen)
    assert records[0]["rejected_text"] == canonical_action_json(rejected)

    same = _write_jsonl(
        tmp_path / "same.jsonl",
        [
            {
                "prompt_messages": prompt,
                "chosen_action": chosen,
                "rejected_action": chosen,
            }
        ],
    )
    with pytest.raises(ValueError, match="identical"):
        load_dpo_records(same)


def test_assemble_example_masks_prompt_and_truncates_prompt_not_assistant():
    example = assemble_example([10, 11, 12], [20, 21], max_seq_len=4)
    assert example["input_ids"] == [11, 12, 20, 21]
    assert example["labels"] == [IGNORE_INDEX, IGNORE_INDEX, 20, 21]
    assert example["attention_mask"] == [1, 1, 1, 1]
    assert example["prompt_tokens"] == 2
    assert example["assistant_tokens"] == 2
    assert example["scored_assistant_tokens"] == 2

    with pytest.raises(ValueError, match="exceeds max_seq_len"):
        assemble_example([1], [2, 3], max_seq_len=1)
    with pytest.raises(ValueError, match="tokenized to nothing"):
        assemble_example([1], [])
    with pytest.raises(ValueError, match="out of range"):
        assemble_example([1], [2, 3], assistant_label_count=3)


def test_encode_sft_example_excludes_prompt_and_trailing_eos_from_loss():
    tokenizer = FakeTokenizer()
    messages = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "fix"},
        {"role": "assistant", "content": "ignored-by-assistant-text"},
    ]
    assistant_text = canonical_action_json(_action("fixed"))
    validation = encode_sft_example(
        tokenizer,
        messages,
        assistant_text=assistant_text,
        score_eos=False,
    )
    assert tokenizer.template_calls == 1
    assert validation["input_ids"][-1] == tokenizer.eos_token_id
    assert validation["labels"][-1] == IGNORE_INDEX
    assert validation["prompt_tokens"] > 0
    assert validation["assistant_tokens"] == len(assistant_text) + 1
    assert validation["scored_assistant_tokens"] == len(assistant_text)
    assert validation["target_bytes"] == len(assistant_text.encode("utf-8"))
    assert (
        validation["labels"][: validation["prompt_tokens"]] == [IGNORE_INDEX] * (validation["prompt_tokens"])
    )
    assert validation["labels"][validation["prompt_tokens"] : -1] == [ord(char) for char in assistant_text]

    training = encode_sft_example(
        tokenizer,
        messages,
        assistant_text=assistant_text,
        score_eos=True,
    )
    assert training["labels"][-1] == tokenizer.eos_token_id
    assert training["scored_assistant_tokens"] == training["assistant_tokens"]


def test_encode_dpo_pair_shares_exact_prompt_prefix():
    tokenizer = FakeTokenizer()
    prompt = [{"role": "system", "content": "sys"}, {"role": "user", "content": "fix"}]
    chosen_action = _action("right", [{"tool": "run_verification"}], True)
    rejected_action = _action("wrong", [{"tool": "read_lines"}], False)
    chosen, rejected = encode_dpo_pair(tokenizer, prompt, chosen_action, rejected_action)
    assert chosen["prompt_tokens"] == rejected["prompt_tokens"]
    assert (
        chosen["input_ids"][: chosen["prompt_tokens"]] == rejected["input_ids"][: rejected["prompt_tokens"]]
    )
    assert chosen["assistant_tokens"] > 0
    assert chosen["labels"][: chosen["prompt_tokens"]] == [IGNORE_INDEX] * chosen["prompt_tokens"]
    assert chosen["target_bytes"] == len(canonical_action_json(chosen_action).encode("utf-8"))


def test_loss_metrics_reports_nats_per_token_ppl_and_bits_per_byte():
    metrics = loss_metrics(4.0, target_tokens=2, target_bytes=8)
    assert metrics["nats_per_token"] == pytest.approx(2.0)
    assert metrics["ppl"] == pytest.approx(math.exp(2.0))
    assert metrics["bits_per_token"] == pytest.approx(2.0 / math.log(2))
    assert metrics["bits_per_byte"] == pytest.approx(4.0 / (math.log(2) * 8))
    with pytest.raises(ValueError, match="finite"):
        loss_metrics(float("nan"), 1, 1)
    with pytest.raises(ValueError, match="positive integer"):
        loss_metrics(1.0, 0, 1)
    with pytest.raises(ValueError, match="positive integer"):
        loss_metrics(1.0, 1, 0)


def test_dpo_loss_matches_log_sigmoid_definition():
    assert dpo_loss_from_logps(0.0, 0.0, 0.0, 0.0, beta=0.1) == pytest.approx(math.log(2.0))
    high_margin = dpo_loss_from_logps(10.0, 0.0, 0.0, 0.0, beta=0.1)
    assert high_margin == pytest.approx(math.log1p(math.exp(-1.0)))
    low_margin = dpo_loss_from_logps(0.0, 10.0, 0.0, 0.0, beta=0.1)
    assert low_margin == pytest.approx(1.0 + math.log1p(math.exp(-1.0)))
    with pytest.raises(ValueError, match="beta"):
        dpo_loss_from_logps(0.0, 0.0, 0.0, 0.0, beta=0.0)


def test_split_records_is_deterministic_disjoint_and_nonempty():
    records = [{"id": index} for index in range(10)]
    train_a, validation_a = split_records(records, validation_fraction=0.2, seed=7)
    train_b, validation_b = split_records(records, validation_fraction=0.2, seed=7)
    assert train_a == train_b
    assert validation_a == validation_b
    assert len(validation_a) == 2
    assert len(train_a) == 8
    assert not ({row["id"] for row in train_a} & {row["id"] for row in validation_a})
    small_train, small_validation = split_records(records[:1], validation_fraction=0.5, seed=0)
    assert small_train == records[:1]
    assert small_validation == records[:1]
    with pytest.raises(ValueError, match="between 0 and 1"):
        split_records(records, validation_fraction=0.0, seed=0)


def test_dataset_targets_and_cli_validation(tmp_path):
    targets = train_mod._dataset_targets(1500, 750)
    assert targets["sft"]["met"] is True
    assert targets["dpo"]["met"] is True
    below = train_mod._dataset_targets(999, 499)
    assert below["sft"]["met"] is False
    assert below["dpo"]["met"] is False
    above = train_mod._dataset_targets(2501, 1001)
    assert above["sft"]["met"] is False
    assert above["dpo"]["met"] is False

    with pytest.raises(SystemExit):
        main(["--sft", "a", "--dpo", "b", "--output-dir", str(tmp_path / "x"), "--max-sft-examples", "0"])
    with pytest.raises(SystemExit):
        main(["--sft", "a", "--dpo", "b", "--output-dir", str(tmp_path / "x"), "--log-every", "-1"])
    with pytest.raises(SystemExit):
        main(["--sft", "a", "--dpo", "b", "--output-dir", str(tmp_path / "x"), "--device", "tpu"])
    with pytest.raises(SystemExit):
        main(["--sft", "a", "--dpo", "b", "--output-dir", str(tmp_path / "x"), "--sft-lr", "0"])

    # Missing llama.cpp must fail before any training stack import.
    code = main(
        [
            "--sft",
            str(tmp_path / "missing-sft.jsonl"),
            "--dpo",
            str(tmp_path / "missing-dpo.jsonl"),
            "--output-dir",
            str(tmp_path / "out"),
            "--llama-cpp-dir",
            str(tmp_path / "no-llama"),
        ]
    )
    assert code == 2
