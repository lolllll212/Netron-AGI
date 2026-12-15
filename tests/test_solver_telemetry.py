"""Regression tests for solver telemetry, KV-stable prefixes, and export."""

import hashlib
import json

import pytest

from early_agi.config import Settings
from early_agi.core.cold_sink import ColdSink, SinkScope
from early_agi.llm.client import LLMHTTPError, LLMReply
from early_agi.llm.router import DualTierRouter
from early_agi.solve.accounting import Accounting, BudgetError
from early_agi.solve.live_adapter import (
    REPRODUCER_SCHEMA,
    TOOL_ACTION_SCHEMA,
    LiveAdapter,
)
from early_agi.solve.solver import solve

USAGE = {
    "prompt_tokens": 20,
    "completion_tokens": 10,
    "prompt_tokens_details": {"cached_tokens": 5},
    "completion_tokens_details": {"reasoning_tokens": 3},
}
PRICES = {m: {"input": 2, "cached_input": 1, "output": 4} for m in ("fast", "deep")}


class FakeClient:
    def __init__(self, model, answers, usage=USAGE):
        self.model = model
        self.answers = iter(answers)
        self.usage = usage
        self.calls = 0
        self.messages = []
        self.kwargs = []
        self.max_retries = 0

    def chat(self, messages, **kwargs):
        self.calls += 1
        self.messages.append([dict(message) for message in messages])
        self.kwargs.append(kwargs)
        answer = next(self.answers)
        text = answer if isinstance(answer, str) else json.dumps(answer)
        return LLMReply(text, self.model, self.usage, raw={"choices": [{"message": {"content": text}}]})


def proposal(replacement="return sum(items)"):
    return {
        "root_cause": "the total helper adds instead of returning the sum",
        "done": True,
        "actions": [
            {
                "tool": "apply_hunk",
                "arguments": {
                    "path": "pricing.py",
                    "search_block": "return sum(items) + 1",
                    "replace_block": replacement,
                },
            }
        ],
    }


def read_action():
    return {
        "root_cause": "inspect pricing",
        "done": False,
        "actions": [{"tool": "read_lines", "arguments": {"path": "pricing.py", "start": 1, "end": 100}}],
    }


def setup_repo(root):
    (root / "pricing.py").write_text("def total(items):\n    return sum(items) + 1\n")
    (root / "tests").mkdir()
    (root / "tests/test_pricing.py").write_text(
        "from pricing import total\ndef test_total():\n    assert total([2, 3]) == 5\n"
    )


def adapter(fast, deep=(), settings=None):
    return LiveAdapter(
        DualTierRouter(FakeClient("fast", fast), FakeClient("deep", deep)),
        Accounting(("fast", "deep"), 20000, 10, PRICES),
        settings=settings,
    )


def canonical(messages):
    return json.dumps(messages, sort_keys=True, separators=(",", ":"))


def step_events(sink_path):
    with ColdSink(sink_path) as sink:
        records = sink.records(kinds=["solve_event"], oldest_first=True)
    return [record for record in records if record.payload.get("directive") == "MODEL_STEP"]


def _assert_no_empty_object_schemas(node):
    if isinstance(node, dict):
        if node.get("type") == "object":
            properties = node.get("properties")
            assert properties, f"empty object schema: {node}"
        for value in node.values():
            _assert_no_empty_object_schemas(value)
    elif isinstance(node, list):
        for value in node:
            _assert_no_empty_object_schemas(value)


def test_tool_schema_is_bounded_strict_and_has_no_pattern():
    root_cause = TOOL_ACTION_SCHEMA["properties"]["root_cause"]
    assert root_cause == {"type": "string", "maxLength": 800}
    assert "pattern" not in root_cause
    assert TOOL_ACTION_SCHEMA["required"] == ["root_cause", "actions", "done"]
    assert TOOL_ACTION_SCHEMA["additionalProperties"] is False
    assert TOOL_ACTION_SCHEMA["properties"]["actions"]["maxItems"] == 1
    assert REPRODUCER_SCHEMA["additionalProperties"] is False
    _assert_no_empty_object_schemas(TOOL_ACTION_SCHEMA)
    _assert_no_empty_object_schemas(REPRODUCER_SCHEMA)


def test_messages_are_byte_frozen_and_prefixes_are_append_only(tmp_path):
    setup_repo(tmp_path)
    # Attempt 0 fails twice in a row on the fast tier; attempt 1 reads once,
    # then applies the fix on the deep tier.
    fast = FakeClient("fast", ["not json", "not json"])
    deep = FakeClient("deep", [read_action(), proposal()])
    router = LiveAdapter(
        DualTierRouter(fast, deep),
        Accounting(("fast", "deep"), 20000, 10, PRICES),
        settings=Settings(structured_output=False),
    )
    result = solve(tmp_path, "fix pricing total", router, max_attempts=2, max_tokens=20000)
    assert result.success, result.as_dict()
    assert result.attempts == 2 and result.rollbacks == 1
    assert fast.calls == 2 and deep.calls == 2

    # Message 0 (system) and Message 1 (task/manifest) are byte-identical
    # whenever a new attempt reuses the frozen prefix.
    assert fast.messages[0][:2] == deep.messages[0][:2]
    assert fast.messages[0][0]["content"] == deep.messages[0][0]["content"]
    assert fast.messages[0][1]["content"] == deep.messages[0][1]["content"]
    assert "manifest" in json.loads(fast.messages[0][1]["content"])

    # Every request strictly extends the previous request within an attempt.
    for messages in (fast.messages, deep.messages):
        for index in range(1, len(messages)):
            assert messages[index][: len(messages[index - 1])] == messages[index - 1]

    records = step_events(tmp_path / ".netron/sink.sqlite3")
    assert len(records) == 4
    assert [record.payload["attempt"] for record in records] == [0, 0, 1, 1]
    assert [record.payload["rejection_stage"] for record in records] == [
        "format_error",
        "format_error",
        "ACCEPT",
        "ACCEPT",
    ]
    for record, messages in zip(records, [*fast.messages, *deep.messages], strict=True):
        payload = record.payload
        assert payload["messages_json"] == canonical(messages)
        assert (
            payload["prefix_sha256"] == hashlib.sha256(payload["messages_json"].encode("utf-8")).hexdigest()
        )
        assert len(payload["prefix_sha256"]) == 64


def test_model_step_telemetry_usage_stage_and_trace_parity(tmp_path):
    setup_repo(tmp_path)
    router = adapter([proposal()])
    result = solve(tmp_path, "fix pricing total", router, max_tokens=20000)
    assert result.success, result.as_dict()
    assert result.tokens == 30 and result.requests == 1

    records = step_events(tmp_path / ".netron/sink.sqlite3")
    assert len(records) == 1
    payload = records[0].payload
    assert payload["rejection_stage"] == "ACCEPT"
    assert payload["model"] == "fast"
    assert payload["attempt"] == 0 and payload["step"] == 0
    assert payload["prompt_tokens"] == 20
    assert payload["cached_tokens"] == 5
    assert payload["completion_tokens"] == 10
    assert payload["reasoning_tokens"] == 3
    action = json.loads(payload["action_json"])
    assert action["root_cause"] == proposal()["root_cause"]
    assert action["done"] is True
    assert action["actions"] == proposal()["actions"]

    with ColdSink(tmp_path / ".netron/sink.sqlite3") as sink:
        trace = sink.trace(result.run_id)
    assert trace["totals"] == {"tokens": result.tokens, "rollbacks": result.rollbacks}
    event = next(e for e in trace["events"] if e["directive"] == "MODEL_STEP")
    assert event["prefix_sha256"] == payload["prefix_sha256"]
    assert event["rejection_stage"] == "ACCEPT"
    assert event["cached_tokens"] == 5
    assert event["prompt_tokens"] == 20


def test_structured_fallback_only_on_http_400_or_422():
    class RejectOnceClient:
        def __init__(self):
            self.model = "fast"
            self.max_retries = 0
            self.calls = 0
            self.messages = []
            self.kwargs = []

        def chat(self, messages, **kwargs):
            self.calls += 1
            self.messages.append([dict(message) for message in messages])
            self.kwargs.append(kwargs)
            if self.calls == 1:
                raise LLMHTTPError("HTTP 400 schema rejected", 400)
            return LLMReply(json.dumps(proposal()), self.model, USAGE)

    client = RejectOnceClient()
    router = LiveAdapter(
        DualTierRouter(client, FakeClient("deep", [])),
        Accounting(("fast", "deep"), 20000, 10, PRICES),
        settings=Settings(structured_output=True),
    )
    response = router.next({"prompt": "fix"}, 1000)
    assert client.calls == 2
    assert "json_schema" in client.kwargs[0] and "json_schema" not in client.kwargs[1]
    assert response["actions"] == proposal()["actions"]
    assert (
        response["prefix_sha256"] == hashlib.sha256(canonical(client.messages[1]).encode("utf-8")).hexdigest()
    )


def test_structured_parse_failure_is_a_step_error_without_hidden_retry():
    client = FakeClient("fast", ["not json at all"])
    router = LiveAdapter(
        DualTierRouter(client, FakeClient("deep", [])),
        Accounting(("fast", "deep"), 20000, 10, PRICES),
        settings=Settings(structured_output=True),
    )
    response = router.next({"prompt": "fix"}, 1000)
    assert client.calls == 1
    assert "json_schema" in client.kwargs[0]
    assert response["actions"] == []
    assert response["tokens"] == 30
    assert "malformed model tool/JSON response" in response["step_error"]


def test_http_500_is_terminal_and_never_falls_back():
    class ServerErrorClient:
        def __init__(self):
            self.model = "fast"
            self.max_retries = 0
            self.calls = 0

        def chat(self, messages, **kwargs):
            self.calls += 1
            raise LLMHTTPError("HTTP 500 upstream", 500)

    client = ServerErrorClient()
    ledger = Accounting(("fast", "deep"), 20000, 10, PRICES)
    router = LiveAdapter(
        DualTierRouter(client, FakeClient("deep", [])),
        ledger,
        settings=Settings(structured_output=True),
    )
    with pytest.raises(BudgetError, match="transport failure"):
        router.next({"prompt": "fix"}, 1000)
    assert client.calls == 1
    assert ledger.known is False


def _telemetry_payload(prefix, messages, action, stage):
    messages_json = canonical(messages)
    payload = {
        "directive": "MODEL_STEP",
        "prefix_sha256": hashlib.sha256(messages_json.encode("utf-8")).hexdigest(),
        "messages_json": messages_json,
        "root_cause": action["root_cause"],
        "action_json": json.dumps(action, sort_keys=True, separators=(",", ":")),
        "prompt_tokens": 20,
        "cached_tokens": 5,
        "completion_tokens": 10,
        "reasoning_tokens": 3,
        "model": "fast",
        "attempt": 0,
        "step": 0,
        "rejection_stage": stage,
    }
    assert payload["prefix_sha256"] == prefix or prefix is None
    return payload


def test_exporter_only_emits_verified_accept_and_exact_prefix_dpo(tmp_path):
    sink_path = tmp_path / "sink.sqlite3"
    messages = [
        {"role": "system", "content": "system"},
        {"role": "user", "content": "fix pricing"},
    ]
    messages_two = [
        {"role": "system", "content": "system"},
        {"role": "user", "content": "fix pricing again"},
    ]
    prefix = hashlib.sha256(canonical(messages).encode("utf-8")).hexdigest()
    prefix_two = hashlib.sha256(canonical(messages_two).encode("utf-8")).hexdigest()
    chosen = proposal()
    chosen_two = {**proposal(), "root_cause": "second accepted rationale"}
    rejected = {
        "root_cause": "wrong hunk",
        "done": True,
        "actions": [
            {
                "tool": "apply_hunk",
                "arguments": {
                    "path": "pricing.py",
                    "search_block": "return sum(items)",
                    "replace_block": "return 0",
                },
            }
        ],
    }
    with ColdSink(sink_path) as sink:
        sink.scope = SinkScope(run_id="solve-verified")
        sink.put("solve_event", _telemetry_payload(prefix, messages, chosen, "ACCEPT"))
        sink.put(
            "solve_event",
            _telemetry_payload(prefix_two, messages_two, chosen_two, "ACCEPT"),
        )
        sink.put(
            "solve_event",
            {
                **_telemetry_payload(prefix, messages, chosen, "ACCEPT"),
                "reproducer": True,
            },
        )
        sink.scope = SinkScope(run_id="solve-dpo")
        sink.put("solve_event", _telemetry_payload(prefix, messages, rejected, "hunk_error"))
        sink.put("solve_event", _telemetry_payload(prefix, messages, chosen, "ACCEPT"))
        sink.scope = SinkScope(run_id="solve-failed")
        sink.put("solve_event", _telemetry_payload(prefix, messages, rejected, "V6"))

    from tools.export_coldsink_dataset import export_dataset

    sft_path = tmp_path / "sft.jsonl"
    dpo_path = tmp_path / "dpo.jsonl"
    counts = export_dataset(str(sink_path), str(sft_path), str(dpo_path))

    sft = [json.loads(line) for line in sft_path.read_text().splitlines()]
    dpo = [json.loads(line) for line in dpo_path.read_text().splitlines()]
    assert counts == {"sft_episodes": 2, "dpo_pairs": 2}
    assert len(sft) == 2
    assert all(record["run_id"] in {"solve-verified", "solve-dpo"} for record in sft)
    assert all(record["messages"][-1]["role"] == "assistant" for record in sft)
    assert {json.loads(record["messages"][-1]["content"])["root_cause"] for record in sft} == {
        chosen["root_cause"],
        chosen_two["root_cause"],
    }
    assert {record["prefix_sha256"] for record in sft} == {prefix, prefix_two}

    assert len(dpo) == 2
    assert {pair["rejection_stage"] for pair in dpo} == {"hunk_error", "V6"}
    for pair in dpo:
        assert pair["prefix_sha256"] == prefix
        assert pair["prompt_messages"] == messages
        assert pair["chosen_action"] == chosen
        assert pair["rejected_action"] == rejected


def test_exporter_enforces_root_cause_cap(tmp_path):
    sink_path = tmp_path / "sink.sqlite3"
    messages = [{"role": "system", "content": "system"}]
    prefix = hashlib.sha256(canonical(messages).encode("utf-8")).hexdigest()
    action = proposal()
    action["root_cause"] = "x" * 20
    with ColdSink(sink_path) as sink:
        sink.scope = SinkScope(run_id="solve-long")
        sink.put("solve_event", _telemetry_payload(prefix, messages, action, "ACCEPT"))

    from tools.export_coldsink_dataset import export_dataset

    counts = export_dataset(
        str(sink_path),
        str(tmp_path / "sft.jsonl"),
        str(tmp_path / "dpo.jsonl"),
        max_root_cause_chars=10,
    )
    assert counts == {"sft_episodes": 0, "dpo_pairs": 0}


def test_cli_exposes_structured_output_flags(capsys):
    from early_agi.cli import main

    with pytest.raises(SystemExit):
        main(["solve", "--help"])
    output = capsys.readouterr().out
    assert "--structured-output" in output
    assert "--no-structured-output" in output
