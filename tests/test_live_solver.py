"""Live orchestration tested exclusively with in-memory mocked clients."""

import json

import pytest

from early_agi.config import Settings
from early_agi.core.cold_sink import ColdSink
from early_agi.llm.client import LLMReply
from early_agi.llm.router import DualTierRouter
from early_agi.solve.accounting import Accounting, BudgetError
from early_agi.solve.live_adapter import LiveAdapter
from early_agi.solve.memory import SolveMemory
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
        self.model, self.answers, self.usage = model, iter(answers), usage
        self.calls = 0
        self.messages = []
        self.kwargs = []

    def chat(self, messages, **kwargs):
        self.calls += 1
        # Deep copy messages to avoid mutation from TurnState.append_assistant
        self.messages.append([dict(m) for m in messages])
        self.kwargs.append(kwargs)
        answer = next(self.answers)
        text = answer if isinstance(answer, str) else json.dumps(answer)
        return LLMReply(
            text,
            self.model,
            self.usage,
            raw={
                "choices": [
                    {
                        "message": {
                            "content": text,
                            "reasoning_content": "private reasoning is not a tool response",
                        }
                    }
                ]
            },
        )


def proposal(replacement):
    return {
        "root_cause": "bug in pricing total function",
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


def setup_repo(root):
    (root / "pricing.py").write_text("def total(items):\n    return sum(items) + 1\n")
    (root / "tests").mkdir()
    (root / "tests/test_pricing.py").write_text(
        "from pricing import total\ndef test_total():\n    assert total([2, 3]) == 5\n"
    )


def adapter(fast, deep=(), usage=USAGE, prices=PRICES, cap=None, settings=None):
    return LiveAdapter(
        DualTierRouter(FakeClient("fast", fast, usage), FakeClient("deep", deep, usage)),
        Accounting(("fast", "deep"), 20000, 10, prices, cap),
        settings=settings,
    )


def test_fast_failure_gauge_shift_deep_success_and_trace(tmp_path, capsys):
    setup_repo(tmp_path)
    router = adapter([proposal("return 0")], [proposal("return sum(items)")])
    result = solve(tmp_path, "fix pricing total", router, max_tokens=20000)
    assert result.success, result.as_dict()
    assert result.rollbacks == 1 and router.dual.fast.calls == router.dual.deep.calls == 1
    assert result.requests == 2 and result.tokens == 60
    assert result.cost_status == "known" and result.cost_usd == pytest.approx(0.00015)
    with ColdSink(tmp_path / ".netron/sink.sqlite3") as sink:
        trace = sink.trace(result.run_id)
        directives = [e["directive"] for e in trace["events"]]
    assert "SHIFT_COORDINATE" in directives and "RECALL_SINK" in directives and "VERIFY" in directives
    from early_agi.cli import main

    assert main(["trace", result.run_id, "--sink", str(tmp_path / ".netron/sink.sqlite3"), "--json"]) == 0
    assert result.run_id in capsys.readouterr().out


def test_pricing_caps_and_usage_fail_closed(tmp_path):
    with pytest.raises(BudgetError, match="explicit pricing"):
        Accounting(("fast", "deep"), 10000, 5, {}, 1)
    setup_repo(tmp_path)
    router = adapter([proposal("return sum(items)")], usage={}, cap=1)
    result = solve(tmp_path, "fix pricing total", router, max_tokens=20000)
    assert not result.success and result.requests == 1
    assert result.cost_usd is None and result.cost_status == "unknown"
    assert "+ 1" in (tmp_path / "pricing.py").read_text()
    ledger = Accounting(("fast", "deep"), 10000, 5, PRICES, 0.00001)
    with pytest.raises(BudgetError, match="cost budget"):
        ledger.reserve("fast", [{"content": "hello"}], 10)
    assert ledger.requests == 0


def test_complete_tokens_without_pricing_cost_unknown(tmp_path):
    setup_repo(tmp_path)
    result = solve(
        tmp_path, "fix pricing total", adapter([proposal("return sum(items)")], prices={}), max_tokens=20000
    )
    assert result.success and result.cost_usd is None and result.cost_status == "unknown"


def test_malformed_reply_feedback_and_two_step_escalation(tmp_path):
    setup_repo(tmp_path)
    # Disable structured output for this test since it tests legacy malformed feedback
    # Provide 2 fast answers: 1 for reproducer, 1 for tool step 0
    # (Tool step 1 uses deep after governance shift)
    fast_answers = [
        {
            "path": "tests/test_acceptance.py",
            "content": "from pricing import total\ndef test_total():\n    assert total([2, 3]) == 5\n",
        },  # reproducer
        "{invalid json",  # tool step 0 - clearly malformed
    ]
    from early_agi.config import Settings

    settings = Settings(structured_output=False)
    router = adapter(fast_answers, [proposal("return sum(items)")], settings=settings)
    result = solve(tmp_path, "fix pricing total", router, max_tokens=20000)
    assert result.success, result.as_dict()
    # Fast called 2 times (reproducer + tool step 0), deep called 1 time (tool step 1 after shift)
    assert router.dual.fast.calls == 2 and router.dual.deep.calls == 1
    assert result.requests == 3 and result.tokens == 90 and result.rollbacks == 1
    # With TurnState, messages grow: [system, user, assistant, user(obs), ...]
    fast_msgs = router.dual.fast.messages
    # First call (reproducer): last message is user content
    # Second call (tool step 0): last message is user(obs) with step_error
    second_user = json.loads(fast_msgs[1][-1]["content"])
    assert "step_error" in str(second_user.get("observations", []))
    # The error should indicate a parsing/format failure
    step_error = second_user["observations"][-1]["step_error"]
    assert step_error, "step_error should be non-empty"
    deep_msgs = router.dual.deep.messages
    deep_user = json.loads(deep_msgs[0][-1]["content"])
    errors = [o["step_error"] for o in deep_user["observations"] if "step_error" in o]
    assert len(errors) >= 1
    # The deep client sees the feedback from fast failure (any error is passed through)
    assert all(isinstance(e, str) and e for e in errors)
    with ColdSink(tmp_path / ".netron/sink.sqlite3") as sink:
        directives = [e["directive"] for e in sink.trace(result.run_id)["events"]]
    assert "RECALL_SINK" in directives and "SHIFT_COORDINATE" in directives


def test_recoverable_hunk_miss_feeds_back_without_rollback(tmp_path):
    setup_repo(tmp_path)
    miss = {
        "root_cause": "trying to apply missing block",
        "done": False,
        "actions": [
            {
                "tool": "apply_hunk",
                "arguments": {
                    "path": "pricing.py",
                    "search_block": "missing block",
                    "replace_block": "return sum(items)",
                },
            }
        ],
    }
    router = adapter([miss, proposal("return sum(items)")])
    result = solve(tmp_path, "fix pricing total", router, max_tokens=20000)
    assert result.success, result.as_dict()
    assert result.rollbacks == 0 and result.requests == 2
    assert router.dual.fast.calls == 2 and router.dual.deep.calls == 0
    assert result.observations[0]["result"] == {"step_error": "hunk must match exactly once"}
    # With TurnState, the error is in the observations list
    assert any(
        o.get("result", {}).get("step_error") == "hunk must match exactly once" for o in result.observations
    )


def test_apply_hunk_and_done_in_one_turn(tmp_path):
    setup_repo(tmp_path)
    router = adapter([proposal("return sum(items)")])
    result = solve(tmp_path, "fix pricing total", router, apply=True, max_tokens=20000)
    assert result.success and result.applied, result.as_dict()
    assert router.dual.fast.calls == 1 and result.requests == 1 and result.rollbacks == 0
    assert "+ 1" not in (tmp_path / "pricing.py").read_text()


def test_trace_tokens_and_rollbacks_match_result(tmp_path):
    setup_repo(tmp_path)
    router = adapter([proposal("return 0")], [proposal("return sum(items)")])
    result = solve(tmp_path, "fix pricing total", router, max_tokens=20000)
    assert result.success and result.rollbacks == 1
    with ColdSink(tmp_path / ".netron/sink.sqlite3") as sink:
        trace = sink.trace(result.run_id)
    steps = [e for e in trace["events"] if e["directive"] == "MODEL_STEP"]
    assert sum(e["tokens"] for e in steps) == result.tokens
    assert trace["totals"]["tokens"] == result.tokens
    assert trace["totals"]["rollbacks"] == result.rollbacks
    rollback_events = [e for e in trace["events"] if e["directive"] == "ROLLBACK"]
    recall_events = [e for e in trace["events"] if e["directive"] == "RECALL_SINK"]
    assert len(rollback_events) == 1 and rollback_events[0]["rollback"] is True
    assert recall_events and all(e["rollback"] is False for e in recall_events)


def test_reflex_reverified_and_poison_rolled_back(tmp_path):
    setup_repo(tmp_path)
    first = solve(tmp_path, "fix pricing total", adapter([proposal("return sum(items)")]), max_tokens=20000)
    assert first.success
    replay = solve(tmp_path, "fix pricing total", adapter([]), max_tokens=20000)
    assert replay.success and replay.requests == 0
    memory = SolveMemory(tmp_path)
    node = memory.graph.nodes(kind="solve_candidate")[-1]["payload"]
    assert node["trusted"] is False and node["candidate"] is True
    node["hunks"][0]["replace_block"] = "def total(items):\n    return 0\n"
    memory.graph.put_node("solve_candidate", node, scale=0)
    memory.close()
    router = adapter([proposal("return sum(items)")])
    result = solve(tmp_path, "fix pricing total", router, max_tokens=20000)
    assert result.success and result.rollbacks == 1 and result.requests == 1
    assert result.verification_mode == "pytest_full"


def test_cached_and_reasoning_usage_not_double_charged():
    ledger = Accounting(("fast",), 1000, 1, {"fast": PRICES["fast"]}, 1)
    ledger.reserve("fast", [{"content": "hello"}], 100)
    ledger.record("fast", USAGE)
    assert ledger.tokens == 30 and ledger.spend == pytest.approx(0.000075)
    with pytest.raises(BudgetError, match="request budget"):
        ledger.reserve("fast", [{"content": "hello"}], 100)


def test_missing_usage_without_usd_cap_still_stops_for_token_safety(tmp_path):
    setup_repo(tmp_path)
    result = solve(
        tmp_path, "fix pricing total", adapter([proposal("return sum(items)")], usage={}), max_tokens=20000
    )
    assert not result.success and result.cost_status == "unknown" and result.cost_usd is None
    assert result.requests == 1


def test_structured_tool_calls_ignore_reasoning_content():
    from early_agi.config import Settings

    settings = Settings(structured_output=False)
    router = adapter([], settings=settings)
    # Disable structured output for this test since it tests tool_calls format

    class ToolClient(FakeClient):
        def chat(self, messages, **kwargs):
            return LLMReply(
                "",
                self.model,
                USAGE,
                raw={
                    "choices": [
                        {
                            "message": {
                                "reasoning_content": '{"tool":"do_not_execute"}',
                                "tool_calls": [
                                    {"function": {"name": "read_lines", "arguments": '{"path":"pricing.py"}'}}
                                ],
                            }
                        }
                    ]
                },
            )

    router.dual.fast = ToolClient("fast", [])
    result = router.next({"prompt": "inspect"}, 1000)
    # With structured_output=False, tool_calls are still parsed
    assert result["actions"] == [{"tool": "read_lines", "arguments": {"path": "pricing.py"}}]
    assert router.accounting.tokens == 30


def test_xml_tool_call_fallback_parses_and_coerces_integers():
    from early_agi.config import Settings

    settings = Settings(structured_output=False)
    router = adapter([], settings=settings)
    # Disable structured output for this test since it tests XML fallback
    xml = (
        "<tool_call>read_lines<arg_key>path</arg_key><arg_value>pricing.py</arg_value>"
        "<arg_key>start</arg_key><arg_value>2</arg_value>"
        "<arg_key>end</arg_key><arg_value>3</arg_value></tool_call>"
    )

    class XmlClient(FakeClient):
        def chat(self, messages, **kwargs):
            return LLMReply(
                xml,
                self.model,
                USAGE,
                raw={
                    "choices": [
                        {
                            "message": {
                                "content": xml,
                                "reasoning_content": (
                                    "<tool_call>run_verification<arg_key>targets</arg_key>"
                                    "<arg_value>do_not_execute</arg_value></tool_call>"
                                ),
                            }
                        }
                    ]
                },
            )

    router.dual.fast = XmlClient("fast", [])
    result = router.next({"prompt": "inspect"}, 1000)
    assert result["actions"] == [
        {
            "tool": "read_lines",
            "arguments": {"path": "pricing.py", "start": 2, "end": 3},
        }
    ]
    assert router.accounting.tokens == 30


def test_xml_tool_call_fallback_rejects_unknown_tool_but_charges_tokens():
    from early_agi.config import Settings

    settings = Settings(structured_output=False)
    router = adapter([], settings=settings)
    # Disable structured output for this test since it tests XML fallback
    xml = "<tool_call>do_not_execute<arg_key>path</arg_key><arg_value>pricing.py</arg_value></tool_call>"

    class XmlClient(FakeClient):
        def chat(self, messages, **kwargs):
            return LLMReply(xml, self.model, USAGE, raw={"choices": [{"message": {"content": xml}}]})

    router.dual.fast = XmlClient("fast", [])
    result = router.next({"prompt": "inspect"}, 1000)
    assert result["actions"] == [] and result["tokens"] == 30
    assert "tool not allowed" in result["step_error"]


def test_cli_explicit_pricing_file_and_missing_model_fail_without_request(tmp_path, capsys):
    from early_agi.cli import main

    setup_repo(tmp_path)
    prices = tmp_path / "prices.json"
    prices.write_text(json.dumps({"fast": PRICES["fast"]}))
    assert (
        main(
            [
                "solve",
                "--repo",
                str(tmp_path),
                "fix pricing",
                "--live",
                "--fast-model",
                "fast",
                "--deep-model",
                "deep",
                "--pricing-file",
                str(prices),
                "--max-cost-usd",
                "1",
                "--json",
            ]
        )
        == 1
    )
    output = json.loads(capsys.readouterr().out)
    assert output["cost_usd"] is None and "explicit pricing" in output["error"]


def test_live_reproducer_uses_fast_and_counts_usage(tmp_path):
    (tmp_path / "pricing.py").write_text("def total(items):\n    return sum(items) + 1\n")
    router = adapter(
        [
            {
                "path": "tests/test_acceptance.py",
                "content": "from pricing import total\ndef test_total():\n    assert total([2, 3]) == 5\n",
            },
            proposal("return sum(items)"),
        ]
    )
    result = solve(tmp_path, "fix pricing total", router, max_tokens=20000)
    assert result.success, result.as_dict()
    assert result.requests == 2 and result.tokens == 60
    assert result.contract_provenance == "generated_reproducer"
    assert router.dual.deep.calls == 0


def test_reproducer_context_bounded_to_explicit_target(tmp_path):
    small = "def value():\n    return 1\n"
    (tmp_path / "small.py").write_text(small)
    for index in range(3):
        (tmp_path / f"large_{index}.py").write_text("# unrelated value filler\n" * 1000)
    router = adapter(
        [
            {
                "path": "tests/test_acceptance.py",
                "content": ("from small import value\ndef test_value():\n    assert value() == 2\n"),
            },
            {
                "done": True,
                "actions": [
                    {
                        "tool": "apply_hunk",
                        "arguments": {
                            "path": "small.py",
                            "search_block": "return 1",
                            "replace_block": "return 2",
                        },
                    }
                ],
            },
        ]
    )
    router.accounting.max_tokens = 30000
    result = solve(tmp_path, "fix small.py value returning wrong value", router, max_tokens=30000)
    assert result.success, result.as_dict()
    context = json.loads(router.dual.fast.messages[0][1]["content"])
    assert context["localization"]["explicit_paths"] == ["small.py"]
    assert context["sources"] == {"small.py": small}
    assert sum(len(text) for text in context["sources"].values()) <= 16000


def test_reproducer_source_context_fits_30000_token_cap(tmp_path):
    small = "def value():\n    return 1\n"
    (tmp_path / "small.py").write_text(small)
    for index in range(3):
        (tmp_path / f"large_{index}.py").write_text("# unrelated value filler\n" * 4000)
    router = adapter(
        [
            {
                "path": "tests/test_acceptance.py",
                "content": "from small import value\ndef test_value():\n    assert value() == 2\n",
            },
            {
                "done": True,
                "actions": [
                    {
                        "tool": "apply_hunk",
                        "arguments": {
                            "path": "small.py",
                            "search_block": "return 1",
                            "replace_block": "return 2",
                        },
                    }
                ],
            },
        ]
    )
    router.accounting.max_tokens = 30000
    result = solve(tmp_path, "fix small.py value returning wrong value", router, max_tokens=30000)
    assert result.success, result.as_dict()
    messages = router.dual.fast.messages[0]
    context = json.loads(messages[1]["content"])
    assert context["sources"] == {"small.py": small}
    # Mirror Accounting.reserve's conservative UTF-8 prompt bound.
    prompt_bound = sum(len(message["content"].encode()) + 32 for message in messages) + 64
    assert prompt_bound < 30000


def test_malformed_fast_reproducer_falls_back_to_deep_with_diagnostics(tmp_path):
    (tmp_path / "pricing.py").write_text("def total(items):\n    return sum(items) + 1\n")
    malformed = '{"path": "tests/test_acceptance.py", "content": "not closed"'
    from early_agi.config import Settings

    settings = Settings(structured_output=False)
    router = adapter(
        [malformed, proposal("return sum(items)")],
        [
            {
                "path": "tests/test_acceptance.py",
                "content": "from pricing import total\ndef test_total():\n    assert total([2, 3]) == 5\n",
            }
        ],
        settings=settings,
    )
    # Disable structured output for reproducer tests that test legacy malformed feedback
    result = solve(tmp_path, "fix pricing total", router, max_tokens=20000)
    assert result.success, result.as_dict()
    assert router.dual.fast.calls == 2 and router.dual.deep.calls == 1
    assert result.requests == 3 and result.tokens == 90
    assert [entry["model"] for entry in result.usage] == ["fast", "deep", "fast"]
    feedback = router.dual.deep.messages[0][-1]["content"]
    assert "malformed reproducer response" in feedback
    assert "not closed" in feedback
    assert len(feedback) < 1000
    system = router.dual.fast.messages[0][0]["content"]
    assert "<tool_call>" in system and "raw JSON object" in system


def test_reproducer_fallback_respects_request_cap(tmp_path):
    (tmp_path / "pricing.py").write_text("def total(items):\n    return sum(items) + 1\n")
    from early_agi.config import Settings

    settings = Settings(structured_output=False)
    router = adapter(
        ["not json"],
        [{"path": "tests/test_acceptance.py", "content": "from pricing import total\n"}],
        settings=settings,
    )
    router.accounting.max_requests = 1
    result = solve(tmp_path, "fix pricing total", router, max_tokens=20000)
    assert not result.success and "request budget" in result.error.lower()
    assert router.dual.fast.calls == 1 and router.dual.deep.calls == 0
    assert result.requests == 1


def test_malformed_reproducer_on_both_tiers_reports_both_diagnostics(tmp_path):
    (tmp_path / "pricing.py").write_text("def total(items):\n    return sum(items) + 1\n")
    from early_agi.config import Settings

    settings = Settings(structured_output=False)
    router = adapter(["fast reply is not json"], ["deep reply is also not json"], settings=settings)
    result = solve(tmp_path, "fix pricing total", router, max_tokens=20000)
    assert not result.success
    assert "fast reply is not json" in result.error
    assert "deep reply is also not json" in result.error
    assert [entry["model"] for entry in result.usage] == ["fast", "deep"]


def test_generated_reproducer_content_is_in_solver_context(tmp_path):
    (tmp_path / "pricing.py").write_text("def total(items):\n    return sum(items) + 1\n")
    content = "from pricing import total\ndef test_total():\n    assert total([2, 3]) == 5\n"
    from early_agi.config import Settings

    settings = Settings(structured_output=False)
    router = adapter(
        [
            {"path": "tests/test_acceptance.py", "content": content},
            proposal("return sum(items)"),
        ],
        settings=settings,
    )
    result = solve(tmp_path, "fix pricing total", router, max_tokens=20000)
    assert result.success, result.as_dict()
    context = json.loads(router.dual.fast.messages[1][1]["content"])
    assert context["generated_reproducer"] == {"tests/test_acceptance.py": content}


def test_rolled_back_read_lines_are_pruned_from_model_context(tmp_path):
    setup_repo(tmp_path)
    read = {
        "root_cause": "reading pricing.py",
        "done": False,
        "actions": [{"tool": "read_lines", "arguments": {"path": "pricing.py", "start": 1, "end": 2}}],
    }
    router = adapter(
        [read, proposal("return 0")],
        [read, proposal("return sum(items)")],
    )
    result = solve(tmp_path, "fix pricing total", router, max_tokens=20000)
    assert result.success, result.as_dict()
    assert result.rollbacks == 1
    assert sum(o.get("tool") == "read_lines" for o in result.observations) == 2
    # With TurnState, check the last user message of each deep call
    first_deep_user = json.loads(router.dual.deep.messages[0][-1]["content"])
    assert not any(o.get("tool") == "read_lines" for o in first_deep_user["observations"])
    second_deep_user = json.loads(router.dual.deep.messages[1][-1]["content"])
    reads = [o for o in second_deep_user["observations"] if o.get("tool") == "read_lines"]
    assert len(reads) == 1
    errors = [o["error"] for o in second_deep_user["observations"] if "error" in o]
    assert len(errors) == 1 and "failed full pytest verification" in errors[0]


def test_read_lines_window_error_is_recoverable(tmp_path):
    setup_repo(tmp_path)
    read = {
        "root_cause": "reading pricing.py with large window",
        "done": False,
        "actions": [{"tool": "read_lines", "arguments": {"path": "pricing.py", "start": 1, "end": 300}}],
    }
    router = adapter([read, proposal("return sum(items)")])
    result = solve(tmp_path, "fix pricing total", router, max_tokens=20000)
    assert result.success, result.as_dict()
    assert result.rollbacks == 0 and result.requests == 2
    assert result.observations[0]["result"] == {"step_error": "line window exceeds 201 lines"}
    # With TurnState, check the last user message of the second call
    second_user = json.loads(router.dual.fast.messages[1][-1]["content"])
    assert second_user["observations"][-1]["result"]["step_error"] == "line window exceeds 201 lines"


def test_reproducer_trace_tokens_include_fast_and_deep_calls(tmp_path):
    (tmp_path / "pricing.py").write_text("def total(items):\n    return sum(items) + 1\n")
    from early_agi.config import Settings

    settings = Settings(structured_output=False)
    router = adapter(
        ["not json", proposal("return sum(items)")],
        [
            {
                "path": "tests/test_acceptance.py",
                "content": "from pricing import total\ndef test_total():\n    assert total([2, 3]) == 5\n",
            }
        ],
        settings=settings,
    )
    result = solve(tmp_path, "fix pricing total", router, max_tokens=20000)
    assert result.success and result.tokens == 90
    with ColdSink(tmp_path / ".netron/sink.sqlite3") as sink:
        trace = sink.trace(result.run_id)
    assert trace["totals"]["tokens"] == result.tokens
    steps = [e for e in trace["events"] if e["directive"] == "MODEL_STEP"]
    assert [e["tokens"] for e in steps] == [30, 30, 30]


def test_reproducer_path_is_normalized_to_posix(tmp_path):
    (tmp_path / "pricing.py").write_text("def total(items):\n    return sum(items) + 1\n")
    content = "from pricing import total\ndef test_total():\n    assert total([2, 3]) == 5\n"
    from early_agi.config import Settings

    settings = Settings(structured_output=False)
    router = adapter(
        [
            {"path": "tests\\test_acceptance.py", "content": content},
            proposal("return sum(items)"),
        ],
        settings=settings,
    )
    result = solve(tmp_path, "fix pricing total", router, max_tokens=20000)
    assert result.success, result.as_dict()
    assert router.dual.deep.calls == 0
    context = json.loads(router.dual.fast.messages[1][1]["content"])
    assert list(context["generated_reproducer"]) == ["tests/test_acceptance.py"]


def test_rejected_reproducer_path_falls_back_to_deep_with_reason(tmp_path):
    (tmp_path / "pricing.py").write_text("def total(items):\n    return sum(items) + 1\n")
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests/test_existing.py").write_text("def test_existing():\n    assert True\n")
    from early_agi.config import Settings

    settings = Settings(structured_output=False)
    router = adapter(
        [
            {"path": "tests/test_existing.py", "content": "def test_existing():\n    assert True\n"},
            proposal("return sum(items)"),
        ],
        [
            {
                "path": "tests/test_acceptance.py",
                "content": "from pricing import total\ndef test_total():\n    assert total([2, 3]) == 5\n",
            }
        ],
        settings=settings,
    )
    result = solve(tmp_path, "fix pricing total", router, max_tokens=20000)
    assert result.success, result.as_dict()
    assert router.dual.fast.calls == 2 and router.dual.deep.calls == 1
    feedback = router.dual.deep.messages[0][-1]["content"]
    assert "reproducer must be a new tests/test_*.py file (got: tests/test_existing.py)" in feedback
    context = json.loads(router.dual.deep.messages[0][1]["content"])
    assert context["existing_tests"] == ["tests/test_existing.py"]


def test_non_failing_reproducer_falls_back_to_deep(tmp_path):
    (tmp_path / "pricing.py").write_text("def total(items):\n    return sum(items) + 1\n")
    from early_agi.config import Settings

    settings = Settings(structured_output=False)
    router = adapter(
        [
            {"path": "tests/test_passing.py", "content": "def test_passes():\n    assert True\n"},
            proposal("return sum(items)"),
        ],
        [
            {
                "path": "tests/test_acceptance.py",
                "content": "from pricing import total\ndef test_total():\n    assert total([2, 3]) == 5\n",
            }
        ],
        settings=settings,
    )
    result = solve(tmp_path, "fix pricing total", router, max_tokens=20000)
    assert result.success, result.as_dict()
    assert router.dual.fast.calls == 2 and router.dual.deep.calls == 1
    feedback = router.dual.deep.messages[0][-1]["content"]
    assert "acceptance baseline passed" in feedback


def test_live_request_max_tokens_capped_at_4096(tmp_path):
    setup_repo(tmp_path)
    router = adapter([proposal("return sum(items)")])
    router.accounting.max_tokens = 30000
    result = solve(tmp_path, "fix pricing total", router, max_tokens=30000)
    assert result.success, result.as_dict()
    assert router.dual.fast.kwargs[0]["max_tokens"] == 4096


def test_decc_mode_escalates_on_attempt1_fast_capability_stall_and_trace_parity(tmp_path):
    setup_repo(tmp_path)
    # Provide 3 fast answers: 1 for reproducer, 2 for tool steps in attempt 0
    fast_answers = [
        {
            "path": "tests/test_acceptance.py",
            "content": "from pricing import total\ndef test_total():\n    assert total([2, 3]) == 5\n",
        },  # reproducer
        "not json",  # tool step 0
        {"root_cause": "no-op step", "done": False, "actions": []},  # tool step 1
    ]
    router = adapter(
        fast_answers,
        [proposal("return sum(items)")],
    )
    settings = Settings(learning_mode="decc", structured_output=False)
    result = solve(
        tmp_path,
        "fix pricing total",
        router,
        max_attempts=3,
        max_tokens=20000,
        settings=settings,
    )
    assert result.success, result.as_dict()
    assert result.attempts == 2 and result.rollbacks == 1
    # With reproducer, fast is called 3 times (reproducer + 2 tool steps in attempt 0)
    assert router.dual.fast.calls == 3 and router.dual.deep.calls == 1
    with ColdSink(tmp_path / ".netron/sink.sqlite3") as sink:
        trace = sink.trace(result.run_id)
    assert trace["totals"]["rollbacks"] == result.rollbacks == 1
    assert any(e["directive"] == "SHIFT_COORDINATE" and not e["rollback"] for e in trace["events"])


def test_decc_mode_area_law_patch_failure_stays_fast_and_preserves_rollback_parity(tmp_path):
    setup_repo(tmp_path)
    router = adapter(
        [proposal("return 0"), proposal("return sum(items)")],
    )
    result = solve(
        tmp_path,
        "fix pricing total",
        router,
        max_attempts=3,
        max_tokens=20000,
        settings=Settings(learning_mode="decc"),
    )
    assert result.success, result.as_dict()
    assert result.attempts == 2 and result.rollbacks == 1
    assert router.dual.fast.calls == 2 and router.dual.deep.calls == 0
    with ColdSink(tmp_path / ".netron/sink.sqlite3") as sink:
        trace = sink.trace(result.run_id)
    assert trace["totals"]["rollbacks"] == result.rollbacks == 1
    recalls = [e for e in trace["events"] if e["directive"] == "RECALL_SINK"]
    assert recalls and all(not e["rollback"] for e in recalls)


def test_duplicate_read_lines_injects_step_error_and_bails_out_to_deep_in_decc(tmp_path):
    setup_repo(tmp_path)
    read_same = {
        "root_cause": "reading pricing.py",
        "done": False,
        "actions": [{"tool": "read_lines", "arguments": {"path": "pricing.py", "start": 1, "end": 100}}],
    }
    # Provide 4 fast answers: 1 for reproducer, 3 for tool steps in attempt 0
    fast_answers = [
        {
            "path": "tests/test_acceptance.py",
            "content": "from pricing import total\ndef test_total():\n    assert total([2, 3]) == 5\n",
        },  # reproducer
        read_same,
        read_same,
        read_same,  # 3 tool steps
    ]
    router = adapter(
        fast_answers,
        [proposal("return sum(items)")],
    )
    settings = Settings(learning_mode="decc", structured_output=False)
    result = solve(
        tmp_path,
        "fix pricing total",
        router,
        max_attempts=3,
        max_tokens=20000,
        settings=settings,
    )
    assert result.success, result.as_dict()
    assert result.attempts == 2 and result.rollbacks == 1
    # With reproducer, fast is called 4 times (reproducer + 3 tool steps in attempt 0)
    assert router.dual.fast.calls == 4 and router.dual.deep.calls == 1
    # With TurnState, check the last user message of the 4th fast call (index 3)
    fourth_fast_user = json.loads(router.dual.fast.messages[3][-1]["content"])
    expected_msg = "already read pricing.py:1-100 in this attempt; inspect another file or apply_hunk"
    assert fourth_fast_user["observations"][-1] == {"step_error": expected_msg}
    with ColdSink(tmp_path / ".netron/sink.sqlite3") as sink:
        trace = sink.trace(result.run_id)
    assert trace["totals"]["rollbacks"] == result.rollbacks == 1
