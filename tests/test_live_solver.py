"""Live orchestration tested exclusively with in-memory mocked clients."""

import json

import pytest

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

    def chat(self, messages, **kwargs):
        self.calls += 1
        self.messages.append(messages)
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


def adapter(fast, deep=(), usage=USAGE, prices=PRICES, cap=None):
    return LiveAdapter(
        DualTierRouter(FakeClient("fast", fast, usage), FakeClient("deep", deep, usage)),
        Accounting(("fast", "deep"), 20000, 10, prices, cap),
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
    router = adapter(
        ["not json", {"actions": [{"tool": "bogus", "arguments": {}}]}],
        [proposal("return sum(items)")],
    )
    result = solve(tmp_path, "fix pricing total", router, max_tokens=20000)
    assert result.success, result.as_dict()
    assert router.dual.fast.calls == 2 and router.dual.deep.calls == 1
    assert result.requests == 3 and result.tokens == 90 and result.rollbacks == 1
    first, second = (json.loads(call[1]["content"]) for call in router.dual.fast.messages)
    assert first != second
    assert first["observations"] == []
    assert second["observations"][-1]["step_error"].startswith("malformed model tool/JSON response")
    assert first["baseline"]["assertion"]
    deep_prompt = json.loads(router.dual.deep.messages[0][1]["content"])
    errors = [o["step_error"] for o in deep_prompt["observations"] if "step_error" in o]
    assert len(errors) == 2
    assert "malformed tool actions" in errors[1]
    with ColdSink(tmp_path / ".netron/sink.sqlite3") as sink:
        directives = [e["directive"] for e in sink.trace(result.run_id)["events"]]
    assert "RECALL_SINK" in directives and "SHIFT_COORDINATE" in directives


def test_recoverable_hunk_miss_feeds_back_without_rollback(tmp_path):
    setup_repo(tmp_path)
    miss = {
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
    second = json.loads(router.dual.fast.messages[1][1]["content"])
    assert second["observations"][-1]["result"]["step_error"] == "hunk must match exactly once"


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
    router = adapter([])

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
    assert result["actions"] == [{"tool": "read_lines", "arguments": {"path": "pricing.py"}}]
    assert router.accounting.tokens == 30


def test_xml_tool_call_fallback_parses_and_coerces_integers():
    router = adapter([])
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
    router = adapter([])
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
