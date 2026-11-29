"""Official A2A SDK handoffs over ASGI: no network listeners or external calls."""
# ruff: noqa: E402

import asyncio
import json
import uuid

import pytest

pytest.importorskip("a2a")
httpx = pytest.importorskip("httpx")
from a2a.client import ClientConfig, ClientFactory
from a2a.server.agent_execution import AgentExecutor
from a2a.server.tasks import TaskUpdater
from a2a.types import Message, Part, Role, SendMessageRequest, Task, TaskState, TaskStatus
from google.protobuf.json_format import MessageToDict, ParseDict

from early_agi.a2a.card import agent_card
from early_agi.a2a.delegate import A2ADelegateOperator
from early_agi.a2a.server import create_app, data_part
from early_agi.bridge.workspace import Workspace
from early_agi.core.cold_sink import ColdSink
from early_agi.operators.registry import OperatorRegistry


def repo(path):
    (path / "sample_mod.py").write_text("def value():\n    return 0\n")
    (path / "test_sample_mod.py").write_text(
        "from sample_mod import value\ndef test_value():\n    assert value() == 1\n"
    )


async def send(http, command, binding="JSONRPC", task_id=None):
    factory = ClientFactory(
        ClientConfig(httpx_client=http, streaming=False, supported_protocol_bindings=[binding])
    )
    client = await factory.create_from_url("http://test")
    request = SendMessageRequest(
        message=Message(
            message_id=str(uuid.uuid4()),
            task_id=task_id or "",
            role=Role.ROLE_USER,
            parts=[Part(text=json.dumps(command))],
        )
    )
    result = None
    try:
        async for event in client.send_message(request):
            if event.HasField("task"):
                result = event.task
    finally:
        await client.close()
    assert result is not None
    return result


@pytest.mark.parametrize("binding", ["JSONRPC", "HTTP+JSON"])
def test_card_audit_and_write_gating(tmp_path, binding):
    repo(tmp_path)
    app = create_app(tmp_path, base_url="http://test")

    async def run():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as http:
            response = await http.get("/.well-known/agent-card.json")
            card = ParseDict(response.json(), type(agent_card())())
            assert {i.protocol_binding for i in card.supported_interfaces} == {"JSONRPC", "HTTP+JSON"}
            assert all(i.protocol_version == "1.0" for i in card.supported_interfaces)
            assert {s.id for s in card.skills} == {
                "governed-code-repair",
                "entanglement-audit",
                "counterfactual-branch-race",
            }
            audit = await send(http, {"skill": "entanglement-audit"}, binding)
            assert audit.status.state == TaskState.TASK_STATE_COMPLETED, audit
            blocked = await send(
                http,
                {"skill": "governed-code-repair", "edits": {"sample_mod.py": "x=1"}, "allow_writes": True},
                binding,
            )
            assert blocked.status.state == TaskState.TASK_STATE_INPUT_REQUIRED, blocked
            rejected = await send(http, {"skill": "unsupported"}, binding)
            assert rejected.status.state == TaskState.TASK_STATE_REJECTED, rejected

    asyncio.run(run())
    assert "return 0" in (tmp_path / "sample_mod.py").read_text()


def test_failed_patch_clean_rollback_and_success_receipt(tmp_path):
    repo(tmp_path)
    app = create_app(tmp_path, base_url="http://test", allow_writes=True)

    async def run():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as http:
            failed = await send(
                http, {"skill": "governed-code-repair", "edits": {"sample_mod.py": "syntax error !!!"}}
            )
            assert failed.status.state == TaskState.TASK_STATE_FAILED, failed
            assert "return 0" in (tmp_path / "sample_mod.py").read_text()
            good = await send(
                http,
                {"skill": "governed-code-repair", "edits": {"sample_mod.py": "def value():\n    return 1\n"}},
            )
            assert good.status.state == TaskState.TASK_STATE_COMPLETED, good
            data = MessageToDict(good.artifacts[0].parts[0].data)
            assert "return 1" in data["diff"]
            with ColdSink(tmp_path / ".netron/sink.sqlite3") as sink:
                assert sink.get(data["receipt"], verify=True).kind == "verified_patch"

    asyncio.run(run())


class Specialist(AgentExecutor):
    def __init__(self, edits):
        self.edits = edits

    async def execute(self, context, event_queue):
        await event_queue.enqueue_event(
            Task(
                id=context.task_id,
                context_id=context.context_id,
                status=TaskStatus(state=TaskState.TASK_STATE_SUBMITTED),
            )
        )
        updater = TaskUpdater(event_queue, context.task_id, context.context_id)
        await updater.start_work()
        await updater.add_artifact([data_part({"edits": self.edits})])
        await updater.complete()

    async def cancel(self, context, event_queue):
        await TaskUpdater(event_queue, context.task_id, context.context_id).cancel()


@pytest.mark.parametrize(
    "content,expected", [("bad python!!", "failed"), ("def value():\n    return 1\n", "completed")]
)
def test_delegate_verifies_specialist_artifact(tmp_path, content, expected):
    repo(tmp_path)
    app = create_app(tmp_path, base_url="http://test", executor=Specialist({"sample_mod.py": content}))
    workspace = Workspace(tmp_path)

    async def run():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as http:
            delegate = A2ADelegateOperator(
                workspace, allowed_urls=["http://test"], allow_writes=True, httpx_client=http
            )
            registry = OperatorRegistry()
            assert delegate.register(registry).mutates
            result = await delegate.delegate("http://test", "repair value()")
            assert result["status"] == expected, result
            with pytest.raises(ValueError, match="allowlisted"):
                await delegate.delegate("http://unapproved", "repair")

    asyncio.run(run())
    assert (tmp_path / "sample_mod.py").read_text() == (
        content if expected == "completed" else "def value():\n    return 0\n"
    )


def test_api_key_and_path_traversal(tmp_path):
    repo(tmp_path)
    app = create_app(tmp_path, base_url="http://test", api_key="local-test-key", allow_writes=True)

    async def run():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as http:
            card = (await http.get("/.well-known/agent-card.json")).json()
            assert card["securitySchemes"]["localKey"]["apiKeySecurityScheme"]["name"] == "X-Netron-Key"
            assert (await http.post("/rpc", json={})).status_code == 401
            http.headers["X-Netron-Key"] = "local-test-key"
            failed = await send(http, {"skill": "governed-code-repair", "edits": {"../escaped.py": "x=1"}})
            assert failed.status.state == TaskState.TASK_STATE_FAILED, failed
            assert not (tmp_path.parent / "escaped.py").exists()

    asyncio.run(run())


def test_cancel_waits_for_worker_and_restores_before_canceled(tmp_path):
    """Actual SDK cancel request; a late worker write cannot survive cancellation."""
    import threading

    from a2a.types import CancelTaskRequest, SendMessageConfiguration

    from early_agi.a2a.server import GovernedExecutor
    from early_agi.mcp.tools import GovernanceTools

    repo(tmp_path)
    started, finish = threading.Event(), threading.Event()

    class SlowExecutor(GovernedExecutor):
        def operate(self, command):
            started.set()
            assert finish.wait(10)
            (tmp_path / "sample_mod.py").write_text("late worker mutation")
            return {"status": "completed"}

    executor = SlowExecutor(GovernanceTools(tmp_path, allow_writes=True))
    app = create_app(tmp_path, base_url="http://test", executor=executor)

    async def run():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as http:
            client = await ClientFactory(ClientConfig(httpx_client=http, streaming=False)).create_from_url(
                "http://test"
            )
            task_id = None
            async for event in client.send_message(
                SendMessageRequest(
                    message=Message(
                        message_id=str(uuid.uuid4()), role=Role.ROLE_USER, parts=[Part(text="{}")]
                    ),
                    configuration=SendMessageConfiguration(return_immediately=True),
                )
            ):
                if event.HasField("task"):
                    task_id = event.task.id
            assert await asyncio.to_thread(started.wait, 5)
            cancel = asyncio.create_task(client.cancel_task(CancelTaskRequest(id=task_id)))
            await asyncio.sleep(0.02)
            finish.set()
            result = await asyncio.wait_for(cancel, 10)
            assert result.status.state == TaskState.TASK_STATE_CANCELED, result
            await client.close()

    asyncio.run(run())
    assert "return 0" in (tmp_path / "sample_mod.py").read_text()


def test_counterfactual_candidates_are_isolated_and_winner_verified(tmp_path):
    repo(tmp_path)
    app = create_app(tmp_path, base_url="http://test", allow_writes=True)

    async def run():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as http:
            result = await send(
                http,
                {
                    "skill": "counterfactual-branch-race",
                    "candidates": [
                        {"sample_mod.py": "def value():\n    return -1\n"},
                        {"sample_mod.py": "def value():\n    return 1\n"},
                    ],
                },
            )
            assert result.status.state == TaskState.TASK_STATE_COMPLETED, result
            data = MessageToDict(result.artifacts[0].parts[0].data)
            assert data["winner"] == 1
            assert [b["status"] for b in data["branches"]] == ["failed", "completed"]

    asyncio.run(run())
    assert "return 1" in (tmp_path / "sample_mod.py").read_text()
