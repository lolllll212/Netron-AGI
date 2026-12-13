"""Official A2A v1.0 routes with local-policy governed execution."""

from __future__ import annotations

import asyncio
import hmac
import json
import threading

from a2a.server.agent_execution import AgentExecutor
from a2a.server.request_handlers import DefaultRequestHandler
from a2a.server.routes.agent_card_routes import create_agent_card_routes
from a2a.server.routes.jsonrpc_routes import create_jsonrpc_routes
from a2a.server.routes.rest_routes import create_rest_routes
from a2a.server.tasks import InMemoryTaskStore, TaskUpdater
from a2a.types import Part, Task, TaskState, TaskStatus
from google.protobuf.json_format import MessageToDict, ParseDict
from google.protobuf.struct_pb2 import Value
from starlette.applications import Starlette
from starlette.middleware import Middleware
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.responses import JSONResponse, Response
from starlette.routing import Route

from early_agi.bridge.workspace import PolicyCapExceeded, Workspace
from early_agi.mcp.tools import GovernanceTools

from .card import agent_card


def data_part(data):
    return Part(data=ParseDict(data, Value()))


class GovernedExecutor(AgentExecutor):
    def __init__(self, tools):
        self.tools = tools
        self.lock = asyncio.Lock()

    def operate(self, command):
        workspace = self.tools.workspace
        skill = command.get("skill", "entanglement-audit")
        if skill == "entanglement-audit":
            return {"status": "completed", "audit": self.tools.scan(str(workspace.root))}
        if skill == "governed-code-repair":
            if "gauge" in command:
                result = self.tools.run_gauge(command["gauge"], str(workspace.root), self.tools.allow_writes)
                blocked = not self.tools.allow_writes and any(
                    "writ" in str(v).lower() or "isolat" in str(v).lower()
                    for v in result.get("violations", [])
                )
                return {
                    **result,
                    "status": "input-required"
                    if blocked
                    else "failed"
                    if result.get("violations") or any(v != "pass" for v in result.get("gates", {}).values())
                    else "completed",
                }
            return workspace.apply_patch(command.get("edits", {}), allow_writes=self.tools.allow_writes)
        if skill == "counterfactual-branch-race":
            # A2A peers supply candidates; there is deliberately no hidden golden
            # repair or model call. Each counterfactual uses the same local gates.
            import tempfile

            candidates = command.get("candidates", [])
            if not candidates or len(candidates) > 4:
                return {"status": "rejected", "constraints": ["supply 1..4 candidate edit maps"]}
            if not self.tools.allow_writes:
                return {"status": "input-required", "constraints": ["local --allow-writes approval required"]}
            from concurrent.futures import ThreadPoolExecutor

            def candidate(item):
                index, edits = item
                with tempfile.TemporaryDirectory(prefix="netron-a2a-branch-") as tmp:
                    workspace.copy_to(tmp)
                    result = Workspace(tmp).apply_patch(edits, allow_writes=True)
                    return index, result

            with ThreadPoolExecutor(max_workers=2) as pool:
                results = list(pool.map(candidate, enumerate(candidates)))
            verdicts = [{"index": index, "status": result["status"]} for index, result in results]
            green = [index for index, result in results if result["status"] == "completed"]
            if green:
                winner = green[0]
                return {
                    **workspace.apply_patch(candidates[winner], allow_writes=True),
                    "winner": winner,
                    "branches": verdicts,
                }
            return {
                "status": "failed",
                "constraints": ["no candidate passed all gates"],
                "branches": verdicts,
                "rolled_back": True,
            }
        return {"status": "rejected", "constraints": ["unsupported skill"]}

    async def execute(self, context, event_queue):
        updater = TaskUpdater(event_queue, context.task_id, context.context_id)
        if not context.current_task:
            await event_queue.enqueue_event(
                Task(
                    id=context.task_id,
                    context_id=context.context_id,
                    status=TaskStatus(state=TaskState.TASK_STATE_SUBMITTED),
                    history=[context.message],
                )
            )
        await updater.start_work()
        try:
            command = json.loads(context.get_user_input())
            if not isinstance(command, dict):
                raise ValueError("task must be a JSON object")
        except (ValueError, TypeError):
            await updater.reject(updater.new_agent_message([Part(text="task must be a JSON command")]))
            return
        async with self.lock:
            workspace = self.tools.workspace
            canceled = threading.Event()

            def work():
                # One cooperating-process transaction spans probe, verification,
                # commit and cancellation rollback. Other bridge requests cannot
                # have their writes inadvertently undone by this task's cleanup.
                with workspace.transaction():
                    before = workspace.snapshot("A2A task start", run_id=context.task_id)
                    try:
                        result = self.operate(command)
                        if canceled.is_set() or result.get("status") in {"failed", "error"}:
                            workspace.rollback(before)
                            result["rolled_back"] = True
                        return result
                    except BaseException:
                        workspace.rollback(before)
                        raise

            worker = asyncio.create_task(asyncio.to_thread(work))
            try:
                result = await asyncio.shield(worker)
            except asyncio.CancelledError:
                # Join an uninterruptible verifier thread BEFORE reporting cancel.
                canceled.set()
                await worker
                raise
            except PolicyCapExceeded as exc:
                result = {"status": "input-required", "constraints": [str(exc)]}
            except Exception as exc:
                result = {
                    "status": "failed",
                    "constraints": [f"{type(exc).__name__}: {str(exc)[:300]}"],
                    "rolled_back": True,
                }
            state = result.get("status")
            if state in {"error", "halted"}:
                state = "failed" if result.get("violations") else "completed"
            if state not in {"completed", "input-required", "rejected", "failed"}:
                state = "failed"
            await updater.add_artifact([data_part(result)], name="netron-governance-result")
            method = {
                "completed": updater.complete,
                "failed": updater.failed,
                "input-required": updater.requires_input,
                "rejected": updater.reject,
            }[state]
            await method()

    async def cancel(self, context, event_queue):
        await TaskUpdater(event_queue, context.task_id, context.context_id).cancel()


class LocalKeyMiddleware(BaseHTTPMiddleware):
    def __init__(self, app, key):
        super().__init__(app)
        self.key = key

    async def dispatch(self, request, call_next):
        if request.url.path != "/.well-known/agent-card.json" and not hmac.compare_digest(
            request.headers.get("X-Netron-Key", ""), self.key
        ):
            return JSONResponse({"error": "local API key required"}, status_code=401)
        return await call_next(request)


def create_app(
    repo_path,
    *,
    base_url="http://127.0.0.1:8766",
    api_key=None,
    allow_writes=False,
    sink_path=None,
    user_id=None,
    agent_id=None,
    executor=None,
    signing_key=None,
    signing_kid="netron-local",
    signing_alg="HS256",
):
    tools = GovernanceTools(
        repo_path, sink_path=sink_path, user_id=user_id, agent_id=agent_id, allow_writes=allow_writes
    )
    card = agent_card(base_url, require_key=bool(api_key))
    executor = executor or GovernedExecutor(tools)
    handler = DefaultRequestHandler(executor, InMemoryTaskStore(), card)
    routes = []
    if signing_key is not None:
        from .signing import jcs_bytes, sign_detached

        key = signing_key.encode("utf-8") if isinstance(signing_key, str) else bytes(signing_key)

        async def signed_card(_request):
            payload = jcs_bytes(MessageToDict(card, preserving_proto_field_name=True))
            envelope = sign_detached(payload, key=key, kid=signing_kid, alg=signing_alg)
            return Response(
                payload,
                media_type="application/json",
                headers={
                    "X-JWS-Protected": envelope["protected"],
                    "X-JWS-Signature": envelope["signature"],
                },
            )

        routes.append(Route("/.well-known/agent-card.json", signed_card, methods=["GET"]))
    routes.extend(
        [
            *create_agent_card_routes(card),
            *create_jsonrpc_routes(handler, "/rpc"),
            *create_rest_routes(handler),
        ]
    )
    middleware = [Middleware(LocalKeyMiddleware, key=api_key)] if api_key else []
    app = Starlette(routes=routes, middleware=middleware)
    app.state.executor = executor
    app.state.signing_kid = signing_kid if signing_key is not None else None
    return app
