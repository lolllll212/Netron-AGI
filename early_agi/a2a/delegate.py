"""Explicit outbound delegation; returned patches are untrusted until verified."""

from __future__ import annotations

import asyncio
import uuid
from urllib.parse import urlparse

from early_agi.operators.registry import WRITE, OperatorSpec


class A2ADelegateOperator:
    def __init__(self, workspace, *, allowed_urls, allow_writes=False, httpx_client=None):
        self.workspace = workspace
        self.allowed_urls = frozenset(url.rstrip("/") for url in allowed_urls)
        self.allow_writes = allow_writes
        self.httpx_client = httpx_client

    async def delegate(self, url, task):
        import httpx
        from a2a.client import A2ACardResolver, ClientConfig, ClientFactory
        from a2a.types import Message, Part, Role, SendMessageRequest, TaskState
        from google.protobuf.json_format import MessageToDict

        url = url.rstrip("/")
        if url not in self.allowed_urls or urlparse(url).scheme not in {"http", "https"}:
            raise ValueError("specialist URL is not locally allowlisted")
        if len(task) > 32000:
            raise ValueError("subtask exceeds local policy")
        own_client = self.httpx_client is None
        http = self.httpx_client or httpx.AsyncClient(timeout=60, follow_redirects=False)
        try:
            factory = ClientFactory(ClientConfig(httpx_client=http, streaming=False))
            # Resolve the card but pin every interface to the approved origin.
            card = await A2ACardResolver(http, url).get_agent_card()
            origin = urlparse(url)
            if any(
                (urlparse(i.url).scheme, urlparse(i.url).netloc) != (origin.scheme, origin.netloc)
                for i in card.supported_interfaces
            ):
                raise ValueError("specialist card redirects outside approved origin")
            client = factory.create(card)
            message = Message(message_id=str(uuid.uuid4()), role=Role.ROLE_USER, parts=[Part(text=task)])
            result = None
            try:
                async for event in client.send_message(SendMessageRequest(message=message)):
                    if event.HasField("task"):
                        result = event.task
            finally:
                await client.close()
            if result is None or result.status.state != TaskState.TASK_STATE_COMPLETED:
                return {"status": "failed", "constraints": ["specialist task did not complete"]}
            for artifact in result.artifacts:
                for part in artifact.parts:
                    if part.HasField("data"):
                        data = MessageToDict(part.data)
                        if isinstance(data, dict) and "edits" in data:
                            return self.workspace.apply_patch(data["edits"], allow_writes=self.allow_writes)
            return {"status": "failed", "constraints": ["specialist returned no patch artifact"]}
        finally:
            if own_client:
                await http.aclose()

    def __call__(self, *, url, task):
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return asyncio.run(self.delegate(url, task))
        raise RuntimeError("use await delegate() inside an async event loop")

    def register(self, registry, name="a2a_delegate"):
        return registry.register(
            OperatorSpec(
                name,
                self,
                kind=WRITE,
                reads=frozenset({"*"}),
                writes=frozenset({"*"}),
                description="Delegate and gate a specialist patch",
            )
        )
