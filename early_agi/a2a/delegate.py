"""Explicit outbound delegation; returned patches are untrusted until verified."""

from __future__ import annotations

import asyncio
import uuid
from urllib.parse import urlparse

from early_agi.operators.registry import WRITE, OperatorSpec

_PURE_QUOTIENT_CALLS = frozenset(
    {
        "abs",
        "all",
        "any",
        "bool",
        "dict",
        "enumerate",
        "float",
        "int",
        "len",
        "list",
        "max",
        "min",
        "range",
        "round",
        "set",
        "sorted",
        "str",
        "sum",
        "tuple",
        "zip",
    }
)
_FORBIDDEN_QUOTIENT_CALLS = frozenset(
    {"eval", "exec", "compile", "open", "__import__", "getattr", "setattr", "delattr", "input", "breakpoint"}
)


def validate_quotient_capabilities(artifact, registry=None) -> None:
    """Reject executable side effects and unapproved operator calls on import."""

    import ast

    source = artifact.get("source")
    if not isinstance(source, str):
        raise ValueError("quotient source is missing")
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom, ast.Global, ast.Nonlocal, ast.With, ast.AsyncWith)):
            raise ValueError(f"forbidden quotient capability: {type(node).__name__}")
        if not isinstance(node, ast.Call):
            continue
        if isinstance(node.func, ast.Name):
            name = node.func.id
        elif isinstance(node.func, ast.Attribute):
            name = node.func.attr
        else:
            raise ValueError("forbidden computed quotient call")
        if name in _FORBIDDEN_QUOTIENT_CALLS or name in {"system", "popen", "run", "Popen"}:
            raise ValueError(f"forbidden quotient capability: {name}")
        if name in _PURE_QUOTIENT_CALLS:
            continue
        if registry is None or name not in registry:
            raise ValueError(f"unapproved quotient operator: {name}")
        spec = registry.operator(name)
        if str(spec.kind).upper() not in {"READ", "VERIFY"} or spec.writes:
            raise ValueError(f"quotient operator is not read-only: {name}")


class A2ADelegateOperator:
    def __init__(self, workspace, *, allowed_urls, allow_writes=False, httpx_client=None, quotient_keys=None):
        self.workspace = workspace
        self.allowed_urls = frozenset(url.rstrip("/") for url in allowed_urls)
        self.allow_writes = allow_writes
        self.httpx_client = httpx_client
        self.quotient_keys = {str(kid): bytes(key) for kid, key in dict(quotient_keys or {}).items()}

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
            if self.quotient_keys:
                from .signing import b64url_decode, verify_detached

                response = await http.get(url + "/.well-known/agent-card.json")
                response.raise_for_status()
                protected = response.headers.get("X-JWS-Protected", "")
                try:
                    import json

                    kid = str(json.loads(b64url_decode(protected))["kid"])
                except Exception as exc:
                    from .signing import SignatureError

                    raise SignatureError("missing or malformed AgentCard JWS") from exc
                if kid not in self.quotient_keys:
                    from .signing import SignatureError

                    raise SignatureError("JWS key id mismatch")
                verify_detached(
                    response.content,
                    {
                        "protected": protected,
                        "signature": response.headers.get("X-JWS-Signature", ""),
                    },
                    key=self.quotient_keys[kid],
                    kid=kid,
                )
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

    def import_quotient(self, package, graph, *, registry=None):
        """Verify JWS + capabilities before placing a quotient in L1 quarantine."""

        from .signing import SignatureError, b64url_decode, verify_artifact

        if not isinstance(package, dict) or not isinstance(package.get("jws"), dict):
            raise SignatureError("malformed signed quotient package")
        protected = package["jws"].get("protected")
        try:
            import json

            header = json.loads(b64url_decode(protected))
            kid = str(header["kid"])
        except Exception as exc:
            raise SignatureError("malformed JWS protected header") from exc
        if kid not in self.quotient_keys:
            raise SignatureError("JWS key id mismatch")
        artifact = verify_artifact(package, key=self.quotient_keys[kid], kid=kid)
        validate_quotient_capabilities(artifact, registry)
        return graph.import_quotient(artifact)

    @staticmethod
    def promote_quotient(node_hash, certificate, graph, *, target_src, target_types=None):
        return graph.promote_quarantined(
            node_hash,
            certificate,
            target_src=target_src,
            target_types=target_types,
        )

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
