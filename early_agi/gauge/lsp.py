"""Dependency-free Gauge diagnostics LSP over framed JSON-RPC stdio.

Full-document synchronization only; never reads URIs from disk, executes Gauge,
opens a database, loads a model, or writes protocol logs to stdout.
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import BinaryIO

from .. import __version__
from .checker import check_program
from .span import GaugeSyntaxError, Span

MAX_MESSAGE = 4 * 1024 * 1024
MAX_DOCUMENTS = 64
MAX_DOCUMENT_BYTES = 16 * 1024 * 1024
_EOF = object()


def _error(request_id, code, message):
    return {"jsonrpc": "2.0", "id": request_id, "error": {"code": code, "message": message}}


def _reject_constant(value):
    raise ValueError(f"Non-finite JSON number: {value}")


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate JSON key")
        result[key] = value
    return result


class BodyError(ValueError):
    """A fully consumed but invalid body; the next frame is still readable."""


def _position(text: str, line: int, col: int) -> dict:
    return _line_position([line.removesuffix("\r") for line in text.split("\n")], line, col)


def _line_position(lines, line, col):
    index = max(0, min(line - 1, len(lines) - 1))
    prefix = lines[index][: max(0, col - 1)]
    return {"line": index, "character": len(prefix.encode("utf-16-le")) // 2}


def diagnostics(text: str) -> list[dict]:
    """Translate parser/checker spans from 1-based code points to LSP UTF-16."""
    try:
        issues = [(i.message, i.span, 1 if i.level == "error" else 2) for i in check_program(text).issues]
    except GaugeSyntaxError as exc:
        issues = [(exc.message, exc.span, 1)]
    except RecursionError:
        issues = [("Document nesting exceeds Gauge analysis limit", Span(), 1)]
    lines = [line.removesuffix("\r") for line in text.split("\n")]
    return [
        {
            "range": {
                "start": _line_position(lines, span.line, span.col),
                "end": _line_position(lines, span.end_line, span.end_col),
            },
            "severity": severity,
            "source": "gauge",
            "message": message[:2000],
        }
        for message, span, severity in issues[:100]
    ]


class GaugeLanguageServer:
    def __init__(self):
        self.documents: dict[str, tuple[int, str]] = {}
        self.initialized = False
        self.stopping = False
        self.exited = False

    def handle(self, message) -> list[dict]:
        if not isinstance(message, dict):
            return [_error(None, -32600, "Invalid Request")]
        request_id = message.get("id")
        request = "id" in message

        def result(value):
            return [{"jsonrpc": "2.0", "id": request_id, "result": value}] if request else []

        def error(code, text):
            return (
                [{"jsonrpc": "2.0", "id": request_id, "error": {"code": code, "message": text}}]
                if request
                else []
            )

        if message.get("jsonrpc") != "2.0" or not isinstance(message.get("method"), str):
            return [_error(request_id if type(request_id) in (str, int) else None, -32600, "Invalid Request")]
        if request and type(request_id) not in (str, int):
            return [_error(None, -32600, "Invalid request id")]
        method = message["method"]
        params = message.get("params", {})
        if params is None:
            params = {}
        if not isinstance(params, dict):
            return error(-32602, "Expected object params")
        if method == "exit":
            if request:
                return error(-32600, "exit must be a notification")
            self.exited = True
            return []
        if method == "initialize":
            if not request:
                return []
            if self.initialized or self.stopping:
                return error(-32600, "Already initialized")
            self.initialized = True
            return result(
                {
                    "capabilities": {
                        "positionEncoding": "utf-16",
                        "textDocumentSync": {"openClose": True, "change": 1},
                    },
                    "serverInfo": {"name": "gauge-lsp", "version": __version__},
                }
            )
        if not self.initialized:
            return error(-32002, "Server not initialized")
        if method == "shutdown":
            if not request:
                return []
            self.stopping = True
            self.documents.clear()
            return result(None)
        if self.stopping:
            return error(-32600, "Server is shutting down")
        if method in {"initialized", "$/cancelRequest", "$/setTrace"}:
            return error(-32600, "Expected notification") if request else []
        if method not in {"textDocument/didOpen", "textDocument/didChange", "textDocument/didClose"}:
            return error(-32601, "Method not found")
        if request:
            return error(-32600, "Document sync methods must be notifications")
        document = params.get("textDocument")
        if not isinstance(document, dict) or not isinstance(document.get("uri"), str):
            return error(-32602, "Expected textDocument URI")
        uri = document["uri"]
        try:
            if not uri or len(uri.encode("utf-8")) > 8192:
                return []
        except UnicodeError:
            return []
        if method == "textDocument/didClose":
            self.documents.pop(uri, None)
            return [self._publish(uri, [])]
        version = document.get("version")
        if type(version) is not int:
            return error(-32602, "Expected document version")
        if method == "textDocument/didOpen":
            if uri in self.documents:
                return []
            if len(self.documents) >= MAX_DOCUMENTS:
                return error(-32602, "Too many open documents")
            text = document.get("text")
        else:
            if uri not in self.documents or version <= self.documents[uri][0]:
                return []
            changes = params.get("contentChanges", [])
            if not isinstance(changes, list) or not changes:
                return error(-32602, "Expected full-document changes")
            if any(not isinstance(c, dict) or "range" in c for c in changes):
                return error(-32602, "Only full-document synchronization supported")
            text = changes[-1].get("text")
        try:
            size = len(text.encode("utf-8")) if isinstance(text, str) else MAX_MESSAGE + 1
        except UnicodeError:
            return error(-32602, "Invalid document Unicode")
        if size > MAX_MESSAGE:
            return error(-32602, "Invalid or oversized document")
        total = sum(len(t.encode("utf-8")) for u, (_, t) in self.documents.items() if u != uri)
        if total + size > MAX_DOCUMENT_BYTES:
            return error(-32602, "Open document memory limit exceeded")
        self.documents[uri] = (version, text)
        return [self._publish(uri, diagnostics(text), version)]

    @staticmethod
    def _publish(uri, issues, version=None):
        params = {"uri": uri, "diagnostics": issues}
        if version is not None:
            params["version"] = version
        return {"jsonrpc": "2.0", "method": "textDocument/publishDiagnostics", "params": params}


def _read(stream: BinaryIO):
    headers = {}
    size = 0
    while True:
        line = stream.readline(8193)
        if not line and size == 0:
            return _EOF
        size += len(line)
        if not line or size > 8192:
            raise ValueError("Incomplete or oversized LSP header")
        if line in (b"\r\n", b"\n"):
            break
        name, sep, value = line.partition(b":")
        if not sep:
            raise ValueError("Invalid LSP header")
        name = name.strip().lower()
        if name in headers:
            raise ValueError("Duplicate LSP header")
        headers[name] = value.strip()
    length_header = headers.get(b"content-length", b"")
    if not length_header.isdigit() or len(length_header) > 10:
        raise ValueError("Content-Length must be an unsigned decimal byte count")
    content_type = headers.get(b"content-type", b"").lower().replace(b" ", b"")
    if b"charset=" in content_type and content_type.split(b"charset=", 1)[1] not in (b"utf-8", b"utf8"):
        raise ValueError("Only UTF-8 LSP content is supported")
    length = int(length_header)
    if not 0 <= length <= MAX_MESSAGE:
        raise ValueError("Invalid Content-Length")
    chunks = bytearray()
    while len(chunks) < length:
        chunk = stream.read(length - len(chunks))
        if not chunk:
            raise ValueError("Incomplete LSP body")
        chunks.extend(chunk)
    try:
        return json.loads(
            chunks.decode("utf-8"),
            parse_constant=_reject_constant,
            object_pairs_hook=_unique_object,
        )
    except (ValueError, UnicodeError, RecursionError) as exc:
        raise BodyError("Invalid JSON body") from exc


def serve(reader: BinaryIO, writer: BinaryIO) -> int:
    server = GaugeLanguageServer()
    try:
        while not server.exited:
            try:
                message = _read(reader)
                responses = None
            except BodyError:
                responses = [_error(None, -32700, "Parse error")]
                message = None
            if message is _EOF:
                return 0 if server.stopping else 1
            for response in responses if responses is not None else server.handle(message):
                data = json.dumps(response, ensure_ascii=True, separators=(",", ":")).encode("utf-8")
                packet = f"Content-Length: {len(data)}\r\n\r\n".encode("ascii") + data
                view = memoryview(packet)
                while view:
                    written = writer.write(view)
                    if written is None or written <= 0:
                        raise OSError("Unable to write LSP frame")
                    view = view[written:]
                writer.flush()
    except (ValueError, UnicodeError, OSError, RecursionError) as exc:
        print(f"Gauge LSP: {exc}", file=sys.stderr)
        return 1
    return 0 if server.stopping else 1


def main(argv=None):
    parser = argparse.ArgumentParser(description="Gauge diagnostics LSP over stdio (no program execution)")
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    parser.parse_args(argv)
    return serve(sys.stdin.buffer, sys.stdout.buffer)


if __name__ == "__main__":
    raise SystemExit(main())
