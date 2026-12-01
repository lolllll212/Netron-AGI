"""Framed stdio protocol and parser/checker diagnostics; no model or VM."""

import io
import json
import os
import subprocess
import sys
from pathlib import Path

from early_agi.gauge.lsp import _EOF, GaugeLanguageServer, _position, _read, diagnostics, serve

VALID = (Path(__file__).resolve().parents[1] / "examples/netron_solve.gauge").read_text()
URI = "file:///never-read.gauge"


def message(method, params=None, **extra):
    return {"jsonrpc": "2.0", "method": method, "params": params or {}, **extra}


def frame(value):
    raw = json.dumps(value, ensure_ascii=True).encode()
    return f"Content-Length: {len(raw)}\r\n\r\n".encode() + raw


def test_lifecycle_diagnostics_changes_close_and_utf16():
    server = GaugeLanguageServer()
    assert server.handle(message("shutdown", id=0))[0]["error"]["code"] == -32002
    caps = server.handle(message("initialize", id=1))[0]["result"]["capabilities"]
    assert caps["textDocumentSync"]["change"] == 1
    opened = server.handle(
        message("textDocument/didOpen", {"textDocument": {"uri": URI, "version": 1, "text": "scale L0 ->"}})
    )
    assert opened[0]["params"]["diagnostics"][0]["severity"] == 1
    changed = server.handle(
        message(
            "textDocument/didChange",
            {"textDocument": {"uri": URI, "version": 2}, "contentChanges": [{"text": VALID}]},
        )
    )
    assert changed[0]["params"]["diagnostics"] == []
    assert (
        server.handle(
            message(
                "textDocument/didChange",
                {"textDocument": {"uri": URI, "version": 1}, "contentChanges": [{"text": "bad"}]},
            )
        )
        == []
    )
    assert diagnostics("scale L1 -> L0")[0]["source"] == "gauge"
    assert _position("a😀z", 1, 3) == {"line": 0, "character": 3}
    assert _position("x\n", 2, 1) == {"line": 1, "character": 0}
    assert (
        server.handle(message("textDocument/didClose", {"textDocument": {"uri": URI}}))[0]["params"][
            "diagnostics"
        ]
        == []
    )
    assert not server.documents
    assert server.handle(message("unknown", id=7))[0]["error"]["code"] == -32601
    assert server.handle(message("shutdown", id=8))[0]["result"] is None
    server.handle(message("exit"))
    assert server.exited


def test_framed_subprocess_stdout_is_protocol_only(tmp_path):
    requests = [
        message("initialize", id=1),
        message("initialized"),
        message(
            "textDocument/didOpen",
            {"textDocument": {"uri": URI, "version": 1, "text": VALID}},
        ),
        message("shutdown", id=2),
        message("exit"),
    ]
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([str(Path(__file__).resolve().parents[1]), *sys.path])
    result = subprocess.run(
        [sys.executable, "-m", "early_agi.gauge.lsp"],
        input=b"".join(map(frame, requests)),
        capture_output=True,
        cwd=tmp_path,
        env=env,
        timeout=20,
    )
    assert result.returncode == 0, result.stderr
    stream = io.BytesIO(result.stdout)
    replies = []
    while (reply := _read(stream)) is not _EOF:
        replies.append(reply)
    assert len(replies) == 3
    assert replies[1]["params"]["diagnostics"] == []
    assert list(tmp_path.iterdir()) == []


def test_bad_frames_and_exit_without_shutdown(capsys):
    assert serve(io.BytesIO(b"Content-Length: 999999999\r\n\r\n"), io.BytesIO()) == 1
    assert serve(io.BytesIO(b"Content-Length: 5\r\n\r\n{}"), io.BytesIO()) == 1
    assert serve(io.BytesIO(frame(message("exit"))), io.BytesIO()) == 1
    assert "LSP" in capsys.readouterr().err


def test_default_imports_do_not_load_optional_sampler():
    code = "import sys; import early_agi.backends; import early_agi.gauge.lsp; assert 'jax' not in sys.modules; assert 'thrml' not in sys.modules"
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, timeout=20)
    assert result.returncode == 0, result.stderr


def test_invalid_json_and_null_do_not_terminate_session():
    invalid = b"Content-Length: 1\r\n\r\n{"
    requests = (
        invalid
        + frame(None)
        + frame([])
        + frame({"jsonrpc": "2.0"})
        + frame(message("initialize", id=1))
        + frame(message("shutdown", id=2))
        + frame(message("exit"))
    )
    writer = io.BytesIO()
    assert serve(io.BytesIO(requests), writer) == 0
    output = io.BytesIO(writer.getvalue())
    responses = []
    while (response := _read(output)) is not _EOF:
        responses.append(response)
    assert [r["error"]["code"] for r in responses[:4]] == [-32700, -32600, -32600, -32600]
    assert responses[4]["id"] == 1 and responses[5]["result"] is None


def test_bad_request_types_do_not_change_lifecycle():
    server = GaugeLanguageServer()
    assert server.handle(message("initialize")) == []
    assert not server.initialized
    assert server.handle(message("initialize", id=[]))[0]["error"]["code"] == -32600
    assert not server.initialized
    server.handle(message("initialize", id=1))
    server.handle(message("shutdown"))
    assert not server.stopping
    assert (
        server.handle({"jsonrpc": "2.0", "method": "unknown", "params": [], "id": 2})[0]["error"]["code"]
        == -32602
    )


def test_deep_parser_errors_and_memory_limits_are_contained(monkeypatch):
    import early_agi.gauge.lsp as lsp

    def nested(_):
        raise RecursionError("nested source")

    monkeypatch.setattr(lsp, "check_program", nested)
    server = GaugeLanguageServer()
    server.handle(message("initialize", id=1))

    def opened(uri, text=VALID, version=1):
        return server.handle(
            message("textDocument/didOpen", {"textDocument": {"uri": uri, "version": version, "text": text}})
        )

    result = opened(URI)
    assert "nesting" in result[0]["params"]["diagnostics"][0]["message"]
    assert opened(URI, "old", 0) == []
    assert server.documents[URI][0] == 1
    monkeypatch.setattr(lsp, "MAX_DOCUMENTS", 1)
    assert opened(URI + "2") == []
    assert len(server.documents) == 1
    server.handle(message("textDocument/didClose", {"textDocument": {"uri": URI}}))
    assert opened(URI, version=True) == []
    assert opened(URI, text="\ud800") == []
    assert not server.documents
    monkeypatch.setattr(lsp, "MAX_DOCUMENT_BYTES", 3)
    assert opened(URI) == []
    assert not server.documents


def test_invalid_unicode_uri_and_request_id_do_not_break_framing():
    requests = [
        message("initialize", id="\ud800"),
        message("textDocument/didOpen", {"textDocument": {"uri": "\ud800", "version": 1, "text": VALID}}),
        message("shutdown", id=2),
        message("exit"),
    ]
    writer = io.BytesIO()
    assert serve(io.BytesIO(b"".join(map(frame, requests))), writer) == 0
    stream = io.BytesIO(writer.getvalue())
    assert _read(stream)["id"] == "\ud800"
    assert _read(stream)["id"] == 2


def test_transport_rejects_ambiguous_headers_and_recovers_duplicate_json():
    for headers in (
        b"Content-Length: +2\r\n",
        b"Content-Length: 1_0\r\n",
        b"Content-Length: 2\r\ncontent-length: 2\r\n",
        b"Content-Length: 2\r\nContent-Type: application/vscode-jsonrpc; charset=utf-16\r\n",
    ):
        assert serve(io.BytesIO(headers + b"\r\n{}"), io.BytesIO()) == 1
    duplicate = b'{"jsonrpc":"2.0","method":"initialize","id":1,"id":2}'
    packet = f"Content-Length: {len(duplicate)}\r\n\r\n".encode() + duplicate
    writer = io.BytesIO()
    assert (
        serve(
            io.BytesIO(
                packet
                + frame(message("initialize", id=3))
                + frame(message("shutdown", id=4))
                + frame(message("exit"))
            ),
            writer,
        )
        == 0
    )
    assert _read(io.BytesIO(writer.getvalue()))["error"]["code"] == -32700


def test_fragmented_reads_and_short_writes_preserve_frames():
    class FragmentedReader(io.BytesIO):
        def read(self, size=-1):
            return super().read(min(size, 3))

    class ShortWriter(io.BytesIO):
        def write(self, data):
            return super().write(data[:5])

    writer = ShortWriter()
    data = b"".join(
        frame(message(method, **args))
        for method, args in (("initialize", {"id": 1}), ("shutdown", {"id": 2}), ("exit", {}))
    )
    assert serve(FragmentedReader(data), writer) == 0
    output = io.BytesIO(writer.getvalue())
    assert _read(output)["id"] == 1
    assert _read(output)["id"] == 2
    assert _read(output) is _EOF


def test_cli_help_version_and_invalid_options_are_fast():
    for args, status in ((["--help"], 0), (["--version"], 0), (["--no-such-option"], 2)):
        result = subprocess.run(
            [sys.executable, "-m", "early_agi.gauge.lsp", *args], input=b"", capture_output=True, timeout=20
        )
        assert result.returncode == status, result.stderr


def test_real_parser_diagnostic_utf16_and_installed_version():
    from early_agi import __version__

    issue = diagnostics("scale 😀")[0]
    assert issue["range"] == {"start": {"line": 0, "character": 6}, "end": {"line": 0, "character": 8}}
    server = GaugeLanguageServer()
    assert server.handle(message("initialize", id=1))[0]["result"]["serverInfo"]["version"] == __version__
