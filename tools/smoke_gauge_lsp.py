"""Install a built wheel in a clean venv and exercise its actual stdio executable.

Usage: python tools/smoke_gauge_lsp.py dist/early_agi-VERSION-py3-none-any.whl
Only pip dependency installation uses the network; protocol checks are offline.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import subprocess
import venv
from pathlib import Path
from tempfile import TemporaryDirectory


def frame(value):
    body = json.dumps(value).encode()
    return f"Content-Length: {len(body)}\r\n\r\n".encode() + body


def decode(data):
    stream = io.BytesIO(data)
    result = []
    while line := stream.readline():
        assert line.startswith(b"Content-Length: "), data
        length = int(line.split(b":", 1)[1])
        assert stream.readline() == b"\r\n"
        body = stream.read(length)
        assert len(body) == length
        result.append(json.loads(body))
    return result


def smoke(wheel):
    wheel = Path(wheel).resolve(strict=True)
    with TemporaryDirectory(prefix="gauge-wheel-smoke-") as tmp:
        root = Path(tmp)
        env_path = root / "venv"
        venv.EnvBuilder(with_pip=True).create(env_path)
        scripts = env_path / ("Scripts" if os.name == "nt" else "bin")
        python = scripts / ("python.exe" if os.name == "nt" else "python")
        executable = scripts / ("early-agi-gauge-lsp.exe" if os.name == "nt" else "early-agi-gauge-lsp")
        env = {k: v for k, v in os.environ.items() if k not in {"PYTHONPATH", "PYTHONHOME"}}
        subprocess.run(
            [str(python), "-m", "pip", "install", str(wheel)], cwd=root, env=env, check=True, timeout=180
        )
        # Prove the wheel contains both modules, with neither optional stack imported.
        subprocess.run(
            [
                str(python),
                "-I",
                "-c",
                "import sys; import early_agi.gauge.lsp; import early_agi.backends.thrml_backend; "
                "assert 'jax' not in sys.modules and 'thrml' not in sys.modules",
            ],
            cwd=root,
            env=env,
            check=True,
            timeout=20,
        )
        subprocess.run([str(executable), "--help"], cwd=root, env=env, check=True, timeout=20)
        uri = "file:///not-on-disk.gauge"
        messages = [
            {"jsonrpc": "2.0", "method": "initialize", "id": 1, "params": {}},
            {"jsonrpc": "2.0", "method": "initialized", "params": {}},
            {
                "jsonrpc": "2.0",
                "method": "textDocument/didOpen",
                "params": {
                    "textDocument": {"uri": uri, "languageId": "gauge", "version": 1, "text": "scale L0 ->"}
                },
            },
            {"jsonrpc": "2.0", "method": "shutdown", "id": 2},
            {"jsonrpc": "2.0", "method": "exit"},
        ]
        run = subprocess.run(
            [str(executable)],
            input=b"".join(map(frame, messages)),
            capture_output=True,
            cwd=root,
            env=env,
            timeout=20,
        )
        assert run.returncode == 0, run.stderr
        replies = decode(run.stdout)
        assert len(replies) == 3, replies
        assert replies[0]["result"]["capabilities"]["positionEncoding"] == "utf-16"
        assert replies[1]["params"]["diagnostics"][0]["severity"] == 1
        assert replies[2]["id"] == 2 and replies[2]["result"] is None
        assert not (root / ".netron").exists()
    print("Installed-wheel Gauge LSP smoke passed (no optional sampler imports)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wheel", type=Path)
    smoke(parser.parse_args().wheel)


if __name__ == "__main__":
    main()
