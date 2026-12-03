"""Warm pytest processes for cooperative verification, not a security sandbox.

Only JSON crosses process boundaries. A crashed/timed-out worker is discarded.
Use NETRON_DISABLE_WORKER_POOL=1 for fresh-interpreter isolation from arbitrary
mutations of baseline modules, native libraries, signals or background resources.
"""

from __future__ import annotations

import atexit
import contextlib
import importlib
import json
import math
import os
import queue
import shlex
import signal
import struct
import subprocess
import sys
import tempfile
import threading
from pathlib import Path

MAX_FRAME = 1024 * 1024


def _exact(stream, size):
    data = bytearray()
    while len(data) < size:
        chunk = stream.read(size - len(data))
        if not chunk:
            raise EOFError("worker pipe closed")
        data.extend(chunk)
    return bytes(data)


def _read(stream):
    size = struct.unpack("!I", _exact(stream, 4))[0]
    if size > MAX_FRAME:
        raise ValueError("worker message too large")
    value = json.loads(_exact(stream, size))
    if not isinstance(value, dict):
        raise ValueError("expected worker object")
    return value


def _packet(value):
    body = json.dumps(value, ensure_ascii=True).encode()
    if len(body) > MAX_FRAME:
        raise ValueError("worker message too large")
    return struct.pack("!I", len(body)) + body


def _send(stream, packet):
    view = memoryview(packet)
    while view:
        count = stream.write(view)
        if count is None or count <= 0:
            raise OSError("worker pipe write failed")
        view = view[count:]
    stream.flush()


def _write(stream, value):
    _send(stream, _packet(value))


class WorkerFailure(RuntimeError):
    """Worker bootstrap failed, rather than a pool lifecycle misuse."""


def _stop(proc):
    if os.name == "nt":
        # kill() alone does not terminate descendants on Windows.
        with contextlib.suppress(OSError, subprocess.SubprocessError):
            subprocess.run(
                ["taskkill", "/PID", str(proc.pid), "/T", "/F"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=10,
            )
    else:
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(proc.pid, signal.SIGKILL)
    with contextlib.suppress(OSError):
        proc.kill()
    with contextlib.suppress(subprocess.TimeoutExpired):
        proc.wait(timeout=10)
    for stream in (proc.stdin, proc.stdout):
        if stream:
            stream.close()


class _Worker:
    def __init__(self, environment):
        self.messages = queue.Queue()
        self._close_lock = threading.Lock()
        self._closed = False
        self.proc = subprocess.Popen(
            [sys.executable, "-m", __name__, "--worker"],
            cwd=tempfile.gettempdir(),
            env=environment,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            start_new_session=os.name != "nt",
            bufsize=0,
        )
        self.reader = threading.Thread(target=self._receive, daemon=True)
        self.reader.start()
        self.sender = None

    def ready(self):
        try:
            if self.messages.get(timeout=60) != {"ready": True}:
                raise WorkerFailure("verification worker startup failed")
        except queue.Empty as exc:
            raise WorkerFailure("verification worker startup timed out") from exc

    def exchange(self, packet, timeout):
        def send():
            try:
                _send(self.proc.stdin, packet)
            except (OSError, ValueError) as exc:
                self.messages.put(exc)

        self.sender = threading.Thread(target=send, daemon=True)
        self.sender.start()
        response = self.messages.get(timeout=timeout)
        if isinstance(response, Exception):
            raise WorkerFailure(str(response))
        if (
            type(response.get("returncode")) is not int
            or not isinstance(response.get("stdout"), str)
            or not isinstance(response.get("stderr"), str)
            or response.get("verification_mode") not in {"pytest_full", "direct_fast"}
            or type(response.get("retire", False)) is not bool
        ):
            raise WorkerFailure("invalid verification reply")
        self.sender.join(timeout=1)
        if self.sender.is_alive():
            raise WorkerFailure("worker replied before request write completed")
        return response

    def _receive(self):
        try:
            while True:
                self.messages.put(_read(self.proc.stdout))
        except (OSError, ValueError, EOFError) as exc:
            self.messages.put(exc)

    def close(self):
        with self._close_lock:
            if self._closed:
                return
            self._closed = True
            _stop(self.proc)
            self.reader.join(timeout=10)
            if self.sender is not None:
                self.sender.join(timeout=10)


class VerificationWorkerPool:
    """Thread-safe lazy checkout; timeout covers execution, not initial boot.

    Each process owns at most one pytest invocation at a time. Failed workers
    leave an empty slot which is replaced on the next checkout. close() kills
    active workers as well as idle ones; submissions after close are rejected.
    """

    def __init__(self, max_workers=2):
        if isinstance(max_workers, bool) or not isinstance(max_workers, int) or max_workers < 1:
            raise ValueError("max_workers must be an integer >= 1")
        self._slots = queue.Queue()
        for _ in range(max_workers):
            self._slots.put(None)
        self._lock = threading.RLock()
        self._workers = set()
        self._closed = False
        atexit.register(self.close)
        # Spawned multiprocessing workers use their own finalizer registry.
        from multiprocessing.util import Finalize

        self._finalizer = Finalize(self, self.close, exitpriority=10)

    def run(self, root, paths=(), *, timeout_s=180, allow_direct=False):
        if isinstance(timeout_s, bool) or not math.isfinite(timeout_s) or timeout_s <= 0:
            raise ValueError("timeout_s must be positive and finite")
        # Validate/encode before checking out a worker: caller errors must not
        # destroy a healthy process or be mislabeled candidate crashes.
        packet = _packet(
            {
                "root": str(Path(root).resolve()),
                "paths": list(paths),
                "environment": dict(os.environ),
                "allow_direct": bool(allow_direct),
            }
        )
        while True:
            with self._lock:
                if self._closed:
                    raise RuntimeError("verification pool is closed")
            try:
                worker = self._slots.get(timeout=0.1)
                break
            except queue.Empty:
                continue
        try:
            fresh = False
            with self._lock:
                if self._closed:
                    raise RuntimeError("verification pool is closed")
                if worker is None:
                    env = dict(os.environ)
                    package_root = str(Path(__file__).resolve().parents[3])
                    inherited = [
                        str(Path(p).resolve()) for p in env.get("PYTHONPATH", "").split(os.pathsep) if p
                    ]
                    env["PYTHONPATH"] = os.pathsep.join([package_root, *inherited])
                    env["PYTHONDONTWRITEBYTECODE"] = "1"
                    worker = _Worker(env)
                    self._workers.add(worker)
                    fresh = True
            # Never hold the pool lifecycle lock while awaiting child I/O.
            if fresh:
                worker.ready()
            response = worker.exchange(packet, timeout_s)
            if response.pop("retire", False):
                self._discard(worker)
                worker = None
            return response
        except queue.Empty:
            if worker:
                self._discard(worker)
                worker = None
            return {
                "returncode": None,
                "stdout": "",
                "stderr": f"pytest timed out after {timeout_s}s",
                "verification_mode": "pytest_full",
            }
        except (OSError, EOFError, WorkerFailure) as exc:
            if worker:
                self._discard(worker)
                worker = None
            return {
                "returncode": -1,
                "stdout": "",
                "stderr": f"pytest worker crashed: {type(exc).__name__}",
                "verification_mode": "pytest_full",
            }
        except BaseException:
            # Includes cancellation/KeyboardInterrupt: never reuse a busy child
            # whose unread response could masquerade as the next task's result.
            if worker:
                self._discard(worker)
                worker = None
            raise
        finally:
            self._slots.put(worker)

    def _discard(self, worker):
        with self._lock:
            self._workers.discard(worker)
        worker.close()

    def close(self):
        with self._lock:
            self._closed = True
            workers, self._workers = self._workers, set()
        for worker in workers:
            worker.close()
        atexit.unregister(self.close)
        self._finalizer.cancel()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


_default = None
_default_lock = threading.Lock()


def shared_pool():
    global _default
    with _default_lock:
        if _default is None or _default._closed:
            _default = VerificationWorkerPool()
        return _default


def _explicit_plugins(args, environment):
    """Internal no:cacheprovider/no:debugging switches do not opt into autoload."""
    try:
        options = [*args, *shlex.split(environment.get("PYTEST_ADDOPTS", ""))]
    except ValueError:
        return True  # Let pytest report malformed options with normal behavior.
    return bool(environment.get("PYTEST_PLUGINS")) or any(
        arg == "-p" or (arg.startswith("-p") and len(arg) > 2) for arg in options
    )


def _preload_pytest(pytest):
    """Resolve lazy builtins and entry-point plugins once, outside any workspace.

    Full collect-only initialization warms more than importing pytest alone.
    Never promote imports after candidate execution into the trusted baseline.
    """
    with tempfile.TemporaryDirectory(prefix="netron-pytest-boot-") as root, tempfile.TemporaryFile() as log:
        saved = (os.dup(1), os.dup(2))
        # Workspace-relative CLI plugins/options must be resolved at task time,
        # not during neutral-directory startup.
        options = {
            key: os.environ.pop(key) for key in ("PYTEST_ADDOPTS", "PYTEST_PLUGINS") if key in os.environ
        }
        try:
            sys.stdout.flush()
            sys.stderr.flush()
            os.dup2(log.fileno(), 1)
            os.dup2(log.fileno(), 2)
            status = int(
                pytest.main(
                    [
                        "--collect-only",
                        "-q",
                        "-c",
                        os.devnull,
                        "--rootdir",
                        root,
                        "--confcutdir",
                        root,
                        "-p",
                        "no:cacheprovider",
                        "-p",
                        "no:debugging",
                        root,
                    ]
                )
            )
            if status not in (0, 5):
                raise WorkerFailure("pytest plugin initialization failed")
        finally:
            os.environ.update(options)
            sys.stdout.flush()
            sys.stderr.flush()
            os.dup2(saved[0], 1)
            os.dup2(saved[1], 2)
            os.close(saved[0])
            os.close(saved[1])


def _worker_main():
    # Boot from a neutral cwd before introducing candidate imports.
    import code  # noqa: F401 -- pin stdlib before candidate code.py can shadow it
    import gc
    import warnings

    import pytest

    sys.dont_write_bytecode = True
    protocol = os.fdopen(os.dup(sys.stdout.fileno()), "wb", buffering=0)
    from .direct_runner import eligible
    from .direct_runner import run as direct_run

    _preload_pytest(pytest)
    baseline_modules = dict(sys.modules)
    baseline_env = dict(os.environ)
    baseline_path = list(sys.path)
    baseline_importers = dict(sys.path_importer_cache)
    baseline_argv = list(sys.argv)
    baseline_filters = list(warnings.filters)
    baseline_prefix = sys.pycache_prefix
    neutral = os.getcwd()
    _write(protocol, {"ready": True})
    while True:
        try:
            request = _read(sys.stdin.buffer)
        except EOFError:
            break
        verification_mode = "pytest_full"
        before_threads = set(threading.enumerate())
        # dont_write_bytecode prevents writes, not stale bytecode reads. A new
        # empty cache namespace prevents accepting timestamp-valid old pycs.
        with (
            tempfile.TemporaryDirectory(prefix="netron-worker-cache-") as bytecode,
            tempfile.TemporaryFile() as output,
            tempfile.TemporaryFile() as errors,
        ):
            saved = (os.dup(1), os.dup(2))
            try:
                sys.stdout.flush()
                sys.stderr.flush()
                os.dup2(output.fileno(), 1)
                os.dup2(errors.fileno(), 2)
                os.environ.clear()
                os.environ.update(request["environment"])
                os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
                if not _explicit_plugins(request["paths"], request["environment"]):
                    os.environ["PYTEST_DISABLE_PLUGIN_AUTOLOAD"] = "1"
                sys.pycache_prefix = bytecode
                os.chdir(request["root"])
                sys.path[:] = [*baseline_path, request["root"]]
                sys.argv[:] = ["pytest"]
                direct_files = (
                    eligible(request["root"], request["paths"], request["environment"])
                    if request.get("allow_direct")
                    else None
                )
                verification_mode = "direct_fast" if direct_files else "pytest_full"
                if direct_files:
                    status = direct_run(direct_files)
                else:
                    status = int(
                        pytest.main(
                            [
                                "-q",
                                "--tb=short",
                                "-p",
                                "no:cacheprovider",
                                "-p",
                                "no:debugging",
                                *request["paths"],
                            ]
                        )
                    )
            except BaseException as exc:
                status = -1
                print(f"worker exception: {type(exc).__name__}", file=sys.stderr)
            finally:
                sys.stdout.flush()
                sys.stderr.flush()
                os.dup2(saved[0], 1)
                os.dup2(saved[1], 2)
                os.close(saved[0])
                os.close(saved[1])
                os.chdir(neutral)
                sys.path[:] = baseline_path
                sys.argv[:] = baseline_argv
                os.environ.clear()
                os.environ.update(baseline_env)
                for name in set(sys.modules) - baseline_modules.keys():
                    sys.modules.pop(name, None)
                sys.modules.update(baseline_modules)
                sys.dont_write_bytecode = True
                sys.pycache_prefix = baseline_prefix
                warnings.filters[:] = baseline_filters
                sys.path_importer_cache.clear()
                sys.path_importer_cache.update(baseline_importers)
                importlib.invalidate_caches()
                gc.collect()
            texts = []
            for stream in (output, errors):
                stream.seek(0, 2)
                stream.seek(max(0, stream.tell() - 16000))
                texts.append(stream.read().decode("utf-8", errors="replace")[-4000:])
        _write(
            protocol,
            {
                "returncode": status,
                "verification_mode": verification_mode,
                "stdout": texts[0],
                "stderr": texts[1],
                "retire": bool(set(threading.enumerate()) - before_threads),
            },
        )
    protocol.close()


if __name__ == "__main__":
    if sys.argv[1:] != ["--worker"]:
        raise SystemExit("internal entrypoint: --worker required")
    _worker_main()
