"""Actual pipe-connected subprocesses: isolation, hard recovery and cleanup."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest

from early_agi.core.race_parts.worker_pool import VerificationWorkerPool
from early_agi.operators.dark_state import run_pytest


def workspace(root, value):
    root.mkdir(parents=True, exist_ok=True)
    (root / "pricing").mkdir(exist_ok=True)
    (root / "pricing" / "__init__.py").write_text("")
    (root / "pricing" / "cart.py").write_text(f"def total():\n    return {value}\n")
    (root / "code.py").write_text("raise RuntimeError('shadow stdlib code')\n")
    (root / "test_cart.py").write_text(
        f"from pricing.cart import total\ndef test_value():\n    assert total() == {value}\n"
    )
    return root


def test_reuse_isolation_same_names_same_workspace_and_windows_cleanup():
    with TemporaryDirectory() as tmp:
        with VerificationWorkerPool(1) as pool:
            first = workspace(Path(tmp) / "a", 1)
            assert pool.run(first)["returncode"] == 0
            pid = next(iter(pool._workers)).proc.pid
            second = workspace(Path(tmp) / "b", 2)
            assert pool.run(second)["returncode"] == 0
            workspace(first, 3)
            assert pool.run(first)["returncode"] == 0
            assert next(iter(pool._workers)).proc.pid == pid
            assert not list(Path(tmp).rglob("*.pyc"))
        assert not pool._workers
    assert not Path(tmp).exists()


def test_timeout_crash_and_replacement(tmp_path):
    good = workspace(tmp_path / "good", 1)
    hang = tmp_path / "hang"
    hang.mkdir()
    (hang / "test_hang.py").write_text("def test_hang():\n    while True: pass\n")
    crash = tmp_path / "crash"
    crash.mkdir()
    (crash / "test_crash.py").write_text("import os\ndef test_crash():\n    os._exit(1)\n")
    with VerificationWorkerPool(1) as pool:
        assert pool.run(good)["returncode"] == 0
        timed = pool.run(hang, timeout_s=0.5)
        assert timed["returncode"] is None and "timed out" in timed["stderr"]
        assert pool.run(good)["returncode"] == 0
        result = pool.run(crash)
        assert result["returncode"] == -1 and "crashed" in result["stderr"]
        assert pool.run(good)["returncode"] == 0


def test_parallel_checkout_close_and_environment_reset(tmp_path, monkeypatch):
    roots = [workspace(tmp_path / str(i), i) for i in range(4)]
    with VerificationWorkerPool(2) as pool:
        with ThreadPoolExecutor(4) as executor:
            results = list(executor.map(pool.run, roots))
        assert all(r["returncode"] == 0 for r in results), results
        assert len(pool._workers) == 2
        processes = [worker.proc for worker in pool._workers]
        mutate = tmp_path / "mutate"
        mutate.mkdir()
        (mutate / "test_env.py").write_text(
            "import os\ndef test_env():\n    os.environ['NETRON_TEST_LEAK'] = 'bad'\n"
        )
        assert pool.run(mutate)["returncode"] == 0
        (mutate / "test_env.py").write_text(
            "import os\ndef test_env():\n    assert 'NETRON_TEST_LEAK' not in os.environ\n"
        )
        assert pool.run(mutate)["returncode"] == 0
    assert all(p.poll() is not None for p in processes)
    with pytest.raises(RuntimeError, match="closed"):
        pool.run(roots[0])


def test_gate_disable_and_explicit_opt_out(tmp_path, monkeypatch):
    root = workspace(tmp_path, 7)
    from early_agi.core.race_parts import worker_pool

    def forbidden():
        raise AssertionError("must use cold subprocess")

    monkeypatch.setattr(worker_pool, "shared_pool", forbidden)
    assert run_pytest(root, use_worker_pool=False)["passed"] is True
    monkeypatch.setenv("NETRON_DISABLE_WORKER_POOL", "1")
    assert run_pytest(root)["passed"] is True


@pytest.mark.parametrize("executor", ["thread", "process"])
def test_four_branch_race_two_workers_cleans_sandboxes(tmp_path, executor):
    from early_agi.bench.fixtures import builtin_fixtures
    from early_agi.bench.gates import write_workspace
    from early_agi.core.branch_race import RaceConfig, RaceFixtureSpec, run_branch_race
    from early_agi.core.race_parts import worker_pool

    fixture = builtin_fixtures()[0]
    root = write_workspace(fixture, tmp_path / "source")
    sandboxes = tmp_path / "sandboxes"
    config = RaceConfig(
        fixture=RaceFixtureSpec.from_fixture(fixture),
        branches=("a", "b", "c", "d"),
        executor=executor,
        max_workers=2,
        mera_path=str(tmp_path / "mera.sqlite3"),
    )
    try:
        result = run_branch_race(
            source_root=root, config=config, sink_path=tmp_path / "sink.sqlite3", sandbox_parent=sandboxes
        )
        assert result.executor == executor
        assert result.ok
        assert not list(sandboxes.iterdir())
        assert len(result.pruned_hashes) == 3
    finally:
        if executor == "thread":
            # A shared pool outlives a race, but explicit application shutdown works.
            with worker_pool._default_lock:
                if worker_pool._default:
                    worker_pool._default.close()
                    worker_pool._default = None


def test_interrupt_discards_busy_worker_and_next_task_is_fresh(tmp_path, monkeypatch):
    from early_agi.core.race_parts import worker_pool

    root = workspace(tmp_path, 1)
    with VerificationWorkerPool(1) as pool:
        assert pool.run(root)["returncode"] == 0
        worker = next(iter(pool._workers))
        original = worker_pool._Worker.exchange

        def interrupt(*args):
            raise KeyboardInterrupt

        monkeypatch.setattr(worker_pool._Worker, "exchange", interrupt)
        with pytest.raises(KeyboardInterrupt):
            pool.run(root)
        assert worker.proc.poll() is not None
        assert not pool._workers
        monkeypatch.setattr(worker_pool._Worker, "exchange", original)
        assert pool.run(root)["returncode"] == 0
        assert next(iter(pool._workers)).proc.pid != worker.proc.pid


def test_close_unblocks_active_and_queued_calls(tmp_path):
    import threading
    import time

    root = workspace(tmp_path, 1)
    (root / "test_cart.py").write_text("def test_wait():\n    while True: pass\n")
    pool = VerificationWorkerPool(1)
    with ThreadPoolExecutor(2) as executor:
        active = executor.submit(pool.run, root)
        deadline = time.monotonic() + 10
        while not pool._workers and time.monotonic() < deadline:
            time.sleep(0.01)
        queued = executor.submit(pool.run, root)
        closer = threading.Thread(target=pool.close)
        closer.start()
        closer.join(timeout=10)
        assert not closer.is_alive(), "close must not wait for worker boot/task completion"
        assert active.result(timeout=10)["returncode"] == -1
        with pytest.raises(RuntimeError, match="closed"):
            queued.result(timeout=10)


def test_stale_existing_bytecode_is_not_read(tmp_path):
    import os
    import py_compile

    root = workspace(tmp_path, 1)
    target = root / "pricing" / "cart.py"
    py_compile.compile(str(target), doraise=True)
    stamp = target.stat()
    target.write_text("def total():\n    return 2\n")
    os.utime(target, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
    (root / "test_cart.py").write_text(
        "from pricing.cart import total\ndef test_value():\n    assert total() == 2\n"
    )
    with VerificationWorkerPool(1) as pool:
        result = pool.run(root)
        assert result["returncode"] == 0, result


def test_failed_boot_is_structured_and_recovers(tmp_path, monkeypatch):
    from early_agi.core.race_parts import worker_pool

    root = workspace(tmp_path, 1)
    original = worker_pool._Worker.ready

    def failed(_):
        raise worker_pool.WorkerFailure("bad boot")

    with VerificationWorkerPool(1) as pool:
        monkeypatch.setattr(worker_pool._Worker, "ready", failed)
        assert pool.run(root)["returncode"] == -1
        assert not pool._workers
        monkeypatch.setattr(worker_pool._Worker, "ready", original)
        assert pool.run(root)["returncode"] == 0


def test_framing_partial_io_and_closed_shared_pool():
    import io

    from early_agi.core.race_parts import worker_pool

    class Partial(io.BytesIO):
        def read(self, n=-1):
            return super().read(min(n, 2))

        def write(self, data):
            return super().write(data[:2])

    stream = Partial()
    worker_pool._write(stream, {"x": "😀"})
    stream.seek(0)
    assert worker_pool._read(stream) == {"x": "😀"}
    first = worker_pool.shared_pool()
    first.close()
    second = worker_pool.shared_pool()
    assert first is not second
    second.close()


@pytest.mark.skipif(__import__("os").name == "nt", reason="POSIX pipe-backpressure regression")
def test_blocked_request_write_is_covered_by_timeout(tmp_path, monkeypatch):
    import os
    import signal
    import time

    root = workspace(tmp_path, 1)
    with VerificationWorkerPool(1) as pool:
        assert pool.run(root)["returncode"] == 0
        proc = next(iter(pool._workers)).proc
        # Stop a ready child so it cannot drain its pipe; exceed pipe capacity.
        os.kill(proc.pid, signal.SIGSTOP)
        monkeypatch.setenv("NETRON_LARGE_REQUEST", "x" * 200000)
        start = time.monotonic()
        result = pool.run(root, timeout_s=0.3)
        assert result["returncode"] is None
        assert time.monotonic() - start < 5
        assert proc.poll() is not None
        monkeypatch.delenv("NETRON_LARGE_REQUEST")
        assert pool.run(root)["returncode"] == 0


def test_plugins_preloaded_once_but_explicit_request_still_works(tmp_path, monkeypatch):
    import os

    site = tmp_path / "plugins"
    site.mkdir()
    marker = tmp_path / "plugin-hooks.txt"
    (site / "warm_plugin.py").write_text(
        "import os\nfrom pathlib import Path\n"
        "def pytest_configure(config):\n"
        "    with Path(os.environ['NETRON_PLUGIN_MARKER']).open('a') as f: f.write('x')\n"
    )
    info = site / "warm_plugin-0.0.dist-info"
    info.mkdir()
    (info / "METADATA").write_text("Metadata-Version: 2.1\nName: warm_plugin\nVersion: 0.0\n")
    (info / "entry_points.txt").write_text("[pytest11]\nwarm_plugin = warm_plugin\n")
    monkeypatch.setenv("PYTHONPATH", str(site) + os.pathsep + os.environ.get("PYTHONPATH", ""))
    monkeypatch.setenv("NETRON_PLUGIN_MARKER", str(marker))
    monkeypatch.delenv("PYTEST_DISABLE_PLUGIN_AUTOLOAD", raising=False)
    root = workspace(tmp_path / "workspace", 1)
    (root / "test_warm.py").write_text(
        "import sys\ndef test_warm():\n    assert 'warm_plugin' in sys.modules\n"
        "    assert '_pytest.runner' in sys.modules\n    assert 'pluggy' in sys.modules\n"
    )
    with VerificationWorkerPool(1) as pool:
        for _ in range(2):
            result = pool.run(root)
            assert result["returncode"] == 0, result
        assert marker.read_text() == "x", "plugin hooks should run only during boot without explicit -p"
        result = pool.run(root, ["-p", "warm_plugin"])
        assert result["returncode"] == 0, result
        assert marker.read_text() == "xx"
        assert not list(root.rglob(".pytest_cache"))


def test_plugin_autoload_policy_recognizes_external_options():
    from early_agi.core.race_parts.worker_pool import _explicit_plugins

    assert not _explicit_plugins(["tests/test_cart.py"], {})
    assert _explicit_plugins(["-p", "plugin"], {})
    assert _explicit_plugins(["-pplugin"], {})
    assert _explicit_plugins([], {"PYTEST_ADDOPTS": "-p plugin"})
    assert _explicit_plugins([], {"PYTEST_PLUGINS": "plugin"})


@pytest.mark.parametrize(
    "source,conftest",
    [
        ("def test_ok():\n    assert True\n", True),
        ("import pytest\n@pytest.fixture(autouse=True)\ndef f(): pass\ndef test_ok(): pass\n", False),
        ("def test_ok(tmp_path): pass\n", False),
        ("import pytest\ndef test_ok():\n    with pytest.raises(ValueError): raise ValueError()\n", False),
        ("import pytest\n@pytest.mark.skip\ndef test_ok(): pass\n", False),
    ],
)
def test_direct_rejects_pytest_features(tmp_path, source, conftest):
    (tmp_path / "test_one.py").write_text(source)
    if conftest:
        (tmp_path / "conftest.py").write_text("")
    with VerificationWorkerPool(1) as pool:
        result = pool.run(tmp_path, ["test_one.py"], allow_direct=True)
        assert result["verification_mode"] == "pytest_full", result


def test_direct_opt_in_plain_and_unittest(tmp_path):
    (tmp_path / "test_one.py").write_text("def test_ok():\n    assert 2 + 2 == 4\n")
    (tmp_path / "test_two.py").write_text(
        "import unittest\nclass T(unittest.TestCase):\n    def test_ok(self):\n        self.assertEqual(1, 1)\n"
    )
    with VerificationWorkerPool(1) as pool:
        for targets in (["test_one.py"], ["test_two.py"]):
            result = pool.run(tmp_path, targets, allow_direct=True)
            assert result["verification_mode"] == "direct_fast", result
            assert result["returncode"] == 0, result
        result = pool.run(tmp_path, ["test_one.py"])
        assert result["verification_mode"] == "pytest_full"
        (tmp_path / "test_one.py").write_text("def test_ok():\n    assert False\n")
        result = pool.run(tmp_path, ["test_one.py"], allow_direct=True)
        assert result["verification_mode"] == "direct_fast" and result["returncode"] == 1


def test_direct_rejects_ancestor_conftest_and_config(tmp_path):
    nested = tmp_path / "tests"
    nested.mkdir()
    (nested / "test_ok.py").write_text("def test_ok(): pass\n")
    with VerificationWorkerPool(1) as pool:
        for name in ("conftest.py", "pytest.ini"):
            config = tmp_path / name
            config.write_text("")
            result = pool.run(tmp_path, ["tests/test_ok.py"], allow_direct=True)
            assert result["verification_mode"] == "pytest_full"
            config.unlink()
