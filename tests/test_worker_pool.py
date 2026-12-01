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
