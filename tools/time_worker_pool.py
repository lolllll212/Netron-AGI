"""Compare ten cold vs warm pytest runs; prints measured latency, no speed assertion."""

from __future__ import annotations

import os
import platform
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from early_agi.core.race_parts.worker_pool import VerificationWorkerPool
from early_agi.operators.dark_state import run_pytest


def main():
    print(f"Measured platform: {platform.platform()}, Python {platform.python_version()}")
    with TemporaryDirectory(prefix="netron-gate-timing-") as tmp:
        root = Path(tmp)
        (root / "test_fast.py").write_text("def test_ok():\n    assert 1 + 1 == 2\n")
        with VerificationWorkerPool(1) as pool:
            start = time.perf_counter()
            assert pool.run(root)["returncode"] == 0
            print(f"Worker boot + first test: {time.perf_counter() - start:.4f}s")
            results = []
            for mode in ("cold pytest_full", "warm pytest_full", "warm direct_fast"):
                start = time.perf_counter()
                for _ in range(10):
                    if mode == "cold pytest_full":
                        with patch.dict(os.environ, {"NETRON_DISABLE_WORKER_POOL": "1"}):
                            assert run_pytest(root)["passed"] is True
                    else:
                        result = pool.run(root, ["test_fast.py"], allow_direct=mode.endswith("direct_fast"))
                        assert result["returncode"] == 0
                        assert result["verification_mode"] == (
                            "direct_fast" if mode.endswith("direct_fast") else "pytest_full"
                        )
                elapsed = time.perf_counter() - start
                results.append(elapsed)
                print(f"{mode}: 10 tests {elapsed:.4f}s, mean {elapsed / 10:.4f}s")
            print(f"Observed cold/warm ratio: {results[0] / results[1]:.2f}x (not a CI gate)")


if __name__ == "__main__":
    main()
