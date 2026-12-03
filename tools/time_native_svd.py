"""Report actual projected-SVD latency, without asserting speedups."""

import time

import numpy as np

from early_agi import _native


def main():
    if not _native.NATIVE_AVAILABLE or not hasattr(_native._native_impl, "svd_truncate"):
        raise SystemExit("Build Phase 2 netron_native first; no simulated timing results")
    print("shape,chi,numpy_ms,native_including_bridge_ms")
    for shape, chi in [((12, 64), 4), ((64, 12), 4), ((24, 128), 16), ((128, 24), 16)]:
        a = np.random.default_rng(17).normal(size=shape)
        times = []
        for call in (
            lambda a=a: np.linalg.svd(a, full_matrices=False),
            lambda a=a, chi=chi: _native.svd_truncate(a, chi),
        ):
            call()
            start = time.perf_counter()
            for _ in range(10):
                call()
            times.append((time.perf_counter() - start) * 100)
        print(f"{shape},{chi},{times[0]:.4f},{times[1]:.4f}")


if __name__ == "__main__":
    main()
