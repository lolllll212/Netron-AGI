"""Timing benchmark comparing resident C99 DeccGraph rollouts against PyDeccGraph."""

from __future__ import annotations

import argparse
import json

from early_agi._native import NATIVE_AVAILABLE, create_decc_graph


def run_benchmark(n_nodes: int = 5000, degree: int = 32, n_episodes: int = 20000) -> dict[str, object]:
    row_ptr = [i * degree for i in range(n_nodes + 1)]
    col_dst = [(i + j) % n_nodes for i in range(n_nodes) for j in range(degree)]
    logit = [0.0] * (n_nodes * degree)
    conductance = [0.5] * (n_nodes * degree)

    ep_nodes = [i % n_nodes for i in range(n_episodes)]
    ep_targets = [i % degree for i in range(n_episodes)]
    ep_truncs = [0.05 if (i % 5) else 0.35 for i in range(n_episodes)]

    py_graph = create_decc_graph(row_ptr, col_dst, logit, conductance, force_python=True)
    py_stats = py_graph.rollout_episodes(ep_nodes, ep_targets, ep_truncs, seed=17)

    result: dict[str, object] = {
        "n_nodes": n_nodes,
        "degree": degree,
        "n_edges": n_nodes * degree,
        "memory_bytes": py_graph.memory_bytes(),
        "memory_mb": round(py_graph.memory_bytes() / (1024 * 1024), 4),
        "native_available": NATIVE_AVAILABLE,
        "python": {
            "elapsed_us": round(float(py_stats["elapsed_us"]), 2),
            "us_per_step": round(float(py_stats["elapsed_us"]) / max(1, int(py_stats["steps"])), 4),
            "max_abs_mean_z": float(py_stats["max_abs_mean_z"]),
        },
    }

    if NATIVE_AVAILABLE:
        c_graph = create_decc_graph(row_ptr, col_dst, logit, conductance, force_python=False)
        c_stats = c_graph.rollout_episodes(ep_nodes, ep_targets, ep_truncs, seed=17)
        c_us = float(c_stats["elapsed_us"])
        py_us = float(py_stats["elapsed_us"])
        result["native_c99"] = {
            "elapsed_us": round(c_us, 2),
            "us_per_step": round(c_us / max(1, int(c_stats["steps"])), 4),
            "max_abs_mean_z": float(c_stats["max_abs_mean_z"]),
            "speedup_vs_python": round(py_us / max(c_us, 1e-6), 2),
        }
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark C99 DECC CSR rollouts vs Python reference")
    parser.add_argument("--nodes", type=int, default=5000)
    parser.add_argument("--degree", type=int, default=32)
    parser.add_argument("--episodes", type=int, default=20000)
    args = parser.parse_args()
    print(json.dumps(run_benchmark(args.nodes, args.degree, args.episodes), indent=2))


if __name__ == "__main__":
    main()
