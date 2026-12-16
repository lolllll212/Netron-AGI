"""Dual-Entropy Cancellative Consolidation (DECC) pure-Python reference & Sink bridge.

Implements the exact bit-close pure-Python reference for the resident C99 CSR
kernel (`netron_decc.c` / `netron_native.DeccGraph`) plus two-timescale
ColdSink / MeraGraph eviction and structural-signature resurrection.
"""

from __future__ import annotations

import math
import time
import zlib
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from .adaptation.signatures import StructuralSignature
from .cold_sink import ColdSink

__all__ = [
    "DECC_FLAG_CRYSTALLIZED",
    "DECC_FLAG_NEED_BIRTH",
    "DECC_FLAG_NEED_SHIFT",
    "DeccConfig",
    "DeccHubRouter",
    "PyDeccGraph",
    "SinkBackedDeccStore",
]

DECC_FLAG_NEED_BIRTH = 1
DECC_FLAG_NEED_SHIFT = 2
DECC_FLAG_CRYSTALLIZED = 4


@dataclass(frozen=True)
class DeccConfig:
    T_min: float = 0.15
    T_warm: float = 1.00
    T_max: float = 2.50
    lambda_0: float = 0.05
    gamma_0: float = 1.00
    beta_prior: float = 0.50
    c_floor: float = 1e-4
    c_max: float = 1.00
    kappa_T: float = 3.00
    tau: float = 0.15
    alpha_cancel: float = 0.80
    tau_floor: float = 1e-3
    rho_reopen: float = 0.50
    eta_learn: float = 0.35
    eta_cond: float = 0.05
    lambda_elig: float = 0.85
    theta_prune: float = 0.15
    gamma_protect: float = 0.85
    theta_cryst: float = 0.15
    theta_shift: float = 0.60
    couple_entanglement: bool = True

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def coerce(cls, raw: DeccConfig | Mapping[str, Any] | None) -> DeccConfig:
        if raw is None:
            return cls()
        if isinstance(raw, cls):
            return raw
        return cls(**dict(raw))


def _clamp(value: float, lo: float, hi: float) -> float:
    return lo if value < lo else hi if value > hi else value


def _xorshift64star(state: int) -> tuple[int, int]:
    x = state & 0xFFFFFFFFFFFFFFFF
    if x == 0:
        x = 0x9E3779B97F4A7C15
    x ^= (x >> 12) & 0xFFFFFFFFFFFFFFFF
    x ^= (x << 25) & 0xFFFFFFFFFFFFFFFF
    x ^= (x >> 27) & 0xFFFFFFFFFFFFFFFF
    out = (x * 0x2545F4914F6CDD1D) & 0xFFFFFFFFFFFFFFFF
    return x, out


class PyDeccGraph:
    """Pure-Python/NumPy CSR reference matching `netron_native.DeccGraph`."""

    def __init__(
        self,
        row_ptr: Sequence[int],
        col_dst: Sequence[int],
        logit: Sequence[float],
        conductance: Sequence[float],
        importance: Sequence[float] | None = None,
        eligibility: Sequence[float] | None = None,
        node_temp: Sequence[float] | None = None,
        config: DeccConfig | Mapping[str, Any] | None = None,
    ) -> None:
        if not row_ptr:
            raise ValueError("row_ptr must have at least 1 entry")
        self.cfg = DeccConfig.coerce(config)
        t_min = max(0.01, float(self.cfg.T_min))
        t_warm = (
            max(t_min + 0.1, float(self.cfg.T_warm)) if self.cfg.T_warm <= t_min else float(self.cfg.T_warm)
        )
        t_max = max(t_warm, float(self.cfg.T_max))
        c_floor = max(1e-4, float(self.cfg.c_floor)) if self.cfg.c_floor <= 0 else float(self.cfg.c_floor)
        c_max = max(1.0, float(self.cfg.c_max)) if self.cfg.c_max <= c_floor else float(self.cfg.c_max)
        self.cfg = DeccConfig(
            **{
                **self.cfg.as_dict(),
                "T_min": t_min,
                "T_warm": t_warm,
                "T_max": t_max,
                "c_floor": c_floor,
                "c_max": c_max,
            }
        )

        self.n_nodes = len(row_ptr) - 1
        self.n_edges = len(col_dst)
        if len(logit) != self.n_edges or len(conductance) != self.n_edges:
            raise ValueError("col_dst, logit, and conductance must have identical lengths")
        if importance is not None and len(importance) != self.n_edges:
            raise ValueError("importance length mismatch")
        if eligibility is not None and len(eligibility) != self.n_edges:
            raise ValueError("eligibility length mismatch")
        if node_temp is not None and len(node_temp) != self.n_nodes:
            raise ValueError("node_temp length mismatch")

        self.row_ptr = np.asarray(row_ptr, dtype=np.uint32).copy()
        if int(self.row_ptr[0]) != 0 or int(self.row_ptr[-1]) != self.n_edges:
            raise ValueError("invalid CSR row_ptr bounds")
        if np.any(self.row_ptr[1:] < self.row_ptr[:-1]):
            raise ValueError("row_ptr must be non-decreasing")

        self.col_dst = np.asarray(col_dst, dtype=np.uint32).copy()
        self.logit = np.asarray(logit, dtype=np.float32).copy()
        if not np.all(np.isfinite(self.logit)):
            raise ValueError("non-finite logits")
        raw_cond = np.asarray(conductance, dtype=np.float32)
        if not np.all(np.isfinite(raw_cond)):
            raise ValueError("non-finite conductances")
        self.conductance = np.clip(raw_cond, c_floor, c_max).astype(np.float32)
        if importance is not None:
            raw_imp = np.asarray(importance, dtype=np.float32)
            if not np.all(np.isfinite(raw_imp)):
                raise ValueError("non-finite importance")
            self.importance = np.maximum(raw_imp, 0.0).astype(np.float32)
        else:
            self.importance = np.zeros(self.n_edges, dtype=np.float32)
        if eligibility is not None:
            raw_elig = np.asarray(eligibility, dtype=np.float32)
            if not np.all(np.isfinite(raw_elig)):
                raise ValueError("non-finite eligibility")
            self.eligibility = raw_elig.copy()
        else:
            self.eligibility = np.zeros(self.n_edges, dtype=np.float32)

        if node_temp is not None:
            raw_t = np.asarray(node_temp, dtype=np.float32)
            if not np.all(np.isfinite(raw_t)):
                raise ValueError("non-finite node_temp")
            self.node_temp = np.clip(raw_t, t_min, t_max).astype(np.float32)
        else:
            self.node_temp = np.full(self.n_nodes, _clamp(0.5, t_min, t_max), dtype=np.float32)

        self.node_entropy = np.zeros(self.n_nodes, dtype=np.float32)
        self.node_last_cancelled = np.full(self.n_nodes, -1, dtype=np.int32)
        self.node_flags = np.zeros(self.n_nodes, dtype=np.uint32)

        for node in range(self.n_nodes):
            self._recenter_node(node)
            self.probs(node, 0.0)

    @property
    def node_count(self) -> int:
        return self.n_nodes

    @property
    def edge_count(self) -> int:
        return self.n_edges

    def memory_bytes(self) -> int:
        nodes_mem = (self.n_nodes + 1) * 4 + self.n_nodes * (4 * 2 + 4 + 4)
        edges_mem = self.n_edges * (4 + 4 * 4)
        return int(nodes_mem + edges_mem)

    def _recenter_node(self, node: int) -> None:
        start = int(self.row_ptr[node])
        end = int(self.row_ptr[node + 1])
        deg = end - start
        if deg == 0:
            return
        if deg == 1:
            self.logit[start] = np.float32(0.0)
            return
        mean_z = float(np.sum(self.logit[start:end], dtype=np.float64)) / float(deg)
        self.logit[start:end] = (self.logit[start:end].astype(np.float64) - mean_z).astype(np.float32)

    def _effective_temp(self, node: int, trunc_err: float) -> float:
        t = float(self.node_temp[node])
        if self.cfg.couple_entanglement and trunc_err > self.cfg.tau:
            t = t * (1.0 + self.cfg.kappa_T * (trunc_err - self.cfg.tau))
        return _clamp(t, self.cfg.T_min, self.cfg.T_max)

    def probs(self, node: int, trunc_err: float = 0.0) -> tuple[list[float], float]:
        if node < 0 or node >= self.n_nodes:
            raise ValueError("node index out of bounds")
        if not math.isfinite(trunc_err):
            trunc_err = 0.0
        start = int(self.row_ptr[node])
        end = int(self.row_ptr[node + 1])
        deg = end - start
        if deg == 0:
            self.node_entropy[node] = np.float32(0.0)
            self.node_flags[node] = np.uint32(int(self.node_flags[node]) | DECC_FLAG_NEED_BIRTH)
            return [], 0.0
        if deg == 1:
            self.node_entropy[node] = np.float32(0.0)
            flag = (
                DECC_FLAG_CRYSTALLIZED
                if float(self.conductance[start]) >= self.cfg.theta_prune
                else DECC_FLAG_NEED_BIRTH
            )
            self.node_flags[node] = np.uint32(int(self.node_flags[node]) | flag)
            return [1.0], 0.0

        t_eff = self._effective_temp(node, trunc_err)
        denom_t = self.cfg.T_warm - self.cfg.T_min
        ratio = _clamp((t_eff - self.cfg.T_min) / denom_t, 0.0, 1.0) if denom_t > 1e-9 else 0.0
        lam_eff = self.cfg.lambda_0 * ratio
        gamma_eff = self.cfg.gamma_0 * (1.0 - ratio)

        conds = np.clip(self.conductance[start:end].astype(np.float64), self.cfg.c_floor, self.cfg.c_max)
        logits = self.logit[start:end].astype(np.float64)
        u = logits / t_eff + gamma_eff * np.log(conds)
        u_max = float(np.max(u))
        w = np.exp(u - u_max)
        sum_w = float(np.sum(w))
        q = (w / sum_w) if sum_w > 1e-30 else np.full(deg, 1.0 / deg, dtype=np.float64)

        last_c = int(self.node_last_cancelled[node])
        raw_pi = np.power(conds, self.cfg.beta_prior)
        if start <= last_c < end:
            raw_pi[last_c - start] = 0.0
        sum_pi = float(np.sum(raw_pi))
        pi = np.full(deg, 1.0 / deg, dtype=np.float64) if sum_pi <= 1e-30 else raw_pi / sum_pi

        p = (1.0 - lam_eff) * q + lam_eff * pi
        p_safe = np.maximum(p, 1e-15)
        h = float(-np.sum(p * np.log(p_safe)))
        h_norm = _clamp(h / math.log(deg), 0.0, 1.0)
        self.node_entropy[node] = np.float32(h_norm)
        return [float(np.float32(x)) for x in p], float(np.float32(h_norm))

    def _step_one(
        self,
        node: int,
        local_edge_idx: int,
        reward: float,
        surprise: float,
        trunc_err: float,
    ) -> tuple[int, float, int]:
        if node < 0 or node >= self.n_nodes:
            raise ValueError("node index out of bounds")
        start = int(self.row_ptr[node])
        end = int(self.row_ptr[node + 1])
        deg = end - start
        if deg == 0:
            self.node_flags[node] = np.uint32(DECC_FLAG_NEED_BIRTH)
            return 0, 0.0, DECC_FLAG_NEED_BIRTH
        if local_edge_idx < 0 or local_edge_idx >= deg:
            raise ValueError("local_edge_idx out of bounds")
        if not math.isfinite(reward):
            reward = 0.0
        if not math.isfinite(surprise):
            surprise = 0.0
        if not math.isfinite(trunc_err):
            trunc_err = 0.0

        probs_list, _ = self.probs(node, trunc_err)
        probs = np.asarray(probs_list, dtype=np.float64)
        chosen_e = start + local_edge_idx
        p_chosen = float(probs[local_edge_idx])

        for k in range(deg):
            e = start + k
            act = 1.0 if k == local_edge_idx else 0.0
            elig = self.cfg.lambda_elig * float(self.eligibility[e]) + (1.0 - float(probs[k])) * act
            self.eligibility[e] = np.float32(_clamp(elig, 0.0, 10.0))

        flags = 0
        if surprise > 0.0 or reward <= 0.0:
            delta = max(0.0, max(surprise, 1.0 - reward))
            self.node_last_cancelled[node] = np.int32(chosen_e)
            c_old = float(self.conductance[chosen_e])
            c_new = c_old * (1.0 - self.cfg.eta_cond * delta) - 0.5 * self.cfg.eta_cond * delta * p_chosen
            self.conductance[chosen_e] = np.float32(_clamp(c_new, self.cfg.c_floor, self.cfg.c_max))

            if deg <= 1:
                self.logit[chosen_e] = np.float32(0.0)
                self.node_temp[node] = np.float32(self.cfg.T_warm)
                flags |= DECC_FLAG_NEED_BIRTH | DECC_FLAG_NEED_SHIFT
            else:
                hit = self.cfg.alpha_cancel * delta * p_chosen
                reopen_w = np.zeros(deg, dtype=np.float64)
                for k in range(deg):
                    if k == local_edge_idx:
                        continue
                    e = start + k
                    c_tilde = float(self.conductance[e])
                    if c_tilde < self.cfg.theta_prune:
                        c_tilde *= 0.1
                    pm = float(probs[k])
                    reopen_w[k] = c_tilde * ((pm + self.cfg.tau_floor) ** self.cfg.rho_reopen) * (1.0 - pm)
                sum_w = float(np.sum(reopen_w))
                if sum_w <= 1e-30:
                    reopen_w[:] = 1.0 / float(deg - 1)
                    reopen_w[local_edge_idx] = 0.0
                    sum_w = 1.0
                self.logit[chosen_e] = np.float32(float(self.logit[chosen_e]) - hit)
                for k in range(deg):
                    if k != local_edge_idx:
                        e = start + k
                        self.logit[e] = np.float32(float(self.logit[e]) + hit * (reopen_w[k] / sum_w))
                self._recenter_node(node)
                t_mult = 1.0
                if self.cfg.couple_entanglement and trunc_err > self.cfg.tau:
                    t_mult += self.cfg.kappa_T * (trunc_err - self.cfg.tau)
                t_boost = 0.15 * delta * p_chosen * t_mult
                self.node_temp[node] = np.float32(
                    _clamp(float(self.node_temp[node]) + t_boost, self.cfg.T_min, self.cfg.T_max)
                )
        else:
            c_old = float(self.conductance[chosen_e])
            gain = self.cfg.eta_learn * reward * (1.0 - p_chosen)
            c_safe = max(c_old, self.cfg.c_floor)
            fisher_step = ((p_chosen / c_safe) ** 2) * reward * 0.01
            self.node_last_cancelled[node] = np.int32(-1)
            self.logit[chosen_e] = np.float32(float(self.logit[chosen_e]) + gain)
            self.conductance[chosen_e] = np.float32(
                _clamp(
                    c_old + self.cfg.eta_cond * reward * (1.0 - c_old / self.cfg.c_max),
                    self.cfg.c_floor,
                    self.cfg.c_max,
                )
            )
            self.importance[chosen_e] = np.float32(
                _clamp(float(self.importance[chosen_e]) + fisher_step, 0.0, 1e6)
            )
            self._recenter_node(node)
            self.node_temp[node] = np.float32(
                _clamp(float(self.node_temp[node]) * 0.92, self.cfg.T_min, self.cfg.T_max)
            )

        post_probs, h_norm = self.probs(node, trunc_err)
        if self.cfg.couple_entanglement and trunc_err > self.cfg.tau and h_norm > self.cfg.theta_shift:
            flags |= DECC_FLAG_NEED_SHIFT
        if h_norm < self.cfg.theta_cryst and (not self.cfg.couple_entanglement or trunc_err <= self.cfg.tau):
            flags |= DECC_FLAG_CRYSTALLIZED
        if deg <= 1:
            flags |= DECC_FLAG_NEED_BIRTH
        self.node_flags[node] = np.uint32(flags)
        next_local = int(np.argmax(post_probs))
        return next_local, float(h_norm), int(flags)

    def step_batch(
        self,
        nodes: Sequence[int],
        edge_offsets: Sequence[int],
        rewards: Sequence[float],
        surprises: Sequence[float],
        trunc_errs: Sequence[float],
    ) -> list[tuple[int, float, int]]:
        n = len(nodes)
        if len(edge_offsets) != n or len(rewards) != n or len(surprises) != n or len(trunc_errs) != n:
            raise ValueError("batch arrays must have identical lengths")
        out: list[tuple[int, float, int]] = []
        for idx in range(n):
            out.append(
                self._step_one(
                    int(nodes[idx]),
                    int(edge_offsets[idx]),
                    float(rewards[idx]),
                    float(surprises[idx]),
                    float(trunc_errs[idx]),
                )
            )
        return out

    def rollout_episodes(
        self,
        nodes: Sequence[int],
        target_local_edges: Sequence[int],
        trunc_errs: Sequence[float],
        seed: int = 17,
    ) -> dict[str, Any]:
        n = len(nodes)
        if len(target_local_edges) != n or len(trunc_errs) != n:
            raise ValueError("rollout arrays must have identical lengths")
        started = time.perf_counter()
        rng = int(seed) if seed else 17
        steps = successes = cancellations = crystallizations = shift_requests = birth_requests = 0
        sum_h = 0.0
        for ep in range(n):
            node = int(nodes[ep])
            if node < 0 or node >= self.n_nodes:
                raise ValueError("node index out of bounds")
            deg = int(self.row_ptr[node + 1]) - int(self.row_ptr[node])
            if deg == 0:
                birth_requests += 1
                continue
            trunc = float(trunc_errs[ep])
            probs, _ = self.probs(node, trunc)
            rng, raw_u = _xorshift64star(rng)
            u = float(raw_u >> 11) * (1.0 / 9007199254740992.0)
            acc = 0.0
            choice = deg - 1
            for k in range(deg - 1):
                acc += probs[k]
                if u <= acc:
                    choice = k
                    break
            if choice == int(target_local_edges[ep]):
                reward, surprise = 1.0, 0.0
                successes += 1
            else:
                reward, surprise = 0.0, 1.0
                cancellations += 1
            _, h_norm, flags = self._step_one(node, choice, reward, surprise, trunc)
            steps += 1
            sum_h += h_norm
            if flags & DECC_FLAG_CRYSTALLIZED:
                crystallizations += 1
            if flags & DECC_FLAG_NEED_SHIFT:
                shift_requests += 1
            if flags & DECC_FLAG_NEED_BIRTH:
                birth_requests += 1

        max_mean_z = 0.0
        for node in range(self.n_nodes):
            s = int(self.row_ptr[node])
            e = int(self.row_ptr[node + 1])
            if e > s:
                m = abs(float(np.sum(self.logit[s:e], dtype=np.float64)) / float(e - s))
                if m > max_mean_z:
                    max_mean_z = m
        return {
            "steps": steps,
            "successes": successes,
            "cancellations": cancellations,
            "crystallizations": crystallizations,
            "shift_requests": shift_requests,
            "birth_requests": birth_requests,
            "mean_entropy": (sum_h / steps) if steps else 0.0,
            "max_abs_mean_z": max_mean_z,
            "elapsed_us": (time.perf_counter() - started) * 1_000_000.0,
        }

    def consolidate_prune_export(self) -> list[tuple[int, int, float, float, float]]:
        max_imp = float(np.max(self.importance)) if self.n_edges else 0.0
        if max_imp < 1e-8:
            max_imp = 1e-8
        new_row = np.zeros(self.n_nodes + 1, dtype=np.uint32)
        kept_dst: list[int] = []
        kept_z: list[float] = []
        kept_c: list[float] = []
        kept_imp: list[float] = []
        kept_elig: list[float] = []
        exported: list[tuple[int, int, float, float, float]] = []

        write_pos = 0
        for node in range(self.n_nodes):
            new_row[node] = np.uint32(write_pos)
            start = int(self.row_ptr[node])
            end = int(self.row_ptr[node + 1])
            for k in range(start, end):
                imp_norm = float(self.importance[k]) / max_imp
                theta_eff = self.cfg.theta_prune * (1.0 - self.cfg.gamma_protect * imp_norm)
                if float(self.conductance[k]) < theta_eff:
                    exported.append(
                        (
                            node,
                            int(self.col_dst[k]),
                            float(self.logit[k]),
                            float(self.conductance[k]),
                            float(self.importance[k]),
                        )
                    )
                    continue
                kept_dst.append(int(self.col_dst[k]))
                kept_z.append(float(self.logit[k]))
                kept_c.append(float(self.conductance[k]))
                kept_imp.append(float(self.importance[k]))
                kept_elig.append(float(self.eligibility[k]))
                write_pos += 1
            self.node_last_cancelled[node] = np.int32(-1)
        new_row[self.n_nodes] = np.uint32(write_pos)
        self.row_ptr = new_row
        self.col_dst = np.asarray(kept_dst, dtype=np.uint32)
        self.logit = np.asarray(kept_z, dtype=np.float32)
        self.conductance = np.asarray(kept_c, dtype=np.float32)
        self.importance = np.asarray(kept_imp, dtype=np.float32)
        self.eligibility = np.asarray(kept_elig, dtype=np.float32)
        self.n_edges = write_pos
        for node in range(self.n_nodes):
            self._recenter_node(node)
            self.probs(node, 0.0)
        return exported

    def upsert_edges(self, edges: Sequence[tuple[int, int, float, float, float]]) -> None:
        if not edges:
            return
        per_node: list[list[tuple[int, float, float, float, float]]] = []
        for node in range(self.n_nodes):
            s = int(self.row_ptr[node])
            e = int(self.row_ptr[node + 1])
            per_node.append(
                [
                    (
                        int(self.col_dst[k]),
                        float(self.logit[k]),
                        float(self.conductance[k]),
                        float(self.importance[k]),
                        float(self.eligibility[k]),
                    )
                    for k in range(s, e)
                ]
            )
        for src, dst, logit_v, cond_v, imp_v in edges:
            s_idx = int(src)
            if s_idx < 0 or s_idx >= self.n_nodes:
                raise ValueError("src node out of bounds")
            if not (math.isfinite(logit_v) and math.isfinite(cond_v) and math.isfinite(imp_v)):
                raise ValueError("non-finite edge values")
            c_clamped = _clamp(float(cond_v), self.cfg.c_floor, self.cfg.c_max)
            imp_pos = max(0.0, float(imp_v))
            bucket = per_node[s_idx]
            found = False
            for pos, (d_cur, _, _, old_imp, old_elig) in enumerate(bucket):
                if d_cur == int(dst):
                    bucket[pos] = (int(dst), float(logit_v), c_clamped, max(old_imp, imp_pos), old_elig)
                    found = True
                    break
            if not found:
                bucket.append((int(dst), float(logit_v), c_clamped, imp_pos, 0.0))

        new_row = np.zeros(self.n_nodes + 1, dtype=np.uint32)
        all_dst: list[int] = []
        all_z: list[float] = []
        all_c: list[float] = []
        all_imp: list[float] = []
        all_elig: list[float] = []
        write_pos = 0
        for node, bucket in enumerate(per_node):
            new_row[node] = np.uint32(write_pos)
            for d_cur, zv, cv, iv, ev in bucket:
                all_dst.append(d_cur)
                all_z.append(zv)
                all_c.append(cv)
                all_imp.append(iv)
                all_elig.append(ev)
                write_pos += 1
            self.node_last_cancelled[node] = np.int32(-1)
        new_row[self.n_nodes] = np.uint32(write_pos)
        self.row_ptr = new_row
        self.col_dst = np.asarray(all_dst, dtype=np.uint32)
        self.logit = np.asarray(all_z, dtype=np.float32)
        self.conductance = np.asarray(all_c, dtype=np.float32)
        self.importance = np.asarray(all_imp, dtype=np.float32)
        self.eligibility = np.asarray(all_elig, dtype=np.float32)
        self.n_edges = write_pos
        for node in range(self.n_nodes):
            self._recenter_node(node)
            self.probs(node, 0.0)

    def node_state(self, node: int) -> dict[str, Any]:
        if node < 0 or node >= self.n_nodes:
            raise ValueError("node index out of bounds")
        s = int(self.row_ptr[node])
        e = int(self.row_ptr[node + 1])
        return {
            "temp": float(self.node_temp[node]),
            "entropy": float(self.node_entropy[node]),
            "last_cancelled": int(self.node_last_cancelled[node]),
            "flags": int(self.node_flags[node]),
            "col_dst": [int(x) for x in self.col_dst[s:e]],
            "logit": [float(x) for x in self.logit[s:e]],
            "conductance": [float(x) for x in self.conductance[s:e]],
            "importance": [float(x) for x in self.importance[s:e]],
            "eligibility": [float(x) for x in self.eligibility[s:e]],
        }

    def snapshot(self) -> dict[str, Any]:
        return {
            "row_ptr": [int(x) for x in self.row_ptr],
            "col_dst": [int(x) for x in self.col_dst],
            "logit": [float(x) for x in self.logit],
            "conductance": [float(x) for x in self.conductance],
            "importance": [float(x) for x in self.importance],
            "eligibility": [float(x) for x in self.eligibility],
            "node_temp": [float(x) for x in self.node_temp],
            "node_entropy": [float(x) for x in self.node_entropy],
            "node_last_cancelled": [int(x) for x in self.node_last_cancelled],
            "node_flags": [int(x) for x in self.node_flags],
        }


class SinkBackedDeccStore:
    """Persist evicted high-importance DECC edges into ColdSink / MeraGraph and resurrect on analogy match."""

    def __init__(self, sink: ColdSink, graph: Any | None = None, *, min_importance: float = 0.05) -> None:
        self.sink = sink
        self.graph = graph
        self.min_importance = float(min_importance)

    def archive_pruned(
        self,
        exported_edges: Sequence[tuple[int, int, float, float, float]],
        *,
        signature: StructuralSignature | None = None,
        task: str = "",
    ) -> int:
        archived = 0
        sig_payload = signature.as_dict() if signature is not None else None
        for src, dst, logit_v, cond_v, imp_v in exported_edges:
            if float(imp_v) < self.min_importance:
                continue
            payload: dict[str, Any] = {
                "src": int(src),
                "dst": int(dst),
                "logit": round(float(logit_v), 6),
                "conductance": round(float(cond_v), 6),
                "importance": round(float(imp_v), 6),
                "task": task,
            }
            if self.graph is not None and sig_payload is not None:
                self.graph.put_node("decc_dormant_edge", payload, scale=1, signature=signature)
                if getattr(self.graph, "sink", None) is not self.sink:
                    self.sink.put("decc_dormant_edge", payload, scale=1, eta_cog=float(imp_v))
            else:
                if sig_payload is not None:
                    payload["structural_signature"] = sig_payload
                self.sink.put("decc_dormant_edge", payload, scale=1, eta_cog=float(imp_v))
            archived += 1
        return archived

    def resurrect_matching(
        self,
        decc: Any,
        signature: StructuralSignature | None = None,
        *,
        min_similarity: float = 0.72,
        boost_conductance: float = 0.25,
    ) -> list[tuple[int, int, float, float, float]]:
        records = self.sink.records(kinds=("decc_dormant_edge",), limit=500)
        query = signature.to_vector() if signature is not None else None
        q_norm = float(np.linalg.norm(query)) if query is not None else 0.0
        best_by_edge: dict[tuple[int, int], tuple[int, int, float, float, float]] = {}
        for record in records:
            payload = record.payload
            if (
                query is not None
                and q_norm > 1e-12
                and isinstance(payload.get("structural_signature"), Mapping)
            ):
                cand = StructuralSignature.from_payload(payload["structural_signature"]).to_vector()
                if cand.shape != query.shape:
                    continue
                c_norm = float(np.linalg.norm(cand))
                if c_norm <= 1e-12 or float(np.dot(query, cand) / (q_norm * c_norm)) < min_similarity:
                    continue
            restored_c = max(float(payload.get("conductance", 0.0)), float(boost_conductance))
            key = (int(payload["src"]), int(payload["dst"]))
            candidate = (
                key[0],
                key[1],
                float(payload.get("logit", 0.0)),
                restored_c,
                float(payload.get("importance", 0.0)),
            )
            prev = best_by_edge.get(key)
            if prev is None or (candidate[4], candidate[3]) > (prev[4], prev[3]):
                best_by_edge[key] = candidate
        to_restore = list(best_by_edge.values())
        if to_restore:
            decc.upsert_edges(to_restore)
        return to_restore


def _arm_dst_id(arm_id: str, used: Mapping[int, str] | None = None) -> int:
    """Stable positive 31-bit edge destination key for string routing arms."""
    dst = int(zlib.crc32(arm_id.encode("utf-8")) & 0x7FFFFFFF)
    if dst == 0:
        dst = 1
    if used is not None:
        while dst in used and used[dst] != arm_id:
            dst = (dst + 1) & 0x7FFFFFFF
            if dst == 0:
                dst = 1
    return dst


class DeccHubRouter:
    """Resident CSR hub wrapper routing named arms through native or Python DeccGraph."""

    def __init__(
        self,
        arm_ids: Sequence[str] = (),
        *,
        config: DeccConfig | Mapping[str, Any] | None = None,
        initial_logits: Mapping[str, float] | None = None,
        initial_conductances: Mapping[str, float] | None = None,
        initial_importances: Mapping[str, float] | None = None,
        store: SinkBackedDeccStore | None = None,
        force_python: bool = False,
    ) -> None:
        self.config = DeccConfig.coerce(config)
        self.store = store
        self.force_python = bool(force_python)
        self._dst_to_arm: dict[int, str] = {}
        self._arm_to_dst: dict[str, int] = {}
        self._arm_to_offset: dict[str, int] = {}
        self._quarantined_arms: set[str] = set()
        self._graph: Any | None = None
        if arm_ids:
            self.ensure_arms(
                arm_ids,
                logits=initial_logits,
                conductances=initial_conductances,
                importances=initial_importances,
            )

    def _rebuild_index(self) -> None:
        if self._graph is None:
            self._arm_to_offset.clear()
            return
        st = self._graph.node_state(0)
        self._arm_to_offset.clear()
        for idx, raw_dst in enumerate(st["col_dst"]):
            dst = int(raw_dst)
            arm = self._dst_to_arm.get(dst)
            if arm is not None:
                self._arm_to_offset[arm] = idx

    def ensure_arms(
        self,
        arm_ids: Sequence[str],
        *,
        logits: Mapping[str, float] | None = None,
        conductances: Mapping[str, float] | None = None,
        importances: Mapping[str, float] | None = None,
    ) -> None:
        from .._native import create_decc_graph

        ordered: list[str] = []
        seen: set[str] = set()
        for raw in arm_ids:
            arm = str(raw)
            if arm in self._quarantined_arms:
                continue
            if arm not in seen:
                seen.add(arm)
                ordered.append(arm)
        if not ordered:
            return
        if self._graph is None:
            dsts: list[int] = []
            z_vals: list[float] = []
            c_vals: list[float] = []
            imp_vals: list[float] = []
            for arm in ordered:
                dst = _arm_dst_id(arm, self._dst_to_arm)
                self._dst_to_arm[dst] = arm
                self._arm_to_dst[arm] = dst
                dsts.append(dst)
                z_vals.append(float(logits.get(arm, 0.0)) if logits else 0.0)
                c_vals.append(float(conductances.get(arm, 0.5)) if conductances else 0.5)
                imp_vals.append(float(importances.get(arm, 0.0)) if importances else 0.0)
            self._graph = create_decc_graph(
                [0, len(dsts)],
                dsts,
                z_vals,
                c_vals,
                importance=imp_vals,
                config=self.config,
                force_python=self.force_python,
            )
            self._rebuild_index()
            return

        new_edges: list[tuple[int, int, float, float, float]] = []
        for arm in ordered:
            if arm in self._arm_to_offset:
                continue
            dst = self._arm_to_dst.get(arm)
            if dst is None:
                dst = _arm_dst_id(arm, self._dst_to_arm)
                self._dst_to_arm[dst] = arm
                self._arm_to_dst[arm] = dst
            new_edges.append(
                (
                    0,
                    dst,
                    float(logits.get(arm, 0.0)) if logits else 0.0,
                    float(conductances.get(arm, 0.5)) if conductances else 0.5,
                    float(importances.get(arm, 0.0)) if importances else 0.0,
                )
            )
        if new_edges:
            self._graph.upsert_edges(new_edges)
            self._rebuild_index()

    def probabilities(
        self,
        candidates: Sequence[str] | None = None,
        *,
        truncation_error: float = 0.0,
    ) -> tuple[dict[str, float], float, int]:
        if self._graph is None:
            return {}, 0.0, 0
        raw_probs, h_norm = self._graph.probs(0, float(truncation_error))
        st = self._graph.node_state(0)
        flags = int(st["flags"])
        allowed = set(candidates) if candidates is not None else None
        out: dict[str, float] = {}
        for idx, raw_dst in enumerate(st["col_dst"]):
            arm = self._dst_to_arm.get(int(raw_dst))
            if arm is None or arm in self._quarantined_arms or (allowed is not None and arm not in allowed):
                continue
            out[arm] = float(raw_probs[idx])
        if allowed is not None and out:
            total = sum(out.values())
            if total > 1e-12:
                out = {arm: p / total for arm, p in out.items()}
            else:
                uni = 1.0 / float(len(out))
                out = {arm: uni for arm in out}
        return out, float(h_norm), flags

    def select(
        self,
        candidates: Sequence[str] | None = None,
        *,
        truncation_error: float = 0.0,
        exploration: bool = False,
        rng_seed: int = 0,
    ) -> tuple[str | None, float, float, int]:
        probs, h_norm, flags = self.probabilities(candidates, truncation_error=truncation_error)
        if not probs:
            return None, 0.0, 0.0, flags
        arms = list(probs.keys())
        if exploration and len(arms) > 1:
            _, raw_u = _xorshift64star(int(rng_seed) if rng_seed else 17)
            u = float(raw_u >> 11) * (1.0 / 9007199254740992.0)
            acc = 0.0
            chosen = arms[-1]
            for arm in arms[:-1]:
                acc += probs[arm]
                if u <= acc:
                    chosen = arm
                    break
            return chosen, probs[chosen], h_norm, flags
        best_arm = max(arms, key=lambda a: (probs[a], a))
        return best_arm, probs[best_arm], h_norm, flags

    def quarantine(self, arm_id: str) -> None:
        """Exclude an imported arm from all routing probability mass."""

        self._quarantined_arms.add(str(arm_id))

    def unquarantine(self, arm_id: str, *, conductance: float = 0.5) -> None:
        self._quarantined_arms.discard(str(arm_id))
        self.ensure_arms((str(arm_id),), conductances={str(arm_id): float(conductance)})

    def observe(
        self,
        arm_id: str,
        *,
        reward: float,
        surprise: float,
        truncation_error: float = 0.0,
    ) -> tuple[str | None, float, int]:
        if arm_id in self._quarantined_arms:
            return None, 0.0, 0
        self.ensure_arms((arm_id,))
        assert self._graph is not None
        offset = self._arm_to_offset[arm_id]
        next_local, h_norm, flags = self._graph.step_batch(
            [0],
            [offset],
            [float(reward)],
            [float(surprise)],
            [float(truncation_error)],
        )[0]
        st = self._graph.node_state(0)
        next_arm = None
        if 0 <= next_local < len(st["col_dst"]):
            next_arm = self._dst_to_arm.get(int(st["col_dst"][next_local]))
        return next_arm, float(h_norm), int(flags)

    def consolidate(
        self,
        *,
        signature: StructuralSignature | None = None,
        task: str = "",
    ) -> list[tuple[str, float, float, float]]:
        if self._graph is None:
            return []
        exported = self._graph.consolidate_prune_export()
        if self.store is not None and exported:
            self.store.archive_pruned(exported, signature=signature, task=task)
        self._rebuild_index()
        out: list[tuple[str, float, float, float]] = []
        for _, dst, logit_v, cond_v, imp_v in exported:
            arm = self._dst_to_arm.get(int(dst), str(dst))
            out.append((arm, float(logit_v), float(cond_v), float(imp_v)))
        return out

    def resurrect(
        self,
        signature: StructuralSignature,
        *,
        min_similarity: float = 0.72,
        boost_conductance: float = 0.25,
    ) -> list[str]:
        if self._graph is None or self.store is None:
            return []
        restored = self.store.resurrect_matching(
            self._graph,
            signature,
            min_similarity=min_similarity,
            boost_conductance=boost_conductance,
        )
        self._rebuild_index()
        return [self._dst_to_arm[int(item[1])] for item in restored if int(item[1]) in self._dst_to_arm]

    def node_state(self) -> dict[str, Any] | None:
        if self._graph is None:
            return None
        state = self._graph.node_state(0)
        state["arms"] = [self._dst_to_arm.get(int(d), str(d)) for d in state["col_dst"]]
        return state
