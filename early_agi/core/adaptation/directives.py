"""Locally evolved adaptation directives (SQLite, offline, deterministic)."""

from __future__ import annotations

import sqlite3
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

from ..decc import DeccHubRouter

__all__ = [
    "AdaptationDirective",
    "DirectivePool",
    "evaluate_directive",
]


@dataclass(frozen=True)
class AdaptationDirective:
    """A parameterized adaptation policy rather than a static system prompt."""

    directive_id: str
    patch_granularity: str
    probe_depth: int
    reframe: str
    exploration_patience: int

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)

    def system_directive(self) -> str:
        return (
            "Live adaptation directive: use "
            f"{self.patch_granularity} patches, probe depth {self.probe_depth}, "
            f"reframe via {self.reframe}, and allow {self.exploration_patience} "
            "exploration steps before crystallizing. Verify with local gates."
        )


class DirectivePool:
    """Small SQLite-backed, locally evolved pool of adaptation directives."""

    def __init__(
        self,
        db_path: str = ":memory:",
        *,
        use_decc: bool = False,
        decc_config: Any = None,
    ) -> None:
        self.db_path = str(db_path)
        self.use_decc = bool(use_decc)
        self._decc_config = decc_config
        self._router: DeccHubRouter | None = DeccHubRouter(config=decc_config) if self.use_decc else None
        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute(
            """CREATE TABLE IF NOT EXISTS directives (
                directive_id TEXT PRIMARY KEY,
                patch_granularity TEXT NOT NULL,
                probe_depth INTEGER NOT NULL,
                reframe TEXT NOT NULL,
                exploration_patience INTEGER NOT NULL,
                score REAL NOT NULL DEFAULT 0,
                held_out_score REAL NOT NULL DEFAULT 0,
                trials INTEGER NOT NULL DEFAULT 0,
                generation INTEGER NOT NULL DEFAULT 0,
                active INTEGER NOT NULL DEFAULT 1
            )"""
        )
        self.conn.commit()
        if not self.conn.execute("SELECT 1 FROM directives LIMIT 1").fetchone():
            for directive in self._seed():
                self._insert(directive)
        if self.use_decc:
            self._sync_decc()

    def _sync_decc(self) -> list[sqlite3.Row]:
        rows = list(
            self.conn.execute(
                "SELECT * FROM directives WHERE active = 1 ORDER BY directive_id ASC"
            ).fetchall()
        )
        if not rows:
            rows = list(self.conn.execute("SELECT * FROM directives ORDER BY directive_id ASC").fetchall())
        if self._router is not None and rows:
            conductances = {
                str(r["directive_id"]): max(0.15, min(0.95, 0.5 + 0.2 * float(r["score"]))) for r in rows
            }
            importances = {str(r["directive_id"]): max(0.0, float(r["trials"]) * 0.05) for r in rows}
            self._router.ensure_arms(
                [str(r["directive_id"]) for r in rows],
                conductances=conductances,
                importances=importances,
            )
        return rows

    @staticmethod
    def _seed() -> tuple[AdaptationDirective, ...]:
        return (
            AdaptationDirective("balanced", "surgical", 1, "lock tests", 1),
            AdaptationDirective("explorer", "surgical", 3, "invert invariant", 3),
            AdaptationDirective("coarse", "module", 1, "module cut", 2),
        )

    def _insert(self, directive: AdaptationDirective, *, generation: int = 0, score: float = 0.0) -> None:
        self.conn.execute(
            """INSERT OR IGNORE INTO directives
               (directive_id, patch_granularity, probe_depth, reframe,
                exploration_patience, score, generation)
               VALUES (?, ?, ?, ?, ?, ?, ?)""",
            (
                directive.directive_id,
                directive.patch_granularity,
                directive.probe_depth,
                directive.reframe,
                directive.exploration_patience,
                float(score),
                int(generation),
            ),
        )
        self.conn.commit()

    def active(
        self,
        *,
        truncation_error: float = 0.0,
        exploration: bool = False,
    ) -> AdaptationDirective:
        if self.use_decc and self._router is not None:
            rows = self._sync_decc()
            row_by_id = {str(r["directive_id"]): r for r in rows}
            candidate_ids = list(row_by_id.keys())
            if exploration:
                chosen_id, _, _, _ = self._router.select(
                    candidate_ids,
                    truncation_error=truncation_error,
                    exploration=True,
                )
                if chosen_id in row_by_id:
                    return self._from_row(row_by_id[chosen_id])
            probs, _, _ = self._router.probabilities(candidate_ids, truncation_error=truncation_error)
            if probs and rows:
                best_row = max(
                    rows,
                    key=lambda r: (
                        round(probs.get(str(r["directive_id"]), 0.0), 9),
                        float(r["held_out_score"]),
                        float(r["score"]),
                        int(r["trials"]),
                    ),
                )
                return self._from_row(best_row)
        row = self.conn.execute(
            """SELECT * FROM directives WHERE active = 1
               ORDER BY held_out_score DESC, score DESC, trials DESC, directive_id ASC LIMIT 1"""
        ).fetchone()
        if row is None:
            row = self.conn.execute(
                "SELECT * FROM directives ORDER BY score DESC, directive_id ASC LIMIT 1"
            ).fetchone()
        return self._from_row(row)

    @staticmethod
    def _from_row(row: sqlite3.Row) -> AdaptationDirective:
        return AdaptationDirective(
            row["directive_id"],
            row["patch_granularity"],
            int(row["probe_depth"]),
            row["reframe"],
            int(row["exploration_patience"]),
        )

    def directives(self, *, active_only: bool = True) -> list[AdaptationDirective]:
        sql = "SELECT * FROM directives"
        if active_only:
            sql += " WHERE active = 1"
        sql += " ORDER BY directive_id"
        return [self._from_row(row) for row in self.conn.execute(sql).fetchall()]

    def record(
        self,
        directive_id: str,
        eta_cog: float,
        *,
        held_out: bool = False,
        surprise: float | None = None,
        truncation_error: float = 0.0,
    ) -> None:
        """Blend a post-adaptation score into the directive's running mean and update DECC."""
        row = self.conn.execute(
            "SELECT trials, score, held_out_score FROM directives WHERE directive_id = ?",
            (directive_id,),
        ).fetchone()
        if row is None:
            return
        trials = int(row["trials"])
        prev_score = float(row["score"])
        held_out_score = float(row["held_out_score"])
        score = (prev_score * trials + float(eta_cog)) / (trials + 1)
        if held_out:
            held_out_score = (held_out_score * trials + float(eta_cog)) / (trials + 1)
        self.conn.execute(
            """UPDATE directives SET score = ?, held_out_score = ?, trials = ?
               WHERE directive_id = ?""",
            (score, held_out_score, trials + 1, directive_id),
        )
        self.conn.commit()
        if self.use_decc and self._router is not None:
            baseline = max(0.05, prev_score) if trials > 0 else 0.25
            eta_val = float(eta_cog)
            if surprise is not None:
                surp = max(0.0, float(surprise))
            elif eta_val <= 0.0 or eta_val < baseline * 0.75:
                surp = max(0.25, baseline - eta_val)
            else:
                surp = 0.0
            reward = 0.0 if (surp > 0.0 or eta_val <= 0.0) else min(2.0, eta_val)
            self._router.observe(
                directive_id,
                reward=reward,
                surprise=surp,
                truncation_error=truncation_error,
            )

    def decc_probabilities(self, truncation_error: float = 0.0) -> dict[str, float]:
        if not self.use_decc or self._router is None:
            return {}
        rows = self._sync_decc()
        probs, _, _ = self._router.probabilities(
            [str(r["directive_id"]) for r in rows],
            truncation_error=truncation_error,
        )
        return probs

    def decc_state(self) -> dict[str, Any] | None:
        if not self.use_decc or self._router is None:
            return None
        return self._router.node_state()

    def evolve(self, *, retained: int = 3) -> dict[str, Any]:
        """Mutate leading directives and retain the best held-out variants."""
        keep = max(1, int(retained))
        leaders = list(
            self.conn.execute(
                """SELECT * FROM directives WHERE active = 1
                   ORDER BY score DESC, held_out_score DESC, directive_id ASC LIMIT ?""",
                (keep,),
            ).fetchall()
        )
        generation = int(
            self.conn.execute("SELECT COALESCE(MAX(generation), 0) FROM directives").fetchone()[0]
        )
        stamp = f"{int(time.time() * 1000)}"
        mutations: list[tuple[AdaptationDirective, float]] = []
        for parent in leaders:
            base = self._from_row(parent)
            variants = (
                replace(
                    base, directive_id=f"{base.directive_id}-deep-{stamp}", probe_depth=base.probe_depth + 1
                ),
                replace(
                    base,
                    directive_id=f"{base.directive_id}-patient-{stamp}",
                    exploration_patience=base.exploration_patience + 1,
                ),
                replace(
                    base,
                    directive_id=f"{base.directive_id}-cut-{stamp}",
                    patch_granularity="module" if base.patch_granularity != "module" else "surgical",
                    reframe="module cut" if base.reframe != "module cut" else "lock tests",
                ),
            )
            for variant in variants:
                score = evaluate_directive(variant)
                self._insert(variant, generation=generation + 1, score=score)
                self.record(variant.directive_id, score, held_out=True)
                mutations.append((variant, score))
        ranked = list(
            self.conn.execute(
                """SELECT directive_id FROM directives
                   ORDER BY held_out_score DESC, score DESC, directive_id ASC LIMIT ?""",
                (keep,),
            ).fetchall()
        )
        active_ids = [str(row["directive_id"]) for row in ranked]
        self.conn.execute("UPDATE directives SET active = 0")
        self.conn.executemany(
            "UPDATE directives SET active = 1 WHERE directive_id = ?", [(item,) for item in active_ids]
        )
        self.conn.commit()
        if self.use_decc:
            self._sync_decc()
        best = max(mutations, key=lambda item: item[1], default=None)
        return {
            "generation": generation + 1,
            "mutations": len(mutations),
            "retained": len(active_ids),
            "active_ids": active_ids,
            "best": best[0].as_dict() if best is not None else None,
        }

    def close(self) -> None:
        self.conn.close()

    def __enter__(self) -> DirectivePool:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()


def evaluate_directive(directive: AdaptationDirective) -> float:
    """Deterministic held-out post-adaptation eta_cog for offline evolution."""
    probe_gain = min(directive.probe_depth, 4) * 0.08
    patience_gain = min(directive.exploration_patience, 4) * 0.06
    granularity_gain = 0.18 if directive.patch_granularity == "surgical" else 0.10
    reframe_gain = 0.12 if directive.reframe in {"lock tests", "module cut"} else 0.04
    penalty = max(0, directive.probe_depth - 4) * 0.05 + max(0, directive.exploration_patience - 5) * 0.04
    return round(0.30 + probe_gain + patience_gain + granularity_gain + reframe_gain - penalty, 6)
