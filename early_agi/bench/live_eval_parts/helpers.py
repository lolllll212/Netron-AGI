"""Opt-in, budgeted external-grader evaluation. Never run implicitly by pytest.

Usage: python -m early_agi.bench.live_eval --help
"""

from __future__ import annotations

import threading
import time
import urllib.error
from dataclasses import replace
from http.client import HTTPException

from ...llm.client import LLMError, LLMUnavailable
from ..fixtures import builtin_fixtures, hard_stall_fixtures, tangled_fixtures
from ..live_monitor import LiveMonitor


def evaluation_pack():
    """Eight isolated multi-file tasks; candidates/hints never enter live prompts."""
    return tuple(
        {f.id: f for f in (*builtin_fixtures(), *tangled_fixtures(), *hard_stall_fixtures())}.values()
    )


class BudgetRouter:
    """Coordinator-shared token/turn reservations, including parallel requests.

    UTF-8 bytes conservatively bound input tokens for byte-based model tokenizers.
    Release active reservations in finally. Track uncertain provider consumption
    separately as a conservative budget charge, never as an in-flight lease.
    This is a local safety bound, not a dollar/billing guarantee.
    """

    offline = False
    name = "budgeted_openai_compatible"

    def __init__(self, fast, deep, *, token_budget: int, k: int, max_tokens: int, monitor=None):
        self.fast, self.deep = fast, deep
        self.monitor = monitor or LiveMonitor(api_key="")
        self.budget_exhausted = False
        self.token_budget, self.k, self.max_tokens = token_budget, k, max_tokens
        self.reserved = 0
        self.spent = 0
        self.in_flight = 0
        self.unknown_usage_upper_bound = 0
        self.turns = 0
        self._lock = threading.Lock()

    def begin_task(self):
        self.turns = 0

    def propose(self, request):
        # No fixture identity, canned hints, hidden tests, or candidate labels.
        clean = replace(
            request,
            fixture_id="task",
            files={p: text for p, text in request.files.items() if p in request.allowed_paths},
            active_constraints=(),
            orchestrator="repair",
        )
        bound = sum(len(m["content"].encode("utf-8")) for m in clean.messages()) + self.max_tokens + 512
        # Include worst-case retry reservations: failures may have consumed usage
        # even if an upstream 5xx obscures the successful provider response.
        unit_bound = bound
        bound *= 1 + max(self.fast.max_retries, self.deep.max_retries)
        with self._lock:
            if self.monitor.stopped:
                raise RuntimeError("transport circuit open; no further requests")
            if self.turns >= self.k:
                raise RuntimeError("task turn budget exhausted")
            if self.reserved + bound > self.token_budget:
                self.budget_exhausted = True
                self.monitor.emit("token_budget_exhausted", reserved=self.reserved, next_reservation=bound)
                raise RuntimeError("arm token reservation budget exhausted")
            self.turns += 1
            self.reserved += bound
            self.in_flight += bound
        client = self.deep if request.orchestrator == "reframe" else self.fast
        reply = None
        failure = None
        started = time.perf_counter()
        try:
            with self.monitor.waiting(model=client.model, timeout=client.timeout_s):
                reply = client.propose(clean)
            self.monitor.success()
            self.monitor.emit("grading_start", tokens=reply.tokens)
            if reply.raw.get("candidate_schema_error"):
                self.monitor.emit("candidate_schema_rejected", reason=reply.raw["candidate_schema_error"])
            return reply
        except BaseException as exc:
            failure = exc
            if not isinstance(exc, Exception):
                raise
            transport = isinstance(exc, (LLMUnavailable, OSError, HTTPException, urllib.error.URLError)) or (
                isinstance(exc, LLMError) and "returned HTTP" in str(exc)
            )
            self.monitor.failure(exc, transport=transport, latency_ms=(time.perf_counter() - started) * 1000)
            raise
        finally:
            # Always close the local lease, including interrupts and worker
            # timeouts. Unknown server-side consumption stays budget-charged in
            # a separate account; release is NOT evidence of zero billing.
            with self._lock:
                self.in_flight -= bound
                self.reserved -= bound
                if reply is not None:
                    self.spent += reply.tokens
                    self.reserved += reply.tokens
                    unknown = min(bound, unit_bound * int(reply.raw.get("uncertain_usage_attempts", 0)))
                else:
                    attempts = getattr(failure, "uncertain_usage_attempts", None)
                    unknown = bound if attempts is None else min(bound, unit_bound * attempts)
                self.unknown_usage_upper_bound += unknown
                self.reserved += unknown

    def telemetry(self):
        with self._lock:
            return {
                "tokens": self.spent,
                "token_reservations": self.reserved,
                "unresolved_token_reservations": self.in_flight,
                "unknown_usage_token_upper_bound": self.unknown_usage_upper_bound,
                "provider_usage_complete": self.unknown_usage_upper_bound == 0,
                "rate_limit_retries": self.fast.rate_limit_retries + self.deep.rate_limit_retries,
                "requests_sent": self.fast.requests_sent + self.deep.requests_sent,
            }
