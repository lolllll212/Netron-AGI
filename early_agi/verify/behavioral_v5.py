"""V5 behavioral differential testing and mutation sensitivity.

V5 executes the pre-change and post-change function over a deterministic input
corpus.  Every observation is content-addressed (through an optional
``ColdSink`` when the deployment has one, otherwise an append-only in-memory
list) and the pair is diffed case by case.  It then mutates the candidate source
and asks whether the corpus could tell the mutant apart from the real patch.

V5 is evidence, not a proof: a sampled corpus that matches is reported as
``UNKNOWN`` unless the input domain is genuinely exhausted (no parameters or a
small finite boolean domain).  The ladder still requires V6 for a commit when
V5 cannot prove its sampled obligations.
"""

from __future__ import annotations

import ast
import hashlib
import json
import random
import time
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any

from .certificate import Obligation, Verdict
from .delta_ir import FunctionSlice
from .witness_v4 import (
    ExecutionOutcome,
    InputSpace,
    _Subprocess,
    _is_instance_method,
    _kind_for_exception,
    _parameter_layout,
    _source_digest,
    _with_preamble,
    build_input_space,
)

__all__ = [
    "BehavioralCase",
    "BehavioralDiff",
    "BehavioralVerifier",
    "MutationRecord",
    "V5Result",
    "generate_mutants",
]

_DEFAULT_SAMPLES = 24
_DEFAULT_MUTANTS = 12


def _canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=repr)


def _case_key(args: Sequence[Any], kwargs: Mapping[str, Any]) -> str:
    return hashlib.sha256(_canonical({"args": list(args), "kwargs": dict(kwargs)}).encode()).hexdigest()


def _normalized(outcome: ExecutionOutcome) -> dict[str, Any]:
    return outcome.normalized()


def _cases_equal(left: ExecutionOutcome, right: ExecutionOutcome) -> bool:
    return _canonical(_normalized(left)) == _canonical(_normalized(right))


@dataclass(frozen=True)
class BehavioralCase:
    key: str
    args: tuple[Any, ...]
    kwargs: Mapping[str, Any]
    baseline: ExecutionOutcome | None = None
    candidate: ExecutionOutcome | None = None
    changed: bool = False
    reason: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "kwargs", MappingProxyType(dict(self.kwargs)))
        object.__setattr__(self, "args", tuple(self.args))

    def as_dict(self) -> dict[str, Any]:
        return {
            "key": self.key,
            "args": list(self.args),
            "kwargs": dict(self.kwargs),
            "baseline": self.baseline.as_dict() if self.baseline else None,
            "candidate": self.candidate.as_dict() if self.candidate else None,
            "changed": self.changed,
            "reason": self.reason,
        }


@dataclass(frozen=True)
class BehavioralDiff:
    cases: tuple[BehavioralCase, ...] = ()
    baseline_program: str = ""
    candidate_program: str = ""
    baseline_sha256: str = ""
    candidate_sha256: str = ""
    exhaustive: bool = False
    elapsed_ms: float = 0.0
    sink: str = ""
    sink_records: tuple[str, ...] = ()
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "metadata", MappingProxyType(dict(self.metadata)))

    @property
    def mismatches(self) -> tuple[BehavioralCase, ...]:
        return tuple(case for case in self.cases if case.changed)

    @property
    def matched(self) -> int:
        return sum(1 for case in self.cases if not case.changed)

    @property
    def sample_count(self) -> int:
        return len(self.cases)

    def as_dict(self) -> dict[str, Any]:
        return {
            "cases": [case.as_dict() for case in self.cases],
            "mismatches": [case.as_dict() for case in self.mismatches],
            "sample_count": self.sample_count,
            "matched": self.matched,
            "exhaustive": self.exhaustive,
            "baseline_sha256": self.baseline_sha256,
            "candidate_sha256": self.candidate_sha256,
            "elapsed_ms": self.elapsed_ms,
            "sink": self.sink,
            "sink_records": list(self.sink_records),
            "metadata": dict(self.metadata),
        }


@dataclass(frozen=True)
class MutationRecord:
    name: str
    source_sha256: str
    killed: bool
    samples: int = 0
    reason: str = ""
    first_difference: str = ""

    def as_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "source_sha256": self.source_sha256,
            "killed": self.killed,
            "samples": self.samples,
            "reason": self.reason,
            "first_difference": self.first_difference,
        }


@dataclass(frozen=True)
class V5Result:
    obligations: tuple[Obligation, ...] = ()
    diff: BehavioralDiff | None = None
    mutations: tuple[MutationRecord, ...] = ()
    elapsed_ms: float = 0.0
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "metadata", MappingProxyType(dict(self.metadata)))

    @property
    def sensitivity(self) -> float:
        if not self.mutations:
            return 0.0
        return sum(1 for item in self.mutations if item.killed) / len(self.mutations)

    @property
    def refuted(self) -> bool:
        return any(item.status is Verdict.REFUTED for item in self.obligations)

    def status(self, kind: str) -> Verdict:
        for obligation in self.obligations:
            if obligation.kind == kind:
                return obligation.status
        return Verdict.UNKNOWN

    def as_dict(self) -> dict[str, Any]:
        return {
            "obligations": [item.as_dict() for item in self.obligations],
            "diff": self.diff.as_dict() if self.diff else None,
            "mutations": [item.as_dict() for item in self.mutations],
            "sensitivity": self.sensitivity,
            "elapsed_ms": self.elapsed_ms,
            "metadata": dict(self.metadata),
        }


# ---------------------------------------------------------------------------
# Mutation generation
# ---------------------------------------------------------------------------


class _MutationTransformer(ast.NodeTransformer):
    """Apply exactly one mutation at ``target`` index."""

    def __init__(self, target: int, count_only: bool = False) -> None:
        self.target = target
        self.count_only = count_only
        self.index = 0
        self.applied = False
        self.name = ""

    def _hit(self, name: str) -> bool:
        current = self.index
        self.index += 1
        if self.count_only or current != self.target:
            return False
        self.applied = True
        self.name = name
        return True

    def visit_Constant(self, node: ast.Constant) -> ast.AST:
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            return node
        if not self._hit("constant"):
            return node
        value = node.value
        replacement = value + 1
        if isinstance(value, int):
            replacement = 0 if value != 0 else 1
        elif isinstance(value, float):
            replacement = 0.0 if value != 0.0 else 1.0
        return ast.copy_location(ast.Constant(value=replacement), node)

    def visit_Compare(self, node: ast.Compare) -> ast.AST:
        self.generic_visit(node)
        if not node.ops:
            return node
        if not self._hit("compare"):
            return node
        swap = {
            ast.Eq: ast.NotEq,
            ast.NotEq: ast.Eq,
            ast.Lt: ast.GtE,
            ast.GtE: ast.Lt,
            ast.Gt: ast.LtE,
            ast.LtE: ast.Gt,
            ast.Is: ast.IsNot,
            ast.IsNot: ast.Is,
            ast.In: ast.NotIn,
            ast.NotIn: ast.In,
        }
        node.ops[0] = swap.get(type(node.ops[0]), ast.NotEq)()
        return node

    def visit_BinOp(self, node: ast.BinOp) -> ast.AST:
        self.generic_visit(node)
        if not self._hit("binop"):
            return node
        swap = {
            ast.Add: ast.Sub,
            ast.Sub: ast.Add,
            ast.Mult: ast.FloorDiv,
            ast.Div: ast.Mult,
            ast.FloorDiv: ast.Mult,
            ast.Mod: ast.FloorDiv,
            ast.Pow: ast.Mult,
        }
        node.op = swap.get(type(node.op), ast.Add)()
        return node

    def visit_BoolOp(self, node: ast.BoolOp) -> ast.AST:
        self.generic_visit(node)
        if not self._hit("boolop"):
            return node
        node.op = ast.Or() if isinstance(node.op, ast.And) else ast.And()
        return node

    def visit_UnaryOp(self, node: ast.UnaryOp) -> ast.AST:
        self.generic_visit(node)
        if not isinstance(node.op, ast.Not):
            return node
        if not self._hit("not"):
            return node
        return node.operand


def _find_function(tree: ast.Module, name: str) -> ast.FunctionDef | ast.AsyncFunctionDef | None:
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == name:
            return node
    return None


def _count_mutations(module_source: str, function_name: str) -> int:
    try:
        tree = ast.parse(module_source)
    except SyntaxError:
        return 0
    function = _find_function(tree, function_name)
    if function is None:
        return 0
    transformer = _MutationTransformer(target=-1, count_only=True)
    for statement in function.body:
        transformer.visit(statement)
    return transformer.index


def generate_mutants(
    module_source: str,
    function_name: str,
    *,
    limit: int = _DEFAULT_MUTANTS,
) -> list[tuple[str, str]]:
    """Return ``(name, module_source_with_one_mutation)`` pairs."""

    total = _count_mutations(module_source, function_name)
    if total <= 0:
        return []
    selected = list(range(total))
    random.Random(0xC0DE).shuffle(selected)
    mutants: list[tuple[str, str]] = []
    for target in selected[: max(1, limit)]:
        try:
            tree = ast.parse(module_source)
        except SyntaxError:
            break
        function = _find_function(tree, function_name)
        if function is None:
            break
        transformer = _MutationTransformer(target=target)
        function.body = [transformer.visit(statement) for statement in function.body]
        if not transformer.applied:
            continue
        ast.fix_missing_locations(tree)
        try:
            source = ast.unparse(tree)
        except Exception:
            continue
        mutants.append((f"mutation_{target}_{transformer.name or 'change'}", source))
    return mutants


# ---------------------------------------------------------------------------
# Sink helpers
# ---------------------------------------------------------------------------


class _MemorySink:
    """Tiny append-only fallback when ColdSink cannot be imported."""

    kind = "memory"

    def __init__(self) -> None:
        self._records: list[dict[str, Any]] = []

    def put(self, kind: str, payload: Mapping[str, Any]) -> Any:
        digest = hashlib.sha256(_canonical({"kind": kind, "payload": payload}).encode()).hexdigest()

        class _Record:
            hash = digest

        self._records.append({"hash": digest, "kind": kind, "payload": dict(payload)})
        return _Record()

    def records(self, kinds: Sequence[str] | None = None, **_: Any) -> list[dict[str, Any]]:
        if kinds is None:
            return list(self._records)
        return [record for record in self._records if record["kind"] in kinds]


def _open_default_sink() -> tuple[Any | None, str, str]:
    """Try the real ColdSink; degrade to an in-memory append-only sink."""

    try:
        from early_agi.core.cold_sink import ColdSink  # noqa: PLC0415
    except Exception as exc:  # optional heavy dependency / package import issue
        return _MemorySink(), "memory", f"ColdSink unavailable: {exc}"
    try:
        return ColdSink(":memory:"), "cold_sink", ""
    except Exception as exc:
        return _MemorySink(), "memory", f"ColdSink init failed: {exc}"


class _SinkRecorder:
    def __init__(self, sink: Any | None, *, enabled: bool = True) -> None:
        self.error = ""
        if not enabled:
            self.sink = None
            self.kind = "disabled"
            return
        if sink is not None:
            self.sink = sink
            self.kind = "injected"
            return
        self.sink, self.kind, self.error = _open_default_sink()

    def put(self, kind: str, payload: Mapping[str, Any]) -> str:
        if self.sink is None:
            return ""
        try:
            record = self.sink.put(kind, dict(payload))
        except Exception as exc:
            self.error = str(exc)
            return ""
        return str(getattr(record, "hash", ""))


# ---------------------------------------------------------------------------
# Verifier
# ---------------------------------------------------------------------------


class BehavioralVerifier:
    def __init__(
        self,
        *,
        sink: Any | None = None,
        use_sink: bool = True,
        samples: int = _DEFAULT_SAMPLES,
        seed: int = 0,
        timeout: float = 10.0,
        mutations: int = _DEFAULT_MUTANTS,
        include_params: Iterable[str] | None = None,
    ) -> None:
        self.sink = sink
        self.use_sink = use_sink
        self.samples = max(1, int(samples))
        self.seed = int(seed)
        self.timeout = max(0.1, float(timeout))
        self.max_mutants = max(0, int(mutations))
        self.include_params = None if include_params is None else tuple(include_params)
        self._runner = _Subprocess(timeout=timeout)

    # -- corpus ----------------------------------------------------------
    def _corpus(self, space: InputSpace) -> tuple[list[Mapping[str, Any]], bool]:
        probes = space.probes()
        rows = list(probes)
        # Exhaust small finite domains so "exhaustive" is a real claim.
        product = 1
        for support in space.supports:
            product *= len(support)
            if product > 64:
                break
        if product <= 64:
            combinations: list[dict[str, Any]] = [{}]
            for name, support in zip(space.names, space.supports, strict=False):
                combinations = [
                    {**row, name: value} for row in combinations for value in support
                ]
            rows.extend(combinations)
        rng = random.Random(self.seed ^ 0x5A5A)
        while len(rows) < len(probes) + self.samples:
            rows.append(space.sample(rng))
        unique: list[Mapping[str, Any]] = []
        seen: set[str] = set()
        for row in rows:
            key = _canonical(row)
            if key in seen:
                continue
            seen.add(key)
            unique.append(row)
        exhaustive = (
            (not space.names or all(kind == "bool" for kind in space.kinds))
            and product <= 64
            and len(unique) >= product
            and all(len(support) > 0 for support in space.supports)
        )
        return unique, exhaustive

    def _cases(
        self,
        rows: Sequence[Mapping[str, Any]],
        positional_names: Sequence[str],
        keyword_names: Sequence[str],
    ) -> list[dict[str, Any]]:
        cases = []
        for row in rows:
            args = [row[name] for name in positional_names if name in row]
            kwargs = {name: row[name] for name in keyword_names if name in row}
            cases.append({"args": args, "kwargs": kwargs})
        return cases

    # -- execution -------------------------------------------------------
    def diff(
        self,
        function: FunctionSlice | ast.FunctionDef | ast.AsyncFunctionDef | str,
        *,
        source: str | None = None,
        module_source: str | None = None,
        before_source: str | None = None,
    ) -> BehavioralDiff:
        started = time.perf_counter()
        node, candidate, baseline, module, function_name = _resolve(
            function, source=source, module_source=module_source, before_source=before_source
        )
        recorder = _SinkRecorder(self.sink, enabled=self.use_sink)
        if _is_instance_method(node):
            return BehavioralDiff(
                elapsed_ms=(time.perf_counter() - started) * 1000.0,
                sink=recorder.kind,
                metadata={"error": "instance/class methods need a receiver"},
            )
        positional_names, keyword_names = _parameter_layout(node)
        space = build_input_space(node, seed=self.seed, include=self.include_params)
        rows, exhaustive = self._corpus(space)
        cases = self._cases(rows, positional_names, keyword_names)
        programs = {"candidate": module or candidate}
        if baseline.strip():
            programs["baseline"] = _with_preamble(baseline, module)
        request_cases = [
            {"program": "candidate", "function": function_name, **case} for case in cases
        ]
        if "baseline" in programs:
            request_cases.extend(
                {"program": "baseline", "function": function_name, **case} for case in cases
            )
        outcomes, timed_out, error = self._runner.run(programs, function_name, request_cases)
        by_program: dict[str, list[ExecutionOutcome]] = {"candidate": [], "baseline": []}
        for outcome in outcomes:
            by_program.setdefault(outcome.program, []).append(outcome)
        candidate_outcomes = by_program.get("candidate", [])
        baseline_outcomes = by_program.get("baseline", [])
        records: list[str] = []
        behavior_cases: list[BehavioralCase] = []
        for index, case in enumerate(cases):
            candidate_outcome = candidate_outcomes[index] if index < len(candidate_outcomes) else None
            baseline_outcome = baseline_outcomes[index] if index < len(baseline_outcomes) else None
            key = _case_key(case["args"], case["kwargs"])
            changed = False
            reason = ""
            if baseline_outcome is not None and candidate_outcome is not None:
                changed = not _cases_equal(baseline_outcome, candidate_outcome)
                if changed:
                    if baseline_outcome.returned and candidate_outcome.raised:
                        reason = f"baseline returned; candidate raised {candidate_outcome.exception}"
                    elif baseline_outcome.raised and candidate_outcome.returned:
                        reason = f"baseline raised {baseline_outcome.exception}; candidate returned"
                    elif baseline_outcome.raised and candidate_outcome.raised:
                        reason = (
                            f"baseline raised {baseline_outcome.exception}; "
                            f"candidate raised {candidate_outcome.exception}"
                        )
                    else:
                        reason = "return value differs"
            behavior_cases.append(
                BehavioralCase(
                    key=key,
                    args=tuple(case["args"]),
                    kwargs=case["kwargs"],
                    baseline=baseline_outcome,
                    candidate=candidate_outcome,
                    changed=changed,
                    reason=reason,
                )
            )
            if candidate_outcome is not None:
                digest = recorder.put(
                    "v5_behavior",
                    {
                        "case": key,
                        "phase": "candidate",
                        "function": function_name,
                        "args": case["args"],
                        "kwargs": case["kwargs"],
                        "outcome": candidate_outcome.normalized(),
                    },
                )
                if digest:
                    records.append(digest)
            if baseline_outcome is not None:
                digest = recorder.put(
                    "v5_behavior",
                    {
                        "case": key,
                        "phase": "baseline",
                        "function": function_name,
                        "args": case["args"],
                        "kwargs": case["kwargs"],
                        "outcome": baseline_outcome.normalized(),
                    },
                )
                if digest:
                    records.append(digest)
        elapsed = (time.perf_counter() - started) * 1000.0
        return BehavioralDiff(
            cases=tuple(behavior_cases),
            baseline_program="" if not baseline.strip() else baseline,
            candidate_program=module or candidate,
            baseline_sha256=_source_digest(baseline) if baseline.strip() else "",
            candidate_sha256=_source_digest(module or candidate),
            exhaustive=exhaustive,
            elapsed_ms=elapsed,
            sink=recorder.kind,
            sink_records=tuple(records),
            metadata={
                "function": function_name,
                "samples": len(behavior_cases),
                "timed_out": timed_out,
                "error": error or recorder.error,
                "sink_kind": recorder.kind,
            },
        )

    def mutations(
        self,
        function: FunctionSlice | ast.FunctionDef | ast.AsyncFunctionDef | str,
        *,
        source: str | None = None,
        module_source: str | None = None,
        before_source: str | None = None,
        diff: BehavioralDiff | None = None,
    ) -> tuple[MutationRecord, ...]:
        if self.max_mutants <= 0:
            return ()
        node, candidate, baseline, module, function_name = _resolve(
            function, source=source, module_source=module_source, before_source=before_source
        )
        if diff is None:
            diff = self.diff(
                function,
                source=candidate,
                module_source=module,
                before_source=before_source,
            )
        if not diff.cases:
            return ()
        positional_names, keyword_names = _parameter_layout(node)
        cases = [
            {
                "args": list(case.args),
                "kwargs": dict(case.kwargs),
            }
            for case in diff.cases
        ]
        mutants = generate_mutants(module or candidate, function_name, limit=self.max_mutants)
        records: list[MutationRecord] = []
        original = [case.candidate for case in diff.cases]
        for name, mutant_source in mutants:
            try:
                tree = ast.parse(mutant_source)
            except SyntaxError as exc:
                records.append(
                    MutationRecord(
                        name=name,
                        source_sha256=_source_digest(mutant_source),
                        killed=True,
                        samples=0,
                        reason=f"mutant does not parse: {exc}",
                    )
                )
                continue
            if _find_function(tree, function_name) is None:
                continue
            request_cases = [
                {"program": "mutant", "function": function_name, **case} for case in cases
            ]
            outcomes, _timed, error = self._runner.run(
                {"mutant": mutant_source}, function_name, request_cases
            )
            killed = False
            reason = ""
            first_difference = ""
            if error and not outcomes:
                killed = True
                reason = f"mutant execution failed: {error[:200]}"
            for index, outcome in enumerate(outcomes):
                if index >= len(original):
                    break
                expected = original[index]
                if expected is None:
                    continue
                if not _cases_equal(expected, outcome):
                    killed = True
                    first_difference = _canonical(
                        {
                            "case": cases[index],
                            "expected": expected.normalized(),
                            "mutant": outcome.normalized(),
                        }
                    )[:1000]
                    reason = "corpus distinguished the mutant"
                    break
            records.append(
                MutationRecord(
                    name=name,
                    source_sha256=_source_digest(mutant_source),
                    killed=killed,
                    samples=len(outcomes),
                    reason=reason,
                    first_difference=first_difference,
                )
            )
        return tuple(records)

    # -- obligation integration -----------------------------------------
    def check(
        self,
        function: FunctionSlice | ast.FunctionDef | ast.AsyncFunctionDef | str,
        obligations: Iterable[Obligation] = (),
        *,
        source: str | None = None,
        module_source: str | None = None,
        before_source: str | None = None,
        subject: str = "",
    ) -> V5Result:
        started = time.perf_counter()
        pending = tuple(obligations)
        diff = self.diff(
            function,
            source=source,
            module_source=module_source,
            before_source=before_source,
        )
        mutations = self.mutations(
            function,
            source=source,
            module_source=module_source,
            before_source=before_source,
            diff=diff,
        )
        obligations_out: list[Obligation] = []
        mismatch_kinds = {
            _kind_for_exception((case.candidate.exception if case.candidate else "") or "")
            for case in diff.mismatches
        }
        for obligation in pending:
            if obligation.status is not Verdict.UNKNOWN:
                obligations_out.append(obligation)
            elif obligation.kind in mismatch_kinds and diff.mismatches:
                case = diff.mismatches[0]
                obligations_out.append(
                    obligation.with_status(
                        Verdict.REFUTED,
                        validator="V5",
                        detail=f"behavioral diff case {case.key[:12]}: {case.reason}",
                        evidence=(case.key,),
                    )
                )
            else:
                obligations_out.append(
                    obligation.with_status(
                        Verdict.UNKNOWN,
                        validator="V5",
                        detail="behavioral corpus did not refute this obligation",
                    )
                )
        if diff.mismatches:
            first = diff.mismatches[0]
            obligations_out.append(
                Obligation(
                    kind="v5_behavioral_diff",
                    status=Verdict.REFUTED,
                    subject=subject,
                    detail=f"{len(diff.mismatches)} of {diff.sample_count} cases changed; first: {first.reason}",
                    validator="V5",
                    evidence=(first.key,),
                )
            )
        else:
            status = (
                Verdict.PROVED
                if diff.exhaustive and diff.sample_count and diff.baseline_program
                else Verdict.UNKNOWN
            )
            detail = (
                "exhaustive finite corpus matched baseline"
                if status is Verdict.PROVED
                else f"{diff.sample_count} sampled cases matched baseline; sampling is not a proof"
            )
            obligations_out.append(
                Obligation(
                    kind="v5_behavioral_diff",
                    status=status,
                    subject=subject,
                    detail=detail,
                    validator="V5",
                    evidence=tuple(diff.sink_records[:3]),
                )
            )
        killed = sum(1 for item in mutations if item.killed)
        if not mutations:
            mutation_status = Verdict.UNKNOWN
            mutation_detail = "no mutable AST sites found"
        elif killed == len(mutations):
            mutation_status = Verdict.PROVED
            mutation_detail = f"corpus killed {killed}/{len(mutations)} generated mutants"
        else:
            mutation_status = Verdict.UNKNOWN
            survivors = [item.name for item in mutations if not item.killed]
            mutation_detail = (
                f"corpus killed {killed}/{len(mutations)} mutants; survivors: "
                + ", ".join(survivors[:8])
            )
        obligations_out.append(
            Obligation(
                kind="v5_mutation_sensitivity",
                status=mutation_status,
                subject=subject,
                detail=mutation_detail,
                validator="V5",
                evidence=tuple(item.name for item in mutations if item.killed)[:8],
            )
        )
        elapsed = (time.perf_counter() - started) * 1000.0
        return V5Result(
            obligations=tuple(obligations_out),
            diff=diff,
            mutations=mutations,
            elapsed_ms=elapsed,
            metadata={
                "subject": subject,
                "sink": diff.sink,
                "samples": diff.sample_count,
                "exhaustive": diff.exhaustive,
                "mutants": len(mutations),
                "sensitivity": sum(1 for item in mutations if item.killed) / len(mutations)
                if mutations
                else 0.0,
            },
        )

    def __call__(self, *args: Any, **kwargs: Any) -> V5Result:
        return self.check(*args, **kwargs)


def _resolve(
    function: FunctionSlice | ast.FunctionDef | ast.AsyncFunctionDef | str,
    *,
    source: str | None,
    module_source: str | None,
    before_source: str | None,
) -> tuple[ast.FunctionDef | ast.AsyncFunctionDef, str, str, str, str]:
    if isinstance(function, FunctionSlice):
        candidate = source or function.after_source or function.before_source
        baseline = before_source if before_source is not None else function.before_source
        module = module_source or candidate
        tree = ast.parse(candidate)
        name = function.name
        node = next(
            (
                item
                for item in ast.walk(tree)
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)) and item.name == name
            ),
            None,
        )
        if node is None:
            node = next(
                (item for item in ast.walk(tree) if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef))),
                None,
            )
        if node is None:
            raise ValueError("delta slice contains no function")
        return node, candidate, baseline, module, node.name
    if isinstance(function, str):
        tree = ast.parse(function)
        node = next(
            (item for item in ast.walk(tree) if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef))),
            None,
        )
        if node is None:
            raise ValueError("source contains no function")
        return node, function, before_source or "", module_source or function, node.name
    return (
        function,
        source or ast.unparse(function),
        before_source or "",
        module_source or source or ast.unparse(function),
        function.name,
    )
