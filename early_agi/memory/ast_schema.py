"""Guarded AST anti-unification and proof-carrying edit schemas.

Schemas are *untrusted candidates*, never proofs.  Instantiated source must still
pass the ordinary V0-V6 ladder and ``can_commit`` before any workspace write.
The anti-unifier deliberately rejects structural rewrites and vacuous wildcards:
only identifiers, literals, and small typed expression positions can vary.
"""

from __future__ import annotations

import ast
import hashlib
import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any

__all__ = [
    "AssumptionVerdict",
    "AstEditSchema",
    "AstHole",
    "InstantiationResult",
    "ProofCarryingMetadata",
    "anti_unify",
    "export_quotient_agent",
    "instantiate_schema",
    "verify_node_assumptions",
    "verify_quotient_export",
]

_MAX_HOLE_RATIO = 0.35
_MAX_HOLE_EXPRESSION_NODES = 24
_LITERAL_TYPES = (bool, int, float, str, bytes, type(None))
_PURE_BUILTINS = frozenset(
    {
        "abs",
        "all",
        "any",
        "bool",
        "dict",
        "enumerate",
        "float",
        "int",
        "len",
        "list",
        "max",
        "min",
        "range",
        "round",
        "set",
        "sorted",
        "str",
        "sum",
        "tuple",
        "zip",
    }
)


def _freeze(value: Any) -> Any:
    if isinstance(value, Mapping):
        return MappingProxyType({str(key): _freeze(item) for key, item in value.items()})
    if isinstance(value, (list, tuple)):
        return tuple(_freeze(item) for item in value)
    if isinstance(value, (set, frozenset)):
        return frozenset(value)
    return value


def _plain(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    if isinstance(value, (set, frozenset)):
        return sorted(value)
    return value


def _digest(value: Any) -> str:
    encoded = json.dumps(_plain(value), sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class ProofCarryingMetadata:
    """Auditable evidence attached to a promoted schema, not a portable proof."""

    predicate: str
    assumptions: tuple[str, ...]
    proof_hash: str
    cert_digest: str
    eta_cog_gain: float = 0.0
    regression_bounds: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "predicate", str(self.predicate))
        object.__setattr__(self, "assumptions", tuple(str(item) for item in self.assumptions))
        object.__setattr__(self, "proof_hash", str(self.proof_hash))
        object.__setattr__(self, "cert_digest", str(self.cert_digest))
        object.__setattr__(self, "eta_cog_gain", float(self.eta_cog_gain))
        object.__setattr__(self, "regression_bounds", _freeze(dict(self.regression_bounds)))

    @classmethod
    def from_certificate(
        cls,
        certificate: Any,
        *,
        predicate: str,
        assumptions: Sequence[str],
        eta_cog_gain: float = 0.0,
        regression_bounds: Mapping[str, Any] | None = None,
    ) -> ProofCarryingMetadata:
        data = certificate.to_bytes()
        return cls(
            predicate=predicate,
            assumptions=tuple(assumptions),
            proof_hash=hashlib.sha256(data).hexdigest(),
            cert_digest=str(certificate.digest),
            eta_cog_gain=eta_cog_gain,
            regression_bounds=dict(regression_bounds or {}),
        )

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any]) -> ProofCarryingMetadata:
        return cls(
            predicate=str(raw.get("predicate", "can_commit")),
            assumptions=tuple(str(item) for item in raw.get("assumptions", ())),
            proof_hash=str(raw.get("proof_hash", "")),
            cert_digest=str(raw.get("cert_digest", "")),
            eta_cog_gain=float(raw.get("eta_cog_gain", 0.0) or 0.0),
            regression_bounds=dict(raw.get("regression_bounds", {})),
        )

    def as_dict(self) -> dict[str, Any]:
        return {
            "predicate": self.predicate,
            "assumptions": list(self.assumptions),
            "proof_hash": self.proof_hash,
            "cert_digest": self.cert_digest,
            "eta_cog_gain": self.eta_cog_gain,
            "regression_bounds": _plain(self.regression_bounds),
        }


@dataclass(frozen=True)
class AstHole:
    key: str
    kind: str
    node_kind: str
    values: tuple[str, ...]
    path: tuple[str | int, ...] = ()

    def as_dict(self) -> dict[str, Any]:
        return {
            "key": self.key,
            "kind": self.kind,
            "node_kind": self.node_kind,
            "values": list(self.values),
            "path": list(self.path),
        }

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any]) -> AstHole:
        return cls(
            key=str(raw["key"]),
            kind=str(raw["kind"]),
            node_kind=str(raw["node_kind"]),
            values=tuple(str(item) for item in raw.get("values", ())),
            path=tuple(raw.get("path", ())),
        )


@dataclass(frozen=True)
class AstEditSchema:
    """A typed, statement-skeleton-preserving AST rewrite template."""

    template: str
    holes: tuple[AstHole, ...]
    hole_count: int
    total_ast_nodes: int
    support: int = 2
    orthant: str = ""
    assumptions: tuple[str, ...] = ()
    proof: ProofCarryingMetadata | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.total_ast_nodes <= 0:
            raise ValueError("schema needs a non-empty AST")
        if self.hole_count / self.total_ast_nodes > _MAX_HOLE_RATIO:
            raise ValueError("schema exceeds the maximum hole ratio")
        object.__setattr__(self, "holes", tuple(self.holes))
        object.__setattr__(self, "assumptions", tuple(str(item) for item in self.assumptions))
        object.__setattr__(self, "metadata", _freeze(dict(self.metadata)))

    @property
    def hole_ratio(self) -> float:
        return self.hole_count / self.total_ast_nodes

    @property
    def digest(self) -> str:
        return _digest(self.as_dict())

    def as_dict(self) -> dict[str, Any]:
        return {
            "template": self.template,
            "holes": [hole.as_dict() for hole in self.holes],
            "hole_count": self.hole_count,
            "total_ast_nodes": self.total_ast_nodes,
            "hole_ratio": self.hole_ratio,
            "support": self.support,
            "orthant": self.orthant,
            "assumptions": list(self.assumptions),
            "proof": self.proof.as_dict() if self.proof else None,
            "metadata": _plain(self.metadata),
        }

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any]) -> AstEditSchema:
        proof = raw.get("proof")
        return cls(
            template=str(raw["template"]),
            holes=tuple(AstHole.from_mapping(item) for item in raw.get("holes", ())),
            hole_count=int(raw["hole_count"]),
            total_ast_nodes=int(raw["total_ast_nodes"]),
            support=int(raw.get("support", 2)),
            orthant=str(raw.get("orthant", "")),
            assumptions=tuple(str(item) for item in raw.get("assumptions", ())),
            proof=ProofCarryingMetadata.from_mapping(proof) if isinstance(proof, Mapping) else None,
            metadata=dict(raw.get("metadata", {})),
        )


@dataclass(frozen=True)
class InstantiationResult:
    before_src: str
    after_src: str
    bindings: Mapping[str, str]
    schema_digest: str
    trusted: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "bindings", _freeze(dict(self.bindings)))


@dataclass(frozen=True)
class AssumptionVerdict:
    ok: bool
    reasons: tuple[str, ...] = ()

    def __bool__(self) -> bool:
        return self.ok


@dataclass
class _Alignment:
    count: int
    values: dict[str, dict[int, str]] = field(default_factory=dict)
    kinds: dict[str, tuple[str, str]] = field(default_factory=dict)
    paths: dict[str, tuple[str | int, ...]] = field(default_factory=dict)
    renames: list[dict[str, str]] = field(default_factory=lambda: [{} for _ in range(128)])
    failed: bool = False

    def hole(
        self,
        kind: str,
        node_kind: str,
        base: Any,
        other: Any,
        index: int,
        path: tuple[str | int, ...],
    ) -> bool:
        key = f"{kind}:{base!r}"
        if kind in {"symbol", "literal", "target_ast", "post_invariant"}:
            original = self.renames[index]
            previous = original.get(repr(base))
            if previous is not None and previous != repr(other):
                self.failed = True
                return False
            reverse = self.renames[index + 1]
            previous_reverse = reverse.get(repr(other))
            if previous_reverse is not None and previous_reverse != repr(base):
                self.failed = True
                return False
            original[repr(base)] = repr(other)
            reverse[repr(other)] = repr(base)
        self.kinds.setdefault(key, (kind, node_kind))
        self.paths.setdefault(key, path)
        self.values.setdefault(key, {})[index] = _source_value(other)
        return True


def _placeholder(key: str) -> str:
    kind, separator, value = key.partition(":")
    if separator and re.fullmatch(r"(?:LIT_[A-Z]+_\d+|fn\d+|arg\d+|v\d+|cls\d+)", value):
        return value
    return f"{kind}_{hashlib.sha256(key.encode('utf-8')).hexdigest()[:12]}"


def _source_value(value: Any) -> str:
    if isinstance(value, ast.AST):
        try:
            return ast.unparse(value)
        except Exception:
            return type(value).__name__
    if isinstance(value, ast.Constant):
        return repr(value.value)
    if isinstance(value, (bool, int, float, str, bytes)) or value is None:
        return repr(value)
    return str(value)


def _display_value(node: ast.AST, field_name: str | None) -> Any:
    if field_name is not None:
        return getattr(node, field_name, None)
    if isinstance(node, ast.Constant):
        return node.value
    return node


def _is_literal(node: ast.AST) -> bool:
    return isinstance(node, ast.Constant) and isinstance(node.value, _LITERAL_TYPES)


def _align_nodes(
    base: Any,
    other: Any,
    index: int,
    path: tuple[str | int, ...],
    alignment: _Alignment,
    *,
    allow_expression_hole: bool,
) -> bool:
    if alignment.failed:
        return False
    if isinstance(base, ast.AST) and isinstance(other, ast.AST):
        if type(base) is not type(other):
            if (
                allow_expression_hole
                and isinstance(base, ast.expr)
                and isinstance(other, ast.expr)
                and len(list(ast.walk(base))) <= _MAX_HOLE_EXPRESSION_NODES
                and len(list(ast.walk(other))) <= _MAX_HOLE_EXPRESSION_NODES
            ):
                return alignment.hole("target_ast", type(base).__name__, base, other, index, path)
            alignment.failed = True
            return False
        if isinstance(base, ast.Name) and base.id != other.id:
            return alignment.hole("symbol", "Name", base.id, other.id, index, (*path, "id"))
        if isinstance(base, ast.arg) and base.arg != other.arg:
            return alignment.hole("symbol", "arg", base.arg, other.arg, index, (*path, "arg"))
        if isinstance(base, ast.Attribute) and base.attr != other.attr:
            return alignment.hole("symbol", "Attribute", base.attr, other.attr, index, (*path, "attr"))
        if (
            isinstance(base, (ast.FunctionDef, ast.AsyncFunctionDef))
            and base.name != other.name
            and not alignment.hole("symbol", "FunctionName", base.name, other.name, index, (*path, "name"))
        ):
            return False
        if _is_literal(base) and _is_literal(other) and base.value != other.value:
            if type(base.value) is type(other.value):
                return alignment.hole(
                    "literal",
                    type(base.value).__name__,
                    base.value,
                    other.value,
                    index,
                    path,
                )
            return alignment.hole("target_ast", type(base).__name__, base, other, index, path)
        if isinstance(base, ast.Assert):
            if not _align_nodes(
                base.test, other.test, index, (*path, "test"), alignment, allow_expression_hole=False
            ):
                if not alignment.hole(
                    "post_invariant", "bool_expr", base.test, other.test, index, (*path, "test")
                ):
                    return False
                alignment.failed = False
            return _align_nodes(
                base.msg, other.msg, index, (*path, "msg"), alignment, allow_expression_hole=True
            )
        for field_name in base._fields:
            if field_name in {"name", "arg", "id", "attr"}:
                continue
            left = getattr(base, field_name, None)
            right = getattr(other, field_name, None)
            expression_hole = field_name in {"value", "slice", "args", "elts", "values", "keywords"}
            if isinstance(left, list) and isinstance(right, list):
                if len(left) != len(right):
                    alignment.failed = True
                    return False
                for position, (left_item, right_item) in enumerate(zip(left, right, strict=True)):
                    if not _align_nodes(
                        left_item,
                        right_item,
                        index,
                        (*path, field_name, position),
                        alignment,
                        allow_expression_hole=expression_hole,
                    ):
                        return False
            elif not _align_nodes(
                left,
                right,
                index,
                (*path, field_name),
                alignment,
                allow_expression_hole=expression_hole,
            ):
                return False
        return True
    if isinstance(base, ast.AST) != isinstance(other, ast.AST):
        alignment.failed = True
        return False
    if type(base) is not type(other):
        alignment.failed = True
        return False
    if base != other:
        alignment.failed = True
        return False
    return True


def _replace_holes(
    base: Any,
    other: Any,
    index: int,
    path: tuple[str | int, ...],
    alignment: _Alignment,
    replacements: dict[tuple[str | int, ...], str],
) -> Any:
    if isinstance(base, ast.AST) and isinstance(other, ast.AST):
        if type(base) is not type(other):
            key = f"target_ast:{base!r}"
            if key in alignment.values:
                replacements[path] = key
                return ast.Name(id=_placeholder(key), ctx=ast.Load())
            return base
        if isinstance(base, ast.Name) and base.id != other.id:
            key = f"symbol:{base.id!r}"
            replacements[(*path, "id")] = key
            return ast.copy_location(ast.Name(id=_placeholder(key), ctx=base.ctx), base)
        if isinstance(base, ast.arg) and base.arg != other.arg:
            key = f"symbol:{base.arg!r}"
            replacements[(*path, "arg")] = key
            clone = ast.arg(arg=_placeholder(key), annotation=base.annotation)
            return ast.copy_location(clone, base)
        if isinstance(base, ast.Attribute) and base.attr != other.attr:
            key = f"symbol:{base.attr!r}"
            replacements[(*path, "attr")] = key
            clone = ast.Attribute(value=base.value, attr=_placeholder(key), ctx=base.ctx)
            return ast.copy_location(clone, base)
        if isinstance(base, (ast.FunctionDef, ast.AsyncFunctionDef)) and base.name != other.name:
            key = f"symbol:{base.name!r}"
            replacements[(*path, "name")] = key
            base.name = _placeholder(key)
        if _is_literal(base) and _is_literal(other) and base.value != other.value:
            kind = "literal" if type(base.value) is type(other.value) else "target_ast"
            key = f"{kind}:{base.value!r}" if kind == "literal" else f"target_ast:{base!r}"
            replacements[path] = key
            return ast.copy_location(ast.Name(id=_placeholder(key), ctx=ast.Load()), base)
        if isinstance(base, ast.Assert) and ast.dump(base.test) != ast.dump(other.test):
            key = f"post_invariant:{base.test!r}"
            replacements[(*path, "test")] = key
            base.test = ast.Name(id=_placeholder(key), ctx=ast.Load())
        for field_name in base._fields:
            if field_name in {"name", "arg", "id", "attr"}:
                continue
            left = getattr(base, field_name, None)
            right = getattr(other, field_name, None)
            if isinstance(left, list) and isinstance(right, list):
                setattr(
                    base,
                    field_name,
                    [
                        _replace_holes(
                            left_item,
                            right_item,
                            index,
                            (*path, field_name, position),
                            alignment,
                            replacements,
                        )
                        for position, (left_item, right_item) in enumerate(zip(left, right, strict=True))
                    ],
                )
            else:
                setattr(
                    base,
                    field_name,
                    _replace_holes(left, right, index, (*path, field_name), alignment, replacements),
                )
    return base


def _set_replacement(root: Any, path: Sequence[str | int], key: str) -> None:
    if not path:
        raise ValueError("cannot replace the module root")
    parent = _node_at(root, path[:-1])
    final = path[-1]
    placeholder = _placeholder(key)
    if isinstance(final, int):
        parent[final] = ast.Name(id=placeholder, ctx=ast.Load())
        return
    current = getattr(parent, final)
    if isinstance(current, ast.AST):
        setattr(parent, final, ast.Name(id=placeholder, ctx=ast.Load()))
    else:
        setattr(parent, final, placeholder)


def anti_unify(
    diffs: Sequence[tuple[str, str] | Mapping[str, str]],
    *,
    orthant: str = "",
    assumptions: Sequence[str] = (),
    proof: ProofCarryingMetadata | None = None,
) -> AstEditSchema | None:
    """Return a typed schema for same-skeleton winning diffs, otherwise None."""

    if len(diffs) < 2:
        return None
    pairs: list[tuple[str, str]] = []
    for item in diffs:
        if isinstance(item, Mapping):
            before = item.get("before_src", item.get("before", ""))
            after = item.get("after_src", item.get("after", ""))
        else:
            before, after = item
        pairs.append((str(before), str(after)))
    try:
        after_trees = [ast.parse(after) for _, after in pairs]
    except SyntaxError:
        return None
    alignment = _Alignment(count=len(pairs))
    for index in range(1, len(after_trees)):
        if not _align_nodes(
            after_trees[0], after_trees[index], index, (), alignment, allow_expression_hole=False
        ):
            return None
        # Reject different statement/CFG skeletons even when expression holes
        # happened to align every differing leaf.
        skeleton_a = [type(node).__name__ for node in ast.walk(after_trees[0]) if isinstance(node, ast.stmt)]
        skeleton_b = [
            type(node).__name__ for node in ast.walk(after_trees[index]) if isinstance(node, ast.stmt)
        ]
        if skeleton_a != skeleton_b:
            return None
    if not alignment.values:
        return None
    holes: list[AstHole] = []
    for key in sorted(alignment.values):
        kind, node_kind = alignment.kinds[key]
        values = dict(alignment.values[key])
        # The first example supplies the template-side value; later examples
        # supply one observation each.  Missing observations are not a schema.
        if set(values) != set(range(1, len(pairs))):
            return None
        first = _source_value(_path_value(after_trees[0], alignment.paths[key]))
        ordered = (first, *(values[index] for index in range(1, len(pairs))))
        holes.append(AstHole(key, kind, node_kind, ordered, alignment.paths[key]))
    import copy

    original = copy.deepcopy(after_trees[0])
    replacements: dict[tuple[str | int, ...], str] = {}
    for index in range(1, len(after_trees)):
        clone = copy.deepcopy(original)
        _replace_holes(clone, after_trees[index], index, (), alignment, replacements)
    template_tree = copy.deepcopy(original)
    for path, key in replacements.items():
        _set_replacement(template_tree, path, key)
    total_nodes = len(list(ast.walk(template_tree)))
    hole_count = len(replacements)
    if total_nodes <= 0 or hole_count == 0 or hole_count / total_nodes > _MAX_HOLE_RATIO:
        return None
    template = ast.unparse(ast.fix_missing_locations(template_tree)) + "\n"
    return AstEditSchema(
        template=template,
        holes=tuple(holes),
        hole_count=hole_count,
        total_ast_nodes=total_nodes,
        support=len(pairs),
        orthant=orthant,
        assumptions=tuple(assumptions),
        proof=proof,
    )


def _path_value(root: Any, path: Sequence[str | int]) -> Any:
    node = root
    for segment in path:
        if isinstance(segment, int):
            node = node[segment]
        elif isinstance(node, list):
            raise KeyError(path)
        else:
            node = getattr(node, segment)
    if isinstance(node, ast.Constant):
        return node.value
    return node


def _node_at(root: Any, path: Sequence[str | int]) -> Any:
    node = root
    for segment in path:
        node = node[segment] if isinstance(segment, int) else getattr(node, segment)
    return node


def _binding_text(hole: AstHole, value: Any) -> str | None:
    if hole.kind == "symbol":
        text = str(value)
        return text if text.isidentifier() else None
    if hole.kind == "literal":
        expected = hole.node_kind
        if isinstance(value, ast.Name):
            prefix = "NONE" if expected == "NoneType" else expected.upper()
            return value.id if re.fullmatch(rf"LIT_{prefix}_\d+", value.id) else None
        if expected == "NoneType":
            return "None" if value is None else None
        if type(value).__name__ != expected:
            return None
        return repr(value)
    text = _source_value(value)
    if not text or len(text) > 2000 or "\x00" in text:
        return None
    return text


def instantiate_schema(
    schema: AstEditSchema,
    target_src: str,
    probe_bindings: Mapping[str, Any] | None = None,
) -> InstantiationResult | None:
    """Re-ground every hole on a target AST; partial instantiation is rejected."""

    try:
        target_tree = ast.parse(target_src)
        template_tree = ast.parse(schema.template)
    except SyntaxError:
        return None
    # Never relax the CFG guard during instantiation either.
    template_skeleton = [
        type(node).__name__ for node in ast.walk(template_tree) if isinstance(node, ast.stmt)
    ]
    target_skeleton = [type(node).__name__ for node in ast.walk(target_tree) if isinstance(node, ast.stmt)]
    if template_skeleton != target_skeleton:
        return None
    supplied = dict(probe_bindings or {})
    bindings: dict[str, str] = {}
    for hole in schema.holes:
        raw = supplied.get(hole.key, supplied.get("@" + _placeholder(hole.key), supplied.get(hole.kind)))
        if raw is None:
            try:
                target_value = _node_at(target_tree, hole.path)
            except (AttributeError, IndexError, KeyError, TypeError):
                return None
            if isinstance(target_value, ast.Constant):
                target_value = target_value.value
        else:
            target_value = raw
        text = _binding_text(hole, target_value)
        if text is None:
            return None
        bindings[_placeholder(hole.key)] = text
    after = schema.template
    for placeholder, text in sorted(bindings.items(), key=lambda item: -len(item[0])):
        after = after.replace(placeholder, text)
    try:
        reparsed = ast.parse(after)
    except SyntaxError:
        return None
    if any(
        isinstance(node, ast.Name)
        and node.id.startswith(("symbol_", "literal_", "target_ast_", "post_invariant_"))
        for node in ast.walk(reparsed)
    ):
        return None
    return InstantiationResult(target_src, after, bindings, schema.digest)


def _called_names(tree: ast.AST) -> set[str]:
    return {
        node.func.id
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
    }


def _defined_names(tree: ast.AST) -> set[str]:
    names = {
        node.name
        for node in ast.walk(tree)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
    }
    names.update(
        node.id for node in ast.walk(tree) if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store)
    )
    return names


def _safe_precondition(expression: ast.AST, values: Mapping[str, Any]) -> bool | None:
    if isinstance(expression, ast.Constant) and isinstance(expression.value, (bool, int, float, str)):
        return bool(expression.value)
    if isinstance(expression, ast.Name):
        return bool(values.get(expression.id)) if expression.id in values else None
    if isinstance(expression, ast.BoolOp) and isinstance(expression.op, (ast.And, ast.Or)):
        evaluated = [_safe_precondition(item, values) for item in expression.values]
        if any(item is None for item in evaluated):
            return None
        return all(evaluated) if isinstance(expression.op, ast.And) else any(evaluated)
    if isinstance(expression, ast.UnaryOp) and isinstance(expression.op, ast.Not):
        value = _safe_precondition(expression.operand, values)
        return None if value is None else not value
    if isinstance(expression, ast.Compare):
        left = _safe_value(expression.left, values)
        if left is _UNKNOWN:
            return None
        current = left
        for operator, comparator in zip(expression.ops, expression.comparators, strict=True):
            right = _safe_value(comparator, values)
            if right is _UNKNOWN:
                return None
            if isinstance(operator, ast.Eq):
                result = current == right
            elif isinstance(operator, ast.NotEq):
                result = current != right
            elif isinstance(operator, ast.Lt):
                result = current < right
            elif isinstance(operator, ast.LtE):
                result = current <= right
            elif isinstance(operator, ast.Gt):
                result = current > right
            elif isinstance(operator, ast.GtE):
                result = current >= right
            elif isinstance(operator, ast.Is):
                result = current is right
            elif isinstance(operator, ast.IsNot):
                result = current is not right
            else:
                return None
            if not result:
                return False
            current = right
        return True
    return None


class _Unknown:
    pass


_UNKNOWN = _Unknown()


def _safe_value(expression: ast.AST, values: Mapping[str, Any]) -> Any:
    if isinstance(expression, ast.Constant):
        return expression.value
    if isinstance(expression, ast.Name):
        return values.get(expression.id, _UNKNOWN)
    if isinstance(expression, ast.UnaryOp) and isinstance(expression.op, (ast.UAdd, ast.USub)):
        value = _safe_value(expression.operand, values)
        if value is _UNKNOWN or not isinstance(value, (int, float)):
            return _UNKNOWN
        return value if isinstance(expression.op, ast.UAdd) else -value
    if isinstance(expression, ast.BinOp) and isinstance(
        expression.op, (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Mod)
    ):
        left = _safe_value(expression.left, values)
        right = _safe_value(expression.right, values)
        if left is _UNKNOWN or right is _UNKNOWN:
            return _UNKNOWN
        try:
            if isinstance(expression.op, ast.Add):
                return left + right
            if isinstance(expression.op, ast.Sub):
                return left - right
            if isinstance(expression.op, ast.Mult):
                return left * right
            if isinstance(expression.op, ast.Div):
                return left / right
            return left % right
        except (ArithmeticError, TypeError, ValueError):
            return _UNKNOWN
    return _UNKNOWN


def verify_node_assumptions(
    node: AstEditSchema | Mapping[str, Any],
    target_src: str,
    target_types: Mapping[str, Any] | None = None,
) -> AssumptionVerdict:
    """Re-check proof assumptions on the target repository before schema use."""

    schema = node if isinstance(node, AstEditSchema) else AstEditSchema.from_mapping(node)
    try:
        tree = ast.parse(target_src)
    except SyntaxError as exc:
        return AssumptionVerdict(False, (f"target does not parse: {exc}",))
    reasons: list[str] = []
    calls = _called_names(tree)
    defined = _defined_names(tree)
    functions = {
        node.name: node
        for node in ast.walk(tree)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    }
    values = dict(target_types or {})
    for assumption in schema.assumptions:
        kind, separator, payload = assumption.partition(":")
        if not separator:
            reasons.append(f"malformed assumption: {assumption}")
        elif kind == "pure_builtin":
            if payload not in _PURE_BUILTINS or payload in defined:
                reasons.append(f"pure builtin is shadowed or unsupported: {payload}")
            elif payload not in calls:
                reasons.append(f"required pure builtin is absent on target: {payload}")
        elif kind == "signature":
            name, _slash, arity_text = payload.rpartition("/")
            try:
                arity = int(arity_text)
            except ValueError:
                reasons.append(f"invalid signature assumption: {assumption}")
                continue
            candidates = (
                [functions[name]] if name in functions else [] if name != "*" else list(functions.values())
            )
            if name == "*":
                candidates = list(functions.values())
            if not any(len([*fn.args.posonlyargs, *fn.args.args]) == arity for fn in candidates):
                reasons.append(f"signature is stale on target: {payload}")
        elif kind == "precondition":
            try:
                expression = ast.parse(payload, mode="eval").body
            except SyntaxError:
                reasons.append(f"invalid precondition: {payload}")
                continue
            result = _safe_precondition(expression, values)
            if result is not True:
                reasons.append(f"precondition is not verified on target: {payload}")
        elif kind == "type":
            hole, _, expected = payload.partition(":")
            if expected not in {"Name", "arg", "FunctionName", "int", "float", "str", "bool", "NoneType"}:
                reasons.append(f"unknown target type constraint: {payload}")
            elif hole not in {item.key for item in schema.holes}:
                reasons.append(f"schema has no matching typed hole: {hole}")
        else:
            reasons.append(f"unsupported assumption kind: {kind}")
    if schema.proof is not None and (not schema.proof.proof_hash or not schema.proof.cert_digest):
        reasons.append("proof-carrying node is missing its certificate binding")
    return AssumptionVerdict(not reasons, tuple(reasons))


# ---------------------------------------------------------------------------
# A2A quotient-manifold export (no proprietary repository context)
# ---------------------------------------------------------------------------


class _AlphaRenamer(ast.NodeTransformer):
    def __init__(self, holes: Sequence[AstHole] = ()) -> None:
        self.names: dict[str, dict[str, str]] = {"fn": {}, "arg": {}, "v": {}, "cls": {}}
        self.literals: dict[str, int] = {}
        self.schema_holes = {_placeholder(hole.key): hole for hole in holes}
        self.hole_names: dict[str, str] = {}
        self.aliases: dict[str, str] = {}

    def _name(self, kind: str, original: str) -> str:
        mapping = self.names[kind]
        if original not in mapping:
            mapping[original] = f"{kind}{len(mapping)}"
        renamed = mapping[original]
        if original in self.schema_holes:
            self.hole_names[original] = renamed
        return renamed

    def _literal(self, value: Any) -> ast.Name:
        kind = type(value).__name__.upper().replace("NONEType", "NONE")
        if kind == "NONETYPE":
            kind = "NONE"
        index = self.literals.get(kind, 0)
        self.literals[kind] = index + 1
        return ast.Name(id=f"LIT_{kind}_{index}", ctx=ast.Load())

    def visit_FunctionDef(self, node: ast.FunctionDef) -> Any:
        node.name = self._name("fn", node.name)
        self.generic_visit(node)
        return node

    visit_AsyncFunctionDef = visit_FunctionDef

    def visit_ClassDef(self, node: ast.ClassDef) -> Any:
        node.name = self._name("cls", node.name)
        self.generic_visit(node)
        return node

    def visit_arg(self, node: ast.arg) -> Any:
        node.arg = self._name("arg", node.arg)
        self.generic_visit(node)
        return node

    def visit_keyword(self, node: ast.keyword) -> Any:
        if node.arg is not None:
            node.arg = self._name("v", node.arg)
        self.generic_visit(node)
        return node

    def visit_ExceptHandler(self, node: ast.ExceptHandler) -> Any:
        if node.name is not None:
            node.name = self._name("v", node.name)
        self.generic_visit(node)
        return node

    def visit_Global(self, node: ast.Global) -> Any:
        node.names = [self._name("v", name) for name in node.names]
        return node

    def visit_Nonlocal(self, node: ast.Nonlocal) -> Any:
        node.names = [self._name("v", name) for name in node.names]
        return node

    def visit_MatchAs(self, node: ast.MatchAs) -> Any:
        if node.name is not None:
            node.name = self._name("v", node.name)
        self.generic_visit(node)
        return node

    def visit_MatchStar(self, node: ast.MatchStar) -> Any:
        if node.name is not None:
            node.name = self._name("v", node.name)
        return node

    def visit_MatchMapping(self, node: ast.MatchMapping) -> Any:
        if node.rest is not None:
            node.rest = self._name("v", node.rest)
        self.generic_visit(node)
        return node

    def visit_MatchClass(self, node: ast.MatchClass) -> Any:
        node.kwd_attrs = [self._name("v", name) for name in node.kwd_attrs]
        self.generic_visit(node)
        return node

    def visit_TypeVar(self, node: ast.TypeVar) -> Any:
        node.name = self._name("v", node.name)
        self.generic_visit(node)
        return node

    visit_ParamSpec = visit_TypeVar
    visit_TypeVarTuple = visit_TypeVar

    def visit_Name(self, node: ast.Name) -> Any:
        if node.id in self.aliases:
            node.id = self.aliases[node.id]
            return node
        schema_hole = self.schema_holes.get(node.id)
        if schema_hole is not None:
            if schema_hole.kind == "literal":
                dummy = {
                    "int": 0,
                    "float": 0.0,
                    "str": "",
                    "bytes": b"",
                    "bool": False,
                    "NoneType": None,
                }.get(schema_hole.node_kind, 0)
                replacement = self._literal(dummy)
                self.hole_names[node.id] = replacement.id
                return replacement
            if schema_hole.node_kind == "FunctionName":
                node.id = self._name("fn", node.id)
            elif schema_hole.node_kind == "arg":
                node.id = self._name("arg", node.id)
            else:
                node.id = self._name("v", node.id)
        elif node.id not in _PURE_BUILTINS:
            node.id = self._name("v", node.id)
        return node

    def visit_Attribute(self, node: ast.Attribute) -> Any:
        node.attr = self._name("v", node.attr)
        self.generic_visit(node)
        return node

    def visit_Constant(self, node: ast.Constant) -> Any:
        if node.value is Ellipsis:
            return node
        return self._literal(node.value)


def _strip_module(tree: ast.Module) -> ast.Module:
    for node in ast.walk(tree):
        for field_name in ("body", "orelse", "finalbody"):
            statements = getattr(node, field_name, None)
            if not isinstance(statements, list):
                continue
            setattr(
                node,
                field_name,
                [
                    statement
                    for statement in statements
                    if not isinstance(statement, (ast.Import, ast.ImportFrom))
                    and not (
                        isinstance(statement, ast.Expr)
                        and isinstance(statement.value, ast.Constant)
                        and isinstance(statement.value.value, str)
                    )
                ],
            )
    return tree


def _normalized_source(source: str, holes: Sequence[AstHole] = ()) -> tuple[str, Any]:
    tree = _strip_module(ast.parse(source))
    renamer = _AlphaRenamer(holes)
    tree = renamer.visit(tree)
    normalized = ast.unparse(ast.fix_missing_locations(tree)) + "\n"
    return normalized, renamer


def _normalized_expression(source: str, renamer: _AlphaRenamer) -> str:
    try:
        expression = ast.parse(source, mode="eval").body
    except SyntaxError as exc:
        raise ValueError("quotient contract predicate is not a valid expression") from exc
    expression = renamer.visit(expression)
    return ast.unparse(ast.fix_missing_locations(expression))


def _normalized_assumptions(
    assumptions: Sequence[str],
    renamer: _AlphaRenamer,
    hole_keys: Mapping[str, str],
) -> tuple[str, ...]:
    normalized: list[str] = []
    for assumption in assumptions:
        kind, separator, payload = assumption.partition(":")
        if not separator:
            raise ValueError(f"malformed quotient assumption: {assumption!r}")
        if kind == "pure_builtin":
            if payload not in _PURE_BUILTINS:
                raise ValueError(f"unsupported quotient builtin assumption: {payload!r}")
            normalized.append(assumption)
        elif kind == "signature":
            _name, slash, arity = payload.rpartition("/")
            normalized.append(f"signature:*{slash}{arity}")
        elif kind == "precondition":
            normalized.append(f"precondition:{_normalized_expression(payload, renamer)}")
        elif kind == "type":
            hole, _, expected = payload.partition(":")
            if hole not in hole_keys:
                raise ValueError(f"quotient assumption references an unknown hole: {hole!r}")
            normalized.append(f"type:{hole_keys[hole]}:{expected}")
        else:
            raise ValueError(f"unsupported quotient assumption kind: {kind!r}")
    return tuple(normalized)


def _tree_values(root: ast.AST) -> list[tuple[tuple[str | int, ...], Any]]:
    result: list[tuple[tuple[str | int, ...], Any]] = []

    def visit(value: Any, path: tuple[str | int, ...]) -> None:
        result.append((path, value))
        if isinstance(value, ast.AST):
            for field_name in value._fields:
                visit(getattr(value, field_name), (*path, field_name))
        elif isinstance(value, list):
            for index, item in enumerate(value):
                visit(item, (*path, index))

    visit(root, ())
    return result


def _normalized_hole_path(
    values: Sequence[tuple[tuple[str | int, ...], Any]],
    hole: AstHole,
    placeholder: str,
) -> tuple[str | int, ...]:
    if hole.node_kind in {"arg", "FunctionName"}:
        field_name = "arg" if hole.node_kind == "arg" else "name"
        candidates = [
            path for path, value in values if value == placeholder and path and path[-1] == field_name
        ]
    else:
        candidates = [
            path for path, value in values if isinstance(value, ast.Name) and value.id == placeholder
        ]
    if not candidates:
        raise ValueError(f"normalized quotient hole {placeholder!r} has no AST path")
    return candidates[0]


def _literal_node_kind(placeholder: str) -> str:
    match = re.fullmatch(r"LIT_([A-Z]+)_\d+", placeholder)
    kinds = {
        "INT": "int",
        "FLOAT": "float",
        "STR": "str",
        "BYTES": "bytes",
        "BOOL": "bool",
        "NONE": "NoneType",
    }
    if match is None or match.group(1) not in kinds:
        raise ValueError(f"unsupported normalized literal placeholder {placeholder!r}")
    return kinds[match.group(1)]


def _schema_for_export(node: AstEditSchema | Mapping[str, Any]) -> AstEditSchema:
    if isinstance(node, AstEditSchema):
        return node
    payload = node.get("payload")
    if isinstance(payload, Mapping):
        if int(node.get("scale", 0)) < 2 or payload.get("quarantined"):
            raise ValueError("quotient export requires a promoted, non-quarantined L2 node")
        raw = payload.get("schema")
    else:
        if "scale" in node and int(node["scale"]) < 2:
            raise ValueError("quotient export requires a promoted L2 node")
        raw = node.get("schema", node)
    if not isinstance(raw, Mapping) or "template" not in raw:
        raise ValueError("quotient export expects an AstEditSchema or schema node")
    return AstEditSchema.from_mapping(raw)


def export_quotient_agent(node: AstEditSchema | Mapping[str, Any]) -> dict[str, Any]:
    """Export only normalized structure and telemetry from an L2 proof node."""

    schema = _schema_for_export(node)
    proof = schema.proof
    if proof is None:
        raise ValueError("quotient export requires proof-carrying metadata")
    source, renamer = _normalized_source(schema.template, schema.holes)
    tree_values = _tree_values(ast.parse(source))
    holes: list[dict[str, Any]] = []
    hole_keys: dict[str, str] = {}
    literal_holes: set[str] = set()
    for hole in schema.holes:
        original_placeholder = _placeholder(hole.key)
        placeholder = renamer.hole_names.get(original_placeholder)
        if placeholder is None:
            raise ValueError(f"quotient hole {hole.kind!r} was removed during normalization")
        new_key = f"{hole.kind}:{placeholder}"
        hole_keys[hole.key] = new_key
        if hole.kind == "symbol" and hole.values:
            try:
                original_name = ast.literal_eval(hole.values[0])
            except (SyntaxError, ValueError):
                original_name = None
            if isinstance(original_name, str):
                renamer.aliases[original_name] = placeholder
        holes.append(
            {
                "key": new_key,
                "kind": hole.kind,
                "node_kind": hole.node_kind,
                "path": list(_normalized_hole_path(tree_values, hole, placeholder)),
            }
        )
        if hole.kind == "literal":
            literal_holes.add(placeholder)
    for path, value in tree_values:
        if not isinstance(value, ast.Name) or not re.fullmatch(r"LIT_[A-Z]+_\d+", value.id):
            continue
        if value.id in literal_holes:
            continue
        literal_holes.add(value.id)
        holes.append(
            {
                "key": f"literal:{value.id}",
                "kind": "literal",
                "node_kind": _literal_node_kind(value.id),
                "path": list(path),
            }
        )
    assumptions = _normalized_assumptions(schema.assumptions, renamer, hole_keys)
    predicate = "can_commit"
    if proof is not None and proof.predicate != "can_commit":
        predicate = _normalized_expression(proof.predicate, renamer)
    structural = {"normalized_ast_sha256": hashlib.sha256(source.encode("utf-8")).hexdigest()}
    verification_digest = proof.cert_digest
    proof_payload = proof.as_dict()
    proof_payload["assumptions"] = list(assumptions)
    proof_payload["predicate"] = predicate
    artifact = {
        "kind": "a2a_quotient_agent",
        "schema_version": 1,
        "source": source,
        "holes": list(holes),
        "assumptions": list(assumptions),
        "predicate": predicate,
        "structural_signature": structural,
        "proof": proof_payload,
        "verification_digest": verification_digest,
        "eta_cog_gain": proof.eta_cog_gain,
        "regression_bounds": _plain(proof.regression_bounds),
        "candidate": True,
    }
    verify_quotient_export(artifact, source_values=(schema.template,))
    return artifact


def _source_identifiers(source: str) -> set[str]:
    tree = ast.parse(source)
    identifiers = {
        node.id for node in ast.walk(tree) if isinstance(node, ast.Name) and node.id not in _PURE_BUILTINS
    }
    identifiers.update(
        node.name
        for node in ast.walk(tree)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
    )
    identifiers.update(node.arg for node in ast.walk(tree) if isinstance(node, ast.arg))
    identifiers.update(node.attr for node in ast.walk(tree) if isinstance(node, ast.Attribute))
    for node in ast.walk(tree):
        for field_name in ("name", "arg", "attr", "rest"):
            value = getattr(node, field_name, None)
            if isinstance(value, str) and value and value not in _PURE_BUILTINS:
                identifiers.add(value)
        for field_name in ("names", "kwd_attrs"):
            for value in getattr(node, field_name, ()):
                if isinstance(value, str) and value and value not in _PURE_BUILTINS:
                    identifiers.add(value)
    return identifiers


def verify_quotient_export(artifact: Mapping[str, Any], *, source_values: Sequence[str] = ()) -> bool:
    """Fail if source identifiers, concrete literals, paths, or docstrings leak."""

    import re

    encoded = json.dumps(_plain(artifact), sort_keys=True, ensure_ascii=False)
    secrets: set[str] = set()
    for source in source_values:
        try:
            tree = ast.parse(source)
        except SyntaxError:
            secrets.add(source)
            continue
        secrets.update(_source_identifiers(source))
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, (str, bytes)) and node.value:
                secrets.add(str(node.value))
    for secret in sorted(secrets):
        if not secret:
            continue
        if len(secret) >= 3 and secret in encoded:
            raise ValueError(f"quotient export leaked source token {secret!r}")
        if len(secret) < 3 and re.search(rf"\b{re.escape(secret)}\b", encoded):
            raise ValueError(f"quotient export leaked source identifier {secret!r}")
    if re.search(
        r"(?:(?<![A-Za-z0-9_])[A-Za-z]:[\\/]|\.py(?:[\\/\"'])|(?:repo|workspace|root)[\\/])", encoded
    ):
        raise ValueError("quotient export contains a repository path")
    source = artifact.get("source")
    if not isinstance(source, str):
        raise ValueError("quotient artifact is missing normalized source")
    tree = ast.parse(source)
    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            raise ValueError("quotient artifact retains an import")
        if (
            isinstance(node, ast.Expr)
            and isinstance(node.value, ast.Constant)
            and isinstance(node.value.value, str)
        ):
            raise ValueError("quotient artifact retains a docstring")
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and node.value is not Ellipsis:
            raise ValueError("quotient artifact retains a concrete literal")
        if (
            isinstance(node, ast.Name)
            and node.id not in _PURE_BUILTINS
            and not re.fullmatch(r"(?:(?:fn|arg|v|cls)\d+|LIT_[A-Z]+_\d+)", node.id)
        ):
            raise ValueError(f"quotient artifact retains identifier {node.id!r}")
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and not re.fullmatch(
            r"(?:fn|cls)\d+", node.name
        ):
            raise ValueError(f"quotient artifact retains definition name {node.name!r}")
        if isinstance(node, ast.arg) and not re.fullmatch(r"arg\d+", node.arg):
            raise ValueError(f"quotient artifact retains argument name {node.arg!r}")
        if isinstance(node, ast.Attribute) and not re.fullmatch(r"(?:v\d+|LIT_[A-Z]+_\d+)", node.attr):
            raise ValueError(f"quotient artifact retains attribute {node.attr!r}")
        for field_name in ("name", "arg", "attr", "rest"):
            value = getattr(node, field_name, None)
            if (
                isinstance(value, str)
                and value
                and not re.fullmatch(r"(?:(?:fn|arg|v|cls)\d+|LIT_[A-Z]+_\d+)", value)
            ):
                raise ValueError(f"quotient artifact retains identifier {value!r}")
        for field_name in ("names", "kwd_attrs"):
            for value in getattr(node, field_name, ()):
                if isinstance(value, str) and value and not re.fullmatch(r"v\d+", value):
                    raise ValueError(f"quotient artifact retains identifier {value!r}")
    return True
