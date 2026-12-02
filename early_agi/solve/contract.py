"""Frozen acceptance tests; generated tests are not an independent oracle."""

import hashlib
from dataclasses import dataclass

from ..operators.dark_state import run_pytest
from .guardrails import PolicyError


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@dataclass(frozen=True)
class AcceptanceContract:
    provenance: str
    hashes: tuple[tuple[str, str], ...]

    def verify_frozen(self, root):
        if any(not (root / name).is_file() or digest(root / name) != value for name, value in self.hashes):
            raise PolicyError("frozen acceptance test changed")


def freeze(root, targets, provenance, timeout=30):
    if not targets:
        raise PolicyError("no acceptance tests")
    hashes = tuple((name, digest(root / name)) for name in targets)
    result = run_pytest(root, targets, timeout=timeout)
    if any(not (root / name).is_file() or digest(root / name) != value for name, value in hashes):
        raise PolicyError("acceptance baseline changed its own test files")
    output = result["stdout"] + result["stderr"]
    if result["passed"] is not False or any(
        word in output
        for word in ("SyntaxError", "ImportError", "ModuleNotFoundError", "ERROR collecting", "Interrupted:")
    ):
        raise PolicyError(
            "acceptance baseline must have a genuine test failure, not collection/import failure"
        )
    if result.get("verification_mode") != "pytest_full":
        raise PolicyError("full pytest baseline required")
    return AcceptanceContract(provenance, hashes)
