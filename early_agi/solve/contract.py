"""Frozen acceptance tests; generated tests are not an independent oracle."""

import hashlib
from dataclasses import dataclass

from ..operators.dark_state import run_pytest
from .guardrails import PolicyError

COLLECTION_MARKERS = (
    "SyntaxError",
    "ImportError",
    "ModuleNotFoundError",
    "ERROR collecting",
    "error during collection",
    "errors during collection",
    "Interrupted:",
    "Failed to import test module",
)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@dataclass(frozen=True)
class AcceptanceContract:
    provenance: str
    hashes: tuple[tuple[str, str], ...]

    def verify_frozen(self, root):
        if any(not (root / name).is_file() or digest(root / name) != value for name, value in self.hashes):
            raise PolicyError("frozen acceptance test changed")


def validate_baseline(result, timeout=30):
    """Reject non-failing baselines with an explicit reason for each outcome."""
    output = result.get("stdout", "") + result.get("stderr", "")
    collection = any(word in output for word in COLLECTION_MARKERS)
    timed_out = (
        bool(result.get("timed_out"))
        or ("timed out" in output.lower() and result.get("passed") is not False)
        or (result.get("returncode") is None and not collection)
    )
    if timed_out:
        raise PolicyError(f"acceptance baseline timeout: pytest timed out after {timeout}s")
    if result.get("passed") is True:
        raise PolicyError("acceptance baseline passed, not a genuine test failure")
    if collection or result.get("returncode") in {2, 3, 4, 5}:
        raise PolicyError("acceptance baseline collection/import failure, not a genuine test failure")
    if result.get("verification_mode") != "pytest_full":
        raise PolicyError("full pytest baseline required")
    if result.get("passed") is False:
        return
    raise PolicyError(f"acceptance baseline could not run (pytest return code {result.get('returncode')})")


def freeze(root, targets, provenance, timeout=30, *, result=None, hashes=None):
    if not targets:
        raise PolicyError("no acceptance tests")
    if hashes is None:
        hashes = tuple((name, digest(root / name)) for name in targets)
    if result is None:
        result = run_pytest(root, targets, timeout=timeout)
    if any(not (root / name).is_file() or digest(root / name) != value for name, value in hashes):
        raise PolicyError("acceptance baseline changed its own test files")
    validate_baseline(result, timeout)
    return AcceptanceContract(provenance, hashes)
