"""Backwards-compatible deterministic fixture factories."""

from .fixture_parts.base_pack import builtin_fixtures
from .fixture_parts.hard_pack import hard_stall_fixtures
from .fixture_parts.models import BugFixture, PatchCandidate
from .fixture_parts.perturbations import perturb_fixture
from .fixture_parts.tangled_pack import tangled_fixtures

__all__ = [
    "BugFixture",
    "PatchCandidate",
    "builtin_fixtures",
    "hard_stall_fixtures",
    "perturb_fixture",
    "tangled_fixtures",
]
