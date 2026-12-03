"""Canonical containment and immutable test/write policy."""

import difflib
from pathlib import Path


class PolicyError(ValueError):
    pass


class Firewall:
    def __init__(self, root, editable, frozen=(), allow_tests=()):
        self.root = Path(root).resolve()
        self.editable = {Path(name).as_posix() for name in editable}
        self.frozen = {Path(name).as_posix() for name in frozen}
        self.allow_tests = {Path(name).as_posix() for name in allow_tests}

    def path(self, name, write=False):
        raw = Path(name)
        if raw.is_absolute() or ".." in raw.parts or "\\" in str(name):
            raise PolicyError("path traversal denied")
        target = self.root / raw
        if not target.resolve().is_relative_to(self.root):
            raise PolicyError("path escapes sandbox")
        if any((self.root / Path(*raw.parts[:i])).is_symlink() for i in range(1, len(raw.parts) + 1)):
            raise PolicyError("symlink access denied")
        if any(
            p in {".git", ".netron"}
            or p.startswith(".env")
            or p in {"credentials", "id_rsa", "id_ed25519"}
            or p.endswith((".lock", ".pem", ".key"))
            or p
            in {"poetry.lock", "package-lock.json", "uv.lock", "Cargo.lock", ".npmrc", ".pypirc", ".netrc"}
            for p in raw.parts
        ):
            raise PolicyError("protected path")
        if write:
            key = raw.as_posix()
            test = (
                "tests" in raw.parts
                or raw.name.startswith("test_")
                or raw.name.endswith("_test.py")
                or raw.name == "conftest.py"
            )
            if key in self.frozen or (test and key not in self.allow_tests) or key not in self.editable:
                raise PolicyError("immutable test or nonlocalized path")
        return target


def diff_text(before, after):
    return "".join(
        line
        for name in sorted(before.keys() | after.keys())
        for line in difflib.unified_diff(
            before.get(name, "").splitlines(True),
            after.get(name, "").splitlines(True),
            fromfile="a/" + name,
            tofile="b/" + name,
        )
    )


def check_diff(before, after, maximum):
    text = diff_text(before, after)
    changed = sum(
        line.startswith(("+", "-")) and not line.startswith(("+++", "---")) for line in text.splitlines()
    )
    if changed > maximum:
        raise PolicyError("diff line budget exceeded")
    return text
