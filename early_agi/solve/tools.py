"""Bounded hunk tools; full verification remains the acceptance authority."""

import ast

from ..operators.dark_state import run_pytest
from .guardrails import PolicyError, check_diff


class Tools:
    def __init__(self, firewall, baseline, max_diff_lines=200, timeout=30):
        self.firewall, self.baseline = firewall, baseline
        self.max_diff_lines, self.timeout = max_diff_lines, timeout

    def read_lines(self, path, start=1, end=100):
        if not 1 <= start <= end or end - start > 200:
            return {"step_error": "line window exceeds 201 lines"}
        return "".join(self.firewall.path(path).read_text().splitlines(True)[start - 1 : end])[:16000]

    def search_repo(self, pattern):
        if len(pattern) > 200:
            raise PolicyError("search pattern too long")
        # Literal bounded search avoids catastrophic regex backtracking.
        return [
            {"path": name, "line": i, "text": line[:300]}
            for name in sorted(self.firewall.editable)
            for i, line in enumerate(self.firewall.path(name).read_text().splitlines(), 1)
            if pattern in line
        ][:50]

    def apply_hunk(self, path, search_block, replace_block):
        target = self.firewall.path(path, write=True)
        original = target.read_text()
        if not search_block or original.count(search_block) != 1:
            return {"step_error": "hunk must match exactly once"}
        changed = original.replace(search_block, replace_block, 1)
        if target.suffix == ".py":
            ast.parse(changed)
        proposed = {name: self.firewall.path(name).read_text() for name in self.baseline}
        proposed[path] = changed
        check_diff(self.baseline, proposed, self.max_diff_lines)
        target.write_text(changed)
        return {"edited": path}

    def run_verification(self, targets, allow_direct_fast=False):
        for name in targets:
            path = self.firewall.path(name)
            if not path.is_file() or path.suffix != ".py":
                raise PolicyError("verification targets must be explicit Python files")
        if not targets:
            raise PolicyError("verification targets cannot be empty")
        if allow_direct_fast:
            from ..core.race_parts.worker_pool import shared_pool

            return shared_pool().run(self.firewall.root, targets, allow_direct=True, timeout_s=self.timeout)
        return run_pytest(self.firewall.root, targets, timeout=self.timeout)
