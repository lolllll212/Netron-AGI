"""Immutable JSON schema value objects for tool contracts."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class JSONSchema:
    """A JSON schema used as a tool's input/output contract."""

    type: str = "object"
    properties: dict[str, Any] = field(default_factory=dict)
    required: list[str] = field(default_factory=list)
    description: str = ""

    def to_response_format(self, name: str = "response") -> dict[str, Any]:
        """Build an OpenAI-compatible strict JSON-schema response_format."""
        return {
            "type": "json_schema",
            "json_schema": {
                "name": name,
                "schema": {
                    "type": self.type,
                    "properties": self.properties,
                    "required": self.required,
                    "additionalProperties": False,
                },
                "strict": True,
            },
        }

    def validate(self, data: dict[str, Any]) -> list[str]:
        """Validate data against the schema. Returns list of errors (empty = valid)."""
        errors: list[str] = []
        for req in self.required:
            if req not in data:
                errors.append(f"Missing required field: {req}")
        for key in data:
            if key not in self.properties:
                errors.append(f"Unexpected field: {key}")
        return errors
