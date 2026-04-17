"""Registry helpers for custom PEFT module replacements."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class CustomModuleRegistry:
    """Simple string-based registry for planned PEFT replacements."""

    replacements: dict[str, str] = field(default_factory=dict)

    def register(self, base_module: str, replacement_module: str) -> None:
        self.replacements[base_module] = replacement_module

    def to_dict(self) -> dict[str, str]:
        return dict(self.replacements)
