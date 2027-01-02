"""Configuration loading with explicit, reviewable defaults."""

from __future__ import annotations

import copy
import os
from pathlib import Path
from typing import Any, Dict, Optional

import yaml

DEFAULT_CONFIG = Path(__file__).resolve().parent.parent / "config" / "default.yaml"


class Settings:
    """Thin, typed-ish wrapper around the YAML configuration.

    Paths are resolved relative to the repository root (the directory that holds
    ``config/``), so the package behaves identically from a notebook, the CLI and
    the test suite regardless of the current working directory.
    """

    def __init__(self, config_path: Optional[os.PathLike | str] = None) -> None:
        self.config_path = Path(config_path) if config_path else DEFAULT_CONFIG
        if not self.config_path.exists():
            raise FileNotFoundError(f"Config file not found: {self.config_path}")
        with open(self.config_path, "r", encoding="utf-8") as fh:
            self._data: Dict[str, Any] = yaml.safe_load(fh) or {}
        self.root = self.config_path.resolve().parent.parent

    # -- generic access -----------------------------------------------------
    def get(self, dotted: str, default: Any = None) -> Any:
        node: Any = self._data
        for part in dotted.split("."):
            if not isinstance(node, dict) or part not in node:
                return default
            node = node[part]
        return copy.deepcopy(node) if isinstance(node, (dict, list)) else node

    def section(self, name: str) -> Dict[str, Any]:
        value = self.get(name, {})
        if not isinstance(value, dict):
            raise TypeError(f"Config section '{name}' is not a mapping")
        return value

    # -- resolved paths -----------------------------------------------------
    def path(self, dotted: str) -> Path:
        raw = self.get(dotted)
        if raw is None:
            raise KeyError(f"Missing path setting: {dotted}")
        candidate = Path(str(raw))
        return candidate if candidate.is_absolute() else (self.root / candidate).resolve()

    @property
    def version(self) -> str:
        return str(self.get("version", "0.0"))

    def describe(self) -> Dict[str, Any]:
        """Flatten the config for provenance records."""
        flat: Dict[str, Any] = {}

        def walk(prefix: str, node: Any) -> None:
            if isinstance(node, dict):
                for key, value in node.items():
                    walk(f"{prefix}.{key}" if prefix else str(key), value)
            elif isinstance(node, list):
                flat[prefix] = node
            else:
                flat[prefix] = node

        walk("", self._data)
        return flat

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"Settings(version={self.version!r}, path={str(self.config_path)!r})"
