"""Shared configuration loader (single source of truth: config.yaml)."""
from __future__ import annotations

import yaml


def load_config(path: str = "config.yaml") -> dict:
    """Load the project configuration."""
    with open(path, encoding="utf-8") as fh:
        return yaml.safe_load(fh)
