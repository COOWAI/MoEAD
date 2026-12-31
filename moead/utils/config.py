"""Configuration loading and environment-variable path expansion utilities."""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any


def expand_config_paths(obj: Any) -> Any:
    """Recursively expand `${ENV_VAR}` placeholders inside JSON config objects."""
    if isinstance(obj, dict):
        return {k: expand_config_paths(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [expand_config_paths(v) for v in obj]
    if isinstance(obj, str):
        return os.path.expandvars(obj)
    return obj


def load_config(config_path: str | Path) -> dict[str, Any]:
    """Load a JSON configuration file and expand environment variable placeholders."""
    return expand_config_paths(json.loads(Path(config_path).read_text(encoding="utf-8")))
