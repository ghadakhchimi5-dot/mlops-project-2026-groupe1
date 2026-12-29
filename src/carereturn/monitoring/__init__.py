"""Data drift simulation and detection (inputs only, not concept drift)."""

from pathlib import Path
from typing import Any

import yaml

from carereturn import config

SETTINGS_FILE = config.PROJECT_ROOT / "monitoring.yaml"


def load_settings(path: Path | None = None) -> dict[str, Any]:
    """Load ``monitoring.yaml``."""
    with open(path or SETTINGS_FILE, encoding="utf-8") as handle:
        return yaml.safe_load(handle)
