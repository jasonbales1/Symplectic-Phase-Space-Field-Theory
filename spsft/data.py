"""Canonical observational data directory locator (single source of truth in cufd/data)."""
from pathlib import Path

DATA_DIR: Path = Path(__file__).resolve().parents[1] / "cufd" / "data"
