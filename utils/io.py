"""Small filesystem / serialization helpers."""
from __future__ import annotations

import json
import os
from typing import Any

import numpy as np


def ensure_dir(path: str) -> str:
    """Create ``path`` (a directory) if missing and return it."""
    os.makedirs(path, exist_ok=True)
    return path


def save_json(obj: Any, path: str) -> None:
    ensure_dir(os.path.dirname(os.path.abspath(path)))
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(obj, handle, indent=2, default=_json_default)


def load_json(path: str) -> Any:
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def save_npy(array: np.ndarray, path: str) -> None:
    ensure_dir(os.path.dirname(os.path.abspath(path)))
    np.save(path, array)


def load_npy(path: str) -> np.ndarray:
    return np.load(path)


def _json_default(obj: Any) -> Any:
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    raise TypeError(f"Object of type {type(obj)} is not JSON serializable")
