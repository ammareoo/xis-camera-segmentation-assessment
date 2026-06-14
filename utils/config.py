"""Configuration loading with attribute-style access.

A single ``config.yaml`` drives the entire pipeline. ``load_config`` returns an
``AttrDict`` so values are reachable as ``cfg.train.batch_size`` as well as
``cfg["train"]["batch_size"]``.
"""
from __future__ import annotations

import os
from typing import Any

import yaml


class AttrDict(dict):
    """A dict whose keys are also accessible as attributes (recursively)."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        for key, value in list(self.items()):
            self[key] = self._wrap(value)

    @classmethod
    def _wrap(cls, value: Any) -> Any:
        if isinstance(value, dict):
            return cls(value)
        if isinstance(value, list):
            return [cls._wrap(v) for v in value]
        return value

    def __getattr__(self, item: str) -> Any:
        try:
            return self[item]
        except KeyError as exc:  # pragma: no cover - defensive
            raise AttributeError(item) from exc

    def __setattr__(self, key: str, value: Any) -> None:
        self[key] = self._wrap(value)


def load_config(path: str = "config.yaml") -> AttrDict:
    """Load a YAML config file into an :class:`AttrDict`."""
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Config file not found: {path}")
    with open(path, "r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)
    return AttrDict(raw)
