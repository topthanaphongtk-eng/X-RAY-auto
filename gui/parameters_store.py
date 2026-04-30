"""Persist / restore tuning parameters across app restarts.

Stores the full slider state (score thresholds, gap thresholds, wall
detection knobs, void area thresholds) as JSON under the user home so
every lot / machine / install shares the same last-used values.

Intentionally tiny — no classes, no schema migration, no validation.
Callers pass a dict, it round-trips. Missing keys default at the caller.
"""
from __future__ import annotations
import json
import os

CONFIG_DIR = os.path.join(os.path.expanduser("~"), ".xray_inspector")
CONFIG_PATH = os.path.join(CONFIG_DIR, "last_params.json")


def _ensure_dir() -> None:
    try:
        os.makedirs(CONFIG_DIR, exist_ok=True)
    except OSError:
        pass


def save_params(params: dict) -> None:
    """Best-effort save. Silent on IO error (persistence is a convenience,
    not a correctness requirement — the app must work without it)."""
    _ensure_dir()
    try:
        with open(CONFIG_PATH, "w", encoding="utf-8") as f:
            json.dump(params, f, indent=2, sort_keys=True)
    except OSError:
        pass


def load_params() -> dict:
    """Return the last saved params, or empty dict if none / unreadable."""
    try:
        with open(CONFIG_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
            return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}
