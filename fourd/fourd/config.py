"""Config loading and hashing.

The whole pipeline is a pure function of (audio, config). Hashing the config
is what lets a resumed render refuse to continue against changed parameters.
"""
from __future__ import annotations

import hashlib
import json
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = ROOT / "config" / "default.toml"


class Config(dict):
    """dict with attribute-ish nested access via get_path."""

    def get_path(self, dotted: str, default=None):
        node = self
        for part in dotted.split("."):
            if not isinstance(node, dict) or part not in node:
                return default
            node = node[part]
        return node

    @property
    def timeline_rate(self) -> int:
        """Feature sample rate: fps x subframes.

        Phase 6 needs feature values *between* output frames for motion blur,
        so the timeline is sampled at the subframe rate rather than at fps and
        interpolated later.
        """
        return int(self["render"]["fps"]) * int(self["render"]["subframes"])


def _deep_merge(base: dict, over: dict) -> dict:
    out = dict(base)
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def load(path: str | Path | None = None) -> Config:
    with open(DEFAULT_CONFIG, "rb") as fh:
        cfg = tomllib.load(fh)
    if path is not None:
        with open(path, "rb") as fh:
            cfg = _deep_merge(cfg, tomllib.load(fh))
    return Config(cfg)


def canonical(cfg: dict) -> str:
    """Stable JSON for hashing: sorted keys, fixed separators."""
    return json.dumps(cfg, sort_keys=True, separators=(",", ":"))


def hash_of(cfg: dict, *extra: str) -> str:
    h = hashlib.sha256(canonical(cfg).encode())
    for e in extra:
        h.update(b"\x00")
        h.update(e.encode())
    return h.hexdigest()[:16]


def subset(cfg: dict, keys: list[str]) -> dict:
    """Pull a few dotted paths out, for cache keys that should ignore
    parameters the cached artifact does not depend on."""
    out: dict = {}
    for k in keys:
        node, dst = cfg, out
        parts = k.split(".")
        for p in parts[:-1]:
            node = node[p]
            dst = dst.setdefault(p, {})
        if parts[-1] in node:
            dst[parts[-1]] = node[parts[-1]]
    return out
