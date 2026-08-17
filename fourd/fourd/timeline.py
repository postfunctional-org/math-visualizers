"""The cached feature timeline.

One file per (audio, analysis-config) pair, so analysis runs once and is
reused forever. Everything downstream - the mapping layer, the renderer -
reads only this.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np


class Timeline:
    """Named 1-D feature series on a common subframe grid, plus event lists."""

    def __init__(self, meta: dict, series: dict[str, np.ndarray],
                 events: dict[str, np.ndarray], extra: dict | None = None):
        self.meta = meta
        self.series = series
        self.events = events
        self.extra = extra or {}

    # -- grid ------------------------------------------------------------
    @property
    def rate(self) -> float:
        return float(self.meta["timeline_rate"])

    @property
    def n(self) -> int:
        return int(self.meta["n_subframes"])

    @property
    def times(self) -> np.ndarray:
        return (np.arange(self.n, dtype=np.float64) + 0.5) / self.rate

    @property
    def fps(self) -> int:
        return int(self.meta["fps"])

    @property
    def subframes(self) -> int:
        return int(self.meta["subframes"])

    @property
    def n_frames(self) -> int:
        return int(self.meta["n_frames"])

    @property
    def duration(self) -> float:
        return float(self.meta["duration"])

    def __getitem__(self, k: str) -> np.ndarray:
        return self.series[k]

    def get(self, k: str, default=None):
        return self.series.get(k, default)

    def has(self, k: str) -> bool:
        return k in self.series

    def index_at(self, t: float) -> int:
        return int(np.clip(round(t * self.rate - 0.5), 0, self.n - 1))

    # -- io --------------------------------------------------------------
    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {f"s/{k}": v for k, v in self.series.items()}
        payload.update({f"e/{k}": np.asarray(v) for k, v in self.events.items()})
        payload.update({f"x/{k}": np.asarray(v) for k, v in self.extra.items()})
        payload["meta"] = np.frombuffer(
            json.dumps(self.meta).encode(), dtype=np.uint8)
        # Write-then-rename so an interrupted save never leaves a truncated
        # file that later looks like a valid cache hit. savez appends ".npz"
        # to a *name*, so hand it an open file object instead.
        tmp = path.with_name(path.name + ".tmp")
        with open(tmp, "wb") as fh:
            np.savez_compressed(fh, **payload)
        tmp.replace(path)

    @classmethod
    def load(cls, path: str | Path) -> "Timeline":
        with np.load(path, allow_pickle=False) as z:
            meta = json.loads(bytes(z["meta"]).decode())
            series, events, extra = {}, {}, {}
            for k in z.files:
                if k.startswith("s/"):
                    series[k[2:]] = z[k]
                elif k.startswith("e/"):
                    events[k[2:]] = z[k]
                elif k.startswith("x/"):
                    extra[k[2:]] = z[k]
        return cls(meta, series, events, extra)

    def summary(self) -> str:
        lines = [
            f"timeline: {self.n} subframes @ {self.rate:.0f} Hz "
            f"({self.n_frames} frames @ {self.fps} fps x {self.subframes} sub)",
            f"duration: {self.duration:.4f} s",
            f"series:   {len(self.series)}",
        ]
        for k in sorted(self.series):
            v = self.series[k]
            lines.append(f"  {k:22s} min={v.min():+.3f} max={v.max():+.3f} "
                         f"mean={v.mean():.3f}")
        for k in sorted(self.events):
            lines.append(f"  [event] {k:15s} n={len(self.events[k])}")
        return "\n".join(lines)
