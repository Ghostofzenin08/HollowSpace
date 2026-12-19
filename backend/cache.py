"""Lightweight SQLite + compressed NPZ LRU cache for fetched NASA Kepler/TESS light curves."""

from __future__ import annotations

import io
import json
import sqlite3
import time
from pathlib import Path

import numpy as np

from exoplanet_finder.data.mission_loader import LightCurvePayload


class PhotometryCache:
    """Persistent SQLite cache avoiding redundant MAST/STScI round-trips for popular stars."""

    def __init__(self, db_path: str | Path, max_entries: int = 64, ttl_seconds: int = 86400 * 7) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.max_entries = max_entries
        self.ttl_seconds = ttl_seconds
        self._init_db()

    def _init_db(self) -> None:
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS photometry_cache (
                    cache_key TEXT PRIMARY KEY,
                    target_id TEXT NOT NULL,
                    mission TEXT NOT NULL,
                    n_segments INTEGER NOT NULL,
                    cadence_minutes REAL NOT NULL,
                    metadata_json TEXT NOT NULL,
                    arrays_blob BLOB NOT NULL,
                    updated_at REAL NOT NULL
                )
                """
            )
            conn.commit()

    def get(self, key: str) -> LightCurvePayload | None:
        now = time.time()
        with sqlite3.connect(self.db_path) as conn:
            row = conn.execute(
                """
                SELECT target_id, mission, n_segments, cadence_minutes, metadata_json, arrays_blob, updated_at
                FROM photometry_cache WHERE cache_key = ?
                """,
                (key,),
            ).fetchone()
            if row is None:
                return None
            target_id, mission, n_seg, cadence, meta_json, blob, updated_at = row
            if (now - float(updated_at)) > self.ttl_seconds:
                conn.execute("DELETE FROM photometry_cache WHERE cache_key = ?", (key,))
                conn.commit()
                return None
            conn.execute("UPDATE photometry_cache SET updated_at = ? WHERE cache_key = ?", (now, key))
            conn.commit()

        npz = np.load(io.BytesIO(blob))
        return LightCurvePayload(
            target_id=target_id,
            mission=mission,
            time=npz["time"],
            flux=npz["flux"],
            centroid_x=npz["centroid_x"] if "centroid_x" in npz else None,
            centroid_y=npz["centroid_y"] if "centroid_y" in npz else None,
            n_segments=int(n_seg),
            cadence_minutes=float(cadence),
            metadata=json.loads(meta_json),
        )

    def put(self, key: str, payload: LightCurvePayload) -> None:
        buf = io.BytesIO()
        arrays: dict[str, np.ndarray] = {
            "time": np.asarray(payload.time, dtype=np.float64),
            "flux": np.asarray(payload.flux, dtype=np.float64),
        }
        if payload.centroid_x is not None and payload.centroid_y is not None:
            arrays["centroid_x"] = np.asarray(payload.centroid_x, dtype=np.float32)
            arrays["centroid_y"] = np.asarray(payload.centroid_y, dtype=np.float32)
        np.savez_compressed(buf, **arrays)

        now = time.time()
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO photometry_cache
                (cache_key, target_id, mission, n_segments, cadence_minutes, metadata_json, arrays_blob, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    key,
                    payload.target_id,
                    payload.mission,
                    int(payload.n_segments),
                    float(payload.cadence_minutes),
                    json.dumps(payload.metadata),
                    buf.getvalue(),
                    now,
                ),
            )
            # Prune oldest beyond max_entries
            conn.execute(
                """
                DELETE FROM photometry_cache WHERE cache_key IN (
                    SELECT cache_key FROM photometry_cache ORDER BY updated_at DESC LIMIT -1 OFFSET ?
                )
                """,
                (self.max_entries,),
            )
            conn.commit()
