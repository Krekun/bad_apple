"""Replayable manifest schemas and I/O (areas, frames, placements, run.json)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

SCHEMA_VERSION = "1.0.0"

AREAS_SCHEMA = pa.schema(
    [
        ("area_id", pa.int32()),
        ("source_row_id", pa.int32()),
        ("postal_code", pa.string()),
        ("pref_code", pa.string()),
        ("municipality_code", pa.string()),
        ("ward_name", pa.string()),
        ("postal_town", pa.string()),
        ("origin_lon", pa.float64()),
        ("origin_lat", pa.float64()),
        ("m_per_deg_lon", pa.float64()),
        ("m_per_deg_lat", pa.float64()),
        ("area_m2", pa.float64()),
        ("rms_radius_m", pa.float64()),
        ("mask_scale_px_per_m", pa.float64()),
        ("wkb_geometry", pa.binary()),
    ]
)

FRAMES_SCHEMA = pa.schema(
    [
        ("frame_idx", pa.int32()),
        ("pts_sec", pa.float64()),
        ("fg_color", pa.uint8()),
        ("bg_color", pa.uint8()),
        ("black_fraction", pa.float64()),
        ("is_cut", pa.bool_()),
    ]
)

PLACEMENTS_SCHEMA = pa.schema(
    [
        ("frame_idx", pa.int32()),
        ("component_id", pa.int32()),
        ("track_id", pa.int32()),
        ("placement_id", pa.int32()),
        ("area_id", pa.int32()),
        ("draw_order", pa.int32()),
        ("tx_px", pa.float64()),
        ("ty_px", pa.float64()),
        ("scale_px_per_m", pa.float64()),
        ("angle_rad", pa.float64()),
        ("iou", pa.float64()),
        ("m00", pa.float64()),
        ("m01", pa.float64()),
        ("m02", pa.float64()),
        ("m10", pa.float64()),
        ("m11", pa.float64()),
        ("m12", pa.float64()),
    ]
)


def sha256_file(path: Path, chunk_size: int = 1 << 20) -> str:
    """Compute SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(chunk_size):
            h.update(chunk)
    return h.hexdigest()


def write_frames_parquet(path: Path, rows: list[dict[str, Any]]) -> None:
    """Write frames metadata table to Parquet."""
    table = pa.Table.from_pylist(rows, schema=FRAMES_SCHEMA)
    pq.write_table(table, path, compression="zstd")


def read_frames_parquet(path: Path) -> pa.Table:
    """Read frames metadata table from Parquet."""
    return pq.read_table(path)


def write_placements_parquet(path: Path, rows: list[dict[str, Any]]) -> None:
    """Write placements table to Parquet."""
    table = pa.Table.from_pylist(rows, schema=PLACEMENTS_SCHEMA)
    pq.write_table(table, path, compression="zstd")


def read_placements_parquet(path: Path) -> pa.Table:
    """Read placements table from Parquet."""
    return pq.read_table(path)


def write_run_json(path: Path, metadata: dict[str, Any]) -> None:
    """Write run.json configuration and summary metadata."""
    path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def read_run_json(path: Path) -> dict[str, Any]:
    """Read run.json metadata."""
    return json.loads(path.read_text(encoding="utf-8"))
