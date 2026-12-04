"""Build rotation-invariant shape descriptor index from inaka postal polygons."""

from __future__ import annotations

import math
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import shapely
from tqdm import tqdm

from bad_apple_postal.manifest import AREAS_SCHEMA, sha256_file
from bad_apple_postal.projection import (
    project_geometry_to_local_m,
    rasterize_local_geometry,
    similarity_matrix,
)

MASK_SIZE = 64
MASK_CENTER = 31.5
MAX_FIT_RADIUS_PX = 28.0
RADIAL_BANDS = 8
ANGULAR_BINS = 32
MAX_RMS_BAND_RADIUS = 3.0
DESCRIPTOR_DIM = RADIAL_BANDS * 8  # 8 bands x (DC + 7 harmonics) = 64


def compute_mask_descriptor(mask_bool: np.ndarray) -> tuple[np.ndarray, float, float, float]:
    """Compute a 64-float rotation- and scale-invariant polar FFT descriptor from a binary mask.

    Returns (descriptor_64, cx_px, cy_px, rms_radius_px).
    """
    ys, xs = np.nonzero(mask_bool)
    n_px = len(xs)
    if n_px == 0:
        return np.zeros(DESCRIPTOR_DIM, dtype=np.float32), 0.0, 0.0, 1.0

    xs_f = xs.astype(np.float64)
    ys_f = ys.astype(np.float64)
    cx = float(xs_f.mean())
    cy = float(ys_f.mean())
    dx = xs_f - cx
    dy = ys_f - cy
    r2 = dx * dx + dy * dy
    rms = float(math.sqrt(max(float(r2.mean()), 1e-6)))
    r_norm = np.sqrt(r2) / rms

    r_bins = np.floor(r_norm * (RADIAL_BANDS / MAX_RMS_BAND_RADIUS)).astype(np.int32)
    valid = r_bins < RADIAL_BANDS
    if not np.any(valid):
        return np.zeros(DESCRIPTOR_DIM, dtype=np.float32), cx, cy, rms

    theta = np.arctan2(dy[valid], dx[valid])
    a_bins = np.floor((theta + math.pi) * (ANGULAR_BINS / (2.0 * math.pi))).astype(np.int32)
    a_bins = np.clip(a_bins, 0, ANGULAR_BINS - 1)

    flat_idx = r_bins[valid] * ANGULAR_BINS + a_bins
    hist = np.bincount(flat_idx, minlength=RADIAL_BANDS * ANGULAR_BINS).astype(np.float64)
    hist = hist.reshape(RADIAL_BANDS, ANGULAR_BINS) / float(n_px)

    fft_mag = np.abs(np.fft.rfft(hist, axis=1))[:, :8]
    return fft_mag.reshape(-1).astype(np.float32), cx, cy, rms


def _process_chunk(
    rows: list[tuple[int, str, str, str, str, str, float, float, float, bytes]],
) -> tuple[list[dict[str, Any]], np.ndarray, np.ndarray]:
    area_rows: list[dict[str, Any]] = []
    n = len(rows)
    descriptors = np.zeros((n, DESCRIPTOR_DIM), dtype=np.float32)
    packed_masks = np.zeros((n, (MASK_SIZE * MASK_SIZE) // 8), dtype=np.uint8)

    for i, row in enumerate(rows):
        (
            area_id,
            postal_code,
            pref_code,
            municipality_code,
            ward_name,
            postal_town,
            area_m2,
            centroid_lon,
            centroid_lat,
            wkb_bytes,
        ) = row
        geom = shapely.from_wkb(bytes(wkb_bytes))

        # Project around approximate centroid, then re-center at exact projected centroid
        local_geom, m_lon, m_lat = project_geometry_to_local_m(geom, centroid_lon, centroid_lat)
        c = local_geom.centroid
        origin_lon = float(centroid_lon + c.x / m_lon)
        origin_lat = float(centroid_lat - c.y / m_lat)
        local_geom, m_lon, m_lat = project_geometry_to_local_m(geom, origin_lon, origin_lat)

        coords = shapely.get_coordinates(local_geom)
        max_r_m = float(np.hypot(coords[:, 0], coords[:, 1]).max()) if len(coords) else 1.0
        mask_scale = MAX_FIT_RADIUS_PX / max(max_r_m, 1e-3)

        mat = similarity_matrix(MASK_CENTER, MASK_CENTER, mask_scale, 0.0)
        mask = rasterize_local_geometry(local_geom, mat, MASK_SIZE, MASK_SIZE, supersample=1)
        mask_bool = mask > 0

        # Guard ultra-thin/far-island features where 64x64 has very few pixels
        if int(mask_bool.sum()) < 8:
            # Fallback using bounding-box center/extent so main mass still rasterizes cleanly
            minx, miny, maxx, maxy = local_geom.bounds
            span = max(maxx - minx, maxy - miny, 1e-3)
            mask_scale = (2.0 * MAX_FIT_RADIUS_PX) / span
            mat = similarity_matrix(MASK_CENTER, MASK_CENTER, mask_scale, 0.0)
            mask = rasterize_local_geometry(local_geom, mat, MASK_SIZE, MASK_SIZE, supersample=1)
            mask_bool = mask > 0

        desc, _, _, rms_px = compute_mask_descriptor(mask_bool)
        rms_radius_m = float(rms_px / mask_scale)
        local_area_m2 = float(local_geom.area) if local_geom.area > 0 else float(area_m2 or 1.0)

        descriptors[i] = desc
        packed_masks[i] = np.packbits(mask_bool.reshape(-1))
        area_rows.append(
            {
                "area_id": int(area_id),
                "source_row_id": int(area_id),
                "postal_code": str(postal_code or ""),
                "pref_code": str(pref_code or ""),
                "municipality_code": str(municipality_code or ""),
                "ward_name": str(ward_name or ""),
                "postal_town": str(postal_town or ""),
                "origin_lon": origin_lon,
                "origin_lat": origin_lat,
                "m_per_deg_lon": m_lon,
                "m_per_deg_lat": m_lat,
                "area_m2": local_area_m2,
                "rms_radius_m": rms_radius_m,
                "mask_scale_px_per_m": float(mask_scale),
                "wkb_geometry": bytes(wkb_bytes),
            }
        )

    return area_rows, descriptors, packed_masks


def build_index(
    input_parquet: Path,
    out_dir: Path,
    workers: int | None = None,
    limit: int | None = None,
) -> Path:
    """Build areas.parquet, standardized descriptors.npy, desc_stats.npz, and packed masks."""
    out_dir.mkdir(parents=True, exist_ok=True)
    source_sha = sha256_file(input_parquet)

    con = duckdb.connect()
    con.execute("INSTALL spatial; LOAD spatial;")
    limit_sql = f"LIMIT {int(limit)}" if limit is not None else ""
    parquet_str = str(input_parquet).replace("'", "''")
    query = f"""
        SELECT
            (ROW_NUMBER() OVER () - 1)::INTEGER AS area_id,
            COALESCE(postal_code, '')::VARCHAR AS postal_code,
            COALESCE(pref_code, '')::VARCHAR AS pref_code,
            COALESCE(municipality_code, '')::VARCHAR AS municipality_code,
            COALESCE(ward_name, '')::VARCHAR AS ward_name,
            COALESCE(postal_town, '')::VARCHAR AS postal_town,
            COALESCE(area_m2, 0.0)::DOUBLE AS area_m2,
            centroid_lon::DOUBLE AS centroid_lon,
            centroid_lat::DOUBLE AS centroid_lat,
            ST_AsWKB(geometry) AS wkb
        FROM read_parquet('{parquet_str}')
        WHERE geometry IS NOT NULL AND NOT ST_IsEmpty(geometry)
        {limit_sql}
    """
    rows = con.execute(query).fetchall()
    con.close()

    total = len(rows)
    if total == 0:
        raise RuntimeError(f"No valid geometries found in {input_parquet}")

    n_workers = workers or min(os.cpu_count() or 4, 12)
    chunk_size = max(500, math.ceil(total / (n_workers * 4)))
    chunks = [rows[i : i + chunk_size] for i in range(0, total, chunk_size)]

    all_area_rows: list[dict[str, Any]] = []
    desc_parts: list[np.ndarray] = []
    mask_parts: list[np.ndarray] = []

    if n_workers <= 1 or len(chunks) == 1:
        for ch in tqdm(chunks, desc="Indexing areas"):
            a_rows, d_arr, m_arr = _process_chunk(ch)
            all_area_rows.extend(a_rows)
            desc_parts.append(d_arr)
            mask_parts.append(m_arr)
    else:
        with ProcessPoolExecutor(max_workers=n_workers) as pool:
            for a_rows, d_arr, m_arr in tqdm(
                pool.map(_process_chunk, chunks),
                total=len(chunks),
                desc=f"Indexing {total} areas ({n_workers}w)",
            ):
                all_area_rows.extend(a_rows)
                desc_parts.append(d_arr)
                mask_parts.append(m_arr)

    raw_descs = np.vstack(desc_parts).astype(np.float32)
    packed_masks = np.vstack(mask_parts).astype(np.uint8)

    mean = raw_descs.mean(axis=0).astype(np.float32)
    std = raw_descs.std(axis=0).astype(np.float32)
    std = np.where(std < 1e-6, 1.0, std).astype(np.float32)
    std_descs = ((raw_descs - mean) / std).astype(np.float32)

    areas_table = pa.Table.from_pylist(all_area_rows, schema=AREAS_SCHEMA)
    pq.write_table(areas_table, out_dir / "areas.parquet", compression="zstd")
    np.save(out_dir / "descriptors.npy", std_descs)
    np.save(out_dir / "masks_64_packed.npy", packed_masks)
    np.savez(
        out_dir / "desc_stats.npz",
        mean=mean,
        std=std,
        source_sha256=np.array([source_sha]),
        source_path=np.array([str(input_parquet)]),
    )
    return out_dir
