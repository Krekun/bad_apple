"""Static data exporter for the public-facing Single Polygon Bad Apple!! web app."""

from __future__ import annotations

import json
import math
import sqlite3
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pyarrow.parquet as pq
import shapely
from shapely.geometry import MultiPolygon, Polygon
from shapely.geometry.base import BaseGeometry

from bad_apple_postal.hud import (
    MINIMAP_LAT_MAX,
    MINIMAP_LAT_MIN,
    MINIMAP_LON_MAX,
    MINIMAP_LON_MIN,
    project_lonlat_to_minimap,
)
from bad_apple_postal.manifest import read_frames_parquet, read_placements_parquet, read_run_json
from bad_apple_postal.outro import TOTAL_OUTRO_DURATION_SEC, compute_outro_stats
from bad_apple_postal.postal_lookup import PREF_NAMES, PREF_NAMES_EN, PostalLookup
from bad_apple_postal.projection import project_geometry_to_local_m


def _iter_polys(geom: BaseGeometry) -> list[Polygon]:
    if geom.is_empty:
        return []
    if isinstance(geom, Polygon):
        return [geom]
    if isinstance(geom, MultiPolygon):
        return [g for g in geom.geoms if not g.is_empty]
    out: list[Polygon] = []
    for g in getattr(geom, "geoms", []):
        out.extend(_iter_polys(g))
    return out


def _simplify_svg_geom(local_geom: BaseGeometry, max_vertices: int = 80) -> BaseGeometry:
    n_pts = shapely.get_num_coordinates(local_geom)
    if n_pts <= max_vertices:
        return local_geom
    minx, miny, maxx, maxy = local_geom.bounds
    span = max(maxx - minx, maxy - miny, 1e-6)
    tol = span * 0.008
    simplified = local_geom.simplify(tol, preserve_topology=True)
    if shapely.get_num_coordinates(simplified) > max_vertices:
        simplified = local_geom.simplify(span * 0.018, preserve_topology=True)
    return simplified if not simplified.is_empty else local_geom


def _geom_to_compact_svg_and_bounds(
    local_geom: BaseGeometry,
    origin_lon: float,
    origin_lat: float,
    m_lon: float,
    m_lat: float,
) -> tuple[str, list[float]]:
    sim = _simplify_svg_geom(local_geom, max_vertices=80)
    polys = _iter_polys(sim)
    if not polys:
        return "", [
            round(origin_lon, 5),
            round(origin_lat, 5),
            round(origin_lon, 5),
            round(origin_lat, 5),
        ]
    minx, miny, maxx, maxy = sim.bounds
    span = max(maxx - minx, maxy - miny, 1e-6)
    scale = 84.0 / span
    cx = 0.5 * (minx + maxx)
    cy = 0.5 * (miny + maxy)
    tx = 50.0 - scale * cx
    ty = 50.0 - scale * cy

    parts: list[str] = []
    for poly in polys:
        for ring in [poly.exterior, *poly.interiors]:
            xy = np.asarray(ring.coords, dtype=np.float64)[:, :2]
            if len(xy) < 3:
                continue
            xs = scale * xy[:, 0] + tx
            ys = scale * xy[:, 1] + ty
            # Drop duplicated closing vertex because Z closes path
            pts = [f"{x:.1f},{y:.1f}" for x, y in zip(xs[:-1], ys[:-1], strict=True)]
            if pts:
                parts.append("M" + "L".join(pts) + "Z")

    geo_bounds = [
        round(origin_lon + minx / max(m_lon, 1e-6), 5),
        round(origin_lat - maxy / max(m_lat, 1e-6), 5),
        round(origin_lon + maxx / max(m_lon, 1e-6), 5),
        round(origin_lat - miny / max(m_lat, 1e-6), 5),
    ]
    return "".join(parts), geo_bounds


def _compute_best_iou_top10(
    sliced_pairs: list[tuple[dict[str, Any], dict[str, Any]]],
    geom_cache: dict[int, tuple[BaseGeometry, int]],
    src_path: Path,
    src_w: int,
    src_h: int,
) -> list[dict[str, Any]]:
    best_by_aid: dict[int, tuple[dict[str, Any], dict[str, Any]]] = {}
    for fr, pr in sliced_pairs:
        aid = int(pr["area_id"])
        if aid not in best_by_aid or float(pr["iou"]) > float(best_by_aid[aid][1]["iou"]):
            best_by_aid[aid] = (fr, pr)

    candidates = sorted(
        best_by_aid.values(),
        key=lambda pair: float(pair[1]["iou"]),
        reverse=True,
    )

    cap: cv2.VideoCapture | None = None
    if src_path.exists():
        c = cv2.VideoCapture(str(src_path))
        if c.isOpened():
            cap = c
        else:
            c.release()

    top10: list[dict[str, Any]] = []
    fallback: list[dict[str, Any]] = []
    try:
        for fr, pr in candidates[:240]:
            aid = int(pr["area_id"])
            fidx = int(fr["frame_idx"])
            pts_sec = float(fr["pts_sec"])
            fg_color = int(fr["fg_color"])
            iou_val = float(pr["iou"])
            local_g, _ = geom_cache[aid]
            compact = 4.0 * math.pi * local_g.area / max(local_g.length * local_g.length, 1e-18)

            passes_complex = True
            if cap is not None:
                cap.set(cv2.CAP_PROP_POS_FRAMES, fidx)
                ok, src_bgr = cap.read()
                if ok:
                    gray = cv2.cvtColor(src_bgr, cv2.COLOR_BGR2GRAY)
                    if gray.shape != (src_h, src_w):
                        gray = cv2.resize(gray, (src_w, src_h), interpolation=cv2.INTER_AREA)
                    is_black = gray < 128
                    target_fg = is_black if fg_color == 0 else ~is_black
                    fg_frac = float(target_fg.mean())
                    edges = cv2.Canny((target_fg.astype(np.uint8) * 255), 50, 150)
                    edge_px = int((edges > 0).sum())
                    if not (0.14 <= fg_frac <= 0.65 and edge_px >= 850 and compact < 0.42):
                        passes_complex = False

            entry = {
                "area_id": aid,
                "iou": round(iou_val, 4),
                "pts_sec": round(pts_sec, 2),
                "frame_idx": fidx,
            }
            if len(fallback) < 10:
                fallback.append(entry)
            if passes_complex and all(abs(fidx - int(e["frame_idx"])) >= 45 for e in top10):
                top10.append(entry)
                if len(top10) >= 10:
                    break
    finally:
        if cap is not None:
            cap.release()

    for fb in fallback:
        if len(top10) >= 10:
            break
        if all(e["area_id"] != fb["area_id"] for e in top10):
            top10.append(fb)
    return top10


def export_web_data(
    run_dir: Path,
    lookup_db: Path,
    out_dir: Path,
    fps_divisor: int = 2,
    source_video: Path | None = None,
) -> dict[str, int]:
    """Export compact static JSON datasets for the public web app."""
    out_dir.mkdir(parents=True, exist_ok=True)
    zip_dir = out_dir / "zip_prefix"
    zip_dir.mkdir(parents=True, exist_ok=True)

    run_meta = read_run_json(run_dir / "run.json")
    index_dir = Path(run_meta["index_dir"])
    src_w = int(run_meta["width"])
    src_h = int(run_meta["height"])
    src_path = source_video or Path(run_meta["source_video"])

    stats = compute_outro_stats(
        run_dir=run_dir,
        lookup_db=lookup_db,
        fps_divisor=fps_divisor,
        source_video=src_path if src_path.exists() else None,
    )

    all_frames = read_frames_parquet(run_dir / "frames.parquet").to_pylist()
    frames_rows = all_frames[::fps_divisor]
    placements_all = read_placements_parquet(run_dir / "placements.parquet").to_pylist()
    by_frame: dict[int, dict[str, Any]] = {}
    for row in placements_all:
        fidx = int(row["frame_idx"])
        if fidx not in by_frame:
            by_frame[fidx] = row

    areas_tbl = pq.read_table(
        index_dir / "areas.parquet",
        columns=["area_id", "origin_lon", "origin_lat", "wkb_geometry"],
    )
    areas_dict = areas_tbl.to_pydict()
    geom_cache: dict[int, tuple[BaseGeometry, int]] = {}
    proj_cache: dict[int, tuple[float, float, float, float]] = {}

    def _get_geom(aid: int) -> tuple[BaseGeometry, int]:
        cached = geom_cache.get(aid)
        if cached is None:
            raw = shapely.from_wkb(bytes(areas_dict["wkb_geometry"][aid]))
            n_parts = len(raw.geoms) if isinstance(raw, MultiPolygon) else 1
            origin_lon = float(areas_dict["origin_lon"][aid])
            origin_lat = float(areas_dict["origin_lat"][aid])
            local_g, m_lon, m_lat = project_geometry_to_local_m(
                raw,
                origin_lon,
                origin_lat,
            )
            cached = (local_g, n_parts)
            geom_cache[aid] = cached
            proj_cache[aid] = (origin_lon, origin_lat, m_lon, m_lat)
        return cached

    sliced_pairs: list[tuple[dict[str, Any], dict[str, Any]]] = []
    area_counts: Counter[int] = Counter()
    area_ious: dict[int, list[float]] = defaultdict(list)
    first_frame_by_aid: dict[int, tuple[int, float]] = {}

    for fr in frames_rows:
        fidx = int(fr["frame_idx"])
        pr = by_frame.get(fidx)
        if pr is None:
            continue
        aid = int(pr["area_id"])
        sliced_pairs.append((fr, pr))
        area_counts[aid] += 1
        area_ious[aid].append(float(pr["iou"]))
        if aid not in first_frame_by_aid:
            first_frame_by_aid[aid] = (fidx, float(fr["pts_sec"]))
        _get_geom(aid)

    # Group contiguous runs by area_id
    runs_by_aid: dict[int, list[list[Any]]] = defaultdict(list)
    timeline: list[list[Any]] = []
    for r in stats.contiguous_runs:
        prow = by_frame.get(r.start_frame)
        frow = next((f for f in frames_rows if int(f["frame_idx"]) == r.start_frame), None)
        angle_deg = (
            (math.degrees(float(prow["angle_rad"])) % 360.0 + 360.0) % 360.0 if prow else 0.0
        )
        scale_src = float(prow["scale_px_per_m"]) if prow else 1.0
        width_m = float(src_w) / max(scale_src, 1e-6)
        fg_color = int(frow["fg_color"]) if frow else 255

        runs_by_aid[r.area_id].append(
            [round(r.start_sec, 2), round(r.end_sec, 2), round(r.best_iou, 3), r.start_frame]
        )
        timeline.append(
            [
                round(r.start_sec, 2),
                round(r.end_sec, 2),
                r.area_id,
                round(r.best_iou, 3),
                round(angle_deg, 1),
                round(width_m, 1),
                fg_color,
                r.start_frame,
            ]
        )

    lookup = PostalLookup(lookup_db)
    try:
        area_entries: list[dict[str, Any]] = []
        zero_pop_ids: list[int] = []
        for aid, cnt in area_counts.items():
            info = lookup.lookup_area_id(aid)
            if info is None:
                continue
            local_g, n_parts = _get_geom(aid)
            origin_lon, origin_lat, m_lon, m_lat = proj_cache[aid]
            svg_path, geo_bounds = _geom_to_compact_svg_and_bounds(
                local_g, origin_lon, origin_lat, m_lon, m_lat
            )
            pop_val = int(round(info.population_est)) if info.population_est is not None else None
            if pop_val is not None and pop_val <= 0:
                zero_pop_ids.append(aid)
            dens_val = (
                round(info.population_density_km2, 1)
                if info.population_density_km2 is not None
                else None
            )
            area_entries.append(
                {
                    "id": aid,
                    "c": info.postal_code,
                    "cf": info.postal_code_fmt,
                    "p": info.pref_code,
                    "w": info.ward_name,
                    "t": info.postal_town,
                    "lon": round(info.origin_lon, 5),
                    "lat": round(info.origin_lat, 5),
                    "b": geo_bounds,
                    "a": round(info.area_m2, 1),
                    "pop": pop_val,
                    "dens": dens_val,
                    "parts": n_parts,
                    "cnt": cnt,
                    "avg_iou": round(statistics.fmean(area_ious[aid]), 3),
                    "first_sec": round(first_frame_by_aid[aid][1], 2),
                    "svg": svg_path,
                    "runs": runs_by_aid[aid],
                }
            )

        area_entries.sort(key=lambda e: (str(e["p"]), str(e["c"]), int(e["id"])))

        # MVP top 10
        mvp_top10: list[dict[str, Any]] = []
        for aid, cnt in area_counts.most_common(10):
            rep_fr, rep_pr = max(
                [(fr, pr) for fr, pr in sliced_pairs if int(pr["area_id"]) == aid],
                key=lambda pair: float(pair[1]["iou"]),
            )
            mvp_top10.append(
                {
                    "area_id": aid,
                    "frames": cnt,
                    "duration_sec": round(cnt / stats.out_fps, 2),
                    "peak_sec": round(float(rep_fr["pts_sec"]), 2),
                    "peak_frame": int(rep_fr["frame_idx"]),
                }
            )

        best_top10 = _compute_best_iou_top10(sliced_pairs, geom_cache, src_path, src_w, src_h)

        prefectures = [
            {
                "code": pcode,
                "name_ja": PREF_NAMES[pcode],
                "name_en": PREF_NAMES_EN.get(pcode, pcode),
                "frames": stats.pref_frame_counts.get(pcode, 0),
                "unique_areas": stats.pref_unique_counts.get(pcode, 0),
            }
            for pcode in PREF_NAMES
        ]

        extremes: dict[str, Any] = {}
        if stats.max_pop_area is not None:
            extremes["max_pop"] = {
                "area_id": stats.max_pop_area[0].area_id,
                "pts_sec": round(stats.max_pop_area[2], 2),
            }
        if stats.max_density_area is not None:
            extremes["max_density"] = {
                "area_id": stats.max_density_area[0].area_id,
                "pts_sec": round(stats.max_density_area[2], 2),
            }
        if stats.min_area_entry is not None:
            extremes["min_area"] = {
                "area_id": stats.min_area_entry[0].area_id,
                "pts_sec": round(stats.min_area_entry[2], 2),
            }
        if stats.max_area_entry is not None:
            extremes["max_area"] = {
                "area_id": stats.max_area_entry[0].area_id,
                "pts_sec": round(stats.max_area_entry[2], 2),
            }
        if stats.min_width_entry is not None:
            extremes["min_width"] = {
                "area_id": stats.min_width_entry[0].area_id,
                "width_m": round(stats.min_width_entry[1], 1),
                "pts_sec": round(stats.min_width_entry[3], 2),
            }
        if stats.max_width_entry is not None:
            extremes["max_width"] = {
                "area_id": stats.max_width_entry[0].area_id,
                "width_m": round(stats.max_width_entry[1], 1),
                "pts_sec": round(stats.max_width_entry[3], 2),
            }
        if stats.max_parts_area is not None:
            extremes["max_parts"] = {
                "area_id": stats.max_parts_area[0].area_id,
                "parts": stats.max_parts_area[1],
                "pts_sec": round(stats.max_parts_area[3], 2),
            }
        if stats.rarest_pref_appearance is not None:
            extremes["rarest_pref"] = {
                "pref_code": stats.rarest_pref_appearance[1].pref_code,
                "area_id": stats.rarest_pref_appearance[1].area_id,
                "pts_sec": round(stats.rarest_pref_appearance[3], 2),
            }

        site_payload = {
            "meta": {
                "fps": stats.out_fps,
                "total_frames": stats.total_frames,
                "placement_frames": stats.placement_frames,
                "main_duration_sec": round(stats.main_duration_sec, 2),
                "outro_duration_sec": TOTAL_OUTRO_DURATION_SEC,
                "unique_areas": stats.unique_areas,
                "pref_count": stats.pref_count,
                "mean_iou": round(stats.mean_iou, 4),
                "median_iou": round(stats.median_iou, 4),
                "unique_total_pop": int(round(stats.unique_total_pop)),
                "frame_total_pop": int(round(stats.frame_total_pop)),
                "zero_pop_unique_count": stats.zero_pop_unique_count,
                "enclave_unique_count": stats.enclave_unique_count,
                "enclave_frame_count": stats.enclave_frame_count,
            },
            "prefectures": prefectures,
            "areas": area_entries,
            "timeline": timeline,
            "rankings": {
                "mvp": mvp_top10,
                "best_iou": best_top10,
                "zero_pop": zero_pop_ids,
                "extremes": extremes,
            },
        }
        (out_dir / "site_data.json").write_text(
            json.dumps(site_payload, ensure_ascii=False, separators=(",", ":")),
            encoding="utf-8",
        )

        # Quantized 160x140 Japan map cells
        map_w, map_h = 160, 140
        pref_codes_list = list(PREF_NAMES.keys())
        pref_idx_map = {pc: idx for idx, pc in enumerate(pref_codes_list)}
        cell_map: dict[tuple[int, int], int] = {}
        for lon, lat, pcode in lookup.iter_centroids_with_pref():
            if not (
                MINIMAP_LON_MIN <= lon <= MINIMAP_LON_MAX
                and MINIMAP_LAT_MIN <= lat <= MINIMAP_LAT_MAX
            ):
                continue
            mx, my = project_lonlat_to_minimap(lon, lat, map_w, map_h, pad=6)
            ix = max(0, min(map_w - 1, int(round(mx))))
            iy = max(0, min(map_h - 1, int(round(my))))
            pidx = pref_idx_map.get(pcode, 0)
            prev = cell_map.get((ix, iy))
            if prev is None or (
                stats.pref_frame_counts.get(pcode, 0)
                > stats.pref_frame_counts.get(pref_codes_list[prev], 0)
            ):
                cell_map[(ix, iy)] = pidx

        cells = [[x, y, pidx] for (x, y), pidx in sorted(cell_map.items())]
        (out_dir / "japan_map.json").write_text(
            json.dumps({"width": map_w, "height": map_h, "cells": cells}, separators=(",", ":")),
            encoding="utf-8",
        )
    finally:
        lookup.close()

    # Build 100 zip_prefix/{00..99}.json shards directly from SQLite for all 108k postal areas
    conn = sqlite3.connect(str(lookup_db))
    shard_count = 0
    total_zip_rows = 0
    try:
        cols = {str(r[1]) for r in conn.execute("PRAGMA table_info(postal_areas)").fetchall()}
        has_pop = "population_est" in cols
        pop_expr = "population_est" if has_pop else "NULL"
        rows = conn.execute(
            f"""
            SELECT postal_code, pref_code, ward_name, postal_town,
                   origin_lon, origin_lat, {pop_expr}
            FROM postal_areas
            ORDER BY postal_code, area_id
            """
        ).fetchall()

        shards: dict[str, list[list[Any]]] = {f"{i:02d}": [] for i in range(100)}
        seen_keys: set[tuple[str, str, str]] = set()
        for pcode, pref_code, ward, town, lon, lat, pop in rows:
            pc_str = str(pcode)
            prefix = pc_str[:2] if len(pc_str) >= 2 and pc_str[:2].isdigit() else "00"
            key = (pc_str, str(ward), str(town))
            if key in seen_keys:
                continue
            seen_keys.add(key)
            shards[prefix].append(
                [
                    pc_str,
                    str(pref_code).zfill(2),
                    str(ward),
                    str(town),
                    round(float(lon), 4),
                    round(float(lat), 4),
                    int(round(float(pop))) if pop is not None else None,
                ]
            )
            total_zip_rows += 1

        for prefix, items in shards.items():
            (zip_dir / f"{prefix}.json").write_text(
                json.dumps(items, ensure_ascii=False, separators=(",", ":")),
                encoding="utf-8",
            )
            shard_count += 1
    finally:
        conn.close()

    return {
        "areas": len(area_entries),
        "timeline": len(timeline),
        "map_cells": len(cells),
        "zip_shards": shard_count,
        "zip_rows": total_zip_rows,
    }
