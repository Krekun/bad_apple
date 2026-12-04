"""FastAPI backend and multi-run manifest store for postal-polygon Bad Apple!! inspector."""

from __future__ import annotations

import math
import statistics
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import shapely
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, HTMLResponse
from shapely.geometry import MultiPolygon, Polygon
from shapely.geometry.base import BaseGeometry

from bad_apple_postal.manifest import read_frames_parquet, read_placements_parquet, read_run_json
from bad_apple_postal.postal_lookup import PREF_NAMES, PostalLookup, format_postal_code
from bad_apple_postal.projection import project_geometry_to_local_m

STATIC_DIR = Path(__file__).resolve().parent / "static"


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


def _ring_to_svg_subpath(coords: np.ndarray) -> str:
    if len(coords) < 2:
        return ""
    pts = [f"{x:.1f},{y:.1f}" for x, y in coords]
    return "M" + "L".join(pts) + "Z"


def geometry_to_svg_path(
    local_geom: BaseGeometry,
    matrix_2x3: np.ndarray | None = None,
) -> str:
    """Convert a local-metre geometry to an SVG path string (normalized 100x100 if matrix=None)."""
    polys = _iter_polys(local_geom)
    if not polys:
        return ""

    if matrix_2x3 is None:
        minx, miny, maxx, maxy = local_geom.bounds
        span = max(maxx - minx, maxy - miny, 1e-6)
        scale = 84.0 / span
        cx = 0.5 * (minx + maxx)
        cy = 0.5 * (miny + maxy)
        tx = 50.0 - scale * cx
        ty = 50.0 - scale * cy
        mat = np.array([[scale, 0.0, tx], [0.0, scale, ty]], dtype=np.float64)
    else:
        mat = matrix_2x3

    parts: list[str] = []
    for poly in polys:
        for ring in [poly.exterior, *poly.interiors]:
            xy = np.asarray(ring.coords, dtype=np.float64)[:, :2]
            x = mat[0, 0] * xy[:, 0] + mat[0, 1] * xy[:, 1] + mat[0, 2]
            y = mat[1, 0] * xy[:, 0] + mat[1, 1] * xy[:, 1] + mat[1, 2]
            sub = _ring_to_svg_subpath(np.column_stack([x, y]))
            if sub:
                parts.append(sub)
    return "".join(parts)


def _simplify_for_svg(local_geom: BaseGeometry, max_vertices: int = 140) -> BaseGeometry:
    n_pts = shapely.get_num_coordinates(local_geom)
    if n_pts <= max_vertices:
        return local_geom
    minx, miny, maxx, maxy = local_geom.bounds
    span = max(maxx - minx, maxy - miny, 1e-6)
    tol = span * 0.004
    simplified = local_geom.simplify(tol, preserve_topology=True)
    return simplified if not simplified.is_empty else local_geom


@dataclass(slots=True)
class IndexedAreaInfo:
    """Cached metadata and SVG geometry for one postal area."""

    area_id: int
    postal_code: str
    postal_code_fmt: str
    pref_code: str
    pref_name: str
    municipality_code: str
    ward_name: str
    postal_town: str
    origin_lon: float
    origin_lat: float
    area_m2: float
    svg_path: str
    svg_local_geom: BaseGeometry
    count: int = 0
    avg_iou: float = 0.0
    first_frame: int = 0

    @property
    def short_address(self) -> str:
        return f"{self.pref_name}{self.ward_name}"

    @property
    def full_address(self) -> str:
        return f"{self.pref_name}{self.ward_name}{self.postal_town}"

    @property
    def google_maps_url(self) -> str:
        return f"https://www.google.com/maps?q={self.origin_lat:.6f},{self.origin_lon:.6f}"

    @property
    def gsi_maps_url(self) -> str:
        return (
            f"https://maps.gsi.go.jp/#15/{self.origin_lat:.6f}/{self.origin_lon:.6f}"
            "/&base=seamlessphoto"
        )


def _compress_frame_ranges(frame_indices: list[int]) -> list[list[int]]:
    if not frame_indices:
        return []
    uniq = sorted(set(frame_indices))
    ranges: list[list[int]] = []
    start = prev = uniq[0]
    for f in uniq[1:]:
        if f == prev + 1:
            prev = f
        else:
            ranges.append([start, prev])
            start = prev = f
    ranges.append([start, prev])
    return ranges


class InspectorStore:
    """In-memory query store built from a placement-based manifest directory."""

    def __init__(self, run_dir: Path) -> None:
        self.run_dir = run_dir
        self.run_meta = read_run_json(run_dir / "run.json")
        self.width = int(self.run_meta["width"])
        self.height = int(self.run_meta["height"])
        self.fps = float(self.run_meta["fps"])

        frames_rows = read_frames_parquet(run_dir / "frames.parquet").to_pylist()
        self.frames_by_idx: dict[int, dict[str, Any]] = {
            int(r["frame_idx"]): r for r in frames_rows
        }
        self.total_frames = len(frames_rows)

        placements_rows = read_placements_parquet(run_dir / "placements.parquet").to_pylist()
        self.placements_by_frame: dict[int, list[dict[str, Any]]] = defaultdict(list)
        area_frames: dict[int, list[int]] = defaultdict(list)
        area_ious: dict[int, list[float]] = defaultdict(list)
        all_ious: list[float] = []
        used_area_ids: set[int] = set()

        for row in placements_rows:
            fidx = int(row["frame_idx"])
            aid = int(row["area_id"])
            iou = float(row["iou"])
            self.placements_by_frame[fidx].append(row)
            area_frames[aid].append(fidx)
            area_ious[aid].append(iou)
            all_ious.append(iou)
            used_area_ids.add(aid)

        for plist in self.placements_by_frame.values():
            plist.sort(key=lambda r: int(r["draw_order"]))

        self.area_frames = area_frames
        self.areas: dict[int, IndexedAreaInfo] = {}

        index_dir = Path(self.run_meta["index_dir"])
        areas_tbl = pq.read_table(
            index_dir / "areas.parquet",
            columns=[
                "area_id",
                "postal_code",
                "pref_code",
                "municipality_code",
                "ward_name",
                "postal_town",
                "origin_lon",
                "origin_lat",
                "area_m2",
                "wkb_geometry",
            ],
            filters=[("area_id", "in", sorted(used_area_ids))] if used_area_ids else None,
        )
        cols = areas_tbl.to_pydict()
        for i in range(len(cols["area_id"])):
            aid = int(cols["area_id"][i])
            if aid not in used_area_ids:
                continue
            pc = str(cols["postal_code"][i])
            pref_code = str(cols["pref_code"][i]).zfill(2)
            pref_name = PREF_NAMES.get(pref_code, pref_code)
            olon = float(cols["origin_lon"][i])
            olat = float(cols["origin_lat"][i])
            raw_geom = shapely.from_wkb(bytes(cols["wkb_geometry"][i]))
            local_geom, _, _ = project_geometry_to_local_m(raw_geom, olon, olat)
            svg_local = _simplify_for_svg(local_geom)
            svg_path = geometry_to_svg_path(svg_local, None)

            f_list = area_frames[aid]
            i_list = area_ious[aid]
            self.areas[aid] = IndexedAreaInfo(
                area_id=aid,
                postal_code=pc,
                postal_code_fmt=format_postal_code(pc),
                pref_code=pref_code,
                pref_name=pref_name,
                municipality_code=str(cols["municipality_code"][i]),
                ward_name=str(cols["ward_name"][i]),
                postal_town=str(cols["postal_town"][i]),
                origin_lon=olon,
                origin_lat=olat,
                area_m2=float(cols["area_m2"][i]),
                svg_path=svg_path,
                svg_local_geom=svg_local,
                count=len(f_list),
                avg_iou=statistics.fmean(i_list),
                first_frame=min(f_list),
            )

        self.summary = self._build_summary(all_ious)

    def _build_summary(self, all_ious: list[float]) -> dict[str, Any]:
        sorted_areas = sorted(self.areas.values(), key=lambda a: a.count, reverse=True)
        top_areas = [
            {
                "area_id": a.area_id,
                "postal_code": a.postal_code,
                "postal_code_fmt": a.postal_code_fmt,
                "pref_name": a.pref_name,
                "ward_name": a.ward_name,
                "postal_town": a.postal_town,
                "short_address": a.short_address,
                "full_address": a.full_address,
                "count": a.count,
                "avg_iou": round(a.avg_iou, 4),
                "first_frame": a.first_frame,
                "svg_path": a.svg_path,
            }
            for a in sorted_areas[:30]
        ]

        pref_total: dict[str, int] = defaultdict(int)
        pref_uniq: dict[str, int] = defaultdict(int)
        for a in self.areas.values():
            pref_total[a.pref_code] += a.count
            pref_uniq[a.pref_code] += 1

        prefecture_counts = [
            {
                "pref_code": code,
                "pref_name": PREF_NAMES.get(code, code),
                "count": cnt,
                "unique_areas": pref_uniq[code],
            }
            for code, cnt in sorted(pref_total.items(), key=lambda kv: kv[1], reverse=True)
        ]

        frame_scores: list[dict[str, Any]] = []
        for fidx, frow in self.frames_by_idx.items():
            plist = self.placements_by_frame.get(fidx, [])
            if not plist:
                continue
            f_ious = [float(p["iou"]) for p in plist]
            top_p = plist[0]
            top_area = self.areas.get(int(top_p["area_id"]))
            frame_scores.append(
                {
                    "frame_idx": fidx,
                    "pts_sec": round(float(frow["pts_sec"]), 3),
                    "mean_iou": round(statistics.fmean(f_ious), 4),
                    "n_placements": len(plist),
                    "top_postcode": top_area.postal_code_fmt if top_area else "",
                    "top_address": top_area.full_address if top_area else "",
                }
            )

        best_frames = sorted(frame_scores, key=lambda r: r["mean_iou"], reverse=True)[:20]
        worst_frames = sorted(frame_scores, key=lambda r: r["mean_iou"])[:20]

        stride = max(1, int(round(self.fps)))
        iou_timeline: list[dict[str, Any]] = []
        all_indices = sorted(self.frames_by_idx.keys())
        for start in range(0, len(all_indices), stride):
            chunk = all_indices[start : start + stride]
            chunk_ious = [
                float(p["iou"]) for fi in chunk for p in self.placements_by_frame.get(fi, [])
            ]
            chunk_pls = sum(len(self.placements_by_frame.get(fi, [])) for fi in chunk)
            rep_idx = chunk[0]
            iou_timeline.append(
                {
                    "frame_idx": rep_idx,
                    "pts_sec": round(float(self.frames_by_idx[rep_idx]["pts_sec"]), 2),
                    "mean_iou": round(statistics.fmean(chunk_ious), 4) if chunk_ious else None,
                    "n_placements": chunk_pls,
                }
            )

        return {
            "mode": str(self.run_meta.get("mode", "multi")),
            "total_frames": self.total_frames,
            "total_placements": len(all_ious),
            "unique_areas": len(self.areas),
            "unique_prefectures": len(pref_total),
            "mean_iou": round(statistics.fmean(all_ious), 4) if all_ious else 0.0,
            "median_iou": round(statistics.median(all_ious), 4) if all_ious else 0.0,
            "min_iou": round(min(all_ious), 4) if all_ious else 0.0,
            "max_iou": round(max(all_ious), 4) if all_ious else 0.0,
            "fps": self.fps,
            "width": self.width,
            "height": self.height,
            "top_areas": top_areas,
            "prefecture_counts": prefecture_counts,
            "best_frames": best_frames,
            "worst_frames": worst_frames,
            "iou_timeline": iou_timeline,
        }

    def get_frame_payload(self, frame_idx: int) -> dict[str, Any]:
        frow = self.frames_by_idx.get(frame_idx)
        if frow is None:
            raise KeyError(frame_idx)

        placements_out: list[dict[str, Any]] = []
        plist = self.placements_by_frame.get(frame_idx, [])
        for prow in plist:
            aid = int(prow["area_id"])
            area = self.areas[aid]
            mat = np.array(
                [
                    [float(prow["m00"]), float(prow["m01"]), float(prow["m02"])],
                    [float(prow["m10"]), float(prow["m11"]), float(prow["m12"])],
                ],
                dtype=np.float64,
            )
            frame_svg = geometry_to_svg_path(area.svg_local_geom, mat)
            angle_deg = (math.degrees(float(prow["angle_rad"])) % 360.0 + 360.0) % 360.0
            placements_out.append(
                {
                    "placement_id": int(prow["placement_id"]),
                    "component_id": int(prow["component_id"]),
                    "track_id": int(prow["track_id"]),
                    "area_id": aid,
                    "postal_code": area.postal_code,
                    "postal_code_fmt": area.postal_code_fmt,
                    "pref_code": area.pref_code,
                    "pref_name": area.pref_name,
                    "municipality_code": area.municipality_code,
                    "ward_name": area.ward_name,
                    "postal_town": area.postal_town,
                    "short_address": area.short_address,
                    "full_address": area.full_address,
                    "iou": round(float(prow["iou"]), 4),
                    "tx_px": round(float(prow["tx_px"]), 1),
                    "ty_px": round(float(prow["ty_px"]), 1),
                    "scale_px_per_m": float(prow["scale_px_per_m"]),
                    "angle_deg": round(angle_deg, 1),
                    "area_km2": round(area.area_m2 / 1_000_000.0, 3),
                    "origin_lat": round(area.origin_lat, 6),
                    "origin_lon": round(area.origin_lon, 6),
                    "google_maps_url": area.google_maps_url,
                    "gsi_maps_url": area.gsi_maps_url,
                    "svg_path": area.svg_path,
                    "frame_svg_path": frame_svg,
                }
            )

        mean_iou = (
            round(statistics.fmean(p["iou"] for p in placements_out), 4) if placements_out else None
        )
        return {
            "mode": str(self.run_meta.get("mode", "multi")),
            "frame_idx": frame_idx,
            "pts_sec": round(float(frow["pts_sec"]), 3),
            "fg_color": int(frow["fg_color"]),
            "bg_color": int(frow["bg_color"]),
            "black_fraction": round(float(frow["black_fraction"]), 4),
            "is_cut": bool(frow["is_cut"]),
            "mean_iou": mean_iou,
            "placements": placements_out,
        }

    def search_areas(self, query: str, limit: int = 50) -> list[dict[str, Any]]:
        q = query.strip().lower()
        q_digits = q.replace("-", "")
        matches: list[IndexedAreaInfo] = []
        for area in self.areas.values():
            if not q:
                matches.append(area)
                continue
            haystack = (
                f"{area.postal_code} {area.postal_code_fmt} "
                f"{area.pref_name} {area.ward_name} {area.postal_town}"
            ).lower()
            if q in haystack or (q_digits and q_digits in area.postal_code):
                matches.append(area)

        matches.sort(key=lambda a: a.count, reverse=True)
        results: list[dict[str, Any]] = []
        for a in matches[:limit]:
            uniq_frames = sorted(set(self.area_frames[a.area_id]))
            results.append(
                {
                    "area_id": a.area_id,
                    "postal_code": a.postal_code,
                    "postal_code_fmt": a.postal_code_fmt,
                    "pref_name": a.pref_name,
                    "ward_name": a.ward_name,
                    "postal_town": a.postal_town,
                    "short_address": a.short_address,
                    "full_address": a.full_address,
                    "count": a.count,
                    "avg_iou": round(a.avg_iou, 4),
                    "first_frame": a.first_frame,
                    "sample_frames": uniq_frames[:20],
                    "total_unique_frames": len(uniq_frames),
                    "svg_path": a.svg_path,
                    "google_maps_url": a.google_maps_url,
                    "gsi_maps_url": a.gsi_maps_url,
                }
            )
        return results

    def get_area_detail(self, area_id: int) -> dict[str, Any]:
        area = self.areas.get(area_id)
        if area is None:
            raise KeyError(area_id)
        frames = self.area_frames[area_id]
        return {
            "area_id": area.area_id,
            "postal_code": area.postal_code,
            "postal_code_fmt": area.postal_code_fmt,
            "pref_code": area.pref_code,
            "pref_name": area.pref_name,
            "municipality_code": area.municipality_code,
            "ward_name": area.ward_name,
            "postal_town": area.postal_town,
            "short_address": area.short_address,
            "full_address": area.full_address,
            "count": area.count,
            "avg_iou": round(area.avg_iou, 4),
            "area_km2": round(area.area_m2 / 1_000_000.0, 3),
            "origin_lat": round(area.origin_lat, 6),
            "origin_lon": round(area.origin_lon, 6),
            "google_maps_url": area.google_maps_url,
            "gsi_maps_url": area.gsi_maps_url,
            "svg_path": area.svg_path,
            "frame_ranges": _compress_frame_ranges(frames),
        }


class FixedMapInspectorStore:
    """Inspector store for Phase 2 fixed-map runs (e.g. Greater Tokyo)."""

    def __init__(self, run_dir: Path) -> None:
        self.run_dir = run_dir
        self.run_meta = read_run_json(run_dir / "run.json")
        self.width = int(self.run_meta["width"])
        self.height = int(self.run_meta["height"])
        self.fps = float(self.run_meta["fps"])
        self.mat_360 = np.array(self.run_meta["mat_360"], dtype=np.float64)
        c_lon, c_lat = self.run_meta["center_lonlat"]
        self.center_lon = float(c_lon)
        self.center_lat = float(c_lat)

        frames_rows = read_frames_parquet(run_dir / "frames.parquet").to_pylist()
        self.frames_by_idx: dict[int, dict[str, Any]] = {
            int(r["frame_idx"]): r for r in frames_rows
        }
        self.total_frames = len(frames_rows)
        self.lit_bits = np.load(run_dir / "lit_bits.npy")

        areas_tbl = pq.read_table(run_dir / "areas_tokyo.parquet")
        cols = areas_tbl.to_pydict()
        self.n_poly = len(cols["area_id"])
        self.local_to_area_id = [int(v) for v in cols["area_id"]]
        self.areas: dict[int, IndexedAreaInfo] = {}
        self.area_to_local_idx: dict[int, int] = {}

        # Count how many frames each polygon is lit
        unpacked_all = np.unpackbits(self.lit_bits, axis=1)[:, : self.n_poly].astype(bool)
        self._lit_matrix = unpacked_all
        lit_counts_per_poly = unpacked_all.sum(axis=0)

        for local_idx in range(self.n_poly):
            aid = int(cols["area_id"][local_idx])
            self.area_to_local_idx[aid] = local_idx
            pc = str(cols["postal_code"][local_idx])
            pref_code = str(cols["pref_code"][local_idx]).zfill(2)
            pref_name = PREF_NAMES.get(pref_code, pref_code)
            olon = float(cols["origin_lon"][local_idx])
            olat = float(cols["origin_lat"][local_idx])
            raw_geom = shapely.from_wkb(bytes(cols["wkb_geometry"][local_idx]))
            local_geom, _, _ = project_geometry_to_local_m(raw_geom, olon, olat)
            svg_local = _simplify_for_svg(local_geom, max_vertices=80)
            svg_path = geometry_to_svg_path(svg_local, None)

            lit_frames = np.nonzero(unpacked_all[:, local_idx])[0]
            first_f = int(lit_frames[0]) if len(lit_frames) else 0
            self.areas[aid] = IndexedAreaInfo(
                area_id=aid,
                postal_code=pc,
                postal_code_fmt=format_postal_code(pc),
                pref_code=pref_code,
                pref_name=pref_name,
                municipality_code=str(cols["municipality_code"][local_idx]),
                ward_name=str(cols["ward_name"][local_idx]),
                postal_town=str(cols["postal_town"][local_idx]),
                origin_lon=olon,
                origin_lat=olat,
                area_m2=float(cols["area_m2"][local_idx]),
                svg_path=svg_path,
                svg_local_geom=svg_local,
                count=int(lit_counts_per_poly[local_idx]),
                avg_iou=1.0,
                first_frame=first_f,
            )

        self.summary = self._build_summary()

    def _build_summary(self) -> dict[str, Any]:
        lit_per_frame = self._lit_matrix.sum(axis=1)
        sorted_areas = sorted(self.areas.values(), key=lambda a: a.count, reverse=True)
        top_areas = [
            {
                "area_id": a.area_id,
                "postal_code": a.postal_code,
                "postal_code_fmt": a.postal_code_fmt,
                "pref_name": a.pref_name,
                "ward_name": a.ward_name,
                "postal_town": a.postal_town,
                "short_address": a.short_address,
                "full_address": a.full_address,
                "count": a.count,
                "avg_iou": 1.0,
                "first_frame": a.first_frame,
                "svg_path": a.svg_path,
            }
            for a in sorted_areas[:30]
        ]
        pref_total: dict[str, int] = defaultdict(int)
        pref_uniq: dict[str, int] = defaultdict(int)
        for a in self.areas.values():
            pref_total[a.pref_code] += a.count
            pref_uniq[a.pref_code] += 1

        prefecture_counts = [
            {
                "pref_code": code,
                "pref_name": PREF_NAMES.get(code, code),
                "count": cnt,
                "unique_areas": pref_uniq[code],
            }
            for code, cnt in sorted(pref_total.items(), key=lambda kv: kv[1], reverse=True)
        ]

        stride = max(1, int(round(self.fps)))
        iou_timeline = [
            {
                "frame_idx": idx,
                "pts_sec": round(float(self.frames_by_idx[idx]["pts_sec"]), 2),
                "mean_iou": round(float(lit_per_frame[idx] / max(self.n_poly, 1)), 4),
                "n_placements": int(lit_per_frame[idx]),
            }
            for idx in range(0, self.total_frames, stride)
        ]
        return {
            "mode": "fixed_map",
            "region_title": str(self.run_meta.get("region_title", "東京近郊 固定マップ")),
            "total_frames": self.total_frames,
            "total_placements": int(lit_per_frame.sum()),
            "unique_areas": self.n_poly,
            "unique_prefectures": len(pref_total),
            "mean_iou": round(float(lit_per_frame.mean() / max(self.n_poly, 1)), 4),
            "median_iou": round(float(np.median(lit_per_frame) / max(self.n_poly, 1)), 4),
            "min_iou": 0.0,
            "max_iou": 1.0,
            "fps": self.fps,
            "width": self.width,
            "height": self.height,
            "top_areas": top_areas,
            "prefecture_counts": prefecture_counts,
            "best_frames": [],
            "worst_frames": [],
            "iou_timeline": iou_timeline,
        }

    def get_frame_payload(self, frame_idx: int) -> dict[str, Any]:
        frow = self.frames_by_idx.get(frame_idx)
        if frow is None:
            raise KeyError(frame_idx)
        lit_row = self._lit_matrix[frame_idx]
        lit_indices = np.nonzero(lit_row)[0]

        placements_out: list[dict[str, Any]] = []
        for rank, lidx in enumerate(lit_indices[:25]):
            aid = self.local_to_area_id[int(lidx)]
            area = self.areas[aid]
            placements_out.append(
                {
                    "placement_id": rank,
                    "component_id": rank,
                    "track_id": aid,
                    "area_id": aid,
                    "postal_code": area.postal_code,
                    "postal_code_fmt": area.postal_code_fmt,
                    "pref_code": area.pref_code,
                    "pref_name": area.pref_name,
                    "municipality_code": area.municipality_code,
                    "ward_name": area.ward_name,
                    "postal_town": area.postal_town,
                    "short_address": area.short_address,
                    "full_address": area.full_address,
                    "iou": 1.0,
                    "tx_px": 0.0,
                    "ty_px": 0.0,
                    "scale_px_per_m": 1.0,
                    "angle_deg": 0.0,
                    "area_km2": round(area.area_m2 / 1_000_000.0, 3),
                    "origin_lat": round(area.origin_lat, 6),
                    "origin_lon": round(area.origin_lon, 6),
                    "google_maps_url": area.google_maps_url,
                    "gsi_maps_url": area.gsi_maps_url,
                    "svg_path": area.svg_path,
                    "frame_svg_path": "",
                }
            )
        return {
            "mode": "fixed_map",
            "frame_idx": frame_idx,
            "pts_sec": round(float(frow["pts_sec"]), 3),
            "fg_color": int(frow["fg_color"]),
            "bg_color": int(frow["bg_color"]),
            "black_fraction": round(float(frow["black_fraction"]), 4),
            "is_cut": bool(frow["is_cut"]),
            "mean_iou": round(len(lit_indices) / max(self.n_poly, 1), 4),
            "lit_count": int(len(lit_indices)),
            "total_polygons": self.n_poly,
            "placements": placements_out,
        }

    def search_areas(self, query: str, limit: int = 50) -> list[dict[str, Any]]:
        q = query.strip().lower()
        q_digits = q.replace("-", "")
        matches = []
        for area in self.areas.values():
            if not q:
                matches.append(area)
                continue
            haystack = (
                f"{area.postal_code} {area.postal_code_fmt} "
                f"{area.pref_name} {area.ward_name} {area.postal_town}"
            ).lower()
            if q in haystack or (q_digits and q_digits in area.postal_code):
                matches.append(area)
        matches.sort(key=lambda a: a.count, reverse=True)
        results = []
        for a in matches[:limit]:
            lidx = self.area_to_local_idx[a.area_id]
            lit_frames = [int(x) for x in np.nonzero(self._lit_matrix[:, lidx])[0]]
            results.append(
                {
                    "area_id": a.area_id,
                    "postal_code": a.postal_code,
                    "postal_code_fmt": a.postal_code_fmt,
                    "pref_name": a.pref_name,
                    "ward_name": a.ward_name,
                    "postal_town": a.postal_town,
                    "short_address": a.short_address,
                    "full_address": a.full_address,
                    "count": a.count,
                    "avg_iou": 1.0,
                    "first_frame": a.first_frame,
                    "sample_frames": lit_frames[:20],
                    "total_unique_frames": len(lit_frames),
                    "svg_path": a.svg_path,
                    "google_maps_url": a.google_maps_url,
                    "gsi_maps_url": a.gsi_maps_url,
                }
            )
        return results

    def get_area_detail(self, area_id: int) -> dict[str, Any]:
        area = self.areas.get(area_id)
        if area is None:
            raise KeyError(area_id)
        lidx = self.area_to_local_idx[area_id]
        lit_frames = [int(x) for x in np.nonzero(self._lit_matrix[:, lidx])[0]]
        return {
            "area_id": area.area_id,
            "postal_code": area.postal_code,
            "postal_code_fmt": area.postal_code_fmt,
            "pref_code": area.pref_code,
            "pref_name": area.pref_name,
            "municipality_code": area.municipality_code,
            "ward_name": area.ward_name,
            "postal_town": area.postal_town,
            "short_address": area.short_address,
            "full_address": area.full_address,
            "count": area.count,
            "avg_iou": 1.0,
            "area_km2": round(area.area_m2 / 1_000_000.0, 3),
            "origin_lat": round(area.origin_lat, 6),
            "origin_lon": round(area.origin_lon, 6),
            "google_maps_url": area.google_maps_url,
            "gsi_maps_url": area.gsi_maps_url,
            "svg_path": area.svg_path,
            "frame_ranges": _compress_frame_ranges(lit_frames),
        }


def create_app(
    run_dir: Path,
    phase1_mp4: Path,
    source_mp4: Path,
    lookup_db: Path | None = None,
) -> FastAPI:
    """Create the multi-run Bad Apple!! postal-polygon web inspector FastAPI application."""
    runs_root = run_dir.parent
    out_root = phase1_mp4.parent

    stores: dict[str, InspectorStore | FixedMapInspectorStore] = {}
    videos: dict[str, Path] = {}
    run_catalog: list[dict[str, Any]] = []

    if (run_dir / "run.json").exists():
        stores["phase1"] = InspectorStore(run_dir)
        videos["phase1"] = phase1_mp4
        run_catalog.append(
            {
                "id": "phase1",
                "label": "マルチポリゴン (Phase 1)",
                "mode": "multi",
                "video_url": "/video/phase1.mp4",
                "video_aspect": "4:3",
                "overlay_viewbox": "0 0 480 360",
                "supports_overlay": True,
            }
        )

    single_dir = runs_root / "single_polygon"
    single_mp4 = out_root / "single_polygon_hud.mp4"
    if (single_dir / "run.json").exists() and single_mp4.exists():
        stores["single_polygon"] = InspectorStore(single_dir)
        videos["single_polygon"] = single_mp4
        run_catalog.append(
            {
                "id": "single_polygon",
                "label": "1ポリゴン + HUD",
                "mode": "single",
                "video_url": "/video/single_polygon.mp4",
                "video_aspect": "16:9",
                "overlay_viewbox": "0 0 640 360",
                "supports_overlay": True,
            }
        )

    p2_dir = runs_root / "phase2_tokyo"
    p2_mp4 = out_root / "phase2_tokyo_bw_hud.mp4"
    if (p2_dir / "run.json").exists() and p2_mp4.exists():
        stores["phase2_tokyo"] = FixedMapInspectorStore(p2_dir)
        videos["phase2_tokyo"] = p2_mp4
        run_catalog.append(
            {
                "id": "phase2_tokyo",
                "label": "東京近郊 固定マップ (Phase 2)",
                "mode": "fixed_map",
                "video_url": "/video/phase2_tokyo.mp4",
                "video_aspect": "16:9",
                "overlay_viewbox": "0 0 640 360",
                "supports_overlay": False,
            }
        )

    p2_aer_dir = runs_root / "phase2_tokyo_aerial"
    p2_aer_mp4 = out_root / "phase2_tokyo_aerial_neon.mp4"
    if (p2_aer_dir / "run.json").exists() and p2_aer_mp4.exists():
        stores["phase2_tokyo_aerial"] = FixedMapInspectorStore(p2_aer_dir)
        videos["phase2_tokyo_aerial"] = p2_aer_mp4
        run_catalog.append(
            {
                "id": "phase2_tokyo_aerial",
                "label": "東京ベイ 航空写真ネオン",
                "mode": "fixed_map",
                "video_url": "/video/phase2_tokyo_aerial.mp4",
                "video_aspect": "16:9",
                "overlay_viewbox": "0 0 640 360",
                "supports_overlay": False,
            }
        )

    p2_sap_dir = runs_root / "phase2_sapporo_aerial"
    p2_sap_mp4 = out_root / "phase2_sapporo_aerial_neon.mp4"
    if (p2_sap_dir / "run.json").exists() and p2_sap_mp4.exists():
        stores["phase2_sapporo_aerial"] = FixedMapInspectorStore(p2_sap_dir)
        videos["phase2_sapporo_aerial"] = p2_sap_mp4
        run_catalog.append(
            {
                "id": "phase2_sapporo_aerial",
                "label": "札幌周辺 航空写真ネオン",
                "mode": "fixed_map",
                "video_url": "/video/phase2_sapporo_aerial.mp4",
                "video_aspect": "16:9",
                "overlay_viewbox": "0 0 640 360",
                "supports_overlay": False,
            }
        )

    default_run_id = run_catalog[0]["id"] if run_catalog else "phase1"

    resolved_lookup = lookup_db or Path("artifacts/postal_lookup.sqlite")
    postal_lookup = PostalLookup(resolved_lookup) if resolved_lookup.exists() else None

    app = FastAPI(title="Bad Apple!! Postal Polygon Inspector")
    app.state.stores = stores

    def _get_store(run_id: str) -> InspectorStore | FixedMapInspectorStore:
        store = stores.get(run_id)
        if store is None:
            raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found")
        return store

    @app.get("/", response_class=HTMLResponse)
    def index() -> HTMLResponse:
        html_path = STATIC_DIR / "index.html"
        if not html_path.exists():
            raise HTTPException(status_code=500, detail="index.html not found")
        return HTMLResponse(html_path.read_text(encoding="utf-8"))

    @app.get("/api/runs")
    def get_runs() -> dict[str, Any]:
        return {"default_run": default_run_id, "runs": run_catalog}

    @app.get("/api/postal/{postal_code}")
    def lookup_postal(postal_code: str) -> dict[str, Any]:
        if postal_lookup is None:
            raise HTTPException(status_code=503, detail="PostalLookup DB not built")
        matches = postal_lookup.lookup_all(postal_code)
        if not matches:
            raise HTTPException(status_code=404, detail=f"Postal code '{postal_code}' not found")
        return {
            "query": postal_code,
            "primary": matches[0].to_dict(),
            "matches": [m.to_dict() for m in matches],
        }

    @app.get("/video/source.mp4")
    def get_source_video() -> FileResponse:
        if not source_mp4.exists():
            raise HTTPException(status_code=404, detail="source video not found")
        return FileResponse(source_mp4, media_type="video/mp4")

    @app.get("/video/{run_id}.mp4")
    def get_run_video(run_id: str) -> FileResponse:
        vid_path = videos.get(run_id)
        if vid_path is None or not vid_path.exists():
            raise HTTPException(status_code=404, detail=f"Video for '{run_id}' not found")
        return FileResponse(vid_path, media_type="video/mp4")

    @app.get("/api/summary")
    def get_summary(run: str = Query(default=default_run_id)) -> dict[str, Any]:
        return _get_store(run).summary

    @app.get("/api/frame/{frame_idx}")
    def get_frame(frame_idx: int, run: str = Query(default=default_run_id)) -> dict[str, Any]:
        try:
            return _get_store(run).get_frame_payload(frame_idx)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=f"Frame {frame_idx} not found") from exc

    @app.get("/api/search")
    def search(
        q: str = Query(default=""),
        limit: int = Query(default=50, ge=1, le=200),
        run: str = Query(default=default_run_id),
    ) -> dict[str, Any]:
        return {"query": q, "results": _get_store(run).search_areas(q, limit=limit)}

    @app.get("/api/area/{area_id}")
    def get_area(area_id: int, run: str = Query(default=default_run_id)) -> dict[str, Any]:
        try:
            return _get_store(run).get_area_detail(area_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=f"Area {area_id} not found") from exc

    return app
