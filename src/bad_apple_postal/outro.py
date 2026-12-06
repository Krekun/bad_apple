"""Statistics outro renderer (5 animated slides) and YouTube timestamp/description exporter."""

from __future__ import annotations

import csv
import math
import statistics
from collections import Counter, defaultdict
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pyarrow.parquet as pq
import shapely
from PIL import Image, ImageDraw
from shapely.geometry import MultiPolygon, Polygon
from shapely.geometry.base import BaseGeometry

from bad_apple_postal.hud import (
    MINIMAP_LAT_MAX,
    MINIMAP_LAT_MIN,
    MINIMAP_LON_MAX,
    MINIMAP_LON_MIN,
    _load_font,
    _truncate_text,
    format_area_jp,
    format_distance_m,
    project_lonlat_to_minimap,
    render_diff_preview,
    render_japan_minimap_array,
)
from bad_apple_postal.manifest import read_frames_parquet, read_placements_parquet, read_run_json
from bad_apple_postal.postal_lookup import PREF_NAMES, PREF_NAMES_EN, PostalInfo, PostalLookup
from bad_apple_postal.projection import project_geometry_to_local_m, rasterize_local_geometry

SLIDE_DURATIONS_SEC: tuple[float, ...] = (10.0, 11.0, 10.0, 11.0, 11.0)
TOTAL_OUTRO_DURATION_SEC: float = sum(SLIDE_DURATIONS_SEC)  # 53.0s
CROSSFADE_SEC: float = 0.5


def format_mmss(sec: float) -> str:
    """Format seconds as M:SS for YouTube chapters and timestamp lists."""
    total_s = max(0, int(round(sec)))
    mins, rem = divmod(total_s, 60)
    return f"{mins}:{rem:02d}"


def format_mmss_precise(sec: float) -> str:
    """Format seconds as MM:SS.d for precise HUD/slide display."""
    s_val = max(0.0, sec)
    mins = int(s_val // 60)
    rem = s_val - mins * 60
    return f"{mins:02d}:{rem:04.1f}"


def format_ratio_jp(ratio: float) -> str:
    """Format large area/scale ratios cleanly in Japanese without ambiguous '~'."""
    if ratio >= 10_000.0:
        return f"約{ratio / 10_000.0:.1f}万倍"
    return f"約{ratio:,.0f}倍"


def _ease_out_cubic(t: float) -> float:
    x = max(0.0, min(1.0, t))
    return 1.0 - (1.0 - x) ** 3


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


def _draw_normalized_polygon_thumb(
    local_geom: BaseGeometry,
    width: int,
    height: int,
    fill_color: tuple[int, int, int] = (232, 242, 255),
    outline_color: tuple[int, int, int] = (92, 214, 255),
    bg_color: tuple[int, int, int] = (16, 22, 34),
) -> Image.Image:
    """Render a crisp normalized silhouette thumbnail of a local-metre geometry."""
    img = Image.new("RGB", (width, height), color=bg_color)
    polys = _iter_polys(local_geom)
    if not polys:
        return img

    minx, miny, maxx, maxy = local_geom.bounds
    span_x = max(maxx - minx, 1e-6)
    span_y = max(maxy - miny, 1e-6)
    pad = max(8, round(min(width, height) * 0.10))
    scale = min((width - 2 * pad) / span_x, (height - 2 * pad) / span_y)
    cx = 0.5 * (minx + maxx)
    cy = 0.5 * (miny + maxy)
    ox = width * 0.5
    oy = height * 0.5

    # Rasterize filled polygon mask with cv2 so interior holes stay exact
    canvas_mask = np.zeros((height, width), dtype=np.uint8)
    for poly in polys:
        part = np.zeros((height, width), dtype=np.uint8)
        ext = np.asarray(poly.exterior.coords, dtype=np.float64)[:, :2]
        ext_px = np.column_stack(
            [
                np.rint(ox + (ext[:, 0] - cx) * scale),
                np.rint(oy + (ext[:, 1] - cy) * scale),
            ]
        ).astype(np.int32)
        cv2.fillPoly(part, [ext_px], color=255)
        for hole in poly.interiors:
            hc = np.asarray(hole.coords, dtype=np.float64)[:, :2]
            h_px = np.column_stack(
                [
                    np.rint(ox + (hc[:, 0] - cx) * scale),
                    np.rint(oy + (hc[:, 1] - cy) * scale),
                ]
            ).astype(np.int32)
            cv2.fillPoly(part, [h_px], color=0)
        cv2.bitwise_or(canvas_mask, part, dst=canvas_mask)

    rgb = np.full((height, width, 3), bg_color, dtype=np.uint8)
    rgb[canvas_mask > 0] = fill_color

    # Subtle glowing boundary outline
    lw = max(1, round(height / 140))
    for poly in polys:
        for ring in [poly.exterior, *poly.interiors]:
            rc = np.asarray(ring.coords, dtype=np.float64)[:, :2]
            r_px = np.column_stack(
                [
                    np.rint(ox + (rc[:, 0] - cx) * scale),
                    np.rint(oy + (rc[:, 1] - cy) * scale),
                ]
            ).astype(np.int32)
            cv2.polylines(
                rgb, [r_px], isClosed=True, color=outline_color, thickness=lw, lineType=cv2.LINE_AA
            )

    return Image.fromarray(rgb, mode="RGB")


@dataclass(slots=True)
class MvpAreaEntry:
    info: PostalInfo
    frame_count: int
    duration_sec: float
    rep_frame_idx: int
    rep_pts_sec: float
    local_geom: BaseGeometry
    fg_color: int
    num_parts: int


@dataclass(slots=True)
class BestMatchEntry:
    info: PostalInfo
    iou: float
    frame_idx: int
    pts_sec: float
    fg_color: int
    diff_preview_img: Image.Image
    poly_thumb_img: Image.Image


@dataclass(slots=True)
class TimestampRun:
    area_id: int
    info: PostalInfo
    start_frame: int
    end_frame: int
    start_sec: float
    end_sec: float
    duration_sec: float
    best_iou: float
    num_parts: int


@dataclass(slots=True)
class OutroStats:
    total_frames: int
    placement_frames: int
    unique_areas: int
    pref_count: int
    out_fps: float
    main_duration_sec: float
    mean_iou: float
    median_iou: float
    unique_total_pop: float
    frame_total_pop: float
    zero_pop_unique_count: int
    zero_pop_example: tuple[PostalInfo, int, float] | None
    enclave_unique_count: int
    enclave_frame_count: int
    max_parts_area: tuple[PostalInfo, int, int, float] | None
    pref_frame_counts: dict[str, int]
    pref_unique_counts: dict[str, int]
    top_prefs: list[tuple[str, str, int, int]]
    bottom_prefs: list[tuple[str, str, int, int]]
    mvp_top3: list[MvpAreaEntry]
    best_iou_top3: list[BestMatchEntry]
    max_pop_area: tuple[PostalInfo, int, float] | None
    max_density_area: tuple[PostalInfo, int, float] | None
    min_area_entry: tuple[PostalInfo, int, float] | None
    max_area_entry: tuple[PostalInfo, int, float] | None
    min_width_entry: tuple[PostalInfo, float, int, float] | None
    max_width_entry: tuple[PostalInfo, float, int, float] | None
    rarest_pref_appearance: tuple[str, PostalInfo, int, float] | None
    used_coords: list[tuple[float, float]]
    contiguous_runs: list[TimestampRun]


def compute_outro_stats(
    run_dir: Path,
    lookup_db: Path,
    fps_divisor: int = 2,
    source_video: Path | None = None,
) -> OutroStats:
    """Aggregate all outro statistics and timestamped appearance runs from a manifest."""
    if fps_divisor < 1:
        raise ValueError(f"fps_divisor must be >= 1, got {fps_divisor}")

    run_meta = read_run_json(run_dir / "run.json")
    index_dir = Path(run_meta["index_dir"])
    src_w = int(run_meta["width"])
    src_h = int(run_meta["height"])
    fps = float(run_meta["fps"])
    out_fps = fps / float(fps_divisor)

    all_frames = read_frames_parquet(run_dir / "frames.parquet").to_pylist()
    frames_rows = all_frames[::fps_divisor]
    total_frames = len(frames_rows)
    main_duration_sec = float(total_frames) / out_fps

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

    def _get_geom_and_parts(aid: int) -> tuple[BaseGeometry, int]:
        cached = geom_cache.get(aid)
        if cached is None:
            raw = shapely.from_wkb(bytes(areas_dict["wkb_geometry"][aid]))
            n_parts = len(raw.geoms) if isinstance(raw, MultiPolygon) else 1
            local_g, _, _ = project_geometry_to_local_m(
                raw,
                float(areas_dict["origin_lon"][aid]),
                float(areas_dict["origin_lat"][aid]),
            )
            cached = (local_g, n_parts)
            geom_cache[aid] = cached
        return cached

    lookup = PostalLookup(lookup_db)
    try:
        info_cache: dict[int, PostalInfo | None] = {}

        def _get_info(aid: int) -> PostalInfo | None:
            if aid not in info_cache:
                info_cache[aid] = lookup.lookup_area_id(aid)
            return info_cache[aid]

        sliced_placements: list[tuple[dict[str, Any], dict[str, Any]]] = []
        used_counts: Counter[int] = Counter()
        first_frame_by_aid: dict[int, tuple[int, float]] = {}
        ious: list[float] = []
        contiguous_runs: list[TimestampRun] = []

        cur_run_aid: int | None = None
        cur_start_f = 0
        cur_start_s = 0.0
        cur_count = 0
        cur_best_iou = 0.0
        cur_end_f = 0

        def _flush_run() -> None:
            if cur_run_aid is None:
                return
            info = _get_info(cur_run_aid)
            if info is None:
                return
            _, n_parts = _get_geom_and_parts(cur_run_aid)
            dur = float(cur_count) / out_fps
            contiguous_runs.append(
                TimestampRun(
                    area_id=cur_run_aid,
                    info=info,
                    start_frame=cur_start_f,
                    end_frame=cur_end_f,
                    start_sec=cur_start_s,
                    end_sec=cur_start_s + dur,
                    duration_sec=dur,
                    best_iou=cur_best_iou,
                    num_parts=n_parts,
                )
            )

        for frow in frames_rows:
            fidx = int(frow["frame_idx"])
            pts_sec = float(frow["pts_sec"])
            prow = by_frame.get(fidx)
            if prow is None:
                _flush_run()
                cur_run_aid = None
                continue

            aid = int(prow["area_id"])
            iou_val = float(prow["iou"])
            sliced_placements.append((frow, prow))
            used_counts[aid] += 1
            ious.append(iou_val)
            if aid not in first_frame_by_aid:
                first_frame_by_aid[aid] = (fidx, pts_sec)

            if cur_run_aid == aid:
                cur_count += 1
                cur_end_f = fidx
                if iou_val > cur_best_iou:
                    cur_best_iou = iou_val
            else:
                _flush_run()
                cur_run_aid = aid
                cur_start_f = fidx
                cur_end_f = fidx
                cur_start_s = pts_sec
                cur_count = 1
                cur_best_iou = iou_val

        _flush_run()

        placement_frames = len(sliced_placements)
        unique_areas = len(used_counts)
        mean_iou = statistics.fmean(ious) if ious else 0.0
        median_iou = statistics.median(ious) if ious else 0.0

        pref_frame_counts: dict[str, int] = {k: 0 for k in PREF_NAMES}
        pref_unique_sets: dict[str, set[int]] = {k: set() for k in PREF_NAMES}
        used_coords: list[tuple[float, float]] = []

        unique_total_pop = 0.0
        frame_total_pop = 0.0
        zero_pop_unique_count = 0
        zero_pop_example: tuple[PostalInfo, int, float] | None = None
        enclave_unique_count = 0
        enclave_frame_count = 0
        max_parts_area: tuple[PostalInfo, int, int, float] | None = None
        max_pop_area: tuple[PostalInfo, int, float] | None = None
        max_density_area: tuple[PostalInfo, int, float] | None = None
        min_area_entry: tuple[PostalInfo, int, float] | None = None
        max_area_entry: tuple[PostalInfo, int, float] | None = None
        max_area_fallback: tuple[PostalInfo, int, float] | None = None

        for aid, cnt in used_counts.items():
            info = _get_info(aid)
            if info is None:
                continue
            ff_idx, ff_sec = first_frame_by_aid[aid]
            used_coords.append((info.origin_lon, info.origin_lat))

            if info.pref_code in pref_frame_counts:
                pref_frame_counts[info.pref_code] += cnt
                pref_unique_sets[info.pref_code].add(aid)

            pop = info.population_est
            if pop is not None:
                unique_total_pop += pop
                frame_total_pop += pop * cnt
                if pop <= 0.0:
                    zero_pop_unique_count += 1
                    if zero_pop_example is None:
                        zero_pop_example = (info, ff_idx, ff_sec)
                if max_pop_area is None or pop > (max_pop_area[0].population_est or -1.0):
                    max_pop_area = (info, ff_idx, ff_sec)

            dens = info.population_density_km2
            if dens is not None and (
                max_density_area is None
                or dens > (max_density_area[0].population_density_km2 or -1.0)
            ):
                max_density_area = (info, ff_idx, ff_sec)

            if min_area_entry is None or info.area_m2 < min_area_entry[0].area_m2:
                min_area_entry = (info, ff_idx, ff_sec)
            is_generic_code = (
                info.postal_code.endswith("0000") or "以下に掲載がない場合" in info.postal_town
            )
            if not is_generic_code and (
                max_area_entry is None or info.area_m2 > max_area_entry[0].area_m2
            ):
                max_area_entry = (info, ff_idx, ff_sec)
            if max_area_fallback is None or info.area_m2 > max_area_fallback[0].area_m2:
                max_area_fallback = (info, ff_idx, ff_sec)

            _, n_parts = _get_geom_and_parts(aid)
            if n_parts >= 2:
                enclave_unique_count += 1
                enclave_frame_count += cnt
                if max_parts_area is None or n_parts > max_parts_area[1]:
                    max_parts_area = (info, n_parts, ff_idx, ff_sec)

        if max_area_entry is None:
            max_area_entry = max_area_fallback

        pref_unique_counts = {k: len(v) for k, v in pref_unique_sets.items()}
        pref_count = sum(1 for c in pref_frame_counts.values() if c > 0)

        pref_ranked = sorted(
            [
                (pc, PREF_NAMES[pc], pref_frame_counts[pc], pref_unique_counts[pc])
                for pc in PREF_NAMES
            ],
            key=lambda x: (-x[2], -x[3], x[0]),
        )
        top_prefs = pref_ranked[:5]
        non_zero_prefs = [p for p in pref_ranked if p[2] > 0]
        bottom_prefs = sorted(non_zero_prefs, key=lambda x: (x[2], x[3], x[0]))[:5]

        rarest_pref_appearance: tuple[str, PostalInfo, int, float] | None = None
        if bottom_prefs:
            r_code = bottom_prefs[0][0]
            for frow, prow in sliced_placements:
                aid = int(prow["area_id"])
                info = _get_info(aid)
                if info is not None and info.pref_code == r_code:
                    rarest_pref_appearance = (
                        info.pref_name,
                        info,
                        int(frow["frame_idx"]),
                        float(frow["pts_sec"]),
                    )
                    break

        # Width extremes
        min_width_entry: tuple[PostalInfo, float, int, float] | None = None
        max_width_entry: tuple[PostalInfo, float, int, float] | None = None
        for frow, prow in sliced_placements:
            scale_src = float(prow["scale_px_per_m"])
            if scale_src <= 0.0:
                continue
            fw_m = float(src_w) / scale_src
            aid = int(prow["area_id"])
            info = _get_info(aid)
            if info is None:
                continue
            fidx = int(frow["frame_idx"])
            pts = float(frow["pts_sec"])
            if min_width_entry is None or fw_m < min_width_entry[1]:
                min_width_entry = (info, fw_m, fidx, pts)
            if max_width_entry is None or fw_m > max_width_entry[1]:
                max_width_entry = (info, fw_m, fidx, pts)

        # MVP Top 3
        mvp_top3: list[MvpAreaEntry] = []
        for aid, cnt in used_counts.most_common(3):
            info = _get_info(aid)
            if info is None:
                continue
            # Pick representative frame with highest IoU for this area
            rep_pair = max(
                [(fr, pr) for fr, pr in sliced_placements if int(pr["area_id"]) == aid],
                key=lambda pair: float(pair[1]["iou"]),
            )
            local_g, n_parts = _get_geom_and_parts(aid)
            mvp_top3.append(
                MvpAreaEntry(
                    info=info,
                    frame_count=cnt,
                    duration_sec=float(cnt) / out_fps,
                    rep_frame_idx=int(rep_pair[0]["frame_idx"]),
                    rep_pts_sec=float(rep_pair[0]["pts_sec"]),
                    local_geom=local_g,
                    fg_color=int(rep_pair[0]["fg_color"]),
                    num_parts=n_parts,
                )
            )

        # Best Silhouette IoU Top 3 (excluding simple edge wipes)
        best_by_aid: dict[int, tuple[dict[str, Any], dict[str, Any]]] = {}
        for fr, pr in sliced_placements:
            aid = int(pr["area_id"])
            if aid not in best_by_aid or float(pr["iou"]) > float(best_by_aid[aid][1]["iou"]):
                best_by_aid[aid] = (fr, pr)

        candidates = sorted(
            best_by_aid.values(),
            key=lambda pair: float(pair[1]["iou"]),
            reverse=True,
        )
        src_path = source_video or Path(run_meta["source_video"])
        cap: cv2.VideoCapture | None = None
        if src_path.exists():
            c = cv2.VideoCapture(str(src_path))
            if c.isOpened():
                cap = c
            else:
                c.release()

        best_iou_top3: list[BestMatchEntry] = []
        fallback_entries: list[BestMatchEntry] = []
        try:
            for fr, pr in candidates[:180]:
                aid = int(pr["area_id"])
                info = _get_info(aid)
                if info is None:
                    continue
                fidx = int(fr["frame_idx"])
                pts_sec = float(fr["pts_sec"])
                fg_color = int(fr["fg_color"])
                bg_color = int(fr["bg_color"])
                iou_val = float(pr["iou"])
                local_g, _ = _get_geom_and_parts(aid)
                compact = 4.0 * math.pi * local_g.area / max(local_g.length * local_g.length, 1e-18)

                mat_src = np.array(
                    [
                        [float(pr["m00"]), float(pr["m01"]), float(pr["m02"])],
                        [float(pr["m10"]), float(pr["m11"]), float(pr["m12"])],
                    ],
                    dtype=np.float64,
                )
                poly_mask = rasterize_local_geometry(local_g, mat_src, src_w, src_h, supersample=1)
                poly_bool = poly_mask > 0

                poly_canvas = np.full((src_h, src_w), bg_color, dtype=np.uint8)
                poly_canvas[poly_bool] = fg_color
                poly_rgb = np.repeat(poly_canvas[:, :, None], 3, axis=2)
                poly_thumb = Image.fromarray(poly_rgb, mode="RGB").resize(
                    (320, 240), Image.Resampling.BILINEAR
                )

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
                        diff_img = render_diff_preview(target_fg, poly_bool, width=320, height=240)
                        if not (0.14 <= fg_frac <= 0.65 and edge_px >= 850 and compact < 0.42):
                            passes_complex = False
                    else:
                        diff_img = render_diff_preview(poly_bool, poly_bool, width=320, height=240)
                else:
                    diff_img = render_diff_preview(poly_bool, poly_bool, width=320, height=240)

                entry = BestMatchEntry(
                    info=info,
                    iou=iou_val,
                    frame_idx=fidx,
                    pts_sec=pts_sec,
                    fg_color=fg_color,
                    diff_preview_img=diff_img,
                    poly_thumb_img=poly_thumb,
                )
                if len(fallback_entries) < 3:
                    fallback_entries.append(entry)

                if passes_complex and all(abs(fidx - e.frame_idx) >= 90 for e in best_iou_top3):
                    best_iou_top3.append(entry)
                    if len(best_iou_top3) >= 3:
                        break
        finally:
            if cap is not None:
                cap.release()

        for fb in fallback_entries:
            if len(best_iou_top3) >= 3:
                break
            if all(e.info.area_id != fb.info.area_id for e in best_iou_top3):
                best_iou_top3.append(fb)

        return OutroStats(
            total_frames=total_frames,
            placement_frames=placement_frames,
            unique_areas=unique_areas,
            pref_count=pref_count,
            out_fps=out_fps,
            main_duration_sec=main_duration_sec,
            mean_iou=mean_iou,
            median_iou=median_iou,
            unique_total_pop=unique_total_pop,
            frame_total_pop=frame_total_pop,
            zero_pop_unique_count=zero_pop_unique_count,
            zero_pop_example=zero_pop_example,
            enclave_unique_count=enclave_unique_count,
            enclave_frame_count=enclave_frame_count,
            max_parts_area=max_parts_area,
            pref_frame_counts=pref_frame_counts,
            pref_unique_counts=pref_unique_counts,
            top_prefs=top_prefs,
            bottom_prefs=bottom_prefs,
            mvp_top3=mvp_top3,
            best_iou_top3=best_iou_top3,
            max_pop_area=max_pop_area,
            max_density_area=max_density_area,
            min_area_entry=min_area_entry,
            max_area_entry=max_area_entry,
            min_width_entry=min_width_entry,
            max_width_entry=max_width_entry,
            rarest_pref_appearance=rarest_pref_appearance,
            used_coords=used_coords,
            contiguous_runs=contiguous_runs,
        )
    finally:
        lookup.close()


def _heatmap_color_for_ratio(t: float) -> tuple[int, int, int]:
    """Interpolate a clean dark-mode heatmap ramp (steel blue -> cyan -> mint -> gold)."""
    stops = [
        (0.00, (52, 118, 186)),
        (0.42, (48, 206, 214)),
        (0.76, (124, 236, 152)),
        (1.00, (255, 208, 72)),
    ]
    x = max(0.0, min(1.0, t))
    for i in range(len(stops) - 1):
        t0, c0 = stops[i]
        t1, c1 = stops[i + 1]
        if x <= t1:
            u = (x - t0) / max(t1 - t0, 1e-6)
            return (
                int(round(c0[0] + (c1[0] - c0[0]) * u)),
                int(round(c0[1] + (c1[1] - c0[1]) * u)),
                int(round(c0[2] + (c1[2] - c0[2]) * u)),
            )
    return stops[-1][1]


def render_pref_heatmap_image(
    lookup: PostalLookup,
    pref_frame_counts: dict[str, int],
    width: int,
    height: int,
) -> Image.Image:
    """Render a 47-prefecture frequency heatmap of Japan on dark slate background."""
    centroids = lookup.iter_centroids_with_pref()
    max_cnt = max(pref_frame_counts.values(), default=1)
    max_log = math.log1p(max(max_cnt, 1))

    # Rank prefectures 1..47 sorted ascending by frame count for pure-color dilation
    sorted_prefs = sorted(PREF_NAMES.keys(), key=lambda pc: (pref_frame_counts.get(pc, 0), pc))
    rank_by_pref = {pc: idx + 1 for idx, pc in enumerate(sorted_prefs)}
    palette = np.zeros((48, 3), dtype=np.uint8)
    palette[0] = (20, 26, 38)  # Ocean / background
    for pc, rank in rank_by_pref.items():
        cnt = pref_frame_counts.get(pc, 0)
        if cnt <= 0:
            palette[rank] = (52, 62, 82)
        else:
            t = math.log1p(cnt) / max_log
            palette[rank] = _heatmap_color_for_ratio(t)

    rank_grid = np.zeros((height, width), dtype=np.uint8)
    for lon, lat, pcode in centroids:
        if not (
            MINIMAP_LON_MIN <= lon <= MINIMAP_LON_MAX and MINIMAP_LAT_MIN <= lat <= MINIMAP_LAT_MAX
        ):
            continue
        px_m, py_m = project_lonlat_to_minimap(
            lon, lat, width, height, pad=max(8, round(width * 0.04))
        )
        ix = int(round(px_m))
        iy = int(round(py_m))
        if 0 <= ix < width and 0 <= iy < height:
            rk = rank_by_pref.get(pcode, 1)
            if rk > rank_grid[iy, ix]:
                rank_grid[iy, ix] = rk

    k = max(2, round(width / 210.0))
    dilated = cv2.dilate(rank_grid, np.ones((k, k), dtype=np.uint8), iterations=1)
    final_rank = np.where(rank_grid > 0, rank_grid, dilated)
    rgb = palette[final_rank]
    return Image.fromarray(rgb, mode="RGB")


class OutroRenderer:
    """Resolution-independent 5-slide outro animation generator (720p or 4K)."""

    def __init__(
        self,
        stats: OutroStats,
        lookup: PostalLookup,
        width: int = 1280,
        height: int = 720,
        fade_out_sec: float = 1.5,
    ) -> None:
        self.stats = stats
        self.width = width
        self.height = height
        self.fade_out_sec = fade_out_sec
        self.s = height / 720.0
        s = self.s

        self.f_tag = _load_font(max(10, round(13 * s)), bold=True)
        self.f_h1 = _load_font(max(20, round(29 * s)), bold=True)
        self.f_h2 = _load_font(max(15, round(20 * s)), bold=True)
        self.f_kpi = _load_font(max(24, round(38 * s)), bold=True)
        self.f_code = _load_font(max(18, round(26 * s)), bold=True)
        self.f_body = _load_font(max(11, round(15 * s)), bold=False)
        self.f_body_bold = _load_font(max(11, round(15 * s)), bold=True)
        self.f_small = _load_font(max(10, round(13 * s)), bold=False)
        self.f_micro = _load_font(max(9, round(11 * s)), bold=False)

        # Pre-render static visual assets once at target resolution
        # Slide 1 glowing coverage map
        cov_w, cov_h = self._px(464), self._px(486)
        centroids = lookup.iter_centroids()
        if centroids:
            cov_arr = render_japan_minimap_array(centroids, width=cov_w, height=cov_h)
            cov_img = Image.fromarray(cov_arr, mode="RGB")
        else:
            cov_img = Image.new("RGB", (cov_w, cov_h), color=(20, 26, 38))
        cdraw = ImageDraw.Draw(cov_img)
        r_glow = max(1, round(1.8 * s))
        for lon, lat in stats.used_coords:
            if (
                MINIMAP_LON_MIN <= lon <= MINIMAP_LON_MAX
                and MINIMAP_LAT_MIN <= lat <= MINIMAP_LAT_MAX
            ):
                mx, my = project_lonlat_to_minimap(lon, lat, cov_w, cov_h)
                cdraw.ellipse(
                    [mx - r_glow, my - r_glow, mx + r_glow, my + r_glow], fill=(92, 232, 218)
                )
        self._cov_map_img = cov_img

        # Slide 2 47-prefecture heatmap
        self._heatmap_img = render_pref_heatmap_image(
            lookup, stats.pref_frame_counts, width=self._px(498), height=self._px(462)
        )

        # Slide 3 MVP polygon thumbnails
        self._mvp_thumbs: list[Image.Image] = [
            _draw_normalized_polygon_thumb(m.local_geom, width=self._px(344), height=self._px(210))
            for m in stats.mvp_top3
        ]

        # Slide 4 Best IoU polygon + diff thumbnails
        self._best_thumbs: list[tuple[Image.Image, Image.Image]] = [
            (
                b.poly_thumb_img.resize((self._px(166), self._px(124)), Image.Resampling.BILINEAR),
                b.diff_preview_img.resize((self._px(166), self._px(124)), Image.Resampling.NEAREST),
            )
            for b in stats.best_iou_top3
        ]

    def _px(self, v: float) -> int:
        return round(v * self.s)

    def _new_slide(
        self,
        slide_num: int,
        title: str,
        subtitle_en: str,
    ) -> tuple[Image.Image, ImageDraw.ImageDraw]:
        px = self._px
        img = Image.new("RGB", (self.width, self.height), color=(13, 17, 26))
        draw = ImageDraw.Draw(img)

        draw.text(
            (px(40), px(22)),
            "BAD APPLE!! × 郵便番号 / POSTAL CODES  |  STATISTICS OUTRO",
            fill=(128, 162, 206),
            font=self.f_tag,
        )
        draw.text(
            (px(40), px(44)), f"{title}  /  {subtitle_en}", fill=(242, 246, 252), font=self.f_h1
        )

        badge = f"SLIDE {slide_num} / 5"
        bw = draw.textlength(badge, font=self.f_tag)
        draw.rounded_rectangle(
            [self.width - px(40) - int(bw) - px(24), px(24), self.width - px(40), px(52)],
            radius=px(8),
            fill=(24, 32, 48),
            outline=(58, 76, 108),
            width=max(1, px(1)),
        )
        draw.text(
            (self.width - px(40) - int(bw) - px(12), px(31)),
            badge,
            fill=(112, 218, 255),
            font=self.f_tag,
        )
        draw.line(
            [(px(40), px(88)), (self.width - px(40), px(88))],
            fill=(38, 48, 68),
            width=max(1, px(1.5)),
        )

        # Footer
        draw.text(
            (px(40), px(688)),
            "1郵便番号再現モード（等方相似変換のみ・鏡像反転なし）  |  "
            "1 Postal Code / Frame • Similarity Only (No Flip)",
            fill=(108, 124, 152),
            font=self.f_micro,
        )
        credit = (
            "地図: 国土地理院 地理院タイル(加工) • 境界/推計人口: e-Stat(2020国勢調査)・日本郵便"
        )
        cw = draw.textlength(credit, font=self.f_micro)
        draw.text(
            (self.width - px(40) - cw, px(688)),
            credit,
            fill=(108, 124, 152),
            font=self.f_micro,
        )
        return img, draw

    def _render_slide_1(self, local_t: float) -> Image.Image:
        px = self._px
        st = self.stats
        img, draw = self._new_slide(1, "総合リザルト", "Overall Summary")
        prog = _ease_out_cubic(min(1.0, local_t / 1.4))

        kpis = [
            (
                "登場ユニークエリア / Unique Areas",
                f"{round(st.unique_areas * prog):,}",
                f"配置 / Placed {st.placement_frames:,} / {st.total_frames:,} frames",
                (92, 214, 255),
            ),
            (
                "都道府県カバー / Prefectures",
                f"{round(st.pref_count * prog)} / 47",
                "全国47都道府県 完全制覇 / All 47 Covered!"
                if st.pref_count == 47
                else f"{st.pref_count} / 47 Covered",
                (116, 232, 168),
            ),
            (
                "登場推計人口 / Unique Est. Pop.",
                f"{round(st.unique_total_pop * prog):,}",
                f"延べ人口 / Frame-Sum {st.frame_total_pop:,.0f}",
                (134, 238, 198),
            ),
            (
                "平均シルエット一致度 / Mean IoU",
                f"{st.mean_iou * 100 * prog:.1f}%",
                f"中央値 / Median IoU {st.median_iou * 100:.1f}% (15fps)",
                (255, 208, 92),
            ),
            (
                "常住人口0人 / Zero-Pop Areas",
                f"{round(st.zero_pop_unique_count * prog):,} 件",
                "2020年国勢調査 / 2020 Census (0 Pop.)",
                (255, 146, 132),
            ),
            (
                "複数パーツ(飛び地等) / Multi-Part",
                f"{round(st.enclave_unique_count * prog):,} 件",
                f"延べ {st.enclave_frame_count:,} frames (Islands / Enclaves)",
                (196, 166, 255),
            ),
        ]

        card_w, card_h, gap = px(330), px(172), px(20)
        for idx, (label, val_str, sub_str, col) in enumerate(kpis):
            r, c = divmod(idx, 2)
            x0 = px(40) + c * (card_w + gap)
            y0 = px(108) + r * (card_h + gap)
            draw.rounded_rectangle(
                [x0, y0, x0 + card_w, y0 + card_h],
                radius=px(12),
                fill=(21, 27, 40),
                outline=(46, 60, 86),
                width=max(1, px(1)),
            )
            draw.text((x0 + px(20), y0 + px(18)), label, fill=(154, 170, 196), font=self.f_small)
            draw.text((x0 + px(20), y0 + px(54)), val_str, fill=col, font=self.f_kpi)
            draw.text((x0 + px(20), y0 + px(124)), sub_str, fill=(184, 198, 220), font=self.f_small)

        # Right panel: Japan coverage map
        mx0, my0 = px(744), px(108)
        mw, mh = px(496), px(556)
        draw.rounded_rectangle(
            [mx0, my0, mx0 + mw, my0 + mh],
            radius=px(12),
            fill=(21, 27, 40),
            outline=(46, 60, 86),
            width=max(1, px(1)),
        )
        draw.text(
            (mx0 + px(18), my0 + px(16)),
            f"登場エリア分布マップ / Coverage ({st.unique_areas:,} areas)",
            fill=(164, 182, 208),
            font=self.f_body_bold,
        )
        img.paste(self._cov_map_img, (mx0 + px(16), my0 + px(52)))
        draw.rectangle(
            [
                mx0 + px(16),
                my0 + px(52),
                mx0 + px(16) + self._cov_map_img.width,
                my0 + px(52) + self._cov_map_img.height,
            ],
            outline=(48, 62, 86),
            width=max(1, px(1)),
        )
        return img

    def _render_slide_2(self, local_t: float) -> Image.Image:
        px = self._px
        st = self.stats
        img, draw = self._new_slide(2, "47都道府県 出現回数ヒートマップ", "Prefecture Heatmap")
        prog = _ease_out_cubic(min(1.0, local_t / 1.5))

        # Left heatmap card
        hx0, hy0, hw, hh = px(40), px(108), px(530), px(556)
        draw.rounded_rectangle(
            [hx0, hy0, hx0 + hw, hy0 + hh],
            radius=px(12),
            fill=(21, 27, 40),
            outline=(46, 60, 86),
            width=max(1, px(1)),
        )
        draw.text(
            (hx0 + px(18), hy0 + px(14)),
            "都道府県別 登場フレーム数 / Frames by Pref (Log)",
            fill=(164, 182, 208),
            font=self.f_body_bold,
        )
        img.paste(self._heatmap_img, (hx0 + px(16), hy0 + px(48)))
        draw.rectangle(
            [
                hx0 + px(16),
                hy0 + px(48),
                hx0 + px(16) + self._heatmap_img.width,
                hy0 + px(48) + self._heatmap_img.height,
            ],
            outline=(48, 62, 86),
            width=max(1, px(1)),
        )

        # Gradient colorbar legend at bottom of heatmap card
        bar_x0, bar_x1 = hx0 + px(84), hx0 + hw - px(88)
        bar_y0, bar_y1 = hy0 + px(522), hy0 + px(536)
        steps = max(20, bar_x1 - bar_x0)
        for i in range(steps):
            u = i / max(steps - 1, 1)
            col = _heatmap_color_for_ratio(u)
            x = bar_x0 + i
            draw.line([(x, bar_y0), (x, bar_y1)], fill=col, width=1)
        min_c = st.bottom_prefs[0][2] if st.bottom_prefs else 0
        max_c = st.top_prefs[0][2] if st.top_prefs else 1
        draw.text(
            (hx0 + px(18), bar_y0 - px(2)), f"Low {min_c}f", fill=(140, 178, 224), font=self.f_small
        )
        max_lbl = f"High {max_c}f"
        draw.text(
            (bar_x1 + px(10), bar_y0 - px(2)), max_lbl, fill=(255, 212, 92), font=self.f_small
        )

        # Right Top 5 card
        rx0, rw = px(592), px(648)
        draw.rounded_rectangle(
            [rx0, px(108), rx0 + rw, px(406)],
            radius=px(12),
            fill=(21, 27, 40),
            outline=(46, 60, 86),
            width=max(1, px(1)),
        )
        draw.text(
            (rx0 + px(22), px(124)),
            "最多登場 都道府県 TOP 5 / Most Featured",
            fill=(255, 212, 92),
            font=self.f_h2,
        )
        max_top = max([p[2] for p in st.top_prefs] + [1])
        for idx, (pc, pname, fcnt, ucnt) in enumerate(st.top_prefs):
            ry = px(168) + idx * px(45)
            en = PREF_NAMES_EN.get(pc, pc)
            draw.text(
                (rx0 + px(22), ry),
                f"{idx + 1}. {pname}",
                fill=(240, 246, 252),
                font=self.f_body_bold,
            )
            draw.text((rx0 + px(122), ry + px(2)), en, fill=(140, 162, 192), font=self.f_small)
            bx0, bw_max = rx0 + px(224), px(220)
            draw.rounded_rectangle(
                [bx0, ry + px(4), bx0 + bw_max, ry + px(18)], radius=px(5), fill=(32, 42, 60)
            )
            fill_w = max(px(6), int(bw_max * (fcnt / max_top) * prog))
            col = _heatmap_color_for_ratio(math.log1p(fcnt) / math.log1p(max_top))
            draw.rounded_rectangle(
                [bx0, ry + px(4), bx0 + fill_w, ry + px(18)], radius=px(5), fill=col
            )
            stat_txt = f"{fcnt}f ({fcnt / st.out_fps:.1f}s • {ucnt} areas)"
            draw.text(
                (bx0 + bw_max + px(12), ry + px(1)),
                stat_txt,
                fill=(214, 226, 242),
                font=self.f_small,
            )

        # Right Bottom 5 / Rarest card
        draw.rounded_rectangle(
            [rx0, px(424), rx0 + rw, px(664)],
            radius=px(12),
            fill=(21, 27, 40),
            outline=(46, 60, 86),
            width=max(1, px(1)),
        )
        draw.text(
            (rx0 + px(22), px(440)),
            "最少レア県 TOP 5 / Rarest Prefectures",
            fill=(112, 214, 255),
            font=self.f_h2,
        )
        for idx, (pc, pname, fcnt, ucnt) in enumerate(st.bottom_prefs):
            ry = px(482) + idx * px(34)
            rank_num = 47 - idx
            en = PREF_NAMES_EN.get(pc, pc)
            col = (255, 162, 132) if idx == 0 else (216, 226, 242)
            draw.text(
                (rx0 + px(22), ry),
                f"#{rank_num} {pname} ({en})",
                fill=col,
                font=self.f_body_bold if idx == 0 else self.f_body,
            )
            val_txt = f"{fcnt}f ({fcnt / st.out_fps:.2f}s • {ucnt} areas)"
            if idx == 0 and st.rarest_pref_appearance is not None:
                _, r_info, _, r_sec = st.rarest_pref_appearance
                val_txt += f"  @ {format_mmss(r_sec)} {r_info.ward_name}"
            vw = draw.textlength(val_txt, font=self.f_small)
            draw.text((rx0 + rw - px(22) - vw, ry + px(2)), val_txt, fill=col, font=self.f_small)

        return img

    def _render_slide_3(self, local_t: float) -> Image.Image:
        px = self._px
        st = self.stats
        img, draw = self._new_slide(3, "MVP郵便番号 TOP 3", "Most Used Postal Areas")
        prog = _ease_out_cubic(min(1.0, local_t / 1.3))

        medal_cols = [
            ((255, 208, 72), (68, 52, 18)),
            ((196, 214, 232), (40, 48, 64)),
            ((232, 152, 92), (64, 40, 22)),
        ]
        max_cnt = max([m.frame_count for m in st.mvp_top3] + [1])

        for i, mvp in enumerate(st.mvp_top3[:3]):
            x0 = px(40) + i * px(408)
            y0, cw, ch = px(108), px(384), px(556)
            fg_m, bg_m = medal_cols[i]
            draw.rounded_rectangle(
                [x0, y0, x0 + cw, y0 + ch],
                radius=px(12),
                fill=(21, 27, 40),
                outline=(52, 66, 94),
                width=max(1, px(1)),
            )

            # Medal badge + frame count
            draw.rounded_rectangle(
                [x0 + px(20), y0 + px(18), x0 + px(116), y0 + px(48)],
                radius=px(8),
                fill=bg_m,
                outline=fg_m,
                width=max(1, px(1.5)),
            )
            draw.text((x0 + px(34), y0 + px(24)), f"MVP #{i + 1}", fill=fg_m, font=self.f_body_bold)
            cnt_txt = f"{mvp.frame_count}f ({mvp.duration_sec:.1f}s)"
            cw_t = draw.textlength(cnt_txt, font=self.f_h2)
            draw.text(
                (x0 + cw - px(20) - cw_t, y0 + px(21)),
                cnt_txt,
                fill=(132, 238, 184),
                font=self.f_h2,
            )

            # Vector polygon thumbnail
            thumb = self._mvp_thumbs[i]
            tx0, ty0 = x0 + px(20), y0 + px(64)
            img.paste(thumb, (tx0, ty0))
            draw.rectangle(
                [tx0, ty0, tx0 + thumb.width, ty0 + thumb.height],
                outline=(48, 62, 88),
                width=max(1, px(1)),
            )

            # Postcode + address
            info = mvp.info
            draw.text(
                (x0 + px(20), y0 + px(290)),
                f"〒{info.postal_code_fmt}",
                fill=(92, 214, 255),
                font=self.f_code,
            )
            draw.text(
                (x0 + px(20), y0 + px(330)),
                _truncate_text(draw, info.short_address, self.f_h2, cw - px(40)),
                fill=(242, 246, 252),
                font=self.f_h2,
            )
            draw.text(
                (x0 + px(20), y0 + px(360)),
                _truncate_text(
                    draw, f"{info.display_town}  ({info.pref_name_en})", self.f_body, cw - px(40)
                ),
                fill=(176, 192, 218),
                font=self.f_body,
            )

            # Animated usage bar
            by0 = y0 + px(402)
            bw_max = cw - px(40)
            draw.rounded_rectangle(
                [x0 + px(20), by0, x0 + px(20) + bw_max, by0 + px(12)],
                radius=px(5),
                fill=(34, 44, 62),
            )
            fill_w = max(px(8), int(bw_max * (mvp.frame_count / max_cnt) * prog))
            draw.rounded_rectangle(
                [x0 + px(20), by0, x0 + px(20) + fill_w, by0 + px(12)], radius=px(5), fill=fg_m
            )

            # Metadata grid
            draw.line(
                [(x0 + px(20), y0 + px(434)), (x0 + cw - px(20), y0 + px(434))],
                fill=(40, 52, 74),
                width=max(1, px(1)),
            )
            pop_s = f"{info.population_est:,.0f} 人" if info.population_est is not None else "—"
            draw.text(
                (x0 + px(20), y0 + px(452)),
                "推計人口 / Est. Pop.",
                fill=(138, 154, 180),
                font=self.f_small,
            )
            draw.text(
                (x0 + px(20), y0 + px(470)), pop_s, fill=(132, 238, 184), font=self.f_body_bold
            )

            draw.text(
                (x0 + px(200), y0 + px(452)), "面積 / Area", fill=(138, 154, 180), font=self.f_small
            )
            draw.text(
                (x0 + px(200), y0 + px(470)),
                format_area_jp(info.area_m2),
                fill=(220, 230, 246),
                font=self.f_body_bold,
            )

            peak_txt = (
                f"代表シーン / Peak: @ {format_mmss_precise(mvp.rep_pts_sec)} "
                f"(f.{mvp.rep_frame_idx})"
            )
            draw.text(
                (x0 + px(20), y0 + px(506)),
                peak_txt,
                fill=(154, 174, 204),
                font=self.f_small,
            )

        return img

    def _render_slide_4(self, local_t: float) -> Image.Image:
        px = self._px
        st = self.stats
        img, draw = self._new_slide(4, "神一致 IoU ランキング TOP 3", "Best Silhouette Matches")
        prog = _ease_out_cubic(min(1.0, local_t / 1.2))

        for i, item in enumerate(st.best_iou_top3[:3]):
            x0 = px(40) + i * px(408)
            y0, cw, ch = px(108), px(384), px(556)
            draw.rounded_rectangle(
                [x0, y0, x0 + cw, y0 + ch],
                radius=px(12),
                fill=(21, 27, 40),
                outline=(52, 66, 94),
                width=max(1, px(1)),
            )

            # Rank + timestamp + IoU
            draw.text(
                (x0 + px(20), y0 + px(18)),
                f"BEST #{i + 1}",
                fill=(92, 214, 255),
                font=self.f_body_bold,
            )
            ts_txt = f"@ {format_mmss_precise(item.pts_sec)} (f.{item.frame_idx})"
            tw = draw.textlength(ts_txt, font=self.f_small)
            draw.text(
                (x0 + cw - px(20) - tw, y0 + px(20)),
                ts_txt,
                fill=(166, 182, 208),
                font=self.f_small,
            )

            draw.text(
                (x0 + px(20), y0 + px(46)),
                f"IoU {item.iou * 100 * prog:.1f}%",
                fill=(116, 232, 168),
                font=self.f_kpi,
            )

            # Side-by-side polygon silhouette & diff preview
            poly_thumb, diff_thumb = self._best_thumbs[i]
            px0, py0 = x0 + px(20), y0 + px(112)
            dx0 = px0 + poly_thumb.width + px(12)
            draw.text(
                (px0, py0 - px(16)),
                "郵便番号再現 / Postal Area",
                fill=(150, 166, 192),
                font=self.f_micro,
            )
            draw.text((dx0, py0 - px(16)), "差分 / Diff", fill=(150, 166, 192), font=self.f_micro)
            img.paste(poly_thumb, (px0, py0))
            img.paste(diff_thumb, (dx0, py0))
            draw.rectangle(
                [px0, py0, px0 + poly_thumb.width, py0 + poly_thumb.height],
                outline=(54, 68, 94),
                width=max(1, px(1)),
            )
            draw.rectangle(
                [dx0, py0, dx0 + diff_thumb.width, py0 + diff_thumb.height],
                outline=(54, 68, 94),
                width=max(1, px(1)),
            )

            ly = py0 + diff_thumb.height + px(8)
            sq = max(5, px(7))
            legend_items = [
                ((92, 230, 160), "一致 Match"),
                ((239, 83, 102), "不足 Miss"),
                ((77, 166, 255), "超過 Over"),
            ]
            for l_idx, (col, lbl) in enumerate(legend_items):
                lx = px0 + l_idx * px(114)
                draw.rectangle([lx, ly + px(2), lx + sq, ly + px(2) + sq], fill=col)
                draw.text((lx + sq + px(4), ly), lbl, fill=(168, 184, 210), font=self.f_micro)

            info = item.info
            draw.text(
                (x0 + px(20), y0 + px(276)),
                f"〒{info.postal_code_fmt}",
                fill=(92, 214, 255),
                font=self.f_code,
            )
            draw.text(
                (x0 + px(20), y0 + px(316)),
                _truncate_text(draw, info.short_address, self.f_h2, cw - px(40)),
                fill=(242, 246, 252),
                font=self.f_h2,
            )
            draw.text(
                (x0 + px(20), y0 + px(346)),
                _truncate_text(
                    draw, f"{info.display_town}  ({info.pref_name_en})", self.f_body, cw - px(40)
                ),
                fill=(176, 192, 218),
                font=self.f_body,
            )

            draw.line(
                [(x0 + px(20), y0 + px(394)), (x0 + cw - px(20), y0 + px(394))],
                fill=(40, 52, 74),
                width=max(1, px(1)),
            )
            pop_s = f"{info.population_est:,.0f} 人" if info.population_est is not None else "—"
            draw.text(
                (x0 + px(20), y0 + px(416)),
                "推計人口 / Est. Pop.",
                fill=(138, 154, 180),
                font=self.f_small,
            )
            draw.text(
                (x0 + px(20), y0 + px(436)), pop_s, fill=(132, 238, 184), font=self.f_body_bold
            )

            draw.text(
                (x0 + px(200), y0 + px(416)), "面積 / Area", fill=(138, 154, 180), font=self.f_small
            )
            draw.text(
                (x0 + px(200), y0 + px(436)),
                format_area_jp(info.area_m2),
                fill=(220, 230, 246),
                font=self.f_body_bold,
            )

            fg_s = "白 (White)" if item.fg_color >= 128 else "黒 (Black)"
            draw.text(
                (x0 + px(20), y0 + px(488)),
                f"前景 / FG: {fg_s}  •  Complex Silhouette",
                fill=(142, 160, 188),
                font=self.f_small,
            )

        return img

    def _render_slide_5(self, local_t: float) -> Image.Image:
        px = self._px
        st = self.stats
        img, draw = self._new_slide(5, "人口・スケール・飛び地の極限", "Extremes")

        cards: list[tuple[str, str, str, str, str, tuple[int, int, int]]] = []

        # 1. Population
        max_p_str = "—"
        max_p_sub = ""
        if st.max_pop_area is not None:
            mp_i, mp_f, mp_s = st.max_pop_area
            max_p_str = f"最多 / Max {mp_i.population_est:,.0f}"
            max_p_sub = f"〒{mp_i.postal_code_fmt} {mp_i.display_address} (@ {format_mmss(mp_s)})"
        z_str = f"常住人口0人 / Zero-Pop: {st.zero_pop_unique_count} areas"
        z_sub = ""
        if st.zero_pop_example is not None:
            zi, zf, zs = st.zero_pop_example
            z_sub = f"e.g. 〒{zi.postal_code_fmt} {zi.display_address} (@ {format_mmss(zs)})"
        cards.append(
            (
                "推計人口の極限 / Est. Population",
                max_p_str,
                max_p_sub,
                z_str,
                z_sub,
                (132, 238, 184),
            )
        )

        # 2. Area ratio
        min_a_str, min_a_sub, max_a_str, max_a_sub = "—", "", "—", ""
        title_area = "面積の極限 / Area"
        if st.min_area_entry is not None and st.max_area_entry is not None:
            mi, mf, ms = st.min_area_entry
            ma, maf, mas = st.max_area_entry
            ratio = ma.area_m2 / max(mi.area_m2, 1.0)
            title_area = f"面積の極限 / Area ({format_ratio_jp(ratio)})"
            dens_s = (
                f"密度/Dens {mi.population_density_km2:,.0f}/km²"
                if mi.population_density_km2
                else ""
            )
            min_a_str = f"最小 / Min {format_area_jp(mi.area_m2)}"
            min_a_sub = f"〒{mi.postal_code_fmt} {mi.display_address} {dens_s}"
            max_a_str = f"最大 / Max {format_area_jp(ma.area_m2)}"
            max_a_sub = f"〒{ma.postal_code_fmt} {ma.display_address}"
        cards.append((title_area, min_a_str, min_a_sub, max_a_str, max_a_sub, (92, 214, 255)))

        # 3. Frame Width Zoom
        min_w_str, min_w_sub, max_w_str, max_w_sub = "—", "", "—", ""
        title_w = "実寸ズーム幅 / Frame Width"
        if st.min_width_entry is not None and st.max_width_entry is not None:
            wi, w_min, wf, ws = st.min_width_entry
            wai, w_max, waf, was = st.max_width_entry
            w_ratio = w_max / max(w_min, 0.1)
            title_w = f"実寸ズーム幅 / Zoom Span ({w_ratio:,.0f}×)"
            min_w_str = f"最接近 / Zoom In {format_distance_m(w_min)}"
            min_w_sub = f"〒{wi.postal_code_fmt} {wi.display_address} (@ {format_mmss(ws)})"
            max_w_str = f"最広域 / Zoom Out {format_distance_m(w_max)}"
            max_w_sub = f"〒{wai.postal_code_fmt} {wai.display_address} (@ {format_mmss(was)})"
        cards.append((title_w, min_w_str, min_w_sub, max_w_str, max_w_sub, (255, 208, 92)))

        # 4. Multi-part Enclaves
        enc_str = f"複数パーツ / Multi-Part: {st.enclave_unique_count}"
        enc_sub = f"{st.enclave_frame_count:,} / {st.placement_frames:,} frames"
        mp_str, mp_sub = "最多 / Max Parts —", ""
        if st.max_parts_area is not None:
            epi, nparts, epf, eps = st.max_parts_area
            mp_str = f"最多 / Max {nparts} Parts"
            mp_sub = f"〒{epi.postal_code_fmt} {epi.display_address} (@ {format_mmss(eps)})"
        cards.append(
            (
                "複数パーツ(飛び地等) / Multi-Part Areas",
                enc_str,
                enc_sub,
                mp_str,
                mp_sub,
                (196, 166, 255),
            )
        )

        cw, ch, gap_x, gap_y = px(588), px(230), px(24), px(20)
        for idx, (title, h1, s1, h2, s2, accent) in enumerate(cards):
            r, c = divmod(idx, 2)
            x0 = px(40) + c * (cw + gap_x)
            y0 = px(108) + r * (ch + gap_y)
            draw.rounded_rectangle(
                [x0, y0, x0 + cw, y0 + ch],
                radius=px(12),
                fill=(21, 27, 40),
                outline=(48, 62, 88),
                width=max(1, px(1)),
            )
            draw.text((x0 + px(22), y0 + px(18)), title, fill=accent, font=self.f_h2)
            draw.text((x0 + px(22), y0 + px(58)), h1, fill=(242, 246, 252), font=self.f_code)
            draw.text(
                (x0 + px(22), y0 + px(96)),
                _truncate_text(draw, s1, self.f_body, cw - px(44)),
                fill=(176, 192, 218),
                font=self.f_body,
            )
            draw.line(
                [(x0 + px(22), y0 + px(130)), (x0 + cw - px(22), y0 + px(130))],
                fill=(40, 52, 74),
                width=max(1, px(1)),
            )
            draw.text((x0 + px(22), y0 + px(142)), h2, fill=(230, 238, 250), font=self.f_code)
            draw.text(
                (x0 + px(22), y0 + px(182)),
                _truncate_text(draw, s2, self.f_body, cw - px(44)),
                fill=(176, 192, 218),
                font=self.f_body,
            )

        # Thanks strip (distribution links live only in video descriptions)
        draw.rounded_rectangle(
            [px(40), px(602), self.width - px(40), px(664)],
            radius=px(10),
            fill=(20, 26, 38),
            outline=(46, 60, 86),
            width=max(1, px(1)),
        )
        thanks = (
            "ご視聴ありがとうございました！  あなたの地元は登場しましたか？  |  "
            "Thanks for watching!"
        )
        draw.text((px(62), px(621)), thanks, fill=(224, 236, 252), font=self.f_body_bold)
        return img

    def _render_slide(self, slide_idx: int, local_t: float) -> np.ndarray:
        if slide_idx == 0:
            pil = self._render_slide_1(local_t)
        elif slide_idx == 1:
            pil = self._render_slide_2(local_t)
        elif slide_idx == 2:
            pil = self._render_slide_3(local_t)
        elif slide_idx == 3:
            pil = self._render_slide_4(local_t)
        else:
            pil = self._render_slide_5(local_t)
        rgb = np.asarray(pil, dtype=np.uint8)
        return rgb[:, :, ::-1].copy()

    def iter_frames(self, lead_in_bgr: np.ndarray | None = None) -> Iterator[np.ndarray]:
        """Yield all outro frames (BGR uint8) with crossfades and ending fade to black."""
        fps = self.stats.out_fps
        total_frames = round(TOTAL_OUTRO_DURATION_SEC * fps)
        cf_frames = max(1, round(CROSSFADE_SEC * fps))
        fade_out_frames = max(1, round(self.fade_out_sec * fps))

        # Compute cumulative slide boundaries in seconds
        bounds: list[tuple[float, float]] = []
        acc = 0.0
        for dur in SLIDE_DURATIONS_SEC:
            bounds.append((acc, acc + dur))
            acc += dur

        lead_resized: np.ndarray | None = None
        if lead_in_bgr is not None:
            if lead_in_bgr.shape[:2] != (self.height, self.width):
                lead_resized = cv2.resize(
                    lead_in_bgr, (self.width, self.height), interpolation=cv2.INTER_AREA
                )
            else:
                lead_resized = lead_in_bgr

        for f in range(total_frames):
            t_sec = f / fps
            slide_idx = len(SLIDE_DURATIONS_SEC) - 1
            for idx, (_s0, s1) in enumerate(bounds):
                if t_sec < s1:
                    slide_idx = idx
                    break

            s0, s1 = bounds[slide_idx]
            local_t = t_sec - s0
            cur_bgr = self._render_slide(slide_idx, local_t)

            # Smooth lead-in crossfade from last main frame into Slide 1
            if slide_idx == 0 and f < cf_frames and lead_resized is not None:
                alpha = (f + 1) / float(cf_frames)
                cur_bgr = cv2.addWeighted(lead_resized, 1.0 - alpha, cur_bgr, alpha, 0.0)
            elif slide_idx > 0 and local_t < CROSSFADE_SEC:
                prev_idx = slide_idx - 1
                prev_local_t = t_sec - bounds[prev_idx][0]
                prev_bgr = self._render_slide(prev_idx, prev_local_t)
                alpha = max(0.0, min(1.0, local_t / CROSSFADE_SEC))
                cur_bgr = cv2.addWeighted(prev_bgr, 1.0 - alpha, cur_bgr, alpha, 0.0)

            # Final fade to black
            rem_frames = total_frames - 1 - f
            if rem_frames < fade_out_frames:
                gain = max(0.0, rem_frames / float(fade_out_frames))
                cur_bgr = np.clip(cur_bgr.astype(np.float32) * gain, 0, 255).astype(np.uint8)

            yield cur_bgr


def export_youtube_description_and_timestamps(
    stats: OutroStats,
    out_dir: Path,
    total_video_duration_sec: float | None = None,
) -> tuple[Path, Path, Path]:
    """Write youtube_description.txt (<=5000 chars), postal_timestamps.csv, and by-pref Markdown."""
    out_dir.mkdir(parents=True, exist_ok=True)
    desc_path = out_dir / "youtube_description.txt"
    csv_path = out_dir / "postal_timestamps.csv"
    md_path = out_dir / "postal_timestamps_by_pref.md"

    # 1. CSV: chronological contiguous runs
    with csv_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "start_mmss",
                "start_sec",
                "end_sec",
                "duration_sec",
                "frame_idx",
                "postal_code",
                "pref_name",
                "full_address",
                "population_est",
                "area_m2",
                "iou",
                "num_parts",
                "google_maps_url",
            ]
        )
        for r in stats.contiguous_runs:
            pop_val = f"{r.info.population_est:.0f}" if r.info.population_est is not None else ""
            writer.writerow(
                [
                    format_mmss(r.start_sec),
                    f"{r.start_sec:.2f}",
                    f"{r.end_sec:.2f}",
                    f"{r.duration_sec:.2f}",
                    r.start_frame,
                    r.info.postal_code_fmt,
                    r.info.pref_name,
                    r.info.display_address,
                    pop_val,
                    f"{r.info.area_m2:.1f}",
                    f"{r.best_iou:.4f}",
                    r.num_parts,
                    r.info.google_maps_url,
                ]
            )

    # 2. Markdown grouped by 47 prefectures
    by_pref: dict[str, dict[int, list[TimestampRun]]] = defaultdict(lambda: defaultdict(list))
    for r in stats.contiguous_runs:
        by_pref[r.info.pref_code][r.area_id].append(r)

    md_lines = [
        "# Bad Apple!! × 全国郵便番号 登場タイムスタンプ一覧（都道府県別）",
        "",
        f"- 対象フレームレート: {stats.out_fps:g} fps / "
        f"本編尺: {format_mmss(stats.main_duration_sec)} / "
        f"総登場エリア: {stats.unique_areas:,} エリア / 都道府県: {stats.pref_count}/47",
        "- 自分の地元（〒郵便番号・市区町村名・町名）を `Ctrl+F` で検索して、"
        "該当 `M:SS` にジャンプできます。",
        "",
    ]
    for pcode, pname in PREF_NAMES.items():
        area_runs_map = by_pref.get(pcode, {})
        fcnt = stats.pref_frame_counts.get(pcode, 0)
        ucnt = stats.pref_unique_counts.get(pcode, 0)
        en_name = PREF_NAMES_EN.get(pcode, pcode)
        md_lines.append(f"## {pcode} {pname} ({en_name}) — {ucnt}エリア / {fcnt}フレーム")
        if not area_runs_map:
            md_lines.append("- （登場なし）")
            md_lines.append("")
            continue
        sorted_areas = sorted(
            area_runs_map.values(),
            key=lambda runs: (runs[0].info.postal_code, runs[0].area_id),
        )
        for runs in sorted_areas:
            info = runs[0].info
            pop_s = f"{info.population_est:,.0f}人" if info.population_est is not None else "—"
            ts_list = ", ".join(dict.fromkeys(format_mmss(r.start_sec) for r in runs))
            md_lines.append(
                f"- `〒{info.postal_code_fmt}` **{info.display_address}** "
                f"（推計人口 {pop_s} / {format_area_jp(info.area_m2)}）: {ts_list}"
            )
        md_lines.append("")
    md_path.write_text("\n".join(md_lines), encoding="utf-8")

    # 3. YouTube Description (< 5,000 characters)
    outro_start = stats.main_duration_sec
    total_dur = total_video_duration_sec or (outro_start + TOTAL_OUTRO_DURATION_SEC)
    s1_t = outro_start
    s2_t = outro_start + SLIDE_DURATIONS_SEC[0]
    s3_t = s2_t + SLIDE_DURATIONS_SEC[1]
    s4_t = s3_t + SLIDE_DURATIONS_SEC[2]
    s5_t = s4_t + SLIDE_DURATIONS_SEC[3]

    highlights: list[tuple[float, str]] = []
    for idx, m in enumerate(stats.mvp_top3, start=1):
        pop_val = m.info.population_est or 0
        highlights.append(
            (
                m.rep_pts_sec,
                f"MVP #{idx}: 〒{m.info.postal_code_fmt} {m.info.display_address}"
                f"（計{m.frame_count}f・推計人口{pop_val:,.0f}人）",
            )
        )
    for idx, b in enumerate(stats.best_iou_top3, start=1):
        highlights.append(
            (
                b.pts_sec,
                f"神一致 #{idx} (IoU {b.iou * 100:.1f}%): "
                f"〒{b.info.postal_code_fmt} {b.info.display_address}",
            )
        )
    if stats.zero_pop_example is not None:
        zi, _, zs = stats.zero_pop_example
        highlights.append((zs, f"常住人口0人例(推計): 〒{zi.postal_code_fmt} {zi.display_address}"))
    if stats.min_width_entry is not None:
        wi, wm, _, ws = stats.min_width_entry
        highlights.append(
            (
                ws,
                f"最接近ズーム({format_distance_m(wm)}): "
                f"〒{wi.postal_code_fmt} {wi.display_address}",
            )
        )
    if stats.max_width_entry is not None:
        wai, wam, _, was = stats.max_width_entry
        highlights.append(
            (
                was,
                f"最広域ズーム({format_distance_m(wam)}): "
                f"〒{wai.postal_code_fmt} {wai.display_address}",
            )
        )
    if stats.rarest_pref_appearance is not None:
        r_name, r_info, _, r_sec = stats.rarest_pref_appearance
        highlights.append(
            (r_sec, f"最少レア県({r_name}): 〒{r_info.postal_code_fmt} {r_info.display_address}")
        )
    if stats.max_parts_area is not None:
        epi, nparts, _, eps = stats.max_parts_area
        highlights.append(
            (eps, f"最多複数パーツ({nparts}パーツ): 〒{epi.postal_code_fmt} {epi.display_address}")
        )

    # Deduplicate same second & sort (omit 0:00 so YouTube chapters stay separate)
    seen_ts: set[str] = set()
    highlight_lines: list[str] = []
    for sec, label in sorted(highlights, key=lambda item: item[0]):
        mmss = format_mmss(sec)
        if mmss in seen_ts:
            continue
        seen_ts.add(mmss)
        highlight_lines.append(f"{mmss} {label}")

    chapter_lines = [
        "0:00 本編スタート / Main Feature (1 Postal Code / Frame)",
        f"{format_mmss(s1_t)} 統計アウトロ ① 総合リザルト / Overall Summary",
        f"{format_mmss(s2_t)} 統計アウトロ ② 47都道府県ヒートマップ / Prefecture Heatmap",
        f"{format_mmss(s3_t)} 統計アウトロ ③ MVP郵便番号 TOP3 / Most Used",
        f"{format_mmss(s4_t)} 統計アウトロ ④ 神一致 IoU TOP3 / Best Matches",
        f"{format_mmss(s5_t)} 統計アウトロ ⑤ 推計人口・スケール・複数パーツ極限 / Extremes "
        f"({format_mmss(total_dur)} 終)",
    ]

    top_pref_str = f"{stats.top_prefs[0][1]} {stats.top_prefs[0][2]}f" if stats.top_prefs else "—"
    bot_pref_str = (
        f"{stats.bottom_prefs[0][1]} {stats.bottom_prefs[0][2]}f" if stats.bottom_prefs else "—"
    )
    blank_frames = max(0, stats.total_frames - stats.placement_frames)

    desc_parts = [
        "日本全国108,732件の郵便番号エリア（推計境界）から、1フレームにつき1エリアだけを使って "
        "Bad Apple!! を再現しました。あなたの地元も出ているかも？",
        "Bad Apple!! recreated using 1 real Japanese postal code area per frame from 108,732 "
        "nationwide areas (no mirroring, isotropic similarity transform only).",
        "",
        "■ 自分の地元・郵便番号を探す / Find Your Postal Code",
        f"全 {len(stats.contiguous_runs):,} 回の出現タイムスタンプ一覧"
        "（同一エリアの連続登場を1回とカウント／都道府県別索引・CSV）: [配布URLをここに記入]",
        "「○:○○に自分の地元出た！」などコメントでぜひ教えてください！",
        "",
        "■ ルール・こだわり / Rules & Highlights",
        "・1フレーム＝1郵便番号エリアのみ（複数合成なし・鏡像反転なし）",
        "・4K / 15fps（点滅軽減＆地名が目で追えるテンポ）",
        "・背景・前景に国土地理院の空中写真（シームレス）を極薄合成し、実在の地形・街並みを可視化",
        "・左下に地図アプリ風の動的スケールバー（画面幅 43m〜92km まで自動伸縮）",
        "・右HUDに2020年国勢調査ベースの推計常住人口・人口密度・元フレーム差分・"
        "日本地図軌跡をリアルタイム表示",
        "",
        "■ チャプター / Chapters",
        *chapter_lines,
        "",
        "■ 見どころタイムスタンプ / Highlights",
        *highlight_lines,
        "",
        "■ 全体統計 / Statistics",
        f"・登場ユニークエリア: {stats.unique_areas:,} エリア"
        f"（配置 {stats.placement_frames:,} / {stats.total_frames:,} フレーム"
        f" ※全黒・全白の単色 {blank_frames} フレーム除く）",
        f"・都道府県カバー: {stats.pref_count}/47 都道府県コンプリート"
        f"（最多: {top_pref_str} / 最少: {bot_pref_str}）",
        f"・登場ユニーク推計人口合計: {stats.unique_total_pop:,.0f} 人"
        f"（延べ {stats.frame_total_pop:,.0f} 人 / "
        f"常住人口0人エリア {stats.zero_pop_unique_count} 件）",
        f"・平均 IoU: {stats.mean_iou * 100:.1f}%（中央値 {stats.median_iou * 100:.1f}%）",
        "",
        "■ インスパイア元・先駆者作品 / Inspired By (Pioneers)",
        "・ふかしぎれんだらー◇可視化と情報処理の実験",
        "  Bad Apple!! but every frame is a real place on Earth (Satellite Imagery)",
        "  https://www.youtube.com/watch?v=nw02Enk8o1I",
        "  Bad Apple!! but every frame is a real shadow on the Moon (Kaguya / SELENE)",
        "  https://www.youtube.com/watch?v=oe94IDXho9g",
        "・冷めた茶 (@sametacha)",
        "  Bad Apple!! but every frame is real-world United States terrain (Aerial photography)",
        "  https://www.youtube.com/@sametacha",
        "・Casually Overcomplicated",
        "  Bad Apple but drawn using countries.",
        "  https://www.youtube.com/watch?v=UmF3dMnmPAg",
        "・Comrade Sovia",
        "  Bad Apple!! but it's USSR Maps",
        "  https://www.youtube.com/watch?v=Ij2zp9CB9S0",
        "",
        "■ 出典・クレジット / Credits",
        "・原曲: ZUN「Bad Apple!!」（東方幻想郷）",
        "・編曲 / Vo: Alstroemeria Records（Masayoshi Minoshima）feat. nomico",
        "・本家影絵PV: あにら（sm8628149）",
        "・地図タイル: 出典：国土地理院 地理院タイル（全国最新写真（シームレス））を加工して作成",
        "・境界・推計人口データ: 総務省統計局 e-Stat（2020年国勢調査 小地域境界・人口データ）を"
        "日本郵便 郵便番号データ（KEN_ALL）と突合・集約した推計エリア",
        "",
        "#BadApple #郵便番号 #地理 #地図 #GIS #データ可視化",
    ]
    desc_text = "\n".join(desc_parts)
    if len(desc_text) > 4950:
        desc_text = desc_text[:4940].rstrip() + "\n..."
    desc_path.write_text(desc_text + "\n", encoding="utf-8")

    return desc_path, csv_path, md_path
