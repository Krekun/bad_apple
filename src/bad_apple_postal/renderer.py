"""Manifest-only video renderer and synthetic texture replay verification."""

from __future__ import annotations

import math
import shutil
import subprocess
import time
from collections import defaultdict, deque
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pyarrow.parquet as pq
import shapely
from shapely.geometry import MultiPolygon, Polygon
from shapely.geometry.base import BaseGeometry
from tqdm import tqdm

from bad_apple_postal.manifest import read_frames_parquet, read_placements_parquet, read_run_json
from bad_apple_postal.projection import (
    invert_similarity_matrix,
    project_geometry_to_local_m,
    rasterize_local_geometry,
    scale_similarity_matrix,
)


def _safe_unlink(path: Path) -> None:
    """Best-effort file removal tolerant of transient Windows file locks."""
    for _ in range(6):
        try:
            path.unlink(missing_ok=True)
            return
        except OSError:
            time.sleep(0.1)


def mux_audio_to_mp4(
    temp_video: Path,
    output_mp4: Path,
    audio_source: Path | None,
    start_pts: float = 0.0,
) -> Path:
    """Mux audio stream from audio_source into temp_video without re-encoding."""
    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin is None:
        raise RuntimeError("ffmpeg executable not found in PATH")

    if audio_source is not None and audio_source.exists():
        mux_cmd = [
            ffmpeg_bin,
            "-y",
            "-loglevel",
            "warning",
            "-i",
            str(temp_video),
            "-ss",
            f"{start_pts:.6f}",
            "-i",
            str(audio_source),
            "-map",
            "0:v:0",
            "-map",
            "1:a:0?",
            "-c:v",
            "copy",
            "-c:a",
            "copy",
            "-shortest",
            str(output_mp4),
        ]
        res = subprocess.run(mux_cmd, capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError(f"ffmpeg audio mux failed: {res.stderr}")
        _safe_unlink(temp_video)
    else:
        temp_video.replace(output_mp4)
    return output_mp4


def mux_looped_audio_to_mp4(
    temp_video: Path,
    output_mp4: Path,
    audio_source: Path | None,
    video_duration_sec: float,
    start_pts: float = 0.0,
    fade_out_sec: float = 2.5,
) -> Path:
    """Loop audio_source across video_duration_sec with a smooth ending fade-out."""
    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin is None:
        raise RuntimeError("ffmpeg executable not found in PATH")

    if audio_source is not None and audio_source.exists():
        dur = max(0.1, float(video_duration_sec))
        fade_d = max(0.1, min(float(fade_out_sec), dur))
        fade_st = max(0.0, dur - fade_d)
        af = (
            f"[1:a]atrim=start={start_pts:.6f}:duration={dur:.6f},"
            f"asetpts=PTS-STARTPTS,afade=t=out:st={fade_st:.6f}:d={fade_d:.6f}[aout]"
        )
        mux_cmd = [
            ffmpeg_bin,
            "-y",
            "-loglevel",
            "warning",
            "-i",
            str(temp_video),
            "-stream_loop",
            "-1",
            "-i",
            str(audio_source),
            "-filter_complex",
            af,
            "-map",
            "0:v:0",
            "-map",
            "[aout]",
            "-c:v",
            "copy",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-shortest",
            str(output_mp4),
        ]
        res = subprocess.run(mux_cmd, capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError(f"ffmpeg looped audio mux failed: {res.stderr}")
        _safe_unlink(temp_video)
    else:
        temp_video.replace(output_mp4)
    return output_mp4


def make_synthetic_ne_texture(east_m: np.ndarray, south_m: np.ndarray) -> np.ndarray:
    """Create a deterministic non-symmetric N/E color-coded texture in local metres.

    - East > 0 boosts Red channel; North (south_m < 0) boosts Green channel.
    - Grid lines + directional stripes make mirroring or 90/180 deg errors obvious.
    """
    h, w = east_m.shape
    rgb = np.zeros((h, w, 3), dtype=np.uint8)
    rgb[..., 0] = np.where(east_m >= 0.0, 220, 60)
    rgb[..., 1] = np.where(south_m <= 0.0, 220, 60)
    grid = (np.mod(np.floor(east_m / 50.0), 4) == 0) | (np.mod(np.floor(south_m / 50.0), 4) == 0)
    rgb[..., 2] = np.where(grid, 200, 40)
    return rgb


def replay_synthetic_texture(
    local_geom: BaseGeometry,
    matrix_2x3: np.ndarray,
    width: int,
    height: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Inverse-map pixel centers to local metres and sample N/E texture + polygon alpha mask."""
    inv = invert_similarity_matrix(matrix_2x3)
    xs = np.arange(width, dtype=np.float64)
    ys = np.arange(height, dtype=np.float64)
    grid_x, grid_y = np.meshgrid(xs, ys)

    east_m = inv[0, 0] * grid_x + inv[0, 1] * grid_y + inv[0, 2]
    south_m = inv[1, 0] * grid_x + inv[1, 1] * grid_y + inv[1, 2]

    inside = shapely.contains_xy(local_geom, east_m.ravel(), south_m.ravel()).reshape(height, width)

    rgb = make_synthetic_ne_texture(east_m, south_m)
    rgb[~inside] = 0
    alpha = (inside.astype(np.uint8)) * 255
    return rgb, alpha


def render_bw_video(
    run_dir: Path,
    output_mp4: Path,
    width: int = 960,
    height: int = 720,
    supersample: int = 2,
    audio_source: Path | None = None,
) -> Path:
    """Render a crisp 2-color B&W MP4 strictly from the saved manifest."""
    run_meta = read_run_json(run_dir / "run.json")
    index_dir = Path(run_meta["index_dir"])
    src_w = int(run_meta["width"])
    src_h = int(run_meta["height"])
    fps = float(run_meta["fps"])

    scale_x = width / src_w
    scale_y = height / src_h
    if abs(scale_x - scale_y) > 1e-6:
        raise ValueError(f"Output aspect {width}x{height} does not match manifest {src_w}x{src_h}")
    render_scale = float(scale_x)

    areas_tbl = pq.read_table(
        index_dir / "areas.parquet",
        columns=["area_id", "origin_lon", "origin_lat", "wkb_geometry"],
    )
    areas_dict = areas_tbl.to_pydict()
    area_geom_cache: dict[int, BaseGeometry] = {}

    def _get_local_geom(area_id: int) -> BaseGeometry:
        geom = area_geom_cache.get(area_id)
        if geom is None:
            raw = shapely.from_wkb(bytes(areas_dict["wkb_geometry"][area_id]))
            geom, _, _ = project_geometry_to_local_m(
                raw,
                float(areas_dict["origin_lon"][area_id]),
                float(areas_dict["origin_lat"][area_id]),
            )
            area_geom_cache[area_id] = geom
        return geom

    frames_rows = read_frames_parquet(run_dir / "frames.parquet").to_pylist()
    placements_rows = read_placements_parquet(run_dir / "placements.parquet").to_pylist()

    by_frame: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for row in placements_rows:
        by_frame[int(row["frame_idx"])].append(row)
    for plist in by_frame.values():
        plist.sort(key=lambda r: int(r["draw_order"]))

    output_mp4.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin is None:
        raise RuntimeError("ffmpeg executable not found in PATH")

    temp_video = output_mp4.with_suffix(".video_only.mp4")
    ffmpeg_log = output_mp4.with_suffix(".ffmpeg.log")
    cmd = [
        ffmpeg_bin,
        "-y",
        "-loglevel",
        "warning",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        f"{width}x{height}",
        "-r",
        f"{fps:.6f}",
        "-i",
        "-",
        "-an",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-crf",
        "18",
        "-preset",
        "medium",
        str(temp_video),
    ]

    with ffmpeg_log.open("wb") as log_f:
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=log_f)
        assert proc.stdin is not None

        try:
            for frow in tqdm(frames_rows, desc="Rendering B&W frames"):
                fidx = int(frow["frame_idx"])
                fg_color = int(frow["fg_color"])
                bg_color = int(frow["bg_color"])

                fg_union = np.zeros((height, width), dtype=bool)
                for prow in by_frame.get(fidx, []):
                    aid = int(prow["area_id"])
                    mat = np.array(
                        [
                            [float(prow["m00"]), float(prow["m01"]), float(prow["m02"])],
                            [float(prow["m10"]), float(prow["m11"]), float(prow["m12"])],
                        ],
                        dtype=np.float64,
                    )
                    if abs(render_scale - 1.0) > 1e-6:
                        mat = scale_similarity_matrix(mat, render_scale)
                    mask = rasterize_local_geometry(
                        _get_local_geom(aid),
                        mat,
                        width,
                        height,
                        supersample=supersample,
                    )
                    fg_union |= mask > 0

                canvas = np.full((height, width), bg_color, dtype=np.uint8)
                canvas[fg_union] = fg_color
                bgr = np.repeat(canvas[:, :, None], 3, axis=2)
                proc.stdin.write(bgr.tobytes())

            proc.stdin.close()
            ret = proc.wait()
            if ret != 0:
                err_txt = ffmpeg_log.read_text(encoding="utf-8", errors="replace")
                raise RuntimeError(f"ffmpeg render failed ({ret}): {err_txt}")
        finally:
            if proc.poll() is None:
                proc.kill()
    ffmpeg_log.unlink(missing_ok=True)

    audio_src = audio_source or Path(run_meta["source_video"])
    start_pts = float(frames_rows[0]["pts_sec"]) if frames_rows else 0.0
    return mux_audio_to_mp4(temp_video, output_mp4, audio_src, start_pts=start_pts)


def _resolve_h264_encoder_args(ffmpeg_bin: str, encoder: str) -> list[str]:
    """Resolve H.264 ffmpeg encoder flags, probing NVENC when encoder='auto'."""
    chosen = encoder
    if encoder == "auto":
        probe_cmd = [
            ffmpeg_bin,
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=c=black:s=256x256:d=0.04",
            "-frames:v",
            "1",
            "-c:v",
            "h264_nvenc",
            "-f",
            "null",
            "-",
        ]
        res = subprocess.run(probe_cmd, capture_output=True, text=True)
        chosen = "h264_nvenc" if res.returncode == 0 else "libx264"

    if chosen == "h264_nvenc":
        return ["-c:v", "h264_nvenc", "-preset", "p4", "-cq", "19", "-pix_fmt", "yuv420p"]
    if chosen == "libx264":
        return ["-c:v", "libx264", "-preset", "fast", "-crf", "18", "-pix_fmt", "yuv420p"]
    raise ValueError(f"Unsupported encoder: {encoder}")


def _geometry_to_polylines(
    local_geom: BaseGeometry,
    matrix_2x3: np.ndarray,
) -> list[np.ndarray]:
    """Transform polygon rings into int32 polylines for cv2.polylines."""
    polys: list[Polygon] = []
    if isinstance(local_geom, Polygon):
        polys = [local_geom]
    elif isinstance(local_geom, MultiPolygon):
        polys = [g for g in local_geom.geoms if not g.is_empty]
    else:
        for g in getattr(local_geom, "geoms", []):
            if isinstance(g, Polygon) and not g.is_empty:
                polys.append(g)

    out: list[np.ndarray] = []
    m00, m01, m02 = float(matrix_2x3[0, 0]), float(matrix_2x3[0, 1]), float(matrix_2x3[0, 2])
    m10, m11, m12 = float(matrix_2x3[1, 0]), float(matrix_2x3[1, 1]), float(matrix_2x3[1, 2])
    for poly in polys:
        for ring in [poly.exterior, *poly.interiors]:
            coords = np.asarray(ring.coords, dtype=np.float64)[:, :2]
            if len(coords) < 2:
                continue
            pts = np.empty((len(coords), 2), dtype=np.int32)
            pts[:, 0] = np.rint(m00 * coords[:, 0] + m01 * coords[:, 1] + m02).astype(np.int32)
            pts[:, 1] = np.rint(m10 * coords[:, 0] + m11 * coords[:, 1] + m12).astype(np.int32)
            out.append(pts)
    return out


def render_single_hud_video(
    run_dir: Path,
    output_mp4: Path,
    lookup_db: Path,
    minimap_png: Path | None = None,
    supersample: int = 2,
    audio_source: Path | None = None,
    width: int = 1280,
    height: int = 720,
    fps_divisor: int = 1,
    start_frame: int = 0,
    end_frame: int = -1,
    tile_layer: str | None = None,
    tiles_cache_dir: Path = Path("artifacts/tiles"),
    fg_texture_alpha: float = 0.18,
    bg_texture_alpha: float = 0.08,
    scale_bar: bool = True,
    show_diff: bool = True,
    encoder: str = "libx264",
    with_outro: bool = False,
    loop_audio: bool = False,
    outro_fade_sec: float = 2.5,
) -> Path:
    """Render single-polygon video with side HUD (720p or 4K, optional GSI map & scale bar)."""
    from bad_apple_postal.aerial import SinglePolygonTileAtlas, composite_subtle_map_canvas
    from bad_apple_postal.hud import HudComposer, draw_google_scale_bar, render_diff_preview
    from bad_apple_postal.postal_lookup import PostalLookup

    if fps_divisor < 1:
        raise ValueError(f"fps_divisor must be >= 1, got {fps_divisor}")
    if width % 4 != 0:
        raise ValueError(f"width must be divisible by 4 for 3:1 main+HUD split, got {width}")

    run_meta = read_run_json(run_dir / "run.json")
    index_dir = Path(run_meta["index_dir"])
    src_w = int(run_meta["width"])
    src_h = int(run_meta["height"])
    fps = float(run_meta["fps"])
    out_fps = fps / float(fps_divisor)

    main_w = (width * 3) // 4
    panel_w = width - main_w
    main_h = height
    if abs((main_w / main_h) - (src_w / src_h)) > 1e-4:
        raise ValueError(
            f"Main canvas aspect {main_w}x{main_h} does not match manifest {src_w}x{src_h}"
        )
    render_scale = main_w / src_w

    areas_tbl = pq.read_table(
        index_dir / "areas.parquet",
        columns=["area_id", "postal_code", "origin_lon", "origin_lat", "wkb_geometry"],
    )
    areas_dict = areas_tbl.to_pydict()
    area_geom_cache: dict[int, tuple[BaseGeometry, int]] = {}

    def _get_local_geom_and_parts(area_id: int) -> tuple[BaseGeometry, int]:
        cached = area_geom_cache.get(area_id)
        if cached is None:
            raw = shapely.from_wkb(bytes(areas_dict["wkb_geometry"][area_id]))
            n_parts = len(raw.geoms) if isinstance(raw, MultiPolygon) else 1
            geom, _, _ = project_geometry_to_local_m(
                raw,
                float(areas_dict["origin_lon"][area_id]),
                float(areas_dict["origin_lat"][area_id]),
            )
            cached = (geom, n_parts)
            area_geom_cache[area_id] = cached
        return cached

    all_frames_rows = read_frames_parquet(run_dir / "frames.parquet").to_pylist()
    placements_rows = read_placements_parquet(run_dir / "placements.parquet").to_pylist()
    by_frame: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for row in placements_rows:
        by_frame[int(row["frame_idx"])].append(row)

    # Compute total unique areas across the full fps-strided timeline for consistent counter
    full_strided_frames = all_frames_rows[::fps_divisor]
    total_unique_areas = len(
        {
            int(by_frame[int(fr["frame_idx"])][0]["area_id"])
            for fr in full_strided_frames
            if by_frame.get(int(fr["frame_idx"]))
        }
    )

    # Filter frame range before applying fps_divisor
    frames_rows = [
        fr
        for fr in all_frames_rows
        if int(fr["frame_idx"]) >= start_frame
        and (end_frame < 0 or int(fr["frame_idx"]) < end_frame)
    ][::fps_divisor]
    if not frames_rows:
        raise RuntimeError("No frames selected after start_frame/end_frame/fps_divisor filtering")

    active_placements = [
        by_frame[int(fr["frame_idx"])][0]
        for fr in frames_rows
        if by_frame.get(int(fr["frame_idx"]))
    ]

    use_tiles = tile_layer is not None and tile_layer.strip().lower() not in ("", "none")
    atlas: SinglePolygonTileAtlas | None = None
    tex_w, tex_h = 960, 720
    tex_scale = tex_w / float(src_w)
    if use_tiles:
        assert tile_layer is not None
        atlas = SinglePolygonTileAtlas(
            cache_dir=tiles_cache_dir,
            layer=tile_layer,
            target_tex_px=448,
            max_workers=8,
        )
        atlas.prefetch_for_placements(active_placements, areas_dict, src_width=src_w)

    output_mp4.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin is None:
        raise RuntimeError("ffmpeg executable not found in PATH")
    enc_args = _resolve_h264_encoder_args(ffmpeg_bin, encoder)

    lookup = PostalLookup(lookup_db)
    hud = HudComposer(
        lookup=lookup,
        minimap_png=minimap_png,
        panel_width=panel_w,
        height=height,
    )

    src_cap: cv2.VideoCapture | None = None
    src_video_path = Path(run_meta["source_video"])
    if show_diff and src_video_path.exists():
        cap = cv2.VideoCapture(str(src_video_path))
        if cap.isOpened():
            src_cap = cap
        else:
            cap.release()
    cap_pos = 0

    temp_video = output_mp4.with_suffix(".video_only.mp4")
    ffmpeg_log = output_mp4.with_suffix(".ffmpeg.log")
    cmd = [
        ffmpeg_bin,
        "-y",
        "-loglevel",
        "warning",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        f"{width}x{height}",
        "-r",
        f"{out_fps:.6f}",
        "-i",
        "-",
        "-an",
        *enc_args,
        str(temp_video),
    ]

    total_frames = len(all_frames_rows)
    res_tag = "4K" if height >= 2160 else f"{height}p"
    fps_label = f"{out_fps:g}fps {res_tag}"
    diff_w = max(88, round(88 * (height / 720.0)))
    diff_h = max(66, round(66 * (height / 720.0)))

    seen_areas: set[int] = set()
    visited_coords: list[tuple[float, float]] = []
    seen_prefs: set[str] = set()
    cumulative_pop = 0.0
    recent_trail: deque[tuple[float, float]] = deque(maxlen=8)
    prev_trail_aid: int | None = None

    total_written_frames = 0
    last_frame_bgr: np.ndarray | None = None

    try:
        with ffmpeg_log.open("wb") as log_f:
            proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=log_f)
            assert proc.stdin is not None
            try:
                for frow in tqdm(frames_rows, desc="Rendering HUD frames"):
                    fidx = int(frow["frame_idx"])
                    pts_sec = float(frow["pts_sec"])
                    fg_color = int(frow["fg_color"])
                    bg_color = int(frow["bg_color"])

                    target_fg_mask: np.ndarray | None = None
                    if src_cap is not None:
                        if fidx != cap_pos:
                            if cap_pos < fidx <= cap_pos + 8:
                                while cap_pos < fidx:
                                    src_cap.grab()
                                    cap_pos += 1
                            else:
                                src_cap.set(cv2.CAP_PROP_POS_FRAMES, fidx)
                                cap_pos = fidx
                        ok, src_bgr = src_cap.read()
                        cap_pos = fidx + 1
                        if ok:
                            gray = cv2.cvtColor(src_bgr, cv2.COLOR_BGR2GRAY)
                            if gray.shape != (src_h, src_w):
                                gray = cv2.resize(
                                    gray, (src_w, src_h), interpolation=cv2.INTER_AREA
                                )
                            is_black = gray < 128
                            target_fg_mask = is_black if fg_color == 0 else ~is_black

                    plist = by_frame.get(fidx, [])
                    aid: int | None = None
                    iou = 0.0
                    angle_deg = 0.0
                    num_parts = 1
                    frame_width_m: float | None = None
                    diff_preview = None

                    if plist:
                        prow = plist[0]
                        aid = int(prow["area_id"])
                        iou = float(prow["iou"])
                        angle_deg = (math.degrees(float(prow["angle_rad"])) % 360.0 + 360.0) % 360.0
                        scale_src = float(prow["scale_px_per_m"])
                        frame_width_m = float(src_w) / max(scale_src, 1e-9)

                        mat_src = np.array(
                            [
                                [float(prow["m00"]), float(prow["m01"]), float(prow["m02"])],
                                [float(prow["m10"]), float(prow["m11"]), float(prow["m12"])],
                            ],
                            dtype=np.float64,
                        )
                        local_geom, num_parts = _get_local_geom_and_parts(aid)
                        mat_out = (
                            scale_similarity_matrix(mat_src, render_scale)
                            if abs(render_scale - 1.0) > 1e-6
                            else mat_src
                        )
                        mask_out = rasterize_local_geometry(
                            local_geom,
                            mat_out,
                            main_w,
                            main_h,
                            supersample=supersample,
                        )

                        if atlas is not None:
                            mat_tex = scale_similarity_matrix(mat_src, tex_scale)
                            tex_bgr = atlas.warp_frame_texture(
                                area_id=aid,
                                mat_tex=mat_tex,
                                tex_w=tex_w,
                                tex_h=tex_h,
                                origin_lon=float(areas_dict["origin_lon"][aid]),
                                origin_lat=float(areas_dict["origin_lat"][aid]),
                            )
                            polylines = _geometry_to_polylines(local_geom, mat_out)
                            main_bgr = composite_subtle_map_canvas(
                                mask_bool=(mask_out > 0),
                                fg_color=fg_color,
                                bg_color=bg_color,
                                tex_bgr=tex_bgr,
                                outline_polylines=polylines,
                                fg_alpha=fg_texture_alpha,
                                bg_alpha=bg_texture_alpha,
                            )
                        else:
                            canvas = np.full((main_h, main_w), bg_color, dtype=np.uint8)
                            canvas[mask_out > 0] = fg_color
                            main_bgr = np.repeat(canvas[:, :, None], 3, axis=2)

                        if scale_bar:
                            main_bgr = draw_google_scale_bar(
                                main_bgr=main_bgr,
                                canvas_px_per_m=scale_src * render_scale,
                                frame_width_m=frame_width_m,
                            )

                        if target_fg_mask is not None:
                            poly_mask_src = (
                                rasterize_local_geometry(
                                    local_geom, mat_src, src_w, src_h, supersample=1
                                )
                                > 0
                            )
                            diff_preview = render_diff_preview(
                                target_fg_mask, poly_mask_src, width=diff_w, height=diff_h
                            )

                        info = lookup.lookup_area_id(aid)
                        if info is not None:
                            if aid not in seen_areas:
                                seen_areas.add(aid)
                                visited_coords.append((info.origin_lon, info.origin_lat))
                                seen_prefs.add(info.pref_code)
                                cumulative_pop += float(info.population_est or 0.0)
                            if aid != prev_trail_aid:
                                recent_trail.append((info.origin_lon, info.origin_lat))
                                prev_trail_aid = aid
                    else:
                        main_bgr = np.full((main_h, main_w, 3), bg_color, dtype=np.uint8)

                    frame_bgr = hud.compose_single_polygon_frame(
                        main_bgr=main_bgr,
                        frame_idx=fidx,
                        pts_sec=pts_sec,
                        total_frames=total_frames,
                        area_id=aid,
                        iou=iou,
                        angle_deg=angle_deg,
                        fg_color=fg_color,
                        num_parts=num_parts,
                        frame_width_m=frame_width_m,
                        diff_preview=diff_preview,
                        visited_coords=visited_coords,
                        recent_trail=list(recent_trail),
                        unique_areas_seen=len(seen_areas),
                        total_unique_areas=total_unique_areas,
                        prefs_seen=len(seen_prefs),
                        cumulative_pop=cumulative_pop,
                        fps_label=fps_label,
                    )
                    proc.stdin.write(frame_bgr.tobytes())
                    total_written_frames += 1
                    last_frame_bgr = frame_bgr

                if with_outro:
                    from bad_apple_postal.outro import OutroRenderer, compute_outro_stats

                    stats = compute_outro_stats(
                        run_dir=run_dir,
                        lookup_db=lookup_db,
                        fps_divisor=fps_divisor,
                        source_video=src_video_path if src_video_path.exists() else None,
                    )
                    outro_renderer = OutroRenderer(
                        stats=stats,
                        lookup=lookup,
                        width=width,
                        height=height,
                    )
                    for outro_bgr in tqdm(
                        outro_renderer.iter_frames(lead_in_bgr=last_frame_bgr),
                        desc="Rendering outro frames",
                    ):
                        proc.stdin.write(outro_bgr.tobytes())
                        total_written_frames += 1

                proc.stdin.close()
                ret = proc.wait()
                if ret != 0:
                    err_txt = ffmpeg_log.read_text(encoding="utf-8", errors="replace")
                    raise RuntimeError(f"ffmpeg HUD render failed ({ret}): {err_txt}")
            finally:
                if proc.poll() is None:
                    proc.kill()
        _safe_unlink(ffmpeg_log)
    finally:
        if src_cap is not None:
            src_cap.release()
        lookup.close()

    audio_src = audio_source or Path(run_meta["source_video"])
    start_pts = float(frames_rows[0]["pts_sec"]) if frames_rows else 0.0
    if with_outro or loop_audio:
        video_dur_sec = float(total_written_frames) / out_fps
        return mux_looped_audio_to_mp4(
            temp_video,
            output_mp4,
            audio_src,
            video_duration_sec=video_dur_sec,
            start_pts=start_pts,
            fade_out_sec=outro_fade_sec,
        )
    return mux_audio_to_mp4(temp_video, output_mp4, audio_src, start_pts=start_pts)


def render_outro_video(
    run_dir: Path,
    output_mp4: Path,
    lookup_db: Path,
    width: int = 1280,
    height: int = 720,
    fps_divisor: int = 2,
    audio_source: Path | None = None,
    fade_out_sec: float = 2.5,
    encoder: str = "auto",
) -> Path:
    """Render standalone statistics outro MP4 (720p or 4K) with looped audio."""
    from bad_apple_postal.outro import OutroRenderer, compute_outro_stats
    from bad_apple_postal.postal_lookup import PostalLookup

    run_meta = read_run_json(run_dir / "run.json")
    src_video_path = Path(run_meta["source_video"])
    stats = compute_outro_stats(
        run_dir=run_dir,
        lookup_db=lookup_db,
        fps_divisor=fps_divisor,
        source_video=src_video_path if src_video_path.exists() else None,
    )

    output_mp4.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin is None:
        raise RuntimeError("ffmpeg executable not found in PATH")
    enc_args = _resolve_h264_encoder_args(ffmpeg_bin, encoder)

    temp_video = output_mp4.with_suffix(".video_only.mp4")
    ffmpeg_log = output_mp4.with_suffix(".ffmpeg.log")
    cmd = [
        ffmpeg_bin,
        "-y",
        "-loglevel",
        "warning",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        f"{width}x{height}",
        "-r",
        f"{stats.out_fps:.6f}",
        "-i",
        "-",
        "-an",
        *enc_args,
        str(temp_video),
    ]

    lookup = PostalLookup(lookup_db)
    n_written = 0
    try:
        outro = OutroRenderer(stats=stats, lookup=lookup, width=width, height=height)
        with ffmpeg_log.open("wb") as log_f:
            proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=log_f)
            assert proc.stdin is not None
            try:
                for bgr in tqdm(outro.iter_frames(), desc="Rendering standalone outro"):
                    proc.stdin.write(bgr.tobytes())
                    n_written += 1
                proc.stdin.close()
                ret = proc.wait()
                if ret != 0:
                    err_txt = ffmpeg_log.read_text(encoding="utf-8", errors="replace")
                    raise RuntimeError(f"ffmpeg outro render failed ({ret}): {err_txt}")
            finally:
                if proc.poll() is None:
                    proc.kill()
        _safe_unlink(ffmpeg_log)
    finally:
        lookup.close()

    audio_src = audio_source or src_video_path
    dur_sec = float(n_written) / stats.out_fps
    return mux_looped_audio_to_mp4(
        temp_video,
        output_mp4,
        audio_src,
        video_duration_sec=dur_sec,
        start_pts=0.0,
        fade_out_sec=fade_out_sec,
    )
