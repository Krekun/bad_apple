"""Manifest-only video renderer and synthetic texture replay verification."""

from __future__ import annotations

import math
import shutil
import subprocess
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import shapely
from shapely.geometry.base import BaseGeometry
from tqdm import tqdm

from bad_apple_postal.manifest import read_frames_parquet, read_placements_parquet, read_run_json
from bad_apple_postal.projection import (
    invert_similarity_matrix,
    project_geometry_to_local_m,
    rasterize_local_geometry,
    scale_similarity_matrix,
)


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
        temp_video.unlink(missing_ok=True)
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


def render_single_hud_video(
    run_dir: Path,
    output_mp4: Path,
    lookup_db: Path,
    minimap_png: Path | None = None,
    supersample: int = 2,
    audio_source: Path | None = None,
) -> Path:
    """Render a 1280x720 MP4 (960x720 B&W single polygon + 320x720 HUD panel)."""
    from bad_apple_postal.hud import HudComposer
    from bad_apple_postal.postal_lookup import PostalLookup

    run_meta = read_run_json(run_dir / "run.json")
    index_dir = Path(run_meta["index_dir"])
    src_w = int(run_meta["width"])
    fps = float(run_meta["fps"])
    main_w, main_h = 960, 720
    out_w, out_h = 1280, 720
    render_scale = main_w / src_w

    areas_tbl = pq.read_table(
        index_dir / "areas.parquet",
        columns=["area_id", "postal_code", "origin_lon", "origin_lat", "wkb_geometry"],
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

    output_mp4.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin is None:
        raise RuntimeError("ffmpeg executable not found in PATH")

    lookup = PostalLookup(lookup_db)
    hud = HudComposer(lookup=lookup, minimap_png=minimap_png, panel_width=320, height=out_h)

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
        f"{out_w}x{out_h}",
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

    total_frames = len(frames_rows)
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

                    canvas = np.full((main_h, main_w), bg_color, dtype=np.uint8)
                    plist = by_frame.get(fidx, [])
                    aid: int | None = None
                    iou = 0.0
                    angle_deg = 0.0
                    if plist:
                        prow = plist[0]
                        aid = int(prow["area_id"])
                        iou = float(prow["iou"])
                        angle_deg = (math.degrees(float(prow["angle_rad"])) % 360.0 + 360.0) % 360.0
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
                            main_w,
                            main_h,
                            supersample=supersample,
                        )
                        canvas[mask > 0] = fg_color

                    main_bgr = np.repeat(canvas[:, :, None], 3, axis=2)
                    frame_bgr = hud.compose_single_polygon_frame(
                        main_bgr=main_bgr,
                        frame_idx=fidx,
                        pts_sec=pts_sec,
                        total_frames=total_frames,
                        area_id=aid,
                        iou=iou,
                        angle_deg=angle_deg,
                        fg_color=fg_color,
                    )
                    proc.stdin.write(frame_bgr.tobytes())

                proc.stdin.close()
                ret = proc.wait()
                if ret != 0:
                    err_txt = ffmpeg_log.read_text(encoding="utf-8", errors="replace")
                    raise RuntimeError(f"ffmpeg HUD render failed ({ret}): {err_txt}")
            finally:
                if proc.poll() is None:
                    proc.kill()
        ffmpeg_log.unlink(missing_ok=True)
    finally:
        lookup.close()

    audio_src = audio_source or Path(run_meta["source_video"])
    start_pts = float(frames_rows[0]["pts_sec"]) if frames_rows else 0.0
    return mux_audio_to_mp4(temp_video, output_mp4, audio_src, start_pts=start_pts)
