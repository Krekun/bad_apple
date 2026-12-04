"""Phase 2: Fixed-map regional postal-polygon Bad Apple!! (Greater Tokyo wide shot)."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import shapely
from tqdm import tqdm

from bad_apple_postal.hud import HudComposer
from bad_apple_postal.manifest import (
    SCHEMA_VERSION,
    read_frames_parquet,
    read_run_json,
    sha256_file,
    write_frames_parquet,
    write_run_json,
)
from bad_apple_postal.postal_lookup import PostalLookup
from bad_apple_postal.projection import (
    COORD_CONVENTION,
    project_geometry_to_local_m,
    rasterize_local_geometry,
    scale_similarity_matrix,
    similarity_matrix,
)
from bad_apple_postal.renderer import mux_audio_to_mp4

TOKYO_BBOX_LONLAT = (139.25, 35.40, 140.15, 35.95)
TOKYO_CENTER_LONLAT = (139.70, 35.675)

TOKYO_AREAS_SCHEMA = pa.schema(
    [
        ("local_idx", pa.int32()),
        ("area_id", pa.int32()),
        ("postal_code", pa.string()),
        ("pref_code", pa.string()),
        ("municipality_code", pa.string()),
        ("ward_name", pa.string()),
        ("postal_town", pa.string()),
        ("origin_lon", pa.float64()),
        ("origin_lat", pa.float64()),
        ("area_m2", pa.float64()),
        ("px_count_360", pa.int32()),
        ("px_count_720", pa.int32()),
        ("centroid_px_x360", pa.int32()),
        ("centroid_px_y360", pa.int32()),
        ("wkb_geometry", pa.binary()),
    ]
)


def compute_fixed_map_matrix(
    bbox_lonlat: tuple[float, float, float, float],
    center_lonlat: tuple[float, float],
    width: int = 480,
    height: int = 360,
) -> np.ndarray:
    """Compute a 2x3 matrix mapping local metres around center_lonlat to (width, height)."""
    from shapely.geometry import box

    lon0, lat0, lon1, lat1 = bbox_lonlat
    c_lon, c_lat = center_lonlat
    region_local, _, _ = project_geometry_to_local_m(box(lon0, lat0, lon1, lat1), c_lon, c_lat)
    minx, miny, maxx, maxy = region_local.bounds
    scale = min((width - 8.0) / max(maxx - minx, 1.0), (height - 8.0) / max(maxy - miny, 1.0))
    tx = (width - 1) * 0.5
    ty = (height - 1) * 0.5
    return similarity_matrix(tx, ty, scale, 0.0)


def aggregate_polygon_brightness(
    gray_frame: np.ndarray,
    label_grid: np.ndarray,
    px_counts: np.ndarray,
    fallback_yx: tuple[np.ndarray, np.ndarray],
    threshold: float = 128.0,
) -> np.ndarray:
    """Compute boolean lit array of length N_poly for one grayscale frame."""
    n_poly = len(px_counts)
    valid = label_grid >= 0
    sums = np.bincount(
        label_grid[valid],
        weights=gray_frame[valid].astype(np.float64),
        minlength=n_poly,
    )
    means = np.zeros(n_poly, dtype=np.float64)
    has_px = px_counts > 0
    means[has_px] = sums[has_px] / px_counts[has_px]
    if not np.all(has_px):
        fy, fx = fallback_yx
        zero_idx = np.nonzero(~has_px)[0]
        means[zero_idx] = gray_frame[fy[zero_idx], fx[zero_idx]]
    return means >= threshold


def build_and_render_tokyo_fixed_map(
    areas_parquet: Path,
    video_path: Path,
    lookup_db: Path,
    minimap_png: Path,
    out_run_dir: Path,
    out_mp4: Path,
    bbox_lonlat: tuple[float, float, float, float] = TOKYO_BBOX_LONLAT,
    center_lonlat: tuple[float, float] = TOKYO_CENTER_LONLAT,
    render_video: bool = True,
) -> Path:
    """Build Greater Tokyo fixed-map manifest and render 1280x720 HUD video."""
    lon0, lat0, lon1, lat1 = bbox_lonlat
    c_lon, c_lat = center_lonlat

    table = pq.read_table(
        areas_parquet,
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
    )
    cols = table.to_pydict()
    selected: list[dict[str, Any]] = []
    for i in range(len(cols["area_id"])):
        olon = float(cols["origin_lon"][i])
        olat = float(cols["origin_lat"][i])
        if lon0 <= olon <= lon1 and lat0 <= olat <= lat1:
            selected.append(
                {
                    "area_id": int(cols["area_id"][i]),
                    "postal_code": str(cols["postal_code"][i]),
                    "pref_code": str(cols["pref_code"][i]),
                    "municipality_code": str(cols["municipality_code"][i]),
                    "ward_name": str(cols["ward_name"][i]),
                    "postal_town": str(cols["postal_town"][i]),
                    "origin_lon": olon,
                    "origin_lat": olat,
                    "area_m2": float(cols["area_m2"][i]),
                    "wkb_geometry": bytes(cols["wkb_geometry"][i]),
                }
            )

    # Paint largest polygons first so smaller enclaves/building codes appear cleanly on top
    selected.sort(key=lambda r: r["area_m2"], reverse=True)
    n_poly = len(selected)
    if n_poly == 0:
        raise RuntimeError("No postal polygons found inside Greater Tokyo bounding box")

    mat_360 = compute_fixed_map_matrix(bbox_lonlat, center_lonlat, width=480, height=360)
    mat_720 = scale_similarity_matrix(mat_360, 2.0)

    label_360 = np.full((360, 480), -1, dtype=np.int32)
    label_720 = np.full((720, 960), -1, dtype=np.int32)

    for local_idx, row in enumerate(tqdm(selected, desc="Rasterizing Tokyo map")):
        geom = shapely.from_wkb(row["wkb_geometry"])
        local_geom, _, _ = project_geometry_to_local_m(geom, c_lon, c_lat)
        m360 = rasterize_local_geometry(local_geom, mat_360, 480, 360, supersample=1) > 0
        m720 = rasterize_local_geometry(local_geom, mat_720, 960, 720, supersample=1) > 0
        label_360[m360] = local_idx
        label_720[m720] = local_idx

        # Centroid fallback pixel on 480x360 for sub-pixel building postcodes
        c_local, _, _ = project_geometry_to_local_m(
            shapely.Point(row["origin_lon"], row["origin_lat"]), c_lon, c_lat
        )
        cx_px = int(
            np.clip(
                round(mat_360[0, 0] * c_local.x + mat_360[0, 1] * c_local.y + mat_360[0, 2]),
                0,
                479,
            )
        )
        cy_px = int(
            np.clip(
                round(mat_360[1, 0] * c_local.x + mat_360[1, 1] * c_local.y + mat_360[1, 2]),
                0,
                359,
            )
        )
        row["local_idx"] = local_idx
        row["centroid_px_x360"] = cx_px
        row["centroid_px_y360"] = cy_px

    valid_360 = label_360 >= 0
    px_counts_360 = np.bincount(label_360[valid_360], minlength=n_poly).astype(np.int32)
    valid_720 = label_720 >= 0
    px_counts_720 = np.bincount(label_720[valid_720], minlength=n_poly).astype(np.int32)

    for idx, row in enumerate(selected):
        row["px_count_360"] = int(px_counts_360[idx])
        row["px_count_720"] = int(px_counts_720[idx])

    fallback_y = np.array([r["centroid_px_y360"] for r in selected], dtype=np.int32)
    fallback_x = np.array([r["centroid_px_x360"] for r in selected], dtype=np.int32)

    # Decode source video and compute lit state per polygon per frame
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    total_frames_est = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    frame_rows: list[dict[str, Any]] = []
    lit_packed_rows: list[np.ndarray] = []
    lit_counts: list[int] = []

    try:
        frame_idx = 0
        pbar = tqdm(total=total_frames_est, desc="Sampling Tokyo frames")
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
            if gray.shape != (360, 480):
                gray = cv2.resize(gray, (480, 360), interpolation=cv2.INTER_AREA)

            lit = aggregate_polygon_brightness(
                gray,
                label_360,
                px_counts_360,
                (fallback_y, fallback_x),
                threshold=128.0,
            )
            lit_packed_rows.append(np.packbits(lit))
            n_lit = int(np.count_nonzero(lit))
            lit_counts.append(n_lit)
            black_frac = float((gray < 128).mean())
            frame_rows.append(
                {
                    "frame_idx": frame_idx,
                    "pts_sec": float(frame_idx / fps),
                    "fg_color": 255,
                    "bg_color": 0,
                    "black_fraction": black_frac,
                    "is_cut": False,
                }
            )
            frame_idx += 1
            pbar.update(1)
        pbar.close()
    finally:
        cap.release()

    lit_bits = np.vstack(lit_packed_rows).astype(np.uint8)

    out_run_dir.mkdir(parents=True, exist_ok=True)
    pq.write_table(
        pa.Table.from_pylist(selected, schema=TOKYO_AREAS_SCHEMA),
        out_run_dir / "areas_tokyo.parquet",
        compression="zstd",
    )
    write_frames_parquet(out_run_dir / "frames.parquet", frame_rows)
    np.save(out_run_dir / "lit_bits.npy", lit_bits)
    np.save(out_run_dir / "label_grid_720.npy", label_720)
    write_run_json(
        out_run_dir / "run.json",
        {
            "schema_version": SCHEMA_VERSION,
            "mode": "fixed_map",
            "region_title": "東京近郊 固定マップ",
            "source_video": str(video_path.resolve()),
            "source_video_sha256": sha256_file(video_path),
            "areas_source": str(areas_parquet.resolve()),
            "width": 480,
            "height": 360,
            "fps": fps,
            "coord_convention": COORD_CONVENTION,
            "bbox_lonlat": list(bbox_lonlat),
            "center_lonlat": list(center_lonlat),
            "mat_360": mat_360.tolist(),
            "stats": {
                "frames_count": len(frame_rows),
                "polygon_count": n_poly,
                "mean_lit_count": float(np.mean(lit_counts)),
                "max_lit_count": int(np.max(lit_counts)),
            },
        },
    )

    if render_video:
        render_fixed_map_hud_video(
            run_dir=out_run_dir,
            output_mp4=out_mp4,
            lookup_db=lookup_db,
            minimap_png=minimap_png,
            audio_source=video_path,
        )
    return out_run_dir


def render_fixed_map_hud_video(
    run_dir: Path,
    output_mp4: Path,
    lookup_db: Path,
    minimap_png: Path | None = None,
    audio_source: Path | None = None,
) -> Path:
    """Render 1280x720 MP4 from saved fixed-map manifest (left 960x720 map + right 320x720 HUD)."""
    run_meta = read_run_json(run_dir / "run.json")
    fps = float(run_meta["fps"])
    region_title = str(run_meta.get("region_title", "固定マップモード"))
    bbox = tuple(float(v) for v in run_meta["bbox_lonlat"])
    assert len(bbox) == 4

    areas_tbl = pq.read_table(
        run_dir / "areas_tokyo.parquet",
        columns=["local_idx", "area_id", "px_count_720"],
    ).to_pydict()
    n_poly = len(areas_tbl["area_id"])
    area_ids_by_local = np.array(areas_tbl["area_id"], dtype=np.int32)

    frames_rows = read_frames_parquet(run_dir / "frames.parquet").to_pylist()
    lit_bits = np.load(run_dir / "lit_bits.npy")
    label_720 = np.load(run_dir / "label_grid_720.npy")

    # Subtle border mask where adjacent land polygons meet
    diff_h = np.zeros_like(label_720, dtype=bool)
    diff_v = np.zeros_like(label_720, dtype=bool)
    diff_h[:, :-1] = (label_720[:, :-1] != label_720[:, 1:]) & (label_720[:, :-1] >= 0)
    diff_v[:-1, :] = (label_720[:-1, :] != label_720[1:, :]) & (label_720[:-1, :] >= 0)
    border_720 = diff_h | diff_v
    sea_720 = label_720 < 0

    output_mp4.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin is None:
        raise RuntimeError("ffmpeg executable not found in PATH")

    lookup = PostalLookup(lookup_db)
    hud = HudComposer(lookup=lookup, minimap_png=minimap_png, panel_width=320, height=720)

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
        "1280x720",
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

    # Color palette (BGR)
    sea_bgr = np.array([34, 21, 12], dtype=np.uint8)
    dark_bgr = np.array([28, 24, 20], dtype=np.uint8)
    lit_bgr = np.array([248, 246, 242], dtype=np.uint8)
    border_bgr = np.array([62, 52, 42], dtype=np.uint8)

    total_frames = len(frames_rows)
    try:
        with ffmpeg_log.open("wb") as log_f:
            proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=log_f)
            assert proc.stdin is not None
            try:
                for frow in tqdm(frames_rows, desc="Rendering Tokyo fixed-map"):
                    fidx = int(frow["frame_idx"])
                    pts_sec = float(frow["pts_sec"])
                    lit = np.unpackbits(lit_bits[fidx])[:n_poly].astype(bool)

                    # Lookup table: index 0 -> sea, index k+1 -> lit[k]
                    lut = np.empty((n_poly + 1, 3), dtype=np.uint8)
                    lut[0] = sea_bgr
                    lut[1:] = np.where(lit[:, None], lit_bgr, dark_bgr)
                    main_bgr = lut[label_720 + 1]
                    main_bgr[border_720 & ~sea_720] = border_bgr

                    lit_indices = np.nonzero(lit)[0]
                    # Selected rows are sorted largest-first -> first 6 lit are prominent districts
                    sample_aids = [int(area_ids_by_local[idx]) for idx in lit_indices[:6]]

                    frame_bgr = hud.compose_fixed_map_frame(
                        main_bgr=main_bgr,
                        frame_idx=fidx,
                        pts_sec=pts_sec,
                        total_frames=total_frames,
                        region_title=region_title,
                        lit_count=len(lit_indices),
                        total_count=n_poly,
                        sample_area_ids=sample_aids,
                        region_bbox_lonlat=(bbox[0], bbox[1], bbox[2], bbox[3]),
                    )
                    proc.stdin.write(frame_bgr.tobytes())

                proc.stdin.close()
                ret = proc.wait()
                if ret != 0:
                    err_txt = ffmpeg_log.read_text(encoding="utf-8", errors="replace")
                    raise RuntimeError(f"ffmpeg fixed-map render failed ({ret}): {err_txt}")
            finally:
                if proc.poll() is None:
                    proc.kill()
        ffmpeg_log.unlink(missing_ok=True)
    finally:
        lookup.close()

    audio_src = audio_source or Path(run_meta["source_video"])
    start_pts = float(frames_rows[0]["pts_sec"]) if frames_rows else 0.0
    return mux_audio_to_mp4(temp_video, output_mp4, audio_src, start_pts=start_pts)
