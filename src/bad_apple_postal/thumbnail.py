"""Generate 1920x1080 thumbnails (Plans B and C) from real Bad Apple!! postal data."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as pq
import shapely
from PIL import Image, ImageDraw, ImageFont
from shapely.geometry import MultiPolygon, Polygon
from shapely.geometry.base import BaseGeometry

from bad_apple_postal.aerial import (
    build_aerial_background,
    composite_subtle_map_canvas,
    compute_canonical_zoom,
)
from bad_apple_postal.hud import _load_font
from bad_apple_postal.manifest import read_frames_parquet, read_placements_parquet, read_run_json
from bad_apple_postal.outro import OutroStats, compute_outro_stats, render_pref_heatmap_image
from bad_apple_postal.postal_lookup import PostalInfo, PostalLookup
from bad_apple_postal.projection import (
    project_geometry_to_local_m,
    rasterize_local_geometry,
    scale_similarity_matrix,
    similarity_matrix,
)


def _geometry_to_polylines(local_geom: BaseGeometry, matrix_2x3: np.ndarray) -> list[np.ndarray]:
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


@dataclass(slots=True)
class HeroFrameData:
    """Loaded geometry, metadata, and placement for one thumbnail hero frame."""

    frame_idx: int
    pts_sec: float
    fg_color: int
    bg_color: int
    area_id: int
    info: PostalInfo
    iou: float
    angle_deg: float
    scale_src: float
    src_w: int
    src_h: int
    local_geom: BaseGeometry
    mat_src: np.ndarray
    tiles_cache_dir: Path
    tile_layer: str = "seamlessphoto"


def load_hero_frame_data(
    run_dir: Path,
    lookup_db: Path,
    frame_idx: int = 508,
    tiles_cache_dir: Path = Path("artifacts/tiles"),
    tile_layer: str = "seamlessphoto",
) -> HeroFrameData:
    """Load manifest placement and area geometry for a specific hero frame."""
    run_meta = read_run_json(run_dir / "run.json")
    index_dir = Path(run_meta["index_dir"])
    src_w = int(run_meta["width"])
    src_h = int(run_meta["height"])

    frames = read_frames_parquet(run_dir / "frames.parquet").to_pylist()
    frow = next((f for f in frames if int(f["frame_idx"]) == frame_idx), None)
    if frow is None:
        raise ValueError(f"Frame {frame_idx} not found in {run_dir / 'frames.parquet'}")

    placements = read_placements_parquet(run_dir / "placements.parquet").to_pylist()
    prow = next((p for p in placements if int(p["frame_idx"]) == frame_idx), None)
    if prow is None:
        raise ValueError(f"Placement for frame {frame_idx} not found")

    aid = int(prow["area_id"])
    areas_tbl = pq.read_table(
        index_dir / "areas.parquet",
        columns=["area_id", "origin_lon", "origin_lat", "wkb_geometry"],
    )
    areas_dict = areas_tbl.to_pydict()
    row_idx = areas_dict["area_id"].index(aid)
    o_lon = float(areas_dict["origin_lon"][row_idx])
    o_lat = float(areas_dict["origin_lat"][row_idx])
    raw_geom = shapely.from_wkb(bytes(areas_dict["wkb_geometry"][row_idx]))
    local_geom, _, _ = project_geometry_to_local_m(raw_geom, o_lon, o_lat)

    lookup = PostalLookup(lookup_db)
    try:
        info = lookup.lookup_area_id(aid)
    finally:
        lookup.close()
    if info is None:
        raise ValueError(f"Area ID {aid} not found in {lookup_db}")

    mat_src = np.array(
        [
            [float(prow["m00"]), float(prow["m01"]), float(prow["m02"])],
            [float(prow["m10"]), float(prow["m11"]), float(prow["m12"])],
        ],
        dtype=np.float64,
    )
    angle_deg = (math.degrees(float(prow["angle_rad"])) % 360.0 + 360.0) % 360.0
    return HeroFrameData(
        frame_idx=frame_idx,
        pts_sec=float(frow["pts_sec"]),
        fg_color=int(frow["fg_color"]),
        bg_color=int(frow["bg_color"]),
        area_id=aid,
        info=info,
        iou=float(prow["iou"]),
        angle_deg=angle_deg,
        scale_src=float(prow["scale_px_per_m"]),
        src_w=src_w,
        src_h=src_h,
        local_geom=local_geom,
        mat_src=mat_src,
        tiles_cache_dir=tiles_cache_dir,
        tile_layer=tile_layer,
    )


def _draw_outlined_text(
    draw: ImageDraw.ImageDraw,
    xy: tuple[float, float],
    text: str,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    fill: tuple[int, int, int],
    stroke_fill: tuple[int, int, int] = (8, 12, 20),
    stroke_width: int = 6,
    shadow_offset: tuple[int, int] = (4, 5),
) -> None:
    x, y = xy
    if shadow_offset != (0, 0):
        draw.text(
            (x + shadow_offset[0], y + shadow_offset[1]),
            text,
            font=font,
            fill=(4, 7, 14),
            stroke_width=stroke_width,
            stroke_fill=(4, 7, 14),
        )
    draw.text(
        (x, y),
        text,
        font=font,
        fill=fill,
        stroke_width=stroke_width,
        stroke_fill=stroke_fill,
    )


def _draw_centered_text(
    draw: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    text: str,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    fill: tuple[int, int, int],
) -> None:
    """Draw text visually centered inside ``(x0, y0, x1, y1)`` using its actual bbox."""
    x0, y0, x1, y1 = box
    bx0, by0, bx1, by1 = draw.textbbox((0, 0), text, font=font)
    tx = x0 + ((x1 - x0) - (bx1 - bx0)) * 0.5 - bx0
    ty = y0 + ((y1 - y0) - (by1 - by0)) * 0.5 - by0
    draw.text((tx, ty), text, fill=fill, font=font)


def _draw_postal_pill(
    draw: ImageDraw.ImageDraw,
    x: int,
    y: int,
    postal_code_fmt: str,
    address_text: str = "",
    f_mark: ImageFont.FreeTypeFont | ImageFont.ImageFont | None = None,
    f_code: ImageFont.FreeTypeFont | ImageFont.ImageFont | None = None,
    f_addr: ImageFont.FreeTypeFont | ImageFont.ImageFont | None = None,
) -> tuple[int, int]:
    """Draw a high-contrast postal badge with crimson 〒 square and return (w, h)."""
    if f_mark is None:
        f_mark = _load_font(42, bold=True)
    if f_code is None:
        f_code = _load_font(46, bold=True)

    code_txt = postal_code_fmt
    w_mark = int(math.ceil(draw.textlength("〒", font=f_mark)))
    w_code = int(math.ceil(draw.textlength(code_txt, font=f_code)))

    if not address_text or f_addr is None:
        box_h = 78
        mark_box = (x + 10, y + 10, x + 68, y + 68)
        box_w = 84 + w_code + 24
        draw.rounded_rectangle(
            [x, y, x + box_w, y + box_h],
            radius=16,
            fill=(14, 19, 30),
            outline=(84, 108, 148),
            width=2,
        )
        draw.rounded_rectangle(mark_box, radius=12, fill=(226, 48, 68))
        _draw_centered_text(draw, mark_box, "〒", f_mark, (255, 255, 255))
        _draw_centered_text(
            draw,
            (x + 84, y, x + 84 + w_code, y + box_h),
            code_txt,
            f_code,
            (116, 224, 255),
        )
        return box_w, box_h

    w_addr = int(math.ceil(draw.textlength(address_text, font=f_addr)))
    box_w = max(w_mark + w_code + 52, w_addr + 36)
    box_h = 98
    draw.rounded_rectangle(
        [x, y, x + box_w, y + box_h],
        radius=16,
        fill=(14, 19, 30),
        outline=(84, 108, 148),
        width=2,
    )
    # Crimson 〒 icon pill
    draw.rounded_rectangle(
        [x + 12, y + 10, x + 12 + w_mark + 16, y + 52],
        radius=10,
        fill=(226, 48, 68),
    )
    draw.text((x + 20, y + 14), "〒", fill=(255, 255, 255), font=f_mark)
    draw.text((x + 36 + w_mark, y + 12), code_txt, fill=(116, 224, 255), font=f_code)
    draw.text((x + 16, y + 60), address_text, fill=(238, 244, 252), font=f_addr)
    return box_w, box_h


def _warp_aerial_for_matrix(
    hero: HeroFrameData,
    mat_out: np.ndarray,
    width: int,
    height: int,
) -> np.ndarray:
    if hero.tile_layer.lower() == "none":
        return np.full((height, width, 3), (42, 48, 60), dtype=np.uint8)
    scale_px_m = max(math.hypot(float(mat_out[0, 0]), float(mat_out[1, 0])), 1e-6)
    frame_w_m = float(width) / scale_px_m
    z = compute_canonical_zoom(frame_w_m, hero.info.origin_lat, target_tex_px=min(width, 960))
    return build_aerial_background(
        mat_out=mat_out,
        center_lonlat=(hero.info.origin_lon, hero.info.origin_lat),
        width=width,
        height=height,
        cache_dir=hero.tiles_cache_dir,
        zoom=z,
        layer=hero.tile_layer,
    )


def render_thumbnail_plan_b(
    hero: HeroFrameData,
    out_path: Path,
    width: int = 1920,
    height: int = 1080,
) -> Path:
    """Plan B: Split Before/After — Unrotated North-Up Aerial Map -> Rotate Only -> Bad Apple!!."""
    half_w = width // 2  # 960

    # --- Left Panel: Unrotated (0 deg North-Up) Aerial Map with highlighted boundary ---
    minx, miny, maxx, maxy = hero.local_geom.bounds
    cx = 0.5 * (minx + maxx)
    cy = 0.5 * (miny + maxy)
    span_x = max(maxx - minx, 20.0)
    span_y = max(maxy - miny, 20.0)
    scale_nu = min((half_w * 0.62) / span_x, (height * 0.54) / span_y)
    tx_nu = half_w * 0.48 - scale_nu * cx
    ty_nu = height * 0.54 - scale_nu * cy
    mat_nu = similarity_matrix(tx_nu, ty_nu, scale_nu, 0.0)

    tex_nu = _warp_aerial_for_matrix(hero, mat_nu, half_w, height)
    mask_nu = rasterize_local_geometry(hero.local_geom, mat_nu, half_w, height, supersample=2) > 0
    polys_nu = _geometry_to_polylines(hero.local_geom, mat_nu)

    left_f = tex_nu.astype(np.float32)
    bg_nu = np.clip(left_f * 0.72, 0, 255)
    tint = np.array([96.0, 72.0, 245.0], dtype=np.float32)  # crimson BGR
    fg_nu = np.clip(left_f * 0.76 + tint * 0.24, 0, 255)
    left_bgr = np.where(mask_nu[:, :, None], fg_nu, bg_nu).astype(np.uint8)
    cv2.polylines(left_bgr, polys_nu, True, (255, 255, 255), thickness=7, lineType=cv2.LINE_AA)
    cv2.polylines(left_bgr, polys_nu, True, (86, 60, 244), thickness=3, lineType=cv2.LINE_AA)

    # --- Right Panel: Rotated onto Bad Apple!! Silhouette ---
    scale_3x = float(height) / float(hero.src_h)
    mat_rot = scale_similarity_matrix(hero.mat_src, scale_3x)
    # Recenter 1440px-wide Bad Apple canvas horizontally into 960px right panel
    mat_rot[0, 2] -= (1440.0 - float(half_w)) * 0.5

    tex_rot = _warp_aerial_for_matrix(hero, mat_rot, half_w, height)
    mask_rot = rasterize_local_geometry(hero.local_geom, mat_rot, half_w, height, supersample=2)
    polys_rot = _geometry_to_polylines(hero.local_geom, mat_rot)
    right_bgr = composite_subtle_map_canvas(
        mask_bool=(mask_rot > 0),
        fg_color=hero.fg_color,
        bg_color=hero.bg_color,
        tex_bgr=tex_rot,
        outline_polylines=polys_rot,
        fg_alpha=0.18,
        bg_alpha=0.08,
    )
    cv2.polylines(right_bgr, polys_rot, True, (240, 195, 70), thickness=4, lineType=cv2.LINE_AA)

    combined = np.hstack([left_bgr, right_bgr])
    pil = Image.fromarray(combined[:, :, ::-1], mode="RGB").convert("RGBA")
    overlay = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    # Center split line & simplified Rotate badge
    draw.line([(half_w, 0), (half_w, height)], fill=(18, 24, 36, 255), width=10)
    draw.line([(half_w, 0), (half_w, height)], fill=(92, 214, 255, 220), width=3)

    f_mark = _load_font(42, bold=True)
    f_code = _load_font(46, bold=True)
    f_h1_mark = _load_font(48, bold=True)
    f_h1_jp = _load_font(62, bold=True)
    f_h1_en = _load_font(86, bold=True)
    f_rot = _load_font(34, bold=True)

    # Top-left compact single-row postal badge
    _draw_postal_pill(draw, 36, 36, hero.info.postal_code_fmt, "", f_mark, f_code)

    # Top-right dark scrim + crimson 〒 badge + punchy headline
    draw.rounded_rectangle(
        [half_w + 24, 16, width - 24, 212],
        radius=20,
        fill=(10, 15, 24, 198),
        outline=(52, 74, 108, 160),
        width=2,
    )
    mark_box = (half_w + 48, 32, half_w + 114, 98)
    draw.rounded_rectangle(mark_box, radius=14, fill=(226, 48, 68, 255))
    _draw_centered_text(draw, mark_box, "〒", f_h1_mark, (255, 255, 255))
    _draw_outlined_text(
        draw, (half_w + 130, 30), "郵便番号で", f_h1_jp, fill=(255, 255, 255), stroke_width=8
    )
    _draw_outlined_text(
        draw, (half_w + 48, 106), "Bad Apple!!", f_h1_en, fill=(104, 232, 255), stroke_width=9
    )

    # Central transformation circle badge
    cx_b, cy_b, r_b = half_w, height // 2, 128
    draw.ellipse(
        [cx_b - r_b, cy_b - r_b, cx_b + r_b, cy_b + r_b],
        fill=(14, 19, 30, 246),
        outline=(255, 208, 72, 255),
        width=6,
    )
    ay = cy_b - 34
    draw.line([(cx_b - 58, ay), (cx_b + 36, ay)], fill=(255, 214, 92, 255), width=10)
    draw.polygon(
        [(cx_b + 64, ay), (cx_b + 24, ay - 22), (cx_b + 24, ay + 22)],
        fill=(255, 214, 92, 255),
    )
    _draw_centered_text(
        draw,
        (cx_b - r_b + 12, cy_b + 4, cx_b + r_b - 12, cy_b + 62),
        "回転・拡縮！",
        f_rot,
        (255, 255, 255),
    )

    out_img = Image.alpha_composite(pil, overlay).convert("RGB")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_img.save(out_path)
    return out_path


def render_thumbnail_plan_c(
    hero: HeroFrameData,
    stats: OutroStats,
    lookup: PostalLookup,
    out_path: Path,
    width: int = 1920,
    height: int = 1080,
) -> Path:
    """Plan C: Bold Postal Silhouette + 47-Prefecture Heatmap with minimal text."""
    bg = Image.new("RGB", (width, height), (12, 16, 26))
    draw = ImageDraw.Draw(bg)

    f_mark = _load_font(64, bold=True)
    f_h1_jp = _load_font(94, bold=True)
    f_h1_en = _load_font(122, bold=True)
    f_banner = _load_font(48, bold=True)
    f_hook = _load_font(46, bold=True)

    # Top-left crimson 〒 square + bold headline
    mark_box = (52, 42, 140, 130)
    draw.rounded_rectangle(mark_box, radius=18, fill=(226, 48, 68))
    _draw_centered_text(draw, mark_box, "〒", f_mark, (255, 255, 255))

    _draw_outlined_text(
        draw, (158, 34), "郵便番号で", f_h1_jp, fill=(255, 255, 255), stroke_width=8
    )
    _draw_outlined_text(
        draw, (52, 144), "Bad Apple!!", f_h1_en, fill=(104, 232, 255), stroke_width=9
    )

    # Left Hero Showcase Box (960x730, unobstructed)
    bx0, by0, bw, bh = 52, 310, 960, 730
    scale_box = float(bh) / float(hero.src_h)
    mat_box = scale_similarity_matrix(hero.mat_src, scale_box)
    mat_box[0, 2] += (bw - hero.src_w * scale_box) * 0.5

    tex_box = _warp_aerial_for_matrix(hero, mat_box, bw, bh)
    mask_box = rasterize_local_geometry(hero.local_geom, mat_box, bw, bh, supersample=2)
    polys_box = _geometry_to_polylines(hero.local_geom, mat_box)
    box_bgr = composite_subtle_map_canvas(
        mask_bool=(mask_box > 0),
        fg_color=hero.fg_color,
        bg_color=hero.bg_color,
        tex_bgr=tex_box,
        outline_polylines=polys_box,
        fg_alpha=0.18,
        bg_alpha=0.08,
    )
    cv2.polylines(box_bgr, polys_box, True, (240, 195, 70), thickness=4, lineType=cv2.LINE_AA)

    box_pil = Image.fromarray(box_bgr[:, :, ::-1], mode="RGB")
    bg.paste(box_pil, (bx0, by0))
    draw.rectangle([bx0, by0, bx0 + bw, by0 + bh], outline=(82, 114, 160), width=4)

    # Right 47-Prefecture Heatmap Card
    rx0, ry0, rw, rh = 1054, 36, 814, 1004
    draw.rounded_rectangle(
        [rx0, ry0, rx0 + rw, ry0 + rh],
        radius=18,
        fill=(20, 26, 39),
        outline=(72, 98, 138),
        width=3,
    )
    banner_box = (rx0 + 28, ry0 + 24, rx0 + rw - 28, ry0 + 96)
    draw.rounded_rectangle(
        banner_box,
        radius=14,
        fill=(16, 52, 38),
        outline=(92, 236, 168),
        width=2,
    )
    banner_txt = f"全{stats.pref_count}都道府県制覇！"
    _draw_centered_text(draw, banner_box, banner_txt, f_banner, (124, 248, 186))

    hm_w, hm_h = 758, 772
    hm_img = render_pref_heatmap_image(lookup, stats.pref_frame_counts, width=hm_w, height=hm_h)
    bg.paste(hm_img, (rx0 + 28, ry0 + 114))
    draw.rectangle(
        [rx0 + 28, ry0 + 114, rx0 + 28 + hm_w, ry0 + 114 + hm_h], outline=(50, 68, 98), width=2
    )

    hook_txt = "あなたの地元は何秒に出る？"
    hw_t = draw.textlength(hook_txt, font=f_hook)
    draw.text((rx0 + (rw - hw_t) * 0.5, ry0 + 914), hook_txt, fill=(255, 214, 92), font=f_hook)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    bg.save(out_path)
    return out_path


def render_all_thumbnails(
    run_dir: Path,
    lookup_db: Path,
    out_dir: Path = Path("output"),
    frame_idx: int = 508,
    tiles_cache_dir: Path = Path("artifacts/tiles"),
    tile_layer: str = "seamlessphoto",
    fps_divisor: int = 2,
) -> tuple[Path, Path]:
    """Render Plans B and C thumbnails at 1920x1080."""
    hero = load_hero_frame_data(
        run_dir=run_dir,
        lookup_db=lookup_db,
        frame_idx=frame_idx,
        tiles_cache_dir=tiles_cache_dir,
        tile_layer=tile_layer,
    )
    stats = compute_outro_stats(run_dir=run_dir, lookup_db=lookup_db, fps_divisor=fps_divisor)

    lookup = PostalLookup(lookup_db)
    try:
        p_b = render_thumbnail_plan_b(hero, out_dir / "thumbnail_plan_b_before_after.png")
        p_c = render_thumbnail_plan_c(hero, stats, lookup, out_dir / "thumbnail_plan_c_47prefs.png")
    finally:
        lookup.close()
    return p_b, p_c
