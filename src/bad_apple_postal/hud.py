"""Reusable 1280x720 side-panel HUD composer for single-polygon and fixed-map videos."""

from __future__ import annotations

import math
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from bad_apple_postal.postal_lookup import PostalInfo, PostalLookup

MINIMAP_LON_MIN = 127.0
MINIMAP_LON_MAX = 146.5
MINIMAP_LAT_MIN = 25.5
MINIMAP_LAT_MAX = 46.0

_FONT_CANDIDATES_BOLD = [
    Path(r"C:\Windows\Fonts\YuGothB.ttc"),
    Path(r"C:\Windows\Fonts\BIZ-UDGothicB.ttc"),
    Path(r"C:\Windows\Fonts\meiryob.ttc"),
    Path(r"C:\Windows\Fonts\msgothic.ttc"),
]
_FONT_CANDIDATES_REG = [
    Path(r"C:\Windows\Fonts\YuGothM.ttc"),
    Path(r"C:\Windows\Fonts\BIZ-UDGothicR.ttc"),
    Path(r"C:\Windows\Fonts\meiryo.ttc"),
    Path(r"C:\Windows\Fonts\YuGothR.ttc"),
    Path(r"C:\Windows\Fonts\msgothic.ttc"),
]


def _load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = _FONT_CANDIDATES_BOLD if bold else _FONT_CANDIDATES_REG
    for path in candidates:
        if path.exists():
            try:
                return ImageFont.truetype(str(path), size=size)
            except OSError:
                continue
    return ImageFont.load_default()


def project_lonlat_to_minimap(
    lon: float,
    lat: float,
    width: int,
    height: int,
    pad: int = 10,
) -> tuple[float, float]:
    """Project (lon, lat) into minimap pixel coordinates with cos(36 deg) aspect correction."""
    cos_mid = math.cos(math.radians(36.0))
    span_x = (MINIMAP_LON_MAX - MINIMAP_LON_MIN) * cos_mid
    span_y = MINIMAP_LAT_MAX - MINIMAP_LAT_MIN
    draw_w = width - 2 * pad
    draw_h = height - 2 * pad
    scale = min(draw_w / span_x, draw_h / span_y)
    used_w = span_x * scale
    used_h = span_y * scale
    off_x = (width - used_w) * 0.5
    off_y = (height - used_h) * 0.5
    px = off_x + (lon - MINIMAP_LON_MIN) * cos_mid * scale
    py = off_y + (MINIMAP_LAT_MAX - lat) * scale
    return px, py


def render_japan_minimap_array(
    centroids: list[tuple[float, float]],
    width: int = 280,
    height: int = 240,
) -> np.ndarray:
    """Render a crisp dark-mode silhouette minimap array (RGB uint8) from postal centroids."""
    canvas = np.full((height, width, 3), (24, 31, 44), dtype=np.uint8)
    for lon, lat in centroids:
        if not (
            MINIMAP_LON_MIN <= lon <= MINIMAP_LON_MAX and MINIMAP_LAT_MIN <= lat <= MINIMAP_LAT_MAX
        ):
            continue
        px, py = project_lonlat_to_minimap(lon, lat, width, height)
        ix = int(round(px))
        iy = int(round(py))
        if 1 <= ix < width - 1 and 1 <= iy < height - 1:
            canvas[iy, ix] = (92, 118, 148)

    k = max(2, round(width / 220.0))
    land_mask = (canvas[:, :, 0] > 40).astype(np.uint8)
    dilated = cv2.dilate(land_mask, np.ones((k, k), dtype=np.uint8), iterations=1)
    out = np.full((height, width, 3), (20, 26, 38), dtype=np.uint8)
    out[dilated > 0] = (64, 84, 110)
    out[land_mask > 0] = (106, 134, 168)
    return out


def build_japan_minimap(
    lookup_db: Path,
    out_png: Path,
    width: int = 280,
    height: int = 240,
) -> Path:
    """Render a crisp dark-mode silhouette minimap of Japan from all postal centroids."""
    lookup = PostalLookup(lookup_db)
    try:
        centroids = lookup.iter_centroids()
    finally:
        lookup.close()

    out = render_japan_minimap_array(centroids, width=width, height=height)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(out, mode="RGB").save(out_png)
    return out_png


_SCALE_CANDIDATES_M = (
    1,
    2,
    5,
    10,
    20,
    50,
    100,
    200,
    500,
    1000,
    2000,
    5000,
    10000,
    20000,
    50000,
    100000,
)


def format_area_jp(area_m2: float) -> str:
    """Format area cleanly as m² for small urban blocks or km² for larger areas."""
    if area_m2 < 10_000.0:
        return f"{area_m2:,.0f} m²"
    if area_m2 < 1_000_000.0:
        return f"{area_m2 / 1_000_000.0:.3f} km²"
    return f"{area_m2 / 1_000_000.0:.2f} km²"


def format_distance_m(dist_m: float) -> str:
    """Format distance in metres or kilometres."""
    if dist_m < 1000.0:
        return f"{dist_m:.0f} m"
    if dist_m < 10_000.0:
        return f"{dist_m / 1000.0:.2f} km"
    return f"{dist_m / 1000.0:.1f} km"


def select_scale_bar_length(
    canvas_px_per_m: float,
    target_px: float,
    min_px: float,
    max_px: float,
) -> tuple[float, float, str]:
    """Select a clean 1-2-5 metric scale bar length (dist_m, bar_px, label)."""
    eff_scale = max(float(canvas_px_per_m), 1e-9)
    in_range = [
        (d, d * eff_scale) for d in _SCALE_CANDIDATES_M if min_px <= d * eff_scale <= max_px
    ]
    if in_range:
        dist_m, bar_px = min(in_range, key=lambda item: abs(item[1] - target_px))
    else:
        dist_m = min(_SCALE_CANDIDATES_M, key=lambda d: abs(d * eff_scale - target_px))
        bar_px = max(min_px, min(max_px, dist_m * eff_scale))
    label = f"{int(dist_m)} m" if dist_m < 1000 else f"{int(dist_m // 1000)} km"
    return float(dist_m), float(bar_px), label


def draw_google_scale_bar(
    main_bgr: np.ndarray,
    canvas_px_per_m: float,
    frame_width_m: float,
) -> np.ndarray:
    """Draw a compact map-app-style dynamic scale bar in the bottom-left corner of main_bgr."""
    _ = frame_width_m
    h, w = main_bgr.shape[:2]
    s = h / 720.0
    _, bar_px, dist_label = select_scale_bar_length(
        canvas_px_per_m,
        target_px=135.0 * s,
        min_px=65.0 * s,
        max_px=220.0 * s,
    )
    bar_w = max(24, int(round(bar_px)))

    f_label = _load_font(max(12, round(16 * s)), bold=True)
    pad_x = max(10, round(16 * s))
    gap = max(8, round(12 * s))

    scratch = ImageDraw.Draw(Image.new("RGB", (1, 1)))
    label_w = int(math.ceil(scratch.textlength(dist_label, font=f_label)))

    top_row_w = label_w + gap + bar_w
    pill_w = min(w - 2 * pad_x, top_row_w + 2 * pad_x)
    pill_h = round(38 * s)

    margin = max(12, round(20 * s))
    x0 = margin
    y1 = h - margin
    y0 = max(0, y1 - pill_h)
    x1 = min(w, x0 + pill_w)
    rw, rh = x1 - x0, y1 - y0
    if rw <= 10 or rh <= 10:
        return main_bgr

    overlay = Image.new("RGBA", (rw, rh), (0, 0, 0, 0))
    odraw = ImageDraw.Draw(overlay)
    radius = max(6, round(10 * s))
    odraw.rounded_rectangle(
        [0, 0, rw - 1, rh - 1],
        radius=radius,
        fill=(14, 19, 28, 214),
        outline=(92, 112, 146, 230),
        width=max(1, round(1.5 * s)),
    )
    odraw.text((pad_x, round(9 * s)), dist_label, fill=(244, 248, 255, 255), font=f_label)

    bx0 = pad_x + label_w + gap
    bx1 = min(rw - pad_x, bx0 + bar_w)
    by_bot = round(25 * s)
    tick_h = max(4, round(7 * s))
    lw = max(2, round(2.5 * s))
    bar_col = (232, 240, 252, 255)
    odraw.line([(bx0, by_bot - tick_h), (bx0, by_bot)], fill=bar_col, width=lw)
    odraw.line([(bx0, by_bot), (bx1, by_bot)], fill=bar_col, width=lw)
    odraw.line([(bx1, by_bot - tick_h), (bx1, by_bot)], fill=bar_col, width=lw)

    ov_np = np.asarray(overlay, dtype=np.uint8)
    alpha = (ov_np[:, :, 3:4].astype(np.float32)) / 255.0
    ov_bgr = ov_np[:, :, 2::-1].astype(np.float32)
    roi = main_bgr[y0:y1, x0:x1].astype(np.float32)
    main_bgr[y0:y1, x0:x1] = np.clip(roi * (1.0 - alpha) + ov_bgr * alpha, 0, 255).astype(np.uint8)
    return main_bgr


def render_diff_preview(
    target_fg_mask: np.ndarray,
    poly_fg_mask: np.ndarray,
    width: int,
    height: int,
) -> Image.Image:
    """Render a compact TP/FN/FP comparison thumbnail (RGB PIL Image)."""
    t = target_fg_mask.astype(np.uint8)
    p = poly_fg_mask.astype(np.uint8)
    if t.shape != (height, width):
        t = cv2.resize(t, (width, height), interpolation=cv2.INTER_NEAREST)
    if p.shape != (height, width):
        p = cv2.resize(p, (width, height), interpolation=cv2.INTER_NEAREST)
    tb = t > 0
    pb = p > 0

    rgb = np.full((height, width, 3), (20, 26, 38), dtype=np.uint8)
    rgb[tb & ~pb] = (239, 83, 102)  # Missed target (coral)
    rgb[~tb & pb] = (77, 166, 255)  # Polygon overflow (sky blue)
    rgb[tb & pb] = (92, 230, 160)  # Exact match (mint)
    return Image.fromarray(rgb, mode="RGB")


def _truncate_text(
    draw: ImageDraw.ImageDraw,
    text: str,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    max_width: int,
) -> str:
    if draw.textlength(text, font=font) <= max_width:
        return text
    cur = text
    while len(cur) > 1 and draw.textlength(cur + "…", font=font) > max_width:
        cur = cur[:-1]
    return cur + "…"


class HudComposer:
    """Compose a 4:3 main canvas + side HUD panel (1280x720 at 720p, 3840x2160 at 4K)."""

    def __init__(
        self,
        lookup: PostalLookup,
        minimap_png: Path | None = None,
        panel_width: int = 320,
        height: int = 720,
    ) -> None:
        self.lookup = lookup
        self.panel_width = panel_width
        self.height = height
        self.main_width = panel_width * 3
        self.s = height / 720.0
        s = self.s

        self.minimap_w = panel_width - round(28 * s)
        self.minimap_h = round(212 * s)

        loaded_minimap: Image.Image | None = None
        if minimap_png is not None and minimap_png.exists():
            img = Image.open(minimap_png).convert("RGB")
            # Only reuse pre-baked PNG if its resolution is already >= target minimap size
            if img.width >= self.minimap_w and img.height >= self.minimap_h:
                loaded_minimap = img.resize(
                    (self.minimap_w, self.minimap_h), Image.Resampling.BILINEAR
                )

        if loaded_minimap is not None:
            self._minimap_base = loaded_minimap
        else:
            centroids = lookup.iter_centroids()
            if centroids:
                arr = render_japan_minimap_array(
                    centroids, width=self.minimap_w, height=self.minimap_h
                )
                self._minimap_base = Image.fromarray(arr, mode="RGB")
            else:
                self._minimap_base = Image.new(
                    "RGB", (self.minimap_w, self.minimap_h), color=(20, 26, 38)
                )

        self._visited_canvas = self._minimap_base.copy()
        self._visited_draw = ImageDraw.Draw(self._visited_canvas)
        self._last_visited_len = 0

        self.f_tag = _load_font(max(10, round(12 * s)), bold=True)
        self.f_code = _load_font(max(18, round(28 * s)), bold=True)
        self.f_title = _load_font(max(14, round(18 * s)), bold=True)
        self.f_body = _load_font(max(11, round(14 * s)), bold=False)
        self.f_body_bold = _load_font(max(11, round(14 * s)), bold=True)
        self.f_small = _load_font(max(9, round(12 * s)), bold=False)
        self.f_micro = _load_font(max(8, round(10.5 * s)), bold=False)
        self.f_tiny = _load_font(max(8, round(8.5 * s)), bold=False)

    def _px(self, v: float) -> int:
        return round(v * self.s)

    def _new_panel(self) -> tuple[Image.Image, ImageDraw.ImageDraw]:
        img = Image.new("RGB", (self.panel_width, self.height), color=(15, 19, 28))
        draw = ImageDraw.Draw(img)
        # Subtle left divider line
        draw.line([(0, 0), (0, self.height)], fill=(45, 56, 78), width=max(2, self._px(2)))
        return img, draw

    def _draw_header(
        self,
        draw: ImageDraw.ImageDraw,
        subtitle: str,
        frame_idx: int,
        pts_sec: float,
        total_frames: int,
        fps_label: str | None = None,
    ) -> int:
        px = self._px
        draw.text(
            (px(16), px(12)),
            "BAD APPLE!! × 郵便番号 / Postal Codes",
            fill=(138, 164, 200),
            font=self.f_tag,
        )
        draw.text((px(16), px(30)), subtitle, fill=(238, 242, 248), font=self.f_body_bold)
        mins = int(pts_sec // 60)
        secs = pts_sec - mins * 60
        prefix = "SRC" if fps_label else "FRAME"
        tc = f"{prefix} {frame_idx:04d}/{total_frames:04d}   {mins:02d}:{secs:05.2f}"
        if fps_label:
            tc += f"   {fps_label}"
        draw.text((px(16), px(52)), tc, fill=(140, 154, 178), font=self.f_small)
        draw.line(
            [(px(16), px(72)), (self.panel_width - px(16), px(72))],
            fill=(38, 48, 66),
            width=max(1, px(1)),
        )
        return px(82)

    def _draw_compass(
        self,
        draw: ImageDraw.ImageDraw,
        cx: int,
        cy: int,
        radius: int,
        angle_deg: float,
    ) -> None:
        px = self._px
        draw.ellipse(
            [cx - radius, cy - radius, cx + radius, cy + radius],
            fill=(24, 31, 45),
            outline=(68, 86, 114),
            width=max(2, px(1.5)),
        )
        # North points straight up when angle_deg == 0, rotates clockwise with polygon
        rad = math.radians(angle_deg - 90.0)
        tip_x = cx + (radius - px(6)) * math.cos(rad)
        tip_y = cy + (radius - px(6)) * math.sin(rad)
        tail_x = cx - (radius * 0.45) * math.cos(rad)
        tail_y = cy - (radius * 0.45) * math.sin(rad)
        lw = max(2, px(2.5))
        draw.line([(tail_x, tail_y), (cx, cy)], fill=(120, 138, 165), width=lw)
        draw.line([(cx, cy), (tip_x, tip_y)], fill=(244, 78, 92), width=lw)
        dot_r = max(2, px(3))
        draw.ellipse([cx - dot_r, cy - dot_r, cx + dot_r, cy + dot_r], fill=(235, 240, 248))
        n_x = cx + (radius - px(13)) * math.cos(rad) - px(4)
        n_y = cy + (radius - px(13)) * math.sin(rad) - px(6)
        draw.text((n_x, n_y), "N", fill=(255, 196, 108), font=self.f_tag)

    def _finalize(self, main_bgr: np.ndarray, panel_img: Image.Image) -> np.ndarray:
        panel_rgb = np.asarray(panel_img, dtype=np.uint8)
        panel_bgr = panel_rgb[:, :, ::-1]
        if main_bgr.shape[:2] != (self.height, self.main_width):
            main_bgr = cv2.resize(
                main_bgr, (self.main_width, self.height), interpolation=cv2.INTER_AREA
            )
        return np.hstack([main_bgr, panel_bgr])

    def _get_minimap_with_visited(
        self, visited_coords: list[tuple[float, float]] | None
    ) -> Image.Image:
        if not visited_coords:
            return self._minimap_base
        n = len(visited_coords)
        if n < self._last_visited_len:
            self._visited_canvas = self._minimap_base.copy()
            self._visited_draw = ImageDraw.Draw(self._visited_canvas)
            self._last_visited_len = 0

        if n > self._last_visited_len:
            r = max(1, round(1.3 * self.s))
            for lon, lat in visited_coords[self._last_visited_len :]:
                if not (
                    MINIMAP_LON_MIN <= lon <= MINIMAP_LON_MAX
                    and MINIMAP_LAT_MIN <= lat <= MINIMAP_LAT_MAX
                ):
                    continue
                px_m, py_m = project_lonlat_to_minimap(lon, lat, self.minimap_w, self.minimap_h)
                self._visited_draw.ellipse(
                    [px_m - r, py_m - r, px_m + r, py_m + r],
                    fill=(72, 198, 214),
                )
            self._last_visited_len = n
        return self._visited_canvas.copy()

    def compose_single_polygon_frame(
        self,
        main_bgr: np.ndarray,
        frame_idx: int,
        pts_sec: float,
        total_frames: int,
        area_id: int | None,
        postal_code: str | None = None,
        iou: float = 0.0,
        angle_deg: float = 0.0,
        fg_color: int = 255,
        num_parts: int = 1,
        frame_width_m: float | None = None,
        diff_preview: Image.Image | None = None,
        visited_coords: list[tuple[float, float]] | None = None,
        recent_trail: list[tuple[float, float]] | None = None,
        unique_areas_seen: int | None = None,
        total_unique_areas: int | None = None,
        prefs_seen: int | None = None,
        cumulative_pop: float | None = None,
        fps_label: str | None = None,
    ) -> np.ndarray:
        """Compose single-polygon HUD frame (1280x720 or 3840x2160)."""
        px = self._px
        panel, draw = self._new_panel()
        y = self._draw_header(
            draw,
            "1郵便番号再現モード / 1 Postal Code",
            frame_idx,
            pts_sec,
            total_frames,
            fps_label=fps_label,
        )

        info: PostalInfo | None = None
        if area_id is not None:
            info = self.lookup.lookup_area_id(area_id)
        if info is None and postal_code:
            info = self.lookup.lookup(postal_code)

        map_x0 = px(14)
        map_y0 = px(398)

        if info is None:
            draw.text(
                (px(16), y + px(14)),
                "（単色フレーム / Blank Frame）",
                fill=(130, 142, 165),
                font=self.f_body,
            )
            minimap_img = self._get_minimap_with_visited(visited_coords)
            panel.paste(minimap_img, (map_x0, map_y0))
            draw.rectangle(
                [map_x0, map_y0, map_x0 + self.minimap_w, map_y0 + self.minimap_h],
                outline=(50, 64, 88),
                width=max(1, px(1)),
            )
            self._draw_footer_stats(
                draw,
                unique_areas_seen=unique_areas_seen,
                total_unique_areas=total_unique_areas,
                prefs_seen=prefs_seen,
                cumulative_pop=cumulative_pop,
            )
            return self._finalize(main_bgr, panel)

        # Postcode, Address, Enclave Badge, and 2x2 Population/Area/Scale Card
        card_h = px(170)
        draw.rounded_rectangle(
            [px(14), y, self.panel_width - px(14), y + card_h],
            radius=px(10),
            fill=(24, 31, 45),
            outline=(52, 66, 92),
            width=max(1, px(1)),
        )
        draw.text(
            (px(24), y + px(10)), f"〒{info.postal_code_fmt}", fill=(92, 214, 255), font=self.f_code
        )

        if num_parts >= 2:
            badge_txt = f"飛び地/Parts ×{num_parts}"
            bw = int(math.ceil(draw.textlength(badge_txt, font=self.f_micro))) + px(12)
            bx1 = self.panel_width - px(24)
            bx0 = bx1 - bw
            by0 = y + px(13)
            by1 = by0 + px(21)
            draw.rounded_rectangle(
                [bx0, by0, bx1, by1],
                radius=px(6),
                fill=(66, 46, 20),
                outline=(245, 178, 66),
                width=max(1, px(1)),
            )
            draw.text(
                (bx0 + px(6), by0 + px(4)), badge_txt, fill=(255, 212, 118), font=self.f_micro
            )

        # Address (full card width) + Town with English prefecture subtitle
        addr_line = info.short_address
        en_pref = info.pref_name_en
        en_w = draw.textlength(en_pref, font=self.f_small)
        draw.text(
            (px(24), y + px(48)),
            _truncate_text(draw, addr_line, self.f_title, self.panel_width - px(48)),
            fill=(242, 246, 252),
            font=self.f_title,
        )
        draw.text(
            (px(24), y + px(73)),
            _truncate_text(
                draw,
                info.display_town,
                self.f_body,
                max(px(80), self.panel_width - px(58) - int(en_w)),
            ),
            fill=(186, 198, 220),
            font=self.f_body,
        )
        draw.text(
            (self.panel_width - px(24) - en_w, y + px(75)),
            en_pref,
            fill=(140, 168, 204),
            font=self.f_small,
        )
        draw.line(
            [(px(24), y + px(96)), (self.panel_width - px(24), y + px(96))],
            fill=(42, 54, 76),
            width=max(1, px(1)),
        )

        # 2x2 Grid inside card: Pop / Density / Area / Frame Width
        col1_x = px(24)
        col2_x = px(170)
        row1_y = y + px(102)
        row2_y = y + px(134)

        pop_val = info.population_est
        if pop_val is None:
            pop_str = "— 人"
            pop_col = (180, 192, 212)
        elif pop_val <= 0:
            pop_str = "0 (常住0 / Zero)"
            pop_col = (255, 142, 128)
        else:
            pop_str = f"{pop_val:,.0f} 人"
            pop_col = (132, 238, 184)

        dens_val = info.population_density_km2
        dens_str = f"{dens_val:,.0f} 人/km²" if dens_val is not None else "—"
        area_str = format_area_jp(info.area_m2)
        width_str = format_distance_m(frame_width_m) if frame_width_m is not None else "—"

        draw.text((col1_x, row1_y), "推計人口 / Est. Pop.", fill=(138, 154, 180), font=self.f_micro)
        draw.text((col1_x, row1_y + px(13)), pop_str, fill=pop_col, font=self.f_body_bold)

        draw.text((col2_x, row1_y), "密度 / Density", fill=(138, 154, 180), font=self.f_micro)
        draw.text((col2_x, row1_y + px(13)), dens_str, fill=(216, 226, 242), font=self.f_body_bold)

        draw.text((col1_x, row2_y), "面積 / Area", fill=(138, 154, 180), font=self.f_micro)
        draw.text((col1_x, row2_y + px(13)), area_str, fill=(216, 226, 242), font=self.f_body_bold)

        draw.text((col2_x, row2_y), "画面幅 / Width", fill=(138, 154, 180), font=self.f_micro)
        draw.text((col2_x, row2_y + px(13)), width_str, fill=(134, 214, 255), font=self.f_body_bold)

        # Row 2: IoU + Diff Mini-Preview + North Compass
        y_mid = y + card_h + px(10)
        draw.text((px(16), y_mid), "一致度 / IoU", fill=(150, 165, 190), font=self.f_small)
        draw.text(
            (px(16), y_mid + px(17)), f"{iou * 100:.1f}%", fill=(116, 232, 168), font=self.f_title
        )
        bar_w = px(114) if diff_preview is not None else px(175)
        draw.rounded_rectangle(
            [px(16), y_mid + px(44), px(16) + bar_w, y_mid + px(53)],
            radius=px(4),
            fill=(35, 44, 62),
        )
        fill_w = max(px(4), int(bar_w * min(max(iou, 0.0), 1.0)))
        bar_col = (84, 222, 148) if iou >= 0.8 else (246, 192, 76) if iou >= 0.65 else (238, 98, 98)
        draw.rounded_rectangle(
            [px(16), y_mid + px(44), px(16) + fill_w, y_mid + px(53)],
            radius=px(4),
            fill=bar_col,
        )
        draw.text(
            (px(16), y_mid + px(62)),
            f"回転 / Rot: {angle_deg:5.1f}°",
            fill=(170, 184, 208),
            font=self.f_small,
        )
        fg_label = "白 (Wht)" if fg_color >= 128 else "黒 (Blk)"
        draw.text(
            (px(16), y_mid + px(80)),
            f"前景 / FG: {fg_label}",
            fill=(146, 160, 186),
            font=self.f_small,
        )

        if diff_preview is not None:
            diff_x = px(142)
            diff_w = px(82)
            diff_h = px(62)
            draw.text((diff_x, y_mid), "差分 / Diff", fill=(150, 165, 190), font=self.f_micro)
            resized_diff = diff_preview.resize((diff_w, diff_h), Image.Resampling.NEAREST)
            panel.paste(resized_diff, (diff_x, y_mid + px(15)))
            draw.rectangle(
                [diff_x, y_mid + px(15), diff_x + diff_w, y_mid + px(15) + diff_h],
                outline=(54, 68, 94),
                width=max(1, px(1)),
            )
            ly = y_mid + px(81)
            ly_en = y_mid + px(95)
            sq = max(4, px(5))
            legend_items = [
                ((92, 230, 160), "一致", "Match"),
                ((239, 83, 102), "不足", "Miss"),
                ((77, 166, 255), "超過", "Over"),
            ]
            for idx, (col, jp_lbl, en_lbl) in enumerate(legend_items):
                lx = diff_x + idx * px(31)
                draw.rectangle([lx, ly + px(2), lx + sq, ly + px(2) + sq], fill=col)
                draw.text((lx + sq + px(2), ly), jp_lbl, fill=(176, 190, 214), font=self.f_micro)
                draw.text((lx + sq + px(2), ly_en), en_lbl, fill=(132, 148, 174), font=self.f_tiny)

        self._draw_compass(draw, self.panel_width - px(46), y_mid + px(48), px(30), angle_deg)

        # Japan minimap with cumulative visited dots + fading recent trail + current pin
        y_map = y_mid + px(114)
        draw.text(
            (px(16), y_map),
            f"位置 / Location ({info.origin_lat:.2f}°N, {info.origin_lon:.2f}°E)",
            fill=(150, 165, 190),
            font=self.f_small,
        )
        map_y0 = y_map + px(20)
        minimap_img = self._get_minimap_with_visited(visited_coords)
        panel.paste(minimap_img, (map_x0, map_y0))
        draw.rectangle(
            [map_x0, map_y0, map_x0 + self.minimap_w, map_y0 + self.minimap_h],
            outline=(50, 64, 88),
            width=max(1, px(1)),
        )

        # Draw recent movement trail
        if recent_trail and len(recent_trail) >= 2:
            pts: list[tuple[float, float]] = []
            for lon, lat in recent_trail:
                if (
                    MINIMAP_LON_MIN <= lon <= MINIMAP_LON_MAX
                    and MINIMAP_LAT_MIN <= lat <= MINIMAP_LAT_MAX
                ):
                    tx, ty = project_lonlat_to_minimap(lon, lat, self.minimap_w, self.minimap_h)
                    pts.append((map_x0 + tx, map_y0 + ty))
            for i in range(1, len(pts)):
                fade = i / max(len(pts) - 1, 1)
                col = (
                    int(90 + 165 * fade),
                    int(160 + 60 * fade),
                    int(210 - 110 * fade),
                )
                draw.line([pts[i - 1], pts[i]], fill=col, width=max(1, px(1.5)))

        px_cur, py_cur = project_lonlat_to_minimap(
            info.origin_lon, info.origin_lat, self.minimap_w, self.minimap_h
        )
        mx = map_x0 + px_cur
        my = map_y0 + py_cur
        r_out = px(9)
        r_in = px(4)
        draw.ellipse(
            [mx - r_out, my - r_out, mx + r_out, my + r_out],
            outline=(255, 92, 108),
            width=max(2, px(2)),
        )
        draw.ellipse([mx - r_in, my - r_in, mx + r_in, my + r_in], fill=(255, 226, 92))

        self._draw_footer_stats(
            draw,
            unique_areas_seen=unique_areas_seen,
            total_unique_areas=total_unique_areas,
            prefs_seen=prefs_seen,
            cumulative_pop=cumulative_pop,
        )
        return self._finalize(main_bgr, panel)

    def _draw_footer_stats(
        self,
        draw: ImageDraw.ImageDraw,
        unique_areas_seen: int | None,
        total_unique_areas: int | None,
        prefs_seen: int | None,
        cumulative_pop: float | None,
    ) -> None:
        px = self._px
        strip_y0 = px(620)
        strip_y1 = px(664)
        draw.rounded_rectangle(
            [px(14), strip_y0, self.panel_width - px(14), strip_y1],
            radius=px(8),
            fill=(22, 28, 40),
            outline=(44, 56, 78),
            width=max(1, px(1)),
        )
        if unique_areas_seen is not None and total_unique_areas is not None:
            area_txt = f"登場エリア / Areas {unique_areas_seen:,}/{total_unique_areas:,}"
        elif unique_areas_seen is not None:
            area_txt = f"登場エリア / Areas {unique_areas_seen:,}"
        else:
            area_txt = "全国郵便番号 / Japan Postcodes"

        pref_txt = f"都道府県 / Pref {prefs_seen}/47" if prefs_seen is not None else ""
        pop_txt = (
            f"累計推計人口 / Est. Pop: {cumulative_pop:,.0f}" if cumulative_pop is not None else ""
        )

        draw.text((px(20), strip_y0 + px(8)), area_txt, fill=(140, 218, 255), font=self.f_micro)
        if pref_txt:
            pw = draw.textlength(pref_txt, font=self.f_micro)
            draw.text(
                (self.panel_width - px(20) - pw, strip_y0 + px(8)),
                pref_txt,
                fill=(136, 232, 184),
                font=self.f_micro,
            )
        if pop_txt:
            draw.text((px(20), strip_y0 + px(25)), pop_txt, fill=(210, 222, 240), font=self.f_micro)

        draw.text(
            (px(16), px(674)),
            "相似変換のみ（反転なし） / Similarity Only (No Flip)",
            fill=(114, 130, 156),
            font=self.f_micro,
        )
        draw.text(
            (px(16), px(693)),
            "地図: 国土地理院(加工)  境界/人口: e-Stat(2020)・日本郵便",
            fill=(96, 112, 138),
            font=self.f_micro,
        )

    def compose_fixed_map_frame(
        self,
        main_bgr: np.ndarray,
        frame_idx: int,
        pts_sec: float,
        total_frames: int,
        region_title: str,
        lit_count: int,
        total_count: int,
        sample_area_ids: list[int],
        region_bbox_lonlat: tuple[float, float, float, float],
        footer_note: str = "固定地図モード（実在位置のまま明滅）",
    ) -> np.ndarray:
        """Compose 1280x720 frame for Phase 2 fixed-map postcode-highlighting mode."""
        panel, draw = self._new_panel()
        y = self._draw_header(draw, region_title, frame_idx, pts_sec, total_frames)

        ratio = lit_count / max(total_count, 1)
        draw.rounded_rectangle(
            [16, y, self.panel_width - 16, y + 76],
            radius=10,
            fill=(24, 31, 45),
            outline=(52, 66, 92),
            width=1,
        )
        draw.text((28, y + 10), "点灯中の郵便番号エリア", fill=(150, 165, 190), font=self.f_small)
        draw.text(
            (28, y + 30),
            f"{lit_count:,} / {total_count:,} ({ratio * 100:.1f}%)",
            fill=(92, 214, 255),
            font=self.f_title,
        )

        # Sample lit postcodes list (keep clear gap above minimap)
        map_y0 = self.height - self.minimap_h - 36
        y_list = y + 88
        draw.text((18, y_list), "主な点灯エリア（例）", fill=(150, 165, 190), font=self.f_small)
        cur_y = y_list + 22
        for aid in sample_area_ids[:5]:
            if cur_y + 42 > map_y0 - 8:
                break
            info = self.lookup.lookup_area_id(aid)
            if info is None:
                continue
            draw.rounded_rectangle(
                [16, cur_y, self.panel_width - 16, cur_y + 42],
                radius=6,
                fill=(22, 28, 40),
                outline=(40, 50, 70),
                width=1,
            )
            draw.text(
                (24, cur_y + 4), f"〒{info.postal_code_fmt}", fill=(120, 224, 255), font=self.f_tag
            )
            draw.text(
                (24, cur_y + 21),
                _truncate_text(draw, info.full_address, self.f_small, self.panel_width - 48),
                fill=(210, 220, 236),
                font=self.f_small,
            )
            cur_y += 46

        # Japan minimap highlighting region box
        panel.paste(self._minimap_base, (18, map_y0))
        draw.rectangle(
            [18, map_y0, 18 + self.minimap_w, map_y0 + self.minimap_h],
            outline=(50, 64, 88),
            width=1,
        )
        lon0, lat0, lon1, lat1 = region_bbox_lonlat
        x0, y1 = project_lonlat_to_minimap(lon0, lat0, self.minimap_w, self.minimap_h)
        x1, y0 = project_lonlat_to_minimap(lon1, lat1, self.minimap_w, self.minimap_h)
        cx = 18 + 0.5 * (x0 + x1)
        cy = map_y0 + 0.5 * (y0 + y1)
        draw.rectangle(
            [
                18 + min(x0, x1) - 3,
                map_y0 + min(y0, y1) - 3,
                18 + max(x0, x1) + 3,
                map_y0 + max(y0, y1) + 3,
            ],
            outline=(255, 196, 82),
            width=2,
        )
        draw.ellipse([cx - 3, cy - 3, cx + 3, cy + 3], fill=(255, 92, 108))
        draw.text(
            (18, self.height - 26),
            footer_note,
            fill=(102, 118, 142),
            font=self.f_small,
        )
        return self._finalize(main_bgr, panel)
