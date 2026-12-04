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
    Path(r"C:\Windows\Fonts\BIZ-UDGothicB.ttc"),
    Path(r"C:\Windows\Fonts\meiryob.ttc"),
    Path(r"C:\Windows\Fonts\YuGothB.ttc"),
    Path(r"C:\Windows\Fonts\msgothic.ttc"),
]
_FONT_CANDIDATES_REG = [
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

    # Dilate slightly once to connect dense rural gaps cleanly
    land_mask = (canvas[:, :, 0] > 40).astype(np.uint8)
    dilated = cv2.dilate(land_mask, np.ones((2, 2), dtype=np.uint8), iterations=1)
    out = np.full((height, width, 3), (20, 26, 38), dtype=np.uint8)
    out[dilated > 0] = (64, 84, 110)
    out[land_mask > 0] = (106, 134, 168)

    out_png.parent.mkdir(parents=True, exist_ok=True)
    # Save RGB via PIL
    Image.fromarray(out, mode="RGB").save(out_png)
    return out_png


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
    """Compose a 1280x720 frame from a 960x720 main canvas + 320x720 HUD panel."""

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
        self.minimap_w = panel_width - 36
        self.minimap_h = 220

        if minimap_png is not None and minimap_png.exists():
            self._minimap_base = (
                Image.open(minimap_png)
                .convert("RGB")
                .resize((self.minimap_w, self.minimap_h), Image.Resampling.BILINEAR)
            )
        else:
            self._minimap_base = Image.new(
                "RGB", (self.minimap_w, self.minimap_h), color=(20, 26, 38)
            )

        self.f_tag = _load_font(13, bold=True)
        self.f_code = _load_font(30, bold=True)
        self.f_title = _load_font(20, bold=True)
        self.f_body = _load_font(15, bold=False)
        self.f_body_bold = _load_font(15, bold=True)
        self.f_small = _load_font(13, bold=False)

    def _new_panel(self) -> tuple[Image.Image, ImageDraw.ImageDraw]:
        img = Image.new("RGB", (self.panel_width, self.height), color=(15, 19, 28))
        draw = ImageDraw.Draw(img)
        # Subtle left divider line
        draw.line([(0, 0), (0, self.height)], fill=(45, 56, 78), width=2)
        return img, draw

    def _draw_header(
        self,
        draw: ImageDraw.ImageDraw,
        subtitle: str,
        frame_idx: int,
        pts_sec: float,
        total_frames: int,
    ) -> int:
        draw.text((18, 16), "BAD APPLE!! × 郵便番号", fill=(138, 164, 200), font=self.f_tag)
        draw.text((18, 36), subtitle, fill=(238, 242, 248), font=self.f_body_bold)
        mins = int(pts_sec // 60)
        secs = pts_sec - mins * 60
        tc = f"FRAME {frame_idx:04d}/{total_frames:04d}   {mins:02d}:{secs:05.2f}"
        draw.text((18, 60), tc, fill=(140, 154, 178), font=self.f_small)
        draw.line([(18, 84), (self.panel_width - 18, 84)], fill=(38, 48, 66), width=1)
        return 96

    def _draw_compass(
        self,
        draw: ImageDraw.ImageDraw,
        cx: int,
        cy: int,
        radius: int,
        angle_deg: float,
    ) -> None:
        draw.ellipse(
            [cx - radius, cy - radius, cx + radius, cy + radius],
            fill=(24, 31, 45),
            outline=(68, 86, 114),
            width=2,
        )
        # North points straight up when angle_deg == 0, rotates clockwise with polygon
        rad = math.radians(angle_deg - 90.0)
        tip_x = cx + (radius - 6) * math.cos(rad)
        tip_y = cy + (radius - 6) * math.sin(rad)
        tail_x = cx - (radius * 0.45) * math.cos(rad)
        tail_y = cy - (radius * 0.45) * math.sin(rad)
        draw.line([(tail_x, tail_y), (cx, cy)], fill=(120, 138, 165), width=3)
        draw.line([(cx, cy), (tip_x, tip_y)], fill=(244, 78, 92), width=3)
        draw.ellipse([cx - 3, cy - 3, cx + 3, cy + 3], fill=(235, 240, 248))
        n_x = cx + (radius - 13) * math.cos(rad) - 4
        n_y = cy + (radius - 13) * math.sin(rad) - 7
        draw.text((n_x, n_y), "N", fill=(255, 196, 108), font=self.f_tag)

    def _finalize(self, main_bgr: np.ndarray, panel_img: Image.Image) -> np.ndarray:
        panel_rgb = np.asarray(panel_img, dtype=np.uint8)
        panel_bgr = panel_rgb[:, :, ::-1]
        if main_bgr.shape[:2] != (self.height, 960):
            main_bgr = cv2.resize(main_bgr, (960, self.height), interpolation=cv2.INTER_AREA)
        return np.hstack([main_bgr, panel_bgr])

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
    ) -> np.ndarray:
        """Compose 1280x720 frame for single-polygon matching mode."""
        panel, draw = self._new_panel()
        y = self._draw_header(draw, "1ポリゴン再現モード", frame_idx, pts_sec, total_frames)

        info: PostalInfo | None = None
        if area_id is not None:
            info = self.lookup.lookup_area_id(area_id)
        if info is None and postal_code:
            info = self.lookup.lookup(postal_code)

        if info is None:
            draw.text(
                (18, y + 12), "（単色フレーム / 配置なし）", fill=(130, 142, 165), font=self.f_body
            )
            panel.paste(self._minimap_base, (18, 430))
            draw.text(
                (18, 666),
                "地図データ: 日本郵便・総務省統計局",
                fill=(95, 110, 134),
                font=self.f_small,
            )
            return self._finalize(main_bgr, panel)

        # Postcode & address card
        draw.rounded_rectangle(
            [16, y, self.panel_width - 16, y + 132],
            radius=10,
            fill=(24, 31, 45),
            outline=(52, 66, 92),
            width=1,
        )
        draw.text((28, y + 12), f"〒{info.postal_code_fmt}", fill=(92, 214, 255), font=self.f_code)
        draw.text(
            (28, y + 54),
            _truncate_text(draw, info.short_address, self.f_title, self.panel_width - 56),
            fill=(242, 246, 252),
            font=self.f_title,
        )
        draw.text(
            (28, y + 82),
            _truncate_text(draw, info.postal_town, self.f_body, self.panel_width - 56),
            fill=(186, 198, 220),
            font=self.f_body,
        )
        draw.text(
            (28, y + 106),
            f"面積 {info.area_km2:.2f} km²   前景: {'白' if fg_color == 255 else '黒'}",
            fill=(142, 158, 182),
            font=self.f_small,
        )

        # IoU bar + Compass row
        y_mid = y + 148
        draw.text((18, y_mid), "一致度 (IoU)", fill=(150, 165, 190), font=self.f_small)
        draw.text((18, y_mid + 20), f"{iou * 100:.1f}%", fill=(116, 232, 168), font=self.f_title)
        bar_w = 175
        draw.rounded_rectangle(
            [18, y_mid + 50, 18 + bar_w, y_mid + 60], radius=4, fill=(35, 44, 62)
        )
        fill_w = max(4, int(bar_w * min(max(iou, 0.0), 1.0)))
        bar_col = (84, 222, 148) if iou >= 0.8 else (246, 192, 76) if iou >= 0.65 else (238, 98, 98)
        draw.rounded_rectangle([18, y_mid + 50, 18 + fill_w, y_mid + 60], radius=4, fill=bar_col)
        draw.text(
            (18, y_mid + 70), f"回転角: {angle_deg:5.1f}°", fill=(170, 184, 208), font=self.f_small
        )

        self._draw_compass(draw, self.panel_width - 56, y_mid + 44, 34, angle_deg)

        # Japan minimap with pin
        y_map = y_mid + 102
        draw.text(
            (18, y_map),
            f"位置 ({info.origin_lat:.2f}°N, {info.origin_lon:.2f}°E)",
            fill=(150, 165, 190),
            font=self.f_small,
        )
        map_y0 = y_map + 22
        panel.paste(self._minimap_base, (18, map_y0))
        draw.rectangle(
            [18, map_y0, 18 + self.minimap_w, map_y0 + self.minimap_h],
            outline=(50, 64, 88),
            width=1,
        )
        px, py = project_lonlat_to_minimap(
            info.origin_lon, info.origin_lat, self.minimap_w, self.minimap_h
        )
        mx = 18 + px
        my = map_y0 + py
        draw.ellipse([mx - 9, my - 9, mx + 9, my + 9], outline=(255, 92, 108), width=2)
        draw.ellipse([mx - 4, my - 4, mx + 4, my + 4], fill=(255, 226, 92))

        draw.text(
            (18, self.height - 26),
            "等方相似変換のみ（鏡像反転なし）",
            fill=(102, 118, 142),
            font=self.f_small,
        )
        return self._finalize(main_bgr, panel)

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
