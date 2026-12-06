"""GSI Japan (seamlessphoto / pale / std) XYZ tile fetcher, atlas cache, and warp."""

from __future__ import annotations

import math
import threading
import urllib.error
import urllib.request
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from tqdm import tqdm

from bad_apple_postal.projection import invert_similarity_matrix, metres_per_degree

GSI_TILE_URL = "https://cyberjapandata.gsi.go.jp/xyz/{layer}/{z}/{x}/{y}.{ext}"
LAYER_EXT: dict[str, str] = {
    "seamlessphoto": "jpg",
    "pale": "png",
    "std": "png",
}
_USER_AGENT = "bad-apple-postal/0.1 (local research visualization; https://maps.gsi.go.jp/)"


def lonlat_to_tile_xy(lon: float, lat: float, zoom: int) -> tuple[float, float]:
    """Convert WGS84 (lon, lat) degrees to fractional Slippy Map XYZ tile coordinates."""
    n = float(1 << zoom)
    tx = (lon + 180.0) / 360.0 * n
    lat_rad = math.radians(max(min(lat, 85.05112878), -85.05112878))
    ty = (1.0 - math.asinh(math.tan(lat_rad)) / math.pi) * 0.5 * n
    return tx, ty


def compute_canonical_zoom(
    frame_width_m: float,
    lat_deg: float,
    target_tex_px: int = 448,
    min_zoom: int = 5,
    max_zoom: int = 18,
) -> int:
    """Select Web Mercator zoom level matching frame_width_m at ~target_tex_px resolution."""
    cos_lat = max(math.cos(math.radians(lat_deg)), 0.1)
    target_m_per_px = max(frame_width_m, 1.0) / max(target_tex_px, 64)
    z_float = math.log2(max(156543.03392 * cos_lat / target_m_per_px, 1.0))
    return max(min_zoom, min(max_zoom, int(math.floor(z_float))))


def fetch_gsi_tile(
    z: int,
    x: int,
    y: int,
    cache_dir: Path,
    layer: str = "seamlessphoto",
    timeout: float = 15.0,
    missing_tiles: set[tuple[str, int, int, int]] | None = None,
    lock: threading.Lock | None = None,
) -> np.ndarray | None:
    """Fetch and cache a 256x256 GSI XYZ tile as BGR uint8, returning None on 404/error."""
    ext = LAYER_EXT.get(layer, "jpg")
    tile_path = cache_dir / layer / str(z) / str(x) / f"{y}.{ext}"
    if tile_path.exists():
        img = cv2.imread(str(tile_path), cv2.IMREAD_COLOR)
        if img is not None and img.shape[:2] == (256, 256):
            return img

    key = (layer, z, x, y)
    if missing_tiles is not None:
        if lock is not None:
            with lock:
                if key in missing_tiles:
                    return None
        elif key in missing_tiles:
            return None

    url = GSI_TILE_URL.format(layer=layer, z=z, x=x, y=y, ext=ext)
    req = urllib.request.Request(url, headers={"User-Agent": _USER_AGENT})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read()
    except (urllib.error.URLError, TimeoutError, OSError):
        if missing_tiles is not None:
            if lock is not None:
                with lock:
                    missing_tiles.add(key)
            else:
                missing_tiles.add(key)
        return None

    arr = np.frombuffer(raw, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None or img.shape[:2] != (256, 256):
        if missing_tiles is not None:
            if lock is not None:
                with lock:
                    missing_tiles.add(key)
            else:
                missing_tiles.add(key)
        return None

    tile_path.parent.mkdir(parents=True, exist_ok=True)
    tile_path.write_bytes(raw)
    return img


def _fetch_tile_with_fallback(
    z: int,
    x: int,
    y: int,
    cache_dir: Path,
    layer: str = "seamlessphoto",
    missing_tiles: set[tuple[str, int, int, int]] | None = None,
    max_fallback_levels: int = 3,
    lock: threading.Lock | None = None,
) -> np.ndarray:
    img = fetch_gsi_tile(
        z,
        x,
        y,
        cache_dir=cache_dir,
        layer=layer,
        missing_tiles=missing_tiles,
        lock=lock,
    )
    if img is not None:
        return img

    # Recursively fall back up to max_fallback_levels coarser zoom levels
    for depth in range(1, max_fallback_levels + 1):
        pz = z - depth
        if pz < 2:
            break
        px = x >> depth
        py = y >> depth
        parent = fetch_gsi_tile(
            pz,
            px,
            py,
            cache_dir=cache_dir,
            layer=layer,
            missing_tiles=missing_tiles,
            lock=lock,
        )
        if parent is not None:
            scale = 1 << depth
            sub = 256 // scale
            qx = (x % scale) * sub
            qy = (y % scale) * sub
            quad = parent[qy : qy + sub, qx : qx + sub]
            return cv2.resize(quad, (256, 256), interpolation=cv2.INTER_LINEAR)

    # Dark ocean fallback when tile unavailable
    return np.full((256, 256, 3), (38, 26, 16), dtype=np.uint8)


def build_aerial_background(
    mat_out: np.ndarray,
    center_lonlat: tuple[float, float],
    width: int = 960,
    height: int = 720,
    cache_dir: Path = Path("artifacts/tiles"),
    zoom: int = 13,
    layer: str = "seamlessphoto",
    max_workers: int = 8,
) -> np.ndarray:
    """Warp GSI XYZ aerial tiles onto (width, height) pixel centers matching mat_out."""
    c_lon, c_lat = center_lonlat
    m_lon, m_lat = metres_per_degree(c_lat)
    inv = invert_similarity_matrix(mat_out)

    xs = np.arange(width, dtype=np.float64)
    ys = np.arange(height, dtype=np.float64)
    gx, gy = np.meshgrid(xs, ys)

    east_m = inv[0, 0] * gx + inv[0, 1] * gy + inv[0, 2]
    south_m = inv[1, 0] * gx + inv[1, 1] * gy + inv[1, 2]

    lon_grid = c_lon + east_m / m_lon
    lat_grid = c_lat - south_m / m_lat

    n = float(1 << zoom)
    tx_grid = (lon_grid + 180.0) / 360.0 * n
    lat_rad = np.radians(np.clip(lat_grid, -85.05112878, 85.05112878))
    ty_grid = (1.0 - np.arcsinh(np.tan(lat_rad)) / math.pi) * 0.5 * n

    tx_min = int(math.floor(float(tx_grid.min())))
    tx_max = int(math.floor(float(tx_grid.max())))
    ty_min = int(math.floor(float(ty_grid.min())))
    ty_max = int(math.floor(float(ty_grid.max())))

    nx = tx_max - tx_min + 1
    ny = ty_max - ty_min + 1
    mosaic = np.zeros((ny * 256, nx * 256, 3), dtype=np.uint8)

    coords = [(tx, ty) for ty in range(ty_min, ty_max + 1) for tx in range(tx_min, tx_max + 1)]
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        tiles = list(
            pool.map(
                lambda xy: _fetch_tile_with_fallback(zoom, xy[0], xy[1], cache_dir, layer),
                coords,
            )
        )

    for (tx, ty), tile_img in zip(coords, tiles, strict=True):
        ox = (tx - tx_min) * 256
        oy = (ty - ty_min) * 256
        mosaic[oy : oy + 256, ox : ox + 256] = tile_img

    map_x = ((tx_grid - tx_min) * 256.0 - 0.5).astype(np.float32)
    map_y = ((ty_grid - ty_min) * 256.0 - 0.5).astype(np.float32)
    return cv2.remap(
        mosaic,
        map_x,
        map_y,
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )


class SinglePolygonTileAtlas:
    """Prefetch and LRU-cache per-area GSI tile mosaics for fast per-frame texture warping."""

    def __init__(
        self,
        cache_dir: Path = Path("artifacts/tiles"),
        layer: str = "seamlessphoto",
        target_tex_px: int = 448,
        max_workers: int = 8,
        max_mosaic_cache: int = 32,
    ) -> None:
        self.cache_dir = Path(cache_dir)
        self.layer = layer
        self.target_tex_px = target_tex_px
        self.max_workers = max_workers
        self.max_mosaic_cache = max_mosaic_cache
        self._area_specs: dict[int, tuple[int, int, int, int, int]] = {}
        self._mosaic_cache: OrderedDict[int, tuple[int, int, int, np.ndarray]] = OrderedDict()
        self._missing_tiles: set[tuple[str, int, int, int]] = set()
        self._lock = threading.Lock()
        self._grid_cache: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}

    def _compute_tile_box(
        self,
        origin_lon: float,
        origin_lat: float,
        m_lon: float,
        m_lat: float,
        max_frame_width_m: float,
    ) -> tuple[int, int, int, int, int]:
        z = compute_canonical_zoom(max_frame_width_m, origin_lat, target_tex_px=self.target_tex_px)
        half_m = 0.65 * max_frame_width_m
        while True:
            lon0 = origin_lon - half_m / max(m_lon, 1.0)
            lon1 = origin_lon + half_m / max(m_lon, 1.0)
            lat0 = max(-85.0, origin_lat - half_m / max(m_lat, 1.0))
            lat1 = min(85.0, origin_lat + half_m / max(m_lat, 1.0))
            n = float(1 << z)
            max_tile = (1 << z) - 1
            tx_min = max(0, min(max_tile, int(math.floor((lon0 + 180.0) / 360.0 * n))))
            tx_max = max(0, min(max_tile, int(math.floor((lon1 + 180.0) / 360.0 * n))))
            ty_min = max(
                0,
                min(
                    max_tile,
                    int(
                        math.floor(
                            (1.0 - math.asinh(math.tan(math.radians(lat1))) / math.pi) * 0.5 * n
                        )
                    ),
                ),
            )
            ty_max = max(
                0,
                min(
                    max_tile,
                    int(
                        math.floor(
                            (1.0 - math.asinh(math.tan(math.radians(lat0))) / math.pi) * 0.5 * n
                        )
                    ),
                ),
            )
            if ((tx_max - tx_min + 1) <= 9 and (ty_max - ty_min + 1) <= 9) or z <= 5:
                return z, tx_min, ty_min, tx_max, ty_max
            z -= 1

    def prefetch_for_placements(
        self,
        placements: list[dict[str, Any]],
        areas_dict: dict[str, list[Any]],
        src_width: int = 480,
    ) -> None:
        """Compute canonical per-area tile boxes and prefetch missing tiles in parallel."""
        max_fw_by_aid: dict[int, float] = {}
        for p in placements:
            aid = int(p["area_id"])
            fw = float(src_width) / max(float(p["scale_px_per_m"]), 1e-6)
            prev = max_fw_by_aid.get(aid, 0.0)
            if fw > prev:
                max_fw_by_aid[aid] = fw

        ext = LAYER_EXT.get(self.layer, "jpg")
        to_fetch: set[tuple[int, int, int]] = set()
        for aid, max_fw in max_fw_by_aid.items():
            o_lon = float(areas_dict["origin_lon"][aid])
            o_lat = float(areas_dict["origin_lat"][aid])
            m_lon, m_lat = metres_per_degree(o_lat)
            z, tx_min, ty_min, tx_max, ty_max = self._compute_tile_box(
                o_lon, o_lat, m_lon, m_lat, max_fw
            )
            self._area_specs[aid] = (z, tx_min, ty_min, tx_max, ty_max)
            for ty in range(ty_min, ty_max + 1):
                for tx in range(tx_min, tx_max + 1):
                    tile_path = self.cache_dir / self.layer / str(z) / str(tx) / f"{ty}.{ext}"
                    if not tile_path.exists():
                        to_fetch.add((z, tx, ty))

        if not to_fetch:
            return

        sorted_tiles = sorted(to_fetch)
        with ThreadPoolExecutor(max_workers=self.max_workers) as pool:
            list(
                tqdm(
                    pool.map(
                        lambda zxy: fetch_gsi_tile(
                            zxy[0],
                            zxy[1],
                            zxy[2],
                            cache_dir=self.cache_dir,
                            layer=self.layer,
                            missing_tiles=self._missing_tiles,
                            lock=self._lock,
                        ),
                        sorted_tiles,
                    ),
                    total=len(sorted_tiles),
                    desc=f"Prefetching GSI {self.layer} tiles",
                )
            )

    def _get_mosaic(
        self,
        area_id: int,
        origin_lon: float,
        origin_lat: float,
        frame_width_m: float,
    ) -> tuple[int, int, int, np.ndarray]:
        cached = self._mosaic_cache.get(area_id)
        if cached is not None:
            self._mosaic_cache.move_to_end(area_id)
            return cached

        spec = self._area_specs.get(area_id)
        if spec is None:
            m_lon, m_lat = metres_per_degree(origin_lat)
            spec = self._compute_tile_box(origin_lon, origin_lat, m_lon, m_lat, frame_width_m)
            self._area_specs[area_id] = spec

        z, tx_min, ty_min, tx_max, ty_max = spec
        nx = tx_max - tx_min + 1
        ny = ty_max - ty_min + 1
        mosaic = np.zeros((ny * 256, nx * 256, 3), dtype=np.uint8)
        for ty in range(ty_min, ty_max + 1):
            oy = (ty - ty_min) * 256
            for tx in range(tx_min, tx_max + 1):
                ox = (tx - tx_min) * 256
                mosaic[oy : oy + 256, ox : ox + 256] = _fetch_tile_with_fallback(
                    z,
                    tx,
                    ty,
                    cache_dir=self.cache_dir,
                    layer=self.layer,
                    missing_tiles=self._missing_tiles,
                    max_fallback_levels=3,
                    lock=self._lock,
                )

        entry = (z, tx_min, ty_min, mosaic)
        self._mosaic_cache[area_id] = entry
        if len(self._mosaic_cache) > self.max_mosaic_cache:
            self._mosaic_cache.popitem(last=False)
        return entry

    def warp_frame_texture(
        self,
        area_id: int,
        mat_tex: np.ndarray,
        tex_w: int,
        tex_h: int,
        origin_lon: float,
        origin_lat: float,
    ) -> np.ndarray:
        """Warp cached per-area GSI mosaic onto (tex_w, tex_h) matching mat_tex."""
        scale_tex = max(math.hypot(float(mat_tex[0, 0]), float(mat_tex[1, 0])), 1e-6)
        frame_width_m = float(tex_w) / scale_tex
        z, tx_min, ty_min, mosaic = self._get_mosaic(area_id, origin_lon, origin_lat, frame_width_m)

        grid = self._grid_cache.get((tex_w, tex_h))
        if grid is None:
            xs = np.arange(tex_w, dtype=np.float64)
            ys = np.arange(tex_h, dtype=np.float64)
            grid = np.meshgrid(xs, ys)
            self._grid_cache[(tex_w, tex_h)] = grid
        gx, gy = grid

        m_lon, m_lat = metres_per_degree(origin_lat)
        inv = invert_similarity_matrix(mat_tex)
        east_m = inv[0, 0] * gx + inv[0, 1] * gy + inv[0, 2]
        south_m = inv[1, 0] * gx + inv[1, 1] * gy + inv[1, 2]

        lon_grid = origin_lon + east_m / m_lon
        lat_grid = origin_lat - south_m / m_lat

        n = float(1 << z)
        tx_grid = (lon_grid + 180.0) / 360.0 * n
        lat_rad = np.radians(np.clip(lat_grid, -85.05112878, 85.05112878))
        ty_grid = (1.0 - np.arcsinh(np.tan(lat_rad)) / math.pi) * 0.5 * n

        map_x = ((tx_grid - tx_min) * 256.0 - 0.5).astype(np.float32)
        map_y = ((ty_grid - ty_min) * 256.0 - 0.5).astype(np.float32)
        return cv2.remap(
            mosaic,
            map_x,
            map_y,
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )


def composite_subtle_map_canvas(
    mask_bool: np.ndarray,
    fg_color: int,
    bg_color: int,
    tex_bgr: np.ndarray,
    outline_polylines: list[np.ndarray] | None = None,
    fg_alpha: float = 0.18,
    bg_alpha: float = 0.08,
) -> np.ndarray:
    """Blend subtle CLAHE-enhanced map texture onto a high-contrast B&W polygon canvas."""
    h, w = mask_bool.shape
    gray = cv2.cvtColor(tex_bgr, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)
    if enhanced.shape != (h, w):
        enhanced = cv2.resize(enhanced, (w, h), interpolation=cv2.INTER_LINEAR)

    vals = np.arange(256, dtype=np.float32)
    if fg_color >= 128:
        fg_lut = np.clip(255.0 * (1.0 - fg_alpha) + vals * fg_alpha, 0, 255).astype(np.uint8)
        bg_lut = np.clip(vals * bg_alpha, 0, 255).astype(np.uint8)
    else:
        fg_lut = np.clip(vals * fg_alpha, 0, 255).astype(np.uint8)
        bg_lut = np.clip(255.0 * (1.0 - bg_alpha) + vals * bg_alpha, 0, 255).astype(np.uint8)

    fg_plane = cv2.LUT(enhanced, fg_lut)
    bg_plane = cv2.LUT(enhanced, bg_lut)
    canvas = np.where(mask_bool, fg_plane, bg_plane)
    out_bgr = np.repeat(canvas[:, :, None], 3, axis=2)

    if outline_polylines:
        thickness = max(1, round(h / 1080))
        line_col = (195, 175, 155) if bg_color < 128 else (105, 85, 72)
        cv2.polylines(
            out_bgr,
            outline_polylines,
            isClosed=True,
            color=line_col,
            thickness=thickness,
            lineType=cv2.LINE_AA,
        )
    return out_bgr
