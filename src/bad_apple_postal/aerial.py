"""GSI Japan (seamlessphoto) XYZ aerial tile fetcher and pixel-accurate mosaic warp."""

from __future__ import annotations

import math
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from bad_apple_postal.projection import invert_similarity_matrix, metres_per_degree

GSI_TILE_URL = "https://cyberjapandata.gsi.go.jp/xyz/{layer}/{z}/{x}/{y}.jpg"
_USER_AGENT = "bad-apple-postal/0.1 (local research visualization; https://maps.gsi.go.jp/)"


def lonlat_to_tile_xy(lon: float, lat: float, zoom: int) -> tuple[float, float]:
    """Convert WGS84 (lon, lat) degrees to fractional Slippy Map XYZ tile coordinates."""
    n = float(1 << zoom)
    tx = (lon + 180.0) / 360.0 * n
    lat_rad = math.radians(max(min(lat, 85.05112878), -85.05112878))
    ty = (1.0 - math.asinh(math.tan(lat_rad)) / math.pi) * 0.5 * n
    return tx, ty


def fetch_gsi_tile(
    z: int,
    x: int,
    y: int,
    cache_dir: Path,
    layer: str = "seamlessphoto",
    timeout: float = 15.0,
) -> np.ndarray | None:
    """Fetch and cache a 256x256 GSI XYZ tile as BGR uint8, returning None on 404/error."""
    tile_path = cache_dir / layer / str(z) / str(x) / f"{y}.jpg"
    if tile_path.exists():
        img = cv2.imread(str(tile_path), cv2.IMREAD_COLOR)
        if img is not None and img.shape[:2] == (256, 256):
            return img

    url = GSI_TILE_URL.format(layer=layer, z=z, x=x, y=y)
    req = urllib.request.Request(url, headers={"User-Agent": _USER_AGENT})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read()
    except (urllib.error.URLError, TimeoutError, OSError):
        return None

    arr = np.frombuffer(raw, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None or img.shape[:2] != (256, 256):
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
) -> np.ndarray:
    img = fetch_gsi_tile(z, x, y, cache_dir=cache_dir, layer=layer)
    if img is not None:
        return img
    # Fallback to coarser zoom level (z - 1) crop if edge tile is missing
    if z > 2:
        parent = fetch_gsi_tile(z - 1, x // 2, y // 2, cache_dir=cache_dir, layer=layer)
        if parent is not None:
            qx = (x % 2) * 128
            qy = (y % 2) * 128
            quad = parent[qy : qy + 128, qx : qx + 128]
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
