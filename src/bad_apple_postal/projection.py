"""Authoritative local-metre projection and 2D similarity transform utilities."""

from __future__ import annotations

import math

import cv2
import numpy as np
import shapely
from shapely.geometry import MultiPolygon, Polygon
from shapely.geometry.base import BaseGeometry

COORD_CONVENTION = "local_east_south_m_to_frame_xy_px_center_cw_pos"
_SUBPIXEL_SHIFT = 4
_SUBPIXEL_SCALE = 1 << _SUBPIXEL_SHIFT


def metres_per_degree(lat_deg: float) -> tuple[float, float]:
    """Return (m_per_deg_lon, m_per_deg_lat) on WGS84 at the given latitude."""
    phi = math.radians(lat_deg)
    m_lat = 111132.954 - 559.822 * math.cos(2.0 * phi) + 1.175 * math.cos(4.0 * phi)
    m_lon = 111412.84 * math.cos(phi) - 93.5 * math.cos(3.0 * phi)
    return float(m_lon), float(m_lat)


def project_geometry_to_local_m(
    geom: BaseGeometry,
    origin_lon: float,
    origin_lat: float,
) -> tuple[BaseGeometry, float, float]:
    """Project a WGS84 geometry to local (east_m, south_m) metres around (origin_lon, origin_lat).

    East is +x and south is +y so orientation matches y-down image pixel coordinates
    with north pointing up at angle_rad == 0 and no mirroring.
    """
    m_lon, m_lat = metres_per_degree(origin_lat)

    def _transform(coords: np.ndarray) -> np.ndarray:
        out = np.empty_like(coords, dtype=np.float64)
        out[:, 0] = (coords[:, 0] - origin_lon) * m_lon
        out[:, 1] = -(coords[:, 1] - origin_lat) * m_lat
        return out

    return shapely.transform(geom, _transform), m_lon, m_lat


def similarity_matrix(
    tx_px: float,
    ty_px: float,
    scale_px_per_m: float,
    angle_rad: float,
) -> np.ndarray:
    """Build a 2x3 float64 forward affine matrix p_frame = t + s * R(theta) @ p_local."""
    if scale_px_per_m <= 0.0:
        raise ValueError(f"scale_px_per_m must be positive, got {scale_px_per_m}")
    c = math.cos(angle_rad) * scale_px_per_m
    s = math.sin(angle_rad) * scale_px_per_m
    return np.array(
        [
            [c, -s, tx_px],
            [s, c, ty_px],
        ],
        dtype=np.float64,
    )


def invert_similarity_matrix(matrix_2x3: np.ndarray) -> np.ndarray:
    """Invert a 2x3 forward similarity/affine matrix."""
    m = np.asarray(matrix_2x3, dtype=np.float64)
    if m.shape != (2, 3):
        raise ValueError(f"Expected (2, 3) matrix, got {m.shape}")
    lin = m[:, :2]
    det = lin[0, 0] * lin[1, 1] - lin[0, 1] * lin[1, 0]
    if abs(det) < 1e-18:
        raise ValueError("Singular transform matrix")
    inv_lin = np.linalg.inv(lin)
    inv_t = -inv_lin @ m[:, 2]
    out = np.empty((2, 3), dtype=np.float64)
    out[:, :2] = inv_lin
    out[:, 2] = inv_t
    return out


def scale_similarity_matrix(matrix_2x3: np.ndarray, factor: float) -> np.ndarray:
    """Scale output pixel coordinates by `factor` while preserving pixel-center alignment.

    If pixel center (i, j) maps to ((i + 0.5)*factor - 0.5, (j + 0.5)*factor - 0.5),
    then x_out = factor * x_in + 0.5 * (factor - 1).
    """
    m = np.asarray(matrix_2x3, dtype=np.float64).copy()
    m *= factor
    offset = 0.5 * (factor - 1.0)
    m[0, 2] += offset
    m[1, 2] += offset
    return m


def _iter_polygons(geom: BaseGeometry) -> list[Polygon]:
    if geom.is_empty:
        return []
    if isinstance(geom, Polygon):
        return [geom]
    if isinstance(geom, MultiPolygon):
        return [g for g in geom.geoms if not g.is_empty]
    # GeometryCollection fallback
    polys: list[Polygon] = []
    for g in getattr(geom, "geoms", []):
        polys.extend(_iter_polygons(g))
    return polys


def _ring_to_cv_pts(
    coords: np.ndarray,
    matrix_2x3: np.ndarray,
    subpixel_scale: float,
) -> np.ndarray:
    # coords: (N, 2) float64
    xy = coords[:, :2]
    x = matrix_2x3[0, 0] * xy[:, 0] + matrix_2x3[0, 1] * xy[:, 1] + matrix_2x3[0, 2]
    y = matrix_2x3[1, 0] * xy[:, 0] + matrix_2x3[1, 1] * xy[:, 1] + matrix_2x3[1, 2]
    pts = np.empty((len(xy), 2), dtype=np.int32)
    pts[:, 0] = np.rint(x * subpixel_scale).astype(np.int32)
    pts[:, 1] = np.rint(y * subpixel_scale).astype(np.int32)
    return pts


def rasterize_local_geometry(
    local_geom: BaseGeometry,
    matrix_2x3: np.ndarray,
    width: int,
    height: int,
    supersample: int = 1,
) -> np.ndarray:
    """Rasterize a local-metre geometry into a uint8 binary mask (0 or 255).

    Preserves all MultiPolygon parts and interior holes using pixel-center convention.
    """
    if supersample < 1:
        raise ValueError(f"supersample must be >= 1, got {supersample}")

    w_ss = width * supersample
    h_ss = height * supersample
    m_ss = (
        scale_similarity_matrix(matrix_2x3, float(supersample))
        if supersample > 1
        else np.asarray(matrix_2x3, dtype=np.float64)
    )
    sub_scale = float(_SUBPIXEL_SCALE)

    polys = _iter_polygons(local_geom)
    canvas = np.zeros((h_ss, w_ss), dtype=np.uint8)
    if not polys:
        return np.zeros((height, width), dtype=np.uint8)

    simple_exteriors: list[np.ndarray] = []
    holed_polys: list[Polygon] = []
    for poly in polys:
        if len(poly.interiors) == 0:
            simple_exteriors.append(
                _ring_to_cv_pts(np.asarray(poly.exterior.coords), m_ss, sub_scale)
            )
        else:
            holed_polys.append(poly)

    if simple_exteriors:
        cv2.fillPoly(canvas, simple_exteriors, color=255, shift=_SUBPIXEL_SHIFT)

    if holed_polys:
        part_buf = np.zeros((h_ss, w_ss), dtype=np.uint8)
        for poly in holed_polys:
            part_buf.fill(0)
            ext = _ring_to_cv_pts(np.asarray(poly.exterior.coords), m_ss, sub_scale)
            cv2.fillPoly(part_buf, [ext], color=255, shift=_SUBPIXEL_SHIFT)
            holes = [
                _ring_to_cv_pts(np.asarray(ring.coords), m_ss, sub_scale) for ring in poly.interiors
            ]
            cv2.fillPoly(part_buf, holes, color=0, shift=_SUBPIXEL_SHIFT)
            cv2.bitwise_or(canvas, part_buf, dst=canvas)

    if supersample == 1:
        return canvas

    # Downsample by block averaging and thresholding at 0.5 coverage
    blocks = (canvas > 0).reshape(height, supersample, width, supersample)
    coverage = blocks.mean(axis=(1, 3))
    return (coverage >= 0.5).astype(np.uint8) * 255
