"""Verification tests for coordinate projection, synthetic replay, descriptors, and polarity."""

from __future__ import annotations

import math

import cv2
import numpy as np
from shapely.geometry import MultiPolygon, Polygon

from bad_apple_postal.frames import PolarityTracker
from bad_apple_postal.indexer import MASK_CENTER, MASK_SIZE, compute_mask_descriptor
from bad_apple_postal.matcher import (
    SWEEP_CENTER,
    SWEEP_SIZE,
    _sweep_candidate_angles,
    compute_mask_iou,
)
from bad_apple_postal.projection import (
    project_geometry_to_local_m,
    rasterize_local_geometry,
    similarity_matrix,
)
from bad_apple_postal.renderer import replay_synthetic_texture


def _make_asymmetric_holed_multipolygon_wgs84() -> tuple[MultiPolygon, float, float]:
    """Build an asymmetric L-shape with a hole + detached NE island near Tokyo (lat 35.68)."""
    origin_lon = 139.75
    origin_lat = 35.68
    d = 0.002  # ~200m scale
    # L-shaped polygon (asymmetric) with an interior square hole
    main_ext = [
        (origin_lon - 2 * d, origin_lat - 2 * d),
        (origin_lon + 2 * d, origin_lat - 2 * d),
        (origin_lon + 2 * d, origin_lat - 0.5 * d),
        (origin_lon - 0.5 * d, origin_lat - 0.5 * d),
        (origin_lon - 0.5 * d, origin_lat + 2 * d),
        (origin_lon - 2 * d, origin_lat + 2 * d),
        (origin_lon - 2 * d, origin_lat - 2 * d),
    ]
    hole = [
        (origin_lon - 1.6 * d, origin_lat - 1.6 * d),
        (origin_lon - 0.9 * d, origin_lat - 1.6 * d),
        (origin_lon - 0.9 * d, origin_lat - 0.9 * d),
        (origin_lon - 1.6 * d, origin_lat - 0.9 * d),
        (origin_lon - 1.6 * d, origin_lat - 1.6 * d),
    ]
    island = [
        (origin_lon + 1.2 * d, origin_lat + 1.0 * d),
        (origin_lon + 2.1 * d, origin_lat + 1.0 * d),
        (origin_lon + 2.1 * d, origin_lat + 1.8 * d),
        (origin_lon + 1.2 * d, origin_lat + 1.8 * d),
        (origin_lon + 1.2 * d, origin_lat + 1.0 * d),
    ]
    geom = MultiPolygon([Polygon(main_ext, [hole]), Polygon(island)])
    return geom, origin_lon, origin_lat


def test_asymmetric_multipolygon_synthetic_texture_replay() -> None:
    """Forward rasterization and inverse-mapped N/E texture replay must match without mirroring."""
    geom_wgs, origin_lon, origin_lat = _make_asymmetric_holed_multipolygon_wgs84()
    local_geom, _, _ = project_geometry_to_local_m(geom_wgs, origin_lon, origin_lat)

    w, h = 240, 200
    tx, ty = 122.4, 103.7
    scale = 0.25  # px per m
    angle = math.radians(37.0)  # 37 deg clockwise in y-down image coords
    mat = similarity_matrix(tx, ty, scale, angle)

    fwd_mask_1x = rasterize_local_geometry(local_geom, mat, w, h, supersample=1) > 0
    fwd_mask = rasterize_local_geometry(local_geom, mat, w, h, supersample=2) > 0
    rgb, alpha = replay_synthetic_texture(local_geom, mat, w, h)
    inv_mask = alpha > 0

    assert compute_mask_iou(fwd_mask_1x, inv_mask) >= 0.98
    iou = compute_mask_iou(fwd_mask, inv_mask)
    assert iou >= 0.99, f"Forward (2x SS) vs inverse replay mask mismatch: IoU={iou:.4f}"

    # Verify interior hole is empty (0) in both forward and inverse masks
    # Hole center in local coords is roughly (-1.25*d, +1.25*d in south_m)
    hole_local = np.array([-1.25 * 0.002 * 90700.0, 1.25 * 0.002 * 111000.0, 1.0])
    hole_px = mat @ hole_local
    hx, hy = int(round(hole_px[0])), int(round(hole_px[1]))
    assert not fwd_mask[hy, hx]
    assert not inv_mask[hy, hx]

    # Verify detached NE island (east > 0, south < 0) has both Red >= 200 and Green >= 200
    # Island center in local coords: east ~ +1.65*d*m_lon, south ~ -1.4*d*m_lat
    _, m_lon, m_lat = project_geometry_to_local_m(geom_wgs, origin_lon, origin_lat)
    isl_local = np.array([1.65 * 0.002 * m_lon, -1.4 * 0.002 * m_lat, 1.0])
    isl_px = mat @ isl_local
    ix, iy = int(round(isl_px[0])), int(round(isl_px[1]))
    assert inv_mask[iy, ix]
    assert rgb[iy, ix, 0] >= 200, "East channel missing on NE island"
    assert rgb[iy, ix, 1] >= 200, "North channel missing on NE island"


def test_descriptor_rotation_invariance_and_mirror_rejection() -> None:
    """Polar FFT descriptor is rotation-invariant while fine sweep rejects mirrored shapes."""
    geom_wgs, origin_lon, origin_lat = _make_asymmetric_holed_multipolygon_wgs84()
    local_geom, _, _ = project_geometry_to_local_m(geom_wgs, origin_lon, origin_lat)

    scale = 0.05
    masks = []
    descs = []
    for deg in (0.0, 73.0, 215.0):
        mat = similarity_matrix(MASK_CENTER, MASK_CENTER, scale, math.radians(deg))
        m = rasterize_local_geometry(local_geom, mat, MASK_SIZE, MASK_SIZE, supersample=1)
        masks.append(m)
        d, _, _, _ = compute_mask_descriptor(m > 0)
        descs.append(d)

    def _cos(a: np.ndarray, b: np.ndarray) -> float:
        return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))

    cos_0_73 = _cos(descs[0], descs[1])
    cos_0_215 = _cos(descs[0], descs[2])
    assert cos_0_73 >= 0.95, f"Descriptor changed too much under 73 deg rotation: cos={cos_0_73}"
    assert cos_0_215 >= 0.95, f"Descriptor changed too much under 215 deg rotation: cos={cos_0_215}"

    # Mirror the 0-deg mask horizontally and verify fine positive-rotation sweep scores lower
    mirrored = cv2.flip(masks[0], 1)
    area_m2 = float(local_geom.area)
    target_72 = (
        rasterize_local_geometry(
            local_geom,
            similarity_matrix(SWEEP_CENTER, SWEEP_CENTER, scale, math.radians(73.0)),
            SWEEP_SIZE,
            SWEEP_SIZE,
            supersample=1,
        )
        > 0
    )
    true_sweep = _sweep_candidate_angles(
        masks[0],
        scale,
        area_m2,
        target_72,
        int(np.count_nonzero(target_72)),
        1.0,
        angle_step_deg=5,
    )
    mirror_sweep = _sweep_candidate_angles(
        mirrored,
        scale,
        area_m2,
        target_72,
        int(np.count_nonzero(target_72)),
        1.0,
        angle_step_deg=5,
    )
    assert true_sweep[0][0] > mirror_sweep[0][0] + 0.10


def test_polarity_hysteresis_and_cut_reset() -> None:
    """Polarity remains stable inside [0.47, 0.53], switches outside, and resets on cuts."""
    tracker = PolarityTracker(low=0.47, high=0.53)
    seq = [
        (0.30, False, 0),  # initial smaller -> black
        (0.49, False, 0),  # inside band -> keep black
        (0.52, False, 0),  # inside band -> keep black
        (0.48, False, 0),  # inside band -> keep black
        (0.54, False, 255),  # > 0.53 -> switch to white fg
        (0.49, False, 255),  # inside band -> keep white
        (0.46, False, 0),  # < 0.47 -> switch to black fg
        (0.51, True, 255),  # hard cut at > 0.5 -> reset immediately to white fg
    ]
    for black_frac, is_cut, expected_fg in seq:
        fg, bg = tracker.update(black_frac, is_cut)
        assert fg == expected_fg
        assert bg == 255 - expected_fg
