"""Unit tests for Phase 2 modules: postal_lookup, hud, and fixed_map."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import shapely
from shapely.geometry import box

from bad_apple_postal.aerial import lonlat_to_tile_xy
from bad_apple_postal.fixed_map import (
    TOKYO_BBOX_LONLAT,
    TOKYO_CENTER_LONLAT,
    aggregate_polygon_brightness,
    compute_fixed_map_matrix,
    municipality_neon_palette,
)
from bad_apple_postal.hud import HudComposer
from bad_apple_postal.manifest import AREAS_SCHEMA
from bad_apple_postal.postal_lookup import PostalLookup, build_postal_lookup_db
from bad_apple_postal.projection import project_geometry_to_local_m


def _make_sample_areas_parquet(path: Path) -> Path:
    """Create a small temporary areas.parquet matching AREAS_SCHEMA."""
    geom_sapporo = shapely.to_wkb(box(141.34, 43.05, 141.36, 43.07))
    geom_shibuya_1 = shapely.to_wkb(box(139.69, 35.65, 139.70, 35.66))
    geom_shibuya_2 = shapely.to_wkb(box(139.70, 35.66, 139.71, 35.67))

    rows = [
        {
            "area_id": 1,
            "source_row_id": 10,
            "postal_code": "0600000",
            "pref_code": "01",
            "municipality_code": "01101",
            "ward_name": "札幌市中央区",
            "postal_town": "以下に掲載がない場合",
            "origin_lon": 141.35,
            "origin_lat": 43.06,
            "m_per_deg_lon": 81500.0,
            "m_per_deg_lat": 111000.0,
            "area_m2": 1_000_000.0,
            "rms_radius_m": 500.0,
            "mask_scale_px_per_m": 0.1,
            "wkb_geometry": geom_sapporo,
        },
        {
            "area_id": 2,
            "source_row_id": 20,
            "postal_code": "1500002",
            "pref_code": "13",
            "municipality_code": "13113",
            "ward_name": "渋谷区",
            "postal_town": "渋谷一丁目",
            "origin_lon": 139.695,
            "origin_lat": 35.655,
            "m_per_deg_lon": 90500.0,
            "m_per_deg_lat": 110950.0,
            "area_m2": 250_000.0,
            "rms_radius_m": 250.0,
            "mask_scale_px_per_m": 0.2,
            "wkb_geometry": geom_shibuya_1,
        },
        {
            "area_id": 3,
            "source_row_id": 21,
            "postal_code": "1500002",
            "pref_code": "13",
            "municipality_code": "13113",
            "ward_name": "渋谷区",
            "postal_town": "渋谷二丁目",
            "origin_lon": 139.705,
            "origin_lat": 35.665,
            "m_per_deg_lon": 90500.0,
            "m_per_deg_lat": 110950.0,
            "area_m2": 300_000.0,
            "rms_radius_m": 270.0,
            "mask_scale_px_per_m": 0.2,
            "wkb_geometry": geom_shibuya_2,
        },
    ]
    table = pa.Table.from_pylist(rows, schema=AREAS_SCHEMA)
    pq.write_table(table, path)
    return path


def test_postal_lookup_build_and_queries(tmp_path: Path) -> None:
    """Verify build_postal_lookup_db and PostalLookup query methods."""
    areas_parquet = _make_sample_areas_parquet(tmp_path / "areas.parquet")
    db_path = build_postal_lookup_db(areas_parquet, tmp_path / "postal_lookup.sqlite")
    assert db_path.exists()

    lookup = PostalLookup(db_path)
    try:
        for query in ("060-0000", "〒0600000"):
            info = lookup.lookup(query)
            assert info is not None
            assert info.postal_code == "0600000"
            assert info.postal_code_fmt == "060-0000"
            assert info.pref_name == "北海道"
            assert info.short_address == "北海道札幌市中央区"

        dup_matches = lookup.lookup_all("150-0002")
        assert len(dup_matches) == 2
        assert [m.area_id for m in dup_matches] == [2, 3]
        assert all(m.postal_code == "1500002" for m in dup_matches)

        assert lookup.lookup("9999999") is None

        by_id = lookup.lookup_area_id(1)
        assert by_id is not None
        assert by_id.postal_code == "0600000"
        assert lookup.lookup_area_id(999) is None

        shibuya_hits = lookup.search("渋谷")
        assert len(shibuya_hits) == 2
        assert {h.area_id for h in shibuya_hits} == {2, 3}
    finally:
        lookup.close()


def test_hud_composer_single_and_fixed_map(tmp_path: Path) -> None:
    """Verify HudComposer outputs 1280x720 uint8 BGR frames with non-empty HUD panel."""
    areas_parquet = _make_sample_areas_parquet(tmp_path / "areas.parquet")
    db_path = build_postal_lookup_db(areas_parquet, tmp_path / "postal_lookup.sqlite")

    lookup = PostalLookup(db_path)
    try:
        hud = HudComposer(lookup=lookup, minimap_png=None)
        main_bgr = np.zeros((720, 960, 3), dtype=np.uint8)

        frame_valid = hud.compose_single_polygon_frame(
            main_bgr=main_bgr,
            frame_idx=42,
            pts_sec=1.4,
            total_frames=100,
            area_id=1,
            iou=0.87,
            angle_deg=15.0,
            fg_color=255,
        )
        assert frame_valid.shape == (720, 1280, 3)
        assert frame_valid.dtype == np.uint8
        panel_valid = frame_valid[:, 960:]
        assert panel_valid.shape == (720, 320, 3)
        assert np.any(panel_valid > 0)
        assert np.ptp(panel_valid) > 0

        frame_blank = hud.compose_single_polygon_frame(
            main_bgr=main_bgr,
            frame_idx=0,
            pts_sec=0.0,
            total_frames=100,
            area_id=None,
        )
        assert frame_blank.shape == (720, 1280, 3)
        assert frame_blank.dtype == np.uint8
        panel_blank = frame_blank[:, 960:]
        assert np.any(panel_blank > 0)
        assert np.ptp(panel_blank) > 0

        frame_fixed = hud.compose_fixed_map_frame(
            main_bgr=main_bgr,
            frame_idx=10,
            pts_sec=0.33,
            total_frames=100,
            region_title="東京近郊 固定マップ",
            lit_count=2,
            total_count=3,
            sample_area_ids=[1, 2, 3],
            region_bbox_lonlat=TOKYO_BBOX_LONLAT,
        )
        assert frame_fixed.shape == (720, 1280, 3)
        assert frame_fixed.dtype == np.uint8
        panel_fixed = frame_fixed[:, 960:]
        assert np.any(panel_fixed > 0)
        assert np.ptp(panel_fixed) > 0
    finally:
        lookup.close()


def test_fixed_map_matrix_and_brightness_aggregation() -> None:
    """Verify compute_fixed_map_matrix and aggregate_polygon_brightness."""
    mat = compute_fixed_map_matrix(
        TOKYO_BBOX_LONLAT,
        TOKYO_CENTER_LONLAT,
        width=480,
        height=360,
    )
    assert mat.shape == (2, 3)
    assert mat[0, 0] > 0.0
    assert np.isclose(mat[0, 0], mat[1, 1])
    assert np.isclose(mat[0, 1], 0.0)
    assert np.isclose(mat[1, 0], 0.0)
    assert 0.0 < mat[0, 2] < 480.0
    assert 0.0 < mat[1, 2] < 360.0
    assert np.isclose(mat[0, 2], 239.5)
    assert np.isclose(mat[1, 2], 179.5)

    # Bounding box corners should project cleanly inside 480x360
    lon0, lat0, lon1, lat1 = TOKYO_BBOX_LONLAT
    c_lon, c_lat = TOKYO_CENTER_LONLAT
    region_local, _, _ = project_geometry_to_local_m(box(lon0, lat0, lon1, lat1), c_lon, c_lat)
    minx, miny, maxx, maxy = region_local.bounds
    for lx in (minx, maxx):
        for ly in (miny, maxy):
            px = mat[0, 0] * lx + mat[0, 1] * ly + mat[0, 2]
            py = mat[1, 0] * lx + mat[1, 1] * ly + mat[1, 2]
            assert 0.0 <= px <= 480.0
            assert 0.0 <= py <= 360.0

    # Synthetic 4x4 grayscale image with 2 polygon labels (0, 1), sea (-1), and 0-px polygon (2)
    gray = np.array(
        [
            [200, 220, 255, 255],
            [180, 140, 255, 255],
            [20, 40, 0, 240],
            [60, 80, 0, 10],
        ],
        dtype=np.uint8,
    )
    label_grid = np.array(
        [
            [0, 0, -1, -1],
            [0, 0, -1, -1],
            [1, 1, -1, -1],
            [1, 1, -1, -1],
        ],
        dtype=np.int32,
    )
    px_counts = np.array([4, 4, 0], dtype=np.int32)

    # Fallback points to bright pixel (2, 3) -> 240 >= 128 => True
    fallback_bright = (np.array([0, 2, 2], dtype=np.int32), np.array([0, 0, 3], dtype=np.int32))
    lit_bright = aggregate_polygon_brightness(
        gray, label_grid, px_counts, fallback_bright, threshold=128.0
    )
    assert lit_bright.dtype == bool
    assert np.array_equal(lit_bright, np.array([True, False, True]))

    # Fallback points to dark pixel (3, 3) -> 10 < 128 => False
    fallback_dark = (np.array([0, 2, 3], dtype=np.int32), np.array([0, 0, 3], dtype=np.int32))
    lit_dark = aggregate_polygon_brightness(
        gray, label_grid, px_counts, fallback_dark, threshold=128.0
    )
    assert np.array_equal(lit_dark, np.array([True, False, False]))

    # Black foreground polarity (fg_color=0) lights dark regions instead of white background
    lit_black_fg = aggregate_polygon_brightness(
        gray, label_grid, px_counts, fallback_dark, threshold=128.0, fg_color=0
    )
    assert np.array_equal(lit_black_fg, np.array([False, True, True]))


def test_aerial_tile_coords_and_municipality_neon_palette() -> None:
    """Verify Web Mercator tile coordinates at Tokyo Station and deterministic neon palette."""
    tx, ty = lonlat_to_tile_xy(139.7671, 35.6812, zoom=13)
    # At zoom 13 (8192 tiles), Tokyo Station sits around x~7276, y~3226
    assert 7270.0 <= tx <= 7285.0
    assert 3220.0 <= ty <= 3235.0

    palette = municipality_neon_palette(["13101", "13113", "13101", "14103"])
    assert palette.shape == (4, 3)
    assert palette.dtype == np.uint8
    assert np.array_equal(palette[0], palette[2])
    assert not np.array_equal(palette[0], palette[1])
    assert int(palette.max(axis=1).min()) >= 200
