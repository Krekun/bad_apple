"""Unit tests for Phase 2 modules: postal_lookup, hud, and fixed_map."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import shapely
from shapely.geometry import box

from bad_apple_postal.aerial import composite_subtle_map_canvas, lonlat_to_tile_xy
from bad_apple_postal.fixed_map import (
    TOKYO_BBOX_LONLAT,
    TOKYO_CENTER_LONLAT,
    aggregate_polygon_brightness,
    compute_fixed_map_matrix,
    municipality_neon_palette,
)
from bad_apple_postal.hud import (
    HudComposer,
    draw_google_scale_bar,
    format_area_jp,
    render_diff_preview,
    select_scale_bar_length,
)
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


def test_postal_lookup_with_population_join(tmp_path: Path) -> None:
    """Verify population join via DuckDB and fallback when inaka_parquet is None."""
    import duckdb

    areas_parquet = _make_sample_areas_parquet(tmp_path / "areas.parquet")
    # Update area_id to 0, 1, 2 to match ROW_NUMBER() - 1
    tbl = pq.read_table(areas_parquet)
    rows = tbl.to_pylist()
    for i, r in enumerate(rows):
        r["area_id"] = i
    pq.write_table(pa.Table.from_pylist(rows, schema=AREAS_SCHEMA), areas_parquet)

    p1 = "POLYGON((141.34 43.05, 141.36 43.05, 141.36 43.07, 141.34 43.07, 141.34 43.05))"
    p2 = "POLYGON((139.69 35.65, 139.70 35.65, 139.70 35.66, 139.69 35.66, 139.69 35.65))"
    p3 = "POLYGON((139.70 35.66, 139.71 35.66, 139.71 35.67, 139.70 35.67, 139.70 35.66))"
    inaka_parquet = tmp_path / "inaka.parquet"
    con = duckdb.connect()
    try:
        con.execute("INSTALL spatial; LOAD spatial;")
        con.execute(
            f"""
            COPY (
                SELECT '0600000' AS postal_code, 0.0::DOUBLE AS population_est,
                       0.0::DOUBLE AS households_est, 0.0::DOUBLE AS population_density_km2,
                       ST_GeomFromText('{p1}') AS geometry
                UNION ALL
                SELECT '1500002', 3200.0, 1800.0, 12800.0,
                       ST_GeomFromText('{p2}')
                UNION ALL
                SELECT '1500002', 4100.0, 2200.0, 13666.7,
                       ST_GeomFromText('{p3}')
            ) TO '{str(inaka_parquet).replace("'", "''")}' (FORMAT PARQUET)
            """
        )
    finally:
        con.close()

    db_path = build_postal_lookup_db(
        areas_parquet,
        tmp_path / "postal_pop.sqlite",
        inaka_parquet=inaka_parquet,
    )
    lookup = PostalLookup(db_path)
    try:
        zero_info = lookup.lookup_area_id(0)
        assert zero_info is not None
        assert zero_info.population_est == 0.0
        assert zero_info.pref_name_en == "Hokkaido"

        shibuya_info = lookup.lookup_area_id(1)
        assert shibuya_info is not None
        assert shibuya_info.population_est == 3200.0
        assert shibuya_info.population_density_km2 == 12800.0
        assert shibuya_info.pref_name_en == "Tokyo"
        assert shibuya_info.to_dict()["population_est"] == 3200.0
    finally:
        lookup.close()


def test_scale_bar_4k_hud_and_subtle_composite(tmp_path: Path) -> None:
    """Verify scale bar selection, 4K HUD composition, diff preview, and subtle map blending."""
    assert format_area_jp(706.4) == "706 m²"
    assert format_area_jp(20_000.0) == "0.020 km²"
    assert format_area_jp(2_500_000.0) == "2.50 km²"

    dist_m, bar_px, label = select_scale_bar_length(
        canvas_px_per_m=0.5, target_px=400.0, min_px=200.0, max_px=650.0
    )
    assert dist_m == 1000.0
    assert bar_px == 500.0
    assert label == "1 km"

    for bg_val in (0, 255):
        canvas = np.full((360, 480, 3), bg_val, dtype=np.uint8)
        out = draw_google_scale_bar(canvas.copy(), canvas_px_per_m=0.25, frame_width_m=1920.0)
        assert out.shape == (360, 480, 3)
        assert np.any(out != bg_val)

    # Subtle map composite keeps crisp B&W contrast on both polarities
    mask = np.zeros((120, 160), dtype=bool)
    mask[20:100, 30:130] = True
    tex = np.full((60, 80, 3), 120, dtype=np.uint8)
    tex[::4, :] = 220

    comp_white_fg = composite_subtle_map_canvas(mask, fg_color=255, bg_color=0, tex_bgr=tex)
    assert float(comp_white_fg[mask].mean()) > 200.0
    assert float(comp_white_fg[~mask].mean()) < 25.0

    comp_black_fg = composite_subtle_map_canvas(mask, fg_color=0, bg_color=255, tex_bgr=tex)
    assert float(comp_black_fg[mask].mean()) < 45.0
    assert float(comp_black_fg[~mask].mean()) > 230.0

    # Native 4K HUD composition
    areas_parquet = _make_sample_areas_parquet(tmp_path / "areas.parquet")
    db_path = build_postal_lookup_db(areas_parquet, tmp_path / "postal_4k.sqlite")
    lookup = PostalLookup(db_path)
    try:
        hud_4k = HudComposer(lookup=lookup, minimap_png=None, panel_width=960, height=2160)
        main_4k = np.zeros((2160, 2880, 3), dtype=np.uint8)
        target_mask = np.zeros((360, 480), dtype=bool)
        target_mask[50:300, 100:380] = True
        poly_mask = np.zeros((360, 480), dtype=bool)
        poly_mask[60:290, 110:370] = True
        diff_img = render_diff_preview(target_mask, poly_mask, width=264, height=198)

        frame_4k = hud_4k.compose_single_polygon_frame(
            main_bgr=main_4k,
            frame_idx=300,
            pts_sec=10.0,
            total_frames=6572,
            area_id=1,
            iou=0.871,
            angle_deg=49.0,
            fg_color=0,
            num_parts=5,
            frame_width_m=1420.0,
            diff_preview=diff_img,
            visited_coords=[(141.35, 43.06), (139.695, 35.655)],
            recent_trail=[(141.35, 43.06), (139.695, 35.655)],
            unique_areas_seen=42,
            total_unique_areas=1113,
            prefs_seen=12,
            cumulative_pop=123456.0,
            fps_label="15fps 4K",
        )
        assert frame_4k.shape == (2160, 3840, 3)
        assert frame_4k.dtype == np.uint8
        assert np.ptp(frame_4k[:, 2880:]) > 0
    finally:
        lookup.close()


def test_outro_stats_renderer_and_exports(tmp_path: Path) -> None:
    """Verify compute_outro_stats, OutroRenderer (720p & 4K), and YouTube exports."""
    import duckdb

    from bad_apple_postal.manifest import (
        write_frames_parquet,
        write_placements_parquet,
        write_run_json,
    )
    from bad_apple_postal.outro import (
        OutroRenderer,
        compute_outro_stats,
        export_youtube_description_and_timestamps,
    )

    index_dir = tmp_path / "index"
    index_dir.mkdir()
    areas_parquet = _make_sample_areas_parquet(index_dir / "areas.parquet")
    tbl = pq.read_table(areas_parquet)
    area_rows = tbl.to_pylist()
    for i, r in enumerate(area_rows):
        r["area_id"] = i
    area_rows[2]["postal_code"] = "1000001"
    pq.write_table(pa.Table.from_pylist(area_rows, schema=AREAS_SCHEMA), areas_parquet)

    p1 = "POLYGON((141.34 43.05, 141.36 43.05, 141.36 43.07, 141.34 43.07, 141.34 43.05))"
    p2 = "POLYGON((139.69 35.65, 139.70 35.65, 139.70 35.66, 139.69 35.66, 139.69 35.65))"
    p3 = "POLYGON((139.70 35.66, 139.71 35.66, 139.71 35.67, 139.70 35.67, 139.70 35.66))"
    inaka_parquet = tmp_path / "inaka.parquet"
    con = duckdb.connect()
    try:
        con.execute("INSTALL spatial; LOAD spatial;")
        con.execute(
            f"""
            COPY (
                SELECT '0600000' AS postal_code, 0.0::DOUBLE AS population_est,
                       0.0::DOUBLE AS households_est, 0.0::DOUBLE AS population_density_km2,
                       ST_GeomFromText('{p1}') AS geometry
                UNION ALL
                SELECT '1500002', 3200.0, 1800.0, 12800.0,
                       ST_GeomFromText('{p2}')
                UNION ALL
                SELECT '1000001', 4100.0, 2200.0, 13666.7,
                       ST_GeomFromText('{p3}')
            ) TO '{str(inaka_parquet).replace("'", "''")}' (FORMAT PARQUET)
            """
        )
    finally:
        con.close()

    db_path = build_postal_lookup_db(
        areas_parquet,
        tmp_path / "postal_pop.sqlite",
        inaka_parquet=inaka_parquet,
    )

    run_dir = tmp_path / "run"
    run_dir.mkdir()
    write_run_json(
        run_dir / "run.json",
        {
            "schema_version": "1.0.0",
            "source_video": str(tmp_path / "missing.mp4"),
            "index_dir": str(index_dir),
            "width": 480,
            "height": 360,
            "fps": 30.0,
        },
    )
    frame_rows = [
        {
            "frame_idx": i,
            "pts_sec": i / 30.0,
            "fg_color": 255,
            "bg_color": 0,
            "black_fraction": 0.5,
            "is_cut": False,
        }
        for i in range(10)
    ]
    write_frames_parquet(run_dir / "frames.parquet", frame_rows)
    placement_rows = [
        {
            "frame_idx": i,
            "component_id": 0,
            "track_id": 0,
            "placement_id": i,
            "area_id": 0 if i < 6 else (1 if i < 8 else 2),
            "draw_order": 0,
            "tx_px": 240.0,
            "ty_px": 180.0,
            "scale_px_per_m": 0.1,
            "angle_rad": 0.0,
            "iou": 0.85,
            "m00": 0.1,
            "m01": 0.0,
            "m02": 240.0,
            "m10": 0.0,
            "m11": 0.1,
            "m12": 180.0,
        }
        for i in range(10)
    ]
    write_placements_parquet(run_dir / "placements.parquet", placement_rows)

    stats = compute_outro_stats(run_dir=run_dir, lookup_db=db_path, fps_divisor=2)
    assert stats.total_frames == 5
    assert stats.placement_frames == 5
    assert stats.unique_areas == 3
    assert stats.pref_count == 2
    assert stats.zero_pop_unique_count == 1
    assert stats.unique_total_pop == 7300.0
    assert stats.mvp_top3[0].info.area_id == 0
    assert len(stats.contiguous_runs) == 3

    lookup = PostalLookup(db_path)
    try:
        r720 = OutroRenderer(stats=stats, lookup=lookup, width=1280, height=720)
        for slide_idx in range(5):
            arr = r720._render_slide(slide_idx, 1.0)
            assert arr.shape == (720, 1280, 3)
            assert arr.dtype == np.uint8
            assert np.ptp(arr) > 0

        r4k = OutroRenderer(stats=stats, lookup=lookup, width=3840, height=2160)
        arr_4k = r4k._render_slide(0, 1.0)
        assert arr_4k.shape == (2160, 3840, 3)
        assert arr_4k.dtype == np.uint8
    finally:
        lookup.close()

    desc_p, csv_p, md_p = export_youtube_description_and_timestamps(
        stats=stats, out_dir=tmp_path / "exports"
    )
    desc_txt = desc_p.read_text(encoding="utf-8")
    assert len(desc_txt) <= 5000
    assert "0:00" in desc_txt
    csv_lines = csv_p.read_text(encoding="utf-8-sig").splitlines()
    assert len(csv_lines) == 4  # header + 3 contiguous runs
    md_txt = md_p.read_text(encoding="utf-8")
    assert "## 01 北海道" in md_txt
    assert "## 13 東京都" in md_txt
    assert md_txt.index("〒100-0001") < md_txt.index("〒150-0002")

    from PIL import Image as PilImage

    from bad_apple_postal.thumbnail import render_all_thumbnails

    p_b, p_c = render_all_thumbnails(
        run_dir=run_dir,
        lookup_db=db_path,
        out_dir=tmp_path / "thumbs",
        frame_idx=0,
        tile_layer="none",
        fps_divisor=2,
    )
    for p in (p_b, p_c):
        assert p.exists()
        with PilImage.open(p) as im:
            assert im.size == (1920, 1080)

    import json

    from bad_apple_postal.web_export import export_web_data

    web_out = tmp_path / "web_data"
    summary = export_web_data(
        run_dir=run_dir,
        lookup_db=db_path,
        out_dir=web_out,
        fps_divisor=2,
    )
    assert summary["areas"] == 3
    assert summary["timeline"] == 3
    assert summary["zip_shards"] == 100
    site_json = json.loads((web_out / "site_data.json").read_text(encoding="utf-8"))
    assert site_json["meta"]["unique_areas"] == 3
    assert len(site_json["areas"]) == 3
    for area_entry in site_json["areas"]:
        b = area_entry["b"]
        assert len(b) == 4
        assert b[0] < b[2]
        assert b[1] < b[3]
    assert len(site_json["timeline"]) == 3
    assert len(site_json["prefectures"]) == 47
    shard_06 = json.loads((web_out / "zip_prefix" / "06.json").read_text(encoding="utf-8"))
    assert len(shard_06) == 1
    assert shard_06[0][0] == "0600000"
