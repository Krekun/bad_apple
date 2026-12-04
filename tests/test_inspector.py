"""Tests for the Phase 1 web inspector FastAPI backend."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from bad_apple_postal.inspector import create_app


def test_inspector_api_and_video_range(tmp_path: Path) -> None:
    """Verify inspector endpoints against the built Phase 1 manifest and MP4."""
    run_dir = Path("artifacts/runs/phase1")
    phase1_mp4 = Path("output/phase1_bw.mp4")
    source_mp4 = Path("data/bad_apple.mp4")
    if not (run_dir / "run.json").exists() or not phase1_mp4.exists():
        # Skip gracefully if artifacts aren't built in an isolated environment
        return

    app = create_app(run_dir=run_dir, phase1_mp4=phase1_mp4, source_mp4=source_mp4)
    client = TestClient(app)

    res_runs = client.get("/api/runs")
    assert res_runs.status_code == 200
    runs_data = res_runs.json()
    assert runs_data["default_run"] == "phase1"
    run_ids = [r["id"] for r in runs_data["runs"]]
    assert "phase1" in run_ids

    if Path("artifacts/postal_lookup.sqlite").exists():
        res_postal = client.get("/api/postal/864-0013")
        assert res_postal.status_code == 200
        postal_data = res_postal.json()
        assert postal_data["query"] == "864-0013"
        assert postal_data["primary"]["postal_code"] == "8640013"
        assert postal_data["primary"]["postal_code_fmt"] == "864-0013"
        assert len(postal_data["matches"]) >= 1

    res_summary = client.get("/api/summary")
    assert res_summary.status_code == 200
    summary = res_summary.json()
    assert summary["total_frames"] == 6572
    assert summary["total_placements"] == 17627
    assert summary["unique_areas"] == 3973
    assert summary["unique_prefectures"] == 47
    assert len(summary["top_areas"]) == 30
    assert len(summary["best_frames"]) == 20
    assert len(summary["worst_frames"]) == 20

    # Frame 100 should have at least one matched postal polygon with SVG path
    res_frame = client.get("/api/frame/100")
    assert res_frame.status_code == 200
    frame = res_frame.json()
    assert frame["frame_idx"] == 100
    assert len(frame["placements"]) >= 1
    p0 = frame["placements"][0]
    assert "-" in p0["postal_code_fmt"]
    assert p0["frame_svg_path"].startswith("M")
    assert p0["svg_path"].startswith("M")
    assert "google.com/maps" in p0["google_maps_url"]

    # Search by postcode and address
    res_search = client.get("/api/search", params={"q": "864-0013"})
    assert res_search.status_code == 200
    items = res_search.json()["results"]
    assert len(items) >= 1
    assert items[0]["postal_code"] == "8640013"

    # Area detail
    aid = items[0]["area_id"]
    res_area = client.get(f"/api/area/{aid}")
    assert res_area.status_code == 200
    detail = res_area.json()
    assert detail["area_id"] == aid
    assert len(detail["frame_ranges"]) >= 1

    # Video Range request for mobile seeking
    res_vid = client.get("/video/phase1.mp4", headers={"Range": "bytes=0-1023"})
    assert res_vid.status_code == 206
    assert len(res_vid.content) == 1024
