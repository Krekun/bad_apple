"""CLI entrypoint for Phase 1 postal-polygon Bad Apple!! pipeline."""

from __future__ import annotations

import argparse
import os
import statistics
import time
from pathlib import Path
from typing import Any

from tqdm import tqdm

from bad_apple_postal.fixed_map import (
    build_and_render_tokyo_aerial_neon,
    build_and_render_tokyo_fixed_map,
)
from bad_apple_postal.frames import get_video_info, iter_video_frames
from bad_apple_postal.hud import build_japan_minimap
from bad_apple_postal.indexer import build_index
from bad_apple_postal.manifest import (
    SCHEMA_VERSION,
    sha256_file,
    write_frames_parquet,
    write_placements_parquet,
    write_run_json,
)
from bad_apple_postal.matcher import PostalIndex, ShapeMatcher
from bad_apple_postal.outro import (
    TOTAL_OUTRO_DURATION_SEC,
    compute_outro_stats,
    export_youtube_description_and_timestamps,
)
from bad_apple_postal.postal_lookup import build_postal_lookup_db
from bad_apple_postal.projection import COORD_CONVENTION
from bad_apple_postal.renderer import (
    render_bw_video,
    render_outro_video,
    render_single_hud_video,
)

DEFAULT_INAKA_PARQUET = Path(
    os.environ.get("INAKA_POSTAL_PARQUET", "data/japan_postal_areas.parquet")
)
DEFAULT_VIDEO = Path("data/bad_apple.mp4")
DEFAULT_INDEX_DIR = Path("artifacts/index")
DEFAULT_LOOKUP_DB = Path("artifacts/postal_lookup.sqlite")
DEFAULT_POP_LOOKUP_DB = Path("artifacts/postal_lookup_pop.sqlite")
DEFAULT_MINIMAP_PNG = Path("artifacts/japan_minimap.png")
DEFAULT_RUN_DIR = Path("artifacts/runs/phase1")
DEFAULT_OUT_MP4 = Path("output/phase1_bw.mp4")


def _default_lookup_db() -> Path:
    return DEFAULT_POP_LOOKUP_DB if DEFAULT_POP_LOOKUP_DB.exists() else DEFAULT_LOOKUP_DB


def _cmd_build_index(args: argparse.Namespace) -> None:
    t0 = time.perf_counter()
    out = build_index(
        input_parquet=args.input,
        out_dir=args.out,
        workers=args.workers,
        limit=args.limit,
    )
    dt = time.perf_counter() - t0
    print(f"Index built at {out} in {dt:.1f}s")


def _cmd_benchmark(args: argparse.Namespace) -> None:
    index = PostalIndex(args.index)
    _, _, _, total_frames = get_video_info(args.video)
    sample_stride = max(1, total_frames // max(args.num_frames, 1))
    sample_frames = []
    for f in iter_video_frames(args.video):
        if f.frame_idx % sample_stride == 0 and len(f.components) > 0:
            sample_frames.append(f)
            if len(sample_frames) >= args.num_frames:
                break

    for k in args.k_values:
        matcher = ShapeMatcher(index, top_k=k)
        ious: list[float] = []
        t0 = time.perf_counter()
        n_comps = 0
        for f in sample_frames:
            matcher.reset_tracking()
            for p in matcher.match_frame(f):
                ious.append(p.iou)
                n_comps += 1
        dt = time.perf_counter() - t0
        mean_iou = statistics.fmean(ious) if ious else 0.0
        med_iou = statistics.median(ious) if ious else 0.0
        ms_per_comp = (dt * 1000.0) / max(n_comps, 1)
        print(
            f"K={k:3d} | frames={len(sample_frames)} | comps={n_comps} | "
            f"mean_IoU={mean_iou:.4f} | med_IoU={med_iou:.4f} | "
            f"time={dt:.2f}s ({ms_per_comp:.2f} ms/comp)"
        )


def _cmd_match(args: argparse.Namespace) -> None:
    index = PostalIndex(args.index)
    width, height, fps, total_frames = get_video_info(args.video)
    target_total = (
        min(args.end, total_frames) - args.start if args.end >= 0 else total_frames - args.start
    )

    matcher = ShapeMatcher(
        index=index,
        top_k=args.top_k,
        retain_iou_margin=args.retain_iou_margin,
    )

    frame_rows: list[dict[str, Any]] = []
    placement_rows: list[dict[str, Any]] = []
    ious: list[float] = []

    t0 = time.perf_counter()
    frames_iter = iter_video_frames(
        args.video,
        start_frame=args.start,
        end_frame=args.end,
        hysteresis_low=args.hysteresis_low,
        hysteresis_high=args.hysteresis_high,
        single_component=(args.mode == "single"),
    )

    for f in tqdm(frames_iter, total=max(target_total, 0), desc="Matching frames"):
        frame_rows.append(
            {
                "frame_idx": f.frame_idx,
                "pts_sec": f.pts_sec,
                "fg_color": f.fg_color,
                "bg_color": f.bg_color,
                "black_fraction": f.black_fraction,
                "is_cut": f.is_cut,
            }
        )
        for p in matcher.match_frame(f):
            ious.append(p.iou)
            m = p.matrix_2x3
            placement_rows.append(
                {
                    "frame_idx": p.frame_idx,
                    "component_id": p.component_id,
                    "track_id": p.track_id,
                    "placement_id": p.placement_id,
                    "area_id": p.area_id,
                    "draw_order": p.draw_order,
                    "tx_px": p.tx_px,
                    "ty_px": p.ty_px,
                    "scale_px_per_m": p.scale_px_per_m,
                    "angle_rad": p.angle_rad,
                    "iou": p.iou,
                    "m00": float(m[0, 0]),
                    "m01": float(m[0, 1]),
                    "m02": float(m[0, 2]),
                    "m10": float(m[1, 0]),
                    "m11": float(m[1, 1]),
                    "m12": float(m[1, 2]),
                }
            )

    elapsed = time.perf_counter() - t0
    args.out.mkdir(parents=True, exist_ok=True)
    write_frames_parquet(args.out / "frames.parquet", frame_rows)
    write_placements_parquet(args.out / "placements.parquet", placement_rows)

    mean_iou = statistics.fmean(ious) if ious else 0.0
    med_iou = statistics.median(ious) if ious else 0.0
    write_run_json(
        args.out / "run.json",
        {
            "schema_version": SCHEMA_VERSION,
            "source_video": str(args.video.resolve()),
            "source_video_sha256": sha256_file(args.video),
            "index_dir": str(args.index.resolve()),
            "width": width,
            "height": height,
            "fps": fps,
            "start_frame": args.start,
            "end_frame": args.end,
            "coord_convention": COORD_CONVENTION,
            "mode": args.mode,
            "top_k": args.top_k,
            "hysteresis_low": args.hysteresis_low,
            "hysteresis_high": args.hysteresis_high,
            "retain_iou_margin": args.retain_iou_margin,
            "stats": {
                "frames_count": len(frame_rows),
                "placements_count": len(placement_rows),
                "mean_iou": mean_iou,
                "median_iou": med_iou,
                "runtime_sec": elapsed,
            },
        },
    )
    print(
        f"Matched {len(frame_rows)} frames ({len(placement_rows)} placements) in {elapsed:.1f}s | "
        f"mean_IoU={mean_iou:.4f} | median_IoU={med_iou:.4f}"
    )


def _cmd_render_bw(args: argparse.Namespace) -> None:
    t0 = time.perf_counter()
    out = render_bw_video(
        run_dir=args.run,
        output_mp4=args.out,
        width=args.width,
        height=args.height,
        supersample=args.supersample,
        audio_source=args.audio,
    )
    dt = time.perf_counter() - t0
    print(f"Rendered B&W video to {out} in {dt:.1f}s")


def _cmd_build_lookup(args: argparse.Namespace) -> None:
    t0 = time.perf_counter()
    db_path = build_postal_lookup_db(args.areas, args.out, inaka_parquet=args.inaka)
    minimap_path = build_japan_minimap(db_path, args.minimap)
    dt = time.perf_counter() - t0
    print(f"Built lookup DB ({db_path}) and minimap ({minimap_path}) in {dt:.1f}s")


def _cmd_render_hud(args: argparse.Namespace) -> None:
    t0 = time.perf_counter()
    supersample = (
        args.supersample if args.supersample is not None else (1 if args.height >= 1440 else 2)
    )
    out = render_single_hud_video(
        run_dir=args.run,
        output_mp4=args.out,
        lookup_db=args.lookup,
        minimap_png=args.minimap,
        supersample=supersample,
        audio_source=args.audio,
        width=args.width,
        height=args.height,
        fps_divisor=args.fps_divisor,
        start_frame=args.start_frame,
        end_frame=args.end_frame,
        tile_layer=args.tile_layer,
        tiles_cache_dir=args.tiles_cache,
        fg_texture_alpha=args.fg_texture_alpha,
        bg_texture_alpha=args.bg_texture_alpha,
        scale_bar=not args.no_scale_bar,
        show_diff=not args.no_diff,
        encoder=args.encoder,
        with_outro=args.with_outro,
        loop_audio=args.loop_audio,
        outro_fade_sec=args.outro_fade_sec,
    )
    dt = time.perf_counter() - t0
    print(f"Rendered HUD video to {out} in {dt:.1f}s")


def _cmd_render_outro(args: argparse.Namespace) -> None:
    t0 = time.perf_counter()
    out = render_outro_video(
        run_dir=args.run,
        output_mp4=args.out,
        lookup_db=args.lookup,
        width=args.width,
        height=args.height,
        fps_divisor=args.fps_divisor,
        audio_source=args.audio,
        fade_out_sec=args.outro_fade_sec,
        encoder=args.encoder,
    )
    dt = time.perf_counter() - t0
    print(f"Rendered outro video to {out} in {dt:.1f}s")


def _cmd_export_description(args: argparse.Namespace) -> None:
    stats = compute_outro_stats(
        run_dir=args.run,
        lookup_db=args.lookup,
        fps_divisor=args.fps_divisor,
    )
    total_dur = stats.main_duration_sec + args.outro_sec
    desc_path, csv_path, md_path = export_youtube_description_and_timestamps(
        stats=stats,
        out_dir=args.out_dir,
        total_video_duration_sec=total_dur,
    )
    desc_chars = len(desc_path.read_text(encoding="utf-8"))
    print(
        f"Exported YouTube description ({desc_chars} chars -> {desc_path}), "
        f"{len(stats.contiguous_runs)} runs -> {csv_path}, and prefecture index -> {md_path}"
    )


def _cmd_render_thumbnails(args: argparse.Namespace) -> None:
    from bad_apple_postal.thumbnail import render_all_thumbnails

    p_b, p_c = render_all_thumbnails(
        run_dir=args.run,
        lookup_db=args.lookup,
        out_dir=args.out_dir,
        frame_idx=args.frame,
        tiles_cache_dir=args.tiles_cache,
        tile_layer=args.tile_layer,
        fps_divisor=args.fps_divisor,
    )
    print(f"Rendered thumbnails: {p_b}, {p_c}")


def _cmd_export_web_data(args: argparse.Namespace) -> None:
    from bad_apple_postal.web_export import export_web_data

    summary = export_web_data(
        run_dir=args.run,
        lookup_db=args.lookup,
        out_dir=args.out_dir,
        fps_divisor=args.fps_divisor,
    )
    print(
        f"Exported web data to {args.out_dir}: "
        f"{summary['areas']} areas, {summary['timeline']} timeline runs, "
        f"{summary['map_cells']} map cells, {summary['zip_shards']} zip shards "
        f"({summary['zip_rows']} zip rows)"
    )


def _cmd_build_phase2_tokyo(args: argparse.Namespace) -> None:
    t0 = time.perf_counter()
    out_dir = build_and_render_tokyo_fixed_map(
        areas_parquet=args.areas,
        video_path=args.video,
        lookup_db=args.lookup,
        minimap_png=args.minimap,
        out_run_dir=args.out_run,
        out_mp4=args.out_video,
        render_video=not args.no_render,
    )
    dt = time.perf_counter() - t0
    print(f"Built Phase 2 Tokyo fixed-map at {out_dir} in {dt:.1f}s")


def _cmd_build_phase2_aerial(args: argparse.Namespace) -> None:
    t0 = time.perf_counter()
    default_paths = {
        "tokyo_bay": (
            Path("artifacts/runs/phase2_tokyo_aerial"),
            Path("output/phase2_tokyo_aerial_neon.mp4"),
        ),
        "sapporo": (
            Path("artifacts/runs/phase2_sapporo_aerial"),
            Path("output/phase2_sapporo_aerial_neon.mp4"),
        ),
    }
    def_run, def_vid = default_paths[args.region]
    out_run = args.out_run or def_run
    out_vid = args.out_video or def_vid
    out_dir = build_and_render_tokyo_aerial_neon(
        areas_parquet=args.areas,
        video_path=args.video,
        lookup_db=args.lookup,
        minimap_png=args.minimap,
        tiles_cache_dir=args.tiles_cache,
        out_run_dir=out_run,
        out_mp4=out_vid,
        zoom=args.zoom,
        region=args.region,
        auto_foreground=not args.no_auto_fg,
    )
    dt = time.perf_counter() - t0
    print(f"Built Phase 2 aerial neon ({args.region}) at {out_dir} in {dt:.1f}s")


def _cmd_serve(args: argparse.Namespace) -> None:
    import uvicorn

    from bad_apple_postal.inspector import create_app

    app = create_app(
        run_dir=args.run,
        phase1_mp4=args.video,
        source_mp4=args.source_video,
        lookup_db=args.lookup,
    )
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="bad-apple-postal")
    sub = parser.add_subparsers(dest="command", required=True)

    p_idx = sub.add_parser("build-index", help="Build descriptor and mask index from inaka parquet")
    p_idx.add_argument("--input", type=Path, default=DEFAULT_INAKA_PARQUET)
    p_idx.add_argument("--out", type=Path, default=DEFAULT_INDEX_DIR)
    p_idx.add_argument("--workers", type=int, default=None)
    p_idx.add_argument("--limit", type=int, default=None)
    p_idx.set_defaults(func=_cmd_build_index)

    p_bench = sub.add_parser("benchmark", help="Compare top-K retrieval speed and IoU on samples")
    p_bench.add_argument("--video", type=Path, default=DEFAULT_VIDEO)
    p_bench.add_argument("--index", type=Path, default=DEFAULT_INDEX_DIR)
    p_bench.add_argument("--num-frames", type=int, default=30)
    p_bench.add_argument("--k-values", type=int, nargs="+", default=[32, 128])
    p_bench.set_defaults(func=_cmd_benchmark)

    p_match = sub.add_parser("match", help="Run Phase 1 shape matching and save manifest")
    p_match.add_argument("--video", type=Path, default=DEFAULT_VIDEO)
    p_match.add_argument("--index", type=Path, default=DEFAULT_INDEX_DIR)
    p_match.add_argument("--out", type=Path, default=DEFAULT_RUN_DIR)
    p_match.add_argument("--top-k", type=int, default=32)
    p_match.add_argument("--start", type=int, default=0)
    p_match.add_argument("--end", type=int, default=-1)
    p_match.add_argument("--hysteresis-low", type=float, default=0.47)
    p_match.add_argument("--hysteresis-high", type=float, default=0.53)
    p_match.add_argument("--retain-iou-margin", type=float, default=0.02)
    p_match.add_argument("--mode", choices=["multi", "single"], default="multi")
    p_match.set_defaults(func=_cmd_match)

    p_ren = sub.add_parser("render-bw", help="Render B&W MP4 from saved manifest")
    p_ren.add_argument("--run", type=Path, default=DEFAULT_RUN_DIR)
    p_ren.add_argument("--out", type=Path, default=DEFAULT_OUT_MP4)
    p_ren.add_argument("--width", type=int, default=960)
    p_ren.add_argument("--height", type=int, default=720)
    p_ren.add_argument("--supersample", type=int, default=2)
    p_ren.add_argument("--audio", type=Path, default=None)
    p_ren.set_defaults(func=_cmd_render_bw)

    p_lkp = sub.add_parser(
        "build-lookup",
        help="Build standalone SQLite postal lookup DB and Japan minimap PNG",
    )
    p_lkp.add_argument("--areas", type=Path, default=DEFAULT_INDEX_DIR / "areas.parquet")
    p_lkp.add_argument("--inaka", type=Path, default=DEFAULT_INAKA_PARQUET)
    p_lkp.add_argument("--out", type=Path, default=DEFAULT_LOOKUP_DB)
    p_lkp.add_argument("--minimap", type=Path, default=DEFAULT_MINIMAP_PNG)
    p_lkp.set_defaults(func=_cmd_build_lookup)

    p_hud = sub.add_parser("render-hud", help="Render single-polygon video with HUD (720p or 4K)")
    p_hud.add_argument("--run", type=Path, default=Path("artifacts/runs/single_polygon"))
    p_hud.add_argument("--out", type=Path, default=Path("output/single_polygon_hud.mp4"))
    p_hud.add_argument("--lookup", type=Path, default=DEFAULT_LOOKUP_DB)
    p_hud.add_argument("--minimap", type=Path, default=DEFAULT_MINIMAP_PNG)
    p_hud.add_argument("--width", type=int, default=1280)
    p_hud.add_argument("--height", type=int, default=720)
    p_hud.add_argument("--fps-divisor", type=int, default=1)
    p_hud.add_argument("--start-frame", type=int, default=0)
    p_hud.add_argument("--end-frame", type=int, default=-1)
    p_hud.add_argument(
        "--tile-layer",
        type=str,
        default="none",
        choices=["none", "seamlessphoto", "pale", "std"],
    )
    p_hud.add_argument("--tiles-cache", type=Path, default=Path("artifacts/tiles"))
    p_hud.add_argument("--fg-texture-alpha", type=float, default=0.18)
    p_hud.add_argument("--bg-texture-alpha", type=float, default=0.08)
    p_hud.add_argument("--no-scale-bar", action="store_true")
    p_hud.add_argument("--no-diff", action="store_true")
    p_hud.add_argument(
        "--encoder",
        type=str,
        default="libx264",
        choices=["libx264", "h264_nvenc", "auto"],
    )
    p_hud.add_argument("--supersample", type=int, default=None)
    p_hud.add_argument("--audio", type=Path, default=None)
    p_hud.add_argument("--with-outro", action="store_true")
    p_hud.add_argument("--loop-audio", action="store_true")
    p_hud.add_argument("--outro-fade-sec", type=float, default=2.5)
    p_hud.set_defaults(func=_cmd_render_hud)

    p_outro = sub.add_parser(
        "render-outro",
        help="Render standalone 5-slide statistics outro MP4 (default 720p 15fps for fast checks)",
    )
    p_outro.add_argument("--run", type=Path, default=Path("artifacts/runs/single_polygon"))
    p_outro.add_argument("--out", type=Path, default=Path("output/single_polygon_outro_720p.mp4"))
    p_outro.add_argument("--lookup", type=Path, default=_default_lookup_db())
    p_outro.add_argument("--width", type=int, default=1280)
    p_outro.add_argument("--height", type=int, default=720)
    p_outro.add_argument("--fps-divisor", type=int, default=2)
    p_outro.add_argument(
        "--encoder",
        type=str,
        default="auto",
        choices=["libx264", "h264_nvenc", "auto"],
    )
    p_outro.add_argument("--outro-fade-sec", type=float, default=2.5)
    p_outro.add_argument("--audio", type=Path, default=None)
    p_outro.set_defaults(func=_cmd_render_outro)

    p_desc = sub.add_parser(
        "export-description",
        help="Export YouTube description (<=5000 chars) and timestamped postal code lists",
    )
    p_desc.add_argument("--run", type=Path, default=Path("artifacts/runs/single_polygon"))
    p_desc.add_argument("--lookup", type=Path, default=_default_lookup_db())
    p_desc.add_argument("--fps-divisor", type=int, default=2)
    p_desc.add_argument("--out-dir", type=Path, default=Path("output"))
    p_desc.add_argument("--outro-sec", type=float, default=TOTAL_OUTRO_DURATION_SEC)
    p_desc.set_defaults(func=_cmd_export_description)

    p_thumb = sub.add_parser(
        "render-thumbnails",
        help="Render 1920x1080 thumbnail concepts (Plans B and C) from real data",
    )
    p_thumb.add_argument("--run", type=Path, default=Path("artifacts/runs/single_polygon"))
    p_thumb.add_argument("--lookup", type=Path, default=_default_lookup_db())
    p_thumb.add_argument("--frame", type=int, default=508)
    p_thumb.add_argument("--out-dir", type=Path, default=Path("output"))
    p_thumb.add_argument("--tiles-cache", type=Path, default=Path("artifacts/tiles"))
    p_thumb.add_argument(
        "--tile-layer",
        type=str,
        default="seamlessphoto",
        choices=["seamlessphoto", "pale", "std", "none"],
    )
    p_thumb.add_argument("--fps-divisor", type=int, default=2)
    p_thumb.set_defaults(func=_cmd_render_thumbnails)

    p_web = sub.add_parser(
        "export-web-data",
        help="Export static JSON datasets (site_data, japan_map, zip_prefix) for web/",
    )
    p_web.add_argument("--run", type=Path, default=Path("artifacts/runs/single_polygon"))
    p_web.add_argument("--lookup", type=Path, default=_default_lookup_db())
    p_web.add_argument("--fps-divisor", type=int, default=2)
    p_web.add_argument("--out-dir", type=Path, default=Path("web/public/data"))
    p_web.set_defaults(func=_cmd_export_web_data)

    p_p2 = sub.add_parser(
        "build-phase2-tokyo",
        help="Build Phase 2 Greater Tokyo fixed-map manifest and render HUD video",
    )
    p_p2.add_argument("--areas", type=Path, default=DEFAULT_INDEX_DIR / "areas.parquet")
    p_p2.add_argument("--video", type=Path, default=DEFAULT_VIDEO)
    p_p2.add_argument("--lookup", type=Path, default=DEFAULT_LOOKUP_DB)
    p_p2.add_argument("--minimap", type=Path, default=DEFAULT_MINIMAP_PNG)
    p_p2.add_argument("--out-run", type=Path, default=Path("artifacts/runs/phase2_tokyo"))
    p_p2.add_argument("--out-video", type=Path, default=Path("output/phase2_tokyo_bw_hud.mp4"))
    p_p2.add_argument("--no-render", action="store_true")
    p_p2.set_defaults(func=_cmd_build_phase2_tokyo)

    p_aer = sub.add_parser(
        "build-phase2-aerial",
        help="Build regional GSI aerial photo + neon municipality fixed-map video",
    )
    p_aer.add_argument("--region", choices=["tokyo_bay", "sapporo"], default="tokyo_bay")
    p_aer.add_argument("--areas", type=Path, default=DEFAULT_INDEX_DIR / "areas.parquet")
    p_aer.add_argument("--video", type=Path, default=DEFAULT_VIDEO)
    p_aer.add_argument("--lookup", type=Path, default=DEFAULT_LOOKUP_DB)
    p_aer.add_argument("--minimap", type=Path, default=DEFAULT_MINIMAP_PNG)
    p_aer.add_argument("--tiles-cache", type=Path, default=Path("artifacts/tiles"))
    p_aer.add_argument("--zoom", type=int, default=13)
    p_aer.add_argument("--out-run", type=Path, default=None)
    p_aer.add_argument("--out-video", type=Path, default=None)
    p_aer.add_argument("--no-auto-fg", action="store_true")
    p_aer.set_defaults(func=_cmd_build_phase2_aerial)

    p_srv = sub.add_parser("serve", help="Start interactive web inspector for all runs")
    p_srv.add_argument("--run", type=Path, default=DEFAULT_RUN_DIR)
    p_srv.add_argument("--video", type=Path, default=DEFAULT_OUT_MP4)
    p_srv.add_argument("--source-video", type=Path, default=DEFAULT_VIDEO)
    p_srv.add_argument("--lookup", type=Path, default=DEFAULT_LOOKUP_DB)
    p_srv.add_argument("--host", type=str, default="127.0.0.1")
    p_srv.add_argument("--port", type=int, default=8765)
    p_srv.set_defaults(func=_cmd_serve)

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
