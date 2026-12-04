"""Two-stage postal polygon shape retrieval, similarity alignment, and temporal tracking."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as pq
import shapely
from shapely.geometry.base import BaseGeometry

from bad_apple_postal.frames import FrameData, TargetComponent
from bad_apple_postal.indexer import MASK_CENTER, MASK_SIZE, compute_mask_descriptor
from bad_apple_postal.projection import (
    project_geometry_to_local_m,
    rasterize_local_geometry,
    similarity_matrix,
)

SWEEP_SIZE = 72
SWEEP_CENTER = (SWEEP_SIZE - 1) * 0.5
SWEEP_MAX_RADIUS = 24.0


@dataclass(slots=True)
class AreaEntry:
    """In-memory metadata and lazy local geometry for an indexed postal area."""

    area_id: int
    postal_code: str
    origin_lon: float
    origin_lat: float
    area_m2: float
    mask_scale_px_per_m: float
    wkb_geometry: bytes
    _local_geom: BaseGeometry | None = None
    _search_geom: BaseGeometry | None = None

    def get_local_geom(self) -> BaseGeometry:
        if self._local_geom is None:
            geom = shapely.from_wkb(self.wkb_geometry)
            local_geom, _, _ = project_geometry_to_local_m(
                geom,
                self.origin_lon,
                self.origin_lat,
            )
            self._local_geom = local_geom
        return self._local_geom

    def get_search_geom(self) -> BaseGeometry:
        if self._search_geom is None:
            lg = self.get_local_geom()
            if shapely.get_num_coordinates(lg) > 800:
                tol_m = 0.35 / max(self.mask_scale_px_per_m, 1e-6)
                self._search_geom = lg.simplify(tol_m, preserve_topology=True)
            else:
                self._search_geom = lg
        return self._search_geom


@dataclass(slots=True)
class PlacementResult:
    """Matched placement for one target component."""

    frame_idx: int
    component_id: int
    track_id: int
    placement_id: int
    area_id: int
    draw_order: int
    tx_px: float
    ty_px: float
    scale_px_per_m: float
    angle_rad: float
    iou: float
    matrix_2x3: np.ndarray


@dataclass(slots=True)
class _PrevTrack:
    track_id: int
    area_id: int
    cx: float
    cy: float
    area_px: int
    angle_rad: float
    bbox: tuple[int, int, int, int]


def wrap_angle_diff(target_angle: float, reference_angle: float) -> float:
    """Return signed smallest angular difference target - reference in [-pi, pi]."""
    diff = target_angle - reference_angle
    return float(math.atan2(math.sin(diff), math.cos(diff)))


def compute_mask_iou(cand_bool: np.ndarray, target_bool: np.ndarray) -> float:
    """Compute filled-mask IoU between two boolean arrays of identical shape."""
    inter = int(np.count_nonzero(cand_bool & target_bool))
    if inter == 0:
        return 0.0
    union = int(np.count_nonzero(cand_bool | target_bool))
    return float(inter / union) if union > 0 else 0.0


class PostalIndex:
    """Loaded index for fast two-stage postal polygon matching."""

    def __init__(self, index_dir: Path) -> None:
        self.index_dir = index_dir
        table = pq.read_table(index_dir / "areas.parquet")
        self.descriptors = np.load(index_dir / "descriptors.npy", mmap_mode=None).astype(np.float32)
        self.desc_sq_norms = np.einsum("ij,ij->i", self.descriptors, self.descriptors)
        self.packed_masks = np.load(index_dir / "masks_64_packed.npy")
        stats = np.load(index_dir / "desc_stats.npz")
        self.desc_mean = stats["mean"].astype(np.float32)
        self.desc_std = stats["std"].astype(np.float32)

        cols = table.to_pydict()
        n = len(cols["area_id"])
        self.areas: list[AreaEntry] = [
            AreaEntry(
                area_id=int(cols["area_id"][i]),
                postal_code=str(cols["postal_code"][i]),
                origin_lon=float(cols["origin_lon"][i]),
                origin_lat=float(cols["origin_lat"][i]),
                area_m2=float(cols["area_m2"][i]),
                mask_scale_px_per_m=float(cols["mask_scale_px_per_m"][i]),
                wkb_geometry=bytes(cols["wkb_geometry"][i]),
            )
            for i in range(n)
        ]

    def __len__(self) -> int:
        return len(self.areas)

    def unpack_mask_64(self, area_id: int) -> np.ndarray:
        """Unpack stored 64x64 uint8 mask (0 or 255) for an area_id."""
        bits = np.unpackbits(self.packed_masks[area_id])[: MASK_SIZE * MASK_SIZE]
        return (bits.reshape(MASK_SIZE, MASK_SIZE) * 255).astype(np.uint8)

    def retrieve_top_k(
        self,
        comp_mask_tight: np.ndarray,
        top_k: int = 32,
        extra_area_ids: list[int] | None = None,
    ) -> list[int]:
        """Return candidate area_ids ranked by descriptor Euclidean distance."""
        q_raw, _, _, _ = compute_mask_descriptor(comp_mask_tight)
        q = ((q_raw - self.desc_mean) / self.desc_std).astype(np.float32)
        q_norm = float(np.dot(q, q))
        dists = self.desc_sq_norms - 2.0 * (self.descriptors @ q) + q_norm
        k = min(top_k, len(self.areas))
        top_idx = np.argpartition(dists, k - 1)[:k]
        top_idx = top_idx[np.argsort(dists[top_idx])]
        result = [int(i) for i in top_idx]
        if extra_area_ids:
            seen = set(result)
            for aid in extra_area_ids:
                if 0 <= aid < len(self.areas) and aid not in seen:
                    result.append(aid)
                    seen.add(aid)
        return result


def _make_target_sweep_mask(comp: TargetComponent) -> tuple[np.ndarray, float]:
    """Center and isotropically scale a target component onto a padded sweep mask."""
    x, y, w, h = comp.bbox
    tight = comp.mask_full[y : y + h, x : x + w]
    ys, xs = np.nonzero(tight)
    if len(xs) == 0:
        return np.zeros((SWEEP_SIZE, SWEEP_SIZE), dtype=bool), 1.0

    cx_local = comp.centroid_x - x
    cy_local = comp.centroid_y - y
    max_r = float(np.hypot(xs - cx_local, ys - cy_local).max())
    canvas_scale = SWEEP_MAX_RADIUS / max(max_r, 1.0)

    warped = cv2.warpAffine(
        tight.astype(np.uint8) * 255,
        np.array(
            [
                [canvas_scale, 0.0, SWEEP_CENTER - canvas_scale * cx_local],
                [0.0, canvas_scale, SWEEP_CENTER - canvas_scale * cy_local],
            ],
            dtype=np.float64,
        ),
        (SWEEP_SIZE, SWEEP_SIZE),
        flags=cv2.INTER_NEAREST,
        borderValue=0,
    )
    return warped > 0, float(canvas_scale)


def _sweep_candidate_angles(
    cand_mask_64: np.ndarray,
    cand_mask_scale: float,
    cand_area_m2: float,
    target_sweep_bool: np.ndarray,
    target_area_px: int,
    target_sweep_scale: float,
    angle_step_deg: int = 15,
) -> list[tuple[float, float]]:
    """Sweep positive rotations [0, 360) and return [(iou, angle_rad), ...] sorted desc."""
    s_init_px_per_m = math.sqrt(max(target_area_px, 1) / max(cand_area_m2, 1.0))
    rel_zoom = (s_init_px_per_m * target_sweep_scale) / max(cand_mask_scale, 1e-9)

    results: list[tuple[float, float]] = []
    for deg in range(0, 360, angle_step_deg):
        rad = math.radians(deg)
        c = math.cos(rad) * rel_zoom
        s = math.sin(rad) * rel_zoom
        # Map (MASK_CENTER, MASK_CENTER) -> (SWEEP_CENTER, SWEEP_CENTER)
        tx = SWEEP_CENTER - (c * MASK_CENTER - s * MASK_CENTER)
        ty = SWEEP_CENTER - (s * MASK_CENTER + c * MASK_CENTER)
        mat = np.array([[c, -s, tx], [s, c, ty]], dtype=np.float64)
        warped = cv2.warpAffine(
            cand_mask_64,
            mat,
            (SWEEP_SIZE, SWEEP_SIZE),
            flags=cv2.INTER_NEAREST,
            borderValue=0,
        )
        iou = compute_mask_iou(warped > 0, target_sweep_bool)
        results.append((iou, rad))

    results.sort(key=lambda item: item[0], reverse=True)
    return results


def _refine_pose_on_frame(
    geom: BaseGeometry,
    target_full: np.ndarray,
    init_tx: float,
    init_ty: float,
    init_scale: float,
    init_angle: float,
    prefer_angle: float | None = None,
) -> tuple[float, float, float, float, float]:
    """Coordinate search over (angle, log_scale, tx, ty) maximizing full-frame mask IoU."""
    h, w = target_full.shape
    best_tx = init_tx
    best_ty = init_ty
    best_log_s = math.log(max(init_scale, 1e-9))
    best_angle = init_angle

    def _eval(tx: float, ty: float, log_s: float, ang: float) -> float:
        mat = similarity_matrix(tx, ty, math.exp(log_s), ang)
        mask = rasterize_local_geometry(geom, mat, w, h, supersample=1) > 0
        return compute_mask_iou(mask, target_full)

    best_iou = _eval(best_tx, best_ty, best_log_s, best_angle)

    schedules = [
        (math.radians(8.0), 0.14, 4.0),
        (math.radians(4.0), 0.07, 2.0),
        (math.radians(2.0), 0.035, 1.0),
        (math.radians(1.0), 0.015, 0.5),
    ]

    for d_ang, d_ls, d_xy in schedules:
        improved = True
        iters = 0
        while improved and iters < 3:
            improved = False
            iters += 1
            for delta in (-d_ang, d_ang):
                cand_ang = (best_angle + delta) % (2.0 * math.pi)
                score = _eval(best_tx, best_ty, best_log_s, cand_ang)
                if score > best_iou + 1e-6:
                    best_iou = score
                    best_angle = cand_ang
                    improved = True
                elif (
                    prefer_angle is not None
                    and abs(score - best_iou) <= 0.005
                    and abs(wrap_angle_diff(cand_ang, prefer_angle))
                    < abs(wrap_angle_diff(best_angle, prefer_angle))
                ):
                    best_iou = max(best_iou, score)
                    best_angle = cand_ang

            for delta in (-d_ls, d_ls):
                cand_ls = best_log_s + delta
                score = _eval(best_tx, best_ty, cand_ls, best_angle)
                if score > best_iou + 1e-6:
                    best_iou = score
                    best_log_s = cand_ls
                    improved = True

            for delta in (-d_xy, d_xy):
                cand_tx = best_tx + delta
                score = _eval(cand_tx, best_ty, best_log_s, best_angle)
                if score > best_iou + 1e-6:
                    best_iou = score
                    best_tx = cand_tx
                    improved = True

            for delta in (-d_xy, d_xy):
                cand_ty = best_ty + delta
                score = _eval(best_tx, cand_ty, best_log_s, best_angle)
                if score > best_iou + 1e-6:
                    best_iou = score
                    best_ty = cand_ty
                    improved = True

    return best_iou, best_tx, best_ty, math.exp(best_log_s), best_angle


class ShapeMatcher:
    """Match frame components to postal code polygons with lightweight temporal tracking."""

    def __init__(
        self,
        index: PostalIndex,
        top_k: int = 32,
        retain_iou_margin: float = 0.02,
        num_sweep_finalists: int = 4,
    ) -> None:
        self.index = index
        self.top_k = top_k
        self.retain_iou_margin = retain_iou_margin
        self.num_sweep_finalists = num_sweep_finalists
        self._prev_tracks: list[_PrevTrack] = []
        self._prev_fg_color: int | None = None
        self._next_track_id = 1

    def reset_tracking(self) -> None:
        self._prev_tracks = []

    def _associate_track(self, comp: TargetComponent) -> _PrevTrack | None:
        if not self._prev_tracks:
            return None
        best_track: _PrevTrack | None = None
        best_score = -1.0
        for tr in self._prev_tracks:
            dist = math.hypot(comp.centroid_x - tr.cx, comp.centroid_y - tr.cy)
            max_dim = max(comp.bbox[2], comp.bbox[3], tr.bbox[2], tr.bbox[3], 16)
            if dist > 0.75 * max_dim:
                continue
            area_ratio = min(comp.area_px, tr.area_px) / max(comp.area_px, tr.area_px, 1)
            if area_ratio < 0.25:
                continue
            score = area_ratio - dist / (2.0 * max_dim)
            if score > best_score:
                best_score = score
                best_track = tr
        return best_track

    def match_component(
        self,
        frame_idx: int,
        comp: TargetComponent,
        prev_track: _PrevTrack | None = None,
    ) -> PlacementResult:
        """Match a single TargetComponent against the postal polygon index."""
        x, y, w, h = comp.bbox
        tight_mask = comp.mask_full[y : y + h, x : x + w]
        extra = [prev_track.area_id] if prev_track is not None else None
        cand_ids = self.index.retrieve_top_k(tight_mask, top_k=self.top_k, extra_area_ids=extra)

        target_sweep, target_sweep_scale = _make_target_sweep_mask(comp)
        sweep_peaks: list[tuple[float, int, float]] = []

        for aid in cand_ids:
            entry = self.index.areas[aid]
            mask_64 = self.index.unpack_mask_64(aid)
            ang_scores = _sweep_candidate_angles(
                mask_64,
                entry.mask_scale_px_per_m,
                entry.area_m2,
                target_sweep,
                comp.area_px,
                target_sweep_scale,
                angle_step_deg=15,
            )
            # Keep best angle, plus a distinct secondary peak (>= 30 deg away) for symmetry
            best_s, best_a = ang_scores[0]
            sweep_peaks.append((best_s, aid, best_a))
            for sec_s, sec_a in ang_scores[1:]:
                if abs(wrap_angle_diff(sec_a, best_a)) >= math.radians(30.0):
                    if sec_s >= best_s - 0.03:
                        sweep_peaks.append((sec_s, aid, sec_a))
                    break

        sweep_peaks.sort(key=lambda item: item[0], reverse=True)
        finalists = sweep_peaks[: self.num_sweep_finalists]

        # Ensure tracked previous area_id is always evaluated in fine stage
        if prev_track is not None and not any(aid == prev_track.area_id for _, aid, _ in finalists):
            prev_best = [p for p in sweep_peaks if p[1] == prev_track.area_id]
            if prev_best:
                finalists.append(prev_best[0])

        h_frame, w_frame = comp.mask_full.shape
        refined: list[tuple[float, int, float, float, float, float]] = []

        for _, aid, init_ang in finalists:
            entry = self.index.areas[aid]
            s_init = math.sqrt(max(comp.area_px, 1) / max(entry.area_m2, 1.0))
            prefer_ang = (
                prev_track.angle_rad
                if (prev_track is not None and prev_track.area_id == aid)
                else None
            )
            iou_s, tx, ty, sc, ang = _refine_pose_on_frame(
                entry.get_search_geom(),
                comp.mask_full,
                comp.centroid_x,
                comp.centroid_y,
                s_init,
                init_ang,
                prefer_angle=prefer_ang,
            )
            # Re-score using exact unsimplified original geometry
            mat = similarity_matrix(tx, ty, sc, ang)
            exact_mask = rasterize_local_geometry(
                entry.get_local_geom(), mat, w_frame, h_frame, supersample=1
            )
            exact_iou = compute_mask_iou(exact_mask > 0, comp.mask_full)
            refined.append((exact_iou, aid, tx, ty, sc, ang))

        refined.sort(key=lambda item: item[0], reverse=True)
        best_iou, best_aid, best_tx, best_ty, best_sc, best_ang = refined[0]

        # Hysteresis retention for tracked previous polygon
        if prev_track is not None and best_aid != prev_track.area_id:
            for cand in refined:
                if cand[1] == prev_track.area_id:
                    if cand[0] >= best_iou - self.retain_iou_margin:
                        best_iou, best_aid, best_tx, best_ty, best_sc, best_ang = cand
                    break

        track_id = prev_track.track_id if prev_track is not None else self._next_track_id
        if prev_track is None:
            self._next_track_id += 1

        mat = similarity_matrix(best_tx, best_ty, best_sc, best_ang)
        return PlacementResult(
            frame_idx=frame_idx,
            component_id=comp.component_id,
            track_id=track_id,
            placement_id=0,
            area_id=best_aid,
            draw_order=0,
            tx_px=best_tx,
            ty_px=best_ty,
            scale_px_per_m=best_sc,
            angle_rad=best_ang,
            iou=best_iou,
            matrix_2x3=mat,
        )

    def match_frame(self, frame: FrameData) -> list[PlacementResult]:
        """Match all foreground components in one FrameData and update tracking state."""
        if frame.is_cut or (
            self._prev_fg_color is not None and frame.fg_color != self._prev_fg_color
        ):
            self.reset_tracking()
        self._prev_fg_color = frame.fg_color

        placements: list[PlacementResult] = []
        next_tracks: list[_PrevTrack] = []
        used_prev_tracks: set[int] = set()

        for comp in frame.components:
            cand_track = self._associate_track(comp)
            if cand_track is not None and cand_track.track_id in used_prev_tracks:
                cand_track = None
            res = self.match_component(frame.frame_idx, comp, prev_track=cand_track)
            res.placement_id = len(placements)
            res.draw_order = len(placements)
            placements.append(res)

            used_prev_tracks.add(res.track_id)
            next_tracks.append(
                _PrevTrack(
                    track_id=res.track_id,
                    area_id=res.area_id,
                    cx=comp.centroid_x,
                    cy=comp.centroid_y,
                    area_px=comp.area_px,
                    angle_rad=res.angle_rad,
                    bbox=comp.bbox,
                )
            )

        self._prev_tracks = next_tracks
        return placements
