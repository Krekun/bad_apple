"""Video frame decoding, polarity hysteresis, cut detection, and connected components."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass(slots=True)
class TargetComponent:
    """One connected foreground component in a video frame."""

    component_id: int
    area_px: int
    centroid_x: float
    centroid_y: float
    bbox: tuple[int, int, int, int]  # x, y, w, h
    mask_full: np.ndarray  # bool (H, W)


@dataclass(slots=True)
class FrameData:
    """Decoded frame metadata and extracted foreground components."""

    frame_idx: int
    pts_sec: float
    fg_color: int
    bg_color: int
    black_fraction: float
    is_cut: bool
    components: list[TargetComponent]


class PolarityTracker:
    """Track foreground polarity (0=black, 255=white) with hysteresis and cut resets."""

    def __init__(self, low: float = 0.47, high: float = 0.53) -> None:
        self.low = low
        self.high = high
        self.fg_color: int | None = None

    def update(self, black_fraction: float, is_cut: bool) -> tuple[int, int]:
        """Return (fg_color, bg_color) for the current frame."""
        if self.fg_color is None or is_cut:
            self.fg_color = 0 if black_fraction <= 0.5 else 255
        elif self.fg_color == 0 and black_fraction > self.high:
            self.fg_color = 255
        elif self.fg_color == 255 and black_fraction < self.low:
            self.fg_color = 0

        bg_color = 255 - self.fg_color
        return self.fg_color, bg_color


def extract_components(
    fg_mask: np.ndarray,
    min_area_px: int = 16,
) -> list[TargetComponent]:
    """Extract 8-connected components above min_area_px, ordered largest-first."""
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
        fg_mask.astype(np.uint8),
        connectivity=8,
    )
    comps: list[TargetComponent] = []
    for label_idx in range(1, num_labels):
        area = int(stats[label_idx, cv2.CC_STAT_AREA])
        if area < min_area_px:
            continue
        x = int(stats[label_idx, cv2.CC_STAT_LEFT])
        y = int(stats[label_idx, cv2.CC_STAT_TOP])
        w = int(stats[label_idx, cv2.CC_STAT_WIDTH])
        h = int(stats[label_idx, cv2.CC_STAT_HEIGHT])
        cx = float(centroids[label_idx, 0])
        cy = float(centroids[label_idx, 1])
        comps.append(
            TargetComponent(
                component_id=len(comps),
                area_px=area,
                centroid_x=cx,
                centroid_y=cy,
                bbox=(x, y, w, h),
                mask_full=(labels == label_idx),
            )
        )
    comps.sort(key=lambda c: c.area_px, reverse=True)
    for idx, c in enumerate(comps):
        c.component_id = idx
    return comps


def get_video_info(video_path: Path) -> tuple[int, int, float, int]:
    """Return (width, height, fps, frame_count) for a video file."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")
    try:
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        return width, height, fps, count
    finally:
        cap.release()


def iter_video_frames(
    video_path: Path,
    start_frame: int = 0,
    end_frame: int = -1,
    threshold: int = 128,
    cut_xor_threshold: float = 0.35,
    min_area_px: int = 16,
    hysteresis_low: float = 0.47,
    hysteresis_high: float = 0.53,
    uniform_eps: float = 0.001,
    single_component: bool = False,
) -> Iterator[FrameData]:
    """Decode video frames and yield FrameData objects."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")

    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        if start_frame > 0:
            cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

        tracker = PolarityTracker(low=hysteresis_low, high=hysteresis_high)
        prev_is_black: np.ndarray | None = None
        frame_idx = start_frame

        while True:
            if end_frame >= 0 and frame_idx >= end_frame:
                break
            ok, bgr = cap.read()
            if not ok:
                break

            gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
            is_black = gray < threshold
            black_fraction = float(is_black.mean())

            is_cut = False
            if prev_is_black is not None:
                xor_frac = float(np.logical_xor(is_black, prev_is_black).mean())
                is_cut = xor_frac > cut_xor_threshold
            prev_is_black = is_black

            fg_color, bg_color = tracker.update(black_fraction, is_cut)
            pts_sec = float(frame_idx / fps)

            if black_fraction < uniform_eps or black_fraction > (1.0 - uniform_eps):
                components: list[TargetComponent] = []
            else:
                fg_mask = is_black if fg_color == 0 else ~is_black
                if single_component:
                    ys, xs = np.nonzero(fg_mask)
                    if len(xs) < min_area_px:
                        components = []
                    else:
                        x0, x1 = int(xs.min()), int(xs.max())
                        y0, y1 = int(ys.min()), int(ys.max())
                        components = [
                            TargetComponent(
                                component_id=0,
                                area_px=len(xs),
                                centroid_x=float(xs.mean()),
                                centroid_y=float(ys.mean()),
                                bbox=(x0, y0, x1 - x0 + 1, y1 - y0 + 1),
                                mask_full=fg_mask,
                            )
                        ]
                else:
                    components = extract_components(fg_mask, min_area_px=min_area_px)

            yield FrameData(
                frame_idx=frame_idx,
                pts_sec=pts_sec,
                fg_color=fg_color,
                bg_color=bg_color,
                black_fraction=black_fraction,
                is_cut=is_cut,
                components=components,
            )
            frame_idx += 1
    finally:
        cap.release()
