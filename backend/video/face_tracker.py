"""
CPU-Fast Subject & Speaker Face Tracker powered by OpenCV 5.0+ FaceDetectorYN (YuNet)
with classical OpenCV/NumPy fallbacks.

Runs 100% locally on CPU without PyTorch/TensorFlow/YOLO:
1. OpenCV built-in `FaceDetectorYN` (YuNet ~230 KB official ONNX): true human face + 5-landmark
   detection immune to orange/wood props, foliage, logos, and waving hand gestures.
2. Universal corner watermark/miniature-toy rejection & landmark-locked lip motion scoring.
3. Optional Haar Cascade + YCrCb/HSV skin-head fallback when YuNet weights are unavailable,
   plus NumPy FFT Spectral Residual saliency fallback for non-human videos (gaming/tutorials).
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger("cheat-clip-pro.face-tracker")
_YUNET_TLS = threading.local()
_YUNET_FILENAME = "face_detection_yunet_2023mar.onnx"


def _resolve_yunet_model_path(
    cascades_dir: Optional[Path] = None,
    base_dir: Optional[Path] = None,
) -> Optional[Path]:
    """Finds the official OpenCV YuNet ONNX weights across standard backend cascade roots."""
    candidates: List[Path] = []
    if cascades_dir:
        candidates.append(Path(cascades_dir) / _YUNET_FILENAME)
    if base_dir:
        candidates.append(Path(base_dir) / "cascades" / _YUNET_FILENAME)
        candidates.append(Path(base_dir) / _YUNET_FILENAME)
    pkg_backend = Path(__file__).resolve().parent.parent
    candidates.append(pkg_backend / "cascades" / _YUNET_FILENAME)
    candidates.append(pkg_backend / _YUNET_FILENAME)
    for p in candidates:
        try:
            if p.exists() and p.is_file() and p.stat().st_size >= 100000:
                return p
        except OSError:
            continue
    return None


def _get_yunet_detector(
    input_size: Tuple[int, int],
    cascades_dir: Optional[Path] = None,
    base_dir: Optional[Path] = None,
) -> Optional[Any]:
    """Thread-local cached `cv2.FaceDetectorYN` instance safe under concurrent asyncio workers."""
    import cv2

    face_cls = getattr(cv2, "FaceDetectorYN", None)
    if face_cls is None:
        return None
    model_path = _resolve_yunet_model_path(cascades_dir=cascades_dir, base_dir=base_dir)
    if model_path is None:
        return None

    cache = getattr(_YUNET_TLS, "detectors", None)
    if cache is None:
        cache = {}
        _YUNET_TLS.detectors = cache
    key = (str(model_path), int(input_size[0]), int(input_size[1]))
    det = cache.get(key)
    if det is None:
        try:
            det = face_cls.create(str(model_path), "", (int(input_size[0]), int(input_size[1])), 0.40, 0.30, 50)
            cache[key] = det
        except Exception as exc:
            logger.debug(f"YuNet FaceDetectorYN init failed: {exc}")
            return None
    return det


def _get_crop_half_width(aspect_ratio: str = "9:16", camera_zoom: float = 1.0) -> float:
    """Half of normalized source width covered by the target viewport crop."""
    zoom = max(1.0, min(2.5, float(camera_zoom or 1.0)))
    if aspect_ratio in ("9:16", "9:16_split", "9:16_adaptive"):
        return ((9.0 / 16.0) / (16.0 / 9.0)) / (2.0 * zoom)
    if aspect_ratio == "1:1":
        return (1.0 / (16.0 / 9.0)) / (2.0 * zoom)
    if aspect_ratio == "4:3":
        return ((4.0 / 3.0) / (16.0 / 9.0)) / (2.0 * zoom)
    return 0.5 / zoom


def cx_to_split_box_crop_percent(cx: float, box_zoom: float = 1.25) -> int:
    """Maps normalized horizontal subject center (0..1) to a 9:8 half-split box crop percent (0..100)."""
    z = max(1.0, min(2.5, float(box_zoom or 1.25)))
    half_w = min(0.45, ((9.0 / 8.0) / (16.0 / 9.0)) / (2.0 * z))
    span = max(0.05, 1.0 - 2.0 * half_w)
    safe_cx = max(half_w, min(1.0 - half_w, float(cx)))
    ratio = max(0.0, min(1.0, (safe_cx - half_w) / span))
    return int(round(ratio * 100.0))


def _extract_distinct_fg_speakers(
    cands: List[Dict[str, Any]],
    min_sep: float = 0.11,
) -> List[Dict[str, Any]]:
    """
    Filters out background extras and tiny corner watermark ghosts, returning
    distinct foreground speakers sorted left-to-right.
    """
    if not cands:
        return []
    interior = [
        c for c in cands
        if not ((float(c.get("cx", 0.5)) <= 0.055 or float(c.get("cx", 0.5)) >= 0.945) and float(c.get("w", 0.0)) < 0.085)
    ] or cands
    max_w = max(float(c.get("w", 0.0)) for c in interior)
    fg = [
        c for c in interior
        if (float(c.get("w", 0.0)) >= 0.042 or abs(float(c.get("cx", 0.5)) - 0.5) <= 0.36)
        and float(c.get("cy", 0.35)) <= 0.62
        and float(c.get("hv_ratio", 1.0)) >= 0.72
        and not (max_w >= 0.11 and float(c.get("w", 0.0)) < 0.055)
    ]
    pool = sorted(fg or interior, key=lambda c: float(c.get("cx", 0.5)))
    distinct: List[Dict[str, Any]] = []
    for c in pool:
        cx = float(c.get("cx", 0.5))
        if distinct and abs(cx - float(distinct[-1].get("cx", 0.5))) < min_sep:
            prev_score = float(distinct[-1].get("conf", 0.6)) * float(distinct[-1].get("w", 0.08))
            cur_score = float(c.get("conf", 0.6)) * float(c.get("w", 0.08))
            if cur_score > prev_score:
                distinct[-1] = c
        else:
            distinct.append(c)
    return distinct


def _crop_percent_to_window(
    crop_x: int,
    aspect_ratio: str = "9:16",
    camera_zoom: float = 1.0,
) -> Tuple[float, float, float]:
    """Maps horizontal crop percent (0..100) back to `(win_left, win_cx, win_right)` in [0..1]."""
    half_w = _get_crop_half_width(aspect_ratio=aspect_ratio, camera_zoom=camera_zoom)
    span = max(0.05, 1.0 - 2.0 * half_w)
    ratio = max(0.0, min(1.0, float(crop_x) / 100.0))
    win_cx = half_w + ratio * span
    return (max(0.0, win_cx - half_w), win_cx, min(1.0, win_cx + half_w))


def cx_to_crop_percent(
    cx: float,
    aspect_ratio: str = "9:16",
    camera_zoom: float = 1.0,
) -> int:
    """Maps normalized horizontal subject center (0..1) to FFmpeg horizontal crop percent (0..100)."""
    half_w = _get_crop_half_width(aspect_ratio=aspect_ratio, camera_zoom=camera_zoom)
    span = max(0.05, 1.0 - 2.0 * half_w)
    safe_cx = max(half_w, min(1.0 - half_w, float(cx)))
    ratio = max(0.0, min(1.0, (safe_cx - half_w) / span))
    return int(round(ratio * 100.0))


def format_crop_label(crop_x: int) -> str:
    """Human-readable label for a horizontal crop percentage."""
    if 45 <= crop_x <= 55:
        return f"Tengah ({crop_x}%)"
    if crop_x < 45:
        return f"Fokus Kiri ({crop_x}%)"
    return f"Fokus Kanan ({crop_x}%)"


def detect_image_saliency_center(frame: Any) -> Tuple[float, float]:
    """
    Computes Hou & Zhang Spectral Residual visual saliency center of mass using pure NumPy + OpenCV.
    Works across OpenCV 4.x and 5.x without needing opencv-contrib's `cv2.saliency`.
    """
    try:
        import cv2

        if frame is None or getattr(frame, "size", 0) == 0:
            return 0.50, 0.35

        small = cv2.resize(frame, (96, 64), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32)

        fft = np.fft.fft2(gray)
        log_amp = np.log(np.abs(fft) + 1e-6)
        phase = np.angle(fft)

        avg_log_amp = cv2.boxFilter(log_amp, -1, (3, 3))
        spectral_residual = log_amp - avg_log_amp

        sal_complex = np.exp(spectral_residual + 1j * phase)
        sal_map = np.abs(np.fft.ifft2(sal_complex)) ** 2
        sal_map = cv2.GaussianBlur(sal_map.astype(np.float32), (9, 9), 2.5)

        thresh = float(np.percentile(sal_map, 80))
        filtered = np.where(sal_map >= thresh, sal_map, 0.0)
        total = float(filtered.sum())
        if total > 1e-6:
            sh, sw = filtered.shape
            y_idx, x_idx = np.indices((sh, sw), dtype=np.float32)
            cx = float((filtered * x_idx).sum() / (total * sw))
            cy = float((filtered * y_idx).sum() / (total * sh))
            return max(0.18, min(0.82, cx)), max(0.18, min(0.80, cy))
    except Exception as exc:
        logger.debug(f"Spectral residual saliency fallback: {exc}")
    return 0.50, 0.35


def detect_video_saliency_and_motion_center(sampled_small_frames: List[Any]) -> Tuple[float, float]:
    """
    Computes combined motion + visual saliency centroid across sampled video frames
    for non-human content (gameplay, product B-roll, UI tutorials, etc.).
    """
    if not sampled_small_frames:
        return 0.50, 0.35

    try:
        import cv2

        centers: List[Tuple[float, float, float]] = []
        prev_gray = None

        for frame in sampled_small_frames:
            if frame is None or getattr(frame, "size", 0) == 0:
                continue
            small = cv2.resize(frame, (192, 108), interpolation=cv2.INTER_AREA)
            gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)

            sal_cx, sal_cy = detect_image_saliency_center(small)
            sal_weight = 1.0

            motion_cx, motion_cy, motion_weight = 0.5, 0.5, 0.0
            if prev_gray is not None:
                diff = cv2.absdiff(gray, prev_gray)
                _, motion_mask = cv2.threshold(diff, 22, 255, cv2.THRESH_BINARY)
                mtotal = float(motion_mask.sum())
                if mtotal > 255.0 * 18.0:
                    mh, mw = motion_mask.shape
                    my, mx = np.indices((mh, mw), dtype=np.float32)
                    motion_cx = float((motion_mask * mx).sum() / (mtotal * mw))
                    motion_cy = float((motion_mask * my).sum() / (mtotal * mh))
                    motion_weight = min(3.0, mtotal / (255.0 * 140.0))

            prev_gray = gray
            if motion_weight > 0.0:
                fcx = (sal_cx * sal_weight + motion_cx * motion_weight) / (sal_weight + motion_weight)
                fcy = (sal_cy * sal_weight + motion_cy * motion_weight) / (sal_weight + motion_weight)
                wgt = sal_weight + motion_weight
            else:
                fcx, fcy, wgt = sal_cx, sal_cy, sal_weight
            centers.append((fcx, fcy, wgt))

        if centers:
            tot_w = sum(c[2] for c in centers)
            if tot_w > 0:
                avg_x = sum(c[0] * c[2] for c in centers) / tot_w
                avg_y = sum(c[1] * c[2] for c in centers) / tot_w
                return max(0.18, min(0.82, avg_x)), max(0.18, min(0.80, avg_y))
    except Exception as exc:
        logger.debug(f"Video saliency/motion fallback: {exc}")

    return 0.50, 0.35


def _iou(box_a: Dict[str, Any], box_b: Dict[str, Any]) -> float:
    ax0 = box_a["cx"] - box_a["w"] / 2.0
    ay0 = box_a["cy"] - box_a["h"] / 2.0
    ax1 = box_a["cx"] + box_a["w"] / 2.0
    ay1 = box_a["cy"] + box_a["h"] / 2.0

    bx0 = box_b["cx"] - box_b["w"] / 2.0
    by0 = box_b["cy"] - box_b["h"] / 2.0
    bx1 = box_b["cx"] + box_b["w"] / 2.0
    by1 = box_b["cy"] + box_b["h"] / 2.0

    ix0, iy0 = max(ax0, bx0), max(ay0, by0)
    ix1, iy1 = min(ax1, bx1), min(ay1, by1)
    if ix1 <= ix0 or iy1 <= iy0:
        return 0.0
    inter = (ix1 - ix0) * (iy1 - iy0)
    union = (box_a["w"] * box_a["h"]) + (box_b["w"] * box_b["h"]) - inter
    return inter / max(1e-6, union)


def _dedupe_candidates(candidates: List[Dict[str, Any]], iou_thresh: float = 0.40) -> List[Dict[str, Any]]:
    ordered = sorted(candidates, key=lambda c: (c.get("priority", 0), c.get("conf", 0.0), c["w"] * c["h"]), reverse=True)
    kept: List[Dict[str, Any]] = []
    for cand in ordered:
        if all(_iou(cand, prev) < iou_thresh for prev in kept):
            kept.append(cand)
    return kept


def _load_optional_haar_cascades(cascades_dir: Optional[Path] = None, base_dir: Optional[Path] = None) -> List[Tuple[str, Any]]:
    """Loads classic OpenCV Haar XMLs if the installed cv2 exposes `CascadeClassifier` (OpenCV 4.x)."""
    try:
        import cv2
    except Exception:
        return []

    cascade_cls = getattr(cv2, "CascadeClassifier", None)
    if cascade_cls is None:
        return []

    specs = [
        ("frontal_alt2", "haarcascade_frontalface_alt2.xml"),
        ("frontal_default", "haarcascade_frontalface_default.xml"),
        ("frontal_alt", "haarcascade_frontalface_alt.xml"),
        ("profile", "haarcascade_profileface.xml"),
        ("upperbody", "haarcascade_upperbody.xml"),
    ]
    opencv_data_dir = getattr(cv2, "data", None)
    haarcascades_dir = getattr(opencv_data_dir, "haarcascades", None) if opencv_data_dir else None

    loaded: List[Tuple[str, Any]] = []
    for role, fname in specs:
        search_paths = []
        if cascades_dir:
            search_paths.append(Path(cascades_dir) / fname)
        if base_dir:
            search_paths.append(Path(base_dir) / fname)
            search_paths.append(Path(base_dir) / "cascades" / fname)
        if haarcascades_dir:
            search_paths.append(Path(haarcascades_dir) / fname)

        for p in search_paths:
            if p.exists():
                try:
                    c = cascade_cls(str(p))
                    if not c.empty():
                        loaded.append((role, c))
                        break
                except Exception:
                    pass
    return loaded


def _detect_haar_candidates(
    gray: Any,
    cascades: List[Tuple[str, Any]],
) -> List[Dict[str, Any]]:
    """Detects frontal, left/right side-profile (via mirror flip), and upper-body head anchors."""
    if not cascades or gray is None:
        return []

    import cv2

    fh, fw = gray.shape[:2]
    if fh <= 0 or fw <= 0:
        return []

    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    norm_gray = clahe.apply(gray)
    flipped_gray = cv2.flip(norm_gray, 1)
    min_face_sz = max(32, int(fh * 0.07))
    min_body_sz = max(64, int(fh * 0.18))

    out: List[Dict[str, Any]] = []
    for role, cascade in cascades:
        if role.startswith("frontal"):
            rects = cascade.detectMultiScale(
                norm_gray, scaleFactor=1.1, minNeighbors=5, minSize=(min_face_sz, min_face_sz)
            )
            for (fx, fy, bw, bh) in rects:
                aspect = float(bw) / max(1.0, float(bh))
                if 0.60 <= aspect <= 1.45:
                    out.append({
                        "cx": float(fx + bw / 2.0) / fw,
                        "cy": float(fy + bh / 2.0) / fh,
                        "w": float(bw) / fw,
                        "h": float(bh) / fh,
                        "conf": 0.85,
                        "priority": 3,
                        "source": role,
                    })
        elif role == "profile":
            # Left-facing profile pass
            for (fx, fy, bw, bh) in cascade.detectMultiScale(
                norm_gray, scaleFactor=1.1, minNeighbors=5, minSize=(min_face_sz, min_face_sz)
            ):
                aspect = float(bw) / max(1.0, float(bh))
                if 0.55 <= aspect <= 1.45:
                    out.append({
                        "cx": float(fx + bw / 2.0) / fw,
                        "cy": float(fy + bh / 2.0) / fh,
                        "w": float(bw) / fw,
                        "h": float(bh) / fh,
                        "conf": 0.80,
                        "priority": 3,
                        "source": "profile_left",
                    })
            # Right-facing profile pass (mirror flip)
            for (fx, fy, bw, bh) in cascade.detectMultiScale(
                flipped_gray, scaleFactor=1.1, minNeighbors=5, minSize=(min_face_sz, min_face_sz)
            ):
                aspect = float(bw) / max(1.0, float(bh))
                if 0.55 <= aspect <= 1.45:
                    orig_fx = fw - fx - bw
                    out.append({
                        "cx": float(orig_fx + bw / 2.0) / fw,
                        "cy": float(fy + bh / 2.0) / fh,
                        "w": float(bw) / fw,
                        "h": float(bh) / fh,
                        "conf": 0.80,
                        "priority": 3,
                        "source": "profile_right",
                    })
        elif role == "upperbody":
            for (fx, fy, bw, bh) in cascade.detectMultiScale(
                norm_gray, scaleFactor=1.1, minNeighbors=5, minSize=(min_body_sz, min_body_sz)
            ):
                # Anchor onto top-center head region of the upper-body bounding box
                head_w = bw * 0.45
                head_h = bh * 0.36
                out.append({
                    "cx": float(fx + bw / 2.0) / fw,
                    "cy": float(fy + bh * 0.27) / fh,
                    "w": float(head_w) / fw,
                    "h": float(head_h) / fh,
                    "conf": 0.62,
                    "priority": 1,
                    "source": "upperbody_head",
                })
    return out


def _detect_skin_head_candidates(frame: Any, is_streamer: bool = False) -> List[Dict[str, Any]]:
    """
    Pure OpenCV + NumPy classical YCrCb/HSV skin-head detector with Laplacian edge validation.
    Reliably finds frontal and side-profile human speakers (e.g. indoor podcasts with
    microphones/hijabs/headsets) even when Haar cascades are unavailable in OpenCV 5.0+.
    """
    if frame is None or getattr(frame, "size", 0) == 0:
        return []

    import cv2

    fh, fw = frame.shape[:2]
    target_w = 320
    target_h = max(90, int(round(fh * (target_w / max(1, fw)))))
    small = cv2.resize(frame, (target_w, target_h), interpolation=cv2.INTER_AREA)

    ycrcb = cv2.cvtColor(small, cv2.COLOR_BGR2YCrCb)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)

    y_ch, cr_ch, cb_ch = cv2.split(ycrcb)
    h_ch, s_ch, v_ch = cv2.split(hsv)

    # Intersect YCrCb human skin locus with HSV warm hue & non-gray saturation
    skin_mask = (
        (y_ch >= 36)
        & (cr_ch >= 131) & (cr_ch <= 175)
        & (cb_ch >= 75) & (cb_ch <= 131)
        & ((h_ch <= 26) | (h_ch >= 162))
        & (s_ch >= 18) & (s_ch <= 190)
        & (v_ch >= 42)
    ).astype(np.uint8) * 255

    # Clean noise and fuse split cheek/forehead fragments (e.g. glasses or boom mic shadows)
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    skin_mask = cv2.morphologyEx(skin_mask, cv2.MORPH_CLOSE, k_close)
    skin_mask = cv2.morphologyEx(skin_mask, cv2.MORPH_OPEN, k_open)

    # Guard against warm orange/wood background scenes masquerading as skin
    if float(np.count_nonzero(skin_mask)) / float(target_w * target_h) > 0.38:
        return []

    lap = np.abs(cv2.Laplacian(gray, cv2.CV_32F, ksize=3))
    gray_f = gray.astype(np.float32)
    gx = np.abs(cv2.Sobel(gray_f, cv2.CV_32F, 1, 0, ksize=3))
    gy = np.abs(cv2.Sobel(gray_f, cv2.CV_32F, 0, 1, ksize=3))
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(skin_mask, connectivity=8)

    raw_blobs: List[Dict[str, Any]] = []
    for idx in range(1, num_labels):
        bx = int(stats[idx, cv2.CC_STAT_LEFT])
        by = int(stats[idx, cv2.CC_STAT_TOP])
        bw_px = int(stats[idx, cv2.CC_STAT_WIDTH])
        bh_px = int(stats[idx, cv2.CC_STAT_HEIGHT])
        area_px = int(stats[idx, cv2.CC_STAT_AREA])

        bw = bw_px / float(target_w)
        bh = bh_px / float(target_h)
        cx = float(centroids[idx][0]) / float(target_w)
        cy = float(centroids[idx][1]) / float(target_h)

        if bw < 0.028 or bh < 0.038 or bw > 0.38 or bh > 0.52:
            continue
        # Compare true pixel aspect ratio (not stretched normalized 16:9 coordinates)
        aspect = float(bw_px) / max(1.0, float(bh_px))
        if not (0.36 <= aspect <= 1.75):
            continue
        fill_ratio = float(area_px) / max(1.0, float(bw_px * bh_px))
        if fill_ratio < 0.32:
            continue
        # Reject bottom table hands/props unless streamer bottom-corner mode
        if not is_streamer and (cy > 0.70 or (by + bh_px) / float(target_h) > 0.90):
            continue

        # Contour solidity separates solid human head ovals from splayed fingers / jagged limbs
        comp_mask = (labels[by:by + bh_px, bx:bx + bw_px] == idx).astype(np.uint8)
        cnts, _ = cv2.findContours(comp_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        hull_area = float(cv2.contourArea(cv2.convexHull(np.vstack(cnts)))) if cnts else float(area_px)
        solidity = float(area_px) / max(1.0, hull_area)

        # Facial structure check: horizontal eye/brow & mouth bars vs vertical finger gaps
        fy0 = by + int(bh_px * 0.16)
        fy1 = max(fy0 + 2, by + int(bh_px * 0.82))
        roi_gy = float(gy[fy0:fy1, bx:bx + bw_px].mean()) if fy1 > fy0 else 0.0
        roi_gx = float(gx[fy0:fy1, bx:bx + bw_px].mean()) if fy1 > fy0 else 0.0
        hv_ratio = roi_gy / max(0.5, roi_gx)

        # Torso / collar / shoulder support immediately underneath a real head
        ty0 = by + bh_px
        ty1 = min(target_h, ty0 + max(4, int(bh_px * 0.35)))
        tx0 = bx + int(bw_px * 0.15)
        tx1 = max(tx0 + 2, bx + bw_px - int(bw_px * 0.15))
        below_e = float(gy[ty0:ty1, tx0:tx1].mean() + gx[ty0:ty1, tx0:tx1].mean()) if ty1 > ty0 else 0.0

        # Universal hand / splayed-palm rejection (never let floating hands masquerade as faces)
        if not is_streamer:
            if aspect > 1.36 and below_e < 35.0:
                continue
            if solidity < 0.72 and fill_ratio < 0.45:
                continue
            if hv_ratio < 0.72 and (fill_ratio < 0.50 or solidity < 0.80):
                continue
            if hv_ratio < 0.65 and not (fill_ratio >= 0.62 and solidity >= 0.85):
                continue

        # Facial structure detail check (distinguishes eyes/lips/nose shadows from smooth flat objects)
        roi_lap = lap[by:by + bh_px, bx:bx + bw_px]
        texture_score = float(roi_lap.mean()) if roi_lap.size > 0 else 0.0
        if texture_score < 1.5:
            continue

        # Anchor horizontal center to the upper 62% head zone so open collars/hands don't pull cx sideways
        head_h = max(1, int(round(bh_px * 0.62)))
        head_xs = np.nonzero(labels[by:by + head_h, bx:bx + bw_px] == idx)[1]
        if head_xs.size >= 25:
            cx = float(bx + float(head_xs.mean())) / float(target_w)

        upper_prior = 1.35 if 0.14 <= cy <= 0.58 else 0.55
        struct_bonus = 1.05 if (hv_ratio >= 0.84 and solidity >= 0.78) else 0.82
        conf = min(0.94, (0.54 + min(0.22, texture_score * 0.004) + min(0.14, bw * bh * 4.0)) * upper_prior * struct_bonus)
        raw_blobs.append({
            "cx": cx,
            "cy": cy,
            "w": bw,
            "h": bh,
            "conf": round(conf, 3),
            "priority": 2,
            "hv_ratio": round(hv_ratio, 3),
            "solidity": round(solidity, 3),
            "below_e": round(below_e, 1),
            "source": "skin_head",
        })

    # Disambiguate lower hand gestures within full lateral arm reach of an established upper head
    filtered: List[Dict[str, Any]] = []
    for cand in raw_blobs:
        has_dominant_upper_head = any(
            other is not cand
            and other["cy"] <= 0.48
            and other.get("hv_ratio", 1.0) >= 0.76
            and other["conf"] >= 0.75
            and cand["cy"] >= max(0.50, other["cy"] + 0.14)
            and abs(other["cx"] - cand["cx"]) <= 0.48
            and (other["w"] * other["h"]) >= 0.40 * (cand["w"] * cand["h"])
            and (
                cand.get("below_e", 100.0) < 68.0
                or cand.get("hv_ratio", 1.0) < 0.85
                or abs(other["cx"] - cand["cx"]) < 0.22
            )
            for other in raw_blobs
        )
        if not has_dominant_upper_head:
            filtered.append(cand)

    return filtered


def _detect_yunet_candidates(
    frame: Any,
    is_streamer: bool = False,
    cascades_dir: Optional[Path] = None,
    base_dir: Optional[Path] = None,
) -> Optional[List[Dict[str, Any]]]:
    """
    Detects real human faces + 5 landmarks using OpenCV `FaceDetectorYN` (YuNet).
    Returns `None` only when YuNet is unavailable; returns `[]` on genuinely face-less frames.
    """
    if frame is None or getattr(frame, "size", 0) == 0:
        return None
    import cv2

    fh, fw = frame.shape[:2]
    det_w = 640
    det_h = max(180, int(round(fh * (det_w / max(1, fw)))))
    det = _get_yunet_detector((det_w, det_h), cascades_dir=cascades_dir, base_dir=base_dir)
    if det is None:
        return None

    resized = frame if (fw == det_w and fh == det_h) else cv2.resize(frame, (det_w, det_h), interpolation=cv2.INTER_AREA)
    _, raw_faces = det.detect(resized)
    if raw_faces is None or len(raw_faces) == 0:
        return []

    parsed: List[Dict[str, Any]] = []
    skin_cache: Optional[List[Dict[str, Any]]] = None
    for row in raw_faces:
        fx, fy, bw, bh = float(row[0]), float(row[1]), float(row[2]), float(row[3])
        score = float(row[14])
        w_norm = bw / float(det_w)
        h_norm = bh / float(det_h)
        cx = (fx + bw / 2.0) / float(det_w)
        cy = (fy + bh / 2.0) / float(det_h)

        # Reject miniature background props/dolls and small corner channel watermark icons
        if w_norm < 0.032 or h_norm < 0.050:
            continue
        if not is_streamer and (cx <= 0.14 or cx >= 0.86) and cy <= 0.18 and w_norm < 0.065:
            continue

        # Accept crisp detections (>=0.54), or side-profile/soft-lit faces (>=0.38) confirmed by classical skin-head
        if score < 0.54:
            if score < 0.38 or w_norm < 0.06:
                continue
            if skin_cache is None:
                skin_cache = _detect_skin_head_candidates(frame, is_streamer=is_streamer)
            cand_probe = {"cx": cx, "cy": cy, "w": w_norm, "h": h_norm}
            if not any(_iou(cand_probe, s) >= 0.30 for s in skin_cache):
                continue

        x_re, y_re, x_le, y_le = float(row[4]), float(row[5]), float(row[6]), float(row[7])
        x_rcm, y_rcm, x_lcm, y_lcm = float(row[10]), float(row[11]), float(row[12]), float(row[13])
        eye_cy = ((y_re + y_le) * 0.5) / float(det_h)
        mouth_cx = ((x_rcm + x_lcm) * 0.5) / float(det_w)
        mouth_cy = ((y_rcm + y_lcm) * 0.5) / float(det_h)
        mouth_span = max(abs(x_lcm - x_rcm) / float(det_w), w_norm * 0.36)

        # Expand face oval slightly (~1.16x) to represent full cranium + cap/hijab width cleanly
        head_w = min(0.45, w_norm * 1.16)
        parsed.append({
            "cx": cx,
            "cy": cy,
            "w": head_w,
            "h": h_norm,
            "raw_w": w_norm,
            "conf": round(min(0.99, score), 3),
            "priority": 4,
            "hv_ratio": 1.0,
            "solidity": 0.92,
            "mouth_cx": mouth_cx,
            "mouth_cy": mouth_cy,
            "mouth_span": mouth_span,
            "eye_cy": eye_cy,
            "source": "yunet",
        })

    if not is_streamer and any(c["raw_w"] >= 0.068 and c["conf"] >= 0.72 for c in parsed):
        parsed = [c for c in parsed if c["raw_w"] >= 0.048 or c["conf"] >= 0.85]
    return parsed


def detect_classical_faces_in_frame(
    frame: Any,
    cascades: Optional[List[Tuple[str, Any]]] = None,
    is_streamer: bool = False,
    cascades_dir: Optional[Path] = None,
    base_dir: Optional[Path] = None,
) -> List[Dict[str, Any]]:
    """
    Detects human faces via OpenCV `FaceDetectorYN` (YuNet) when available (eliminating false
    positives on orange props/wood/foliage/hands), falling back to Haar + skin-head offline.
    """
    if frame is None or getattr(frame, "size", 0) == 0:
        return []

    yunet_cands = _detect_yunet_candidates(
        frame, is_streamer=is_streamer, cascades_dir=cascades_dir, base_dir=base_dir
    )
    if yunet_cands is not None:
        return _dedupe_candidates(yunet_cands, iou_thresh=0.45)

    import cv2

    candidates: List[Dict[str, Any]] = []
    if cascades:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        candidates.extend(_detect_haar_candidates(gray, cascades))

    candidates.extend(_detect_skin_head_candidates(frame, is_streamer=is_streamer))
    return _dedupe_candidates(candidates, iou_thresh=0.40)


def _is_camera_cut(
    prev_bgr: Any,
    curr_bgr: Any,
    prev_gray: Any,
    curr_gray: Any,
) -> bool:
    """
    Detects genuine editorial camera angle cuts even in studios with large dark walls
    where global pixel mean diff stays low (~17). Combines changed-pixel percentage,
    HSV color histogram Bhattacharyya distance, and mean luma delta.
    """
    if prev_gray is None or curr_gray is None:
        return False
    import cv2

    diff = cv2.absdiff(curr_gray, prev_gray)
    if float(diff.mean()) >= 24.0:
        return True
    if float((diff > 24).mean()) >= 0.26:
        return True

    if prev_bgr is not None and curr_bgr is not None:
        h0 = cv2.calcHist([cv2.cvtColor(prev_bgr, cv2.COLOR_BGR2HSV)], [0, 1], None, [16, 16], [0, 180, 0, 256])
        h1 = cv2.calcHist([cv2.cvtColor(curr_bgr, cv2.COLOR_BGR2HSV)], [0, 1], None, [16, 16], [0, 180, 0, 256])
        cv2.normalize(h0, h0)
        cv2.normalize(h1, h1)
        if float(cv2.compareHist(h0, h1, cv2.HISTCMP_BHATTACHARYYA)) >= 0.30:
            return True
    return False


def _measure_speaker_roi_motion(prev_gray: Any, curr_gray: Any, cand: Dict[str, Any]) -> float:
    """
    Computes inter-frame motion energy focused sharply on the mouth/jaw zone above ambient
    noise using 85th-percentile + active-pixel ratio (prevents dilution across stationary cheeks/neck).
    """
    if prev_gray is None or curr_gray is None:
        return 0.0
    import cv2

    gh, gw = curr_gray.shape[:2]
    diff = cv2.absdiff(curr_gray, prev_gray)
    ambient = float(np.median(diff))

    cx, cy, bw, bh = cand["cx"], cand["cy"], cand["w"], cand["h"]
    if "mouth_cx" in cand and "mouth_cy" in cand:
        mx = float(cand["mouth_cx"])
        my = float(cand["mouth_cy"])
        mspan = float(cand.get("mouth_span", bw * 0.36))
        x0 = max(0, int((mx - mspan * 0.72) * gw))
        x1 = min(gw, int((mx + mspan * 0.72) * gw))
        y0 = max(0, int((my - bh * 0.14) * gh))
        y1 = min(gh, int((my + bh * 0.24) * gh))
        eye_y = float(cand.get("eye_cy", cy - bh * 0.18))
        u0 = max(0, int((eye_y - bh * 0.18) * gh))
        u1 = max(u0 + 1, int(eye_y * gh))
    else:
        x0 = max(0, int((cx - bw * 0.30) * gw))
        x1 = min(gw, int((cx + bw * 0.30) * gw))
        y0 = max(0, int((cy + bh * 0.04) * gh))
        y1 = min(gh, int((cy + bh * 0.48) * gh))
        u0 = max(0, int((cy - bh * 0.36) * gh))
        u1 = max(u0 + 1, int((cy - bh * 0.06) * gh))
    if x1 <= x0 or y1 <= y0:
        return 0.0

    roi = diff[y0:y1, x0:x1].astype(np.float32)
    net_roi = np.maximum(0.0, roi - ambient * 1.1)
    if net_roi.size == 0:
        return 0.0

    # Subtract rigid head/body translation observed in upper brow zone so talking lips stand out over swaying
    upper_drift = 0.0
    if u1 > u0 and x1 > x0:
        upper_roi = np.maximum(0.0, diff[u0:u1, x0:x1].astype(np.float32) - ambient * 1.1)
        if upper_roi.size > 0:
            upper_drift = float(np.percentile(upper_roi, 70))

    p85 = float(np.percentile(net_roi, 85))
    active_ratio = float((net_roi > 8.0).mean())
    raw_lip = (0.65 * p85) + (0.35 * active_ratio * 35.0)
    return max(0.0, raw_lip - 0.35 * upper_drift)


def _pick_best_single_candidate(
    cands: List[Dict[str, Any]],
    is_streamer: bool,
    motion_scores: Optional[List[float]] = None,
) -> Optional[Dict[str, Any]]:
    if not cands:
        return None
    if is_streamer:
        corner = [c for c in cands if ((c["cx"] - 0.5) ** 2 + (c["cy"] - 0.5) ** 2) > 0.06]
        pool = corner or cands
        return max(pool, key=lambda c: (c.get("conf", 0.5), c["w"] * c["h"]))

    interior = [
        c for c in cands
        if not ((float(c.get("cx", 0.5)) <= 0.055 or float(c.get("cx", 0.5)) >= 0.945) and float(c.get("w", 0.0)) < 0.085)
    ] or cands
    max_w = max(float(c.get("w", 0.0)) for c in interior)
    fg = [
        c for c in interior
        if (float(c.get("w", 0.0)) >= 0.04 or abs(float(c.get("cx", 0.5)) - 0.5) <= 0.34)
        and not (max_w >= 0.11 and float(c.get("w", 0.0)) < 0.065)
    ]
    pool = fg or interior
    is_multi = len(pool) >= 2
    max_m = max(motion_scores) if (motion_scores and len(motion_scores) == len(cands)) else 0.0
    sorted_m = sorted(motion_scores) if (motion_scores and len(motion_scores) == len(cands)) else []
    median_m = sorted_m[len(sorted_m) // 2] if sorted_m else 0.0

    best = None
    best_score = -1.0
    for c in pool:
        raw_area = c["w"] * c["h"]
        if is_multi:
            # Equalize veiled/hijab vs open-neck face boxes so mouth/head motion decides speaker
            area_score = min(1.12, max(0.88, (max(1e-5, raw_area) / 0.025) ** 0.12))
            center_tie = 1.0
        else:
            area_score = raw_area ** 0.45
            center_tie = 1.0 - 0.10 * abs(c["cx"] - 0.5)

        conf = float(c.get("conf", 0.6))
        hv = float(c.get("hv_ratio", 1.0))
        sol = float(c.get("solidity", 0.85))
        face_quality = 1.04 if (hv >= 0.82 and sol >= 0.78) else 0.62
        motion_boost = 1.0
        if motion_scores and len(motion_scores) == len(cands):
            try:
                orig_idx = cands.index(c)
                m_val = float(motion_scores[orig_idx])
                if max_m >= 3.0:
                    # Relative scaling prevents saturation when frame motion exceeds ~16
                    rel_m = m_val / max(1.0, max_m)
                    excess = max(0.0, m_val - median_m)
                    motion_boost = 0.50 + 2.80 * (rel_m ** 1.4) + min(1.50, excess * 0.08)
                else:
                    motion_boost = 0.85 + 0.30 * (m_val / 3.0)
                if hv < 0.76:
                    motion_boost = min(motion_boost, 1.35)
            except ValueError:
                pass
        score = area_score * conf * face_quality * motion_boost * center_tie
        if score > best_score:
            best_score = score
            best = c
    return best


def _build_framing_keyframes_from_samples(
    samples: List[Tuple[Any, ...]],
    total_duration: float,
    aspect_ratio: str = "9:16",
    camera_zoom: float = 1.0,
    min_segment_sec: float = 1.3,
) -> List[Dict[str, Any]]:
    """
    Applies spatial stabilization + temporal hysteresis across `(timestamp, cx)` or
    `(timestamp, cx, is_shot_cut)` samples to build non-jittering FFmpeg `framing_keyframes`.
    - Solo speaker -> collapses cleanly into 1 steady segment.
    - Multi-speaker -> switches cleanly after consistent speaker change or camera cut.
    """
    dur = max(1.0, round(float(total_duration or 30.0), 1))
    if not samples:
        crop_pct = 50
        return [{
            "id": "kf_auto_0",
            "startTime": 0.0,
            "endTime": dur,
            "cropX": crop_pct,
            "label": format_crop_label(crop_pct),
            "transition": "cut",
        }]

    norm_samples = [
        (
            float(item[0]),
            float(item[1]),
            bool(item[2]) if len(item) > 2 else False,
            bool(item[3]) if len(item) > 3 else False,
        )
        for item in samples
    ]

    # Tight v4 band precision keeps distinct speaker angles accurate (e.g. 71% vs 84% close-up)
    raw_crops = [cx_to_crop_percent(cx, aspect_ratio=aspect_ratio, camera_zoom=camera_zoom) for _, cx, _, _ in norm_samples]
    clusters: List[List[int]] = []
    cluster_solo_flags: List[bool] = []
    for pct, (_, _, _, is_solo) in zip(raw_crops, norm_samples):
        placed = False
        for c_idx, cl in enumerate(clusters):
            median_pct = sorted(cl)[len(cl) // 2]
            tol = 14 if (is_solo and cluster_solo_flags[c_idx] and 24 <= pct <= 66 and 24 <= median_pct <= 66) else 11
            if abs(pct - median_pct) <= tol:
                cl.append(pct)
                cluster_solo_flags[c_idx] = cluster_solo_flags[c_idx] and is_solo
                placed = True
                break
        if not placed:
            clusters.append([pct])
            cluster_solo_flags.append(is_solo)

    cluster_medians = [int(round(sorted(cl)[len(cl) // 2])) for cl in clusters]

    def _snap_pct(pct: int, is_solo: bool) -> int:
        closest = min(cluster_medians, key=lambda m: abs(m - pct))
        snap_tol = 14 if (is_solo and 24 <= pct <= 66 and 24 <= closest <= 66) else 11
        return closest if abs(closest - pct) <= snap_tol else pct

    snapped = [(ts, _snap_pct(pct, is_solo), is_cut) for (ts, _, is_cut, is_solo), pct in zip(norm_samples, raw_crops)]

    # Best-of-both hysteresis: protect every real editorial camera 'cut' (>=0.70s),
    # while keeping wide-shot 'pan' transitions calm (>=2.2s dwell + >=0.9s speaker confirm).
    segments: List[Dict[str, Any]] = []
    active_crop = snapped[0][1]
    active_trans = "cut"
    seg_start = 0.0
    pending_crop: Optional[int] = None
    pending_count = 0
    pending_start_ts: Optional[float] = None

    for idx in range(1, len(snapped)):
        ts, pct, is_cut = snapped[idx]
        if abs(pct - active_crop) <= 7:
            pending_crop = None
            pending_count = 0
            pending_start_ts = None
            continue

        if pending_crop is not None and abs(pct - pending_crop) <= 9:
            pending_count += 1
        else:
            pending_crop = pct
            pending_count = 1
            pending_start_ts = ts

        required_hits = 1 if is_cut else 2
        min_hold = 0.35 if is_cut else max(2.20, min_segment_sec)
        min_pending_span = 0.0 if is_cut else 0.90
        pending_span = (ts - pending_start_ts) if pending_start_ts is not None else 0.0

        if pending_count >= required_hits and (ts - seg_start) >= min_hold and pending_span >= min_pending_span:
            raw_cut_t = ts if is_cut else (pending_start_ts if pending_start_ts is not None else (ts - 0.35))
            cut_t = round(max(seg_start + min_hold, raw_cut_t), 3)
            if cut_t < dur - 0.5:
                segments.append({
                    "id": f"kf_auto_{len(segments)}",
                    "startTime": round(seg_start, 3),
                    "endTime": cut_t,
                    "cropX": active_crop,
                    "label": format_crop_label(active_crop),
                    "transition": active_trans,
                })
                seg_start = cut_t
                active_crop = pending_crop
                active_trans = "cut" if is_cut else "pan"
            pending_crop = None
            pending_count = 0
            pending_start_ts = None

    segments.append({
        "id": f"kf_auto_{len(segments)}",
        "startTime": round(seg_start, 3),
        "endTime": round(dur, 3),
        "cropX": active_crop,
        "label": format_crop_label(active_crop),
        "transition": active_trans,
    })

    def _coalesce(seg_list: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        for s in seg_list:
            if out and abs(out[-1]["cropX"] - s["cropX"]) <= 8:
                out[-1]["endTime"] = s["endTime"]
            else:
                out.append(dict(s))
        return out

    merged = _coalesce(segments)

    # Remove ONLY intra-shot ('pan') micro-blips & edge wall outliers; NEVER delete genuine editorial 'cut' shots
    changed = True
    while changed and len(merged) >= 3:
        changed = False
        for i in range(1, len(merged) - 1):
            prev_s, cur_s, next_s = merged[i - 1], merged[i], merged[i + 1]
            if cur_s.get("transition") != "pan":
                continue
            dur_i = float(cur_s["endTime"]) - float(cur_s["startTime"])
            is_edge_outlier = (
                (cur_s["cropX"] >= 94 or cur_s["cropX"] <= 6)
                and dur_i < 2.5
                and 12 <= prev_s["cropX"] <= 85
                and 12 <= next_s["cropX"] <= 85
            )
            is_ping_pong = abs(prev_s["cropX"] - next_s["cropX"]) <= 10 and dur_i < 1.80
            is_short_blip = dur_i < 1.55
            if is_edge_outlier or is_ping_pong or is_short_blip:
                if abs(prev_s["cropX"] - cur_s["cropX"]) <= abs(next_s["cropX"] - cur_s["cropX"]):
                    prev_s["endTime"] = cur_s["endTime"]
                else:
                    next_s["startTime"] = cur_s["startTime"]
                merged.pop(i)
                merged = _coalesce(merged)
                changed = True
                break

    for m_idx, seg in enumerate(merged):
        seg["id"] = f"kf_auto_{m_idx}"
        if m_idx == 0:
            seg["transition"] = "cut"
        elif seg.get("transition") == "pan" and abs(seg["cropX"] - merged[m_idx - 1]["cropX"]) > 32:
            # Cross-room jumps (>32% frame width) cut crisply instead of whip-blurring across the wall
            seg["transition"] = "cut"
    return merged


def _resolve_target_cx(
    cands: List[Dict[str, Any]],
    best: Dict[str, Any],
    aspect_ratio: str = "9:16",
    camera_zoom: float = 1.0,
) -> float:
    """
    Resolves horizontal subject center `cx`.
    For single-view vertical/square crops (`9:16`, `1:1`, `9:16_adaptive`), locks strictly onto
    active `best` so nearby faces never average onto the empty gap between them or slice heads.
    """
    if len(cands) < 2 or aspect_ratio in ("9:16", "1:1", "9:16_adaptive"):
        return float(best["cx"])

    crop_w = 2.0 * _get_crop_half_width(aspect_ratio=aspect_ratio, camera_zoom=camera_zoom)
    fg = _extract_distinct_fg_speakers(cands, min_sep=0.05)
    others = [
        c for c in fg
        if c is not best
        and abs(float(c["cx"]) - float(best["cx"])) > 0.05
        and not (float(best.get("w", 0.0)) >= 0.11 and float(c.get("w", 0.0)) < 0.06)
    ]
    if not others:
        return float(best["cx"])

    partner = min(others, key=lambda c: abs(float(c["cx"]) - float(best["cx"])))
    outer_l = min(float(best["cx"]) - float(best["w"]) * 0.48, float(partner["cx"]) - float(partner["w"]) * 0.48)
    outer_r = max(float(best["cx"]) + float(best["w"]) * 0.48, float(partner["cx"]) + float(partner["w"]) * 0.48)
    if (outer_r - outer_l) <= crop_w * 0.78:
        return max(0.05, min(0.95, (outer_l + outer_r) / 2.0))
    return float(best["cx"])


def _cand_fits_window(cand: Dict[str, Any], win_left: float, win_right: float) -> bool:
    """Returns True if the full head sits comfortably inside `[win_left, win_right]` without edge slicing."""
    cx = float(cand.get("cx", 0.5))
    half_face = min(0.105, max(0.032, float(cand.get("w", 0.08)) * 0.58))
    return (cx - half_face) >= (win_left + 0.010) and (cx + half_face) <= (win_right - 0.010)


def _score_crop_fit(
    crop_x: int,
    obs_list: List[Tuple[float, List[Dict[str, Any]], float]],
    aspect_ratio: str = "9:16",
    camera_zoom: float = 1.0,
) -> float:
    """Scores how reliably `crop_x` frames whole people across a segment's observed frames."""
    win_left, win_cx, win_right = _crop_percent_to_window(crop_x, aspect_ratio=aspect_ratio, camera_zoom=camera_zoom)
    total = 0.0
    for _, cands, target_cx in obs_list:
        if not cands:
            continue
        # Ideal: primary active target_cx sits comfortably inside without edge clipping
        best_c = min(cands, key=lambda c: abs(float(c["cx"]) - target_cx))
        if _cand_fits_window(best_c, win_left, win_right):
            total += 2.0 - abs(float(best_c["cx"]) - win_cx) * 0.8
        elif any(_cand_fits_window(c, win_left, win_right) for c in cands):
            # Fallback person fits cleanly (better than empty wall or sliced face)
            fitted = [c for c in cands if _cand_fits_window(c, win_left, win_right)]
            nearest = min(fitted, key=lambda c: abs(float(c["cx"]) - win_cx))
            total += 1.2 - abs(float(nearest["cx"]) - win_cx) * 0.5
        else:
            # Penalize empty wall or half-cut faces strongly
            closest = min(cands, key=lambda c: abs(float(c["cx"]) - win_cx))
            total -= abs(float(closest["cx"]) - win_cx) * 3.0
    return total


def _validate_segments_against_faces(
    segments: List[Dict[str, Any]],
    frame_observations: List[Tuple[float, List[Dict[str, Any]], float]],
    aspect_ratio: str = "9:16",
    camera_zoom: float = 1.0,
) -> List[Dict[str, Any]]:
    """
    Safety Lock per segment: ensures every segment's `cropX` frames a whole human face
    inside the viewport (never empty middle wall or half-cut head) on observed frames,
    snapping to the primary speaker or nearest intact person when an angle shift occurs.
    """
    if not segments or not frame_observations:
        return segments

    validated: List[Dict[str, Any]] = []
    last_idx = len(segments) - 1
    for seg_i, seg in enumerate(segments):
        st = float(seg["startTime"])
        et = float(seg["endTime"])
        if seg_i < last_idx:
            # Half-open interior keeps the next shot's cut frame from leaking into this segment
            seg_obs = [o for o in frame_observations if (st - 0.05) <= o[0] < (et - 0.05) and o[1]]
        else:
            seg_obs = [o for o in frame_observations if (st - 0.05) <= o[0] <= (et + 0.05) and o[1]]
        if not seg_obs:
            seg_obs = [o for o in frame_observations if (st - 0.10) <= o[0] <= (et + 0.10) and o[1]]
        if not seg_obs:
            validated.append(dict(seg))
            continue

        cur_crop = int(seg["cropX"])
        win_l, _, win_r = _crop_percent_to_window(cur_crop, aspect_ratio=aspect_ratio, camera_zoom=camera_zoom)
        valid_frames = sum(
            1 for _, cands, _ in seg_obs
            if any(_cand_fits_window(c, win_l, win_r) for c in cands)
        )
        # Require integer-exact >= 65% (avoids 1/3 truncating to >= int(1.95) == 1)
        if valid_frames * 100 >= len(seg_obs) * 65:
            validated.append(dict(seg))
            continue

        # Otherwise gather all real candidate crop positions inside this segment and pick best full-face fit
        cand_crops = {cur_crop}
        for _, cands, target_cx in seg_obs:
            cand_crops.add(cx_to_crop_percent(target_cx, aspect_ratio=aspect_ratio, camera_zoom=camera_zoom))
            for c in cands:
                if float(c.get("w", 0.0)) >= 0.04 or len(cands) == 1:
                    cand_crops.add(cx_to_crop_percent(float(c["cx"]), aspect_ratio=aspect_ratio, camera_zoom=camera_zoom))

        best_crop = max(
            sorted(cand_crops),
            key=lambda px: _score_crop_fit(px, seg_obs, aspect_ratio=aspect_ratio, camera_zoom=camera_zoom),
        )
        updated = dict(seg)
        if best_crop != cur_crop:
            updated["cropX"] = best_crop
            updated["label"] = format_crop_label(best_crop)
        validated.append(updated)

    for idx, seg in enumerate(validated):
        seg["id"] = f"kf_auto_{idx}"
        if idx == 0:
            seg["transition"] = "cut"
        elif seg.get("transition") == "pan" and abs(seg["cropX"] - validated[idx - 1]["cropX"]) > 32:
            seg["transition"] = "cut"
    return validated


def _compute_split_box_fields(
    obs_subset: List[Dict[str, Any]],
    fallback_target_cx: float,
    aspect_ratio: str,
    camera_zoom: float,
) -> Dict[str, Any]:
    """Computes balanced Top/Bottom split box crops & anti-overlap zoom for 2 foreground speakers."""
    duo_items = [o for o in obs_subset if o.get("is_duo")] or obs_subset
    b_vals = sorted(float(o.get("target_cx", fallback_target_cx)) for o in obs_subset) if obs_subset else [fallback_target_cx]
    med_b = b_vals[len(b_vals) // 2]
    crop_x = cx_to_crop_percent(med_b, aspect_ratio=aspect_ratio, camera_zoom=camera_zoom)

    if duo_items and any(o.get("is_duo") for o in duo_items):
        l_vals = sorted(float(o["left_cx"]) for o in duo_items)
        r_vals = sorted(float(o["right_cx"]) for o in duo_items)
        med_l = l_vals[len(l_vals) // 2]
        med_r = r_vals[len(r_vals) // 2]
        sep = max(0.12, med_r - med_l)
        # Keep each half-box <= ~52% of speaker separation so top & bottom never overlap the middle/partner
        split_zoom = round(max(1.25, min(1.85, 0.3164 / max(0.14, sep * 0.52))), 2) if sep < 0.52 else 1.25
        top_crop_x = cx_to_split_box_crop_percent(med_l, box_zoom=split_zoom)
        bot_crop_x = cx_to_split_box_crop_percent(med_r, box_zoom=split_zoom)
    else:
        split_zoom = 1.25
        solo_box = cx_to_split_box_crop_percent(med_b, box_zoom=split_zoom)
        top_crop_x = solo_box
        bot_crop_x = 30 if solo_box >= 55 else 70

    return {
        "cropX": crop_x,
        "topCropX": top_crop_x,
        "bottomCropX": bot_crop_x,
        "topZoom": split_zoom,
        "bottomZoom": split_zoom,
    }


def _extract_obs_rows(
    timeline_pts: List[Tuple[float, float, bool, bool]],
    frame_observations: List[Tuple[float, List[Dict[str, Any]], float]],
) -> List[Dict[str, Any]]:
    """Annotates sorted frame observations with foreground duo metrics and camera-cut flags."""
    cut_flags = {round(float(item[0]), 3): bool(item[2]) for item in timeline_pts if len(item) > 2}
    obs_rows: List[Dict[str, Any]] = []
    for ts, cands, target_cx in sorted(frame_observations, key=lambda o: float(o[0])):
        t_val = float(ts)
        fg = _extract_distinct_fg_speakers(cands, min_sep=0.11)
        is_duo = False
        left_cx = float(target_cx)
        right_cx = float(target_cx)
        if len(fg) >= 2:
            top_two = sorted(
                fg,
                key=lambda c: float(c.get("w", 0.08)) * float(c.get("h", 0.10)) * float(c.get("conf", 0.6)),
                reverse=True,
            )[:2]
            top_two.sort(key=lambda c: float(c.get("cx", 0.5)))
            sep = float(top_two[1]["cx"]) - float(top_two[0]["cx"])
            if sep >= 0.12:
                is_duo = True
                left_cx = float(top_two[0]["cx"])
                right_cx = float(top_two[1]["cx"])
        obs_rows.append({
            "ts": t_val,
            "is_cut": cut_flags.get(round(t_val, 3), False),
            "mode": "split" if is_duo else "full",
            "is_duo": is_duo,
            "left_cx": left_cx,
            "right_cx": right_cx,
            "target_cx": float(target_cx),
        })
    return obs_rows


def _apply_adaptive_layout_to_keyframes(
    validated: List[Dict[str, Any]],
    timeline_pts: List[Tuple[float, float, bool, bool]],
    frame_observations: List[Tuple[float, List[Dict[str, Any]], float]],
    total_duration: float,
    aspect_ratio: str = "9:16_adaptive",
    camera_zoom: float = 1.0,
) -> List[Dict[str, Any]]:
    """
    Converts validated single-speaker segments and per-frame detections into dynamic
    `layoutType: 'full' | 'split'` keyframes for `9:16_adaptive`:
    - `'full'` when 1 foreground speaker fits cleanly inside vertical 9:16.
    - `'split'` (Top + Bottom dual stacked boxes) when 2 distinct foreground speakers appear together,
      with camera-cut responsiveness and >=1.6s intra-shot hysteresis so framing never flickers.
    """
    dur = max(1.0, round(float(total_duration or 30.0), 3))
    zoom_val = round(max(1.0, min(2.5, float(camera_zoom or 1.0))), 2)

    def _as_full(seg: Dict[str, Any]) -> Dict[str, Any]:
        crop_x = int(seg.get("cropX", 50))
        out = dict(seg)
        out["layoutType"] = "full"
        out["fullFocusTarget"] = "top"
        out["topCropX"] = crop_x
        out["bottomCropX"] = int(seg.get("bottomCropX", 70))
        out["zoom"] = zoom_val
        return out

    if not frame_observations:
        return [_as_full(s) for s in validated]

    obs_rows = _extract_obs_rows(timeline_pts, frame_observations)
    if not obs_rows:
        return [_as_full(s) for s in validated]

    mode_spans: List[Tuple[float, float, str, List[Dict[str, Any]]]] = []
    active_mode = obs_rows[0]["mode"]
    span_start = 0.0
    span_obs: List[Dict[str, Any]] = [obs_rows[0]]
    pending_mode: Optional[str] = None
    pending_count = 0
    pending_start_ts: Optional[float] = None
    pending_obs: List[Dict[str, Any]] = []

    for row in obs_rows[1:]:
        ts = row["ts"]
        is_cut = bool(row["is_cut"])
        if row["mode"] == active_mode:
            span_obs.append(row)
            pending_mode = None
            pending_count = 0
            pending_start_ts = None
            pending_obs = []
            continue

        if pending_mode == row["mode"]:
            pending_count += 1
            pending_obs.append(row)
        else:
            pending_mode = row["mode"]
            pending_count = 1
            pending_start_ts = ts
            pending_obs = [row]

        req_hits = 1 if is_cut else 2
        min_hold = 0.35 if is_cut else 1.60
        min_pend = 0.0 if is_cut else 0.65
        pend_span = (ts - pending_start_ts) if pending_start_ts is not None else 0.0

        if pending_count >= req_hits and (ts - span_start) >= min_hold and pend_span >= min_pend:
            raw_cut = ts if is_cut else (pending_start_ts if pending_start_ts is not None else ts)
            cut_t = round(max(span_start + min_hold, raw_cut), 3)
            if cut_t < dur - 0.45:
                mode_spans.append((round(span_start, 3), cut_t, active_mode, span_obs))
                span_start = cut_t
                active_mode = pending_mode
                span_obs = list(pending_obs)
                pending_mode = None
                pending_count = 0
                pending_start_ts = None
                pending_obs = []

    mode_spans.append((round(span_start, 3), dur, active_mode, span_obs))

    adaptive_kfs: List[Dict[str, Any]] = []
    for s_st, s_et, mode, s_obs in mode_spans:
        if s_et - s_st < 0.25:
            continue
        if mode == "split":
            sb = _compute_split_box_fields(s_obs, 0.5, aspect_ratio=aspect_ratio, camera_zoom=camera_zoom)
            adaptive_kfs.append({
                "id": f"kf_auto_{len(adaptive_kfs)}",
                "startTime": round(s_st, 3),
                "endTime": round(s_et, 3),
                "cropX": sb["cropX"],
                "label": f"Split Duo ({sb['topCropX']}%/{sb['bottomCropX']}%)",
                "transition": "cut",
                "layoutType": "split",
                "topCropX": sb["topCropX"],
                "bottomCropX": sb["bottomCropX"],
                "topZoom": sb["topZoom"],
                "bottomZoom": sb["bottomZoom"],
                "fullFocusTarget": "top",
            })
        else:
            overlapped = [
                seg for seg in validated
                if min(s_et, float(seg["endTime"])) - max(s_st, float(seg["startTime"])) >= 0.25
            ]
            if overlapped:
                for seg in overlapped:
                    ov_st = round(max(s_st, float(seg["startTime"])), 3)
                    ov_et = round(min(s_et, float(seg["endTime"])), 3)
                    if ov_et - ov_st >= 0.25:
                        kf = _as_full(seg)
                        kf["startTime"] = ov_st
                        kf["endTime"] = ov_et
                        adaptive_kfs.append(kf)
            else:
                b_vals = sorted(o["target_cx"] for o in s_obs)
                med_b = b_vals[len(b_vals) // 2]
                crop_x = cx_to_crop_percent(med_b, aspect_ratio=aspect_ratio, camera_zoom=camera_zoom)
                adaptive_kfs.append({
                    "id": f"kf_auto_{len(adaptive_kfs)}",
                    "startTime": round(s_st, 3),
                    "endTime": round(s_et, 3),
                    "cropX": crop_x,
                    "label": format_crop_label(crop_x),
                    "transition": "cut",
                    "layoutType": "full",
                    "fullFocusTarget": "top",
                    "topCropX": crop_x,
                    "bottomCropX": 70,
                    "zoom": zoom_val,
                })

    if not adaptive_kfs:
        return [_as_full(s) for s in validated]

    coalesced: List[Dict[str, Any]] = []
    for kf in adaptive_kfs:
        if coalesced and coalesced[-1].get("layoutType") == kf.get("layoutType"):
            if kf["layoutType"] == "split":
                if (
                    abs(int(coalesced[-1].get("topCropX", 30)) - int(kf.get("topCropX", 30))) <= 8
                    and abs(int(coalesced[-1].get("bottomCropX", 70)) - int(kf.get("bottomCropX", 70))) <= 8
                ):
                    coalesced[-1]["endTime"] = kf["endTime"]
                    continue
            elif abs(int(coalesced[-1].get("cropX", 50)) - int(kf.get("cropX", 50))) <= 6:
                coalesced[-1]["endTime"] = kf["endTime"]
                continue
        coalesced.append(dict(kf))

    coalesced[0]["startTime"] = 0.0
    coalesced[-1]["endTime"] = dur
    for idx in range(len(coalesced)):
        coalesced[idx]["id"] = f"kf_auto_{idx}"
        if idx == 0 or coalesced[idx].get("layoutType") != coalesced[idx - 1].get("layoutType"):
            coalesced[idx]["transition"] = "cut"
        if idx + 1 < len(coalesced):
            coalesced[idx]["endTime"] = round(float(coalesced[idx + 1]["startTime"]), 3)
    return coalesced


def _apply_split_layout_to_keyframes(
    validated: List[Dict[str, Any]],
    timeline_pts: List[Tuple[float, float, bool, bool]],
    frame_observations: List[Tuple[float, List[Dict[str, Any]], float]],
    total_duration: float,
    aspect_ratio: str = "9:16_split",
    camera_zoom: float = 1.0,
) -> List[Dict[str, Any]]:
    """Populates `topCropX`/`bottomCropX` & split zoom from tracked observations when re-tracking `9:16_split`."""
    dur = max(1.0, round(float(total_duration or 30.0), 3))
    obs_rows = _extract_obs_rows(timeline_pts, frame_observations)
    sb = _compute_split_box_fields(obs_rows, 0.30, aspect_ratio=aspect_ratio, camera_zoom=camera_zoom)
    return [{
        "id": "kf_auto_0",
        "startTime": 0.0,
        "endTime": dur,
        "cropX": sb["cropX"],
        "label": f"Split Duo ({sb['topCropX']}%/{sb['bottomCropX']}%)",
        "transition": "cut",
        "layoutType": "split",
        "topCropX": sb["topCropX"],
        "bottomCropX": sb["bottomCropX"],
        "topZoom": sb["topZoom"],
        "bottomZoom": sb["bottomZoom"],
    }]


def _finalize_validated_keyframes(
    timeline_pts: List[Tuple[float, float, bool, bool]],
    frame_observations: List[Tuple[float, List[Dict[str, Any]], float]],
    total_duration: float,
    aspect_ratio: str = "9:16",
    camera_zoom: float = 1.0,
) -> List[Dict[str, Any]]:
    """Builds smooth/cut segments then validates every segment frames a whole face inside the window."""
    raw = _build_framing_keyframes_from_samples(
        timeline_pts,
        total_duration=total_duration,
        aspect_ratio=aspect_ratio,
        camera_zoom=camera_zoom,
    )
    validated = _validate_segments_against_faces(
        raw,
        frame_observations,
        aspect_ratio=aspect_ratio,
        camera_zoom=camera_zoom,
    )
    if len(validated) > 1:
        # Merge adjacent identical cropX segments when Safety Lock collapses two shots onto one person
        merged: List[Dict[str, Any]] = []
        for seg in validated:
            if merged and int(merged[-1]["cropX"]) == int(seg["cropX"]):
                merged[-1]["endTime"] = round(float(seg["endTime"]), 3)
            else:
                merged.append(dict(seg))
        for idx, seg in enumerate(merged):
            seg["id"] = f"kf_auto_{idx}"
            if idx == 0:
                seg["transition"] = "cut"
        validated = merged

    if aspect_ratio == "9:16_adaptive":
        return _apply_adaptive_layout_to_keyframes(
            validated,
            timeline_pts=timeline_pts,
            frame_observations=frame_observations,
            total_duration=total_duration,
            aspect_ratio=aspect_ratio,
            camera_zoom=camera_zoom,
        )
    if aspect_ratio == "9:16_split":
        return _apply_split_layout_to_keyframes(
            validated,
            timeline_pts=timeline_pts,
            frame_observations=frame_observations,
            total_duration=total_duration,
            aspect_ratio=aspect_ratio,
            camera_zoom=camera_zoom,
        )
    return validated


def detect_speaker_face_box(
    source_path: str,
    facecam_position: str = "auto",
    streamer_preset: str = "none",
    temp_dir: Optional[Path] = None,
    cascades_dir: Optional[Path] = None,
    base_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    Detects active speaker face/head or salient object coordinates `(cx, cy, w, h)`
    on an image frame or video using classical OpenCV + NumPy CV (zero deep learning).
    """
    pos = (facecam_position or "auto").lower().strip()
    if pos == "bottom_right":
        return {"found": True, "cx": 0.85, "cy": 0.78, "w": 0.22, "h": 0.25, "type": "face"}
    if pos == "top_right":
        return {"found": True, "cx": 0.85, "cy": 0.22, "w": 0.22, "h": 0.25, "type": "face"}
    if pos == "bottom_left":
        return {"found": True, "cx": 0.15, "cy": 0.78, "w": 0.22, "h": 0.25, "type": "face"}
    if pos == "top_left":
        return {"found": True, "cx": 0.15, "cy": 0.22, "w": 0.22, "h": 0.25, "type": "face"}
    if pos == "center":
        return {"found": True, "cx": 0.50, "cy": 0.35, "w": 0.25, "h": 0.25, "type": "face"}
    if pos == "left":
        return {"found": True, "cx": 0.35, "cy": 0.35, "w": 0.25, "h": 0.25, "type": "face"}
    if pos == "right":
        return {"found": True, "cx": 0.65, "cy": 0.35, "w": 0.25, "h": 0.25, "type": "face"}

    is_streamer = streamer_preset in ("split_top_cam", "pip_corner")
    default_cx = 0.85 if is_streamer else 0.50
    default_cy = 0.78 if is_streamer else 0.35
    default_res = {"found": False, "cx": default_cx, "cy": default_cy, "w": 0.22, "h": 0.25, "type": "face"}

    if not source_path or not os.path.exists(source_path):
        return default_res

    cache_file = None
    if temp_dir is not None:
        try:
            cache_key = f"cv4_{os.path.basename(source_path)}_{os.path.getsize(source_path)}_{pos}_{streamer_preset}"
            cache_hash = hashlib.md5(cache_key.encode("utf-8")).hexdigest()[:12]
            cache_file = Path(temp_dir) / f"face_cache_{cache_hash}.json"
            if cache_file.exists():
                with open(cache_file, "r", encoding="utf-8") as cf:
                    cached = json.load(cf)
                if isinstance(cached, dict) and "found" in cached and "cx" in cached:
                    return cached
        except Exception:
            cache_file = None

    def _save_and_return(res: Dict[str, Any]) -> Dict[str, Any]:
        if cache_file is not None:
            try:
                with open(cache_file, "w", encoding="utf-8") as cf:
                    json.dump(res, cf)
            except Exception:
                pass
        return res

    try:
        import cv2

        cascades = _load_optional_haar_cascades(cascades_dir=cascades_dir, base_dir=base_dir)
        ext = os.path.splitext(source_path)[1].lower()
        is_image = ext in (".jpg", ".jpeg", ".png", ".webp", ".bmp")

        if is_image:
            frame = cv2.imread(source_path)
            if frame is None:
                return default_res
            cands = detect_classical_faces_in_frame(frame, cascades=cascades, is_streamer=is_streamer)
            chosen = _pick_best_single_candidate(cands, is_streamer=is_streamer)
            if not chosen:
                if not is_streamer:
                    sal_cx, sal_cy = detect_image_saliency_center(frame)
                    return _save_and_return({
                        "found": True,
                        "type": "salient_object",
                        "cx": float(round(sal_cx, 3)),
                        "cy": float(round(sal_cy, 3)),
                        "w": 0.25,
                        "h": 0.25,
                    })
                return default_res

            final_cx = float(chosen["cx"])
            if not is_streamer:
                if 0.46 <= final_cx <= 0.54:
                    final_cx = 0.50
                final_cx = max(0.16, min(0.84, final_cx))

            return _save_and_return({
                "found": True,
                "type": "face",
                "cx": float(round(final_cx, 3)),
                "cy": float(round(chosen["cy"], 3)),
                "w": float(round(chosen["w"], 3)),
                "h": float(round(chosen["h"], 3)),
            })

        # Video source: sample frames + short neighbor frame for motion scoring
        cap = cv2.VideoCapture(source_path)
        if not cap.isOpened():
            return default_res

        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        sample_count = 10
        step = max(1, total_frames // sample_count) if total_frames > sample_count else max(1, int(fps))
        delta_frames = max(2, int(round(fps * 0.12)))

        detections: List[Dict[str, Any]] = []
        sampled_small_frames: List[Any] = []
        frame_idx = 0
        checked = 0

        while cap.isOpened() and frame_idx < max(1, total_frames) and checked < sample_count:
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ret, frame = cap.read()
            if not ret or frame is None:
                frame_idx += step
                checked += 1
                continue

            small = cv2.resize(frame, (320, 180), interpolation=cv2.INTER_AREA)
            sampled_small_frames.append(small)
            curr_gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)

            prev_gray = None
            if frame_idx + delta_frames < total_frames:
                cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx + delta_frames)
                ret2, frame2 = cap.read()
                if ret2 and frame2 is not None:
                    small2 = cv2.resize(frame2, (320, 180), interpolation=cv2.INTER_AREA)
                    prev_gray = cv2.cvtColor(small2, cv2.COLOR_BGR2GRAY)

            cands = detect_classical_faces_in_frame(frame, cascades=cascades, is_streamer=is_streamer)
            for c in cands:
                motion = _measure_speaker_roi_motion(prev_gray, curr_gray, c)
                c["motion"] = motion
                detections.append(c)

            frame_idx += step
            checked += 1

        cap.release()

        if not detections:
            if not is_streamer and sampled_small_frames:
                sal_cx, sal_cy = detect_video_saliency_and_motion_center(sampled_small_frames)
                return _save_and_return({
                    "found": True,
                    "type": "salient_object",
                    "cx": float(round(sal_cx, 3)),
                    "cy": float(round(sal_cy, 3)),
                    "w": 0.25,
                    "h": 0.25,
                })
            return default_res

        # Spatial clustering + active speaker motion weighting (NO midpoint averaging of 2 guests!)
        clusters: List[Dict[str, Any]] = []
        for d in detections:
            matched = False
            for cl in clusters:
                dist = ((cl["cx"] - d["cx"]) ** 2 + (cl["cy"] - d["cy"]) ** 2) ** 0.5
                if dist < 0.13:
                    cl["pts"].append(d)
                    cl["cx"] = sum(p["cx"] for p in cl["pts"]) / len(cl["pts"])
                    cl["cy"] = sum(p["cy"] for p in cl["pts"]) / len(cl["pts"])
                    matched = True
                    break
            if not matched:
                clusters.append({"cx": d["cx"], "cy": d["cy"], "pts": [d]})

        valid_clusters = [c for c in clusters if len(c["pts"]) >= 2 or c["pts"][0]["conf"] >= 0.72]
        if not valid_clusters:
            valid_clusters = clusters

        if is_streamer:
            corner_clusters = [c for c in valid_clusters if ((c["cx"] - 0.5) ** 2 + (c["cy"] - 0.5) ** 2) > 0.06]
            chosen_cluster = max(corner_clusters or valid_clusters, key=lambda c: len(c["pts"]))
        else:
            is_multi_clusters = len(valid_clusters) >= 2

            def _score_cluster(c: Dict[str, Any]) -> float:
                pts = c["pts"]
                avg_area = sum(p["w"] * p["h"] for p in pts) / len(pts)
                area_factor = (
                    min(1.12, max(0.88, (max(1e-5, avg_area) / 0.025) ** 0.12))
                    if is_multi_clusters
                    else (avg_area ** 0.45)
                )
                avg_conf = sum(p["conf"] for p in pts) / len(pts)
                avg_motion = sum(p.get("motion", 0.0) for p in pts) / len(pts)
                motion_factor = 0.55 + min(3.8, avg_motion * 0.24)
                return len(pts) * area_factor * avg_conf * motion_factor

            chosen_cluster = max(valid_clusters, key=_score_cluster)

        avg_w = sum(p["w"] for p in chosen_cluster["pts"]) / len(chosen_cluster["pts"])
        avg_h = sum(p["h"] for p in chosen_cluster["pts"]) / len(chosen_cluster["pts"])
        final_cx = float(chosen_cluster["cx"])
        if not is_streamer:
            if 0.46 <= final_cx <= 0.54:
                final_cx = 0.50
            final_cx = max(0.16, min(0.84, final_cx))

        return _save_and_return({
            "found": True,
            "type": "face",
            "cx": float(round(final_cx, 3)),
            "cy": float(round(chosen_cluster["cy"], 3)),
            "w": float(round(avg_w, 3)),
            "h": float(round(avg_h, 3)),
        })
    except Exception as exc:
        logger.warning(f"Classical CV face tracker encountered error: {exc}, falling back cleanly.")
        return default_res


def get_shared_raw_clip_path(
    temp_dir: Optional[Path],
    video_id: str,
    clip_start: float,
    clip_end: float,
) -> Optional[Path]:
    """Canonical raw clip MP4 path reused identically by Studio WYSIWYG Preview and Export."""
    if temp_dir is None or not video_id:
        return None
    safe_id = "".join(ch if (ch.isalnum() or ch in ("-", "_")) else "_" for ch in str(video_id))
    ck = f"clip_raw_{safe_id}_{round(float(clip_start or 0.0), 1)}_{round(float(clip_end or 0.0), 1)}"
    ch = hashlib.md5(ck.encode("utf-8")).hexdigest()[:12]
    return Path(temp_dir) / f"clip_raw_cache_{ch}.mp4"


def get_shared_mp4_timeline_cache_path(
    temp_dir: Optional[Path],
    video_id: str,
    clip_start: float,
    clip_end: float,
    aspect_ratio: str = "9:16",
    camera_zoom: float = 1.0,
) -> Optional[Path]:
    """Canonical path sharing exact MP4 render framing timelines with Live Preview."""
    if temp_dir is None or not video_id:
        return None
    safe_id = "".join(ch if (ch.isalnum() or ch in ("-", "_")) else "_" for ch in str(video_id))
    ck = (
        f"mp4_tl_v10_{safe_id}_{round(float(clip_start or 0.0), 1)}_{round(float(clip_end or 0.0), 1)}"
        f"_{aspect_ratio}_{round(float(camera_zoom or 1.0), 2)}"
    )
    ch = hashlib.md5(ck.encode("utf-8")).hexdigest()[:12]
    return Path(temp_dir) / f"mp4_tl_v10_{ch}.json"


def _get_raw_obs_cache_path(
    temp_dir: Optional[Path],
    video_path: str,
    start_sec: float,
    dur: float,
) -> Optional[Path]:
    """Aspect-agnostic raw face/motion observation cache so canvas switching never re-decodes video."""
    if temp_dir is None or not video_path or not os.path.exists(video_path):
        return None
    try:
        ck = (
            f"raw_obs_v1_{os.path.basename(video_path)}_{os.path.getsize(video_path)}"
            f"_{round(float(start_sec), 1)}_{round(float(dur), 1)}"
        )
        ch = hashlib.md5(ck.encode("utf-8")).hexdigest()[:12]
        return Path(temp_dir) / f"face_raw_obs_v1_{ch}.json"
    except Exception:
        return None


def get_raw_obs_scan_ts(
    temp_dir: Optional[Path],
    video_path: Optional[str],
    clip_start: float = 0.0,
    clip_duration: float = 30.0,
) -> Optional[float]:
    """Returns the scan timestamp of the neutral raw observation cache if present."""
    if not video_path:
        return None
    p = _get_raw_obs_cache_path(temp_dir, str(video_path), float(clip_start or 0.0), max(1.0, float(clip_duration or 30.0)))
    if p is None or not p.exists():
        return None
    try:
        with open(p, "r", encoding="utf-8") as rf:
            data = json.load(rf)
        val = data.get("scan_ts") if isinstance(data, dict) else None
        return float(val) if val is not None else None
    except Exception:
        return None


def _build_result_from_raw_observations(
    raw_samples: List[Dict[str, Any]],
    sal_center: Optional[Tuple[float, float]],
    dur: float,
    aspect_ratio: str = "9:16",
    camera_zoom: float = 1.0,
    source_label: str = "local_mp4",
    has_frames: bool = True,
) -> Dict[str, Any]:
    """Derives final per-canvas keyframes and primary_box from neutral raw observations."""
    if not raw_samples:
        sal_cx, sal_cy = sal_center if sal_center is not None else (0.50, 0.35)
        box = {
            "found": bool(has_frames),
            "type": "salient_object",
            "cx": round(float(sal_cx), 3),
            "cy": round(float(sal_cy), 3),
            "w": 0.25,
            "h": 0.25,
        }
        crop_pct = cx_to_crop_percent(sal_cx, aspect_ratio=aspect_ratio, camera_zoom=camera_zoom)
        kf: Dict[str, Any] = {
            "id": "kf_auto_0",
            "startTime": 0.0,
            "endTime": round(dur, 1),
            "cropX": crop_pct,
            "label": format_crop_label(crop_pct),
        }
        if aspect_ratio == "9:16_adaptive":
            kf["layoutType"] = "full"
            kf["fullFocusTarget"] = "top"
            kf["topCropX"] = crop_pct
            kf["bottomCropX"] = 70
        elif aspect_ratio == "9:16_split":
            kf["layoutType"] = "split"
            kf["topCropX"] = 30
            kf["bottomCropX"] = 70
        return {
            "primary_box": box,
            "keyframes": [kf],
            "source": source_label,
        }

    timeline_pts: List[Tuple[float, float, bool, bool]] = []
    frame_observations: List[Tuple[float, List[Dict[str, Any]], float]] = []
    all_primary_cands: List[Dict[str, Any]] = []

    for item in raw_samples:
        cands = item.get("cands") or []
        if not cands:
            continue
        best_idx = int(item.get("best_idx", 0))
        best = cands[best_idx] if 0 <= best_idx < len(cands) else cands[0]
        rel_t = float(item.get("ts", 0.0))
        is_cut = bool(item.get("is_cut", False))
        target_cx = _resolve_target_cx(
            cands, best, aspect_ratio=aspect_ratio, camera_zoom=camera_zoom
        )
        timeline_pts.append((rel_t, target_cx, is_cut, len(cands) == 1))
        frame_observations.append((rel_t, cands, target_cx))
        all_primary_cands.append(best)

    if not timeline_pts:
        return _build_result_from_raw_observations(
            [], sal_center, dur=dur, aspect_ratio=aspect_ratio, camera_zoom=camera_zoom,
            source_label=source_label, has_frames=has_frames,
        )

    keyframes = _finalize_validated_keyframes(
        timeline_pts, frame_observations, total_duration=dur, aspect_ratio=aspect_ratio, camera_zoom=camera_zoom
    )
    initial_crop = keyframes[0]["cropX"] if keyframes else 50
    first = min(
        all_primary_cands,
        key=lambda c: abs(cx_to_crop_percent(c["cx"], aspect_ratio=aspect_ratio, camera_zoom=camera_zoom) - initial_crop),
    )
    primary_cx = (
        keyframes[0]["cropX"] / 100.0
        if aspect_ratio == "16:9_landscape"
        else max(0.16, min(0.84, float(first["cx"])))
    )
    return {
        "primary_box": {
            "found": True,
            "type": "face",
            "cx": round(primary_cx, 3),
            "cy": round(float(first["cy"]), 3),
            "w": round(float(first["w"]), 3),
            "h": round(float(first["h"]), 3),
        },
        "keyframes": keyframes,
        "source": source_label,
    }


def _refine_shot_cut_frame(
    cap: Any,
    prev_idx: int,
    curr_idx: int,
    prev_small: Any,
    prev_gray: Any,
    fps: float,
) -> int:
    """
    Binary-searches between two timeline samples across a camera cut to locate
    the exact first video frame of the new shot (0-frame lag).
    """
    if prev_small is None or prev_gray is None or curr_idx <= prev_idx + 1:
        return curr_idx
    import cv2

    tol_frames = 1
    lo = int(prev_idx)
    hi = int(curr_idx)
    for _ in range(10):
        if hi - lo <= tol_frames:
            break
        mid = (lo + hi) // 2
        cap.set(cv2.CAP_PROP_POS_FRAMES, mid)
        ret, mid_frame = cap.read()
        if not ret or mid_frame is None:
            break
        mid_small = cv2.resize(mid_frame, (320, 180), interpolation=cv2.INTER_AREA)
        mid_gray = cv2.cvtColor(mid_small, cv2.COLOR_BGR2GRAY)
        if _is_camera_cut(prev_small, mid_small, prev_gray, mid_gray):
            hi = mid
        else:
            lo = mid
    return hi


def analyze_clip_framing_timeline(
    video_path: str,
    clip_duration: float = 30.0,
    aspect_ratio: str = "9:16",
    camera_zoom: float = 1.0,
    facecam_position: str = "auto",
    streamer_preset: str = "none",
    temp_dir: Optional[Path] = None,
    cascades_dir: Optional[Path] = None,
    base_dir: Optional[Path] = None,
    clip_start_offset: float = 0.0,
    force_retrack: bool = False,
) -> Dict[str, Any]:
    """
    Scans a video clip locally with classical CV + active-speaker mouth/head motion scoring,
    refines shot-cut boundaries via binary search, and produces frame-accurate `framing_keyframes`.
    """
    dur = max(1.0, float(clip_duration or 30.0))
    start_sec = max(0.0, float(clip_start_offset or 0.0))
    pos = (facecam_position or "auto").lower().strip()
    is_streamer = streamer_preset in ("split_top_cam", "pip_corner")

    if pos != "auto" or is_streamer or not video_path or not os.path.exists(video_path):
        box = detect_speaker_face_box(
            video_path, facecam_position=pos, streamer_preset=streamer_preset,
            temp_dir=temp_dir, cascades_dir=cascades_dir, base_dir=base_dir,
        )
        crop_pct = cx_to_crop_percent(box.get("cx", 0.5), aspect_ratio=aspect_ratio, camera_zoom=camera_zoom)
        return {
            "primary_box": box,
            "keyframes": [{
                "id": "kf_auto_0",
                "startTime": 0.0,
                "endTime": round(dur, 1),
                "cropX": crop_pct,
                "label": format_crop_label(crop_pct),
            }],
            "source": "static_preset",
        }

    raw_obs_file = _get_raw_obs_cache_path(temp_dir, video_path, start_sec, dur)
    raw_scan_ts: Optional[float] = None
    if not force_retrack and raw_obs_file is not None and raw_obs_file.exists():
        try:
            with open(raw_obs_file, "r", encoding="utf-8") as rf:
                raw_data = json.load(rf)
            if isinstance(raw_data, dict) and "samples" in raw_data:
                raw_scan_ts = float(raw_data.get("scan_ts", 0.0) or 0.0)
                cached_hit = None
                cache_file_probe = None
                if temp_dir is not None:
                    ck_p = (
                        f"tl_v10_{os.path.basename(video_path)}_{os.path.getsize(video_path)}"
                        f"_{round(start_sec, 1)}_{round(dur, 1)}_{aspect_ratio}_{round(float(camera_zoom or 1.0), 2)}"
                    )
                    ch_p = hashlib.md5(ck_p.encode("utf-8")).hexdigest()[:12]
                    cache_file_probe = Path(temp_dir) / f"face_tl_v10_cache_{ch_p}.json"
                    if cache_file_probe.exists():
                        with open(cache_file_probe, "r", encoding="utf-8") as cf:
                            c_obj = json.load(cf)
                        if (
                            isinstance(c_obj, dict)
                            and c_obj.get("keyframes")
                            and c_obj.get("raw_scan_ts") == raw_scan_ts
                        ):
                            cached_hit = c_obj
                if cached_hit is not None:
                    cached_hit.setdefault("source", "local_mp4")
                    return cached_hit

                sal_raw = raw_data.get("sal")
                sal_tuple = (float(sal_raw[0]), float(sal_raw[1])) if (isinstance(sal_raw, list) and len(sal_raw) >= 2) else None
                derived = _build_result_from_raw_observations(
                    raw_data.get("samples") or [],
                    sal_tuple,
                    dur=dur,
                    aspect_ratio=aspect_ratio,
                    camera_zoom=camera_zoom,
                    source_label="local_mp4",
                    has_frames=bool(raw_data.get("has_frames", True)),
                )
                derived["raw_scan_ts"] = raw_scan_ts
                if cache_file_probe is not None:
                    try:
                        with open(cache_file_probe, "w", encoding="utf-8") as cf:
                            json.dump(derived, cf)
                    except Exception:
                        pass
                return derived
        except Exception:
            pass

    cache_file = None
    if temp_dir is not None:
        try:
            ck = (
                f"tl_v10_{os.path.basename(video_path)}_{os.path.getsize(video_path)}"
                f"_{round(start_sec, 1)}_{round(dur, 1)}_{aspect_ratio}_{round(float(camera_zoom or 1.0), 2)}"
            )
            ch = hashlib.md5(ck.encode("utf-8")).hexdigest()[:12]
            cache_file = Path(temp_dir) / f"face_tl_v10_cache_{ch}.json"
            if not force_retrack and cache_file.exists():
                with open(cache_file, "r", encoding="utf-8") as cf:
                    cached = json.load(cf)
                if isinstance(cached, dict) and cached.get("keyframes"):
                    cached.setdefault("source", "local_mp4")
                    return cached
        except Exception:
            cache_file = None

    try:
        import cv2
        from backend.cpu_budget import apply_opencv_thread_cap, get_cpu_budget, heavy_cpu_guard

        apply_opencv_thread_cap()
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise RuntimeError("Could not open video clip for framing timeline analysis")

        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        video_dur = (total_frames / fps) if (total_frames > 0 and fps > 0) else (start_sec + dur)
        effective_dur = min(dur, max(1.0, video_dur - start_sec)) if (video_dur > 1.0 and start_sec < video_dur - 0.5) else dur
        start_f = max(0, min(max(0, total_frames - 1), int(round(start_sec * fps)))) if total_frames > 0 else 0
        end_f = max(start_f + 1, min(total_frames, int(round((start_sec + effective_dur) * fps)))) if total_frames > 0 else 1

        # Duration-adaptive dense scan across 15s-180s clips (~0.35s for <=30s, ~0.55s for 90s, ~0.70s for 180s)
        max_samples = max(72, min(260, int(round(effective_dur / 0.62)) + 16))
        interval_sec = max(0.35, min(0.75, effective_dur / max(40, max_samples - 8)))
        delta_frames = max(2, int(round(fps * 0.14)))
        conf_frames = max(2, int(round(fps * 0.35)))
        cascades = _load_optional_haar_cascades(cascades_dir=cascades_dir, base_dir=base_dir)

        raw_samples: List[Dict[str, Any]] = []
        small_frames: List[Any] = []
        prev_shot_gray = None
        prev_shot_small = None
        prev_sample_idx = start_f
        last_best_cx: Optional[float] = None
        last_valid_obs: Optional[Tuple[List[Dict[str, Any]], int]] = None
        missed_in_shot = 0

        t = 0.2
        sample_steps = 0
        if start_f > 0:
            cap.set(cv2.CAP_PROP_POS_FRAMES, start_f)
        cur_pos = start_f

        def _read_monotonic(target_f: int) -> Tuple[bool, Any]:
            nonlocal cur_pos
            if cur_pos < 0 or target_f < cur_pos or (target_f - cur_pos) > int(fps * 4.0):
                cap.set(cv2.CAP_PROP_POS_FRAMES, target_f)
                ret_m, img_m = cap.read()
                cur_pos = (target_f + 1) if ret_m else -1
                return ret_m, img_m
            while cur_pos < target_f:
                if not cap.grab():
                    cur_pos = -1
                    return False, None
                cur_pos += 1
            ret_m, img_m = cap.read()
            cur_pos = (cur_pos + 1) if ret_m else -1
            return ret_m, img_m

        while t < effective_dur - 0.1 and sample_steps < max_samples:
            sample_steps += 1
            f_idx = max(start_f, min(end_f - 1, start_f + int(round(t * fps)))) if total_frames > 0 else 0
            ret, frame = _read_monotonic(f_idx)
            if not ret or frame is None:
                t += interval_sec
                continue

            small = cv2.resize(frame, (320, 180), interpolation=cv2.INTER_AREA)
            small_frames.append(small)
            curr_gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
            is_cut = _is_camera_cut(prev_shot_small, small, prev_shot_gray, curr_gray)

            # Read local motion neighbor forward before any backwards cut binary-search seek
            neighbor_gray = None
            if total_frames > f_idx + delta_frames and f_idx + delta_frames < end_f:
                ret2, frame2 = _read_monotonic(f_idx + delta_frames)
                if ret2 and frame2 is not None:
                    small2 = cv2.resize(frame2, (320, 180), interpolation=cv2.INTER_AREA)
                    neighbor_gray = cv2.cvtColor(small2, cv2.COLOR_BGR2GRAY)

            sample_rel_t = t
            if is_cut and prev_shot_small is not None and f_idx > prev_sample_idx + 1:
                cut_f_idx = _refine_shot_cut_frame(cap, prev_sample_idx, f_idx, prev_shot_small, prev_shot_gray, fps)
                sample_rel_t = max(0.0, float(cut_f_idx - start_f) / fps)
                cur_pos = -1  # Restore monotonic cursor on next forward sample after binary search

            if is_cut:
                last_valid_obs = None
                missed_in_shot = 0

            prev_bwd_gray = (
                prev_shot_gray
                if (not is_cut and prev_shot_gray is not None and (f_idx - prev_sample_idx) <= int(fps * 1.15))
                else None
            )

            cands = detect_classical_faces_in_frame(frame, cascades=cascades, is_streamer=False)
            if cands:
                missed_in_shot = 0
                motions = [
                    max(
                        _measure_speaker_roi_motion(neighbor_gray, curr_gray, c),
                        0.75 * _measure_speaker_roi_motion(prev_bwd_gray, curr_gray, c),
                    )
                    for c in cands
                ]
                best = _pick_best_single_candidate(cands, is_streamer=False, motion_scores=motions)
                if best is not None:
                    best_idx = cands.index(best)
                    best_cx = float(best["cx"])
                    raw_samples.append({
                        "ts": round(float(sample_rel_t), 4),
                        "is_cut": bool(is_cut),
                        "cands": cands,
                        "best_idx": best_idx,
                    })
                    last_valid_obs = (cands, best_idx)

                    # In wide 2-shot without a camera cut, run 1 quick +0.35s confirm when speaker flips sides
                    if not is_cut and last_best_cx is not None and abs(best_cx - last_best_cx) >= 0.11 and f_idx + conf_frames < end_f:
                        c_idx = f_idx + conf_frames
                        ret_c, frame_c = _read_monotonic(c_idx)
                        if ret_c and frame_c is not None:
                            small_c = cv2.resize(frame_c, (320, 180), interpolation=cv2.INTER_AREA)
                            gray_c = cv2.cvtColor(small_c, cv2.COLOR_BGR2GRAY)
                            if not _is_camera_cut(small, small_c, curr_gray, gray_c):
                                cands_c = detect_classical_faces_in_frame(frame_c, cascades=cascades, is_streamer=False)
                                if cands_c:
                                    m_c = [_measure_speaker_roi_motion(curr_gray, gray_c, x) for x in cands_c]
                                    best_c = _pick_best_single_candidate(cands_c, is_streamer=False, motion_scores=m_c)
                                    if best_c is not None and abs(float(best_c["cx"]) - best_cx) <= 0.11:
                                        best_c_idx = cands_c.index(best_c)
                                        rel_c = max(sample_rel_t + 0.05, float(c_idx - start_f) / fps)
                                        raw_samples.append({
                                            "ts": round(float(rel_c), 4),
                                            "is_cut": False,
                                            "cands": cands_c,
                                            "best_idx": best_c_idx,
                                        })
                                        last_valid_obs = (cands_c, best_c_idx)
                                        best_cx = float(best_c["cx"])
                    last_best_cx = best_cx
            elif not is_cut and last_valid_obs is not None and missed_in_shot < 2:
                # Hold verified shot lock across up to 2 occluded/profile frames before giving up
                missed_in_shot += 1
                held_cands, held_best_idx = last_valid_obs
                raw_samples.append({
                    "ts": round(float(sample_rel_t), 4),
                    "is_cut": False,
                    "cands": held_cands,
                    "best_idx": held_best_idx,
                })

            prev_shot_gray = curr_gray
            prev_shot_small = small
            prev_sample_idx = f_idx
            t += interval_sec

            cpu_budget = get_cpu_budget()
            if cpu_budget.frame_yield_sleep > 0 and cpu_budget.yield_every_n_frames > 0:
                if (sample_steps % cpu_budget.yield_every_n_frames) == 0:
                    time.sleep(cpu_budget.frame_yield_sleep)

        cap.release()

        sal_center = None
        if not raw_samples:
            sal_center = detect_video_saliency_and_motion_center(small_frames)

        scan_ts = round(time.time(), 4)
        if raw_obs_file is not None:
            try:
                raw_payload = {
                    "scan_ts": scan_ts,
                    "has_frames": bool(small_frames),
                    "sal": [round(float(sal_center[0]), 4), round(float(sal_center[1]), 4)] if sal_center is not None else None,
                    "samples": raw_samples,
                }
                with open(raw_obs_file, "w", encoding="utf-8") as rf:
                    json.dump(raw_payload, rf)
            except Exception:
                pass

        res = _build_result_from_raw_observations(
            raw_samples,
            sal_center,
            dur=dur,
            aspect_ratio=aspect_ratio,
            camera_zoom=camera_zoom,
            source_label="local_mp4",
            has_frames=bool(small_frames),
        )
        res["raw_scan_ts"] = scan_ts

        if cache_file is not None:
            try:
                with open(cache_file, "w", encoding="utf-8") as cf:
                    json.dump(res, cf)
            except Exception:
                pass
        return res
    except Exception as exc:
        logger.warning(f"Framing timeline analysis failed cleanly: {exc}")
        box = detect_speaker_face_box(
            video_path, facecam_position=pos, streamer_preset=streamer_preset,
            temp_dir=temp_dir, cascades_dir=cascades_dir, base_dir=base_dir,
        )
        crop_pct = cx_to_crop_percent(box.get("cx", 0.5), aspect_ratio=aspect_ratio, camera_zoom=camera_zoom)
        return {
            "primary_box": box,
            "keyframes": [{
                "id": "kf_auto_0",
                "startTime": 0.0,
                "endTime": round(dur, 1),
                "cropX": crop_pct,
                "label": format_crop_label(crop_pct),
            }],
        }


def _get_stream_raw_obs_path(temp_dir: Optional[Path], cache_key_id: Optional[str]) -> Optional[Path]:
    if temp_dir is None or not cache_key_id:
        return None
    safe_ck = hashlib.md5(f"stream_raw_obs_v1_{cache_key_id}".encode("utf-8")).hexdigest()[:12]
    return Path(temp_dir) / f"stream_raw_obs_v1_{safe_ck}.json"


def derive_timeline_from_stream_raw_obs(
    temp_dir: Optional[Path],
    cache_key_id: Optional[str],
    dur: float,
    aspect_ratio: str = "9:16",
    camera_zoom: float = 1.0,
) -> Optional[Dict[str, Any]]:
    """Derives any canvas framing timeline from previously extracted stream frame raw observations."""
    p = _get_stream_raw_obs_path(temp_dir, cache_key_id)
    if p is None or not p.exists():
        return None
    try:
        with open(p, "r", encoding="utf-8") as rf:
            data = json.load(rf)
        if not isinstance(data, dict) or not data.get("sampled_frames"):
            return None
        sal_raw = data.get("sal")
        sal_tuple = (float(sal_raw[0]), float(sal_raw[1])) if (isinstance(sal_raw, list) and len(sal_raw) >= 2) else None
        res = _build_result_from_raw_observations(
            data.get("samples") or [],
            sal_tuple,
            dur=max(1.0, float(dur or 30.0)),
            aspect_ratio=aspect_ratio,
            camera_zoom=camera_zoom,
            source_label="stream_preview",
            has_frames=True,
        )
        res["sampled_frames"] = int(data.get("sampled_frames", 0))
        res["tracking_failed"] = False
        res["raw_scan_ts"] = float(data.get("scan_ts", 0.0) or 0.0)
        return res
    except Exception:
        return None


def analyze_frame_sequence_framing_timeline(
    frames_with_ts: List[Tuple[float, str]],
    clip_start: float = 0.0,
    clip_duration: float = 30.0,
    aspect_ratio: str = "9:16",
    camera_zoom: float = 1.0,
    cascades_dir: Optional[Path] = None,
    base_dir: Optional[Path] = None,
    temp_dir: Optional[Path] = None,
    cache_key_id: Optional[str] = None,
    force_retrack: bool = False,
) -> Dict[str, Any]:
    """
    Analyzes an ordered list of extracted `(abs_timestamp_sec, jpeg_path)` frames for preview
    tracking & `AI Auto Kunci` before the full clip MP4 has been downloaded.
    """
    dur = max(1.0, float(clip_duration or 30.0))
    if not force_retrack:
        cached_derived = derive_timeline_from_stream_raw_obs(
            temp_dir, cache_key_id, dur=dur, aspect_ratio=aspect_ratio, camera_zoom=camera_zoom
        )
        if cached_derived is not None:
            return cached_derived

    if not frames_with_ts:
        crop_pct = 50
        return {
            "primary_box": {"found": False, "type": "face", "cx": 0.5, "cy": 0.35, "w": 0.22, "h": 0.25},
            "keyframes": [{
                "id": "kf_auto_0",
                "startTime": 0.0,
                "endTime": round(dur, 1),
                "cropX": crop_pct,
                "label": format_crop_label(crop_pct),
            }],
        }

    try:
        import cv2
        from backend.cpu_budget import apply_opencv_thread_cap, get_cpu_budget

        apply_opencv_thread_cap()
        cascades = _load_optional_haar_cascades(cascades_dir=cascades_dir, base_dir=base_dir)
        raw_samples: List[Dict[str, Any]] = []
        small_frames: List[Any] = []
        loaded: List[Tuple[float, Any, Any, List[Dict[str, Any]]]] = []

        for f_idx_seq, (abs_ts, fpath) in enumerate(sorted(frames_with_ts, key=lambda item: item[0]), start=1):
            if not fpath or not os.path.exists(fpath):
                continue
            frame = cv2.imread(fpath)
            if frame is None:
                continue

            small = cv2.resize(frame, (320, 180), interpolation=cv2.INTER_AREA)
            small_frames.append(small)
            curr_gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
            cands = detect_classical_faces_in_frame(frame, cascades=cascades, is_streamer=False)
            loaded.append((float(abs_ts), small, curr_gray, cands))
            cpu_budget = get_cpu_budget()
            if cpu_budget.frame_yield_sleep > 0 and cpu_budget.yield_every_n_frames > 0:
                if (f_idx_seq % cpu_budget.yield_every_n_frames) == 0:
                    time.sleep(cpu_budget.frame_yield_sleep)

        prev_small = None
        prev_gray = None
        prev_ts: Optional[float] = None
        last_valid_obs: Optional[Tuple[List[Dict[str, Any]], int]] = None
        missed_in_shot = 0

        for idx, (abs_ts, small, curr_gray, cands) in enumerate(loaded):
            is_cut = _is_camera_cut(prev_small, small, prev_gray, curr_gray)
            if is_cut:
                last_valid_obs = None
                missed_in_shot = 0

            bwd_ref = prev_gray if (prev_gray is not None and not is_cut and prev_ts is not None and 0.05 <= (abs_ts - prev_ts) <= 4.5) else None
            fwd_ref = None
            if idx + 1 < len(loaded):
                # Look ahead 1 step so the first frame of a paired burst [t, t+1s]
                # or the first frame right after a shot cut still measures lip motion.
                next_ts, next_small, next_gray, _ = loaded[idx + 1]
                if 0.05 <= (next_ts - abs_ts) <= 4.5 and not _is_camera_cut(small, next_small, curr_gray, next_gray):
                    fwd_ref = next_gray

            rel_t = max(0.0, abs_ts - float(clip_start))
            if cands:
                missed_in_shot = 0
                motions = [
                    max(
                        _measure_speaker_roi_motion(fwd_ref, curr_gray, c),
                        0.85 * _measure_speaker_roi_motion(bwd_ref, curr_gray, c),
                    )
                    for c in cands
                ]
                best = _pick_best_single_candidate(cands, is_streamer=False, motion_scores=motions)
                if best is not None:
                    best_idx = cands.index(best)
                    raw_samples.append({
                        "ts": round(float(rel_t), 4),
                        "is_cut": bool(is_cut),
                        "cands": cands,
                        "best_idx": best_idx,
                    })
                    last_valid_obs = (cands, best_idx)
            elif not is_cut and last_valid_obs is not None and missed_in_shot < 1:
                missed_in_shot += 1
                held_cands, held_best_idx = last_valid_obs
                raw_samples.append({
                    "ts": round(float(rel_t), 4),
                    "is_cut": False,
                    "cands": held_cands,
                    "best_idx": held_best_idx,
                })
            prev_small = small
            prev_gray = curr_gray
            prev_ts = abs_ts

        sal_center = None
        if not raw_samples:
            sal_center = detect_video_saliency_and_motion_center(small_frames)

        stream_raw_path = _get_stream_raw_obs_path(temp_dir, cache_key_id)
        scan_ts = round(time.time(), 4)
        if stream_raw_path is not None and loaded:
            try:
                raw_payload = {
                    "scan_ts": scan_ts,
                    "sampled_frames": len(loaded),
                    "sal": [round(float(sal_center[0]), 4), round(float(sal_center[1]), 4)] if sal_center is not None else None,
                    "samples": raw_samples,
                }
                with open(stream_raw_path, "w", encoding="utf-8") as rf:
                    json.dump(raw_payload, rf)
            except Exception:
                pass

        res = _build_result_from_raw_observations(
            raw_samples,
            sal_center,
            dur=dur,
            aspect_ratio=aspect_ratio,
            camera_zoom=camera_zoom,
            source_label="stream_preview",
            has_frames=bool(small_frames),
        )
        res["raw_scan_ts"] = scan_ts
        return res
    except Exception as exc:
        logger.warning(f"Frame sequence framing analysis error: {exc}")
        crop_pct = 50
        return {
            "primary_box": {"found": False, "type": "face", "cx": 0.5, "cy": 0.35, "w": 0.22, "h": 0.25},
            "keyframes": [{
                "id": "kf_auto_0",
                "startTime": 0.0,
                "endTime": round(dur, 1),
                "cropX": crop_pct,
                "label": format_crop_label(crop_pct),
            }],
        }
