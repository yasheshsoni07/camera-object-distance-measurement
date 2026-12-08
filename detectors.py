"""
Object detection and AI monocular depth backends for Task 14.

Implements three complementary computer-vision approaches:
    1. OpenCVContourDetector: Classic Canny + contour single-object detector.
    2. YoloDistanceDetector: YOLOv8-Seg instance segmentation + tight oriented-mask distance.
    3. DepthAnythingEstimator: Transformer-based monocular relative depth estimation.
"""

import threading
from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np
from PIL import Image

from config import (
    DEFAULT_REFERENCE_OBJECT,
    DEPTH_MODEL_ID,
    KNOWN_OBJECTS_CM,
    YOLO_CONFIDENCE_THRESHOLD,
    YOLO_MODEL_NAME,
)
from distance_math import DistanceSmoother, estimate_distance_cm


@dataclass
class DetectionResult:
    """Single detected object with optional mask/polygon and calibrated distance."""

    label: str
    bbox: tuple[int, int, int, int]  # (x1, y1, x2, y2)
    confidence: float
    pixel_size: float
    real_size_cm: Optional[float]
    distance_cm: Optional[float]
    polygon: Optional[np.ndarray] = None  # Nx2 int32 contour/marker points


def _compute_distance_from_pixel_span(
    label: str,
    pixel_size: float,
    focal_length_px: float,
    smoother: Optional[DistanceSmoother] = None,
    smooth_key: Optional[str] = None,
) -> tuple[Optional[float], Optional[float]]:
    """Compute (real_width_cm, smoothed_distance_cm) for a known label."""
    spec = KNOWN_OBJECTS_CM.get(label)
    if spec is None or pixel_size <= 0:
        return None, None

    real_cm = float(spec["width_cm"])
    raw_dist = estimate_distance_cm(real_cm, focal_length_px, pixel_size)
    if smoother is not None:
        raw_dist = smoother.update(smooth_key or label, raw_dist)
    return real_cm, raw_dist


def _measure_mask_pixel_width(
    mask_poly: Optional[np.ndarray],
    bbox: tuple[int, int, int, int],
    measure_mode: str,
) -> tuple[float, Optional[np.ndarray]]:
    """
    Extract tight object pixel span from segmentation polygon when available.

    Falls back to bounding-box width if polygon is unavailable or mode is 'bbox_width'.
    """
    x1, y1, x2, y2 = bbox
    box_w = max(1.0, float(x2 - x1))

    if mask_poly is None or len(mask_poly) < 5 or measure_mode == "bbox_width":
        return box_w, mask_poly

    rect = cv2.minAreaRect(mask_poly.astype(np.float32))
    rw, rh = rect[1]
    if rw <= 1 or rh <= 1:
        return box_w, mask_poly

    pixel_size = float(max(rw, rh) if measure_mode == "max_dim" else min(rw, rh))
    return pixel_size, mask_poly


class OpenCVContourDetector:
    """
    Classic OpenCV foreground detector using Otsu brightness + HSV saturation masks.

    Handles both dark/high-contrast objects and colored objects cleanly without
    picking up wall speckles or tile grout lines like raw Canny edges do.
    """

    def __init__(self, reference_label: str = DEFAULT_REFERENCE_OBJECT):
        self.reference_label = reference_label
        self.smoother = DistanceSmoother(alpha=0.25)
        self._morph_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (11, 11))

    def detect(
        self, frame: np.ndarray, focal_length_px: float
    ) -> list[DetectionResult]:
        frame_h, frame_w = frame.shape[:2]
        frame_area = float(frame_h * frame_w)

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (15, 15), 0)
        _, dark_mask = cv2.threshold(
            blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
        )
        fg_pixels = gray[dark_mask > 0]
        bg_pixels = gray[dark_mask == 0]
        contrast = (
            float(bg_pixels.mean() - fg_pixels.mean())
            if fg_pixels.size and bg_pixels.size
            else 0.0
        )
        if contrast < 35.0:
            dark_mask = np.zeros_like(gray)

        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        sat_mask = cv2.inRange(hsv[:, :, 1], 65, 255)
        fg_mask = cv2.bitwise_or(dark_mask, sat_mask)
        fg_mask = cv2.morphologyEx(
            fg_mask, cv2.MORPH_OPEN, self._morph_kernel, iterations=1
        )
        fg_mask = cv2.morphologyEx(
            fg_mask, cv2.MORPH_CLOSE, self._morph_kernel, iterations=2
        )

        contours, _ = cv2.findContours(
            fg_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        if not contours:
            return []

        best_bbox = None
        best_rect_poly = None
        best_score = 0.0
        min_area = frame_area * 0.015
        max_area = frame_area * 0.55

        for cnt in contours:
            x, y, w, h = cv2.boundingRect(cnt)
            box_area = float(w * h)
            if not (min_area <= box_area <= max_area):
                continue
            cnt_area = float(cv2.contourArea(cnt))
            solidity = cnt_area / max(box_area, 1.0)
            score = cnt_area * solidity
            if solidity >= 0.45 and score > best_score:
                best_score = score
                best_bbox = (x, y, x + w, y + h)
                rect = cv2.minAreaRect(cnt.astype(np.float32))
                best_rect_poly = np.round(cv2.boxPoints(rect)).astype(np.int32)

        if best_bbox is None:
            return []

        spec = KNOWN_OBJECTS_CM.get(self.reference_label, {})
        measure_mode = spec.get("measure", "bbox_width")
        px_size, poly = _measure_mask_pixel_width(
            best_rect_poly, best_bbox, measure_mode
        )
        real_cm, dist_cm = _compute_distance_from_pixel_span(
            self.reference_label,
            px_size,
            focal_length_px,
            smoother=self.smoother,
            smooth_key=f"contour:{self.reference_label}",
        )
        return [
            DetectionResult(
                label=self.reference_label,
                bbox=best_bbox,
                confidence=1.0,
                pixel_size=px_size,
                real_size_cm=real_cm,
                distance_cm=dist_cm,
                polygon=poly,
            )
        ]


class YoloDistanceDetector:
    """
    YOLOv8-Seg detector paired with tight oriented-mask pinhole distance estimation.

    Using segmentation masks eliminates most bounding-box padding error and
    keeps width measurements accurate even when objects are slightly tilted.
    """

    def __init__(
        self,
        model_name: str = YOLO_MODEL_NAME,
        conf_threshold: float = YOLO_CONFIDENCE_THRESHOLD,
    ):
        self.model_name = model_name
        self.conf_threshold = conf_threshold
        self._model = None
        self._device = "cpu"
        self.smoother = DistanceSmoother(alpha=0.28)

    def _ensure_loaded(self) -> None:
        if self._model is None:
            import torch
            from ultralytics import YOLO

            self._device = 0 if torch.cuda.is_available() else "cpu"
            self._model = YOLO(self.model_name)

    def detect(
        self, frame: np.ndarray, focal_length_px: float
    ) -> list[DetectionResult]:
        self._ensure_loaded()
        results = self._model.predict(
            frame, conf=self.conf_threshold, device=self._device, verbose=False
        )
        if not results:
            return []

        res = results[0]
        names = res.names
        masks_xy = res.masks.xy if res.masks is not None else None
        detections: list[DetectionResult] = []
        class_counts: dict[str, int] = {}

        for i, box in enumerate(res.boxes):
            cls_id = int(box.cls[0].item())
            conf = float(box.conf[0].item())
            label = names.get(cls_id, str(cls_id))
            x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].tolist()]
            bbox = (x1, y1, x2, y2)

            poly = None
            if masks_xy is not None and i < len(masks_xy) and len(masks_xy[i]) >= 3:
                poly = np.round(masks_xy[i]).astype(np.int32)

            idx = class_counts.get(label, 0)
            class_counts[label] = idx + 1
            smooth_key = f"yolo:{label}:{idx}"

            spec = KNOWN_OBJECTS_CM.get(label)
            measure_mode = spec.get("measure", "bbox_width") if spec else "bbox_width"
            px_size, poly = _measure_mask_pixel_width(poly, bbox, measure_mode)
            real_cm, dist_cm = _compute_distance_from_pixel_span(
                label,
                px_size,
                focal_length_px,
                smoother=self.smoother,
                smooth_key=smooth_key,
            )

            detections.append(
                DetectionResult(
                    label=label,
                    bbox=bbox,
                    confidence=conf,
                    pixel_size=px_size,
                    real_size_cm=real_cm,
                    distance_cm=dist_cm,
                    polygon=poly,
                )
            )

        detections.sort(
            key=lambda d: d.distance_cm if d.distance_cm is not None else float("inf")
        )
        return detections


class DepthAnythingEstimator:
    """
    Monocular AI depth estimator using Depth-Anything-V2 via Hugging Face transformers.

    Downscales input frames to <=480px width, smooths depth range temporally to avoid
    color flickering, and supports non-blocking background updates for smooth video.
    """

    def __init__(self, model_id: str = DEPTH_MODEL_ID, infer_width: int = 480):
        self.model_id = model_id
        self.infer_width = infer_width
        self._pipe = None
        self._ema_min: Optional[float] = None
        self._ema_max: Optional[float] = None
        self._lock = threading.Lock()
        self._pending_frame: Optional[np.ndarray] = None
        self._latest_result: Optional[tuple[np.ndarray, float]] = None
        self._worker_started = False
        self._stop_event = threading.Event()

    def _ensure_loaded(self) -> None:
        if self._pipe is None:
            import torch
            from transformers import pipeline

            device_id = 0 if torch.cuda.is_available() else -1
            self._pipe = pipeline(
                task="depth-estimation", model=self.model_id, device=device_id
            )

    def estimate(self, frame: np.ndarray) -> tuple[np.ndarray, float]:
        """Return (colorized_depth_bgr, center_relative_closeness_0_to_1)."""
        self._ensure_loaded()
        fh, fw = frame.shape[:2]
        if fw > self.infer_width:
            scale = self.infer_width / float(fw)
            small = cv2.resize(
                frame,
                (self.infer_width, max(1, int(fh * scale))),
                interpolation=cv2.INTER_AREA,
            )
        else:
            small = frame

        rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(rgb)
        output = self._pipe(pil_img)

        depth_arr = np.array(output["depth"], dtype=np.float32)
        cur_min, cur_max = float(depth_arr.min()), float(depth_arr.max())
        if self._ema_min is None or self._ema_max is None:
            self._ema_min, self._ema_max = cur_min, cur_max
        else:
            self._ema_min = 0.25 * cur_min + 0.75 * self._ema_min
            self._ema_max = 0.25 * cur_max + 0.75 * self._ema_max

        span = self._ema_max - self._ema_min
        if span > 1e-6:
            norm = np.clip((depth_arr - self._ema_min) / span, 0.0, 1.0)
        else:
            norm = np.zeros_like(depth_arr)

        norm_resized = cv2.resize(norm, (fw, fh), interpolation=cv2.INTER_LINEAR)
        heat_u8 = np.clip(norm_resized * 255.0, 0, 255).astype(np.uint8)
        colored = cv2.applyColorMap(heat_u8, cv2.COLORMAP_INFERNO)

        h, w = norm_resized.shape
        patch = norm_resized[h // 2 - 15 : h // 2 + 15, w // 2 - 15 : w // 2 + 15]
        center_score = float(patch.mean()) if patch.size else 0.0
        return colored, center_score

    def _worker_loop(self) -> None:
        while not self._stop_event.is_set():
            frame_to_run = None
            with self._lock:
                if self._pending_frame is not None:
                    frame_to_run = self._pending_frame
                    self._pending_frame = None
            if frame_to_run is None:
                self._stop_event.wait(0.02)
                continue
            res = self.estimate(frame_to_run)
            with self._lock:
                self._latest_result = res

    def submit_and_get_latest(
        self, frame: np.ndarray
    ) -> Optional[tuple[np.ndarray, float]]:
        """Queue latest frame for background inference and return most recent depth map."""
        with self._lock:
            if not self._worker_started:
                self._worker_started = True
                t = threading.Thread(target=self._worker_loop, daemon=True)
                t.start()
            self._pending_frame = frame.copy()
            return self._latest_result

    def close(self) -> None:
        self._stop_event.set()
