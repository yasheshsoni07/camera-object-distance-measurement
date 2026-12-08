"""
STEMpedia Task 14: Real-Time Object Distance Measurement Using a Camera.

Supports three live modes:
    [1] OpenCV Contour Mode       - Classic CV single-object pinhole distance
    [2] YOLO-Seg Multi-Object     - Instance segmentation mask + pinhole distance (Default)
    [3] AI Depth Mode             - Depth Anything V2 relative depth heatmap

Includes live verification logging ([L]) against tape-measured actual distances,
freeze/pause ([F]), and screenshot capture ([S]).
"""

import argparse
import time
from datetime import datetime
from typing import Optional

import cv2
import numpy as np

from camera_utils import (
    add_camera_args,
    open_camera,
    parse_camera_source,
    print_scanned_cameras,
)
from config import (
    CALIBRATION_FILE,
    CAMERA_SOURCE,
    DEFAULT_HORIZONTAL_FOV_DEG,
    DEFAULT_REFERENCE_OBJECT,
    FRAME_HEIGHT,
    FRAME_WIDTH,
    KNOWN_OBJECTS_CM,
    SCREENSHOTS_DIR,
    YOLO_CONFIDENCE_THRESHOLD,
)
from detectors import (
    DepthAnythingEstimator,
    DetectionResult,
    OpenCVContourDetector,
    YoloDistanceDetector,
)
from distance_math import (
    estimate_focal_length_from_fov,
    format_distance,
    load_calibration,
)
from logger_utils import MeasurementLogger

MODE_NAMES = {
    1: "1: OpenCV Contour",
    2: "2: YOLO-Seg Multi-Object",
    3: "3: AI Depth (Relative)",
}


def draw_detections(frame: np.ndarray, detections: list[DetectionResult]) -> None:
    """Draw segmentation masks/polygons, bounding boxes, and distance labels."""
    polys = [
        (idx, det.polygon, det.distance_cm)
        for idx, det in enumerate(detections)
        if det.polygon is not None and len(det.polygon) >= 3
    ]
    if polys:
        mask_layer = frame.copy()
        for idx, poly, dist_cm in polys:
            if dist_cm is None:
                poly_color = (160, 160, 160)
            elif idx == 0:
                poly_color = (0, 220, 80)
            else:
                poly_color = (255, 200, 0)
            cv2.fillPoly(mask_layer, [poly], poly_color)
        cv2.addWeighted(mask_layer, 0.22, frame, 0.78, 0, frame)

    for idx, det in enumerate(detections):
        x1, y1, x2, y2 = det.bbox
        if det.distance_cm is not None:
            color = (0, 220, 80) if idx == 0 else (255, 200, 0)
            tag = f"{det.label} | {format_distance(det.distance_cm)}"
        else:
            color = (160, 160, 160)
            tag = f"{det.label} ({det.confidence:.2f}) | size unknown"

        if det.polygon is not None and len(det.polygon) >= 3:
            cv2.polylines(frame, [det.polygon], True, color, 2)
        else:
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

        (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.62, 2)
        label_y = max(y1 - 8, th + 10)
        cv2.rectangle(
            frame, (x1, label_y - th - 6), (x1 + tw + 10, label_y + 4), color, -1
        )
        cv2.putText(
            frame,
            tag,
            (x1 + 5, label_y - 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.62,
            (15, 15, 15),
            2,
        )


def pick_primary_metric_detection(
    detections: list[DetectionResult],
) -> Optional[DetectionResult]:
    """Return the nearest detection that has a valid metric distance estimate."""
    for det in detections:
        if det.distance_cm is not None:
            return det
    return None


def draw_hud(
    frame: np.ndarray,
    mode: int,
    focal_length_px: float,
    is_calibrated: bool,
    fps: float,
    target_actual_cm: float,
    primary_det: Optional[DetectionResult],
    frozen: bool,
    status_msg: str,
) -> None:
    """Render top telemetry bar, primary readout badge, and bottom controls."""
    h, w = frame.shape[:2]

    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, 72), (18, 18, 18), -1)
    cv2.rectangle(overlay, (0, h - 44), (w, h), (18, 18, 18), -1)
    cv2.addWeighted(overlay, 0.74, frame, 0.26, 0, frame)

    cal_text = (
        f"CALIBRATED F={focal_length_px:.1f}px"
        if is_calibrated
        else f"UNCALIBRATED FOV F~{focal_length_px:.1f}px"
    )
    cal_color = (80, 255, 120) if is_calibrated else (0, 180, 255)
    pause_tag = " [PAUSED]" if frozen else ""

    cv2.putText(
        frame,
        f"Mode {MODE_NAMES[mode]}  |  FPS: {fps:.1f}{pause_tag}",
        (14, 27),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2,
    )
    cv2.putText(
        frame,
        f"{cal_text}  |  Tape Actual: {target_actual_cm:.0f} cm",
        (14, 56),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.56,
        cal_color,
        1,
    )

    if primary_det is not None and primary_det.distance_cm is not None:
        badge = f"Nearest: {primary_det.label} = {format_distance(primary_det.distance_cm)}"
        (bw, _), _ = cv2.getTextSize(badge, cv2.FONT_HERSHEY_SIMPLEX, 0.68, 2)
        cv2.putText(
            frame,
            badge,
            (max(14, w - bw - 18), 44),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.68,
            (0, 255, 160),
            2,
        )

    controls = "[1]Contour [2]YOLO-Seg [3]AI-Depth | [-/+] Actual cm | [L]Log [F]Freeze [S]Shot [Q]Quit"
    bottom_text = status_msg if status_msg else controls
    cv2.putText(
        frame,
        bottom_text,
        (14, h - 14),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.50,
        (235, 235, 235),
        1,
    )


def _read_frame_resilient(
    cap: cv2.VideoCapture, retries: int = 5
) -> tuple[bool, Optional[np.ndarray]]:
    """Retry brief frame drops (useful for USB/Wi-Fi phone IP streams)."""
    for _ in range(retries):
        ok, frame = cap.read()
        if ok and frame is not None:
            return True, frame
        time.sleep(0.05)
    return False, None


def _apply_object_width_overrides(entries: list[str]) -> None:
    """Allow overriding real object widths from CLI via --obj bottle=6.5."""
    for item in entries:
        if "=" not in item:
            raise ValueError(f"Invalid --obj format '{item}'. Expected label=width_cm.")
        label, width_str = item.split("=", 1)
        label = label.strip().lower()
        width_cm = float(width_str)
        if width_cm <= 0:
            raise ValueError(f"Width must be > 0 for '{label}'.")
        if label in KNOWN_OBJECTS_CM:
            KNOWN_OBJECTS_CM[label]["width_cm"] = width_cm
        else:
            KNOWN_OBJECTS_CM[label] = {
                "width_cm": width_cm,
                "height_cm": width_cm,
                "measure": "min_dim",
            }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Real-time object distance measurement prototype (Task 14)."
    )
    parser.add_argument("--mode", type=int, choices=[1, 2, 3], default=2)
    add_camera_args(parser, CAMERA_SOURCE)
    parser.add_argument(
        "--ref",
        type=str,
        default=DEFAULT_REFERENCE_OBJECT,
        help="Reference object label used in Mode 1 (OpenCV Contour).",
    )
    parser.add_argument(
        "--obj",
        nargs="+",
        default=[],
        help="Override real object width in cm, e.g. --obj bottle=6.5 book=14.0",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=YOLO_CONFIDENCE_THRESHOLD,
        help="YOLO confidence threshold (default 0.45; try 0.30 for small/distant cups).",
    )
    args = parser.parse_args()

    if args.scan:
        print_scanned_cameras()
        return

    if args.obj:
        _apply_object_width_overrides(args.obj)

    source = parse_camera_source(args.camera)
    cap, actual_w, _ = open_camera(source, FRAME_WIDTH, FRAME_HEIGHT)

    cal_data = load_calibration(CALIBRATION_FILE)
    if cal_data and "focal_length_px" in cal_data:
        focal_length_px = float(cal_data["focal_length_px"])
        is_calibrated = True
        if int(cal_data.get("frame_width", actual_w)) != actual_w:
            scale = actual_w / float(cal_data["frame_width"])
            focal_length_px *= scale
    else:
        focal_length_px = estimate_focal_length_from_fov(
            actual_w, DEFAULT_HORIZONTAL_FOV_DEG
        )
        is_calibrated = False

    contour_detector = OpenCVContourDetector(reference_label=args.ref)
    yolo_detector = YoloDistanceDetector(conf_threshold=args.conf)
    depth_estimator = DepthAnythingEstimator()
    logger = MeasurementLogger()
    SCREENSHOTS_DIR.mkdir(parents=True, exist_ok=True)

    mode = args.mode
    target_actual_cm = 50.0
    status_msg = ""
    status_until = 0.0
    prev_time = time.perf_counter()
    frozen = False
    frozen_frame: Optional[np.ndarray] = None

    cached_depth_vis: Optional[np.ndarray] = None
    cached_center_score = 0.0

    win_title = "STEMpedia Task 14 - Object Distance Measurement"
    cv2.namedWindow(win_title, cv2.WINDOW_NORMAL)
    resized_once = False

    try:
        while True:
            if not frozen or frozen_frame is None:
                ok, frame = _read_frame_resilient(cap)
                if not ok or frame is None:
                    print("Camera stream ended or disconnected.")
                    break
                frozen_frame = frame
            else:
                frame = frozen_frame

            if not resized_once:
                fh, fw = frame.shape[:2]
                cv2.resizeWindow(win_title, min(fw, 1280), min(fh, 720))
                resized_once = True

            now = time.perf_counter()
            fps = 1.0 / max(now - prev_time, 1e-6)
            prev_time = now

            if time.time() > status_until:
                status_msg = ""

            detections: list[DetectionResult] = []

            if mode == 1:
                display = frame.copy()
                detections = contour_detector.detect(frame, focal_length_px)
                draw_detections(display, detections)
            elif mode == 2:
                display = frame.copy()
                detections = yolo_detector.detect(frame, focal_length_px)
                draw_detections(display, detections)
            elif mode == 3:
                h, w = frame.shape[:2]
                latest_depth = depth_estimator.submit_and_get_latest(frame)
                if latest_depth is not None:
                    cached_depth_vis, cached_center_score = latest_depth

                left_half = cv2.resize(frame, (w // 2, h // 2))
                cv2.drawMarker(
                    left_half, (w // 4, h // 4), (0, 255, 255), cv2.MARKER_CROSS, 18, 2
                )
                if cached_depth_vis is None:
                    right_half = np.zeros_like(left_half)
                    cv2.putText(
                        right_half,
                        "Loading Depth-Anything-V2...",
                        (20, h // 4),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (0, 220, 255),
                        2,
                    )
                else:
                    right_half = cv2.resize(cached_depth_vis, (w // 2, h // 2))
                    cv2.putText(
                        right_half,
                        f"Center Rel. Closeness: {cached_center_score:.2f} (Not metric cm)",
                        (12, 30),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.55,
                        (255, 255, 255),
                        2,
                    )
                display = np.hstack([left_half, right_half])

            primary = pick_primary_metric_detection(detections)
            draw_hud(
                display,
                mode=mode,
                focal_length_px=focal_length_px,
                is_calibrated=is_calibrated,
                fps=fps,
                target_actual_cm=target_actual_cm,
                primary_det=primary,
                frozen=frozen,
                status_msg=status_msg,
            )
            cv2.imshow(win_title, display)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                break
            elif key == ord("1"):
                mode = 1
            elif key == ord("2"):
                mode = 2
            elif key == ord("3"):
                mode = 3
            elif key in (ord("f"), ord("F")):
                frozen = not frozen
                status_msg = "Frame PAUSED (press F to resume)." if frozen else "Live stream resumed."
                status_until = time.time() + 2.5
            elif key in (ord("+"), ord("="), ord("]")):
                target_actual_cm = min(500.0, target_actual_cm + 5.0)
            elif key in (ord("-"), ord("_"), ord("[")):
                target_actual_cm = max(5.0, target_actual_cm - 5.0)
            elif key == ord("."):
                target_actual_cm = min(500.0, target_actual_cm + 1.0)
            elif key == ord(","):
                target_actual_cm = max(5.0, target_actual_cm - 1.0)
            elif key in (ord("r"), ord("R")):
                contour_detector.smoother.reset()
                yolo_detector.smoother.reset()
                status_msg = "Distance smoother reset."
                status_until = time.time() + 2.5
            elif key in (ord("s"), ord("S")):
                shot_name = f"capture_m{mode}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
                shot_path = SCREENSHOTS_DIR / shot_name
                cv2.imwrite(str(shot_path), display)
                status_msg = f"Saved screenshot: {shot_name}"
                status_until = time.time() + 3.0
            elif key in (ord("l"), ord("L")):
                if primary is None or primary.distance_cm is None:
                    status_msg = "Nothing with known real size to log (use Mode 1 or 2)."
                    status_until = time.time() + 3.0
                else:
                    abs_err, pct_err = logger.log(
                        mode=MODE_NAMES[mode],
                        object_label=primary.label,
                        actual_cm=target_actual_cm,
                        estimated_cm=primary.distance_cm,
                        pixel_size=primary.pixel_size,
                        focal_length_px=focal_length_px,
                        notes="calibrated" if is_calibrated else "fov_fallback",
                    )
                    status_msg = (
                        f"LOGGED {primary.label}: Actual={target_actual_cm:.0f}cm "
                        f"Est={primary.distance_cm:.1f}cm Err={abs_err:.1f}cm ({pct_err:.1f}%)"
                    )
                    print(status_msg)
                    status_until = time.time() + 4.5
    finally:
        depth_estimator.close()
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
