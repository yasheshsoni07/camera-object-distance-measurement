"""
Mathematical functions for pinhole-camera distance estimation and verification.

Core Pinhole / Triangle Similarity Equations:
    1. Calibration (finding apparent focal length in pixels):
           F = (P_known * D_known) / W_real
    2. Distance estimation:
           D = (W_real * F) / P_measured
    3. Fallback focal length from horizontal field-of-view (when uncalibrated):
           F = (image_width_px / 2) / tan(FOV_rad / 2)
"""

import json
import math
from pathlib import Path
from typing import Optional


def calculate_focal_length_px(
    pixel_size: float, known_distance_cm: float, real_size_cm: float
) -> float:
    """Compute apparent focal length F (in pixels) from a calibrated reference shot."""
    if pixel_size <= 0 or known_distance_cm <= 0 or real_size_cm <= 0:
        raise ValueError("All calibration inputs must be positive numbers.")
    return (pixel_size * known_distance_cm) / real_size_cm


def estimate_distance_cm(
    real_size_cm: float, focal_length_px: float, pixel_size: float
) -> float:
    """Estimate camera-to-object distance in centimetres using triangle similarity."""
    if real_size_cm <= 0 or focal_length_px <= 0 or pixel_size <= 0:
        raise ValueError("real_size_cm, focal_length_px, and pixel_size must be > 0.")
    return (real_size_cm * focal_length_px) / pixel_size


def estimate_focal_length_from_fov(image_width_px: int, fov_deg: float) -> float:
    """Approximate focal length in pixels from horizontal field of view in degrees."""
    if image_width_px <= 0 or not (1.0 < fov_deg < 179.0):
        raise ValueError("Invalid image width or FOV angle.")
    half_fov_rad = math.radians(fov_deg / 2.0)
    return (image_width_px / 2.0) / math.tan(half_fov_rad)


def format_distance(distance_cm: float) -> str:
    """Format distance nicely in centimetres and metres when >= 100 cm."""
    if distance_cm >= 100.0:
        return f"{distance_cm:.1f} cm ({distance_cm / 100.0:.2f} m)"
    return f"{distance_cm:.1f} cm"


def compute_error_metrics(
    actual_cm: float, estimated_cm: float
) -> tuple[float, float]:
    """Return (absolute_error_cm, percentage_error) against actual tape measurement."""
    if actual_cm <= 0:
        raise ValueError("actual_cm must be greater than zero.")
    abs_err = abs(estimated_cm - actual_cm)
    pct_err = (abs_err / actual_cm) * 100.0
    return abs_err, pct_err


def save_calibration(
    path: Path,
    focal_length_px: float,
    frame_width: int,
    frame_height: int,
    reference_label: str,
    reference_width_cm: float,
    samples: list[dict],
) -> None:
    """Persist camera calibration parameters and sample points to JSON."""
    payload = {
        "focal_length_px": round(focal_length_px, 3),
        "frame_width": frame_width,
        "frame_height": frame_height,
        "reference_label": reference_label,
        "reference_width_cm": reference_width_cm,
        "samples": samples,
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def load_calibration(path: Path) -> Optional[dict]:
    """Load calibration JSON if present; return None otherwise."""
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None


class DistanceSmoother:
    """Per-label exponential moving average (EMA) filter to reduce bounding-box jitter."""

    def __init__(self, alpha: float = 0.25):
        self.alpha = alpha
        self._values: dict[str, float] = {}

    def update(self, key: str, raw_value: float) -> float:
        if key not in self._values:
            self._values[key] = raw_value
        else:
            prev = self._values[key]
            self._values[key] = self.alpha * raw_value + (1.0 - self.alpha) * prev
        return self._values[key]

    def reset(self) -> None:
        self._values.clear()
