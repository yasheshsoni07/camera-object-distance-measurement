"""
Shared camera opening and scanning helpers for webcam and smartphone streams.

Supports both integer device indices (built-in webcam or USB/Wi-Fi virtual
webcams like DroidCam / Iriun) and network stream URLs (e.g., Android IP Webcam
or RTSP URLs).
"""

import argparse
from typing import Union

import cv2

CameraSource = Union[int, str]


def add_camera_args(parser: argparse.ArgumentParser, default_source: CameraSource) -> None:
    """Register shared --camera and --scan CLI flags on an ArgumentParser."""
    parser.add_argument(
        "--camera",
        type=str,
        default=str(default_source),
        help="Camera index (e.g. 0, 1) or phone IP stream URL (e.g. http://192.168.1.5:8080/video).",
    )
    parser.add_argument(
        "--scan",
        action="store_true",
        help="List available local/virtual camera indices and exit.",
    )


def print_scanned_cameras(max_index: int = 5) -> None:
    """Scan local/virtual cameras and print their index and resolution."""
    found = scan_camera_indices(max_index=max_index)
    if not found:
        print("No working camera indices found.")
        return
    print("Available cameras:")
    for idx, w, h in found:
        print(f"  --camera {idx}  ({w}x{h})")


def parse_camera_source(raw: str) -> CameraSource:
    """Convert numeric strings like '1' to int index; keep URLs as strings."""
    stripped = raw.strip()
    if stripped.isdigit():
        return int(stripped)
    return stripped


def open_camera(
    source: CameraSource, frame_width: int, frame_height: int
) -> tuple[cv2.VideoCapture, int, int]:
    """
    Open a local camera index or IP stream URL and return (cap, width, height).
    """
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(
            f"Could not open camera source '{source}'. "
            "Check USB/Wi-Fi connection, IP Webcam URL, or try --scan."
        )

    # Minimize frame buffering to keep live distance readings responsive
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    if isinstance(source, int):
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, frame_width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, frame_height)

    actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    return cap, actual_w, actual_h


def scan_camera_indices(max_index: int = 5) -> list[tuple[int, int, int]]:
    """Probe camera indices 0..max_index and return [(index, width, height), ...]."""
    found: list[tuple[int, int, int]] = []
    for idx in range(max_index + 1):
        cap = cv2.VideoCapture(idx)
        if cap.isOpened():
            ok, frame = cap.read()
            if ok and frame is not None:
                h, w = frame.shape[:2]
                found.append((idx, w, h))
            cap.release()
    return found
