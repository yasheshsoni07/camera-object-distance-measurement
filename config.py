"""
Central configuration for STEMpedia Task 14: Object Distance Measurement.

Stores camera defaults, file paths, and known physical object dimensions (in cm)
used by OpenCV contour, YOLO-Seg multi-object, and ArUco marker modes.
"""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
CALIBRATION_FILE = BASE_DIR / "calibration.json"
EXPERIMENTS_DIR = BASE_DIR / "experiments"
MEASUREMENTS_CSV = EXPERIMENTS_DIR / "measurements.csv"
SCREENSHOTS_DIR = EXPERIMENTS_DIR / "screenshots"

# Camera source: integer index (0 = laptop webcam, 1+ = DroidCam/Iriun/USB)
# or a phone IP stream URL such as "http://192.168.1.5:8080/video"
CAMERA_SOURCE = 0
FRAME_WIDTH = 1280
FRAME_HEIGHT = 720

# Fallback horizontal FOV in degrees (used only if calibration.json is missing)
DEFAULT_HORIZONTAL_FOV_DEG = 65.0

# Known average real-world dimensions in centimetres.
# 'measure' controls how YOLO-Seg extracts pixel size from the object's mask:
#   - 'min_dim': shorter side of tight oriented rect (ideal for bottle, phone, book, cup)
#   - 'max_dim': longer side of tight oriented rect (ideal for laptop, keyboard)
#   - 'bbox_width': axis-aligned horizontal span (ideal for partially framed person/chair)
KNOWN_OBJECTS_CM = {
    "cell phone": {"width_cm": 7.5, "height_cm": 15.5, "measure": "min_dim"},
    "bottle": {"width_cm": 7.0, "height_cm": 22.0, "measure": "min_dim"},
    "cup": {"width_cm": 8.2, "height_cm": 9.5, "measure": "min_dim"},
    "book": {"width_cm": 15.0, "height_cm": 22.0, "measure": "min_dim"},
    "laptop": {"width_cm": 35.0, "height_cm": 24.0, "measure": "max_dim"},
    "mouse": {"width_cm": 6.2, "height_cm": 11.0, "measure": "min_dim"},
    "keyboard": {"width_cm": 43.0, "height_cm": 13.5, "measure": "max_dim"},
    "person": {"width_cm": 45.0, "height_cm": 170.0, "measure": "bbox_width"},
    "chair": {"width_cm": 50.0, "height_cm": 85.0, "measure": "bbox_width"},
    "a4_paper": {"width_cm": 21.0, "height_cm": 29.7, "measure": "min_dim"},
}

# Default reference object for Mode 1 (OpenCV Contour)
DEFAULT_REFERENCE_OBJECT = "a4_paper"

# Mode 2: YOLOv8 segmentation model (measures exact pixel mask instead of loose box)
YOLO_MODEL_NAME = "yolov8n-seg.pt"
YOLO_CONFIDENCE_THRESHOLD = 0.45

# Mode 3: Hugging Face monocular depth model (AI relative depth comparison)
DEPTH_MODEL_ID = "depth-anything/Depth-Anything-V2-Small-hf"
