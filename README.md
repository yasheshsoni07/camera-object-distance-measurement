# Object Distance Measurement Using a Camera (Task 14)

Python and OpenCV application to estimate real-time distance from a camera to objects in cm/m, with tape-measured verification logging.

## Files

- `config.py`: Camera defaults, known object widths in cm, and model settings.
- `camera_utils.py`: Helpers to open local webcams, virtual cameras, or phone IP streams.
- `distance_math.py`: Pinhole calibration (`F = P*D/W`), live distance (`D = W*F/P`), FOV fallback, and EMA smoothing.
- `detectors.py`: Three estimation modes:
  1. `OpenCVContourDetector` (Otsu brightness + HSV saturation foreground segmentation)
  2. `YoloDistanceDetector` (`yolov8n-seg.pt` pixel mask + `minAreaRect` pinhole distance)
  3. `DepthAnythingEstimator` (`Depth-Anything-V2-Small-hf` relative depth heatmap)
- `calibrate.py`: Interactive camera focal-length calibration (`calibration.json`).
- `main.py`: Live webcam GUI with mode switching, distance logging, pause, and screenshots.
- `logger_utils.py`: Saves verification readings to `experiments/measurements.csv` and prints a summary table.
- `Task14_Report.pdf`: Technical report with math derivations, verification results, screenshots, limitations, and answers to task questions.

## Setup & Usage

Install dependencies:

```bash
pip install -r requirements.txt
```

### 1. Calibrate Camera (Optional / Recommended)
Hold a known object (for example, A4 paper `21.0 cm` wide) at a tape-measured distance:

```bash
python calibrate.py
```

Click the preview window, press `SPACE` to capture, drag a box across the object's left-to-right width, and press `ENTER` (or right-click) to save `calibration.json`.

### 2. Run Live Distance Estimation

```bash
python main.py
```

Pass exact object widths (cm) on the command line for better accuracy:

```bash
python main.py --obj bottle=8.5 keyboard=43.0
```

#### Controls
- `1`: Mode 1 - OpenCV Contour (single object)
- `2`: Mode 2 - YOLOv8-Seg Multi-Object (default)
- `3`: Mode 3 - AI Depth (Depth-Anything-V2 relative heatmap)
- `+` / `-` (or `]` / `[`): Adjust actual tape distance in 5 cm steps (`,` / `.` for 1 cm steps)
- `L`: Log `Actual vs Estimated` reading to `experiments/measurements.csv`
- `F`: Freeze / resume frame
- `S`: Save screenshot to `experiments/screenshots/`
- `R`: Reset smoother
- `Q` or `ESC`: Quit

### 3. View Verification Summary

```bash
python logger_utils.py
```

## Using a Phone Camera

To use a smartphone instead of a laptop webcam, either connect via a virtual webcam app (Iriun / DroidCam, check index with `python main.py --scan`) or use an IP stream URL (such as Android IP Webcam):

```bash
python calibrate.py --camera http://<phone-ip>:8080/video
python main.py --camera http://<phone-ip>:8080/video
```

Re-run `calibrate.py` whenever changing cameras or resolution, and keep phone zoom fixed at `1x`.
