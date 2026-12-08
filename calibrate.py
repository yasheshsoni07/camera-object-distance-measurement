"""
Interactive Camera Calibration Tool for STEMpedia Task 14.

Measures the apparent focal length F (in pixels) of your webcam using the
pinhole triangle-similarity equation:
    F = (P_known * D_known) / W_real

Usage:
    python calibrate.py
    python calibrate.py --camera 1
    python calibrate.py --camera http://192.168.1.5:8080/video
    python calibrate.py --scan
"""

import argparse

import cv2

from camera_utils import (
    add_camera_args,
    open_camera,
    parse_camera_source,
    print_scanned_cameras,
)
from config import (
    CALIBRATION_FILE,
    CAMERA_SOURCE,
    FRAME_HEIGHT,
    FRAME_WIDTH,
    KNOWN_OBJECTS_CM,
)
from distance_math import calculate_focal_length_px, save_calibration


def choose_reference_object() -> tuple[str, float]:
    """Prompt user to pick a preset reference object or enter a custom width."""
    presets = ["cell phone", "a4_paper", "bottle", "book", "cup"]
    print("\n--- Step 1: Choose Calibration Reference Object ---")
    for idx, name in enumerate(presets, start=1):
        print(f"  {idx}. {name} ({KNOWN_OBJECTS_CM[name]['width_cm']} cm wide)")
    print(f"  {len(presets) + 1}. Custom object (enter exact measured width in cm)")

    choice = input("Select option [1]: ").strip() or "1"
    if choice.isdigit() and 1 <= int(choice) <= len(presets):
        label = presets[int(choice) - 1]
        default_w = KNOWN_OBJECTS_CM[label]["width_cm"]
        override = input(
            f"Confirm width of '{label}' in cm [{default_w}]: "
        ).strip()
        width_cm = float(override) if override else float(default_w)
        return label, width_cm

    label = input("Enter custom object name [reference_object]: ").strip() or "reference_object"
    while True:
        try:
            width_cm = float(input("Enter exact object width in cm: ").strip())
            if width_cm > 0:
                return label, width_cm
        except ValueError:
            pass
        print("Please enter a positive number for width in cm.")


def ask_positive_float(prompt: str) -> float:
    """Prompt until the user provides a positive floating-point number."""
    while True:
        try:
            val = float(input(prompt).strip())
            if val > 0:
                return val
        except ValueError:
            pass
        print("Please enter a valid positive number.")


def _select_width_on_frozen_frame(win_name: str, frame) -> float | None:
    """Let the user drag a box across the object's width on the frozen frame."""
    state = {"dragging": False, "start": None, "end": None, "dirty": True, "confirm": False, "warn": ""}

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            state["dragging"] = True
            state["start"] = (x, y)
            state["end"] = (x, y)
            state["warn"] = ""
            state["dirty"] = True
        elif event == cv2.EVENT_MOUSEMOVE and state["dragging"]:
            state["end"] = (x, y)
            state["dirty"] = True
        elif event == cv2.EVENT_LBUTTONUP:
            state["dragging"] = False
            state["end"] = (x, y)
            state["dirty"] = True
        elif event == cv2.EVENT_RBUTTONDOWN:
            state["confirm"] = True
            state["dirty"] = True

    cv2.setMouseCallback(win_name, on_mouse)
    print(
        "Frame captured! Drag a rectangle tightly across the object's LEFT to RIGHT edges.\n"
        "Then press ENTER, SPACE, Y, or RIGHT-CLICK to confirm (or R to retake)."
    )

    w_px = 0
    while True:
        if state["dirty"]:
            vis = frame.copy()
            w_px = 0
            if state["start"] and state["end"]:
                x1, y1 = state["start"]
                x2, y2 = state["end"]
                w_px = abs(x2 - x1)
                cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 0), 3)
                cv2.putText(
                    vis,
                    f"Width: {w_px} px  (ENTER / SPACE / Y / Right-Click = Confirm)",
                    (max(10, min(x1, x2)), max(90, min(y1, y2) - 14)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.75,
                    (0, 255, 0),
                    2,
                )

            cv2.rectangle(vis, (0, 0), (vis.shape[1], 60), (20, 20, 20), -1)
            banner = (
                state["warn"]
                if state["warn"]
                else "CAPTURED! Drag box across width -> ENTER / SPACE / Y / Right-Click=Confirm | R=Retake"
            )
            banner_color = (0, 140, 255) if state["warn"] else (0, 255, 180)
            cv2.putText(
                vis,
                banner,
                (15, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                banner_color,
                2,
            )
            cv2.imshow(win_name, vis)
            state["dirty"] = False

        key = cv2.waitKey(30) & 0xFF
        confirm_pressed = state["confirm"] or key in (13, 10, ord(" "), ord("y"), ord("Y"))
        state["confirm"] = False

        if confirm_pressed:
            if w_px > 5:
                cv2.setMouseCallback(win_name, lambda *args: None)
                print(f"Confirmed selection width: {w_px} px")
                return float(w_px)
            state["warn"] = "Please DRAG a box across the object first (width must be > 5 px)!"
            state["dirty"] = True
        elif key in (ord("r"), ord("R")):
            cv2.setMouseCallback(win_name, lambda *args: None)
            return None
        elif key in (ord("q"), ord("Q"), 27):
            cv2.setMouseCallback(win_name, lambda *args: None)
            raise KeyboardInterrupt("Calibration cancelled by user.")


def capture_roi_width_px(cap: cv2.VideoCapture, distance_cm: float, label: str) -> float:
    """Show live feed, freeze on SPACE/C/ENTER/Double-Click, and measure object width."""
    win_name = "Calibration (Click window, then SPACE/C/Double-Click to capture)"
    cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
    resized_once = False
    trigger = {"capture": False}

    def on_live_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDBLCLK:
            trigger["capture"] = True

    cv2.setMouseCallback(win_name, on_live_mouse)
    print(
        f"\nHold '{label}' flat facing the camera at {distance_cm:.1f} cm.\n"
        "CLICK the camera window once to focus it, then press SPACE (or C / Double-Click) to capture."
    )

    while True:
        ok, frame = cap.read()
        if not ok:
            raise RuntimeError("Failed to read frame from camera.")

        if not resized_once:
            fh, fw = frame.shape[:2]
            cv2.resizeWindow(win_name, min(fw, 1280), min(fh, 720))
            cv2.setWindowProperty(win_name, cv2.WND_PROP_TOPMOST, 1)
            cv2.setWindowProperty(win_name, cv2.WND_PROP_TOPMOST, 0)
            resized_once = True

        display = frame.copy()
        cv2.rectangle(display, (0, 0), (display.shape[1], 52), (20, 20, 20), -1)
        cv2.putText(
            display,
            f"At {distance_cm:.1f} cm | Click window -> SPACE / C / Double-Click to capture",
            (16, 34),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 255),
            2,
        )
        cv2.imshow(win_name, display)
        key = cv2.waitKey(25) & 0xFF

        if trigger["capture"] or key in (ord(" "), ord("c"), ord("C"), 13):
            trigger["capture"] = False
            cv2.setMouseCallback(win_name, lambda *args: None)
            w_px = _select_width_on_frozen_frame(win_name, frame)
            if w_px is not None:
                cv2.destroyWindow(win_name)
                return w_px
            cv2.setMouseCallback(win_name, on_live_mouse)
        elif key in (ord("q"), ord("Q"), 27):
            cv2.destroyWindow(win_name)
            raise KeyboardInterrupt("Calibration cancelled by user.")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Interactive camera calibration for Task 14."
    )
    add_camera_args(parser, CAMERA_SOURCE)
    args = parser.parse_args()

    if args.scan:
        print_scanned_cameras()
        return

    source = parse_camera_source(args.camera)
    label, real_width_cm = choose_reference_object()
    cap, actual_w, actual_h = open_camera(source, FRAME_WIDTH, FRAME_HEIGHT)

    samples: list[dict] = []
    try:
        while True:
            dist_cm = ask_positive_float(
                "\nEnter tape-measured distance from camera to object (cm, e.g. 50): "
            )
            pixel_w = capture_roi_width_px(cap, dist_cm, label)
            focal_px = calculate_focal_length_px(pixel_w, dist_cm, real_width_cm)
            samples.append(
                {
                    "distance_cm": dist_cm,
                    "pixel_width": pixel_w,
                    "focal_length_px": round(focal_px, 3),
                }
            )
            print(
                f"Sample #{len(samples)} recorded: P={pixel_w:.1f} px, "
                f"D={dist_cm:.1f} cm -> F={focal_px:.2f} px"
            )

            more = input("Add another calibration distance for averaging? (y/N): ").strip().lower()
            if more != "y":
                break
    except KeyboardInterrupt:
        print("\nCalibration aborted.")
        cap.release()
        cv2.destroyAllWindows()
        return

    cap.release()
    cv2.destroyAllWindows()

    avg_focal = sum(s["focal_length_px"] for s in samples) / len(samples)
    save_calibration(
        path=CALIBRATION_FILE,
        focal_length_px=avg_focal,
        frame_width=actual_w,
        frame_height=actual_h,
        reference_label=label,
        reference_width_cm=real_width_cm,
        samples=samples,
    )
    print(f"\nCalibration saved to: {CALIBRATION_FILE}")
    print(f"Average Apparent Focal Length: {avg_focal:.2f} px ({actual_w}x{actual_h})")


if __name__ == "__main__":
    main()
