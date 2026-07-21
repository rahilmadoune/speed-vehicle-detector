"""
Interactive calibration tool for speed_detector.py

Click 4 points on a frame from your video to define the full road region —
left edge to right edge — and this writes calibration.json, which
speed_detector.py automatically picks up and uses instead of its hardcoded
defaults.

Usage:
    python src/calibrate.py --video data/video.mp4 --lanes 5

Click order matters — click in exactly this order:
    1. Far-left  (distant, top-left of the road region)
    2. Far-right (distant, top-right of the road region)
    3. Near-right (close to camera, bottom-right)
    4. Near-left  (close to camera, bottom-left)

Controls while the window is open:
    Left click  - place the next point (up to 4)
    u           - undo the last point
    r           - reset all points for this attempt
    c / Enter   - confirm and save (only once 4 points are placed)
    q / Esc     - quit without saving
"""

import argparse
import json
import os
import sys

import cv2
import numpy as np

POINT_LABELS = ["far-left (distant)", "far-right (distant)", "near-right (close)", "near-left (close)"]
POINT_COLOR = (0, 220, 255)
LINE_COLOR = (0, 220, 0)


def grab_frame(video_path, frame_index):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open '{video_path}'.")
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total and frame_index >= total:
        cap.release()
        raise ValueError(f"Frame {frame_index} is out of range (video has {total} frames).")
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
    ret, frame = cap.read()
    cap.release()
    if not ret:
        raise RuntimeError(f"Could not read frame {frame_index} from '{video_path}'.")
    return frame


def render(base_frame, points):
    """Draw current click state on a fresh copy of the frame."""
    frame = base_frame.copy()

    for i, (x, y) in enumerate(points):
        cv2.circle(frame, (x, y), 6, POINT_COLOR, -1)
        cv2.putText(frame, str(i + 1), (x + 10, y - 10),
                    cv2.FONT_HERSHEY_DUPLEX, 0.7, POINT_COLOR, 2, cv2.LINE_AA)

    if len(points) >= 2:
        for i in range(len(points) - 1):
            cv2.line(frame, points[i], points[i + 1], LINE_COLOR, 2)
    if len(points) == 4:
        cv2.line(frame, points[3], points[0], LINE_COLOR, 2)
        overlay = frame.copy()
        cv2.fillPoly(overlay, [np.array(points, dtype=np.int32)], LINE_COLOR)
        frame = cv2.addWeighted(overlay, 0.25, frame, 0.75, 0)

    next_label = POINT_LABELS[len(points)] if len(points) < 4 else "done — press c/Enter to confirm"
    banner = f"click {len(points)}/4  -  next: {next_label}"
    cv2.rectangle(frame, (0, 0), (frame.shape[1], 34), (0, 0, 0), -1)
    cv2.putText(frame, banner, (10, 23), cv2.FONT_HERSHEY_DUPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(frame, "u=undo  r=reset  c/Enter=confirm  q/Esc=quit",
                (10, frame.shape[0] - 12), cv2.FONT_HERSHEY_DUPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return frame


def collect_points(frame, window_title="Calibration"):
    points = []
    cv2.namedWindow(window_title)

    def on_click(event, x, y, flags, userdata):
        if event == cv2.EVENT_LBUTTONDOWN and len(points) < 4:
            points.append((x, y))

    cv2.setMouseCallback(window_title, on_click)

    while True:
        cv2.imshow(window_title, render(frame, points))
        key = cv2.waitKey(20) & 0xFF

        if key in (ord('q'), 27):  # q or Esc
            cv2.destroyWindow(window_title)
            return None
        elif key == ord('u') and points:
            points.pop()
        elif key == ord('r'):
            points = []
        elif key in (ord('c'), 13) and len(points) == 4:  # c or Enter
            cv2.destroyWindow(window_title)
            return points


def save_preview(frame, points, out_path):
    final = render(frame, points)
    cv2.imwrite(out_path, final)
    return out_path


def load_calibration(config_path):
    if os.path.exists(config_path):
        with open(config_path, "r") as f:
            return json.load(f)
    return {}


def save_calibration(config_path, data):
    with open(config_path, "w") as f:
        json.dump(data, f, indent=2)


def print_manual_snippet(points, lanes):
    print("\nIf you'd rather hardcode this instead of using calibration.json,")
    print("paste this into speed_detector.py in place of the existing SRC_ROAD:\n")
    print("SRC_ROAD = np.float32([")
    for (x, y), label in zip(points, POINT_LABELS):
        print(f"    [{x}, {y}],   # {label}")
    print("])")
    print(f"NUM_LANES = {lanes}")


def main():
    parser = argparse.ArgumentParser(description="Click-to-calibrate the full road region for speed_detector.py")
    parser.add_argument("--video", required=True, help="Path to a video file (e.g. data/video.mp4)")
    parser.add_argument("--lanes", required=True, type=int, help="Total number of lanes visible across the frame")
    parser.add_argument("--frame", type=int, default=0, help="Frame index to calibrate against (default: 0)")
    parser.add_argument("--config", default="calibration.json", help="Path to the calibration file to write")
    parser.add_argument("--preview-dir", default="outputs", help="Directory to save the confirmation preview image")
    args = parser.parse_args()

    if args.lanes < 1:
        sys.exit("--lanes must be 1 or greater.")

    try:
        frame = grab_frame(args.video, args.frame)
    except (FileNotFoundError, ValueError, RuntimeError) as e:
        sys.exit(f"Error: {e}")

    print(__doc__)
    points = collect_points(frame)

    if points is None:
        print("Cancelled — nothing was saved.")
        return

    save_calibration(args.config, {"points": [list(p) for p in points], "lanes": args.lanes})
    print(f"\nSaved calibration ({args.lanes} lane(s) total) to {args.config}")

    os.makedirs(args.preview_dir, exist_ok=True)
    preview_path = os.path.join(args.preview_dir, "calibration_preview.png")
    save_preview(frame, points, preview_path)
    print(f"Saved a visual preview to {preview_path} — check it lines up with the road before trusting the speeds.")

    print_manual_snippet(points, args.lanes)

    print(f"\nspeed_detector.py will automatically load {args.config} if it exists in the working directory —")
    print("no further action needed unless you prefer the manual snippet above.")


if __name__ == "__main__":
    main()
