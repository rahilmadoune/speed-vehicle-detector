"""
One-command entrypoint. Just run:

    python src/run.py

That's the whole interface. It will:
    1. Find your video automatically (looks in data/, or ask if it can't tell).
    2. Ask one quick question the first time (how many lanes total, across
       the whole frame) and open a window for you to click the road
       boundary — one region spanning the full frame, left edge to right
       edge, not split into sides.
    3. Remember that calibration — every run after the first just works,
       no questions asked, until you point it at a different video.
    4. Run detection and save the results to outputs/.

Everything else (--video, --lanes, --recalibrate, etc.) is optional, for
when you want to skip the question or automate this in a script. Run
`python src/run.py --help` to see all of them.
"""

import argparse
import glob
import os
import sys

import calibrate
import speed_detector

VIDEO_EXTENSIONS = (".mp4", ".avi", ".mov", ".mkv", ".webm")


def find_video(explicit_path):
    """Resolve which video to use: an explicit path, the default location,
    or the sole video sitting in data/ if there's exactly one."""
    if explicit_path:
        if os.path.exists(explicit_path):
            return explicit_path
        sys.exit(f"Error: no video found at '{explicit_path}'.")

    if os.path.exists(speed_detector.VIDEO_IN):
        return speed_detector.VIDEO_IN

    candidates = []
    for ext in VIDEO_EXTENSIONS:
        candidates.extend(glob.glob(os.path.join("data", f"*{ext}")))

    if len(candidates) == 1:
        return candidates[0]
    if len(candidates) > 1:
        listed = "\n  ".join(candidates)
        sys.exit(
            f"Found more than one video in data/, not sure which to use:\n  {listed}\n"
            f"Re-run with --video data/<the one you want>.mp4"
        )

    sys.exit(
        "No video found. Drop your video file into the data/ folder "
        "(e.g. data/video.mp4) and run this again — or point at it directly "
        "with --video path/to/video.mp4."
    )


def ask_lane_count():
    print("\nHow many lanes does your video have, total, across the whole frame?")
    while True:
        raw = input("total lanes: ").strip()
        if raw.isdigit() and int(raw) >= 1:
            return int(raw)
        print("Please enter a whole number of 1 or more.")


def run_calibration(video_path, lanes, frame_index, config_path, preview_dir):
    print(f"\n--- Calibrating ({lanes} lane(s) total) ---")
    print("A window will open. Click 4 points in order, tracing the full road "
          "left-edge to right-edge: far-left (distant), far-right (distant), "
          "near-right (close), near-left (close). Press c/Enter to confirm, "
          "q/Esc to cancel.")

    frame = calibrate.grab_frame(video_path, frame_index)
    points = calibrate.collect_points(frame)

    if points is None:
        sys.exit("Calibration cancelled — aborting.")

    calibrate.save_calibration(config_path, {"points": [list(p) for p in points], "lanes": lanes})

    os.makedirs(preview_dir, exist_ok=True)
    preview_path = os.path.join(preview_dir, "calibration_preview.png")
    calibrate.save_preview(frame, points, preview_path)
    print(f"Saved calibration. Preview: {preview_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Calibrate (only if needed) and run vehicle speed detection — one command.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--video", default=None, help="Path to the input video. If omitted, auto-detected from data/")
    parser.add_argument("--lanes", type=int, default=None, help="Total lanes across the frame. If omitted, asked interactively when calibration is needed")
    parser.add_argument("--frame", type=int, default=0, help="Frame index to calibrate against (default: 0)")
    parser.add_argument("--config", default="calibration.json", help="Calibration file path (default: calibration.json)")
    parser.add_argument("--preview-dir", default="outputs", help="Where to save the calibration preview image (default: outputs)")
    parser.add_argument("--output-video", default="outputs/output_speed.mp4", help="Annotated output video path")
    parser.add_argument("--output-csv", default="outputs/speed_log.csv", help="Per-vehicle speed summary CSV path")
    parser.add_argument("--recalibrate", action="store_true", help="Redo calibration even if calibration.json already exists")
    args = parser.parse_args()

    video_path = find_video(args.video)
    print(f"Using video: {video_path}")

    needs_calibration = args.recalibrate or not os.path.exists(args.config)

    if needs_calibration:
        print("\nNo usable calibration found for this video — let's set it up (one time only).")
        lanes = args.lanes if args.lanes is not None else ask_lane_count()
        run_calibration(video_path, lanes, args.frame, args.config, args.preview_dir)
    else:
        print(f"Using existing calibration from {args.config} (pass --recalibrate to redo it).")

    print("\n--- Running detection ---")
    # speed_detector.py reads its config from module-level constants; override
    # them here so this single command drives the whole pipeline without
    # needing to hand-edit speed_detector.py.
    speed_detector.VIDEO_IN = video_path
    speed_detector.VIDEO_OUT = args.output_video
    speed_detector.LOG_CSV = args.output_csv
    speed_detector.CALIBRATION_FILE = args.config

    os.makedirs(os.path.dirname(args.output_video) or ".", exist_ok=True)
    speed_detector.main()


if __name__ == "__main__":
    main()
