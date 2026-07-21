import cv2
import csv
import json
import math
import numpy as np
import os
from collections import defaultdict, deque
from ultralytics import YOLO

# --- CONFIGURATION ---
MODEL_PATH = "yolov8n.pt"  # Automatically downloads

VIDEO_IN = "data/video.mp4"
VIDEO_OUT = "outputs/output_speed.mp4"
LOG_CSV = "outputs/speed_log.csv"

VEHICLE_CLASSES = {2: "Car", 3: "Motorcycle", 5: "Bus", 7: "Truck"}

# If calibration.json exists (created by src/calibrate.py), its points/lane
# count override the hardcoded defaults below automatically — no manual
# editing needed. The values below only apply as a fallback when no
# calibration file is present.
CALIBRATION_FILE = "calibration.json"

LANE_WIDTH_M = 3.75        # meters per lane
NUM_LANES = 5              # total lanes visible across the whole frame width
ROAD_WIDTH_M = LANE_WIDTH_M * NUM_LANES

REV_SCALE = 18             # px / m

VISIBLE_LENGTH_M = 70      # meters visible in the frame

# Source region for Birds-Eye-View perspective transform — one region
# spanning the full frame, left edge to right edge. This is just a
# fallback; src/calibrate.py writes calibration.json with real points for
# your video, which is loaded automatically.
SRC_ROAD = np.float32([
    [300, 395],    # far-left (distant)
    [1600, 395],   # far-right (distant)
    [1920, 1079],  # near-right (close)
    [0, 1079],     # near-left (close)
])

MIN_TRACK_FRAMES = 8       # frames a vehicle must be tracked before showing speed
HISTORY_LEN = 25           # how many recent per-frame speeds to average
SPEED_WINDOW_FRAMES = 5    # frames of displacement to use per raw speed sample (reduces jitter)
MAX_PLAUSIBLE_KPH = 200    # discard obviously wrong estimates (occlusions, etc.)
MIN_PLAUSIBLE_KPH = 2      # ignore near-zero speeds (parked / stalled)

# Detection tuning. If vehicles (especially distant/small ones) are being missed:
#   - Raise DETECT_IMGSZ first. Ultralytics resizes frames to this size before
#     detection; the default of 640 can shrink far-away cars/trucks in a 1080p+
#     video down to just a handful of pixels, well below what the model can see.
#   - Lower DETECT_CONF to catch lower-confidence (partially occluded, distant,
#     odd-angle) detections at the cost of more false positives.
#   - If misses persist, switch MODEL_PATH to "yolov8s.pt" or "yolov8m.pt" —
#     nano trades recall for speed.
DETECT_IMGSZ = 1280        # inference resolution (must be a multiple of 32)
DETECT_CONF = 0.25         # confidence threshold
DETECT_IOU = 0.45          # NMS IoU threshold

SPEED_YELLOW = 60
SPEED_RED = 100


def load_calibration_config(config_path, default_src, default_lanes):
    """Resolve the active source region and lane count, preferring
    calibration.json (written by src/calibrate.py) over the hardcoded
    module defaults."""
    if not os.path.exists(config_path):
        return default_src, default_lanes

    with open(config_path, "r") as f:
        cal = json.load(f)

    src = np.float32(cal["points"]) if "points" in cal else default_src
    lanes = cal.get("lanes", default_lanes)
    return src, lanes


def build_bev_transform(src_pts, road_width_m, visible_len_m, scale):
    """Return (M, Minv, bev_w, bev_h) for a perspective bird's-eye warp."""
    bev_w = int(road_width_m * scale)
    bev_h = int(visible_len_m * scale)

    dst = np.float32([
        [0, 0],
        [bev_w, 0],
        [bev_w, bev_h],
        [0, bev_h]
    ])

    M = cv2.getPerspectiveTransform(src_pts, dst)
    Minv = cv2.getPerspectiveTransform(dst, src_pts)
    return M, Minv, bev_w, bev_h


def transform_pt(M, pt):
    """Transform a single (x, y) image point to bird's-eye coordinates."""
    t = cv2.perspectiveTransform(np.array([[pt]], dtype='float32'), M)
    return t[0][0][0], t[0][0][1]


def speed_color(kph):
    if kph < SPEED_YELLOW:
        return (0, 220, 0)       # green
    elif kph < SPEED_RED:
        return (0, 200, 255)     # yellow-orange
    else:
        return (0, 50, 255)      # red


def draw_label(frame, text, pos, color, font_scale=0.6, thickness=2):
    """Draw a filled-background label on the frame."""
    x, y = int(pos[0]), int(pos[1])
    font = cv2.FONT_HERSHEY_DUPLEX
    (w, h), baseline = cv2.getTextSize(text, font, font_scale, thickness)
    pad = 4
    cv2.rectangle(frame, (x - pad, y - h - pad), (x + w + pad, y + baseline + pad), color, -1)
    cv2.putText(frame, text, (x, y), font, font_scale, (255, 255, 255), thickness, cv2.LINE_AA)


def draw_dashed_line(img, pt1, pt2, color, thickness=1, style='dashed'):
    """Draw a horizontal dashed line across the frame."""
    x1, y1 = pt1
    x2, y2 = pt2
    dash_len = 10
    gap = 10
    if style == 'dashed':
        for i in range(x1, x2, dash_len + gap):
            cv2.line(img, (i, y1), (min(i + dash_len, x2), y2), color, thickness)


def main():
    cap = cv2.VideoCapture(VIDEO_IN)
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open '{VIDEO_IN}'. Make sure it is in the same folder.")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(VIDEO_OUT, fourcc, fps, (width, height))

    # Resolve calibration: prefer calibration.json (from src/calibrate.py),
    # falling back to the hardcoded default region above.
    src, lanes = load_calibration_config(CALIBRATION_FILE, SRC_ROAD, NUM_LANES)
    road_width_m = LANE_WIDTH_M * lanes
    if os.path.exists(CALIBRATION_FILE):
        print(f"Loaded calibration from {CALIBRATION_FILE} ({lanes} lane(s) total)")

    # Single perspective transform spanning the whole frame — every
    # detection uses the same matrix regardless of where it is in the frame.
    M, Minv, bev_w, bev_h = build_bev_transform(src, road_width_m, VISIBLE_LENGTH_M, REV_SCALE)

    model = YOLO(MODEL_PATH)
    print("Model loaded successfully.")

    bev_history = defaultdict(lambda: deque(maxlen=HISTORY_LEN))
    # Bounded rolling window: HISTORY_LEN was defined for this purpose, but the
    # original plain list never evicted old readings, so np.mean() drifted toward
    # a cumulative average of the whole track's history instead of a recent average.
    speed_smooth = defaultdict(lambda: deque(maxlen=HISTORY_LEN))
    track_frames = defaultdict(int)

    track_max_kph = defaultdict(float)
    track_kph_sum = defaultdict(float)
    track_kph_cnt = defaultdict(int)

    # Bookkeeping for the CSV summary written after processing finishes
    track_class = {}          # tid -> class name
    track_first_frame = {}    # tid -> first frame index seen
    track_last_frame = {}     # tid -> last frame index seen

    frame_idx = 0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_idx += 1
        pct = frame_idx / total_frames * 100
        print(f"Frame {frame_idx}/{total_frames} ({pct:.1f}%)")

        # Run YOLO with ByteTrack tracking enabled, restricted to vehicle classes.
        # Filtering here (rather than after) keeps the tracker from spending track
        # slots/IDs on irrelevant COCO classes (people, signs, etc.) in the scene.
        results = model.track(
            frame, persist=True, tracker="bytetrack.yaml",
            conf=DETECT_CONF, iou=DETECT_IOU, imgsz=DETECT_IMGSZ, verbose=False,
            classes=list(VEHICLE_CLASSES.keys())
        )

        if results[0].boxes is not None and results[0].boxes.id is not None:
            boxes = results[0].boxes.xyxy.cpu().numpy()
            ids = results[0].boxes.id.cpu().numpy().astype(int)
            clss = results[0].boxes.cls.cpu().numpy().astype(int)
            confs = results[0].boxes.conf.cpu().numpy()

            for box, tid, cls_id, conf in zip(boxes, ids, clss, confs):
                if cls_id not in VEHICLE_CLASSES.keys():
                    continue

                track_frames[tid] += 1
                track_class[tid] = VEHICLE_CLASSES[cls_id]
                if tid not in track_first_frame:
                    track_first_frame[tid] = frame_idx
                track_last_frame[tid] = frame_idx

                x1, y1, x2, y2 = box
                cx = (x1 + x2) / 2
                cy = (y1 + y2) / 2  # base point center reference

                # One transform for the whole frame — no left/right split.
                bx, by = transform_pt(M, (cx, y2))
                bev_history[tid].append((bx, by, frame_idx))

                raw_kph = 0.0
                if len(bev_history[tid]) >= 2:
                    # Calculate speed from distance changed in BEV space, using a
                    # short window of frames rather than just the immediately-previous
                    # frame. A single frame-to-frame step is very sensitive to
                    # bounding-box jitter (a few pixels of noise in the detected box
                    # translates directly into speed noise); averaging displacement
                    # over SPEED_WINDOW_FRAMES smooths that out at the source, before
                    # it even reaches the speed_smooth rolling average.
                    window_idx = -min(len(bev_history[tid]), SPEED_WINDOW_FRAMES + 1)
                    x_prev, y_prev, f_prev = bev_history[tid][window_idx]
                    elapsed_sec = (frame_idx - f_prev) / fps

                    dist_m = math.sqrt((bx - x_prev)**2 + (by - y_prev)**2) / REV_SCALE
                    raw_kph = (dist_m / elapsed_sec) * 3.6

                if MIN_PLAUSIBLE_KPH < raw_kph < MAX_PLAUSIBLE_KPH:
                    speed_smooth[tid].append(raw_kph)
                    kph = np.mean(speed_smooth[tid])
                    track_max_kph[tid] = max(track_max_kph[tid], kph)
                    track_kph_sum[tid] += kph
                    track_kph_cnt[tid] += 1
                else:
                    kph = np.mean(speed_smooth[tid]) if speed_smooth[tid] else 0.0

                show_speed = (track_frames[tid] >= MIN_TRACK_FRAMES)
                color = speed_color(kph) if show_speed else (100, 100, 100)

                # Draw bounding box
                cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)

                if show_speed:
                    cls_name = VEHICLE_CLASSES[cls_id]
                    label = f"{cls_name} ({int(kph)} km/h)"
                    draw_label(frame, label, (x1, y1 - 5), color)

        # Draw side HUD / Color Indicators
        draw_dashed_line(frame, (10, 80), (120, 80), (0, 220, 0), 2)
        cv2.putText(frame, "< 60 km/h", (130, 85), cv2.FONT_HERSHEY_DUPLEX, 0.5, (255, 255, 255), 1)

        draw_dashed_line(frame, (10, 105), (120, 105), (0, 200, 255), 2)
        cv2.putText(frame, "60-100 km/h", (130, 110), cv2.FONT_HERSHEY_DUPLEX, 0.5, (255, 255, 255), 1)

        draw_dashed_line(frame, (10, 130), (120, 130), (0, 50, 255), 2)
        cv2.putText(frame, "> 100 km/h", (130, 135), cv2.FONT_HERSHEY_DUPLEX, 0.5, (255, 255, 255), 1)

        out.write(frame)

    cap.release()
    out.release()

    # Write per-vehicle speed summary now that LOG_CSV is actually used.
    with open(LOG_CSV, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "track_id", "vehicle_class",
            "first_frame", "last_frame", "duration_sec",
            "avg_kph", "max_kph"
        ])
        for tid in sorted(track_class.keys()):
            # Only log vehicles that produced at least one plausible speed reading
            if track_kph_cnt[tid] == 0:
                continue
            first_f = track_first_frame[tid]
            last_f = track_last_frame[tid]
            duration_sec = (last_f - first_f) / fps
            avg_kph = track_kph_sum[tid] / track_kph_cnt[tid]
            writer.writerow([
                tid,
                track_class[tid],
                first_f,
                last_f,
                round(duration_sec, 2),
                round(avg_kph, 1),
                round(track_max_kph[tid], 1),
            ])

    print(f"Speed log saved to {LOG_CSV}")
    print(f"Done! Video saved to {VIDEO_OUT}")


if __name__ == "__main__":
    main()
