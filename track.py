import os
import time
from datetime import datetime, timezone
import cv2
import pandas as pd
from ultralytics import YOLO

VIDEO_PATH = "People Walking Free Stock Footage, Royalty-Free No Copyright Content (1).mp4"  # or 0
MODEL_PATH = "yolov8n.pt"
OUT_DIR = "runs_people"
CSV_PATH = os.path.join(OUT_DIR, "counts.csv")
SNAP_DIR = os.path.join(OUT_DIR, "snapshots")

WINDOW_SECONDS = 30
CONF = 0.35
IOU = 0.5

SHOW_VIDEO = True
WINDOW_NAME = "YOLO People Tracking"

os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(SNAP_DIR, exist_ok=True)

model = YOLO(MODEL_PATH)

cap = cv2.VideoCapture(VIDEO_PATH)
if not cap.isOpened():
    raise RuntimeError(f"Could not open video source: {VIDEO_PATH}")

def now_iso():
    return datetime.now(timezone.utc).isoformat()

def append_csv_row(row: dict):
    df = pd.DataFrame([row])
    if not os.path.exists(CSV_PATH):
        df.to_csv(CSV_PATH, index=False)
    else:
        df.to_csv(CSV_PATH, mode="a", header=False, index=False)

# Window state
window_start = time.time()
seen_ids = set()
last_frame = None
last_tracks_frame = None

if SHOW_VIDEO:
    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    last_frame = frame

    results = model.track(
        source=frame,
        persist=True,
        conf=CONF,
        iou=IOU,
        classes=[0],
        verbose=False
    )

    r = results[0]
    last_tracks_frame = r.plot()

    # Collect track IDs
    if r.boxes is not None and r.boxes.id is not None:
        ids = r.boxes.id.cpu().numpy().astype(int).tolist()
        seen_ids.update(ids)

    # SHOW VIDEO HERE
    if SHOW_VIDEO:
        cv2.imshow(WINDOW_NAME, last_tracks_frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break

    # Every 30 seconds, emit an event
    if time.time() - window_start >= WINDOW_SECONDS:
        ts = now_iso()
        count_unique = len(seen_ids)

        snap_name = f"{ts.replace(':','-')}.jpg"
        snap_path = os.path.join(SNAP_DIR, snap_name)
        snap_img = last_tracks_frame if last_tracks_frame is not None else last_frame
        cv2.imwrite(snap_path, snap_img)

        append_csv_row({
            "timestamp_utc": ts,
            "window_seconds": WINDOW_SECONDS,
            "unique_people_in_window": count_unique,
            "snapshot_path": snap_path
        })

        window_start = time.time()
        seen_ids.clear()

cap.release()
if SHOW_VIDEO:
    cv2.destroyAllWindows()

print(f"Done. CSV: {CSV_PATH} | snapshots: {SNAP_DIR}")
