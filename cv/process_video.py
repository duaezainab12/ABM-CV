"""Detect people (YOLO11n), track them anonymously (ByteTrack), and measure customer flow.

  python cv/process_video.py --video data/videos/clip1_stable.mp4 --out outputs/cv/clip1 --staff 2

Outputs in --out: tracks.csv, frames.csv, zone_events.csv, annotated.mp4, cv_output.json
(cv_output.json is the interface to the ABM module, see integration/calibrate.py).
No face recognition: people only get anonymous integer track IDs.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "cv"))
from common.tables import write_csv  # noqa: E402
from metrics import ZONE_NAMES, compute_metrics  # noqa: E402

TRACK_FIELDS = ["track_id", "byte_id", "first_seen_s", "last_seen_s", "time_in_scene_s", "arrival_s",
                "arrival_source", "entrance_dwell_s", "entrance_first_s", "queue_dwell_s", "queue_first_s",
                "counter_dwell_s", "counter_first_s", "zone_sequence", "wait_s", "service_s",
                "left_queue_unserved", "line_entries", "line_exits"]


def load_config(path=None):
    with open(path or ROOT / "config.yaml", "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def open_writer(path, fps, W, H):
    """Video writer for annotated.mp4. Prefers H.264 (Windows Media Foundation) because web browsers, and so the
    dashboard, cannot play the older mp4v format. Falls back to mp4v, which plays in VLC and Windows players."""
    import cv2
    path = str(path)
    w = cv2.VideoWriter(path, cv2.CAP_MSMF, cv2.VideoWriter_fourcc(*"H264"), fps, (W, H))
    if w.isOpened():
        return w
    print("NOTE: H.264 writer not available; using mp4v (the dashboard player may not show this video).")
    return cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))


def run(args):
    import cv2
    from ultralytics import YOLO

    cfg = load_config(args.config)
    zones, cvc = cfg["zones"], cfg["cv"]
    if not all(len(zones.get(z) or []) >= 3 for z in ZONE_NAMES):
        sys.exit("Zones are not drawn. Run: python cv/draw_zones.py --video <clip>")
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(args.video))
    if not cap.isOpened():
        sys.exit(f"Cannot open video: {args.video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    stride = max(1, int(cvc.get("frame_stride", 1)))
    eff_fps = fps / stride
    writer = None
    if cvc.get("save_video", True):
        writer = open_writer(out_dir / "annotated.mp4", eff_fps, W, H)

    model_path = Path(cvc["model"])
    if not model_path.is_absolute():
        model_path = ROOT / model_path
    model = YOLO(str(model_path) if model_path.exists() else model_path.name)
    colors = {"entrance": (255, 160, 0), "queue": (0, 200, 255), "counter": (0, 200, 0)}
    recs, idx, n_proc = [], -1, 0
    print(f"Processing {args.video}: {W}x{H} @ {fps:.1f} fps, {total} frames, stride {stride}")
    t0 = time.time()
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        idx += 1
        if idx % stride:
            continue
        n_proc += 1
        res = model.track(frame, persist=True, tracker=cvc["tracker"], classes=[0], conf=cvc["conf"],
                          iou=cvc["iou"], imgsz=cvc["imgsz"], verbose=False)[0]
        if writer is not None:
            for z in ZONE_NAMES:
                cv2.polylines(frame, [np.array(zones[z], np.int32)], True, colors[z], 2)
            ln = zones.get("entry_line") or []
            if len(ln) == 2:
                cv2.line(frame, tuple(map(int, ln[0])), tuple(map(int, ln[1])), (0, 0, 255), 2)
        if res.boxes is not None and res.boxes.id is not None:
            for (x1, y1, x2, y2), tid in zip(res.boxes.xyxy.cpu().numpy(), res.boxes.id.int().cpu().numpy()):
                recs.append({"frame": idx // stride, "track_id": int(tid),
                             "x": float((x1 + x2) / 2), "y": float(y2)})
                if writer is not None:
                    cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (255, 255, 255), 2)
                    cv2.putText(frame, f"ID {tid}", (int(x1), int(y1) - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                                (255, 255, 255), 2)
        if writer is not None:
            cv2.putText(frame, f"t = {idx / fps:5.1f} s", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
            writer.write(frame)
        if n_proc % 100 == 0:
            print(f"  frame {idx}/{total}", flush=True)
    cap.release()
    if writer is not None:
        writer.release()
    proc_fps = n_proc / max(1e-6, time.time() - t0)

    duration = (idx + 1) / fps
    tracks, frames, events, out = compute_metrics(recs, eff_fps, zones, cfg, args.staff, args.flip_line,
                                                  duration, round(proc_fps, 2))
    out["video"] = str(args.video)
    write_csv(tracks, out_dir / "tracks.csv", TRACK_FIELDS)
    write_csv(frames, out_dir / "frames.csv", ["frame", "t", "people", "entrance_n", "queue_len", "counter_len"])
    write_csv(events, out_dir / "zone_events.csv", ["track_id", "zone", "enter_s", "exit_s"])
    with open(out_dir / "cv_output.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--staff", type=int, required=True, help="number of sales reps visible in the video")
    ap.add_argument("--flip-line", action="store_true", help="swap entries and exits")
    ap.add_argument("--config", default=None, help="alternative config (e.g. configs/zones_clip2.yaml)")
    run(ap.parse_args())
