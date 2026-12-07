"""Draw the 3 zones (Entrance, Queue, Counter) and the entry line on a frame; saves into config.yaml.

Left click = add point, Enter = finish polygon, Backspace = undo point, Esc = quit.
--default : skip the GUI and write 3 sensible default zones (as fractions of the frame) to start quickly.
--preview : write zones_preview.png showing the saved zones.
"""
import argparse
from pathlib import Path

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
CFG = ROOT / "config.yaml"
STEPS = [("entrance", "polygon"), ("queue", "polygon"), ("counter", "polygon"), ("entry_line", "line")]
COL = {"entrance": (255, 160, 0), "queue": (0, 200, 255), "counter": (0, 200, 0), "entry_line": (0, 0, 255)}


def first_frame(video):
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise SystemExit(f"Cannot open video: {video}")
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.set(cv2.CAP_PROP_POS_FRAMES, min(30, max(0, n - 1)))
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise SystemExit("Could not read a frame")
    return frame


def load():
    return yaml.safe_load(open(CFG, encoding="utf-8"))


def save(cfg):
    yaml.safe_dump(cfg, open(CFG, "w", encoding="utf-8"), sort_keys=False)


def draw_all(img, zones):
    out = img.copy()
    for name, kind in STEPS:
        pts = zones.get(name) or []
        if len(pts) < 2:
            continue
        arr = np.array(pts, np.int32)
        cv2.polylines(out, [arr], kind == "polygon", COL[name], 2)
        cv2.putText(out, name, tuple(arr[0]), cv2.FONT_HERSHEY_SIMPLEX, 0.7, COL[name], 2)
    return out


def default_zones(w, h):
    r = lambda fx, fy: [int(fx * w), int(fy * h)]
    return {
        "entrance": [r(.05, .70), r(.35, .70), r(.35, .98), r(.05, .98)],
        "queue": [r(.35, .45), r(.65, .45), r(.65, .85), r(.35, .85)],
        "counter": [r(.65, .20), r(.95, .20), r(.95, .60), r(.65, .60)],
        "entry_line": [r(.05, .66), r(.35, .66)],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--preview", action="store_true")
    ap.add_argument("--default", action="store_true")
    a = ap.parse_args()
    img = first_frame(a.video)
    cfg = load()
    if a.default:
        cfg["zones"] = default_zones(img.shape[1], img.shape[0])
        save(cfg)
        print("Default zones saved to config.yaml. Check with --preview.")
        return
    if a.preview:
        cv2.imwrite(str(ROOT / "zones_preview.png"), draw_all(img, cfg["zones"]))
        print("Wrote zones_preview.png")
        return

    zones = {}
    for name, kind in STEPS:
        pts = []
        need = 2 if kind == "line" else None

        def cb(ev, x, y, flags, _):
            if ev == cv2.EVENT_LBUTTONDOWN and (need is None or len(pts) < need):
                pts.append([x, y])

        win = "draw zones"
        cv2.namedWindow(win)
        cv2.setMouseCallback(win, cb)
        while True:
            view = draw_all(img, {**zones, name: pts})
            cv2.putText(view, f"Draw {name}: click points, Enter=done, Backspace=undo", (10, 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.imshow(win, view)
            k = cv2.waitKey(30) & 0xFF
            if k == 27:
                cv2.destroyAllWindows()
                raise SystemExit("Cancelled, nothing saved")
            if k == 8 and pts:
                pts.pop()
            if k in (13, 10) and len(pts) >= (2 if kind == "line" else 3):
                break
        zones[name] = pts
    cv2.destroyAllWindows()
    cfg["zones"] = zones
    save(cfg)
    print("Saved zones to config.yaml")


if __name__ == "__main__":
    main()
