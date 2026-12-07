"""Simple dashboard: shows the video, the CV measurements, the calibration and the strategy comparison.
Only reads files written by the pipeline (outputs/); a missing file gives a clear message.

  python -m uvicorn dashboard.app:app        (run from the project root) then open http://127.0.0.1:8000
"""
import json
import logging
import sys
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

logging.getLogger("asyncio").setLevel(logging.CRITICAL)   # hides a harmless Windows message when a video stream closes

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from common.tables import read_csv  # noqa: E402

OUT = ROOT / "outputs"
app = FastAPI(title="LeadRyze Vision")
app.mount("/static", StaticFiles(directory=Path(__file__).parent / "static"), name="static")


def _clips():
    d = OUT / "cv"
    return sorted(p.name for p in d.iterdir() if (p / "cv_output.json").exists()) if d.exists() else []


def _clip_dir(clip):
    names = _clips()
    if not names:
        raise HTTPException(404, "Run cv/process_video.py first")
    name = clip or names[0]
    if name not in names:
        raise HTTPException(404, "unknown clip")
    return OUT / "cv" / name


def _json(path, hint):
    if not path.exists():
        raise HTTPException(404, hint)
    return json.load(open(path, encoding="utf-8"))


@app.get("/")
def index():
    return FileResponse(Path(__file__).parent / "static" / "index.html")


@app.get("/api/clips")
def clips():
    return _clips()


@app.get("/api/cv")
def cv(clip: str = None):
    d = _clip_dir(clip)
    return {"clip": d.name, **json.load(open(d / "cv_output.json", encoding="utf-8"))}


@app.get("/api/frames")
def frames(clip: str = None):
    rows = read_csv(_clip_dir(clip) / "frames.csv")
    return {"t": [r["t"] for r in rows], "queue": [r["queue_len"] for r in rows], "counter": [r["counter_len"] for r in rows]}


@app.get("/api/video")
def video(clip: str = None):
    p = _clip_dir(clip) / "annotated.mp4"
    if not p.exists():
        raise HTTPException(404)
    return FileResponse(p, media_type="video/mp4")


@app.get("/api/calibration")
def calibration(clip: str = None):
    return _json(OUT / "abm" / _clip_dir(clip).name / "calibration.json", "Run integration/calibrate.py first")


@app.get("/api/validation")
def validation(clip: str = None):
    return _json(OUT / "abm" / _clip_dir(clip).name / "validation.json", "Run integration/run_experiments.py --stage baseline first")


@app.get("/api/experiments")
def experiments(clip: str = None):
    p = OUT / "abm" / _clip_dir(clip).name / "summary_experiments.csv"
    if not p.exists():
        raise HTTPException(404, "Run integration/run_experiments.py --stage experiments first")
    return JSONResponse(read_csv(p))
