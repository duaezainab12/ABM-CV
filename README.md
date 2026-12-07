# LeadRyze Vision

Computer vision (CV) measures how customers move at a checkout; an agent-based model (NetLogo) then compares three ways of assigning customers to sales reps.

```
video -> [CV: YOLO11n + tracking + zones] -> cv_output.json -> [calibrate] -> [NetLogo model] -> results -> dashboard
```

## How it works
1. **Computer vision** (`cv/`): YOLO11n finds people, ByteTrack follows them (anonymous IDs). Three zones are drawn on the picture: entrance, queue, counter. From the zones we measure arrivals per minute, waiting time (queue to counter), service time (time at the counter) and queue length.
2. **Calibration** (`integration/calibrate.py`): the measured values become the NetLogo settings (`outputs/abm/<video>/calibration.txt`). Patience, interest and purchase probability cannot be seen in a video, so they are stated assumptions.
3. **Agent-based model** (`abm/vision_model.nlogo`): customers and sales reps are agents. Three strategies: first come first served, availability, priority.
4. **Experiments** (`integration/run_experiments.py`): a baseline check (simulation vs video), then 2 and 3 reps with each strategy, 30 runs each, mean and 95% confidence interval.
5. **Dashboard** (`dashboard/`): the video with a clickable queue chart, the CV numbers, the calibration, and a strategy comparison chart.

## Folders
`cv/` vision code, `abm/` NetLogo model, `integration/` calibration and experiments, `dashboard/` web page, `data/videos/` the two videos, `outputs/` results (one folder per video), `config.yaml` settings and the zones of video 1, `configs/` zones of video 2, `models/` YOLO weights, `tests/` self-check, `report/` the written report (Word and PDF).

## Set up (PowerShell, in this folder)
```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
```
NetLogo 6.4 or 7.x is also needed (tested with 7.0.4).

## Run
Two videos are used: `supermarket_checkout_cam` (video 1, zones in `config.yaml`) and `supermarket_sample2` (video 2, zones in `configs\zones_supermarket_sample2.yaml`). For video 1:
```powershell
.venv\Scripts\python.exe cv\process_video.py --video data\videos\supermarket_checkout_cam.mp4 --out outputs\cv\supermarket_checkout_cam --staff 1
.venv\Scripts\python.exe integration\calibrate.py --cv outputs\cv\supermarket_checkout_cam\cv_output.json
.venv\Scripts\python.exe integration\run_experiments.py --cv outputs\cv\supermarket_checkout_cam\cv_output.json --stage baseline
.venv\Scripts\python.exe integration\run_experiments.py --cv outputs\cv\supermarket_checkout_cam\cv_output.json --stage experiments
```
For video 2 use the same four commands with `supermarket_sample2` in the names and `--config configs\zones_supermarket_sample2.yaml` added at the end of each. Results go to `outputs\cv\<video>` and `outputs\abm\<video>`.

Start the dashboard and open http://127.0.0.1:8000 (a drop-down switches between the videos):
```powershell
.venv\Scripts\python.exe -m uvicorn dashboard.app:app
```
To use the model by hand: open `abm\vision_model.nlogo` in NetLogo. The `calibration-file` input points to video 1 (`../outputs/abm/supermarket_checkout_cam/calibration.txt`; change it for video 2). Press **load-calibration**, **setup**, **go**. To check the project: `.venv\Scripts\python.exe tests\run_checks.py`.

## Limits (please read)
- Each clip is 5 minutes and only one checkout lane is analysed, so few customers are measured (video 1: 9 customers; video 2: 16). The dashboard shows a "demonstration" note when a clip has too little data (rule in `config.yaml`, `validity`). The simulation shows that the method works; it is not a reliable prediction for a real shop.
- Patience, interest and purchase probability are assumptions, not measurements.
- Zones are drawn by hand for this camera position; a different video needs new zones (`cv\draw_zones.py`).
- CV accuracy against hand-made labels was not measured.
- pandas is not used (blocked on the development computer); the code uses `csv` and NumPy.
