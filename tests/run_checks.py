"""Project self-check. Run from the project root:   python tests/run_checks.py [--quick]

Checks: required files, config keys, Python imports, CV metric logic on synthetic tracks,
CV -> calibration -> NetLogo/Python-mirror integration on examples/cv_output_example.json (EXAMPLE input, not a
result), the NetLogo model (opens, runs, three strategies, embedded experiments), and the dashboard routes.
--quick skips the NetLogo runs. Exit code 0 = all checks passed.
"""
import argparse
import importlib
import json
import re
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "cv", ROOT / "abm", ROOT / "integration"):
    sys.path.insert(0, str(p))

REQUIRED = [
    "README.md", "requirements.txt", "config.yaml", "common/tables.py",
    "cv/process_video.py", "cv/metrics.py", "cv/draw_zones.py",
    "abm/vision_model.nlogo", "abm/sim_python.py",
    "integration/calibrate.py", "integration/run_experiments.py",
    "dashboard/app.py", "dashboard/static/index.html",
    "examples/cv_output_example.json", "models/yolo11n.pt",
]
results = []


def check(name, fn):
    try:
        msg = fn()
        results.append((True, name, msg or ""))
    except Exception as e:  # noqa: BLE001
        results.append((False, name, f"{type(e).__name__}: {e}"))


def t_files():
    missing = [f for f in REQUIRED if not (ROOT / f).exists()]
    assert not missing, f"missing: {missing}"
    return f"{len(REQUIRED)} required files present"


def t_config():
    import yaml
    c = yaml.safe_load(open(ROOT / "config.yaml", encoding="utf-8"))
    for k in ("zones", "cv", "abm"):
        assert k in c, k
    for k in ("model", "conf", "zone_confirm_frames", "min_track_seconds", "max_gap_seconds"):
        assert k in c["cv"], k
    assert (ROOT / c["cv"]["model"]).exists(), "YOLO weights missing"
    assert c["abm"]["reps"] == 30 and c["abm"]["strategies"] == ["fcfs", "availability", "priority"]
    return "config keys ok, YOLO11n weights present"


def t_imports():
    for m in ("numpy", "yaml", "cv2", "scipy", "ultralytics", "fastapi", "uvicorn", "metrics", "sim_python",
              "calibrate", "run_experiments", "common.tables"):
        importlib.import_module(m)
    return "imports ok (no pandas needed)"


def t_metrics():
    import yaml
    import metrics
    cfg = yaml.safe_load(open(ROOT / "config.yaml", encoding="utf-8"))
    zones = {"entrance": [[0, 0], [100, 0], [100, 100], [0, 100]], "queue": [[200, 0], [400, 0], [400, 100], [200, 100]],
             "counter": [[500, 0], [700, 0], [700, 100], [500, 100]], "entry_line": [[150, 150], [150, -50]]}
    fps, obs = 10.0, []
    for f in range(0, 400):            # walks +x at 1.5 px per frame: entrance -> queue -> counter
        x = -10 + f * 1.5
        obs.append({"frame": f, "track_id": 7, "x": x, "y": 50})
    obs += [{"frame": f, "track_id": 8, "x": 300, "y": 50} for f in range(0, 25)]      # 2.4 s: kept
    obs += [{"frame": f, "track_id": 9, "x": 300, "y": 50} for f in range(0, 10)]      # 1 s: dropped (< 2 s)
    tracks, frames, events, out = metrics.compute_metrics(obs, fps, zones, cfg, staff=1)
    assert out["n_tracks"] == 2, out["n_tracks"]
    t7 = next(t for t in tracks if t["byte_id"] == 7)
    assert t7["zone_sequence"] == "entrance>queue>counter", t7["zone_sequence"]
    assert t7["wait_s"] is not None and 5 < t7["wait_s"] < 30, t7["wait_s"]
    assert t7["service_s"] is not None and t7["service_s"] > 5
    assert t7["line_entries"] == 1 and t7["arrival_source"] == "line"      # crosses the entry line
    # debounce: a 3-frame flicker into another zone must not change the confirmed zone
    z = metrics.confirm_zones(["queue"] * 10 + ["counter"] * 3 + ["queue"] * 10, 5)
    assert z.count("counter") == 0
    assert metrics.confirm_zones(["queue"] * 10 + ["counter"] * 6, 5)[-1] == "counter"
    return f"zone sequence, wait={t7['wait_s']:.1f}s, service={t7['service_s']:.1f}s, line crossing, debounce, min-length filter"


def t_example_cv_abm(quick):
    import calibrate
    import run_experiments as rx
    cv = json.load(open(ROOT / "examples" / "cv_output_example.json", encoding="utf-8"))
    cfg = calibrate.load_config()
    cal, notes, fb = calibrate.calibrate(cv, cfg)
    with tempfile.TemporaryDirectory() as td:
        calibrate.write_calibration(cal, notes, fb, td, "example")
        txt = (Path(td) / "calibration.txt").read_text()
        assert "arrival_rate_per_min=1.2" in txt and "staff=2" in txt and " " not in txt.replace("\n", "")
    seeds = list(range(1, 4))
    mir = rx.python_runs(cal, "fcfs", 2, seeds)
    assert len(mir) == 3 and all(r["n_served"] > 0 for r in mir)
    msg = "calibration.txt written; Python mirror runs"
    if not quick:
        base, jar = rx.find_netlogo(cfg)
        assert base is not None, "NetLogo not found (set abm.netlogo_home in config.yaml)"
        rows = rx.netlogo_runs(base, jar, cal, "fcfs", 2, seeds)
        assert len(rows) == 3 and all(r["n_served"] > 0 for r in rows)
        for strat in ("availability", "priority"):
            r = rx.netlogo_runs(base, jar, cal, strat, 2, [1, 2])
            assert len(r) == 2 and r[0]["n_served"] > 0, strat
        nl = sum(r["avg_wait_s"] for r in rows) / 3
        pm = rx.summarize(rx.python_runs(cal, "fcfs", 2, list(range(1, 31))))["avg_wait_s_mean"]
        msg += f"; NetLogo ({base.name}) runs fcfs/availability/priority, mean wait {nl:.0f}s (3 seeds) vs mirror {pm:.0f}s (30 seeds)"
    return msg


def t_model_file():
    t = (ROOT / "abm" / "vision_model.nlogo").read_text(encoding="utf-8")
    for needle in ("breed [customers customer]", "breed [reps rep]", "to setup", "to go", "to-report pick-customer",
                   "to-report pick-rep", "to load-calibration", "to export-results", '"availability"', '"priority"',
                   "random-normal patience-mean", "conversion-scale", "<experiment name=\"baseline_validation\"",
                   "<experiment name=\"whatif_strategies\""):
        assert needle in t, needle
    return "agents, setup/go, 3 strategies, patience, conversion, calibration loader, export, experiments present"


def t_dashboard():
    from fastapi.testclient import TestClient
    import dashboard.app as d
    c = TestClient(d.app)
    assert c.get("/").status_code == 200
    for u in ("/api/cv", "/api/frames", "/api/calibration", "/api/validation", "/api/experiments"):
        assert c.get(u).status_code in (200, 404), u          # 404 = "not produced yet", never fake data
    return "routes respond (404 = result not produced yet)"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    check("required files", t_files)
    check("config.yaml", t_config)
    check("python imports", t_imports)
    check("CV metrics (synthetic tracks)", t_metrics)
    check("NetLogo model file contents", t_model_file)
    check("CV -> calibration -> ABM integration", lambda: t_example_cv_abm(a.quick))
    check("dashboard", t_dashboard)
    for ok, name, msg in results:
        print(("PASS " if ok else "FAIL ") + name + (f" - {msg}" if msg else ""))
    sys.exit(0 if all(ok for ok, _, _ in results) else 1)
