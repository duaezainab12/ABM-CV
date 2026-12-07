"""CV -> ABM integration: turn cv_output.json into the calibration for the NetLogo model.

  python integration/calibrate.py --cv outputs/cv/clip1/cv_output.json [--out outputs/abm]

Writes
  calibration.json : full calibration with provenance (what is MEASURED, what is ASSUMED, which fallbacks were used)
  calibration.txt  : key=value lines read by the NetLogo button "load-calibration" (abm/vision_model.nlogo)

Measured by CV: arrival rate, exploring time (entrance-zone dwell), service time, staff count (written down by you).
Assumed (config.yaml): patience, interest, conversion, priority cap.
"""
import argparse
import json
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
FALLBACK_SD_FRACTION = 0.3     # only used when the CV could not measure a standard deviation


def load_config(path=None):
    return yaml.safe_load(open(path or ROOT / "config.yaml", encoding="utf-8"))


def calibrate(cv, cfg):
    """cv: dict from cv_output.json. Returns (calibration dict, list of notes)."""
    a = cfg["abm"]
    notes = list(cv.get("warnings", []))
    fallbacks = []

    def need(key, label):
        if cv.get(key) is None:
            sys.exit(f"cv_output.json has no {label} ({key}). Check the zones and the clip, then re-run the CV.")
        return cv[key]

    svc = need("mean_service_s", "service time (nobody reached the counter zone)")
    svc_sd = cv.get("sd_service_s")
    if svc_sd is None:
        svc_sd = FALLBACK_SD_FRACTION * svc
        fallbacks.append(f"service_sd_s = {FALLBACK_SD_FRACTION} x mean (CV had too few samples)")
    exp_m = cv.get("mean_explore_s")
    exp_sd = cv.get("sd_explore_s")
    if exp_m is None:
        exp_m, exp_sd = float(a["explore_min_s"]), 0.0
        fallbacks.append("explore_mean_s = explore_min_s (nobody was seen in the entrance zone)")
    elif exp_sd is None:
        exp_sd = FALLBACK_SD_FRACTION * exp_m
        fallbacks.append(f"explore_sd_s = {FALLBACK_SD_FRACTION} x mean (too few samples)")
    cal = {
        # ---- measured by the CV module ----
        "arrival_rate_per_min": max(float(cv["arrival_rate_per_min"]), 0.01),
        "explore_mean_s": float(exp_m), "explore_sd_s": float(exp_sd),
        "service_mean_s": float(svc), "service_sd_s": float(svc_sd),
        "staff": int(cv["staff"]),
        # ---- assumptions (not measured) ----
        "patience_mean_s": a["patience_mean_s"], "patience_sd_s": a["patience_sd_s"],
        "patience_min_s": a["patience_min_s"],
        "interest_min": a["interest_min"], "interest_max": a["interest_max"],
        "conversion_scale": a["conversion_scale"], "priority_wait_cap_s": a["priority_wait_cap_s"],
        "explore_min_s": a["explore_min_s"], "service_min_s": a["service_min_s"],
        "sim_minutes": a["sim_minutes"],
    }
    rho = cal["arrival_rate_per_min"] * cal["service_mean_s"] / 60.0 / cal["staff"]
    cal["utilisation"] = rho
    if rho >= 1:
        notes.append(f"Utilisation = {rho:.1f} (>= 1): the simulated queue grows without limit, results are not "
                     "meaningful. Usually the clip is too short, or zones / staff count are wrong.")
    return cal, notes, fallbacks


def write_calibration(cal, notes, fallbacks, out_dir, cv_path):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    measured = ["arrival_rate_per_min", "explore_mean_s", "explore_sd_s", "service_mean_s", "service_sd_s", "staff"]
    prov = {"source_cv_output": str(cv_path), "calibration": cal, "measured_keys": measured,
            "assumed_keys": [k for k in cal if k not in measured and k != "utilisation"],
            "fallbacks": fallbacks, "notes": notes}
    json.dump(prov, open(out_dir / "calibration.json", "w", encoding="utf-8"), indent=2)
    with open(out_dir / "calibration.txt", "w", encoding="utf-8") as f:     # no spaces: parsed by NetLogo
        for k, v in cal.items():
            if k != "utilisation":
                f.write(f"{k}={v}\n")
    return prov


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cv", required=True, help="path to cv_output.json")
    ap.add_argument("--out", default=None, help="default: outputs/abm/<clip name>")
    ap.add_argument("--config", default=None)
    a = ap.parse_args()
    a.out = a.out or str(ROOT / "outputs" / "abm" / Path(a.cv).resolve().parent.name)
    cv = json.load(open(a.cv, encoding="utf-8"))
    cal, notes, fallbacks = calibrate(cv, load_config(a.config))
    prov = write_calibration(cal, notes, fallbacks, a.out, a.cv)
    print(json.dumps({k: cal[k] for k in prov["measured_keys"]}, indent=1))
    for n in notes + ["FALLBACK: " + f for f in fallbacks]:
        print("NOTE:", n)
    print(f"Wrote {a.out}/calibration.json and calibration.txt")
