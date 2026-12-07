"""Calibration -> baseline validation -> what-if experiments, run in NetLogo (headless BehaviorSpace).

  python integration/run_experiments.py --cv outputs/cv/clip1/cv_output.json --stage baseline
  python integration/run_experiments.py --cv outputs/cv/clip1/cv_output.json --stage experiments

  baseline     same staff as the video, FCFS, 30 seeds -> validation.json (simulation vs CV)
  experiments  2 and 3 reps x fcfs/availability/priority, 30 seeds each -> summary_experiments.csv
               BLOCKED until validation.json exists for the same cv_output.json (override: --allow-unvalidated)
  --engine python  uses the Python mirror (abm/sim_python.py); results are then labelled "Python mirror".
"""
import argparse
import csv
import glob
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import yaml
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "abm"))
sys.path.insert(0, str(ROOT / "integration"))
import sim_python  # noqa: E402
from calibrate import calibrate, load_config, write_calibration  # noqa: E402
from common.tables import write_csv  # noqa: E402

MODEL = ROOT / "abm" / "vision_model.nlogo"
METRICS = {  # NetLogo reporter -> result column
    "avg-wait": "avg_wait_s", "abandon-rate": "abandon_rate", "throughput-per-hr": "throughput_per_hr",
    "avg-queue-len": "avg_queue_len", "max-queue-len": "max_queue_len", "workload-sd": "workload_sd",
    "conversion-rate": "conversion_rate", "n-served": "n_served", "n-joined": "n_joined", "n-abandoned": "n_abandoned",
}
# calibration key -> NetLogo widget variable
PARAMS = {
    "arrival_rate_per_min": "arrival-rate", "explore_mean_s": "explore-mean", "explore_sd_s": "explore-sd",
    "service_mean_s": "service-mean", "service_sd_s": "service-sd", "sim_minutes": "sim-minutes",
    "patience_mean_s": "patience-mean", "patience_sd_s": "patience-sd", "patience_min_s": "patience-min",
    "interest_min": "interest-min", "interest_max": "interest-max", "conversion_scale": "conversion-scale",
    "priority_wait_cap_s": "priority-wait-cap", "explore_min_s": "explore-min", "service_min_s": "service-min",
}


def find_netlogo(cfg):
    home = (cfg["abm"].get("netlogo_home") or "").strip()
    cands = [home] if home else []
    for pat in (r"C:\Program Files\NetLogo*", r"C:\Program Files (x86)\NetLogo*"):
        cands += sorted(glob.glob(pat), reverse=True)
    for c in cands:
        base = Path(c)
        jars = [j for j in (base / "app").glob("netlogo-*.jar") if "headless" not in j.name] if base.exists() else []
        if jars:
            return base, jars[0]
    return None, None


def experiment_xml(cal, strategy, reps, seeds):
    ev = lambda var, *vals: (f'<enumeratedValueSet variable="{var}">' +
                             "".join(f'<value value="{v}"/>' for v in vals) + "</enumeratedValueSet>")
    x = ['<experiments>', '  <experiment name="exp" repetitions="1" runMetricsEveryStep="false">',
         "    <setup>setup</setup>", "    <go>go</go>"]
    x += [f"    <metric>{m}</metric>" for m in METRICS]
    x += ["    " + ev("strategy", f"&quot;{strategy}&quot;"), "    " + ev("num-reps", reps)]
    x += ["    " + ev(nl, cal[k]) for k, nl in PARAMS.items()]
    x += ["    " + ev("seed", *seeds), "  </experiment>", "</experiments>"]
    return "\n".join(x)


def netlogo_runs(base, jar, cal, strategy, reps, seeds):
    """Run one BehaviorSpace experiment (all seeds) on a temporary copy of the model; return list of dict rows."""
    text = MODEL.read_text(encoding="utf-8")
    new, n = re.subn(r"<experiments>.*?</experiments>", lambda m: experiment_xml(cal, strategy, reps, seeds),
                     text, count=1, flags=re.S)
    if n != 1:
        raise RuntimeError("No <experiments> block found in abm/vision_model.nlogo")
    java = base / "runtime" / "bin" / "java.exe"
    with tempfile.TemporaryDirectory() as td:
        model, table = Path(td) / "vision_model.nlogo", Path(td) / "table.csv"
        model.write_text(new, encoding="utf-8", newline="\n")
        cmd = [str(java) if java.exists() else "java", "-XX:MaxRAMPercentage=50", "-Dfile.encoding=UTF-8",
               f"-Dnetlogo.docs.dir={base}", f"-Dnetlogo.models.dir={base / 'models'}",
               f"-Dnetlogo.extensions.dir={base / 'extensions'}",
               "--add-exports=java.base/java.lang=ALL-UNNAMED", "--add-exports=java.desktop/sun.awt=ALL-UNNAMED",
               "--add-exports=java.desktop/sun.java2d=ALL-UNNAMED", "-classpath", str(jar),
               "org.nlogo.headless.Main", "--model", str(model), "--experiment", "exp", "--table", str(table),
               "--threads", "4"]
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0 or not table.exists() or table.stat().st_size == 0:
            raise RuntimeError("NetLogo failed:\n" + r.stdout[-1500:] + r.stderr[-1500:])
        rows = list(csv.reader(open(table, encoding="utf-8")))
    hi = next(i for i, row in enumerate(rows) if row and row[0] == "[run number]")
    head = rows[hi]
    out = [{col: float(r[head.index(nl)]) for nl, col in METRICS.items()} | {"seed": float(r[head.index("seed")])}
           for r in rows[hi + 1:] if r]
    return sorted(out, key=lambda d: d["seed"])


def python_runs(cal, strategy, reps, seeds):
    p = dict(cal)
    return [sim_python.run_once(p, strategy, reps, s) | {"seed": float(s)} for s in seeds]


def summarize(runs):
    n = len(runs)
    out = {"n_runs": n}
    for c in METRICS.values():
        v = np.array([r[c] for r in runs], float)
        m = float(v.mean())
        sd = float(v.std(ddof=1)) if n > 1 else 0.0
        h = float(stats.t.ppf(0.975, n - 1) * sd / np.sqrt(n)) if n > 1 else 0.0     # Eq. 3 of the report
        out[c + "_mean"], out[c + "_sd"], out[c + "_ci_lo"], out[c + "_ci_hi"] = m, sd, m - h, m + h
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cv", required=True)
    ap.add_argument("--stage", choices=["baseline", "experiments"], required=True)
    ap.add_argument("--engine", choices=["netlogo", "python"], default="netlogo")
    ap.add_argument("--out", default=None, help="default: outputs/abm/<clip name>")
    ap.add_argument("--runs", type=int, default=None, help="override runs per setting (default config abm.reps = 30)")
    ap.add_argument("--allow-unvalidated", action="store_true")
    ap.add_argument("--config", default=None)
    a = ap.parse_args()
    cfg = load_config(a.config)
    cv = json.load(open(a.cv, encoding="utf-8"))
    cal, notes, fallbacks = calibrate(cv, cfg)
    out = Path(a.out) if a.out else ROOT / "outputs" / "abm" / Path(a.cv).resolve().parent.name
    prov = write_calibration(cal, notes, fallbacks, out, a.cv)
    # A clip without enough data (see "validity" in config.yaml) gives a demonstration, not a valid calibration.
    # Older cv_output.json files without the flag are treated as not valid.
    demo = not cv.get("valid_for_simulation", False)
    n_runs = a.runs or cfg["abm"]["reps"]
    seeds = list(range(cfg["abm"]["base_seed"], cfg["abm"]["base_seed"] + n_runs))
    for n in notes + ["FALLBACK: " + f for f in fallbacks]:
        print("NOTE:", n)

    if a.engine == "netlogo":
        base, jar = find_netlogo(cfg)
        if base is None:
            sys.exit("NetLogo not found. Set abm.netlogo_home in config.yaml, or use --engine python.")
        label = f"NetLogo ({base.name})"
        run = lambda s, r: netlogo_runs(base, jar, cal, s, r, seeds)
    else:
        label = "Python mirror"
        run = lambda s, r: python_runs(cal, s, r, seeds)

    if a.stage == "baseline":
        runs = run("fcfs", cal["staff"])
        write_csv(runs, out / "baseline_runs.csv")
        s = summarize(runs)
        cv_wait, cv_q, cv_qmax = cv.get("mean_wait_s"), cv.get("mean_queue_len"), cv.get("max_queue_len")
        res = {"engine": label, "cv_file": str(a.cv), "demonstration": demo, "cv_duration_s": cv.get("duration_s"),
               "validity_reasons": cv.get("validity_reasons", []),
               "staff": cal["staff"], "n_runs": len(runs),
               "strategy": "fcfs", "utilisation": cal["utilisation"], "warnings": notes + fallbacks,
               "cv": {"mean_wait_s": cv_wait, "mean_queue_len": cv_q, "max_queue_len": cv_qmax},
               "simulation": {"mean_wait_s": s["avg_wait_s_mean"],
                              "wait_ci": [s["avg_wait_s_ci_lo"], s["avg_wait_s_ci_hi"]],
                              "mean_queue_len": s["avg_queue_len_mean"],
                              "queue_ci": [s["avg_queue_len_ci_lo"], s["avg_queue_len_ci_hi"]],
                              "max_queue_len": s["max_queue_len_mean"],
                              "max_queue_ci": [s["max_queue_len_ci_lo"], s["max_queue_len_ci_hi"]]},
               "gap": {}}
        if cv_wait is not None:
            res["gap"]["wait_s"] = s["avg_wait_s_mean"] - cv_wait
            res["gap"]["wait_pct"] = 100 * (s["avg_wait_s_mean"] - cv_wait) / cv_wait if cv_wait else None
        if cv_q is not None:
            res["gap"]["queue_len"] = s["avg_queue_len_mean"] - cv_q
        if cv_qmax is not None:
            res["gap"]["max_queue_len"] = s["max_queue_len_mean"] - cv_qmax
        res["note"] = "Report this gap honestly, even if it is large. Patience, interest and conversion are assumptions."
        json.dump(res, open(out / "validation.json", "w", encoding="utf-8"), indent=2)
        print(json.dumps(res, indent=2))
        return

    # ---- experiments: blocked until a baseline exists for this CV file
    vp = out / "validation.json"
    validated = False
    if vp.exists():
        validated = json.load(open(vp, encoding="utf-8")).get("cv_file") == str(a.cv)
    if not validated and not a.allow_unvalidated:
        sys.exit("BLOCKED: run --stage baseline for this cv_output.json first (validation before experiments). "
                 "Override with --allow-unvalidated only for testing.")
    rows = []
    for reps in cfg["abm"]["staff_experiments"]:
        for strat in cfg["abm"]["strategies"]:
            print(f"{label}: reps={reps} strategy={strat} ({n_runs} runs)", flush=True)
            rows.append({"engine": label, "validated_baseline": validated, "demonstration": demo, "reps": reps, "strategy": strat,
                         **summarize(run(strat, reps))})
    write_csv(rows, out / "summary_experiments.csv")
    print("reps strategy      wait_s  abandon  thr/h  queue  wl_sd")
    for r in rows:
        print(f'{r["reps"]:>4} {r["strategy"]:<13}{r["avg_wait_s_mean"]:7.1f}{r["abandon_rate_mean"]:9.3f}'
              f'{r["throughput_per_hr_mean"]:7.1f}{r["avg_queue_len_mean"]:7.2f}{r["workload_sd_mean"]:7.3f}')


if __name__ == "__main__":
    main()
