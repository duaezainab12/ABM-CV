"""Python mirror of abm/vision_model.nlogo (same rules, 1-second ticks). Cross-check / fallback only:
results from this file must be labelled "Python mirror"; the NetLogo model is the project's ABM.

Customers arrive (Poisson), explore, join the queue, wait for a rep (or abandon when waiting exceeds their
patience), are served, then convert or leave. Interest, patience and conversion are SIMULATED.
Strategies:
  fcfs         longest-waiting customer first, FIRST free rep (lowest id)
  availability longest-waiting customer first, free rep with the LOWEST workload (busy seconds)
  priority     customers waiting over the cap first (longest waiting), otherwise highest lead score (100*interest);
               first free rep
Per-tick order (same as NetLogo): arrive, finish service, explore->wait, abandon, assign, record queue/workload.
"""
import numpy as np


def run_once(p, strategy, reps, seed):
    rng = np.random.default_rng(seed)
    T = int(round(p["sim_minutes"] * 60))
    lam = p["arrival_rate_per_min"] / 60.0
    customers = []                       # dicts: arr, explore, pat, need, interest, state, wait_start, end
    free_at = [0] * reps
    busy = [0] * reps
    arrived = joined = abandoned = served = converted = 0
    wait_sum = 0
    qsum = qmax = 0
    for t in range(T):
        for _ in range(rng.poisson(lam)):
            arrived += 1
            customers.append({
                "arr": t, "state": "exploring", "wait_start": None, "end": None,
                "explore": max(p["explore_min_s"], round(rng.normal(p["explore_mean_s"], p["explore_sd_s"]))),
                "pat": max(p["patience_min_s"], rng.normal(p["patience_mean_s"], p["patience_sd_s"])),
                "need": max(p["service_min_s"], round(rng.normal(p["service_mean_s"], p["service_sd_s"]))),
                "int": p["interest_min"] + rng.random() * (p["interest_max"] - p["interest_min"]),
            })
        keep = []
        for c in customers:                                      # finish service
            if c["state"] == "serving" and c["end"] <= t:
                if rng.random() < min(1.0, p["conversion_scale"] * (0.5 + c["int"])):
                    converted += 1
                continue
            keep.append(c)
        customers = keep
        for c in customers:                                      # exploring -> waiting
            if c["state"] == "exploring" and t - c["arr"] >= c["explore"]:
                c["state"], c["wait_start"] = "waiting", t
                joined += 1
        keep = []
        for c in customers:                                      # abandon
            if c["state"] == "waiting" and t - c["wait_start"] > c["pat"]:
                abandoned += 1
            else:
                keep.append(c)
        customers = keep
        while True:                                              # assign
            free = [i for i in range(reps) if free_at[i] <= t]
            queue = [c for c in customers if c["state"] == "waiting"]
            if not free or not queue:
                break
            if strategy == "priority":
                over = [c for c in queue if t - c["wait_start"] > p["priority_wait_cap_s"]]
                if over:
                    c = min(over, key=lambda c: c["wait_start"])
                else:
                    best = max(c["int"] for c in queue)
                    c = min((c for c in queue if c["int"] == best), key=lambda c: c["wait_start"])
                r = free[0]
            elif strategy == "availability":
                c = min(queue, key=lambda c: c["wait_start"])
                r = min(free, key=lambda i: (busy[i], i))
            else:
                c = min(queue, key=lambda c: c["wait_start"])
                r = free[0]
            free_at[r] = t + c["need"]
            served += 1
            wait_sum += t - c["wait_start"]
            c["state"], c["end"] = "serving", t + c["need"]
        q = sum(1 for c in customers if c["state"] == "waiting")
        qsum += q
        qmax = max(qmax, q)
        for i in range(reps):
            if free_at[i] > t:
                busy[i] += 1
    frac = [b / max(1, T) for b in busy]
    return {
        "avg_wait_s": wait_sum / served if served else 0.0,
        "abandon_rate": abandoned / joined if joined else 0.0,
        "throughput_per_hr": served / (T / 3600.0),
        "avg_queue_len": qsum / T,
        "max_queue_len": float(qmax),
        "workload_sd": float(np.std(frac, ddof=1)) if reps > 1 else 0.0,
        "conversion_rate": converted / served if served else 0.0,
        "n_served": float(served), "n_joined": float(joined), "n_abandoned": float(abandoned),
    }
