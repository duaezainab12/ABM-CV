"""Zone logic and customer-flow metrics (pure functions, no video or YOLO needed, so they can be tested).

Follows the project specification (Vision_Report.docx, section IV):
  * zone of a person = foot point (bottom centre of the box); overlap order: counter, queue, entrance
  * a zone change is accepted only after `zone_confirm_frames` frames in a row (removes flicker)
  * a track missing for more than `max_gap_seconds` is closed; a returning ID starts a new anonymous track
  * tracks shorter than `min_track_seconds` are dropped
  * waiting W = t_counter,first - t_queue,first              (Eq. 1)
  * service S = length of the FIRST continuous stay in the counter zone   (Eq. 2)
  * arrival time = entry-line crossing (inbound) if there is one, else first time the track is seen
"""
import numpy as np

ZONE_NAMES = ["entrance", "queue", "counter"]
ZONE_PRIORITY = ["counter", "queue", "entrance"]   # overlap order


def point_in_poly(pt, poly):
    import cv2
    if poly is None or len(poly) < 3:
        return False
    contour = np.array(poly, dtype=np.float32).reshape(-1, 1, 2)
    return cv2.pointPolygonTest(contour, (float(pt[0]), float(pt[1])), False) >= 0


def raw_zone(pt, zones):
    """Zone of a foot point using the overlap order, or None."""
    for z in ZONE_PRIORITY:
        if point_in_poly(pt, zones.get(z)):
            return z
    return None


def side_of_line(pt, a, b):
    return (b[0] - a[0]) * (pt[1] - a[1]) - (b[1] - a[1]) * (pt[0] - a[0])


def confirm_zones(raw, n_confirm):
    """Debounce a list of raw zones: switch only after n_confirm identical raw values in a row."""
    out, cur, cand, cnt = [], None, None, 0
    for z in raw:
        if z == cur:
            cand, cnt = None, 0
        elif z == cand:
            cnt += 1
            if cnt >= n_confirm:
                cur, cand, cnt = z, None, 0
        else:
            cand, cnt = z, 1
            if n_confirm <= 1:
                cur, cand, cnt = z, None, 0
        out.append(cur)
    return out


def split_by_gap(obs_one_id, fps, max_gap_s):
    """Split one ByteTrack ID into segments wherever the time gap exceeds max_gap_s."""
    segs, cur = [], [obs_one_id[0]]
    for a, b in zip(obs_one_id[:-1], obs_one_id[1:]):
        if (b["frame"] - a["frame"]) / fps > max_gap_s:
            segs.append(cur)
            cur = []
        cur.append(b)
    segs.append(cur)
    return segs


def _stats(vals):
    v = np.array([x for x in vals if x is not None and not np.isnan(x)], dtype=float)
    if v.size == 0:
        return None, None
    return float(v.mean()), float(v.std(ddof=1)) if v.size > 1 else 0.0


def compute_metrics(obs, fps, zones, cfg, staff, flip_line=False, duration_s=None, processing_fps=None):
    """obs: list of dicts {frame, track_id, x, y} (foot point per detection per processed frame).
    Returns (tracks, frames, events, summary)."""
    cv = cfg["cv"]
    gap, min_len = cv["max_gap_seconds"], cv["min_track_seconds"]
    n_confirm = int(cv.get("zone_confirm_frames", 5))
    if duration_s is None:
        duration_s = max((o["frame"] for o in obs), default=0) / fps

    by_id = {}
    for o in obs:
        by_id.setdefault(o["track_id"], []).append(o)

    line = zones.get("entry_line") or []
    have_line = len(line) == 2
    tracks, events, frame_acc = [], [], {}
    next_id = 1
    for bid, lst in sorted(by_id.items()):
        lst.sort(key=lambda o: o["frame"])
        for seg in split_by_gap(lst, fps, gap):
            t = np.array([o["frame"] / fps for o in seg])
            if t[-1] - t[0] < min_len:
                continue
            tid, next_id = next_id, next_id + 1
            zr = [raw_zone((o["x"], o["y"]), zones) for o in seg]
            zc = confirm_zones(zr, n_confirm)
            # stays = runs of identical confirmed zone (start time, end time)
            stays, i = [], 0
            while i < len(seg):
                j = i
                while j + 1 < len(seg) and zc[j + 1] == zc[i]:
                    j += 1
                if zc[i] is not None:
                    end = t[j + 1] if j + 1 < len(seg) else t[j]
                    stays.append((zc[i], float(t[i]), float(end)))
                i = j + 1
            info = {"track_id": tid, "byte_id": int(bid), "first_seen_s": float(t[0]),
                    "last_seen_s": float(t[-1]), "time_in_scene_s": float(t[-1] - t[0])}
            for z in ZONE_NAMES:
                zs = [(a, b) for zn, a, b in stays if zn == z]
                info[f"{z}_dwell_s"] = float(sum(b - a for a, b in zs))
                info[f"{z}_first_s"] = float(zs[0][0]) if zs else None
            for zn, a, b in stays:
                events.append({"track_id": tid, "zone": zn, "enter_s": a, "exit_s": b})
            info["zone_sequence"] = ">".join(dict.fromkeys(z for z, _, _ in stays)) if stays else ""
            q, c = info["queue_first_s"], info["counter_first_s"]
            info["wait_s"] = float(c - q) if (q is not None and c is not None and c >= q) else None
            first_counter = [(a, b) for zn, a, b in stays if zn == "counter"]
            info["service_s"] = float(first_counter[0][1] - first_counter[0][0]) if first_counter else None
            info["left_queue_unserved"] = int(q is not None and c is None)
            # entry line crossings
            cross_in = []
            e = x = 0
            if have_line:
                sides = [np.sign(side_of_line((o["x"], o["y"]), line[0], line[1])) for o in seg]
                last_s, last_t = 0, None
                for s_, ti in zip(sides, t):
                    if s_ == 0:
                        continue
                    if last_s != 0 and s_ != last_s:
                        inbound = (s_ > 0) != flip_line
                        if inbound:
                            e += 1
                            cross_in.append(float(ti))
                        else:
                            x += 1
                    last_s = s_
            info["line_entries"], info["line_exits"] = e, x
            info["arrival_s"] = cross_in[0] if cross_in else float(t[0])
            info["arrival_source"] = "line" if cross_in else "first_seen"
            tracks.append(info)
            for o, z_ in zip(seg, zc):
                r = frame_acc.setdefault(o["frame"], {"people": 0, "entrance_n": 0, "queue_len": 0, "counter_len": 0})
                r["people"] += 1
                if z_ == "entrance":
                    r["entrance_n"] += 1
                elif z_ == "queue":
                    r["queue_len"] += 1
                elif z_ == "counter":
                    r["counter_len"] += 1

    frames = [{"frame": f, "t": f / fps, **r} for f, r in sorted(frame_acc.items())]
    n_frames = max(1, int(round(duration_s * fps)))
    mean_q = float(sum(r["queue_len"] for r in frames) / n_frames)

    # customers = people who entered the queue or counter zone (passers-by and staff elsewhere are not counted)
    customers = [tr for tr in tracks if tr["queue_first_s"] is not None or tr["counter_first_s"] is not None]
    arrivals = sorted(tr["arrival_s"] for tr in customers)
    n_min = max(1, int(np.ceil(duration_s / 60.0)))
    per_min = np.zeros(n_min, dtype=int)
    for a in arrivals:
        per_min[min(int(a // 60), n_min - 1)] += 1
    inter = np.diff(arrivals) if len(arrivals) > 1 else np.array([])

    w_m, w_sd = _stats([tr["wait_s"] for tr in tracks])
    s_m, s_sd = _stats([tr["service_s"] for tr in tracks])
    ex_m, ex_sd = _stats([tr["entrance_dwell_s"] or None for tr in tracks])
    sc_m, _ = _stats([tr["time_in_scene_s"] for tr in tracks])
    n_wait = sum(tr["wait_s"] is not None for tr in tracks)
    n_service = sum(tr["service_s"] is not None for tr in tracks)
    vc = cfg.get("validity", {})
    need = {"clip length (s)": (float(duration_s), float(vc.get("min_clip_seconds", 90))),
            "service times measured": (n_service, int(vc.get("min_service_samples", 15))),
            "waiting times measured": (n_wait, int(vc.get("min_wait_samples", 10)))}
    checks = [{"name": k, "value": round(v, 1) if isinstance(v, float) else v, "required": r, "ok": v >= r}
              for k, (v, r) in need.items()]
    reasons = [f"{c['name']}: {c['value']} (need at least {c['required']})" for c in checks if not c["ok"]]
    warnings = []
    if reasons:
        warnings.append("Not enough data to use this clip as a simulation input. " + "; ".join(reasons) + ".")
    if w_m is None:
        warnings.append("No waiting time measured (nobody was seen going from the queue zone to the counter zone).")
    if s_m is None:
        warnings.append("No service time measured (nobody reached the counter zone).")
    out = {
        "duration_s": float(duration_s), "fps": float(fps), "staff": int(staff),
        "processing_fps": processing_fps,
        "n_tracks": len(tracks), "n_customers": len(customers),
        "n_arrivals_by_line": int(sum(tr["arrival_source"] == "line" for tr in tracks)),
        "arrivals_per_min": per_min.tolist(),
        "arrival_rate_per_min": float(len(arrivals) / (duration_s / 60.0)) if duration_s > 0 else 0.0,
        "arrival_rate_sd": float(per_min.std(ddof=1)) if len(per_min) > 1 else None,
        "interarrival_mean_s": float(inter.mean()) if inter.size else None,
        "interarrival_sd_s": float(inter.std(ddof=1)) if inter.size > 1 else None,
        "mean_wait_s": w_m, "sd_wait_s": w_sd, "n_wait_samples": n_wait,
        "mean_service_s": s_m, "sd_service_s": s_sd,
        "n_service_samples": n_service,
        "valid_for_simulation": not reasons, "validity_reasons": reasons, "validity_checks": checks,
        "mean_explore_s": ex_m, "sd_explore_s": ex_sd,
        "mean_time_in_scene_s": sc_m,
        "mean_queue_len": mean_q,
        "max_queue_len": max((r["queue_len"] for r in frames), default=0),
        "left_queue_unserved": int(sum(tr["left_queue_unserved"] for tr in tracks)),
        "mean_dwell_s": {z: _stats([tr[f"{z}_dwell_s"] or None for tr in tracks])[0] for z in ZONE_NAMES},
        "line_entries": int(sum(tr["line_entries"] for tr in tracks)),
        "line_exits": int(sum(tr["line_exits"] for tr in tracks)),
        "warnings": warnings,
    }
    return tracks, frames, events, out
