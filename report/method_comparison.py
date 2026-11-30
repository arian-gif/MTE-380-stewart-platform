"""Compare the methods on real runs: every path run and every move to the centre found in the run logs.

    python report/method_comparison.py                      # logs recorded today
    python report/method_comparison.py --since 20261125     # logs from that date on

Record runs with basic_controller.py as usual: pick a method and shape, tick "Enable control", wait, untick it.
Change method or shape (with control off) and tick it again: one launch can hold many runs. Each stretch with
control on is one run; nothing needs to be pressed. Close the window at the end so the log is saved.

Paths: the first 8 s (going to the path) are not scored; RMS pointwise and cross-track error over the rest.
Moves to the centre (shape none, start at least 3 cm away): scored over the first 10 s, so runs of different
length compare fairly. Cross-track is measured from the straight line start -> target, the same for every method.
Pointwise error compares the ball with each method's OWN reference (for Step that is the next target itself),
so use cross-track, time and overshoot to compare methods.

Writes report/method_runs.csv (one row per run) and prints the means per path and method.
"""
import argparse
import csv
import glob
import os
import statistics as st
import sys
from datetime import date

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
LOGS = os.path.join(ROOT, "ball_tracking", "tuning_runs", "csv")
sys.path.insert(0, os.path.join(ROOT, "ball_tracking"))
from metrics import distance_to_path, tracking_errors   # noqa: E402
from trajectory import shape_outline                    # noqa: E402

SKIP_S, MIN_PATH_S, CENTRE_S, MIN_MOVE_CM = 8.0, 18.0, 10.0, 3.0
SETTINGS = ["method", "shape", "size_cm", "lap_time_s", "duration_s", "kp", "ki", "kd", "feedforward",
            "setpoint_x_cm", "setpoint_y_cm"]
COLUMNS = ["log", "run", "path", "method", "kp", "ki", "kd", "feedforward", "scored_s", "pointwise_rms_cm",
           "cross_track_rms_cm", "time_to_target_s", "max_overshoot_cm", "final_distance_rms_cm", "ball_lost"]


def runs_in(path):
    """Stretches of a log with control on and unchanged settings (lists of rows)."""
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    current, key = [], None
    for r in rows:
        k = tuple(r.get(s) for s in SETTINGS) if r.get("enabled") == "1" and "shape" in r else None
        if k != key:
            if current:
                yield current
            current, key = [], k
        if k is not None:
            current.append(r)
    if current:
        yield current


def score(rows):
    """Measures of one run, or None if it is too short to count."""
    seen = [r for r in rows if r["found"] == "1" and r["reference_x_cm"] and r["x_cm"]]
    if len(seen) < 60:
        return None
    col = lambda name: np.array([float(r[name]) for r in seen])
    t = col("time_s") - float(seen[0]["time_s"])
    ball = np.column_stack([col("x_cm"), col("y_cm")])
    ref = np.column_stack([col("reference_x_cm"), col("reference_y_cm")])
    first = seen[0]
    target = np.array([float(first["setpoint_x_cm"]), float(first["setpoint_y_cm"])])
    shape = first["shape"]
    out = {"path": "to centre" if shape == "none" else shape, "method": first["method"],
           **{k: float(first[k]) for k in ("kp", "ki", "kd", "feedforward")},
           "ball_lost": int(np.any(np.diff(t) > 0.3)), "time_to_target_s": "", "max_overshoot_cm": "",
           "final_distance_rms_cm": ""}
    if shape != "none":
        if t[-1] < MIN_PATH_S:
            return None
        path = target + shape_outline(shape, float(first["size_cm"]), points=400)
        m = tracking_errors(t, ball[:, 0], ball[:, 1], ref[:, 0], ref[:, 1], path, SKIP_S)
        out["scored_s"] = t[-1] - SKIP_S
    else:
        move = target - ball[0]
        length = np.linalg.norm(move)
        if length < MIN_MOVE_CM or t[-1] < CENTRE_S - 0.5:
            return None
        w = t <= CENTRE_S
        t, ball, ref = t[w], ball[w], ref[w]
        m = tracking_errors(t, ball[:, 0], ball[:, 1], ref[:, 0], ref[:, 1], np.array([ball[0], target]), 0.0)
        past = (ball - target) @ move / length
        distance = np.linalg.norm(ball - target, axis=1)
        arrived = np.where((past >= 0) | (distance <= 0.5))[0]
        if len(arrived):
            out["time_to_target_s"] = float(t[arrived[0]])
            out["max_overshoot_cm"] = float(max(0.0, past[arrived[0]:].max()))
        out["final_distance_rms_cm"] = float(np.sqrt(np.mean(distance[t >= t[-1] - 3] ** 2)))
        out["scored_s"] = float(t[-1])
    out["pointwise_rms_cm"] = m["pointwise_rms_cm"]
    out["cross_track_rms_cm"] = m["cross_track_rms_cm"]
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--since", default=f"{date.today():%Y%m%d}", help="first log date, YYYYMMDD (default: today)")
    ap.add_argument("--out", default=os.path.join(HERE, "method_runs.csv"))
    args = ap.parse_args()
    files = [f for f in sorted(glob.glob(os.path.join(LOGS, "*_2*.csv")))
             if os.path.basename(f).split("_")[1] >= args.since]
    results = []
    for f in files:
        for n, rows in enumerate(runs_in(f), 1):
            s = score(rows)
            if s:
                results.append({"log": os.path.basename(f), "run": n, **s})
    if not results:
        sys.exit(f"No scorable runs in logs from {args.since} on (paths need {MIN_PATH_S:g} s, "
                 f"centre moves {CENTRE_S:g} s from at least {MIN_MOVE_CM:g} cm).")
    with open(args.out, "w", newline="") as f:
        writer = csv.DictWriter(f, COLUMNS)
        writer.writeheader()
        for r in results:
            writer.writerow({k: f"{v:.3f}" if isinstance(v, float) else v for k, v in r.items()})

    def mean(group, key):
        values = [r[key] for r in group if r[key] != ""]
        return f"{st.mean(values):.2f}" if values else "-"

    print(f"{'path':<10} {'method':<11} {'gains Kp/Ki/Kd/FF':<20} {'n':>2} {'point':>6} {'cross':>6} {'reach s':>8} "
          f"{'oversh':>6} {'final':>6} lost")
    keys = sorted({(r["path"], r["method"], r["kp"], r["ki"], r["kd"], r["feedforward"]) for r in results})
    for key in keys:
        g = [r for r in results if (r["path"], r["method"], r["kp"], r["ki"], r["kd"], r["feedforward"]) == key]
        gains = "/".join(f"{v:g}" for v in key[2:])
        print(f"{key[0]:<10} {key[1]:<11} {gains:<20} {len(g):>2} {mean(g, 'pointwise_rms_cm'):>6} "
              f"{mean(g, 'cross_track_rms_cm'):>6} {mean(g, 'time_to_target_s'):>8} {mean(g, 'max_overshoot_cm'):>6} "
              f"{mean(g, 'final_distance_rms_cm'):>6} {sum(r['ball_lost'] for r in g)}")
    print(f"\n{len(results)} runs written to {args.out}")


if __name__ == "__main__":
    main()
