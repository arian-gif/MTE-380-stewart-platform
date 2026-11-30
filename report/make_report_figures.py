"""Figures and tables for the Results section of the report.

    python report/make_report_figures.py

Real-platform data only: the tracking-error spreadsheet (Downloads/MTE 380 Calibrating Trajectory.xlsx),
ball_tracking/tuning_runs/overshoot_results.csv and two run logs in ball_tracking/tuning_runs/csv/.
Figures go to report/figures/, the tables are printed.
"""
import csv
import os
import re
import statistics as st
import sys
import xml.etree.ElementTree as ET
import zipfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT = os.path.join(HERE, "figures")
SHEET = os.path.join(os.path.dirname(ROOT), "MTE 380 Calibrating Trajectory.xlsx")
OVERSHOOT = os.path.join(ROOT, "ball_tracking", "tuning_runs", "overshoot_results.csv")
sys.path.insert(0, os.path.join(ROOT, "ball_tracking"))
LOGS = os.path.join(ROOT, "ball_tracking", "tuning_runs", "csv")
CIRCLE_LOG = "run_20261125_115805.csv"     # circle at the final tracking gains
CENTRE_LOG = "run_20261125_123017.csv"     # moves to the centre at the final overshoot gains
from metrics import distance_to_path, tracking_errors   # noqa: E402
from trajectory import shape_outline                      # noqa: E402

BLUE, ORANGE = "#2a78d6", "#eb6834"
plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": 0.25, "axes.spines.top": False,
                     "axes.spines.right": False, "legend.frameon": False, "savefig.dpi": 200})


def save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, name))
    plt.close(fig)
    print("saved", name)


def read_sheet(path):
    """Rows of the first worksheet of an .xlsx as dicts (standard library only)."""
    ns = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    with zipfile.ZipFile(path) as z:
        strings = ["".join(t.text or "" for t in si.iter("{%s}t" % ns["m"]))
                   for si in ET.fromstring(z.read("xl/sharedStrings.xml")).findall("m:si", ns)]
        sheet = ET.fromstring(z.read("xl/worksheets/sheet1.xml"))
    table = []
    for row in sheet.iter("{%s}row" % ns["m"]):
        cells = {}
        for c in row.findall("m:c", ns):
            v = c.find("m:v", ns)
            if v is not None:
                column = re.sub(r"\d", "", c.get("r"))
                cells[column] = strings[int(v.text)] if c.get("t") == "s" else float(v.text)
        table.append(cells)
    names = table[0]
    return [{names[k]: v for k, v in r.items() if k in names} for r in table[1:] if len(r) >= len(names) - 1]


# ------------------------------------------------------------------ 5.1 trajectory (real platform logs)
def segments(log, method, shape):
    """Stretches of a run log where control was on with this method and shape, as lists of rows (ball seen only)."""
    with open(os.path.join(LOGS, log), newline="") as f:
        rows = list(csv.DictReader(f))
    out, current = [], []
    for r in rows + [{"enabled": "0"}]:
        if r["enabled"] == "1" and r["method"] == method and r["shape"] == shape:
            if r["found"] == "1" and r["reference_x_cm"]:
                current.append(r)
        else:
            if len(current) > 60:
                out.append(current)
            current = []
    return out


def column(rows, name):
    return np.array([float(r[name]) for r in rows])


def circle_figure():
    rows = max(segments(CIRCLE_LOG, "trajectory", "circle"), key=len)
    t = column(rows, "time_s") - float(rows[0]["time_s"])
    ball = np.column_stack([column(rows, "x_cm"), column(rows, "y_cm")])
    ref = np.column_stack([column(rows, "reference_x_cm"), column(rows, "reference_y_cm")])
    centre = np.array([float(rows[-1]["setpoint_x_cm"]), float(rows[-1]["setpoint_y_cm"])])
    path = centre + shape_outline("circle", float(rows[0]["size_cm"]), points=400)
    late = t >= 8.0
    pointwise = np.linalg.norm(ball - ref, axis=1)
    cross = distance_to_path(ball, path)
    m = tracking_errors(t, ball[:, 0], ball[:, 1], ref[:, 0], ref[:, 1], path, 8.0)
    radius = np.linalg.norm(ball[late] - centre, axis=1)
    offset = ball[late].mean(axis=0) - centre
    gains = {k: float(rows[0][k]) for k in ("kp", "ki", "kd", "feedforward")}
    print(f"\nREAL circle run {CIRCLE_LOG} {gains}: {t[-1]:.0f} s, {(t[-1] - 8) / float(rows[0]['lap_time_s']):.1f} scored laps")
    print({k: round(v, 2) for k, v in m.items()}, "mean radius %.2f, mean offset (%.2f, %.2f)" % (radius.mean(), *offset))
    fig, (xy, err) = plt.subplots(1, 2, figsize=(7.5, 3.4), gridspec_kw={"width_ratios": [1, 1.35]})
    xy.plot(path[:, 0], path[:, 1], color="#555555", linestyle="--", linewidth=1.5, label="planned")
    xy.plot(ball[late, 0], ball[late, 1], color=BLUE, linewidth=1.0, label="ball")
    xy.set_aspect("equal")
    xy.set_xlabel("x (cm)")
    xy.set_ylabel("y (cm)")
    xy.set_ylim(-10.5, 13)
    xy.legend(loc="upper center", ncol=2)
    xy.set_title("(a) Path")
    err.axvspan(0, 8, color="#999999", alpha=0.2, label="not scored")
    err.plot(t, pointwise, color=ORANGE, linewidth=1.2, label=f"pointwise (RMS {m['pointwise_rms_cm']:.2f} cm)")
    err.plot(t, cross, color=BLUE, linewidth=1.2, label=f"cross-track (RMS {m['cross_track_rms_cm']:.2f} cm)")
    err.set_ylim(0, min(12, pointwise.max() * 1.35))
    err.set_xlabel("time (s)")
    err.set_ylabel("error (cm)")
    err.legend(loc="upper right", fontsize=8)
    err.set_title("(b) Error against time")
    save(fig, "fig_circle_run.png")


def centre_figure():
    trials = []
    for rows in segments(CENTRE_LOG, "center", "none"):
        t = column(rows, "time_s") - float(rows[0]["time_s"])
        ball = np.column_stack([column(rows, "x_cm"), column(rows, "y_cm")])
        target = np.array([float(rows[0]["setpoint_x_cm"]), float(rows[0]["setpoint_y_cm"])])
        move = target - ball[0]
        length = np.linalg.norm(move)
        if length < 3:
            continue
        past = (ball - target) @ move / length
        distance = np.linalg.norm(ball - target, axis=1)
        arrived = np.where((past >= 0) | (distance <= 0.5))[0]
        if not len(arrived):
            continue
        gains = tuple(float(rows[0][k]) for k in ("kp", "ki", "kd", "feedforward"))
        trials.append((t, distance, past, arrived[0], length, max(0.0, past[arrived[0]:].max()), gains))
    print(f"\nREAL centre moves in {CENTRE_LOG}:\n# | gains (Kp, Ki, Kd, FF) | start (cm) | reached (s) | overshoot (cm) | length (s)")
    for i, (t, d, past, k, length, over, gains) in enumerate(trials, 1):
        print(f"{i} | {gains} | {length:.1f} | {t[k]:.2f} | {over:.2f} | {t[-1]:.1f}")
    t, distance, past, k, length, over, gains = max(trials, key=lambda tr: (tr[0][-1] >= 6, -abs(tr[5] - np.median([x[5] for x in trials]))))
    peak = k + int(np.argmax(past[k:]))
    fig, ax = plt.subplots(figsize=(7, 3.4))
    ax.axvspan(0, t[k], color="#999999", alpha=0.2, label="travelling to the target (not counted)")
    ax.plot(t, distance, color=BLUE, linewidth=2, label="distance from centre")
    ax.axvline(t[peak], color=ORANGE, linestyle=":", linewidth=2, label=f"maximum overshoot {over:.2f} cm")
    ax.set_xlabel("time (s)")
    ax.set_ylabel("distance from centre (cm)")
    ax.set_ylim(bottom=0)
    ax.legend(loc="upper right")
    save(fig, "fig_centre_move.png")


def lap_time_table(rows, pointwise, cross):
    print("\nREAL lap-time comparison (Kp .4, Ki .05, Kd .35, FF 1)\nlap (s) | speed (cm/s) | pointwise | cross")
    for r in rows:
        if r["Kp"] == 0.4 and r["Feedforward"] == 1:
            lap = r["Lap time"]
            print(f"{lap:g} | {2 * np.pi * 8 / lap:.1f} | {r[pointwise]:.2f} | {r[cross]:.2f}")


# ------------------------------------------------------------------ 5.2 tracking error (real platform)
def error_figures():
    rows = read_sheet(SHEET)
    pointwise = next(k for k in rows[0] if k.startswith("Pointwise"))
    cross = next(k for k in rows[0] if k.startswith("Cross"))
    rows = [r for r in rows if pointwise in r and cross in r]
    print(f"\nREAL tracking error: {len(rows)} runs in the spreadsheet")

    def pick(**fixed):
        names = {"kp": "Kp", "ki": "Ki", "kd": "Kd", "ff": "Feedforward", "lap": "Lap time"}
        return [r for r in rows if all(abs(r[names[k]] - v) < 1e-6 for k, v in fixed.items())]

    sweeps = [("(a) Kp", "Kp", pick(ki=.05, kd=.35, ff=1, lap=10), "Ki 0.05, Kd 0.35, FF 1"),
              ("(b) Kd", "Kd", pick(kp=.65, ki=.05, ff=1, lap=10), "Kp 0.65, Ki 0.05, FF 1"),
              ("(c) Feedforward", "Feedforward", pick(kp=.65, ki=.05, kd=.45, lap=10), "Kp 0.65, Ki 0.05, Kd 0.45"),
              ("(d) Ki", "Ki", pick(kp=.65, kd=.45, ff=.25, lap=10), "Kp 0.65, Kd 0.45, FF 0.25")]
    fig, axes = plt.subplots(2, 2, figsize=(7.5, 5.6), sharey=True)
    for ax, (title, name, data, fixed) in zip(axes.flat, sweeps):
        values = sorted({r[name] for r in data})
        print(f"\n{title}  [{fixed}]\nvalue | n | pointwise mean | cross mean | cross runs")
        for key, label, color, marker in ((pointwise, "pointwise", ORANGE, "s"), (cross, "cross-track", BLUE, "o")):
            means = [st.mean(r[key] for r in data if r[name] == v) for v in values]
            ax.plot(values, means, color=color, linewidth=2, label=f"{label} (mean)")
            ax.scatter([r[name] for r in data], [r[key] for r in data], color=color, marker=marker, s=18)
        for v in values:
            group = [r for r in data if r[name] == v]
            print(f"{v:g} | {len(group)} | {st.mean(r[pointwise] for r in group):.2f} | "
                  f"{st.mean(r[cross] for r in group):.2f} | {[r[cross] for r in group]}")
        ax.set_title(f"{title}\n{fixed}", fontsize=9)
        ax.set_xlabel(name)
    for ax in axes[:, 0]:
        ax.set_ylabel("RMS error (cm)")
    axes[0, 0].legend()
    save(fig, "fig_error_tuning.png")
    lap_time_table(rows, pointwise, cross)
    best = min(rows, key=lambda r: r[cross])
    print("\nbest run:", best)


# ------------------------------------------------------------------ 5.3 maximum overshoot (real platform)
def overshoot_figure():
    with open(OVERSHOOT, newline="") as f:
        rows = [{k: (v if k in ("Method", "Path") else float(v)) for k, v in r.items()} for r in csv.DictReader(f)]
    print(f"\nREAL overshoot: {len(rows)} runs")
    base = {"Kp": .65, "Ki": .75, "Kd": .5, "Feedforward": .25, "Slow distance": 4, "Cruise speed": 8}
    sweeps = [("(a) Kp", "Kp", {"Ki": .5}), ("(b) Ki", "Ki", {}), ("(c) Kd", "Kd", {}),
              ("(d) Feedforward", "Feedforward", {}), ("(e) Slow distance (cm)", "Slow distance", {})]
    fig, axes = plt.subplots(2, 3, figsize=(8, 5.2), sharey=True)
    for ax, (title, name, change) in zip(axes.flat, sweeps):
        fixed = {**base, **change}
        data = [r for r in rows if all(abs(r[k] - v) < 1e-6 for k, v in fixed.items() if k != name)]
        values = sorted({r[name] for r in data})
        groups = [[r["Maximum Overshoot"] for r in data if r[name] == v] for v in values]
        ax.scatter([r[name] for r in data], [r["Maximum Overshoot"] for r in data], color=BLUE, s=16, alpha=0.55,
                   label="single run")
        ax.plot(values, [st.mean(g) for g in groups], color=ORANGE, marker="D", linewidth=2, label="mean")
        ax.set_title(title + (" (at Ki 0.5)" if change else ""))
        print(f"\n{title}  fixed {({k: v for k, v in fixed.items() if k != name})}\nvalue | n | mean | min | max")
        for v, g in zip(values, groups):
            print(f"{v:g} | {len(g)} | {st.mean(g):.2f} | {min(g):.2f} | {max(g):.2f}")
    spare = axes.flat[5]
    spare.axis("off")
    spare.legend(*axes.flat[0].get_legend_handles_labels(), loc="center")
    for ax in axes[:, 0]:
        ax.set_ylabel("maximum overshoot (cm)")
    save(fig, "fig_overshoot_tuning.png")


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    circle_figure()
    centre_figure()
    error_figures()
    overshoot_figure()
