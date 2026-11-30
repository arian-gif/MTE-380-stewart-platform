"""The basic controller for comparing the methods on moves to the target: tracking error, time and overshoot.

    python basic_controller_compare.py             # real hardware
    python basic_controller_compare.py --dry-run   # camera and GUI, nothing sent to the motors

The same controller, window and default values as basic_controller.py, but it starts with no shape and the
Step method. One trial:
    1. Pick the method on the Method tab (Step, Trajectory, Trajectory + replanning, or Trajectory to centre).
    2. Hold the ball at the start (at least 3 cm from the target), tick "Enable control", wait 12 s or so.
    3. Untick "Enable control".
    4. "Plot errors" shows the trial (optional). "Record trial" adds a row to tuning_runs/method_comparison.csv
       and prints the means of each method so far.
Each trial is scored over its first 10 s (see report/method_comparison.py, which has the definitions):
RMS pointwise error (ball against the method's own reference; for Step that is the target itself, so do not
compare Step with the others on it), RMS cross-track error (from the straight line start -> target, the same for
every method), time to reach the target, maximum overshoot, and the distance from the target at the end.
"""
import argparse
import csv
import os
import statistics as st
import sys
import tkinter as tk

import numpy as np

from basic_controller import CONFIG_PATH, PLOTS_DIR, RUNS_DIR, StewartBallController   # first: sets sys.path

import motor_control   # noqa: E402

sys.path.append(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "report"))
from method_comparison import CENTRE_S, score   # noqa: E402
from metrics import distance_to_path            # noqa: E402

CSV_NAME = "method_comparison.csv"
COLUMNS = ["Run", "Method", "Kp", "Ki", "Kd", "Feedforward", "Move length (cm)", "Pointwise error RMS (cm)",
           "Cross-track error RMS (cm)", "Time to target (s)", "Maximum overshoot (cm)", "Final distance (cm)",
           "Move duration (s)", "Replan interval (s)", "Ball lost"]


class CompareController(StewartBallController):
    def __init__(self, link, config_file=CONFIG_PATH):
        super().__init__(link, config_file)
        self.method = "step"
        self.shape = "none"
        self.planner = self.new_planner()
        self.trial_start = None        # index in the log where the latest trial began
        self.was_enabled = False
        self.recorded_start = None     # the trial already written to the CSV

    def record(self, t, found, position_cm, velocity_cm_s, tilt):
        enabled = self.enabled
        if enabled and not self.was_enabled:
            self.trial_start = len(self.log)       # "Enable control" has just been ticked: a new trial
        self.was_enabled = enabled
        super().record(t, found, position_cm, velocity_cm_s, tilt)

    def trial(self):
        """(rows of the latest trial as {column: text}, None), or (None, why it cannot be used)."""
        if self.trial_start is None:
            return None, "No trial yet: tick 'Enable control' first"
        rows = []
        for values in self.log[self.trial_start:]:
            row = dict(zip(self.COLUMNS, values))
            if not row["enabled"]:
                break
            rows.append({name: str(value) for name, value in row.items()})
        if not rows:
            return None, "The trial has no data yet"
        if len({(r["method"], r["shape"], r["setpoint_x_cm"], r["setpoint_y_cm"]) for r in rows}) > 1:
            return None, "Method, shape or target changed during the trial: run it again"
        if rows[0]["shape"] != "none":
            return None, "Choose the shape 'none' for a move to the target"
        return rows, None

    def create_gui(self):
        super().create_gui()
        self.root.title("Stewart Platform PID Controller - method comparison")
        names = {"Record run (overshoot)": "Record trial", "Plot distance": "Plot errors"}
        widgets = [self.root]
        while widgets:
            widget = widgets.pop()
            widgets.extend(widget.winfo_children())
            if "text" in widget.keys() and str(widget.cget("text")) in names:
                widget.config(text=names[str(widget.cget("text"))])

    # The two buttons of the basic window call these two methods
    def record_overshoot(self):
        """Score the latest trial and add it to the comparison CSV."""
        rows, problem = self.trial()
        result = None if problem else score(rows)
        if problem is None and result is None:
            problem = f"Too short: start at least 3 cm away and wait over {CENTRE_S:g} s before unticking"
        if problem is None and self.recorded_start == self.trial_start:
            problem = "This trial is already recorded"
        if problem:
            self.record_label.config(text=problem, wraplength=300)
            return
        os.makedirs(RUNS_DIR, exist_ok=True)
        path = os.path.join(RUNS_DIR, CSV_NAME)
        old = []
        if os.path.exists(path):
            with open(path, newline="") as f:
                old = list(csv.DictReader(f))
        first = rows[0]
        target = np.array([float(first["setpoint_x_cm"]), float(first["setpoint_y_cm"])])
        start = next(np.array([float(r["x_cm"]), float(r["y_cm"])]) for r in rows if r["found"] == "1")
        text = lambda v: "" if v == "" else f"{v:.2f}"
        label = self.METHOD_LABELS[first["method"]]
        new = {"Run": len(old) + 1, "Method": label, "Kp": f"{result['kp']:g}", "Ki": f"{result['ki']:g}",
               "Kd": f"{result['kd']:g}", "Feedforward": f"{result['feedforward']:g}",
               "Move length (cm)": f"{np.linalg.norm(target - start):.1f}",
               "Pointwise error RMS (cm)": text(result["pointwise_rms_cm"]),
               "Cross-track error RMS (cm)": text(result["cross_track_rms_cm"]),
               "Time to target (s)": text(result["time_to_target_s"]),
               "Maximum overshoot (cm)": text(result["max_overshoot_cm"]),
               "Final distance (cm)": text(result["final_distance_rms_cm"]),
               "Move duration (s)": f"{float(first['duration_s']):.3g}",
               "Replan interval (s)": f"{float(first['replan_interval_s']):.3g}", "Ball lost": result["ball_lost"]}
        with open(path, "a", newline="") as f:
            writer = csv.DictWriter(f, COLUMNS)
            if not old:
                writer.writeheader()
            writer.writerow(new)
        self.recorded_start = self.trial_start
        self.record_label.config(text=f"Recorded run {new['Run']}: cross {new['Cross-track error RMS (cm)']} cm")
        self.print_means(old + [{k: str(v) for k, v in new.items()}])
        print(f"[COMPARE] Saved to {path}")

    @staticmethod
    def print_means(rows):
        keys = COLUMNS[7:12]
        print(f"[COMPARE] {'method':<34} n  pointwise  cross  time(s)  overshoot  final")
        for method in dict.fromkeys(r["Method"] for r in rows):
            group = [r for r in rows if r["Method"] == method]
            means = []
            for key in keys:
                values = [float(r[key]) for r in group if r[key] != ""]
                means.append(f"{st.mean(values):.2f}" if values else "-")
            print(f"[COMPARE] {method:<34} {len(group)}  " + "  ".join(f"{m:>7}" for m in means))

    def plot_move(self):
        """Show (and save) the latest trial: the errors against time and the ball's path."""
        rows, problem = self.trial()
        seen = [r for r in rows or [] if r["found"] == "1"]
        if problem or len(seen) < 10:
            self.record_label.config(text=problem or "Nothing to plot yet", wraplength=300)
            return
        import matplotlib.pyplot as plt   # imported here so the controller starts without it

        col = lambda name: np.array([float(r[name]) for r in seen])
        t = col("time_s") - float(seen[0]["time_s"])
        ball = np.column_stack([col("x_cm"), col("y_cm")])
        reference = np.column_stack([col("reference_x_cm"), col("reference_y_cm")])
        target = np.array([float(seen[0]["setpoint_x_cm"]), float(seen[0]["setpoint_y_cm"])])
        line = np.array([ball[0], target])
        pointwise = np.linalg.norm(ball - reference, axis=1)
        cross = distance_to_path(ball, line)

        fig, (errors, path) = plt.subplots(1, 2, figsize=(11, 4.5), gridspec_kw={"width_ratios": [1.6, 1]})
        errors.plot(t, pointwise, label="pointwise (ball vs reference)")
        errors.plot(t, cross, label="cross-track (ball vs straight line)")
        errors.plot(t, np.linalg.norm(ball - target, axis=1), "--", color="gray", label="distance from target")
        errors.axvline(CENTRE_S, color="k", linestyle=":", linewidth=1, label=f"scored up to {CENTRE_S:g} s")
        errors.set_xlabel("time (s)")
        errors.set_ylabel("cm")
        errors.legend(fontsize=8)
        errors.grid(True, alpha=0.3)
        path.plot(line[:, 0], line[:, 1], "k--", label="straight line")
        path.plot(reference[:, 0], reference[:, 1], ":", linewidth=2, label="reference")
        path.plot(ball[:, 0], ball[:, 1], label="ball")
        path.plot(*target, "x", color="red", markersize=10, label="target")
        path.set_aspect("equal", adjustable="datalim")
        path.set_xlabel("x (cm)")
        path.set_ylabel("y (cm)")
        path.legend(fontsize=8)
        path.grid(True, alpha=0.3)
        method = seen[0]["method"]
        fig.suptitle(f"{self.METHOD_LABELS[method]}: Kp={float(seen[0]['kp']):.2f} Ki={float(seen[0]['ki']):.2f} "
                     f"Kd={float(seen[0]['kd']):.2f}, feedforward {float(seen[0]['feedforward']):.2f}", fontsize=10)
        fig.tight_layout()
        os.makedirs(PLOTS_DIR, exist_ok=True)
        png = os.path.join(PLOTS_DIR, f"{self.run_id}_compare_{method}_{int(float(seen[0]['time_s']))}s.png")
        fig.savefig(png, dpi=120)
        print(f"[COMPARE] Saved {png}")
        plt.show()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", default=motor_control.COM_PORT)
    ap.add_argument("--dry-run", action="store_true", help="run the camera and GUI without sending to the motors")
    args = ap.parse_args()
    if not os.path.exists(CONFIG_PATH):
        sys.exit(f"{CONFIG_PATH} not found. Run simple_cal.py first.")
    link = motor_control.MotorLink(args.port, args.dry_run)
    try:
        controller = CompareController(link)
    except RuntimeError as error:
        sys.exit(str(error))
    controller.run()


if __name__ == "__main__":
    main()
