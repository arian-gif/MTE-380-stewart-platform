"""A session of runs on the real platform: Start run, End run, change parameters, next run.

    python run_session.py                  # 20 runs (the default), real hardware
    python run_session.py --runs 10 --dry-run

This is the normal controller window (basic_controller.py) with a run panel added:

  * "Start run"  turns control on and starts a fresh log for run n of N.
  * "End run"    turns control off, levels the plate, scores the run and writes one row to
                 run_results/results.csv: the settings used and the four tracking errors
                 (pointwise and cross-track, RMS and max). Then the CSV is committed to the git branch
                 "run-results" (see below). The raw log of the run is saved to tuning_runs/csv/ as usual.
  * Between runs change any slider (gains, method, shape, ...), then press Start run again.
  * After the last run the panel says the session is complete. Close the window to exit.

A run with no usable data (control on for under about a third of a second, or the ball never seen) is not
counted: the panel says so and you start it again.

The branch: the CSV is committed to "run-results" using git plumbing only, so your checked-out branch, your
working files and the index are not touched, and nothing is pushed. The branch starts from the commit you are on
when the first run ends, so a pull request from it is possible later. Push and open the PR yourself.
"""
import argparse
import csv
import os
import subprocess
import sys
import time
import tkinter as tk
from datetime import datetime
from tkinter import ttk

import numpy as np

from basic_controller import CONFIG_PATH, StewartBallController   # first: it adds the parent folder to sys.path

import motor_control   # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(REPO, "run_results")
RESULTS_CSV = os.path.join(RESULTS_DIR, "results.csv")
RESULTS_IN_REPO = "run_results/results.csv"      # where the file lives on the branch
DEFAULT_BRANCH = "run-results"

COLUMNS = ["session", "run", "finished_at", "method", "shape", "size_cm", "lap_time_s", "duration_s",
           "replan_interval_s", "cruise_speed_cm_s", "slow_distance_cm", "replan_error_cm", "feedforward",
           "kp", "ki", "kd", "setpoint_x_cm", "setpoint_y_cm", "control_seconds", "ball_seen_fraction",
           "settings_changed_during_run", "scored_after_s", "pointwise_rms_cm", "pointwise_max_cm",
           "cross_track_rms_cm", "cross_track_max_cm"]
# Settings that are logged on every row of the raw log; if one takes two values in a run, the run is flagged.
WATCHED = ["kp", "ki", "kd", "method", "feedforward", "duration_s", "replan_interval_s", "shape", "size_cm",
           "lap_time_s", "cruise_speed_cm_s", "slow_distance_cm", "replan_error_cm", "setpoint_x_cm", "setpoint_y_cm"]


# ---------------------------------------------------------------------------------------------- git
def git(*args, env=None, check=True):
    """Run a git command in the repository and return its output (stripped)."""
    result = subprocess.run(["git", *args], cwd=REPO, capture_output=True, text=True, env=env)
    if check and result.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)}: {result.stderr.strip()}")
    return result.stdout.strip()


def commit_to_branch(branch, file_path, path_in_repo, message):
    """Commit file_path as path_in_repo on `branch` without touching the current branch, index or working tree.

    The branch is created from HEAD the first time. Returns the commit id, or None if nothing changed.
    """
    git_dir = git("rev-parse", "--absolute-git-dir")
    temp_index = os.path.join(git_dir, "run_results.index")
    env = {**os.environ, "GIT_INDEX_FILE": temp_index}
    try:
        parent = git("rev-parse", "--verify", "-q", f"refs/heads/{branch}", check=False) or git("rev-parse", "HEAD")
        git("read-tree", parent, env=env)
        blob = git("hash-object", "-w", file_path)
        git("update-index", "--add", "--cacheinfo", f"100644,{blob},{path_in_repo}", env=env)
        tree = git("write-tree", env=env)
        if tree == git("rev-parse", f"{parent}^{{tree}}"):
            return None
        commit = git("commit-tree", tree, "-p", parent, "-m", message)
        git("update-ref", f"refs/heads/{branch}", commit)
        return commit
    finally:
        if os.path.exists(temp_index):
            os.remove(temp_index)


# ---------------------------------------------------------------------------------------------- controller
class SessionController(StewartBallController):
    def __init__(self, link, runs, branch, commit, config_file=CONFIG_PATH):
        super().__init__(link, config_file)
        self.total_runs = runs
        self.branch = branch
        self.commit = commit
        self.session = f"session_{datetime.now():%Y%m%d_%H%M%S}"
        self.completed = 0           # runs scored and saved
        self.run_active = False
        self.run_started = None

    # ---- GUI
    def create_gui(self):
        super().create_gui()
        self.root.geometry("560x720")
        panel = ttk.LabelFrame(self.root, text=f"Session: {self.total_runs} runs")
        panel.pack(fill=tk.X, padx=10, pady=4)
        row = ttk.Frame(panel)
        row.pack(pady=4)
        self.run_label = ttk.Label(row, text="", font=("Arial", 12, "bold"), width=22)
        self.run_label.pack(side=tk.LEFT, padx=4)
        self.start_button = ttk.Button(row, text="Start run", command=self.start_run)
        self.start_button.pack(side=tk.LEFT, padx=4)
        self.end_button = ttk.Button(row, text="End run", command=self.end_run, state=tk.DISABLED)
        self.end_button.pack(side=tk.LEFT, padx=4)
        self.result_label = ttk.Label(panel, text="Set the parameters, then press Start run.", wraplength=520,
                                      justify="left", font=("Arial", 10))
        self.result_label.pack(padx=6, pady=(0, 4), anchor="w")
        self.refresh_run_label()

    def update_gui(self):
        super().update_gui()
        if self.run_active:
            self.refresh_run_label()

    def refresh_run_label(self):
        if self.completed >= self.total_runs:
            self.run_label.config(text=f"Done: {self.completed}/{self.total_runs}")
        elif self.run_active:
            self.run_label.config(text=f"Run {self.completed + 1}/{self.total_runs}: {time.time() - self.run_started:.0f} s")
        else:
            self.run_label.config(text=f"Next: run {self.completed + 1}/{self.total_runs}")

    # ---- the run buttons
    def start_run(self):
        if self.run_active or self.completed >= self.total_runs:
            return
        self.run_id = f"{self.session}_run{self.completed + 1:02d}"
        for pid in self.pid:
            pid.reset()
        self.planner.reset()                  # the move starts from wherever the ball is now
        self.log = []                         # this run only
        self.run_started = time.time()
        self.start_time = self.run_started    # the run's time starts at 0
        self.run_active = True
        self.enable_var.set(True)
        self.enabled = True
        self.start_button.config(state=tk.DISABLED)
        self.end_button.config(state=tk.NORMAL)
        self.result_label.config(text="Running... press End run to stop and score it.")

    def end_run(self):
        if not self.run_active:
            return
        self.run_active = False
        self.enable_var.set(False)
        self.enabled = False
        self.level()
        time.sleep(0.15)                      # let the control thread finish its last cycle before the log is read
        self.end_button.config(state=tk.DISABLED)

        report = self.tracking_report()
        if report is None:
            self.result_label.config(text="Not counted: the ball was not under control long enough. "
                                          "Press Start run to try again.")
            self.start_button.config(state=tk.NORMAL)
            self.log = []
            self.refresh_run_label()
            return

        row = self.result_row(report)
        StewartBallController.save_run(self)  # the raw log, tuning_runs/csv/<run id>.csv
        self.append_result(row)
        self.completed += 1
        self.log = []

        rms = report["rms"]
        text = (f"Run {row['run']}: pointwise RMS {rms['pointwise_rms_cm']:.2f} cm, "
                f"cross-track RMS {rms['cross_track_rms_cm']:.2f} cm.")
        if row["settings_changed_during_run"]:
            text += " (A setting was changed during this run.)"
        text += self.commit_results(row["run"])
        if self.completed >= self.total_runs:
            text += f"\nSession complete: {self.total_runs} runs. Close the window to exit."
        else:
            text += "\nChange the parameters if you like, then press Start run."
            self.start_button.config(state=tk.NORMAL)
        self.result_label.config(text=text)
        print(f"[SESSION] {text}")
        self.refresh_run_label()

    # ---- results
    def result_row(self, report):
        found = self.column("found")
        enabled = self.column("enabled") == 1
        changed = False
        for name in WATCHED:
            values = [r[self.COLUMNS.index(name)] for r, e in zip(self.log, enabled) if e]
            if len(set(values)) > 1:
                changed = True
        rms = report["rms"]
        return {
            "session": self.session, "run": self.completed + 1, "finished_at": f"{datetime.now():%Y-%m-%d %H:%M:%S}",
            "method": self.method, "shape": self.shape, "size_cm": self.size, "lap_time_s": self.lap_time,
            "duration_s": self.duration, "replan_interval_s": self.replan_interval,
            "cruise_speed_cm_s": self.cruise_speed, "slow_distance_cm": self.slow_distance,
            "replan_error_cm": self.replan_error, "feedforward": self.feedforward,
            "kp": self.Kp, "ki": self.Ki, "kd": self.Kd,
            "setpoint_x_cm": self.setpoint[0], "setpoint_y_cm": self.setpoint[1],
            "control_seconds": float(report["t"][-1]),
            "ball_seen_fraction": float(found[enabled].mean()) if enabled.any() else 0.0,
            "settings_changed_during_run": int(changed), "scored_after_s": report["skip"],
            "pointwise_rms_cm": rms["pointwise_rms_cm"], "pointwise_max_cm": rms["pointwise_max_cm"],
            "cross_track_rms_cm": rms["cross_track_rms_cm"], "cross_track_max_cm": rms["cross_track_max_cm"]}

    def append_result(self, row):
        os.makedirs(RESULTS_DIR, exist_ok=True)
        new_file = not os.path.exists(RESULTS_CSV)
        with open(RESULTS_CSV, "a", newline="") as f:
            writer = csv.writer(f)
            if new_file:
                writer.writerow(COLUMNS)
            writer.writerow([f"{row[c]:.4f}" if isinstance(row[c], float) else row[c] for c in COLUMNS])

    def commit_results(self, run):
        """Commit the results CSV to the branch. Returns a sentence for the panel."""
        if not self.commit:
            return f" Saved to {RESULTS_CSV}."
        try:
            done = commit_to_branch(self.branch, RESULTS_CSV, RESULTS_IN_REPO,
                                    f"Run results: {self.session} run {run}/{self.total_runs}")
            return f" Saved and committed to branch {self.branch}." if done else f" Saved (branch {self.branch} unchanged)."
        except Exception as error:               # a git problem must never stop the session: the CSV is saved
            print(f"[SESSION] Could not commit to {self.branch}: {error}")
            return f" Saved to {RESULTS_CSV}, but the git commit failed (see the terminal)."

    def save_run(self):
        """Called when the program exits: only a run cut short by closing the window has a log worth saving.
        (Finished runs are saved by end_run; the idle time between runs is not saved at all.)"""
        return super().save_run() if self.run_active else (None, None)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", type=int, default=20, help="number of runs in the session (default 20)")
    ap.add_argument("--branch", default=DEFAULT_BRANCH, help="git branch the results CSV is committed to")
    ap.add_argument("--no-commit", action="store_true", help="write the CSV only, no git commit")
    ap.add_argument("--port", default=motor_control.COM_PORT)
    ap.add_argument("--dry-run", action="store_true", help="run the camera and GUI without sending to the motors")
    args = ap.parse_args()

    if not os.path.exists(CONFIG_PATH):
        sys.exit(f"{CONFIG_PATH} not found. Run simple_cal.py first.")
    link = motor_control.MotorLink(args.port, args.dry_run)
    try:
        controller = SessionController(link, args.runs, args.branch, not args.no_commit)
    except RuntimeError as error:
        sys.exit(str(error))
    controller.run()


if __name__ == "__main__":
    main()
