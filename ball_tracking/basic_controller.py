"""Stewart platform ball-balancing PID controller (replaces the 1D beam version).

    python basic_controller.py             # real hardware, port set in motor_control.py (COM5)
    python basic_controller.py --dry-run   # camera and GUI run, but nothing is sent to the motors

Each camera frame:
    camera -> ball position and velocity (BallTracker) -> one PID per axis -> tilt of the plate
    -> alpha, beta -> servo angles (platform_control) -> Arduino

Units: positions in cm, velocities in cm/s, tilts in degrees.
Run simple_cal.py first: it writes config.json (ball colour, plate centre and scale).
"""
import argparse
import csv
import json
import os
import queue
import sys
import time
import tkinter as tk
from datetime import datetime
from threading import Thread
from tkinter import ttk

import cv2
import numpy as np

# motor_control.py and platform_control.py live in the parent folder
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import motor_control
import platform_control
from ball_detection import (BallDetector, BallTracker, CAPTURE_SIZE, PROCESS_SIZE,
                            CONFIG_PATH, HERE, fit_square)
from metrics import distance_to_path, tracking_errors
from pid import AxisPID
from slider_entry import make_entry
from trajectory import CONTINUOUS, SHAPES, make_planner, relevant_settings, shape_outline, tilt_for_acceleration

LEVEL_ALPHA, LEVEL_BETA = 90.0, 90.0   # platform angles for a level plate
MAX_TILT_DEG = 10.0                    # the platform accepts alpha and beta within 90 +/- 10

# A positive tilt slopes the plate down towards +x (or +y), so the ball rolls that way.
# TODO: check on the real platform. If the ball runs away along an axis, flip that axis' sign.
TILT_SIGN_X = 1
TILT_SIGN_Y = 1

LOST_TIMEOUT_S = 0.3   # level the platform if the ball has not been seen for this long
RUNS_DIR = os.path.join(HERE, "tuning_runs")   # everything a run saves goes under here
CSV_DIR = os.path.join(RUNS_DIR, "csv")        # the logged values of each run, one CSV per run
PLOTS_DIR = os.path.join(RUNS_DIR, "plots")    # the matplotlib plot of each run, one PNG per run


class StewartBallController:
    # Columns of the run log / CSV
    COLUMNS = ["time_s", "found", "x_cm", "y_cm", "vx_cm_s", "vy_cm_s", "setpoint_x_cm", "setpoint_y_cm",
               "reference_x_cm", "reference_y_cm", "reference_vx_cm_s", "reference_vy_cm_s",
               "tilt_x_deg", "tilt_y_deg", "alpha_deg", "beta_deg", "enabled", "kp", "ki", "kd",
               "method", "feedforward", "duration_s", "replan_interval_s", "shape", "size_cm", "lap_time_s",
               "cruise_speed_cm_s", "slow_distance_cm", "replan_error_cm"]
    METHOD_LABELS = {"step": "Step", "trajectory": "Trajectory", "update": "Trajectory + replanning",
                    "center": "Trajectory to centre (slows down)"}

    def __init__(self, link, config_file=CONFIG_PATH):
        """Load the calibration and set defaults. link is a motor_control.MotorLink."""
        self.link = link
        with open(config_file, "r") as f:
            self.config = json.load(f)
        self.detector = BallDetector(config_file)
        if self.detector.plate_center_px is None or not self.detector.meters_per_pixel:
            raise RuntimeError("config.json has no plate calibration. Run simple_cal.py first.")
        self.tracker = BallTracker(self.detector)
        self.camera_index = self.config["camera"]["index"]
        self.plate_radius_cm = self.config.get("plate_radius_m", 0.135) * 100

        # PID gains (set by the sliders). Starting point from the ball's physics: a rolling ball
        # accelerates about 12 cm/s^2 per degree of tilt; tune on the real platform from here.
        self.Kp = 0.65
        self.Ki = 0.5
        self.Kd = 0.5
        self.setpoint = [0.0, 0.0]               # cm from the plate centre
        self.pid = [AxisPID(), AxisPID()]        # x axis, y axis

        # How the ball is moved to the setpoint (see trajectory.py):
        #   "step"        the PID aims straight at the setpoint
        #   "trajectory"  a smooth path to the setpoint is planned when the move starts and the PID follows it
        #   "update"      the same, replanned from the measured ball state every replan_interval seconds
        self.method = "trajectory"
        self.duration = 3.0                      # s, planned length of a move (trajectory methods)
        self.replan_interval = 0.5               # s, how often the path is replanned ("update")
        self.feedforward = 0.25                # 0 = PID only, 1 = also tilt for the planned acceleration
        # The path the ball follows: "none" = stop at the setpoint, or go round a shape centred on the setpoint
        # (line, triangle, square, circle, infinity)
        self.shape = "circle"
        self.size = 8.0                         # cm, radius of the shape (centre to corner)
        self.lap_time = 10.0                     # s, one lap of a circle or infinity sign
        self.cruise_speed = 8.0                  # cm/s, top speed of "Trajectory to centre"
        self.slow_distance = 4.0                 # cm from the target where "Trajectory to centre" starts slowing down
        self.replan_error = 3.0                  # cm: "Trajectory to centre" replans when the ball is this far off its plan (0 = never)
        self.planner = self.new_planner()
        self.reference = None                    # (position, velocity) the PID is aiming at, None when not controlling
        self.reset_overshoot()

        # Controller state
        self.enabled = False                     # control is off until you tick the box
        self.running = False                     # False tells all threads to stop
        self.failed = False                      # set if sending to the platform fails; control then stays off
        self.tilt = None                         # last tilt sent (x, y) in degrees; None = nothing sent yet
        self.last_seen = time.time()             # last time the ball was found
        self.last_control_time = None
        self.sample_queue = queue.Queue(maxsize=1)   # newest camera sample only

        # Shown in the GUI
        self.status = "DISABLED"
        self.position_cm = None

        # Run log. The CSV and the plot of a run share this name, so they pair up.
        self.log = []
        self.start_time = None
        self.run_id = f"run_{datetime.now():%Y%m%d_%H%M%S}"

    # ------------------------------------------------------------------ platform output
    def send_tilt(self, tilt_x, tilt_y):
        """Tilt the plate: convert the tilts (deg) to alpha, beta and send the servo commands."""
        alpha = LEVEL_ALPHA - TILT_SIGN_X * tilt_x
        beta = LEVEL_BETA - TILT_SIGN_Y * tilt_y
        platform_control.tilt_platform_fast(self.link, alpha, beta)
        self.tilt = (tilt_x, tilt_y)

    def level(self):
        """Bring the plate level and clear the PID memory and the current move. Only sends if not already level."""
        for pid in self.pid:
            pid.reset()
        self.planner.reset()         # the next move starts from wherever the ball is
        self.reference = None
        self.last_control_time = None
        if self.tilt != (0.0, 0.0):
            self.send_tilt(0.0, 0.0)
        return (0.0, 0.0)

    # ------------------------------------------------------------------ overshoot of a move to the target
    MIN_MOVE_CM = 3.0                # shorter moves are lost in camera noise and the plate's small offset

    def reset_overshoot(self):
        """Forget the current move: the next controlled sample is where the next move starts."""
        self.move_start = None       # where the ball was when the move began (cm)
        self.move_target = None      # the target of this move
        self.overshoot = 0.0         # cm: the furthest the ball went past the target along the move
        self.target_distance = None  # cm: distance from the target now
        self.reached = False         # has the ball got to the target yet? (overshoot only counts after that)
        self.move_trace = []         # (seconds since the move began, distance from target, offset past target) per cycle

    def track_overshoot(self, position_cm, t=None):
        """Update the overshoot of the move to the setpoint (not used when the ball follows a shape)."""
        target = np.array(self.setpoint, dtype=float)
        position = np.array(position_cm, dtype=float)
        if self.move_start is None or not np.allclose(target, self.move_target):
            self.move_start, self.move_target, self.overshoot = position, target, 0.0   # a new move
            self.move_trace, self.move_t0, self.reached = [], t, False
        self.target_distance = float(np.linalg.norm(position - target))
        move = target - self.move_start
        length = float(np.linalg.norm(move))
        if length >= self.MIN_MOVE_CM:   # a shorter move has no useful direction
            past = float((position - target) @ move / length)     # negative until the ball is level with the target
            if past >= 0 or self.target_distance <= 0.5:
                self.reached = True                               # only from here on can it overshoot
            if self.reached:
                self.overshoot = max(self.overshoot, past)
        if t is not None and len(self.move_trace) < 9000:          # about 5 minutes of one move
            past = float((position - target) @ move / length) if length >= self.MIN_MOVE_CM else 0.0
            self.move_trace.append((t - self.move_t0, self.target_distance, past))

    OVERSHOOT_COLUMNS = ["Run", "Kp", "Ki", "Kd", "Method", "Feedforward", "Path", "Radius", "Lap time",
                         "Maximum Overshoot", "Cruise speed", "Slow distance", "Replan error"]

    def record_overshoot(self):
        """Add one row (run number, gains, method, feedforward, path, radius, lap time, max overshoot) to
        tuning_runs/overshoot_results.csv, then start a fresh overshoot measurement for the next run."""
        if self.move_start is None or self.shape != "none":
            self.record_label.config(text="Nothing to record: run a move to the target (no shape) first")
            return
        length = float(np.linalg.norm(self.move_target - self.move_start))
        if length < self.MIN_MOVE_CM:
            self.record_label.config(text=f"Nothing to record: the move was shorter than {self.MIN_MOVE_CM:g} cm")
            return
        if not self.reached:
            self.record_label.config(text="Nothing to record: the ball never reached the target")
            return
        os.makedirs(RUNS_DIR, exist_ok=True)
        path = os.path.join(RUNS_DIR, "overshoot_results.csv")
        run_number = 1
        if os.path.exists(path):
            with open(path, newline="") as f:
                old_header = next(csv.reader(f), [])
            if old_header != self.OVERSHOOT_COLUMNS:      # an older layout: keep it under another name
                os.replace(path, os.path.join(RUNS_DIR, f"overshoot_results_old_{datetime.now():%Y%m%d_%H%M%S}.csv"))
        if os.path.exists(path):
            with open(path, newline="") as f:
                run_number = max(sum(1 for _ in csv.reader(f)) - 1, 0) + 1     # rows so far, not counting the header
        new_file = not os.path.exists(path)
        row = [run_number, f"{self.Kp:.3g}", f"{self.Ki:.3g}", f"{self.Kd:.3g}", self.method.capitalize(),
               f"{self.feedforward:.3g}", self.shape.capitalize(), f"{self.size:.3g}", f"{self.lap_time:.3g}",
               f"{self.overshoot:.2f}", f"{self.cruise_speed:.3g}", f"{self.slow_distance:.3g}",
               f"{self.replan_error:.3g}"]
        with open(path, "a", newline="") as f:
            writer = csv.writer(f)
            if new_file:
                writer.writerow(self.OVERSHOOT_COLUMNS)
            writer.writerow(row)
        self.record_label.config(text=f"Recorded run {run_number}: {self.overshoot:.2f} cm")
        print(f"[OVERSHOOT] Run {run_number}: {self.overshoot:.2f} cm -> {path}")
        self.reset_overshoot()

    def draw_move(self, fig):
        """Draw the move to the target: distance from the target against time. Returns False if there is no move."""
        if len(self.move_trace) < 5 or self.move_start is None:
            return False
        if float(np.linalg.norm(self.move_target - self.move_start)) < self.MIN_MOVE_CM:
            return False
        t, distance, past = (np.array(column) for column in zip(*self.move_trace))
        length = float(np.linalg.norm(self.move_target - self.move_start))
        ax = fig.subplots()
        ax.plot(t, distance, linewidth=2, color="tab:blue")
        # Overshoot counts from the first moment the ball is level with the target (or within 0.5 cm of it).
        # Before that it is still travelling there: shade it grey, it is not part of the measurement.
        arrived = np.where((past >= 0) | (distance <= 0.5))[0]
        reach = float(t[arrived[0]]) if len(arrived) else float(t[-1])
        ax.axvspan(t[0], reach, color="gray", alpha=0.25, label="not counted: still travelling to the target")
        if len(arrived):
            ax.axvline(reach, color="gray", linestyle="--", label=f"counting starts: {reach:.2f} s (level with the target)")
            if self.overshoot > 0:
                peak = float(t[int(np.argmax(past))])
                ax.axvline(peak, color="tab:red", linestyle=":",
                           label=f"max overshoot {self.overshoot:.2f} cm at {peak:.2f} s")
        else:
            ax.text(0.5, 0.5, "never reached the target", transform=ax.transAxes, ha="center", color="gray")
        ax.legend(loc="upper right", fontsize=8)
        ax.set_xlabel("time since the move began (s)")
        ax.set_ylabel("distance from target (cm)")
        ax.set_ylim(bottom=0)
        ax.grid(True, alpha=0.3)
        ax.set_title(f"Move of {length:.1f} cm, {self.METHOD_LABELS[self.method]}: "
                     f"Kp={self.Kp:.2f} Ki={self.Ki:.2f} Kd={self.Kd:.2f}, feedforward {self.feedforward:.2f}", fontsize=10)
        fig.tight_layout()
        return True

    def plot_move(self):
        """Show (and save) the plot of the current move. Does not record anything or reset the overshoot."""
        import matplotlib.pyplot as plt   # imported here so the controller starts without it

        fig = plt.figure(figsize=(9, 6))
        if not self.draw_move(fig):
            self.record_label.config(text="Nothing to plot: run a move to the target (no shape) first")
            plt.close(fig)
            return
        os.makedirs(PLOTS_DIR, exist_ok=True)
        path = os.path.join(PLOTS_DIR, f"{self.run_id}_move_{datetime.now():%H%M%S}.png")
        fig.savefig(path, dpi=120)
        print(f"[OVERSHOOT] Saved {path}")
        plt.show()

    def overshoot_text(self):
        if self.shape != "none" or self.move_start is None:
            return ""
        length = float(np.linalg.norm(self.move_target - self.move_start))
        if length < self.MIN_MOVE_CM:
            return (f"Not a real move: start the ball at least {self.MIN_MOVE_CM:g} cm from the target "
                    f"(distance now {self.target_distance:.2f} cm)")
        if not self.reached:
            return f"Move of {length:.1f} cm: heading for the target, distance now {self.target_distance:.2f} cm"
        return (f"Move of {length:.1f} cm: max overshoot {self.overshoot:.2f} cm "
                f"({self.overshoot / length * 100:.0f}%), distance from target now {self.target_distance:.2f} cm")

    # ------------------------------------------------------------------ one control cycle
    def control_step(self, t, found, position_cm, velocity_cm_s):
        """One control cycle. Returns the (tilt_x, tilt_y) in degrees now applied to the plate."""
        if self.failed:
            self.status = "ERROR - restart the program"
            return (0.0, 0.0)

        if found:
            self.last_seen = t

        if not self.enabled:
            self.status = "DISABLED"
            return self.level()

        if not found:
            if t - self.last_seen > LOST_TIMEOUT_S:
                self.status = "BALL LOST - holding level"
                return self.level()
            return self.tilt   # short dropout: keep the last command

        # Time since the previous cycle. After a pause, start fresh so the integral cannot jump.
        if self.last_control_time is None:
            self.reset_overshoot()       # control has just been switched on (or the ball came back): a new move
        dt = None if self.last_control_time is None else t - self.last_control_time
        self.last_control_time = t
        if dt is None or not (0 < dt <= LOST_TIMEOUT_S):
            for pid in self.pid:
                pid.reset()
            dt = 1 / 30

        # Where should the ball be now? The planner decides (for the step method it is just the setpoint)
        reference_position, reference_velocity = self.planner.reference(t, position_cm, velocity_cm_s, self.setpoint)
        self.reference = (reference_position, reference_velocity)
        if self.shape == "none":
            self.track_overshoot(position_cm, t)

        tilt = [self.pid[axis].update(self.Kp, self.Ki, self.Kd, reference_position[axis],
                                      position_cm[axis], velocity_cm_s[axis], dt, reference_velocity[axis])
                for axis in range(2)]
        if self.feedforward:
            # Add the tilt that gives the ball the planned acceleration (zero for the step method)
            extra = self.feedforward * tilt_for_acceleration(self.planner.acceleration(t))
            tilt = [float(np.clip(tilt[axis] + extra[axis], -MAX_TILT_DEG, MAX_TILT_DEG)) for axis in range(2)]
        self.send_tilt(*tilt)
        self.status = "CONTROLLING"
        return tuple(tilt)

    def record(self, t, found, position_cm, velocity_cm_s, tilt):
        """Add one row to the run log."""
        nan = float("nan")
        x, y = position_cm if found else (nan, nan)
        vx, vy = velocity_cm_s if found else (nan, nan)
        if self.reference is not None:
            (ref_x, ref_y), (ref_vx, ref_vy) = self.reference
        else:
            ref_x = ref_y = ref_vx = ref_vy = nan
        alpha = LEVEL_ALPHA - TILT_SIGN_X * tilt[0]
        beta = LEVEL_BETA - TILT_SIGN_Y * tilt[1]
        self.log.append([t - self.start_time, int(found), x, y, vx, vy, self.setpoint[0], self.setpoint[1],
                         ref_x, ref_y, ref_vx, ref_vy, tilt[0], tilt[1], alpha, beta, int(self.enabled),
                         self.Kp, self.Ki, self.Kd, self.method, self.feedforward, self.duration,
                         self.replan_interval, self.shape, self.size, self.lap_time,
                         self.cruise_speed, self.slow_distance, self.replan_error])

    def new_planner(self):
        """A planner for the current method and shape."""
        return make_planner(self.method, duration=self.duration, replan_interval=self.replan_interval,
                            shape=self.shape, size=self.size, lap_time=self.lap_time,
                            cruise_speed=self.cruise_speed, slow_distance=self.slow_distance,
                            replan_error=self.replan_error)

    def set_method(self, method):
        """Switch between "step", "trajectory" and "update". The next move starts fresh."""
        self.method = method
        self.planner = self.new_planner()
        self.reference = None
        self.reset_overshoot()

    def set_shape(self, shape):
        """Switch the path ("none", "triangle", "circle", ...). The next move starts fresh."""
        self.planner = make_planner(self.method, duration=self.duration, replan_interval=self.replan_interval,
                                    shape=shape, size=self.size, lap_time=self.lap_time,
                                    cruise_speed=self.cruise_speed, slow_distance=self.slow_distance,
                                    replan_error=self.replan_error)
        self.shape = shape      # after the planner, so the camera thread never sees a shape without its planner
        self.reference = None
        self.reset_overshoot()

    # ------------------------------------------------------------------ threads
    def camera_thread(self):
        """Capture frames, track the ball, show the video and pass the newest sample on."""
        cap = cv2.VideoCapture(self.camera_index, cv2.CAP_DSHOW)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAPTURE_SIZE[0])
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAPTURE_SIZE[1])
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        while self.running:
            ret, frame = cap.read()
            if not ret:
                continue
            t = time.time()
            frame = cv2.resize(frame, PROCESS_SIZE)
            found, position_m, velocity_mps = self.tracker.update(frame, t)

            # Keep only the newest sample
            if self.sample_queue.full():
                try:
                    self.sample_queue.get_nowait()
                except queue.Empty:
                    pass
            self.sample_queue.put_nowait((t, found, position_m, velocity_mps))

            cv2.imshow("Ball Tracking", fit_square(self.draw_overlay(frame))[0])
            if cv2.waitKey(1) & 0xFF == 27:  # ESC exits
                self.running = False
        cap.release()
        cv2.destroyAllWindows()

    def draw_overlay(self, frame):
        """Tracker overlay plus a magenta cross at the setpoint."""
        overlay = self.tracker.draw(frame)
        center_x, center_y = self.detector.plate_center_px
        pixels_per_cm = 0.01 / self.detector.meters_per_pixel
        setpoint_px = (int(center_x + self.setpoint[0] * pixels_per_cm),
                       int(center_y - self.setpoint[1] * pixels_per_cm))   # image y points down
        cv2.drawMarker(overlay, setpoint_px, (255, 0, 255), cv2.MARKER_TILTED_CROSS, 18, 2)
        if self.shape != "none":   # the path the ball is asked to follow (thin yellow line)
            outline = self.planner.outline(self.setpoint)
            points = np.array([[center_x + x * pixels_per_cm, center_y - y * pixels_per_cm] for x, y in outline],
                              dtype=np.int32)
            cv2.polylines(overlay, [points], False, (0, 200, 255), 1)
        if (self.method != "step" or self.shape != "none") and self.reference is not None:
            reference_px = (int(center_x + self.reference[0][0] * pixels_per_cm),
                            int(center_y - self.reference[0][1] * pixels_per_cm))
            cv2.circle(overlay, reference_px, 7, (0, 255, 255), 2)   # yellow ring: where the plan says the ball should be
        return overlay

    def control_thread(self):
        """Wait for camera samples and run one control cycle for each."""
        while self.running:
            try:
                t, found, position_m, velocity_mps = self.sample_queue.get(timeout=0.1)
            except queue.Empty:
                t, found, position_m, velocity_mps = time.time(), False, None, None   # camera stalled

            position_cm = (position_m[0] * 100, position_m[1] * 100) if found else None
            velocity_cm_s = (velocity_mps[0] * 100, velocity_mps[1] * 100) if found else None
            self.position_cm = position_cm

            try:
                tilt = self.control_step(t, found, position_cm, velocity_cm_s)
            except Exception as error:   # e.g. the serial link failed: stop controlling for good
                print(f"[CONTROL] Error: {error}. Control stopped - fix the cause and restart the program.")
                self.failed = True
                self.enabled = False
                tilt = (0.0, 0.0)
            self.record(t, found, position_cm, velocity_cm_s, tilt)

        # Leave the platform level (not possible if sending already failed)
        if not self.failed:
            try:
                self.level()
            except Exception as error:
                print(f"[CONTROL] Could not level the platform on exit: {error}")

    # ------------------------------------------------------------------ GUI
    def add_slider(self, name, label, value, low, high, parent=None):
        parent = parent or self.root
        frame = ttk.Frame(parent)       # one slider = one frame, so the GUI can hide it when it does nothing
        frame.pack()
        ttk.Label(frame, text=label, font=("Arial", 12)).pack()
        var = tk.DoubleVar(value=value)
        row = ttk.Frame(frame)          # the slider and its value side by side, to save height
        row.pack()
        ttk.Scale(row, from_=low, to=high, variable=var, orient=tk.HORIZONTAL, length=380).pack(side=tk.LEFT, pady=3)
        entry = make_entry(row, var, low, high, width=8)    # type a value instead of dragging
        entry.pack(side=tk.LEFT, padx=6)
        self.sliders[name] = (var, entry)
        self.slider_frames.setdefault(parent, []).append((name, frame))

    # slider name -> the planner setting it changes (see trajectory.relevant_settings)
    SLIDER_SETTING = {"Duration": "duration", "Replan": "replan_interval", "Feedforward": "feedforward",
                      "Cruise": "cruise_speed", "Slow": "slow_distance", "ReplanError": "replan_error",
                      "Size": "size", "Lap": "lap_time"}

    def refresh_sliders(self):
        """Show only the sliders that change something for the chosen method and shape."""
        relevant = relevant_settings(self.method, self.shape)
        for frames in self.slider_frames.values():
            for _, frame in frames:
                frame.pack_forget()
            for name, frame in frames:          # pack again in the original order
                setting = self.SLIDER_SETTING.get(name)
                if setting is None or setting in relevant:
                    frame.pack()

    def create_gui(self):
        """Build the Tkinter window: gain and setpoint sliders, enable box, buttons and status."""
        self.root = tk.Tk()
        self.root.title("Stewart Platform PID Controller")
        self.root.geometry("560x700")
        ttk.Label(self.root, text="PID Gains (both axes)", font=("Arial", 16, "bold")).pack(pady=8)

        # Two tabs: the PID gains and target as before, and the trajectory settings on a second tab.
        # This keeps the window short enough for a 720-pixel-high screen, so the Enable box and the
        # buttons below the tabs stay visible.
        tabs = ttk.Notebook(self.root)
        tabs.pack()
        pid_tab = ttk.Frame(tabs)
        method_tab = ttk.Frame(tabs)
        tabs.add(pid_tab, text="PID and target")
        tabs.add(method_tab, text="Method")
        path_tab = ttk.Frame(tabs)
        tabs.add(path_tab, text="Path")

        self.sliders = {}
        self.slider_frames = {}     # tab -> [(slider name, frame)] in order
        self.add_slider("Kp", "Kp (Proportional, deg per cm)", self.Kp, 0, 3, pid_tab)
        self.add_slider("Ki", "Ki (Integral)", self.Ki, 0, 1, pid_tab)
        self.add_slider("Kd", "Kd (Derivative, deg per cm/s)", self.Kd, 0, 2, pid_tab)
        limit = self.plate_radius_cm
        self.add_slider("Setpoint X", "Setpoint X (cm from centre)", 0.0, -limit, limit, pid_tab)
        self.add_slider("Setpoint Y", "Setpoint Y (cm from centre)", 0.0, -limit, limit, pid_tab)

        ttk.Label(method_tab, text="How the ball is moved to the target", font=("Arial", 12, "bold")).pack(pady=(10, 0))
        self.method_var = tk.StringVar(value=self.method)
        for value, label in self.METHOD_LABELS.items():
            ttk.Radiobutton(method_tab, text=label, value=value, variable=self.method_var).pack(anchor="w", padx=40)
        self.add_slider("Duration", "Move duration (s, trajectory methods)", self.duration, 0.5, 8, method_tab)
        self.add_slider("Replan", "Replan interval (s, replanning method)", self.replan_interval, 0.1, 2, method_tab)
        self.add_slider("Cruise", "Cruise speed (cm/s)", self.cruise_speed, 2, 20, method_tab)
        self.add_slider("Slow", "Start slowing down this far from the target (cm)", self.slow_distance, 1, 10, method_tab)
        self.add_slider("ReplanError", "Replan when this far off the plan (cm, 0 = never)", self.replan_error, 0, 6, method_tab)
        self.add_slider("Feedforward", "Acceleration feedforward (0 = PID only, 1 = full, up to 3)", self.feedforward, 0, 3, method_tab)

        ttk.Label(path_tab, text="Path (centred on the setpoint)", font=("Arial", 12, "bold")).pack(pady=(10, 4))
        self.shape_var = tk.StringVar(value=self.shape)
        shape_row = ttk.Frame(path_tab)
        shape_row.pack()
        for index, shape in enumerate(SHAPES):   # two columns of radio buttons
            ttk.Radiobutton(shape_row, text=shape if shape != "none" else "none (stop at setpoint)", value=shape,
                            variable=self.shape_var).grid(row=index // 2, column=index % 2, sticky="w", padx=20)
        self.add_slider("Size", "Size: radius (cm, centre to corner)", self.size, 1, min(10.0, limit - 3), path_tab)
        self.add_slider("Lap", "Lap time (s, circle and infinity)", self.lap_time, 3, 30, path_tab)

        self.refresh_sliders()
        self.shown = (self.method, self.shape)

        self.enable_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(self.root, text="Enable control (platform tilts)", variable=self.enable_var).pack(pady=8)

        buttons = ttk.Frame(self.root)
        buttons.pack(pady=8)
        ttk.Button(buttons, text="Restart move", command=self.planner_reset).pack(side=tk.LEFT, padx=4)
        ttk.Button(buttons, text="Level platform", command=self.level_button).pack(side=tk.LEFT, padx=4)
        ttk.Button(buttons, text="Reset integral", command=self.reset_integral).pack(side=tk.LEFT, padx=4)
        ttk.Button(buttons, text="Plot results", command=self.plot_results).pack(side=tk.LEFT, padx=4)
        ttk.Button(buttons, text="Visualize error", command=self.visualize_error).pack(side=tk.LEFT, padx=4)
        ttk.Button(buttons, text="Stop", command=self.stop).pack(side=tk.LEFT, padx=4)

        self.status_label = ttk.Label(self.root, text="", font=("Arial", 13, "bold"))
        self.status_label.pack(pady=4)
        self.ball_label = ttk.Label(self.root, text="", font=("Arial", 11))
        self.ball_label.pack()
        self.tilt_label = ttk.Label(self.root, text="", font=("Arial", 11))
        self.tilt_label.pack()
        self.lap_label = ttk.Label(self.root, text="", font=("Arial", 12, "bold"))
        self.lap_label.pack(pady=2)
        self.overshoot_label = ttk.Label(self.root, text="", font=("Arial", 11, "bold"), wraplength=540)
        self.overshoot_label.pack(pady=2)
        record_row = ttk.Frame(self.root)
        record_row.pack(pady=(0, 6), before=self.status_label)    # right under the other buttons, not at the bottom
        ttk.Button(record_row, text="Record run (overshoot)", command=self.record_overshoot).pack(side=tk.LEFT, padx=4)
        ttk.Button(record_row, text="Plot distance", command=self.plot_move).pack(side=tk.LEFT, padx=4)
        self.record_label = ttk.Label(record_row, text="", font=("Arial", 10))
        self.record_label.pack(side=tk.LEFT, padx=4)
        self.update_gui()

    def update_gui(self):
        """Copy the slider values into the controller and refresh the labels (every 50 ms)."""
        if not self.running:
            self.root.quit()   # camera window closed with ESC
            return
        self.Kp = self.sliders["Kp"][0].get()
        self.Ki = self.sliders["Ki"][0].get()
        self.Kd = self.sliders["Kd"][0].get()
        self.setpoint = [self.sliders["Setpoint X"][0].get(), self.sliders["Setpoint Y"][0].get()]
        self.duration = self.sliders["Duration"][0].get()
        self.replan_interval = self.sliders["Replan"][0].get()
        self.feedforward = self.sliders["Feedforward"][0].get()
        self.cruise_speed = self.sliders["Cruise"][0].get()
        self.slow_distance = self.sliders["Slow"][0].get()
        self.replan_error = self.sliders["ReplanError"][0].get()
        self.size = self.sliders["Size"][0].get()
        self.lap_time = self.sliders["Lap"][0].get()
        if self.method_var.get() != self.method:
            self.set_method(self.method_var.get())
        if self.shape_var.get() != self.shape:
            self.set_shape(self.shape_var.get())
        if (self.method, self.shape) != self.shown:     # a different method or shape: show only what it uses
            self.refresh_sliders()
            self.shown = (self.method, self.shape)
        for attribute in ("duration", "replan_interval", "size", "lap_time", "cruise_speed", "slow_distance", "replan_error"):   # duration: from the next move on
            if hasattr(self.planner, attribute):
                setattr(self.planner, attribute, getattr(self, attribute))
        self.enabled = self.enable_var.get()
        for var, entry in self.sliders.values():
            entry.show()

        self.status_label.config(text=f"State: {self.status}")
        position = self.position_cm
        self.ball_label.config(text="Ball: not seen" if position is None
                               else f"Ball: x = {position[0]:.1f} cm, y = {position[1]:.1f} cm")
        tilt = self.tilt or (0.0, 0.0)
        self.tilt_label.config(text=f"Tilt: x = {tilt[0]:.1f} deg, y = {tilt[1]:.1f} deg")
        self.lap_label.config(text=self.lap_text())
        self.overshoot_label.config(text=self.overshoot_text())
        self.root.after(50, self.update_gui)

    def lap_text(self):
        """Which lap of the shape the ball is on (blank when there is no shape or control is off)."""
        planner = self.planner
        if self.shape == "none" or not hasattr(planner, "laps") or self.reference is None:
            return ""
        if self.shape in CONTINUOUS:
            if planner.lap_start is None:
                return "Going to the start of the shape"
            lap = planner.effective_lap_time()
            tau = max(time.time() - planner.lap_start, 0.0)
            return f"Lap {int(tau // lap) + 1}   ({(tau % lap) / lap * 100:.0f}% round)"
        from trajectory import polygon_vertices
        return f"Lap {planner.laps + 1}   (heading for corner {planner.corner + 1} of {len(polygon_vertices(self.shape, self.size))})"

    def level_button(self):
        """Turn control off and level the platform."""
        self.enable_var.set(False)
        self.enabled = False
        self.level()

    def planner_reset(self):
        """Start the move again from where the ball is now."""
        self.planner.reset()
        self.reset_overshoot()

    def reset_integral(self):
        for pid in self.pid:
            pid.reset()
        print("[RESET] Integral terms reset")

    # ------------------------------------------------------------------ results
    def column(self, name):
        """One column of the run log as an array."""
        index = self.COLUMNS.index(name)
        return np.array([row[index] for row in self.log], dtype=float)

    def draw_run(self, fig):
        """Draw this run on a matplotlib Figure: position, target and planned path for each axis, and the tilt commands.

        Returns False (and draws nothing) if nothing was logged.
        """
        if not self.log:
            return False
        t = self.column("time_s")
        if self.shape != "none":
            # a shape: the three time plots on the left, the ball's path in x-y on the right
            grid = fig.add_gridspec(3, 2, width_ratios=[1.4, 1])
            axes = [fig.add_subplot(grid[0, 0])]
            axes += [fig.add_subplot(grid[row, 0], sharex=axes[0]) for row in (1, 2)]
            path_ax = fig.add_subplot(grid[:, 1])
            path_ax.plot(self.column("reference_x_cm"), self.column("reference_y_cm"), ":", label="planned", linewidth=2)
            path_ax.plot(self.column("x_cm"), self.column("y_cm"), label="ball", linewidth=1.5)
            path_ax.set_aspect("equal")
            path_ax.set_xlabel("x (cm)")
            path_ax.set_ylabel("y (cm)")
            path_ax.legend(loc="upper right")
            path_ax.grid(True, alpha=0.3)
        else:
            axes = fig.subplots(3, 1, sharex=True)
        for ax, name in zip(axes[:2], ("x", "y")):
            ax.plot(t, self.column(f"{name}_cm"), label=f"ball {name}", linewidth=2)
            ax.plot(t, self.column(f"setpoint_{name}_cm"), "--", label=f"target {name}", linewidth=2)
            ax.plot(t, self.column(f"reference_{name}_cm"), ":", label=f"planned {name}", linewidth=2)
            ax.set_ylabel(f"{name} position (cm)")
            ax.legend(loc="upper right")
            ax.grid(True, alpha=0.3)
        axes[2].plot(t, self.column("tilt_x_deg"), label="tilt x")
        axes[2].plot(t, self.column("tilt_y_deg"), label="tilt y")
        axes[2].set_ylabel("Tilt command (deg)")
        axes[2].set_xlabel("Time (s)")
        axes[2].legend(loc="upper right")
        axes[2].grid(True, alpha=0.3)
        shape_text = "" if self.shape == "none" else f" ({self.shape}, size {self.size:.1f} cm)"
        fig.suptitle(f"{self.run_id}: {self.METHOD_LABELS[self.method]}{shape_text}, feedforward {self.feedforward:.1f}, "
                     f"Kp={self.Kp:.2f} Ki={self.Ki:.2f} Kd={self.Kd:.2f}", fontsize=10)
        fig.tight_layout()
        return True

    def plot_path(self):
        """Where this run's plot is saved: tuning_runs/plots/<run name>.png"""
        os.makedirs(PLOTS_DIR, exist_ok=True)
        return os.path.join(PLOTS_DIR, f"{self.run_id}.png")

    def plot_results(self):
        """Turn control off, level the platform, save the plot of the run so far and show it."""
        self.level_button()
        import matplotlib.pyplot as plt   # imported here so the controller starts without it

        fig = plt.figure(figsize=(10, 9))
        if not self.draw_run(fig):
            print("[PLOT] No data to plot")
            plt.close(fig)
            return
        path = self.plot_path()
        fig.savefig(path, dpi=120)
        print(f"[PLOT] Saved {path}")
        plt.show()

    # ------------------------------------------------------------------ tracking error
    def tracking_report(self):
        """The two tracking errors of the run so far, while the control was on and the ball was seen.

        Returns None if there is nothing to score, else a dict with the times, the pointwise error (distance
        between the ball and the planned position at the same moment), the cross-track error (shortest
        distance between the ball and the planned path), the ball, the planned path and the RMS values.
        """
        if not self.log:
            return None
        on = (self.column("enabled") == 1) & (self.column("found") == 1)
        if on.sum() < 10:
            return None
        t = self.column("time_s")[on]
        ball = np.column_stack([self.column("x_cm")[on], self.column("y_cm")[on]])
        reference = np.column_stack([self.column("reference_x_cm")[on], self.column("reference_y_cm")[on]])
        setpoint = np.array([self.column("setpoint_x_cm")[on][-1], self.column("setpoint_y_cm")[on][-1]])
        shape = self.shape
        if shape != "none":
            path = setpoint + shape_outline(shape, self.size, points=400)    # the shape that was drawn
            skip = 8.0                                                        # the ball first goes to the path
        else:
            path = np.array([ball[0], setpoint])                              # straight from where it started
            skip = 0.0
        pointwise = np.linalg.norm(ball - reference, axis=1)
        cross = distance_to_path(ball, path)
        rms = tracking_errors(t, ball[:, 0], ball[:, 1], reference[:, 0], reference[:, 1], path, skip)
        return {"t": t - t[0], "pointwise": pointwise, "cross": cross, "ball": ball, "reference": reference,
                "path": path, "skip": skip, "rms": rms, "shape": shape}

    def draw_error(self, fig, report):
        """Draw the tracking errors on a matplotlib Figure: both errors over time with their RMS, and the x-y path."""
        grid = fig.add_gridspec(2, 2, width_ratios=[1.4, 1])
        top = fig.add_subplot(grid[0, 0])
        bottom = fig.add_subplot(grid[1, 0], sharex=top)
        xy = fig.add_subplot(grid[:, 1])
        rms = report["rms"]
        for ax, key, label, color, value in ((top, "pointwise", "Pointwise error (ball vs planned position now)",
                                              "tab:blue", rms["pointwise_rms_cm"]),
                                             (bottom, "cross", "Cross-track error (ball vs planned path)",
                                              "tab:orange", rms["cross_track_rms_cm"])):
            ax.plot(report["t"], report[key], color=color, linewidth=1.5)
            ax.axhline(value, color="k", linestyle="--", linewidth=1.5, label=f"RMS = {value:.2f} cm")
            if report["skip"] > 0:
                ax.axvspan(0, report["skip"], color="gray", alpha=0.15, label="not scored (going to the path)")
            ax.set_ylabel("error (cm)")
            ax.set_title(label, fontsize=10)
            ax.legend(loc="upper right", fontsize=8)
            ax.grid(True, alpha=0.3)
        bottom.set_xlabel("Time while controlling (s)")
        xy.plot(report["path"][:, 0], report["path"][:, 1], "k--", linewidth=2, label="planned path")
        xy.plot(report["ball"][:, 0], report["ball"][:, 1], color="tab:green", linewidth=1.2, label="ball")
        xy.set_aspect("equal")
        xy.set_xlabel("x (cm)")
        xy.set_ylabel("y (cm)")
        xy.legend(loc="upper right", fontsize=8)
        xy.grid(True, alpha=0.3)
        shape_text = "" if report["shape"] == "none" else f", {report['shape']} {self.size:.1f} cm"
        fig.suptitle(f"{self.run_id}: {self.METHOD_LABELS[self.method]}{shape_text}, feedforward {self.feedforward:.1f}\n"
                     f"RMS pointwise {rms['pointwise_rms_cm']:.2f} cm (max {rms['pointwise_max_cm']:.2f}),  "
                     f"RMS cross-track {rms['cross_track_rms_cm']:.2f} cm (max {rms['cross_track_max_cm']:.2f})",
                     fontsize=10)
        fig.tight_layout()

    def visualize_error(self):
        """Turn control off, level the platform, print the two RMS errors and show the error plot (also saved)."""
        self.level_button()
        report = self.tracking_report()
        if report is None:
            print("[ERROR] Nothing to score yet: run with 'Enable control' on first")
            return
        rms = report["rms"]
        print(f"[ERROR] {self.METHOD_LABELS[self.method]}, shape {report['shape']}: "
              f"RMS pointwise {rms['pointwise_rms_cm']:.2f} cm, RMS cross-track {rms['cross_track_rms_cm']:.2f} cm "
              f"(scored after {report['skip']:g} s)")
        import matplotlib.pyplot as plt   # imported here so the controller starts without it

        fig = plt.figure(figsize=(11, 6))
        self.draw_error(fig, report)
        os.makedirs(PLOTS_DIR, exist_ok=True)
        path = os.path.join(PLOTS_DIR, f"{self.run_id}_error.png")
        fig.savefig(path, dpi=120)
        print(f"[ERROR] Saved {path}")
        plt.show()

    def save_run(self):
        """Save this run: the logged values to tuning_runs/csv/ and the plot to tuning_runs/plots/.

        Returns (csv_path, png_path); both are None if nothing was logged.
        """
        if not self.log:
            return None, None

        os.makedirs(CSV_DIR, exist_ok=True)
        csv_path = os.path.join(CSV_DIR, f"{self.run_id}.csv")
        with open(csv_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(self.COLUMNS)
            for row in self.log:
                cells = []
                for name, value in zip(self.COLUMNS, row):
                    if name in ("found", "enabled"):
                        cells.append(int(value))                           # 0 or 1
                    elif isinstance(value, str):
                        cells.append(value)                                # the method name
                    else:
                        cells.append(f"{value:.4f}" if value == value else "")   # blank where there is no value
                writer.writerow(cells)

        png_path = None
        try:
            from matplotlib.figure import Figure   # not pyplot, so no window opens
            fig = Figure(figsize=(10, 9))
            self.draw_run(fig)
            png_path = self.plot_path()
            fig.savefig(png_path, dpi=120)
        except ImportError:
            print("[PLOT] matplotlib is not installed - saved the CSV only")
        return csv_path, png_path

    def stop(self):
        """Stop everything and close the window."""
        self.running = False
        try:
            self.root.quit()
            self.root.destroy()
        except Exception:
            pass

    def run(self):
        """Start the camera and control threads, run the GUI, then level the platform and save the run."""
        print("[INFO] Starting Stewart platform PID controller")
        print("Tick 'Enable control' to start balancing. Close the window, press Stop or ESC in the video to exit.")
        self.running = True
        self.start_time = time.time()
        self.run_id = f"run_{datetime.now():%Y%m%d_%H%M%S}"
        platform_control.set_safe_pose(self.link, LEVEL_ALPHA, LEVEL_BETA)   # Arduino goes level if we stop sending
        self.level()   # always start from a level platform

        camera = Thread(target=self.camera_thread, daemon=True)
        controller = Thread(target=self.control_thread, daemon=True)
        camera.start()
        controller.start()

        self.create_gui()
        self.root.mainloop()

        self.running = False
        camera.join(timeout=2)
        controller.join(timeout=2)   # the control thread levels the platform before it ends
        csv_path, png_path = self.save_run()
        if csv_path:
            print(f"[INFO] Controller stopped. Saved {csv_path}" + (f" and {png_path}" if png_path else ""))
        else:
            print("[INFO] Controller stopped")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", default=motor_control.COM_PORT)
    ap.add_argument("--dry-run", action="store_true", help="run the camera and GUI without sending to the motors")
    args = ap.parse_args()

    if not os.path.exists(CONFIG_PATH):
        sys.exit(f"{CONFIG_PATH} not found. Run simple_cal.py first.")
    link = motor_control.MotorLink(args.port, args.dry_run)
    try:
        controller = StewartBallController(link)
    except RuntimeError as error:
        sys.exit(str(error))
    controller.run()


if __name__ == "__main__":
    main()
