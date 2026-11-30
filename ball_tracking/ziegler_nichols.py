"""Ziegler-Nichols tuning (second method) on the real platform, with a live graph.

    python ziegler_nichols.py              # real hardware
    python ziegler_nichols.py --dry-run    # camera and GUI, nothing sent to the motors

The second method (Table 8-2: critical gain Kcr and critical period Pcr):

    1. Control the ball to the centre with P only (Ki = Kd = 0).
    2. Raise Kp until the ball oscillates with a steady amplitude: that Kp is the critical gain Kcr and the
       time of one oscillation is the critical period Pcr.
    3. Controller    Kp          Ti            Td
         P           0.5 Kcr     infinity      0
         PI          0.45 Kcr    Pcr / 1.2     0
         PID         0.6 Kcr     0.5 Pcr       0.125 Pcr

The controller here has I = Ki * integral(error) and D = Kd * (velocity error), so Ki = Kp / Ti and Kd = Kp * Td.

In the window: the live graph shows the ball (x and y) against the setpoint and the tilt command. The numbers
under the sliders are measured from the last few seconds of the graph: the oscillation period, its size and
whether it is growing, steady or dying out. When it is steady press "Record Kcr and Pcr"; the table of gains
appears and "Apply P / PI / PID" puts them on the sliders so you can see how that controller behaves
(move the setpoint to give it a step).

The plate tilts at most 10 degrees, so a too-high Kp does not blow up forever: the oscillation grows until the
plate saturates. Watch the ball and press "Level platform" if it is about to leave the plate.
"""
import argparse
import os
import sys
import tkinter as tk
from tkinter import ttk

import numpy as np

from basic_controller import CONFIG_PATH, StewartBallController   # first: it adds the parent folder to sys.path
from slider_entry import make_entry
from zn_tools import estimate_oscillation, zn_gains

import motor_control   # noqa: E402

WINDOW_S = 15.0        # seconds shown in the graph
ESTIMATE_S = 8.0       # seconds used to measure the period
T, FOUND, X, Y, TILT_X, TILT_Y, ENABLED = 0, 1, 2, 3, 12, 13, 16     # columns of the run log


class ZieglerNicholsController(StewartBallController):
    def __init__(self, link, config_file=CONFIG_PATH):
        super().__init__(link, config_file)
        self.method, self.shape, self.feedforward = "step", "none", 0.0     # the ball is held at the setpoint, PID only
        self.planner = self.new_planner()
        self.Kp, self.Ki, self.Kd = 0.1, 0.0, 0.0
        self.p_only = True            # while searching for Kcr, Ki and Kd are forced to 0
        self.kcr = None
        self.pcr = None
        self.estimate = None
        self.ticks = 0

    # ---- window
    def create_gui(self):
        import matplotlib
        matplotlib.use("TkAgg")
        from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
        from matplotlib.figure import Figure

        self.root = tk.Tk()
        self.root.title("Ziegler-Nichols tuning (second method)")
        self.root.geometry("1280x760")
        left = self.left = ttk.Frame(self.root)
        left.pack(side=tk.LEFT, fill=tk.Y, padx=8, pady=6)
        right = ttk.Frame(self.root)
        right.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)

        ttk.Label(left, text="1. P only: raise Kp until the oscillation is steady.\n"
                             "2. Record Kcr and Pcr.   3. Apply P, PI or PID.",
                  justify="left").pack(anchor="w", pady=(0, 6))
        self.sliders = {}
        self.slider_frames = {}
        self.p_only_var = tk.BooleanVar(value=True)
        self.add_zn_slider("Kp", "Kp (deg per cm)", self.Kp, 0, 1.5)
        self.add_zn_slider("Ki", "Ki (used when 'P only' is off)", self.Ki, 0, 3)
        self.add_zn_slider("Kd", "Kd (used when 'P only' is off)", self.Kd, 0, 2)
        ttk.Checkbutton(left, text="P only (Ki = Kd = 0)", variable=self.p_only_var).pack(anchor="w", pady=2)
        limit = self.plate_radius_cm
        self.add_zn_slider("Setpoint X", "Setpoint X (cm)", 0.0, -limit, limit)
        self.add_zn_slider("Setpoint Y", "Setpoint Y (cm)", 0.0, -limit, limit)

        self.enable_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(left, text="Enable control (platform tilts)", variable=self.enable_var).pack(anchor="w", pady=4)
        buttons = ttk.Frame(left)
        buttons.pack(anchor="w", pady=2)
        ttk.Button(buttons, text="Level platform", command=self.level_button).pack(side=tk.LEFT, padx=2)
        ttk.Button(buttons, text="Reset integral", command=self.reset_integral).pack(side=tk.LEFT, padx=2)
        ttk.Button(buttons, text="Record Kcr and Pcr", command=self.record_critical).pack(side=tk.LEFT, padx=2)
        ttk.Button(buttons, text="Stop", command=self.stop).pack(side=tk.LEFT, padx=2)

        self.status_label = ttk.Label(left, text="", font=("Arial", 11, "bold"))
        self.status_label.pack(anchor="w", pady=(8, 0))
        self.measure_label = tk.Label(left, text="", justify="left", anchor="w", font=("Consolas", 10))
        self.measure_label.pack(anchor="w", fill=tk.X)
        self.table_label = tk.Label(left, text="Kcr and Pcr not recorded yet.", justify="left", anchor="w",
                                    font=("Consolas", 10))
        self.table_label.pack(anchor="w", fill=tk.X, pady=4)
        apply_row = ttk.Frame(left)
        apply_row.pack(anchor="w")
        for name in ("P", "PI", "PID"):
            ttk.Button(apply_row, text=f"Apply {name}", command=lambda n=name: self.apply_gains(n)).pack(side=tk.LEFT, padx=2)

        self.figure = Figure(figsize=(8, 6.5))
        grid = self.figure.add_gridspec(2, 1, height_ratios=[2, 1])
        self.ax_pos = self.figure.add_subplot(grid[0])
        self.ax_tilt = self.figure.add_subplot(grid[1], sharex=self.ax_pos)
        (self.line_x,) = self.ax_pos.plot([], [], label="ball x", linewidth=1.6)
        (self.line_y,) = self.ax_pos.plot([], [], label="ball y", linewidth=1.6)
        (self.line_sx,) = self.ax_pos.plot([], [], "--", color="tab:blue", alpha=0.6, label="setpoint x")
        (self.line_sy,) = self.ax_pos.plot([], [], "--", color="tab:orange", alpha=0.6, label="setpoint y")
        self.ax_pos.set_ylabel("position (cm)")
        self.ax_pos.set_title("Live: ball position")
        self.ax_pos.legend(loc="upper right", fontsize=8)
        self.ax_pos.grid(True, alpha=0.3)
        (self.line_tx,) = self.ax_tilt.plot([], [], label="tilt x")
        (self.line_ty,) = self.ax_tilt.plot([], [], label="tilt y")
        self.ax_tilt.set_ylabel("tilt command (deg)")
        self.ax_tilt.set_xlabel("time (s)")
        self.ax_tilt.legend(loc="upper right", fontsize=8)
        self.ax_tilt.grid(True, alpha=0.3)
        self.figure.tight_layout()
        self.canvas = FigureCanvasTkAgg(self.figure, master=right)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        self.update_gui()

    def add_zn_slider(self, name, label, value, low, high):
        frame = ttk.Frame(self.left)
        frame.pack(anchor="w")
        ttk.Label(frame, text=label).pack(anchor="w")
        var = tk.DoubleVar(value=value)
        row = ttk.Frame(frame)
        row.pack(anchor="w")
        ttk.Scale(row, from_=low, to=high, variable=var, orient=tk.HORIZONTAL, length=300).pack(side=tk.LEFT)
        entry = make_entry(row, var, low, high)          # type a value instead of dragging
        entry.pack(side=tk.LEFT, padx=6)
        self.sliders[name] = (var, entry)

    # ---- every 50 ms: sliders -> controller, refresh the readouts, and the graph every 100 ms
    def update_gui(self):
        if not self.running:
            self.root.quit()
            return
        self.p_only = self.p_only_var.get()
        self.Kp = self.sliders["Kp"][0].get()
        self.Ki = 0.0 if self.p_only else self.sliders["Ki"][0].get()
        self.Kd = 0.0 if self.p_only else self.sliders["Kd"][0].get()
        self.setpoint = [self.sliders["Setpoint X"][0].get(), self.sliders["Setpoint Y"][0].get()]
        self.enabled = self.enable_var.get()
        for _, entry in self.sliders.values():
            entry.show()
        self.ticks += 1
        if self.ticks % 2 == 0:
            self.refresh_graph()
        self.status_label.config(text=f"State: {self.status}     Kp = {self.Kp:.3f}")
        self.root.after(50, self.update_gui)

    def recent(self, seconds):
        """The last `seconds` of the log while control was on and the ball was seen: arrays t, x, y, tilts, setpoint."""
        rows = self.log[-int(seconds * 40):]          # at most ~40 samples a second
        if len(rows) < 2:
            return None
        data = np.array([[r[T], r[FOUND], r[X], r[Y], r[TILT_X], r[TILT_Y], r[ENABLED]] for r in rows], dtype=float)
        data = data[data[:, 0] >= data[-1, 0] - seconds]
        return data

    def refresh_graph(self):
        data = self.recent(WINDOW_S)
        if data is None:
            return
        t = data[:, 0]
        for line, column in ((self.line_x, 2), (self.line_y, 3)):
            line.set_data(t, data[:, column])            # NaN where the ball was not seen: a gap in the line
        self.line_sx.set_data(t, np.full_like(t, self.setpoint[0]))
        self.line_sy.set_data(t, np.full_like(t, self.setpoint[1]))
        self.line_tx.set_data(t, data[:, 4])
        self.line_ty.set_data(t, data[:, 5])
        self.ax_pos.set_xlim(max(0.0, t[-1] - WINDOW_S), max(WINDOW_S, t[-1]))
        for ax in (self.ax_pos, self.ax_tilt):
            ax.relim()
            ax.autoscale_view(scalex=False)
        self.canvas.draw_idle()
        self.measure()

    def measure(self):
        """Period, size and trend of the oscillation in the last few seconds."""
        data = self.recent(ESTIMATE_S)
        text = "Turn on 'Enable control' and watch the graph."
        self.estimate = None
        if data is not None:
            good = (data[:, 6] == 1) & (data[:, 1] == 1)
            if good.sum() > 20 and data[good, 0][-1] - data[good, 0][0] > 0.8 * ESTIMATE_S:
                best = None
                for column, setpoint in ((2, self.setpoint[0]), (3, self.setpoint[1])):
                    estimate = estimate_oscillation(data[good, 0], data[good, column] - setpoint)
                    if estimate and (best is None or estimate["amplitude_cm"] > best["amplitude_cm"]):
                        best = estimate
                self.estimate = best
                rms = float(np.sqrt(np.mean((data[good, 2] - self.setpoint[0]) ** 2 + (data[good, 3] - self.setpoint[1]) ** 2)))
                if best:
                    text = (f"Period      {best['period_s']:.2f} s   ({best['cycles']} cycles)\n"
                            f"Amplitude   {best['amplitude_cm']:.2f} cm\n"
                            f"Trend       {best['trend']}  (x{best['growth']:.2f})\n"
                            f"RMS error   {rms:.2f} cm (last {ESTIMATE_S:g} s)")
                else:
                    text = f"No oscillation found yet (needs 2+ cycles).\nRMS error   {rms:.2f} cm (last {ESTIMATE_S:g} s)"
            else:
                text = f"Measuring: needs {ESTIMATE_S:g} s of control with the ball in view."
        self.measure_label.config(text=text)

    # ---- the method
    def record_critical(self):
        if not self.estimate:
            self.table_label.config(text="Cannot record: no steady oscillation measured yet.\n"
                                         "Raise Kp (P only) until the ball keeps oscillating.")
            return
        self.kcr, self.pcr = self.Kp, self.estimate["period_s"]
        lines = [f"Kcr = {self.kcr:.3f}   Pcr = {self.pcr:.2f} s   (oscillation was {self.estimate['trend']})",
                 "       Kp      Ki      Kd      Ti      Td"]
        for name, (kp, ki, kd, ti, td) in zn_gains(self.kcr, self.pcr).items():
            ti_text = "  inf" if ti == float("inf") else f"{ti:5.2f}"
            lines.append(f"{name:<4}{kp:7.3f} {ki:7.3f} {kd:7.3f}   {ti_text}  {td:5.2f}")
        self.table_label.config(text="\n".join(lines))
        print("[ZN] " + " | ".join(lines))

    def apply_gains(self, name):
        if self.kcr is None:
            self.table_label.config(text="Record Kcr and Pcr first.")
            return
        kp, ki, kd, _, _ = zn_gains(self.kcr, self.pcr)[name]
        for key, value in (("Kp", kp), ("Ki", ki), ("Kd", kd)):
            var = self.sliders[key][0]
            var.set(min(value, 2.0 if key == "Kd" else 3.0 if key == "Ki" else 1.5))   # the slider range
        self.p_only_var.set(False)
        self.reset_integral()
        print(f"[ZN] Applied {name}: Kp={kp:.3f} Ki={ki:.3f} Kd={kd:.3f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", default=motor_control.COM_PORT)
    ap.add_argument("--dry-run", action="store_true", help="run the camera and GUI without sending to the motors")
    args = ap.parse_args()
    if not os.path.exists(CONFIG_PATH):
        sys.exit(f"{CONFIG_PATH} not found. Run simple_cal.py first.")
    link = motor_control.MotorLink(args.port, args.dry_run)
    try:
        controller = ZieglerNicholsController(link)
    except RuntimeError as error:
        sys.exit(str(error))
    controller.run()


if __name__ == "__main__":
    main()
