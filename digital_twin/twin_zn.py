"""Ziegler-Nichols tuning (second method) on the digital twin: no hardware, runs instantly.

    python digital_twin/twin_zn.py

The same steps as ball_tracking/ziegler_nichols.py, but the ball is simulated:
  1. P only (Ki = Kd = 0): raise Kp until the oscillation stops dying out (trend "steady"). Kcr is small
     (about 0.1 to 0.3) and just above it the ball oscillates wider and wider until it leaves the plate. The graph updates when you
     let go of a slider (or type a value and press Enter).
  2. "Record Kcr and Pcr" takes the current Kp as Kcr and the measured period as Pcr, and shows the P / PI / PID
     gains of Table 8-2 (Kp, Ti, Td; this controller's Ki = Kp / Ti and Kd = Kp * Td).
  3. "Apply P / PI / PID" puts them on the sliders; the graph then shows that controller bringing the ball in.
"Find Kcr automatically" scans Kp upwards for the first oscillation that stops dying out and refines it, so you can see
what to expect before you try the real platform. The platform numbers (friction, servo lag, camera delay,
noise) are assumptions: change them to match what you measure.
"""
import tkinter as tk
from tkinter import ttk

import numpy as np
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

from twin import Settings, run
from slider_entry import make_entry          # twin.py has put ball_tracking/ on the path
from zn_tools import estimate_oscillation, zn_gains

ESTIMATE_S = 8.0       # the last seconds of the run used to measure the oscillation
ZERO_BIAS = (0.0, 0.0)
# (key, label, low, high, integer, default)
SLIDERS = [("kp", "Kp (deg per cm)", 0.0, 1.5, False, 0.1),
           ("ki", "Ki (used when 'P only' is off)", 0.0, 3.0, False, 0.0),
           ("kd", "Kd (used when 'P only' is off)", 0.0, 2.0, False, 0.0),
           ("start", "Ball starts this far from the centre (cm)", 1.0, 12.0, False, 4.0),
           ("seconds", "Run length (s)", 15.0, 60.0, False, 30.0),
           ("friction", "Rolling friction (1/s)", 0.0, 2.0, False, 0.3),
           ("servo_tau", "Servo lag (s)", 0.01, 0.3, False, 0.05),
           ("camera_delay_frames", "Camera delay (frames of 33 ms)", 0, 10, True, 3),
           ("noise_cm", "Camera noise (cm)", 0.0, 0.5, False, 0.05)]


class TwinZn:
    def __init__(self):
        self.root = tk.Tk()
        self.root.title("Ziegler-Nichols on the digital twin")
        self.root.geometry("1280x780")
        self.vars, self.entries = {}, {}
        self.kcr = self.pcr = self.estimate = None
        self.result = None

        left = ttk.Frame(self.root)
        left.pack(side=tk.LEFT, fill=tk.Y, padx=8, pady=6)
        right = ttk.Frame(self.root)
        right.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)
        for key, label, low, high, integer, default in SLIDERS:
            frame = ttk.Frame(left)
            frame.pack(anchor="w")
            ttk.Label(frame, text=label).pack(anchor="w")
            row = ttk.Frame(frame)
            row.pack(anchor="w")
            var = tk.DoubleVar(value=default)
            scale = ttk.Scale(row, from_=low, to=high, variable=var, orient=tk.HORIZONTAL, length=300,
                              command=lambda _v, k=key: self.entries[k].show())
            scale.pack(side=tk.LEFT)
            scale.bind("<ButtonRelease-1>", lambda event: self.run_once())
            entry = make_entry(row, var, low, high, integer=integer, on_commit=self.run_once)
            entry.pack(side=tk.LEFT, padx=6)
            self.vars[key], self.entries[key] = var, entry
            if key == "kd":
                self.p_only = tk.BooleanVar(value=True)
                ttk.Checkbutton(left, text="P only (Ki = Kd = 0)", variable=self.p_only,
                                command=self.run_once).pack(anchor="w")

        buttons = ttk.Frame(left)
        buttons.pack(anchor="w", pady=6)
        ttk.Button(buttons, text="Run", command=self.run_once).pack(side=tk.LEFT, padx=2)
        ttk.Button(buttons, text="Record Kcr and Pcr", command=self.record).pack(side=tk.LEFT, padx=2)
        ttk.Button(buttons, text="Find Kcr automatically", command=self.find_kcr).pack(side=tk.LEFT, padx=2)
        self.measure_label = tk.Label(left, text="", justify="left", anchor="w", font=("Consolas", 10))
        self.measure_label.pack(anchor="w", fill=tk.X)
        self.table_label = tk.Label(left, text="Kcr and Pcr not recorded yet.", justify="left", anchor="w",
                                    font=("Consolas", 10))
        self.table_label.pack(anchor="w", fill=tk.X, pady=4)
        apply_row = ttk.Frame(left)
        apply_row.pack(anchor="w")
        for name in ("P", "PI", "PID"):
            ttk.Button(apply_row, text=f"Apply {name}", command=lambda n=name: self.apply(n)).pack(side=tk.LEFT, padx=2)

        self.figure = Figure(figsize=(8, 6.5))
        self.canvas = FigureCanvasTkAgg(self.figure, master=right)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        self.run_once()

    def get(self, key):
        value = self.vars[key].get()
        return int(round(value)) if key == "camera_delay_frames" else float(value)

    def settings(self, kp=None):
        p_only = self.p_only.get()
        return Settings(method="step", shape="none", start=(self.get("start"), 0.0), seconds=self.get("seconds"),
                        kp=self.get("kp") if kp is None else kp, ki=0.0 if p_only else self.get("ki"),
                        kd=0.0 if p_only else self.get("kd"), feedforward=0.0, friction=self.get("friction"),
                        servo_tau=self.get("servo_tau"), camera_delay_frames=self.get("camera_delay_frames"),
                        noise_cm=self.get("noise_cm"))

    @staticmethod
    def measure_run(result):
        """Oscillation of the last ESTIMATE_S seconds of a run, up to the moment the ball left the plate if it did (None if too still)."""
        if len(result.t) < 50:
            return None
        # the last ESTIMATE_S seconds before the end of the run (or before the ball left the plate)
        late = result.t >= max(result.t[-1] - ESTIMATE_S, 1.0)
        best = None
        for series in (result.x, result.y):
            estimate = estimate_oscillation(result.t[late], series[late])
            if estimate and (best is None or estimate["amplitude_cm"] > best["amplitude_cm"]):
                best = estimate
        return best

    def run_once(self):
        s = self.settings()
        self.result = run(s)
        self.estimate = self.measure_run(self.result)
        self.draw(s)

    def draw(self, s):
        r = self.result
        self.figure.clear()
        ax = self.figure.add_subplot(2, 1, 1)
        tilt = self.figure.add_subplot(2, 1, 2, sharex=ax)
        ax.plot(r.t, r.x, label="ball x", linewidth=1.6)
        ax.plot(r.t, r.y, label="ball y", linewidth=1.6)
        ax.axhline(0, color="k", linestyle="--", alpha=0.5, label="setpoint")
        ax.axvspan(r.t[-1] - ESTIMATE_S, r.t[-1], color="gray", alpha=0.12, label="used for the measurement")
        ax.set_ylabel("position (cm)")
        ax.set_title(f"Kp {s.kp:.3f}  Ki {s.ki:.3f}  Kd {s.kd:.3f}" + ("   BALL LEFT THE PLATE" if r.fell else ""))
        ax.legend(loc="upper right", fontsize=8)
        ax.grid(True, alpha=0.3)
        tilt.plot(r.t, r.tilt_x, label="tilt x")
        tilt.plot(r.t, r.tilt_y, label="tilt y")
        tilt.set_ylabel("tilt command (deg)")
        tilt.set_xlabel("time (s)")
        tilt.legend(loc="upper right", fontsize=8)
        tilt.grid(True, alpha=0.3)
        self.figure.tight_layout()
        self.canvas.draw_idle()
        e = self.estimate
        if e:
            text = (f"Period      {e['period_s']:.2f} s   ({e['cycles']} cycles)\n"
                    f"Amplitude   {e['amplitude_cm']:.2f} cm\nTrend       {e['trend']}  (x{e['growth']:.2f})")
        else:
            text = "No oscillation in the last 8 s (it settled, or left the plate too soon)."
        self.measure_label.config(text=text)

    # ---- the method
    def record(self):
        if not self.estimate:
            self.table_label.config(text="Cannot record: no oscillation measured.\nRaise Kp (P only) until it keeps oscillating.")
            return
        self.kcr, self.pcr = self.get("kp"), self.estimate["period_s"]
        lines = [f"Kcr = {self.kcr:.3f}   Pcr = {self.pcr:.2f} s   (oscillation was {self.estimate['trend']})",
                 "       Kp      Ki      Kd      Ti      Td"]
        for name, (kp, ki, kd, ti, td) in zn_gains(self.kcr, self.pcr).items():
            ti_text = "  inf" if ti == float("inf") else f"{ti:5.2f}"
            lines.append(f"{name:<4}{kp:7.3f} {ki:7.3f} {kd:7.3f}   {ti_text}  {td:5.2f}")
        self.table_label.config(text="\n".join(lines))

    def apply(self, name):
        if self.kcr is None:
            self.table_label.config(text="Record Kcr and Pcr first.")
            return
        kp, ki, kd, _, _ = zn_gains(self.kcr, self.pcr)[name]
        for key, value, top in (("kp", kp, 3.0), ("ki", ki, 3.0), ("kd", kd, 2.0)):
            self.vars[key].set(min(value, top))
            self.entries[key].show(force=True)
        self.p_only.set(False)
        self.run_once()

    def find_kcr(self):
        """Smallest Kp (P only) with a steady oscillation: scan upwards, then bisect the last step."""
        def steady(kp):
            result = run(self.settings(kp=kp))
            e = self.measure_run(result)
            return bool(e) and e["growth"] >= 1.0

        self.p_only.set(True)
        low = high = None
        step = 0.02
        for kp in np.arange(step, 1.51, step):
            if steady(kp):
                low, high = max(kp - step, 0.0), kp
                break
        if high is None:
            self.table_label.config(text="No growing oscillation up to Kp = 1.5.\nThe platform model is very damped or delayless.")
            return
        for _ in range(7):
            mid = (low + high) / 2
            low, high = (low, mid) if steady(mid) else (mid, high)
        self.vars["kp"].set(high)
        self.entries["kp"].show(force=True)
        self.run_once()
        self.record()


if __name__ == "__main__":
    TwinZn().root.mainloop()
