"""Ziegler-Nichols maths shared by the real-platform GUI and the digital twin (no hardware or GUI imports)."""
import numpy as np


def estimate_oscillation(t, e, min_amplitude_cm=0.2):
    """Period, size and trend of an oscillating error signal.

    t in seconds, e the error in cm. The period is the median time between upward zero crossings (of the
    signal with its mean removed). Returns None if there are fewer than 2 full cycles, else a dict with
    period_s, amplitude_cm (half the peak-to-peak of the last cycles), cycles and trend: growth is the size of the
    second half of the window divided by the first half ("growing" above 1.15, "dying out" below 0.85).
    """
    t, e = np.asarray(t, float), np.asarray(e, float)
    if len(t) < 20:
        return None
    e = e - e.mean()
    if np.ptp(e) / 2 < min_amplitude_cm:
        return None
    up = np.where((e[:-1] < 0) & (e[1:] >= 0))[0]
    if len(up) < 3:
        return None
    crossings = t[up] + (t[up + 1] - t[up]) * (-e[up]) / (e[up + 1] - e[up])
    period = float(np.median(np.diff(crossings)))
    half = len(e) // 2
    first, second = np.ptp(e[:half]) / 2, np.ptp(e[half:]) / 2
    growth = second / first if first > 1e-6 else float("inf")
    trend = "growing" if growth > 1.15 else "dying out" if growth < 0.85 else "steady"
    return {"period_s": period, "amplitude_cm": float(np.ptp(e[half:]) / 2), "cycles": len(up) - 1,
            "growth": growth, "trend": trend}


def zn_gains(kcr, pcr):
    """Table 8-2 gains for P, PI and PID as {name: (Kp, Ki, Kd, Ti, Td)} in this controller's units."""
    rows = {}
    rows["P"] = (0.5 * kcr, 0.0, 0.0, float("inf"), 0.0)
    kp, ti = 0.45 * kcr, pcr / 1.2
    rows["PI"] = (kp, kp / ti, 0.0, ti, 0.0)
    kp, ti, td = 0.6 * kcr, 0.5 * pcr, 0.125 * pcr
    rows["PID"] = (kp, kp / ti, kp * td, ti, td)
    return rows
