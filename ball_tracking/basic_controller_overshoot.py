"""The basic controller with defaults for measuring the overshoot of a move to the centre.

    python basic_controller_overshoot.py             # real hardware
    python basic_controller_overshoot.py --dry-run   # camera and GUI, nothing sent to the motors

It is the same controller and window as basic_controller.py (same code: this file only changes the starting
values), but it starts in "Trajectory to centre" with no shape, so you place the ball away from the centre, tick
"Enable control" and read the overshoot line. "Record run (overshoot)" adds a row to
tuning_runs/overshoot_results.csv (run, gains, method, feedforward, path, radius, lap time, maximum overshoot and the
centre-method settings). The error defaults (circle path) stay in basic_controller.py.

Starting values (change them in the window, or here):
    method  Trajectory to centre, cruise 8 cm/s, slow down over the last 4 cm, replan when 3 cm off the plan
    PID     Kp 0.65, Ki 0.75, Kd 0.5   (measured overshoot: Ki 0.05 to 0.25 about 1.7 cm, Ki 0.5 about 0.9, Ki 0.75 about 0.6)
    feedforward 0.25, path none
"""
import argparse
import os
import sys

from basic_controller import CONFIG_PATH, StewartBallController   # first: it adds the parent folder to sys.path

import motor_control   # noqa: E402


class OvershootController(StewartBallController):
    def __init__(self, link, config_file=CONFIG_PATH):
        super().__init__(link, config_file)
        self.method = "center"
        self.shape = "none"
        self.Kp, self.Ki, self.Kd = 0.65, 0.75, 0.5
        self.feedforward = 0.25
        self.cruise_speed, self.slow_distance, self.replan_error = 8.0, 4.0, 3.0
        self.setpoint = [0.0, 0.0]
        self.planner = self.new_planner()
        self.reset_overshoot()

    def create_gui(self):
        super().create_gui()
        self.root.title("Stewart Platform PID Controller - overshoot")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", default=motor_control.COM_PORT)
    ap.add_argument("--dry-run", action="store_true", help="run the camera and GUI without sending to the motors")
    args = ap.parse_args()

    if not os.path.exists(CONFIG_PATH):
        sys.exit(f"{CONFIG_PATH} not found. Run simple_cal.py first.")
    link = motor_control.MotorLink(args.port, args.dry_run)
    try:
        controller = OvershootController(link)
    except RuntimeError as error:
        sys.exit(str(error))
    controller.run()


if __name__ == "__main__":
    main()
