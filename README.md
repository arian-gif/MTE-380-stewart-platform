# Stewart platform

## Setup (Windows)

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Run

| Command | What it does |
|---|---|
| `python stewart_kinematics.py` | Prints motor angles for a few tilts, with a forward-kinematics check |
| `python stewart_animation.py` | Writes `static_configs.png`, `animation_frames.png`, `stewart_animation.gif` |
| `python platform_control.py --dry-run` | Type `alpha beta` (deg, 80..100, level = 90 90); computes and sends all 3 motor angles (use `--port COMx` on hardware) |
| `python ball_tracking/simple_cal.py` | Camera calibration for the plate: click the ball and press `c`, size the circle with `+`/`-` (`[`/`]` big steps) and move the plate to fit it, press `g`, then `s` to save `config.json` (`l` levels the platform, `r` redoes the circle) |
| `python ball_tracking/ball_detection.py` | Live test of ball tracking; shows the ball's x, y (mm from the plate centre) and velocity (mm/s) once calibrated; press `q` to save `ball_tracking/tracks/ball_track_<date>.csv` + `.png` and show position-time and velocity-time graphs |
| `python ball_tracking/basic_controller.py --dry-run` | PID ball-balancing controller: camera -> ball x, y and velocity -> PID per axis -> plate tilt -> servos. GUI sliders for Kp, Ki, Kd and the x/y setpoint; tick "Enable control" to start. Drop `--dry-run` to move the real platform. When you stop, each run is saved as `ball_tracking/tuning_runs/csv/run_<date>_<time>.csv` (all logged values) and `ball_tracking/tuning_runs/plots/run_<date>_<time>.png` (position, setpoint and tilt plots) with matching names. The **Plot results** button also shows the plot |
| `python ball_tracking/ziegler_nichols.py` | Ziegler-Nichols tuning (second method) on the real platform: P-only control to the centre with a live graph; it measures the oscillation period, size and trend as you raise Kp, **Record Kcr and Pcr** gives the P / PI / PID gains (Table 8-2) and **Apply** puts them on the sliders |
| `python ball_tracking/basic_controller_overshoot.py` | The same controller window, starting in Trajectory to centre with no shape and Ki 0.5, for measuring the overshoot of a move to the centre; **Record run (overshoot)** appends the run's settings and maximum overshoot to `tuning_runs/overshoot_results.csv` |
| `python ball_tracking/basic_controller_compare.py` | The controller window set up to compare the methods on moves to the target: **Plot errors** shows the latest trial, **Record trial** adds pointwise and cross-track RMS, time to target, overshoot and final distance to `tuning_runs/method_comparison.csv` and prints the means per method |
| `python ball_tracking/run_session.py` | A session of 20 runs on the real platform (`--runs N`). **Start run** turns control on, **End run** turns it off, scores it (pointwise and cross-track RMS and max) and adds a row with the settings used to `run_results/results.csv`, then commits that CSV to the git branch `run-results` without touching your current branch (nothing is pushed; `--no-commit` skips git). Change any parameter between runs. |
| `python ball_tracking/error_reduction.py` | Measures the pointwise and cross-track tracking errors of the shapes and the path to the centre in simulation, then reduces them with an iterative tuning loop (Kp, Ki, Kd, feedforward; path speed swept separately); tables, CSV and plots in `ball_tracking/error_reduction/`. `--quick` is a fast run |
| `python ball_tracking/trajectory_study.py` | Simulation study of the three ways to move the ball to the target (step, trajectory, trajectory + replanning), each with and without acceleration feedforward: plots, tables and `results.csv` in `ball_tracking/trajectory_study/`. `--quick` is a fast run; `--csv ball_tracking/tuning_runs/csv/run_xxx.csv` scores a run recorded on the real platform |
| `python digital_twin/twin_gui.py` | The digital twin: a simulated platform with sliders for the method, shape, gains, ball start and the platform's friction, camera delay and noise, so anyone can run their own simulation. See `digital_twin/README.md` (also `run_twin.py` for the command line and `compare_real.py` to put a real run next to the twin) |
| `python motor_control.py 1 90 --dry-run` | Shows the command that would be sent to motor 1 (no hardware) |
| `python motor_control.py 1 90 --port COMx` | Moves motor 1 to 90 deg |

## Files

- `functions.py` — slide forward/inverse kinematics for the three actuators
- `stewart_kinematics.py` — platform angles (alpha, beta) -> motor angles, following the "Platform Angle Control" notes
- `stewart_animation.py` — plots and GIF
- `motor_control.py` + `arduino/motor_control.ino` — move one motor at a time, and the quiet batch commands used by the controller. The sketch (version "v2") has a safety timeout: once the controller has told it the level pose, it goes there if commands stop for 0.5 s. **Re-upload the sketch whenever it changes**; the controller warns if the board still has an old version.
- `digital_twin/` — simulated platform for running your own experiments (GUI, command line, real-vs-twin comparison)
- `ball_tracking/` — camera and control (run from anywhere; they find their own `config.json`)
  - `simple_cal.py` — calibration, writes `config.json` (ball colour, plate centre and scale)
  - `ball_detection.py` — ball detector, `BallTracker` (alpha-beta position and velocity), CSV and plots
  - `basic_controller.py` — the PID controller. GUI **Method**: Step (aim straight at the target), Trajectory (a smooth Hermite path planned when the move starts) or Trajectory + replanning (replanned from the measured state every few tenths of a second) or Trajectory to centre (straight to the target at a cruise speed, slowing down smoothly as it gets close; the Method tab shows the cruise speed, where the slowing starts and the error (default 3 cm, 0 = never) above which it replans from the measured state); plus move duration, replan interval and an acceleration feedforward slider (0 = PID only). Changing the target slider, or pressing **Restart move**, starts a new move from where the ball is. The **Path** tab sends the ball round a shape centred on the target instead of stopping there: line, triangle, square (corner to corner, one move per side), circle or infinity sign (continuous, with a lap time); the shape is drawn on the camera view and as an x-y plot in the run's PNG. The **Visualize error** button levels the platform, prints and plots the two tracking errors of the run (pointwise: ball vs planned position at the same time; cross-track: ball vs planned path) with their RMS values, and saves it as `tuning_runs/plots/<run>_error.png`
  - `pid.py` — the PID for one axis (P on position error, D on velocity error, anti-windup)
  - `trajectory.py` — the Hermite path, the feasible-duration search, the planners (step, trajectory, replanning, to centre) and `ShapePlanner` (shapes round the target)
  - `metrics.py` — settling time, overshoot, RMS tracking error, cross-track error, final accuracy, effort
  - `trajectory_study.py` — the simulation study and the scorer for real runs
  - `trajectory_study/REPORT.md` — what the study found

## TODO

- COM port is set to `COM5` (Arduino Mega 2560, `COM_PORT` in `motor_control.py`); it can change if you use a different USB port.
- Hardware is an Adafruit 16-channel PWM/Servo shield (I2C): servo channels in the `.ino` (`MOTOR_CHANNELS`, currently 15, 14, 13) are placeholders, and the pulse range (`MIN_US`/`MAX_US`) needs calibrating. Install the "Adafruit PWM Servo Driver Library" in the Arduino IDE.
- The shield needs its own 5-6 V supply for the servos (screw terminal); the Arduino's 5 V cannot power them.
- Motors are assumed to be hobby servos.
- Calibrate motor angle zero (level platform is theta = 0, link horizontal) against the real servos.
- Controller: with the ball on the plate, check the tilt directions (`TILT_SIGN_X` / `TILT_SIGN_Y` in `ball_tracking/basic_controller.py`; flip one if the ball runs away along that axis), then tune Kp, then Kd, then a little Ki. The default gains (Kp 0.75, Ki 0, Kd 0.35) are a physics-based first guess, not tuned on hardware.
