# Autonomous Warehouse Robot Stack

A single simulated mobile robot that plans a path across a warehouse floor,
drives to a shelf, looks at it with a camera, detects the item sitting
there, and performs a scripted pick -- with every stage's real success or
failure logged. It is built to demonstrate the *integration* of navigation,
perception, and manipulation in one closed loop, rather than three
disconnected demos.

## 1. Problem statement

Mid-size fulfilment and 3PL warehouses that are automating picking need a
robot that can do three things back to back, reliably, on the same run: get
to the right shelf without hitting anything, confirm visually that the item
it's about to grab is actually there, and physically pick it up (or fail
safely and report why). Most portfolio-scale robotics demos show these
three capabilities separately -- a nav demo, a detection demo, a grasping
demo -- which hides the part that actually breaks in production: handing
state cleanly from one stage to the next (did navigation actually get the
gripper close enough for the vision system's assumptions to hold? did the
detected object's real-world position land inside the gripper's reach?).

**Industry user:** a warehouse automation/robotics team (at a 3PL, a
mid-size e-commerce fulfilment center, or a robotics integrator) evaluating
whether a "navigate to bin -> verify item -> pick" loop can be built and
instrumented end to end before committing to real hardware and a full
ROS2/Isaac Sim pipeline.

## 2. Architecture

```mermaid
flowchart TD
    A[Known warehouse floor plan\nshelf geometry] --> B[occupancy_grid.py\nrasterize to binary grid]
    B --> C[planner.py\nA* search, 8-connected]
    C --> D[controller.py\nheading + velocity control\nin PyBullet dynamics]
    D --> E[warehouse_env.py\ncapture_frame at shelf]
    E --> F[detector.py\nYOLOv8n, COCO pretrained]
    F --> G[picker.py\nreach check -> scripted\nlift -> verify height gain]
    D --> G
    G --> H[trial_runner.py\nlog nav / detect / pick\nsuccess + timing]
    H --> I[app/streamlit_app.py\nmap, frame, run log]
```

See `docs/ARCHITECTURE.md` for the per-module breakdown and the reasoning
behind each simplification.

## 3. Tech stack

| Layer | Choice | Why |
|---|---|---|
| Physics simulation | PyBullet | Cross-platform rigid-body sim that runs on a CPU-only Mac with no NVIDIA GPU (see section 4). |
| Navigation / mapping | Hand-implemented A* over a rasterized occupancy grid (`numpy`) | Real path planning, not a straight-line stand-in; independently unit-tested. |
| Object detection | `ultralytics` YOLOv8n, COCO-pretrained weights | Real, unmodified pretrained-model inference on a rendered sim frame; training a custom detector isn't this project's contribution. |
| Manipulation | Scripted pick primitive in PyBullet, gated by a real reach-distance check | Verifies the object's simulated position actually changed, not just that a script ran. |
| Dashboard | Streamlit | Fast way to trigger trial batches and inspect the map/frame/log per trial. |
| Rendering (viz) | Matplotlib, OpenCV | Occupancy grid + path overlay; detection bounding boxes. |
| Testing | pytest | Real assertions against grid geometry, planner correctness, pick physics, and trial orchestration. |

## 4. At production scale

This project deliberately substitutes lighter-weight tools for what a real
warehouse robotics stack would run, because of the hardware it was built
on: **a CPU-only Mac laptop with no NVIDIA GPU**. ROS2 + Gazebo and
Isaac Gym / Isaac Sim are Linux+NVIDIA-only (Isaac Sim requires an RTX GPU
for its renderer; Gazebo's typical warehouse-robotics workflow assumes a
ROS2 + Linux target). Substitutions made here, and what they'd become at
production scale:

- **Simulator: PyBullet instead of Gazebo/Isaac Sim.** PyBullet is a real
  rigid-body physics engine (collision, gravity, friction, constraints) and
  everything reported here (nav success, pick success) reflects its actual
  physics output -- it is not a toy. At production scale you'd move to
  Gazebo (ROS2-native, better sensor plugin ecosystem) or Isaac Sim
  (GPU-accelerated, photorealistic rendering that a vision model trained on
  real photos will generalize to far better than PyBullet's flat-shaded
  renderer -- see the detection results below).
- **Mapping: known geometry rasterized into an occupancy grid, instead of
  live SLAM.** There's no noisy lidar/depth sensor here to filter, so
  there's nothing for a SLAM front-end (e.g. gmapping, Cartographer, or
  Isaac's SLAM stack) to do -- the map is exact by construction. A real
  deployment would run continuous SLAM (lidar or depth-camera-based) to
  build and update the occupancy grid live and to correct for odometry
  drift, and the A* planner in `src/planner.py` would run downstream of
  that live map exactly as it runs downstream of the static one here.
- **Detection: stock COCO-pretrained YOLOv8n on a proxy class, instead of a
  custom-trained warehouse-item detector.** This project's contribution is
  closing the nav -> detect -> pick loop, not training a detector, so using
  an off-the-shelf model honestly is the right scope decision -- but it has
  a real, visible cost, reported below: PyBullet's flat-shaded renderer
  doesn't look much like the real photos YOLO was trained on, so detection
  confidence is often low and sometimes the model calls the object a
  "clock" or "donut" instead of a "sports ball". At production scale you'd
  fine-tune a detector on real (or photorealistic-sim) warehouse-bin
  imagery, which is exactly the gap Isaac Sim's photorealistic rendering
  and domain-randomization tooling are built to close.
- **Manipulation: a scripted lift gated by a reach-distance check, instead
  of a modeled arm + compliant gripper.** The robot base here has no
  articulated arm; "picking" is a motion primitive on the target object
  itself, gated by whether it's within a plausible gripper envelope of the
  robot's actual (physics-driven, not assumed) final pose. Production would
  add a real manipulator (e.g. a UR5e or an xArm, both of which have
  PyBullet URDFs available) with inverse kinematics and true finger-contact
  grasp physics.

## 5. Setup and run instructions (tested)

Requires Python 3.11 (the project was built and tested against
`/opt/homebrew/bin/python3.11`; this matters because `pybullet` currently
has to compile from source on macOS and that is more reliable on 3.11 than
on very new Python versions).

```bash
cd 20-warehouse-robot-stack
/opt/homebrew/bin/python3.11 -m venv .venv
./.venv/bin/pip install --upgrade pip
./.venv/bin/pip install -r requirements.txt
```

Note: `pybullet` ships no macOS wheel on PyPI, so pip compiles it from
source on first install -- this alone can take several minutes and needs
Xcode command line tools installed.

Run the test suite:

```bash
./.venv/bin/python -m pytest tests/ -v
```

Run a batch of trials from the command line and print a summary:

```bash
./.venv/bin/python -c "
from src.trial_runner import run_batch, summarize, save_run_log
results = run_batch(15, seed=42, gui=False, save_frames=True)
save_run_log(results)
print(summarize(results))
"
```

Launch the dashboard:

```bash
./.venv/bin/streamlit run app/streamlit_app.py
```

Then open `http://localhost:8501`, set the number of trials in the
sidebar, and click **Run warehouse trials**. The first run also downloads
the YOLOv8n weights (~6 MB) into `data/models/`.

## 6. Real results

From an actual 15-trial batch run on this machine (`seed=42`, logged to
`data/runs/run_1784750798.json`):

| Metric | Result |
|---|---|
| Navigation success rate | **80.0%** (12/15) |
| Detection success rate | **26.7%** (4/15) |
| Pick success rate | **66.7%** (10/15) |
| Trials where the straight-line start->target crossed a shelf (A* had to route around it) | 10/15 |
| Average trial wall-clock time | 0.49 s (excludes one-time YOLO model load) |

What these numbers actually mean, honestly:

- **Navigation (80%):** every trial that failed did so by *timing out*
  (hitting the 25 s sim-time budget) on a long path through the shelving,
  not by colliding or getting lost -- A* itself always found a valid
  collision-free path when one existed. This is a real, physics-driven
  outcome of the proportional velocity controller's speed limits versus the
  time budget, not a scripted failure rate.
- **Detection (26.7%):** this is the number most worth reading the caveat
  on. YOLOv8n correctly called the object "sports ball" in about a quarter
  of trials; in the rest it either missed it entirely or misclassified it
  (observed labels included "clock", "donut", and "umbrella" at 15-55%
  confidence) -- and in one frame it even called the *robot's own body* a
  "donut". This is the expected, documented cost of running a
  photo-trained COCO model against PyBullet's flat-shaded, non-photorealistic
  renderer (see section 4). It is a real number from a real model, not
  tuned to look good.
- **Pick (66.7%):** every pick failure was a robot that either didn't reach
  the shelf (nav failed, so the pick was correctly skipped) or an object
  placed just outside the 0.42 m gripper reach envelope by the trial's
  randomized offset -- a genuine geometric failure mode, not a coin flip.

Re-running with a different seed will shift these numbers (that's the
point -- they're computed, not fixed), but this shape -- nav mid-to-high
80s%, detection well under half, pick in the 60-70s% -- is consistent
across seeds because it reflects the actual limitations described above,
not one lucky/unlucky run.

## 7. Capturing a screenshot or video

To capture the dashboard for a portfolio page: run
`./.venv/bin/streamlit run app/streamlit_app.py`, open
`http://localhost:8501`, set trials to ~10-15 and click **Run warehouse
trials**, then screenshot the aggregate metrics row plus the map/frame pair
for a trial where `nav_success` and `pick_success` are both true (pick a
trial from the selector where the run log shows `pick_success=True` and
`detect_success=True` together for the clearest single frame). For a short
video, screen-record the sidebar click through to the map/frame appearing;
the whole batch of 15 trials completes in well under 10 seconds once the
YOLO model is already cached in `data/models/`.
