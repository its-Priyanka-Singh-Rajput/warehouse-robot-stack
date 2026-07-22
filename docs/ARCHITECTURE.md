# Architecture

## Overview

The stack closes three robotics capabilities into a single simulated robot
run rather than three standalone demos: mapping/planning, perception, and
manipulation share one PyBullet scene and one trial log.

```
                 ┌─────────────────────────┐
                 │   Known warehouse floor  │
                 │   plan (shelf geometry)  │
                 └────────────┬─────────────┘
                              │
                              v
                 ┌─────────────────────────┐
                 │  occupancy_grid.py       │
                 │  rasterize shelves into  │
                 │  a binary grid           │
                 └────────────┬─────────────┘
                              │
                              v
                 ┌─────────────────────────┐
                 │  planner.py              │
                 │  A* over the grid        │
                 │  (8-connected, octile h) │
                 └────────────┬─────────────┘
                              │ waypoints
                              v
                 ┌─────────────────────────┐
                 │  controller.py           │
                 │  proportional heading +  │
                 │  velocity control in     │
                 │  PyBullet dynamics       │
                 └────────────┬─────────────┘
                              │ robot at shelf
                              v
                 ┌─────────────────────────┐        ┌──────────────────┐
                 │  warehouse_env.py        │───────>│  detector.py      │
                 │  capture_frame()         │ frame  │  YOLOv8n (COCO)   │
                 └────────────┬─────────────┘        └────────┬──────────┘
                              │                                │ target found?
                              v                                v
                 ┌─────────────────────────────────────────────────────┐
                 │  picker.py                                          │
                 │  reach check -> constraint-based grasp -> lift ->   │
                 │  verify object z actually increased                 │
                 └────────────┬─────────────────────────────────────────┘
                              │
                              v
                 ┌─────────────────────────┐
                 │  trial_runner.py         │
                 │  logs nav/detect/pick    │
                 │  success + timing        │
                 └────────────┬─────────────┘
                              │
                              v
                 ┌─────────────────────────┐
                 │  app/streamlit_app.py    │
                 │  map, frame, run log     │
                 └─────────────────────────┘
```

## Module responsibilities

| Module | Responsibility |
|---|---|
| `src/occupancy_grid.py` | Defines the warehouse floor plan (shelf boxes, named shelf pick locations) and rasterizes it into a binary occupancy grid with world<->cell coordinate conversion. |
| `src/planner.py` | A* search over the occupancy grid (8-connected, octile heuristic, corner-cut prevention). Pure grid algorithm, no PyBullet dependency, independently unit-tested. |
| `src/warehouse_env.py` | Builds the PyBullet scene per trial (floor, shelf collision/visual bodies, cylinder robot base, target object), and renders camera frames. |
| `src/controller.py` | Drives the robot body through the planned waypoints with heading-proportional + capped-velocity control, stepping real physics rather than teleporting. Reports nav success/failure/timing. |
| `src/detector.py` | Wraps a pretrained YOLOv8n (ultralytics) to detect the target COCO class in a captured frame; draws boxes for the UI. |
| `src/picker.py` | Scripted grasp: reach-envelope check against the robot's *actual* final pose, then a force-limited PyBullet constraint drives a kinematic gripper anchor upward; success requires a measured height gain, not an assumption. |
| `src/trial_runner.py` | Orchestrates one full trial (env setup -> nav -> detect -> pick -> teardown), and batches of trials with an aggregate summary. |
| `src/viz.py` | Matplotlib rendering of the occupancy grid with the planned path and the actual executed trajectory overlaid, for the dashboard. |
| `app/streamlit_app.py` | Dashboard: run N trials, inspect the map/frame/log per trial, see aggregate success rates. |

## Design choices and their trade-offs

- **Occupancy grid built from known geometry, not sensor sweeps.** This
  project treats the warehouse layout as known ahead of time (as many real
  deployments do -- a facility's shelf layout is usually surveyed once at
  install time), so the "mapping" step is a direct rasterization rather than
  a SLAM front-end fusing noisy lidar returns. The planning and navigation
  loop downstream is real, not stubbed.
- **A* is hand-implemented**, not a call into a planning library, so path
  quality and correctness (no diagonal corner-cutting through shelf
  corners, admissible heuristic) are directly testable.
- **Grasp = force-limited constraint, not full finger contact.** Modeling
  compliant two-finger grasp dynamics accurately is a research problem on
  its own and orthogonal to this project's contribution (closing
  nav+perception+manipulation into one loop). The reach-envelope gate and
  the finite constraint force mean a pick can still genuinely fail.
- **Detection uses a stock pretrained model on a proxy COCO class**
  ("sports ball" standing in for a warehouse bin item) rather than a
  custom-trained detector, because training a bespoke detector isn't this
  project's novel contribution either. See the README for the full
  rationale and its limits.
