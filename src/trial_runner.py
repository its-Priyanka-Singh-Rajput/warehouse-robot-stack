"""Orchestrates one full nav -> detect -> pick trial, and batches of trials.

Each trial: pick a random free start cell and a random shelf pick location,
plan a path with A*, drive the simulated robot along it, capture a camera
frame at the shelf and run YOLO detection on it, then attempt a scripted
grasp+lift on the (randomly offset) target object. Every stage's real
success/failure and timing is recorded so the aggregate success rates in
the README and the Streamlit dashboard come from actual runs, not from
hand-picked numbers.
"""
from __future__ import annotations

import json
import math
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pybullet as p

from src.controller import NavResult, follow_path
from src.detector import DetectionResult, detect_target
from src.occupancy_grid import SHELF_LOCATIONS, OccupancyGrid, build_occupancy_grid, shelf_location_cell
from src.picker import PickResult, attempt_pick
from src.planner import Cell, astar, path_length_m
from src.warehouse_env import build_scene, capture_frame, connect, disconnect

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
FRAMES_DIR = DATA_DIR / "frames"
RUNS_DIR = DATA_DIR / "runs"

OBJECT_OFFSET_MAX_M = 0.55  # some trials place the item out of comfortable reach


@dataclass
class TrialLog:
    trial_id: int
    start_cell: tuple
    target_label: str
    target_cell: tuple
    straight_line_blocked: bool
    path_found: bool
    path_length_m: float
    straight_line_length_m: float
    nav_success: bool
    nav_time_s: float
    nav_reason: str
    detect_success: bool
    detect_time_s: float
    detect_confidence: float
    pick_success: bool
    pick_time_s: float
    pick_reason: str
    pick_reach_m: float
    total_time_s: float
    frame_path: str


@dataclass
class TrialArtifacts:
    log: TrialLog
    grid: OccupancyGrid
    path_cells: list
    trajectory_xy: list
    frame_rgb: np.ndarray | None
    frame_annotated: np.ndarray | None


def _line_blocked(grid: OccupancyGrid, a: Cell, b: Cell) -> bool:
    """Sample points along the straight cell-to-cell line and check whether
    any of them fall on a blocked cell -- used to report, per trial, whether
    a naive straight-line mover would have failed (so the value of A* is
    visible in the log, not just asserted)."""
    r0, c0 = a
    r1, c1 = b
    steps = max(abs(r1 - r0), abs(c1 - c0), 1)
    for i in range(steps + 1):
        t = i / steps
        r = round(r0 + (r1 - r0) * t)
        c = round(c0 + (c1 - c0) * t)
        if not grid.is_free((r, c)):
            return True
    return False


def run_trial(trial_id: int, rng: random.Random, gui: bool = False,
              save_frame: bool = True) -> TrialArtifacts:
    t0 = time.perf_counter()
    grid = build_occupancy_grid()
    free_cells = grid.free_cells()

    target_label = rng.choice(list(SHELF_LOCATIONS.keys()))
    target_cell = shelf_location_cell(grid, target_label)

    start_cell = rng.choice(free_cells)
    while start_cell == target_cell:
        start_cell = rng.choice(free_cells)

    blocked = _line_blocked(grid, start_cell, target_cell)
    straight_len = math.hypot(target_cell[0] - start_cell[0],
                               target_cell[1] - start_cell[1]) * grid.cell_size

    path = astar(grid, start_cell, target_cell)
    path_found = path is not None
    p_len = path_length_m(grid, path) if path else 0.0

    client = connect(gui=gui)
    start_xy = grid.cell_to_world(*start_cell)
    target_xy = grid.cell_to_world(*target_cell)

    offset_r = rng.uniform(0.0, OBJECT_OFFSET_MAX_M)
    offset_theta = rng.uniform(0, 2 * math.pi)
    object_xy = (target_xy[0] + offset_r * math.cos(offset_theta),
                 target_xy[1] + offset_r * math.sin(offset_theta))

    scene = build_scene(client, start_xy, object_xy)
    for _ in range(30):
        p.stepSimulation(physicsClientId=client)

    trajectory_xy: list = [start_xy]
    if not path_found:
        nav_result = NavResult(False, 0, 0.0, straight_len, "no path found", [start_xy])
    else:
        nav_result = follow_path(client, scene.robot_id, grid, path)
        trajectory_xy = nav_result.trajectory or trajectory_xy

    frame_rgb = None
    frame_annotated = None
    det_result: DetectionResult | None = None
    frame_rel_path = ""
    try:
        frame_rgb = capture_frame(client, look_at_xy=object_xy, cam_xy=target_xy)
        det_result = detect_target(frame_rgb)
    except Exception as exc:  # keep the trial alive even if rendering hiccups
        det_result = DetectionResult(False, [], None, 0.0)

    if nav_result.success:
        pick_result = attempt_pick(client, scene.robot_id, scene.object_id)
    else:
        pick_result = PickResult(False, float("nan"), 0.0, 0.0,
                                  "skipped: robot did not reach the shelf")

    disconnect(client)

    total_time = time.perf_counter() - t0

    if save_frame and frame_rgb is not None:
        FRAMES_DIR.mkdir(parents=True, exist_ok=True)
        from src.detector import draw_boxes
        frame_annotated = draw_boxes(frame_rgb, det_result.detections, det_result.target_detection)
        frame_rel_path = f"data/frames/trial_{trial_id:03d}.png"
        try:
            import cv2
            bgr = frame_annotated[:, :, ::-1]
            cv2.imwrite(str(DATA_DIR.parent / frame_rel_path), bgr)
        except Exception:
            frame_rel_path = ""

    log = TrialLog(
        trial_id=trial_id,
        start_cell=start_cell,
        target_label=target_label,
        target_cell=target_cell,
        straight_line_blocked=blocked,
        path_found=path_found,
        path_length_m=round(p_len, 2),
        straight_line_length_m=round(straight_len, 2),
        nav_success=nav_result.success,
        nav_time_s=round(nav_result.sim_time_s, 2),
        nav_reason=nav_result.reason,
        detect_success=det_result.success,
        detect_time_s=round(det_result.inference_time_s, 3),
        detect_confidence=round(det_result.target_detection.confidence, 3) if det_result.target_detection else 0.0,
        pick_success=pick_result.success,
        pick_time_s=round(pick_result.duration_s, 2),
        pick_reason=pick_result.reason,
        pick_reach_m=round(pick_result.reach_distance_m, 2) if pick_result.reach_distance_m == pick_result.reach_distance_m else -1.0,
        total_time_s=round(total_time, 2),
        frame_path=frame_rel_path,
    )

    return TrialArtifacts(log=log, grid=grid, path_cells=path or [],
                           trajectory_xy=trajectory_xy, frame_rgb=frame_rgb,
                           frame_annotated=frame_annotated)


def run_batch(n_trials: int, seed: int = 42, gui: bool = False,
              save_frames: bool = True) -> list[TrialArtifacts]:
    rng = random.Random(seed)
    results = []
    for i in range(n_trials):
        results.append(run_trial(i, rng, gui=gui, save_frame=save_frames))
    return results


def save_run_log(results: list[TrialArtifacts], path: Path | None = None) -> Path:
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    path = path or RUNS_DIR / f"run_{int(time.time())}.json"
    payload = [asdict(r.log) for r in results]
    path.write_text(json.dumps(payload, indent=2))
    return path


def summarize(results: list[TrialArtifacts]) -> dict:
    n = len(results)
    if n == 0:
        return {}
    nav_ok = sum(1 for r in results if r.log.nav_success)
    det_ok = sum(1 for r in results if r.log.detect_success)
    pick_ok = sum(1 for r in results if r.log.pick_success)
    obstructed = sum(1 for r in results if r.log.straight_line_blocked)
    return {
        "n_trials": n,
        "nav_success_rate": round(nav_ok / n, 3),
        "detect_success_rate": round(det_ok / n, 3),
        "pick_success_rate": round(pick_ok / n, 3),
        "trials_with_blocked_straight_line": obstructed,
        "avg_total_time_s": round(sum(r.log.total_time_s for r in results) / n, 2),
    }
