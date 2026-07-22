"""Waypoint-following controller for the simulated robot base.

Takes the discrete grid path from planner.astar() and drives the PyBullet
robot body through it using simple proportional heading + velocity control,
stepping real physics (gravity, friction, collision) rather than teleporting
the robot along the path.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pybullet as p

from src.occupancy_grid import OccupancyGrid
from src.planner import Cell
from src.warehouse_env import robot_pose

MAX_LINEAR_SPEED = 1.4  # m/s
MAX_ANGULAR_SPEED = 3.0  # rad/s
WAYPOINT_TOLERANCE = 0.14  # m
GOAL_TOLERANCE = 0.18  # m
CONTROL_HZ = 30
SIM_SUBSTEPS_PER_CONTROL = int(round((1 / CONTROL_HZ) / (1 / 240.0)))


@dataclass
class NavResult:
    success: bool
    steps_taken: int
    sim_time_s: float
    final_pos_error_m: float
    reason: str
    trajectory: list  # list of (x, y) actually visited


def _angle_diff(a: float, b: float) -> float:
    d = a - b
    return (d + math.pi) % (2 * math.pi) - math.pi


def follow_path(client: int, robot_id: int, grid: OccupancyGrid, path: list[Cell],
                 max_time_s: float = 25.0) -> NavResult:
    """Drive robot_id through the world waypoints for `path`.

    Returns success if the robot's final position lands within
    GOAL_TOLERANCE of the last waypoint before max_time_s of sim time
    elapses. This can genuinely fail (timeout) if the path is very long
    relative to the time budget or the robot gets deflected off course.
    """
    waypoints = [grid.cell_to_world(r, c) for r, c in path]
    trajectory = []
    max_steps = int(max_time_s * CONTROL_HZ)
    wp_idx = 1 if len(waypoints) > 1 else 0  # skip start cell itself

    steps = 0
    while steps < max_steps:
        pos, yaw = robot_pose(client, robot_id)
        trajectory.append((float(pos[0]), float(pos[1])))

        target = np.array(waypoints[wp_idx])
        to_target = target - pos
        dist = float(np.linalg.norm(to_target))

        is_final = wp_idx == len(waypoints) - 1
        tol = GOAL_TOLERANCE if is_final else WAYPOINT_TOLERANCE
        if dist < tol:
            if is_final:
                return NavResult(True, steps, steps / CONTROL_HZ, dist,
                                  "reached goal", trajectory)
            wp_idx += 1
            continue

        desired_yaw = math.atan2(to_target[1], to_target[0])
        yaw_err = _angle_diff(desired_yaw, yaw)

        angular = np.clip(2.5 * yaw_err, -MAX_ANGULAR_SPEED, MAX_ANGULAR_SPEED)
        # slow down the forward speed while turning sharply so the robot
        # doesn't clip shelf corners while re-orienting
        forward = MAX_LINEAR_SPEED * max(0.0, 1.0 - abs(yaw_err) / (math.pi / 2))
        forward = min(forward, MAX_LINEAR_SPEED, dist * 2.0)

        vx = forward * math.cos(yaw)
        vy = forward * math.sin(yaw)
        p.resetBaseVelocity(robot_id, linearVelocity=[vx, vy, 0],
                             angularVelocity=[0, 0, angular],
                             physicsClientId=client)

        for _ in range(SIM_SUBSTEPS_PER_CONTROL):
            p.stepSimulation(physicsClientId=client)
        steps += 1

    pos, _ = robot_pose(client, robot_id)
    final_err = float(np.linalg.norm(pos - np.array(waypoints[-1])))
    return NavResult(False, steps, steps / CONTROL_HZ, final_err,
                      "timed out before reaching goal", trajectory)
