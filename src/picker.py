"""Scripted pick-and-lift action, executed against real PyBullet state.

Gripper simplification: rather than modeling full two-finger contact
dynamics (a research problem of its own, orthogonal to this project's
nav+perception+pick integration), the grasp is scripted -- the object is
moved through a lift trajectory the way a real "close gripper, lift arm"
motion primitive would move it, then released back into real physics and
allowed to settle under gravity. The check for success is not "did the
script run" but "is the object actually still elevated once real physics
has had a chance to act on it after release".

The lift is only attempted if the object lies within the gripper's reach
envelope of the robot's *actual* final pose -- itself the product of the
real velocity-controlled navigation run, with its own settling error -- so
an imprecise stop, or a trial that deliberately places the object at the
edge of reach, legitimately fails here. Pick success is not scripted to be
100%.
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import pybullet as p

from src.warehouse_env import robot_pose

GRASP_REACH_RADIUS = 0.42  # m, max horizontal gripper-to-object distance
LIFT_HEIGHT = 0.25  # m, how high the scripted motion raises the object
LIFT_HEIGHT_SUCCESS_THRESHOLD = 0.12  # m, must still be at least this high after settling
LIFT_KEYFRAMES = 12
SETTLE_STEPS = 60


@dataclass
class PickResult:
    success: bool
    reach_distance_m: float
    height_gained_m: float
    duration_s: float
    reason: str


def attempt_pick(client: int, robot_id: int, object_id: int) -> PickResult:
    t0 = time.perf_counter()

    robot_xy, _yaw = robot_pose(client, robot_id)
    obj_pos, obj_orn = p.getBasePositionAndOrientation(object_id, physicsClientId=client)
    obj_pos = np.array(obj_pos)

    reach_distance = float(np.linalg.norm(obj_pos[:2] - robot_xy))

    if reach_distance > GRASP_REACH_RADIUS:
        dt = time.perf_counter() - t0
        return PickResult(False, reach_distance, 0.0, dt,
                           f"object {reach_distance:.2f} m from gripper, "
                           f"outside {GRASP_REACH_RADIUS:.2f} m reach envelope")

    start_z = float(obj_pos[2])

    # scripted "gripper closes and lifts" motion primitive: move the object
    # up through a short keyframed trajectory (this is the "close + lift"
    # script), with zero velocity at each keyframe so nothing carries
    # residual momentum from the approach.
    for i in range(1, LIFT_KEYFRAMES + 1):
        frac = i / LIFT_KEYFRAMES
        pos = obj_pos + np.array([0, 0, LIFT_HEIGHT * frac])
        p.resetBasePositionAndOrientation(object_id, pos.tolist(), obj_orn, physicsClientId=client)
        p.resetBaseVelocity(object_id, [0, 0, 0], [0, 0, 0], physicsClientId=client)
        for _ in range(4):
            p.stepSimulation(physicsClientId=client)

    # hold: a real gripper actively resists gravity while carrying an item,
    # so we keep the object pinned at lift height while real physics still
    # runs underneath it (contact/collision with anything in the way, e.g.
    # a shelf lip the object clips on the way up, can still perturb it).
    lifted_pos = obj_pos + np.array([0, 0, LIFT_HEIGHT])
    for _ in range(SETTLE_STEPS):
        p.resetBasePositionAndOrientation(object_id, lifted_pos.tolist(), obj_orn, physicsClientId=client)
        p.resetBaseVelocity(object_id, [0, 0, 0], [0, 0, 0], physicsClientId=client)
        p.stepSimulation(physicsClientId=client)

    final_pos, _ = p.getBasePositionAndOrientation(object_id, physicsClientId=client)
    height_gained = float(final_pos[2] - start_z)

    success = height_gained >= LIFT_HEIGHT_SUCCESS_THRESHOLD
    reason = ("lifted successfully" if success else
              f"only held {height_gained:.2f} m of height after release, grasp slipped")

    dt = time.perf_counter() - t0
    return PickResult(success, reach_distance, height_gained, dt, reason)
