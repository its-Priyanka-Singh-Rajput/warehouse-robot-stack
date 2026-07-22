"""PyBullet warehouse scene: floor, shelves, mobile robot base, target object.

Runs headless (p.DIRECT) so it works the same in tests, the trial runner, and
inside a Streamlit process with no display attached. Physics substitution
choice (PyBullet instead of Gazebo/Isaac Sim) is explained in the README --
short version: this is a CPU-only Mac with no NVIDIA GPU, and PyBullet is the
one major rigid-body sim that runs cross-platform without one.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pybullet as p
import pybullet_data

from src.occupancy_grid import SHELF_HEIGHT, SHELVES

ROBOT_BASE_RADIUS = 0.22
ROBOT_BASE_HEIGHT = 0.30
ROBOT_START_Z = ROBOT_BASE_HEIGHT / 2 + 0.02

TARGET_OBJECT_URDF = "soccerball.urdf"
TARGET_OBJECT_SCALE = 0.18  # shrink the stock ball down to a "bin item" size
TARGET_OBJECT_REST_Z = 0.22  # resting height once scaled+dropped


@dataclass
class SceneHandles:
    client: int
    plane_id: int
    shelf_ids: list
    robot_id: int
    object_id: int


def connect(gui: bool = False) -> int:
    mode = p.GUI if gui else p.DIRECT
    client = p.connect(mode)
    p.setAdditionalSearchPath(pybullet_data.getDataPath(), physicsClientId=client)
    return client


def build_scene(client: int, robot_start_xy: tuple[float, float],
                 object_xy: tuple[float, float]) -> SceneHandles:
    """Construct floor + shelves + robot + target object for one trial."""
    p.resetSimulation(physicsClientId=client)
    p.setGravity(0, 0, -9.81, physicsClientId=client)
    p.setTimeStep(1.0 / 240.0, physicsClientId=client)

    plane_id = p.loadURDF("plane.urdf", physicsClientId=client)

    shelf_ids = []
    for (x_min, y_min, x_max, y_max) in SHELVES:
        cx = (x_min + x_max) / 2
        cy = (y_min + y_max) / 2
        hx = (x_max - x_min) / 2
        hy = (y_max - y_min) / 2
        hz = SHELF_HEIGHT / 2
        col_shape = p.createCollisionShape(
            p.GEOM_BOX, halfExtents=[hx, hy, hz], physicsClientId=client)
        vis_shape = p.createVisualShape(
            p.GEOM_BOX, halfExtents=[hx, hy, hz],
            rgbaColor=[0.55, 0.35, 0.15, 1.0], physicsClientId=client)
        shelf_id = p.createMultiBody(
            baseMass=0.0,
            baseCollisionShapeIndex=col_shape,
            baseVisualShapeIndex=vis_shape,
            basePosition=[cx, cy, hz],
            physicsClientId=client,
        )
        shelf_ids.append(shelf_id)

    robot_id = _build_robot(client, robot_start_xy)
    object_id = _build_target_object(client, object_xy)

    return SceneHandles(client=client, plane_id=plane_id, shelf_ids=shelf_ids,
                         robot_id=robot_id, object_id=object_id)


def _build_robot(client: int, xy: tuple[float, float]) -> int:
    x, y = xy
    col_shape = p.createCollisionShape(
        p.GEOM_CYLINDER, radius=ROBOT_BASE_RADIUS, height=ROBOT_BASE_HEIGHT,
        physicsClientId=client)
    vis_shape = p.createVisualShape(
        p.GEOM_CYLINDER, radius=ROBOT_BASE_RADIUS, length=ROBOT_BASE_HEIGHT,
        rgbaColor=[0.1, 0.45, 0.85, 1.0], physicsClientId=client)
    robot_id = p.createMultiBody(
        baseMass=8.0,
        baseCollisionShapeIndex=col_shape,
        baseVisualShapeIndex=vis_shape,
        basePosition=[x, y, ROBOT_START_Z],
        physicsClientId=client,
    )
    p.changeDynamics(robot_id, -1, lateralFriction=0.9, linearDamping=0.4,
                      angularDamping=0.9, physicsClientId=client)
    # a small forward-facing marker so orientation is visually inspectable
    marker_col = p.createCollisionShape(p.GEOM_BOX, halfExtents=[0.05, 0.05, 0.05],
                                         physicsClientId=client)
    marker_vis = p.createVisualShape(p.GEOM_BOX, halfExtents=[0.05, 0.05, 0.05],
                                      rgbaColor=[1.0, 0.8, 0.1, 1.0], physicsClientId=client)
    p.createMultiBody(
        baseMass=0.05,
        baseCollisionShapeIndex=marker_col,
        baseVisualShapeIndex=marker_vis,
        basePosition=[x + ROBOT_BASE_RADIUS * 0.8, y, ROBOT_START_Z],
        physicsClientId=client,
    )
    return robot_id


def _build_target_object(client: int, xy: tuple[float, float]) -> int:
    x, y = xy
    object_id = p.loadURDF(
        TARGET_OBJECT_URDF, basePosition=[x, y, TARGET_OBJECT_REST_Z],
        globalScaling=TARGET_OBJECT_SCALE, physicsClientId=client)
    p.changeDynamics(object_id, -1, lateralFriction=1.0, spinningFriction=0.05,
                      rollingFriction=0.02, physicsClientId=client)
    return object_id


def robot_pose(client: int, robot_id: int) -> tuple[np.ndarray, float]:
    pos, orn = p.getBasePositionAndOrientation(robot_id, physicsClientId=client)
    yaw = p.getEulerFromQuaternion(orn)[2]
    return np.array(pos[:2]), yaw


def capture_frame(client: int, look_at_xy: tuple[float, float],
                   cam_xy: tuple[float, float], width: int = 480, height: int = 360):
    """Render an RGB frame from a camera looking at the shelf/pick location."""
    cam_target = [look_at_xy[0], look_at_xy[1], 0.35]
    cam_eye = [cam_xy[0], cam_xy[1], 1.1]
    view = p.computeViewMatrix(cam_eye, cam_target, [0, 0, 1])
    proj = p.computeProjectionMatrixFOV(fov=60, aspect=width / height,
                                         nearVal=0.05, farVal=10.0)
    _, _, rgba, _, _ = p.getCameraImage(
        width, height, view, proj, renderer=p.ER_TINY_RENDERER,
        physicsClientId=client)
    rgb = np.reshape(rgba, (height, width, 4))[:, :, :3].astype(np.uint8)
    return rgb


def disconnect(client: int) -> None:
    try:
        p.disconnect(physicsClientId=client)
    except Exception:
        pass
