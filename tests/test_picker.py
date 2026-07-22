import pybullet as p
import pybullet_data
import pytest

from src.picker import GRASP_REACH_RADIUS, attempt_pick


@pytest.fixture
def sim_client():
    client = p.connect(p.DIRECT)
    p.setAdditionalSearchPath(pybullet_data.getDataPath(), physicsClientId=client)
    p.setGravity(0, 0, -9.81, physicsClientId=client)
    p.setTimeStep(1.0 / 240.0, physicsClientId=client)
    p.loadURDF("plane.urdf", physicsClientId=client)
    yield client
    p.disconnect(physicsClientId=client)


def _make_box_body(client, xy, z, half_extent=0.15, mass=5.0):
    col = p.createCollisionShape(p.GEOM_BOX, halfExtents=[half_extent] * 3, physicsClientId=client)
    return p.createMultiBody(baseMass=mass, baseCollisionShapeIndex=col,
                              basePosition=[xy[0], xy[1], z], physicsClientId=client)


def _make_object_body(client, xy, z, radius=0.05, mass=0.2):
    col = p.createCollisionShape(p.GEOM_SPHERE, radius=radius, physicsClientId=client)
    return p.createMultiBody(baseMass=mass, baseCollisionShapeIndex=col,
                              basePosition=[xy[0], xy[1], z], physicsClientId=client)


def test_pick_succeeds_when_object_within_reach(sim_client):
    robot_id = _make_box_body(sim_client, (0.0, 0.0), 0.15)
    object_id = _make_object_body(sim_client, (0.2, 0.0), 0.06)
    for _ in range(20):
        p.stepSimulation(physicsClientId=sim_client)

    result = attempt_pick(sim_client, robot_id, object_id)
    assert result.success
    assert result.height_gained_m > 0.1
    assert result.reach_distance_m < GRASP_REACH_RADIUS


def test_pick_fails_when_object_out_of_reach(sim_client):
    robot_id = _make_box_body(sim_client, (0.0, 0.0), 0.15)
    far_xy = (GRASP_REACH_RADIUS + 1.0, 0.0)
    object_id = _make_object_body(sim_client, far_xy, 0.06)
    for _ in range(20):
        p.stepSimulation(physicsClientId=sim_client)

    result = attempt_pick(sim_client, robot_id, object_id)
    assert not result.success
    assert "reach" in result.reason
    assert result.height_gained_m == 0.0


def test_pick_object_position_actually_recorded(sim_client):
    robot_id = _make_box_body(sim_client, (0.0, 0.0), 0.15)
    object_id = _make_object_body(sim_client, (0.1, 0.05), 0.06)
    for _ in range(20):
        p.stepSimulation(physicsClientId=sim_client)

    before_pos, _ = p.getBasePositionAndOrientation(object_id, physicsClientId=sim_client)
    result = attempt_pick(sim_client, robot_id, object_id)
    after_pos, _ = p.getBasePositionAndOrientation(object_id, physicsClientId=sim_client)

    assert after_pos[2] > before_pos[2]
    assert result.success
