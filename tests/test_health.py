"""Checks of the Grip Health Check's arithmetic and its simulator hooks."""
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from twingrip.check import compose, remaining
from twingrip.estimator import LinearEstimator
from twingrip.health import N_ALL, N_BASE, PRIOR, SENSORS, Twins


@pytest.fixture(scope="module")
def twins():
    return Twins(threads=4)


def random_base(rng, scale=1.0):
    return rng.normal(0.0, scale, N_BASE) * PRIOR[:N_BASE]


def test_correcting_by_the_remaining_error_recovers_the_truth():
    rng = np.random.default_rng(0)
    for _ in range(20):
        truth, first_guess = random_base(rng, 2.0), random_base(rng, 2.0)
        corrected = compose(first_guess, remaining(truth, first_guess))
        np.testing.assert_allclose(corrected, truth, atol=1e-12)
        np.testing.assert_allclose(remaining(truth, corrected), 0.0, atol=1e-12)


def test_grip_gap_matches_the_motion_of_the_pad(twins):
    theta = np.zeros(N_ALL)
    theta[:N_BASE] = [0.002, -0.003, 0.001, 0.004, -0.003, 0.005]
    cell, arm = twins.cell, twins.arm
    command = twins.steps[0].command[arm]
    before, _ = cell.fk(arm, command)
    moved = cell.scratch({arm: command}).qpos.copy()
    model = twins.model_for(theta)
    import mujoco

    data = mujoco.MjData(model)
    data.qpos[:] = moved
    mujoco.mj_kinematics(model, data)
    after = data.xpos[cell.contact_body[arm]]
    assert twins.grip_gap(theta)[0] == pytest.approx(after[0] - before[0], abs=2e-5)


def test_gripped_samples_have_a_nearly_closed_grip(twins):
    thetas = twins.gripped_samples(np.random.default_rng(1), 2000)
    assert np.abs(twins.grip_gap(thetas)).max() < 0.009
    assert np.abs(twins.grip_gap(thetas)).mean() < 0.0015


def test_correcting_with_the_true_error_restores_healthy_readings(twins):
    truth = np.zeros(N_ALL)
    truth[:N_BASE] = [0.004, -0.006, 0.005, *np.radians([0.8, -0.6, 0.9])]
    healthy = twins.run(np.zeros(N_ALL)).force_torque[0]
    bumped = twins.run(truth).force_torque[0]
    corrected = twins.run(truth, [twins.plan_for(truth[:N_BASE])]).force_torque[0]
    forces = [0, 1, 2, 6, 7, 8]

    def gap(readings):
        return np.sqrt(np.mean((readings - healthy)[:, forces] ** 2))

    assert gap(bumped) > 10.0      # N
    assert gap(corrected) < 1.0


def test_linear_estimator_recovers_a_linear_relation():
    rng = np.random.default_rng(2)
    theta = rng.normal(0.0, 1.0, (4000, N_ALL)) * PRIOR
    mixing = rng.normal(0.0, 20.0, (N_BASE, 144))
    readings = (theta[:, :N_BASE] / PRIOR[:N_BASE]) @ mixing
    model = LinearEstimator(theta, readings, SENSORS[2])
    found, _ = model.predict(readings[:50])
    assert np.abs((found - theta[:50, :N_BASE]) / PRIOR[:N_BASE]).max() < 0.02


def test_rotation_part_of_a_correction_composes_in_the_world_frame():
    first = np.r_[np.zeros(3), Rotation.from_euler("z", 1.0, degrees=True).as_rotvec()]
    second = np.r_[np.zeros(3), Rotation.from_euler("z", 0.5, degrees=True).as_rotvec()]
    assert np.degrees(compose(first, second)[5]) == pytest.approx(1.5)
