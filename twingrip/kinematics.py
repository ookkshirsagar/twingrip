"""Inverse kinematics for one arm's contact frame."""
import mujoco
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from .description import position_bounds

TOLERANCE = 1e-6


def pad_rotation(normal) -> Rotation:
    """Orientation whose +Z axis (the pad's outward face) points along ``normal``."""
    z = np.asarray(normal, dtype=float)
    z = z / np.linalg.norm(z)
    up = np.array([0.0, 0.0, 1.0]) if abs(z[2]) < 0.98 else np.array([0.0, 1.0, 0.0])
    x = np.cross(up, z)
    x /= np.linalg.norm(x)
    return Rotation.from_matrix(np.column_stack([x, np.cross(z, x), z]))


def pose_error(position, rotation, actual_position, actual_rotation) -> np.ndarray:
    """Six-vector (translation, rotation vector), both in the world frame."""
    return np.concatenate([position - actual_position, (rotation * actual_rotation.inv()).as_rotvec()])


def solve_ik(cell, arm, position, rotation, seed):
    """Return joint angles reaching the pose from ``seed``, or None if unreachable."""
    lo, hi = position_bounds(arm)

    def residual(q):
        p, r = cell.fk(arm, q)
        return pose_error(position, rotation, p, r)

    solution = least_squares(residual, np.clip(seed, lo, hi), bounds=(lo, hi),
                             xtol=1e-14, ftol=1e-14, gtol=1e-14, max_nfev=300)
    return solution.x if np.linalg.norm(solution.fun) < TOLERANCE else None


def solve_ik_near(cell, arm, position, rotation, seed, iterations=15):
    """``solve_ik`` for a target close to the seed, many times faster.

    Newton steps with the analytic Jacobian; falls back to the bounded solver
    if they do not converge.
    """
    lo, hi = position_bounds(arm)
    q = np.clip(seed, lo, hi)
    data = cell._scratch
    for _ in range(iterations):
        data.qpos[cell.qadr[arm]] = q
        mujoco.mj_kinematics(cell.model, data)
        error = pose_error(position, rotation, *cell.pose(cell.contact_body[arm], data))
        if np.linalg.norm(error) < 0.01 * TOLERANCE:
            return q
        mujoco.mj_comPos(cell.model, data)
        jacobian = cell.jacobian(arm, data)
        q = np.clip(q + np.linalg.solve(jacobian.T @ jacobian + 1e-10 * np.eye(6), jacobian.T @ error), lo, hi)
    return solve_ik(cell, arm, position, rotation, seed)
