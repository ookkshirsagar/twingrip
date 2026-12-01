"""Baseline cooperative controller (Stage 4), the reference TwinGrip is compared against."""
import numpy as np
from scipy.spatial.transform import Rotation

from .description import ARMS, position_bounds
from .kinematics import pose_error


class RigidGraspController:
    """Position-controlled cooperative motion assuming a rigid grasp.

    At hand-over it stores where each pad sits relative to the object. Each step
    it servos both pads to those offsets around the desired object pose, mapping
    Cartesian error to joint velocity with a damped least-squares inverse. It
    uses no force feedback and assumes the arm calibration is exact.
    """

    def __init__(self, cell, gain=2.0, max_linear=0.15, max_angular=0.5, damping=0.05):
        self.cell = cell
        self.gain, self.damping = gain, damping
        self.max_linear, self.max_angular = max_linear, max_angular
        self.offsets, self.command = {}, {}

    def capture(self):
        """Take over from the current state."""
        object_position, object_rotation = self.cell.cube_pose()
        for arm in ARMS:
            position, rotation = self.cell.pad_pose(arm)
            self.offsets[arm] = (object_rotation.inv().apply(position - object_position),
                                 object_rotation.inv() * rotation)
            # Continue from the COMMANDED joints, not the measured ones: the
            # difference between them is what presses the pads into the object.
            self.command[arm] = self.cell.command(arm)

    def step(self, position, rotation: Rotation):
        """Command one time step toward the desired object pose, then simulate it."""
        dt = self.cell.model.opt.timestep
        for arm in ARMS:
            offset_position, offset_rotation = self.offsets[arm]
            target = position + rotation.apply(offset_position)
            error = pose_error(target, rotation * offset_rotation, *self.cell.pad_pose(arm))
            twist = np.concatenate([
                np.clip(self.gain * error[:3], -self.max_linear, self.max_linear),
                np.clip(self.gain * error[3:], -self.max_angular, self.max_angular),
            ])
            jacobian = self.cell.jacobian(arm)
            joint_velocity = jacobian.T @ np.linalg.solve(
                jacobian @ jacobian.T + self.damping**2 * np.eye(6), twist)
            lo, hi = position_bounds(arm)
            self.command[arm] = np.clip(self.command[arm] + joint_velocity * dt, lo, hi)
            self.cell.set_command(arm, self.command[arm])
        self.cell.step()
