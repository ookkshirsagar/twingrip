"""Running motions in physics, with every contact watched."""
import mujoco
import numpy as np

from .collision import is_pad_cube
from .description import ARM_JOINTS, ARMS, joint_limits

# The only contacts allowed during a simulated run, with the deepest soft-contact
# penetration accepted for each [m]. Anything else touching is a failure.
PAD_LIMIT = 0.004
TABLE_LIMIT = 0.002
_TABLE_CUBE = frozenset(("central_table_link", "cube_link"))

_QUINTIC_PEAK_SLOPE = 1.875


def quintic(s):
    s = np.clip(s, 0.0, 1.0)
    return 10 * s**3 - 15 * s**4 + 6 * s**5


class ContactMonitor:
    """Records every contact of a run and which of them were not allowed."""

    def __init__(self, cell):
        self.cell = cell
        self.deepest = {}      # allowed pair -> penetration [m]
        self.violations = {}   # forbidden or too deep pair -> penetration [m]

    def update(self):
        cell = self.cell
        for contact in cell.data.contact[:cell.data.ncon]:
            if contact.dist > 0:
                continue
            pair = frozenset(cell.body_name(cell.model.geom_bodyid[g])
                             for g in (contact.geom1, contact.geom2))
            depth = float(-contact.dist)
            if is_pad_cube(pair):
                limit = PAD_LIMIT
            elif pair == _TABLE_CUBE:
                limit = TABLE_LIMIT
            else:
                limit = None
            if limit is None or depth > limit:
                self.violations[pair] = max(depth, self.violations.get(pair, 0.0))
            else:
                self.deepest[pair] = max(depth, self.deepest.get(pair, 0.0))

    @property
    def clean(self) -> bool:
        return not self.violations

    def report(self) -> dict:
        def table(found):
            return {" + ".join(sorted(p)): round(d * 1000, 3) for p, d in sorted(found.items(), key=str)}
        return {"clean": self.clean, "violations_mm": table(self.violations),
                "allowed_max_penetration_mm": table(self.deepest)}


def pad_contacts(cell) -> dict:
    """Per arm: summed normal force on the cube and worst tangential/normal ratio."""
    result = {arm: {"normal_force": 0.0, "friction_ratio": 0.0} for arm in ARMS}
    pads = {cell.pad_body[arm]: arm for arm in ARMS}
    force = np.zeros(6)
    for index in range(cell.data.ncon):
        contact = cell.data.contact[index]
        bodies = {cell.model.geom_bodyid[contact.geom1], cell.model.geom_bodyid[contact.geom2]}
        if cell.cube_body not in bodies:
            continue
        arm = next((pads[b] for b in bodies if b in pads), None)
        if arm is None:
            continue
        mujoco.mj_contactForce(cell.model, cell.data, index, force)
        normal = abs(force[0])
        result[arm]["normal_force"] += normal
        if normal > 1e-6:
            ratio = float(np.hypot(force[1], force[2]) / normal)
            result[arm]["friction_ratio"] = max(result[arm]["friction_ratio"], ratio)
    return result


def move_duration(start, end, minimum, margin=0.9) -> float:
    """Shortest quintic duration (at least ``minimum``) within joint velocity limits."""
    limits = joint_limits()
    needed = minimum
    for arm in ARMS:
        speed = np.array([limits[j]["max_velocity"] for j in ARM_JOINTS[arm]]) * margin
        needed = max(needed, float((_QUINTIC_PEAK_SLOPE * np.abs(end[arm] - start[arm]) / speed).max()))
    return needed


def play(cell, start, end, duration):
    """Move the commands of both arms from ``start`` to ``end``, one step per yield.

    ``start`` and ``end`` are {arm: joint angles}; equal values hold still.
    Yields the commanded {arm: angles} after each physics step.
    """
    steps = max(1, int(round(duration / cell.model.opt.timestep)))
    for step in range(1, steps + 1):
        s = quintic(step / steps)
        command = {arm: start[arm] + s * (end[arm] - start[arm]) for arm in ARMS}
        for arm in ARMS:
            cell.set_command(arm, command[arm])
        cell.step()
        yield command


def render(cell, path, lookat=(0.0, -0.7, 0.95), distance=1.9, azimuth=90.0, elevation=-7.0):
    """Save a 640x480 picture of the current state."""
    import PIL.Image

    camera = mujoco.MjvCamera()
    camera.lookat = np.array(lookat)
    camera.distance, camera.azimuth, camera.elevation = distance, azimuth, elevation
    with mujoco.Renderer(cell.model, height=480, width=640) as renderer:
        renderer.update_scene(cell.data, camera=camera)
        PIL.Image.fromarray(renderer.render()).save(path)
    return path
