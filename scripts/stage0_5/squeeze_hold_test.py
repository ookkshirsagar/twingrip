#!/usr/bin/env python3
"""Stage 0.5: Contact/solver validation (PROJECT_SPEC.md sec. 6, Stage 0.5).

A trivial scripted squeeze-and-hold of the cube between two fixed
(non-kinematic-controller) pad poses -- deliberately decoupled from the
full dual-arm URDF/IK stack, per the spec's own framing. Validates the
PhysX^H^H^H^HMuJoCo pinch-grasp contact model in isolation, before any
controller work, so instability found later is known to be in the
controller, not the physics setup.

What this checks, matching the spec's Stage 0.5 task list exactly:
  1. Squeeze-and-hold: close two pads on the cube from opposite (horizontal)
     sides, under normal gravity (vertical), and hold. Report penetration
     depth, velocity jitter, and contact-force stability over the hold.
  2. Friction sweep: repeat the hold at several friction coefficients and
     check the sim's slip/no-slip behavior against the theoretical
     friction-cone prediction (mu_critical = weight / measured_normal_force)
     -- i.e. does MuJoCo's contact model actually respect Coulomb friction
     the way real physics would, not just "does it look stable."

Run: python3 squeeze_hold_test.py
"""
import sys
from pathlib import Path

import numpy as np
import mujoco

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "common"))
from results_io import save_results  # noqa: E402

HERE = Path(__file__).resolve().parent

CUBE_SIZE = 0.12          # matches dual_arm_cell.urdf.xacro's cube_size
CUBE_HALF = CUBE_SIZE / 2
CUBE_MASS = 0.3           # matches dual_arm_cell.urdf.xacro
PAD_LEN = 0.06            # matches flat_pad_end_effector.urdf.xacro pad_length/width
PAD_THICK = 0.01
PAD_MASS = 0.35           # mounting_plate (0.3) + pad (0.05), matching that xacro

GRAVITY = 9.81
INITIAL_GAP = 0.08        # pad starting distance from cube center, each side
OVERLAP = 0.0015          # commanded virtual overlap into the cube surface -> squeeze force
SETTLE_STEPS = 1500       # ~3s at dt=0.002 to close and settle before measuring
HOLD_STEPS = 2500         # ~5s hold, watched for slip/stability
TIMESTEP = 0.002          # matches dual_arm_sim_config's build_scene.py choice


def build_spec(friction_mu):
    spec = mujoco.MjSpec()
    spec.compiler.degree = False
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.option.timestep = TIMESTEP
    spec.option.gravity = [0, 0, -GRAVITY]
    # Default noslip_iterations=0 leaves MuJoCo's main PGS/Newton solver as
    # the only pass resolving friction -- for a pinch grasp (gravity acting
    # entirely WITHIN the contact tangent plane, not along the normal) that
    # measurably under-converges: confirmed empirically the cube settles
    # into a small but exactly-constant "creep" velocity (~2.24 mm/s, flat
    # to 6 significant figures over a 5s hold) even at mu = 2x the critical
    # value, i.e. well inside the friction cone -- a velocity-independent
    # solver artifact, not real kinetic sliding (real Coulomb friction at
    # 2x the holding margin should arrest motion, not cruise at a fixed
    # rate). Enabling MuJoCo's dedicated no-slip post-pass fixes it
    # (same run: residual velocity drops to ~5e-7 mm/s, 4 orders of
    # magnitude down) -- this is MuJoCo's documented recommendation for
    # exactly this class of problem (grasping/stacking under load).
    spec.option.noslip_iterations = 20
    # Default cone="pyramidal" (a polygonal approximation of the true
    # circular Coulomb friction cone) measurably UNDER-represents available
    # friction capacity along certain directions: at mu=0.386 against a
    # mu_critical of 0.286 (a healthy 35% real margin), pyramidal still
    # produced a persistent, exactly-constant creep (net contact force
    # locked at precisely mg, not the theoretical mu*N cap -- confirmed by
    # summing world-frame contact force directly) that no amount of extra
    # solver/noslip iterations changed, i.e. not an under-convergence
    # artifact but a genuine consequence of the polygonal cone shape.
    # Switching to "elliptic" (the smooth/circular cone -- MuJoCo's own
    # recommendation for friction-critical manipulation tasks) fixed it
    # immediately: same case's residual velocity dropped from -3.1 mm/s to
    # -3e-7 mm/s. Only the mu == mu_critical exact-boundary case still
    # "slips" under either cone type, which is physically expected (a
    # system held at *exactly* its critical friction is an unstable
    # equilibrium -- any real system would be similarly sensitive there).
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC

    spec.worldbody.add_light(pos=[0, 0, 1], dir=[0, 0, -1], type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL)

    friction_vec = [friction_mu, 0.005, 0.0001]

    # Cube: free body, squeeze axis is X (horizontal) so gravity (-Z) is
    # perpendicular to the squeeze -- friction, not normal force, is what
    # has to hold the cube up. Solid-cube inertia, matching the project's
    # own formula (dual_arm_cell.urdf.xacro): I = (1/6) m a^2.
    cube_body = spec.worldbody.add_body(name="cube", pos=[0, 0, 0.5])
    cube_body.add_freejoint()
    inertia = CUBE_MASS * CUBE_SIZE * CUBE_SIZE / 6.0
    cube_body.mass = CUBE_MASS
    cube_body.inertia = [inertia, inertia, inertia]
    # Without this, the compiler silently IGNORES the explicit mass/inertia
    # above and recomputes both from the geom's default density instead
    # (confirmed empirically: cube ended up at 1.728 kg = 1000 kg/m^3 *
    # 0.12^3, not the requested 0.3 kg) -- undocumented in the obvious
    # place, found by printing model.body_mass after compile.
    cube_body.explicitinertial = True
    cube_body.add_geom(
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[CUBE_HALF, CUBE_HALF, CUBE_HALF],
        rgba=[0.9, 0.45, 0.1, 1.0],
        friction=friction_vec,
        condim=3,
    )

    # Two pads, each on a slide (prismatic) joint along X, position-actuated.
    # Body pos is [0,0,0.5] (NOT offset by the initial gap) so that the
    # joint's own qpos IS the absolute world-x position -- ctrl/qpos values
    # below are therefore literal target/actual world-x coordinates, not
    # displacements from some other baseline. (An earlier version put the
    # gap into the body's static `pos` and then also used ctrl as if it were
    # an absolute coordinate -- the two offsets stacked, so "closing the
    # gap" actually commanded the pads to move apart. Confirmed via the
    # symptom: 0 contacts ever registered, cube in free-fall for the whole
    # run. Keeping body pos at the joint's own origin avoids the ambiguity
    # entirely.)
    for side, x0 in (("left", -INITIAL_GAP), ("right", INITIAL_GAP)):
        pad_body = spec.worldbody.add_body(name=f"pad_{side}", pos=[0, 0, 0.5])
        j = pad_body.add_joint(
            name=f"pad_{side}_joint",
            type=mujoco.mjtJoint.mjJNT_SLIDE,
            axis=[1, 0, 0],
        )
        j.limited = mujoco.mjtLimited.mjLIMITED_TRUE
        j.range = [-0.2, 0.2]
        j.damping = np.array([[5.0], [0.0], [0.0]])  # same [3,1]-shape quirk as build_scene.py
        j.armature = 0.01
        pad_body.mass = PAD_MASS
        pad_body.inertia = [1e-4, 1e-4, 1e-4]
        pad_body.explicitinertial = True  # see cube_body's comment above
        pad_body.add_geom(
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=[PAD_THICK / 2, PAD_LEN / 2, PAD_LEN / 2],
            rgba=[0.1, 0.1, 0.1, 1.0],
            friction=friction_vec,
            condim=3,
        )
        gainprm = [800.0, 0, 0] + [0] * 7
        biasprm = [0, -800.0, -40.0] + [0] * 7
        spec.add_actuator(
            name=f"pad_{side}_actuator",
            trntype=mujoco.mjtTrn.mjTRN_JOINT,
            target=f"pad_{side}_joint",
            gaintype=mujoco.mjtGain.mjGAIN_FIXED,
            gainprm=gainprm,
            biastype=mujoco.mjtBias.mjBIAS_AFFINE,
            biasprm=biasprm,
            ctrllimited=mujoco.mjtLimited.mjLIMITED_TRUE,
            ctrlrange=[-0.2, 0.2],
        )

    return spec.compile()


def measure_squeeze_contact_force(m, d):
    """Sum the normal-force magnitude of all cube<->pad contacts."""
    cube_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "cube")
    total_normal = 0.0
    for i in range(d.ncon):
        c = d.contact[i]
        b1 = m.geom_bodyid[c.geom1]
        b2 = m.geom_bodyid[c.geom2]
        if b1 == cube_id or b2 == cube_id:
            force = np.zeros(6)
            mujoco.mj_contactForce(m, d, i, force)
            total_normal += abs(force[0])  # normal component, contact frame
    return total_normal


def run_squeeze_and_hold(friction_mu, verbose=False):
    m = build_spec(friction_mu)
    d = mujoco.MjData(m)

    left_act = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, "pad_left_actuator")
    right_act = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, "pad_right_actuator")
    left_joint = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "pad_left_joint")
    right_joint = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "pad_right_joint")
    left_qposadr = m.jnt_qposadr[left_joint]
    right_qposadr = m.jnt_qposadr[right_joint]

    # Physically start the pads open (qpos, not just ctrl -- ctrl is just an
    # actuator target the position servo drives toward, it does not teleport
    # the body there).
    d.qpos[left_qposadr] = -INITIAL_GAP
    d.qpos[right_qposadr] = INITIAL_GAP
    d.ctrl[left_act] = -INITIAL_GAP
    d.ctrl[right_act] = INITIAL_GAP
    mujoco.mj_forward(m, d)

    # Command the squeeze: absolute world-x target slightly overlapping the
    # cube's surface (body pos=0 for both pads, so qpos/ctrl ARE world-x).
    d.ctrl[left_act] = -(CUBE_HALF - OVERLAP)
    d.ctrl[right_act] = CUBE_HALF - OVERLAP

    max_pen_settle = 0.0
    for _ in range(SETTLE_STEPS):
        mujoco.mj_step(m, d)
        for i in range(d.ncon):
            max_pen_settle = max(max_pen_settle, -d.contact[i].dist)

    cube_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "cube")
    z0 = d.xpos[cube_id][2]
    vel_hist = []
    z_hist = []
    force_hist = []
    max_pen_hold = 0.0

    for _ in range(HOLD_STEPS):
        mujoco.mj_step(m, d)
        vel_hist.append(np.linalg.norm(d.qvel[:3]))  # cube linear velocity (first 3 qvel = free joint)
        z_hist.append(d.xpos[cube_id][2])
        force_hist.append(measure_squeeze_contact_force(m, d))
        for i in range(d.ncon):
            max_pen_hold = max(max_pen_hold, -d.contact[i].dist)

    vel_hist = np.array(vel_hist)
    z_hist = np.array(z_hist)
    force_hist = np.array(force_hist)

    z_drop = z0 - z_hist[-1]
    # A compliant contact takes a moment to settle into its equilibrium
    # penetration -- that transient alone can move the cube several mm even
    # when the grasp is genuinely holding, so total z_drop across the WHOLE
    # hold is not a reliable slip/no-slip signal by itself (confirmed: an
    # early version flagged z_drop=11.2mm as "slipped" even though the last
    # quarter of the same run had velocity ~1e-9 m/s, i.e. it had already
    # come to rest). The real test is steady-state motion in the last
    # quarter of the hold: still creeping down = slipping, at rest = held.
    late = vel_hist[3 * len(vel_hist) // 4:]
    jitter = np.std(late)
    mean_speed_late = np.mean(late)
    mean_force = np.mean(force_hist[len(force_hist) // 2:])
    force_std = np.std(force_hist[len(force_hist) // 2:])
    slipped = mean_speed_late > 0.001  # still moving >1 mm/s at the end = falling, not held

    result = dict(
        friction_mu=friction_mu,
        max_penetration_settle_mm=max_pen_settle * 1000,
        max_penetration_hold_mm=max_pen_hold * 1000,
        velocity_jitter=jitter,
        mean_speed_late_mm_s=mean_speed_late * 1000,
        mean_normal_force_N=mean_force,
        force_std_N=force_std,
        z_drop_mm=z_drop * 1000,
        slipped=slipped,
        mu_critical=(CUBE_MASS * GRAVITY / mean_force) if mean_force > 1e-6 else float("inf"),
    )
    if verbose:
        for k, v in result.items():
            print(f"  {k}: {v}")
    return result


def render_baseline_hold(png_path):
    """Offscreen-render the held state at mu=0.6 -- per this project's
    established discipline, a numeric PASS is not reported as a finished
    visual/physical result without an actual rendered frame to look at."""
    m = build_spec(0.6)
    d = mujoco.MjData(m)
    left_act = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, "pad_left_actuator")
    right_act = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, "pad_right_actuator")
    left_joint = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "pad_left_joint")
    right_joint = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "pad_right_joint")
    lq = m.jnt_qposadr[left_joint]
    rq = m.jnt_qposadr[right_joint]
    d.qpos[lq] = -INITIAL_GAP
    d.qpos[rq] = INITIAL_GAP
    d.ctrl[left_act] = -INITIAL_GAP
    d.ctrl[right_act] = INITIAL_GAP
    mujoco.mj_forward(m, d)
    d.ctrl[left_act] = -(CUBE_HALF - OVERLAP)
    d.ctrl[right_act] = CUBE_HALF - OVERLAP
    for _ in range(SETTLE_STEPS + HOLD_STEPS):
        mujoco.mj_step(m, d)

    renderer = mujoco.Renderer(m, height=480, width=640)
    cam = mujoco.MjvCamera()
    cam.lookat = [0, 0, 0.45]
    cam.distance = 0.6
    cam.azimuth = 60
    cam.elevation = -20
    renderer.update_scene(d, camera=cam)
    import PIL.Image
    PIL.Image.fromarray(renderer.render()).save(png_path)


def main():
    print("=== Stage 0.5a: single squeeze-and-hold (mu=0.6) ===")
    baseline = run_squeeze_and_hold(friction_mu=0.6, verbose=True)

    ok = (
        baseline["max_penetration_hold_mm"] < 5.0
        and baseline["velocity_jitter"] < 0.05
        and baseline["force_std_N"] < 0.5 * max(baseline["mean_normal_force_N"], 1.0)
        and not baseline["slipped"]
    )
    print(f"\nBaseline stability check: {'PASS' if ok else 'FAIL'}")
    print(f"(measured squeeze force ~{baseline['mean_normal_force_N']:.2f} N -> "
          f"theoretical critical friction mu_c = {baseline['mu_critical']:.3f})")

    print("\n=== Stage 0.5b: friction sweep vs. theoretical slip threshold ===")
    mu_c = baseline["mu_critical"]
    sweep_values = sorted(set([
        round(max(mu_c - 0.3, 0.02), 3),
        round(max(mu_c - 0.1, 0.02), 3),
        round(mu_c, 3),
        round(mu_c + 0.1, 3),
        round(mu_c + 0.3, 3),
    ]))
    print(f"{'mu':>6} {'predicted':>10} {'observed':>10} {'z_drop_mm':>10} {'match':>6}")
    all_match = True
    sweep_results = []
    for mu in sweep_values:
        r = run_squeeze_and_hold(friction_mu=mu)
        predicted_hold = mu >= mu_c
        observed_hold = not r["slipped"]
        match = predicted_hold == observed_hold
        all_match &= match
        sweep_results.append({**r, "predicted_hold": predicted_hold,
                               "observed_hold": observed_hold, "match": match})
        print(f"{mu:6.3f} {'hold' if predicted_hold else 'slip':>10} "
              f"{'hold' if observed_hold else 'slip':>10} {r['z_drop_mm']:10.2f} "
              f"{'OK' if match else 'MISMATCH':>6}")

    print(f"\nFriction-cone prediction match across sweep: {'PASS' if all_match else 'FAIL'}")

    png_path = HERE / "squeeze_hold_baseline.png"
    render_baseline_hold(png_path)
    print(f"\nRendered baseline hold to {png_path}")

    overall_ok = ok and all_match
    save_results(
        "stage0_5", "squeeze_hold_test",
        {
            "overall_pass": overall_ok,
            "baseline": {"friction_mu": 0.6, "checks_passed": ok, **baseline},
            "friction_sweep": sweep_results,
            "friction_sweep_all_matched_theory": all_match,
            "physics_settings": {
                "cone": "elliptic", "noslip_iterations": 20, "timestep": TIMESTEP,
                "integrator": "implicitfast",
            },
        },
        images=[str(png_path)],
    )
    sys.exit(0 if overall_ok else 1)


if __name__ == "__main__":
    main()
