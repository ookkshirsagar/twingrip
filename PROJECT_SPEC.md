# Adaptive Cooperative Manipulation with Dual UR10e Robots
## Using Custom Compliant Flat-Pad End Effectors — Revised Project Spec

> **Note:** this is the original research plan, kept for its background and
> related work. Parts are out of date. Stage 5 as written does not work as
> posed: two 6-joint arms holding a part rigidly have no spare motion to
> redistribute. The project now focuses on the Grip Health Check. For what
> exists, how it was checked and the current results, see the
> [README](README.md).

---

## 0. What changed from the original plan

This is a modification pass on an existing plan, not a rewrite. Kept: the staging, the hypothesis structure, the logging spec, the final experimental matrix. Added or changed:

1. Grasp-force control is now an explicit constraint/layer, not just a logged metric — flat-pad grasps are friction-only (no form closure), so tangential force must stay inside the friction cone at both contacts throughout every motion.
2. Stage 5 ("kinematic-aware coordination") now specifies three concrete candidate algorithms instead of a description — pick one before implementation starts.
3. Added a related-work section so the novelty claim is defensible.
4. Added Stage 0.5 (contact/solver validation) before any controller work begins.
5. Added explicit base-to-base calibration as a Stage 0 task.
6. Stage 6 now specifies a randomized multi-trial design, not single-run comparisons.
7. Added a sim-to-real limitations section.
8. Added an explicit MVP scope recommendation (E1–E7 core, E8–E10 stretch).
9. **Simulation backend switched from Isaac Sim/PhysX to MoveIt Pro + MuJoCo** (driven via the `picknik_mujoco_ros/MujocoSystem` ros2_control hardware interface), a toolchain already used for other UR-arm setups. All PhysX-specific language (Stage 0.5's contact/solver validation, the limitations section) has been updated to the MuJoCo equivalents; the underlying research questions and staging are unchanged.
10. Stage 0.5's MuJoCo contact validation surfaced two solver defaults (pyramidal friction cone, zero no-slip solver iterations) that produce physically-wrong grasp behavior under load — `cone="elliptic"` and `noslip_iterations>0` are now a required modeling assumption (§21) for any later-stage scene with real pad-vs-object contact, not just a performance tuning choice.
11. Added a `results/<stage>/<script>.json` convention (`scripts/common/results_io.py`), retrofitted onto every stage completed so far — the project is headed toward a paper once all stages are done, so numeric results need to live somewhere durable and re-aggregatable, not just in terminal scrollback.

---

## 1. Core research question

How can two spatially separated robotic manipulators coordinate object motion and contact forces to achieve stable cooperative manipulation under varying kinematic and contact conditions?

**Secondary question:** Can kinematic-aware coordination and compliant control improve manipulation robustness compared with conventional position-based coordination?

Story: cooperative manipulation + contact-aware control + kinematic awareness + simulation-based evaluation.

---

## 2. Related work (position the contribution against this)

The individual pieces of this project have prior art — the contribution needs to be the specific combination, evaluated rigorously, not any single technique in isolation:

- **Erhart & Hirche**, "Internal force analysis and load distribution for cooperative multi-robot manipulation," *IEEE T-RO*, 2015 — internal force/load distribution framework.
- **Ortenzi, Muthusamy, Freddi, Monteriù, Kyrki**, "Dual-arm cooperative manipulation under joint limit constraints," *Robotics and Autonomous Systems*, 99:110–120, 2018 — very close to Stage 5's premise; read this one closely before designing the redistribution algorithm.
- **Caccavale, Chiacchio, Sciavicco, Siciliano**, "Global task space manipulability ellipsoids for multiple arm systems," *IEEE T-RA*, 7:678–685, 1991 — foundational manipulability formalism for multi-arm systems.
- **Caccavale, Chiacchio, Marino, Villani**, "Six-DOF impedance control of dual-arm cooperative manipulators," *IEEE/ASME Trans. Mechatronics*, 13(5):576–586, 2008.
- **Bjerkeng, Schrimpf, Myhre, Pettersen**, "Fast dual-arm manipulation using variable admittance control," *IROS*, 2014 — closest prior art to Stage 9.
- Xing et al., "A Unified Framework for Load Capacity Optimization and Compliant Cooperative Manipulation of Dual Wheeled Mobile Manipulators," *Machines*, 14(3):341, 2026 — near-identical combination (QP-based configuration optimization + variable-admittance cooperative control) applied to mobile manipulators; the closest analog to this project's Stage 5 + Stage 9 combination. Read this one specifically to make sure the novelty claim is about the flat-pad/friction-constrained, fixed-base, spatially-separated setting rather than the general idea.

Honest novelty framing: *empirical, friction-constrained, kinematic-aware load redistribution for two kinematically dissimilar fixed-base arms sharing a pure-friction grasp, evaluated against a matched baseline across randomized configurations in a physics simulator.*

---

## 3. System concept

Simulated workstation:

- 2 × UR10e, on **separate elevated tables** with independent, uncalibrated-by-default bases
- 2 × identical custom flat-pad end effectors
- 3 tables (two elevated for the arms, one lower central table for the object)
- 1 manipulation object (start with a cube; see note in §4)
- ROS 2 + MoveIt Pro
- MuJoCo (contact/friction simulation, driven via the `picknik_mujoco_ros/MujocoSystem` ros2_control hardware interface)
- Controller and data-logging layer

```
              LEFT TABLE                         RIGHT TABLE
        ┌─────────────────┐               ┌─────────────────┐
        │     UR10e-L     │               │     UR10e-R     │
        └────────┬────────┘               └────────┬────────┘
                 │                                  │
                 ▼                                  ▼
             Flat Pad                          Flat Pad
                 └────────────┐      ┌──────────────┘
                         ┌────┴──────┴────┐
                         │      CUBE      │
                         └─────────────────┘
                     LOWER CENTRAL TABLE
```

The important feature: different bases, different kinematic configurations — not two arms mounted on one common platform. This is the whole premise of Stage 5, so the relative base transform should be treated as a **calibrated quantity** even though it's ground-truth-known in sim (see Stage 0, task list).

---

## 4. End-effector concept + grasp physics

Simple custom flat-pad interface rather than a commercial gripper. Same design on both arms.

```
          UR10e flange
               │
        ┌──────┴──────┐
        │  mounting   │
        │    plate    │
        └──────┬──────┘
               │
        ┌──────┴──────┐
        │  flat pad   │
        └─────────────┘
               ███  contact surface
```

Simulation should allow varying: friction coefficient, contact stiffness, contact damping, contact area, grasp position. No need to claim these represent a specific physical 3D-printed material unless you eventually fabricate and characterize one.

**Grasp physics constraint (new — this needs to be a controller-level concern, not just a logged metric):**

A flat-pad squeeze grasp has no form closure — object stability depends entirely on staying inside the Coulomb friction cone at *both* contacts simultaneously: tangential force ≤ μ × normal force. This means:

- The controller needs a grasp-force sub-layer that sets/modulates normal (squeeze) force based on the tangential force the commanded motion is about to demand — not a fixed squeeze force throughout.
- Rotations about axes not aligned with the two-contact axis are the hard case (gravity-induced torque must be countered entirely by friction at a fixed contact patch) — treat this as an explicit limitation to characterize (e.g., report the range of rotation rates/angles that remain slip-free) rather than assuming arbitrary rotation is achievable.
- Object choice: a cube is fine to start (flat faces mate cleanly), but consider an elongated box as a later variant — it gives you a cleaner two-point grasp axis and lets you separately vary grasp span vs. friction margin.

---

## 5. Manipulation task

Cooperative manipulation trajectory, not just "pick up and place":

```
Initial state → Approach → Contact → Establish cooperative grasp → Lift →
Translate → Rotate → Disturbance → Recover → Place → Release
```

This gives multiple measurable phases.

---

## 6. Stage 0: Simulation environment

**Objective:** build the complete digital environment before developing the research controller.

**Tasks:**
- Import/configure UR10e model
- Create two separate robot bases
- Create three tables; position the central table at lower height
- Create cube (and, later, an elongated-box variant)
- Create custom flat-pad end effectors
- Configure collision geometry
- Configure contact/friction parameters
- Verify robot joint limits
- Verify coordinate frames
- **Record and log the relative base-to-base transform explicitly, as if it were a calibrated (not assumed) quantity** — this matters if the project ever targets real hardware
- Establish ROS 2 communication
- Establish the MuJoCo ↔ ROS 2 interface (`picknik_mujoco_ros/MujocoSystem` ros2_control hardware plugin, as used in the `hangar_sim`/`dual_arm_sim` MoveIt Pro examples)

**Outcome:** a repeatable simulation environment in which both robots can be controlled independently.

### Stage 0.5: Contact/solver validation (new — do this before Stage 1)

MuJoCo pinch-grasp contact (`solref`/`solimp` softness, friction cone, sub-stepping) can be numerically unstable independent of anything your controller does. Validate this in isolation first:

- Command a trivial scripted squeeze-and-hold of the cube between two fixed (non-kinematic-controller) pad poses
- Confirm no penetration, no jitter, stable contact force readings, at your intended physics timestep and solver iteration count
- Sweep friction coefficient and confirm the sim behaves physically plausibly (e.g., known slip threshold)

**Outcome:** confidence that any instability found later is in the controller, not the physics setup.

---

## 7. Stage 1: Single-arm kinematic validation

Validate each UR10e individually before dual-arm control.

**Tests (per robot):** forward kinematics, inverse kinematics, Cartesian positioning, Jacobian calculation, trajectory execution, joint-limit handling, singularity/manipulability calculation.

**Metrics:** Cartesian position error, orientation error, joint position error, joint velocity, Jacobian condition/manipulability, trajectory execution time.

**Outcome:** a validated single-arm control layer — your baseline infrastructure.

---

## 8. Stage 2: Dual-arm independent control

Both robots operate simultaneously without cooperating (cube not yet manipulated).

**Purpose:** establish a baseline for what happens when two robots operate independently.

**Test:** move both end effectors toward the cube using predefined trajectories.

**Measure:** relative position error, relative orientation error, synchronization error, minimum distance between robots, joint velocities, manipulability.

**Outcome:** a baseline demonstrating why coordinated control is necessary.

---

## 9. Stage 3: Cooperative grasp establishment

Both flat pads contact opposite sides of the cube. The key condition:

```
T_obj = f(T_L, T_R)
```

The two robots must maintain a consistent relationship with the object.

**Tasks:** approach cube, align pads, establish contact, maintain contact, lift cube slightly, hold stationary.

**Measure:**
- *Object:* position, orientation
- *Grasp coordination:* relative end-effector displacement, relative orientation, contact force (now include tangential/normal ratio explicitly against the friction limit — see §4)
- *Robot state:* joint positions, joint velocities, manipulability

**Success criteria:** cube remains grasped; maintains desired orientation; avoids excessive relative motion; avoids excessive contact force; stays within friction-cone margin at both contacts; remains within workspace limits.

---

## 10. Stage 4: Baseline cooperative controller

Controller receives desired object pose, current object pose, left robot state, right robot state → coordinated motion commands.

Objective: minimize object pose error, while maintaining the grasp:

```
E_total = w1·E_object + w2·E_relative + w3·E_control
```

State explicitly how weights are chosen (fixed tuning pass, or a simple heuristic) — this needs to be documented, not left implicit, since Stage 6 compares against this as the baseline.

**Experiment:** lift, translation, rotation, combined translation+rotation, placement.

**Outcome:** performance of conventional cooperative position/task-space control — this is your baseline for everything after.

---

## 11. Stage 5: Kinematic-aware coordination (primary contribution)

Two robots may both be capable of producing the required object motion, but one may be approaching a poor configuration. Instead of commanding both robots equally, the controller evaluates their kinematic condition and redistributes accordingly:

- Manipulability: `w(q) = sqrt(det(J·J^T))`
- Jacobian conditioning: `κ(J)`
- Joint-limit proximity: distance of each joint from its allowable range

If `w_L << w_R`, reduce left arm's contribution and let the right arm take more of the required motion — **provided cooperative (rigid-grasp and friction-cone) constraints remain satisfied.** Don't simply sacrifice one arm.

**Pick one concrete algorithm before implementation (this needs to be decided up front, not discovered during coding):**

1. **Manipulability-weighted least-squares redistribution** — weight each arm's contribution to the commanded object-frame velocity inversely by its manipulability/condition number, solved via weighted pseudoinverse. Simplest to implement, weakest constraint handling.
2. **Task-priority / null-space formulation** — object motion tracking as the primary task; manipulability improvement (and/or joint-limit avoidance) optimized in the redundancy's null space. Standard in the dual-arm literature (see Ortenzi et al., §2).
3. **Online QP** — rigid-grasp constraint and joint limits as hard constraints, manipulability as a cost term, solved per control cycle. Most principled, most implementation effort; best fit if you want the strongest robustness claims.

Recommendation: prototype with (1) to get the pipeline working end-to-end, then move to (2) or (3) for the actual comparison experiments in Stage 6 — don't publish results based on (1) alone unless time-constrained.

---

## 12. Stage 6: Baseline vs. adaptive controller (main experiment)

**Controller A:** conventional cooperative control (Stage 4).
**Controller B:** kinematic-aware adaptive coordination (Stage 5).

Run identical trajectories. Compare:

| Metric | Baseline | Adaptive |
|---|---|---|
| Object position error | | |
| Object orientation error | | |
| Relative grasp error | | |
| Minimum manipulability | | |
| Jacobian condition | | |
| Maximum joint velocity | | |
| Joint-limit proximity | | |
| Friction-cone margin | | |
| Control effort | | |
| Task completion | | |

**Trial design (new — this is the difference between an experiment and an anecdote):** randomize initial cube pose, friction coefficient, and (later, once Stage 8 exists) disturbance timing across N repetitions (target N ≈ 20–50) per controller. Report distributions (mean ± spread, or a non-parametric comparison) rather than single-run point comparisons.

**Research question:** does kinematic-aware redistribution improve cooperative manipulation performance when the two manipulators operate in uneven or poorly conditioned configurations?

---

## 13. Stage 7: Contact uncertainty

Vary contact conditions the controller doesn't know have changed:

- Experiment A: high friction
- Experiment B: medium friction
- Experiment C: low friction
- Experiment D: different contact stiffness
- Experiment E: different contact damping
- Experiment F: different grasp locations

**Measure:** object slip, object pose error, contact force, grasp failure, recovery time.

**Outcome:** a robustness study.

---

## 14. Stage 8: Disturbance rejection

Deliberately disturb the system:

- Disturbance 1: external lateral force
- Disturbance 2: external rotational impulse
- Disturbance 3: sudden increase in object mass
- Disturbance 4: change in object centre of mass

**Question:** can the cooperative controller recover the desired object trajectory without losing the grasp?

---

## 15. Stage 9: Admittance control (experimental extension, not the primary contribution)

```
External force → Admittance → Compliant motion → Cooperative controller → Dual UR10e
```

**Controller A:** position/cooperative controller.
**Controller B:** cooperative controller + admittance.

Run identical disturbances (Stage 8). Measure: peak contact force, object pose error, recovery time, object displacement, grasp stability, control effort.

**Research question:** does compliant admittance-based behaviour improve disturbance rejection while maintaining cooperative manipulation accuracy?

Kinematic-aware coordination (Stage 5) is the primary contribution; admittance is an extension. Keep that framing — it keeps the project technically focused and avoids reading as a checklist of robotics buzzwords.

---

## 16. Stage 10: Human-guided telemanipulation (stretch)

Only after the autonomous system works. Introduce an HTC tracker:

```
HTC Tracker → Desired Object Pose → Cooperative Controller → UR10e-L + UR10e-R → Cube
```

The human specifies object-level intention; the controller decides how the two robots achieve it — a more sophisticated architecture than direct joint/pose mapping to both arms.

---

## 17. Final experimental matrix and recommended scope

| Experiment | Purpose | Priority |
|---|---|---|
| E1 | Single-arm kinematic validation | Core |
| E2 | Independent dual-arm baseline | Core |
| E3 | Cooperative grasp stability | Core |
| E4 | Baseline cooperative manipulation | Core |
| E5 | Kinematic-aware adaptive coordination | Core |
| E6 | Contact/friction robustness | Core |
| E7 | External disturbance rejection | Core |
| E8 | Position control vs. admittance | Stretch |
| E9 | Human-guided telemanipulation | Stretch |
| E10 | Generalization across robot configurations | Stretch |

**Recommended scope:** treat E1–E7 as the complete, defensible project. Only proceed to E8–E10 once E1–E7 produce clean results and time remains — don't split effort across all ten from the start.

---

## 18. Hypotheses

- **H1:** Kinematic-aware coordination reduces poor robot configurations during cooperative manipulation.
- **H2:** Adaptive redistribution maintains object-level tracking while reducing joint-limit/singularity exposure.
- **H3:** The adaptive controller is more robust to asymmetric robot configurations than a fixed coordination strategy.
- **H4:** Admittance control improves recovery from external disturbances without unacceptable degradation in object tracking.
- **H5 (optional):** Object-level teleoperation provides more consistent dual-arm coordination than directly mapping human motion independently to both robot arms.

---

## 19. Data logging spec

Log from day one — every experiment, automatically:

**Object:** position, orientation, linear velocity, angular velocity.

**Both robots:** joint position, joint velocity, joint acceleration, end-effector pose, end-effector velocity, Jacobian, manipulability, Jacobian condition number, joint-limit distance.

**Contact:** contact position, contact force, normal force, tangential force, friction ratio (tangential/normal, against μ), contact state.

**Controller:** desired object pose, actual object pose, pose error, commanded velocity, control effort, computation time.

**Note on realism:** decide up front whether logged contact force is read directly from the physics engine (ground truth) or passed through a simulated wrist F/T sensor model with noise — this matters if you want the eventual report to say anything about real-world transfer.

This produces proper plots, not screenshots of the sim.

---

## 20. Final deliverables

1. **Digital twin** — complete dual-UR10e MuJoCo environment (MoveIt Pro robot config).
2. **ROS 2 control architecture** — modular nodes for robot state, object state, cooperative controller, kinematic evaluation, trajectory generation, data logging.
3. **Baseline controller** — conventional cooperative manipulation.
4. **Proposed controller** — kinematic-aware adaptive coordination.
5. **Optional compliant controller** — admittance-based disturbance handling.
6. **Experimental dataset** — all logged simulation trajectories.
7. **Evaluation** — quantitative comparison of controllers, across randomized trials (§12).
8. **Technical report** — problem → related work → methodology → experiments → results → limitations → conclusions.

---

## 21. Limitations & sim-to-real considerations (new)

State these explicitly in the final report rather than leaving them implicit:

- Entirely simulation-based; no physical actuator dynamics, real sensor noise, or real-world contact non-idealities.
- Flat-pad friction-only grasping has a bounded envelope of achievable rotation without slip — characterize this rather than treating it as solved.
- Base-to-base calibration is ground-truth in sim; a real deployment would need an actual extrinsic calibration procedure and would inherit its error into everything downstream.
- MuJoCo contact modeling (`solref`/`solimp` stiffness/damping, friction cone) is an approximation of real compliant-pad contact mechanics — flag as a modeling assumption, not a validated material property, unless a physical pad is eventually fabricated and characterized.
- MuJoCo's solver-level friction-cone shape and no-slip iteration count are themselves a modeling choice, not free tuning knobs to leave at their defaults: Stage 0.5 found the default `cone="pyramidal"` + `noslip_iterations=0` produces a grasp that reads as "slipping" (a small, exactly-constant residual creep, net contact force locked to exactly `m·g` rather than the friction cone's real `mu·N` cap) even at a healthy 1.35–2x friction margin. `cone="elliptic"` with `noslip_iterations>0` is required for any later-stage scene whose grasp-force result actually matters (Stage 4/5 controller validation) — see scripts/stage0_5/squeeze_hold_test.py.

---

## 22. Professional contribution framing

Not: *"Built a dual-arm UR10e simulation."*

Rather: *"Designed and evaluated a kinematic-aware cooperative manipulation framework for spatially separated dual-arm manipulators, investigating friction-constrained motion redistribution, contact robustness, and compliant disturbance rejection in physics-based simulation, positioned against existing load-distribution and joint-limit-aware cooperative control literature."*

Fits alongside the broader portfolio:

```
ITL              → System modelling, identification, computational modelling
Wrist Robot      → Control, teleoperation, real-time systems
Dual UR10e       → Cooperative manipulation, task-space control, kinematic
                   awareness, contact interaction, admittance/telemanipulation
Prehensio        → Industrial manipulation, robotics systems engineering, applied R&D
Dexterous Hand   → High-DoF manipulation, retargeting, learning-based control
```
