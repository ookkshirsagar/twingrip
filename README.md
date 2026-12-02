# TwinGrip

Two UR10e arms hold one part between flat pads. If an arm gets bumped, its base
is no longer where the robot thinks it is. TwinGrip's **Grip Health Check** has
both arms hold a part, wiggle it, work out the error from the wrist forces and
correct it.

Everything here is **simulation** (MuJoCo and MoveIt Pro). Nothing has run on a
real robot.

> **MoveIt Pro license required.** MoveIt Pro is commercial software from
> PickNik, now a Qualcomm company. To run this project in MoveIt Pro you must buy
> a license ([plans](https://picknik.ai/licensing)), or hold one that PickNik has
> issued to you, such as an academic license. This repository includes no license
> or key. The MuJoCo tests and the Grip Health Check study run without MoveIt Pro.

## Demo

Rendered directly from MuJoCo, outside MoveIt Pro. Clicking a clip opens the
page of its MP4; choose **View raw** there to download it.

| Cooperative lift | Moving a held object |
|---|---|
| [![Two arms lift a cube](docs/media/cooperative_lift.gif)](docs/media/cooperative_lift.mp4) | [![Two arms slide and turn a held cube](docs/media/coordinated_moves.gif)](docs/media/coordinated_moves.mp4) |
| Approach, grip, lift 8 cm, set down. | Baseline controller: lift, slide, turn, return. |

## Status

| Part | State | How it was checked |
|---|---|---|
| Cell model and MoveIt Pro configs | Working | Run in MoveIt Pro 10.2.0 |
| Objectives: grasp and lift, symmetric approach, left-arm reach, single-arm reach, home, left-arm teleoperation | Working | Run in MoveIt Pro 10.2.0 |
| Objectives: independent dual-arm motion, right-arm teleoperation | Not yet run in MoveIt Pro | Independent motion passes the offline collision check |
| Cooperative grasp and baseline controller | Working | Scripted tests in MuJoCo |
| Grip Health Check | Studied in simulation | [Results below](#grip-health-check) |
| Grip Health Check as a MoveIt Pro Objective | Not started | |
| Real robot | Not tested | |

## Grip Health Check

**Problem.** A bumped arm still follows its joint commands exactly, but from a
base that has shifted by some millimetres or degrees. A position-controlled
two-arm grasp then misses the part or squeezes it far too hard.

**Procedure**, for a bumped right arm:

1. Close both pads gently until they press with the usual force.
2. Probe the held part with small shifts and rotations, recording force and
   torque at each wrist.
3. Estimate the remaining base error from those readings and correct it.
4. Repeat steps 2 and 3, then probe once more to verify.

The estimator is a small ensemble of neural networks trained on 40,320 simulated
bumped cells ("twins"). It is compared with a linear fit and with least squares
that runs the simulator in the loop.

### Results

200 random bumps, drawn from the same distribution as the training data. Tool
error is how far the right pad is from where the robot thinks it is. Each cell
shows **median / 95th percentile**. Before the check: 14.7 / 30.9 mm.

| Wrist sensor (assumed noise) | Linear fit | Learned | Learned: under 1 mm and 0.1° |
|---|---|---|---|
| UR10e built-in class (2.5 N, 0.1 Nm) | 1.02 / 2.10 mm | 0.76 / 1.58 mm | 29% |
| Add-on, medium (0.5 N, 0.02 Nm) | 0.53 / 1.24 mm | 0.18 / 0.40 mm | 98% |
| Add-on, fine (0.1 N, 0.005 Nm) | 0.45 / 0.84 mm | 0.06 / 0.15 mm | 100% |

Against simulator least squares, on the same 29 bumps and a single probing
round:

| Wrist sensor | Least squares | Learned |
|---|---|---|
| Built-in class | 1.21 / 4.13 mm | 1.00 / 1.75 mm |
| Medium | 1.04 / 5.23 mm | 0.21 / 0.57 mm |
| Fine | 0.44 / 2.44 mm | 0.11 / 0.33 mm |

Least squares was limited to 20 iterations and took about 13 s per cell.

### What does not work yet

- **Different physics.** On 100 cells simulated with another pad contact model,
  the medium sensor drops from 98% to 65% under 1 mm and 0.1°. The estimator
  also stays too sure of itself: only about 40% of errors fall within twice its
  stated uncertainty (medium and fine sensors), where roughly 95% should.
- **Healthy-cell record.** Judging readings against a record of the cell before
  the bump was expected to help. It made the results worse in this study.
- **Built-in sensors.** With noise at the built-in level, most cells do not
  reach 1 mm and 0.1°.
- **Assumptions.** The sensor noise levels are assumed (the built-in one is
  derived from the UR10e datasheet), only the right arm is bumped, and no real
  sensor data has been used.

Full numbers: [estimator_test.json](results/health_check/estimator_test.json)
and [signal_test.json](results/health_check/signal_test.json).

## The cell

- Two UR10e arms on 0.85 m tables, 1.3 m apart, turned toward a central table
  0.7 m in front of them.
- A 12 cm, 0.3 kg cube on the central table.
- A flat pad on each wrist. The grasp is held by friction alone (friction
  coefficient 0.6 in simulation).

## Requirements

- Ubuntu 24.04 with ROS 2 Jazzy: `ros-jazzy-xacro`,
  `ros-jazzy-ur-description`, `ros-jazzy-robot-state-publisher`,
  `liburdfdom-tools`
- Python 3.12 and [requirements.txt](requirements.txt)
- To run the Objectives: MoveIt Pro 10.2.0 and your own MoveIt Pro license
- For the offline checks: Docker and a `moveit-pro-base` image from a licensed
  MoveIt Pro install

## Run it

Clone:

```bash
git clone https://github.com/ookkshirsagar/twingrip.git
```

```bash
cd twingrip
```

### In MoveIt Pro

First install MoveIt Pro and set up your license key (see PickNik's
[install guide](https://docs.picknik.ai/software_installation/)).

```bash
moveit_pro configure -w "$PWD" -c dual_arm_sim_config
```

```bash
moveit_pro build
```

```bash
moveit_pro run
```

Then start `Grasp And Lift Cube` in the web UI.

### Python tests and studies (no MoveIt Pro needed)

```bash
python3 -m venv ~/mujoco-venv
```

```bash
~/mujoco-venv/bin/pip install -r requirements.txt
```

```bash
source /opt/ros/jazzy/setup.bash
```

```bash
~/mujoco-venv/bin/python3 -m pytest tests/
```

```bash
~/mujoco-venv/bin/python3 scripts/stage3/cooperative_grasp_test.py
```

The Grip Health Check study first simulates the training cells (about 25 minutes
on a fast multi-core CPU), then trains and evaluates (PyTorch uses a GPU if
present):

```bash
~/mujoco-venv/bin/python3 scripts/health_check/make_twins.py --count 40000
```

```bash
~/mujoco-venv/bin/python3 scripts/health_check/estimator_test.py
```

### Offline checks

These start containers from your MoveIt Pro image with the network off. MoveIt
Pro's license terms apply to that image. The checks do not replace running the
Objectives in MoveIt Pro.

Start the simulator and controllers and play the Objectives' moves:

```bash
python3 tools/sim_check/run.py
```

Check every move for collisions with open-source MoveIt. This needs an image
that contains `moveit_core`, such as one built from PickNik's
`moveit_pro_example_ws`; set `MOVEIT_IMAGE` to choose it.

```bash
~/mujoco-venv/bin/python3 tools/moveit_check/verify_waypoints.py
```

## Test results

| Script | What it shows |
|---|---|
| `scripts/verify_stage0.py` | URDF is connected; home pose is within joint limits |
| `scripts/stage0_5/squeeze_hold_test.py` | Hold or slip matches friction theory across a friction sweep |
| `scripts/stage1/kinematics_validation.py` | FK agrees with TF; Jacobian, IK and joint limits pass |
| `scripts/stage1/trajectory_execution_test.py` | One arm tracks a trajectory within velocity limits |
| `scripts/stage2/independent_control_test.py` | Arms planned independently end 94° and 84 mm away from a usable grasp |
| `scripts/stage3/cooperative_grasp_test.py` | Cube lifted 79.5 of 80 mm, about 48 N per pad, no forbidden contact |
| `scripts/stage4/baseline_controller_test.py` | Five moves with the held cube, each within 0.5 mm and 0.2° at the end |

Each script writes its numbers to `results/`.

## Layout

```
src/
  dual_arm_description/   URDF/xacro of the cell, home pose
  dual_arm_base_config/   MoveIt Pro base config: SRDF, controllers, Objectives
  dual_arm_sim_config/    MuJoCo scene and simulator config
twingrip/                 Python package: cell model, IK, collision, control, health check
scripts/                  Stage tests, health check studies, video recording
tools/                    SRDF and waypoint generators, offline checks
tests/                    Unit tests
results/                  Numbers from the latest run of each script
docs/media/               Videos
```

## Notes for MuJoCo and MoveIt Pro users

- A friction grasp needed `cone="elliptic"` and `noslip_iterations` above zero.
  Without them the held object crept even with plenty of friction margin.
- In `build_scene.py`, export with `spec.to_xml()` before ever calling
  `spec.compile()`; the other order saved wrong body poses.
- Check grasps with every collision enabled. An early version of this project
  disabled arm collisions in tests and hid pads that faced away from the cube.

## Background

[PROJECT_SPEC.md](PROJECT_SPEC.md) is the original research plan with related
work. Parts of it are out of date.

## Author

Omkar Chandrakant Kshirsagar (<ookkshirsagar@gmail.com>)

## License

[Apache-2.0](LICENSE). The UR10e meshes and some configuration files come from
other projects; see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
