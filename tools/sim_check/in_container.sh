#!/usr/bin/env bash
# Runs inside the MoveIt Pro image: build the workspace, start the simulator
# stack, drive it. The repository is mounted read-only at /repo.
set -eo pipefail

export HOME=/tmp/home ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
workspace=$(mktemp -d)
mkdir -p "$HOME"
cp -r /repo/src "$workspace/"

source /opt/overlay_ws/install/setup.bash
cd "$workspace"
colcon build --symlink-install > /out/build.log 2>&1 || { tail -n 40 /out/build.log >&2; exit 1; }
source install/setup.bash

ros2 launch /repo/tools/sim_check/stack.launch.py > /out/stack.log 2>&1 &
stack=$!
trap 'kill -INT "$stack" 2>/dev/null || true' EXIT

for _ in $(seq 1 60); do
  grep -q "SPAWNED-ALL\|process has died" /out/stack.log && break
  sleep 2
done
grep -q "SPAWNED-ALL" /out/stack.log || { echo "controllers did not start, see stack.log" >&2; exit 1; }

timeout 240 python3 /repo/tools/sim_check/drive.py /out
