#!/usr/bin/env bash
# Runs inside a MoveIt Pro image with the repository mounted read-only at /repo
# and the query files at /query. Prints only the checker's JSON on stdout.
set -eo pipefail
{
  source /opt/overlay_ws/install/setup.bash

  # Let $(find dual_arm_description) resolve to the mounted source package, so
  # the URDF is expanded exactly as MoveIt Pro would expand it.
  prefix=/tmp/prefix
  mkdir -p "$prefix/share/ament_index/resource_index/packages"
  touch "$prefix/share/ament_index/resource_index/packages/dual_arm_description"
  ln -sfn /repo/src/dual_arm_description "$prefix/share/dual_arm_description"
  export AMENT_PREFIX_PATH="$prefix:$AMENT_PREFIX_PATH"

  # Checked states place the cube themselves, as the simulator config does;
  # random sampling for the SRDF keeps it on the table.
  attachment=fixed
  if [ "$1" = check ]; then attachment=free; fi
  xacro /repo/src/dual_arm_description/urdf/dual_arm_cell.urdf.xacro ros2_control_hardware:=none \
    cube_attachment:=$attachment >/tmp/cell.urdf
  cmake -S /repo/tools/moveit_check -B /tmp/build -DCMAKE_BUILD_TYPE=Release
  cmake --build /tmp/build -j
} 1>&2

exec /tmp/build/moveit_check "$1" /tmp/cell.urdf "$2" "$3"
