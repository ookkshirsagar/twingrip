#!/usr/bin/env python3
"""Solve the grasp waypoints, check every move, and write the waypoint file.

    python3 tools/generate_waypoints.py

Objectives refer to these waypoints by name, so joint values live in one place.
Nothing is written if any move breaks its clearance rule.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from twingrip import paths  # noqa: E402
from twingrip.cell import Cell  # noqa: E402
from twingrip.grasp import (  # noqa: E402
    SEGMENTS, check_segment, planner_checker, solve_waypoints, write_waypoints,
)


def main():
    cell = Cell()
    waypoints = solve_waypoints(cell)
    checker = planner_checker(cell)
    failed = False
    for segment in SEGMENTS:
        views = (True, False) if segment.end == "lifted" else (True,)
        for follows in views:
            bad = check_segment(checker, waypoints, segment, cube_follows=follows)
            label = f"{segment.start} -> {segment.end}" + ("" if follows else " (cube left on table)")
            print(f"{label:45s} {'ok' if not bad else f'{len(bad)} VIOLATIONS'}", flush=True)
            for violation in bad[:5]:
                print("    at {:.2f}: {} {:.4f} m".format(*violation))
            failed |= bool(bad)
    if failed:
        sys.exit("waypoints not written")
    write_waypoints(waypoints)
    print(f"wrote {paths.WAYPOINTS.relative_to(paths.REPO)}")


if __name__ == "__main__":
    main()
