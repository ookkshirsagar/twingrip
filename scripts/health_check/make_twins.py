#!/usr/bin/env python3
"""Simulate many randomly bumped cells and store their wrist readings.

The learned estimator is trained on this. Saves in pieces, so a stopped run
keeps what it has; running again adds more.

    python3 scripts/health_check/make_twins.py --count 40000 --threads 12
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from twingrip.health import Twins  # noqa: E402

OUT = REPO / "data" / "raw" / "health_twins"
PIECE = 960


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--count", type=int, default=40000, help="total number of twins wanted")
    parser.add_argument("--threads", type=int, default=None, help="processor threads (default: all)")
    args = parser.parse_args()

    twins = Twins(threads=args.threads)
    OUT.mkdir(parents=True, exist_ok=True)
    started, made = time.perf_counter(), 0
    for index in range(int(np.ceil(args.count / PIECE))):
        path = OUT / f"piece_{index:04d}.npz"
        if path.exists():
            continue
        # Each piece has its own seed, so the data does not depend on interruptions.
        thetas = twins.gripped_samples(np.random.default_rng([2026, index]), PIECE)
        readings = twins.run(thetas)
        partial = path.with_suffix(".partial.npz")
        np.savez_compressed(partial, theta=thetas, force_torque=readings.force_torque.astype(np.float32),
                            part_height=readings.part_height.astype(np.float32),
                            checkpoints=np.array(twins.checkpoints))
        partial.rename(path)
        made += PIECE
        rate = made / (time.perf_counter() - started)
        print(f"piece {index:3d} saved; {rate:.1f} twins/s", flush=True)
    print("done")


if __name__ == "__main__":
    main()
