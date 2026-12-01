#!/usr/bin/env python3
"""Can wrist force readings reveal every direction of a moved arm base?

Perturbs each parameter of the simulated cell, measures how the pad forces and
torques respond during the probing moves, and works out the smallest error each
sensor class could resolve, with friction, stiffnesses and part placement also
unknown. Also checks that the probing moves are collision free.

    python3 scripts/health_check/signal_test.py
"""
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from twingrip.description import ARMS  # noqa: E402
from twingrip.health import (  # noqa: E402
    BASE_ERROR, N_ALL, N_BASE, PARAMETERS, PRIOR, SENSORS, Twins, posterior_std,
)
from twingrip.results import save_results  # noqa: E402
from twingrip.sim import ContactMonitor  # noqa: E402


def check_probe_moves(twins) -> dict:
    """Play the healthy probe plan step by step and watch every contact."""
    cell = twins.cell
    cell.reset()
    cell.load_state(cell.save_state())
    for arm in ARMS:
        cell.data.qpos[cell.qadr[arm]] = twins.start[arm]
    monitor = ContactMonitor(cell)
    for command in twins.control:
        cell.data.ctrl[:] = command
        cell.step()
        monitor.update()
    return monitor.report()


def main():
    twins = Twins()
    contacts = check_probe_moves(twins)
    print(f"probe moves free of unwanted contact: {contacts['clean']} {contacts['violations_mm']}")

    nominal = twins.run(np.zeros(N_ALL))
    held = nominal.part_height[0][list(twins.checkpoints).index("held"):]
    print(f"part rise during probing: {held.min() * 1000:.1f} to {held.max() * 1000:.1f} mm;"
          f" largest unsteadiness {nominal.unsteadiness.max():.4f} N or Nm")

    start = time.perf_counter()
    _, jacobian = twins.jacobian(np.zeros(N_ALL))
    elapsed = time.perf_counter() - start
    rollouts = 2 * N_ALL + 1
    sim_seconds = len(twins.control) * twins.cell.model.opt.timestep
    speed = {"twins": rollouts, "simulated_seconds_each": sim_seconds, "wall_seconds": elapsed,
             "times_real_time_total": rollouts * sim_seconds / elapsed}
    print(f"speed: {rollouts} twins x {sim_seconds:.1f} s in {elapsed:.2f} s "
          f"({speed['times_real_time_total']:.0f}x real time on this processor)")

    count = len(twins.checkpoints)
    probe_sets = {
        "one steady hold": ["held"],
        "hold + second squeeze": ["on table", "held", "squeezed"],
        "all probing moves": list(twins.checkpoints),
    }
    resolution = {}
    for sensor in SENSORS:
        resolution[sensor.name] = {}
        for label, wanted in probe_sets.items():
            rows = np.concatenate([np.arange(12) + 12 * twins.checkpoints.index(c) for c in wanted])
            std = posterior_std(jacobian, sensor.sigma(count), rows)
            resolution[sensor.name][label] = {
                p.name: {"std": float(s * p.to_unit), "unit": p.unit,
                         "fraction_of_prior": float(s / p.prior)}
                for p, s in zip(PARAMETERS[:N_BASE], std[:N_BASE])
            }

    print("\nresolvable base error, 1 sigma (mm for shifts, deg for turns)")
    header = "".join(f"{p.name:>10}" for p in BASE_ERROR)
    print(f"{'sensor':<18}{'probing':<24}{header}")
    for sensor_name, sets in resolution.items():
        for label, values in sets.items():
            print(f"{sensor_name:<18}{label:<24}"
                  + "".join(f"{values[p.name]['std']:>10.3f}" for p in BASE_ERROR))
    print(f"{'(before measuring)':<42}" + "".join(f"{p.prior * p.to_unit:>10.3f}" for p in BASE_ERROR))

    # How far from linear is the response? Matters for how a fit must be done.
    rng = np.random.default_rng(1)
    thetas = rng.normal(0.0, 0.6, size=(32, N_ALL)) * PRIOR
    actual = twins.run(thetas).force_torque.reshape(len(thetas), -1)
    base = nominal.force_torque.reshape(-1)
    error = actual - (base + thetas @ jacobian.T)
    change = actual - base
    nonlinearity = float(np.sqrt(np.mean(error**2) / np.mean(change**2)))
    print(f"\nlinear prediction misses {nonlinearity * 100:.0f}% of the response to random errors")

    save_results("health_check", "signal_test", {
        "probe_contacts": contacts, "checkpoints": twins.checkpoints, "speed": speed,
        "resolution": resolution, "nonlinear_fraction": nonlinearity,
        "assumed_prior_std": {p.name: [p.prior * p.to_unit, p.unit] for p in PARAMETERS},
        "sensor_noise_std": {s.name: {"force_N": s.force, "torque_Nm": s.torque} for s in SENSORS},
    })
    sys.exit(0 if contacts["clean"] else 1)


if __name__ == "__main__":
    main()
