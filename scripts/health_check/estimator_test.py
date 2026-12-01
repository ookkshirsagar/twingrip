#!/usr/bin/env python3
"""How well can the base error be recovered, and does the whole check work?

Random bumps of the right arm are drawn and checked in simulation.

  single round  linear fit, learned estimator and simulator least squares read
                the same probing data
  whole check   close, probe, correct, probe, correct, verify
  other physics the whole check on cells with a different contact model than
                the one the estimator was trained on
  commissioned  the same, judging readings against a record of each healthy cell

    python3 scripts/health_check/make_twins.py --count 40000
    python3 scripts/health_check/estimator_test.py
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from twingrip.check import HealthCheck, compose, remaining  # noqa: E402
from twingrip.estimator import LearnedEstimator, LinearEstimator, load_twins  # noqa: E402
from twingrip.health import N_ALL, N_BASE, PRIOR, SENSORS, Twins, estimate  # noqa: E402
from twingrip.results import save_results  # noqa: E402

DATA = REPO / "data" / "raw" / "health_twins"
GOOD_TOOL_MM, GOOD_TURN_DEG = 1.0, 0.1


def errors(planner, truths, compensations) -> dict:
    """How far the right arm is still off after applying ``compensations``."""
    pad, _ = planner.cell.fk(planner.arm, planner.steps[0].command[planner.arm])
    lever = pad - planner._base_pose[0]
    left = np.array([remaining(t, c) for t, c in zip(truths, compensations)])
    turned = Rotation.from_rotvec(left[:, 3:6]).apply(lever)
    return {
        "tool_mm": np.linalg.norm(left[:, :3] + turned - lever, axis=1) * 1000,
        "turn_deg": np.degrees(np.linalg.norm(left[:, 3:6], axis=1)),
        "base_shift_mm": np.linalg.norm(left[:, :3], axis=1) * 1000,
    }


def summary(values, mask=None) -> dict:
    mask = np.ones(len(values["tool_mm"]), dtype=bool) if mask is None else mask
    result = {"cells": int(mask.sum())}
    for key, column in values.items():
        chosen = column[mask]
        result[key] = {"median": float(np.median(chosen)), "p95": float(np.quantile(chosen, 0.95)),
                       "worst": float(chosen.max())}
    good = (values["tool_mm"][mask] < GOOD_TOOL_MM) & (values["turn_deg"][mask] < GOOD_TURN_DEG)
    result["fraction_good"] = float(good.mean())
    return result


def line(label, s):
    return (f"  {label:<26}{s['cells']:>5}   tool {s['tool_mm']['median']:6.2f} / {s['tool_mm']['p95']:6.2f} mm"
            f"   turn {s['turn_deg']['median']:6.3f} / {s['turn_deg']['p95']:6.3f} deg   good {s['fraction_good'] * 100:5.1f}%")


def single_round(planner, sensor, estimators, truths, fits, rng) -> dict:
    check = HealthCheck(planner, sensor, rng)
    compensation, reached = check.close_grip(truths)
    readings, lifted = check.probe(truths, compensation)
    result = {"grip_reached": float(reached.mean()), "part_lifted": float(lifted.mean()), "methods": {}}
    predicted = {}
    for name, estimator in estimators.items():
        values, _ = estimator.predict(readings.reshape(len(truths), -1))
        predicted[name] = np.array([compose(c, v) for c, v in zip(compensation, values)])

    subset = np.arange(min(fits, len(truths)))
    if len(subset):
        fitted, started = [], time.perf_counter()
        for i in subset:
            start = np.concatenate([compensation[i], np.zeros(N_ALL - N_BASE)])
            found = estimate(planner, readings[i], sensor, iterations=20,
                             plan=planner.plan_for(compensation[i]), start=start)
            fitted.append(found.base_error)
        result["least_squares_seconds_each"] = (time.perf_counter() - started) / len(subset)
        values = errors(planner, truths[subset], fitted)
        result["methods"]["least squares (same cells)"] = summary(values, lifted[subset])
        for name, chosen in predicted.items():
            result["methods"][f"{name} (same cells)"] = summary(
                errors(planner, truths[subset], chosen[subset]), lifted[subset])
    for name, chosen in predicted.items():
        result["methods"][name] = summary(errors(planner, truths, chosen), lifted)
    result["methods"]["grip closing only"] = summary(errors(planner, truths, compensation), lifted)
    return result


def whole_check(planner, sensor, estimator, truths, rng, cells=None, commissioned=False) -> dict:
    check = HealthCheck(planner, sensor, rng, cells)
    if commissioned:
        check.commission(truths)
    outcome = check.run(truths, estimator, rounds=2)
    stages = {"before": np.zeros((len(truths), N_BASE))}
    stages.update(zip(("grip closed", "after round 1", "after round 2"), outcome["compensation"]))
    result = {"stages": {name: summary(errors(planner, truths, c)) for name, c in stages.items()},
              "part_lifted_at_verification": float(outcome["lifted"][-1].mean())}

    unbumped = truths.copy()
    unbumped[:, :N_BASE] = 0.0
    healthy = check.cells.run(unbumped).force_torque
    plans = [planner.plan_for(c) for c in outcome["compensation"][-1]]

    def force_gap(readings):
        """RMS pad force difference [N] from the same cell had it not been bumped."""
        difference = (readings - healthy).reshape(len(readings), -1, 4, 3)[:, :, [0, 2]]
        return np.sqrt((difference**2).mean(axis=(1, 2, 3)))

    before, after = force_gap(check.cells.run(truths).force_torque), force_gap(check.cells.run(truths, plans).force_torque)
    result["force_difference_from_unbumped_N"] = {
        "before_median": float(np.median(before)),
        "after_median": float(np.median(after)), "after_p95": float(np.quantile(after, 0.95)),
    }
    # Does the estimator know when it is unsure? Compare its claim with the truth.
    left = np.array([remaining(t, c) for t, c in zip(truths, outcome["compensation"][-1])])
    if outcome["std"] is not None:
        result["within_2_sigma"] = float(np.mean(np.abs(left) < 2 * outcome["std"]))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--bumps", type=int, default=200, help="random bumps to check")
    parser.add_argument("--other-bumps", type=int, default=100, help="of those, how many also on other physics")
    parser.add_argument("--fits", type=int, default=30, help="of those, how many also get least squares (slow)")
    parser.add_argument("--threads", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--name", default="estimator_test")
    args = parser.parse_args()

    theta, readings = load_twins(args.data)
    planner = Twins(threads=args.threads)
    other = Twins(threads=args.threads, pads="points")
    print(f"{len(theta)} training twins; {args.bumps} random bumps to check")
    # Bumps come from the assumed prior, with their own seed: never in the training data.
    truths = np.random.default_rng(9001).normal(0.0, 1.0, (args.bumps, N_ALL)) * PRIOR

    before = summary(errors(planner, truths, np.zeros((len(truths), N_BASE))))
    print(line("before any check", before))
    report = {"training_twins": len(theta), "bumps": args.bumps, "before": before,
              "good_means": {"tool_mm": GOOD_TOOL_MM, "turn_deg": GOOD_TURN_DEG}, "sensors": {}}

    for sensor in SENSORS:
        print(f"\n== {sensor.name}  (noise {sensor.force} N, {sensor.torque} Nm)")
        started = time.perf_counter()
        learned = LearnedEstimator(theta, readings, sensor, epochs=args.epochs)
        entry = {"training_seconds": time.perf_counter() - started}
        estimators = {"linear": LinearEstimator(theta, readings, sensor), "learned": learned}

        entry["single_round"] = single_round(planner, sensor, estimators, truths, args.fits,
                                             np.random.default_rng(11))
        print(f" single round (part lifted {entry['single_round']['part_lifted'] * 100:.1f}%)  median / 95th percentile")
        for name, values in entry["single_round"]["methods"].items():
            print(line(name, values))

        loops = {
            "whole check, linear": (estimators["linear"], truths, None, False),
            "whole check, learned": (learned, truths, None, False),
            "whole check, learned, commissioned": (learned, truths, None, True),
            "other physics, learned": (learned, truths[:args.other_bumps], other, False),
            "other physics, learned, commissioned": (learned, truths[:args.other_bumps], other, True),
        }
        for seed, (title, (estimator, bumps, cells, commissioned)) in enumerate(loops.items(), start=12):
            outcome = whole_check(planner, sensor, estimator, bumps, np.random.default_rng(seed),
                                  cells, commissioned)
            entry[title] = outcome
            gap = outcome["force_difference_from_unbumped_N"]
            print(f" {title}: part lifted at verification {outcome['part_lifted_at_verification'] * 100:.1f}%, "
                  f"force difference from unbumped {gap['before_median']:.1f} -> {gap['after_median']:.2f} N"
                  + (f", inside own 2 sigma {outcome['within_2_sigma'] * 100:.0f}%"
                     if "within_2_sigma" in outcome else ""))
            for stage, values in outcome["stages"].items():
                print(line(stage, values))
        report["sensors"][sensor.name] = entry
        save_results("health_check", args.name, report)


if __name__ == "__main__":
    main()
