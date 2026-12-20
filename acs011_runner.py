
"""ACS-011: Recurrence-Aware Adaptive Computation Selection benchmark."""

from __future__ import annotations

import argparse
import csv
import json
import random
import statistics
import tempfile
import time

from collections import defaultdict
from pathlib import Path

from benchmarks.baselines import AlwaysRecompute, ExactCache
from benchmarks.workloads import generate_workload
from benchmarks.cost_workloads import COMPUTATIONS
from benchmarks.ca_acs_v4 import ContextualCostAdaptiveACS
from benchmarks.ca_acs_v4_session import SessionOnlyACS
from benchmarks.ca_acs_v5 import TwoTierCostAdaptiveACS
from benchmarks.ca_acs_011 import RecurrenceAwareACS


PROJECT_ROOT = Path(__file__).resolve().parent.parent

SCENARIOS = (
    "repeated",
    "slight_change",
    "unique",
    "drift",
)

STRATEGIES = (
    "always_recompute",
    "exact_cache",
    "ca_acs_v4_persistent",
    "ca_acs_v4_session",
    "ca_acs_v5_persistent",
    "ca_acs_v5_session",
    "ca_acs_v6_recurrence_aware",
)

PERSISTENT_STRATEGIES = {
    "ca_acs_v5_persistent",
    "ca_acs_v6_recurrence_aware",
}


def workload_seed(scenario: str, base_seed: int, repeat: int) -> int:
    """Return a deterministic seed according to the scenario policy."""

    if scenario in ("repeated", "drift"):
        return base_seed

    if scenario in ("slight_change", "unique"):
        return base_seed + repeat * 1_000_003

    raise ValueError(f"Unknown scenario: {scenario}")


def diagnostics_of(strategy):
    method = getattr(strategy, "get_diagnostics", None)

    if callable(method):
        return method()

    return {}


def close_strategy(strategy):
    method = getattr(strategy, "close", None)

    if callable(method):
        method()


def summarize(values):
    if not values:
        return {
            "requests": 0,
            "mean": 0,
            "median": 0,
            "stdev": 0,
            "min": 0,
            "max": 0,
        }

    return {
        "requests": len(values),
        "mean": statistics.mean(values),
        "median": statistics.median(values),
        "stdev": statistics.stdev(values) if len(values) > 1 else 0,
        "min": min(values),
        "max": max(values),
    }


def create_strategy(name, database_dir, compute, prior):
    database_dir = Path(database_dir)
    database_dir.mkdir(parents=True, exist_ok=True)

    if name == "always_recompute":
        return AlwaysRecompute(compute)

    if name == "exact_cache":
        return ExactCache(database_dir / "exact.sqlite3", compute)

    if name == "ca_acs_v4_persistent":
        return ContextualCostAdaptiveACS(
            str(database_dir / "v4.sqlite3"),
            compute,
        )

    if name == "ca_acs_v4_session":
        return SessionOnlyACS(compute)

    if name == "ca_acs_v5_persistent":
        return TwoTierCostAdaptiveACS(
            str(database_dir / "v5.sqlite3"),
            compute,
            compute_cost_prior_ns=prior,
        )

    if name == "ca_acs_v5_session":
        return TwoTierCostAdaptiveACS(
            str(database_dir / "unused_session.sqlite3"),
            compute,
            compute_cost_prior_ns=prior,
            lookup_cost_prior_ns=float("inf"),
        )

    if name == "ca_acs_v6_recurrence_aware":
        return RecurrenceAwareACS(
            str(database_dir / "v6.sqlite3"),
            compute,
            compute_cost_prior_ns=prior,
        )

    raise ValueError(f"Unknown strategy: {name}")


def run_strategy(
    strategy,
    strategy_name,
    computation_name,
    scenario,
    seed,
    repeat,
    workload,
    expected,
    measurements,
    diagnostics_rows,
):
    correct_count = 0

    for request_index, inputs in enumerate(workload):
        start = time.perf_counter_ns()
        output = strategy.run(inputs)
        elapsed = time.perf_counter_ns() - start

        if isinstance(output, tuple) and len(output) == 2:
            result, action = output
        else:
            result = output
            action = "result_only"

        correct = result == expected[request_index]

        if correct:
            correct_count += 1

        measurements.append({
            "computation": computation_name,
            "scenario": scenario,
            "seed": seed,
            "repeat": repeat,
            "strategy": strategy_name,
            "request": request_index,
            "elapsed_ns": elapsed,
            "action": action,
            "correct": correct,
        })

    diagnostics_rows.append({
        "computation": computation_name,
        "scenario": scenario,
        "seed": seed,
        "repeat": repeat,
        "strategy": strategy_name,
        "controller_diagnostics": diagnostics_of(strategy),
    })

    return correct_count, len(workload)


def calibrate(compute, size, seed):
    inputs = [
        ((index * 17 + seed) % 1000)
        for index in range(size)
    ]

    samples = []

    for _ in range(5):
        start = time.perf_counter_ns()
        compute(inputs)
        samples.append(time.perf_counter_ns() - start)

    return float(statistics.median(samples))


def write_csv(path, rows):
    if not rows:
        return

    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(rows[0].keys()),
        )
        writer.writeheader()

        for row in rows:
            writer.writerow(row)


def main():
    parser = argparse.ArgumentParser(
        description="Run the ACS-011 seven-strategy benchmark."
    )

    parser.add_argument("--size", type=int, default=30)
    parser.add_argument("--requests", type=int, default=12)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--seed-count", type=int, default=3)

    args = parser.parse_args()

    if min(
        args.size,
        args.requests,
        args.repeats,
        args.seed_count,
    ) <= 0:
        parser.error("All numeric arguments must be positive.")

    output_dir = PROJECT_ROOT / "results" / "acs-011"
    output_dir.mkdir(parents=True, exist_ok=True)

    seeds = list(range(args.seed, args.seed + args.seed_count))

    total_runs = (
        len(COMPUTATIONS)
        * len(SCENARIOS)
        * len(seeds)
        * args.repeats
        * len(STRATEGIES)
    )

    total_requests = total_runs * args.requests

    measurements = []
    diagnostics_rows = []

    correct_total = 0
    request_total = 0

    print("=" * 72)
    print("ACS-011: Recurrence-Aware Adaptive Computation Selection")
    print("=" * 72)
    print(f"Computations: {len(COMPUTATIONS)}")
    print(f"Scenarios:    {len(SCENARIOS)}")
    print(f"Seeds:        {len(seeds)}")
    print(f"Repeats:      {args.repeats}")
    print(f"Strategies:   {len(STRATEGIES)}")
    print(f"Strategy runs:{total_runs:>6}")
    print(f"Requests:     {total_requests}")
    print(f"Output:       {output_dir}")
    print("=" * 72)

    completed_runs = 0

    for computation_name, compute in COMPUTATIONS.items():
        print(f"\n[COMPUTATION] {computation_name}")

        prior = calibrate(
            compute,
            args.size,
            args.seed,
        )

        print(f"  Calibrated compute prior: {prior:.0f} ns")

        for scenario in SCENARIOS:
            print(f"\n  [SCENARIO] {scenario}")

            for base_seed in seeds:
                # Persistent databases are scoped to one computation,
                # scenario and base seed, and survive its repeat loop.
                with tempfile.TemporaryDirectory(
                    prefix="acs011_"
                ) as persistent_temp:

                    persistent_dir = Path(persistent_temp)

                    for repeat in range(args.repeats):
                        current_seed = workload_seed(
                            scenario,
                            base_seed,
                            repeat,
                        )

                        workload = list(
                            generate_workload(
                                scenario,
                                size=args.size,
                                requests=args.requests,
                                seed=current_seed,
                            )
                        )

                        # Independent expected outputs.
                        expected = [
                            compute(inputs)
                            for inputs in workload
                        ]

                        # Consistent warmup before strategy measurements.
                        for inputs in workload[:min(3, len(workload))]:
                            compute(inputs)

                        order = list(STRATEGIES)

                        random.Random(
                            current_seed * 100003 + repeat * 1009
                        ).shuffle(order)

                        print(
                            f"    seed={base_seed}, "
                            f"repeat={repeat + 1}/{args.repeats}, "
                            f"workload_seed={current_seed}"
                        )

                        for strategy_name in order:
                            if strategy_name in PERSISTENT_STRATEGIES:
                                database_dir = persistent_dir / strategy_name
                            else:
                                database_dir = None

                            # Isolate strategies that should not share
                            # persistent state between repeat executions.
                            if database_dir is None:
                                with tempfile.TemporaryDirectory(
                                    prefix="acs011_strategy_"
                                ) as strategy_temp:
                                    strategy = create_strategy(
                                        strategy_name,
                                        strategy_temp,
                                        compute,
                                        prior,
                                    )

                                    try:
                                        correct, requests = run_strategy(
                                            strategy,
                                            strategy_name,
                                            computation_name,
                                            scenario,
                                            current_seed,
                                            repeat,
                                            workload,
                                            expected,
                                            measurements,
                                            diagnostics_rows,
                                        )
                                    finally:
                                        close_strategy(strategy)
                            else:
                                strategy = create_strategy(
                                    strategy_name,
                                    database_dir,
                                    compute,
                                    prior,
                                )

                                try:
                                    correct, requests = run_strategy(
                                        strategy,
                                        strategy_name,
                                        computation_name,
                                        scenario,
                                        current_seed,
                                        repeat,
                                        workload,
                                        expected,
                                        measurements,
                                        diagnostics_rows,
                                    )
                                finally:
                                    close_strategy(strategy)

                            correct_total += correct
                            request_total += requests
                            completed_runs += 1

                            print(
                                f"      {strategy_name}: "
                                f"{correct}/{requests} correct"
                            )

    # Save measurements before evaluating final correctness so that
    # diagnostic data remains available if a strategy fails.
    write_csv(
        output_dir / "measurements.csv",
        measurements,
    )

    # CSV diagnostics are serialized as JSON strings.
    diagnostics_csv_rows = []

    for row in diagnostics_rows:
        diagnostics_csv_rows.append({
            **{
                key: value
                for key, value in row.items()
                if key != "controller_diagnostics"
            },
            "controller_diagnostics": json.dumps(
                row["controller_diagnostics"],
                sort_keys=True,
                default=str,
            ),
        })

    write_csv(
        output_dir / "diagnostics.csv",
        diagnostics_csv_rows,
    )

    grouped = defaultdict(list)

    for row in measurements:
        key = (
            row["computation"],
            row["scenario"],
            row["strategy"],
        )
        grouped[key].append(row["elapsed_ns"])

    aggregation = {}

    for key, values in sorted(grouped.items()):
        computation, scenario, strategy = key

        aggregation.setdefault(computation, {})
        aggregation[computation].setdefault(scenario, {})
        aggregation[computation][scenario][strategy] = summarize(values)

    all_correct = correct_total == request_total

    summary = {
        "experiment": "ACS-011",
        "title": "Recurrence-Aware Adaptive Computation Selection",
        "configuration": {
            "size": args.size,
            "requests_per_workload": args.requests,
            "repeats": args.repeats,
            "base_seeds": seeds,
            "computations": list(COMPUTATIONS.keys()),
            "scenarios": list(SCENARIOS),
            "strategies": list(STRATEGIES),
            "strategy_runs": total_runs,
            "expected_requests": total_requests,
            "seed_policy": {
                "repeated": "same base seed across repeats",
                "drift": "same base seed across repeats",
                "slight_change": (
                    "base_seed + repeat * 1000003"
                ),
                "unique": (
                    "base_seed + repeat * 1000003"
                ),
            },
            "persistent_database_scope": (
                "per computation, scenario and base seed; "
                "shared across repeats for v5 persistent and ACS-011"
            ),
        },
        "execution": {
            "completed_strategy_runs": completed_runs,
            "correct_requests": correct_total,
            "total_requests": request_total,
            "all_correct": all_correct,
        },
        "aggregation": aggregation,
    }

    with (output_dir / "summary.json").open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(summary, file, indent=2)

    print("\n" + "=" * 72)
    print("ACS-011 BENCHMARK COMPLETE")
    print("=" * 72)
    print(f"Strategy runs: {completed_runs}/{total_runs}")
    print(f"Correctness:   {correct_total}/{request_total}")
    print(f"All correct:   {all_correct}")
    print(f"Results:       {output_dir}")

    if not all_correct:
        raise SystemExit(
            "Correctness failure: inspect measurements.csv "
            "and diagnostics.csv."
        )


if __name__ == "__main__":
    main()
