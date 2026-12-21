#!/usr/bin/env python3
"""Plot weak scaling from weaklog* files in one or more machine folders.

Example:
  python plotWeakScaling.py aurora auroraSingle \
      --labels two-phase single-phase
"""

import argparse
import csv
import glob
import os
import re
import statistics

from plotScaling import ELAPSED_STEP, natural_key, plotnow, read_log


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", nargs="+",
                        help="Folders containing weaklog* files")
    parser.add_argument("--labels", nargs="+",
                        help="Curve labels (default: folder names)")
    parser.add_argument("--output", default="weakScalingPlots",
                        help="Output directory (default: weakScalingPlots)")
    parser.add_argument("--ranks-per-node", type=int, default=12,
                        help="Fallback ranks per node (default: 12 for Aurora)")
    return parser.parse_args()


def elapsed_statistics(filename):
    values = []
    with open(filename, "r", errors="replace") as logfile:
        for line in logfile:
            match = ELAPSED_STEP.search(line)
            if match:
                values.append(float(match.group(2)))
    if not values:
        raise RuntimeError("No elapsedStep records found in %s" % filename)
    steady = values[100:] if len(values) > 100 else values
    ordered = sorted(steady)
    p95_index = min(len(ordered) - 1, int(0.95*len(ordered)))
    return {
        "steady_median": statistics.median(steady),
        "steady_mean": sum(steady)/len(steady),
        "steady_p95": ordered[p95_index],
        "steady_max": max(steady),
    }


def main():
    args = arguments()
    if args.labels and len(args.labels) != len(args.folders):
        raise ValueError("--labels must contain one label per folder")
    labels = args.labels or [os.path.basename(os.path.normpath(folder))
                             for folder in args.folders]

    datasets = []
    for folder, label in zip(args.folders, labels):
        logs = sorted((name for name in glob.glob(
                           os.path.join(folder, "weaklog*"))
                       if os.path.isfile(name)), key=natural_key)
        if not logs:
            raise RuntimeError("No weaklog* files found in %s" % folder)

        rows = []
        for logfile in logs:
            row = read_log(logfile, label, args.ranks_per_node, warmup=0)
            row.update(elapsed_statistics(logfile))
            rows.append(row)
        rows.sort(key=lambda row: row["ranks"])

        reference_time = rows[0]["time_per_step"]
        reference_median = rows[0]["steady_median"]
        for row in rows:
            row["weak_efficiency"] = 100.0*reference_time/row["time_per_step"]
            row["steady_efficiency"] = (
                100.0*reference_median/row["steady_median"])
            row["ideal_time"] = reference_time
        datasets.append((label, rows))

    os.makedirs(args.output, exist_ok=True)
    fields = ["machine", "log", "nodes", "ranks", "lx1", "elements",
              "gll", "gll_per_rank", "time_per_step", "steps_used",
              "weak_efficiency", "steady_efficiency", "steady_median", "steady_mean",
              "steady_p95", "steady_max"]
    csv_name = os.path.join(args.output, "weakScaling.csv")
    with open(csv_name, "w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=fields,
                                extrasaction="ignore")
        writer.writeheader()
        for _, rows in datasets:
            writer.writerows(rows)

    x_values = [[row["ranks"] for row in rows] for _, rows in datasets]
    times = [[row["time_per_step"] for row in rows] for _, rows in datasets]
    ideals = [[row["ideal_time"] for row in rows] for _, rows in datasets]
    efficiencies = [[row["weak_efficiency"] for row in rows]
                    for _, rows in datasets]
    medians = [[row["steady_median"] for row in rows]
               for _, rows in datasets]
    steady_efficiencies = [[row["steady_efficiency"] for row in rows]
                           for _, rows in datasets]

    plotnow(os.path.join(args.output, "weakTimePerStep"), "GPU ranks",
            "Time/step (s)", x_values, times, labels, ptype="loglog",
            ideal_y=ideals)
    plotnow(os.path.join(args.output, "weakParallelEfficiency"), "GPU ranks",
            "Weak-scaling efficiency (%)", x_values, efficiencies, labels,
            ptype="semilogx", ylim=[0, 180])
    plotnow(os.path.join(args.output, "weakSteadyMedian"), "GPU ranks",
            "Median steady time/step (s)", x_values, medians, labels,
            ptype="loglog")
    plotnow(os.path.join(args.output, "weakSteadyEfficiency"), "GPU ranks",
            "Steady-step efficiency (%)", x_values, steady_efficiencies,
            labels, ptype="semilogx", ylim=[0, 110])

    print("%-13s %6s %7s %10s %11s %9s %10s %10s" %
          ("case", "nodes", "ranks", "M GLL/GPU", "time/step",
           "eff.(%)", "median", "p95"))
    for label, rows in datasets:
        for row in rows:
            print("%-13s %6d %7d %10.3f %11.5f %9.2f %10.5f %10.5f" %
                  (label, row["nodes"], row["ranks"],
                   row["gll_per_rank"]/1e6, row["time_per_step"],
                   row["weak_efficiency"], row["steady_median"],
                   row["steady_p95"]))
    print("\nWrote weak-scaling plots and %s" % csv_name)


if __name__ == "__main__":
    main()
