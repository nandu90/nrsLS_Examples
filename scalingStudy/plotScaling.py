#!/usr/bin/env python3
"""Generate strong-scaling plots from one or more folders of nekRS logs.

Examples
--------
  python plotScaling.py aurora
  python plotScaling.py aurora frontier polaris
  python plotScaling.py aurora auroraSingle --labels "Aurora two-phase" "Aurora single-phase"
  python plotScaling.py aurora --output plots --warmup 20
  python plotScaling.py newMachine --ranks-per-node newMachine=8

Each input directory is treated as one machine/curve and all files matching
``log*`` are read.  A trailing integer in the log name is interpreted as the
node count (for example, ``log128`` is a 128-node run).
"""

from cycler import cycler
import argparse
import csv
import glob
import os
import re

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt


FLOAT = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?"
ELAPSED_STEP = re.compile(
    r"step=\s*(\d+)\s+elapsedStep=\s*(%s)s(?:\s+elapsedStepSum=\s*(%s)s)?"
    % (FLOAT, FLOAT))
RUNTIME_HEADER = re.compile(
    r"runtime statistics \(step=\s*(\d+)\s+totalElapsed=\s*(%s)s" % FLOAT)
SOLVE_TIME = re.compile(r"^\s*solve\s+(%s)s" % FLOAT)
MESH = re.compile(r"lx1=(\d+),\s*lelt=\d+,\s*lelg=(\d+)")
TOTAL_RANKS = re.compile(r"jit-compiling for >=\s*(\d+) MPI tasks")
NODE_SUFFIX = re.compile(r"(\d+)(?:\.[^.]+)?$")

# One accelerator/MPI rank per tile or GPU for the production launch scripts.
DEFAULT_RANKS_PER_NODE = {"aurora": 12, "polaris": 4, "frontier": 8}
COLORS = ["#0072B2", "#D55E00", "#009E73", "#CC0000", "#990099"]
MACHINE_COLORS = {
    "aurora": COLORS[0],
    "polaris": COLORS[1],
    "frontier": COLORS[2],
}


def curve_style(label):
    """Use color for system and line style for single/two-phase physics."""
    key = label.lower()
    single_phase = key.endswith("single")
    machine = key[:-len("single")] if single_phase else key
    return machine, ("--" if single_phase else "-")


def plotnow(fname, xlabel, ylabel, x, y, labels, ptype="line",
            colors=None, linestyles=None, markers=None, ylim=None, xlim=None,
            ideal_y=None):
    """Project plotting convention, with optional same-color ideal curves."""
    default_cycler = (cycler(color=COLORS) * cycler(linestyle=["-"]) *
                      cycler(marker=[""]))
    plt.rc("lines", linewidth=1)
    plt.rc("axes", prop_cycle=default_cycler)
    fig = plt.figure(figsize=(8, 5))
    ax = fig.add_subplot(111)

    ax.set_xlabel(xlabel, fontsize=15)
    ax.set_ylabel(ylabel, fontsize=15)
    ax.tick_params(axis="both", labelsize=12)
    if ylim:
        ax.set_ylim(ylim[0], ylim[1])
    if xlim:
        ax.set_xlim(xlim[0], xlim[1])

    linestyles = linestyles or ["-"] * len(y)
    markers = markers or ["o"] * len(y)
    colors = colors or [COLORS[i % len(COLORS)] for i in range(len(y))]
    for i in range(len(y)):
        color = colors[i]
        plotter = {"line": ax.plot, "semilogx": ax.semilogx,
                   "semilogy": ax.semilogy}.get(ptype, ax.loglog)
        plotter(x[i], y[i], label=labels[i], linestyle=linestyles[i],
                marker=markers[i], linewidth=2.0, color=color)
        if ideal_y is not None:
            plotter(x[i], ideal_y[i], label="_nolegend_", linestyle=":",
                    marker="", linewidth=1.5, color=color)

    ax.grid()
    ax.legend(loc="best", fontsize=12)
    fig.savefig(fname + ".pdf", bbox_inches="tight", dpi=100)
    fig.savefig(fname + ".png", bbox_inches="tight", dpi=100)
    plt.close()


def natural_key(path):
    return [int(part) if part.isdigit() else part.lower()
            for part in re.split(r"(\d+)", path)]


def parse_overrides(values):
    result = {}
    for value in values:
        if "=" not in value:
            raise ValueError("Expected NAME=COUNT for --ranks-per-node: %s" % value)
        name, count = value.rsplit("=", 1)
        result[name.lower()] = int(count)
    return result


def node_count(filename):
    match = NODE_SUFFIX.search(os.path.basename(filename))
    if not match:
        raise RuntimeError(
            "Cannot infer nodes from %s; end the log name with its node count"
            % filename)
    return int(match.group(1))


def read_log(filename, machine, ranks_per_node, warmup):
    nodes = node_count(filename)
    lx1 = lelg = ranks = None
    solve_time = solve_steps = None
    elapsed = []
    last_step_sum = None

    with open(filename, "r", errors="replace") as logfile:
        for line in logfile:
            match = MESH.search(line)
            if match:
                lx1, lelg = map(int, match.groups())
            match = TOTAL_RANKS.search(line)
            if match:
                ranks = int(match.group(1))
            match = ELAPSED_STEP.search(line)
            if match:
                step = int(match.group(1))
                elapsed.append((step, float(match.group(2))))
                if match.group(3) is not None:
                    last_step_sum = (step, float(match.group(3)))
            match = RUNTIME_HEADER.search(line)
            if match:
                solve_steps = int(match.group(1))
            match = SOLVE_TIME.search(line)
            if match:
                solve_time = float(match.group(1))

    if lx1 is None or lelg is None:
        raise RuntimeError("No lx1/lelg mesh metadata found in %s" % filename)
    if ranks is None:
        if ranks_per_node is None:
            raise RuntimeError(
                "No total rank count in %s and ranks/node is unknown for %s"
                % (filename, machine))
        ranks = nodes * ranks_per_node

    if warmup:
        samples = [value for step, value in elapsed if step > warmup]
        if not samples:
            raise RuntimeError("No elapsedStep samples after warmup in %s" % filename)
        time_per_step = sum(samples) / len(samples)
        steps_used = len(samples)
    elif solve_time is not None and solve_steps:
        time_per_step = solve_time / solve_steps
        steps_used = solve_steps
    elif last_step_sum is not None:
        time_per_step = last_step_sum[1] / last_step_sum[0]
        steps_used = last_step_sum[0]
    elif elapsed:
        time_per_step = sum(value for _, value in elapsed) / len(elapsed)
        steps_used = len(elapsed)
    else:
        raise RuntimeError("No elapsed-step timing found in %s" % filename)

    gll = lelg * lx1 ** 3
    return {"machine": machine, "log": filename, "nodes": nodes,
            "ranks": ranks, "lx1": lx1, "elements": lelg, "gll": gll,
            "gll_per_rank": gll / ranks, "time_per_step": time_per_step,
            "steps_used": steps_used}


def arguments():
    parser = argparse.ArgumentParser(description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folders", nargs="+",
                        help="Machine folders containing log* files")
    parser.add_argument("--labels", nargs="+", metavar="LABEL",
                        help=("Plot labels in the same order as folders; "
                              "quote labels containing spaces"))
    parser.add_argument("--output", default="scalingPlots",
                        help="Output directory (default: scalingPlots)")
    parser.add_argument("--warmup", type=int, default=0, metavar="STEPS",
                        help=("Discard this many initial steps and average the "
                              "remaining elapsedStep values (default: use the "
                              "final solve time divided by completed steps)"))
    parser.add_argument("--ranks-per-node", action="append", default=[],
                        metavar="NAME=COUNT",
                        help="Override/inject ranks per node; repeat as needed")
    return parser.parse_args()


def main():
    args = arguments()
    overrides = parse_overrides(args.ranks_per_node)
    if args.labels is not None and len(args.labels) != len(args.folders):
        raise ValueError("--labels requires exactly one label per folder")
    rank_map = dict(DEFAULT_RANKS_PER_NODE)
    rank_map.update(overrides)
    datasets = []

    for folder_index, folder in enumerate(args.folders):
        machine = os.path.basename(os.path.normpath(folder))
        plot_label = (args.labels[folder_index]
                      if args.labels is not None else machine)
        logs = sorted((path for path in glob.glob(os.path.join(folder, "log*"))
                       if os.path.isfile(path)), key=natural_key)
        if not logs:
            raise RuntimeError("No log* files found in %s" % folder)
        base_machine, _ = curve_style(machine)
        rows = [read_log(path, machine,
                         rank_map.get(base_machine), args.warmup)
                for path in logs]
        rows.sort(key=lambda row: row["nodes"])

        reference = rows[0]
        for row in rows:
            row["speedup"] = reference["time_per_step"] / row["time_per_step"]
            row["efficiency"] = (100.0 * row["speedup"] *
                                 reference["ranks"] / row["ranks"])
            row["ideal_time"] = (reference["time_per_step"] *
                                 reference["ranks"] / row["ranks"])
        datasets.append((machine, plot_label, rows))

    os.makedirs(args.output, exist_ok=True)
    fields = ["machine", "log", "nodes", "ranks", "lx1", "elements",
              "gll", "gll_per_rank", "time_per_step", "steps_used",
              "speedup", "efficiency"]
    csv_name = os.path.join(args.output, "scaling.csv")
    with open(csv_name, "w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for _, _, rows in datasets:
            writer.writerows(rows)

    # Sort each curve by GLL/rank to match the convention in priorPlots.png.
    labels, x_values, times, ideals, efficiencies = [], [], [], [], []
    curve_colors, curve_linestyles = [], []
    fallback_colors = {}
    for machine, plot_label, rows in datasets:
        plotted = sorted(rows, key=lambda row: row["gll_per_rank"])
        labels.append(plot_label)
        x_values.append([row["gll_per_rank"] for row in plotted])
        times.append([row["time_per_step"] for row in plotted])
        ideals.append([row["ideal_time"] for row in plotted])
        efficiencies.append([row["efficiency"] for row in plotted])
        base_machine, linestyle = curve_style(machine)
        if base_machine not in MACHINE_COLORS and base_machine not in fallback_colors:
            fallback_colors[base_machine] = COLORS[
                (len(MACHINE_COLORS) + len(fallback_colors)) % len(COLORS)]
        curve_colors.append(MACHINE_COLORS.get(
            base_machine, fallback_colors.get(base_machine)))
        curve_linestyles.append(linestyle)

    plotnow(os.path.join(args.output, "timePerStep"), "GLL/Rank",
            "Time/step (s)", x_values, times, labels, ptype="loglog",
            colors=curve_colors, linestyles=curve_linestyles,
            ideal_y=ideals)
    plotnow(os.path.join(args.output, "parallelEfficiency"), "GLL/Rank",
            "Parallel efficiency (%)", x_values, efficiencies, labels,
            ptype="semilogx", colors=curve_colors,
            linestyles=curve_linestyles, ylim=[0, 110])

    print("%-12s %7s %8s %12s %12s %11s" %
          ("machine", "nodes", "ranks", "M GLL/rank", "time/step", "eff.(%)"))
    for machine, _, rows in datasets:
        for row in rows:
            print("%-12s %7d %8d %12.3f %12.5g %11.2f" %
                  (machine, row["nodes"], row["ranks"],
                   row["gll_per_rank"] / 1e6, row["time_per_step"],
                   row["efficiency"]))
    print("\nWrote %s.{png,pdf}, %s.{png,pdf}, and %s" %
          (os.path.join(args.output, "timePerStep"),
           os.path.join(args.output, "parallelEfficiency"), csv_name))


if __name__ == "__main__":
    main()
