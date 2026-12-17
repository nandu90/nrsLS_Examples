#!/usr/bin/env python3
"""Plot nondimensional bubble rise velocity from bubble.dat.

The experimental reference is the measured terminal velocity reported by
Chavez et al. (2021): 228.69 +/- 42.10 mm/s.  Both values are normalized by
the simulation velocity scale U = sqrt(g D), with D = 5 mm.  The
wall-corrected experimental velocity is intentionally not plotted.
"""

from cycler import cycler
import argparse
from pathlib import Path

import numpy as np

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt


COLORS = ["#0072B2", "#D55E00", "#009E73", "#CC0000", "#990099"]

GRAVITY = 9.81
BUBBLE_DIAMETER = 5.0e-3
VELOCITY_SCALE = np.sqrt(GRAVITY * BUBBLE_DIAMETER)

EXPERIMENT_VELOCITY = 228.69e-3
EXPERIMENT_STD = 42.10e-3
EXPERIMENT_VELOCITY_ND = EXPERIMENT_VELOCITY / VELOCITY_SCALE
EXPERIMENT_STD_ND = EXPERIMENT_STD / VELOCITY_SCALE


def plotnow(fname, xlabel, ylabel, x, y, labels,
            linestyles=None, markers=None, colors=None,
            uncertainty=None, ylim=None, xlim=None):
    """Project plotting convention with an optional uncertainty band."""
    default_cycler = (
        cycler(color=COLORS)
        * cycler(linestyle=["-"])
        * cycler(marker=[""])
    )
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
    markers = markers or [""] * len(y)
    colors = colors or [COLORS[i % len(COLORS)] for i in range(len(y))]

    if uncertainty is not None:
        band_x, band_lower, band_upper, band_color = uncertainty
        ax.fill_between(
            band_x,
            band_lower,
            band_upper,
            color=band_color,
            alpha=0.18,
            linewidth=0,
            label="_nolegend_",
        )

    for i in range(len(y)):
        ax.plot(
            x[i],
            y[i],
            label=labels[i],
            linestyle=linestyles[i],
            marker=markers[i],
            color=colors[i],
            linewidth=2.0,
        )

    ax.grid()
    ax.legend(loc="best", fontsize=12)
    fig.savefig(str(fname) + ".pdf", bbox_inches="tight", dpi=100)
    fig.savefig(str(fname) + ".png", bbox_inches="tight", dpi=100)
    plt.close(fig)


def arguments():
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=here / "bubble.dat",
        help="bubble.dat path (default: file beside this script)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=here / "bubbleVelocity",
        help="output basename without extension (default: bubbleVelocity)",
    )
    parser.add_argument("--t-min", type=float, default=None)
    parser.add_argument("--t-max", type=float, default=None)
    return parser.parse_args()


def read_velocity(filename, t_min=None, t_max=None):
    values = np.loadtxt(filename, comments="#", ndmin=2)
    if values.shape[1] < 6:
        raise RuntimeError(
            f"Expected at least 6 columns in {filename}, got {values.shape[1]}"
        )

    time = values[:, 0]
    velocity = values[:, 5]
    keep = np.isfinite(time) & np.isfinite(velocity)
    if t_min is not None:
        keep &= time >= t_min
    if t_max is not None:
        keep &= time <= t_max
    if not np.any(keep):
        raise RuntimeError("No samples remain after applying the time limits")
    return time[keep], velocity[keep]


def main():
    args = arguments()
    time, velocity = read_velocity(args.input, args.t_min, args.t_max)

    experimental = np.full_like(time, EXPERIMENT_VELOCITY_ND)
    lower = np.full_like(
        time, EXPERIMENT_VELOCITY_ND - EXPERIMENT_STD_ND
    )
    upper = np.full_like(
        time, EXPERIMENT_VELOCITY_ND + EXPERIMENT_STD_ND
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    plotnow(
        args.output,
        r"$t^* = tU/D$",
        r"$u_b/U$",
        [time, time],
        [velocity, experimental],
        ["nekRS-LS", "Experiment"],
        linestyles=["-", "--"],
        markers=["", ""],
        colors=[COLORS[0], COLORS[1]],
        uncertainty=(time, lower, upper, COLORS[1]),
        xlim=[time[0], time[-1]],
    )

    print(f"wrote: {args.output}.pdf")
    print(f"wrote: {args.output}.png")
    print(
        "experiment nondimensional velocity: "
        f"{EXPERIMENT_VELOCITY_ND:.6f} +/- {EXPERIMENT_STD_ND:.6f}"
    )


if __name__ == "__main__":
    main()
