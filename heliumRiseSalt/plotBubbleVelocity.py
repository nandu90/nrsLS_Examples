#!/usr/bin/env python3
"""Plot all bubble and interface diagnostics recorded in bubble.dat.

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
PIPE_DIAMETER = 19.4e-3
PIPE_RADIUS_ND = 0.5 * PIPE_DIAMETER / BUBBLE_DIAMETER

EXPERIMENT_VELOCITY = 228.69e-3
EXPERIMENT_STD = 42.10e-3
EXPERIMENT_VELOCITY_ND = EXPERIMENT_VELOCITY / VELOCITY_SCALE
EXPERIMENT_STD_ND = EXPERIMENT_STD / VELOCITY_SCALE


def plotnow(fname, xlabel, ylabel, x, y, labels,
            linestyles=None, markers=None, colors=None,
            uncertainty=None, ylim=None, xlim=None, yscale=None):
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

    if yscale:
        ax.set_yscale(yscale)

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
    handles, legend_labels = ax.get_legend_handles_labels()
    if handles:
        ax.legend(handles, legend_labels, loc="best", fontsize=12)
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
        help="velocity-plot basename without extension (default: bubbleVelocity)",
    )
    parser.add_argument(
        "--area-output",
        type=Path,
        default=here / "bubbleArea",
        help="area-plot basename without extension (default: bubbleArea)",
    )
    parser.add_argument(
        "--volume-output",
        type=Path,
        default=here / "bubbleVolumeError",
        help=("volume-error plot basename without extension "
              "(default: bubbleVolumeError)"),
    )
    parser.add_argument(
        "--radial-output",
        type=Path,
        default=here / "bubbleRadialLocation",
        help=("radial-location plot basename without extension "
              "(default: bubbleRadialLocation)"),
    )
    parser.add_argument("--t-min", type=float, default=None)
    parser.add_argument("--t-max", type=float, default=None)
    return parser.parse_args()


def read_history(filename, t_min=None, t_max=None):
    values = np.loadtxt(filename, comments="#", ndmin=2)
    if values.shape[1] < 16:
        raise RuntimeError(
            f"Expected at least 16 columns in {filename}, got {values.shape[1]}"
        )

    time = values[:, 0]
    initial_volume = values[0, 7]
    keep = np.all(np.isfinite(values[:, :16]), axis=1)
    if t_min is not None:
        keep &= time >= t_min
    if t_max is not None:
        keep &= time <= t_max
    if not np.any(keep):
        raise RuntimeError("No samples remain after applying the time limits")
    return values[keep, :16], initial_volume


def main():
    args = arguments()
    history, initial_volume = read_history(
        args.input, args.t_min, args.t_max
    )
    time = history[:, 0]
    position = history[:, 1:4]
    bubble_velocity = history[:, 4:7]
    volume = history[:, 7]
    area = history[:, 9]
    sphericity = history[:, 10]
    interface_thickness = history[:, 11]
    pressure_jump = history[:, 12]
    interface_velocity = history[:, 13:16]
    velocity = bubble_velocity[:, 1]
    radial_location = np.hypot(position[:, 0], position[:, 2])
    relative_volume_error = np.abs(volume - initial_volume) / initial_volume
    positive_volume_error = np.where(
        relative_volume_error > 0.0, relative_volume_error, np.nan
    )
    initial_interface_thickness = interface_thickness[0]
    relative_interface_thickness = (
        interface_thickness / initial_interface_thickness
    )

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
        ["", "Experiment"],
        linestyles=["-", "--"],
        markers=["", ""],
        colors=[COLORS[0], COLORS[1]],
        uncertainty=(time, lower, upper, COLORS[1]),
        xlim=[time[0], time[-1]],
    )
    plotnow(
        args.area_output,
        r"$t^* = tU/D$",
        r"$A/D^2$",
        [time],
        [area],
        [""],
        linestyles=["-"],
        markers=[""],
        colors=[COLORS[0]],
        xlim=[time[0], time[-1]],
    )
    plotnow(
        args.volume_output,
        r"$t^* = tU/D$",
        r"$|V-V_0|/V_0$",
        [time],
        [positive_volume_error],
        ["nekRS-LS"],
        linestyles=["-"],
        markers=[""],
        colors=[COLORS[0]],
        xlim=[time[0], time[-1]],
        yscale="log",
    )

    output_dir = args.output.parent
    common_x = [time, time, time]
    component_labels = [r"$x$", r"$y$", r"$z$"]
    component_styles = ["-", "--", "-."]
    component_colors = COLORS[:3]

    plotnow(
        output_dir / "bubblePosition",
        r"$t^* = tU/D$", r"$x_{b,i}/D$",
        common_x, [position[:, 0], position[:, 1], position[:, 2]],
        component_labels, component_styles, ["", "", ""], component_colors,
        xlim=[time[0], time[-1]],
    )
    plotnow(
        output_dir / "bubbleVelocityComponents",
        r"$t^* = tU/D$", r"$u_{b,i}/U$",
        common_x,
        [bubble_velocity[:, 0], bubble_velocity[:, 1], bubble_velocity[:, 2]],
        component_labels, component_styles, ["", "", ""], component_colors,
        xlim=[time[0], time[-1]],
    )
    plotnow(
        output_dir / "bubbleVolume",
        r"$t^* = tU/D$", r"$V/D^3$",
        [time, time], [volume, np.full_like(time, np.pi / 6.0)],
        ["nekRS-LS", r"Exact $\pi/6$"], ["-", "--"], ["", ""],
        [COLORS[0], COLORS[1]], xlim=[time[0], time[-1]],
    )
    plotnow(
        output_dir / "bubbleSphericity",
        r"$t^* = tU/D$", r"$\Psi$",
        [time], [sphericity], ["nekRS-LS"], xlim=[time[0], time[-1]],
    )
    plotnow(
        output_dir / "bubbleInterfaceThickness",
        r"$t^* = tU/D$", r"$\ell_{\mathrm{int}}/\ell_0$",
        [time], [relative_interface_thickness], ["nekRS-LS"],
        xlim=[time[0], time[-1]],
    )
    plotnow(
        output_dir / "bubblePressureJump",
        r"$t^* = tU/D$", r"$\Delta p/(\rho_l U^2)$",
        [time], [pressure_jump], ["nekRS-LS"], xlim=[time[0], time[-1]],
    )
    plotnow(
        output_dir / "bubbleInterfaceVelocity",
        r"$t^* = tU/D$", r"$u_{\Gamma,i}/U$",
        common_x,
        [interface_velocity[:, 0], interface_velocity[:, 1],
         interface_velocity[:, 2]],
        component_labels, component_styles, ["", "", ""], component_colors,
        xlim=[time[0], time[-1]],
    )
    plotnow(
        args.radial_output,
        r"$t^* = tU/D$",
        r"$r_b/D$",
        [time, time],
        [radial_location, np.full_like(time, PIPE_RADIUS_ND)],
        ["nekRS-LS", "Pipe radius"],
        linestyles=["-", "--"],
        markers=["", ""],
        colors=[COLORS[0], COLORS[1]],
        ylim=[0.0, 1.05 * PIPE_RADIUS_ND],
        xlim=[time[0], time[-1]],
    )

    print(f"wrote: {args.output}.pdf")
    print(f"wrote: {args.output}.png")
    print(f"wrote: {args.area_output}.pdf")
    print(f"wrote: {args.area_output}.png")
    print(f"wrote: {args.volume_output}.pdf")
    print(f"wrote: {args.volume_output}.png")
    print(f"wrote: {args.radial_output}.pdf")
    print(f"wrote: {args.radial_output}.png")
    for basename in (
        "bubblePosition", "bubbleVelocityComponents", "bubbleVolume",
        "bubbleSphericity", "bubbleInterfaceThickness", "bubblePressureJump",
        "bubbleInterfaceVelocity",
    ):
        print(f"wrote: {output_dir / basename}.pdf")
        print(f"wrote: {output_dir / basename}.png")
    print(f"initial volume: {initial_volume:.8e}")
    print(f"final relative volume error: {relative_volume_error[-1]:.6%}")
    print(
        "experiment nondimensional velocity: "
        f"{EXPERIMENT_VELOCITY_ND:.6f} +/- {EXPERIMENT_STD_ND:.6f}"
    )


if __name__ == "__main__":
    main()
