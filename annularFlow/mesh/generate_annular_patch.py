#!/usr/bin/env python3
"""Generate the nondimensional 2-D cross-section for annular pipe flow.

The pipe diameter is the reference length, so the wall radius is 0.5.  The
O-grid has 48 wall sectors and 12 graded radial layers.  The grading is chosen
to give approximately 0.007 D wall-normal macro-element spacing through the
liquid film and adjacent gas shear layer while relaxing toward 0.04--0.06 D
elements in the pipe core.

Run with the Python environment in which NekMeshPy is installed, for example::

    /home/nico/.venv/bin/python generate_annular_patch.py

The script writes ``annular_patch.vtu`` for inspection in ParaView and a PNG
preview when matplotlib is available.  The 3-D mesher imports ``build_patch``
from this file, keeping the 2-D and 3-D cross-sections identical.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from nekmeshpy import linemesh, quadmesh
from nekmeshpy.core.fields import geometric_spacing


# All dimensions are normalized by the pipe diameter D.
DIAMETER = 1.0
RADIUS = 0.5

# 4*N_SIDE is the number of elements around the wall.  N_SIDE must be even.
N_SIDE = 12
N_CIRCUMFERENTIAL = 4 * N_SIDE

# Radial positions run from the O-grid core to the pipe wall.  A ratio below
# one makes successive layers thinner toward the wall.  With this geometry,
# 12 layers at ratio 0.86 give outer element thicknesses of order 0.006--0.007 D
# and core radial sizes no larger than approximately 0.05 D.
N_RADIAL = 12
RADIAL_RATIO = 0.86
CENTER_SCALE = 0.55
QUADRANT_SCALE = 0.55

# The .re2 export contains only element corners.  Order 2 adds exact-circle
# midpoint nodes and lets the 3-D script write a separate coordinate field file
# that carries the curved cylinder into NekRS.
GEOMETRY_ORDER = 2

HERE = Path(__file__).resolve().parent
VTU_OUTPUT = HERE / "annular_patch.vtu"
PNG_OUTPUT = HERE / "annular_patch.png"


def build_patch() -> quadmesh.QuadMesh:
    """Return the conforming all-quad O-grid cross-section."""
    wall = linemesh.circle(
        radius=RADIUS,
        n=N_CIRCUMFERENTIAL,
        element_tag="wall",
        order=GEOMETRY_ORDER,
    )
    radial = geometric_spacing(N_RADIAL, RADIAL_RATIO)
    return quadmesh.ogrid(
        wall,
        n_side=N_SIDE,
        radial=radial,
        center_scale=CENTER_SCALE,
        quadrant_scale=QUADRANT_SCALE,
        wall_tag="wall",
    )


def _boundary_layer_statistics(section: quadmesh.QuadMesh) -> tuple[float, float]:
    """Return min/max corner distance from wall to the next radial node."""
    # It is more robust to inspect all element edges and select quads having two
    # wall-radius corners.  The remaining two corners define the next ring.
    distances: list[float] = []
    for quad in section.corners:
        points = section.points[quad]
        radii = np.linalg.norm(points[:, :2], axis=1)
        on_wall = np.isclose(radii, RADIUS, atol=1.0e-12)
        if np.count_nonzero(on_wall) == 2:
            distances.extend((RADIUS - radii[~on_wall]).tolist())
    if not distances:
        raise RuntimeError("could not identify wall-adjacent quadrilaterals")
    return float(np.min(distances)), float(np.max(distances))


def _write_vtu(section: quadmesh.QuadMesh) -> None:
    """Write the 2-D patch with NekMeshPy's native quad VTU writer."""
    from nekmeshpy import writer

    writer.quad_to_vtu(section, str(VTU_OUTPUT))


def _write_preview(section: quadmesh.QuadMesh) -> bool:
    """Write a lightweight mesh preview; return False if matplotlib is absent."""
    try:
        import matplotlib.pyplot as plt
        from matplotlib.collections import LineCollection
    except ImportError:
        return False

    segments = []
    for quad in section.corners:
        xy = section.points[quad, :2]
        segments.extend(
            [[xy[i], xy[(i + 1) % 4]] for i in range(4)]
        )
    figure, axis = plt.subplots(figsize=(8, 8), constrained_layout=True)
    axis.add_collection(LineCollection(segments, colors="black", linewidths=0.45))
    axis.set_aspect("equal")
    axis.autoscale()
    axis.set_xlabel(r"$y/D$")
    axis.set_ylabel(r"$z/D$")
    axis.set_title("Annular-flow pipe cross-section")
    figure.savefig(PNG_OUTPUT, dpi=220)
    plt.close(figure)
    return True


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--skip-preview",
        action="store_true",
        help="write only annular_patch.vtu",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    section = build_patch()
    wall_min, wall_max = _boundary_layer_statistics(section)
    _write_vtu(section)
    preview_written = not args.skip_preview and _write_preview(section)

    print(f"wrote: {VTU_OUTPUT}")
    if preview_written:
        print(f"wrote: {PNG_OUTPUT}")
    print(f"diameter: {DIAMETER:.12g}")
    print(f"quadrilaterals: {section.n_quads}")
    print(f"points: {section.n_points}")
    print(f"circumferential elements: {N_CIRCUMFERENTIAL}")
    print(f"O-grid radial layers: {N_RADIAL}")
    print(f"radial geometric ratio: {RADIAL_RATIO:.12g}")
    print(
        "wall-adjacent corner-normal thickness min/max: "
        f"{wall_min:.12g} / {wall_max:.12g} D"
    )


if __name__ == "__main__":
    main()
