#!/usr/bin/env python3
"""Generate the dimensional periodic helium-rise pipe mesh with NekMeshPy.

The experiment used a quartz tube with a 19.4 mm inner diameter.  This mesh
uses a 50 mm periodic modeled length and an axially refined all-hex O-grid:
uniform radial spacing, uniform axial spacing, and no wall clustering.  The
target axial element length is about half the representative cross-sectional
edge length.  Coordinates are written in metres and are nondimensionalized by
the bubble diameter later in the UDF.

The cylindrical surface is a no-slip wall and the two axial planes form a
true Nek periodic pair. The script writes ``mesh/bubble.re2`` for NekRS.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
import time

import numpy as np

from nekmeshpy import BoundaryConditions, hexmesh, linemesh, quadmesh, writer
from nekmeshpy.core import affine
from nekmeshpy.core.fields import geometric_spacing
from nekmeshpy.hexmesh import Periodic


# Dimensional geometry [m], from Chavez et al. (2021) and the existing case.
PIPE_DIAMETER = 19.4e-3
PIPE_RADIUS = 0.5 * PIPE_DIAMETER
PIPE_LENGTH = 50.0e-3

# N_AXIAL is the governing resolution parameter.  At the reference resolution,
# doubling the old axial count (150 -> 300) halves the axial element length,
# while halving the old lateral counts (36 -> 18 and 29 -> about 15) roughly
# doubles the cross-sectional element size.  Scaling all three counts from this
# new reference preserves these intended aspect ratios during later refinement.
# The O-grid topology necessarily introduces modest size variation in its core.
N_AXIAL = 300
REFERENCE_N_AXIAL = 300
REFERENCE_N_SIDE = 18
REFERENCE_N_RADIAL = 15

RESOLUTION_SCALE = N_AXIAL / REFERENCE_N_AXIAL
N_SIDE = max(2, math.ceil(REFERENCE_N_SIDE * RESOLUTION_SCALE))
N_CIRCUMFERENTIAL = 4 * N_SIDE
N_RADIAL = max(1, math.ceil(REFERENCE_N_RADIAL * RESOLUTION_SCALE))
RADIAL_RATIO = 1.0
CENTER_SCALE = 0.35
QUADRANT_SCALE = 0.35
GEOMETRY_ORDER = 2

HERE = Path(__file__).resolve().parent
RE2_OUTPUT = HERE / "bubble.re2"
VTU_OUTPUT = HERE / "bubble.vtu"

GROUPS = {
    "wall": ("W  ", 1),
    # Periodic faces use boundary ID zero and are not physical BC-map entries.
    "periodic_lo": ("P  ", 0),
    "periodic_hi": ("P  ", 0),
}
BC = BoundaryConditions(velocity=GROUPS)
PERIODIC = [
    Periodic(
        "periodic_lo",
        "periodic_hi",
        affine.translation([0.0, PIPE_LENGTH, 0.0]),
    )
]


def build_cross_section() -> quadmesh.QuadMesh:
    """Return a mostly uniform, conforming all-quad circular O-grid."""
    wall = linemesh.circle(
        radius=PIPE_RADIUS,
        n=N_CIRCUMFERENTIAL,
        element_tag="wall",
        order=GEOMETRY_ORDER,
    )
    section = quadmesh.ogrid(
        wall,
        n_side=N_SIDE,
        radial=geometric_spacing(N_RADIAL, RADIAL_RATIO),
        center_scale=CENTER_SCALE,
        quadrant_scale=QUADRANT_SCALE,
        wall_tag="wall",
    )

    # The circle starts in the x-y plane with normal +z. Rotate it into the
    # x-z plane so the positive normal and pipe-rise direction are both +y.
    return quadmesh.rotate(
        section,
        angle=-0.5 * math.pi,
        axis=(1.0, 0.0, 0.0),
    )


def build_mesh() -> hexmesh.HexMesh:
    """Extrude the cross-section uniformly in the vertical y direction."""
    return hexmesh.extrude(
        build_cross_section(),
        axis=(0.0, 1.0, 0.0),
        length=PIPE_LENGTH,
        layers=N_AXIAL,
        origin=(0.0, 0.0, 0.0),
        element_tags="fluid",
        first_tag="periodic_lo",
        last_tag="periodic_hi",
    )


def cross_section_edge_statistics() -> tuple[float, float, float]:
    """Return min/mean/max corner-edge lengths in the cross-section."""
    section = build_cross_section()
    lengths: list[float] = []
    for corners in section.corners:
        points = section.points[corners]
        for edge in range(4):
            lengths.append(
                float(np.linalg.norm(points[(edge + 1) % 4] - points[edge]))
            )
    return min(lengths), float(np.mean(lengths)), max(lengths)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--quality-order",
        type=int,
        default=2,
        metavar="N",
        help="quality sampling order, or 0 to skip (default: 2)",
    )
    parser.add_argument(
        "--write-vtu",
        action="store_true",
        help="also write the large mesh/bubble.vtu file for ParaView",
    )
    args = parser.parse_args()
    if args.quality_order < 0:
        parser.error("--quality-order must be non-negative")
    return args


def main() -> None:
    args = parse_args()
    start = time.perf_counter()
    edge_min, edge_mean, edge_max = cross_section_edge_statistics()
    mesh = build_mesh()
    built = time.perf_counter()

    periodic_pairs = hexmesh.periodic_pairs(mesh, PERIODIC)
    paired = time.perf_counter()

    quality = None
    if args.quality_order:
        quality = hexmesh.quality_summary(mesh, order=args.quality_order)
    checked = time.perf_counter()

    writer.to_re2(mesh, str(RE2_OUTPUT), bc=BC, periodic=periodic_pairs)
    if args.write_vtu:
        writer.to_vtu(mesh, str(VTU_OUTPUT), bc=GROUPS)
    written = time.perf_counter()

    print(f"wrote: {RE2_OUTPUT}")
    if args.write_vtu:
        print(f"wrote: {VTU_OUTPUT}")
    print(f"pipe inner diameter: {PIPE_DIAMETER:.12g} m")
    print(f"pipe length: {PIPE_LENGTH:.12g} m")
    print(f"circumferential/radial/axial elements: "
          f"{N_CIRCUMFERENTIAL}/{N_RADIAL}/{N_AXIAL}")
    print(f"cross-sectional quadrilaterals: {mesh.n_hexes // N_AXIAL}")
    print(f"hexahedra: {mesh.n_hexes}")
    print(f"axial element length: {PIPE_LENGTH / N_AXIAL:.12g} m")
    print(f"periodic face rows: {periodic_pairs.rows.shape[0]}")
    print(f"periodic worst pairing residual: {periodic_pairs.worst:.6e}")
    print("cross-section corner-edge min/mean/max: "
          f"{edge_min:.12g} / {edge_mean:.12g} / {edge_max:.12g} m")
    print(f"boundary groups: {sorted(mesh.face_group_tags)}")
    print(f"quality at order {args.quality_order}: {quality}")
    print("timing [s] build/pair/quality/write/total: "
          f"{built - start:.2f} / {paired - built:.2f} / "
          f"{checked - paired:.2f} / "
          f"{written - checked:.2f} / {written - start:.2f}")


if __name__ == "__main__":
    main()
