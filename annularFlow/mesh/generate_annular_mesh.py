#!/usr/bin/env python3
"""Extrude the annular-flow patch into a 15 D periodic pipe mesh.

The cross-section comes from ``generate_annular_patch.py``.  The axial mesh
uses 324 uniform elements (Delta x_e = 0.046296... D).  This is comparable to
the 0.036--0.046 D central-patch edge lengths, avoiding the large Jacobian jump
that results when a refined cross-section is extruded into long axial cells.

Both end planes are written as true Nek periodic boundaries: NekMeshPy checks
their one-to-one correspondence under a 15 D translation and writes partner
element/face IDs into the .re2 boundary records.

The .re2 format retains only linear element corners.  This script also writes
``annular0.f00000`` containing the order-2 coordinate field.  Use it as the
initial restart file to retain the curved cylindrical wall in NekRS.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
import time

from nekmeshpy import BoundaryConditions, hexmesh, quadmesh, writer
from nekmeshpy.core import affine
from nekmeshpy.hexmesh import Periodic

from generate_annular_patch import build_patch


LENGTH = 15.0
N_AXIAL = 324
AXIAL_ELEMENT_LENGTH = LENGTH / N_AXIAL

RIPPLE_WAVELENGTH = 0.452
DISTURBANCE_WAVELENGTH = 4.52

HERE = Path(__file__).resolve().parent
CASE_DIR = HERE.parent
RE2_OUTPUT = CASE_DIR / "annular.re2"
VTU_OUTPUT = HERE / "annular.vtu"
FLD_OUTPUT = CASE_DIR / "annular0.f00000"

GROUPS = {
    "wall": ("W  ", 1),
    # Periodicity is encoded by the P records and partner element/face IDs.
    # boundaryID 0 keeps these planes out of NekRS's physical boundary map.
    "periodic_lo": ("P  ", 0),
    "periodic_hi": ("P  ", 0),
}

BC = BoundaryConditions(velocity=GROUPS)

PERIODIC = [
    Periodic(
        "periodic_lo",
        "periodic_hi",
        affine.translation([LENGTH, 0.0, 0.0]),
    )
]


def build_mesh() -> hexmesh.HexMesh:
    """Return the complete periodic pipe before export."""
    # build_patch lies in the x-y plane with +z orientation.  Rotate it into
    # the y-z plane so its normal and the extrusion direction are both +x.
    section = quadmesh.rotate(
        build_patch(),
        angle=0.5 * math.pi,
        axis=(0.0, 1.0, 0.0),
    )
    return hexmesh.extrude(
        section,
        axis=(1.0, 0.0, 0.0),
        length=LENGTH,
        layers=N_AXIAL,
        origin=(0.0, 0.0, 0.0),
        element_tags="fluid",
        first_tag="periodic_lo",
        last_tag="periodic_hi",
    )


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--quality-order",
        type=int,
        default=2,
        metavar="N",
        help=(
            "quality sampling order (default: 2 for the stored geometry; "
            "use 8 for a solver-order audit, or 0 to skip)"
        ),
    )
    parser.add_argument(
        "--skip-vtu",
        action="store_true",
        help="write only annular.re2 and skip the large ParaView file",
    )
    parser.add_argument(
        "--skip-fld",
        action="store_true",
        help="skip the curved-coordinate field file annular0.f00000",
    )
    args = parser.parse_args()
    if args.quality_order < 0:
        parser.error("--quality-order must be non-negative")
    return args


def main() -> None:
    args = _parse_args()
    start = time.perf_counter()
    mesh = build_mesh()
    built = time.perf_counter()

    periodic_pairs = hexmesh.periodic_pairs(mesh, PERIODIC)
    paired = time.perf_counter()

    quality = None
    if args.quality_order:
        quality = hexmesh.quality_summary(mesh, order=args.quality_order)
    checked = time.perf_counter()

    writer.to_re2(
        mesh,
        str(RE2_OUTPUT),
        bc=BC,
        periodic=periodic_pairs,
    )
    if not args.skip_fld:
        writer.to_fld(mesh, str(FLD_OUTPUT))
    if not args.skip_vtu:
        writer.to_vtu(mesh, str(VTU_OUTPUT), bc=GROUPS)
    written = time.perf_counter()

    print(f"wrote: {RE2_OUTPUT}")
    if not args.skip_fld:
        print(f"wrote: {FLD_OUTPUT}")
    if not args.skip_vtu:
        print(f"wrote: {VTU_OUTPUT}")
    print(f"pipe length: {LENGTH:.12g} D")
    print(f"axial elements: {N_AXIAL}")
    print(f"axial macro-element length: {AXIAL_ELEMENT_LENGTH:.12g} D")
    print(
        "macro elements per ripple/disturbance wavelength: "
        f"{RIPPLE_WAVELENGTH / AXIAL_ELEMENT_LENGTH:.6g} / "
        f"{DISTURBANCE_WAVELENGTH / AXIAL_ELEMENT_LENGTH:.6g}"
    )
    print(f"points: {mesh.n_points}")
    print(f"hexahedra: {mesh.n_hexes}")
    print(f"periodic face rows: {periodic_pairs.rows.shape[0]}")
    print(f"periodic worst pairing residual: {periodic_pairs.worst:.6e}")
    print(f"boundary groups: {sorted(mesh.face_group_tags)}")
    if quality is None:
        print("quality check: skipped")
    else:
        print(f"quality at sampling order {args.quality_order}: {quality}")
    print(
        "timing [s] build/pair/quality/write/total: "
        f"{built - start:.2f} / {paired - built:.2f} / "
        f"{checked - paired:.2f} / {written - checked:.2f} / "
        f"{written - start:.2f}"
    )


if __name__ == "__main__":
    main()
