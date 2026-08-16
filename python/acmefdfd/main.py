# ACMEFDFD V1.00 Python port of main.cpp.
#
# Copyright (c) 2025, 2026, Constantine Sideris (sideris@stanford.edu)
# and Jui-Hung Sun (juihungs@usc.edu)
#
# This program is free software: you can redistribute it and/or modify it under
# the terms of the GNU Affero General Public License as published by the Free
# Software Foundation, either version 3 of the License, or (at your option) any
# later version.
#
# This program is distributed in the hope that it will be useful, but WITHOUT
# ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS
# FOR A PARTICULAR PURPOSE. See the GNU Affero General Public License for more
# details.
#
# You should have received a copy of the GNU Affero General Public License along
# with this program. If not, see <https://www.gnu.org/licenses/>.

from __future__ import annotations

import os
import sys

import numpy as np
from scipy import sparse

from .acmetime import ACMETime
from .apf_solver import APFSolver
from .fdfd import ACMEFDFD, I1, eps0
from .matutil import horizontal_concat, vertical_concat
from .nf2ff import NFtoFF


def main(argv: list[str] | None = None) -> int:
    if argv is None:
        argv = sys.argv

    tilemap_xsz = 21
    tilemap_ysz = 21
    substrate_xsz = 21
    substrate_ysz = 21
    substrate_height = 25
    substrate_epsr = 3.5 + 0j
    nf2ff_theta = 0.0
    nf2ff_phi = 0.0

    solve_freq = 30.0e9
    lambda_design = 0.01
    max_threads = os.cpu_count() or 1

    argc = len(argv)
    if argc == 1:
        gmat_fname = "Gmat.bin"
    elif argc == 2:
        gmat_fname = argv[1]
    elif argc == 3:
        gmat_fname = argv[1]
        solve_freq = float(argv[2])
    elif argc == 4:
        gmat_fname = argv[1]
        solve_freq = float(argv[2])
        max_threads = int(argv[3])
    else:
        gmat_fname = argv[1]
        solve_freq = float(argv[2])
        max_threads = int(argv[3])
        lambda_design = float(argv[4])

    print(f"Solve frequency: {solve_freq} Hz")
    print(f"Design lambda: {lambda_design} m")
    print(f"Output filename: {gmat_fname}")
    print(f"Max threads (log-only): {max_threads}")

    smoke_mode = os.environ.get("ACMEFDFD_SMALL_SMOKE", "0") == "1"
    if smoke_mode:
        tilemap_xsz = 1
        tilemap_ysz = 1
        substrate_xsz = 1
        substrate_ysz = 1
        substrate_height = 3
        dom_nx = 15
        dom_ny = 15
        dom_nz = 17
    else:
        dom_nx = 48 + substrate_xsz * 3
        dom_ny = 48 + substrate_ysz * 3
        dom_nz = 101

    myFDFD = ACMEFDFD(dom_nx, dom_ny, dom_nz, solve_freq, lambda_design)
    myFDFD.create_nonuniform_grid(
        lambda_design / 60.0,
        lambda_design / 60.0,
        lambda_design / 180.0,
        lambda_design / 20.0,
        lambda_design / 20.0,
        lambda_design / 20.0,
        substrate_xsz,
        substrate_ysz,
        substrate_height,
    )
    myFDFD.build_DeDh_mats_triplets()
    if smoke_mode:
        myFDFD.setup_pml(4, 4, 4, 100.0, 3.5)
    else:
        myFDFD.setup_pml(10, 10, 10, 100.0, 3.5)

    dipo_cx = (myFDFD.Nx - 1) // 2
    dipo_cy = (myFDFD.Ny - 2) // 2
    tile_start_x = int(dipo_cx - 1 - (tilemap_xsz - 1) * 0.5 * 3 - 1)
    tile_start_y = int(dipo_cy - (tilemap_ysz - 1) * 0.5 * 3 - 1)
    sub_start_x = int(dipo_cx - 1 - (substrate_xsz - 1) * 0.5 * 3 - 1)
    sub_start_y = int(dipo_cy - (substrate_ysz - 1) * 0.5 * 3 - 1)

    myFDFD.pec[0].fill(0)
    myFDFD.pec[1].fill(0)
    myFDFD.pec[2].fill(0)

    sub_xsz = (substrate_xsz * 3) * lambda_design / 120.0 + 1.0e-8
    sub_ysz = (substrate_ysz * 3) * lambda_design / 120.0 + 1.0e-8
    sub_zsz = substrate_height * lambda_design / 360.0 + 1.0e-8

    def is_inbox(cur_x: float, cur_y: float, cur_z: float) -> bool:
        return (
            (myFDFD.xc - sub_xsz) <= cur_x <= (myFDFD.xc + sub_xsz)
            and (myFDFD.yc - sub_ysz) <= cur_y <= (myFDFD.yc + sub_ysz)
            and ((myFDFD.zc - 0 * myFDFD.lambda0 / 360.0) - sub_zsz)
            <= cur_z
            <= ((myFDFD.zc - 0 * myFDFD.lambda0 / 360.0) + sub_zsz)
        )

    for k in range(myFDFD.Nz):
        for j in range(myFDFD.Ny):
            for i in range(myFDFD.Nx):
                if (j > 0) and (k > 0):
                    xp, yp, zp = myFDFD.hx[i], myFDFD.y[j], myFDFD.z[k]
                    eff_epsr = 0.0 + 0j
                    for kk in (-1, 1):
                        for jj in (-1, 1):
                            for ii in (-1, 1):
                                if is_inbox(
                                    xp + ii * myFDFD.lambda0 / 60.0 / 3.0,
                                    yp + jj * myFDFD.lambda0 / 60.0 / 3.0,
                                    zp + kk * myFDFD.lambda0 / 180.0 / 3.0,
                                ):
                                    eff_epsr += substrate_epsr
                                else:
                                    eff_epsr += 1.0
                    eff_epsr /= 8.0
                    myFDFD.epsr[0][i + (j - 1) * myFDFD.Nx + (k - 1) * myFDFD.Nx * (myFDFD.Ny - 1)] = eff_epsr

                if (i > 0) and (k > 0):
                    xp, yp, zp = myFDFD.x[i], myFDFD.hy[j], myFDFD.z[k]
                    eff_epsr = 0.0 + 0j
                    for kk in (-1, 1):
                        for jj in (-1, 1):
                            for ii in (-1, 1):
                                if is_inbox(
                                    xp + ii * myFDFD.lambda0 / 60.0 / 3.0,
                                    yp + jj * myFDFD.lambda0 / 60.0 / 3.0,
                                    zp + kk * myFDFD.lambda0 / 180.0 / 3.0,
                                ):
                                    eff_epsr += substrate_epsr
                                else:
                                    eff_epsr += 1.0
                    eff_epsr /= 8.0
                    myFDFD.epsr[1][(i - 1) + j * (myFDFD.Nx - 1) + (k - 1) * (myFDFD.Nx - 1) * myFDFD.Ny] = eff_epsr

                if (i > 0) and (j > 0):
                    xp, yp, zp = myFDFD.x[i], myFDFD.y[j], myFDFD.hz[k]
                    eff_epsr = 0.0 + 0j
                    for kk in (-1, 1):
                        for jj in (-1, 1):
                            for ii in (-1, 1):
                                if is_inbox(
                                    xp + ii * myFDFD.lambda0 / 60.0 / 3.0,
                                    yp + jj * myFDFD.lambda0 / 60.0 / 3.0,
                                    zp + kk * myFDFD.lambda0 / 180.0 / 3.0,
                                ):
                                    eff_epsr += substrate_epsr
                                else:
                                    eff_epsr += 1.0
                    eff_epsr /= 8.0
                    myFDFD.epsr[2][(i - 1) + (j - 1) * (myFDFD.Nx - 1) + k * (myFDFD.Nx - 1) * (myFDFD.Ny - 1)] = eff_epsr

    if smoke_mode:
        pec_ground_z = max(0, myFDFD.Nz // 3 - 1)
        tile_map_z = min(myFDFD.Nz - 2, pec_ground_z + substrate_height + 4)
    else:
        pec_ground_z = 38 - 1
        tile_map_z = 63 - 1
    for j in range(substrate_ysz):
        for i in range(substrate_xsz):
            tile_x = sub_start_x + i * 3
            tile_y = sub_start_y + j * 3
            for jj in range(4):
                for ii in range(4):
                    if ii > 0:
                        idx = (tile_x + ii) + (tile_y + jj) * myFDFD.Nx + pec_ground_z * myFDFD.Nx * (myFDFD.Ny - 1)
                        myFDFD.epsr[0][idx] = 1.0 - I1 * 1.0e12
                    if jj > 0:
                        idx = (tile_x + ii) + (tile_y + jj) * (myFDFD.Nx - 1) + pec_ground_z * (myFDFD.Nx - 1) * myFDFD.Ny
                        myFDFD.epsr[1][idx] = 1.0 - I1 * 1.0e12

    myFDFD.prepare_epsr_inv()
    myFDFD.pec[0].fill(0)
    myFDFD.pec[1].fill(0)
    myFDFD.pec[2].fill(0)
    myFDFD.build_system_matrix()
    myFDFD.setup_extractEH_matrix()

    for j in range(tilemap_ysz):
        for i in range(tilemap_xsz):
            tile_x = tile_start_x + i * 3
            tile_y = tile_start_y + j * 3
            for jj in range(4):
                for ii in range(4):
                    if ii > 0:
                        idx = (tile_x + ii) + (tile_y + jj) * myFDFD.Nx + tile_map_z * myFDFD.Nx * (myFDFD.Ny - 1)
                        myFDFD.pec[0][idx] = 1
                    if jj > 0:
                        idx = (tile_x + ii) + (tile_y + jj) * (myFDFD.Nx - 1) + tile_map_z * (myFDFD.Nx - 1) * myFDFD.Ny
                        myFDFD.pec[1][idx] = 1

    schur_size = (tilemap_xsz * 3) * (tilemap_ysz * 3 + 1) + (tilemap_ysz * 3) * (tilemap_xsz * 3 + 1) + 2

    B_rows: list[int] = []
    B_cols: list[int] = []
    B_data: list[complex] = []
    C_rows: list[int] = []
    C_cols: list[int] = []
    C_data: list[complex] = []

    Bidx = 0
    for i in range(myFDFD.pec[0].size):
        if myFDFD.pec[0][i]:
            B_rows.append(i); B_cols.append(Bidx); B_data.append(-myFDFD.epsr_inv_diag[i] / (I1 * eps0 * myFDFD.w0))
            C_rows.append(Bidx); C_cols.append(i); C_data.append(1.0 + 0j)
            Bidx += 1

    for i in range(myFDFD.pec[1].size):
        if myFDFD.pec[1][i]:
            B_rows.append(myFDFD.numEx + i); B_cols.append(Bidx); B_data.append(-myFDFD.epsr_inv_diag[myFDFD.numEx + i] / (I1 * eps0 * myFDFD.w0))
            C_rows.append(Bidx); C_cols.append(myFDFD.numEx + i); C_data.append(1.0 + 0j)
            Bidx += 1

    spB = sparse.coo_matrix((np.asarray(B_data, dtype=np.complex128), (B_rows, B_cols)), shape=(myFDFD.Amat.shape[0], schur_size)).tocsc()

    nfbox_xsz = int((((substrate_xsz - 1) * 0.5 + 2) * 2 * 3 + 1))
    nfbox_ysz = int((((substrate_ysz - 1) * 0.5 + 2) * 2 * 3 + 1))
    nfbox_zsz = 15 if smoke_mode else 73

    myFF = NFtoFF(
        nf2ff_theta,
        nf2ff_theta,
        nf2ff_phi,
        nf2ff_phi,
        1,
        1,
        myFDFD.lambda0 / 60.0,
        myFDFD.lambda0 / 60.0,
        myFDFD.lambda0 / 60.0,
        nfbox_xsz,
        nfbox_ysz,
        nfbox_zsz,
        myFDFD.k0,
    )

    nf_x1 = myFDFD.xc - (((substrate_xsz - 1) * 0.5 + 2.0) * myFDFD.lambda0 / 20.0)
    nf_x2 = myFDFD.xc + (((substrate_xsz - 1) * 0.5 + 2.0) * myFDFD.lambda0 / 20.0)
    nf_y1 = myFDFD.yc - (((substrate_ysz - 1) * 0.5 + 2.0) * myFDFD.lambda0 / 20.0)
    nf_y2 = myFDFD.yc + (((substrate_ysz - 1) * 0.5 + 2.0) * myFDFD.lambda0 / 20.0)
    nf_z1 = myFDFD.zc - 12.0 * myFDFD.lambda0 / 20.0
    nf_z2 = myFDFD.zc + 12.0 * myFDFD.lambda0 / 20.0
    if smoke_mode:
        nf_z1 = max(nf_z1, myFDFD.z[1] + 1e-12)
        nf_z2 = min(nf_z2, myFDFD.z[-2] - 1e-12)

    NFbox_mat = myFDFD.generate_NFbox_matrix(
        nf_x1,
        nf_x2,
        nf_y1,
        nf_y2,
        nf_z1,
        nf_z2,
        nfbox_xsz,
        nfbox_ysz,
        nfbox_zsz,
    )
    RCS_mat = myFF.generate_RCS_matrix()
    RCSNFbox_mat = RCS_mat @ NFbox_mat @ myFDFD.EHfEmat

    r0 = RCSNFbox_mat.getrow(0).tocoo()
    r1 = RCSNFbox_mat.getrow(1).tocoo()
    C_rows.extend([Bidx] * len(r0.col))
    C_cols.extend(r0.col.tolist())
    C_data.extend(r0.data.astype(np.complex128).tolist())
    C_rows.extend([Bidx + 1] * len(r1.col))
    C_cols.extend(r1.col.tolist())
    C_data.extend(r1.data.astype(np.complex128).tolist())

    spC = sparse.coo_matrix((np.asarray(C_data, dtype=np.complex128), (C_rows, C_cols)), shape=(schur_size, myFDFD.Amat.shape[0])).tocsc()
    spD = sparse.csc_matrix((schur_size, schur_size), dtype=np.complex128)

    for i in range(myFDFD.pec[0].size):
        myFDFD.pec[0][i] = 0
    for i in range(myFDFD.pec[1].size):
        myFDFD.pec[1][i] = 0

    h1 = horizontal_concat(myFDFD.Amat, spB)
    h2 = horizontal_concat(spC, spD)
    spAPF = vertical_concat(h1, h2)

    solver = APFSolver()
    timer = ACMETime()
    timer.tik()
    schur_out = solver.solve_augmented(spAPF, schur_size)
    diff = timer.tok()
    print(f"APF solve time: {diff} sec")

    with open(gmat_fname, "wb") as f:
        np.asarray(schur_out, dtype=np.complex128, order="F").tofile(f)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
