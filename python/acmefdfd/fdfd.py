# FDFD system generation class (Python port of acmefdfd.hpp).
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

import math
from typing import Sequence

import numpy as np
from scipy import sparse

from .grid import (
    COMPONENT_EX,
    COMPONENT_EY,
    COMPONENT_EZ,
    COMPONENT_HX,
    COMPONENT_HY,
    COMPONENT_HZ,
)
from .matutil import vertical_concat_multi


eps0 = 8.8541878188e-12
mu0 = 1.25663706127e-6
c0 = 2.997924579998211e8
eta0 = 3.767303134118051e2
I1 = 1j


class ACMEFDFD:
    def __init__(self, nx: int, ny: int, nz: int, freq: float, lambda_design: float) -> None:
        self.Nx = nx
        self.Ny = ny
        self.Nz = nz

        self.numEx = self.Nx * (self.Ny - 1) * (self.Nz - 1)
        self.numEy = (self.Nx - 1) * self.Ny * (self.Nz - 1)
        self.numEz = (self.Nx - 1) * (self.Ny - 1) * self.Nz
        self.numHx = (self.Nx - 1) * self.Ny * self.Nz
        self.numHy = self.Nx * (self.Ny - 1) * self.Nz
        self.numHz = self.Nx * self.Ny * (self.Nz - 1)

        self.numE = self.numEx + self.numEy + self.numEz
        self.numH = self.numHx + self.numHy + self.numHz

        self.w0 = 2.0 * math.pi * freq
        self.k0 = self.w0 / c0
        self.lambda0 = float(lambda_design)

        self.dx = self.lambda0 / 20.0
        self.dy = self.lambda0 / 20.0
        self.dz = self.lambda0 / 20.0

        self.x = np.zeros(self.Nx + 1, dtype=np.float64)
        self.y = np.zeros(self.Ny + 1, dtype=np.float64)
        self.z = np.zeros(self.Nz + 1, dtype=np.float64)
        self.hx = np.zeros(self.Nx, dtype=np.float64)
        self.hy = np.zeros(self.Ny, dtype=np.float64)
        self.hz = np.zeros(self.Nz, dtype=np.float64)

        self.dxa = np.zeros(self.Nx, dtype=np.float64)
        self.dya = np.zeros(self.Ny, dtype=np.float64)
        self.dza = np.zeros(self.Nz, dtype=np.float64)
        self.dhxa = np.zeros(self.Nx - 1, dtype=np.float64)
        self.dhya = np.zeros(self.Ny - 1, dtype=np.float64)
        self.dhza = np.zeros(self.Nz - 1, dtype=np.float64)

        self.epsr = [
            np.ones(self.numEx, dtype=np.complex128),
            np.ones(self.numEy, dtype=np.complex128),
            np.ones(self.numEz, dtype=np.complex128),
        ]
        self.mur = [
            np.ones(self.numHx, dtype=np.complex128),
            np.ones(self.numHy, dtype=np.complex128),
            np.ones(self.numHz, dtype=np.complex128),
        ]
        self.pec = [
            np.zeros(self.numEx, dtype=np.int32),
            np.zeros(self.numEy, dtype=np.int32),
            np.zeros(self.numEz, dtype=np.int32),
        ]

        self.epsr_inv_diag = np.zeros(self.numE, dtype=np.complex128)
        self.mur_inv_diag = np.zeros(self.numH, dtype=np.complex128)

        self.numPMLX = 0
        self.numPMLY = 0
        self.numPMLZ = 0
        self.sigEx = np.array([], dtype=np.float64)
        self.sigEy = np.array([], dtype=np.float64)
        self.sigEz = np.array([], dtype=np.float64)
        self.sigHx = np.array([], dtype=np.float64)
        self.sigHy = np.array([], dtype=np.float64)
        self.sigHz = np.array([], dtype=np.float64)

        self.DE = sparse.csc_matrix((self.numH, self.numE), dtype=np.complex128)
        self.DH = sparse.csc_matrix((self.numE, self.numH), dtype=np.complex128)
        self.Amat = sparse.csc_matrix((self.numE, self.numE), dtype=np.complex128)
        self.EHfEmat = sparse.csc_matrix((self.numE + self.numH, self.numE), dtype=np.complex128)

        self.xc = 0.0
        self.yc = 0.0
        self.zc = 0.0

    # Port of acmefdfd.hpp: create_nonuniform_grid()
    def create_nonuniform_grid(
        self,
        dx_min: float,
        dy_min: float,
        dz_min: float,
        dx_max: float,
        dy_max: float,
        dz_max: float,
        substrate_xsz: int,
        substrate_ysz: int,
        substrate_height: int,
    ) -> None:
        nu_boundary_x = (substrate_xsz * 3 + 3) // 2
        nu_boundary_y = (substrate_ysz * 3 + 3) // 2
        nu_boundary_z = (substrate_height + 3) // 2

        self.dx = dx_min
        mid_x = (self.Nx - 1) // 2
        self.dxa[mid_x] = self.dx
        for i in range(1, mid_x + 1):
            if i > nu_boundary_x:
                self.dx *= 1.2
                if self.dx > dx_max:
                    self.dx = dx_max
            self.dxa[mid_x + i] = self.dx
            self.dxa[mid_x - i] = self.dx

        self.dy = dy_min
        mid_y = (self.Ny - 1) // 2
        self.dya[mid_y] = self.dy
        for i in range(1, mid_y + 1):
            if i > nu_boundary_y:
                self.dy *= 1.2
                if self.dy > dy_max:
                    self.dy = dy_max
            self.dya[mid_y + i] = self.dy
            self.dya[mid_y - i] = self.dy

        self.dz = dz_min
        mid_z = (self.Nz - 1) // 2
        self.dza[mid_z] = self.dz
        for i in range(1, mid_z + 1):
            if i > nu_boundary_z:
                self.dz *= 1.2
                if self.dz > dz_max:
                    self.dz = dz_max
            self.dza[mid_z + i] = self.dz
            self.dza[mid_z - i] = self.dz

        self.x[0] = 0.0
        for i in range(1, self.Nx + 1):
            self.x[i] = self.x[i - 1] + self.dxa[i - 1]
            self.hx[i - 1] = 0.5 * (self.x[i] + self.x[i - 1])
        self.dhxa[:] = self.hx[1:] - self.hx[:-1]

        self.y[0] = 0.0
        for i in range(1, self.Ny + 1):
            self.y[i] = self.y[i - 1] + self.dya[i - 1]
            self.hy[i - 1] = 0.5 * (self.y[i] + self.y[i - 1])
        self.dhya[:] = self.hy[1:] - self.hy[:-1]

        self.z[0] = 0.0
        for i in range(1, self.Nz + 1):
            self.z[i] = self.z[i - 1] + self.dza[i - 1]
            self.hz[i - 1] = 0.5 * (self.z[i] + self.z[i - 1])
        self.dhza[:] = self.hz[1:] - self.hz[:-1]

        self.xc = 0.5 * (self.x[0] + self.x[self.Nx])
        self.yc = 0.5 * (self.y[0] + self.y[self.Ny])
        self.zc = 0.5 * (self.z[0] + self.z[self.Nz])

    # Port of acmefdfd.hpp: find_index()
    @staticmethod
    def find_index(xvals: Sequence[float], x: float) -> tuple[int, float, int]:
        tol = 1.0e-15
        for i in range(len(xvals) - 1):
            if abs(xvals[i] - x) < tol:
                return 1, 1.0, i
            if abs(xvals[i + 1] - x) < tol:
                return 1, 1.0, i + 1
            if (x - xvals[i]) > 0.0 and (x - xvals[i + 1]) < 0.0:
                ratio = (xvals[i + 1] - x) / (xvals[i + 1] - xvals[i])
                return 2, ratio, i
        return 0, 0.0, 0

    # Port of acmefdfd.hpp: generate_interp_matrix()
    def generate_interp_matrix(
        self,
        x1: float,
        x2: float,
        y1: float,
        y2: float,
        z1: float,
        z2: float,
        tnx: int,
        tny: int,
        tnz: int,
        component: int,
        e_only: int,
    ) -> sparse.csc_matrix:
        if e_only:
            out_cols = self.numE
        else:
            out_cols = self.numE + self.numH

        if component == COMPONENT_EX:
            xarr, yarr, zarr = self.hx, self.y, self.z
            xidx_off, yidx_off, zidx_off = 0, -1, -1
            ehvec_off = 0
            xsz, ysz, zsz = self.Nx, self.Ny - 1, self.Nz - 1
        elif component == COMPONENT_EY:
            xarr, yarr, zarr = self.x, self.hy, self.z
            xidx_off, yidx_off, zidx_off = -1, 0, -1
            ehvec_off = self.numEx
            xsz, ysz, zsz = self.Nx - 1, self.Ny, self.Nz - 1
        elif component == COMPONENT_EZ:
            xarr, yarr, zarr = self.x, self.y, self.hz
            xidx_off, yidx_off, zidx_off = -1, -1, 0
            ehvec_off = self.numEx + self.numEy
            xsz, ysz, zsz = self.Nx - 1, self.Ny - 1, self.Nz
        elif component == COMPONENT_HX:
            xarr, yarr, zarr = self.x, self.hy, self.hz
            xidx_off, yidx_off, zidx_off = -1, 0, 0
            ehvec_off = self.numE
            xsz, ysz, zsz = self.Nx - 1, self.Ny, self.Nz
        elif component == COMPONENT_HY:
            xarr, yarr, zarr = self.hx, self.y, self.hz
            xidx_off, yidx_off, zidx_off = 0, -1, 0
            ehvec_off = self.numE + self.numHx
            xsz, ysz, zsz = self.Nx, self.Ny - 1, self.Nz
        elif component == COMPONENT_HZ:
            xarr, yarr, zarr = self.hx, self.hy, self.z
            xidx_off, yidx_off, zidx_off = 0, 0, -1
            ehvec_off = self.numE + self.numHx + self.numHy
            xsz, ysz, zsz = self.Nx, self.Ny, self.Nz - 1
        else:
            raise ValueError("Invalid component")

        step_x = 0.0 if tnx <= 1 else (x2 - x1) / float(tnx - 1)
        step_y = 0.0 if tny <= 1 else (y2 - y1) / float(tny - 1)
        step_z = 0.0 if tnz <= 1 else (z2 - z1) / float(tnz - 1)

        ret_x, idx_x, ratio_x = [], [], []
        ret_y, idx_y, ratio_y = [], [], []
        ret_z, idx_z, ratio_z = [], [], []

        cur = x1
        for _ in range(tnx):
            r, ratio, idx = self.find_index(xarr, cur)
            if not r:
                raise ValueError(f"x coordinate {cur} is out of bounds")
            ret_x.append(r)
            idx_x.append(idx + xidx_off)
            ratio_x.append(ratio)
            cur += step_x

        cur = y1
        for _ in range(tny):
            r, ratio, idx = self.find_index(yarr, cur)
            if not r:
                raise ValueError(f"y coordinate {cur} is out of bounds")
            ret_y.append(r)
            idx_y.append(idx + yidx_off)
            ratio_y.append(ratio)
            cur += step_y

        cur = z1
        for _ in range(tnz):
            r, ratio, idx = self.find_index(zarr, cur)
            if not r:
                raise ValueError(f"z coordinate {cur} is out of bounds")
            ret_z.append(r)
            idx_z.append(idx + zidx_off)
            ratio_z.append(ratio)
            cur += step_z

        rows: list[int] = []
        cols: list[int] = []
        data: list[complex] = []

        index = 0
        for kk in range(tnz):
            for jj in range(tny):
                for ii in range(tnx):
                    rz1y1x1 = ratio_z[kk] * ratio_y[jj] * ratio_x[ii]
                    rz1y1x2 = ratio_z[kk] * ratio_y[jj] * (1.0 - ratio_x[ii])
                    rz1y2x1 = ratio_z[kk] * (1.0 - ratio_y[jj]) * ratio_x[ii]
                    rz1y2x2 = ratio_z[kk] * (1.0 - ratio_y[jj]) * (1.0 - ratio_x[ii])
                    rz2y1x1 = (1.0 - ratio_z[kk]) * ratio_y[jj] * ratio_x[ii]
                    rz2y1x2 = (1.0 - ratio_z[kk]) * ratio_y[jj] * (1.0 - ratio_x[ii])
                    rz2y2x1 = (1.0 - ratio_z[kk]) * (1.0 - ratio_y[jj]) * ratio_x[ii]
                    rz2y2x2 = (1.0 - ratio_z[kk]) * (1.0 - ratio_y[jj]) * (1.0 - ratio_x[ii])

                    base = ehvec_off + idx_x[ii] + idx_y[jj] * xsz + idx_z[kk] * xsz * ysz
                    rows.append(index); cols.append(base); data.append(rz1y1x1)
                    if ret_x[ii] > 1:
                        rows.append(index); cols.append(base + 1); data.append(rz1y1x2)
                    if ret_y[jj] > 1:
                        rows.append(index); cols.append(base + xsz); data.append(rz1y2x1)
                        if ret_x[ii] > 1:
                            rows.append(index); cols.append(base + xsz + 1); data.append(rz1y2x2)
                    if ret_z[kk] > 1:
                        rows.append(index); cols.append(base + xsz * ysz); data.append(rz2y1x1)
                        if ret_x[ii] > 1:
                            rows.append(index); cols.append(base + xsz * ysz + 1); data.append(rz2y1x2)
                        if ret_y[jj] > 1:
                            rows.append(index); cols.append(base + xsz * ysz + xsz); data.append(rz2y2x1)
                            if ret_x[ii] > 1:
                                rows.append(index); cols.append(base + xsz * ysz + xsz + 1); data.append(rz2y2x2)
                    index += 1

        return sparse.coo_matrix((np.asarray(data, dtype=np.complex128), (rows, cols)), shape=(tnx * tny * tnz, out_cols)).tocsc()

    # Port of acmefdfd.hpp: generate_NFbox_matrix()
    def generate_NFbox_matrix(
        self,
        x1: float,
        x2: float,
        y1: float,
        y2: float,
        z1: float,
        z2: float,
        tnx: int,
        tny: int,
        tnz: int,
    ) -> sparse.csc_matrix:
        mats = [
            self.generate_interp_matrix(x2, x2, y1, y2, z1, z2, 1, tny, tnz, COMPONENT_EY, 0),
            self.generate_interp_matrix(x2, x2, y1, y2, z1, z2, 1, tny, tnz, COMPONENT_EZ, 0),
            self.generate_interp_matrix(x2, x2, y1, y2, z1, z2, 1, tny, tnz, COMPONENT_HY, 0),
            self.generate_interp_matrix(x2, x2, y1, y2, z1, z2, 1, tny, tnz, COMPONENT_HZ, 0),
            self.generate_interp_matrix(x1, x1, y1, y2, z1, z2, 1, tny, tnz, COMPONENT_EY, 0),
            self.generate_interp_matrix(x1, x1, y1, y2, z1, z2, 1, tny, tnz, COMPONENT_EZ, 0),
            self.generate_interp_matrix(x1, x1, y1, y2, z1, z2, 1, tny, tnz, COMPONENT_HY, 0),
            self.generate_interp_matrix(x1, x1, y1, y2, z1, z2, 1, tny, tnz, COMPONENT_HZ, 0),
            self.generate_interp_matrix(x1, x2, y2, y2, z1, z2, tnx, 1, tnz, COMPONENT_EX, 0),
            self.generate_interp_matrix(x1, x2, y2, y2, z1, z2, tnx, 1, tnz, COMPONENT_EZ, 0),
            self.generate_interp_matrix(x1, x2, y2, y2, z1, z2, tnx, 1, tnz, COMPONENT_HX, 0),
            self.generate_interp_matrix(x1, x2, y2, y2, z1, z2, tnx, 1, tnz, COMPONENT_HZ, 0),
            self.generate_interp_matrix(x1, x2, y1, y1, z1, z2, tnx, 1, tnz, COMPONENT_EX, 0),
            self.generate_interp_matrix(x1, x2, y1, y1, z1, z2, tnx, 1, tnz, COMPONENT_EZ, 0),
            self.generate_interp_matrix(x1, x2, y1, y1, z1, z2, tnx, 1, tnz, COMPONENT_HX, 0),
            self.generate_interp_matrix(x1, x2, y1, y1, z1, z2, tnx, 1, tnz, COMPONENT_HZ, 0),
            self.generate_interp_matrix(x1, x2, y1, y2, z2, z2, tnx, tny, 1, COMPONENT_EX, 0),
            self.generate_interp_matrix(x1, x2, y1, y2, z2, z2, tnx, tny, 1, COMPONENT_EY, 0),
            self.generate_interp_matrix(x1, x2, y1, y2, z2, z2, tnx, tny, 1, COMPONENT_HX, 0),
            self.generate_interp_matrix(x1, x2, y1, y2, z2, z2, tnx, tny, 1, COMPONENT_HY, 0),
            self.generate_interp_matrix(x1, x2, y1, y2, z1, z1, tnx, tny, 1, COMPONENT_EX, 0),
            self.generate_interp_matrix(x1, x2, y1, y2, z1, z1, tnx, tny, 1, COMPONENT_EY, 0),
            self.generate_interp_matrix(x1, x2, y1, y2, z1, z1, tnx, tny, 1, COMPONENT_HX, 0),
            self.generate_interp_matrix(x1, x2, y1, y2, z1, z1, tnx, tny, 1, COMPONENT_HY, 0),
        ]
        return vertical_concat_multi(mats)

    # Port of acmefdfd.hpp: prepare_epsr_inv()
    def prepare_epsr_inv(self) -> None:
        for kk in range(self.Nz):
            if kk < self.numPMLZ:
                esz = 1.0 + I1 * self.sigEz[kk]
                hsz = 1.0 + I1 * self.sigHz[kk]
            elif kk >= (self.Nz - self.numPMLZ):
                if kk == (self.Nz - self.numPMLZ):
                    esz = 1.0
                else:
                    esz = 1.0 + I1 * self.sigEz[(self.Nz - 1) - (kk - 1)]
                hsz = 1.0 + I1 * self.sigHz[(self.Nz - 1) - kk]
            else:
                esz = 1.0
                hsz = 1.0

            for jj in range(self.Ny):
                if jj < self.numPMLY:
                    esy = 1.0 + I1 * self.sigEy[jj]
                    hsy = 1.0 + I1 * self.sigHy[jj]
                elif jj >= (self.Ny - self.numPMLY):
                    if jj == (self.Ny - self.numPMLY):
                        esy = 1.0
                    else:
                        esy = 1.0 + I1 * self.sigEy[(self.Ny - 1) - (jj - 1)]
                    hsy = 1.0 + I1 * self.sigHy[(self.Ny - 1) - jj]
                else:
                    esy = 1.0
                    hsy = 1.0

                for ii in range(self.Nx):
                    if ii < self.numPMLX:
                        esx = 1.0 + I1 * self.sigEx[ii]
                        hsx = 1.0 + I1 * self.sigHx[ii]
                    elif ii >= (self.Nx - self.numPMLX):
                        if ii == (self.Nx - self.numPMLX):
                            esx = 1.0
                        else:
                            esx = 1.0 + I1 * self.sigEx[(self.Nx - 1) - (ii - 1)]
                        hsx = 1.0 + I1 * self.sigHx[(self.Nx - 1) - ii]
                    else:
                        esx = 1.0
                        hsx = 1.0

                    if jj > 0 and kk > 0:
                        self.epsr[0][ii + (jj - 1) * self.Nx + (kk - 1) * self.Nx * (self.Ny - 1)] *= (esy * esz / hsx)
                    if ii > 0 and kk > 0:
                        self.epsr[1][(ii - 1) + jj * (self.Nx - 1) + (kk - 1) * (self.Nx - 1) * self.Ny] *= (esx * esz / hsy)
                    if ii > 0 and jj > 0:
                        self.epsr[2][(ii - 1) + (jj - 1) * (self.Nx - 1) + kk * (self.Nx - 1) * (self.Ny - 1)] *= (esx * esy / hsz)

                    if ii > 0:
                        self.mur[0][(ii - 1) + jj * (self.Nx - 1) + kk * (self.Nx - 1) * self.Ny] *= (hsy * hsz / esx)
                    if jj > 0:
                        self.mur[1][ii + (jj - 1) * self.Nx + kk * self.Nx * (self.Ny - 1)] *= (hsx * hsz / esy)
                    if kk > 0:
                        self.mur[2][ii + jj * self.Nx + (kk - 1) * self.Nx * self.Ny] *= (hsx * hsy / esz)

        for i in range(self.numEx):
            self.epsr_inv_diag[i] = 0.0 if self.pec[0][i] else 1.0 / self.epsr[0][i]
        for i in range(self.numEy):
            self.epsr_inv_diag[self.numEx + i] = 0.0 if self.pec[1][i] else 1.0 / self.epsr[1][i]
        for i in range(self.numEz):
            self.epsr_inv_diag[self.numEx + self.numEy + i] = 0.0 if self.pec[2][i] else 1.0 / self.epsr[2][i]

        self.mur_inv_diag[: self.numHx] = 1.0 / self.mur[0]
        self.mur_inv_diag[self.numHx : self.numHx + self.numHy] = 1.0 / self.mur[1]
        self.mur_inv_diag[self.numHx + self.numHy :] = 1.0 / self.mur[2]

    # Port of acmefdfd.hpp: build_DeDh_mats_triplets()
    def build_DeDh_mats_triplets(self) -> None:
        de_rows: list[int] = []
        de_cols: list[int] = []
        de_data: list[complex] = []

        dh_rows: list[int] = []
        dh_cols: list[int] = []
        dh_data: list[complex] = []

        index = 0
        for kk in range(self.Nz):
            for jj in range(self.Ny):
                for ii in range(self.Nx - 1):
                    if kk > 0:
                        de_rows.append(index); de_cols.append(self.numEx + ii + jj * (self.Nx - 1) + (kk - 1) * (self.Nx - 1) * self.Ny); de_data.append(-(-1.0 / self.dza[kk]))
                    if kk < (self.Nz - 1):
                        de_rows.append(index); de_cols.append(self.numEx + ii + jj * (self.Nx - 1) + kk * (self.Nx - 1) * self.Ny); de_data.append(-(1.0 / self.dza[kk]))
                    if jj > 0:
                        de_rows.append(index); de_cols.append(self.numEx + self.numEy + ii + (jj - 1) * (self.Nx - 1) + kk * (self.Nx - 1) * (self.Ny - 1)); de_data.append(-1.0 / self.dya[jj])
                    if jj < (self.Ny - 1):
                        de_rows.append(index); de_cols.append(self.numEx + self.numEy + ii + jj * (self.Nx - 1) + kk * (self.Nx - 1) * (self.Ny - 1)); de_data.append(1.0 / self.dya[jj])
                    index += 1

        for kk in range(self.Nz):
            for jj in range(self.Ny - 1):
                for ii in range(self.Nx):
                    if kk > 0:
                        de_rows.append(index); de_cols.append(ii + jj * self.Nx + (kk - 1) * self.Nx * (self.Ny - 1)); de_data.append(-1.0 / self.dza[kk])
                    if kk < (self.Nz - 1):
                        de_rows.append(index); de_cols.append(ii + jj * self.Nx + kk * self.Nx * (self.Ny - 1)); de_data.append(1.0 / self.dza[kk])
                    if ii > 0:
                        de_rows.append(index); de_cols.append(self.numEx + self.numEy + (ii - 1) + jj * (self.Nx - 1) + kk * (self.Nx - 1) * (self.Ny - 1)); de_data.append(-(-1.0 / self.dxa[ii]))
                    if ii < (self.Nx - 1):
                        de_rows.append(index); de_cols.append(self.numEx + self.numEy + ii + jj * (self.Nx - 1) + kk * (self.Nx - 1) * (self.Ny - 1)); de_data.append(-(1.0 / self.dxa[ii]))
                    index += 1

        for kk in range(self.Nz - 1):
            for jj in range(self.Ny):
                for ii in range(self.Nx):
                    if jj > 0:
                        de_rows.append(index); de_cols.append(ii + (jj - 1) * self.Nx + kk * self.Nx * (self.Ny - 1)); de_data.append(-(-1.0 / self.dya[jj]))
                    if jj < (self.Ny - 1):
                        de_rows.append(index); de_cols.append(ii + jj * self.Nx + kk * self.Nx * (self.Ny - 1)); de_data.append(-(1.0 / self.dya[jj]))
                    if ii > 0:
                        de_rows.append(index); de_cols.append(self.numEx + (ii - 1) + jj * (self.Nx - 1) + kk * (self.Nx - 1) * self.Ny); de_data.append(-1.0 / self.dxa[ii])
                    if ii < (self.Nx - 1):
                        de_rows.append(index); de_cols.append(self.numEx + ii + jj * (self.Nx - 1) + kk * (self.Nx - 1) * self.Ny); de_data.append(1.0 / self.dxa[ii])
                    index += 1

        index = 0
        for kk in range(self.Nz - 1):
            for jj in range(self.Ny - 1):
                for ii in range(self.Nx):
                    dh_rows.extend([index, index, index, index])
                    dh_cols.extend([
                        self.numHx + ii + jj * self.Nx + kk * self.Nx * (self.Ny - 1),
                        self.numHx + ii + jj * self.Nx + (kk + 1) * self.Nx * (self.Ny - 1),
                        self.numHx + self.numHy + ii + jj * self.Nx + kk * self.Nx * self.Ny,
                        self.numHx + self.numHy + ii + (jj + 1) * self.Nx + kk * self.Nx * self.Ny,
                    ])
                    dh_data.extend([
                        -(-1.0 / self.dhza[kk]),
                        -(1.0 / self.dhza[kk]),
                        -1.0 / self.dhya[jj],
                        1.0 / self.dhya[jj],
                    ])
                    index += 1

        for kk in range(self.Nz - 1):
            for jj in range(self.Ny):
                for ii in range(self.Nx - 1):
                    dh_rows.extend([index, index, index, index])
                    dh_cols.extend([
                        ii + jj * (self.Nx - 1) + kk * (self.Nx - 1) * self.Ny,
                        ii + jj * (self.Nx - 1) + (kk + 1) * (self.Nx - 1) * self.Ny,
                        self.numHx + self.numHy + ii + jj * self.Nx + kk * self.Nx * self.Ny,
                        self.numHx + self.numHy + (ii + 1) + jj * self.Nx + kk * self.Nx * self.Ny,
                    ])
                    dh_data.extend([
                        -1.0 / self.dhza[kk],
                        1.0 / self.dhza[kk],
                        -(-1.0 / self.dhxa[ii]),
                        -(1.0 / self.dhxa[ii]),
                    ])
                    index += 1

        for kk in range(self.Nz):
            for jj in range(self.Ny - 1):
                for ii in range(self.Nx - 1):
                    dh_rows.extend([index, index, index, index])
                    dh_cols.extend([
                        ii + jj * (self.Nx - 1) + kk * (self.Nx - 1) * self.Ny,
                        ii + (jj + 1) * (self.Nx - 1) + kk * (self.Nx - 1) * self.Ny,
                        self.numHx + ii + jj * self.Nx + kk * self.Nx * (self.Ny - 1),
                        self.numHx + (ii + 1) + jj * self.Nx + kk * self.Nx * (self.Ny - 1),
                    ])
                    dh_data.extend([
                        -(-1.0 / self.dhya[jj]),
                        -(1.0 / self.dhya[jj]),
                        -1.0 / self.dhxa[ii],
                        1.0 / self.dhxa[ii],
                    ])
                    index += 1

        self.DE = sparse.coo_matrix((np.asarray(de_data, dtype=np.complex128), (de_rows, de_cols)), shape=(self.numH, self.numE)).tocsc()
        self.DH = sparse.coo_matrix((np.asarray(dh_data, dtype=np.complex128), (dh_rows, dh_cols)), shape=(self.numE, self.numH)).tocsc()

    # Port of acmefdfd.hpp: setup_extractEH_matrix()
    def setup_extractEH_matrix(self) -> None:
        tmp1 = sparse.identity(self.numE, dtype=np.complex128, format="csc")
        mur_inv = sparse.diags(self.mur_inv_diag, format="csc", dtype=np.complex128)
        tmp2 = (mur_inv @ self.DE) / (-I1 * self.w0 * mu0)
        self.EHfEmat = sparse.vstack([tmp1, tmp2], format="csc")

    # Port of acmefdfd.hpp: setup_pml()
    def setup_pml(self, nPMLX: int, nPMLY: int, nPMLZ: int, pml_max: float, pml_pow: float) -> None:
        self.numPMLX = nPMLX
        self.numPMLY = nPMLY
        self.numPMLZ = nPMLZ

        self.sigEx = np.zeros(nPMLX, dtype=np.float64)
        self.sigEy = np.zeros(nPMLY, dtype=np.float64)
        self.sigEz = np.zeros(nPMLZ, dtype=np.float64)
        self.sigHx = np.zeros(nPMLX, dtype=np.float64)
        self.sigHy = np.zeros(nPMLY, dtype=np.float64)
        self.sigHz = np.zeros(nPMLZ, dtype=np.float64)

        for i in range(nPMLX):
            self.sigEx[i] = -pml_max * ((((nPMLX - i) / nPMLX)) ** pml_pow)
            self.sigHx[i] = -pml_max * ((((nPMLX - (i + 0.5)) / nPMLX)) ** pml_pow)
        for i in range(nPMLY):
            self.sigEy[i] = -pml_max * ((((nPMLY - i) / nPMLY)) ** pml_pow)
            self.sigHy[i] = -pml_max * ((((nPMLY - (i + 0.5)) / nPMLY)) ** pml_pow)
        for i in range(nPMLZ):
            self.sigEz[i] = -pml_max * ((((nPMLZ - i) / nPMLZ)) ** pml_pow)
            self.sigHz[i] = -pml_max * ((((nPMLZ - (i + 0.5)) / nPMLZ)) ** pml_pow)

    # Port of acmefdfd.hpp: build_system_matrix()
    def build_system_matrix(self) -> None:
        epsr_inv = sparse.diags(self.epsr_inv_diag, format="csc", dtype=np.complex128)
        mur_inv = sparse.diags(self.mur_inv_diag, format="csc", dtype=np.complex128)
        tmp = (epsr_inv @ self.DH @ mur_inv @ self.DE) / (self.w0 * self.w0 * mu0 * eps0)
        self.Amat = sparse.identity(self.numE, dtype=np.complex128, format="csc") - tmp
