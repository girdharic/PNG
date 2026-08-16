# Classes for near field to far field transformations (port of nf2ff.hpp).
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

import numpy as np
from scipy import sparse

from .fdfd import I1, eta0


class SimpsonIntegrator:
    def get_integration_matrix_1d(self, x1: float, x2: float, n_points: int) -> np.ndarray:
        if (n_points & 1) == 0:
            raise ValueError("Number of intervals must be odd for Simpson's rule")
        integ = np.zeros(n_points, dtype=np.float64)
        integ[0] = 1.0
        integ[-1] = 1.0
        for i in range(1, n_points - 1):
            integ[i] = 4.0 if (i & 1) else 2.0
        return integ * (x2 - x1) / (3.0 * float(n_points - 1))

    def get_integration_matrix_2d(
        self, x1: float, x2: float, y1: float, y2: float, n_points_x: int, n_points_y: int
    ) -> np.ndarray:
        if ((n_points_x & 1) == 0) or ((n_points_y & 1) == 0):
            raise ValueError("Number of intervals must be odd for Simpson's rule")
        out = np.zeros(n_points_x * n_points_y, dtype=np.float64)
        index = 0
        for j in range(n_points_y):
            if (j == 0) or (j == n_points_y - 1):
                weight = 1.0
            elif j & 1:
                weight = 4.0
            else:
                weight = 2.0
            for i in range(n_points_x):
                if (i == 0) or (i == n_points_x - 1):
                    out[index] = 1.0 * weight
                elif i & 1:
                    out[index] = 4.0 * weight
                else:
                    out[index] = 2.0 * weight
                index += 1
        return out * (x2 - x1) * (y2 - y1) / (9.0 * float(n_points_x - 1) * float(n_points_y - 1))


class NFtoFF:
    def __init__(
        self,
        theta_start: float,
        theta_end: float,
        phi_start: float,
        phi_end: float,
        tnum_theta: int,
        tnum_phi: int,
        tstep_dx: float,
        tstep_dy: float,
        tstep_dz: float,
        tnfbox_xsz: int,
        tnfbox_ysz: int,
        tnfbox_zsz: int,
        tk0: float,
    ) -> None:
        self.k0 = tk0
        self.num_theta = tnum_theta
        self.num_phi = tnum_phi

        self.step_dx = tstep_dx
        self.step_dy = tstep_dy
        self.step_dz = tstep_dz

        self.nfbox_xsz = tnfbox_xsz
        self.nfbox_ysz = tnfbox_ysz
        self.nfbox_zsz = tnfbox_zsz

        self.srint = SimpsonIntegrator()
        self.integMat_x = self.srint.get_integration_matrix_2d(
            -((self.nfbox_ysz - 1) / 2.0) * self.step_dy,
            ((self.nfbox_ysz - 1) / 2.0) * self.step_dy,
            -((self.nfbox_zsz - 1) / 2.0) * self.step_dz,
            ((self.nfbox_zsz - 1) / 2.0) * self.step_dz,
            self.nfbox_ysz,
            self.nfbox_zsz,
        )
        self.integMat_y = self.srint.get_integration_matrix_2d(
            -((self.nfbox_xsz - 1) / 2.0) * self.step_dx,
            ((self.nfbox_xsz - 1) / 2.0) * self.step_dx,
            -((self.nfbox_zsz - 1) / 2.0) * self.step_dz,
            ((self.nfbox_zsz - 1) / 2.0) * self.step_dz,
            self.nfbox_xsz,
            self.nfbox_zsz,
        )
        self.integMat_z = self.srint.get_integration_matrix_2d(
            -((self.nfbox_xsz - 1) / 2.0) * self.step_dx,
            ((self.nfbox_xsz - 1) / 2.0) * self.step_dx,
            -((self.nfbox_ysz - 1) / 2.0) * self.step_dy,
            ((self.nfbox_ysz - 1) / 2.0) * self.step_dy,
            self.nfbox_xsz,
            self.nfbox_ysz,
        )

        if self.num_theta > 1:
            self.theta_arr = np.linspace(theta_start, theta_end, self.num_theta)
        else:
            self.theta_arr = np.array([theta_start], dtype=np.float64)
        if self.num_phi > 1:
            self.phi_arr = np.linspace(phi_start, phi_end, self.num_phi)
        else:
            self.phi_arr = np.array([phi_start], dtype=np.float64)

        self.rcospsi_xP: list[np.ndarray] = []
        self.rcospsi_xN: list[np.ndarray] = []
        self.rcospsi_yP: list[np.ndarray] = []
        self.rcospsi_yN: list[np.ndarray] = []
        self.rcospsi_zP: list[np.ndarray] = []
        self.rcospsi_zN: list[np.ndarray] = []

        for cur_phi in self.phi_arr:
            for cur_th in self.theta_arr:
                xpn = np.zeros(self.nfbox_ysz * self.nfbox_zsz, dtype=np.complex128)
                xpp = np.zeros_like(xpn)
                ypn = np.zeros(self.nfbox_xsz * self.nfbox_zsz, dtype=np.complex128)
                ypp = np.zeros_like(ypn)
                zpn = np.zeros(self.nfbox_xsz * self.nfbox_ysz, dtype=np.complex128)
                zpp = np.zeros_like(zpn)

                xpos = ((self.nfbox_xsz - 1) / 2.0) * self.step_dx
                idx = 0
                for jj in range(self.nfbox_zsz):
                    zpos = (-(self.nfbox_zsz - 1) / 2.0 + jj) * self.step_dz
                    for ii in range(self.nfbox_ysz):
                        ypos = (-(self.nfbox_ysz - 1) / 2.0 + ii) * self.step_dy
                        xpn[idx] = np.exp(
                            I1
                            * self.k0
                            * ((-xpos) * math.sin(cur_th) * math.cos(cur_phi) + ypos * math.sin(cur_th) * math.sin(cur_phi) + zpos * math.cos(cur_th))
                        )
                        xpp[idx] = np.exp(
                            I1
                            * self.k0
                            * (xpos * math.sin(cur_th) * math.cos(cur_phi) + ypos * math.sin(cur_th) * math.sin(cur_phi) + zpos * math.cos(cur_th))
                        )
                        idx += 1

                ypos = ((self.nfbox_ysz - 1) / 2.0) * self.step_dy
                idx = 0
                for jj in range(self.nfbox_zsz):
                    zpos = (-(self.nfbox_zsz - 1) / 2.0 + jj) * self.step_dz
                    for ii in range(self.nfbox_xsz):
                        xpos = (-(self.nfbox_xsz - 1) / 2.0 + ii) * self.step_dx
                        ypn[idx] = np.exp(
                            I1
                            * self.k0
                            * (xpos * math.sin(cur_th) * math.cos(cur_phi) + (-ypos) * math.sin(cur_th) * math.sin(cur_phi) + zpos * math.cos(cur_th))
                        )
                        ypp[idx] = np.exp(
                            I1
                            * self.k0
                            * (xpos * math.sin(cur_th) * math.cos(cur_phi) + ypos * math.sin(cur_th) * math.sin(cur_phi) + zpos * math.cos(cur_th))
                        )
                        idx += 1

                zpos = ((self.nfbox_zsz - 1) / 2.0) * self.step_dz
                idx = 0
                for jj in range(self.nfbox_ysz):
                    ypos = (-(self.nfbox_ysz - 1) / 2.0 + jj) * self.step_dy
                    for ii in range(self.nfbox_xsz):
                        xpos = (-(self.nfbox_xsz - 1) / 2.0 + ii) * self.step_dx
                        zpn[idx] = np.exp(
                            I1
                            * self.k0
                            * (xpos * math.sin(cur_th) * math.cos(cur_phi) + ypos * math.sin(cur_th) * math.sin(cur_phi) + (-zpos) * math.cos(cur_th))
                        )
                        zpp[idx] = np.exp(
                            I1
                            * self.k0
                            * (xpos * math.sin(cur_th) * math.cos(cur_phi) + ypos * math.sin(cur_th) * math.sin(cur_phi) + zpos * math.cos(cur_th))
                        )
                        idx += 1

                self.rcospsi_xN.append(xpn)
                self.rcospsi_xP.append(xpp)
                self.rcospsi_yN.append(ypn)
                self.rcospsi_yP.append(ypp)
                self.rcospsi_zN.append(zpn)
                self.rcospsi_zP.append(zpp)

    # Port of nf2ff.hpp: generate_RCS_matrix()
    def generate_RCS_matrix(self) -> sparse.csc_matrix:
        total_cols = 4 * 2 * (
            self.nfbox_ysz * self.nfbox_zsz + self.nfbox_xsz * self.nfbox_zsz + self.nfbox_xsz * self.nfbox_ysz
        )
        rows: list[int] = []
        cols: list[int] = []
        data: list[complex] = []

        base_Ey_xP = 0
        base_Ez_xP = base_Ey_xP + self.nfbox_ysz * self.nfbox_zsz
        base_Hy_xP = base_Ez_xP + self.nfbox_ysz * self.nfbox_zsz
        base_Hz_xP = base_Hy_xP + self.nfbox_ysz * self.nfbox_zsz

        base_Ey_xN = base_Hz_xP + self.nfbox_ysz * self.nfbox_zsz
        base_Ez_xN = base_Ey_xN + self.nfbox_ysz * self.nfbox_zsz
        base_Hy_xN = base_Ez_xN + self.nfbox_ysz * self.nfbox_zsz
        base_Hz_xN = base_Hy_xN + self.nfbox_ysz * self.nfbox_zsz

        base_Ex_yP = base_Hz_xN + self.nfbox_ysz * self.nfbox_zsz
        base_Ez_yP = base_Ex_yP + self.nfbox_xsz * self.nfbox_zsz
        base_Hx_yP = base_Ez_yP + self.nfbox_xsz * self.nfbox_zsz
        base_Hz_yP = base_Hx_yP + self.nfbox_xsz * self.nfbox_zsz

        base_Ex_yN = base_Hz_yP + self.nfbox_xsz * self.nfbox_zsz
        base_Ez_yN = base_Ex_yN + self.nfbox_xsz * self.nfbox_zsz
        base_Hx_yN = base_Ez_yN + self.nfbox_xsz * self.nfbox_zsz
        base_Hz_yN = base_Hx_yN + self.nfbox_xsz * self.nfbox_zsz

        base_Ex_zP = base_Hz_yN + self.nfbox_xsz * self.nfbox_zsz
        base_Ey_zP = base_Ex_zP + self.nfbox_xsz * self.nfbox_ysz
        base_Hx_zP = base_Ey_zP + self.nfbox_xsz * self.nfbox_ysz
        base_Hy_zP = base_Hx_zP + self.nfbox_xsz * self.nfbox_ysz

        base_Ex_zN = base_Hy_zP + self.nfbox_xsz * self.nfbox_ysz
        base_Ey_zN = base_Ex_zN + self.nfbox_xsz * self.nfbox_ysz
        base_Hx_zN = base_Ey_zN + self.nfbox_xsz * self.nfbox_ysz
        base_Hy_zN = base_Hx_zN + self.nfbox_xsz * self.nfbox_ysz

        index = 0
        for phi_idx, cur_phi in enumerate(self.phi_arr):
            cos_phi = math.cos(cur_phi)
            sin_phi = math.sin(cur_phi)
            for theta_idx, cur_th in enumerate(self.theta_arr):
                cos_th = math.cos(cur_th)
                sin_th = math.sin(cur_th)

                index2 = 0
                for _jj in range(self.nfbox_zsz):
                    for _ii in range(self.nfbox_ysz):
                        w = self.integMat_x[index2]
                        xp = self.rcospsi_xP[index][index2]
                        xn = self.rcospsi_xN[index][index2]

                        rows += [index * 2 + 0, index * 2 + 0, index * 2 + 0]
                        cols += [base_Hz_xN + index2, base_Hy_xN + index2, base_Ez_xN + index2]
                        data += [eta0 * cos_th * sin_phi * xn * w, -eta0 * (-sin_th) * xn * w, -cos_phi * xn * w]
                        rows += [index * 2 + 1, index * 2 + 1, index * 2 + 1]
                        cols += [base_Hz_xN + index2, base_Ez_xN + index2, base_Ey_xN + index2]
                        data += [-eta0 * cos_phi * xn * w, -cos_th * sin_phi * xn * w, (+-sin_th) * xn * w]

                        rows += [index * 2 + 0, index * 2 + 0, index * 2 + 0]
                        cols += [base_Hz_xP + index2, base_Hy_xP + index2, base_Ez_xP + index2]
                        data += [-eta0 * cos_th * sin_phi * xp * w, eta0 * (-sin_th) * xp * w, cos_phi * xp * w]
                        rows += [index * 2 + 1, index * 2 + 1, index * 2 + 1]
                        cols += [base_Hz_xP + index2, base_Ez_xP + index2, base_Ey_xP + index2]
                        data += [eta0 * cos_phi * xp * w, cos_th * sin_phi * xp * w, sin_th * xp * w]
                        index2 += 1

                index2 = 0
                for _jj in range(self.nfbox_zsz):
                    for _ii in range(self.nfbox_xsz):
                        w = self.integMat_y[index2]
                        yp = self.rcospsi_yP[index][index2]
                        yn = self.rcospsi_yN[index][index2]

                        rows += [index * 2 + 0, index * 2 + 0, index * 2 + 0]
                        cols += [base_Hz_yN + index2, base_Hx_yN + index2, base_Ez_yN + index2]
                        data += [-eta0 * cos_th * cos_phi * yn * w, eta0 * (-sin_th) * yn * w, (-sin_phi) * yn * w]
                        rows += [index * 2 + 1, index * 2 + 1, index * 2 + 1]
                        cols += [base_Hz_yN + index2, base_Ez_yN + index2, base_Ex_yN + index2]
                        data += [eta0 * sin_phi * yn * w, cos_th * cos_phi * yn * w, sin_th * yn * w]

                        rows += [index * 2 + 0, index * 2 + 0, index * 2 + 0]
                        cols += [base_Hz_yP + index2, base_Hx_yP + index2, base_Ez_yP + index2]
                        data += [eta0 * cos_th * cos_phi * yp * w, -eta0 * (-sin_th) * yp * w, sin_phi * yp * w]
                        rows += [index * 2 + 1, index * 2 + 1, index * 2 + 1]
                        cols += [base_Hz_yP + index2, base_Ez_yP + index2, base_Ex_yP + index2]
                        data += [eta0 * sin_phi * yp * w, -cos_th * cos_phi * yp * w, -sin_th * yp * w]
                        index2 += 1

                index2 = 0
                for _jj in range(self.nfbox_ysz):
                    for _ii in range(self.nfbox_xsz):
                        w = self.integMat_z[index2]
                        zp = self.rcospsi_zP[index][index2]
                        zn = self.rcospsi_zN[index][index2]

                        rows += [index * 2 + 0, index * 2 + 0, index * 2 + 0, index * 2 + 0]
                        cols += [base_Hy_zN + index2, base_Hx_zN + index2, base_Ey_zN + index2, base_Ex_zN + index2]
                        data += [eta0 * cos_th * cos_phi * zn * w, -eta0 * (cos_th * sin_phi) * zn * w, sin_phi * zn * w, cos_phi * zn * w]
                        rows += [index * 2 + 1, index * 2 + 1, index * 2 + 1, index * 2 + 1]
                        cols += [base_Hy_zN + index2, base_Hx_zN + index2, base_Ey_zN + index2, base_Ex_zN + index2]
                        data += [eta0 * sin_phi * zn * w, eta0 * cos_phi * zn * w, -cos_th * cos_phi * zn * w, cos_th * sin_phi * zn * w]

                        rows += [index * 2 + 0, index * 2 + 0, index * 2 + 0, index * 2 + 0]
                        cols += [base_Hy_zP + index2, base_Hx_zP + index2, base_Ey_zP + index2, base_Ex_zP + index2]
                        data += [-eta0 * cos_th * cos_phi * zp * w, eta0 * (cos_th * sin_phi) * zp * w, -sin_phi * zp * w, -cos_phi * zp * w]
                        rows += [index * 2 + 1, index * 2 + 1, index * 2 + 1, index * 2 + 1]
                        cols += [base_Hy_zP + index2, base_Hx_zP + index2, base_Ey_zP + index2, base_Ex_zP + index2]
                        data += [eta0 * sin_phi * zp * w, eta0 * cos_phi * zp * w, cos_th * cos_phi * zp * w, -cos_th * sin_phi * zp * w]

                        index2 += 1
                index += 1

        return sparse.coo_matrix(
            (np.asarray(data, dtype=np.complex128), (rows, cols)),
            shape=(self.num_theta * self.num_phi * 2, total_cols),
        ).tocsc()
