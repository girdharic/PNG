# Finite Difference based mode solver (port of mode.hpp).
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
from scipy.sparse.linalg import splu

from .fdfd import c0, eps0, mu0


class ACMEMode:
    def __init__(self, mNx: int, mNy: int, mf0: float, mdx: float, mdy: float) -> None:
        self.Nx = mNx - 1
        self.Ny = mNy - 1
        self.f0 = mf0
        self.w0 = 2 * math.pi * mf0
        self.lambda0 = c0 / mf0
        self.dx = self.lambda0 / 50.0
        self.dy = self.lambda0 / 50.0

        self.num_i_Hx = self.Nx - 1
        self.num_i_Hy = self.Nx
        self.num_j_Hx = self.Ny
        self.num_j_Hy = self.Ny - 1
        self.num_i_Ez = self.Nx - 1
        self.num_j_Ez = self.Ny - 1
        self.num_i_Hz = self.Nx
        self.num_j_Hz = self.Ny

        self.L = sparse.csr_matrix((0, 0), dtype=np.complex128)
        self.betasq = 0j

    def build_operator(self) -> int:
        Dx_Hy = sparse.lil_matrix((self.num_i_Ez * self.num_j_Ez, self.num_i_Hy * self.num_j_Hy), dtype=np.complex128)
        Dy_Hx = sparse.lil_matrix((self.num_i_Ez * self.num_j_Ez, self.num_i_Hx * self.num_j_Hx), dtype=np.complex128)
        Dy_Ez = sparse.lil_matrix((self.num_i_Hx * self.num_j_Hx, self.num_i_Ez * self.num_j_Ez), dtype=np.complex128)
        Dx_Ez = sparse.lil_matrix((self.num_i_Hy * self.num_j_Hy, self.num_i_Ez * self.num_j_Ez), dtype=np.complex128)
        Dx_Hx = sparse.lil_matrix((self.num_i_Hz * self.num_j_Hz, self.num_i_Hx * self.num_j_Hx), dtype=np.complex128)
        Dy_Hy = sparse.lil_matrix((self.num_i_Hz * self.num_j_Hz, self.num_i_Hy * self.num_j_Hy), dtype=np.complex128)
        Dy_Hz = sparse.lil_matrix((self.num_i_Hy * self.num_j_Hy, self.num_i_Hz * self.num_j_Hz), dtype=np.complex128)
        Dx_Hz = sparse.lil_matrix((self.num_i_Hx * self.num_j_Hx, self.num_i_Hz * self.num_j_Hz), dtype=np.complex128)

        idx = 0
        for jj in range(self.num_j_Ez):
            for ii in range(self.num_i_Ez):
                Dx_Hy[idx, jj * self.num_i_Hy + ii] = -1.0 / self.dx
                Dx_Hy[idx, jj * self.num_i_Hy + ii + 1] = 1.0 / self.dx
                Dy_Hx[idx, jj * self.num_i_Hx + ii] = -1.0 / self.dy
                Dy_Hx[idx, (jj + 1) * self.num_i_Hx + ii] = 1.0 / self.dy
                idx += 1

        idx = 0
        for jj in range(self.num_j_Hz):
            for ii in range(self.num_i_Hz):
                if ii < (self.num_i_Hz - 1):
                    Dx_Hx[idx, jj * self.num_i_Hx + ii] = 1.0 / self.dx
                if ii > 0:
                    Dx_Hx[idx, jj * self.num_i_Hx + ii - 1] = -1.0 / self.dx
                if jj < (self.num_j_Hz - 1):
                    Dy_Hy[idx, jj * self.num_i_Hy + ii] = 1.0 / self.dy
                if jj > 0:
                    Dy_Hy[idx, (jj - 1) * self.num_i_Hy + ii] = -1.0 / self.dy
                idx += 1

        idx = 0
        for jj in range(self.num_j_Hx):
            for ii in range(self.num_i_Hx):
                if jj < (self.num_j_Hx - 1):
                    Dy_Ez[idx, jj * self.num_i_Ez + ii] = 1.0 / self.dy
                if jj > 0:
                    Dy_Ez[idx, (jj - 1) * self.num_i_Ez + ii] = -1.0 / self.dy
                idx += 1

        idx = 0
        for jj in range(self.num_j_Hy):
            for ii in range(self.num_i_Hy):
                if ii < (self.num_i_Hy - 1):
                    Dx_Ez[idx, jj * self.num_i_Ez + ii] = 1.0 / self.dx
                if ii > 0:
                    Dx_Ez[idx, jj * self.num_i_Ez + ii - 1] = -1.0 / self.dx
                idx += 1

        idx = 0
        for jj in range(self.num_j_Hx):
            for ii in range(self.num_i_Hx):
                Dx_Hz[idx, jj * self.num_i_Hz + ii + 1] = 1.0 / self.dx
                Dx_Hz[idx, jj * self.num_i_Hz + ii] = -1.0 / self.dx
                idx += 1

        idx = 0
        for jj in range(self.num_j_Hy):
            for ii in range(self.num_i_Hy):
                Dy_Hz[idx, (jj + 1) * self.num_i_Hz + ii] = 1.0 / self.dy
                Dy_Hz[idx, jj * self.num_i_Hz + ii] = -1.0 / self.dy
                idx += 1

        epsr_ez = sparse.identity(self.num_i_Ez * self.num_j_Ez, format="csr", dtype=np.complex128) * (1.0 / eps0)
        epsr_hx = sparse.identity(self.num_i_Hx * self.num_j_Hx, format="csr", dtype=np.complex128) * eps0
        epsr_hy = sparse.identity(self.num_i_Hy * self.num_j_Hy, format="csr", dtype=np.complex128) * eps0

        tmp1 = Dy_Ez.tocsr() @ epsr_ez
        tmp2 = -epsr_hx @ tmp1
        L11 = (tmp2 @ (-Dy_Hx.tocsr()) + Dx_Hz.tocsr() @ Dx_Hx.tocsr() + self.w0 * self.w0 * epsr_hx * mu0).tocsr()
        L12 = (tmp2 @ (Dx_Hy.tocsr()) + Dx_Hz.tocsr() @ Dy_Hy.tocsr()).tocsr()

        tmp1 = Dx_Ez.tocsr() @ epsr_ez
        tmp2 = epsr_hy @ tmp1
        L21 = (tmp2 @ (-Dy_Hx.tocsr()) + Dy_Hz.tocsr() @ Dx_Hx.tocsr()).tocsr()
        L22 = (tmp2 @ (Dx_Hy.tocsr()) + Dy_Hz.tocsr() @ Dy_Hy.tocsr() + self.w0 * self.w0 * epsr_hy * mu0).tocsr()

        self.L = sparse.bmat([[L11, L12], [L21, L22]], format="csr")
        return 1

    def solve(self, beta_guess: complex, reltol: float = 1.0e-10, maxiter: int = 32) -> complex:
        tmp = self.L + sparse.identity(self.L.shape[0], dtype=np.complex128, format="csr") * (-beta_guess)
        lu = splu(tmp.tocsc())

        b = np.ones(self.L.shape[1], dtype=np.complex128)
        b_prev = b.copy()
        err = np.inf
        for _ in range(maxiter):
            x = lu.solve(b)
            b = x / np.linalg.norm(x)
            err_vec = b - b_prev
            err = np.linalg.norm(err_vec) / np.linalg.norm(b)
            b_prev = b.copy()
            if err < reltol:
                break

        self.betasq = (b.conj().T @ (self.L @ b)) / (b.conj().T @ b)
        return complex(np.sqrt(self.betasq))
