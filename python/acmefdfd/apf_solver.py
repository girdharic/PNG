# Augmented Partial Factorization (APF) solver using SciPy SuperLU.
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

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu


class APFSolver:
    """Port of apf_solver.hpp using splu on A and Schur S = D - C A^-1 B."""

    def __init__(self) -> None:
        self.error = 0

    def solve_apf(
        self,
        a: sparse.spmatrix,
        b: sparse.spmatrix,
        c: sparse.spmatrix,
        d: sparse.spmatrix | None = None,
    ) -> np.ndarray:
        a_csc = a.tocsc().astype(np.complex128)
        b_dense = b.toarray().astype(np.complex128)
        c_csc = c.tocsc().astype(np.complex128)
        if d is None:
            d_dense = np.zeros((c.shape[0], b.shape[1]), dtype=np.complex128)
        else:
            d_dense = d.toarray().astype(np.complex128)

        lu = splu(a_csc)
        x = lu.solve(b_dense)
        s = d_dense - (c_csc @ x)
        return np.asarray(s, dtype=np.complex128)

    def solve_augmented(self, apf: sparse.spmatrix, schur_size: int) -> np.ndarray:
        apf = apf.tocsc().astype(np.complex128)
        n = apf.shape[0] - schur_size
        a = apf[:n, :n]
        b = apf[:n, n:]
        c = apf[n:, :n]
        d = apf[n:, n:]
        return self.solve_apf(a, b, c, d)
