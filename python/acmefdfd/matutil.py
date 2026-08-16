# Utility functions for working with SciPy sparse matrices.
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


def horizontal_concat(a: sparse.spmatrix, b: sparse.spmatrix) -> sparse.csc_matrix:
    if a.shape[0] != b.shape[0]:
        raise ValueError("Matrices must have equal rows for horizontal concatenation")
    return sparse.hstack([a, b], format="csc")


def vertical_concat(a: sparse.spmatrix, b: sparse.spmatrix) -> sparse.csc_matrix:
    if a.shape[1] != b.shape[1]:
        raise ValueError("Matrices must have equal cols for vertical concatenation")
    return sparse.vstack([a, b], format="csc")


def vertical_concat_multi(mats: list[sparse.spmatrix]) -> sparse.csc_matrix:
    if not mats:
        raise ValueError("No matrices provided")
    ncols = mats[0].shape[1]
    for m in mats:
        if m.shape[1] != ncols:
            raise ValueError("Matrices must have equal cols for vertical concatenation")
    return sparse.vstack(mats, format="csc")


def save_sparse_matrix_binary(a: sparse.spmatrix, filename: str) -> None:
    csc = a.tocsc()
    rows, cols = csc.shape
    nnz = csc.nnz
    with open(filename, "wb") as f:
        np.array([rows], dtype=np.int32).tofile(f)
        np.array([cols], dtype=np.int32).tofile(f)
        np.array([nnz], dtype=np.int32).tofile(f)
        csc.indptr.astype(np.int32, copy=False).tofile(f)
        csc.indices.astype(np.int32, copy=False).tofile(f)
        csc.data.astype(np.complex128, copy=False).tofile(f)
