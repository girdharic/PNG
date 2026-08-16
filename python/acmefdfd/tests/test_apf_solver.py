# APF solver tests for acmefdfd Python port.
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

import unittest

import numpy as np
from scipy import sparse

from acmefdfd.apf_solver import APFSolver


class TestAPFSolver(unittest.TestCase):
    def test_apf_schur_complement_smoke(self) -> None:
        a = sparse.csc_matrix(np.array([[4 + 0j, 1 + 0j], [2 + 0j, 3 + 0j]], dtype=np.complex128))
        b = sparse.csc_matrix(np.array([[1 + 0j], [2 + 0j]], dtype=np.complex128))
        c = sparse.csc_matrix(np.array([[5 + 0j, 6 + 0j]], dtype=np.complex128))
        d = sparse.csc_matrix((1, 1), dtype=np.complex128)

        solver = APFSolver()
        s = solver.solve_apf(a, b, c, d)

        x = np.linalg.solve(a.toarray(), b.toarray())
        expected = d.toarray() - c.toarray() @ x
        self.assertTrue(np.allclose(s, expected))


if __name__ == "__main__":
    unittest.main()
