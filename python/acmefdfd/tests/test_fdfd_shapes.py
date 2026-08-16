# Sparse shape tests for acmefdfd Python port.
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

from acmefdfd.fdfd import ACMEFDFD


class TestFDFDShapes(unittest.TestCase):
    def test_sparse_operator_shapes_small_domain(self) -> None:
        f = ACMEFDFD(7, 7, 7, 10e9, 0.01)
        f.create_nonuniform_grid(0.01 / 60, 0.01 / 60, 0.01 / 180, 0.01 / 20, 0.01 / 20, 0.01 / 20, 3, 3, 3)
        f.build_DeDh_mats_triplets()
        f.setup_pml(1, 1, 1, 100.0, 3.5)
        f.prepare_epsr_inv()
        f.build_system_matrix()

        self.assertEqual(f.DE.shape, (f.numH, f.numE))
        self.assertEqual(f.DH.shape, (f.numE, f.numH))
        self.assertEqual(f.Amat.shape, (f.numE, f.numE))
        self.assertGreater(f.DE.nnz, 0)
        self.assertGreater(f.DH.nnz, 0)


if __name__ == "__main__":
    unittest.main()
