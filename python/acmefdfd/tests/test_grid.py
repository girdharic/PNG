# Grid tests for acmefdfd Python port.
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

from acmefdfd.fdfd import ACMEFDFD


class TestGrid(unittest.TestCase):
    def test_nonuniform_grid_symmetry_and_clamps(self) -> None:
        f = ACMEFDFD(19, 19, 19, 30e9, 0.01)
        f.create_nonuniform_grid(
            0.01 / 60.0,
            0.01 / 60.0,
            0.01 / 180.0,
            0.01 / 20.0,
            0.01 / 20.0,
            0.01 / 20.0,
            substrate_xsz=5,
            substrate_ysz=5,
            substrate_height=7,
        )

        self.assertTrue(np.allclose(f.dxa, f.dxa[::-1]))
        self.assertTrue(np.allclose(f.dya, f.dya[::-1]))
        self.assertTrue(np.allclose(f.dza, f.dza[::-1]))

        self.assertGreaterEqual(f.dxa.min(), 0.01 / 60.0)
        self.assertLessEqual(f.dxa.max(), 0.01 / 20.0)
        self.assertGreaterEqual(f.dya.min(), 0.01 / 60.0)
        self.assertLessEqual(f.dya.max(), 0.01 / 20.0)
        self.assertGreaterEqual(f.dza.min(), 0.01 / 180.0)
        self.assertLessEqual(f.dza.max(), 0.01 / 20.0)


if __name__ == "__main__":
    unittest.main()
