# Optimizer tests for pngf-opt Python port.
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

import tempfile
import unittest
from pathlib import Path

import numpy as np

from pngfopt.optimizer import PNGFOptimizer


def write_test_matrix(path: Path, yee_sz: int, num_eobj: int, seed: int) -> None:
    rng = np.random.default_rng(seed)
    ext = yee_sz + num_eobj - 1
    matrix = np.eye(ext, dtype=np.complex128) * (1.3 + 0.2j)
    matrix[:yee_sz, :yee_sz] += 0.01 * (
        rng.standard_normal((yee_sz, yee_sz)) + 1j * rng.standard_normal((yee_sz, yee_sz))
    )
    matrix[yee_sz:, :yee_sz] = 0.02 * (
        rng.standard_normal((num_eobj - 1, yee_sz)) + 1j * rng.standard_normal((num_eobj - 1, yee_sz))
    )
    matrix.ravel(order="F").tofile(path)


class TestPNGFOptimizer(unittest.TestCase):
    def setUp(self) -> None:
        self.tempdir = tempfile.TemporaryDirectory()
        self.matrix_path = Path(self.tempdir.name) / "Gmat.bin"
        write_test_matrix(self.matrix_path, yee_sz=24, num_eobj=3, seed=7)

    def tearDown(self) -> None:
        self.tempdir.cleanup()

    def _build_optimizer(self) -> PNGFOptimizer:
        opt = PNGFOptimizer(str(self.matrix_path), 1, 1, 3, 3, 3, 4, 1.0, 1.0, 1.0)
        opt.set_source_port(0, 0, 1, 2)
        return opt

    def test_compute_p_matrix_marks_x_and_y_yee_cells(self) -> None:
        opt = self._build_optimizer()
        p = opt.compute_P_matrix([1])
        self.assertEqual(int(p.sum()), 24)
        self.assertTrue(np.all(p[:12] == 1))
        self.assertTrue(np.all(p[12:] == 1))

    def test_woodbury_update_matches_full_recompute(self) -> None:
        opt = self._build_optimizer()
        opt.set_tile_map([0])
        opt.compute_C_matrix()
        opt.C[:, :] = np.linalg.inv(opt.C)
        opt.compute_PEinc()
        opt.compute_R_matrix(1)

        full = self._build_optimizer()
        full.set_tile_map([1])
        full.compute_C_matrix()
        full.C[:, :] = np.linalg.inv(full.C)
        full.compute_PEinc()
        full.compute_R_matrix(1)

        opt.compute_updated_Eobj([0], 1)
        self.assertTrue(np.allclose(opt.newEobj, full.Eobj))

        opt.update_C_inv()
        opt.compute_PEinc()
        opt.compute_R_matrix(0)
        self.assertEqual(opt.tile_map, [1])
        self.assertTrue(np.allclose(opt.C, full.C))
        self.assertTrue(np.allclose(opt.Eobj, full.Eobj))


if __name__ == "__main__":
    unittest.main()
