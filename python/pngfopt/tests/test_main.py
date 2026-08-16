# Main-module smoke tests for pngf-opt Python port.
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

import contextlib
import io
import os
import tempfile
import unittest
from pathlib import Path

import numpy as np

from pngfopt.main import main


def write_smoke_matrix(path: Path, seed: int) -> None:
    rng = np.random.default_rng(seed)
    yee_sz = 180
    num_eobj = 3
    ext = yee_sz + num_eobj - 1
    matrix = np.eye(ext, dtype=np.complex128) * (1.2 + 0.1j)
    matrix[:yee_sz, :yee_sz] += 0.002 * (
        rng.standard_normal((yee_sz, yee_sz)) + 1j * rng.standard_normal((yee_sz, yee_sz))
    )
    matrix[yee_sz:, :yee_sz] = 0.005 * (
        rng.standard_normal((num_eobj - 1, yee_sz)) + 1j * rng.standard_normal((num_eobj - 1, yee_sz))
    )
    matrix.ravel(order="F").tofile(path)


class TestMainSmoke(unittest.TestCase):
    def test_small_smoke_mode_runs_and_writes_log(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            for idx in range(5):
                write_smoke_matrix(tmp / f"Gmat_sub_{idx + 1:02d}.bin", idx)

            old_cwd = os.getcwd()
            old_smoke = os.environ.get("PNGFOPT_SMALL_SMOKE")
            os.environ["PNGFOPT_SMALL_SMOKE"] = "1"
            stream = io.StringIO()
            try:
                os.chdir(tmp)
                with contextlib.redirect_stdout(stream):
                    rc = main(["pngfopt", "2"])
            finally:
                os.chdir(old_cwd)
                if old_smoke is None:
                    os.environ.pop("PNGFOPT_SMALL_SMOKE", None)
                else:
                    os.environ["PNGFOPT_SMALL_SMOKE"] = old_smoke

            output = stream.getvalue()
            self.assertEqual(rc, 0)
            self.assertIn("Final design:", output)
            self.assertTrue((tmp / "log_2.txt").exists())


if __name__ == "__main__":
    unittest.main()
