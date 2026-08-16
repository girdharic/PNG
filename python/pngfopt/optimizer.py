# Python port of pngfopt.hpp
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

from pathlib import Path

import numpy as np


class PNGFOptimizer:
    def __init__(
        self,
        filename: str | None = None,
        num_tiles_x: int | None = None,
        num_tiles_y: int | None = None,
        num_cells_per_tile_x: int | None = None,
        num_cells_per_tile_y: int | None = None,
        num_eobj: int | None = None,
        max_flips: int | None = None,
        dx: float | None = None,
        dy: float | None = None,
        dz: float | None = None,
    ) -> None:
        if filename is not None:
            assert None not in (
                num_tiles_x,
                num_tiles_y,
                num_cells_per_tile_x,
                num_cells_per_tile_y,
                num_eobj,
                max_flips,
                dx,
                dy,
                dz,
            )
            self.init(
                filename,
                int(num_tiles_x),
                int(num_tiles_y),
                int(num_cells_per_tile_x),
                int(num_cells_per_tile_y),
                int(num_eobj),
                int(max_flips),
                float(dx),
                float(dy),
                float(dz),
            )

    def init(
        self,
        filename: str,
        num_tiles_x: int,
        num_tiles_y: int,
        num_cells_per_tile_x: int,
        num_cells_per_tile_y: int,
        num_eobj: int,
        max_flips: int,
        dx: float,
        dy: float,
        dz: float,
    ) -> None:
        self.dx = dx
        self.dy = dy
        self.dz = dz
        self.num_eobj = num_eobj
        self.max_flips = max_flips
        self.map_xsz = num_tiles_x
        self.map_ysz = num_tiles_y
        self.map_sz = self.map_xsz * self.map_ysz
        self.max_flip_sz = (3 * 4) * 2 * max_flips
        self.tiles_yee_x = num_cells_per_tile_x
        self.tiles_yee_y = num_cells_per_tile_y
        self.yee_x_xsz = self.map_xsz * self.tiles_yee_x
        self.yee_x_ysz = self.map_ysz * self.tiles_yee_y + 1
        self.yee_y_xsz = self.map_xsz * self.tiles_yee_x + 1
        self.yee_y_ysz = self.map_ysz * self.tiles_yee_y
        self.yee_x_sz = self.yee_x_xsz * self.yee_x_ysz
        self.yee_y_sz = self.yee_y_xsz * self.yee_y_ysz
        self.yee_sz = self.yee_x_sz + self.yee_y_sz
        self.tile_map = [0] * self.map_sz
        self.yee_grid = np.zeros(self.yee_sz, dtype=np.int8)
        self.diff_P = np.zeros(self.yee_sz, dtype=np.int8)
        self.P_indices = np.zeros(self.yee_sz, dtype=np.int32)
        self.G = np.zeros((self.yee_sz, self.yee_sz), dtype=np.complex128)
        self.C = np.zeros((self.yee_sz, self.yee_sz), dtype=np.complex128)
        self.Gobj = np.zeros((self.num_eobj, self.yee_sz), dtype=np.complex128)
        self.R = np.zeros((self.num_eobj, self.yee_sz), dtype=np.complex128)
        self.Einc = np.zeros(self.yee_sz, dtype=np.complex128)
        self.PEinc = np.zeros(self.yee_sz, dtype=np.complex128)
        self.S = np.zeros(self.yee_sz, dtype=np.complex128)
        self.Snew = np.zeros(self.yee_sz, dtype=np.complex128)
        self.Eobj = np.zeros(self.num_eobj, dtype=np.complex128)
        self.newEobj = np.zeros(self.num_eobj, dtype=np.complex128)
        self.port_indices: list[int] = []
        self.port_width = self.tiles_yee_x
        self.port_height = 2
        self.Vinc = 0.0 + 0.0j
        self.LN1inc = 0.0 + 0.0j
        self.LN2inc = 0.0 + 0.0j
        self.last_flipped = np.zeros(self.max_flips, dtype=np.int32)
        self.num_flipped_tiles = 0
        self.num_yee_flipped = 0
        self._load_matrix(filename)

    def _load_matrix(self, filename: str) -> None:
        path = Path(filename)
        if not path.exists():
            raise FileNotFoundError(f"Error file {filename} not found!")
        data = np.fromfile(path, dtype=np.complex128)
        expected_orig = self.yee_sz * self.yee_sz
        expected_ext = (self.yee_sz + self.num_eobj - 1) * (self.yee_sz + self.num_eobj - 1)
        if data.size == expected_ext:
            ext = self.yee_sz + self.num_eobj - 1
            matrix = data.reshape((ext, ext), order="F")
            self.G[:, :] = matrix[: self.yee_sz, : self.yee_sz]
            self.Gobj[1:, :] = matrix[self.yee_sz :, : self.yee_sz]
            return
        if data.size == expected_orig:
            self.G[:, :] = data.reshape((self.yee_sz, self.yee_sz), order="F")
            return
        raise ValueError(
            f"Unexpected matrix size in {filename}: got {data.size} complex128 values, "
            f"expected {expected_orig} or {expected_ext}"
        )

    def compute_C_matrix(self) -> None:
        self.C[:, :] = 0.0
        active = self.yee_grid.astype(bool)
        self.C[active, :] = self.G[active, :]
        inactive = ~active
        self.C[inactive, inactive] = 1.0

    def compute_R_matrix(self, compute_Eobj: int) -> None:
        self.R[:, :] = self.Gobj @ self.C
        self.S[:] = self.C @ self.PEinc
        if compute_Eobj:
            self.Eobj[:] = self.R @ self.PEinc
            self.newEobj[:] = self.Eobj
        else:
            self.Eobj[:] = self.newEobj

    def update_C_inv(self) -> None:
        indices = self.P_indices[: self.num_yee_flipped]
        signs = self.diff_P[indices].astype(np.complex128)
        ucols = self.C[:, indices] * signs[np.newaxis, :]
        v = self.G[indices, :].copy()
        v[np.arange(self.num_yee_flipped), indices] -= 1.0
        middle = np.eye(self.num_yee_flipped, dtype=np.complex128) + v @ ucols
        vcinv = v @ self.C
        self.C[:, :] = self.C - ucols @ np.linalg.solve(middle, vcinv)
        for i in range(self.num_flipped_tiles):
            self.tile_map[int(self.last_flipped[i])] ^= 1
        self.yee_grid[:] = self.yee_grid + self.diff_P

    def compute_updated_Eobj(self, tile_idx: list[int] | np.ndarray, num_tiles_to_flip: int) -> complex:
        if num_tiles_to_flip > self.max_flips:
            raise ValueError(
                f"num_tiles_to_flip={num_tiles_to_flip} exceeds configured max_flips={self.max_flips}"
            )
        self.num_flipped_tiles = num_tiles_to_flip
        for i in range(self.num_flipped_tiles):
            index = int(tile_idx[i])
            self.last_flipped[i] = index
            self.tile_map[index] ^= 1
        new_p = self.compute_P_matrix(self.tile_map)
        for i in range(self.num_flipped_tiles):
            self.tile_map[int(tile_idx[i])] ^= 1
        self.diff_P[:] = new_p - self.yee_grid
        indices = np.flatnonzero(self.diff_P)
        self.num_yee_flipped = int(indices.size)
        self.P_indices[: self.num_yee_flipped] = indices
        signs = self.diff_P[indices].astype(np.complex128)
        v = self.G[indices, :].copy()
        v[np.arange(self.num_yee_flipped), indices] -= 1.0
        ccols = self.C[:, indices] * signs[np.newaxis, :]
        middle = np.eye(self.num_yee_flipped, dtype=np.complex128) + v @ ccols
        self.Snew[:] = self.S - self.C[:, indices] @ (
            self.Einc[indices] * self.diff_P[indices].astype(np.complex128)
        )
        vsnew = np.linalg.solve(middle, v @ self.Snew)
        ru = self.R[:, indices].T * signs[:, np.newaxis]
        self.newEobj[:] = self.Gobj @ self.Snew - ru.T @ vsnew
        return complex(self.newEobj[0])

    def compute_PEinc(self) -> None:
        self.PEinc[:] = np.where(self.yee_grid != 0, -self.Einc, 0.0 + 0.0j)

    def set_source_port(
        self, port_tile_x: int, port_tile_y: int, port_y_offset: int, port_y_size: int
    ) -> None:
        if port_y_offset + port_y_size > self.tiles_yee_y:
            raise ValueError("set_source_port: invalid port y position and height parameters.")
        self.port_height = port_y_size
        self.Gobj[0, :] = 0.0
        self.Einc[:] = 0.0
        self.LN1inc = 0.0 + 0.0j
        self.LN2inc = 0.0 + 0.0j
        self.port_indices = []
        for jj in range(self.port_height):
            for ii in range(self.port_width):
                base_x = (
                    (port_tile_x * self.tiles_yee_x + ii)
                    + (port_tile_y * self.tiles_yee_y + jj + port_y_offset) * self.yee_x_xsz
                )
                self.port_indices.append(base_x)
                self.Gobj[0, :] += self.G[base_x, :]
                self.Einc[:] += self.G[:, base_x]
                if self.Gobj.shape[0] > 1:
                    self.LN1inc += self.Gobj[1, base_x]
                    self.LN2inc += self.Gobj[2, base_x]
        self.Vinc = 0.0 + 0.0j
        for jj in range(self.port_height):
            for ii in range(self.port_width):
                base_x = (
                    (port_tile_x * self.tiles_yee_x + ii)
                    + (port_tile_y * self.tiles_yee_y + jj + port_y_offset) * self.yee_x_xsz
                )
                self.Vinc += self.Einc[base_x]

    def compute_P_matrix(self, input_map: list[int]) -> np.ndarray:
        output = np.zeros(self.yee_sz, dtype=np.int8)
        for index, is_set in enumerate(input_map):
            if not is_set:
                continue
            ty = index // self.map_xsz
            tx = index - ty * self.map_xsz
            base_x = tx * self.tiles_yee_x + ty * self.tiles_yee_y * self.yee_x_xsz
            base_y = self.yee_x_sz + tx * self.tiles_yee_x + ty * self.tiles_yee_y * self.yee_y_xsz
            for jj in range(self.tiles_yee_y + 1):
                row_base = base_x + jj * self.yee_x_xsz
                output[row_base : row_base + self.tiles_yee_x] = 1
            for jj in range(self.tiles_yee_y):
                row_base = base_y + jj * self.yee_y_xsz
                output[row_base : row_base + self.tiles_yee_x + 1] = 1
        return output

    def set_tile_map(self, input_map: list[int]) -> None:
        self.tile_map[:] = list(input_map)
        self.yee_grid[:] = self.compute_P_matrix(self.tile_map)
