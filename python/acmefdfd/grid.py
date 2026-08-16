# Grid/index helpers for the Python acmefdfd port.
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

COMPONENT_EX = 0
COMPONENT_EY = 1
COMPONENT_EZ = 2
COMPONENT_HX = 3
COMPONENT_HY = 4
COMPONENT_HZ = 5


def ex_idx(i: int, j: int, k: int, nx: int, ny: int) -> int:
    return i + j * nx + k * nx * (ny - 1)


def ey_idx(i: int, j: int, k: int, nx: int, ny: int, num_ex: int) -> int:
    return num_ex + i + j * (nx - 1) + k * (nx - 1) * ny


def ez_idx(i: int, j: int, k: int, nx: int, ny: int, num_ex: int, num_ey: int) -> int:
    return num_ex + num_ey + i + j * (nx - 1) + k * (nx - 1) * (ny - 1)


def hx_idx(i: int, j: int, k: int, nx: int, ny: int) -> int:
    return i + j * (nx - 1) + k * (nx - 1) * ny


def hy_idx(i: int, j: int, k: int, nx: int, ny: int, num_hx: int) -> int:
    return num_hx + i + j * nx + k * nx * (ny - 1)


def hz_idx(i: int, j: int, k: int, nx: int, ny: int, num_hx: int, num_hy: int) -> int:
    return num_hx + num_hy + i + j * nx + k * nx * ny
