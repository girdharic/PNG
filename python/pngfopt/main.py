# PNGF-OPT V1.00 Python port of main.cpp.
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
import os
import sys

import numpy as np

from .acmetime import ACMETime
from .logger import Logger
from .magichat import MagicHat
from .optimizer import PNGFOptimizer

eps0 = 8.8541878188e-12
mu0 = 1.25663706127e-6
c0 = 2.997924579998211e8
eta0 = 3.767303134118051e2

INIT_EMPTY = 0
INIT_RANDOM = 1

NUM_FREQ = 5
FREQS = np.asarray([25.0e9, 27.5e9, 30.0e9, 32.5e9, 35.0e9], dtype=np.float64)


def number_to_string_with_leading_zeros(number: int, width: int) -> str:
    return f"{number:0{width}d}"


def render_tile_map(tile_map: list[int], tilemap_xsz: int, tilemap_ysz: int) -> str:
    lines: list[str] = []
    for j in range(tilemap_ysz):
        chars = []
        for i in range(tilemap_xsz):
            chars.append("x" if tile_map[i + ((tilemap_ysz - 1) - j) * tilemap_xsz] else ".")
        lines.append("".join(chars))
    return "\n".join(lines)


def db20(value: float) -> float:
    return 20.0 * math.log10(max(value, 1e-300))


def compute_metrics(
    optimizer: PNGFOptimizer,
    k0: float,
    dx: float,
    dy: float,
    dz: float,
    fields: np.ndarray,
) -> tuple[complex, float, float]:
    zin = -(fields[0] + optimizer.Vinc) * dx * 0.5 / (2.0 * dy * dz)
    s11 = (zin - 50.0) / (zin + 50.0)
    directivity = (k0 * k0 / (32.0 * math.pi * math.pi * eta0)) * float(
        np.real(
            np.conj(fields[1] + optimizer.LN1inc) * (fields[1] + optimizer.LN1inc)
            + np.conj(fields[2] + optimizer.LN2inc) * (fields[2] + optimizer.LN2inc)
        )
    )
    directivity = 4.0 * math.pi * directivity / float(
        np.real(-(fields[0] + optimizer.Vinc) * dx * 0.5 * (2.0 * dy * dz) * 0.5)
    )
    mag_s11 = abs(s11)
    objective = 200.0 * mag_s11 * mag_s11 + (15.0 - directivity) * (15.0 - directivity)
    return s11, directivity, objective


def main(argv: list[str] | None = None) -> int:
    if argv is None:
        argv = sys.argv

    max_threads = os.cpu_count() or 1
    print(f"Max OMP threads: {max_threads}")

    tilemap_xsz = 21
    tilemap_ysz = 21
    max_flip_cnt = 4
    xobj_cnt = 3
    rng_seed = -514213645
    initial_design = INIT_EMPTY
    lambda_design = 0.01
    dx = lambda_design / 60.0
    dy = lambda_design / 60.0
    dz = lambda_design / 180.0

    smoke_mode = os.environ.get("PNGFOPT_SMALL_SMOKE", "0") == "1"
    if smoke_mode:
        tilemap_xsz = 3
        tilemap_ysz = 3

    k0 = 2.0 * math.pi * FREQS / c0
    mypngf: list[PNGFOptimizer] = []
    tile_map = [0] * (tilemap_xsz * tilemap_ysz)

    run_index = int(argv[1]) if len(argv) > 1 else 0
    hat_entries = int(((tilemap_xsz - 1) * 0.5 + 1) * ((tilemap_ysz - 1) * 0.5 + 1) - 1)
    myhat = MagicHat(rng_seed, run_index, hat_entries)
    mylog = Logger(myhat.rng_seed, tilemap_xsz * tilemap_ysz, 10000, 17)

    if initial_design == INIT_RANDOM:
        for j in range(int((tilemap_ysz - 1) * 0.5 + 1)):
            for i in range(int((tilemap_xsz - 1) * 0.5 + 1)):
                tile_state = myhat.rand_binary()
                tile_map[i + j * tilemap_xsz] = tile_state
                if i < int((tilemap_xsz - 1) * 0.5):
                    tile_map[((tilemap_xsz - 1) - i) + j * tilemap_xsz] = tile_state
                if j < int((tilemap_ysz - 1) * 0.5):
                    tile_map[i + ((tilemap_ysz - 1) - j) * tilemap_xsz] = tile_state
                    if i < int((tilemap_xsz - 1) * 0.5):
                        tile_map[
                            ((tilemap_xsz - 1) - i) + ((tilemap_ysz - 1) - j) * tilemap_xsz
                        ] = tile_state

    tile_mid_x = int((tilemap_xsz - 1) * 0.5)
    tile_mid_y = int((tilemap_ysz - 1) * 0.5)
    tile_map[tile_mid_y * tilemap_xsz + tile_mid_x - 1] = 1
    tile_map[tile_mid_y * tilemap_xsz + tile_mid_x + 1] = 1
    tile_map[tile_mid_y * tilemap_xsz + tile_mid_x] = 0
    tile_map[(tile_mid_y - 1) * tilemap_xsz + tile_mid_x] = 0
    tile_map[(tile_mid_y + 1) * tilemap_xsz + tile_mid_x] = 0

    mytime = ACMETime()
    mytime.tik()
    for i in range(NUM_FREQ):
        fname = f"Gmat_sub_{number_to_string_with_leading_zeros(i + 1, 2)}.bin"
        optimizer = PNGFOptimizer(
            fname,
            tilemap_xsz,
            tilemap_ysz,
            3,
            3,
            xobj_cnt,
            max_flip_cnt,
            dx,
            dy,
            dz,
        )
        optimizer.set_tile_map(tile_map)
        optimizer.set_source_port(tile_mid_x, tile_mid_y, 1, 2)
        optimizer.compute_C_matrix()
        optimizer.C[:, :] = np.linalg.inv(optimizer.C)
        optimizer.compute_PEinc()
        optimizer.compute_R_matrix(1)
        mypngf.append(optimizer)
    print(f"Time elapsed: {mytime.tok()}")

    mag_s11 = np.zeros(NUM_FREQ, dtype=np.float64)
    tmp_f = np.zeros(NUM_FREQ, dtype=np.float64)
    new_d = np.zeros(NUM_FREQ, dtype=np.float64)
    perf = [0.0] * 17

    for ii in range(NUM_FREQ):
        s11, new_d[ii], tmp_f[ii] = compute_metrics(mypngf[ii], float(k0[ii]), dx, dy, dz, mypngf[ii].Eobj)
        mag_s11[ii] = abs(s11)
        print(f"{ii}: S11: {db20(mag_s11[ii])} ({-(mypngf[ii].Eobj[0] + mypngf[ii].Vinc) * dx * 0.5 / (2.0 * dy * dz)}), D: {new_d[ii]}")
        perf[2 + ii * 3 + 0] = float(np.real(s11))
        perf[2 + ii * 3 + 1] = float(np.imag(s11))
        perf[2 + ii * 3 + 2] = float(new_d[ii])

    f_best = float(np.sum(tmp_f))
    perf[0] = f_best
    perf[1] = f_best
    print(f"starting F: {f_best}")
    print(render_tile_map(mypngf[0].tile_map, tilemap_xsz, tilemap_ysz))

    last_tried = -1
    mylog.record_tilemap_init(tile_map)
    mylog.record_flip(-1, -1, perf)

    is_done = False
    flip_count = 0
    mytime.tik()
    while True:
        while True:
            rand_tile = myhat.draw()
            if rand_tile < 0:
                is_done = True
                break
            ty = rand_tile // int((tilemap_xsz - 1) * 0.5 + 1)
            tx = rand_tile - ty * int((tilemap_xsz - 1) * 0.5 + 1)
            if rand_tile == last_tried:
                continue
            if (tx == tile_mid_x and ty == tile_mid_y) or (tx == tile_mid_x - 1 and ty == tile_mid_y):
                continue
            if tx == tile_mid_x:
                num_flip = 2
                tile_flip = [tx + ty * tilemap_xsz, tx + ((tilemap_ysz - 1) - ty) * tilemap_xsz]
            elif ty == tile_mid_y:
                num_flip = 2
                tile_flip = [tx + ty * tilemap_xsz, ((tilemap_xsz - 1) - tx) + ty * tilemap_xsz]
            else:
                num_flip = 4
                tile_flip = [
                    tx + ty * tilemap_xsz,
                    ((tilemap_xsz - 1) - tx) + ty * tilemap_xsz,
                    tx + ((tilemap_ysz - 1) - ty) * tilemap_xsz,
                    ((tilemap_xsz - 1) - tx) + ((tilemap_ysz - 1) - ty) * tilemap_xsz,
                ]
            last_tried = rand_tile
            break
        if is_done:
            break

        for ii in range(NUM_FREQ):
            mypngf[ii].compute_updated_Eobj(tile_flip, num_flip)
            s11, new_d[ii], tmp_f[ii] = compute_metrics(
                mypngf[ii],
                float(k0[ii]),
                dx,
                dy,
                dz,
                mypngf[ii].newEobj,
            )
            perf[2 + ii * 3 + 0] = float(np.real(s11))
            perf[2 + ii * 3 + 1] = float(np.imag(s11))
            perf[2 + ii * 3 + 2] = float(new_d[ii])
            mag_s11[ii] = abs(s11)

        f_value = float(np.sum(tmp_f))
        perf[0] = f_value
        perf[1] = f_best
        mylog.record_flip(tx + ty * tilemap_xsz, f_value < f_best, perf)

        if f_value < f_best:
            print(
                f"{flip_count}: "
                + ",".join(str(db20(value)) for value in mag_s11)
                + " : "
                + ",".join(str(value) for value in new_d)
                + ","
            )
            f_best = f_value
            for ii in range(NUM_FREQ):
                mypngf[ii].update_C_inv()
                mypngf[ii].compute_PEinc()
                mypngf[ii].compute_R_matrix(0)
            myhat.reset()
        flip_count += 1

    print(f"Time elapsed: {mytime.tok()}")
    mylog.record_tilemap_final(mypngf[0].tile_map)
    if len(argv) > 1:
        mylog.save(f"log_{run_index}.txt")
    print(f"Converged after {flip_count} flips!")
    print("Final design:\n")
    print(render_tile_map(mypngf[0].tile_map, tilemap_xsz, tilemap_ysz))
    return 0
