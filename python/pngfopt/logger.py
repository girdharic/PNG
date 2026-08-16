# Logger helper class.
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


class Logger:
    def __init__(self, seed: int, tilemap_sz: int, max_flips: int, num_metrics: int) -> None:
        self.rng_seed = seed
        self.tilemap_size = tilemap_sz
        self.num_perf_metrics = num_metrics
        self.total_flips = max_flips
        self.flip_history = [0] * max_flips
        self.flip_decision = [0] * max_flips
        self.perf = [[0.0] * num_metrics for _ in range(max_flips)]
        self.tilemap_start = [0] * tilemap_sz
        self.tilemap_end = [0] * tilemap_sz
        self.num_flips = 0

    def record_tilemap_init(self, tile_map: list[int]) -> None:
        self.tilemap_start[:] = tile_map

    def record_tilemap_final(self, tile_map: list[int]) -> None:
        self.tilemap_end[:] = tile_map

    def record_flip(self, flip_index: int, flip_dec: int | bool, flip_perf: list[float]) -> None:
        if self.num_flips >= self.total_flips:
            return
        self.flip_history[self.num_flips] = flip_index
        self.flip_decision[self.num_flips] = int(flip_dec)
        self.perf[self.num_flips] = list(flip_perf)
        self.num_flips += 1

    def save(self, fname: str) -> None:
        output = Path(fname)
        with output.open("w", encoding="utf-8") as handle:
            handle.write(f"{self.rng_seed} {self.num_flips}\n")
            handle.write("".join("x" if value else "." for value in self.tilemap_start))
            handle.write("\n")
            for i in range(self.num_flips):
                metrics = " ".join(str(value) for value in self.perf[i])
                handle.write(
                    f"{i} {self.flip_history[i]} {self.flip_decision[i]} {metrics}\n"
                )
            handle.write("".join("x" if value else "." for value in self.tilemap_end))
            handle.write("\n")
