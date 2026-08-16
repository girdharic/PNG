# Magic Hat random number drawing class.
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

import secrets

import numpy as np


class MagicHat:
    def __init__(self, seed: int, run_index: int, num_entries: int) -> None:
        if seed == 0:
            rng_seed = secrets.randbits(32)
            trnd = 0
            for _ in range(run_index + 1):
                trnd += secrets.randbits(32)
            self.rng_seed = rng_seed ^ ((trnd * 0xC0DECAFE) & 0xFFFFFFFF) ^ (
                (run_index * 0x12345678) & 0xFFFFFFFF
            )
        else:
            self.rng_seed = seed
        print(f"RNG seed: {self.rng_seed}")
        seed_value = self.rng_seed & 0xFFFFFFFF
        self.gen = np.random.Generator(np.random.MT19937(seed_value))
        self.total_entries = num_entries
        self.num_left = num_entries
        self.entry_idx = list(range(num_entries))

    def rand_binary(self) -> int:
        return int(self.gen.integers(0, 2))

    def draw(self) -> int:
        if self.num_left <= 0:
            return -1
        idx = int(self.gen.integers(0, self.num_left))
        value = self.entry_idx[idx]
        self.entry_idx[idx] = self.entry_idx[self.num_left - 1]
        self.num_left -= 1
        return value

    def reset(self) -> int:
        self.entry_idx = list(range(self.total_entries))
        self.num_left = self.total_entries
        return self.num_left
