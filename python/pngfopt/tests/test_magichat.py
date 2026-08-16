# MagicHat tests for pngf-opt Python port.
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

from pngfopt.magichat import MagicHat


class TestMagicHat(unittest.TestCase):
    def test_draws_without_replacement_and_reset_restores_pool(self) -> None:
        hat = MagicHat(1234, 0, 5)
        draws = [hat.draw() for _ in range(5)]
        self.assertEqual(sorted(draws), [0, 1, 2, 3, 4])
        self.assertEqual(hat.draw(), -1)
        self.assertEqual(hat.reset(), 5)
        draws_after_reset = [hat.draw() for _ in range(5)]
        self.assertEqual(sorted(draws_after_reset), [0, 1, 2, 3, 4])


if __name__ == "__main__":
    unittest.main()
