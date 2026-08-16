# Helper class to accurately time operations.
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

import time


class ACMETime:
    def __init__(self) -> None:
        self._start = 0.0

    def tik(self) -> None:
        self._start = time.perf_counter()

    def tok(self) -> float:
        return time.perf_counter() - self._start
