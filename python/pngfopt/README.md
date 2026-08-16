# pngf-opt Python port

This directory contains a Python port of `pngf-opt/` from this repository.

- Preserves the same PNGF/direct-binary-search optimization flow used by `pngf-opt/main.cpp`
- Reads the same `Gmat_sub_XX.bin` raw `complex128` matrices written in Fortran (column-major) order
- Uses `numpy.linalg` for the dense inverse and Woodbury rank updates performed by the optimizer

## Dependencies

```bash
pip install -r python/pngfopt/requirements.txt
```

Only `numpy` is required.

## Usage

From repository root:

```bash
PYTHONPATH=python python -m pngfopt
```

Optional positional arguments follow the C++ executable behavior:

- `run_index` default: `0`

When `run_index` is provided, the optimizer writes `log_<run_index>.txt` in the working directory.

## Smoke mode

For a tiny end-to-end run intended for tests, set:

```bash
PNGFOPT_SMALL_SMOKE=1
```

Smoke mode expects reduced-size `Gmat_sub_01.bin` through `Gmat_sub_05.bin` files in the working directory.
