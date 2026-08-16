# acmefdfd Python port

This directory contains a Python port of `acmefdfd/` from this repository.

- Preserves the same FDFD/APF matrix construction flow used by `acmefdfd/main.cpp`
- Replaces MUMPS/MPI with `scipy.sparse.linalg.splu` and computes the Schur complement as `S = D - C A^{-1} B` (with the same sign convention used by the C++ Schur export)
- Writes `Gmat.bin` as raw `complex128` in Fortran (column-major) order for compatibility

## Dependencies

```bash
pip install -r python/acmefdfd/requirements.txt
```

Only `numpy` and `scipy` are required.

## Usage

From repository root:

```bash
PYTHONPATH=python python -m acmefdfd [Gmat_fname] [solve_freq] [max_threads] [lambda_design]
```

Positional arguments follow the same order and defaults as C++ `acmefdfd/main.cpp`:

- `Gmat_fname` default: `Gmat.bin`
- `solve_freq` default: `30e9`
- `max_threads` default: CPU count (log-only in Python port)
- `lambda_design` default: `0.01`

Examples corresponding to original docs:

```bash
PYTHONPATH=python python -m acmefdfd Gmat_sub_01.bin 25.0E9
PYTHONPATH=python python -m acmefdfd Gmat_sub_02.bin 27.5E9
PYTHONPATH=python python -m acmefdfd Gmat_sub_03.bin 30.0E9
PYTHONPATH=python python -m acmefdfd Gmat_sub_04.bin 32.5E9
PYTHONPATH=python python -m acmefdfd Gmat_sub_05.bin 35.0E9
```

## Notes on performance

This port targets numerical algorithm fidelity. For large domains, using SuperLU to explicitly form Schur complements can be slower and more memory-hungry than the original MUMPS partial factorization workflow.
