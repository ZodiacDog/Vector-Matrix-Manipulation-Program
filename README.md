# VecMatrix — Vector & Matrix Manipulation Library

[![Version](https://img.shields.io/badge/version-2.2.0-blue.svg)](https://github.com/ZodiacDog/Vector-Matrix-Manipulation-Program)
[![Python](https://img.shields.io/badge/python-3.8+-green.svg)](https://www.python.org/)
[![Rust](https://img.shields.io/badge/rust-1.70+-orange.svg)](rust/)
[![SCRAWL](https://img.shields.io/badge/SCRAWL-ROSETTA%20v1.4.0-purple.svg)](scrawl/)
[![License](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

A vector and matrix library in **Python** (NumPy/SciPy/SymPy) and **Rust** (zero external dependencies) implementing all 50 unique public operations, plus a **SCRAWL** (ROSETTA v1.4.0) edition implementing the subset supported by the SCRAWL v1.4.0 runtime, with library, CLI, and HTTP interfaces.

## Editions

| Edition | Location | Coverage & Notes |
|---|---|---|
| **Python** | `vecmatrix/` | All 50 unique public operations (14 `Vector` methods, 36 `Matrix` methods, 5 utilities). Numerical mode (NumPy/SciPy, float64 for real inputs with automatic promotion to complex128) and symbolic mode (SymPy), plus CLI and HTTP API server. |
| **Rust** | `rust/` | All 50 unique public operations in pure Rust (zero external dependencies): double-precision complex numerical mode, symbolic expression engine (`SymExpr`), and equivalent `vecmatrix-rs` CLI. Symbolic `pseudoinverse`, `svd`, `lstsq`, `condition_number`, `matrix_log` (matching Python), symbolic `matrix_exp`, symbolic `eigenvectors`, and general symbolic `n ≥ 3` `eigenvalues` return `NotImplementedError`. |
| **SCRAWL** | `scrawl/` | 13 verified ROSETTA v1.4.0 programs and compiled SYNAPSE (`.syn`) frames executing natively on the [SCRAWL-v1.1](https://github.com/ZodiacDog/SCRAWL-v1.1) `rosetta` v1.4.0 VM (3D integer vector ops, 2×2 integer matrix ops, and native `TR` tensor-register pipeline). See [`scrawl/README.md`](scrawl/README.md) for the exact capability matrix and SCRAWL v1.4.0 ISA limits. |

## Features

- **Dual Computation Modes**: Numerical (real and complex) and symbolic computation in Python and Rust.
- **50 Unique Public Operations**: 14 `Vector` methods, 36 `Matrix` methods, and 5 utility functions (5 names — `add`, `subtract`, `to_list`, `to_numerical`, `to_symbolic` — are shared by `Vector` and `Matrix`).
- **Decompositions & Linear Algebra**: LU, QR, Cholesky, SVD, eigenvalues/eigenvectors, direct solve, least squares, Moore-Penrose pseudoinverse, nullspace, column space, row space, condition numbers, Gram-Schmidt, tensor product, matrix power, exponential, and logarithm.
- **Multiple Interfaces**: Python library, Python CLI (`vecmatrix`), HTTP server (`vecmatrix-server`), Rust library and CLI (`vecmatrix-rs`), and SCRAWL programs/CLI (`scrawl/cli.py`).
- **Typed Error Handling**: Explicit `ModeError`, `DimensionError`, and `SingularMatrixError` exceptions.
- **Concurrency Note**: Most operations return new objects without mutating inputs, which works well for read-only concurrent calls; however, index assignment (`__setitem__`) is not locked and the `thread_safe` helper in `vecmatrix/core.py` is not applied automatically.

## Installation

### Python

```bash
pip install -e .
pip install -e ".[dev]"   # includes pytest
```

### Rust

```bash
cd rust
cargo test
cargo build --release
# Binary: rust/target/release/vecmatrix-rs
```

### SCRAWL (ROSETTA v1.4.0)

```bash
cargo install --locked --git https://github.com/ZodiacDog/SCRAWL-v1.1 --tag v1.4.0 --bin rosetta
python3 scrawl/check_scrawl.py --rust rust/target/release/vecmatrix-rs
```

## Quick Start

### Python Library

```python
from vecmatrix import Vector, Matrix
import sympy as sp

v1 = Vector([1, 2, 3])
v2 = Vector([4, 5, 6])
print(v1.dot(v2))          # 32.0
print(v1.cross(v2))        # [-3.  6. -3.]

A = Matrix([[1, 2], [3, 4]])
print(A.det())             # -2.0
print(A.solve(Vector([5, 11])))  # [1. 2.]

a, b, c, d = sp.symbols("a b c d")
M = Matrix([[a, b], [c, d]], symbolic=True)
print(M.det())             # a*d - b*c
```

### Command Line (Python, Rust, and SCRAWL)

```bash
# Python CLI
vecmatrix vector dot '[1,2,3]' '[4,5,6]'
vecmatrix matrix det '[[a,b],[c,d]]' --symbolic

# Rust CLI
./rust/target/release/vecmatrix-rs vector dot '[1,2,3]' '[4,5,6]' --format json
./rust/target/release/vecmatrix-rs matrix det '[[a,b],[c,d]]' --symbolic

# SCRAWL CLI (runs on rosetta v1.4.0 VM)
python3 scrawl/cli.py vector dot '[1,2,3]' '[4,5,6]'
python3 scrawl/cli.py matrix det '[[1,2],[3,4]]'
```

### HTTP API (Python)

```bash
vecmatrix-server --host localhost --port 8000

curl -X POST http://localhost:8000/vector/dot \
  -H "Content-Type: application/json" \
  -d '{"args": [[1,2,3], [4,5,6]]}'
```

## Public Operations (50 Unique Names)

### Vector (14 methods)
`add`, `subtract`, `scale`, `dot`, `norm`, `cross`, `normalize`, `project_onto`, `angle_between`, `distance_to`, `is_orthogonal_to`, `to_symbolic`, `to_numerical`, `to_list`.

### Matrix (36 methods)
- **Factories**: `identity`, `zeros`, `ones`, `random`
- **Arithmetic & transforms**: `add`, `subtract`, `multiply`, `transpose`, `conjugate`, `adjoint`
- **Invariants & properties**: `det`, `trace`, `rank`, `condition_number`, `frobenius_norm`, `is_square`, `is_symmetric`, `is_hermitian`, `is_orthogonal`, `is_positive_definite`
- **Decompositions & solvers**: `inverse`, `pseudoinverse`, `eigenvalues`, `eigenvectors`, `svd`, `qr`, `lu`, `cholesky`, `solve`, `lstsq`
- **Subspaces**: `nullspace`, `columnspace`, `rowspace`
- **Conversions**: `to_symbolic`, `to_numerical`, `to_list`

### Utilities (5 functions)
`tensor_product`, `gram_schmidt`, `matrix_power`, `matrix_exp`, `matrix_log`.

## Testing

```bash
# Python unit tests + cross-language parity tests (Python vs Rust vs SCRAWL)
python -m pytest -v

# Rust unit and integration tests
cd rust && cargo test

# SCRAWL check, SYNAPSE frame round-trip, and VM parity
python3 scrawl/check_scrawl.py --rust rust/target/release/vecmatrix-rs
```

## Repository Structure

```
Vector-Matrix-Manipulation-Program/
├── vecmatrix/                         # Python package
│   ├── __init__.py
│   ├── core.py
│   ├── cli.py
│   └── api_server.py
├── rust/                              # Rust edition (vecmatrix-rs)
│   ├── Cargo.toml
│   ├── src/
│   └── tests/
├── scrawl/                            # SCRAWL edition (ROSETTA v1.4.0)
│   ├── programs/                      # 13 .scrawl source programs
│   ├── frames/                        # 13 compiled .syn SYNAPSE frames
│   ├── check_scrawl.py
│   ├── cli.py
│   └── README.md
├── tests/
│   ├── test_vecmatrix.py              # 65 Python unit tests
│   ├── test_api_server.py             # HTTP API & limit tests
│   └── test_cross_language_parity.py  # Python vs Rust vs SCRAWL parity tests
├── examples.py
├── pyproject.toml
├── README.md
├── QUICKSTART.md
├── PROJECT_SUMMARY.md
├── AUTHORS.md
├── CHANGELOG.md
└── LICENSE
```

## License

MIT License — see [LICENSE](LICENSE).

## Contact

- Email: ml.innovations.research.lab@gmail.com

## Credits

Created by **Michael L. McKnight (ML)**, ML Innovations Research Lab.  
Contributor: **Korg** (AI assistant, Grok Bot). See [AUTHORS.md](AUTHORS.md).
