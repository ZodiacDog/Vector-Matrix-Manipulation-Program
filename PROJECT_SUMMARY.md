# VecMatrix v2.2.0 — Project Summary

## Overview

**VecMatrix** is a vector and matrix manipulation library providing all 50 unique public linear algebra operations in **Python** (`vecmatrix/`) and **Rust** (`rust/`), plus a **SCRAWL** (`scrawl/`, ROSETTA v1.4.0) edition implementing the subset natively supported by the SCRAWL v1.4.0 runtime. It includes library, CLI, and HTTP interfaces.

## Editions & Scope

1. **Python (`vecmatrix/`)**
   - Built on NumPy, SciPy, and SymPy.
   - 14 `Vector` methods, 36 `Matrix` methods, and 5 utility functions (50 unique public names).
   - Interfaces: Python package (`vecmatrix`), CLI (`vecmatrix/cli.py`), and HTTP server (`vecmatrix/api_server.py`).
   - Verified by 65 unit tests in `tests/test_vecmatrix.py` and 4 HTTP API/limit tests in `tests/test_api_server.py`.

2. **Rust (`rust/`)**
   - Pure Rust crate (`vecmatrix-rs`) with zero external dependencies.
   - Implements all 50 unique public operations in numerical mode (double-precision complex) plus a symbolic expression engine (`SymExpr`) and equivalent CLI (`vecmatrix-rs`).
   - Honest symbolic limitations: symbolic `pseudoinverse`, `svd`, `lstsq`, `condition_number`, and `matrix_log` return `NotImplementedError` (matching Python); symbolic `matrix_exp`, symbolic `eigenvectors`, and general `n ≥ 3` symbolic `eigenvalues` also return `NotImplementedError`.
   - Verified by 15 Rust unit/integration tests (`cargo test`) and cross-language parity tests against Python.

3. **SCRAWL (`scrawl/`)**
   - 13 ROSETTA v1.4.0 programs in `scrawl/programs/` compiled to byte-identical round-trip SYNAPSE frames in `scrawl/frames/`.
   - Executes natively on the SCRAWL v1.4.0 VM (`rosetta`), covering 3D non-negative integer vector arithmetic/geometry, 2×2 non-negative integer matrix operations, and a native tensor-register (`TR`) pipeline.
   - Operations outside SCRAWL v1.4.0's ISA (floating-point decompositions, complex arithmetic, symbolic algebra) are documented in `scrawl/README.md` and fail explicitly in `scrawl/cli.py` rather than falling back to Python.

## Repository Layout

```
├── vecmatrix/
│   ├── __init__.py
│   ├── core.py
│   ├── cli.py
│   └── api_server.py
├── rust/
│   ├── Cargo.toml
│   ├── src/
│   └── tests/
├── scrawl/
│   ├── programs/
│   ├── frames/
│   ├── check_scrawl.py
│   ├── cli.py
│   └── README.md
├── tests/
│   ├── test_vecmatrix.py
│   └── test_cross_language_parity.py
└── examples.py
```

## Verification & CI

GitHub Actions (`.github/workflows/ci.yml`) runs:
- Python unit tests across Python 3.10–3.13
- Rust `cargo test` and release build
- SCRAWL `rosetta v1.4.0` check, SYNAPSE frame round-trip verification, and 3-way Python/Rust/SCRAWL parity tests

---

**Version**: 2.2.0  
**Author**: Michael L. McKnight (ML), ML Innovations Research Lab  
**Contributor**: Korg (AI assistant, Grok Bot)  
**Contact**: ml.innovations.research.lab@gmail.com  
**License**: MIT
