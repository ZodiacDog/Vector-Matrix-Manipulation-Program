# Changelog

## 2.2.0 (2026-12-20)

- **Pivoted LU decomposition (`P, L, U`)**: `Matrix.lu()` in both Python and Rust now returns `(P, L, U)` satisfying `A = P @ L @ U` (numerical and symbolic), including CLI and HTTP API output.
- **Nullspace & column space fixes**:
  - `Matrix.nullspace()` now uses full SVD (`full_matrices=True`) and conjugates `Vh`, returning the exact `n - rank(A)` nullspace basis for wide (`m < n`), tall, square, complex, and zero matrices.
  - `Matrix.columnspace()` now uses SVD left singular vectors `U[:, :r]` (matching Rust), accurately handling zero and dependent leading columns.
- **Complex matrix predicates**:
  - `Matrix.is_orthogonal()` now checks `A^H A = I` (conjugate transpose) in Python and Rust so complex unitary matrices return `True`.
  - `Matrix.is_positive_definite()` now checks `is_hermitian()` instead of `is_symmetric()` in Python and Rust so complex Hermitian positive-definite matrices return `True`.
- **Real `float64` dtype preservation**: Python `Vector` and `Matrix` preserve `np.float64` for real numerical inputs and promote to `np.complex128` only when inputs or results are genuinely complex.
- **HTTP API server hardening & SymPy cleanup**:
  - Added configurable request body size limit (`VECMATRIX_MAX_BODY_BYTES`, default 1 MB → HTTP 413) and dimension cap (`VECMATRIX_MAX_DIM`, default 256 → HTTP 400) in `vecmatrix/api_server.py`, with tests in `tests/test_api_server.py`.
  - Replaced deprecated SymPy `.is_zero` matrix checks with `.is_zero_matrix` so pytest runs with zero warnings.
- **SCRAWL wording accuracy**: Clarified in `README.md` and `PROJECT_SUMMARY.md` that Python and Rust implement all 50 operations while the SCRAWL v1.4.0 edition implements the subset supported by the SCRAWL v1.4.0 runtime.

## 2.1.0 (2026-12-20)

- **Rust edition (`rust/`)**: Added pure Rust library and `vecmatrix-rs` CLI with zero external dependencies, implementing all 50 unique public operations (numerical complex64 + symbolic expression engine) and 12 unit/integration tests.
- **SCRAWL edition (`scrawl/`)**: Added 13 ROSETTA v1.4.0 programs, compiled round-trip SYNAPSE (`.syn`) frames, `scrawl/check_scrawl.py`, `scrawl/cli.py`, and an honest capability matrix in `scrawl/README.md`.
- **Cross-language parity & CI**: Added `tests/test_cross_language_parity.py` and expanded `.github/workflows/ci.yml` to test Python, Rust, and SCRAWL together.
- **Documentation & metadata cleanup**:
  - Aligned version to `2.1.0` across `pyproject.toml`, `vecmatrix/__init__.py`, `README.md`, `PROJECT_SUMMARY.md`, `QUICKSTART.md`, `rust/Cargo.toml`, and Python modules.
  - Dialed back overstated claims in `README.md`, `PROJECT_SUMMARY.md`, `QUICKSTART.md`, and docstrings.
  - Fixed file path references (`vecmatrix/api_server.py`, `tests/test_vecmatrix.py`).
  - Updated contact info (`ml.innovations.research.lab@gmail.com`), author credit (`Michael L. McKnight (ML), ML Innovations Research Lab`), contributor credit (`Korg (AI assistant, Grok Bot)`), and MIT license copyright holder.

## 2.0.1 (2026-11)

- Packaged the library as `vecmatrix` so `pip install -e .` provides `from vecmatrix import Vector, Matrix` and the `vecmatrix` / `vecmatrix-server` console scripts.
- Documented 14 Vector methods, 36 Matrix methods, and 5 utilities (50 unique public names) instead of "60+ operations."
- Contact and clone URL updated. Added CI, AUTHORS, .gitignore.
