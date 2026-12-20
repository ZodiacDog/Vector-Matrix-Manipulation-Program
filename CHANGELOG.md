# Changelog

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
