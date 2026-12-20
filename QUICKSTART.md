# VecMatrix Quick Start Guide

Version: 2.2.0  
Created by **Michael L. McKnight (ML)**, ML Innovations Research Lab.  
Contributor: **Korg** (AI assistant, Grok Bot).

## Installation

### Python

```bash
pip install -e ".[dev]"
```

### Rust

```bash
cd rust
cargo test
cargo build --release
```

### SCRAWL (ROSETTA v1.4.0)

```bash
cargo install --locked --git https://github.com/ZodiacDog/SCRAWL-v1.1 --tag v1.4.0 --bin rosetta
python3 scrawl/check_scrawl.py --rust rust/target/release/vecmatrix-rs
```

## Running Tests

```bash
# Python unit tests and cross-language parity tests
python -m pytest -v

# Rust tests
cd rust && cargo test
```

## Quick Examples

### Python Library

```python
from vecmatrix import Vector, Matrix

v1 = Vector([1, 2, 3])
v2 = Vector([4, 5, 6])
print(f"Dot product: {v1.dot(v2)}")

A = Matrix([[1, 2], [3, 4]])
print(f"Determinant: {A.det()}")
print(f"Inverse:\n{A.inverse()}")

b = Vector([5, 11])
print(f"Solution: {A.solve(b)}")
```

### Command Line

```bash
# Python CLI
vecmatrix vector dot '[1,2,3]' '[4,5,6]'
vecmatrix matrix inverse '[[1,2],[3,4]]'
vecmatrix matrix det '[[a,b],[c,d]]' --symbolic
vecmatrix matrix eigenvalues '[[1,2],[2,1]]' --format json

# Rust CLI
./rust/target/release/vecmatrix-rs vector dot '[1,2,3]' '[4,5,6]' --format json
./rust/target/release/vecmatrix-rs matrix det '[[a,b],[c,d]]' --symbolic

# SCRAWL CLI (rosetta v1.4.0 VM)
python3 scrawl/cli.py vector dot '[1,2,3]' '[4,5,6]'
python3 scrawl/cli.py matrix det '[[1,2],[3,4]]'
```

### Starting the API Server

```bash
vecmatrix-server --host localhost --port 8000

curl -X POST http://localhost:8000/vector/dot \
  -H "Content-Type: application/json" \
  -d '{"args": [[1,2,3], [4,5,6]]}'
```

### Running Examples

```bash
python examples.py
```

## File Structure

```
Vector-Matrix-Manipulation-Program/
├── vecmatrix/
│   ├── __init__.py          # Package exports and version
│   ├── core.py              # Vector, Matrix, exceptions, utilities
│   ├── cli.py               # Python CLI (vecmatrix)
│   └── api_server.py        # HTTP API server (vecmatrix-server)
├── rust/                    # Rust library and vecmatrix-rs CLI
├── scrawl/                  # SCRAWL (ROSETTA v1.4.0) programs, .syn frames, CLI
├── tests/
│   ├── test_vecmatrix.py
│   ├── test_api_server.py
│   └── test_cross_language_parity.py
├── examples.py
├── pyproject.toml
├── requirements.txt
├── README.md
├── PROJECT_SUMMARY.md
├── QUICKSTART.md
├── AUTHORS.md
├── CHANGELOG.md
├── Makefile
└── LICENSE
```

## Help & Contact

- Full documentation: `README.md`
- SCRAWL capability matrix: `scrawl/README.md`
- Contact: ml.innovations.research.lab@gmail.com
