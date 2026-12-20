# VecMatrix — SCRAWL Edition (ROSETTA v1.4.0)

Created by **Michael L. McKnight (ML)**, ML Innovations Research Lab.  
Contributor: **Korg** (AI assistant, Grok Bot).  
Contact: ml.innovations.research.lab@gmail.com  
License: MIT

This directory contains the real, executable **SCRAWL (ROSETTA v1.4.0)** edition of VecMatrix. Every `.scrawl` program compiles cleanly with `rosetta check` (zero notes or warnings), compiles to a binary SYNAPSE frame in `scrawl/frames/*.syn` that round-trips byte-for-byte through `rosetta decompile` and `rosetta compile`, and executes on the real SCRAWL v1.4.0 VM from [SCRAWL-v1.1](https://github.com/ZodiacDog/SCRAWL-v1.1).

## Running the SCRAWL Edition

Install `rosetta` v1.4.0:

```bash
cargo install --locked --git https://github.com/ZodiacDog/SCRAWL-v1.1 --tag v1.4.0 --bin rosetta
```

Run any program directly on the SCRAWL VM:

```bash
rosetta run scrawl/programs/vector_dot.scrawl
rosetta run scrawl/programs/matrix_det_2x2.scrawl
rosetta run scrawl/programs/matrix_multiply_2x2.scrawl
rosetta run scrawl/programs/tensor_pipeline.scrawl
```

Use the SCRAWL CLI wrapper (invokes `rosetta run` directly; never falls back to Python):

```bash
python3 scrawl/cli.py vector dot '[1,2,3]' '[4,5,6]'
python3 scrawl/cli.py matrix det '[[1,2],[3,4]]'
python3 scrawl/cli.py matrix multiply '[[1,2],[3,4]]' '[[5,6],[7,8]]' --format json
```

Run the full checker (check + SYNAPSE round-trip + 3-way parity with Python and Rust):

```bash
python3 scrawl/check_scrawl.py --rust rust/target/release/vecmatrix-rs
```

## Programs Shipped (13 Verified SYNAPSE Frames)

| Program | Operation | Domain / Representation | Sample Yield |
|---|---|---|---|
| `vector_add.scrawl` | `Vector.add` | 3D non-negative integers, sum ≤ 1000 | `[5, 7, 9]` |
| `vector_subtract.scrawl` | `Vector.subtract` | 3D non-negative integers; yields `[sign, |diff|]` pairs | `[1, 3, 0, 3, 0, 0]` (`[-3, 3, 0]`) |
| `vector_scale.scrawl` | `Vector.scale` | 3D non-negative integers, product ≤ 1000 | `[4, 8, 12]` |
| `vector_dot.scrawl` | `Vector.dot` | 3D non-negative integers, dot ≤ 1000 | `[32]` |
| `vector_norm_sq.scrawl` | `Vector.norm` (squared) | 3D non-negative integers, `||v||^2` ≤ 1000 | `[25]` (`norm = 5`) |
| `vector_cross.scrawl` | `Vector.cross` | 3D non-negative integers; yields `[sign, |val|]` pairs | `[1, 3, 0, 6, 1, 3]` (`[-3, 6, -3]`) |
| `vector_distance_sq.scrawl` | `Vector.distance_to` (squared) | 3D non-negative integers, `||a-b||^2` ≤ 1000 | `[25]` (`dist = 5`) |
| `vector_is_orthogonal.scrawl` | `Vector.is_orthogonal_to` | 3D non-negative integers; yields `[1]` or `[0]` | `[1]` |
| `matrix_trace.scrawl` | `Matrix.trace` | 2×2 non-negative integers, trace ≤ 1000 | `[5]` |
| `matrix_det_2x2.scrawl` | `Matrix.det` | 2×2 non-negative integers; yields `[sign, |det|]` | `[1, 2]` (`-2`) |
| `matrix_is_square.scrawl` | `Matrix.is_square` | Arbitrary non-negative `(rows, cols)`; yields `[1]`/`[0]` | `[1]` |
| `matrix_multiply_2x2.scrawl` | `Matrix.multiply` | 2×2 non-negative integers, entries ≤ 1000 | `[19, 22, 43, 50]` |
| `tensor_pipeline.scrawl` | Native Tensor ISA | `T_FILL`, `T_COMPOSE(DOT/HADAMARD)`, `T_NORM(L2)`, `T_REDUCE(SUM)`, `T_COPY`, `T_COMPARE` | `[1, 1, 1]` |

## Honest Capability Matrix vs. Python & Rust (SCRAWL v1.4.0 Limitations)

SCRAWL v1.4.0's VM provides:
- 256 unsigned 64-bit integer general registers (`R0`–`R255`) with `state.compare_and_swap`, `state.load`, `state.store`, `if`, `loop` (decrement-and-branch), `call`, `return`, `yield`, and `halt`. It does **not** have general-register add, subtract, multiply, divide, floating-point, or trigonometric opcodes.
- 64 tensor registers (`TR0`–`TR63`) with 8 implemented VM opcodes (`T_FILL`, `T_NORM`, `T_COPY`, `T_RESHAPE`, `T_COMPOSE` in `DOT`/`HADAMARD` modes, `T_COMPARE`, `T_CONVERT`, `T_REDUCE`), while `T_DECOMPOSE`, `T_SLICE`, `T_TRANSFORM`, and `T_EINSUM` still trap as unimplemented in SCRAWL v1.4.0.

Because we do not ship stubbed or fake implementations, the remaining VecMatrix operations are **not implemented** in the SCRAWL v1.4.0 edition until SCRAWL adds floating-point/element-indexing/decomposition opcodes:

- **Not supported in SCRAWL v1.4.0**:
  - Floating-point division, square roots, and trigonometry on general registers (`normalize`, `project_onto`, `angle_between`, `gram_schmidt`, exact float `norm`/`distance_to` without host `sqrt`).
  - General `n×n` / rectangular decompositions and solvers (`inverse`, `pseudoinverse`, `lu`, `qr`, `cholesky`, `svd`, `eigenvalues`, `eigenvectors`, `solve`, `lstsq`, `rank`, `nullspace`, `columnspace`, `rowspace`, `condition_number`, `frobenius_norm`).
  - Matrix functions (`matrix_power`, `matrix_exp`, `matrix_log`) and `tensor_product`.
  - Matrix predicates beyond `is_square` (`is_symmetric`, `is_hermitian`, `is_orthogonal`, `is_positive_definite`), matrix factories (`identity`, `zeros`, `ones`, `random`), `add`/`subtract`/`transpose`/`conjugate`/`adjoint` on arbitrary shapes.
  - Complex numbers and symbolic algebra (`to_symbolic`, `to_numerical`, `to_list`).

For full coverage of all 50 operations (numerical real/complex and symbolic), use the **Python** (`vecmatrix/`) or **Rust** (`rust/`) editions.
