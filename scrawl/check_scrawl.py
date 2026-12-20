#!/usr/bin/env python3
"""Compile, round-trip, and verify all VecMatrix SCRAWL (ROSETTA v1.4.0) programs.

Usage:
  ROSETTA=/path/to/rosetta python3 scrawl/check_scrawl.py [--rust path/to/vecmatrix-rs]

Checks:
1. Every .scrawl file in scrawl/programs/ passes `rosetta check` with zero notes/warnings.
2. Compiles each program to scrawl/frames/<name>.syn, decompiles and recompiles it,
   and asserts byte-for-byte identical SYNAPSE frames.
3. Renders multiple test cases into each program's '# @inputs-begin' .. '# @inputs-end'
   block, runs them on the real rosetta 1.4.0 VM, and checks exact parity with Python
   (vecmatrix) and, when --rust is passed, with Rust (vecmatrix-rs).

Author: Michael L. McKnight (ML), ML Innovations Research Lab
Contributor: Korg (AI assistant, Grok Bot)
License: MIT
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(HERE)
PROGRAMS_DIR = os.path.join(HERE, "programs")
FRAMES_DIR = os.path.join(HERE, "frames")

sys.path.insert(0, REPO_ROOT)
from vecmatrix import Matrix, Vector  # noqa: E402


def find_rosetta() -> str:
    env = os.environ.get("ROSETTA")
    if env and os.path.isfile(env):
        return env
    found = shutil.which("rosetta")
    if found:
        return found
    raise FileNotFoundError(
        "rosetta binary not found. Set $ROSETTA or install via: "
        "cargo install --locked --git https://github.com/ZodiacDog/SCRAWL-v1.1 --tag v1.4.0 --bin rosetta"
    )


def render_inputs(source: str, regs: dict[str, int]) -> str:
    lines = [
        f"R9 = state.compare_and_swap({reg}, expected=0, new={val})"
        for reg, val in regs.items()
    ]
    block = "# @inputs-begin\n" + "\n".join(lines) + "\n# @inputs-end"
    new_src, count = re.subn(
        r"# @inputs-begin.*?# @inputs-end", block, source, flags=re.DOTALL
    )
    if count != 1:
        raise RuntimeError("Expected exactly one # @inputs-begin .. # @inputs-end block")
    return new_src


def run_rosetta(rosetta: str, path: str) -> list[int]:
    proc = subprocess.run(
        [rosetta, "run", path],
        capture_output=True,
        text=True,
        check=True,
    )
    m = re.search(r"yielded:\s*\[([^\]]*)\]", proc.stdout)
    if not m:
        raise RuntimeError(f"Could not parse yields from rosetta output:\n{proc.stdout}")
    body = m.group(1).strip()
    if not body:
        return []
    return [int(x.strip()) for x in body.split(",")]


def run_rust_json(rust_bin: str, *args: str):
    proc = subprocess.run(
        [rust_bin, *args, "--format", "json"],
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(proc.stdout)


def decode_signed_pairs(yields: list[int]) -> list[int]:
    assert len(yields) % 2 == 0
    out = []
    for i in range(0, len(yields), 2):
        sign, mag = yields[i], yields[i + 1]
        out.append(-mag if sign == 1 else mag)
    return out


def verify_program_roundtrip(rosetta: str, name: str) -> int:
    src = os.path.join(PROGRAMS_DIR, name)
    frame = os.path.join(FRAMES_DIR, name.replace(".scrawl", ".syn"))

    chk = subprocess.run([rosetta, "check", src], capture_output=True, text=True)
    if chk.returncode != 0 or chk.stderr.strip():
        raise RuntimeError(
            f"rosetta check failed or emitted notes for {name}:\n{chk.stdout}\n{chk.stderr}"
        )

    subprocess.run([rosetta, "compile", src, "-o", frame], check=True, capture_output=True)
    with open(frame, "rb") as f:
        orig_bytes = f.read()

    dec = subprocess.run([rosetta, "decompile", frame], check=True, capture_output=True, text=True)
    with tempfile.TemporaryDirectory() as td:
        dec_path = os.path.join(td, "decompiled.scrawl")
        re_frame = os.path.join(td, "recompiled.syn")
        with open(dec_path, "w", encoding="utf-8") as f:
            f.write(dec.stdout)
        subprocess.run([rosetta, "compile", dec_path, "-o", re_frame], check=True, capture_output=True)
        with open(re_frame, "rb") as f:
            re_bytes = f.read()

    if orig_bytes != re_bytes:
        raise RuntimeError(f"Round-trip SYNAPSE byte mismatch for {name}")
    return len(orig_bytes)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rust", default=None, help="Path to vecmatrix-rs binary for 3-way parity")
    args = parser.parse_args()

    rosetta = find_rosetta()
    os.makedirs(FRAMES_DIR, exist_ok=True)

    program_files = sorted(f for f in os.listdir(PROGRAMS_DIR) if f.endswith(".scrawl"))
    print(f"Found {len(program_files)} SCRAWL programs; checking & round-tripping SYNAPSE frames...")
    for name in program_files:
        nbytes = verify_program_roundtrip(rosetta, name)
        print(f"  [ok] {name:<28} -> {nbytes} byte SYNAPSE frame (round-trip identical)")

    cases_run = 0

    def exec_case(prog: str, regs: dict[str, int]) -> list[int]:
        nonlocal cases_run
        cases_run += 1
        with open(os.path.join(PROGRAMS_DIR, prog), encoding="utf-8") as f:
            src = f.read()
        rendered = render_inputs(src, regs)
        with tempfile.NamedTemporaryFile("w", suffix=".scrawl", delete=False) as tf:
            tf.write(rendered)
            tmp_path = tf.name
        try:
            return run_rosetta(rosetta, tmp_path)
        finally:
            os.unlink(tmp_path)

    # 1. vector_add
    for a, b in [([1, 2, 3], [4, 5, 6]), ([0, 0, 0], [7, 8, 9]), ([15, 25, 35], [5, 10, 15])]:
        got = exec_case("vector_add.scrawl", {f"R{i+1}": a[i] for i in range(3)} | {f"R{i+4}": b[i] for i in range(3)})
        py = [int(round(x.real)) for x in Vector(a).add(Vector(b)).to_list()]
        assert got == py, f"vector_add mismatch: {got} vs {py}"
        if args.rust:
            rs = [int(round(x)) for x in run_rust_json(args.rust, "vector", "add", json.dumps(a), json.dumps(b))["data"]]
            assert got == rs, f"vector_add rust mismatch: {got} vs {rs}"

    # 2. vector_subtract
    for a, b in [([1, 5, 3], [4, 2, 3]), ([10, 0, 7], [3, 8, 7]), ([0, 0, 0], [0, 0, 0])]:
        got = decode_signed_pairs(
            exec_case("vector_subtract.scrawl", {f"R{i+1}": a[i] for i in range(3)} | {f"R{i+4}": b[i] for i in range(3)})
        )
        py = [int(round(x.real)) for x in Vector(a).subtract(Vector(b)).to_list()]
        assert got == py, f"vector_subtract mismatch: {got} vs {py}"
        if args.rust:
            rs = [int(round(x)) for x in run_rust_json(args.rust, "vector", "subtract", json.dumps(a), json.dumps(b))["data"]]
            assert got == rs

    # 3. vector_scale
    for v, s in [([1, 2, 3], 4), ([0, 5, 9], 0), ([7, 8, 9], 10)]:
        got = exec_case("vector_scale.scrawl", {"R1": v[0], "R2": v[1], "R3": v[2], "R4": s})
        py = [int(round(x.real)) for x in Vector(v).scale(s).to_list()]
        assert got == py
        if args.rust:
            rs = [int(round(x)) for x in run_rust_json(args.rust, "vector", "scale", json.dumps(v), str(s))["data"]]
            assert got == rs

    # 4. vector_dot
    for a, b in [([1, 2, 3], [4, 5, 6]), ([1, 0, 0], [0, 1, 0]), ([5, 6, 7], [2, 3, 4])]:
        got = exec_case("vector_dot.scrawl", {f"R{i+1}": a[i] for i in range(3)} | {f"R{i+4}": b[i] for i in range(3)})[0]
        py = int(round(Vector(a).dot(Vector(b)).real))
        assert got == py
        if args.rust:
            rs = int(round(run_rust_json(args.rust, "vector", "dot", json.dumps(a), json.dumps(b))))
            assert got == rs

    # 5. vector_norm_sq
    for v in [[3, 4, 0], [1, 2, 2], [0, 0, 0], [5, 12, 0]]:
        got = exec_case("vector_norm_sq.scrawl", {"R1": v[0], "R2": v[1], "R3": v[2]})[0]
        py = int(round(float(Vector(v).norm()) ** 2))
        assert got == py
        if args.rust:
            rs = int(round(float(run_rust_json(args.rust, "vector", "norm", json.dumps(v))) ** 2))
            assert got == rs

    # 6. vector_cross
    for a, b in [([1, 2, 3], [4, 5, 6]), ([1, 0, 0], [0, 1, 0]), ([2, 3, 4], [5, 6, 7])]:
        got = decode_signed_pairs(
            exec_case("vector_cross.scrawl", {f"R{i+1}": a[i] for i in range(3)} | {f"R{i+4}": b[i] for i in range(3)})
        )
        py = [int(round(x.real)) for x in Vector(a).cross(Vector(b)).to_list()]
        assert got == py
        if args.rust:
            rs = [int(round(x)) for x in run_rust_json(args.rust, "vector", "cross", json.dumps(a), json.dumps(b))["data"]]
            assert got == rs

    # 7. vector_distance_sq
    for a, b in [([1, 2, 3], [4, 6, 3]), ([0, 0, 0], [3, 4, 0]), ([5, 5, 5], [5, 5, 5])]:
        got = exec_case("vector_distance_sq.scrawl", {f"R{i+1}": a[i] for i in range(3)} | {f"R{i+4}": b[i] for i in range(3)})[0]
        py = int(round(float(Vector(a).distance_to(Vector(b))) ** 2))
        assert got == py
        if args.rust:
            rs = int(round(float(run_rust_json(args.rust, "vector", "distance_to", json.dumps(a), json.dumps(b))) ** 2))
            assert got == rs

    # 8. vector_is_orthogonal
    for a, b in [([1, 0, 0], [0, 1, 0]), ([1, 2, 3], [4, 5, 6]), ([0, 5, 0], [3, 0, 7])]:
        got = bool(exec_case("vector_is_orthogonal.scrawl", {f"R{i+1}": a[i] for i in range(3)} | {f"R{i+4}": b[i] for i in range(3)})[0])
        py = bool(Vector(a).is_orthogonal_to(Vector(b)))
        assert got == py
        if args.rust:
            rs = bool(run_rust_json(args.rust, "vector", "is_orthogonal_to", json.dumps(a), json.dumps(b)))
            assert got == rs

    # 9. matrix_trace
    for m in [[[1, 2], [3, 4]], [[10, 0], [0, 20]], [[0, 5], [5, 0]]]:
        got = exec_case("matrix_trace.scrawl", {"R1": m[0][0], "R2": m[0][1], "R3": m[1][0], "R4": m[1][1]})[0]
        py = int(round(Matrix(m).trace().real))
        assert got == py
        if args.rust:
            rs = int(round(run_rust_json(args.rust, "matrix", "trace", json.dumps(m))))
            assert got == rs

    # 10. matrix_det_2x2
    for m in [[[1, 2], [3, 4]], [[5, 2], [1, 3]], [[2, 4], [1, 2]]]:
        got = decode_signed_pairs(
            exec_case("matrix_det_2x2.scrawl", {"R1": m[0][0], "R2": m[0][1], "R3": m[1][0], "R4": m[1][1]})
        )[0]
        py = int(round(Matrix(m).det().real))
        assert got == py
        if args.rust:
            rs = int(round(run_rust_json(args.rust, "matrix", "det", json.dumps(m))))
            assert got == rs

    # 11. matrix_is_square
    for r, c in [(2, 2), (3, 3), (2, 3), (4, 1)]:
        got = bool(exec_case("matrix_is_square.scrawl", {"R1": r, "R2": c})[0])
        py = Matrix.zeros(r, c).is_square()
        assert got == py
        if args.rust:
            rs = bool(run_rust_json(args.rust, "matrix", "is_square", json.dumps([[0] * c for _ in range(r)])))
            assert got == rs

    # 12. matrix_multiply_2x2
    for a, b in [([[1, 2], [3, 4]], [[5, 6], [7, 8]]), ([[2, 0], [0, 3]], [[4, 1], [2, 5]])]:
        got = exec_case(
            "matrix_multiply_2x2.scrawl",
            {"R1": a[0][0], "R2": a[0][1], "R3": a[1][0], "R4": a[1][1],
             "R5": b[0][0], "R6": b[0][1], "R7": b[1][0], "R8": b[1][1]},
        )
        got_mat = [[got[0], got[1]], [got[2], got[3]]]
        py_mat = [[int(round(x.real)) for x in row] for row in Matrix(a).multiply(Matrix(b)).to_list()]
        assert got_mat == py_mat
        if args.rust:
            rs_mat = [[int(round(x)) for x in row] for row in run_rust_json(args.rust, "matrix", "multiply", json.dumps(a), json.dumps(b))["data"]]
            assert got_mat == rs_mat

    # 13. tensor_pipeline (native SCRAWL tensor opcodes)
    cases_run += 1
    tp_yields = run_rosetta(rosetta, os.path.join(PROGRAMS_DIR, "tensor_pipeline.scrawl"))
    assert tp_yields == [1, 1, 1], f"tensor_pipeline failed: {tp_yields}"

    print(f"All {len(program_files)} SCRAWL programs and {cases_run} VM execution test cases passed with exact parity.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
