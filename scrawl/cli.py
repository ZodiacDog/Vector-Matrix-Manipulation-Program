#!/usr/bin/env python3
"""VecMatrix SCRAWL CLI — executes VecMatrix operations on the real SCRAWL (ROSETTA v1.4.0) VM.

Usage:
  python3 scrawl/cli.py vector dot '[1,2,3]' '[4,5,6]' [--format json]
  python3 scrawl/cli.py matrix det '[[1,2],[3,4]]' [--format json]
  python3 scrawl/cli.py tensor pipeline

Operations not supported by SCRAWL v1.4.0's ISA fail explicitly with an explanation
rather than falling back to Python.

Author: Michael L. McKnight (ML), ML Innovations Research Lab
Contributor: Korg (AI assistant, Grok Bot)
License: MIT
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from check_scrawl import decode_signed_pairs, find_rosetta, render_inputs, run_rosetta  # noqa: E402

PROGRAMS_DIR = os.path.join(HERE, "programs")


def _require_nonneg_int_vec3(v, name: str) -> list[int]:
    if not isinstance(v, list) or len(v) != 3 or not all(isinstance(x, int) and x >= 0 for x in v):
        raise ValueError(f"SCRAWL v1.4.0 {name} requires a 3-element non-negative integer vector")
    return v


def _require_nonneg_int_mat2(m, name: str) -> list[list[int]]:
    if (
        not isinstance(m, list)
        or len(m) != 2
        or any(not isinstance(r, list) or len(r) != 2 or not all(isinstance(x, int) and x >= 0 for x in r) for r in m)
    ):
        raise ValueError(f"SCRAWL v1.4.0 {name} requires a 2x2 non-negative integer matrix")
    return m


def _exec_program(rosetta: str, prog: str, regs: dict[str, int] | None = None) -> list[int]:
    src_path = os.path.join(PROGRAMS_DIR, prog)
    if regs is None:
        return run_rosetta(rosetta, src_path)
    with open(src_path, encoding="utf-8") as f:
        rendered = render_inputs(f.read(), regs)
    with tempfile.NamedTemporaryFile("w", suffix=".scrawl", delete=False) as tf:
        tf.write(rendered)
        tmp = tf.name
    try:
        return run_rosetta(rosetta, tmp)
    finally:
        os.unlink(tmp)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="VecMatrix SCRAWL (ROSETTA v1.4.0) CLI")
    parser.add_argument("type", choices=["vector", "matrix", "tensor"])
    parser.add_argument("operation")
    parser.add_argument("args", nargs="*")
    parser.add_argument("--format", "-f", choices=["pretty", "json"], default="pretty")
    parsed = parser.parse_args(argv)

    rosetta = find_rosetta()
    jargs = [json.loads(a) for a in parsed.args]

    kind, op = parsed.type, parsed.operation
    result = None

    if kind == "vector":
        if op == "add":
            a = _require_nonneg_int_vec3(jargs[0], "vector add")
            b = _require_nonneg_int_vec3(jargs[1], "vector add")
            result = _exec_program(rosetta, "vector_add.scrawl", {f"R{i+1}": a[i] for i in range(3)} | {f"R{i+4}": b[i] for i in range(3)})
        elif op == "subtract":
            a = _require_nonneg_int_vec3(jargs[0], "vector subtract")
            b = _require_nonneg_int_vec3(jargs[1], "vector subtract")
            result = decode_signed_pairs(
                _exec_program(rosetta, "vector_subtract.scrawl", {f"R{i+1}": a[i] for i in range(3)} | {f"R{i+4}": b[i] for i in range(3)})
            )
        elif op == "scale":
            v = _require_nonneg_int_vec3(jargs[0], "vector scale")
            s = jargs[1]
            if not isinstance(s, int) or s < 0:
                raise ValueError("SCRAWL v1.4.0 vector scale requires a non-negative integer scalar")
            result = _exec_program(rosetta, "vector_scale.scrawl", {"R1": v[0], "R2": v[1], "R3": v[2], "R4": s})
        elif op == "dot":
            a = _require_nonneg_int_vec3(jargs[0], "vector dot")
            b = _require_nonneg_int_vec3(jargs[1], "vector dot")
            result = _exec_program(rosetta, "vector_dot.scrawl", {f"R{i+1}": a[i] for i in range(3)} | {f"R{i+4}": b[i] for i in range(3)})[0]
        elif op == "norm_sq":
            v = _require_nonneg_int_vec3(jargs[0], "vector norm_sq")
            result = _exec_program(rosetta, "vector_norm_sq.scrawl", {"R1": v[0], "R2": v[1], "R3": v[2]})[0]
        elif op == "norm":
            v = _require_nonneg_int_vec3(jargs[0], "vector norm")
            sq = _exec_program(rosetta, "vector_norm_sq.scrawl", {"R1": v[0], "R2": v[1], "R3": v[2]})[0]
            result = math.sqrt(sq)
        elif op == "cross":
            a = _require_nonneg_int_vec3(jargs[0], "vector cross")
            b = _require_nonneg_int_vec3(jargs[1], "vector cross")
            result = decode_signed_pairs(
                _exec_program(rosetta, "vector_cross.scrawl", {f"R{i+1}": a[i] for i in range(3)} | {f"R{i+4}": b[i] for i in range(3)})
            )
        elif op == "distance_sq":
            a = _require_nonneg_int_vec3(jargs[0], "vector distance_sq")
            b = _require_nonneg_int_vec3(jargs[1], "vector distance_sq")
            result = _exec_program(rosetta, "vector_distance_sq.scrawl", {f"R{i+1}": a[i] for i in range(3)} | {f"R{i+4}": b[i] for i in range(3)})[0]
        elif op == "distance_to":
            a = _require_nonneg_int_vec3(jargs[0], "vector distance_to")
            b = _require_nonneg_int_vec3(jargs[1], "vector distance_to")
            sq = _exec_program(rosetta, "vector_distance_sq.scrawl", {f"R{i+1}": a[i] for i in range(3)} | {f"R{i+4}": b[i] for i in range(3)})[0]
            result = math.sqrt(sq)
        elif op == "is_orthogonal_to":
            a = _require_nonneg_int_vec3(jargs[0], "vector is_orthogonal_to")
            b = _require_nonneg_int_vec3(jargs[1], "vector is_orthogonal_to")
            result = bool(_exec_program(rosetta, "vector_is_orthogonal.scrawl", {f"R{i+1}": a[i] for i in range(3)} | {f"R{i+4}": b[i] for i in range(3)})[0])
        else:
            raise NotImplementedError(
                f"vector.{op} is not natively supported in SCRAWL v1.4.0 (see scrawl/README.md)"
            )
    elif kind == "matrix":
        if op == "trace":
            m = _require_nonneg_int_mat2(jargs[0], "matrix trace")
            result = _exec_program(rosetta, "matrix_trace.scrawl", {"R1": m[0][0], "R2": m[0][1], "R3": m[1][0], "R4": m[1][1]})[0]
        elif op == "det":
            m = _require_nonneg_int_mat2(jargs[0], "matrix det")
            result = decode_signed_pairs(
                _exec_program(rosetta, "matrix_det_2x2.scrawl", {"R1": m[0][0], "R2": m[0][1], "R3": m[1][0], "R4": m[1][1]})
            )[0]
        elif op == "is_square":
            m = jargs[0]
            if not isinstance(m, list) or not m or not isinstance(m[0], list):
                raise ValueError("Expected 2D matrix array")
            result = bool(_exec_program(rosetta, "matrix_is_square.scrawl", {"R1": len(m), "R2": len(m[0])})[0])
        elif op == "multiply":
            a = _require_nonneg_int_mat2(jargs[0], "matrix multiply")
            b = _require_nonneg_int_mat2(jargs[1], "matrix multiply")
            y = _exec_program(
                rosetta,
                "matrix_multiply_2x2.scrawl",
                {"R1": a[0][0], "R2": a[0][1], "R3": a[1][0], "R4": a[1][1],
                 "R5": b[0][0], "R6": b[0][1], "R7": b[1][0], "R8": b[1][1]},
            )
            result = [[y[0], y[1]], [y[2], y[3]]]
        else:
            raise NotImplementedError(
                f"matrix.{op} is not natively supported in SCRAWL v1.4.0 (see scrawl/README.md)"
            )
    elif kind == "tensor" and op == "pipeline":
        result = _exec_program(rosetta, "tensor_pipeline.scrawl")
    else:
        raise NotImplementedError(f"{kind}.{op} is not supported in SCRAWL v1.4.0")

    if parsed.format == "json":
        print(json.dumps(result))
    else:
        print(result)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        raise SystemExit(1)
