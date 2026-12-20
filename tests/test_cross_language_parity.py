"""Cross-language parity tests: Python (vecmatrix) vs Rust (vecmatrix-rs) vs SCRAWL (rosetta v1.4.0).

Author: Michael L. McKnight (ML), ML Innovations Research Lab
Contributor: Korg (AI assistant, Grok Bot)
License: MIT
"""

from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import sys

import numpy as np
import pytest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

from vecmatrix import (
    Matrix,
    Vector,
    gram_schmidt,
    matrix_exp,
    matrix_log,
    matrix_power,
    tensor_product,
)


def _find_rust_bin() -> str | None:
    env = os.environ.get("VECMATRIX_RS")
    if env and os.path.isfile(env):
        return env
    for rel in ("rust/target/release/vecmatrix-rs", "rust/target/debug/vecmatrix-rs"):
        cand = os.path.join(REPO_ROOT, rel)
        if os.path.isfile(cand):
            return cand
    return shutil.which("vecmatrix-rs")


def _find_rosetta() -> str | None:
    env = os.environ.get("ROSETTA")
    if env and os.path.isfile(env):
        return env
    return shutil.which("rosetta")


RUST_BIN = _find_rust_bin()
ROSETTA_BIN = _find_rosetta()
REQUIRE_RUST = os.environ.get("VECMATRIX_REQUIRE_RUST") == "1"
REQUIRE_ROSETTA = os.environ.get("VECMATRIX_REQUIRE_ROSETTA") == "1"


def _rust_json(*args: str):
    assert RUST_BIN is not None
    proc = subprocess.run(
        [RUST_BIN, *args, "--format", "json"],
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(proc.stdout)


def _to_complex(val) -> complex:
    if isinstance(val, dict) and "re" in val and "im" in val:
        return complex(val["re"], val["im"])
    return complex(val)


def _to_complex_vec(obj) -> np.ndarray:
    data = obj["data"] if isinstance(obj, dict) else obj
    return np.array([_to_complex(x) for x in data], dtype=np.complex128)


def _to_complex_mat(obj) -> np.ndarray:
    data = obj["data"] if isinstance(obj, dict) else obj
    return np.array([[_to_complex(x) for x in row] for row in data], dtype=np.complex128)


@pytest.mark.skipif(RUST_BIN is None and not REQUIRE_RUST, reason="vecmatrix-rs binary not built")
class TestPythonRustParity:
    def test_vector_numerical_parity(self):
        v1, v2 = [1, 2, 3], [4, 5, 6]
        pv1, pv2 = Vector(v1), Vector(v2)

        assert np.allclose(_to_complex_vec(_rust_json("vector", "add", json.dumps(v1), json.dumps(v2))), pv1.add(pv2).data)
        assert np.allclose(_to_complex_vec(_rust_json("vector", "subtract", json.dumps(v1), json.dumps(v2))), pv1.subtract(pv2).data)
        assert np.allclose(_to_complex_vec(_rust_json("vector", "scale", json.dumps(v1), "3")), pv1.scale(3).data)
        assert np.isclose(_to_complex(_rust_json("vector", "dot", json.dumps(v1), json.dumps(v2))), pv1.dot(pv2))
        assert np.allclose(_to_complex_vec(_rust_json("vector", "cross", json.dumps(v1), json.dumps(v2))), pv1.cross(pv2).data)
        assert np.isclose(_to_complex(_rust_json("vector", "norm", json.dumps(v1))), pv1.norm())
        assert np.allclose(_to_complex_vec(_rust_json("vector", "normalize", json.dumps(v1))), pv1.normalize().data)
        assert np.allclose(_to_complex_vec(_rust_json("vector", "project_onto", json.dumps(v1), json.dumps(v2))), pv1.project_onto(pv2).data)
        assert np.isclose(_to_complex(_rust_json("vector", "angle_between", json.dumps(v1), json.dumps(v2))), pv1.angle_between(pv2))
        assert np.isclose(_to_complex(_rust_json("vector", "distance_to", json.dumps(v1), json.dumps(v2))), pv1.distance_to(pv2))
        assert _rust_json("vector", "is_orthogonal_to", "[1,0,0]", "[0,1,0]") is True
        assert _rust_json("vector", "is_orthogonal_to", json.dumps(v1), json.dumps(v2)) is False

    def test_vector_symbolic_parity(self):
        rs = _rust_json("vector", "norm", "[x,y,z]", "--symbolic")
        assert rs == "sqrt(x**2 + y**2 + z**2)"

    def test_matrix_numerical_parity(self):
        a = [[1, 2], [3, 4]]
        b = [[5, 6], [7, 8]]
        pa, pb = Matrix(a), Matrix(b)

        assert np.allclose(_to_complex_mat(_rust_json("matrix", "add", json.dumps(a), json.dumps(b))), pa.add(pb).data)
        assert np.allclose(_to_complex_mat(_rust_json("matrix", "subtract", json.dumps(a), json.dumps(b))), pa.subtract(pb).data)
        assert np.allclose(_to_complex_mat(_rust_json("matrix", "multiply", json.dumps(a), json.dumps(b))), pa.multiply(pb).data)
        assert np.allclose(_to_complex_mat(_rust_json("matrix", "transpose", json.dumps(a))), pa.transpose().data)
        assert np.isclose(_to_complex(_rust_json("matrix", "det", json.dumps(a))), pa.det())
        assert np.isclose(_to_complex(_rust_json("matrix", "trace", json.dumps(a))), pa.trace())
        assert _rust_json("matrix", "rank", json.dumps(a)) == pa.rank()
        assert np.allclose(_to_complex_mat(_rust_json("matrix", "inverse", json.dumps(a))), pa.inverse().data)
        assert np.allclose(_to_complex_mat(_rust_json("matrix", "pseudoinverse", json.dumps(a))), pa.pseudoinverse().data)
        assert np.isclose(_rust_json("matrix", "condition_number", json.dumps(a)), pa.condition_number())
        assert np.isclose(_to_complex(_rust_json("matrix", "frobenius_norm", json.dumps(a))), pa.frobenius_norm())
        assert np.allclose(_to_complex_vec(_rust_json("matrix", "solve", json.dumps(a), "[5,11]")), pa.solve(Vector([5, 11])).data)

        # Eigenvalues (sorted by real, imag)
        rs_eigs = sorted([_to_complex(x) for x in _rust_json("matrix", "eigenvalues", json.dumps(a))], key=lambda z: (round(z.real, 6), round(z.imag, 6)))
        py_eigs = sorted([complex(x) for x in pa.eigenvalues()], key=lambda z: (round(z.real, 6), round(z.imag, 6)))
        assert np.allclose(rs_eigs, py_eigs)

        # Cholesky on SPD matrix
        spd = [[4, 2], [2, 3]]
        assert np.allclose(_to_complex_mat(_rust_json("matrix", "cholesky", json.dumps(spd))), Matrix(spd).cholesky().data)
        assert _rust_json("matrix", "is_positive_definite", json.dumps(spd)) is True

        # Least squares on overdetermined system
        over = [[1, 1], [1, 2], [1, 3]]
        rhs = [1, 2, 2]
        assert np.allclose(_to_complex_vec(_rust_json("matrix", "lstsq", json.dumps(over), json.dumps(rhs))), Matrix(over).lstsq(Vector(rhs)).data)


    def test_lu_nullspace_columnspace_and_complex_parity(self):
        # LU returns [P, L, U] with P @ L @ U == A
        a = [[0, 1], [2, 3]]
        rs_lu = _rust_json("matrix", "lu", json.dumps(a))
        assert len(rs_lu) == 3
        p_rs, l_rs, u_rs = _to_complex_mat(rs_lu[0]), _to_complex_mat(rs_lu[1]), _to_complex_mat(rs_lu[2])
        assert np.allclose(p_rs @ l_rs @ u_rs, np.array(a))

        p_py, l_py, u_py = Matrix(a).lu()
        assert np.allclose(p_py.data @ l_py.data @ u_py.data, np.array(a))

        # Wide 2x4 nullspace parity (both have nullity 2 and A @ v == 0)
        wide = [[1, 2, 3, 4], [0, 1, 2, 3]]
        rs_ns = _rust_json("matrix", "nullspace", json.dumps(wide))
        py_ns = Matrix(wide).nullspace()
        assert len(rs_ns) == len(py_ns) == 2
        for v in rs_ns:
            assert np.allclose(np.array(wide) @ _to_complex_vec(v), np.zeros(2))

        # Zero leading column columnspace parity
        zcol = [[0, 1], [0, 2]]
        rs_cs = _rust_json("matrix", "columnspace", json.dumps(zcol))
        py_cs = Matrix(zcol).columnspace()
        assert len(rs_cs) == len(py_cs) == 1
        assert np.isclose(abs(np.vdot(_to_complex_vec(rs_cs[0]), py_cs[0].data)), 1.0)

        # Complex Hermitian positive definite parity
        hpd = [[2, "1+1j"], ["1-1j", 3]]
        assert _rust_json("matrix", "is_positive_definite", json.dumps(hpd)) is True
        assert Matrix([[2, 1 + 1j], [1 - 1j, 3]]).is_positive_definite() is True

    def test_matrix_symbolic_parity(self):
        rs = _rust_json("matrix", "det", "[[a,b],[c,d]]", "--symbolic")
        py = str(Matrix([["a", "b"], ["c", "d"]], symbolic=True).det())
        assert rs == py == "a*d - b*c"

    def test_utilities_parity(self):
        v1, v2 = [1, 2], [3, 4]
        assert np.allclose(
            _to_complex_mat(_rust_json("utility", "tensor_product", json.dumps(v1), json.dumps(v2))),
            tensor_product(Vector(v1), Vector(v2)).data,
        )

        a = [[2, 1], [1, 2]]
        pa = Matrix(a)
        assert np.allclose(_to_complex_mat(_rust_json("utility", "matrix_power", json.dumps(a), "3")), matrix_power(pa, 3).data)
        assert np.allclose(_to_complex_mat(_rust_json("utility", "matrix_exp", json.dumps(a))), matrix_exp(pa).data, atol=1e-10)
        assert np.allclose(_to_complex_mat(_rust_json("utility", "matrix_log", json.dumps(a))), matrix_log(pa).data, atol=1e-9)

        gs_rs = _rust_json("utility", "gram_schmidt", "[1,1,0]", "[1,0,1]", "[0,1,1]")
        gs_py = gram_schmidt([Vector([1, 1, 0]), Vector([1, 0, 1]), Vector([0, 1, 1])])
        assert len(gs_rs) == len(gs_py) == 3
        for r_vec, p_vec in zip(gs_rs, gs_py):
            assert np.allclose(_to_complex_vec(r_vec), p_vec.data)


@pytest.mark.skipif(ROSETTA_BIN is None and not REQUIRE_ROSETTA, reason="rosetta v1.4.0 not installed")
class TestScrawlParity:
    def test_check_scrawl_suite(self):
        assert ROSETTA_BIN is not None
        cmd = [sys.executable, os.path.join(REPO_ROOT, "scrawl", "check_scrawl.py")]
        if RUST_BIN:
            cmd.extend(["--rust", RUST_BIN])
        env = os.environ.copy()
        env["ROSETTA"] = ROSETTA_BIN
        proc = subprocess.run(cmd, env=env, capture_output=True, text=True)
        assert proc.returncode == 0, f"check_scrawl.py failed:\n{proc.stdout}\n{proc.stderr}"

    def test_scrawl_cli_dot_and_det(self):
        assert ROSETTA_BIN is not None
        env = os.environ.copy()
        env["ROSETTA"] = ROSETTA_BIN
        cli = os.path.join(REPO_ROOT, "scrawl", "cli.py")

        dot_out = subprocess.run(
            [sys.executable, cli, "vector", "dot", "[1,2,3]", "[4,5,6]", "--format", "json"],
            env=env, capture_output=True, text=True, check=True,
        )
        assert json.loads(dot_out.stdout) == 32

        det_out = subprocess.run(
            [sys.executable, cli, "matrix", "det", "[[1,2],[3,4]]", "--format", "json"],
            env=env, capture_output=True, text=True, check=True,
        )
        assert json.loads(det_out.stdout) == -2

        # Unsupported op must fail honestly rather than silently falling back
        bad = subprocess.run(
            [sys.executable, cli, "matrix", "svd", "[[1,2],[3,4]]"],
            env=env, capture_output=True, text=True,
        )
        assert bad.returncode != 0
        assert "not natively supported in SCRAWL" in bad.stderr
