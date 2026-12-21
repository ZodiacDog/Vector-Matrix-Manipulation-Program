//! All 5 VecMatrix utility functions:
//! tensor_product, gram_schmidt, matrix_power, matrix_exp, matrix_log.

use crate::complex::C64;
use crate::error::{VecMatrixError, VmResult};
use crate::matrix::{Matrix, MultiplyArg, MultiplyOutput};
use crate::symbolic::SymExpr;
use crate::vector::{NormOrder, Scalar, Vector, VectorData};

/// 1. Tensor (outer) product of two vectors: v1 ⊗ v2.
pub fn tensor_product(v1: &Vector, v2: &Vector) -> VmResult<Matrix> {
    if v1.is_symbolic() != v2.is_symbolic() {
        return Err(VecMatrixError::ModeError(
            "Both vectors must be in the same mode for tensor product".into(),
        ));
    }
    match (&v1.data, &v2.data) {
        (VectorData::Numerical(a), VectorData::Numerical(b)) => {
            let mut out = Vec::with_capacity(a.len() * b.len());
            for &x in a {
                for &y in b {
                    out.push(x * y);
                }
            }
            Matrix::from_complex(a.len(), b.len(), out)
        }
        (VectorData::Symbolic(a), VectorData::Symbolic(b)) => {
            let mut rows = Vec::with_capacity(a.len());
            for x in a {
                let mut row = Vec::with_capacity(b.len());
                for y in b {
                    row.push(SymExpr::mul(x.clone(), y.clone()));
                }
                rows.push(row);
            }
            Matrix::from_symbolic(rows)
        }
        _ => unreachable!(),
    }
}

/// 2. Gram-Schmidt orthogonalization returning an orthonormal basis.
pub fn gram_schmidt(vectors: &[Vector]) -> VmResult<Vec<Vector>> {
    if vectors.is_empty() {
        return Ok(Vec::new());
    }
    let sym = vectors[0].is_symbolic();
    if !vectors.iter().all(|v| v.is_symbolic() == sym) {
        return Err(VecMatrixError::ModeError(
            "All vectors must be in the same mode for Gram-Schmidt".into(),
        ));
    }
    let mut orthonormal: Vec<Vector> = Vec::new();
    for v in vectors {
        let mut u = v.clone();
        for q in &orthonormal {
            let proj = v.project_onto(q)?;
            u = u.subtract(&proj)?;
        }
        let n = u.norm(NormOrder::L2)?;
        match n {
            Scalar::Num(c) if c.abs() > 1e-10 => orthonormal.push(u.normalize()?),
            Scalar::Sym(ref e) if !e.is_zero() => orthonormal.push(u.normalize()?),
            _ => {}
        }
    }
    Ok(orthonormal)
}

/// 3. Matrix integer power A^n (supports n < 0 via inverse, n == 0 -> identity).
pub fn matrix_power(matrix: &Matrix, n: i64) -> VmResult<Matrix> {
    if !matrix.is_square() {
        return Err(VecMatrixError::DimensionError(
            "Matrix must be square for power operation".into(),
        ));
    }
    if n == 0 {
        return Matrix::identity(matrix.rows, matrix.is_symbolic());
    }
    let (mut base, mut exp) = if n < 0 {
        (matrix.inverse()?, (-n) as u64)
    } else {
        (matrix.clone(), n as u64)
    };
    let mut acc = Matrix::identity(matrix.rows, matrix.is_symbolic())?;
    while exp > 0 {
        if exp & 1 == 1 {
            acc = acc.matmul(&base)?;
        }
        exp >>= 1;
        if exp > 0 {
            base = base.matmul(&base)?;
        }
    }
    Ok(acc)
}

/// 4. Matrix exponential exp(A) via Higham (2005) scaling & squaring + [13/13] Padé approximant.
pub fn matrix_exp(matrix: &Matrix) -> VmResult<Matrix> {
    if !matrix.is_square() {
        return Err(VecMatrixError::DimensionError(
            "Matrix must be square for exponential".into(),
        ));
    }
    if matrix.is_symbolic() {
        return Err(VecMatrixError::NotImplemented(
            "Symbolic matrix_exp is not implemented in the Rust edition; use numerical mode or Python/SymPy".into(),
        ));
    }
    let n = matrix.rows;
    let theta_13 = 5.371920351148152_f64;
    let norm1 = matrix.mat_norm_1();
    let s = if norm1 > theta_13 {
        (norm1 / theta_13).log2().ceil().max(0.0) as u32
    } else {
        0
    };
    let scale = 0.5_f64.powi(s as i32);
    let a = scale_mat(matrix, scale);

    // Padé [13/13] coefficients
    let b: [f64; 14] = [
        64764752532480000.0,
        32382376266240000.0,
        7771770303897600.0,
        1187353796428800.0,
        129060195264000.0,
        10559470521600.0,
        670442572800.0,
        33522128640.0,
        1323241920.0,
        40840800.0,
        960960.0,
        16380.0,
        182.0,
        1.0,
    ];

    let eye = Matrix::identity(n, false)?;
    let a2 = a.matmul(&a)?;
    let a4 = a2.matmul(&a2)?;
    let a6 = a4.matmul(&a2)?;

    // U = A * (A6 * (b13*A6 + b11*A4 + b9*A2) + b7*A6 + b5*A4 + b3*A2 + b1*I)
    let u_hi = add_mats(&[scale_mat(&a6, b[13]), scale_mat(&a4, b[11]), scale_mat(&a2, b[9])])?;
    let u_lo = add_mats(&[
        scale_mat(&a6, b[7]),
        scale_mat(&a4, b[5]),
        scale_mat(&a2, b[3]),
        scale_mat(&eye, b[1]),
    ])?;
    let u = a.matmul(&a6.matmul(&u_hi)?.add(&u_lo)?)?;

    // V = A6 * (b12*A6 + b10*A4 + b8*A2) + b6*A6 + b4*A4 + b2*A2 + b0*I
    let v_hi = add_mats(&[scale_mat(&a6, b[12]), scale_mat(&a4, b[10]), scale_mat(&a2, b[8])])?;
    let v_lo = add_mats(&[
        scale_mat(&a6, b[6]),
        scale_mat(&a4, b[4]),
        scale_mat(&a2, b[2]),
        scale_mat(&eye, b[0]),
    ])?;
    let v = a6.matmul(&v_hi)?.add(&v_lo)?;

    // R = (V - U)^{-1} (V + U)
    let denom = v.subtract(&u)?;
    let numer = v.add(&u)?;
    let mut r = denom.inverse()?.matmul(&numer)?;

    // Repeated squaring
    for _ in 0..s {
        r = r.matmul(&r)?;
    }
    Ok(r)
}

/// 5. Matrix principal logarithm log(A) via inverse scaling & squaring
///    (Denman-Beavers square roots + 8-point Gauss-Legendre quadrature of log(I + X)).
pub fn matrix_log(matrix: &Matrix) -> VmResult<Matrix> {
    if !matrix.is_square() {
        return Err(VecMatrixError::DimensionError(
            "Matrix must be square for logarithm".into(),
        ));
    }
    if matrix.is_symbolic() {
        return Err(VecMatrixError::NotImplemented(
            "Matrix logarithm not available in symbolic mode".into(),
        ));
    }
    let n = matrix.rows;
    let eye = Matrix::identity(n, false)?;
    let mut a = matrix.clone();
    let mut s: u32 = 0;

    // Repeatedly take principal square root until ||A - I||_F < 0.25
    for _ in 0..40 {
        let diff = a.subtract(&eye)?;
        let norm_f = match diff.frobenius_norm()? {
            Scalar::Num(c) => c.re,
            _ => unreachable!(),
        };
        if norm_f < 0.25 {
            break;
        }
        a = matrix_sqrt_db(&a)?;
        s += 1;
    }

    // X = A - I; log(I + X) = integral_0^1 X (I + t X)^{-1} dt via 8-point Gauss-Legendre on [0, 1]
    let x = a.subtract(&eye)?;
    let nodes: [f64; 8] = [
        0.019855071751231884,
        0.10166676129318663,
        0.2372337950418355,
        0.4082826787521751,
        0.591_717_321_247_825,
        0.7627662049581645,
        0.8983332387068134,
        0.9801449282487681,
    ];
    let weights: [f64; 8] = [
        0.05061426814518813,
        0.11119051722668724,
        0.15685332293894364,
        0.181341891689181,
        0.181341891689181,
        0.15685332293894364,
        0.11119051722668724,
        0.05061426814518813,
    ];

    let mut acc = Matrix::zeros(n, n, false)?;
    for i in 0..8 {
        let m = eye.add(&scale_mat(&x, nodes[i]))?;
        let term = x.matmul(&m.inverse()?)?;
        acc = acc.add(&scale_mat(&term, weights[i]))?;
    }

    let factor = 2.0_f64.powi(s as i32);
    Ok(scale_mat(&acc, factor))
}

fn matrix_sqrt_db(a: &Matrix) -> VmResult<Matrix> {
    let n = a.rows;
    let mut y = a.clone();
    let mut z = Matrix::identity(n, false)?;
    for _ in 0..60 {
        let y_inv = y.inverse()?;
        let z_inv = z.inverse()?;
        let y_next = scale_mat(&y.add(&z_inv)?, 0.5);
        let z_next = scale_mat(&z.add(&y_inv)?, 0.5);
        let err = match y_next.subtract(&y)?.frobenius_norm()? {
            Scalar::Num(c) => c.re,
            _ => unreachable!(),
        };
        y = y_next;
        z = z_next;
        if err < 1e-13 {
            break;
        }
    }
    Ok(y)
}

fn scale_mat(m: &Matrix, s: f64) -> Matrix {
    match m.multiply(MultiplyArg::Scalar(Scalar::Num(C64::from_real(s)))) {
        Ok(MultiplyOutput::Matrix(out)) => out,
        _ => unreachable!(),
    }
}

fn add_mats(mats: &[Matrix]) -> VmResult<Matrix> {
    let mut acc = mats[0].clone();
    for m in &mats[1..] {
        acc = acc.add(m)?;
    }
    Ok(acc)
}
