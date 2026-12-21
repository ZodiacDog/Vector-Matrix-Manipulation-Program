//! Matrix class (numerical complex64 & symbolic) — all 36 public methods.

use crate::complex::C64;
use crate::error::{VecMatrixError, VmResult};
use crate::symbolic::SymExpr;
use crate::vector::{Scalar, Vector, VectorData};

#[derive(Debug, Clone, PartialEq)]
pub enum MatrixData {
    Numerical(Vec<C64>),
    Symbolic(Vec<SymExpr>),
}

#[derive(Debug, Clone, PartialEq)]
pub struct Matrix {
    pub rows: usize,
    pub cols: usize,
    pub data: MatrixData,
}

#[derive(Debug, Clone, PartialEq)]
pub enum MultiplyArg<'a> {
    Matrix(&'a Matrix),
    Vector(&'a Vector),
    Scalar(Scalar),
}

#[derive(Debug, Clone, PartialEq)]
pub enum MultiplyOutput {
    Matrix(Matrix),
    Vector(Vector),
}

#[derive(Debug, Clone, PartialEq)]
pub enum SolveArg<'a> {
    Vector(&'a Vector),
    Matrix(&'a Matrix),
}

#[derive(Debug, Clone, PartialEq)]
pub enum SolveOutput {
    Vector(Vector),
    Matrix(Matrix),
}

#[derive(Debug, Clone, PartialEq)]
pub enum CondOrder {
    Two,
    One,
    Inf,
    Fro,
}

impl Matrix {
    pub fn from_reals(rows_data: Vec<Vec<f64>>) -> VmResult<Self> {
        let rows = rows_data.len();
        if rows == 0 || rows_data[0].is_empty() {
            return Err(VecMatrixError::ValueError("Matrix data cannot be empty".into()));
        }
        let cols = rows_data[0].len();
        let mut flat = Vec::with_capacity(rows * cols);
        for row in rows_data {
            if row.len() != cols {
                return Err(VecMatrixError::DimensionError("Ragged matrix rows".into()));
            }
            for v in row {
                flat.push(C64::from_real(v));
            }
        }
        Ok(Self { rows, cols, data: MatrixData::Numerical(flat) })
    }

    pub fn from_complex(rows: usize, cols: usize, flat: Vec<C64>) -> VmResult<Self> {
        if rows == 0 || cols == 0 || flat.len() != rows * cols {
            return Err(VecMatrixError::DimensionError("Invalid matrix dimensions".into()));
        }
        Ok(Self { rows, cols, data: MatrixData::Numerical(flat) })
    }

    pub fn from_symbolic(rows_data: Vec<Vec<SymExpr>>) -> VmResult<Self> {
        let rows = rows_data.len();
        if rows == 0 || rows_data[0].is_empty() {
            return Err(VecMatrixError::ValueError("Matrix data cannot be empty".into()));
        }
        let cols = rows_data[0].len();
        let mut flat = Vec::with_capacity(rows * cols);
        for row in rows_data {
            if row.len() != cols {
                return Err(VecMatrixError::DimensionError("Ragged matrix rows".into()));
            }
            for e in row {
                flat.push(e.simplify());
            }
        }
        Ok(Self { rows, cols, data: MatrixData::Symbolic(flat) })
    }

    // 1. identity
    pub fn identity(n: usize, symbolic: bool) -> VmResult<Self> {
        if n == 0 {
            return Err(VecMatrixError::ValueError("Matrix size must be positive".into()));
        }
        if symbolic {
            let mut flat = vec![SymExpr::zero(); n * n];
            for i in 0..n {
                flat[i * n + i] = SymExpr::one();
            }
            Ok(Self { rows: n, cols: n, data: MatrixData::Symbolic(flat) })
        } else {
            let mut flat = vec![C64::ZERO; n * n];
            for i in 0..n {
                flat[i * n + i] = C64::ONE;
            }
            Ok(Self { rows: n, cols: n, data: MatrixData::Numerical(flat) })
        }
    }

    // 2. zeros
    pub fn zeros(rows: usize, cols: usize, symbolic: bool) -> VmResult<Self> {
        if rows == 0 || cols == 0 {
            return Err(VecMatrixError::ValueError("Matrix dimensions must be positive".into()));
        }
        if symbolic {
            Ok(Self { rows, cols, data: MatrixData::Symbolic(vec![SymExpr::zero(); rows * cols]) })
        } else {
            Ok(Self { rows, cols, data: MatrixData::Numerical(vec![C64::ZERO; rows * cols]) })
        }
    }

    // 3. ones
    pub fn ones(rows: usize, cols: usize, symbolic: bool) -> VmResult<Self> {
        if rows == 0 || cols == 0 {
            return Err(VecMatrixError::ValueError("Matrix dimensions must be positive".into()));
        }
        if symbolic {
            Ok(Self { rows, cols, data: MatrixData::Symbolic(vec![SymExpr::one(); rows * cols]) })
        } else {
            Ok(Self { rows, cols, data: MatrixData::Numerical(vec![C64::ONE; rows * cols]) })
        }
    }

    // 4. random (deterministic LCG seeded from system time or explicit seed)
    pub fn random(rows: usize, cols: usize, low: f64, high: f64) -> VmResult<Self> {
        let seed = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos() as u64)
            .unwrap_or(0x9E37_79B9_7F4A_7C15);
        Self::random_seeded(rows, cols, low, high, seed)
    }

    pub fn random_seeded(rows: usize, cols: usize, low: f64, high: f64, mut state: u64) -> VmResult<Self> {
        if rows == 0 || cols == 0 {
            return Err(VecMatrixError::ValueError("Matrix dimensions must be positive".into()));
        }
        let mut flat = Vec::with_capacity(rows * cols);
        for _ in 0..(rows * cols) {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let u = ((state >> 11) as f64) / ((1u64 << 53) as f64);
            flat.push(C64::from_real(low + u * (high - low)));
        }
        Ok(Self { rows, cols, data: MatrixData::Numerical(flat) })
    }

    pub fn is_symbolic(&self) -> bool {
        matches!(self.data, MatrixData::Symbolic(_))
    }

    pub fn mode(&self) -> &'static str {
        if self.is_symbolic() { "symbolic" } else { "numerical" }
    }

    pub fn shape(&self) -> (usize, usize) {
        (self.rows, self.cols)
    }

    #[inline]
    pub fn get_num(&self, r: usize, c: usize) -> C64 {
        match &self.data {
            MatrixData::Numerical(v) => v[r * self.cols + c],
            MatrixData::Symbolic(_) => panic!("get_num on symbolic matrix"),
        }
    }

    #[inline]
    pub fn get_sym(&self, r: usize, c: usize) -> &SymExpr {
        match &self.data {
            MatrixData::Symbolic(v) => &v[r * self.cols + c],
            MatrixData::Numerical(_) => panic!("get_sym on numerical matrix"),
        }
    }

    fn num_slice(&self) -> VmResult<&[C64]> {
        match &self.data {
            MatrixData::Numerical(v) => Ok(v),
            MatrixData::Symbolic(_) => Err(VecMatrixError::ModeError("Expected numerical matrix".into())),
        }
    }

    fn check_mode(&self, other_sym: bool, op: &str) -> VmResult<()> {
        if self.is_symbolic() != other_sym {
            return Err(VecMatrixError::ModeError(format!(
                "Cannot perform {} between different modes",
                op
            )));
        }
        Ok(())
    }

    // 5. add
    pub fn add(&self, other: &Matrix) -> VmResult<Matrix> {
        self.check_mode(other.is_symbolic(), "add")?;
        if self.shape() != other.shape() {
            return Err(VecMatrixError::DimensionError(format!(
                "Matrix dimension mismatch for addition: {:?} vs {:?}",
                self.shape(), other.shape()
            )));
        }
        match (&self.data, &other.data) {
            (MatrixData::Numerical(a), MatrixData::Numerical(b)) => Ok(Matrix {
                rows: self.rows,
                cols: self.cols,
                data: MatrixData::Numerical(a.iter().zip(b).map(|(x, y)| *x + *y).collect()),
            }),
            (MatrixData::Symbolic(a), MatrixData::Symbolic(b)) => Ok(Matrix {
                rows: self.rows,
                cols: self.cols,
                data: MatrixData::Symbolic(
                    a.iter().zip(b).map(|(x, y)| SymExpr::add(x.clone(), y.clone())).collect(),
                ),
            }),
            _ => unreachable!(),
        }
    }

    // 6. subtract
    pub fn subtract(&self, other: &Matrix) -> VmResult<Matrix> {
        self.check_mode(other.is_symbolic(), "subtract")?;
        if self.shape() != other.shape() {
            return Err(VecMatrixError::DimensionError(format!(
                "Matrix dimension mismatch for subtraction: {:?} vs {:?}",
                self.shape(), other.shape()
            )));
        }
        match (&self.data, &other.data) {
            (MatrixData::Numerical(a), MatrixData::Numerical(b)) => Ok(Matrix {
                rows: self.rows,
                cols: self.cols,
                data: MatrixData::Numerical(a.iter().zip(b).map(|(x, y)| *x - *y).collect()),
            }),
            (MatrixData::Symbolic(a), MatrixData::Symbolic(b)) => Ok(Matrix {
                rows: self.rows,
                cols: self.cols,
                data: MatrixData::Symbolic(
                    a.iter().zip(b).map(|(x, y)| SymExpr::sub(x.clone(), y.clone())).collect(),
                ),
            }),
            _ => unreachable!(),
        }
    }

    // 7. multiply (Matrix / Vector / Scalar)
    pub fn multiply(&self, other: MultiplyArg<'_>) -> VmResult<MultiplyOutput> {
        match other {
            MultiplyArg::Matrix(m) => {
                self.check_mode(m.is_symbolic(), "multiply")?;
                if self.cols != m.rows {
                    return Err(VecMatrixError::DimensionError(format!(
                        "Cannot multiply {}x{} and {}x{} matrices",
                        self.rows, self.cols, m.rows, m.cols
                    )));
                }
                match (&self.data, &m.data) {
                    (MatrixData::Numerical(a), MatrixData::Numerical(b)) => {
                        let mut out = vec![C64::ZERO; self.rows * m.cols];
                        for i in 0..self.rows {
                            for k in 0..self.cols {
                                let aik = a[i * self.cols + k];
                                for j in 0..m.cols {
                                    out[i * m.cols + j] += aik * b[k * m.cols + j];
                                }
                            }
                        }
                        Ok(MultiplyOutput::Matrix(Matrix {
                            rows: self.rows,
                            cols: m.cols,
                            data: MatrixData::Numerical(out),
                        }))
                    }
                    (MatrixData::Symbolic(a), MatrixData::Symbolic(b)) => {
                        let mut out = Vec::with_capacity(self.rows * m.cols);
                        for i in 0..self.rows {
                            for j in 0..m.cols {
                                let mut terms = Vec::with_capacity(self.cols);
                                for k in 0..self.cols {
                                    terms.push(SymExpr::mul(
                                        a[i * self.cols + k].clone(),
                                        b[k * m.cols + j].clone(),
                                    ));
                                }
                                out.push(SymExpr::Add(terms).simplify());
                            }
                        }
                        Ok(MultiplyOutput::Matrix(Matrix {
                            rows: self.rows,
                            cols: m.cols,
                            data: MatrixData::Symbolic(out),
                        }))
                    }
                    _ => unreachable!(),
                }
            }
            MultiplyArg::Vector(v) => {
                self.check_mode(v.is_symbolic(), "multiply")?;
                if self.cols != v.len() {
                    return Err(VecMatrixError::DimensionError(format!(
                        "Cannot multiply {}x{} matrix with vector of length {}",
                        self.rows, self.cols, v.len()
                    )));
                }
                match (&self.data, &v.data) {
                    (MatrixData::Numerical(a), VectorData::Numerical(b)) => {
                        let mut out = vec![C64::ZERO; self.rows];
                        for i in 0..self.rows {
                            let mut s = C64::ZERO;
                            for j in 0..self.cols {
                                s += a[i * self.cols + j] * b[j];
                            }
                            out[i] = s;
                        }
                        Ok(MultiplyOutput::Vector(Vector { data: VectorData::Numerical(out) }))
                    }
                    (MatrixData::Symbolic(a), VectorData::Symbolic(b)) => {
                        let mut out = Vec::with_capacity(self.rows);
                        for i in 0..self.rows {
                            let mut terms = Vec::with_capacity(self.cols);
                            for j in 0..self.cols {
                                terms.push(SymExpr::mul(a[i * self.cols + j].clone(), b[j].clone()));
                            }
                            out.push(SymExpr::Add(terms).simplify());
                        }
                        Ok(MultiplyOutput::Vector(Vector { data: VectorData::Symbolic(out) }))
                    }
                    _ => unreachable!(),
                }
            }
            MultiplyArg::Scalar(s) => match (&self.data, s) {
                (MatrixData::Numerical(a), Scalar::Num(c)) => Ok(MultiplyOutput::Matrix(Matrix {
                    rows: self.rows,
                    cols: self.cols,
                    data: MatrixData::Numerical(a.iter().map(|x| *x * c).collect()),
                })),
                (MatrixData::Symbolic(a), Scalar::Sym(e)) => Ok(MultiplyOutput::Matrix(Matrix {
                    rows: self.rows,
                    cols: self.cols,
                    data: MatrixData::Symbolic(a.iter().map(|x| SymExpr::mul(x.clone(), e.clone())).collect()),
                })),
                (MatrixData::Symbolic(a), Scalar::Num(c)) if c.is_real(1e-12) => {
                    let e = SymExpr::num(c.re);
                    Ok(MultiplyOutput::Matrix(Matrix {
                        rows: self.rows,
                        cols: self.cols,
                        data: MatrixData::Symbolic(a.iter().map(|x| SymExpr::mul(x.clone(), e.clone())).collect()),
                    }))
                }
                _ => Err(VecMatrixError::ModeError("Incompatible scalar mode".into())),
            },
        }
    }

    pub fn matmul(&self, other: &Matrix) -> VmResult<Matrix> {
        match self.multiply(MultiplyArg::Matrix(other))? {
            MultiplyOutput::Matrix(m) => Ok(m),
            _ => unreachable!(),
        }
    }

    // 8. transpose
    pub fn transpose(&self) -> Matrix {
        match &self.data {
            MatrixData::Numerical(a) => {
                let mut out = vec![C64::ZERO; self.rows * self.cols];
                for i in 0..self.rows {
                    for j in 0..self.cols {
                        out[j * self.rows + i] = a[i * self.cols + j];
                    }
                }
                Matrix { rows: self.cols, cols: self.rows, data: MatrixData::Numerical(out) }
            }
            MatrixData::Symbolic(a) => {
                let mut out = vec![SymExpr::zero(); self.rows * self.cols];
                for i in 0..self.rows {
                    for j in 0..self.cols {
                        out[j * self.rows + i] = a[i * self.cols + j].clone();
                    }
                }
                Matrix { rows: self.cols, cols: self.rows, data: MatrixData::Symbolic(out) }
            }
        }
    }

    // 9. conjugate
    pub fn conjugate(&self) -> Matrix {
        match &self.data {
            MatrixData::Numerical(a) => Matrix {
                rows: self.rows,
                cols: self.cols,
                data: MatrixData::Numerical(a.iter().map(|x| x.conj()).collect()),
            },
            MatrixData::Symbolic(a) => Matrix {
                rows: self.rows,
                cols: self.cols,
                data: MatrixData::Symbolic(a.iter().map(|x| SymExpr::conjugate(x.clone())).collect()),
            },
        }
    }

    // 10. adjoint
    pub fn adjoint(&self) -> Matrix {
        self.conjugate().transpose()
    }

    // 11. is_square
    pub fn is_square(&self) -> bool {
        self.rows == self.cols
    }

    // 12. trace
    pub fn trace(&self) -> VmResult<Scalar> {
        if !self.is_square() {
            return Err(VecMatrixError::DimensionError("Trace only defined for square matrices".into()));
        }
        match &self.data {
            MatrixData::Numerical(a) => {
                let mut s = C64::ZERO;
                for i in 0..self.rows {
                    s += a[i * self.cols + i];
                }
                Ok(Scalar::Num(s))
            }
            MatrixData::Symbolic(a) => {
                let mut terms = Vec::with_capacity(self.rows);
                for i in 0..self.rows {
                    terms.push(a[i * self.cols + i].clone());
                }
                Ok(Scalar::Sym(SymExpr::Add(terms).simplify()))
            }
        }
    }

    /// Internal numerical LU with partial pivoting: returns (perm, L, U, parity).
    fn lu_pivoted_num(&self) -> VmResult<(Vec<usize>, Matrix, Matrix, f64)> {
        let a = self.num_slice()?;
        let m = self.rows;
        let n = self.cols;
        let k = m.min(n);
        let mut work = a.to_vec();
        let mut perm: Vec<usize> = (0..m).collect();
        let mut parity = 1.0_f64;

        for j in 0..k {
            let mut pivot_row = j;
            let mut max_val = work[j * n + j].abs();
            for i in (j + 1)..m {
                let v = work[i * n + j].abs();
                if v > max_val {
                    max_val = v;
                    pivot_row = i;
                }
            }
            if pivot_row != j {
                perm.swap(j, pivot_row);
                parity = -parity;
                for col in 0..n {
                    work.swap(j * n + col, pivot_row * n + col);
                }
            }
            let piv = work[j * n + j];
            if piv.abs() > 1e-15 {
                for i in (j + 1)..m {
                    let mult = work[i * n + j] / piv;
                    work[i * n + j] = mult;
                    for col in (j + 1)..n {
                        let sub = mult * work[j * n + col];
                        work[i * n + col] -= sub;
                    }
                }
            }
        }

        let mut l_data = vec![C64::ZERO; m * k];
        let mut u_data = vec![C64::ZERO; k * n];
        for i in 0..m {
            for j in 0..k {
                if i > j {
                    l_data[i * k + j] = work[i * n + j];
                } else if i == j {
                    l_data[i * k + j] = C64::ONE;
                }
            }
        }
        for i in 0..k {
            for j in i..n {
                u_data[i * n + j] = work[i * n + j];
            }
        }
        Ok((
            perm,
            Matrix { rows: m, cols: k, data: MatrixData::Numerical(l_data) },
            Matrix { rows: k, cols: n, data: MatrixData::Numerical(u_data) },
            parity,
        ))
    }

    // 13. lu -> (P, L, U) satisfying A = P * L * U
    pub fn lu(&self) -> VmResult<(Matrix, Matrix, Matrix)> {
        match &self.data {
            MatrixData::Numerical(_) => {
                let (perm, l, u, _) = self.lu_pivoted_num()?;
                let m = self.rows;
                let mut p_data = vec![C64::ZERO; m * m];
                for i in 0..m {
                    p_data[perm[i] * m + i] = C64::ONE;
                }
                let p = Matrix { rows: m, cols: m, data: MatrixData::Numerical(p_data) };
                Ok((p, l, u))
            }
            MatrixData::Symbolic(a) => {
                if !self.is_square() {
                    return Err(VecMatrixError::DimensionError("Symbolic LU requires square matrix".into()));
                }
                let n = self.rows;
                let mut work = a.clone();
                let mut perm: Vec<usize> = (0..n).collect();
                let mut l = vec![SymExpr::zero(); n * n];
                let mut u = vec![SymExpr::zero(); n * n];
                for i in 0..n {
                    // Swap with a later row if pivot is symbolically zero
                    if work[i * n + i].is_zero() {
                        for r in (i + 1)..n {
                            if !work[r * n + i].is_zero() {
                                perm.swap(i, r);
                                for c in 0..n {
                                    work.swap(i * n + c, r * n + c);
                                }
                                for c in 0..i {
                                    l.swap(i * n + c, r * n + c);
                                }
                                break;
                            }
                        }
                    }
                    l[i * n + i] = SymExpr::one();
                    for j in i..n {
                        let mut s = work[i * n + j].clone();
                        for k in 0..i {
                            s = SymExpr::sub(s, SymExpr::mul(l[i * n + k].clone(), u[k * n + j].clone()));
                        }
                        u[i * n + j] = s.expand().simplify();
                    }
                    for j in (i + 1)..n {
                        let mut s = work[j * n + i].clone();
                        for k in 0..i {
                            s = SymExpr::sub(s, SymExpr::mul(l[j * n + k].clone(), u[k * n + i].clone()));
                        }
                        if u[i * n + i].is_zero() {
                            return Err(VecMatrixError::SingularMatrixError("Zero pivot in symbolic LU".into()));
                        }
                        l[j * n + i] = SymExpr::div(s, u[i * n + i].clone()).simplify();
                    }
                }
                let mut p_data = vec![SymExpr::zero(); n * n];
                for i in 0..n {
                    p_data[perm[i] * n + i] = SymExpr::one();
                }
                Ok((
                    Matrix { rows: n, cols: n, data: MatrixData::Symbolic(p_data) },
                    Matrix { rows: n, cols: n, data: MatrixData::Symbolic(l) },
                    Matrix { rows: n, cols: n, data: MatrixData::Symbolic(u) },
                ))
            }
        }
    }

    // 14. det
    pub fn det(&self) -> VmResult<Scalar> {
        if !self.is_square() {
            return Err(VecMatrixError::DimensionError("Determinant only defined for square matrices".into()));
        }
        match &self.data {
            MatrixData::Numerical(_) => {
                let (_, _, u, parity) = self.lu_pivoted_num()?;
                let mut d = C64::from_real(parity);
                for i in 0..self.rows {
                    d = d * u.get_num(i, i);
                }
                Ok(Scalar::Num(d))
            }
            MatrixData::Symbolic(a) => Ok(Scalar::Sym(sym_det(a, self.rows).expand().simplify())),
        }
    }

    // 15. inverse
    pub fn inverse(&self) -> VmResult<Matrix> {
        if !self.is_square() {
            return Err(VecMatrixError::DimensionError("Only square matrices can be inverted".into()));
        }
        let n = self.rows;
        match &self.data {
            MatrixData::Numerical(a) => {
                let mut aug = vec![C64::ZERO; n * 2 * n];
                for i in 0..n {
                    for j in 0..n {
                        aug[i * 2 * n + j] = a[i * n + j];
                    }
                    aug[i * 2 * n + n + i] = C64::ONE;
                }
                for col in 0..n {
                    let mut piv_row = col;
                    let mut max_v = aug[col * 2 * n + col].abs();
                    for r in (col + 1)..n {
                        let v = aug[r * 2 * n + col].abs();
                        if v > max_v {
                            max_v = v;
                            piv_row = r;
                        }
                    }
                    if max_v < 1e-12 {
                        return Err(VecMatrixError::SingularMatrixError(
                            "Matrix is singular and cannot be inverted".into(),
                        ));
                    }
                    if piv_row != col {
                        for c in 0..(2 * n) {
                            aug.swap(col * 2 * n + c, piv_row * 2 * n + c);
                        }
                    }
                    let piv = aug[col * 2 * n + col];
                    for c in 0..(2 * n) {
                        aug[col * 2 * n + c] = aug[col * 2 * n + c] / piv;
                    }
                    for r in 0..n {
                        if r != col {
                            let factor = aug[r * 2 * n + col];
                            if factor.abs() > 0.0 {
                                for c in 0..(2 * n) {
                                    let val = aug[col * 2 * n + c] * factor;
                                    aug[r * 2 * n + c] -= val;
                                }
                            }
                        }
                    }
                }
                let mut inv = vec![C64::ZERO; n * n];
                for i in 0..n {
                    for j in 0..n {
                        inv[i * n + j] = aug[i * 2 * n + n + j];
                    }
                }
                Ok(Matrix { rows: n, cols: n, data: MatrixData::Numerical(inv) })
            }
            MatrixData::Symbolic(a) => {
                let d = sym_det(a, n).expand().simplify();
                if d.is_zero() {
                    return Err(VecMatrixError::SingularMatrixError(
                        "Matrix is singular and cannot be inverted".into(),
                    ));
                }
                if n == 1 {
                    return Ok(Matrix {
                        rows: 1,
                        cols: 1,
                        data: MatrixData::Symbolic(vec![SymExpr::div(SymExpr::one(), a[0].clone())]),
                    });
                }
                let mut inv = vec![SymExpr::zero(); n * n];
                for i in 0..n {
                    for j in 0..n {
                        let minor = sym_minor(a, n, i, j);
                        let cof = sym_det(&minor, n - 1).expand().simplify();
                        let signed = if (i + j) % 2 == 1 { SymExpr::neg(cof) } else { cof };
                        // Adjugate is transpose of cofactor matrix -> (j, i)
                        inv[j * n + i] = SymExpr::div(signed, d.clone()).simplify();
                    }
                }
                Ok(Matrix { rows: n, cols: n, data: MatrixData::Symbolic(inv) })
            }
        }
    }

    // 16. qr (Householder QR for numerical; Gram-Schmidt QR for symbolic)
    pub fn qr(&self) -> VmResult<(Matrix, Matrix)> {
        match &self.data {
            MatrixData::Numerical(a) => {
                let m = self.rows;
                let n = self.cols;
                let mut r = a.clone();
                let mut q = vec![C64::ZERO; m * m];
                for i in 0..m {
                    q[i * m + i] = C64::ONE;
                }
                let kmax = m.min(n);
                for k in 0..kmax {
                    // Build Householder vector v for column k, rows k..m
                    let mut norm_sq = 0.0;
                    for i in k..m {
                        norm_sq += r[i * n + k].norm_sq();
                    }
                    let norm_x = norm_sq.sqrt();
                    if norm_x < 1e-15 {
                        continue;
                    }
                    let x0 = r[k * n + k];
                    let alpha = if x0.abs() > 1e-15 {
                        -(x0 / x0.abs()) * norm_x
                    } else {
                        C64::from_real(-norm_x)
                    };
                    let mut v = vec![C64::ZERO; m - k];
                    v[0] = x0 - alpha;
                    for i in 1..(m - k) {
                        v[i] = r[(k + i) * n + k];
                    }
                    let v_norm_sq: f64 = v.iter().map(|c| c.norm_sq()).sum();
                    if v_norm_sq < 1e-30 {
                        continue;
                    }
                    let beta = 2.0 / v_norm_sq;
                    // Apply H = I - beta * v * v^H to R[k..m, k..n]
                    for j in k..n {
                        let mut dot = C64::ZERO;
                        for i in 0..(m - k) {
                            dot += v[i].conj() * r[(k + i) * n + j];
                        }
                        let factor = dot * beta;
                        for i in 0..(m - k) {
                            r[(k + i) * n + j] -= v[i] * factor;
                        }
                    }
                    // Apply H to Q[:, k..m] from the right: Q = Q * H
                    for i in 0..m {
                        let mut dot = C64::ZERO;
                        for j in 0..(m - k) {
                            dot += q[i * m + (k + j)] * v[j];
                        }
                        let factor = dot * beta;
                        for j in 0..(m - k) {
                            q[i * m + (k + j)] -= factor * v[j].conj();
                        }
                    }
                }
                // Zero out strict lower triangle noise in R
                for i in 0..m {
                    for j in 0..n.min(i) {
                        r[i * n + j] = C64::ZERO;
                    }
                }
                Ok((
                    Matrix { rows: m, cols: m, data: MatrixData::Numerical(q) },
                    Matrix { rows: m, cols: n, data: MatrixData::Numerical(r) },
                ))
            }
            MatrixData::Symbolic(a) => {
                // Gram-Schmidt symbolic QR (thin)
                let m = self.rows;
                let n = self.cols;
                let mut q_cols: Vec<Vec<SymExpr>> = Vec::with_capacity(n);
                let mut r_mat = vec![SymExpr::zero(); n * n];
                for j in 0..n {
                    let mut v: Vec<SymExpr> = (0..m).map(|i| a[i * n + j].clone()).collect();
                    for i in 0..j {
                        let mut dot = SymExpr::zero();
                        for row in 0..m {
                            dot = SymExpr::add(dot, SymExpr::mul(q_cols[i][row].clone(), v[row].clone()));
                        }
                        r_mat[i * n + j] = dot.clone();
                        for row in 0..m {
                            v[row] = SymExpr::sub(v[row].clone(), SymExpr::mul(dot.clone(), q_cols[i][row].clone()));
                        }
                    }
                    let norm_sq: Vec<SymExpr> = v.iter().map(|e| SymExpr::mul(e.clone(), e.clone())).collect();
                    let norm = SymExpr::sqrt(SymExpr::Add(norm_sq).simplify());
                    r_mat[j * n + j] = norm.clone();
                    let qj: Vec<SymExpr> = v.into_iter().map(|e| SymExpr::div(e, norm.clone())).collect();
                    q_cols.push(qj);
                }
                let mut q_flat = vec![SymExpr::zero(); m * n];
                for i in 0..m {
                    for j in 0..n {
                        q_flat[i * n + j] = q_cols[j][i].clone();
                    }
                }
                Ok((
                    Matrix { rows: m, cols: n, data: MatrixData::Symbolic(q_flat) },
                    Matrix { rows: n, cols: n, data: MatrixData::Symbolic(r_mat) },
                ))
            }
        }
    }

    // 17. cholesky
    pub fn cholesky(&self) -> VmResult<Matrix> {
        if !self.is_square() {
            return Err(VecMatrixError::DimensionError(
                "Cholesky decomposition only for square matrices".into(),
            ));
        }
        let n = self.rows;
        match &self.data {
            MatrixData::Numerical(a) => {
                if !self.is_hermitian(1e-10) {
                    return Err(VecMatrixError::ValueError(
                        "Matrix must be positive definite for Cholesky decomposition".into(),
                    ));
                }
                let mut l = vec![C64::ZERO; n * n];
                for i in 0..n {
                    for j in 0..=i {
                        let mut sum = C64::ZERO;
                        for k in 0..j {
                            sum += l[i * n + k] * l[j * n + k].conj();
                        }
                        if i == j {
                            let diag = a[i * n + i] - sum;
                            if diag.re <= 1e-12 || diag.im.abs() > 1e-9 {
                                return Err(VecMatrixError::ValueError(
                                    "Matrix must be positive definite for Cholesky decomposition".into(),
                                ));
                            }
                            l[i * n + j] = C64::from_real(diag.re.sqrt());
                        } else {
                            l[i * n + j] = (a[i * n + j] - sum) / l[j * n + j];
                        }
                    }
                }
                Ok(Matrix { rows: n, cols: n, data: MatrixData::Numerical(l) })
            }
            MatrixData::Symbolic(a) => {
                let mut l = vec![SymExpr::zero(); n * n];
                for i in 0..n {
                    for j in 0..=i {
                        let mut sum = SymExpr::zero();
                        for k in 0..j {
                            sum = SymExpr::add(sum, SymExpr::mul(l[i * n + k].clone(), l[j * n + k].clone()));
                        }
                        let diff = SymExpr::sub(a[i * n + j].clone(), sum);
                        if i == j {
                            l[i * n + j] = SymExpr::sqrt(diff);
                        } else {
                            l[i * n + j] = SymExpr::div(diff, l[j * n + j].clone());
                        }
                    }
                }
                Ok(Matrix { rows: n, cols: n, data: MatrixData::Symbolic(l) })
            }
        }
    }

    // 18. svd (One-sided complex Jacobi SVD -> thin U (m x k), s (k), Vh (k x n))
    pub fn svd(&self) -> VmResult<(Matrix, Vec<f64>, Matrix)> {
        if self.is_symbolic() {
            return Err(VecMatrixError::NotImplemented("SVD not available in symbolic mode".into()));
        }
        let m = self.rows;
        let n = self.cols;
        if m < n {
            // Compute SVD of A^H = U_h * S * V_h^H => A = V_h * S * U_h^H
            let ah = self.adjoint();
            let (uh, s, vh_h) = ah.svd()?;
            let u = vh_h.adjoint();
            let vh = uh.adjoint();
            return Ok((u, s, vh));
        }

        // Now m >= n. Work on columns of B = A (m x n), accumulate right unitary V (n x n).
        let a = self.num_slice()?;
        let mut b = a.to_vec();
        let mut v = vec![C64::ZERO; n * n];
        for i in 0..n {
            v[i * n + i] = C64::ONE;
        }

        let max_sweeps = 60;
        for _ in 0..max_sweeps {
            let mut max_off = 0.0_f64;
            for p in 0..n {
                for q in (p + 1)..n {
                    let mut app = 0.0_f64;
                    let mut aqq = 0.0_f64;
                    let mut apq = C64::ZERO;
                    for i in 0..m {
                        let bp = b[i * n + p];
                        let bq = b[i * n + q];
                        app += bp.norm_sq();
                        aqq += bq.norm_sq();
                        apq += bp.conj() * bq;
                    }
                    let off = apq.abs();
                    if off <= 1e-14 * (app * aqq).sqrt().max(1e-30) {
                        continue;
                    }
                    if off > max_off {
                        max_off = off;
                    }
                    // Phase factor to make apq real positive: e^{i phi} = apq / |apq|
                    let phase = apq / off;
                    let tau = (aqq - app) / (2.0 * off);
                    let t = if tau >= 0.0 {
                        1.0 / (tau + (1.0 + tau * tau).sqrt())
                    } else {
                        -1.0 / (-tau + (1.0 + tau * tau).sqrt())
                    };
                    let c = 1.0 / (1.0 + t * t).sqrt();
                    let s = t * c;
                    let s_pos = phase * s;
                    let s_neg = phase.conj() * s;

                    // Rotate columns p, q of B
                    for i in 0..m {
                        let bp = b[i * n + p];
                        let bq = b[i * n + q];
                        b[i * n + p] = bp * c - bq * s_neg;
                        b[i * n + q] = bp * s_pos + bq * c;
                    }
                    // Rotate columns p, q of V
                    for i in 0..n {
                        let vp = v[i * n + p];
                        let vq = v[i * n + q];
                        v[i * n + p] = vp * c - vq * s_neg;
                        v[i * n + q] = vp * s_pos + vq * c;
                    }
                }
            }
            if max_off < 1e-14 {
                break;
            }
        }

        // Extract singular values and sort descending
        let mut pairs: Vec<(f64, usize)> = (0..n)
            .map(|j| {
                let norm = (0..m).map(|i| b[i * n + j].norm_sq()).sum::<f64>().sqrt();
                (norm, j)
            })
            .collect();
        pairs.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));

        let mut sigma = Vec::with_capacity(n);
        let mut u_data = vec![C64::ZERO; m * n];
        let mut vh_data = vec![C64::ZERO; n * n];
        for (new_j, &(s_val, old_j)) in pairs.iter().enumerate() {
            sigma.push(s_val);
            if s_val > 1e-14 {
                for i in 0..m {
                    u_data[i * n + new_j] = b[i * n + old_j] / s_val;
                }
            }
            for i in 0..n {
                vh_data[new_j * n + i] = v[i * n + old_j].conj();
            }
        }

        Ok((
            Matrix { rows: m, cols: n, data: MatrixData::Numerical(u_data) },
            sigma,
            Matrix { rows: n, cols: n, data: MatrixData::Numerical(vh_data) },
        ))
    }

    // 19. rank
    pub fn rank(&self) -> VmResult<usize> {
        match &self.data {
            MatrixData::Numerical(_) => {
                let (_, s, _) = self.svd()?;
                let s_max = s.first().copied().unwrap_or(0.0);
                let tol = s_max * (self.rows.max(self.cols) as f64) * 1e-12;
                Ok(s.iter().filter(|&&sv| sv > tol.max(1e-12)).count())
            }
            MatrixData::Symbolic(_) => {
                let (_, pivots) = self.rref_sym();
                Ok(pivots.len())
            }
        }
    }

    // 20. pseudoinverse (Moore-Penrose via SVD)
    pub fn pseudoinverse(&self) -> VmResult<Matrix> {
        if self.is_symbolic() {
            return Err(VecMatrixError::NotImplemented(
                "Pseudoinverse not available in symbolic mode".into(),
            ));
        }
        let (u, s, vh) = self.svd()?;
        let s_max = s.first().copied().unwrap_or(0.0);
        let tol = s_max * (self.rows.max(self.cols) as f64) * 1e-12;
        let k = s.len();
        // A+ = V * Sigma^+ * U^H
        let v = vh.adjoint();
        let uh = u.adjoint();
        let mut out = vec![C64::ZERO; self.cols * self.rows];
        for i in 0..self.cols {
            for j in 0..self.rows {
                let mut sum = C64::ZERO;
                for (p, &sp) in s.iter().enumerate().take(k) {
                    if sp > tol.max(1e-14) {
                        sum += v.get_num(i, p) * (uh.get_num(p, j) / sp);
                    }
                }
                out[i * self.rows + j] = sum;
            }
        }
        Ok(Matrix { rows: self.cols, cols: self.rows, data: MatrixData::Numerical(out) })
    }

    // 21. solve
    pub fn solve(&self, b: SolveArg<'_>) -> VmResult<SolveOutput> {
        if !self.is_square() {
            return Err(VecMatrixError::DimensionError("solve requires a square matrix".into()));
        }
        let n = self.rows;
        match b {
            SolveArg::Vector(bv) => {
                self.check_mode(bv.is_symbolic(), "solve")?;
                if n != bv.len() {
                    return Err(VecMatrixError::DimensionError(format!(
                        "Matrix rows ({}) must match vector length ({})",
                        n, bv.len()
                    )));
                }
                match (&self.data, &bv.data) {
                    (MatrixData::Numerical(_), VectorData::Numerical(bvals)) => {
                        let (perm, l, u, _) = self.lu_pivoted_num()?;
                        // Forward substitution: L y = P b
                        let mut y = vec![C64::ZERO; n];
                        for i in 0..n {
                            let mut s = bvals[perm[i]];
                            for (j, &yj) in y.iter().enumerate().take(i) {
                                s -= l.get_num(i, j) * yj;
                            }
                            y[i] = s;
                        }
                        // Back substitution: U x = y
                        let mut x = vec![C64::ZERO; n];
                        for i in (0..n).rev() {
                            let diag = u.get_num(i, i);
                            if diag.abs() < 1e-12 {
                                return Err(VecMatrixError::SingularMatrixError(
                                    "Matrix is singular".into(),
                                ));
                            }
                            let mut s = y[i];
                            for (j, &xj) in x.iter().enumerate().skip(i + 1) {
                                s -= u.get_num(i, j) * xj;
                            }
                            x[i] = s / diag;
                        }
                        Ok(SolveOutput::Vector(Vector { data: VectorData::Numerical(x) }))
                    }
                    (MatrixData::Symbolic(_), VectorData::Symbolic(_)) => {
                        let inv = self.inverse()?;
                        match inv.multiply(MultiplyArg::Vector(bv))? {
                            MultiplyOutput::Vector(v) => Ok(SolveOutput::Vector(v)),
                            _ => unreachable!(),
                        }
                    }
                    _ => unreachable!(),
                }
            }
            SolveArg::Matrix(bm) => {
                self.check_mode(bm.is_symbolic(), "solve")?;
                if n != bm.rows {
                    return Err(VecMatrixError::DimensionError(format!(
                        "Matrix rows must match: {} vs {}",
                        n, bm.rows
                    )));
                }
                let inv = self.inverse()?;
                Ok(SolveOutput::Matrix(inv.matmul(bm)?))
            }
        }
    }

    // 22. lstsq
    pub fn lstsq(&self, b: &Vector) -> VmResult<Vector> {
        if self.is_symbolic() {
            return Err(VecMatrixError::NotImplemented(
                "Least squares not available in symbolic mode".into(),
            ));
        }
        self.check_mode(b.is_symbolic(), "lstsq")?;
        if self.rows != b.len() {
            return Err(VecMatrixError::DimensionError(format!(
                "Matrix rows ({}) must match vector length ({})",
                self.rows, b.len()
            )));
        }
        let pinv = self.pseudoinverse()?;
        match pinv.multiply(MultiplyArg::Vector(b))? {
            MultiplyOutput::Vector(v) => Ok(v),
            _ => unreachable!(),
        }
    }

    // 23. eigenvalues
    pub fn eigenvalues(&self) -> VmResult<Vec<Scalar>> {
        if !self.is_square() {
            return Err(VecMatrixError::DimensionError(
                "Eigenvalues only defined for square matrices".into(),
            ));
        }
        let n = self.rows;
        match &self.data {
            MatrixData::Numerical(_) => {
                if self.is_hermitian(1e-10) {
                    let (vals, _) = self.hermitian_jacobi()?;
                    Ok(vals.into_iter().map(|v| Scalar::Num(C64::from_real(v))).collect())
                } else {
                    let vals = self.qr_eigenvalues()?;
                    Ok(vals.into_iter().map(Scalar::Num).collect())
                }
            }
            MatrixData::Symbolic(a) => {
                if n == 1 {
                    return Ok(vec![Scalar::Sym(a[0].clone())]);
                }
                if n == 2 {
                    // lambda = (tr +- sqrt(tr^2 - 4*det)) / 2
                    let tr = SymExpr::add(a[0].clone(), a[3].clone());
                    let det = SymExpr::sub(
                        SymExpr::mul(a[0].clone(), a[3].clone()),
                        SymExpr::mul(a[1].clone(), a[2].clone()),
                    );
                    let disc = SymExpr::sub(
                        SymExpr::mul(tr.clone(), tr.clone()),
                        SymExpr::mul(SymExpr::num(4.0), det),
                    )
                    .expand()
                    .simplify();
                    let s = SymExpr::sqrt(disc);
                    let l1 = SymExpr::div(SymExpr::add(tr.clone(), s.clone()), SymExpr::num(2.0));
                    let l2 = SymExpr::div(SymExpr::sub(tr, s), SymExpr::num(2.0));
                    return Ok(vec![Scalar::Sym(l1), Scalar::Sym(l2)]);
                }
                // Check if triangular (diagonal entries are eigenvalues)
                let mut upper = true;
                let mut lower = true;
                for i in 0..n {
                    for j in 0..n {
                        if i > j && !a[i * n + j].is_zero() { upper = false; }
                        if i < j && !a[i * n + j].is_zero() { lower = false; }
                    }
                }
                if upper || lower {
                    return Ok((0..n).map(|i| Scalar::Sym(a[i * n + i].clone())).collect());
                }
                Err(VecMatrixError::NotImplemented(
                    "Symbolic eigenvalues in Rust edition support 1x1, 2x2, and triangular matrices; general n>=3 symbolic characteristic roots are not implemented".into(),
                ))
            }
        }
    }

    // 24. eigenvectors -> returns (eigenvalues, eigenvectors_as_columns_matrix)
    pub fn eigenvectors(&self) -> VmResult<(Vec<Scalar>, Matrix)> {
        if !self.is_square() {
            return Err(VecMatrixError::DimensionError(
                "Eigenvectors only defined for square matrices".into(),
            ));
        }
        let n = self.rows;
        match &self.data {
            MatrixData::Numerical(_) => {
                if self.is_hermitian(1e-10) {
                    let (vals, vecs) = self.hermitian_jacobi()?;
                    Ok((vals.into_iter().map(|v| Scalar::Num(C64::from_real(v))).collect(), vecs))
                } else {
                    let evals = self.qr_eigenvalues()?;
                    let mut vec_cols = vec![C64::ZERO; n * n];
                    for (col_idx, &lam) in evals.iter().enumerate() {
                        let ev = self.null_vector_for_eigenvalue(lam);
                        for i in 0..n {
                            vec_cols[i * n + col_idx] = ev[i];
                        }
                    }
                    Ok((
                        evals.into_iter().map(Scalar::Num).collect(),
                        Matrix { rows: n, cols: n, data: MatrixData::Numerical(vec_cols) },
                    ))
                }
            }
            MatrixData::Symbolic(_) => Err(VecMatrixError::NotImplemented(
                "Symbolic eigenvectors are not implemented in the Rust edition; use numerical mode or Python/SymPy".into(),
            )),
        }
    }

    /// Hermitian complex Jacobi eigensolver -> exact real eigenvalues & unitary eigenvector columns.
    fn hermitian_jacobi(&self) -> VmResult<(Vec<f64>, Matrix)> {
        let n = self.rows;
        let mut a = self.num_slice()?.to_vec();
        let mut v = vec![C64::ZERO; n * n];
        for i in 0..n {
            v[i * n + i] = C64::ONE;
        }
        for _ in 0..80 {
            let mut max_off = 0.0_f64;
            for p in 0..n {
                for q in (p + 1)..n {
                    let apq = a[p * n + q];
                    let off = apq.abs();
                    if off > max_off {
                        max_off = off;
                    }
                    if off < 1e-14 {
                        continue;
                    }
                    let app = a[p * n + p].re;
                    let aqq = a[q * n + q].re;
                    let phase = apq / off;
                    let tau = (aqq - app) / (2.0 * off);
                    let t = if tau >= 0.0 {
                        1.0 / (tau + (1.0 + tau * tau).sqrt())
                    } else {
                        -1.0 / (-tau + (1.0 + tau * tau).sqrt())
                    };
                    let c = 1.0 / (1.0 + t * t).sqrt();
                    let s = t * c;
                    let sp = phase * s;
                    let sm = phase.conj() * s;

                    // Update rows/cols of A: A' = G^H A G
                    for k in 0..n {
                        if k != p && k != q {
                            let akp = a[k * n + p];
                            let akq = a[k * n + q];
                            let nkp = akp * c - akq * sm;
                            let nkq = akp * sp + akq * c;
                            a[k * n + p] = nkp;
                            a[p * n + k] = nkp.conj();
                            a[k * n + q] = nkq;
                            a[q * n + k] = nkq.conj();
                        }
                    }
                    a[p * n + p] = C64::from_real(app - t * off);
                    a[q * n + q] = C64::from_real(aqq + t * off);
                    a[p * n + q] = C64::ZERO;
                    a[q * n + p] = C64::ZERO;

                    for k in 0..n {
                        let vkp = v[k * n + p];
                        let vkq = v[k * n + q];
                        v[k * n + p] = vkp * c - vkq * sm;
                        v[k * n + q] = vkp * sp + vkq * c;
                    }
                }
            }
            if max_off < 1e-14 {
                break;
            }
        }
        let evals: Vec<f64> = (0..n).map(|i| a[i * n + i].re).collect();
        Ok((evals, Matrix { rows: n, cols: n, data: MatrixData::Numerical(v) }))
    }

    /// General complex shifted QR iteration with deflation (returns all n eigenvalues).
    fn qr_eigenvalues(&self) -> VmResult<Vec<C64>> {
        let n = self.rows;
        if n == 1 {
            return Ok(vec![self.get_num(0, 0)]);
        }
        if n == 2 {
            return Ok(eig2x2(self.get_num(0, 0), self.get_num(0, 1), self.get_num(1, 0), self.get_num(1, 1)));
        }
        // Reduce to upper Hessenberg first via Householder reflectors
        let mut h = self.num_slice()?.to_vec();
        for k in 0..(n.saturating_sub(2)) {
            let mut norm_sq = 0.0;
            for i in (k + 1)..n {
                norm_sq += h[i * n + k].norm_sq();
            }
            let norm_x = norm_sq.sqrt();
            if norm_x < 1e-15 {
                continue;
            }
            let x0 = h[(k + 1) * n + k];
            let alpha = if x0.abs() > 1e-15 {
                -(x0 / x0.abs()) * norm_x
            } else {
                C64::from_real(-norm_x)
            };
            let m = n - k - 1;
            let mut v = vec![C64::ZERO; m];
            v[0] = x0 - alpha;
            for i in 1..m {
                v[i] = h[(k + 1 + i) * n + k];
            }
            let v_ns: f64 = v.iter().map(|c| c.norm_sq()).sum();
            if v_ns < 1e-30 {
                continue;
            }
            let beta = 2.0 / v_ns;
            // Left apply: H[k+1..n, k..n] = (I - beta v v^H) H
            for j in k..n {
                let mut dot = C64::ZERO;
                for i in 0..m {
                    dot += v[i].conj() * h[(k + 1 + i) * n + j];
                }
                let f = dot * beta;
                for i in 0..m {
                    h[(k + 1 + i) * n + j] -= v[i] * f;
                }
            }
            // Right apply: H[0..n, k+1..n] = H (I - beta v v^H)
            for i in 0..n {
                let mut dot = C64::ZERO;
                for j in 0..m {
                    dot += h[i * n + (k + 1 + j)] * v[j];
                }
                let f = dot * beta;
                for j in 0..m {
                    h[i * n + (k + 1 + j)] -= f * v[j].conj();
                }
            }
        }

        // Shifted QR iteration with deflation on active size m
        let mut evals = Vec::with_capacity(n);
        let mut m = n;
        let mut iter_count = 0;
        while m > 0 {
            if m == 1 {
                evals.push(h[0]);
                break;
            }
            if m == 2 {
                let e2 = eig2x2(h[0], h[1], h[n], h[n + 1]);
                evals.extend(e2);
                break;
            }
            // Check deflation at bottom subdiagonal
            let sub = h[(m - 1) * n + (m - 2)].abs();
            let scale = h[(m - 2) * n + (m - 2)].abs() + h[(m - 1) * n + (m - 1)].abs();
            if sub <= 1e-13 * scale.max(1e-15) {
                evals.push(h[(m - 1) * n + (m - 1)]);
                m -= 1;
                iter_count = 0;
                continue;
            }
            // Wilkinson shift from bottom 2x2 block
            let e2 = eig2x2(
                h[(m - 2) * n + (m - 2)],
                h[(m - 2) * n + (m - 1)],
                h[(m - 1) * n + (m - 2)],
                h[(m - 1) * n + (m - 1)],
            );
            let br = h[(m - 1) * n + (m - 1)];
            let mut shift = if (e2[0] - br).abs() < (e2[1] - br).abs() { e2[0] } else { e2[1] };
            if iter_count > 0 && iter_count % 15 == 0 {
                // Exceptional shift to break symmetry cycles (e.g. permutation matrices)
                shift = C64::new(0.75 * sub, 0.43 * sub + 0.17);
            }
            // Build m x m submatrix H_m - shift*I, do QR, set H_m = R*Q + shift*I
            let mut sub_flat = vec![C64::ZERO; m * m];
            for i in 0..m {
                for j in 0..m {
                    sub_flat[i * m + j] = h[i * n + j];
                }
                sub_flat[i * m + i] -= shift;
            }
            let sub_mat = Matrix { rows: m, cols: m, data: MatrixData::Numerical(sub_flat) };
            let (q, r) = sub_mat.qr()?;
            let rq = r.matmul(&q)?;
            for i in 0..m {
                for j in 0..m {
                    let mut val = rq.get_num(i, j);
                    if i == j {
                        val += shift;
                    }
                    h[i * n + j] = val;
                }
            }
            iter_count += 1;
            if iter_count > 400 {
                evals.push(h[(m - 1) * n + (m - 1)]);
                m -= 1;
                iter_count = 0;
            }
        }
        Ok(evals)
    }

    fn null_vector_for_eigenvalue(&self, lam: C64) -> Vec<C64> {
        let n = self.rows;
        let mut shifted = self.num_slice().unwrap().to_vec();
        for i in 0..n {
            shifted[i * n + i] -= lam;
        }
        let m = Matrix { rows: n, cols: n, data: MatrixData::Numerical(shifted) };
        if let Ok((_, _, vh)) = m.svd() {
            // Last row of Vh conjugated is the right singular vector for smallest singular value
            let mut v = vec![C64::ZERO; n];
            let mut norm_sq = 0.0;
            for (j, slot) in v.iter_mut().enumerate() {
                let val = vh.get_num(n - 1, j).conj();
                *slot = val;
                norm_sq += val.norm_sq();
            }
            let norm = norm_sq.sqrt();
            if norm > 1e-15 {
                for x in &mut v {
                    *x = *x / norm;
                }
            }
            return v;
        }
        let mut v = vec![C64::ZERO; n];
        v[0] = C64::ONE;
        v
    }

    // 25. nullspace
    pub fn nullspace(&self) -> VmResult<Vec<Vector>> {
        match &self.data {
            MatrixData::Numerical(_) => {
                // Full right singular vectors via SVD of A^H if m < n, or SVD of A if m >= n
                let m = self.rows;
                let n = self.cols;
                let (_, s, vh) = if m >= n {
                    self.svd()?
                } else {
                    // Pad A with zero rows to n x n so Vh is full n x n
                    let mut padded = vec![C64::ZERO; n * n];
                    let a = self.num_slice()?;
                    for i in 0..m {
                        for j in 0..n {
                            padded[i * n + j] = a[i * n + j];
                        }
                    }
                    let pm = Matrix { rows: n, cols: n, data: MatrixData::Numerical(padded) };
                    pm.svd()?
                };
                let s_max = s.first().copied().unwrap_or(0.0);
                let tol = (s_max * (m.max(n) as f64) * 1e-12).max(1e-10);
                let mut basis = Vec::new();
                for i in 0..n {
                    if i >= s.len() || s[i] <= tol {
                        let row: Vec<C64> = (0..n).map(|j| vh.get_num(i, j).conj()).collect();
                        basis.push(Vector { data: VectorData::Numerical(row) });
                    }
                }
                Ok(basis)
            }
            MatrixData::Symbolic(_) => {
                let (rref, pivots) = self.rref_sym();
                let n = self.cols;
                let mut basis = Vec::new();
                for free_col in 0..n {
                    if pivots.contains(&free_col) {
                        continue;
                    }
                    let mut vec = vec![SymExpr::zero(); n];
                    vec[free_col] = SymExpr::one();
                    for (row_idx, &piv_col) in pivots.iter().enumerate() {
                        vec[piv_col] = SymExpr::neg(rref[row_idx * n + free_col].clone());
                    }
                    basis.push(Vector { data: VectorData::Symbolic(vec) });
                }
                Ok(basis)
            }
        }
    }

    // 26. columnspace
    pub fn columnspace(&self) -> VmResult<Vec<Vector>> {
        match &self.data {
            MatrixData::Numerical(_) => {
                let (u, s, _) = self.svd()?;
                let s_max = s.first().copied().unwrap_or(0.0);
                let tol = s_max * (self.rows.max(self.cols) as f64) * 1e-12;
                let r = s.iter().filter(|&&sv| sv > tol.max(1e-12)).count();
                let mut basis = Vec::with_capacity(r);
                for j in 0..r {
                    let col: Vec<C64> = (0..self.rows).map(|i| u.get_num(i, j)).collect();
                    basis.push(Vector { data: VectorData::Numerical(col) });
                }
                Ok(basis)
            }
            MatrixData::Symbolic(a) => {
                let (_, pivots) = self.rref_sym();
                let mut basis = Vec::with_capacity(pivots.len());
                for &col in &pivots {
                    let v: Vec<SymExpr> = (0..self.rows).map(|i| a[i * self.cols + col].clone()).collect();
                    basis.push(Vector { data: VectorData::Symbolic(v) });
                }
                Ok(basis)
            }
        }
    }

    // 27. rowspace
    pub fn rowspace(&self) -> VmResult<Vec<Vector>> {
        self.transpose().columnspace()
    }

    // 28. condition_number
    pub fn condition_number(&self, ord: CondOrder) -> VmResult<f64> {
        if self.is_symbolic() {
            return Err(VecMatrixError::NotImplemented(
                "Condition number not available in symbolic mode".into(),
            ));
        }
        match ord {
            CondOrder::Two => {
                let (_, s, _) = self.svd()?;
                let s_max = s.first().copied().unwrap_or(0.0);
                let s_min = s.last().copied().unwrap_or(0.0);
                if s_min < 1e-15 {
                    Ok(f64::INFINITY)
                } else {
                    Ok(s_max / s_min)
                }
            }
            CondOrder::Fro => {
                let inv = self.inverse()?;
                let n1 = match self.frobenius_norm()? {
                    Scalar::Num(c) => c.re,
                    _ => unreachable!(),
                };
                let n2 = match inv.frobenius_norm()? {
                    Scalar::Num(c) => c.re,
                    _ => unreachable!(),
                };
                Ok(n1 * n2)
            }
            CondOrder::One => {
                let inv = self.inverse()?;
                Ok(self.mat_norm_1() * inv.mat_norm_1())
            }
            CondOrder::Inf => {
                let inv = self.inverse()?;
                Ok(self.mat_norm_inf() * inv.mat_norm_inf())
            }
        }
    }

    pub fn mat_norm_1(&self) -> f64 {
        let a = self.num_slice().unwrap();
        let mut max_col = 0.0_f64;
        for j in 0..self.cols {
            let mut sum = 0.0;
            for i in 0..self.rows {
                sum += a[i * self.cols + j].abs();
            }
            if sum > max_col { max_col = sum; }
        }
        max_col
    }

    pub fn mat_norm_inf(&self) -> f64 {
        let a = self.num_slice().unwrap();
        let mut max_row = 0.0_f64;
        for i in 0..self.rows {
            let mut sum = 0.0;
            for j in 0..self.cols {
                sum += a[i * self.cols + j].abs();
            }
            if sum > max_row { max_row = sum; }
        }
        max_row
    }

    // 29. is_symmetric
    pub fn is_symmetric(&self, tol: f64) -> bool {
        if !self.is_square() {
            return false;
        }
        match &self.data {
            MatrixData::Numerical(a) => {
                for i in 0..self.rows {
                    for j in (i + 1)..self.cols {
                        if (a[i * self.cols + j] - a[j * self.cols + i]).abs() > tol {
                            return false;
                        }
                    }
                }
                true
            }
            MatrixData::Symbolic(a) => {
                for i in 0..self.rows {
                    for j in (i + 1)..self.cols {
                        if !SymExpr::sub(a[i * self.cols + j].clone(), a[j * self.cols + i].clone())
                            .expand()
                            .is_zero()
                        {
                            return false;
                        }
                    }
                }
                true
            }
        }
    }

    // 30. is_hermitian
    pub fn is_hermitian(&self, tol: f64) -> bool {
        if !self.is_square() {
            return false;
        }
        match &self.data {
            MatrixData::Numerical(a) => {
                for i in 0..self.rows {
                    for j in i..self.cols {
                        if (a[i * self.cols + j] - a[j * self.cols + i].conj()).abs() > tol {
                            return false;
                        }
                    }
                }
                true
            }
            MatrixData::Symbolic(a) => {
                for i in 0..self.rows {
                    for j in i..self.cols {
                        let rhs = SymExpr::conjugate(a[j * self.cols + i].clone());
                        if !SymExpr::sub(a[i * self.cols + j].clone(), rhs).expand().is_zero() {
                            return false;
                        }
                    }
                }
                true
            }
        }
    }

    // 31. is_orthogonal (orthogonal / unitary: Q^H * Q = I)
    pub fn is_orthogonal(&self, tol: f64) -> bool {
        if !self.is_square() {
            return false;
        }
        let prod = match self.adjoint().matmul(self) {
            Ok(p) => p,
            Err(_) => return false,
        };
        let n = self.rows;
        match &prod.data {
            MatrixData::Numerical(p) => {
                for i in 0..n {
                    for j in 0..n {
                        let target = if i == j { C64::ONE } else { C64::ZERO };
                        if (p[i * n + j] - target).abs() > tol {
                            return false;
                        }
                    }
                }
                true
            }
            MatrixData::Symbolic(p) => {
                for i in 0..n {
                    for j in 0..n {
                        let target = if i == j { SymExpr::one() } else { SymExpr::zero() };
                        if !SymExpr::sub(p[i * n + j].clone(), target).expand().is_zero() {
                            return false;
                        }
                    }
                }
                true
            }
        }
    }

    // 32. is_positive_definite (Hermitian positive definite)
    pub fn is_positive_definite(&self) -> bool {
        if !self.is_square() || !self.is_hermitian(1e-10) {
            return false;
        }
        match &self.data {
            MatrixData::Numerical(_) => self.cholesky().is_ok(),
            MatrixData::Symbolic(_) => {
                // Evaluate if constant
                if let Ok(num) = self.to_numerical() {
                    num.is_positive_definite()
                } else {
                    false
                }
            }
        }
    }

    // 33. frobenius_norm
    pub fn frobenius_norm(&self) -> VmResult<Scalar> {
        match &self.data {
            MatrixData::Numerical(a) => {
                let s: f64 = a.iter().map(|c| c.norm_sq()).sum::<f64>().sqrt();
                Ok(Scalar::Num(C64::from_real(s)))
            }
            MatrixData::Symbolic(a) => {
                let terms: Vec<SymExpr> = a
                    .iter()
                    .map(|e| SymExpr::pow(SymExpr::abs(e.clone()), SymExpr::num(2.0)))
                    .collect();
                Ok(Scalar::Sym(SymExpr::sqrt(SymExpr::Add(terms).simplify())))
            }
        }
    }

    // 34. to_symbolic
    pub fn to_symbolic(&self) -> Matrix {
        match &self.data {
            MatrixData::Symbolic(_) => self.clone(),
            MatrixData::Numerical(a) => Matrix {
                rows: self.rows,
                cols: self.cols,
                data: MatrixData::Symbolic(
                    a.iter()
                        .map(|c| {
                            if c.is_real(1e-12) {
                                SymExpr::num(c.re)
                            } else {
                                SymExpr::add(
                                    SymExpr::num(c.re),
                                    SymExpr::mul(SymExpr::num(c.im), SymExpr::sym("I")),
                                )
                            }
                        })
                        .collect(),
                ),
            },
        }
    }

    // 35. to_numerical
    pub fn to_numerical(&self) -> VmResult<Matrix> {
        match &self.data {
            MatrixData::Numerical(_) => Ok(self.clone()),
            MatrixData::Symbolic(a) => {
                let mut out = Vec::with_capacity(a.len());
                for e in a {
                    out.push(e.try_eval_c64()?);
                }
                Ok(Matrix {
                    rows: self.rows,
                    cols: self.cols,
                    data: MatrixData::Numerical(out),
                })
            }
        }
    }

    // 36. to_list
    pub fn to_list(&self) -> Vec<Vec<Scalar>> {
        let mut rows_out = Vec::with_capacity(self.rows);
        for i in 0..self.rows {
            let mut row = Vec::with_capacity(self.cols);
            for j in 0..self.cols {
                match &self.data {
                    MatrixData::Numerical(a) => row.push(Scalar::Num(a[i * self.cols + j])),
                    MatrixData::Symbolic(a) => row.push(Scalar::Sym(a[i * self.cols + j].clone())),
                }
            }
            rows_out.push(row);
        }
        rows_out
    }

    /// Symbolic RREF helper for rank, nullspace, columnspace.
    fn rref_sym(&self) -> (Vec<SymExpr>, Vec<usize>) {
        let m = self.rows;
        let n = self.cols;
        let mut mat = match &self.data {
            MatrixData::Symbolic(a) => a.clone(),
            MatrixData::Numerical(_) => unreachable!(),
        };
        let mut pivots = Vec::new();
        let mut lead = 0;
        for r in 0..m {
            if lead >= n {
                break;
            }
            let mut i = r;
            while mat[i * n + lead].expand().is_zero() {
                i += 1;
                if i == m {
                    i = r;
                    lead += 1;
                    if lead == n {
                        return (mat, pivots);
                    }
                }
            }
            if i != r {
                for c in 0..n {
                    mat.swap(i * n + c, r * n + c);
                }
            }
            let lv = mat[r * n + lead].clone();
            for c in 0..n {
                mat[r * n + c] = SymExpr::div(mat[r * n + c].clone(), lv.clone()).simplify();
            }
            for row in 0..m {
                if row != r {
                    let factor = mat[row * n + lead].clone();
                    if !factor.is_zero() {
                        for c in 0..n {
                            mat[row * n + c] = SymExpr::sub(
                                mat[row * n + c].clone(),
                                SymExpr::mul(factor.clone(), mat[r * n + c].clone()),
                            )
                            .expand()
                            .simplify();
                        }
                    }
                }
            }
            pivots.push(lead);
            lead += 1;
        }
        (mat, pivots)
    }
}

fn sym_minor(a: &[SymExpr], n: usize, skip_r: usize, skip_c: usize) -> Vec<SymExpr> {
    let mut out = Vec::with_capacity((n - 1) * (n - 1));
    for i in 0..n {
        if i == skip_r { continue; }
        for j in 0..n {
            if j == skip_c { continue; }
            out.push(a[i * n + j].clone());
        }
    }
    out
}

fn sym_det(a: &[SymExpr], n: usize) -> SymExpr {
    if n == 1 {
        return a[0].clone();
    }
    if n == 2 {
        return SymExpr::sub(
            SymExpr::mul(a[0].clone(), a[3].clone()),
            SymExpr::mul(a[1].clone(), a[2].clone()),
        );
    }
    let mut acc = SymExpr::zero();
    for j in 0..n {
        if a[j].is_zero() {
            continue;
        }
        let minor = sym_minor(a, n, 0, j);
        let term = SymExpr::mul(a[j].clone(), sym_det(&minor, n - 1));
        if j % 2 == 0 {
            acc = SymExpr::add(acc, term);
        } else {
            acc = SymExpr::sub(acc, term);
        }
    }
    acc.simplify()
}

fn eig2x2(a: C64, b: C64, c: C64, d: C64) -> Vec<C64> {
    let tr = a + d;
    let det = a * d - b * c;
    let disc = (tr * tr - det * 4.0).sqrt();
    vec![(tr + disc) / 2.0, (tr - disc) / 2.0]
}
