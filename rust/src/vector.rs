//! Vector class (numerical complex64 & symbolic) — all 14 public methods.

use crate::complex::C64;
use crate::error::{VecMatrixError, VmResult};
use crate::symbolic::SymExpr;
use std::fmt;

#[derive(Debug, Clone, PartialEq)]
pub enum Scalar {
    Num(C64),
    Sym(SymExpr),
}

impl fmt::Display for Scalar {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Scalar::Num(c) => write!(f, "{}", c),
            Scalar::Sym(s) => write!(f, "{}", s),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NormOrder {
    L2,
    L1,
    Inf,
    NegInf,
    P(i32),
}

#[derive(Debug, Clone, PartialEq)]
pub enum VectorData {
    Numerical(Vec<C64>),
    Symbolic(Vec<SymExpr>),
}

#[derive(Debug, Clone, PartialEq)]
pub struct Vector {
    pub data: VectorData,
}

impl Vector {
    pub fn from_reals(vals: Vec<f64>) -> VmResult<Self> {
        if vals.is_empty() {
            return Err(VecMatrixError::ValueError("Vector data cannot be empty".into()));
        }
        Ok(Self {
            data: VectorData::Numerical(vals.into_iter().map(C64::from_real).collect()),
        })
    }

    pub fn from_complex(vals: Vec<C64>) -> VmResult<Self> {
        if vals.is_empty() {
            return Err(VecMatrixError::ValueError("Vector data cannot be empty".into()));
        }
        Ok(Self {
            data: VectorData::Numerical(vals),
        })
    }

    pub fn from_symbolic(vals: Vec<SymExpr>) -> VmResult<Self> {
        if vals.is_empty() {
            return Err(VecMatrixError::ValueError("Vector data cannot be empty".into()));
        }
        Ok(Self {
            data: VectorData::Symbolic(vals.into_iter().map(|e| e.simplify()).collect()),
        })
    }

    pub fn is_symbolic(&self) -> bool {
        matches!(self.data, VectorData::Symbolic(_))
    }

    pub fn mode(&self) -> &'static str {
        if self.is_symbolic() { "symbolic" } else { "numerical" }
    }

    pub fn len(&self) -> usize {
        match &self.data {
            VectorData::Numerical(v) => v.len(),
            VectorData::Symbolic(v) => v.len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    fn check_mode(&self, other: &Vector, op: &str) -> VmResult<()> {
        if self.is_symbolic() != other.is_symbolic() {
            return Err(VecMatrixError::ModeError(format!(
                "Cannot perform {} between {} and {} modes",
                op,
                self.mode(),
                other.mode()
            )));
        }
        Ok(())
    }

    fn check_dims(&self, other: &Vector, op: &str) -> VmResult<()> {
        if self.len() != other.len() {
            return Err(VecMatrixError::DimensionError(format!(
                "Vector dimension mismatch for {}: {} vs {}",
                op,
                self.len(),
                other.len()
            )));
        }
        Ok(())
    }

    // 1. add
    pub fn add(&self, other: &Vector) -> VmResult<Vector> {
        self.check_mode(other, "add")?;
        self.check_dims(other, "addition")?;
        match (&self.data, &other.data) {
            (VectorData::Numerical(a), VectorData::Numerical(b)) => {
                Ok(Vector { data: VectorData::Numerical(a.iter().zip(b).map(|(x, y)| *x + *y).collect()) })
            }
            (VectorData::Symbolic(a), VectorData::Symbolic(b)) => {
                Ok(Vector { data: VectorData::Symbolic(a.iter().zip(b).map(|(x, y)| SymExpr::add(x.clone(), y.clone())).collect()) })
            }
            _ => unreachable!(),
        }
    }

    // 2. subtract
    pub fn subtract(&self, other: &Vector) -> VmResult<Vector> {
        self.check_mode(other, "subtract")?;
        self.check_dims(other, "subtraction")?;
        match (&self.data, &other.data) {
            (VectorData::Numerical(a), VectorData::Numerical(b)) => {
                Ok(Vector { data: VectorData::Numerical(a.iter().zip(b).map(|(x, y)| *x - *y).collect()) })
            }
            (VectorData::Symbolic(a), VectorData::Symbolic(b)) => {
                Ok(Vector { data: VectorData::Symbolic(a.iter().zip(b).map(|(x, y)| SymExpr::sub(x.clone(), y.clone())).collect()) })
            }
            _ => unreachable!(),
        }
    }

    // 3. scale
    pub fn scale(&self, scalar: Scalar) -> VmResult<Vector> {
        match (&self.data, scalar) {
            (VectorData::Numerical(a), Scalar::Num(s)) => {
                Ok(Vector { data: VectorData::Numerical(a.iter().map(|x| *x * s).collect()) })
            }
            (VectorData::Symbolic(a), Scalar::Sym(s)) => {
                Ok(Vector { data: VectorData::Symbolic(a.iter().map(|x| SymExpr::mul(x.clone(), s.clone())).collect()) })
            }
            (VectorData::Symbolic(a), Scalar::Num(s)) if s.is_real(1e-12) => {
                let se = SymExpr::num(s.re);
                Ok(Vector { data: VectorData::Symbolic(a.iter().map(|x| SymExpr::mul(x.clone(), se.clone())).collect()) })
            }
            _ => Err(VecMatrixError::ModeError("Scalar mode incompatible with vector mode".into())),
        }
    }

    // 4. dot (Hermitian vdot in numerical mode, bilinear in symbolic mode — matching Python)
    pub fn dot(&self, other: &Vector) -> VmResult<Scalar> {
        self.check_mode(other, "dot")?;
        self.check_dims(other, "dot product")?;
        match (&self.data, &other.data) {
            (VectorData::Numerical(a), VectorData::Numerical(b)) => {
                let mut sum = C64::ZERO;
                for (x, y) in a.iter().zip(b) {
                    sum += x.conj() * *y;
                }
                Ok(Scalar::Num(sum))
            }
            (VectorData::Symbolic(a), VectorData::Symbolic(b)) => {
                let terms: Vec<SymExpr> = a
                    .iter()
                    .zip(b)
                    .map(|(x, y)| SymExpr::mul(x.clone(), y.clone()))
                    .collect();
                Ok(Scalar::Sym(SymExpr::Add(terms).simplify()))
            }
            _ => unreachable!(),
        }
    }

    // 5. norm
    pub fn norm(&self, ord: NormOrder) -> VmResult<Scalar> {
        match &self.data {
            VectorData::Numerical(a) => {
                let val = match ord {
                    NormOrder::L2 => a.iter().map(|x| x.norm_sq()).sum::<f64>().sqrt(),
                    NormOrder::L1 => a.iter().map(|x| x.abs()).sum::<f64>(),
                    NormOrder::Inf => a.iter().map(|x| x.abs()).fold(0.0_f64, f64::max),
                    NormOrder::NegInf => a.iter().map(|x| x.abs()).fold(f64::INFINITY, f64::min),
                    NormOrder::P(p) => {
                        let pf = p as f64;
                        a.iter().map(|x| x.abs().powf(pf)).sum::<f64>().powf(1.0 / pf)
                    }
                };
                Ok(Scalar::Num(C64::from_real(val)))
            }
            VectorData::Symbolic(a) => match ord {
                NormOrder::L2 => {
                    let terms: Vec<SymExpr> = a
                        .iter()
                        .map(|x| SymExpr::mul(x.clone(), x.clone()))
                        .collect();
                    Ok(Scalar::Sym(SymExpr::sqrt(SymExpr::Add(terms).simplify())))
                }
                NormOrder::L1 => {
                    let terms: Vec<SymExpr> = a.iter().map(|x| SymExpr::abs(x.clone())).collect();
                    Ok(Scalar::Sym(SymExpr::Add(terms).simplify()))
                }
                NormOrder::Inf => {
                    let terms: Vec<SymExpr> = a.iter().map(|x| SymExpr::abs(x.clone())).collect();
                    Ok(Scalar::Sym(SymExpr::max(terms)))
                }
                _ => Err(VecMatrixError::ValueError(
                    "Symbolic mode only supports ord=None, 1, 2, or inf".into(),
                )),
            },
        }
    }

    // 6. cross (3D only)
    pub fn cross(&self, other: &Vector) -> VmResult<Vector> {
        self.check_mode(other, "cross")?;
        if self.len() != 3 || other.len() != 3 {
            return Err(VecMatrixError::DimensionError(
                "Cross product only defined for 3D vectors".into(),
            ));
        }
        match (&self.data, &other.data) {
            (VectorData::Numerical(a), VectorData::Numerical(b)) => Ok(Vector {
                data: VectorData::Numerical(vec![
                    a[1] * b[2] - a[2] * b[1],
                    a[2] * b[0] - a[0] * b[2],
                    a[0] * b[1] - a[1] * b[0],
                ]),
            }),
            (VectorData::Symbolic(a), VectorData::Symbolic(b)) => Ok(Vector {
                data: VectorData::Symbolic(vec![
                    SymExpr::sub(SymExpr::mul(a[1].clone(), b[2].clone()), SymExpr::mul(a[2].clone(), b[1].clone())),
                    SymExpr::sub(SymExpr::mul(a[2].clone(), b[0].clone()), SymExpr::mul(a[0].clone(), b[2].clone())),
                    SymExpr::sub(SymExpr::mul(a[0].clone(), b[1].clone()), SymExpr::mul(a[1].clone(), b[0].clone())),
                ]),
            }),
            _ => unreachable!(),
        }
    }

    // 7. normalize
    pub fn normalize(&self) -> VmResult<Vector> {
        let n = self.norm(NormOrder::L2)?;
        match (&self.data, n) {
            (VectorData::Numerical(a), Scalar::Num(nv)) => {
                if nv.abs() < 1e-12 {
                    return Err(VecMatrixError::ValueError("Cannot normalize zero vector".into()));
                }
                Ok(Vector {
                    data: VectorData::Numerical(a.iter().map(|x| *x / nv).collect()),
                })
            }
            (VectorData::Symbolic(a), Scalar::Sym(nv)) => {
                if nv.is_zero() {
                    return Err(VecMatrixError::ValueError("Cannot normalize zero vector".into()));
                }
                Ok(Vector {
                    data: VectorData::Symbolic(a.iter().map(|x| SymExpr::div(x.clone(), nv.clone())).collect()),
                })
            }
            _ => unreachable!(),
        }
    }

    // 8. project_onto
    pub fn project_onto(&self, other: &Vector) -> VmResult<Vector> {
        let num = self.dot(other)?;
        let den = other.dot(other)?;
        match (num, den) {
            (Scalar::Num(n), Scalar::Num(d)) => {
                if d.is_zero(1e-15) {
                    return Err(VecMatrixError::ValueError("Cannot project onto zero vector".into()));
                }
                other.scale(Scalar::Num(n / d))
            }
            (Scalar::Sym(n), Scalar::Sym(d)) => {
                if d.is_zero() {
                    return Err(VecMatrixError::ValueError("Cannot project onto zero vector".into()));
                }
                other.scale(Scalar::Sym(SymExpr::div(n, d)))
            }
            _ => unreachable!(),
        }
    }

    // 9. angle_between
    pub fn angle_between(&self, other: &Vector) -> VmResult<Scalar> {
        let d = self.dot(other)?;
        let n1 = self.norm(NormOrder::L2)?;
        let n2 = other.norm(NormOrder::L2)?;
        match (d, n1, n2) {
            (Scalar::Num(dv), Scalar::Num(a), Scalar::Num(b)) => {
                let denom = a.re * b.re;
                if denom < 1e-15 {
                    return Err(VecMatrixError::ValueError("Angle undefined for zero vector".into()));
                }
                let cos_val = (dv.re / denom).clamp(-1.0, 1.0);
                Ok(Scalar::Num(C64::from_real(cos_val.acos())))
            }
            (Scalar::Sym(dv), Scalar::Sym(a), Scalar::Sym(b)) => {
                Ok(Scalar::Sym(SymExpr::acos(SymExpr::div(dv, SymExpr::mul(a, b)))))
            }
            _ => unreachable!(),
        }
    }

    // 10. distance_to
    pub fn distance_to(&self, other: &Vector) -> VmResult<Scalar> {
        self.subtract(other)?.norm(NormOrder::L2)
    }

    // 11. is_orthogonal_to
    pub fn is_orthogonal_to(&self, other: &Vector, tol: f64) -> VmResult<bool> {
        match self.dot(other)? {
            Scalar::Num(v) => Ok(v.abs() < tol),
            Scalar::Sym(e) => Ok(e.expand().is_zero()),
        }
    }

    // 12. to_symbolic
    pub fn to_symbolic(&self) -> Vector {
        match &self.data {
            VectorData::Symbolic(_) => self.clone(),
            VectorData::Numerical(a) => Vector {
                data: VectorData::Symbolic(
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

    // 13. to_numerical
    pub fn to_numerical(&self) -> VmResult<Vector> {
        match &self.data {
            VectorData::Numerical(_) => Ok(self.clone()),
            VectorData::Symbolic(a) => {
                let mut vals = Vec::with_capacity(a.len());
                for expr in a {
                    vals.push(expr.try_eval_c64()?);
                }
                Ok(Vector {
                    data: VectorData::Numerical(vals),
                })
            }
        }
    }

    // 14. to_list
    pub fn to_list(&self) -> Vec<Scalar> {
        match &self.data {
            VectorData::Numerical(a) => a.iter().map(|c| Scalar::Num(*c)).collect(),
            VectorData::Symbolic(a) => a.iter().map(|e| Scalar::Sym(e.clone())).collect(),
        }
    }
}
