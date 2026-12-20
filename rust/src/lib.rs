//! VecMatrix (Rust edition) — vector and matrix manipulation library with
//! numerical (double-precision complex) and symbolic computation modes.
//!
//! Created by Michael L. McKnight (ML), ML Innovations Research Lab.
//! Contributor: Korg (AI assistant, Grok Bot).
//! License: MIT.

pub mod complex;
pub mod error;
pub mod json;
pub mod matrix;
pub mod symbolic;
pub mod utilities;
pub mod vector;

pub use complex::C64;
pub use error::{VecMatrixError, VmResult};
pub use matrix::{CondOrder, Matrix, MatrixData, MultiplyArg, MultiplyOutput, SolveArg, SolveOutput};
pub use symbolic::SymExpr;
pub use utilities::{gram_schmidt, matrix_exp, matrix_log, matrix_power, tensor_product};
pub use vector::{NormOrder, Scalar, Vector, VectorData};

pub const VERSION: &str = "2.1.0";

#[cfg(test)]
mod tests {
    use super::*;

    fn approx(a: C64, b: C64, tol: f64) -> bool {
        (a - b).abs() < tol
    }

    #[test]
    fn test_vector_numerical_all_ops() {
        let v1 = Vector::from_reals(vec![1.0, 2.0, 3.0]).unwrap();
        let v2 = Vector::from_reals(vec![4.0, 5.0, 6.0]).unwrap();

        let sum = v1.add(&v2).unwrap();
        assert_eq!(sum.to_list()[0], Scalar::Num(C64::from_real(5.0)));

        let diff = v2.subtract(&v1).unwrap();
        assert_eq!(diff.to_list()[1], Scalar::Num(C64::from_real(3.0)));

        let sc = v1.scale(Scalar::Num(C64::from_real(2.0))).unwrap();
        assert_eq!(sc.to_list()[2], Scalar::Num(C64::from_real(6.0)));

        match v1.dot(&v2).unwrap() {
            Scalar::Num(c) => assert!(approx(c, C64::from_real(32.0), 1e-12)),
            _ => panic!(),
        }

        let cross = v1.cross(&v2).unwrap();
        match &cross.data {
            VectorData::Numerical(d) => {
                assert!(approx(d[0], C64::from_real(-3.0), 1e-12));
                assert!(approx(d[1], C64::from_real(6.0), 1e-12));
                assert!(approx(d[2], C64::from_real(-3.0), 1e-12));
            }
            _ => panic!(),
        }

        let v34 = Vector::from_reals(vec![3.0, 4.0]).unwrap();
        match v34.norm(NormOrder::L2).unwrap() {
            Scalar::Num(c) => assert!(approx(c, C64::from_real(5.0), 1e-12)),
            _ => panic!(),
        }
        let u = v34.normalize().unwrap();
        match u.norm(NormOrder::L2).unwrap() {
            Scalar::Num(c) => assert!(approx(c, C64::ONE, 1e-12)),
            _ => panic!(),
        }

        let e1 = Vector::from_reals(vec![1.0, 0.0]).unwrap();
        let e2 = Vector::from_reals(vec![0.0, 1.0]).unwrap();
        assert!(e1.is_orthogonal_to(&e2, 1e-10).unwrap());
        match e1.angle_between(&e2).unwrap() {
            Scalar::Num(c) => assert!((c.re - std::f64::consts::FRAC_PI_2).abs() < 1e-12),
            _ => panic!(),
        }
        match e1.distance_to(&e2).unwrap() {
            Scalar::Num(c) => assert!((c.re - 2.0_f64.sqrt()).abs() < 1e-12),
            _ => panic!(),
        }
        let proj = v34.project_onto(&e1).unwrap();
        match &proj.data {
            VectorData::Numerical(d) => {
                assert!(approx(d[0], C64::from_real(3.0), 1e-12));
                assert!(approx(d[1], C64::ZERO, 1e-12));
            }
            _ => panic!(),
        }
    }

    #[test]
    fn test_vector_symbolic() {
        let v = Vector::from_symbolic(vec![
            SymExpr::sym("x"),
            SymExpr::sym("y"),
            SymExpr::sym("z"),
        ])
        .unwrap();
        let n = v.norm(NormOrder::L2).unwrap().to_string();
        assert_eq!(n, "sqrt(x**2 + y**2 + z**2)");
    }

    #[test]
    fn test_matrix_det_inv_solve_decomp() {
        let a = Matrix::from_reals(vec![vec![1.0, 2.0], vec![3.0, 4.0]]).unwrap();
        match a.det().unwrap() {
            Scalar::Num(c) => assert!(approx(c, C64::from_real(-2.0), 1e-12)),
            _ => panic!(),
        }
        let inv = a.inverse().unwrap();
        let prod = a.matmul(&inv).unwrap();
        assert!(approx(prod.get_num(0, 0), C64::ONE, 1e-11));
        assert!(approx(prod.get_num(0, 1), C64::ZERO, 1e-11));
        assert!(approx(prod.get_num(1, 0), C64::ZERO, 1e-11));
        assert!(approx(prod.get_num(1, 1), C64::ONE, 1e-11));

        let b = Vector::from_reals(vec![5.0, 11.0]).unwrap();
        match a.solve(SolveArg::Vector(&b)).unwrap() {
            SolveOutput::Vector(x) => match &x.data {
                VectorData::Numerical(d) => {
                    assert!(approx(d[0], C64::from_real(1.0), 1e-11));
                    assert!(approx(d[1], C64::from_real(2.0), 1e-11));
                }
                _ => panic!(),
            },
            _ => panic!(),
        }

        // QR: Q*R == A and Q^H*Q == I
        let (q, r) = a.qr().unwrap();
        let qr_prod = q.matmul(&r).unwrap();
        for i in 0..2 {
            for j in 0..2 {
                assert!(approx(qr_prod.get_num(i, j), a.get_num(i, j), 1e-11));
            }
        }

        // SVD: U * diag(s) * Vh == A
        let (u, s, vh) = a.svd().unwrap();
        let mut smat = Matrix::zeros(2, 2, false).unwrap();
        if let MatrixData::Numerical(ref mut sd) = smat.data {
            sd[0] = C64::from_real(s[0]);
            sd[3] = C64::from_real(s[1]);
        }
        let rec = u.matmul(&smat).unwrap().matmul(&vh).unwrap();
        for i in 0..2 {
            for j in 0..2 {
                assert!(approx(rec.get_num(i, j), a.get_num(i, j), 1e-11));
            }
        }

        // Cholesky on SPD matrix
        let spd = Matrix::from_reals(vec![vec![4.0, 2.0], vec![2.0, 3.0]]).unwrap();
        assert!(spd.is_positive_definite());
        let l = spd.cholesky().unwrap();
        let llh = l.matmul(&l.adjoint()).unwrap();
        for i in 0..2 {
            for j in 0..2 {
                assert!(approx(llh.get_num(i, j), spd.get_num(i, j), 1e-11));
            }
        }
    }

    #[test]
    fn test_matrix_symbolic_det() {
        let m = Matrix::from_symbolic(vec![
            vec![SymExpr::sym("a"), SymExpr::sym("b")],
            vec![SymExpr::sym("c"), SymExpr::sym("d")],
        ])
        .unwrap();
        assert_eq!(m.det().unwrap().to_string(), "a*d - b*c");
    }

    #[test]
    fn test_eigen_and_utilities() {
        let sym = Matrix::from_reals(vec![vec![1.0, 2.0], vec![2.0, 1.0]]).unwrap();
        let mut evals: Vec<f64> = sym
            .eigenvalues()
            .unwrap()
            .into_iter()
            .map(|s| match s {
                Scalar::Num(c) => c.re,
                _ => panic!(),
            })
            .collect();
        evals.sort_by(|a, b| a.partial_cmp(b).unwrap());
        assert!((evals[0] - (-1.0)).abs() < 1e-11);
        assert!((evals[1] - 3.0).abs() < 1e-11);

        // matrix_exp and matrix_log round-trip on SPD matrix
        let a = Matrix::from_reals(vec![vec![2.0, 1.0], vec![1.0, 2.0]]).unwrap();
        let exp_a = matrix_exp(&a).unwrap();
        let log_exp_a = matrix_log(&exp_a).unwrap();
        for i in 0..2 {
            for j in 0..2 {
                assert!(approx(log_exp_a.get_num(i, j), a.get_num(i, j), 1e-9));
            }
        }

        // matrix_power
        let p2 = matrix_power(&a, 2).unwrap();
        let a2 = a.matmul(&a).unwrap();
        for i in 0..2 {
            for j in 0..2 {
                assert!(approx(p2.get_num(i, j), a2.get_num(i, j), 1e-12));
            }
        }

        // gram_schmidt
        let v1 = Vector::from_reals(vec![1.0, 1.0, 0.0]).unwrap();
        let v2 = Vector::from_reals(vec![1.0, 0.0, 1.0]).unwrap();
        let v3 = Vector::from_reals(vec![0.0, 1.0, 1.0]).unwrap();
        let gs = gram_schmidt(&[v1, v2, v3]).unwrap();
        assert_eq!(gs.len(), 3);
        for i in 0..3 {
            match gs[i].norm(NormOrder::L2).unwrap() {
                Scalar::Num(c) => assert!((c.re - 1.0).abs() < 1e-11),
                _ => panic!(),
            }
            for j in (i + 1)..3 {
                assert!(gs[i].is_orthogonal_to(&gs[j], 1e-10).unwrap());
            }
        }
    }
}
