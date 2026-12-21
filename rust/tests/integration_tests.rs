use vecmatrix_rs::*;

fn approx(a: C64, b: C64, tol: f64) -> bool {
    (a - b).abs() < tol
}

#[test]
fn test_vector_complex_and_norms() {
    let v1 = Vector::from_complex(vec![C64::new(1.0, 1.0), C64::new(2.0, -1.0)]).unwrap();
    let v2 = Vector::from_complex(vec![C64::new(3.0, 0.0), C64::new(0.0, 2.0)]).unwrap();
    // Hermitian vdot: (1-i)*3 + (2+i)*2i = 3-3i + 4i-2 = 1 + i
    match v1.dot(&v2).unwrap() {
        Scalar::Num(c) => assert!(approx(c, C64::new(1.0, 1.0), 1e-12)),
        _ => panic!(),
    }
    let v = Vector::from_reals(vec![-3.0, 4.0]).unwrap();
    match v.norm(NormOrder::L1).unwrap() {
        Scalar::Num(c) => assert!(approx(c, C64::from_real(7.0), 1e-12)),
        _ => panic!(),
    }
    match v.norm(NormOrder::Inf).unwrap() {
        Scalar::Num(c) => assert!(approx(c, C64::from_real(4.0), 1e-12)),
        _ => panic!(),
    }
    match v.norm(NormOrder::NegInf).unwrap() {
        Scalar::Num(c) => assert!(approx(c, C64::from_real(3.0), 1e-12)),
        _ => panic!(),
    }
    // Mode conversions
    let sym = v.to_symbolic();
    assert!(sym.is_symbolic());
    let back = sym.to_numerical().unwrap();
    assert!(!back.is_symbolic());
    assert_eq!(back.to_list().len(), 2);
}

#[test]
fn test_vector_errors() {
    let v2 = Vector::from_reals(vec![1.0, 2.0]).unwrap();
    let v3 = Vector::from_reals(vec![1.0, 2.0, 3.0]).unwrap();
    let vs = Vector::from_symbolic(vec![SymExpr::sym("x"), SymExpr::sym("y")]).unwrap();
    assert!(matches!(v2.add(&v3), Err(VecMatrixError::DimensionError(_))));
    assert!(matches!(v2.cross(&v2), Err(VecMatrixError::DimensionError(_))));
    assert!(matches!(v2.add(&vs), Err(VecMatrixError::ModeError(_))));
    let z = Vector::from_reals(vec![0.0, 0.0]).unwrap();
    assert!(matches!(z.normalize(), Err(VecMatrixError::ValueError(_))));
}

#[test]
fn test_matrix_factories_and_predicates() {
    let id = Matrix::identity(3, false).unwrap();
    assert!(id.is_square());
    assert!(id.is_symmetric(1e-10));
    assert!(id.is_hermitian(1e-10));
    assert!(id.is_orthogonal(1e-10));
    assert!(id.is_positive_definite());

    let z = Matrix::zeros(2, 3, false).unwrap();
    assert!(!z.is_square());
    assert!(!z.is_symmetric(1e-10));
    assert_eq!(z.shape(), (2, 3));

    let o = Matrix::ones(2, 2, false).unwrap();
    match o.trace().unwrap() {
        Scalar::Num(c) => assert!(approx(c, C64::from_real(2.0), 1e-12)),
        _ => panic!(),
    }
    match o.frobenius_norm().unwrap() {
        Scalar::Num(c) => assert!(approx(c, C64::from_real(2.0), 1e-12)),
        _ => panic!(),
    }

    let r = Matrix::random_seeded(3, 3, -1.0, 1.0, 42).unwrap();
    assert_eq!(r.shape(), (3, 3));

    // Hermitian complex matrix
    let h = Matrix::from_complex(
        2,
        2,
        vec![C64::new(1.0, 0.0), C64::new(1.0, 1.0), C64::new(1.0, -1.0), C64::new(2.0, 0.0)],
    )
    .unwrap();
    assert!(h.is_hermitian(1e-10));
    assert!(!h.is_symmetric(1e-10));
    assert_eq!(h.adjoint(), h);
}

#[test]
fn test_rectangular_svd_pinv_lstsq_subspaces() {
    // Overdetermined system A x ≈ b
    let a = Matrix::from_reals(vec![vec![1.0, 1.0], vec![1.0, 2.0], vec![1.0, 3.0]]).unwrap();
    let b = Vector::from_reals(vec![1.0, 2.0, 2.0]).unwrap();
    let x = a.lstsq(&b).unwrap();
    // Exact least squares: intercept 2/3, slope 1/2
    match &x.data {
        VectorData::Numerical(d) => {
            assert!(approx(d[0], C64::from_real(2.0 / 3.0), 1e-10));
            assert!(approx(d[1], C64::from_real(0.5), 1e-10));
        }
        _ => panic!(),
    }
    // Moore-Penrose identity: A * A+ * A == A
    let pinv = a.pseudoinverse().unwrap();
    let rec = a.matmul(&pinv).unwrap().matmul(&a).unwrap();
    for i in 0..3 {
        for j in 0..2 {
            assert!(approx(rec.get_num(i, j), a.get_num(i, j), 1e-10));
        }
    }

    // Rank-deficient 2x3 matrix
    let rd = Matrix::from_reals(vec![vec![1.0, 2.0, 3.0], vec![2.0, 4.0, 6.0]]).unwrap();
    assert_eq!(rd.rank().unwrap(), 1);
    let ns = rd.nullspace().unwrap();
    assert_eq!(ns.len(), 2);
    for v in &ns {
        match rd.multiply(MultiplyArg::Vector(v)).unwrap() {
            MultiplyOutput::Vector(av) => match av.norm(NormOrder::L2).unwrap() {
                Scalar::Num(c) => assert!(c.abs() < 1e-10),
                _ => panic!(),
            },
            _ => panic!(),
        }
    }
    assert_eq!(rd.columnspace().unwrap().len(), 1);
    assert_eq!(rd.rowspace().unwrap().len(), 1);
}

#[test]
fn test_non_hermitian_complex_eigenvalues_and_cond() {
    // Rotation matrix by 90 deg: eigenvalues +i and -i
    let rot = Matrix::from_reals(vec![vec![0.0, -1.0], vec![1.0, 0.0]]).unwrap();
    assert!(rot.is_orthogonal(1e-10));
    let evals = rot.eigenvalues().unwrap();
    assert_eq!(evals.len(), 2);
    let has_pos_i = evals.iter().any(|e| matches!(e, Scalar::Num(c) if approx(*c, C64::I, 1e-10)));
    let has_neg_i = evals.iter().any(|e| matches!(e, Scalar::Num(c) if approx(*c, -C64::I, 1e-10)));
    assert!(has_pos_i && has_neg_i);

    // 3x3 non-symmetric matrix with eigenvalues 1, 2, 3
    let m = Matrix::from_reals(vec![
        vec![1.0, 2.0, 3.0],
        vec![0.0, 2.0, 4.0],
        vec![0.0, 0.0, 3.0],
    ])
    .unwrap();
    let (ev, vecs) = m.eigenvectors().unwrap();
    assert_eq!(ev.len(), 3);
    // Verify A * v_j == lambda_j * v_j
    for (j, evj) in ev.iter().enumerate() {
        let lam = match evj { Scalar::Num(c) => *c, _ => panic!() };
        let vj = Vector::from_complex((0..3).map(|i| vecs.get_num(i, j)).collect()).unwrap();
        let av = match m.multiply(MultiplyArg::Vector(&vj)).unwrap() {
            MultiplyOutput::Vector(v) => v,
            _ => panic!(),
        };
        let lv = vj.scale(Scalar::Num(lam)).unwrap();
        let diff = av.subtract(&lv).unwrap();
        match diff.norm(NormOrder::L2).unwrap() {
            Scalar::Num(c) => assert!(c.abs() < 1e-9, "residual {} for eig {}", c.abs(), lam),
            _ => panic!(),
        }
    }

    // Condition number
    let d = Matrix::from_reals(vec![vec![4.0, 0.0], vec![0.0, 2.0]]).unwrap();
    assert!((d.condition_number(CondOrder::Two).unwrap() - 2.0).abs() < 1e-12);
    assert!((d.condition_number(CondOrder::One).unwrap() - 2.0).abs() < 1e-12);
    assert!((d.condition_number(CondOrder::Inf).unwrap() - 2.0).abs() < 1e-12);
}

#[test]
fn test_symbolic_matrix_operations() {
    let m = Matrix::from_symbolic(vec![
        vec![SymExpr::sym("a"), SymExpr::sym("b")],
        vec![SymExpr::sym("c"), SymExpr::sym("d")],
    ])
    .unwrap();
    assert_eq!(m.det().unwrap().to_string(), "a*d - b*c");
    assert_eq!(m.trace().unwrap().to_string(), "a + d");
    let inv = m.inverse().unwrap();
    assert_eq!(inv.shape(), (2, 2));

    let v1 = Vector::from_symbolic(vec![SymExpr::sym("x"), SymExpr::sym("y")]).unwrap();
    let v2 = Vector::from_symbolic(vec![SymExpr::sym("a"), SymExpr::sym("b")]).unwrap();
    let tp = tensor_product(&v1, &v2).unwrap();
    assert_eq!(tp.shape(), (2, 2));
    assert_eq!(tp.get_sym(0, 0).to_string(), "a*x");

    let singular = Matrix::from_reals(vec![vec![1.0, 2.0], vec![2.0, 4.0]]).unwrap();
    assert!(matches!(singular.inverse(), Err(VecMatrixError::SingularMatrixError(_))));
}

#[test]
fn test_matrix_power_negative_and_zero() {
    let a = Matrix::from_reals(vec![vec![1.0, 2.0], vec![3.0, 4.0]]).unwrap();
    let p0 = matrix_power(&a, 0).unwrap();
    assert_eq!(p0, Matrix::identity(2, false).unwrap());
    let pm1 = matrix_power(&a, -1).unwrap();
    let inv = a.inverse().unwrap();
    for i in 0..2 {
        for j in 0..2 {
            assert!(approx(pm1.get_num(i, j), inv.get_num(i, j), 1e-11));
        }
    }
}

#[test]
fn test_lu_returns_p_l_u_with_exact_reconstruction() {
    for mat in [
        vec![vec![1.0, 2.0], vec![3.0, 4.0]],
        vec![vec![0.0, 1.0], vec![2.0, 3.0]],
        vec![vec![0.0, 2.0, 1.0], vec![1.0, 3.0, 2.0], vec![2.0, 1.0, 4.0]],
    ] {
        let a = Matrix::from_reals(mat).unwrap();
        let (p, l, u) = a.lu().unwrap();
        let rec = p.matmul(&l).unwrap().matmul(&u).unwrap();
        for i in 0..a.rows {
            for j in 0..a.cols {
                assert!(approx(rec.get_num(i, j), a.get_num(i, j), 1e-11));
            }
        }
    }
    // Symbolic LU with pivot swap
    let s = Matrix::from_symbolic(vec![
        vec![SymExpr::num(0.0), SymExpr::num(1.0)],
        vec![SymExpr::num(2.0), SymExpr::num(3.0)],
    ])
    .unwrap();
    let (ps, ls, us) = s.lu().unwrap();
    let recs = ps.matmul(&ls).unwrap().matmul(&us).unwrap();
    assert_eq!(recs.to_numerical().unwrap(), s.to_numerical().unwrap());
}

#[test]
fn test_nullspace_wide_zero_and_columnspace_rank_deficient() {
    // Wide 2x4 matrix of rank 2 -> nullity = 2
    let wide = Matrix::from_reals(vec![
        vec![1.0, 2.0, 3.0, 4.0],
        vec![0.0, 1.0, 2.0, 3.0],
    ])
    .unwrap();
    let ns = wide.nullspace().unwrap();
    assert_eq!(ns.len(), 2);
    for v in &ns {
        match wide.multiply(MultiplyArg::Vector(v)).unwrap() {
            MultiplyOutput::Vector(av) => match av.norm(NormOrder::L2).unwrap() {
                Scalar::Num(c) => assert!(c.abs() < 1e-10),
                _ => panic!(),
            },
            _ => panic!(),
        }
    }

    // Zero 2x3 matrix -> nullity = 3, columnspace = 0
    let z = Matrix::zeros(2, 3, false).unwrap();
    assert_eq!(z.nullspace().unwrap().len(), 3);
    assert_eq!(z.columnspace().unwrap().len(), 0);

    // Zero first column [[0, 1], [0, 2]] -> columnspace spanned by [1, 2]
    let zcol = Matrix::from_reals(vec![vec![0.0, 1.0], vec![0.0, 2.0]]).unwrap();
    let cs = zcol.columnspace().unwrap();
    assert_eq!(cs.len(), 1);
    let expected = Vector::from_reals(vec![1.0, 2.0]).unwrap().normalize().unwrap();
    let dot = match cs[0].dot(&expected).unwrap() {
        Scalar::Num(c) => c.abs(),
        _ => panic!(),
    };
    assert!((dot - 1.0).abs() < 1e-10);
}

#[test]
fn test_complex_unitary_and_hermitian_positive_definite() {
    // Complex unitary matrix: (1/sqrt(2)) * [[1, i], [i, 1]]
    let inv_s2 = 1.0 / 2.0_f64.sqrt();
    let u = Matrix::from_complex(
        2,
        2,
        vec![
            C64::new(inv_s2, 0.0),
            C64::new(0.0, inv_s2),
            C64::new(0.0, inv_s2),
            C64::new(inv_s2, 0.0),
        ],
    )
    .unwrap();
    assert!(u.is_orthogonal(1e-10));

    // Complex Hermitian positive-definite matrix: [[2, 1+i], [1-i, 3]] (det = 6 - 2 = 4 > 0)
    let hpd = Matrix::from_complex(
        2,
        2,
        vec![
            C64::new(2.0, 0.0),
            C64::new(1.0, 1.0),
            C64::new(1.0, -1.0),
            C64::new(3.0, 0.0),
        ],
    )
    .unwrap();
    assert!(hpd.is_hermitian(1e-10));
    assert!(hpd.is_positive_definite());

    // Non-Hermitian complex matrix must not be positive definite
    let non_h = Matrix::from_complex(
        2,
        2,
        vec![
            C64::new(2.0, 0.0),
            C64::new(1.0, 1.0),
            C64::new(1.0, 1.0),
            C64::new(3.0, 0.0),
        ],
    )
    .unwrap();
    assert!(!non_h.is_positive_definite());
}
