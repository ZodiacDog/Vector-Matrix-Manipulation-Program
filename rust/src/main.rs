//! VecMatrix CLI (Rust edition) — equivalent interface to the Python `vecmatrix` CLI.
//!
//! Usage:
//!   vecmatrix-rs <vector|matrix|utility> <operation> <json-args...> [--symbolic] [--format pretty|json|latex|plain] [--precision N]

use std::env;
use std::process;
use vecmatrix_rs::error::{VecMatrixError, VmResult};
use vecmatrix_rs::json::{parse_json, JsonValue};
use vecmatrix_rs::{
    gram_schmidt, matrix_exp, matrix_log, matrix_power, tensor_product, CondOrder, Matrix,
    MatrixData, MultiplyArg, MultiplyOutput, NormOrder, Scalar, SolveArg, SolveOutput, SymExpr,
    Vector, VectorData, VERSION,
};

enum CliResult {
    Bool(bool),
    Int(usize),
    Float(f64),
    Scalar(Scalar),
    Vector(Vector),
    Matrix(Matrix),
    VectorList(Vec<Vector>),
    ScalarList(Vec<Scalar>),
    MatrixPair(Matrix, Matrix),
    MatrixTriple(Matrix, Matrix, Matrix),
    Svd(Matrix, Vec<f64>, Matrix),
    Eigen(Vec<Scalar>, Matrix),
}

fn json_to_vector(val: &JsonValue, symbolic: bool) -> VmResult<Vector> {
    let arr = match val {
        JsonValue::Array(a) => a,
        _ => return Err(VecMatrixError::ParseError("Expected JSON array for vector".into())),
    };
    let auto_sym = symbolic || arr.iter().any(|x| matches!(x, JsonValue::String(s) if vecmatrix_rs::json::parse_complex_string(s).is_err()));
    if auto_sym {
        let mut out = Vec::with_capacity(arr.len());
        for item in arr {
            match item {
                JsonValue::Number(n) => out.push(SymExpr::num(*n)),
                JsonValue::String(s) => out.push(SymExpr::parse(s)?),
                _ => return Err(VecMatrixError::ParseError("Invalid symbolic vector element".into())),
            }
        }
        Vector::from_symbolic(out)
    } else {
        let mut out = Vec::with_capacity(arr.len());
        for item in arr {
            out.push(item.as_c64()?);
        }
        Vector::from_complex(out)
    }
}

fn json_to_matrix(val: &JsonValue, symbolic: bool) -> VmResult<Matrix> {
    let rows = match val {
        JsonValue::Array(a) => a,
        _ => return Err(VecMatrixError::ParseError("Expected 2D JSON array for matrix".into())),
    };
    if rows.is_empty() || !matches!(rows[0], JsonValue::Array(_)) {
        return Err(VecMatrixError::ParseError("Expected 2D JSON array for matrix".into()));
    }
    let auto_sym = symbolic
        || rows.iter().any(|r| {
            if let JsonValue::Array(cols) = r {
                cols.iter().any(|x| matches!(x, JsonValue::String(s) if vecmatrix_rs::json::parse_complex_string(s).is_err()))
            } else {
                false
            }
        });
    if auto_sym {
        let mut out = Vec::with_capacity(rows.len());
        for r in rows {
            let cols = match r {
                JsonValue::Array(c) => c,
                _ => return Err(VecMatrixError::ParseError("Invalid matrix row".into())),
            };
            let mut row = Vec::with_capacity(cols.len());
            for item in cols {
                match item {
                    JsonValue::Number(n) => row.push(SymExpr::num(*n)),
                    JsonValue::String(s) => row.push(SymExpr::parse(s)?),
                    _ => return Err(VecMatrixError::ParseError("Invalid symbolic matrix element".into())),
                }
            }
            out.push(row);
        }
        Matrix::from_symbolic(out)
    } else {
        let nrows = rows.len();
        let ncols = match &rows[0] {
            JsonValue::Array(c) => c.len(),
            _ => return Err(VecMatrixError::ParseError("Invalid matrix row".into())),
        };
        let mut flat = Vec::with_capacity(nrows * ncols);
        for r in rows {
            let cols = match r {
                JsonValue::Array(c) => c,
                _ => return Err(VecMatrixError::ParseError("Invalid matrix row".into())),
            };
            if cols.len() != ncols {
                return Err(VecMatrixError::DimensionError("Ragged matrix rows".into()));
            }
            for item in cols {
                flat.push(item.as_c64()?);
            }
        }
        Matrix::from_complex(nrows, ncols, flat)
    }
}

fn json_to_scalar(val: &JsonValue, symbolic: bool) -> VmResult<Scalar> {
    if symbolic {
        match val {
            JsonValue::Number(n) => Ok(Scalar::Sym(SymExpr::num(*n))),
            JsonValue::String(s) => Ok(Scalar::Sym(SymExpr::parse(s)?)),
            _ => Err(VecMatrixError::ParseError("Expected scalar".into())),
        }
    } else {
        Ok(Scalar::Num(val.as_c64()?))
    }
}

fn scalar_to_json(s: &Scalar) -> JsonValue {
    match s {
        Scalar::Num(c) => JsonValue::from_c64(*c),
        Scalar::Sym(e) => JsonValue::String(e.to_string()),
    }
}

fn vector_to_json(v: &Vector) -> JsonValue {
    let items: Vec<JsonValue> = match &v.data {
        VectorData::Numerical(a) => a.iter().map(|c| JsonValue::from_c64(*c)).collect(),
        VectorData::Symbolic(a) => a.iter().map(|e| JsonValue::String(e.to_string())).collect(),
    };
    JsonValue::Object(vec![
        ("type".into(), JsonValue::String("Vector".into())),
        ("mode".into(), JsonValue::String(v.mode().into())),
        ("data".into(), JsonValue::Array(items)),
    ])
}

fn matrix_to_json(m: &Matrix) -> JsonValue {
    let mut rows = Vec::with_capacity(m.rows);
    for i in 0..m.rows {
        let mut row = Vec::with_capacity(m.cols);
        for j in 0..m.cols {
            match &m.data {
                MatrixData::Numerical(a) => row.push(JsonValue::from_c64(a[i * m.cols + j])),
                MatrixData::Symbolic(a) => row.push(JsonValue::String(a[i * m.cols + j].to_string())),
            }
        }
        rows.push(JsonValue::Array(row));
    }
    JsonValue::Object(vec![
        ("type".into(), JsonValue::String("Matrix".into())),
        ("mode".into(), JsonValue::String(m.mode().into())),
        ("shape".into(), JsonValue::Array(vec![JsonValue::Number(m.rows as f64), JsonValue::Number(m.cols as f64)])),
        ("data".into(), JsonValue::Array(rows)),
    ])
}

fn format_result(res: &CliResult, fmt: &str, prec: usize) -> String {
    if fmt == "json" {
        let jv = match res {
            CliResult::Bool(b) => JsonValue::Bool(*b),
            CliResult::Int(i) => JsonValue::Number(*i as f64),
            CliResult::Float(f) => JsonValue::Number(*f),
            CliResult::Scalar(s) => scalar_to_json(s),
            CliResult::Vector(v) => vector_to_json(v),
            CliResult::Matrix(m) => matrix_to_json(m),
            CliResult::VectorList(vs) => JsonValue::Array(vs.iter().map(vector_to_json).collect()),
            CliResult::ScalarList(ss) => JsonValue::Array(ss.iter().map(scalar_to_json).collect()),
            CliResult::MatrixPair(a, b) => JsonValue::Array(vec![matrix_to_json(a), matrix_to_json(b)]),
            CliResult::MatrixTriple(a, b, c) => JsonValue::Array(vec![matrix_to_json(a), matrix_to_json(b), matrix_to_json(c)]),
            CliResult::Svd(u, s, vh) => JsonValue::Array(vec![
                matrix_to_json(u),
                JsonValue::Array(s.iter().map(|&v| JsonValue::Number(v)).collect()),
                matrix_to_json(vh),
            ]),
            CliResult::Eigen(evals, evecs) => JsonValue::Array(vec![
                JsonValue::Array(evals.iter().map(scalar_to_json).collect()),
                matrix_to_json(evecs),
            ]),
        };
        return jv.to_json_string();
    }

    if fmt == "latex" {
        return match res {
            CliResult::Matrix(m) => {
                let mut rows = Vec::new();
                for i in 0..m.rows {
                    let row: Vec<String> = (0..m.cols)
                        .map(|j| match &m.data {
                            MatrixData::Numerical(a) => a[i * m.cols + j].format_precision(prec),
                            MatrixData::Symbolic(a) => a[i * m.cols + j].to_string(),
                        })
                        .collect();
                    rows.push(row.join(" & "));
                }
                format!("\\begin{{bmatrix}} {} \\end{{bmatrix}}", rows.join(" \\\\ "))
            }
            CliResult::Vector(v) => {
                let elems: Vec<String> = match &v.data {
                    VectorData::Numerical(a) => a.iter().map(|c| c.format_precision(prec)).collect(),
                    VectorData::Symbolic(a) => a.iter().map(|e| e.to_string()).collect(),
                };
                format!("\\begin{{bmatrix}} {} \\end{{bmatrix}}", elems.join(" \\\\ "))
            }
            other => format_result(other, "pretty", prec),
        };
    }

    // pretty / plain
    match res {
        CliResult::Bool(b) => format!("{}", b),
        CliResult::Int(i) => format!("{}", i),
        CliResult::Float(f) => format!("{:.*}", prec, f),
        CliResult::Scalar(Scalar::Num(c)) => c.format_precision(prec),
        CliResult::Scalar(Scalar::Sym(e)) => e.to_string(),
        CliResult::Vector(v) => {
            let elems: Vec<String> = match &v.data {
                VectorData::Numerical(a) => a.iter().map(|c| c.format_precision(prec)).collect(),
                VectorData::Symbolic(a) => a.iter().map(|e| e.to_string()).collect(),
            };
            format!("[{}]", elems.join(", "))
        }
        CliResult::Matrix(m) => {
            let mut lines = Vec::new();
            for i in 0..m.rows {
                let row: Vec<String> = (0..m.cols)
                    .map(|j| match &m.data {
                        MatrixData::Numerical(a) => a[i * m.cols + j].format_precision(prec),
                        MatrixData::Symbolic(a) => a[i * m.cols + j].to_string(),
                    })
                    .collect();
                lines.push(format!("[{}]", row.join(", ")));
            }
            format!("[{}]", lines.join(",\n "))
        }
        CliResult::VectorList(vs) => {
            let parts: Vec<String> = vs.iter().map(|v| format_result(&CliResult::Vector(v.clone()), "pretty", prec)).collect();
            format!("[{}]", parts.join(", "))
        }
        CliResult::ScalarList(ss) => {
            let parts: Vec<String> = ss.iter().map(|s| format_result(&CliResult::Scalar(s.clone()), "pretty", prec)).collect();
            format!("[{}]", parts.join(", "))
        }
        CliResult::MatrixPair(a, b) => format!(
            "Part 1:\n{}\n\nPart 2:\n{}",
            format_result(&CliResult::Matrix(a.clone()), "pretty", prec),
            format_result(&CliResult::Matrix(b.clone()), "pretty", prec)
        ),
        CliResult::MatrixTriple(a, b, c) => format!(
            "Part 1:\n{}\n\nPart 2:\n{}\n\nPart 3:\n{}",
            format_result(&CliResult::Matrix(a.clone()), "pretty", prec),
            format_result(&CliResult::Matrix(b.clone()), "pretty", prec),
            format_result(&CliResult::Matrix(c.clone()), "pretty", prec)
        ),
        CliResult::Svd(u, s, vh) => {
            let sv: Vec<String> = s.iter().map(|x| format!("{:.*}", prec, x)).collect();
            format!(
                "U:\n{}\n\nSigma:\n[{}]\n\nVh:\n{}",
                format_result(&CliResult::Matrix(u.clone()), "pretty", prec),
                sv.join(", "),
                format_result(&CliResult::Matrix(vh.clone()), "pretty", prec)
            )
        }
        CliResult::Eigen(evals, evecs) => format!(
            "Eigenvalues:\n{}\n\nEigenvectors:\n{}",
            format_result(&CliResult::ScalarList(evals.clone()), "pretty", prec),
            format_result(&CliResult::Matrix(evecs.clone()), "pretty", prec)
        ),
    }
}

fn run_cli() -> VmResult<String> {
    let raw_args: Vec<String> = env::args().skip(1).collect();
    if raw_args.is_empty() || raw_args.iter().any(|a| a == "-h" || a == "--help") {
        return Ok(format!(
            "VecMatrix Rust CLI v{}\nUsage: vecmatrix-rs <vector|matrix|utility> <operation> <json-args...> [--symbolic] [--format pretty|json|latex|plain] [--precision N]",
            VERSION
        ));
    }
    if raw_args.iter().any(|a| a == "--version" || a == "-V") {
        return Ok(format!("vecmatrix-rs {}", VERSION));
    }

    let mut symbolic = false;
    let mut fmt = "pretty".to_string();
    let mut prec: usize = 6;
    let mut pos: Vec<String> = Vec::new();
    let mut i = 0;
    while i < raw_args.len() {
        match raw_args[i].as_str() {
            "--symbolic" | "-s" => { symbolic = true; i += 1; }
            "--format" | "-f" => {
                if i + 1 >= raw_args.len() { return Err(VecMatrixError::ValueError("Missing --format value".into())); }
                fmt = raw_args[i + 1].clone();
                i += 2;
            }
            "--precision" | "-p" => {
                if i + 1 >= raw_args.len() { return Err(VecMatrixError::ValueError("Missing --precision value".into())); }
                prec = raw_args[i + 1].parse().map_err(|_| VecMatrixError::ValueError("Invalid precision".into()))?;
                i += 2;
            }
            other => { pos.push(other.to_string()); i += 1; }
        }
    }

    if pos.len() < 2 {
        return Err(VecMatrixError::ValueError("Expected <type> <operation> <args...>".into()));
    }
    let kind = pos[0].as_str();
    let op = pos[1].as_str();
    let mut parsed = Vec::new();
    for a in &pos[2..] {
        parsed.push(parse_json(a)?);
    }

    let result = match kind {
        "vector" => match op {
            "norm" => CliResult::Scalar(json_to_vector(&parsed[0], symbolic)?.norm(NormOrder::L2)?),
            "normalize" => CliResult::Vector(json_to_vector(&parsed[0], symbolic)?.normalize()?),
            "add" => CliResult::Vector(json_to_vector(&parsed[0], symbolic)?.add(&json_to_vector(&parsed[1], symbolic)?)?),
            "subtract" => CliResult::Vector(json_to_vector(&parsed[0], symbolic)?.subtract(&json_to_vector(&parsed[1], symbolic)?)?),
            "scale" => {
                let v = json_to_vector(&parsed[0], symbolic)?;
                let s = json_to_scalar(&parsed[1], v.is_symbolic())?;
                CliResult::Vector(v.scale(s)?)
            }
            "dot" => CliResult::Scalar(json_to_vector(&parsed[0], symbolic)?.dot(&json_to_vector(&parsed[1], symbolic)?)?),
            "cross" => CliResult::Vector(json_to_vector(&parsed[0], symbolic)?.cross(&json_to_vector(&parsed[1], symbolic)?)?),
            "project_onto" => CliResult::Vector(json_to_vector(&parsed[0], symbolic)?.project_onto(&json_to_vector(&parsed[1], symbolic)?)?),
            "angle_between" => CliResult::Scalar(json_to_vector(&parsed[0], symbolic)?.angle_between(&json_to_vector(&parsed[1], symbolic)?)?),
            "distance_to" => CliResult::Scalar(json_to_vector(&parsed[0], symbolic)?.distance_to(&json_to_vector(&parsed[1], symbolic)?)?),
            "is_orthogonal_to" => CliResult::Bool(json_to_vector(&parsed[0], symbolic)?.is_orthogonal_to(&json_to_vector(&parsed[1], symbolic)?, 1e-10)?),
            _ => return Err(VecMatrixError::ValueError(format!("Unknown vector operation: {}", op))),
        },
        "matrix" => match op {
            "identity" => {
                let n = parsed[0].as_c64()?.re as usize;
                CliResult::Matrix(Matrix::identity(n, symbolic)?)
            }
            "zeros" => {
                let r = parsed[0].as_c64()?.re as usize;
                let c = parsed[1].as_c64()?.re as usize;
                CliResult::Matrix(Matrix::zeros(r, c, symbolic)?)
            }
            "ones" => {
                let r = parsed[0].as_c64()?.re as usize;
                let c = parsed[1].as_c64()?.re as usize;
                CliResult::Matrix(Matrix::ones(r, c, symbolic)?)
            }
            "random" => {
                let r = parsed[0].as_c64()?.re as usize;
                let c = parsed[1].as_c64()?.re as usize;
                CliResult::Matrix(Matrix::random(r, c, 0.0, 1.0)?)
            }
            "transpose" => CliResult::Matrix(json_to_matrix(&parsed[0], symbolic)?.transpose()),
            "conjugate" => CliResult::Matrix(json_to_matrix(&parsed[0], symbolic)?.conjugate()),
            "adjoint" => CliResult::Matrix(json_to_matrix(&parsed[0], symbolic)?.adjoint()),
            "det" => CliResult::Scalar(json_to_matrix(&parsed[0], symbolic)?.det()?),
            "trace" => CliResult::Scalar(json_to_matrix(&parsed[0], symbolic)?.trace()?),
            "rank" => CliResult::Int(json_to_matrix(&parsed[0], symbolic)?.rank()?),
            "inverse" => CliResult::Matrix(json_to_matrix(&parsed[0], symbolic)?.inverse()?),
            "pseudoinverse" => CliResult::Matrix(json_to_matrix(&parsed[0], symbolic)?.pseudoinverse()?),
            "eigenvalues" => CliResult::ScalarList(json_to_matrix(&parsed[0], symbolic)?.eigenvalues()?),
            "eigenvectors" => {
                let (ev, vecs) = json_to_matrix(&parsed[0], symbolic)?.eigenvectors()?;
                CliResult::Eigen(ev, vecs)
            }
            "svd" => {
                let (u, s, vh) = json_to_matrix(&parsed[0], symbolic)?.svd()?;
                CliResult::Svd(u, s, vh)
            }
            "qr" => {
                let (q, r) = json_to_matrix(&parsed[0], symbolic)?.qr()?;
                CliResult::MatrixPair(q, r)
            }
            "lu" => {
                let (p, l, u) = json_to_matrix(&parsed[0], symbolic)?.lu()?;
                CliResult::MatrixTriple(p, l, u)
            }
            "cholesky" => CliResult::Matrix(json_to_matrix(&parsed[0], symbolic)?.cholesky()?),
            "nullspace" => CliResult::VectorList(json_to_matrix(&parsed[0], symbolic)?.nullspace()?),
            "columnspace" => CliResult::VectorList(json_to_matrix(&parsed[0], symbolic)?.columnspace()?),
            "rowspace" => CliResult::VectorList(json_to_matrix(&parsed[0], symbolic)?.rowspace()?),
            "condition_number" => CliResult::Float(json_to_matrix(&parsed[0], symbolic)?.condition_number(CondOrder::Two)?),
            "is_square" => CliResult::Bool(json_to_matrix(&parsed[0], symbolic)?.is_square()),
            "is_symmetric" => CliResult::Bool(json_to_matrix(&parsed[0], symbolic)?.is_symmetric(1e-10)),
            "is_hermitian" => CliResult::Bool(json_to_matrix(&parsed[0], symbolic)?.is_hermitian(1e-10)),
            "is_orthogonal" => CliResult::Bool(json_to_matrix(&parsed[0], symbolic)?.is_orthogonal(1e-10)),
            "is_positive_definite" => CliResult::Bool(json_to_matrix(&parsed[0], symbolic)?.is_positive_definite()),
            "frobenius_norm" => CliResult::Scalar(json_to_matrix(&parsed[0], symbolic)?.frobenius_norm()?),
            "add" => CliResult::Matrix(json_to_matrix(&parsed[0], symbolic)?.add(&json_to_matrix(&parsed[1], symbolic)?)?),
            "subtract" => CliResult::Matrix(json_to_matrix(&parsed[0], symbolic)?.subtract(&json_to_matrix(&parsed[1], symbolic)?)?),
            "multiply" => {
                let m1 = json_to_matrix(&parsed[0], symbolic)?;
                if let Ok(m2) = json_to_matrix(&parsed[1], symbolic) {
                    match m1.multiply(MultiplyArg::Matrix(&m2))? {
                        MultiplyOutput::Matrix(m) => CliResult::Matrix(m),
                        _ => unreachable!(),
                    }
                } else if let Ok(v2) = json_to_vector(&parsed[1], symbolic) {
                    match m1.multiply(MultiplyArg::Vector(&v2))? {
                        MultiplyOutput::Vector(v) => CliResult::Vector(v),
                        _ => unreachable!(),
                    }
                } else {
                    let s2 = json_to_scalar(&parsed[1], m1.is_symbolic())?;
                    match m1.multiply(MultiplyArg::Scalar(s2))? {
                        MultiplyOutput::Matrix(m) => CliResult::Matrix(m),
                        _ => unreachable!(),
                    }
                }
            }
            "solve" => {
                let m = json_to_matrix(&parsed[0], symbolic)?;
                if let Ok(bm) = json_to_matrix(&parsed[1], symbolic) {
                    match m.solve(SolveArg::Matrix(&bm))? {
                        SolveOutput::Matrix(out) => CliResult::Matrix(out),
                        _ => unreachable!(),
                    }
                } else {
                    let bv = json_to_vector(&parsed[1], symbolic)?;
                    match m.solve(SolveArg::Vector(&bv))? {
                        SolveOutput::Vector(out) => CliResult::Vector(out),
                        _ => unreachable!(),
                    }
                }
            }
            "lstsq" => {
                let m = json_to_matrix(&parsed[0], symbolic)?;
                let b = json_to_vector(&parsed[1], symbolic)?;
                CliResult::Vector(m.lstsq(&b)?)
            }
            _ => return Err(VecMatrixError::ValueError(format!("Unknown matrix operation: {}", op))),
        },
        "utility" => match op {
            "tensor_product" => {
                let v1 = json_to_vector(&parsed[0], symbolic)?;
                let v2 = json_to_vector(&parsed[1], symbolic)?;
                CliResult::Matrix(tensor_product(&v1, &v2)?)
            }
            "gram_schmidt" => {
                let mut vs = Vec::with_capacity(parsed.len());
                for p in &parsed {
                    vs.push(json_to_vector(p, symbolic)?);
                }
                CliResult::VectorList(gram_schmidt(&vs)?)
            }
            "matrix_power" => {
                let m = json_to_matrix(&parsed[0], symbolic)?;
                let n = parsed[1].as_c64()?.re as i64;
                CliResult::Matrix(matrix_power(&m, n)?)
            }
            "matrix_exp" => {
                let m = json_to_matrix(&parsed[0], symbolic)?;
                CliResult::Matrix(matrix_exp(&m)?)
            }
            "matrix_log" => {
                let m = json_to_matrix(&parsed[0], symbolic)?;
                CliResult::Matrix(matrix_log(&m)?)
            }
            _ => return Err(VecMatrixError::ValueError(format!("Unknown utility operation: {}", op))),
        },
        _ => return Err(VecMatrixError::ValueError(format!("Unknown type: {}", kind))),
    };

    Ok(format_result(&result, &fmt, prec))
}

fn main() {
    match run_cli() {
        Ok(out) => println!("{}", out),
        Err(e) => {
            eprintln!("Error: {}", e);
            process::exit(1);
        }
    }
}
