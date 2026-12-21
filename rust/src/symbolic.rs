//! Real symbolic expression engine for VecMatrix (Rust edition).
//! Supports parsing, algebraic simplification, term combining, SymPy-style formatting,
//! and numeric evaluation for constant expressions.

use crate::complex::C64;
use crate::error::{VecMatrixError, VmResult};
use std::collections::BTreeMap;
use std::fmt;

#[derive(Debug, Clone, PartialEq)]
pub enum SymExpr {
    Num(f64),
    Sym(String),
    Add(Vec<SymExpr>),
    Mul(Vec<SymExpr>),
    Pow(Box<SymExpr>, Box<SymExpr>),
    Div(Box<SymExpr>, Box<SymExpr>),
    Func(String, Vec<SymExpr>),
}

impl SymExpr {
    pub fn zero() -> Self {
        SymExpr::Num(0.0)
    }

    pub fn one() -> Self {
        SymExpr::Num(1.0)
    }

    pub fn num(v: f64) -> Self {
        if v.abs() < 1e-14 {
            SymExpr::Num(0.0)
        } else {
            SymExpr::Num(v)
        }
    }

    pub fn sym(s: impl Into<String>) -> Self {
        SymExpr::Sym(s.into())
    }

    pub fn is_zero(&self) -> bool {
        matches!(self.simplify(), SymExpr::Num(v) if v.abs() < 1e-12)
    }

    pub fn is_one(&self) -> bool {
        matches!(self.simplify(), SymExpr::Num(v) if (v - 1.0).abs() < 1e-12)
    }

    #[allow(clippy::should_implement_trait)] // associated functions taking owned expressions, not std::ops trait impls
    pub fn add(a: SymExpr, b: SymExpr) -> SymExpr {
        SymExpr::Add(vec![a, b]).simplify()
    }

    #[allow(clippy::should_implement_trait)]
    pub fn sub(a: SymExpr, b: SymExpr) -> SymExpr {
        SymExpr::Add(vec![a, SymExpr::neg(b)]).simplify()
    }

    #[allow(clippy::should_implement_trait)]
    pub fn neg(a: SymExpr) -> SymExpr {
        SymExpr::Mul(vec![SymExpr::Num(-1.0), a]).simplify()
    }

    #[allow(clippy::should_implement_trait)]
    pub fn mul(a: SymExpr, b: SymExpr) -> SymExpr {
        SymExpr::Mul(vec![a, b]).simplify()
    }

    #[allow(clippy::should_implement_trait)]
    pub fn div(a: SymExpr, b: SymExpr) -> SymExpr {
        SymExpr::Div(Box::new(a), Box::new(b)).simplify()
    }

    pub fn pow(a: SymExpr, b: SymExpr) -> SymExpr {
        SymExpr::Pow(Box::new(a), Box::new(b)).simplify()
    }

    pub fn sqrt(a: SymExpr) -> SymExpr {
        let s = a.simplify();
        if let SymExpr::Num(v) = s {
            if v >= 0.0 {
                let r = v.sqrt();
                if (r - r.round()).abs() < 1e-12 {
                    return SymExpr::Num(r.round());
                }
            }
        }
        SymExpr::Func("sqrt".to_string(), vec![s])
    }

    pub fn abs(a: SymExpr) -> SymExpr {
        let s = a.simplify();
        if let SymExpr::Num(v) = s {
            return SymExpr::Num(v.abs());
        }
        SymExpr::Func("Abs".to_string(), vec![s])
    }

    pub fn acos(a: SymExpr) -> SymExpr {
        SymExpr::Func("acos".to_string(), vec![a.simplify()])
    }

    pub fn conjugate(a: SymExpr) -> SymExpr {
        let s = a.simplify();
        if let SymExpr::Num(_) = s {
            return s;
        }
        SymExpr::Func("conjugate".to_string(), vec![s])
    }

    pub fn max(args: Vec<SymExpr>) -> SymExpr {
        let simplified: Vec<SymExpr> = args.into_iter().map(|e| e.simplify()).collect();
        if simplified.iter().all(|e| matches!(e, SymExpr::Num(_))) {
            let m = simplified
                .iter()
                .map(|e| match e {
                    SymExpr::Num(v) => *v,
                    _ => unreachable!(),
                })
                .fold(f64::NEG_INFINITY, f64::max);
            return SymExpr::Num(m);
        }
        SymExpr::Func("Max".to_string(), simplified)
    }

    /// Expand a product over sums (up to modest depth) so expressions like
    /// (a*d - b*c) and cancelling terms simplify cleanly.
    pub fn expand(&self) -> SymExpr {
        match self {
            SymExpr::Add(terms) => {
                let expanded: Vec<SymExpr> = terms.iter().map(|t| t.expand()).collect();
                SymExpr::Add(expanded).simplify()
            }
            SymExpr::Mul(factors) => {
                let mut acc = vec![SymExpr::one()];
                for f in factors {
                    let ef = f.expand();
                    let rhs_terms = match ef {
                        SymExpr::Add(ts) => ts,
                        other => vec![other],
                    };
                    if acc.len() * rhs_terms.len() > 64 {
                        // Avoid combinatorial blowup on huge symbolic determinants
                        return self.simplify();
                    }
                    let mut next = Vec::with_capacity(acc.len() * rhs_terms.len());
                    for l in &acc {
                        for r in &rhs_terms {
                            next.push(SymExpr::Mul(vec![l.clone(), r.clone()]).simplify());
                        }
                    }
                    acc = next;
                }
                SymExpr::Add(acc).simplify()
            }
            SymExpr::Div(n, d) => SymExpr::Div(Box::new(n.expand()), Box::new(d.expand())).simplify(),
            SymExpr::Pow(b, e) => SymExpr::Pow(Box::new(b.expand()), Box::new(e.expand())).simplify(),
            SymExpr::Func(name, args) => {
                SymExpr::Func(name.clone(), args.iter().map(|a| a.expand()).collect())
            }
            other => other.clone(),
        }
    }

    pub fn simplify(&self) -> SymExpr {
        match self {
            SymExpr::Num(v) => SymExpr::num(*v),
            SymExpr::Sym(s) => SymExpr::Sym(s.clone()),
            SymExpr::Func(name, args) => {
                let sargs: Vec<SymExpr> = args.iter().map(|a| a.simplify()).collect();
                if name == "sqrt" && sargs.len() == 1 {
                    if let SymExpr::Num(v) = sargs[0] {
                        if v >= 0.0 {
                            let r = v.sqrt();
                            if (r - r.round()).abs() < 1e-12 {
                                return SymExpr::Num(r.round());
                            }
                        }
                    }
                }
                SymExpr::Func(name.clone(), sargs)
            }
            SymExpr::Pow(base, exp) => {
                let sb = base.simplify();
                let se = exp.simplify();
                if let SymExpr::Num(e) = se {
                    if e.abs() < 1e-12 {
                        return SymExpr::one();
                    }
                    if (e - 1.0).abs() < 1e-12 {
                        return sb;
                    }
                    if let SymExpr::Num(b) = sb {
                        return SymExpr::num(b.powf(e));
                    }
                }
                SymExpr::Pow(Box::new(sb), Box::new(se))
            }
            SymExpr::Div(num, den) => {
                let sn = num.simplify();
                let sd = den.simplify();
                if sn.is_zero() {
                    return SymExpr::zero();
                }
                if sd.is_one() {
                    return sn;
                }
                if let SymExpr::Num(d) = sd {
                    if (d + 1.0).abs() < 1e-12 {
                        return SymExpr::neg(sn);
                    }
                    if let SymExpr::Num(n) = sn {
                        return SymExpr::num(n / d);
                    }
                }
                if sn == sd {
                    return SymExpr::one();
                }
                SymExpr::Div(Box::new(sn), Box::new(sd))
            }
            SymExpr::Mul(factors) => {
                let mut coeff = 1.0_f64;
                let mut non_num: Vec<SymExpr> = Vec::new();
                for f in factors {
                    let sf = f.simplify();
                    match sf {
                        SymExpr::Num(v) => {
                            if v.abs() < 1e-12 {
                                return SymExpr::zero();
                            }
                            coeff *= v;
                        }
                        SymExpr::Mul(sub) => {
                            for s in sub {
                                if let SymExpr::Num(v) = s {
                                    coeff *= v;
                                } else {
                                    non_num.push(s);
                                }
                            }
                        }
                        other => non_num.push(other),
                    }
                }
                if coeff.abs() < 1e-12 {
                    return SymExpr::zero();
                }
                // Combine identical factors into powers (e.g., x * x -> x**2)
                let mut power_map: BTreeMap<String, (SymExpr, i64)> = BTreeMap::new();
                let mut rest: Vec<SymExpr> = Vec::new();
                for item in non_num {
                    match item {
                        SymExpr::Sym(ref name) => {
                            let entry = power_map.entry(name.clone()).or_insert((SymExpr::Sym(name.clone()), 0));
                            entry.1 += 1;
                        }
                        SymExpr::Pow(ref b, ref e) => {
                            if let (SymExpr::Sym(name), SymExpr::Num(ev)) = (b.as_ref(), e.as_ref()) {
                                if (ev - ev.round()).abs() < 1e-12 {
                                    let entry = power_map
                                        .entry(name.clone())
                                        .or_insert((SymExpr::Sym(name.clone()), 0));
                                    entry.1 += ev.round() as i64;
                                    continue;
                                }
                            }
                            rest.push(item);
                        }
                        other => rest.push(other),
                    }
                }
                let mut out: Vec<SymExpr> = Vec::new();
                if (coeff - 1.0).abs() > 1e-12 || (power_map.is_empty() && rest.is_empty()) {
                    out.push(SymExpr::num(coeff));
                }
                for (_, (base, exp)) in power_map {
                    if exp == 0 {
                        continue;
                    } else if exp == 1 {
                        out.push(base);
                    } else {
                        out.push(SymExpr::Pow(Box::new(base), Box::new(SymExpr::Num(exp as f64))));
                    }
                }
                out.extend(rest);
                if out.is_empty() {
                    SymExpr::one()
                } else if out.len() == 1 {
                    out.pop().unwrap()
                } else {
                    SymExpr::Mul(out)
                }
            }
            SymExpr::Add(terms) => {
                let mut const_sum = 0.0_f64;
                let mut buckets: BTreeMap<String, (f64, SymExpr)> = BTreeMap::new();
                let mut flat: Vec<SymExpr> = Vec::new();
                for t in terms {
                    let st = t.simplify();
                    match st {
                        SymExpr::Add(sub) => flat.extend(sub),
                        other => flat.push(other),
                    }
                }
                for t in flat {
                    match t {
                        SymExpr::Num(v) => const_sum += v,
                        other => {
                            let (c, base) = split_coeff(other);
                            let key = base.to_string();
                            let entry = buckets.entry(key).or_insert((0.0, base));
                            entry.0 += c;
                        }
                    }
                }
                let mut out: Vec<SymExpr> = Vec::new();
                for (_, (c, base)) in buckets {
                    if c.abs() < 1e-12 {
                        continue;
                    }
                    if (c - 1.0).abs() < 1e-12 {
                        out.push(base);
                    } else {
                        out.push(SymExpr::Mul(vec![SymExpr::num(c), base]).simplify());
                    }
                }
                if const_sum.abs() > 1e-12 {
                    out.push(SymExpr::num(const_sum));
                }
                if out.is_empty() {
                    SymExpr::zero()
                } else if out.len() == 1 {
                    out.pop().unwrap()
                } else {
                    SymExpr::Add(out)
                }
            }
        }
    }

    pub fn try_eval_c64(&self) -> VmResult<C64> {
        match self {
            SymExpr::Num(v) => Ok(C64::from_real(*v)),
            SymExpr::Sym(s) => match s.as_str() {
                "pi" => Ok(C64::from_real(std::f64::consts::PI)),
                "e" | "E" => Ok(C64::from_real(std::f64::consts::E)),
                "I" | "i" | "j" => Ok(C64::I),
                _ => Err(VecMatrixError::ValueError(format!(
                    "Cannot convert free symbol '{}' to numerical value",
                    s
                ))),
            },
            SymExpr::Add(ts) => {
                let mut s = C64::ZERO;
                for t in ts {
                    s += t.try_eval_c64()?;
                }
                Ok(s)
            }
            SymExpr::Mul(fs) => {
                let mut p = C64::ONE;
                for f in fs {
                    p = p * f.try_eval_c64()?;
                }
                Ok(p)
            }
            SymExpr::Div(n, d) => Ok(n.try_eval_c64()? / d.try_eval_c64()?),
            SymExpr::Pow(b, e) => {
                let bv = b.try_eval_c64()?;
                let ev = e.try_eval_c64()?;
                if ev.is_real(1e-12) && bv.is_real(1e-12) && bv.re >= 0.0 {
                    Ok(C64::from_real(bv.re.powf(ev.re)))
                } else {
                    Ok((ev * bv.ln()).exp())
                }
            }
            SymExpr::Func(name, args) => {
                if args.len() != 1 {
                    return Err(VecMatrixError::ValueError(format!(
                        "Cannot evaluate function '{}' numerically",
                        name
                    )));
                }
                let v = args[0].try_eval_c64()?;
                match name.as_str() {
                    "sqrt" => Ok(v.sqrt()),
                    "Abs" | "abs" => Ok(C64::from_real(v.abs())),
                    "exp" => Ok(v.exp()),
                    "conjugate" => Ok(v.conj()),
                    "acos" if v.is_real(1e-12) => Ok(C64::from_real(v.re.clamp(-1.0, 1.0).acos())),
                    _ => Err(VecMatrixError::ValueError(format!(
                        "Cannot evaluate function '{}' numerically",
                        name
                    ))),
                }
            }
        }
    }

    pub fn parse(input: &str) -> VmResult<SymExpr> {
        let tokens = tokenize(input)?;
        let mut p = SymParser { tokens, pos: 0 };
        let expr = p.parse_expr()?;
        if p.pos < p.tokens.len() {
            return Err(VecMatrixError::ParseError(format!(
                "Unexpected token in symbolic expression '{}'",
                input
            )));
        }
        Ok(expr.simplify())
    }
}

fn split_coeff(expr: SymExpr) -> (f64, SymExpr) {
    match expr {
        SymExpr::Mul(mut fs) => {
            if let Some(&SymExpr::Num(c)) = fs.first() {
                fs.remove(0);
                let base = if fs.len() == 1 {
                    fs.pop().unwrap()
                } else {
                    SymExpr::Mul(fs)
                };
                (c, base)
            } else {
                (1.0, SymExpr::Mul(fs))
            }
        }
        other => (1.0, other),
    }
}

fn format_num(v: f64) -> String {
    if v.abs() < 1e-12 {
        "0".to_string()
    } else if (v - v.round()).abs() < 1e-12 && v.abs() < 1e15 {
        format!("{}", v.round() as i64)
    } else {
        format!("{}", v)
    }
}

impl fmt::Display for SymExpr {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            SymExpr::Num(v) => write!(f, "{}", format_num(*v)),
            SymExpr::Sym(s) => write!(f, "{}", s),
            SymExpr::Func(name, args) => {
                let parts: Vec<String> = args.iter().map(|a| a.to_string()).collect();
                write!(f, "{}({})", name, parts.join(", "))
            }
            SymExpr::Pow(b, e) => {
                let bs = match b.as_ref() {
                    SymExpr::Add(_) | SymExpr::Mul(_) | SymExpr::Div(_, _) => format!("({})", b),
                    _ => b.to_string(),
                };
                let es = match e.as_ref() {
                    SymExpr::Add(_) | SymExpr::Mul(_) | SymExpr::Div(_, _) => format!("({})", e),
                    _ => e.to_string(),
                };
                write!(f, "{}**{}", bs, es)
            }
            SymExpr::Div(n, d) => {
                let ns = match n.as_ref() {
                    SymExpr::Add(_) => format!("({})", n),
                    _ => n.to_string(),
                };
                let ds = match d.as_ref() {
                    SymExpr::Add(_) | SymExpr::Mul(_) | SymExpr::Div(_, _) => format!("({})", d),
                    _ => d.to_string(),
                };
                write!(f, "{}/{}", ns, ds)
            }
            SymExpr::Mul(factors) => {
                if factors.is_empty() {
                    return write!(f, "1");
                }
                let mut idx = 0;
                let mut prefix = String::new();
                if let SymExpr::Num(c) = factors[0] {
                    if (c + 1.0).abs() < 1e-12 && factors.len() > 1 {
                        prefix.push('-');
                        idx = 1;
                    }
                }
                let mut parts = Vec::new();
                for fac in &factors[idx..] {
                    match fac {
                        SymExpr::Add(_) => parts.push(format!("({})", fac)),
                        _ => parts.push(fac.to_string()),
                    }
                }
                write!(f, "{}{}", prefix, parts.join("*"))
            }
            SymExpr::Add(terms) => {
                if terms.is_empty() {
                    return write!(f, "0");
                }
                let mut out = String::new();
                for (i, t) in terms.iter().enumerate() {
                    let s = t.to_string();
                    if i == 0 {
                        out.push_str(&s);
                    } else if let Some(rest) = s.strip_prefix('-') {
                        out.push_str(" - ");
                        out.push_str(rest);
                    } else {
                        out.push_str(" + ");
                        out.push_str(&s);
                    }
                }
                write!(f, "{}", out)
            }
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
enum Tok {
    Num(f64),
    Ident(String),
    Plus,
    Minus,
    Star,
    Slash,
    Pow,
    LParen,
    RParen,
    Comma,
}

fn tokenize(input: &str) -> VmResult<Vec<Tok>> {
    let bytes = input.as_bytes();
    let mut i = 0;
    let mut out = Vec::new();
    while i < bytes.len() {
        let c = bytes[i];
        if c.is_ascii_whitespace() {
            i += 1;
            continue;
        }
        match c {
            b'+' => { out.push(Tok::Plus); i += 1; }
            b'-' => { out.push(Tok::Minus); i += 1; }
            b'/' => { out.push(Tok::Slash); i += 1; }
            b'^' => { out.push(Tok::Pow); i += 1; }
            b'(' => { out.push(Tok::LParen); i += 1; }
            b')' => { out.push(Tok::RParen); i += 1; }
            b',' => { out.push(Tok::Comma); i += 1; }
            b'*' => {
                if i + 1 < bytes.len() && bytes[i + 1] == b'*' {
                    out.push(Tok::Pow);
                    i += 2;
                } else {
                    out.push(Tok::Star);
                    i += 1;
                }
            }
            b'0'..=b'9' | b'.' => {
                let start = i;
                while i < bytes.len() && (bytes[i].is_ascii_digit() || bytes[i] == b'.') {
                    i += 1;
                }
                let s = std::str::from_utf8(&bytes[start..i]).unwrap();
                let n: f64 = s.parse().map_err(|_| VecMatrixError::ParseError(format!("Bad number '{}'", s)))?;
                out.push(Tok::Num(n));
            }
            b'a'..=b'z' | b'A'..=b'Z' | b'_' => {
                let start = i;
                while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                    i += 1;
                }
                let s = std::str::from_utf8(&bytes[start..i]).unwrap().to_string();
                out.push(Tok::Ident(s));
            }
            _ => {
                return Err(VecMatrixError::ParseError(format!(
                    "Unexpected character '{}' in symbolic expression '{}'",
                    c as char, input
                )));
            }
        }
    }
    Ok(out)
}

struct SymParser {
    tokens: Vec<Tok>,
    pos: usize,
}

impl SymParser {
    fn peek(&self) -> Option<&Tok> {
        self.tokens.get(self.pos)
    }

    fn parse_expr(&mut self) -> VmResult<SymExpr> {
        let mut lhs = self.parse_term()?;
        while let Some(tok) = self.peek() {
            match tok {
                Tok::Plus => {
                    self.pos += 1;
                    let rhs = self.parse_term()?;
                    lhs = SymExpr::add(lhs, rhs);
                }
                Tok::Minus => {
                    self.pos += 1;
                    let rhs = self.parse_term()?;
                    lhs = SymExpr::sub(lhs, rhs);
                }
                _ => break,
            }
        }
        Ok(lhs)
    }

    fn parse_term(&mut self) -> VmResult<SymExpr> {
        let mut lhs = self.parse_unary()?;
        while let Some(tok) = self.peek() {
            match tok {
                Tok::Star => {
                    self.pos += 1;
                    let rhs = self.parse_unary()?;
                    lhs = SymExpr::mul(lhs, rhs);
                }
                Tok::Slash => {
                    self.pos += 1;
                    let rhs = self.parse_unary()?;
                    lhs = SymExpr::div(lhs, rhs);
                }
                _ => break,
            }
        }
        Ok(lhs)
    }

    fn parse_unary(&mut self) -> VmResult<SymExpr> {
        if matches!(self.peek(), Some(Tok::Minus)) {
            self.pos += 1;
            return Ok(SymExpr::neg(self.parse_unary()?));
        }
        if matches!(self.peek(), Some(Tok::Plus)) {
            self.pos += 1;
            return self.parse_unary();
        }
        self.parse_power()
    }

    fn parse_power(&mut self) -> VmResult<SymExpr> {
        let base = self.parse_primary()?;
        if matches!(self.peek(), Some(Tok::Pow)) {
            self.pos += 1;
            let exp = self.parse_unary()?;
            return Ok(SymExpr::pow(base, exp));
        }
        Ok(base)
    }

    fn parse_primary(&mut self) -> VmResult<SymExpr> {
        match self.peek().cloned() {
            Some(Tok::Num(n)) => {
                self.pos += 1;
                Ok(SymExpr::num(n))
            }
            Some(Tok::Ident(name)) => {
                self.pos += 1;
                if matches!(self.peek(), Some(Tok::LParen)) {
                    self.pos += 1;
                    let mut args = Vec::new();
                    if !matches!(self.peek(), Some(Tok::RParen)) {
                        loop {
                            args.push(self.parse_expr()?);
                            if matches!(self.peek(), Some(Tok::Comma)) {
                                self.pos += 1;
                            } else {
                                break;
                            }
                        }
                    }
                    if !matches!(self.peek(), Some(Tok::RParen)) {
                        return Err(VecMatrixError::ParseError("Missing ')' in function call".into()));
                    }
                    self.pos += 1;
                    Ok(SymExpr::Func(name, args))
                } else {
                    Ok(SymExpr::Sym(name))
                }
            }
            Some(Tok::LParen) => {
                self.pos += 1;
                let inner = self.parse_expr()?;
                if !matches!(self.peek(), Some(Tok::RParen)) {
                    return Err(VecMatrixError::ParseError("Missing ')'".into()));
                }
                self.pos += 1;
                Ok(inner)
            }
            _ => Err(VecMatrixError::ParseError("Unexpected token in symbolic expression".into())),
        }
    }
}
