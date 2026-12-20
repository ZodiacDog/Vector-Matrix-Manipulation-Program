//! Minimal zero-dependency JSON parser and serializer for VecMatrix CLI.

use crate::complex::C64;
use crate::error::{VecMatrixError, VmResult};

#[derive(Debug, Clone, PartialEq)]
pub enum JsonValue {
    Null,
    Bool(bool),
    Number(f64),
    String(String),
    Array(Vec<JsonValue>),
    Object(Vec<(String, JsonValue)>),
}

impl JsonValue {
    pub fn to_json_string(&self) -> String {
        match self {
            JsonValue::Null => "null".to_string(),
            JsonValue::Bool(b) => if *b { "true" } else { "false" }.to_string(),
            JsonValue::Number(n) => {
                if !n.is_finite() {
                    "null".to_string()
                } else if (*n - n.round()).abs() < 1e-12 && n.abs() < 1e15 {
                    let rounded = n.round();
                    if rounded == 0.0 { "0".to_string() } else { format!("{}", rounded as i64) }
                } else {
                    format!("{}", n)
                }
            }
            JsonValue::String(s) => {
                let mut out = String::with_capacity(s.len() + 2);
                out.push('"');
                for ch in s.chars() {
                    match ch {
                        '"' => out.push_str("\""),
                        '\\' => out.push_str("\\\\"),
                        '\n' => out.push_str("\\n"),
                        '\r' => out.push_str("\\r"),
                        '\t' => out.push_str("\\t"),
                        c => out.push(c),
                    }
                }
                out.push('"');
                out
            }
            JsonValue::Array(items) => {
                let parts: Vec<String> = items.iter().map(|v| v.to_json_string()).collect();
                format!("[{}]", parts.join(", "))
            }
            JsonValue::Object(entries) => {
                let parts: Vec<String> = entries
                    .iter()
                    .map(|(k, v)| format!("{}: {}", JsonValue::String(k.clone()).to_json_string(), v.to_json_string()))
                    .collect();
                format!("{{{}}}", parts.join(", "))
            }
        }
    }

    pub fn from_c64(c: C64) -> Self {
        if c.is_real(1e-12) {
            JsonValue::Number(if c.re.abs() < 1e-14 { 0.0 } else { c.re })
        } else {
            JsonValue::Object(vec![
                ("re".to_string(), JsonValue::Number(c.re)),
                ("im".to_string(), JsonValue::Number(c.im)),
            ])
        }
    }

    pub fn as_c64(&self) -> VmResult<C64> {
        match self {
            JsonValue::Number(n) => Ok(C64::from_real(*n)),
            JsonValue::String(s) => parse_complex_string(s),
            JsonValue::Object(map) => {
                let mut re = 0.0;
                let mut im = 0.0;
                for (k, v) in map {
                    if k == "re" || k == "real" {
                        if let JsonValue::Number(n) = v { re = *n; }
                    } else if k == "im" || k == "imag" {
                        if let JsonValue::Number(n) = v { im = *n; }
                    }
                }
                Ok(C64::new(re, im))
            }
            _ => Err(VecMatrixError::ParseError(format!("Expected number or complex, got {:?}", self))),
        }
    }
}

pub fn parse_complex_string(s: &str) -> VmResult<C64> {
    let t = s.trim().replace(' ', "").replace('i', "j");
    if let Ok(v) = t.parse::<f64>() {
        return Ok(C64::from_real(v));
    }
    if let Some(body) = t.strip_suffix('j') {
        if body.is_empty() || body == "+" {
            return Ok(C64::new(0.0, 1.0));
        }
        if body == "-" {
            return Ok(C64::new(0.0, -1.0));
        }
        // Find split between real and imaginary part
        let bytes = body.as_bytes();
        let mut split_idx = None;
        for idx in (1..bytes.len()).rev() {
            if (bytes[idx] == b'+' || bytes[idx] == b'-')
                && bytes[idx - 1] != b'e'
                && bytes[idx - 1] != b'E'
            {
                split_idx = Some(idx);
                break;
            }
        }
        if let Some(idx) = split_idx {
            let re: f64 = body[..idx].parse().map_err(|_| VecMatrixError::ParseError(format!("Invalid complex: {}", s)))?;
            let im_str = &body[idx..];
            let im: f64 = if im_str == "+" {
                1.0
            } else if im_str == "-" {
                -1.0
            } else {
                im_str.parse().map_err(|_| VecMatrixError::ParseError(format!("Invalid complex: {}", s)))?
            };
            return Ok(C64::new(re, im));
        } else {
            let im: f64 = body.parse().map_err(|_| VecMatrixError::ParseError(format!("Invalid complex: {}", s)))?;
            return Ok(C64::new(0.0, im));
        }
    }
    Err(VecMatrixError::ParseError(format!("Invalid number: {}", s)))
}

struct Parser<'a> {
    chars: &'a [u8],
    pos: usize,
}

impl<'a> Parser<'a> {
    fn new(input: &'a str) -> Self {
        Self { chars: input.as_bytes(), pos: 0 }
    }

    fn skip_ws(&mut self) {
        while self.pos < self.chars.len() && self.chars[self.pos].is_ascii_whitespace() {
            self.pos += 1;
        }
    }

    fn peek(&self) -> Option<u8> {
        self.chars.get(self.pos).copied()
    }

    fn parse_value(&mut self) -> VmResult<JsonValue> {
        self.skip_ws();
        match self.peek() {
            Some(b'[') => self.parse_array(),
            Some(b'{') => self.parse_object(),
            Some(b'"') | Some(b'\'') => self.parse_string(),
            Some(b't') => self.expect_lit("true", JsonValue::Bool(true)),
            Some(b'f') => self.expect_lit("false", JsonValue::Bool(false)),
            Some(b'n') => self.expect_lit("null", JsonValue::Null),
            Some(c) if c == b'-' || c.is_ascii_digit() => self.parse_number_or_token(),
            Some(_) => self.parse_bare_symbol(),
            None => Err(VecMatrixError::ParseError("Unexpected end of JSON input".into())),
        }
    }

    fn expect_lit(&mut self, lit: &str, val: JsonValue) -> VmResult<JsonValue> {
        let bytes = lit.as_bytes();
        if self.chars[self.pos..].starts_with(bytes) {
            self.pos += bytes.len();
            Ok(val)
        } else {
            self.parse_bare_symbol()
        }
    }

    fn parse_array(&mut self) -> VmResult<JsonValue> {
        self.pos += 1; // '['
        let mut items = Vec::new();
        self.skip_ws();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(JsonValue::Array(items));
        }
        loop {
            items.push(self.parse_value()?);
            self.skip_ws();
            match self.peek() {
                Some(b',') => {
                    self.pos += 1;
                }
                Some(b']') => {
                    self.pos += 1;
                    break;
                }
                _ => return Err(VecMatrixError::ParseError("Expected ',' or ']' in array".into())),
            }
        }
        Ok(JsonValue::Array(items))
    }

    fn parse_object(&mut self) -> VmResult<JsonValue> {
        self.pos += 1; // '{'
        let mut entries = Vec::new();
        self.skip_ws();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(JsonValue::Object(entries));
        }
        loop {
            self.skip_ws();
            let key = match self.parse_string()? {
                JsonValue::String(s) => s,
                _ => unreachable!(),
            };
            self.skip_ws();
            if self.peek() != Some(b':') {
                return Err(VecMatrixError::ParseError("Expected ':' in object".into()));
            }
            self.pos += 1;
            let val = self.parse_value()?;
            entries.push((key, val));
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b'}') => {
                    self.pos += 1;
                    break;
                }
                _ => return Err(VecMatrixError::ParseError("Expected ',' or '}' in object".into())),
            }
        }
        Ok(JsonValue::Object(entries))
    }

    fn parse_string(&mut self) -> VmResult<JsonValue> {
        let quote = self.chars[self.pos];
        self.pos += 1;
        let mut out = String::new();
        while self.pos < self.chars.len() {
            let c = self.chars[self.pos];
            self.pos += 1;
            if c == quote {
                return Ok(JsonValue::String(out));
            }
            if c == b'\\' && self.pos < self.chars.len() {
                let esc = self.chars[self.pos];
                self.pos += 1;
                match esc {
                    b'"' => out.push('"'),
                    b'\'' => out.push('\''),
                    b'\\' => out.push('\\'),
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    other => out.push(other as char),
                }
            } else {
                out.push(c as char);
            }
        }
        Err(VecMatrixError::ParseError("Unterminated string".into()))
    }

    fn parse_number_or_token(&mut self) -> VmResult<JsonValue> {
        let start = self.pos;
        while self.pos < self.chars.len() {
            let c = self.chars[self.pos];
            if matches!(c, b',' | b']' | b'}' | b' ' | b'\t' | b'\n' | b'\r') {
                break;
            }
            self.pos += 1;
        }
        let s = std::str::from_utf8(&self.chars[start..self.pos])
            .map_err(|e| VecMatrixError::ParseError(e.to_string()))?;
        if let Ok(n) = s.parse::<f64>() {
            Ok(JsonValue::Number(n))
        } else {
            Ok(JsonValue::String(s.to_string()))
        }
    }

    fn parse_bare_symbol(&mut self) -> VmResult<JsonValue> {
        let start = self.pos;
        while self.pos < self.chars.len() {
            let c = self.chars[self.pos];
            if matches!(c, b',' | b']' | b'}') {
                break;
            }
            self.pos += 1;
        }
        let s = std::str::from_utf8(&self.chars[start..self.pos])
            .map_err(|e| VecMatrixError::ParseError(e.to_string()))?
            .trim()
            .to_string();
        if s.is_empty() {
            return Err(VecMatrixError::ParseError("Empty token".into()));
        }
        Ok(JsonValue::String(s))
    }
}

/// Parses JSON arguments, also accepting unquoted symbolic tokens like `[a,b]` as Python CLI does.
pub fn parse_json(input: &str) -> VmResult<JsonValue> {
    let mut p = Parser::new(input);
    let val = p.parse_value()?;
    p.skip_ws();
    if p.pos < p.chars.len() {
        return Err(VecMatrixError::ParseError(format!(
            "Trailing characters in JSON input: {}",
            &input[p.pos..]
        )));
    }
    Ok(val)
}
