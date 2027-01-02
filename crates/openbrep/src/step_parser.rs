//! Fast, panic-free ISO 10303-21 STEP (AP203 / AP214 / AP242) streaming lexer and parser.
//!
//! Supports `HEADER;` and `DATA;` sections, multi-line entities, `/* ... */` comments,
//! complex entities `( A(...) B(...) )`, STEP string escapes (`\X2\...\X0\`, `\X4\...\X0\`,
//! `\X\..`, `\S\.`, `''`), typed parameters, enums, booleans, lists, and anti-DoS limits.

use rustc_hash::FxHashMap;
use serde::{Deserialize, Serialize};

use crate::error::{OpenBrepError, Result};

/// Configurable anti-DoS safety limits for STEP parsing and graph traversal.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ParseLimits {
    /// Maximum raw input size in bytes (default: 128 MiB).
    pub max_file_bytes: usize,
    /// Maximum number of `#id = ...;` entities in DATA (default: 2_000_000).
    pub max_entities: usize,
    /// Maximum parenthesis / graph recursion nesting depth (default: 64).
    pub max_nesting_depth: usize,
    /// Maximum decoded string length in bytes (default: 1 MiB).
    pub max_string_bytes: usize,
    /// Maximum assembly instances expanded during traversal (default: 16_384).
    pub max_instances: usize,
}

impl Default for ParseLimits {
    fn default() -> Self {
        Self {
            max_file_bytes: 128 * 1024 * 1024,
            max_entities: 2_000_000,
            max_nesting_depth: 64,
            max_string_bytes: 1024 * 1024,
            max_instances: 16_384,
        }
    }
}

/// Parsed STEP `HEADER;` metadata.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct StepHeader {
    pub schemas: Vec<String>,
    pub file_name: String,
    pub timestamp: String,
    pub authors: Vec<String>,
    pub organizations: Vec<String>,
    pub preprocessor_version: String,
    pub originating_system: String,
    pub descriptions: Vec<String>,
}

/// A single STEP parameter value.
#[derive(Debug, Clone, PartialEq)]
pub enum StepValue {
    Null,
    Derived,
    Bool(bool),
    Enum(String),
    Int(i64),
    Real(f64),
    String(String),
    EntityRef(u32),
    TypedParam(String, Box<StepValue>),
    List(Vec<StepValue>),
}

impl StepValue {
    #[inline]
    pub fn as_ref(&self) -> Option<u32> {
        match self {
            Self::EntityRef(id) => Some(*id),
            _ => None,
        }
    }

    #[inline]
    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Self::Real(v) if v.is_finite() => Some(*v),
            Self::Int(v) => Some(*v as f64),
            Self::TypedParam(_, inner) => inner.as_f64(),
            _ => None,
        }
    }

    #[inline]
    pub fn as_i64(&self) -> Option<i64> {
        match self {
            Self::Int(v) => Some(*v),
            Self::Real(v) if v.is_finite() => Some(*v as i64),
            Self::TypedParam(_, inner) => inner.as_i64(),
            _ => None,
        }
    }

    #[inline]
    pub fn as_bool(&self) -> Option<bool> {
        match self {
            Self::Bool(b) => Some(*b),
            _ => None,
        }
    }

    #[inline]
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(s) => Some(s.as_str()),
            Self::Enum(s) => Some(s.as_str()),
            Self::TypedParam(_, inner) => inner.as_str(),
            _ => None,
        }
    }

    #[inline]
    pub fn as_enum(&self) -> Option<&str> {
        match self {
            Self::Enum(s) => Some(s.as_str()),
            Self::Bool(true) => Some("T"),
            Self::Bool(false) => Some("F"),
            _ => None,
        }
    }

    #[inline]
    pub fn as_list(&self) -> Option<&[StepValue]> {
        match self {
            Self::List(v) => Some(v.as_slice()),
            _ => None,
        }
    }
}

/// One typed STEP record `ENTITY_NAME(arg0, arg1, ...)`.
#[derive(Debug, Clone)]
pub struct StepRecord {
    pub name: String,
    pub args: Vec<StepValue>,
}

impl StepRecord {
    #[inline]
    pub fn arg(&self, idx: usize) -> Option<&StepValue> {
        self.args.get(idx)
    }

    #[inline]
    pub fn ref_arg(&self, idx: usize) -> Option<u32> {
        self.args.get(idx).and_then(StepValue::as_ref)
    }

    #[inline]
    pub fn f64_arg(&self, idx: usize) -> Option<f64> {
        self.args.get(idx).and_then(StepValue::as_f64)
    }

    #[inline]
    pub fn bool_arg(&self, idx: usize) -> Option<bool> {
        self.args.get(idx).and_then(StepValue::as_bool)
    }

    #[inline]
    pub fn str_arg(&self, idx: usize) -> Option<&str> {
        self.args.get(idx).and_then(StepValue::as_str)
    }

    #[inline]
    pub fn list_arg(&self, idx: usize) -> Option<&[StepValue]> {
        self.args.get(idx).and_then(StepValue::as_list)
    }
}

/// Either a simple entity (`#1 = LINE(...);`) or a complex entity (`#2 = ( A(...) B(...) );`).
#[derive(Debug, Clone)]
pub enum StepEntity {
    Simple(StepRecord),
    Complex(Vec<StepRecord>),
}

impl StepEntity {
    /// Return the primary entity name (or first component for complex entities).
    pub fn primary_name(&self) -> &str {
        match self {
            Self::Simple(r) => r.name.as_str(),
            Self::Complex(v) => v.first().map_or("", |r| r.name.as_str()),
        }
    }

    /// Find a record matching `name` (works uniformly for simple and complex entities).
    pub fn find_record(&self, name: &str) -> Option<&StepRecord> {
        match self {
            Self::Simple(r) => (r.name == name).then_some(r),
            Self::Complex(v) => v.iter().find(|r| r.name == name),
        }
    }

    /// Check whether this entity contains a component named `name`.
    pub fn has_record(&self, name: &str) -> bool {
        self.find_record(name).is_some()
    }

    /// Iterate over all records in this entity.
    pub fn records(&self) -> &[StepRecord] {
        match self {
            Self::Simple(r) => std::slice::from_ref(r),
            Self::Complex(v) => v.as_slice(),
        }
    }
}

/// Complete parsed STEP document.
#[derive(Debug, Clone)]
pub struct StepDocument {
    pub header: StepHeader,
    pub entities: FxHashMap<u32, StepEntity>,
    pub skipped_malformed: usize,
}

impl StepDocument {
    /// Parse a STEP document from raw bytes with default anti-DoS limits.
    pub fn parse_bytes(data: &[u8]) -> Result<Self> {
        Self::parse_bytes_with_limits(data, ParseLimits::default())
    }

    /// Parse a STEP document from raw bytes with explicit anti-DoS limits.
    pub fn parse_bytes_with_limits(data: &[u8], limits: ParseLimits) -> Result<Self> {
        if data.is_empty() {
            return Err(OpenBrepError::InvalidStep("empty STEP input".into()));
        }
        if data.len() > limits.max_file_bytes {
            return Err(OpenBrepError::LimitExceeded(format!(
                "file size {} exceeds limit {} bytes",
                data.len(),
                limits.max_file_bytes
            )));
        }

        let mut parser = Parser::new(data, limits);
        parser.parse_document()
    }

    /// Look up entity `#id`.
    #[inline]
    pub fn get(&self, id: u32) -> Option<&StepEntity> {
        self.entities.get(&id)
    }

    /// Look up a specific named record on entity `#id` (simple or complex).
    #[inline]
    pub fn get_record(&self, id: u32, name: &str) -> Option<&StepRecord> {
        self.entities.get(&id).and_then(|e| e.find_record(name))
    }
}

struct Parser<'a> {
    src: &'a [u8],
    pos: usize,
    limits: ParseLimits,
}

impl<'a> Parser<'a> {
    fn new(src: &'a [u8], limits: ParseLimits) -> Self {
        Self {
            src,
            pos: 0,
            limits,
        }
    }

    #[inline]
    fn peek(&self) -> Option<u8> {
        self.src.get(self.pos).copied()
    }

    #[inline]
    fn peek_at(&self, offset: usize) -> Option<u8> {
        self.src.get(self.pos.saturating_add(offset)).copied()
    }

    /// Skip ASCII whitespace and `/* ... */` block comments.
    fn skip_ws_and_comments(&mut self) {
        let len = self.src.len();
        while self.pos < len {
            let b = self.src[self.pos];
            if b.is_ascii_whitespace() {
                self.pos += 1;
            } else if b == b'/' && self.pos + 1 < len && self.src[self.pos + 1] == b'*' {
                self.pos += 2;
                while self.pos + 1 < len {
                    if self.src[self.pos] == b'*' && self.src[self.pos + 1] == b'/' {
                        self.pos += 2;
                        break;
                    }
                    self.pos += 1;
                }
                if self.pos + 1 >= len
                    && !(self.pos >= 2
                        && self.src[self.pos - 2] == b'*'
                        && self.src[self.pos - 1] == b'/')
                {
                    self.pos = len;
                }
            } else {
                break;
            }
        }
    }

    /// Advance past the next `;` outside of strings and comments (for error recovery).
    fn skip_to_semicolon(&mut self) {
        let len = self.src.len();
        while self.pos < len {
            match self.src[self.pos] {
                b'\'' => {
                    self.pos += 1;
                    while self.pos < len {
                        if self.src[self.pos] == b'\'' {
                            self.pos += 1;
                            if self.pos < len && self.src[self.pos] == b'\'' {
                                self.pos += 1;
                            } else {
                                break;
                            }
                        } else {
                            self.pos += 1;
                        }
                    }
                }
                b'/' if self.pos + 1 < len && self.src[self.pos + 1] == b'*' => {
                    self.skip_ws_and_comments();
                }
                b';' => {
                    self.pos += 1;
                    return;
                }
                _ => self.pos += 1,
            }
        }
    }

    fn read_ident_upper(&mut self) -> String {
        let start = self.pos;
        while let Some(b) = self.peek() {
            if b.is_ascii_alphanumeric() || b == b'_' || b == b'-' {
                self.pos += 1;
            } else {
                break;
            }
        }
        let slice = &self.src[start..self.pos];
        let mut s = String::with_capacity(slice.len());
        for &b in slice {
            s.push((b as char).to_ascii_uppercase());
        }
        s
    }

    fn read_u32(&mut self) -> Option<u32> {
        let start = self.pos;
        let mut val: u64 = 0;
        while let Some(b) = self.peek() {
            if b.is_ascii_digit() {
                val = val
                    .saturating_mul(10)
                    .saturating_add(u64::from(b - b'0'));
                self.pos += 1;
            } else {
                break;
            }
        }
        if self.pos == start || val > u64::from(u32::MAX) {
            None
        } else {
            Some(val as u32)
        }
    }

    /// Parse a STEP `'...'` string literal with ISO 10303-21 escape decoding.
    fn parse_string(&mut self) -> Result<String> {
        if self.peek() != Some(b'\'') {
            return Err(OpenBrepError::InvalidStep("expected string literal".into()));
        }
        self.pos += 1;
        let mut raw = Vec::new();
        let len = self.src.len();
        let mut closed = false;
        while self.pos < len {
            let b = self.src[self.pos];
            self.pos += 1;
            if b == b'\'' {
                if self.pos < len && self.src[self.pos] == b'\'' {
                    raw.push(b'\'');
                    self.pos += 1;
                } else {
                    closed = true;
                    break;
                }
            } else {
                raw.push(b);
                if raw.len() > self.limits.max_string_bytes {
                    return Err(OpenBrepError::LimitExceeded(format!(
                        "string length exceeds limit {} bytes",
                        self.limits.max_string_bytes
                    )));
                }
            }
        }
        if !closed {
            return Err(OpenBrepError::InvalidStep("unterminated string literal".into()));
        }
        Ok(decode_step_string(&raw))
    }

    fn parse_value(&mut self, depth: usize) -> Result<StepValue> {
        if depth > self.limits.max_nesting_depth {
            return Err(OpenBrepError::LimitExceeded(format!(
                "nesting depth exceeds limit {}",
                self.limits.max_nesting_depth
            )));
        }
        self.skip_ws_and_comments();
        let Some(b) = self.peek() else {
            return Err(OpenBrepError::InvalidStep("unexpected EOF in value".into()));
        };
        match b {
            b'$' => {
                self.pos += 1;
                Ok(StepValue::Null)
            }
            b'*' => {
                self.pos += 1;
                Ok(StepValue::Derived)
            }
            b'#' => {
                self.pos += 1;
                let id = self
                    .read_u32()
                    .ok_or_else(|| OpenBrepError::InvalidStep("invalid entity reference #id".into()))?;
                Ok(StepValue::EntityRef(id))
            }
            b'\'' => Ok(StepValue::String(self.parse_string()?)),
            b'(' => {
                self.pos += 1;
                let mut items = Vec::new();
                loop {
                    self.skip_ws_and_comments();
                    match self.peek() {
                        Some(b')') => {
                            self.pos += 1;
                            return Ok(StepValue::List(items));
                        }
                        Some(_) => {
                            items.push(self.parse_value(depth + 1)?);
                            self.skip_ws_and_comments();
                            match self.peek() {
                                Some(b',') => {
                                    self.pos += 1;
                                }
                                Some(b')') => {
                                    self.pos += 1;
                                    return Ok(StepValue::List(items));
                                }
                                _ => {
                                    return Err(OpenBrepError::InvalidStep(
                                        "expected ',' or ')' in list".into(),
                                    ));
                                }
                            }
                        }
                        None => {
                            return Err(OpenBrepError::InvalidStep("unterminated list".into()));
                        }
                    }
                }
            }
            b'.' => {
                // Either `.ENUM.` / `.T.` / `.F.` or a leading-dot number like `.5`
                if self.peek_at(1).is_some_and(|c| c.is_ascii_digit()) {
                    self.parse_number()
                } else {
                    self.pos += 1;
                    let start = self.pos;
                    while let Some(c) = self.peek() {
                        if c == b'.' {
                            break;
                        }
                        if c.is_ascii_alphanumeric() || c == b'_' {
                            self.pos += 1;
                        } else {
                            return Err(OpenBrepError::InvalidStep("malformed enum token".into()));
                        }
                    }
                    if self.peek() != Some(b'.') {
                        return Err(OpenBrepError::InvalidStep("unterminated enum token".into()));
                    }
                    let slice = &self.src[start..self.pos];
                    self.pos += 1;
                    let mut name = String::with_capacity(slice.len());
                    for &c in slice {
                        name.push((c as char).to_ascii_uppercase());
                    }
                    match name.as_str() {
                        "T" => Ok(StepValue::Bool(true)),
                        "F" => Ok(StepValue::Bool(false)),
                        _ => Ok(StepValue::Enum(name)),
                    }
                }
            }
            b'+' | b'-' | b'0'..=b'9' => self.parse_number(),
            b'A'..=b'Z' | b'a'..=b'z' | b'_' => {
                let name = self.read_ident_upper();
                self.skip_ws_and_comments();
                if self.peek() == Some(b'(') {
                    self.pos += 1;
                    let inner = self.parse_value(depth + 1)?;
                    self.skip_ws_and_comments();
                    if self.peek() != Some(b')') {
                        return Err(OpenBrepError::InvalidStep(format!(
                            "expected ')' after typed parameter {name}"
                        )));
                    }
                    self.pos += 1;
                    Ok(StepValue::TypedParam(name, Box::new(inner)))
                } else {
                    Ok(StepValue::Enum(name))
                }
            }
            b'"' => {
                // Binary literal `"..."` in STEP P21 (rare)
                self.pos += 1;
                let start = self.pos;
                while let Some(c) = self.peek() {
                    self.pos += 1;
                    if c == b'"' {
                        let s = String::from_utf8_lossy(&self.src[start..self.pos - 1]).into_owned();
                        return Ok(StepValue::String(s));
                    }
                }
                Err(OpenBrepError::InvalidStep("unterminated binary literal".into()))
            }
            other => Err(OpenBrepError::InvalidStep(format!(
                "unexpected byte 0x{other:02X} in value"
            ))),
        }
    }

    fn parse_number(&mut self) -> Result<StepValue> {
        let start = self.pos;
        let mut is_float = false;
        let mut has_d_exp = false;
        if matches!(self.peek(), Some(b'+' | b'-')) {
            self.pos += 1;
        }
        while let Some(b) = self.peek() {
            if b.is_ascii_digit() {
                self.pos += 1;
            } else {
                break;
            }
        }
        if self.peek() == Some(b'.') {
            is_float = true;
            self.pos += 1;
            while let Some(b) = self.peek() {
                if b.is_ascii_digit() {
                    self.pos += 1;
                } else {
                    break;
                }
            }
        }
        if matches!(self.peek(), Some(b'e' | b'E' | b'd' | b'D')) {
            if matches!(self.peek(), Some(b'd' | b'D')) {
                has_d_exp = true;
            }
            is_float = true;
            self.pos += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            while let Some(b) = self.peek() {
                if b.is_ascii_digit() {
                    self.pos += 1;
                } else {
                    break;
                }
            }
        }
        let raw = std::str::from_utf8(&self.src[start..self.pos])
            .map_err(|_| OpenBrepError::InvalidStep("non-UTF8 number".into()))?;
        if is_float {
            let parsed = if has_d_exp {
                raw.replace(['d', 'D'], "E").parse::<f64>()
            } else {
                raw.parse::<f64>()
            };
            let v = parsed.map_err(|_| OpenBrepError::InvalidStep(format!("invalid real '{raw}'")))?;
            if !v.is_finite() {
                return Err(OpenBrepError::InvalidStep(format!("non-finite real '{raw}'")));
            }
            Ok(StepValue::Real(v))
        } else if let Ok(iv) = raw.parse::<i64>() {
            Ok(StepValue::Int(iv))
        } else if let Ok(fv) = raw.parse::<f64>() {
            Ok(StepValue::Real(fv))
        } else {
            Err(OpenBrepError::InvalidStep(format!("invalid integer '{raw}'")))
        }
    }

    fn parse_arg_list(&mut self, depth: usize) -> Result<Vec<StepValue>> {
        self.skip_ws_and_comments();
        if self.peek() != Some(b'(') {
            return Err(OpenBrepError::InvalidStep("expected '(' for argument list".into()));
        }
        self.pos += 1;
        let mut args = Vec::new();
        loop {
            self.skip_ws_and_comments();
            match self.peek() {
                Some(b')') => {
                    self.pos += 1;
                    return Ok(args);
                }
                Some(_) => {
                    args.push(self.parse_value(depth + 1)?);
                    self.skip_ws_and_comments();
                    match self.peek() {
                        Some(b',') => self.pos += 1,
                        Some(b')') => {
                            self.pos += 1;
                            return Ok(args);
                        }
                        _ => {
                            return Err(OpenBrepError::InvalidStep(
                                "expected ',' or ')' in argument list".into(),
                            ));
                        }
                    }
                }
                None => return Err(OpenBrepError::InvalidStep("unterminated argument list".into())),
            }
        }
    }

    fn parse_record(&mut self, depth: usize) -> Result<StepRecord> {
        self.skip_ws_and_comments();
        let name = self.read_ident_upper();
        if name.is_empty() {
            return Err(OpenBrepError::InvalidStep("expected entity type name".into()));
        }
        let args = self.parse_arg_list(depth)?;
        Ok(StepRecord { name, args })
    }

    fn parse_document(&mut self) -> Result<StepDocument> {
        let mut header = StepHeader::default();
        let mut entities: FxHashMap<u32, StepEntity> = FxHashMap::default();
        let mut skipped_malformed = 0usize;
        let mut saw_data_section = false;

        // Skip optional UTF-8 BOM
        if self.src.starts_with(&[0xEF, 0xBB, 0xBF]) {
            self.pos = 3;
        }

        // Advance through top-level sections: ISO-10303-21;, HEADER;, DATA;, END-ISO-10303-21;
        while self.pos < self.src.len() {
            self.skip_ws_and_comments();
            if self.pos >= self.src.len() {
                break;
            }
            let kw = self.read_ident_upper();
            if kw.is_empty() {
                self.pos += 1;
                continue;
            }
            match kw.as_str() {
                "ISO-10303-21" => {
                    self.skip_ws_and_comments();
                    if self.peek() == Some(b';') {
                        self.pos += 1;
                    }
                }
                "HEADER" => {
                    self.skip_ws_and_comments();
                    if self.peek() == Some(b';') {
                        self.pos += 1;
                    }
                    self.parse_header_section(&mut header)?;
                }
                "DATA" => {
                    saw_data_section = true;
                    self.skip_ws_and_comments();
                    // STEP P21 Ed.3 allows DATA('name', ('schema'));
                    if self.peek() == Some(b'(') {
                        let _ = self.parse_arg_list(0);
                        self.skip_ws_and_comments();
                    }
                    if self.peek() == Some(b';') {
                        self.pos += 1;
                    }
                    self.parse_data_section(&mut entities, &mut skipped_malformed)?;
                }
                "END-ISO-10303-21" => {
                    break;
                }
                _ => {
                    self.skip_to_semicolon();
                }
            }
        }

        if !saw_data_section && entities.is_empty() {
            return Err(OpenBrepError::InvalidStep(
                "missing DATA section in STEP file".into(),
            ));
        }

        Ok(StepDocument {
            header,
            entities,
            skipped_malformed,
        })
    }

    fn parse_header_section(&mut self, header: &mut StepHeader) -> Result<()> {
        while self.pos < self.src.len() {
            self.skip_ws_and_comments();
            if self.pos >= self.src.len() {
                break;
            }
            let name = self.read_ident_upper();
            if name == "ENDSEC" {
                self.skip_ws_and_comments();
                if self.peek() == Some(b';') {
                    self.pos += 1;
                }
                return Ok(());
            }
            if name.is_empty() {
                self.skip_to_semicolon();
                continue;
            }
            let args = match self.parse_arg_list(0) {
                Ok(a) => a,
                Err(e @ OpenBrepError::LimitExceeded(_)) => return Err(e),
                Err(_) => {
                    self.skip_to_semicolon();
                    continue;
                }
            };
            self.skip_ws_and_comments();
            if self.peek() == Some(b';') {
                self.pos += 1;
            }

            match name.as_str() {
                "FILE_SCHEMA" => {
                    if let Some(list) = args.first().and_then(StepValue::as_list) {
                        for item in list {
                            if let Some(s) = item.as_str() {
                                header.schemas.push(s.to_owned());
                            }
                        }
                    }
                }
                "FILE_DESCRIPTION" => {
                    if let Some(list) = args.first().and_then(StepValue::as_list) {
                        for item in list {
                            if let Some(s) = item.as_str() {
                                header.descriptions.push(s.to_owned());
                            }
                        }
                    }
                }
                "FILE_NAME" => {
                    if let Some(s) = args.first().and_then(StepValue::as_str) {
                        header.file_name = s.to_owned();
                    }
                    if let Some(s) = args.get(1).and_then(StepValue::as_str) {
                        header.timestamp = s.to_owned();
                    }
                    if let Some(list) = args.get(2).and_then(StepValue::as_list) {
                        for item in list {
                            if let Some(s) = item.as_str() {
                                header.authors.push(s.to_owned());
                            }
                        }
                    }
                    if let Some(list) = args.get(3).and_then(StepValue::as_list) {
                        for item in list {
                            if let Some(s) = item.as_str() {
                                header.organizations.push(s.to_owned());
                            }
                        }
                    }
                    if let Some(s) = args.get(4).and_then(StepValue::as_str) {
                        header.preprocessor_version = s.to_owned();
                    }
                    if let Some(s) = args.get(5).and_then(StepValue::as_str) {
                        header.originating_system = s.to_owned();
                    }
                }
                _ => {}
            }
        }
        Ok(())
    }

    fn parse_data_section(
        &mut self,
        entities: &mut FxHashMap<u32, StepEntity>,
        skipped_malformed: &mut usize,
    ) -> Result<()> {
        while self.pos < self.src.len() {
            self.skip_ws_and_comments();
            let Some(b) = self.peek() else {
                break;
            };
            if b != b'#' {
                let kw = self.read_ident_upper();
                if kw == "ENDSEC" || kw == "END-ISO-10303-21" {
                    self.skip_ws_and_comments();
                    if self.peek() == Some(b';') {
                        self.pos += 1;
                    }
                    return Ok(());
                }
                self.skip_to_semicolon();
                continue;
            }

            if entities.len() >= self.limits.max_entities {
                return Err(OpenBrepError::LimitExceeded(format!(
                    "entity count exceeds limit {}",
                    self.limits.max_entities
                )));
            }

            self.pos += 1; // consume '#'
            let Some(id) = self.read_u32() else {
                *skipped_malformed += 1;
                self.skip_to_semicolon();
                continue;
            };
            self.skip_ws_and_comments();
            if self.peek() != Some(b'=') {
                *skipped_malformed += 1;
                self.skip_to_semicolon();
                continue;
            }
            self.pos += 1;
            self.skip_ws_and_comments();

            let parsed_entity = if self.peek() == Some(b'(') {
                self.parse_complex_entity()
            } else {
                self.parse_record(0).map(StepEntity::Simple)
            };

            match parsed_entity {
                Ok(ent) => {
                    self.skip_ws_and_comments();
                    if self.peek() == Some(b';') {
                        self.pos += 1;
                    } else {
                        self.skip_to_semicolon();
                    }
                    entities.insert(id, ent);
                }
                Err(e @ OpenBrepError::LimitExceeded(_)) => return Err(e),
                Err(_) => {
                    *skipped_malformed += 1;
                    self.skip_to_semicolon();
                }
            }
        }
        Ok(())
    }

    fn parse_complex_entity(&mut self) -> Result<StepEntity> {
        self.pos += 1; // consume '('
        let mut records = Vec::new();
        loop {
            self.skip_ws_and_comments();
            match self.peek() {
                Some(b')') => {
                    self.pos += 1;
                    if records.is_empty() {
                        return Err(OpenBrepError::InvalidStep("empty complex entity".into()));
                    }
                    return Ok(StepEntity::Complex(records));
                }
                Some(_) => {
                    records.push(self.parse_record(1)?);
                }
                None => {
                    return Err(OpenBrepError::InvalidStep("unterminated complex entity".into()));
                }
            }
        }
    }
}

/// Decode ISO 10303-21 escape sequences inside a STEP string literal:
/// `\X2\XXXX...\X0\` (UTF-16BE), `\X4\XXXXXXXX...\X0\` (UTF-32BE),
/// `\X\XX` (Latin-1 byte), `\S\c` (ISO-8859-1 high byte), `\\` -> `\`.
pub fn decode_step_string(raw: &[u8]) -> String {
    let mut out = String::with_capacity(raw.len());
    let mut i = 0usize;
    let len = raw.len();
    while i < len {
        if raw[i] == b'\\' && i + 1 < len {
            if raw[i + 1] == b'\\' {
                out.push('\\');
                i += 2;
                continue;
            }
            // \X2\...\X0\
            if i + 4 <= len
                && (raw[i + 1] == b'X' || raw[i + 1] == b'x')
                && raw[i + 2] == b'2'
                && raw[i + 3] == b'\\'
            {
                let start = i + 4;
                if let Some(end_rel) = find_x0_terminator(&raw[start..]) {
                    let hex = &raw[start..start + end_rel];
                    decode_utf16_hex(hex, &mut out);
                    i = start + end_rel + 4;
                    continue;
                }
            }
            // \X4\...\X0\
            if i + 4 <= len
                && (raw[i + 1] == b'X' || raw[i + 1] == b'x')
                && raw[i + 2] == b'4'
                && raw[i + 3] == b'\\'
            {
                let start = i + 4;
                if let Some(end_rel) = find_x0_terminator(&raw[start..]) {
                    let hex = &raw[start..start + end_rel];
                    decode_utf32_hex(hex, &mut out);
                    i = start + end_rel + 4;
                    continue;
                }
            }
            // \X\XX
            if i + 5 <= len
                && (raw[i + 1] == b'X' || raw[i + 1] == b'x')
                && raw[i + 2] == b'\\'
            {
                if let Some(byte) = parse_hex_u8(raw[i + 3], raw[i + 4]) {
                    out.push(char::from(byte));
                    i += 5;
                    continue;
                }
            }
            // \S\c (ISO-8859-1 character + 0x80)
            if i + 4 <= len
                && (raw[i + 1] == b'S' || raw[i + 1] == b's')
                && raw[i + 2] == b'\\'
            {
                let code = raw[i + 3].wrapping_add(0x80);
                out.push(char::from(code));
                i += 4;
                continue;
            }
            // \N\ (newline) or \T\ (tab)
            if i + 3 <= len && raw[i + 2] == b'\\' {
                match raw[i + 1] {
                    b'N' | b'n' => {
                        out.push('\n');
                        i += 3;
                        continue;
                    }
                    b'T' | b't' => {
                        out.push('\t');
                        i += 3;
                        continue;
                    }
                    _ => {}
                }
            }
        }
        // Pass through valid UTF-8 sequences or single Latin-1 byte
        if raw[i] < 0x80 {
            out.push(raw[i] as char);
            i += 1;
        } else if let Ok(s) = std::str::from_utf8(&raw[i..]) {
            if let Some(ch) = s.chars().next() {
                out.push(ch);
                i += ch.len_utf8();
            } else {
                i += 1;
            }
        } else {
            out.push(char::from(raw[i]));
            i += 1;
        }
    }
    out
}

fn find_x0_terminator(slice: &[u8]) -> Option<usize> {
    if slice.len() < 4 {
        return None;
    }
    (0..=slice.len() - 4).find(|&j| {
        slice[j] == b'\\'
            && (slice[j + 1] == b'X' || slice[j + 1] == b'x')
            && slice[j + 2] == b'0'
            && slice[j + 3] == b'\\'
    })
}

fn hex_nibble(b: u8) -> Option<u32> {
    match b {
        b'0'..=b'9' => Some(u32::from(b - b'0')),
        b'a'..=b'f' => Some(u32::from(b - b'a') + 10),
        b'A'..=b'F' => Some(u32::from(b - b'A') + 10),
        _ => None,
    }
}

fn parse_hex_u8(hi: u8, lo: u8) -> Option<u8> {
    Some(((hex_nibble(hi)? << 4) | hex_nibble(lo)?) as u8)
}

fn decode_utf16_hex(hex: &[u8], out: &mut String) {
    let mut units = Vec::with_capacity(hex.len() / 4);
    let mut i = 0;
    while i + 4 <= hex.len() {
        if let (Some(a), Some(b), Some(c), Some(d)) = (
            hex_nibble(hex[i]),
            hex_nibble(hex[i + 1]),
            hex_nibble(hex[i + 2]),
            hex_nibble(hex[i + 3]),
        ) {
            units.push(((a << 12) | (b << 8) | (c << 4) | d) as u16);
        }
        i += 4;
    }
    for ch in std::char::decode_utf16(units) {
        out.push(ch.unwrap_or('\u{FFFD}'));
    }
}

fn decode_utf32_hex(hex: &[u8], out: &mut String) {
    let mut i = 0;
    while i + 8 <= hex.len() {
        let mut val = 0u32;
        let mut ok = true;
        for &b in &hex[i..i + 8] {
            if let Some(n) = hex_nibble(b) {
                val = (val << 4) | n;
            } else {
                ok = false;
                break;
            }
        }
        if ok {
            out.push(char::from_u32(val).unwrap_or('\u{FFFD}'));
        }
        i += 8;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parse_multiline_comments_complex_and_escapes() {
        let step = br#"ISO-10303-21;
/* Top comment */
HEADER;
FILE_DESCRIPTION(('OpenCAM /* not comment */ test'), '2;1');
FILE_NAME('part_\X2\04120430043B\X0\.stp', '2026-01-01', ('Engineer'), ('Org'), 'v1', 'CAD', '');
FILE_SCHEMA(('AUTOMOTIVE_DESIGN { 1 0 10303 214 1 1 1 1 }'));
ENDSEC;
DATA;
#1 = CARTESIAN_POINT(
  'pt''1', /* inline comment */
  (1., -2.5E+1, .5)
);
#2 = (
  LENGTH_UNIT()
  NAMED_UNIT(*)
  SI_UNIT(.MILLI., .METRE.)
);
#3 = TRIMMED_CURVE('c', #1, (PARAMETER_VALUE(0.0)), (PARAMETER_VALUE(1.0)), .T., .PARAMETER.);
ENDSEC;
END-ISO-10303-21;
"#;
        let doc = StepDocument::parse_bytes(step).expect("valid STEP");
        assert_eq!(doc.header.schemas.len(), 1);
        assert!(doc.header.file_name.contains("Вал"));
        assert_eq!(doc.entities.len(), 3);
        let p = doc.get_record(1, "CARTESIAN_POINT").expect("point");
        assert_eq!(p.str_arg(0), Some("pt'1"));
        let coords = p.list_arg(1).expect("coords");
        assert_eq!(coords[0].as_f64(), Some(1.0));
        assert_eq!(coords[1].as_f64(), Some(-25.0));
        assert_eq!(coords[2].as_f64(), Some(0.5));
        let u = doc.get(2).expect("complex unit");
        assert!(u.has_record("LENGTH_UNIT"));
        assert!(u.has_record("SI_UNIT"));
    }

    #[test]
    fn test_anti_dos_limits_and_corrupt_input() {
        assert!(StepDocument::parse_bytes(b"").is_err());
        assert!(StepDocument::parse_bytes(b"random garbage \xff\xfe").is_err());
        let nested = format!(
            "ISO-10303-21;HEADER;ENDSEC;DATA;#1=A({}1{});ENDSEC;END-ISO-10303-21;",
            "(".repeat(80),
            ")".repeat(80)
        );
        let err = StepDocument::parse_bytes(nested.as_bytes()).unwrap_err();
        assert!(matches!(err, OpenBrepError::LimitExceeded(_)));
    }
}
