//! Bounded pure-Rust OpenUSD ASCII (`.usda`) stage parser (`S2`).
//!
//! Treats every byte as hostile: enforces explicit resource budgets (`UsdaLimits`),
//! never panics, uses `BTreeMap` everywhere for deterministic output, and supports
//! stage metadata, nested `def`/`over`/`class` prims, `apiSchemas`, typed scalar/tuple/array
//! attributes, `rel` target paths, `xformOpOrder`, and `.timeSamples`.

#![forbid(unsafe_code)]

use core::fmt;
use std::collections::BTreeMap;

use crate::math::{Mat4, quat_from_axis_angle, quat_mul};

/// Resource limits for bounded `.usda` parsing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UsdaLimits {
    pub max_bytes: usize,
    pub max_prims: usize,
    pub max_depth: usize,
    pub max_attributes_per_prim: usize,
    pub max_array_elements: usize,
}

impl Default for UsdaLimits {
    fn default() -> Self {
        Self {
            max_bytes: 32 * 1024 * 1024,
            max_prims: 100_000,
            max_depth: 128,
            max_attributes_per_prim: 512,
            max_array_elements: 2_000_000,
        }
    }
}

/// Structured errors returned by the quarantined USD adapter.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum UsdAdapterError {
    Malformed { pos: usize, detail: String },
    ResourceBound { detail: String },
    KinematicTree { detail: String },
    Io { detail: String },
}

impl fmt::Display for UsdAdapterError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Malformed { pos, detail } => write!(f, "malformed USDA at byte {pos}: {detail}"),
            Self::ResourceBound { detail } => write!(f, "USDA resource bound exceeded: {detail}"),
            Self::KinematicTree { detail } => write!(f, "USD kinematic tree refusal: {detail}"),
            Self::Io { detail } => write!(f, "USD adapter I/O error: {detail}"),
        }
    }
}

impl std::error::Error for UsdAdapterError {}

/// Typed OpenUSD attribute value subset relevant to robotics physics stages.
#[derive(Clone, Debug, PartialEq)]
pub enum UsdValue {
    Bool(bool),
    Int(i64),
    Float(f64),
    String(String),
    Vec2([f64; 2]),
    Vec3([f64; 3]),
    Vec4([f64; 4]),
    Matrix4([[f64; 4]; 4]),
    FloatArray(Vec<f64>),
    IntArray(Vec<i64>),
    StringArray(Vec<String>),
    Vec3Array(Vec<[f64; 3]>),
    PathList(Vec<String>),
}

impl UsdValue {
    #[must_use]
    pub fn as_f64(&self) -> Option<f64> {
        match *self {
            Self::Float(v) => Some(v),
            Self::Int(v) => Some(v as f64),
            _ => None,
        }
    }

    #[must_use]
    pub fn as_i64(&self) -> Option<i64> {
        match *self {
            Self::Int(v) => Some(v),
            Self::Float(v) if v.is_finite() => Some(v as i64),
            _ => None,
        }
    }

    #[must_use]
    pub fn as_bool(&self) -> Option<bool> {
        match *self {
            Self::Bool(b) => Some(b),
            Self::Int(v) => Some(v != 0),
            _ => None,
        }
    }

    #[must_use]
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(s) => Some(s.as_str()),
            _ => None,
        }
    }

    #[must_use]
    pub fn as_vec3(&self) -> Option<[f64; 3]> {
        match *self {
            Self::Vec3(v) => Some(v),
            _ => None,
        }
    }

    #[must_use]
    pub fn as_vec4(&self) -> Option<[f64; 4]> {
        match *self {
            Self::Vec4(v) => Some(v),
            _ => None,
        }
    }

    #[must_use]
    pub fn as_float_array(&self) -> Option<&[f64]> {
        match self {
            Self::FloatArray(v) => Some(v.as_slice()),
            _ => None,
        }
    }

    #[must_use]
    pub fn as_string_array(&self) -> Option<&[String]> {
        match self {
            Self::StringArray(v) => Some(v.as_slice()),
            _ => None,
        }
    }

    #[must_use]
    pub fn as_paths(&self) -> Option<&[String]> {
        match self {
            Self::PathList(v) => Some(v.as_slice()),
            _ => None,
        }
    }
}

/// One attribute or relationship entry on a [`UsdPrim`].
#[derive(Clone, Debug, PartialEq)]
pub struct UsdAttribute {
    pub type_name: String,
    pub is_uniform: bool,
    pub value: Option<UsdValue>,
    pub time_samples: Vec<(f64, UsdValue)>,
}

/// One prim in a parsed `.usda` stage.
#[derive(Clone, Debug, PartialEq)]
pub struct UsdPrim {
    pub specifier: String,
    pub type_name: String,
    pub name: String,
    pub path: String,
    pub api_schemas: Vec<String>,
    pub attributes: BTreeMap<String, UsdAttribute>,
    pub children: Vec<usize>,
    pub parent: Option<usize>,
}

impl UsdPrim {
    #[must_use]
    pub fn has_api(&self, api: &str) -> bool {
        self.api_schemas.iter().any(|s| s == api)
    }

    #[must_use]
    pub fn attr(&self, name: &str) -> Option<&UsdValue> {
        self.attributes.get(name).and_then(|a| a.value.as_ref())
    }

    #[must_use]
    pub fn rel_targets(&self, name: &str) -> &[String] {
        self.attr(name).and_then(UsdValue::as_paths).unwrap_or(&[])
    }

    /// Evaluate local transformation matrix and whether `!resetXformStack!` is active,
    /// honoring `xformOpOrder` (OpenUSD applies ops from right to left in column convention,
    /// i.e., left to right in row-vector convention: wait — in OpenUSD row-vector convention
    /// `p_parent = p_local * M_op_n * ... * M_op_0`, so the LAST op in `xformOpOrder` acts
    /// FIRST on local coordinates!).
    #[must_use]
    pub fn local_xform(&self) -> (Mat4, bool) {
        let order: Vec<String> = if let Some(arr) =
            self.attr("xformOpOrder").and_then(UsdValue::as_string_array)
        {
            arr.to_vec()
        } else {
            // Synthesize deterministic order if explicit xformOpOrder omitted.
            let mut ops = Vec::new();
            for key in self.attributes.keys() {
                if key.starts_with("xformOp:") {
                    ops.push(key.clone());
                }
            }
            ops
        };

        let mut resets = false;
        let mut op_mats: Vec<Mat4> = Vec::new();
        for op in &order {
            if op == "!resetXformStack!" {
                resets = true;
                continue;
            }
            let (inverted, attr_name) = match op.strip_prefix("!invert!") {
                Some(stripped) => (true, stripped),
                None => (false, op.as_str()),
            };
            let Some(val) = self.attr(attr_name) else {
                continue;
            };
            let mut m = xform_op_matrix(attr_name, val);
            if inverted && let Some((inv, _)) = m.inverse_affine() {
                m = inv;
            }
            op_mats.push(m);
        }
        // In OpenUSD row-vector convention, xformOpOrder = [T, R, S] means
        // p_parent = (((p_local * S) * R) * T) => M_local = S * R * T!
        let mut local = Mat4::IDENTITY;
        for m in op_mats.into_iter().rev() {
            local = local.mul(m);
        }
        (local, resets)
    }
}

fn euler_quat_order(order: [usize; 3], deg: [f64; 3]) -> [f64; 4] {
    let axes = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    // OpenUSD row-vector Euler op `rotateABC` applies A first, then B, then C:
    // column-vector quaternion composition is q_C * q_B * q_A.
    let qa = quat_from_axis_angle(axes[order[0]], deg[order[0]].to_radians());
    let qb = quat_from_axis_angle(axes[order[1]], deg[order[1]].to_radians());
    let qc = quat_from_axis_angle(axes[order[2]], deg[order[2]].to_radians());
    quat_mul(qc, quat_mul(qb, qa))
}

fn xform_op_matrix(op: &str, val: &UsdValue) -> Mat4 {
    let base = op.strip_prefix("xformOp:").unwrap_or(op);
    let kind = base.split(':').next().unwrap_or(base);
    match kind {
        "translate" => val.as_vec3().map_or(Mat4::IDENTITY, Mat4::from_translation),
        "scale" => val.as_vec3().map_or(Mat4::IDENTITY, Mat4::from_scale),
        "orient" => val
            .as_vec4()
            .map_or(Mat4::IDENTITY, |q| Mat4::from_quat_translation(q, [0.0; 3])),
        "rotateX" => val.as_f64().map_or(Mat4::IDENTITY, |deg| {
            Mat4::from_quat_translation(
                quat_from_axis_angle([1.0, 0.0, 0.0], deg.to_radians()),
                [0.0; 3],
            )
        }),
        "rotateY" => val.as_f64().map_or(Mat4::IDENTITY, |deg| {
            Mat4::from_quat_translation(
                quat_from_axis_angle([0.0, 1.0, 0.0], deg.to_radians()),
                [0.0; 3],
            )
        }),
        "rotateZ" => val.as_f64().map_or(Mat4::IDENTITY, |deg| {
            Mat4::from_quat_translation(
                quat_from_axis_angle([0.0, 0.0, 1.0], deg.to_radians()),
                [0.0; 3],
            )
        }),
        "rotateXYZ" => val.as_vec3().map_or(Mat4::IDENTITY, |d| {
            Mat4::from_quat_translation(euler_quat_order([0, 1, 2], d), [0.0; 3])
        }),
        "rotateXZY" => val.as_vec3().map_or(Mat4::IDENTITY, |d| {
            Mat4::from_quat_translation(euler_quat_order([0, 2, 1], d), [0.0; 3])
        }),
        "rotateYXZ" => val.as_vec3().map_or(Mat4::IDENTITY, |d| {
            Mat4::from_quat_translation(euler_quat_order([1, 0, 2], d), [0.0; 3])
        }),
        "rotateYZX" => val.as_vec3().map_or(Mat4::IDENTITY, |d| {
            Mat4::from_quat_translation(euler_quat_order([1, 2, 0], d), [0.0; 3])
        }),
        "rotateZXY" => val.as_vec3().map_or(Mat4::IDENTITY, |d| {
            Mat4::from_quat_translation(euler_quat_order([2, 0, 1], d), [0.0; 3])
        }),
        "rotateZYX" => val.as_vec3().map_or(Mat4::IDENTITY, |d| {
            Mat4::from_quat_translation(euler_quat_order([2, 1, 0], d), [0.0; 3])
        }),
        "transform" => match *val {
            UsdValue::Matrix4(rows) => Mat4::from_rows(rows),
            _ => Mat4::IDENTITY,
        },
        _ => Mat4::IDENTITY,
    }
}

/// Parsed OpenUSD ASCII stage.
#[derive(Clone, Debug, PartialEq)]
pub struct UsdStage {
    pub default_prim: Option<String>,
    pub up_axis: String,
    pub meters_per_unit: f64,
    pub time_codes_per_second: f64,
    /// Arena of prims; index `0` is always the pseudo-root `"/"`.
    pub prims: Vec<UsdPrim>,
    /// Deterministic path → prim index lookup.
    pub prim_by_path: BTreeMap<String, usize>,
}

impl UsdStage {
    #[must_use]
    pub fn prim_by_path(&self, path: &str) -> Option<&UsdPrim> {
        self.prim_by_path.get(path).map(|&idx| &self.prims[idx])
    }

    #[must_use]
    pub fn prim_index(&self, path: &str) -> Option<usize> {
        self.prim_by_path.get(path).copied()
    }

    /// Compute local-to-world transform of prim `idx` (row-vector convention: `p_world = p_local * M`).
    #[must_use]
    pub fn local_to_world(&self, idx: usize) -> Mat4 {
        let mut chain = Vec::new();
        let mut cur = Some(idx);
        while let Some(i) = cur {
            if i == 0 {
                break;
            }
            let (m, resets) = self.prims[i].local_xform();
            chain.push(m);
            if resets {
                break;
            }
            cur = self.prims[i].parent;
        }
        // `chain[0]` is `idx`'s local transform; `chain.last()` is top ancestor.
        // In row-vector convention: `p_world = p_local * M_local * M_parent * ... * M_root`.
        let mut total = Mat4::IDENTITY;
        for m in chain {
            total = total.mul(m);
        }
        total
    }
}

/// Parse a `.usda` stage using default [`UsdaLimits`].
pub fn parse_usda(src: &str) -> Result<UsdStage, UsdAdapterError> {
    parse_usda_with_limits(src, &UsdaLimits::default())
}

/// Parse a `.usda` stage with explicit [`UsdaLimits`].
pub fn parse_usda_with_limits(src: &str, limits: &UsdaLimits) -> Result<UsdStage, UsdAdapterError> {
    if src.len() > limits.max_bytes {
        return Err(UsdAdapterError::ResourceBound {
            detail: format!("stage size {} exceeds limit {}", src.len(), limits.max_bytes),
        });
    }
    let mut p = Parser::new(src, *limits);
    p.skip_ws_and_comments();
    // Optional `#usda 1.0` header was consumed as a `#` comment; validate non-empty ASCII stage.
    let mut stage = UsdStage {
        default_prim: None,
        up_axis: "Z".to_owned(),
        meters_per_unit: 1.0,
        time_codes_per_second: 24.0,
        prims: vec![UsdPrim {
            specifier: "root".to_owned(),
            type_name: String::new(),
            name: String::new(),
            path: "/".to_owned(),
            api_schemas: Vec::new(),
            attributes: BTreeMap::new(),
            children: Vec::new(),
            parent: None,
        }],
        prim_by_path: BTreeMap::from([("/".to_owned(), 0usize)]),
    };

    if p.peek() == Some(b'(') {
        let meta = p.parse_metadata_block()?;
        if let Some(dp) = meta.get("defaultPrim").and_then(UsdValue::as_str) {
            stage.default_prim = Some(if dp.starts_with('/') {
                dp.to_owned()
            } else {
                format!("/{dp}")
            });
        }
        if let Some(ua) = meta.get("upAxis").and_then(UsdValue::as_str) {
            stage.up_axis = ua.to_owned();
        }
        if let Some(mpu) = meta.get("metersPerUnit").and_then(UsdValue::as_f64)
            && mpu.is_finite()
            && mpu > 0.0
        {
            stage.meters_per_unit = mpu;
        }
        if let Some(tcps) = meta.get("timeCodesPerSecond").and_then(UsdValue::as_f64)
            && tcps.is_finite()
            && tcps > 0.0
        {
            stage.time_codes_per_second = tcps;
        }
    }

    while !p.is_eof() {
        p.skip_ws_and_comments();
        if p.is_eof() {
            break;
        }
        p.parse_prim(&mut stage, 0, 1)?;
    }
    Ok(stage)
}

struct Parser<'a> {
    src: &'a str,
    bytes: &'a [u8],
    pos: usize,
    limits: UsdaLimits,
}

impl<'a> Parser<'a> {
    fn new(src: &'a str, limits: UsdaLimits) -> Self {
        Self {
            src,
            bytes: src.as_bytes(),
            pos: 0,
            limits,
        }
    }

    fn is_eof(&self) -> bool {
        self.pos >= self.bytes.len()
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn err(&self, detail: impl Into<String>) -> UsdAdapterError {
        UsdAdapterError::Malformed {
            pos: self.pos,
            detail: detail.into(),
        }
    }

    fn skip_ws_and_comments(&mut self) {
        loop {
            while let Some(b) = self.peek() {
                if b.is_ascii_whitespace() || b == b';' {
                    self.pos += 1;
                } else {
                    break;
                }
            }
            if self.bytes[self.pos..].starts_with(b"#")
                || self.bytes[self.pos..].starts_with(b"//")
            {
                while let Some(b) = self.peek() {
                    self.pos += 1;
                    if b == b'\n' {
                        break;
                    }
                }
            } else if self.bytes[self.pos..].starts_with(b"/*") {
                self.pos += 2;
                while self.pos + 1 < self.bytes.len()
                    && !self.bytes[self.pos..].starts_with(b"*/")
                {
                    self.pos += 1;
                }
                if self.bytes[self.pos..].starts_with(b"*/") {
                    self.pos += 2;
                }
            } else {
                break;
            }
        }
    }

    fn expect_byte(&mut self, expected: u8) -> Result<(), UsdAdapterError> {
        self.skip_ws_and_comments();
        if self.peek() == Some(expected) {
            self.pos += 1;
            Ok(())
        } else {
            Err(self.err(format!("expected '{}'", expected as char)))
        }
    }

    fn parse_ident(&mut self) -> Result<String, UsdAdapterError> {
        self.skip_ws_and_comments();
        let start = self.pos;
        while let Some(b) = self.peek() {
            if b.is_ascii_alphanumeric() || matches!(b, b'_' | b':' | b'.' | b'-' | b'[' | b']') {
                // Stop before `.timeSamples` only when requested? Keep `.` in attr names like `.timeSamples`
                self.pos += 1;
            } else {
                break;
            }
        }
        if self.pos == start {
            return Err(self.err("expected identifier"));
        }
        Ok(self.src[start..self.pos].to_owned())
    }

    fn parse_string(&mut self) -> Result<String, UsdAdapterError> {
        self.skip_ws_and_comments();
        // Handle triple-quoted doc strings """..."""
        if self.bytes[self.pos..].starts_with(b"\"\"\"") {
            self.pos += 3;
            let start = self.pos;
            while self.pos + 2 < self.bytes.len() && !self.bytes[self.pos..].starts_with(b"\"\"\"") {
                self.pos += 1;
            }
            let s = self.src[start..self.pos].to_owned();
            if self.bytes[self.pos..].starts_with(b"\"\"\"") {
                self.pos += 3;
            }
            return Ok(s);
        }
        if self.peek() != Some(b'"') {
            return Err(self.err("expected quoted string"));
        }
        self.pos += 1;
        let mut out = String::new();
        while let Some(b) = self.peek() {
            self.pos += 1;
            if b == b'"' {
                return Ok(out);
            }
            if b == b'\\' {
                if let Some(esc) = self.peek() {
                    self.pos += 1;
                    match esc {
                        b'n' => out.push('\n'),
                        b't' => out.push('\t'),
                        b'\\' => out.push('\\'),
                        b'"' => out.push('"'),
                        other => out.push(other as char),
                    }
                }
            } else {
                out.push(b as char);
            }
        }
        Err(self.err("unterminated string literal"))
    }

    fn parse_path_ref(&mut self) -> Result<String, UsdAdapterError> {
        self.skip_ws_and_comments();
        self.expect_byte(b'<')?;
        let start = self.pos;
        while let Some(b) = self.peek() {
            if b == b'>' {
                let s = self.src[start..self.pos].trim().to_owned();
                self.pos += 1;
                return Ok(s);
            }
            self.pos += 1;
        }
        Err(self.err("unterminated <path> reference"))
    }

    fn parse_number(&mut self) -> Result<f64, UsdAdapterError> {
        self.skip_ws_and_comments();
        let start = self.pos;
        if matches!(self.peek(), Some(b'+' | b'-')) {
            self.pos += 1;
        }
        while let Some(b) = self.peek() {
            if b.is_ascii_digit() || matches!(b, b'.' | b'e' | b'E') {
                self.pos += 1;
                if matches!(b, b'e' | b'E') && matches!(self.peek(), Some(b'+' | b'-')) {
                    self.pos += 1;
                }
            } else {
                break;
            }
        }
        let s = &self.src[start..self.pos];
        if s.is_empty() {
            return Err(self.err("expected number"));
        }
        let v: f64 = s.parse().map_err(|_| self.err(format!("invalid number {s:?}")))?;
        if !v.is_finite() {
            return Err(self.err(format!("non-finite number {s:?}")));
        }
        Ok(v)
    }

    fn parse_metadata_block(&mut self) -> Result<BTreeMap<String, UsdValue>, UsdAdapterError> {
        self.expect_byte(b'(')?;
        let mut out = BTreeMap::new();
        loop {
            self.skip_ws_and_comments();
            if self.peek() == Some(b')') {
                self.pos += 1;
                break;
            }
            if self.is_eof() {
                return Err(self.err("unterminated metadata (...) block"));
            }
            if self.peek() == Some(b'"') {
                let _doc = self.parse_string()?;
                continue;
            }
            let first = self.parse_ident()?;
            let key = if matches!(first.as_str(), "prepend" | "append" | "add" | "delete") {
                self.parse_ident()?
            } else {
                first
            };
            self.skip_ws_and_comments();
            if self.peek() == Some(b'=') {
                self.pos += 1;
                self.skip_ws_and_comments();
                if self.peek() == Some(b'{') {
                    self.skip_balanced(b'{', b'}')?;
                } else {
                    let val = self.parse_value()?;
                    out.insert(key, val);
                }
            } else if self.peek() == Some(b'{') {
                self.skip_balanced(b'{', b'}')?;
            }
        }
        Ok(out)
    }

    fn skip_balanced(&mut self, open: u8, close: u8) -> Result<(), UsdAdapterError> {
        self.expect_byte(open)?;
        let mut depth = 1usize;
        while !self.is_eof() && depth > 0 {
            self.skip_ws_and_comments();
            match self.peek() {
                Some(b'"') => {
                    let _ = self.parse_string()?;
                }
                Some(b) if b == open => {
                    self.pos += 1;
                    depth += 1;
                }
                Some(b) if b == close => {
                    self.pos += 1;
                    depth -= 1;
                }
                Some(_) => {
                    self.pos += 1;
                }
                None => break,
            }
        }
        if depth != 0 {
            return Err(self.err("unbalanced delimiter block"));
        }
        Ok(())
    }

    fn parse_tuple_or_matrix(&mut self) -> Result<UsdValue, UsdAdapterError> {
        self.expect_byte(b'(')?;
        self.skip_ws_and_comments();
        if self.peek() == Some(b'(') {
            // 4x4 matrix `((r0), (r1), (r2), (r3))`
            let mut rows = [[0.0_f64; 4]; 4];
            for r in &mut rows {
                self.expect_byte(b'(')?;
                for c in 0..4 {
                    r[c] = self.parse_number()?;
                    self.skip_ws_and_comments();
                    if self.peek() == Some(b',') {
                        self.pos += 1;
                    }
                }
                self.expect_byte(b')')?;
                self.skip_ws_and_comments();
                if self.peek() == Some(b',') {
                    self.pos += 1;
                }
            }
            self.expect_byte(b')')?;
            return Ok(UsdValue::Matrix4(rows));
        }
        let mut nums = Vec::new();
        loop {
            self.skip_ws_and_comments();
            if self.peek() == Some(b')') {
                self.pos += 1;
                break;
            }
            nums.push(self.parse_number()?);
            self.skip_ws_and_comments();
            if self.peek() == Some(b',') {
                self.pos += 1;
            }
        }
        match nums.len() {
            2 => Ok(UsdValue::Vec2([nums[0], nums[1]])),
            3 => Ok(UsdValue::Vec3([nums[0], nums[1], nums[2]])),
            4 => Ok(UsdValue::Vec4([nums[0], nums[1], nums[2], nums[3]])),
            _ => Ok(UsdValue::FloatArray(nums)),
        }
    }

    fn parse_array(&mut self) -> Result<UsdValue, UsdAdapterError> {
        self.expect_byte(b'[')?;
        self.skip_ws_and_comments();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(UsdValue::FloatArray(Vec::new()));
        }
        match self.peek() {
            Some(b'"') => {
                let mut out = Vec::new();
                loop {
                    self.skip_ws_and_comments();
                    if self.peek() == Some(b']') {
                        self.pos += 1;
                        break;
                    }
                    if out.len() >= self.limits.max_array_elements {
                        return Err(UsdAdapterError::ResourceBound {
                            detail: "string array exceeds max_array_elements".to_owned(),
                        });
                    }
                    out.push(self.parse_string()?);
                    self.skip_ws_and_comments();
                    if self.peek() == Some(b',') {
                        self.pos += 1;
                    }
                }
                Ok(UsdValue::StringArray(out))
            }
            Some(b'<') => {
                let mut out = Vec::new();
                loop {
                    self.skip_ws_and_comments();
                    if self.peek() == Some(b']') {
                        self.pos += 1;
                        break;
                    }
                    if out.len() >= self.limits.max_array_elements {
                        return Err(UsdAdapterError::ResourceBound {
                            detail: "path array exceeds max_array_elements".to_owned(),
                        });
                    }
                    out.push(self.parse_path_ref()?);
                    self.skip_ws_and_comments();
                    if self.peek() == Some(b',') {
                        self.pos += 1;
                    }
                }
                Ok(UsdValue::PathList(out))
            }
            Some(b'(') => {
                let mut out = Vec::new();
                loop {
                    self.skip_ws_and_comments();
                    if self.peek() == Some(b']') {
                        self.pos += 1;
                        break;
                    }
                    if out.len() >= self.limits.max_array_elements {
                        return Err(UsdAdapterError::ResourceBound {
                            detail: "vec3 array exceeds max_array_elements".to_owned(),
                        });
                    }
                    let v = self.parse_tuple_or_matrix()?;
                    if let Some(v3) = v.as_vec3() {
                        out.push(v3);
                    }
                    self.skip_ws_and_comments();
                    if self.peek() == Some(b',') {
                        self.pos += 1;
                    }
                }
                Ok(UsdValue::Vec3Array(out))
            }
            _ => {
                let mut floats = Vec::new();
                let mut all_int = true;
                let mut ints = Vec::new();
                loop {
                    self.skip_ws_and_comments();
                    if self.peek() == Some(b']') {
                        self.pos += 1;
                        break;
                    }
                    if floats.len() >= self.limits.max_array_elements {
                        return Err(UsdAdapterError::ResourceBound {
                            detail: "numeric array exceeds max_array_elements".to_owned(),
                        });
                    }
                    let start = self.pos;
                    let f = self.parse_number()?;
                    let tok = &self.src[start..self.pos];
                    if tok.contains('.') || tok.contains('e') || tok.contains('E') {
                        all_int = false;
                    } else if let Ok(iv) = tok.parse::<i64>() {
                        ints.push(iv);
                    } else {
                        all_int = false;
                    }
                    floats.push(f);
                    self.skip_ws_and_comments();
                    if self.peek() == Some(b',') {
                        self.pos += 1;
                    }
                }
                if all_int && ints.len() == floats.len() {
                    Ok(UsdValue::IntArray(ints))
                } else {
                    Ok(UsdValue::FloatArray(floats))
                }
            }
        }
    }

    fn parse_value(&mut self) -> Result<UsdValue, UsdAdapterError> {
        self.skip_ws_and_comments();
        match self.peek() {
            Some(b'"') => Ok(UsdValue::String(self.parse_string()?)),
            Some(b'@') => {
                self.pos += 1;
                let start = self.pos;
                while let Some(b) = self.peek() {
                    if b == b'@' {
                        let s = self.src[start..self.pos].to_owned();
                        self.pos += 1;
                        return Ok(UsdValue::String(s));
                    }
                    self.pos += 1;
                }
                Err(self.err("unterminated @asset@ path"))
            }
            Some(b'<') => Ok(UsdValue::PathList(vec![self.parse_path_ref()?])),
            Some(b'(') => self.parse_tuple_or_matrix(),
            Some(b'[') => self.parse_array(),
            Some(b) if b.is_ascii_digit() || matches!(b, b'+' | b'-' | b'.') => {
                let start = self.pos;
                let f = self.parse_number()?;
                let tok = &self.src[start..self.pos];
                if !tok.contains('.') && !tok.contains('e') && !tok.contains('E') {
                    if let Ok(iv) = tok.parse::<i64>() {
                        return Ok(UsdValue::Int(iv));
                    }
                }
                Ok(UsdValue::Float(f))
            }
            Some(_) => {
                let id = self.parse_ident()?;
                match id.as_str() {
                    "true" | "True" => Ok(UsdValue::Bool(true)),
                    "false" | "False" => Ok(UsdValue::Bool(false)),
                    "None" => Ok(UsdValue::String("None".to_owned())),
                    _ => Ok(UsdValue::String(id)),
                }
            }
            None => Err(self.err("unexpected EOF while parsing value")),
        }
    }

    fn parse_time_samples(&mut self) -> Result<Vec<(f64, UsdValue)>, UsdAdapterError> {
        self.expect_byte(b'{')?;
        let mut samples = Vec::new();
        loop {
            self.skip_ws_and_comments();
            if self.peek() == Some(b'}') {
                self.pos += 1;
                break;
            }
            if samples.len() >= self.limits.max_array_elements {
                return Err(UsdAdapterError::ResourceBound {
                    detail: "timeSamples exceeds max_array_elements".to_owned(),
                });
            }
            let tc = self.parse_number()?;
            self.expect_byte(b':')?;
            let val = self.parse_value()?;
            samples.push((tc, val));
            self.skip_ws_and_comments();
            if self.peek() == Some(b',') {
                self.pos += 1;
            }
        }
        Ok(samples)
    }

    fn parse_prim(
        &mut self,
        stage: &mut UsdStage,
        parent_idx: usize,
        depth: usize,
    ) -> Result<(), UsdAdapterError> {
        if depth > self.limits.max_depth {
            return Err(UsdAdapterError::ResourceBound {
                detail: format!("prim depth {depth} exceeds limit {}", self.limits.max_depth),
            });
        }
        if stage.prims.len() >= self.limits.max_prims {
            return Err(UsdAdapterError::ResourceBound {
                detail: format!("prim count exceeds limit {}", self.limits.max_prims),
            });
        }

        let specifier = self.parse_ident()?;
        if !matches!(specifier.as_str(), "def" | "over" | "class") {
            return Err(self.err(format!("unexpected prim specifier {specifier:?}")));
        }
        self.skip_ws_and_comments();
        let (type_name, name) = if self.peek() == Some(b'"') {
            (String::new(), self.parse_string()?)
        } else {
            let tn = self.parse_ident()?;
            let nm = self.parse_string()?;
            (tn, nm)
        };

        let mut api_schemas = Vec::new();
        self.skip_ws_and_comments();
        if self.peek() == Some(b'(') {
            let meta = self.parse_metadata_block()?;
            if let Some(arr) = meta.get("apiSchemas").and_then(UsdValue::as_string_array) {
                api_schemas.extend(arr.iter().cloned());
            }
        }

        let parent_path = stage.prims[parent_idx].path.clone();
        let path = if parent_path == "/" {
            format!("/{name}")
        } else {
            format!("{parent_path}/{name}")
        };
        let prim_idx = stage.prims.len();
        stage.prims.push(UsdPrim {
            specifier,
            type_name,
            name,
            path: path.clone(),
            api_schemas,
            attributes: BTreeMap::new(),
            children: Vec::new(),
            parent: Some(parent_idx),
        });
        stage.prims[parent_idx].children.push(prim_idx);
        stage.prim_by_path.insert(path, prim_idx);

        self.expect_byte(b'{')?;
        loop {
            self.skip_ws_and_comments();
            if self.peek() == Some(b'}') {
                self.pos += 1;
                break;
            }
            if self.is_eof() {
                return Err(self.err("unterminated prim { ... } body"));
            }

            let saved = self.pos;
            let tok = self.parse_ident()?;
            if matches!(tok.as_str(), "def" | "over" | "class") {
                self.pos = saved;
                self.parse_prim(stage, prim_idx, depth + 1)?;
                continue;
            }

            // Attribute / relationship statement.
            if stage.prims[prim_idx].attributes.len() >= self.limits.max_attributes_per_prim {
                return Err(UsdAdapterError::ResourceBound {
                    detail: "prim attribute count exceeds max_attributes_per_prim".to_owned(),
                });
            }

            let mut is_uniform = false;
            let mut cur = tok;
            while matches!(
                cur.as_str(),
                "custom" | "uniform" | "varying" | "prepend" | "append" | "add" | "delete"
            ) {
                if cur == "uniform" {
                    is_uniform = true;
                }
                cur = self.parse_ident()?;
            }
            let type_name = cur;
            let raw_attr_name = self.parse_ident()?;
            let (attr_name, is_time_samples) =
                if let Some(base) = raw_attr_name.strip_suffix(".timeSamples") {
                    (base.to_owned(), true)
                } else {
                    (raw_attr_name, false)
                };

            self.skip_ws_and_comments();
            let mut val = None;
            let mut ts = Vec::new();
            if self.peek() == Some(b'=') {
                self.pos += 1;
                self.skip_ws_and_comments();
                if is_time_samples {
                    ts = self.parse_time_samples()?;
                } else {
                    val = Some(self.parse_value()?);
                }
            }
            // Optional trailing attribute metadata `(...)`
            self.skip_ws_and_comments();
            if self.peek() == Some(b'(') {
                let _ = self.parse_metadata_block()?;
            }

            let entry = stage.prims[prim_idx]
                .attributes
                .entry(attr_name)
                .or_insert_with(|| UsdAttribute {
                    type_name: type_name.clone(),
                    is_uniform,
                    value: None,
                    time_samples: Vec::new(),
                });
            if let Some(v) = val {
                entry.value = Some(v);
            }
            if !ts.is_empty() {
                entry.time_samples = ts;
            }
        }
        Ok(())
    }
}
