#![forbid(unsafe_code)]
//! Hardened, zero-dependency pure-Rust XML reader for quarantined robot
//! descriptions (URDF & MJCF).
//!
//! Security & quarantine guarantees:
//! - Treats every input byte as hostile: strict UTF-8, NUL-byte rejection,
//!   never panics on malformed input.
//! - **XXE / entity-expansion defense**: unconditionally refuses `<!DOCTYPE`,
//!   `<!ENTITY`, `<!ELEMENT`, `<!ATTLIST`, `<!NOTATION`, and any non-standard
//!   named entity reference.
//! - **Bounded resources**: hard caps on total byte length, element nesting
//!   depth, total element count, attributes per element, and accumulated text
//!   bytes (`XmlLimits`).
//! - **Deterministic ordering & diagnostics**: preserves source attribute order
//!   without `HashMap`/`HashSet`, rejects duplicate attributes, and reports
//!   1-based `(line, col)` byte spans for every element, attribute, and error.

use core::fmt;

/// Default maximum XML input size (16 MiB).
pub const DEFAULT_MAX_XML_BYTES: usize = 16 * 1024 * 1024;
/// Default maximum element nesting depth.
pub const DEFAULT_MAX_XML_DEPTH: usize = 128;
/// Default maximum total element count.
pub const DEFAULT_MAX_XML_NODES: usize = 200_000;
/// Default maximum attributes per element.
pub const DEFAULT_MAX_XML_ATTRIBUTES: usize = 128;
/// Default maximum decoded text bytes across the document (4 MiB).
pub const DEFAULT_MAX_XML_TEXT_BYTES: usize = 4 * 1024 * 1024;

/// Resource limits enforced while parsing untrusted XML bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct XmlLimits {
    /// Maximum raw input size in bytes.
    pub max_bytes: usize,
    /// Maximum element nesting depth (`root` is depth 1).
    pub max_depth: usize,
    /// Maximum total number of elements allocated in the document tree.
    pub max_nodes: usize,
    /// Maximum number of attributes permitted on a single element.
    pub max_attributes_per_element: usize,
    /// Maximum total decoded text/attribute bytes retained across the document.
    pub max_text_bytes: usize,
}

impl Default for XmlLimits {
    fn default() -> Self {
        Self {
            max_bytes: DEFAULT_MAX_XML_BYTES,
            max_depth: DEFAULT_MAX_XML_DEPTH,
            max_nodes: DEFAULT_MAX_XML_NODES,
            max_attributes_per_element: DEFAULT_MAX_XML_ATTRIBUTES,
            max_text_bytes: DEFAULT_MAX_XML_TEXT_BYTES,
        }
    }
}

/// Deterministic 1-based source location in an XML byte stream.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct XmlSpan {
    /// Zero-based UTF-8 byte offset from the start of the input.
    pub byte_offset: usize,
    /// 1-based line number.
    pub line: usize,
    /// 1-based Unicode scalar column within the line.
    pub col: usize,
}

impl XmlSpan {
    /// Origin span at the beginning of a document (`byte 0, line 1, col 1`).
    pub const START: Self = Self {
        byte_offset: 0,
        line: 1,
        col: 1,
    };
}

impl fmt::Display for XmlSpan {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "line {}, col {} (byte {})", self.line, self.col, self.byte_offset)
    }
}

/// One decoded XML attribute preserving exact source location.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct XmlAttribute {
    /// Attribute name (validated XML name).
    pub name: String,
    /// Decoded attribute value with entity references expanded.
    pub value: String,
    /// Source span where the attribute name began.
    pub span: XmlSpan,
}

/// One parsed XML element node in deterministic source order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct XmlElement {
    /// Element tag name.
    pub name: String,
    /// Attributes in deterministic source order (duplicates refused at parse time).
    pub attributes: Vec<XmlAttribute>,
    /// Child elements in deterministic source order.
    pub children: Vec<XmlElement>,
    /// Concatenated decoded character data and CDATA sections directly inside this element.
    pub text: String,
    /// Source span of the opening `<` tag.
    pub span: XmlSpan,
}

impl XmlElement {
    /// Look up an attribute value by exact name.
    #[must_use]
    pub fn attr(&self, name: &str) -> Option<&str> {
        self.attributes
            .iter()
            .find(|a| a.name == name)
            .map(|a| a.value.as_str())
    }

    /// Look up an attribute's source span by exact name.
    #[must_use]
    pub fn attr_span(&self, name: &str) -> Option<XmlSpan> {
        self.attributes
            .iter()
            .find(|a| a.name == name)
            .map(|a| a.span)
    }

    /// Return the first direct child element with exact tag `name`.
    #[must_use]
    pub fn first_child(&self, name: &str) -> Option<&XmlElement> {
        self.children.iter().find(|c| c.name == name)
    }

    /// Iterate over direct child elements with exact tag `name` in source order.
    pub fn children_named<'a>(&'a self, name: &'a str) -> impl Iterator<Item = &'a XmlElement> {
        self.children.iter().filter(move |c| c.name == name)
    }
}

/// Parsed single-root XML document.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct XmlDocument {
    /// Root XML element.
    pub root: XmlElement,
    /// Total number of elements in the tree (including root).
    pub node_count: usize,
}

/// Structured refusal from the hardened XML parser.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum XmlError {
    /// Raw input bytes were not valid UTF-8.
    InvalidUtf8 {
        /// Byte offset where UTF-8 validation failed.
        byte_offset: usize,
    },
    /// Input exceeded a configured resource bound.
    ResourceBound {
        /// Name of the exceeded resource bound.
        what: &'static str,
        /// Configured ceiling.
        limit: usize,
        /// Source position where the bound was tripped.
        at: XmlSpan,
    },
    /// Input attempted a forbidden DTD/XXE/entity-declaration construct.
    ForbiddenConstruct {
        /// Construct name (e.g., `DOCTYPE`, `ENTITY`, `NUL`).
        construct: &'static str,
        /// Source position.
        at: XmlSpan,
    },
    /// Malformed XML syntax.
    Malformed {
        /// Human-readable diagnosis.
        what: String,
        /// Source position.
        at: XmlSpan,
    },
    /// Closing tag did not match the currently open element.
    MismatchedClosingTag {
        /// Expected open tag name.
        expected: String,
        /// Encountered closing tag name.
        found: String,
        /// Source position of the closing tag.
        at: XmlSpan,
    },
    /// Duplicate attribute on the same element.
    DuplicateAttribute {
        /// Enclosing element tag name.
        element: String,
        /// Repeated attribute name.
        attribute: String,
        /// Source position of the duplicate attribute.
        at: XmlSpan,
    },
    /// Unknown or invalid XML entity / character reference.
    InvalidEntity {
        /// Raw reference text (between `&` and `;`, or truncated prefix).
        entity: String,
        /// Source position of `&`.
        at: XmlSpan,
    },
}

impl fmt::Display for XmlError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidUtf8 { byte_offset } => {
                write!(f, "invalid UTF-8 at byte {byte_offset}")
            }
            Self::ResourceBound { what, limit, at } => {
                write!(f, "XML resource bound exceeded ({what} > {limit}) at {at}")
            }
            Self::ForbiddenConstruct { construct, at } => {
                write!(
                    f,
                    "forbidden XML construct {construct} refused under quarantine at {at}"
                )
            }
            Self::Malformed { what, at } => write!(f, "malformed XML at {at}: {what}"),
            Self::MismatchedClosingTag {
                expected,
                found,
                at,
            } => {
                write!(
                    f,
                    "mismatched closing tag at {at}: expected </{expected}>, found </{found}>"
                )
            }
            Self::DuplicateAttribute {
                element,
                attribute,
                at,
            } => {
                write!(
                    f,
                    "duplicate attribute {attribute:?} on <{element}> at {at}"
                )
            }
            Self::InvalidEntity { entity, at } => {
                write!(f, "invalid or forbidden XML entity &{entity}; at {at}")
            }
        }
    }
}

impl std::error::Error for XmlError {}

/// Parse XML bytes using [`XmlLimits::default`].
pub fn parse_xml_bytes(bytes: &[u8]) -> Result<XmlDocument, XmlError> {
    parse_xml_bytes_with_limits(bytes, XmlLimits::default())
}

/// Parse XML bytes under explicit quarantine [`XmlLimits`].
pub fn parse_xml_bytes_with_limits(bytes: &[u8], limits: XmlLimits) -> Result<XmlDocument, XmlError> {
    if bytes.len() > limits.max_bytes {
        return Err(XmlError::ResourceBound {
            what: "max_bytes",
            limit: limits.max_bytes,
            at: XmlSpan::START,
        });
    }
    let text = core::str::from_utf8(bytes).map_err(|err| XmlError::InvalidUtf8 {
        byte_offset: err.valid_up_to(),
    })?;
    parse_xml_str_with_limits(text, limits)
}

/// Parse an XML string slice using [`XmlLimits::default`].
pub fn parse_xml_str(input: &str) -> Result<XmlDocument, XmlError> {
    parse_xml_str_with_limits(input, XmlLimits::default())
}

/// Parse an XML string slice under explicit quarantine [`XmlLimits`].
pub fn parse_xml_str_with_limits(input: &str, limits: XmlLimits) -> Result<XmlDocument, XmlError> {
    if input.len() > limits.max_bytes {
        return Err(XmlError::ResourceBound {
            what: "max_bytes",
            limit: limits.max_bytes,
            at: XmlSpan::START,
        });
    }
    let mut parser = Parser::new(input, limits);
    parser.parse_document()
}

struct Parser<'a> {
    src: &'a str,
    pos: usize,
    line: usize,
    col: usize,
    limits: XmlLimits,
    node_count: usize,
    text_bytes: usize,
}

impl<'a> Parser<'a> {
    fn new(src: &'a str, limits: XmlLimits) -> Self {
        Self {
            src,
            pos: 0,
            line: 1,
            col: 1,
            limits,
            node_count: 0,
            text_bytes: 0,
        }
    }

    const fn span(&self) -> XmlSpan {
        XmlSpan {
            byte_offset: self.pos,
            line: self.line,
            col: self.col,
        }
    }

    fn rest(&self) -> &'a str {
        &self.src[self.pos..]
    }

    fn is_eof(&self) -> bool {
        self.pos >= self.src.len()
    }

    fn peek_byte(&self) -> Option<u8> {
        self.src.as_bytes().get(self.pos).copied()
    }

    fn peek_char(&self) -> Option<char> {
        self.rest().chars().next()
    }

    fn starts_with(&self, needle: &str) -> bool {
        self.rest().starts_with(needle)
    }

    fn advance_char(&mut self) -> Result<Option<char>, XmlError> {
        let Some(ch) = self.peek_char() else {
            return Ok(None);
        };
        if ch == '\0' {
            return Err(XmlError::ForbiddenConstruct {
                construct: "NUL",
                at: self.span(),
            });
        }
        self.pos += ch.len_utf8();
        if ch == '\n' {
            self.line += 1;
            self.col = 1;
        } else {
            self.col += 1;
        }
        Ok(Some(ch))
    }

    fn advance_ascii(&mut self, expected: &str) -> Result<(), XmlError> {
        if !self.starts_with(expected) {
            return Err(XmlError::Malformed {
                what: format!("expected {expected:?}"),
                at: self.span(),
            });
        }
        for _ in expected.chars() {
            let _ = self.advance_char()?;
        }
        Ok(())
    }

    fn charge_text(&mut self, extra: usize, at: XmlSpan) -> Result<(), XmlError> {
        let next = self.text_bytes.saturating_add(extra);
        if next > self.limits.max_text_bytes {
            return Err(XmlError::ResourceBound {
                what: "max_text_bytes",
                limit: self.limits.max_text_bytes,
                at,
            });
        }
        self.text_bytes = next;
        Ok(())
    }

    fn skip_whitespace(&mut self) -> Result<bool, XmlError> {
        let mut saw = false;
        while let Some(b) = self.peek_byte() {
            if matches!(b, b' ' | b'\t' | b'\r' | b'\n') {
                let _ = self.advance_char()?;
                saw = true;
            } else {
                break;
            }
        }
        Ok(saw)
    }

    fn parse_document(&mut self) -> Result<XmlDocument, XmlError> {
        // Optional UTF-8 BOM.
        if self.starts_with("\u{FEFF}") {
            self.pos += '\u{FEFF}'.len_utf8();
        }
        // Reject raw NUL early anywhere in misc sections; advance_char also checks every char.
        self.skip_misc(true)?;
        if self.is_eof() {
            return Err(XmlError::Malformed {
                what: "empty XML document (missing root element)".to_string(),
                at: self.span(),
            });
        }
        if !self.starts_with("<") {
            return Err(XmlError::Malformed {
                what: "unexpected character data before root element".to_string(),
                at: self.span(),
            });
        }
        let root = self.parse_element(1)?;
        self.skip_misc(false)?;
        if !self.is_eof() {
            return Err(XmlError::Malformed {
                what: "unexpected trailing content after root element".to_string(),
                at: self.span(),
            });
        }
        Ok(XmlDocument {
            root,
            node_count: self.node_count,
        })
    }

    fn skip_misc(&mut self, allow_xml_decl: bool) -> Result<(), XmlError> {
        loop {
            let _ = self.skip_whitespace()?;
            if self.starts_with("<!--") {
                self.skip_comment()?;
            } else if self.starts_with("<?") {
                self.skip_pi(allow_xml_decl)?;
            } else if self.starts_with("<!") {
                return Err(self.classify_forbidden_decl());
            } else {
                break;
            }
        }
        Ok(())
    }

    fn classify_forbidden_decl(&self) -> XmlError {
        let rest = self.rest();
        let at = self.span();
        for (prefix, name) in [
            ("<!DOCTYPE", "DOCTYPE"),
            ("<!ENTITY", "ENTITY"),
            ("<!ELEMENT", "ELEMENT"),
            ("<!ATTLIST", "ATTLIST"),
            ("<!NOTATION", "NOTATION"),
        ] {
            if rest.len() >= prefix.len() && rest[..prefix.len()].eq_ignore_ascii_case(prefix) {
                return XmlError::ForbiddenConstruct {
                    construct: name,
                    at,
                };
            }
        }
        if rest.starts_with("<![CDATA[") {
            return XmlError::Malformed {
                what: "CDATA section is not permitted outside an element".to_string(),
                at,
            };
        }
        XmlError::ForbiddenConstruct {
            construct: "MARKUP_DECLARATION",
            at,
        }
    }

    fn skip_comment(&mut self) -> Result<(), XmlError> {
        let start = self.span();
        self.advance_ascii("<!--")?;
        while !self.is_eof() {
            if self.starts_with("-->") {
                self.advance_ascii("-->")?;
                return Ok(());
            }
            if self.starts_with("--") {
                return Err(XmlError::Malformed {
                    what: "'--' is forbidden inside XML comments".to_string(),
                    at: self.span(),
                });
            }
            let _ = self.advance_char()?;
        }
        Err(XmlError::Malformed {
            what: "unterminated XML comment".to_string(),
            at: start,
        })
    }

    fn skip_pi(&mut self, allow_xml_decl: bool) -> Result<(), XmlError> {
        let start = self.span();
        self.advance_ascii("<?")?;
        let target = self.parse_name()?;
        if target.eq_ignore_ascii_case("xml") && !allow_xml_decl {
            return Err(XmlError::Malformed {
                what: "XML declaration is only permitted in document prolog".to_string(),
                at: start,
            });
        }
        while !self.is_eof() {
            if self.starts_with("?>") {
                self.advance_ascii("?>")?;
                return Ok(());
            }
            let _ = self.advance_char()?;
        }
        Err(XmlError::Malformed {
            what: "unterminated processing instruction".to_string(),
            at: start,
        })
    }

    fn parse_element(&mut self, depth: usize) -> Result<XmlElement, XmlError> {
        let start = self.span();
        if depth > self.limits.max_depth {
            return Err(XmlError::ResourceBound {
                what: "max_depth",
                limit: self.limits.max_depth,
                at: start,
            });
        }
        self.node_count = self.node_count.saturating_add(1);
        if self.node_count > self.limits.max_nodes {
            return Err(XmlError::ResourceBound {
                what: "max_nodes",
                limit: self.limits.max_nodes,
                at: start,
            });
        }

        self.advance_ascii("<")?;
        if self.starts_with("/") {
            return Err(XmlError::Malformed {
                what: "unexpected closing tag".to_string(),
                at: start,
            });
        }
        let name = self.parse_name()?;
        let mut attributes: Vec<XmlAttribute> = Vec::new();

        let self_closing = loop {
            let had_ws = self.skip_whitespace()?;
            if self.starts_with("/>") {
                self.advance_ascii("/>")?;
                break true;
            }
            if self.starts_with(">") {
                self.advance_ascii(">")?;
                break false;
            }
            if self.is_eof() {
                return Err(XmlError::Malformed {
                    what: format!("unterminated opening tag <{name}>"),
                    at: start,
                });
            }
            if !had_ws {
                return Err(XmlError::Malformed {
                    what: format!("expected whitespace before attribute in <{name}>"),
                    at: self.span(),
                });
            }
            if attributes.len() >= self.limits.max_attributes_per_element {
                return Err(XmlError::ResourceBound {
                    what: "max_attributes_per_element",
                    limit: self.limits.max_attributes_per_element,
                    at: self.span(),
                });
            }
            let attr_span = self.span();
            let attr_name = self.parse_name()?;
            if attributes.iter().any(|existing| existing.name == attr_name) {
                return Err(XmlError::DuplicateAttribute {
                    element: name,
                    attribute: attr_name,
                    at: attr_span,
                });
            }
            let _ = self.skip_whitespace()?;
            if !self.starts_with("=") {
                return Err(XmlError::Malformed {
                    what: format!("expected '=' after attribute {attr_name:?} on <{name}>"),
                    at: self.span(),
                });
            }
            self.advance_ascii("=")?;
            let _ = self.skip_whitespace()?;
            let value = self.parse_attr_value()?;
            attributes.push(XmlAttribute {
                name: attr_name,
                value,
                span: attr_span,
            });
        };

        let mut children = Vec::new();
        let mut text = String::new();
        if self_closing {
            return Ok(XmlElement {
                name,
                attributes,
                children,
                text,
                span: start,
            });
        }

        loop {
            if self.is_eof() {
                return Err(XmlError::Malformed {
                    what: format!("unclosed element <{name}> (opened at {start})"),
                    at: self.span(),
                });
            }
            if self.starts_with("</") {
                let close_span = self.span();
                self.advance_ascii("</")?;
                let close_name = self.parse_name()?;
                let _ = self.skip_whitespace()?;
                if !self.starts_with(">") {
                    return Err(XmlError::Malformed {
                        what: format!("expected '>' to close </{close_name}>"),
                        at: self.span(),
                    });
                }
                self.advance_ascii(">")?;
                if close_name != name {
                    return Err(XmlError::MismatchedClosingTag {
                        expected: name,
                        found: close_name,
                        at: close_span,
                    });
                }
                break;
            }
            if self.starts_with("<!--") {
                self.skip_comment()?;
            } else if self.starts_with("<![CDATA[") {
                self.parse_cdata(&mut text)?;
            } else if self.starts_with("<?") {
                self.skip_pi(false)?;
            } else if self.starts_with("<!") {
                return Err(self.classify_forbidden_decl());
            } else if self.starts_with("<") {
                children.push(self.parse_element(depth + 1)?);
            } else {
                self.parse_text(&mut text)?;
            }
        }

        Ok(XmlElement {
            name,
            attributes,
            children,
            text,
            span: start,
        })
    }

    fn parse_name(&mut self) -> Result<String, XmlError> {
        let start_span = self.span();
        let start_pos = self.pos;
        let Some(first) = self.peek_char() else {
            return Err(XmlError::Malformed {
                what: "expected XML name, found EOF".to_string(),
                at: start_span,
            });
        };
        if !is_name_start_char(first) {
            return Err(XmlError::Malformed {
                what: format!("invalid XML name start character {first:?}"),
                at: start_span,
            });
        }
        let _ = self.advance_char()?;
        while let Some(ch) = self.peek_char() {
            if is_name_char(ch) {
                let _ = self.advance_char()?;
            } else {
                break;
            }
        }
        Ok(self.src[start_pos..self.pos].to_string())
    }

    fn parse_attr_value(&mut self) -> Result<String, XmlError> {
        let start = self.span();
        let quote = match self.peek_byte() {
            Some(b'"') => '"',
            Some(b'\'') => '\'',
            _ => {
                return Err(XmlError::Malformed {
                    what: "expected quoted attribute value (' or \")".to_string(),
                    at: start,
                });
            }
        };
        let _ = self.advance_char()?;
        let mut out = String::new();
        while let Some(ch) = self.peek_char() {
            if ch == quote {
                let _ = self.advance_char()?;
                return Ok(out);
            }
            if ch == '<' {
                return Err(XmlError::Malformed {
                    what: "raw '<' is forbidden inside XML attribute values".to_string(),
                    at: self.span(),
                });
            }
            if ch == '&' {
                let decoded = self.parse_entity()?;
                self.charge_text(decoded.len_utf8(), self.span())?;
                out.push(decoded);
            } else {
                let _ = self.advance_char()?;
                let normalized = if ch == '\r' {
                    if self.peek_byte() == Some(b'\n') {
                        let _ = self.advance_char()?;
                    }
                    ' '
                } else if matches!(ch, '\n' | '\t') {
                    ' '
                } else {
                    if !is_valid_xml_char(ch) {
                        return Err(XmlError::Malformed {
                            what: format!("illegal XML character U+{:04X}", u32::from(ch)),
                            at: self.span(),
                        });
                    }
                    ch
                };
                self.charge_text(normalized.len_utf8(), self.span())?;
                out.push(normalized);
            }
        }
        Err(XmlError::Malformed {
            what: "unterminated attribute value".to_string(),
            at: start,
        })
    }

    fn parse_text(&mut self, out: &mut String) -> Result<(), XmlError> {
        while let Some(ch) = self.peek_char() {
            if ch == '<' {
                break;
            }
            if ch == ']' && self.starts_with("]]>") {
                return Err(XmlError::Malformed {
                    what: "']]>' is forbidden in element text outside CDATA".to_string(),
                    at: self.span(),
                });
            }
            if ch == '&' {
                let decoded = self.parse_entity()?;
                self.charge_text(decoded.len_utf8(), self.span())?;
                out.push(decoded);
            } else {
                let _ = self.advance_char()?;
                let normalized = if ch == '\r' {
                    if self.peek_byte() == Some(b'\n') {
                        let _ = self.advance_char()?;
                    }
                    '\n'
                } else {
                    if !is_valid_xml_char(ch) {
                        return Err(XmlError::Malformed {
                            what: format!("illegal XML character U+{:04X}", u32::from(ch)),
                            at: self.span(),
                        });
                    }
                    ch
                };
                self.charge_text(normalized.len_utf8(), self.span())?;
                out.push(normalized);
            }
        }
        Ok(())
    }

    fn parse_cdata(&mut self, out: &mut String) -> Result<(), XmlError> {
        let start = self.span();
        self.advance_ascii("<![CDATA[")?;
        while !self.is_eof() {
            if self.starts_with("]]>") {
                self.advance_ascii("]]>")?;
                return Ok(());
            }
            let Some(ch) = self.advance_char()? else {
                break;
            };
            let normalized = if ch == '\r' {
                if self.peek_byte() == Some(b'\n') {
                    let _ = self.advance_char()?;
                }
                '\n'
            } else {
                if !is_valid_xml_char(ch) {
                    return Err(XmlError::Malformed {
                        what: format!("illegal XML character U+{:04X} in CDATA", u32::from(ch)),
                        at: self.span(),
                    });
                }
                ch
            };
            self.charge_text(normalized.len_utf8(), self.span())?;
            out.push(normalized);
        }
        Err(XmlError::Malformed {
            what: "unterminated CDATA section".to_string(),
            at: start,
        })
    }

    fn parse_entity(&mut self) -> Result<char, XmlError> {
        let amp_span = self.span();
        self.advance_ascii("&")?;
        let body_start = self.pos;
        let mut count = 0usize;
        while let Some(ch) = self.peek_char() {
            if ch == ';' {
                let body = &self.src[body_start..self.pos];
                let _ = self.advance_char()?;
                return decode_entity(body, amp_span);
            }
            count += 1;
            if count > 32 || matches!(ch, '<' | '&' | ' ' | '\t' | '\n' | '\r') {
                let body = &self.src[body_start..self.pos];
                return Err(XmlError::InvalidEntity {
                    entity: body.to_string(),
                    at: amp_span,
                });
            }
            let _ = self.advance_char()?;
        }
        Err(XmlError::InvalidEntity {
            entity: self.src[body_start..self.pos].to_string(),
            at: amp_span,
        })
    }
}

fn decode_entity(body: &str, at: XmlSpan) -> Result<char, XmlError> {
    match body {
        "lt" => return Ok('<'),
        "gt" => return Ok('>'),
        "amp" => return Ok('&'),
        "quot" => return Ok('"'),
        "apos" => return Ok('\''),
        _ => {}
    }
    if let Some(hex) = body.strip_prefix("#x") {
        if hex.is_empty() || hex.len() > 8 || !hex.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err(XmlError::InvalidEntity {
                entity: body.to_string(),
                at,
            });
        }
        let code = u32::from_str_radix(hex, 16).map_err(|_| XmlError::InvalidEntity {
            entity: body.to_string(),
            at,
        })?;
        return valid_xml_codepoint(code, body, at);
    }
    if let Some(dec) = body.strip_prefix('#') {
        if dec.is_empty() || dec.len() > 8 || !dec.bytes().all(|b| b.is_ascii_digit()) {
            return Err(XmlError::InvalidEntity {
                entity: body.to_string(),
                at,
            });
        }
        let code = dec.parse::<u32>().map_err(|_| XmlError::InvalidEntity {
            entity: body.to_string(),
            at,
        })?;
        return valid_xml_codepoint(code, body, at);
    }
    // Custom named entities are unconditionally refused (XXE / expansion defense).
    Err(XmlError::InvalidEntity {
        entity: body.to_string(),
        at,
    })
}

fn valid_xml_codepoint(code: u32, body: &str, at: XmlSpan) -> Result<char, XmlError> {
    let ch = char::from_u32(code).ok_or_else(|| XmlError::InvalidEntity {
        entity: body.to_string(),
        at,
    })?;
    if !is_valid_xml_char(ch) {
        return Err(XmlError::InvalidEntity {
            entity: body.to_string(),
            at,
        });
    }
    Ok(ch)
}

const fn is_valid_xml_char(ch: char) -> bool {
    let c = ch as u32;
    matches!(c, 0x09 | 0x0A | 0x0D | 0x20..=0xD7FF | 0xE000..=0xFFFD | 0x10000..=0x10FFFF)
}

fn is_name_start_char(ch: char) -> bool {
    ch.is_ascii_alphabetic() || matches!(ch, '_' | ':') || (!ch.is_ascii() && ch.is_alphabetic())
}

fn is_name_char(ch: char) -> bool {
    is_name_start_char(ch)
        || ch.is_ascii_digit()
        || matches!(ch, '-' | '.')
        || (!ch.is_ascii() && ch.is_alphanumeric())
}
