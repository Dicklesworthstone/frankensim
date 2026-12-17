//! Deterministic redaction, retention, and share-policy model (i94v.7.3.4).
//!
//! Values arrive with field-level labels; this module does not guess secrets
//! by scanning bytes. It produces a bounded share manifest whose disclosures
//! cannot contain a protected field unless the exact sensitivity, license,
//! export, audience, and privilege predicates all admit it.

use crate::ident::{BoundedIdentityBuilder, IdentityBuildError};
use crate::{
    Event, EventKind, EvidenceCompleteness, EvidenceIntegrity, OperationalSupport, PromotionEffect,
};
use core::fmt;
use std::collections::BTreeSet;
use std::fmt::Write as _;

/// Current share/redaction policy semantics.
pub const SHARE_POLICY_VERSION: u32 = 1;

fn valid_token(value: &str, max_len: usize) -> bool {
    !value.is_empty() && value.len() <= max_len && value.chars().all(|ch| !ch.is_control())
}

/// Field sensitivity. Labels are explicit metadata, never inferred from text.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Sensitivity {
    /// Safe for public disclosure when license/export policy also permits it.
    Public,
    /// Organization-internal information.
    Internal,
    /// Personal or identifying information.
    PersonalData,
    /// Non-credential confidential secret.
    Secret,
    /// Credential, private key, bearer token, or authentication material.
    Credential,
}

impl Sensitivity {
    /// Stable policy name.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Public => "public",
            Self::Internal => "internal",
            Self::PersonalData => "personal_data",
            Self::Secret => "secret",
            Self::Credential => "credential",
        }
    }

    fn redaction_marker(self) -> String {
        format!("[REDACTED:{}]", self.name())
    }
}

/// Redistribution/license realm attached to a field or artifact reference.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum LicenseRealm {
    /// Public-domain or explicitly redistributable material.
    Redistributable,
    /// Named entitlement required outside the local process.
    Restricted(String),
    /// Never leaves the local trust boundary.
    LocalOnly,
}

/// Export-control realm attached to a field or artifact reference.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum ExportRealm {
    /// No export restriction represented by this policy.
    Unrestricted,
    /// Named authorization/capability required for disclosure.
    Controlled(String),
    /// Never leaves the local trust boundary.
    LocalOnly,
}

/// Retention requirement. Time values are caller-supplied Unix nanoseconds;
/// this pure module reads no clock.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum RetentionClass {
    /// Discard after the current session unless another policy overrides it.
    Ephemeral,
    /// Retain until the supplied timestamp, then treat as expired.
    Until(u64),
    /// Retain without a policy-level expiry.
    Permanent,
    /// Preserve locally under a named legal hold. A hold never grants sharing.
    LegalHold(String),
    /// Retain until `deadline_ns` AND preserve locally under `hold_id`.
    ///
    /// When `now_ns >= deadline_ns`, retention and sharing conflict explicitly:
    /// the legal hold preserves local custody (prohibiting automated purge),
    /// while expiry STILL blocks external disclosure (`ExpiredUnderLegalHold`).
    UntilWithLegalHold {
        /// Caller-supplied Unix nanosecond expiry timestamp.
        deadline_ns: u64,
        /// Non-empty legal-hold matter identifier.
        hold_id: String,
    },
}

/// Complete policy label for one field.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct FieldPolicy {
    /// Sensitivity label.
    pub sensitivity: Sensitivity,
    /// License/redistribution realm.
    pub license: LicenseRealm,
    /// Export realm.
    pub export: ExportRealm,
    /// Retention class.
    pub retention: RetentionClass,
}

impl FieldPolicy {
    fn validate(&self) -> Result<(), FieldError> {
        match &self.license {
            LicenseRealm::Restricted(realm) if !valid_token(realm, 256) => {
                return Err(FieldError::InvalidRealm {
                    kind: "license",
                    realm: realm.clone(),
                });
            }
            LicenseRealm::Redistributable
            | LicenseRealm::Restricted(_)
            | LicenseRealm::LocalOnly => {}
        }
        match &self.export {
            ExportRealm::Controlled(realm) if !valid_token(realm, 256) => {
                return Err(FieldError::InvalidRealm {
                    kind: "export",
                    realm: realm.clone(),
                });
            }
            ExportRealm::Unrestricted | ExportRealm::Controlled(_) | ExportRealm::LocalOnly => {}
        }
        match &self.retention {
            RetentionClass::LegalHold(hold)
            | RetentionClass::UntilWithLegalHold { hold_id: hold, .. }
                if !valid_token(hold, 256) =>
            {
                return Err(FieldError::InvalidRealm {
                    kind: "legal_hold",
                    realm: hold.clone(),
                });
            }
            RetentionClass::Ephemeral
            | RetentionClass::Until(_)
            | RetentionClass::Permanent
            | RetentionClass::LegalHold(_)
            | RetentionClass::UntilWithLegalHold { .. } => {}
        }
        Ok(())
    }
}

/// One path-addressed, explicitly labeled value. Bytes are opaque, so Unicode,
/// binary, and hostile encodings cannot bypass the label.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LabeledField {
    path: String,
    value: Vec<u8>,
    policy: FieldPolicy,
    required_for_replay: bool,
}

impl LabeledField {
    /// Validate one labeled field.
    ///
    /// # Errors
    /// [`FieldError`] when its path or a named policy realm is malformed.
    pub fn new(
        path: impl Into<String>,
        value: impl Into<Vec<u8>>,
        policy: FieldPolicy,
        required_for_replay: bool,
    ) -> Result<Self, FieldError> {
        let path = path.into();
        if !valid_token(&path, 512) {
            return Err(FieldError::InvalidPath { path });
        }
        policy.validate()?;
        Ok(Self {
            path,
            value: value.into(),
            policy,
            required_for_replay,
        })
    }

    /// Stable structured path.
    #[must_use]
    pub fn path(&self) -> &str {
        &self.path
    }

    /// Explicit policy label.
    #[must_use]
    pub const fn policy(&self) -> &FieldPolicy {
        &self.policy
    }

    /// Whether omission weakens replay/evidence completeness.
    #[must_use]
    pub const fn required_for_replay(&self) -> bool {
        self.required_for_replay
    }
}

/// Refusal for malformed labeled fields.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FieldError {
    /// Field path is empty, oversized, or control-bearing.
    InvalidPath {
        /// Rejected path.
        path: String,
    },
    /// Named license/export/hold realm is malformed.
    InvalidRealm {
        /// Realm category.
        kind: &'static str,
        /// Rejected realm.
        realm: String,
    },
}

impl fmt::Display for FieldError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidPath { path } => write!(
                f,
                "field path must be 1..=512 bytes without control characters; got {path:?}"
            ),
            Self::InvalidRealm { kind, realm } => write!(
                f,
                "{kind} realm must be 1..=256 bytes without control characters; got {realm:?}"
            ),
        }
    }
}

impl core::error::Error for FieldError {}

/// External correlation-token method. Tokens are supplied by an admitted
/// cryptographic owner; this std-only crate does not implement a password hash,
/// KDF, MAC, or secret-bearing salt store.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum ExternalCorrelationMethod {
    /// Salted digest. Not sufficient for PII/secrets vulnerable to dictionary
    /// attack; policy rejects those combinations.
    Salted {
        /// Non-secret identity of the externally managed salt.
        salt_id: String,
    },
    /// Keyed opaque token suitable for PII/secret correlation when admitted by
    /// the caller's trust boundary.
    Keyed {
        /// Non-secret identity of the externally managed key.
        key_id: String,
    },
}

/// Already-computed external correlation token.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct ExternalCorrelationToken {
    method: ExternalCorrelationMethod,
    token: String,
}

impl ExternalCorrelationToken {
    /// Validate an externally computed token and its non-secret key/salt ID.
    ///
    /// # Errors
    /// [`CorrelationTokenError`] for malformed IDs or non-hex tokens.
    pub fn new(
        method: ExternalCorrelationMethod,
        token: impl Into<String>,
    ) -> Result<Self, CorrelationTokenError> {
        let identity = match &method {
            ExternalCorrelationMethod::Salted { salt_id } => salt_id,
            ExternalCorrelationMethod::Keyed { key_id } => key_id,
        };
        if !valid_token(identity, 256) {
            return Err(CorrelationTokenError::InvalidAuthorityId {
                identity: identity.clone(),
            });
        }
        let token = token.into();
        if !(16..=256).contains(&token.len()) || !token.bytes().all(|byte| byte.is_ascii_hexdigit())
        {
            return Err(CorrelationTokenError::InvalidToken { token });
        }
        Ok(Self { method, token })
    }
}

/// Refusal for a malformed external correlation token.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CorrelationTokenError {
    /// Salt/key identity is malformed.
    InvalidAuthorityId {
        /// Rejected identity.
        identity: String,
    },
    /// Token is not bounded hexadecimal data.
    InvalidToken {
        /// Rejected token.
        token: String,
    },
}

impl fmt::Display for CorrelationTokenError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidAuthorityId { identity } => {
                write!(f, "correlation authority ID is invalid: {identity:?}")
            }
            Self::InvalidToken { token } => write!(f, "correlation token is invalid: {token:?}"),
        }
    }
}

impl core::error::Error for CorrelationTokenError {}

/// Correlation disclosure requested for redacted fields.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CorrelationPolicy {
    /// Fixed marker only; safest default.
    None,
    /// Unsalted FNV correlation, allowed only for public/internal data and
    /// explicitly non-cryptographic.
    UnsaltedPublic,
    /// Caller-supplied salted/keyed opaque token.
    External(ExternalCorrelationToken),
}

/// Destination audience.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ShareAudience {
    /// Current local trust boundary.
    Local,
    /// Named organization boundary.
    Organization,
    /// Public/untrusted publication.
    Public,
}

impl ShareAudience {
    /// Stable wire name.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Local => "local",
            Self::Organization => "organization",
            Self::Public => "public",
        }
    }

    fn parse_name(raw: &str) -> Option<Self> {
        match raw {
            "local" => Some(Self::Local),
            "organization" => Some(Self::Organization),
            "public" => Some(Self::Public),
            _ => None,
        }
    }
}

/// Validated, bounded share request.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShareRequest {
    audience: ShareAudience,
    now_ns: u64,
    max_fields: usize,
    max_input_bytes: usize,
    privileged: bool,
    allow_personal_data: bool,
    allow_secrets: bool,
    licensed_realms: Vec<String>,
    export_authorizations: Vec<String>,
    correlation: CorrelationPolicy,
}

impl ShareRequest {
    /// Construct a bounded request with deny-by-default privilege and
    /// correlation settings.
    ///
    /// # Errors
    /// [`ShareRequestError`] when a bound is zero.
    pub fn new(
        audience: ShareAudience,
        now_ns: u64,
        max_fields: usize,
        max_input_bytes: usize,
    ) -> Result<Self, ShareRequestError> {
        if max_fields == 0 {
            return Err(ShareRequestError::ZeroBound {
                field: "max_fields",
            });
        }
        if max_input_bytes == 0 {
            return Err(ShareRequestError::ZeroBound {
                field: "max_input_bytes",
            });
        }
        Ok(Self {
            audience,
            now_ns,
            max_fields,
            max_input_bytes,
            privileged: false,
            allow_personal_data: false,
            allow_secrets: false,
            licensed_realms: Vec::new(),
            export_authorizations: Vec::new(),
            correlation: CorrelationPolicy::None,
        })
    }

    /// Set privilege explicitly. Privilege alone never reveals credentials.
    #[must_use]
    pub fn with_privilege(mut self, privileged: bool) -> Self {
        self.privileged = privileged;
        self
    }

    /// Permit personal data only inside a privileged local request.
    #[must_use]
    pub fn with_personal_data(mut self, allow: bool) -> Self {
        self.allow_personal_data = allow;
        self
    }

    /// Permit non-credential secrets only inside a privileged local request.
    #[must_use]
    pub fn with_secrets(mut self, allow: bool) -> Self {
        self.allow_secrets = allow;
        self
    }

    /// Replace named license entitlements with a sorted, duplicate-free list.
    ///
    /// # Errors
    /// [`ShareRequestError::InvalidRealm`] for malformed realm names.
    pub fn with_license_realms(
        mut self,
        realms: impl IntoIterator<Item = String>,
    ) -> Result<Self, ShareRequestError> {
        self.licensed_realms = normalize_realms("license", realms)?;
        Ok(self)
    }

    /// Replace named export authorizations with a sorted, duplicate-free list.
    ///
    /// # Errors
    /// [`ShareRequestError::InvalidRealm`] for malformed realm names.
    pub fn with_export_authorizations(
        mut self,
        realms: impl IntoIterator<Item = String>,
    ) -> Result<Self, ShareRequestError> {
        self.export_authorizations = normalize_realms("export", realms)?;
        Ok(self)
    }

    /// Select correlation policy for redacted fields.
    #[must_use]
    pub fn with_correlation(mut self, correlation: CorrelationPolicy) -> Self {
        self.correlation = correlation;
        self
    }
}

fn normalize_realms(
    kind: &'static str,
    realms: impl IntoIterator<Item = String>,
) -> Result<Vec<String>, ShareRequestError> {
    let mut realms: Vec<_> = realms.into_iter().collect();
    if let Some(realm) = realms.iter().find(|realm| !valid_token(realm, 256)) {
        return Err(ShareRequestError::InvalidRealm {
            kind,
            realm: realm.clone(),
        });
    }
    realms.sort();
    realms.dedup();
    Ok(realms)
}

/// Refusal for a malformed share request.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ShareRequestError {
    /// A resident/input bound is zero.
    ZeroBound {
        /// Invalid field.
        field: &'static str,
    },
    /// Named entitlement is malformed.
    InvalidRealm {
        /// Entitlement category.
        kind: &'static str,
        /// Rejected value.
        realm: String,
    },
}

impl fmt::Display for ShareRequestError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ZeroBound { field } => write!(f, "share request bound {field} must be non-zero"),
            Self::InvalidRealm { kind, realm } => {
                write!(f, "invalid {kind} realm in share request: {realm:?}")
            }
        }
    }
}

impl core::error::Error for ShareRequestError {}

/// Why a field was not disclosed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ShareBlock {
    /// Audience/privilege does not admit the sensitivity label.
    Sensitivity,
    /// Credentials are never emitted, including privileged local views.
    Credential,
    /// License realm does not admit the destination.
    License,
    /// Export realm does not admit the destination.
    Export,
    /// Retention window has expired.
    Expired,
    /// Retention window expired while a legal hold preserves local custody;
    /// local preservation continues, but sharing remains blocked.
    ExpiredUnderLegalHold,
}

impl ShareBlock {
    /// Stable wire name.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Sensitivity => "sensitivity",
            Self::Credential => "credential",
            Self::License => "license",
            Self::Export => "export",
            Self::Expired => "expired",
            Self::ExpiredUnderLegalHold => "expired_under_legal_hold",
        }
    }

    fn parse_name(raw: &str) -> Option<Self> {
        match raw {
            "sensitivity" => Some(Self::Sensitivity),
            "credential" => Some(Self::Credential),
            "license" => Some(Self::License),
            "export" => Some(Self::Export),
            "expired" => Some(Self::Expired),
            "expired_under_legal_hold" => Some(Self::ExpiredUnderLegalHold),
            _ => None,
        }
    }
}

/// Correlation token that is safe to include in the selected manifest.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CorrelationDisclosure {
    /// Non-cryptographic public/internal fingerprint.
    UnsaltedFnv1a64(String),
    /// Externally computed salted token.
    ExternalSalted {
        /// Non-secret salt identity.
        salt_id: String,
        /// Opaque hexadecimal token.
        token: String,
    },
    /// Externally computed keyed token.
    ExternalKeyed {
        /// Non-secret key identity.
        key_id: String,
        /// Opaque hexadecimal token.
        token: String,
    },
}

/// Publishable field projection. Protected raw bytes exist only in `Plain`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Disclosure {
    /// Raw bytes were admitted.
    Plain(Vec<u8>),
    /// Stable marker replaced raw bytes.
    Redacted {
        /// Deterministic label-only marker.
        marker: String,
        /// Optional safe correlation token.
        correlation: Option<CorrelationDisclosure>,
        /// Why raw bytes were withheld.
        reason: ShareBlock,
    },
    /// Field is absent from payload but retained as a manifest decision.
    Omitted {
        /// Why no payload representation is safe.
        reason: ShareBlock,
    },
}

/// Retention action retained alongside a share decision.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RetentionDisposition {
    /// Delete after session closure.
    Ephemeral,
    /// Retain until caller-supplied timestamp.
    Until(u64),
    /// Retain without policy expiry.
    Permanent,
    /// Retain locally under named legal hold.
    LegalHold(String),
    /// Already expired at evaluation time.
    Expired,
    /// Retention deadline passed while a legal hold remains active: local
    /// custody MUST be preserved under the hold, and external sharing is blocked.
    ExpiredUnderLegalHold {
        /// Active legal-hold matter identifier.
        hold_id: String,
    },
}

/// One deterministic share-manifest row.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShareEntry {
    /// Stable field path.
    pub path: String,
    /// Original sensitivity label.
    pub sensitivity: Sensitivity,
    /// Whether omission weakens required replay.
    pub required_for_replay: bool,
    /// Publishable projection.
    pub disclosure: Disclosure,
    /// Independent retention action.
    pub retention: RetentionDisposition,
}

/// Bounded, deterministic share decision. It cannot promote evidence by
/// itself; missing required material demotes completeness/promotion while an
/// intentional redaction leaves integrity intact.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShareManifest {
    /// Policy schema version.
    pub policy_version: u32,
    /// Destination audience.
    pub audience: ShareAudience,
    /// Entries sorted by path.
    pub entries: Vec<ShareEntry>,
    /// Whether all required replay material is disclosed.
    pub completeness: EvidenceCompleteness,
    /// Redaction is policy, not corruption; unsafe input is refused instead.
    pub integrity: EvidenceIntegrity,
    /// Share admission never grants promotion and demotes incomplete replay.
    pub promotion: PromotionEffect,
    /// Missing license/export authority yields unsupported; other redactions
    /// yield degraded support.
    pub support: OperationalSupport,
}

/// Refusal while constructing a share manifest.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ShareError {
    /// Input exceeds a declared bound.
    BudgetExceeded {
        /// Bound category.
        field: &'static str,
        /// Configured bound.
        limit: usize,
        /// Observed demand.
        observed: usize,
    },
    /// Two values claim the same structured path.
    DuplicatePath {
        /// Duplicate path.
        path: String,
    },
    /// Requested correlation leaks dictionary-testable identity for the label.
    UnsafeCorrelation {
        /// Field path.
        path: String,
        /// Protected label.
        sensitivity: Sensitivity,
        /// Rejected method.
        method: &'static str,
    },
}

impl fmt::Display for ShareError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::BudgetExceeded {
                field,
                limit,
                observed,
            } => write!(f, "share {field} budget exceeded: {observed} > {limit}"),
            Self::DuplicatePath { path } => write!(f, "duplicate share field path {path:?}"),
            Self::UnsafeCorrelation {
                path,
                sensitivity,
                method,
            } => write!(
                f,
                "privacy policy rejects correlation method {method} for {} field {path:?}",
                sensitivity.name()
            ),
        }
    }
}

impl core::error::Error for ShareError {}

/// Mutation-testable guard mask for privacy/share/publication enforcement.
///
/// Production callers MUST ALWAYS use [`PrivacyCheckMask::ALL`]. Every toggle
/// exists strictly so mutation tests can prove that disabling any single guard
/// causes a hostile fixture to slip through.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PrivacyCheckMask {
    /// Refuse raw disclosure of `Sensitivity::Credential` in every audience.
    pub enforce_credentials: bool,
    /// Enforce `LicenseRealm` and `ExportRealm` boundaries (including forbidding
    /// export-controlled items on `ShareAudience::Public`).
    pub enforce_license_and_export: bool,
    /// Enforce retention expiry and expiry-vs-legal-hold sharing conflict rules.
    pub enforce_retention_and_legal_hold: bool,
    /// Refuse dictionary-testable correlation tokens for protected labels.
    pub enforce_correlation_safety: bool,
    /// Scan structured events and artifacts for raw credentials, PII, and
    /// protected standard excerpts before publication.
    pub enforce_content_scan: bool,
    /// Decode Unicode/percent/base64/hex/UTF-16 evasion layers during content scan.
    pub enforce_encoding_bypass_scan: bool,
    /// Verify declared artifact content hashes and referenced artifact closure.
    pub enforce_artifact_integrity: bool,
    /// Demote completeness and promotion when required replay material is omitted/redacted.
    pub enforce_replay_completeness_demotion: bool,
}

impl PrivacyCheckMask {
    /// All privacy, retention, integrity, and scanning guards enabled.
    pub const ALL: Self = Self {
        enforce_credentials: true,
        enforce_license_and_export: true,
        enforce_retention_and_legal_hold: true,
        enforce_correlation_safety: true,
        enforce_content_scan: true,
        enforce_encoding_bypass_scan: true,
        enforce_artifact_integrity: true,
        enforce_replay_completeness_demotion: true,
    };
}

/// Evaluate labeled fields under one bounded share request with all guards active.
///
/// # Errors
/// [`ShareError`] on budget overflow, duplicate paths, or unsafe correlation.
pub fn evaluate_share(
    fields: Vec<LabeledField>,
    request: &ShareRequest,
) -> Result<ShareManifest, ShareError> {
    evaluate_share_with_mask(fields, request, PrivacyCheckMask::ALL)
}

/// Evaluate labeled fields under one bounded share request with an explicit
/// [`PrivacyCheckMask`] for mutation testing.
///
/// # Errors
/// [`ShareError`] on budget overflow, duplicate paths, or unsafe correlation.
pub fn evaluate_share_with_mask(
    mut fields: Vec<LabeledField>,
    request: &ShareRequest,
    mask: PrivacyCheckMask,
) -> Result<ShareManifest, ShareError> {
    if fields.len() > request.max_fields {
        return Err(ShareError::BudgetExceeded {
            field: "field_count",
            limit: request.max_fields,
            observed: fields.len(),
        });
    }
    let mut total_bytes = 0usize;
    for field in &fields {
        total_bytes =
            total_bytes
                .checked_add(field.value.len())
                .ok_or(ShareError::BudgetExceeded {
                    field: "input_bytes",
                    limit: request.max_input_bytes,
                    observed: usize::MAX,
                })?;
    }
    if total_bytes > request.max_input_bytes {
        return Err(ShareError::BudgetExceeded {
            field: "input_bytes",
            limit: request.max_input_bytes,
            observed: total_bytes,
        });
    }

    fields.sort_by(|left, right| left.path.cmp(&right.path));
    if let Some(pair) = fields.windows(2).find(|pair| pair[0].path == pair[1].path) {
        return Err(ShareError::DuplicatePath {
            path: pair[0].path.clone(),
        });
    }

    let mut entries = Vec::with_capacity(fields.len());
    let mut required_missing = false;
    let mut support = OperationalSupport::Supported;
    for field in fields {
        let retention = retention_disposition(&field.policy.retention, request.now_ns);
        let block = realm_block(&field.policy, request, &retention, mask);
        let disclosure = if let Some(block) = block {
            support = match block {
                ShareBlock::License | ShareBlock::Export => OperationalSupport::Unsupported,
                ShareBlock::Expired
                | ShareBlock::ExpiredUnderLegalHold
                | ShareBlock::Sensitivity
                | ShareBlock::Credential => degrade(support),
            };
            Disclosure::Omitted { reason: block }
        } else if sensitivity_admitted(field.policy.sensitivity, request, mask) {
            Disclosure::Plain(field.value)
        } else {
            let reason = if field.policy.sensitivity == Sensitivity::Credential {
                ShareBlock::Credential
            } else {
                ShareBlock::Sensitivity
            };
            let correlation = if mask.enforce_correlation_safety {
                correlation_for(
                    &field.path,
                    field.policy.sensitivity,
                    &field.value,
                    &request.correlation,
                )?
            } else {
                unsafe_unmasked_correlation(&field.value, &request.correlation)
            };
            support = degrade(support);
            Disclosure::Redacted {
                marker: field.policy.sensitivity.redaction_marker(),
                correlation,
                reason,
            }
        };
        if mask.enforce_replay_completeness_demotion
            && field.required_for_replay
            && !matches!(&disclosure, Disclosure::Plain(_))
        {
            required_missing = true;
        }
        entries.push(ShareEntry {
            path: field.path,
            sensitivity: field.policy.sensitivity,
            required_for_replay: field.required_for_replay,
            disclosure,
            retention,
        });
    }

    Ok(ShareManifest {
        policy_version: SHARE_POLICY_VERSION,
        audience: request.audience,
        entries,
        completeness: if required_missing {
            EvidenceCompleteness::Incomplete
        } else {
            EvidenceCompleteness::Complete
        },
        integrity: EvidenceIntegrity::Intact,
        promotion: if required_missing {
            PromotionEffect::Demoted
        } else {
            PromotionEffect::Unchanged
        },
        support,
    })
}

fn retention_disposition(class: &RetentionClass, now_ns: u64) -> RetentionDisposition {
    match class {
        RetentionClass::Ephemeral => RetentionDisposition::Ephemeral,
        RetentionClass::Until(deadline) if now_ns >= *deadline => RetentionDisposition::Expired,
        RetentionClass::Until(deadline) => RetentionDisposition::Until(*deadline),
        RetentionClass::Permanent => RetentionDisposition::Permanent,
        RetentionClass::LegalHold(hold) => RetentionDisposition::LegalHold(hold.clone()),
        RetentionClass::UntilWithLegalHold {
            deadline_ns,
            hold_id,
        } => {
            if now_ns >= *deadline_ns {
                RetentionDisposition::ExpiredUnderLegalHold {
                    hold_id: hold_id.clone(),
                }
            } else {
                RetentionDisposition::LegalHold(hold_id.clone())
            }
        }
    }
}

fn realm_block(
    policy: &FieldPolicy,
    request: &ShareRequest,
    retention: &RetentionDisposition,
    mask: PrivacyCheckMask,
) -> Option<ShareBlock> {
    if mask.enforce_retention_and_legal_hold {
        match retention {
            RetentionDisposition::Expired => return Some(ShareBlock::Expired),
            RetentionDisposition::ExpiredUnderLegalHold { .. } => {
                return Some(ShareBlock::ExpiredUnderLegalHold);
            }
            RetentionDisposition::Ephemeral
            | RetentionDisposition::Until(_)
            | RetentionDisposition::Permanent
            | RetentionDisposition::LegalHold(_) => {}
        }
    }
    if mask.enforce_license_and_export {
        match &policy.license {
            LicenseRealm::Restricted(realm) => match request.audience {
                ShareAudience::Local => {}
                ShareAudience::Organization
                    if request.licensed_realms.binary_search(realm).is_ok() => {}
                ShareAudience::Organization | ShareAudience::Public => {
                    return Some(ShareBlock::License);
                }
            },
            LicenseRealm::LocalOnly if request.audience != ShareAudience::Local => {
                return Some(ShareBlock::License);
            }
            LicenseRealm::Redistributable | LicenseRealm::LocalOnly => {}
        }
        match &policy.export {
            ExportRealm::Controlled(realm) => match request.audience {
                ShareAudience::Public => return Some(ShareBlock::Export),
                ShareAudience::Local | ShareAudience::Organization
                    if request.export_authorizations.binary_search(realm).is_ok() => {}
                ShareAudience::Local | ShareAudience::Organization => {
                    return Some(ShareBlock::Export);
                }
            },
            ExportRealm::LocalOnly if request.audience != ShareAudience::Local => {
                return Some(ShareBlock::Export);
            }
            ExportRealm::Unrestricted | ExportRealm::LocalOnly => {}
        }
    }
    None
}

fn sensitivity_admitted(
    sensitivity: Sensitivity,
    request: &ShareRequest,
    mask: PrivacyCheckMask,
) -> bool {
    match sensitivity {
        Sensitivity::Public => true,
        Sensitivity::Internal => !matches!(request.audience, ShareAudience::Public),
        Sensitivity::PersonalData => {
            matches!(request.audience, ShareAudience::Local)
                && request.privileged
                && request.allow_personal_data
        }
        Sensitivity::Secret => {
            matches!(request.audience, ShareAudience::Local)
                && request.privileged
                && request.allow_secrets
        }
        Sensitivity::Credential => !mask.enforce_credentials,
    }
}

fn unsafe_unmasked_correlation(
    value: &[u8],
    policy: &CorrelationPolicy,
) -> Option<CorrelationDisclosure> {
    match policy {
        CorrelationPolicy::None => None,
        CorrelationPolicy::UnsaltedPublic => Some(CorrelationDisclosure::UnsaltedFnv1a64(format!(
            "{:016x}",
            crate::fnv1a64(value)
        ))),
        CorrelationPolicy::External(token) => match &token.method {
            ExternalCorrelationMethod::Salted { salt_id } => {
                Some(CorrelationDisclosure::ExternalSalted {
                    salt_id: salt_id.clone(),
                    token: token.token.clone(),
                })
            }
            ExternalCorrelationMethod::Keyed { key_id } => {
                Some(CorrelationDisclosure::ExternalKeyed {
                    key_id: key_id.clone(),
                    token: token.token.clone(),
                })
            }
        },
    }
}

fn correlation_for(
    path: &str,
    sensitivity: Sensitivity,
    value: &[u8],
    policy: &CorrelationPolicy,
) -> Result<Option<CorrelationDisclosure>, ShareError> {
    match policy {
        CorrelationPolicy::None => Ok(None),
        CorrelationPolicy::UnsaltedPublic => match sensitivity {
            Sensitivity::Public | Sensitivity::Internal => Ok(Some(
                CorrelationDisclosure::UnsaltedFnv1a64(format!("{:016x}", crate::fnv1a64(value))),
            )),
            Sensitivity::PersonalData | Sensitivity::Secret | Sensitivity::Credential => {
                Err(ShareError::UnsafeCorrelation {
                    path: path.to_string(),
                    sensitivity,
                    method: "unsalted",
                })
            }
        },
        CorrelationPolicy::External(token) => match (&token.method, sensitivity) {
            (ExternalCorrelationMethod::Salted { .. }, Sensitivity::PersonalData)
            | (ExternalCorrelationMethod::Salted { .. }, Sensitivity::Secret)
            | (ExternalCorrelationMethod::Salted { .. }, Sensitivity::Credential) => {
                Err(ShareError::UnsafeCorrelation {
                    path: path.to_string(),
                    sensitivity,
                    method: "salted_dictionary_testable",
                })
            }
            (ExternalCorrelationMethod::Keyed { .. }, Sensitivity::Credential) => {
                Err(ShareError::UnsafeCorrelation {
                    path: path.to_string(),
                    sensitivity,
                    method: "credential_correlation",
                })
            }
            (ExternalCorrelationMethod::Salted { salt_id }, _) => {
                Ok(Some(CorrelationDisclosure::ExternalSalted {
                    salt_id: salt_id.clone(),
                    token: token.token.clone(),
                }))
            }
            (ExternalCorrelationMethod::Keyed { key_id }, _) => {
                Ok(Some(CorrelationDisclosure::ExternalKeyed {
                    key_id: key_id.clone(),
                    token: token.token.clone(),
                }))
            }
        },
    }
}

const fn degrade(support: OperationalSupport) -> OperationalSupport {
    match support {
        OperationalSupport::Unsupported => OperationalSupport::Unsupported,
        OperationalSupport::Supported
        | OperationalSupport::Degraded
        | OperationalSupport::NotApplicable => OperationalSupport::Degraded,
    }
}

/// Maximum bytes scanned per decoded evasion layer to keep scanning strictly
/// linear and DoS-bounded even on hostile inputs.
const MAX_DECODED_LAYER_BYTES: usize = 256 * 1024;

/// Maximum canonical bytes allowed when computing a publication receipt hash.
const MAX_RECEIPT_IDENTITY_BYTES: usize = 512 * 1024;

/// Classification of a pre-publication privacy/integrity scan finding.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ScanFindingKind {
    /// Raw credential, private key, bearer token, or authentication material.
    CredentialMaterial,
    /// Unauthorized personal data (e.g., email address or SSN-shaped identifier).
    PersonalData,
    /// Verbatim or copyrighted protected-standard excerpt without authority.
    ProtectedStandardExcerpt,
    /// Protected pattern recovered only after stripping Unicode/encoding evasion.
    EncodingBypassDetected,
    /// Artifact marked `LocalOnly` referenced in a non-local publication request.
    LocalOnlyArtifactReference,
    /// Referenced artifact payload does not match its declared content hash.
    ArtifactHashMismatch,
    /// Event referenced an artifact absent from the supplied closure.
    MissingReferencedArtifact,
}

impl ScanFindingKind {
    /// Stable wire name.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::CredentialMaterial => "credential_material",
            Self::PersonalData => "personal_data",
            Self::ProtectedStandardExcerpt => "protected_standard_excerpt",
            Self::EncodingBypassDetected => "encoding_bypass_detected",
            Self::LocalOnlyArtifactReference => "local_only_artifact_reference",
            Self::ArtifactHashMismatch => "artifact_hash_mismatch",
            Self::MissingReferencedArtifact => "missing_referenced_artifact",
        }
    }

    fn parse_name(raw: &str) -> Option<Self> {
        match raw {
            "credential_material" => Some(Self::CredentialMaterial),
            "personal_data" => Some(Self::PersonalData),
            "protected_standard_excerpt" => Some(Self::ProtectedStandardExcerpt),
            "encoding_bypass_detected" => Some(Self::EncodingBypassDetected),
            "local_only_artifact_reference" => Some(Self::LocalOnlyArtifactReference),
            "artifact_hash_mismatch" => Some(Self::ArtifactHashMismatch),
            "missing_referenced_artifact" => Some(Self::MissingReferencedArtifact),
            _ => None,
        }
    }
}

/// Representation layer on which a pre-publication finding was detected.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum EncodingLayer {
    /// Direct raw UTF-8/ASCII payload bytes.
    Raw,
    /// After stripping zero-width/bidi stealth chars and folding homoglyphs/fullwidth ASCII.
    UnicodeNormalized,
    /// After URL percent-decoding (`%XX`).
    PercentDecoded,
    /// After decoding a contiguous standard/URL-safe base64 run.
    Base64Decoded,
    /// After decoding a contiguous hexadecimal byte run.
    HexDecoded,
    /// After decoding ASCII-in-UTF-16LE interleaved bytes.
    Utf16LeDecoded,
    /// After decoding ASCII-in-UTF-16BE interleaved bytes.
    Utf16BeDecoded,
}

impl EncodingLayer {
    /// Stable wire name.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Raw => "raw",
            Self::UnicodeNormalized => "unicode_normalized",
            Self::PercentDecoded => "percent_decoded",
            Self::Base64Decoded => "base64_decoded",
            Self::HexDecoded => "hex_decoded",
            Self::Utf16LeDecoded => "utf16le_decoded",
            Self::Utf16BeDecoded => "utf16be_decoded",
        }
    }

    fn parse_name(raw: &str) -> Option<Self> {
        match raw {
            "raw" => Some(Self::Raw),
            "unicode_normalized" => Some(Self::UnicodeNormalized),
            "percent_decoded" => Some(Self::PercentDecoded),
            "base64_decoded" => Some(Self::Base64Decoded),
            "hex_decoded" => Some(Self::HexDecoded),
            "utf16le_decoded" => Some(Self::Utf16LeDecoded),
            "utf16be_decoded" => Some(Self::Utf16BeDecoded),
            _ => None,
        }
    }
}

/// One bounded, redacted finding emitted by the pre-publication scanner.
///
/// Raw secret bytes are NEVER copied into [`ScanFinding::detail`].
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub struct ScanFinding {
    /// Structured event/artifact path where the finding occurred.
    pub location: String,
    /// Classification of the violation.
    pub kind: ScanFindingKind,
    /// Representation layer where the pattern matched.
    pub layer: EncodingLayer,
    /// Stable rule identifier.
    pub rule_id: String,
    /// Safe redacted diagnostic summary (never contains matched raw secret bytes).
    pub detail: String,
}

/// One caller-supplied referenced artifact (with optional bounded nested children)
/// evaluated before publication.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ArtifactInput<'a> {
    /// Stable artifact identifier or path referenced by events/parents.
    pub artifact_id: &'a str,
    /// Optional declared 16-char lowercase FNV-1a content hash of `payload`.
    pub declared_content_hash: Option<&'a str>,
    /// Exact opaque artifact payload bytes.
    pub payload: &'a [u8],
    /// Policy label governing disclosure, license, export, and retention.
    pub policy: FieldPolicy,
    /// Whether omitting this artifact renders required replay incomplete.
    pub required_for_replay: bool,
    /// Nested child artifacts referenced within this artifact (bounded depth).
    pub nested_artifacts: &'a [ArtifactInput<'a>],
}

/// Explicit non-zero resource budgets for pre-publication scanning.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ScanBudget {
    /// Maximum structured events admitted for one scan.
    pub max_events: usize,
    /// Maximum artifacts (including nested artifacts) admitted for one scan.
    pub max_artifacts: usize,
    /// Maximum aggregate bytes scanned across events and artifacts.
    pub max_total_bytes: usize,
    /// Maximum artifact nesting depth (`1` allows top-level artifacts only).
    pub max_nesting_depth: usize,
    /// Maximum retained findings before explicit truncation accounting.
    pub max_findings: usize,
}

impl ScanBudget {
    /// Construct a validated scan budget; zero bounds fail closed.
    ///
    /// # Errors
    /// [`PublicationScanError::ZeroBound`] if any bound is zero.
    pub const fn new(
        max_events: usize,
        max_artifacts: usize,
        max_total_bytes: usize,
        max_nesting_depth: usize,
        max_findings: usize,
    ) -> Result<Self, PublicationScanError> {
        if max_events == 0 {
            return Err(PublicationScanError::ZeroBound {
                field: "max_events",
            });
        }
        if max_artifacts == 0 {
            return Err(PublicationScanError::ZeroBound {
                field: "max_artifacts",
            });
        }
        if max_total_bytes == 0 {
            return Err(PublicationScanError::ZeroBound {
                field: "max_total_bytes",
            });
        }
        if max_nesting_depth == 0 {
            return Err(PublicationScanError::ZeroBound {
                field: "max_nesting_depth",
            });
        }
        if max_findings == 0 {
            return Err(PublicationScanError::ZeroBound {
                field: "max_findings",
            });
        }
        Ok(Self {
            max_events,
            max_artifacts,
            max_total_bytes,
            max_nesting_depth,
            max_findings,
        })
    }
}

/// Terminal disposition of a pre-publication scan.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PublicationScanDecision {
    /// All scanned events and artifacts are clean and admitted as plain.
    Admitted,
    /// No raw leaks or integrity violations occurred; policy redactions or
    /// omissions were applied cleanly and recorded in the share manifest.
    RedactedAndAdmitted,
    /// Publication MUST NOT proceed: raw credential/secret/PII/standard leak,
    /// encoding bypass, or artifact integrity tamper was detected.
    Refused,
}

impl PublicationScanDecision {
    /// Stable wire name.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Admitted => "admitted",
            Self::RedactedAndAdmitted => "redacted_and_admitted",
            Self::Refused => "refused",
        }
    }

    fn parse_name(raw: &str) -> Option<Self> {
        match raw {
            "admitted" => Some(Self::Admitted),
            "redacted_and_admitted" => Some(Self::RedactedAndAdmitted),
            "refused" => Some(Self::Refused),
            _ => None,
        }
    }
}

/// Refusal error when pre-publication scan inputs violate structural or budget caps.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PublicationScanError {
    /// A scan budget dimension was zero.
    ZeroBound {
        /// Invalid budget field.
        field: &'static str,
    },
    /// Scan input exceeded a declared budget.
    BudgetExceeded {
        /// Exceeded budget category.
        field: &'static str,
        /// Configured ceiling.
        limit: usize,
        /// Observed demand.
        observed: usize,
    },
    /// Artifact identifier or policy label was malformed.
    InvalidArtifact {
        /// Artifact identifier.
        artifact_id: String,
        /// Reason.
        detail: String,
    },
    /// Underlying labeled-field share evaluation failed (e.g., unsafe correlation).
    Share(ShareError),
    /// Canonical receipt identity exceeded internal byte budget.
    Identity(IdentityBuildError),
}

impl fmt::Display for PublicationScanError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ZeroBound { field } => write!(f, "scan budget bound {field} must be non-zero"),
            Self::BudgetExceeded {
                field,
                limit,
                observed,
            } => write!(f, "scan {field} budget exceeded: {observed} > {limit}"),
            Self::InvalidArtifact {
                artifact_id,
                detail,
            } => write!(f, "invalid artifact {artifact_id:?}: {detail}"),
            Self::Share(err) => write!(f, "{err}"),
            Self::Identity(err) => write!(f, "{err}"),
        }
    }
}

impl core::error::Error for PublicationScanError {}

impl From<ShareError> for PublicationScanError {
    fn from(err: ShareError) -> Self {
        Self::Share(err)
    }
}

impl From<IdentityBuildError> for PublicationScanError {
    fn from(err: IdentityBuildError) -> Self {
        Self::Identity(err)
    }
}

/// Complete, deterministic, redacted pre-publication audit receipt binding
/// scanned events, nested artifacts, share manifest decisions, and evidence state.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PublicationScanReceipt {
    /// Share/privacy policy version.
    pub policy_version: u32,
    /// Destination share audience.
    pub audience: ShareAudience,
    /// Fail-closed publication decision.
    pub decision: PublicationScanDecision,
    /// Total structured events scanned.
    pub events_scanned: usize,
    /// Total artifacts (including nested) scanned.
    pub artifacts_scanned: usize,
    /// Aggregate bytes scanned across events and artifacts.
    pub bytes_scanned: usize,
    /// Canonically ordered, redacted findings (bounded by `max_findings`).
    pub findings: Vec<ScanFinding>,
    /// Number of additional findings omitted after `max_findings`.
    pub truncated_findings: usize,
    /// Artifact/field share-policy manifest produced for this publication.
    pub manifest: ShareManifest,
    /// Evidence completeness (separate from integrity).
    pub completeness: EvidenceCompleteness,
    /// Evidence integrity (separate from completeness).
    pub integrity: EvidenceIntegrity,
    /// Operational support classification.
    pub support: OperationalSupport,
    /// Promotion effect (never `Promoted`; demoted on missing required closure or refusal).
    pub promotion: PromotionEffect,
    /// Canonical replay-identity root (16-char lowercase hex) over all semantic fields.
    pub receipt_hash: String,
}

/// Scan structured `fs-obs` events and referenced nested artifacts before
/// publication with all [`PrivacyCheckMask::ALL`] guards enabled.
///
/// # Errors
/// [`PublicationScanError`] on invalid budgets/artifacts, budget overflow, or
/// unsafe correlation requests.
pub fn scan_for_publication(
    events: &[Event],
    artifacts: &[ArtifactInput<'_>],
    extra_fields: Vec<LabeledField>,
    request: &ShareRequest,
    budget: ScanBudget,
) -> Result<PublicationScanReceipt, PublicationScanError> {
    scan_for_publication_with_mask(
        events,
        artifacts,
        extra_fields,
        request,
        budget,
        PrivacyCheckMask::ALL,
    )
}

/// Scan structured `fs-obs` events and referenced nested artifacts before
/// publication under an explicit [`PrivacyCheckMask`] (for mutation testing).
///
/// # Errors
/// [`PublicationScanError`] on invalid budgets/artifacts, budget overflow, or
/// unsafe correlation requests.
pub fn scan_for_publication_with_mask(
    events: &[Event],
    artifacts: &[ArtifactInput<'_>],
    extra_fields: Vec<LabeledField>,
    request: &ShareRequest,
    budget: ScanBudget,
    mask: PrivacyCheckMask,
) -> Result<PublicationScanReceipt, PublicationScanError> {
    if events.len() > budget.max_events {
        return Err(PublicationScanError::BudgetExceeded {
            field: "events",
            limit: budget.max_events,
            observed: events.len(),
        });
    }

    let mut all_findings: Vec<ScanFinding> = Vec::new();
    let mut referenced_artifact_ids: BTreeSet<String> = BTreeSet::new();
    let mut supplied_artifact_ids: BTreeSet<String> = BTreeSet::new();
    let mut total_bytes: usize = 0;

    // 1. Scan EVERY string/byte field of EVERY structured event exhaustively.
    let mut event_fields_buf: Vec<(String, &[u8])> = Vec::new();
    for (idx, event) in events.iter().enumerate() {
        event_fields_buf.clear();
        collect_event_fields_and_refs(
            idx,
            event,
            &mut event_fields_buf,
            &mut referenced_artifact_ids,
        );
        for (loc, bytes) in &event_fields_buf {
            total_bytes = total_bytes.checked_add(bytes.len()).ok_or(
                PublicationScanError::BudgetExceeded {
                    field: "total_bytes",
                    limit: budget.max_total_bytes,
                    observed: usize::MAX,
                },
            )?;
            if total_bytes > budget.max_total_bytes {
                return Err(PublicationScanError::BudgetExceeded {
                    field: "total_bytes",
                    limit: budget.max_total_bytes,
                    observed: total_bytes,
                });
            }
            if mask.enforce_content_scan {
                scan_payload_bytes(
                    loc,
                    bytes,
                    request,
                    mask.enforce_encoding_bypass_scan,
                    &mut all_findings,
                );
            }
        }
    }

    // 2. Flatten nested artifacts with explicit depth/count/byte bounds, verify
    //    declared hashes, and evaluate labeled share policies.
    let mut labeled_fields = extra_fields;
    let mut artifacts_scanned: usize = 0;
    let mut integrity_compromised = false;
    let mut flat_artifacts: Vec<(String, &ArtifactInput<'_>)> = Vec::new();

    for art in artifacts {
        collect_nested_artifacts(
            art,
            None,
            1,
            budget,
            &mut artifacts_scanned,
            &mut total_bytes,
            &mut flat_artifacts,
        )?;
    }

    for (qualified_path, art) in &flat_artifacts {
        if !valid_token(art.artifact_id, 512) {
            return Err(PublicationScanError::InvalidArtifact {
                artifact_id: art.artifact_id.to_string(),
                detail: "artifact_id must be 1..=512 bytes without control characters".to_string(),
            });
        }
        art.policy
            .validate()
            .map_err(|err| PublicationScanError::InvalidArtifact {
                artifact_id: art.artifact_id.to_string(),
                detail: err.to_string(),
            })?;

        supplied_artifact_ids.insert(art.artifact_id.to_string());

        // Verify declared content hash before trusting or publishing payload.
        if mask.enforce_artifact_integrity
            && let Some(declared) = art.declared_content_hash
        {
            let computed = format!("{:016x}", crate::fnv1a64(art.payload));
            if !declared.eq_ignore_ascii_case(&computed) {
                integrity_compromised = true;
                all_findings.push(ScanFinding {
                    location: format!("artifact:{qualified_path}"),
                    kind: ScanFindingKind::ArtifactHashMismatch,
                    layer: EncodingLayer::Raw,
                    rule_id: "artifact.hash_mismatch".to_string(),
                    detail: "declared artifact content hash does not match observed bytes"
                        .to_string(),
                });
            }
        }

        // Flag local-only artifacts explicitly referenced for non-local sharing.
        if mask.enforce_license_and_export
            && request.audience != ShareAudience::Local
            && (matches!(art.policy.license, LicenseRealm::LocalOnly)
                || matches!(art.policy.export, ExportRealm::LocalOnly))
        {
            all_findings.push(ScanFinding {
                location: format!("artifact:{qualified_path}"),
                kind: ScanFindingKind::LocalOnlyArtifactReference,
                layer: EncodingLayer::Raw,
                rule_id: "artifact.local_only".to_string(),
                detail: "local-only artifact omitted from non-local share manifest".to_string(),
            });
        }

        let field_path = format!("artifact:{qualified_path}");
        let lf = LabeledField::new(
            field_path,
            art.payload.to_vec(),
            art.policy.clone(),
            art.required_for_replay,
        )
        .map_err(|err| PublicationScanError::InvalidArtifact {
            artifact_id: art.artifact_id.to_string(),
            detail: err.to_string(),
        })?;
        labeled_fields.push(lf);
    }

    // 3. Check artifact closure: every artifact referenced by an event MUST be present.
    let mut missing_referenced_artifact = false;
    if mask.enforce_artifact_integrity {
        for ref_id in &referenced_artifact_ids {
            if !supplied_artifact_ids.contains(ref_id) {
                missing_referenced_artifact = true;
                all_findings.push(ScanFinding {
                    location: format!("event.artifact_ref:{ref_id}"),
                    kind: ScanFindingKind::MissingReferencedArtifact,
                    layer: EncodingLayer::Raw,
                    rule_id: "artifact.missing_reference".to_string(),
                    detail: "event references an artifact absent from the scanned closure"
                        .to_string(),
                });
            }
        }
    }

    // 4. Evaluate labeled share policy on all artifacts + extra labeled fields.
    let manifest = evaluate_share_with_mask(labeled_fields, request, mask)?;

    // 5. Scan every PLAIN-disclosed manifest entry for unlabeled secrets/PII/
    //    protected standard excerpts/encoding bypasses! (Redacted/Omitted rows
    //    never contain raw payload bytes.)
    if mask.enforce_content_scan {
        for entry in &manifest.entries {
            if let Disclosure::Plain(bytes) = &entry.disclosure {
                scan_payload_bytes(
                    &entry.path,
                    bytes,
                    request,
                    mask.enforce_encoding_bypass_scan,
                    &mut all_findings,
                );
            }
        }
    }

    // Canonical sort, dedup, and bounded truncation of findings.
    all_findings.sort();
    all_findings.dedup();
    let truncated_findings = all_findings.len().saturating_sub(budget.max_findings);
    all_findings.truncate(budget.max_findings);

    let has_blocking_leak = all_findings.iter().any(|f| {
        matches!(
            f.kind,
            ScanFindingKind::CredentialMaterial
                | ScanFindingKind::PersonalData
                | ScanFindingKind::ProtectedStandardExcerpt
                | ScanFindingKind::EncodingBypassDetected
                | ScanFindingKind::ArtifactHashMismatch
        )
    });

    let has_redaction_or_omission = manifest
        .entries
        .iter()
        .any(|e| !matches!(e.disclosure, Disclosure::Plain(_)));

    let decision = if has_blocking_leak || integrity_compromised {
        PublicationScanDecision::Refused
    } else if has_redaction_or_omission || missing_referenced_artifact {
        PublicationScanDecision::RedactedAndAdmitted
    } else {
        PublicationScanDecision::Admitted
    };

    let completeness = if manifest.completeness == EvidenceCompleteness::Incomplete
        || missing_referenced_artifact
    {
        EvidenceCompleteness::Incomplete
    } else {
        EvidenceCompleteness::Complete
    };

    let integrity = if integrity_compromised {
        EvidenceIntegrity::Compromised
    } else {
        manifest.integrity
    };

    let support = manifest.support;

    let promotion = if decision == PublicationScanDecision::Refused
        || completeness == EvidenceCompleteness::Incomplete
        || integrity != EvidenceIntegrity::Intact
        || manifest.promotion == PromotionEffect::Demoted
    {
        PromotionEffect::Demoted
    } else {
        PromotionEffect::Unchanged
    };

    let receipt_hash = compute_publication_receipt_hash(
        SHARE_POLICY_VERSION,
        request.audience,
        decision,
        events.len(),
        artifacts_scanned,
        total_bytes,
        &all_findings,
        truncated_findings,
        &manifest,
        completeness,
        integrity,
        support,
        promotion,
    )?;

    Ok(PublicationScanReceipt {
        policy_version: SHARE_POLICY_VERSION,
        audience: request.audience,
        decision,
        events_scanned: events.len(),
        artifacts_scanned,
        bytes_scanned: total_bytes,
        findings: all_findings,
        truncated_findings,
        manifest,
        completeness,
        integrity,
        support,
        promotion,
        receipt_hash,
    })
}

fn collect_nested_artifacts<'a>(
    art: &'a ArtifactInput<'a>,
    parent_path: Option<&str>,
    depth: usize,
    budget: ScanBudget,
    count: &mut usize,
    total_bytes: &mut usize,
    out: &mut Vec<(String, &'a ArtifactInput<'a>)>,
) -> Result<(), PublicationScanError> {
    if depth > budget.max_nesting_depth {
        return Err(PublicationScanError::BudgetExceeded {
            field: "nesting_depth",
            limit: budget.max_nesting_depth,
            observed: depth,
        });
    }
    *count = count
        .checked_add(1)
        .ok_or(PublicationScanError::BudgetExceeded {
            field: "artifacts",
            limit: budget.max_artifacts,
            observed: usize::MAX,
        })?;
    if *count > budget.max_artifacts {
        return Err(PublicationScanError::BudgetExceeded {
            field: "artifacts",
            limit: budget.max_artifacts,
            observed: *count,
        });
    }
    *total_bytes =
        total_bytes
            .checked_add(art.payload.len())
            .ok_or(PublicationScanError::BudgetExceeded {
                field: "total_bytes",
                limit: budget.max_total_bytes,
                observed: usize::MAX,
            })?;
    if *total_bytes > budget.max_total_bytes {
        return Err(PublicationScanError::BudgetExceeded {
            field: "total_bytes",
            limit: budget.max_total_bytes,
            observed: *total_bytes,
        });
    }
    let qualified = match parent_path {
        Some(parent) => format!("{parent}/{}", art.artifact_id),
        None => art.artifact_id.to_string(),
    };
    out.push((qualified.clone(), art));
    for child in art.nested_artifacts {
        collect_nested_artifacts(
            child,
            Some(&qualified),
            depth + 1,
            budget,
            count,
            total_bytes,
            out,
        )?;
    }
    Ok(())
}

fn collect_event_fields_and_refs<'a>(
    idx: usize,
    event: &'a Event,
    out: &mut Vec<(String, &'a [u8])>,
    refs: &mut BTreeSet<String>,
) {
    let prefix = format!("event[{idx}]");
    out.push((format!("{prefix}.session"), event.session.as_bytes()));
    out.push((format!("{prefix}.scope"), event.scope.as_bytes()));

    let push_outcome =
        |out: &mut Vec<(String, &'a [u8])>, tag: &str, outcome: &'a crate::ScopedReceiptOutcome| {
            out.push((
                format!("{prefix}.{tag}.receipt"),
                outcome.receipt.as_bytes(),
            ));
            out.push((
                format!("{prefix}.{tag}.evidence_methods"),
                outcome.evidence_methods.as_bytes(),
            ));
            out.push((format!("{prefix}.{tag}.detail"), outcome.detail.as_bytes()));
        };

    match &event.kind {
        EventKind::SolverResidual { solver, .. } => {
            out.push((format!("{prefix}.solver"), solver.as_bytes()));
        }
        EventKind::TileComplete { kernel, .. } => {
            out.push((format!("{prefix}.kernel"), kernel.as_bytes()));
        }
        EventKind::Cancellation { reason } => {
            out.push((format!("{prefix}.reason"), reason.as_bytes()));
        }
        EventKind::BudgetDelta { resource, .. } => {
            out.push((format!("{prefix}.resource"), resource.as_bytes()));
        }
        EventKind::GradientCheck { op, .. } => {
            out.push((format!("{prefix}.op"), op.as_bytes()));
        }
        EventKind::ConformanceCase {
            suite,
            case,
            detail,
            ..
        } => {
            out.push((format!("{prefix}.suite"), suite.as_bytes()));
            out.push((format!("{prefix}.case"), case.as_bytes()));
            out.push((format!("{prefix}.detail"), detail.as_bytes()));
        }
        EventKind::BenchmarkResult { kernel, metric, .. } => {
            out.push((format!("{prefix}.kernel"), kernel.as_bytes()));
            out.push((format!("{prefix}.metric"), metric.as_bytes()));
        }
        EventKind::StormAssertion { name, .. } => {
            out.push((format!("{prefix}.name"), name.as_bytes()));
        }
        EventKind::ManifestSelection {
            manifest,
            source_snapshot,
        } => {
            out.push((format!("{prefix}.manifest"), manifest.as_bytes()));
            out.push((
                format!("{prefix}.source_snapshot"),
                source_snapshot.as_bytes(),
            ));
        }
        EventKind::StratumExpansion {
            stratum, profile, ..
        } => {
            out.push((format!("{prefix}.stratum"), stratum.as_bytes()));
            out.push((format!("{prefix}.profile"), profile.as_bytes()));
        }
        EventKind::DsrRun { run, outcome } => {
            out.push((format!("{prefix}.run"), run.as_bytes()));
            push_outcome(out, "outcome", outcome);
        }
        EventKind::CampaignRun { campaign, outcome } => {
            out.push((format!("{prefix}.campaign"), campaign.as_bytes()));
            push_outcome(out, "outcome", outcome);
        }
        EventKind::SubmissionDecision { job, detail, .. } => {
            out.push((format!("{prefix}.job"), job.as_bytes()));
            out.push((format!("{prefix}.detail"), detail.as_bytes()));
        }
        EventKind::WorkIdentityBinding { job, operation, .. } => {
            out.push((format!("{prefix}.job"), job.as_bytes()));
            out.push((format!("{prefix}.operation"), operation.as_bytes()));
        }
        EventKind::LeaseCursor {
            queue,
            lease,
            holder,
            ..
        } => {
            out.push((format!("{prefix}.queue"), queue.as_bytes()));
            out.push((format!("{prefix}.lease"), lease.as_bytes()));
            out.push((format!("{prefix}.holder"), holder.as_bytes()));
        }
        EventKind::AttachDetach {
            observer, target, ..
        } => {
            out.push((format!("{prefix}.observer"), observer.as_bytes()));
            out.push((format!("{prefix}.target"), target.as_bytes()));
        }
        EventKind::JourneyPhase { journey, phase, .. } => {
            out.push((format!("{prefix}.journey"), journey.as_bytes()));
            out.push((format!("{prefix}.phase"), phase.as_bytes()));
        }
        EventKind::ScopeTileProgress { .. } => {}
        EventKind::Heartbeat { worker, .. } => {
            out.push((format!("{prefix}.worker"), worker.as_bytes()));
        }
        EventKind::ObservationGap { reason, .. } => {
            out.push((format!("{prefix}.reason"), reason.as_bytes()));
        }
        EventKind::ProcessFrame {
            process,
            payload,
            artifact,
            ..
        } => {
            out.push((format!("{prefix}.process"), process.as_str().as_bytes()));
            out.push((format!("{prefix}.payload"), payload.as_slice()));
            if let Some(ptr) = artifact {
                out.push((format!("{prefix}.artifact"), ptr.artifact().as_bytes()));
                refs.insert(ptr.artifact().to_string());
            }
        }
        EventKind::ProcessGap {
            process, artifact, ..
        } => {
            out.push((format!("{prefix}.process"), process.as_str().as_bytes()));
            if let Some(ptr) = artifact {
                out.push((format!("{prefix}.artifact"), ptr.artifact().as_bytes()));
                refs.insert(ptr.artifact().to_string());
            }
        }
        EventKind::OracleComparison {
            oracle,
            subject,
            metric,
            detail,
            ..
        } => {
            out.push((format!("{prefix}.oracle"), oracle.as_bytes()));
            out.push((format!("{prefix}.subject"), subject.as_bytes()));
            out.push((format!("{prefix}.metric"), metric.as_bytes()));
            out.push((format!("{prefix}.detail"), detail.as_bytes()));
        }
        EventKind::ToleranceDerivation {
            quantity, basis, ..
        } => {
            out.push((format!("{prefix}.quantity"), quantity.as_bytes()));
            out.push((format!("{prefix}.basis"), basis.as_bytes()));
        }
        EventKind::ClaimAdjudication { claim, outcome } => {
            out.push((format!("{prefix}.claim"), claim.as_bytes()));
            push_outcome(out, "outcome", outcome);
        }
        EventKind::CapabilityDomainDecision {
            capability,
            domain,
            detail,
            ..
        } => {
            out.push((format!("{prefix}.capability"), capability.as_bytes()));
            out.push((format!("{prefix}.domain"), domain.as_bytes()));
            out.push((format!("{prefix}.detail"), detail.as_bytes()));
        }
        EventKind::LifecycleTransition { entity, detail, .. } => {
            out.push((format!("{prefix}.entity"), entity.as_bytes()));
            out.push((format!("{prefix}.detail"), detail.as_bytes()));
        }
        EventKind::ArtifactLifecycle {
            artifact,
            actor,
            detail,
            ..
        } => {
            out.push((format!("{prefix}.artifact"), artifact.as_bytes()));
            out.push((format!("{prefix}.actor"), actor.as_bytes()));
            out.push((format!("{prefix}.detail"), detail.as_bytes()));
            if !artifact.is_empty() {
                refs.insert(artifact.clone());
            }
        }
        EventKind::VisualizationTransform {
            view,
            transform,
            source,
        } => {
            out.push((format!("{prefix}.view"), view.as_bytes()));
            out.push((format!("{prefix}.transform"), transform.as_bytes()));
            out.push((format!("{prefix}.source"), source.as_bytes()));
            if !source.is_empty() {
                refs.insert(source.clone());
            }
        }
        EventKind::DiagnosticRepair {
            subject,
            action,
            detail,
            ..
        } => {
            out.push((format!("{prefix}.subject"), subject.as_bytes()));
            out.push((format!("{prefix}.action"), action.as_bytes()));
            out.push((format!("{prefix}.detail"), detail.as_bytes()));
        }
        EventKind::ContainmentNode {
            attempt,
            role,
            node,
            parent_role,
            parent,
            dsr_run,
            campaign_run,
            shard,
            journey,
            case,
            ..
        } => {
            out.push((format!("{prefix}.attempt"), attempt.as_bytes()));
            out.push((format!("{prefix}.role"), role.as_bytes()));
            out.push((format!("{prefix}.node"), node.as_bytes()));
            out.push((format!("{prefix}.parent_role"), parent_role.as_bytes()));
            out.push((format!("{prefix}.parent"), parent.as_bytes()));
            out.push((format!("{prefix}.dsr_run"), dsr_run.as_bytes()));
            out.push((format!("{prefix}.campaign_run"), campaign_run.as_bytes()));
            out.push((format!("{prefix}.shard"), shard.as_bytes()));
            out.push((format!("{prefix}.journey"), journey.as_bytes()));
            out.push((format!("{prefix}.case"), case.as_bytes()));
        }
        EventKind::ContainmentGap {
            attempt,
            node_role,
            node,
            missing_parent_role,
            missing_parent,
        } => {
            out.push((format!("{prefix}.attempt"), attempt.as_bytes()));
            out.push((format!("{prefix}.node_role"), node_role.as_bytes()));
            out.push((format!("{prefix}.node"), node.as_bytes()));
            out.push((
                format!("{prefix}.missing_parent_role"),
                missing_parent_role.as_bytes(),
            ));
            out.push((
                format!("{prefix}.missing_parent"),
                missing_parent.as_bytes(),
            ));
        }
        EventKind::RaceRecord {
            resource, schedule, ..
        } => {
            out.push((format!("{prefix}.resource"), resource.as_bytes()));
            out.push((format!("{prefix}.schedule"), schedule.as_bytes()));
        }
        EventKind::DegradationEvent {
            resource, action, ..
        } => {
            out.push((format!("{prefix}.resource"), resource.as_bytes()));
            out.push((format!("{prefix}.action"), action.as_bytes()));
        }
        EventKind::ImportReceipt {
            format,
            artifact,
            detail,
            ..
        } => {
            out.push((format!("{prefix}.format"), format.as_bytes()));
            out.push((format!("{prefix}.artifact"), artifact.as_bytes()));
            out.push((format!("{prefix}.detail"), detail.as_bytes()));
            if !artifact.is_empty() {
                refs.insert(artifact.clone());
            }
        }
        EventKind::CertificateVerdict {
            certificate,
            detail,
            ..
        } => {
            out.push((format!("{prefix}.certificate"), certificate.as_bytes()));
            out.push((format!("{prefix}.detail"), detail.as_bytes()));
        }
        EventKind::Custom { name, json } => {
            out.push((format!("{prefix}.name"), name.as_bytes()));
            out.push((format!("{prefix}.json"), json.as_bytes()));
        }
    }
}

fn scan_payload_bytes(
    location: &str,
    bytes: &[u8],
    request: &ShareRequest,
    scan_evasion_layers: bool,
    findings: &mut Vec<ScanFinding>,
) {
    if bytes.is_empty() {
        return;
    }
    let slice = &bytes[..bytes.len().min(MAX_DECODED_LAYER_BYTES)];
    let raw_text = String::from_utf8_lossy(slice);
    let raw_hits = scan_text_layer(location, &raw_text, EncodingLayer::Raw, request, findings);

    if !scan_evasion_layers {
        return;
    }

    // Layer 1: Unicode stealth / zero-width / bidi / fullwidth / homoglyph normalization.
    if let Some(normalized) = normalize_unicode_evasion(&raw_text) {
        let mut layer_findings = Vec::new();
        let hits = scan_text_layer(
            location,
            &normalized,
            EncodingLayer::UnicodeNormalized,
            request,
            &mut layer_findings,
        );
        if hits > 0 && raw_hits == 0 {
            findings.push(ScanFinding {
                location: location.to_string(),
                kind: ScanFindingKind::EncodingBypassDetected,
                layer: EncodingLayer::UnicodeNormalized,
                rule_id: "evasion.unicode_normalization".to_string(),
                detail: "protected pattern concealed via Unicode stealth/homoglyph characters"
                    .to_string(),
            });
        }
        findings.extend(layer_findings);
    }

    // Layer 2: URL percent-encoding bypass (`%XX`).
    if let Some(decoded) = try_percent_decode(slice) {
        let text = String::from_utf8_lossy(&decoded);
        let mut layer_findings = Vec::new();
        let hits = scan_text_layer(
            location,
            &text,
            EncodingLayer::PercentDecoded,
            request,
            &mut layer_findings,
        );
        if hits > 0 && raw_hits == 0 {
            findings.push(ScanFinding {
                location: location.to_string(),
                kind: ScanFindingKind::EncodingBypassDetected,
                layer: EncodingLayer::PercentDecoded,
                rule_id: "evasion.percent_encoding".to_string(),
                detail: "protected pattern concealed via URL percent-encoding".to_string(),
            });
        }
        findings.extend(layer_findings);
    }

    // Layer 3: Base64-encoded secret/excerpt bypass (standard and URL-safe).
    for decoded in extract_base64_candidates(&raw_text) {
        let text = String::from_utf8_lossy(&decoded);
        let mut layer_findings = Vec::new();
        let hits = scan_text_layer(
            location,
            &text,
            EncodingLayer::Base64Decoded,
            request,
            &mut layer_findings,
        );
        if hits > 0 {
            findings.push(ScanFinding {
                location: location.to_string(),
                kind: ScanFindingKind::EncodingBypassDetected,
                layer: EncodingLayer::Base64Decoded,
                rule_id: "evasion.base64".to_string(),
                detail: "protected pattern concealed inside base64-encoded segment".to_string(),
            });
            findings.extend(layer_findings);
        }
    }

    // Layer 4: Hex-encoded secret/excerpt bypass.
    for decoded in extract_hex_candidates(&raw_text) {
        let text = String::from_utf8_lossy(&decoded);
        let mut layer_findings = Vec::new();
        let hits = scan_text_layer(
            location,
            &text,
            EncodingLayer::HexDecoded,
            request,
            &mut layer_findings,
        );
        if hits > 0 {
            findings.push(ScanFinding {
                location: location.to_string(),
                kind: ScanFindingKind::EncodingBypassDetected,
                layer: EncodingLayer::HexDecoded,
                rule_id: "evasion.hex".to_string(),
                detail: "protected pattern concealed inside hex-encoded segment".to_string(),
            });
            findings.extend(layer_findings);
        }
    }

    // Layer 5/6: UTF-16LE / UTF-16BE NUL-interleaved ASCII bypass.
    if let Some(decoded) = try_decode_utf16_ascii(slice, true) {
        let mut layer_findings = Vec::new();
        let hits = scan_text_layer(
            location,
            &decoded,
            EncodingLayer::Utf16LeDecoded,
            request,
            &mut layer_findings,
        );
        if hits > 0 {
            findings.push(ScanFinding {
                location: location.to_string(),
                kind: ScanFindingKind::EncodingBypassDetected,
                layer: EncodingLayer::Utf16LeDecoded,
                rule_id: "evasion.utf16le".to_string(),
                detail: "protected pattern concealed in UTF-16LE bytes".to_string(),
            });
            findings.extend(layer_findings);
        }
    }
    if let Some(decoded) = try_decode_utf16_ascii(slice, false) {
        let mut layer_findings = Vec::new();
        let hits = scan_text_layer(
            location,
            &decoded,
            EncodingLayer::Utf16BeDecoded,
            request,
            &mut layer_findings,
        );
        if hits > 0 {
            findings.push(ScanFinding {
                location: location.to_string(),
                kind: ScanFindingKind::EncodingBypassDetected,
                layer: EncodingLayer::Utf16BeDecoded,
                rule_id: "evasion.utf16be".to_string(),
                detail: "protected pattern concealed in UTF-16BE bytes".to_string(),
            });
            findings.extend(layer_findings);
        }
    }
}

fn scan_text_layer(
    location: &str,
    text: &str,
    layer: EncodingLayer,
    request: &ShareRequest,
    findings: &mut Vec<ScanFinding>,
) -> usize {
    let before = findings.len();
    let lower = text.to_ascii_lowercase();

    // 1. Credentials (NEVER allowed in ANY audience, even local privileged!).
    if has_pem_private_key(text) {
        findings.push(ScanFinding {
            location: location.to_string(),
            kind: ScanFindingKind::CredentialMaterial,
            layer,
            rule_id: "cred.pem_private_key".to_string(),
            detail: "PEM private key material detected (redacted)".to_string(),
        });
    }
    if has_aws_access_key(text) {
        findings.push(ScanFinding {
            location: location.to_string(),
            kind: ScanFindingKind::CredentialMaterial,
            layer,
            rule_id: "cred.aws_access_key".to_string(),
            detail: "AWS-style access key identifier detected (redacted)".to_string(),
        });
    }
    if has_github_token(text) {
        findings.push(ScanFinding {
            location: location.to_string(),
            kind: ScanFindingKind::CredentialMaterial,
            layer,
            rule_id: "cred.github_token".to_string(),
            detail: "GitHub personal/app token detected (redacted)".to_string(),
        });
    }
    if has_api_or_bearer_token(text, &lower) {
        findings.push(ScanFinding {
            location: location.to_string(),
            kind: ScanFindingKind::CredentialMaterial,
            layer,
            rule_id: "cred.api_or_bearer_token".to_string(),
            detail: "API secret or Bearer authorization token detected (redacted)".to_string(),
        });
    }
    if has_credential_assignment(&lower) {
        findings.push(ScanFinding {
            location: location.to_string(),
            kind: ScanFindingKind::CredentialMaterial,
            layer,
            rule_id: "cred.kv_assignment".to_string(),
            detail: "inline password/secret/token assignment detected (redacted)".to_string(),
        });
    }
    if has_url_userinfo_credential(text) {
        findings.push(ScanFinding {
            location: location.to_string(),
            kind: ScanFindingKind::CredentialMaterial,
            layer,
            rule_id: "cred.url_userinfo".to_string(),
            detail: "URL embedded user:password credential detected (redacted)".to_string(),
        });
    }

    // 2. Personal data (PII) — refused unless privileged local replay explicitly permits PII.
    let pii_permitted = matches!(request.audience, ShareAudience::Local)
        && request.privileged
        && request.allow_personal_data;
    if !pii_permitted {
        if has_email_address(text) {
            findings.push(ScanFinding {
                location: location.to_string(),
                kind: ScanFindingKind::PersonalData,
                layer,
                rule_id: "pii.email".to_string(),
                detail: "personal email address detected without local PII privilege (redacted)"
                    .to_string(),
            });
        }
        if has_ssn_pattern(text) {
            findings.push(ScanFinding {
                location: location.to_string(),
                kind: ScanFindingKind::PersonalData,
                layer,
                rule_id: "pii.ssn".to_string(),
                detail: "SSN-shaped personal identifier detected (redacted)".to_string(),
            });
        }
    }

    // 3. Protected standards excerpts (never allowed in Public; allowed in Local
    //    or Organization only when explicitly entitled).
    if has_protected_standard_excerpt(text, &lower) {
        let standard_permitted = matches!(request.audience, ShareAudience::Local)
            || (matches!(request.audience, ShareAudience::Organization)
                && !request.licensed_realms.is_empty());
        if !standard_permitted {
            findings.push(ScanFinding {
                location: location.to_string(),
                kind: ScanFindingKind::ProtectedStandardExcerpt,
                layer,
                rule_id: "license.protected_standard_excerpt".to_string(),
                detail:
                    "protected/copyrighted standard excerpt detected without redistribution license"
                        .to_string(),
            });
        }
    }

    findings.len() - before
}

fn has_pem_private_key(text: &str) -> bool {
    let upper = text.to_ascii_uppercase();
    upper.contains("BEGIN PRIVATE KEY")
        || upper.contains("BEGIN RSA PRIVATE KEY")
        || upper.contains("BEGIN EC PRIVATE KEY")
        || upper.contains("BEGIN OPENSSH PRIVATE KEY")
        || upper.contains("BEGIN PGP PRIVATE KEY")
}

fn has_aws_access_key(text: &str) -> bool {
    let bytes = text.as_bytes();
    if bytes.len() < 20 {
        return false;
    }
    for i in 0..=bytes.len() - 20 {
        let prefix = &bytes[i..i + 4];
        if (prefix == b"AKIA" || prefix == b"ASIA")
            && (i == 0 || !bytes[i - 1].is_ascii_alphanumeric())
            && bytes[i + 4..i + 20]
                .iter()
                .all(|b| b.is_ascii_uppercase() || b.is_ascii_digit())
            && (i + 20 == bytes.len() || !bytes[i + 20].is_ascii_alphanumeric())
        {
            return true;
        }
    }
    false
}

fn has_github_token(text: &str) -> bool {
    for prefix in ["ghp_", "gho_", "ghs_", "ghr_", "github_pat_"] {
        let mut search = text;
        while let Some(pos) = search.find(prefix) {
            let after = &search[pos + prefix.len()..];
            let token_len = after
                .bytes()
                .take_while(|b| b.is_ascii_alphanumeric() || *b == b'_')
                .count();
            if token_len >= 12 {
                return true;
            }
            search = &search[pos + prefix.len()..];
        }
    }
    false
}

fn has_api_or_bearer_token(text: &str, lower: &str) -> bool {
    for prefix in [
        "sk_live_", "sk_test_", "xoxb-", "xoxp-", "sk-proj-", "sk-ant-",
    ] {
        let mut search = text;
        while let Some(pos) = search.find(prefix) {
            let after = &search[pos + prefix.len()..];
            let token_len = after
                .bytes()
                .take_while(|b| b.is_ascii_alphanumeric() || b"-_".contains(b))
                .count();
            if token_len >= 10 {
                return true;
            }
            search = &search[pos + prefix.len()..];
        }
    }
    let mut search = lower;
    while let Some(pos) = search.find("bearer ") {
        let after = search[pos + 7..].trim_start();
        let token_len = after
            .bytes()
            .take_while(|b| b.is_ascii_alphanumeric() || b"-._~+/=".contains(b))
            .count();
        if token_len >= 10 {
            let token = &after[..token_len];
            if !token.starts_with("[redacted") {
                return true;
            }
        }
        search = &search[pos + 7..];
    }
    false
}

fn has_credential_assignment(lower: &str) -> bool {
    const KEYS: &[&str] = &[
        "password",
        "passwd",
        "api_key",
        "apikey",
        "secret_key",
        "access_token",
        "private_key",
        "client_secret",
        "auth_token",
    ];
    let bytes = lower.as_bytes();
    for key in KEYS {
        let mut offset = 0usize;
        while let Some(rel) = lower[offset..].find(key) {
            let start = offset + rel;
            let boundary_ok = start == 0
                || !(bytes[start - 1].is_ascii_alphanumeric() || bytes[start - 1] == b'_');
            let mut cursor = start + key.len();
            if boundary_ok {
                // Allow optional quotes/whitespace before `=` or `:`.
                while cursor < bytes.len() && matches!(bytes[cursor], b' ' | b'\t' | b'"' | b'\'') {
                    cursor += 1;
                }
                if cursor < bytes.len() && matches!(bytes[cursor], b'=' | b':') {
                    cursor += 1;
                    while cursor < bytes.len()
                        && matches!(bytes[cursor], b' ' | b'\t' | b'"' | b'\'')
                    {
                        cursor += 1;
                    }
                    let val = &lower[cursor..];
                    let val_len = val
                        .bytes()
                        .take_while(|b| {
                            !matches!(
                                b,
                                b' ' | b'\t' | b'\n' | b'\r' | b'"' | b'\'' | b',' | b'}' | b';'
                            )
                        })
                        .count();
                    let val_slice = &val[..val_len];
                    if val_len >= 6
                        && !val_slice.starts_with("[redacted")
                        && !val_slice.starts_with("<redacted")
                        && val_slice != "null"
                        && val_slice != "none"
                    {
                        return true;
                    }
                }
            }
            offset = start + key.len();
        }
    }
    false
}

fn has_url_userinfo_credential(text: &str) -> bool {
    let mut search = text;
    while let Some(pos) = search.find("://") {
        let after = &search[pos + 3..];
        let auth_end = after
            .find(['/', '?', '#', ' ', '\t', '\n', '\r', '"', '\''])
            .unwrap_or(after.len());
        let authority = &after[..auth_end];
        if let Some(at) = authority.find('@') {
            let userinfo = &authority[..at];
            if let Some(colon) = userinfo.find(':') {
                let user = &userinfo[..colon];
                let pass = &userinfo[colon + 1..];
                if !user.is_empty() && pass.len() >= 4 {
                    return true;
                }
            }
        }
        search = &search[pos + 3..];
    }
    false
}

fn has_email_address(text: &str) -> bool {
    let bytes = text.as_bytes();
    for (i, &b) in bytes.iter().enumerate() {
        if b != b'@' || i == 0 || i + 3 >= bytes.len() {
            continue;
        }
        let mut l = i;
        while l > 0 && (bytes[l - 1].is_ascii_alphanumeric() || b"._%+-".contains(&bytes[l - 1])) {
            l -= 1;
        }
        let mut r = i + 1;
        while r < bytes.len() && (bytes[r].is_ascii_alphanumeric() || b".-".contains(&bytes[r])) {
            r += 1;
        }
        let local = &text[l..i];
        let domain = &text[i + 1..r];
        if local.len() >= 2
            && domain.len() >= 4
            && let Some(dot) = domain.rfind('.')
        {
            let tld = &domain[dot + 1..];
            if dot >= 1
                && (2..=12).contains(&tld.len())
                && tld.bytes().all(|c| c.is_ascii_alphabetic())
            {
                return true;
            }
        }
    }
    false
}

fn has_ssn_pattern(text: &str) -> bool {
    let bytes = text.as_bytes();
    if bytes.len() < 11 {
        return false;
    }
    for i in 0..=bytes.len() - 11 {
        let before_ok = i == 0 || !bytes[i - 1].is_ascii_digit();
        let after_ok = i + 11 == bytes.len() || !bytes[i + 11].is_ascii_digit();
        if before_ok
            && after_ok
            && bytes[i..i + 3].iter().all(u8::is_ascii_digit)
            && bytes[i + 3] == b'-'
            && bytes[i + 4..i + 6].iter().all(u8::is_ascii_digit)
            && bytes[i + 6] == b'-'
            && bytes[i + 7..i + 11].iter().all(u8::is_ascii_digit)
        {
            // Exclude all-zero groups (000-xx-xxxx, xxx-00-xxxx, xxx-xx-0000).
            if &bytes[i..i + 3] != b"000"
                && &bytes[i + 4..i + 6] != b"00"
                && &bytes[i + 7..i + 11] != b"0000"
            {
                return true;
            }
        }
    }
    false
}

fn has_protected_standard_excerpt(text: &str, lower: &str) -> bool {
    if lower.contains("protected standard")
        || lower.contains("licensed standard excerpt")
        || lower.contains("verbatim standard excerpt")
    {
        return true;
    }
    let has_std_id = lower.contains("iso/iec ")
        || lower.contains("asme bpvc")
        || lower.contains("ieee std ")
        || lower.contains("astm ")
        || lower.contains("din en ")
        || text.contains("ISO ");
    let has_copyright_or_clause = lower.contains("copyright")
        || lower.contains("all rights reserved")
        || lower.contains("reproduced by permission")
        || lower.contains("excerpt")
        || lower.contains("clause ")
        || lower.contains("section ");
    has_std_id && has_copyright_or_clause
}

fn normalize_unicode_evasion(text: &str) -> Option<String> {
    let mut changed = false;
    let mut out = String::with_capacity(text.len());
    for ch in text.chars() {
        // Strip stealth zero-width, BOM, soft hyphen, and bidi control characters.
        if matches!(
            ch,
            '\u{00AD}'
                | '\u{034F}'
                | '\u{200B}'..='\u{200F}'
                | '\u{202A}'..='\u{202E}'
                | '\u{2060}'..='\u{2069}'
                | '\u{FEFF}'
        ) {
            changed = true;
            continue;
        }
        // Fold fullwidth ASCII forms (`U+FF01..=U+FF5E`) -> ASCII.
        if ('\u{FF01}'..='\u{FF5E}').contains(&ch) {
            let ascii = (ch as u32 - 0xFF01 + 0x21) as u8 as char;
            out.push(ascii);
            changed = true;
            continue;
        }
        if ch == '\u{3000}' || ch == '\u{00A0}' {
            out.push(' ');
            changed = true;
            continue;
        }
        // Fold common Cyrillic/Greek Latin confusables used to spoof keywords.
        let folded = match ch {
            '\u{0410}' | '\u{0391}' => Some('A'),
            '\u{0430}' => Some('a'),
            '\u{0412}' | '\u{0392}' => Some('B'),
            '\u{0421}' => Some('C'),
            '\u{0441}' => Some('c'),
            '\u{0415}' | '\u{0395}' => Some('E'),
            '\u{0435}' => Some('e'),
            '\u{041D}' | '\u{0397}' => Some('H'),
            '\u{0406}' | '\u{0399}' => Some('I'),
            '\u{0456}' => Some('i'),
            '\u{041A}' | '\u{039A}' => Some('K'),
            '\u{041C}' | '\u{039C}' => Some('M'),
            '\u{041E}' | '\u{039F}' => Some('O'),
            '\u{043E}' | '\u{03BF}' => Some('o'),
            '\u{0420}' | '\u{03A1}' => Some('P'),
            '\u{0440}' => Some('p'),
            '\u{0422}' | '\u{03A4}' => Some('T'),
            '\u{0425}' | '\u{03A7}' => Some('X'),
            '\u{0445}' => Some('x'),
            _ => None,
        };
        if let Some(ascii) = folded {
            out.push(ascii);
            changed = true;
        } else {
            out.push(ch);
        }
    }
    if changed { Some(out) } else { None }
}

fn hex_val(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

fn try_percent_decode(bytes: &[u8]) -> Option<Vec<u8>> {
    if !bytes.contains(&b'%') {
        return None;
    }
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0usize;
    let mut changed = false;
    while i < bytes.len() {
        if bytes[i] == b'%'
            && i + 2 < bytes.len()
            && let (Some(hi), Some(lo)) = (hex_val(bytes[i + 1]), hex_val(bytes[i + 2]))
        {
            out.push((hi << 4) | lo);
            i += 3;
            changed = true;
            continue;
        }
        out.push(bytes[i]);
        i += 1;
    }
    if changed { Some(out) } else { None }
}

fn b64_val(b: u8) -> Option<u8> {
    match b {
        b'A'..=b'Z' => Some(b - b'A'),
        b'a'..=b'z' => Some(b - b'a' + 26),
        b'0'..=b'9' => Some(b - b'0' + 52),
        b'+' | b'-' => Some(62),
        b'/' | b'_' => Some(63),
        _ => None,
    }
}

fn decode_base64_run(run: &[u8]) -> Option<Vec<u8>> {
    let trimmed = match run.iter().rposition(|&b| b != b'=') {
        Some(end) => &run[..=end],
        None => return None,
    };
    if trimmed.len() < 16 || trimmed.len() % 4 == 1 {
        return None;
    }
    let mut out = Vec::with_capacity((trimmed.len() * 3) / 4);
    let mut chunks = trimmed.chunks_exact(4);
    for chunk in &mut chunks {
        let a = b64_val(chunk[0])?;
        let b = b64_val(chunk[1])?;
        let c = b64_val(chunk[2])?;
        let d = b64_val(chunk[3])?;
        out.push((a << 2) | (b >> 4));
        out.push((b << 4) | (c >> 2));
        out.push((c << 6) | d);
    }
    let rem = chunks.remainder();
    if rem.len() == 2 {
        let a = b64_val(rem[0])?;
        let b = b64_val(rem[1])?;
        out.push((a << 2) | (b >> 4));
    } else if rem.len() == 3 {
        let a = b64_val(rem[0])?;
        let b = b64_val(rem[1])?;
        let c = b64_val(rem[2])?;
        out.push((a << 2) | (b >> 4));
        out.push((b << 4) | (c >> 2));
    }
    // Keep only printable/text-like decodings to avoid random binary false positives.
    let printable = out
        .iter()
        .filter(|&&b| (0x20..=0x7e).contains(&b) || matches!(b, b'\n' | b'\r' | b'\t'))
        .count();
    if out.len() >= 10 && printable * 10 >= out.len() * 8 {
        Some(out)
    } else {
        None
    }
}

fn extract_base64_candidates(text: &str) -> Vec<Vec<u8>> {
    let mut out = Vec::new();
    let bytes = text.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() && out.len() < 32 {
        if bytes[i].is_ascii_alphanumeric() || matches!(bytes[i], b'+' | b'/' | b'-' | b'_') {
            let start = i;
            while i < bytes.len()
                && (bytes[i].is_ascii_alphanumeric()
                    || matches!(bytes[i], b'+' | b'/' | b'-' | b'_' | b'='))
            {
                i += 1;
            }
            let run = &bytes[start..i];
            if run.len() >= 16 && run.len() <= 8192 {
                if let Some(decoded) = decode_base64_run(run) {
                    out.push(decoded);
                }
            }
        } else {
            i += 1;
        }
    }
    out
}

fn extract_hex_candidates(text: &str) -> Vec<Vec<u8>> {
    let mut out = Vec::new();
    let bytes = text.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() && out.len() < 32 {
        if bytes[i].is_ascii_hexdigit() {
            let start = i;
            while i < bytes.len() && bytes[i].is_ascii_hexdigit() {
                i += 1;
            }
            let run = &bytes[start..i];
            if run.len() >= 24 && run.len() <= 8192 && run.len().is_multiple_of(2) {
                let mut decoded = Vec::with_capacity(run.len() / 2);
                let mut ok = true;
                for pair in run.chunks_exact(2) {
                    if let (Some(hi), Some(lo)) = (hex_val(pair[0]), hex_val(pair[1])) {
                        decoded.push((hi << 4) | lo);
                    } else {
                        ok = false;
                        break;
                    }
                }
                if ok {
                    let printable = decoded
                        .iter()
                        .filter(|&&b| {
                            (0x20..=0x7e).contains(&b) || matches!(b, b'\n' | b'\r' | b'\t')
                        })
                        .count();
                    if printable * 10 >= decoded.len() * 8 {
                        out.push(decoded);
                    }
                }
            }
        } else {
            i += 1;
        }
    }
    out
}

fn try_decode_utf16_ascii(bytes: &[u8], little_endian: bool) -> Option<String> {
    if bytes.len() < 12 || !bytes.contains(&0) {
        return None;
    }
    let slice = if bytes.len() >= 2
        && ((little_endian && bytes[0] == 0xFF && bytes[1] == 0xFE)
            || (!little_endian && bytes[0] == 0xFE && bytes[1] == 0xFF))
    {
        &bytes[2..]
    } else {
        bytes
    };
    let mut best = String::new();
    let mut current = String::new();
    for pair in slice.chunks_exact(2) {
        let (ascii, nul) = if little_endian {
            (pair[0], pair[1])
        } else {
            (pair[1], pair[0])
        };
        if nul == 0 && ((0x20..=0x7e).contains(&ascii) || matches!(ascii, b'\n' | b'\r' | b'\t')) {
            current.push(ascii as char);
        } else {
            if current.len() > best.len() {
                best = core::mem::take(&mut current);
            } else {
                current.clear();
            }
        }
    }
    if current.len() > best.len() {
        best = current;
    }
    if best.len() >= 10 { Some(best) } else { None }
}

#[allow(clippy::too_many_arguments)]
fn compute_publication_receipt_hash(
    policy_version: u32,
    audience: ShareAudience,
    decision: PublicationScanDecision,
    events_scanned: usize,
    artifacts_scanned: usize,
    bytes_scanned: usize,
    findings: &[ScanFinding],
    truncated_findings: usize,
    manifest: &ShareManifest,
    completeness: EvidenceCompleteness,
    integrity: EvidenceIntegrity,
    support: OperationalSupport,
    promotion: PromotionEffect,
) -> Result<String, IdentityBuildError> {
    let mut b = BoundedIdentityBuilder::new(
        "org.frankensim.fs-obs.privacy.publication-receipt.v1",
        MAX_RECEIPT_IDENTITY_BYTES,
    )?;
    b = b
        .u64("policy_version", u64::from(policy_version))?
        .str("audience", audience.name())?
        .str("decision", decision.name())?
        .u64("events_scanned", events_scanned as u64)?
        .u64("artifacts_scanned", artifacts_scanned as u64)?
        .u64("bytes_scanned", bytes_scanned as u64)?
        .u64("truncated_findings", truncated_findings as u64)?
        .str("completeness", completeness.name())?
        .str("integrity", integrity.name())?
        .str("support", support.name())?
        .str("promotion", promotion.name())?
        .u64("finding_count", findings.len() as u64)?;
    for f in findings {
        b = b
            .str("finding.location", &f.location)?
            .str("finding.kind", f.kind.name())?
            .str("finding.layer", f.layer.name())?
            .str("finding.rule_id", &f.rule_id)?
            .str("finding.detail", &f.detail)?;
    }
    b = b.u64("entry_count", manifest.entries.len() as u64)?;
    for e in &manifest.entries {
        b = b
            .str("entry.path", &e.path)?
            .str("entry.sensitivity", e.sensitivity.name())?
            .flag("entry.required_for_replay", e.required_for_replay)?;
        match &e.disclosure {
            Disclosure::Plain(raw) => {
                b = b
                    .str("entry.disclosure", "plain")?
                    .bytes("entry.plain", raw)?;
            }
            Disclosure::Redacted {
                marker,
                correlation,
                reason,
            } => {
                b = b
                    .str("entry.disclosure", "redacted")?
                    .str("entry.marker", marker)?
                    .str("entry.reason", reason.name())?;
                match correlation {
                    None => b = b.str("entry.corr", "none")?,
                    Some(CorrelationDisclosure::UnsaltedFnv1a64(h)) => {
                        b = b
                            .str("entry.corr", "unsalted_fnv1a64")?
                            .str("entry.corr_val", h)?;
                    }
                    Some(CorrelationDisclosure::ExternalSalted { salt_id, token }) => {
                        b = b
                            .str("entry.corr", "external_salted")?
                            .str("entry.corr_id", salt_id)?
                            .str("entry.corr_val", token)?;
                    }
                    Some(CorrelationDisclosure::ExternalKeyed { key_id, token }) => {
                        b = b
                            .str("entry.corr", "external_keyed")?
                            .str("entry.corr_id", key_id)?
                            .str("entry.corr_val", token)?;
                    }
                }
            }
            Disclosure::Omitted { reason } => {
                b = b
                    .str("entry.disclosure", "omitted")?
                    .str("entry.reason", reason.name())?;
            }
        }
        match &e.retention {
            RetentionDisposition::Ephemeral => b = b.str("entry.retention", "ephemeral")?,
            RetentionDisposition::Until(ts) => {
                b = b.str("entry.retention", "until")?.u64("entry.until", *ts)?;
            }
            RetentionDisposition::Permanent => b = b.str("entry.retention", "permanent")?,
            RetentionDisposition::LegalHold(h) => {
                b = b
                    .str("entry.retention", "legal_hold")?
                    .str("entry.hold_id", h)?;
            }
            RetentionDisposition::Expired => b = b.str("entry.retention", "expired")?,
            RetentionDisposition::ExpiredUnderLegalHold { hold_id } => {
                b = b
                    .str("entry.retention", "expired_under_legal_hold")?
                    .str("entry.hold_id", hold_id)?;
            }
        }
    }
    Ok(b.finish().hex())
}

/// Wire-decoding error for canonical JSONL and pretty privacy projections.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WireCodecError {
    /// Field or line context where parsing failed.
    pub context: String,
    /// Actionable failure reason.
    pub detail: String,
}

impl WireCodecError {
    fn new(context: impl Into<String>, detail: impl Into<String>) -> Self {
        Self {
            context: context.into(),
            detail: detail.into(),
        }
    }
}

impl fmt::Display for WireCodecError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "privacy wire error at {}: {}", self.context, self.detail)
    }
}

impl core::error::Error for WireCodecError {}

fn push_json_escaped(out: &mut String, s: &str) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

fn encode_hex_lower(bytes: &[u8]) -> String {
    let mut s = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        let _ = write!(s, "{b:02x}");
    }
    s
}

fn decode_hex_strict(hex: &str) -> Result<Vec<u8>, WireCodecError> {
    if !hex.len().is_multiple_of(2) {
        return Err(WireCodecError::new("hex", "odd hex length"));
    }
    let bytes = hex.as_bytes();
    let mut out = Vec::with_capacity(bytes.len() / 2);
    for pair in bytes.chunks_exact(2) {
        let hi = hex_val(pair[0]).ok_or_else(|| WireCodecError::new("hex", "invalid hex digit"))?;
        let lo = hex_val(pair[1]).ok_or_else(|| WireCodecError::new("hex", "invalid hex digit"))?;
        out.push((hi << 4) | lo);
    }
    Ok(out)
}

fn format_retention_tag(r: &RetentionDisposition) -> String {
    match r {
        RetentionDisposition::Ephemeral => "ephemeral".to_string(),
        RetentionDisposition::Until(ts) => format!("until:{ts}"),
        RetentionDisposition::Permanent => "permanent".to_string(),
        RetentionDisposition::LegalHold(id) => format!("legal_hold:{id}"),
        RetentionDisposition::Expired => "expired".to_string(),
        RetentionDisposition::ExpiredUnderLegalHold { hold_id } => {
            format!("expired_under_legal_hold:{hold_id}")
        }
    }
}

fn parse_retention_tag(raw: &str) -> Result<RetentionDisposition, WireCodecError> {
    if raw == "ephemeral" {
        return Ok(RetentionDisposition::Ephemeral);
    }
    if raw == "permanent" {
        return Ok(RetentionDisposition::Permanent);
    }
    if raw == "expired" {
        return Ok(RetentionDisposition::Expired);
    }
    if let Some(rest) = raw.strip_prefix("until:") {
        let ts = rest
            .parse::<u64>()
            .map_err(|_| WireCodecError::new("retention", "invalid until timestamp"))?;
        return Ok(RetentionDisposition::Until(ts));
    }
    if let Some(id) = raw.strip_prefix("legal_hold:") {
        if !valid_token(id, 256) {
            return Err(WireCodecError::new("retention", "invalid legal_hold id"));
        }
        return Ok(RetentionDisposition::LegalHold(id.to_string()));
    }
    if let Some(id) = raw.strip_prefix("expired_under_legal_hold:") {
        if !valid_token(id, 256) {
            return Err(WireCodecError::new(
                "retention",
                "invalid expired_under_legal_hold id",
            ));
        }
        return Ok(RetentionDisposition::ExpiredUnderLegalHold {
            hold_id: id.to_string(),
        });
    }
    Err(WireCodecError::new(
        "retention",
        format!("unknown retention tag {raw:?}"),
    ))
}

fn parse_sensitivity(raw: &str) -> Result<Sensitivity, WireCodecError> {
    match raw {
        "public" => Ok(Sensitivity::Public),
        "internal" => Ok(Sensitivity::Internal),
        "personal_data" => Ok(Sensitivity::PersonalData),
        "secret" => Ok(Sensitivity::Secret),
        "credential" => Ok(Sensitivity::Credential),
        _ => Err(WireCodecError::new(
            "sensitivity",
            format!("unknown sensitivity {raw:?}"),
        )),
    }
}

fn parse_completeness(raw: &str) -> Result<EvidenceCompleteness, WireCodecError> {
    match raw {
        "complete" => Ok(EvidenceCompleteness::Complete),
        "incomplete" => Ok(EvidenceCompleteness::Incomplete),
        "not_applicable" => Ok(EvidenceCompleteness::NotApplicable),
        _ => Err(WireCodecError::new(
            "completeness",
            format!("unknown completeness {raw:?}"),
        )),
    }
}

fn parse_integrity(raw: &str) -> Result<EvidenceIntegrity, WireCodecError> {
    match raw {
        "intact" => Ok(EvidenceIntegrity::Intact),
        "compromised" => Ok(EvidenceIntegrity::Compromised),
        "unchecked" => Ok(EvidenceIntegrity::Unchecked),
        "not_applicable" => Ok(EvidenceIntegrity::NotApplicable),
        _ => Err(WireCodecError::new(
            "integrity",
            format!("unknown integrity {raw:?}"),
        )),
    }
}

fn parse_support(raw: &str) -> Result<OperationalSupport, WireCodecError> {
    match raw {
        "supported" => Ok(OperationalSupport::Supported),
        "degraded" => Ok(OperationalSupport::Degraded),
        "unsupported" => Ok(OperationalSupport::Unsupported),
        "not_applicable" => Ok(OperationalSupport::NotApplicable),
        _ => Err(WireCodecError::new(
            "support",
            format!("unknown support {raw:?}"),
        )),
    }
}

fn parse_promotion(raw: &str) -> Result<PromotionEffect, WireCodecError> {
    match raw {
        "promoted" => Ok(PromotionEffect::Promoted),
        "demoted" => Ok(PromotionEffect::Demoted),
        "unchanged" => Ok(PromotionEffect::Unchanged),
        "not_applicable" => Ok(PromotionEffect::NotApplicable),
        _ => Err(WireCodecError::new(
            "promotion",
            format!("unknown promotion {raw:?}"),
        )),
    }
}

/// Semantic summary shared between JSONL and human-readable pretty projections
/// for [`PublicationScanReceipt`] parity verification.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParsedPublicationReceiptSummary {
    /// Policy version.
    pub policy_version: u32,
    /// Destination audience.
    pub audience: ShareAudience,
    /// Fail-closed publication decision.
    pub decision: PublicationScanDecision,
    /// Events scanned.
    pub events_scanned: usize,
    /// Artifacts scanned.
    pub artifacts_scanned: usize,
    /// Bytes scanned.
    pub bytes_scanned: usize,
    /// Truncated finding count.
    pub truncated_findings: usize,
    /// Evidence completeness.
    pub completeness: EvidenceCompleteness,
    /// Evidence integrity.
    pub integrity: EvidenceIntegrity,
    /// Operational support.
    pub support: OperationalSupport,
    /// Promotion effect.
    pub promotion: PromotionEffect,
    /// Canonical receipt hash.
    pub receipt_hash: String,
    /// Redacted findings in canonical order.
    pub findings: Vec<ScanFinding>,
    /// Share manifest entries in canonical order.
    pub entries: Vec<ShareEntry>,
}

impl ShareManifest {
    /// Serialize this manifest to one canonical single-line JSON record.
    #[must_use]
    pub fn to_jsonl(&self) -> String {
        let mut out = String::with_capacity(256 + self.entries.len() * 128);
        let _ = write!(
            out,
            "{{\"policy_version\":{},\"audience\":",
            self.policy_version
        );
        push_json_escaped(&mut out, self.audience.name());
        out.push_str(",\"completeness\":");
        push_json_escaped(&mut out, self.completeness.name());
        out.push_str(",\"integrity\":");
        push_json_escaped(&mut out, self.integrity.name());
        out.push_str(",\"support\":");
        push_json_escaped(&mut out, self.support.name());
        out.push_str(",\"promotion\":");
        push_json_escaped(&mut out, self.promotion.name());
        out.push_str(",\"entries\":[");
        for (i, e) in self.entries.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            push_share_entry_json(&mut out, e);
        }
        out.push_str("]}");
        out
    }

    /// Render this manifest as a deterministic, accessible plain-text summary.
    #[must_use]
    pub fn render_pretty(&self) -> String {
        let mut out = String::new();
        let _ = writeln!(out, "SHARE_MANIFEST v{}", self.policy_version);
        let _ = writeln!(out, "audience={}", self.audience.name());
        let _ = writeln!(out, "completeness={}", self.completeness.name());
        let _ = writeln!(out, "integrity={}", self.integrity.name());
        let _ = writeln!(out, "support={}", self.support.name());
        let _ = writeln!(out, "promotion={}", self.promotion.name());
        let _ = writeln!(out, "entries={}", self.entries.len());
        for e in &self.entries {
            push_share_entry_pretty(&mut out, e);
        }
        out
    }
}

impl PublicationScanReceipt {
    /// Serialize this receipt to one canonical single-line JSON record.
    #[must_use]
    pub fn to_jsonl(&self) -> String {
        let mut out = String::with_capacity(512 + self.findings.len() * 128);
        let _ = write!(
            out,
            "{{\"policy_version\":{},\"audience\":",
            self.policy_version
        );
        push_json_escaped(&mut out, self.audience.name());
        out.push_str(",\"decision\":");
        push_json_escaped(&mut out, self.decision.name());
        let _ = write!(
            out,
            ",\"events_scanned\":{},\"artifacts_scanned\":{},\"bytes_scanned\":{},\"truncated_findings\":{}",
            self.events_scanned,
            self.artifacts_scanned,
            self.bytes_scanned,
            self.truncated_findings
        );
        out.push_str(",\"completeness\":");
        push_json_escaped(&mut out, self.completeness.name());
        out.push_str(",\"integrity\":");
        push_json_escaped(&mut out, self.integrity.name());
        out.push_str(",\"support\":");
        push_json_escaped(&mut out, self.support.name());
        out.push_str(",\"promotion\":");
        push_json_escaped(&mut out, self.promotion.name());
        out.push_str(",\"receipt_hash\":");
        push_json_escaped(&mut out, &self.receipt_hash);
        out.push_str(",\"findings\":[");
        for (i, f) in self.findings.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            out.push_str("{\"location\":");
            push_json_escaped(&mut out, &f.location);
            out.push_str(",\"kind\":");
            push_json_escaped(&mut out, f.kind.name());
            out.push_str(",\"layer\":");
            push_json_escaped(&mut out, f.layer.name());
            out.push_str(",\"rule_id\":");
            push_json_escaped(&mut out, &f.rule_id);
            out.push_str(",\"detail\":");
            push_json_escaped(&mut out, &f.detail);
            out.push('}');
        }
        out.push_str("],\"entries\":[");
        for (i, e) in self.manifest.entries.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            push_share_entry_json(&mut out, e);
        }
        out.push_str("]}");
        out
    }

    /// Render this receipt as a deterministic, accessible plain-text summary
    /// carrying the exact same semantic fields as [`PublicationScanReceipt::to_jsonl`].
    #[must_use]
    pub fn render_pretty(&self) -> String {
        let mut out = String::new();
        let _ = writeln!(out, "PUBLICATION_SCAN_RECEIPT v{}", self.policy_version);
        let _ = writeln!(out, "audience={}", self.audience.name());
        let _ = writeln!(out, "decision={}", self.decision.name());
        let _ = writeln!(out, "events_scanned={}", self.events_scanned);
        let _ = writeln!(out, "artifacts_scanned={}", self.artifacts_scanned);
        let _ = writeln!(out, "bytes_scanned={}", self.bytes_scanned);
        let _ = writeln!(out, "truncated_findings={}", self.truncated_findings);
        let _ = writeln!(out, "completeness={}", self.completeness.name());
        let _ = writeln!(out, "integrity={}", self.integrity.name());
        let _ = writeln!(out, "support={}", self.support.name());
        let _ = writeln!(out, "promotion={}", self.promotion.name());
        let _ = writeln!(out, "receipt_hash={}", self.receipt_hash);
        let _ = writeln!(out, "findings={}", self.findings.len());
        for f in &self.findings {
            let _ = writeln!(
                out,
                "finding|{}|{}|{}|{}|{}",
                escape_pipe_field(&f.location),
                f.kind.name(),
                f.layer.name(),
                escape_pipe_field(&f.rule_id),
                escape_pipe_field(&f.detail),
            );
        }
        let _ = writeln!(out, "entries={}", self.manifest.entries.len());
        for e in &self.manifest.entries {
            push_share_entry_pretty(&mut out, e);
        }
        out
    }

    /// Extract canonical semantic summary for parity checks.
    #[must_use]
    pub fn summary(&self) -> ParsedPublicationReceiptSummary {
        ParsedPublicationReceiptSummary {
            policy_version: self.policy_version,
            audience: self.audience,
            decision: self.decision,
            events_scanned: self.events_scanned,
            artifacts_scanned: self.artifacts_scanned,
            bytes_scanned: self.bytes_scanned,
            truncated_findings: self.truncated_findings,
            completeness: self.completeness,
            integrity: self.integrity,
            support: self.support,
            promotion: self.promotion,
            receipt_hash: self.receipt_hash.clone(),
            findings: self.findings.clone(),
            entries: self.manifest.entries.clone(),
        }
    }
}

fn escape_pipe_field(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '|' => out.push_str("\\p"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            c => out.push(c),
        }
    }
    out
}

fn unescape_pipe_field(s: &str) -> Result<String, WireCodecError> {
    let mut out = String::with_capacity(s.len());
    let mut chars = s.chars();
    while let Some(ch) = chars.next() {
        if ch == '\\' {
            match chars.next() {
                Some('\\') => out.push('\\'),
                Some('p') => out.push('|'),
                Some('n') => out.push('\n'),
                Some('r') => out.push('\r'),
                _ => {
                    return Err(WireCodecError::new(
                        "pretty_escape",
                        "invalid escape sequence",
                    ));
                }
            }
        } else {
            out.push(ch);
        }
    }
    Ok(out)
}

fn push_share_entry_json(out: &mut String, e: &ShareEntry) {
    out.push_str("{\"path\":");
    push_json_escaped(out, &e.path);
    out.push_str(",\"sensitivity\":");
    push_json_escaped(out, e.sensitivity.name());
    let _ = write!(out, ",\"required_for_replay\":{}", e.required_for_replay);
    out.push_str(",\"retention\":");
    push_json_escaped(out, &format_retention_tag(&e.retention));
    match &e.disclosure {
        Disclosure::Plain(raw) => {
            out.push_str(",\"disclosure\":\"plain\",\"plain_hex\":");
            push_json_escaped(out, &encode_hex_lower(raw));
        }
        Disclosure::Redacted {
            marker,
            correlation,
            reason,
        } => {
            out.push_str(",\"disclosure\":\"redacted\",\"marker\":");
            push_json_escaped(out, marker);
            out.push_str(",\"reason\":");
            push_json_escaped(out, reason.name());
            match correlation {
                None => out.push_str(",\"correlation\":\"none\""),
                Some(CorrelationDisclosure::UnsaltedFnv1a64(h)) => {
                    out.push_str(",\"correlation\":");
                    push_json_escaped(out, &format!("unsalted_fnv1a64:{h}"));
                }
                Some(CorrelationDisclosure::ExternalSalted { salt_id, token }) => {
                    out.push_str(",\"correlation\":");
                    push_json_escaped(out, &format!("external_salted:{salt_id}:{token}"));
                }
                Some(CorrelationDisclosure::ExternalKeyed { key_id, token }) => {
                    out.push_str(",\"correlation\":");
                    push_json_escaped(out, &format!("external_keyed:{key_id}:{token}"));
                }
            }
        }
        Disclosure::Omitted { reason } => {
            out.push_str(",\"disclosure\":\"omitted\",\"reason\":");
            push_json_escaped(out, reason.name());
        }
    }
    out.push('}');
}

fn push_share_entry_pretty(out: &mut String, e: &ShareEntry) {
    let (kind, a, b, c) = match &e.disclosure {
        Disclosure::Plain(raw) => ("plain", encode_hex_lower(raw), String::new(), String::new()),
        Disclosure::Redacted {
            marker,
            correlation,
            reason,
        } => {
            let corr = match correlation {
                None => "none".to_string(),
                Some(CorrelationDisclosure::UnsaltedFnv1a64(h)) => format!("unsalted_fnv1a64:{h}"),
                Some(CorrelationDisclosure::ExternalSalted { salt_id, token }) => {
                    format!("external_salted:{salt_id}:{token}")
                }
                Some(CorrelationDisclosure::ExternalKeyed { key_id, token }) => {
                    format!("external_keyed:{key_id}:{token}")
                }
            };
            (
                "redacted",
                escape_pipe_field(marker),
                reason.name().to_string(),
                escape_pipe_field(&corr),
            )
        }
        Disclosure::Omitted { reason } => (
            "omitted",
            reason.name().to_string(),
            String::new(),
            String::new(),
        ),
    };
    let _ = writeln!(
        out,
        "entry|{}|{}|{}|{}|{}|{}|{}|{}",
        escape_pipe_field(&e.path),
        e.sensitivity.name(),
        e.required_for_replay,
        escape_pipe_field(&format_retention_tag(&e.retention)),
        kind,
        a,
        b,
        c
    );
}

fn parse_correlation_tag(raw: &str) -> Result<Option<CorrelationDisclosure>, WireCodecError> {
    if raw == "none" {
        return Ok(None);
    }
    if let Some(h) = raw.strip_prefix("unsalted_fnv1a64:") {
        return Ok(Some(CorrelationDisclosure::UnsaltedFnv1a64(h.to_string())));
    }
    if let Some(rest) = raw.strip_prefix("external_salted:")
        && let Some((salt_id, token)) = rest.split_once(':')
    {
        return Ok(Some(CorrelationDisclosure::ExternalSalted {
            salt_id: salt_id.to_string(),
            token: token.to_string(),
        }));
    }
    if let Some(rest) = raw.strip_prefix("external_keyed:")
        && let Some((key_id, token)) = rest.split_once(':')
    {
        return Ok(Some(CorrelationDisclosure::ExternalKeyed {
            key_id: key_id.to_string(),
            token: token.to_string(),
        }));
    }
    Err(WireCodecError::new(
        "correlation",
        format!("invalid correlation tag {raw:?}"),
    ))
}

/// Strict minimal JSON cursor for parsing canonical single-line privacy records.
struct JsonCursor<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> JsonCursor<'a> {
    fn new(input: &'a str) -> Result<Self, WireCodecError> {
        if input.contains('\n') || input.contains('\r') {
            return Err(WireCodecError::new(
                "jsonl",
                "JSONL record must be a single line without newlines",
            ));
        }
        Ok(Self {
            bytes: input.as_bytes(),
            pos: 0,
        })
    }

    fn expect_byte(&mut self, expected: u8) -> Result<(), WireCodecError> {
        if self.bytes.get(self.pos) == Some(&expected) {
            self.pos += 1;
            Ok(())
        } else {
            Err(WireCodecError::new(
                format!("byte@{}", self.pos),
                format!("expected '{}'", expected as char),
            ))
        }
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn expect_key(&mut self, key: &str) -> Result<(), WireCodecError> {
        let parsed = self.parse_string()?;
        if parsed != key {
            return Err(WireCodecError::new(
                format!("key@{}", self.pos),
                format!("expected key {key:?}, got {parsed:?}"),
            ));
        }
        self.expect_byte(b':')
    }

    fn parse_string(&mut self) -> Result<String, WireCodecError> {
        self.expect_byte(b'"')?;
        let mut out = String::new();
        while let Some(&b) = self.bytes.get(self.pos) {
            self.pos += 1;
            match b {
                b'"' => return Ok(out),
                b'\\' => {
                    let esc = *self
                        .bytes
                        .get(self.pos)
                        .ok_or_else(|| WireCodecError::new("string", "unterminated escape"))?;
                    self.pos += 1;
                    match esc {
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        b'u' => {
                            let hex = self.bytes.get(self.pos..self.pos + 4).ok_or_else(|| {
                                WireCodecError::new("string", "truncated \\u escape")
                            })?;
                            self.pos += 4;
                            let mut val: u32 = 0;
                            for &hb in hex {
                                let d = hex_val(hb).ok_or_else(|| {
                                    WireCodecError::new("string", "invalid \\u hex")
                                })?;
                                val = (val << 4) | u32::from(d);
                            }
                            let ch = char::from_u32(val).ok_or_else(|| {
                                WireCodecError::new("string", "invalid unicode scalar")
                            })?;
                            out.push(ch);
                        }
                        _ => {
                            return Err(WireCodecError::new(
                                "string",
                                "unsupported JSON escape sequence",
                            ));
                        }
                    }
                }
                c if c < 0x20 => {
                    return Err(WireCodecError::new(
                        "string",
                        "unescaped control character in JSON string",
                    ));
                }
                _ => {
                    // Decode UTF-8 scalar from slice starting at `self.pos - 1`.
                    let start = self.pos - 1;
                    let s = core::str::from_utf8(&self.bytes[start..])
                        .map_err(|_| WireCodecError::new("string", "invalid UTF-8"))?;
                    let ch = s
                        .chars()
                        .next()
                        .ok_or_else(|| WireCodecError::new("string", "empty UTF-8"))?;
                    self.pos = start + ch.len_utf8();
                    out.push(ch);
                }
            }
        }
        Err(WireCodecError::new("string", "unterminated JSON string"))
    }

    fn parse_u64(&mut self) -> Result<u64, WireCodecError> {
        let start = self.pos;
        while let Some(&b) = self.bytes.get(self.pos) {
            if b.is_ascii_digit() {
                self.pos += 1;
            } else {
                break;
            }
        }
        if self.pos == start {
            return Err(WireCodecError::new(
                format!("u64@{}", self.pos),
                "expected unsigned integer",
            ));
        }
        let s = core::str::from_utf8(&self.bytes[start..self.pos])
            .map_err(|_| WireCodecError::new("u64", "invalid utf8"))?;
        s.parse::<u64>()
            .map_err(|_| WireCodecError::new("u64", "u64 overflow"))
    }

    fn parse_bool(&mut self) -> Result<bool, WireCodecError> {
        if self.bytes[self.pos..].starts_with(b"true") {
            self.pos += 4;
            Ok(true)
        } else if self.bytes[self.pos..].starts_with(b"false") {
            self.pos += 5;
            Ok(false)
        } else {
            Err(WireCodecError::new(
                format!("bool@{}", self.pos),
                "expected true or false",
            ))
        }
    }

    fn parse_share_entry(&mut self) -> Result<ShareEntry, WireCodecError> {
        self.expect_byte(b'{')?;
        self.expect_key("path")?;
        let path = self.parse_string()?;
        self.expect_byte(b',')?;
        self.expect_key("sensitivity")?;
        let sensitivity = parse_sensitivity(&self.parse_string()?)?;
        self.expect_byte(b',')?;
        self.expect_key("required_for_replay")?;
        let required_for_replay = self.parse_bool()?;
        self.expect_byte(b',')?;
        self.expect_key("retention")?;
        let retention = parse_retention_tag(&self.parse_string()?)?;
        self.expect_byte(b',')?;
        self.expect_key("disclosure")?;
        let kind = self.parse_string()?;
        let disclosure = match kind.as_str() {
            "plain" => {
                self.expect_byte(b',')?;
                self.expect_key("plain_hex")?;
                let raw = decode_hex_strict(&self.parse_string()?)?;
                Disclosure::Plain(raw)
            }
            "redacted" => {
                self.expect_byte(b',')?;
                self.expect_key("marker")?;
                let marker = self.parse_string()?;
                self.expect_byte(b',')?;
                self.expect_key("reason")?;
                let reason_str = self.parse_string()?;
                let reason = ShareBlock::parse_name(&reason_str)
                    .ok_or_else(|| WireCodecError::new("reason", "unknown share block"))?;
                self.expect_byte(b',')?;
                self.expect_key("correlation")?;
                let correlation = parse_correlation_tag(&self.parse_string()?)?;
                Disclosure::Redacted {
                    marker,
                    correlation,
                    reason,
                }
            }
            "omitted" => {
                self.expect_byte(b',')?;
                self.expect_key("reason")?;
                let reason_str = self.parse_string()?;
                let reason = ShareBlock::parse_name(&reason_str)
                    .ok_or_else(|| WireCodecError::new("reason", "unknown share block"))?;
                Disclosure::Omitted { reason }
            }
            _ => {
                return Err(WireCodecError::new(
                    "disclosure",
                    format!("unknown disclosure kind {kind:?}"),
                ));
            }
        };
        self.expect_byte(b'}')?;
        Ok(ShareEntry {
            path,
            sensitivity,
            required_for_replay,
            disclosure,
            retention,
        })
    }

    fn finish(self) -> Result<(), WireCodecError> {
        if self.pos == self.bytes.len() {
            Ok(())
        } else {
            Err(WireCodecError::new(
                format!("byte@{}", self.pos),
                "trailing bytes after canonical JSON record",
            ))
        }
    }
}

/// Parse a canonical single-line JSONL [`PublicationScanReceipt`] summary fail-closed.
///
/// # Errors
/// [`WireCodecError`] on malformed, truncated, unknown-version, or non-canonical wire input.
pub fn parse_publication_receipt_jsonl(
    line: &str,
) -> Result<ParsedPublicationReceiptSummary, WireCodecError> {
    let mut c = JsonCursor::new(line)?;
    c.expect_byte(b'{')?;
    c.expect_key("policy_version")?;
    let policy_version = u32::try_from(c.parse_u64()?)
        .map_err(|_| WireCodecError::new("policy_version", "u32 overflow"))?;
    if policy_version != SHARE_POLICY_VERSION {
        return Err(WireCodecError::new(
            "policy_version",
            format!("unsupported policy version {policy_version}"),
        ));
    }
    c.expect_byte(b',')?;
    c.expect_key("audience")?;
    let audience = ShareAudience::parse_name(&c.parse_string()?)
        .ok_or_else(|| WireCodecError::new("audience", "unknown audience"))?;
    c.expect_byte(b',')?;
    c.expect_key("decision")?;
    let decision = PublicationScanDecision::parse_name(&c.parse_string()?)
        .ok_or_else(|| WireCodecError::new("decision", "unknown decision"))?;
    c.expect_byte(b',')?;
    c.expect_key("events_scanned")?;
    let events_scanned = c.parse_u64()? as usize;
    c.expect_byte(b',')?;
    c.expect_key("artifacts_scanned")?;
    let artifacts_scanned = c.parse_u64()? as usize;
    c.expect_byte(b',')?;
    c.expect_key("bytes_scanned")?;
    let bytes_scanned = c.parse_u64()? as usize;
    c.expect_byte(b',')?;
    c.expect_key("truncated_findings")?;
    let truncated_findings = c.parse_u64()? as usize;
    c.expect_byte(b',')?;
    c.expect_key("completeness")?;
    let completeness = parse_completeness(&c.parse_string()?)?;
    c.expect_byte(b',')?;
    c.expect_key("integrity")?;
    let integrity = parse_integrity(&c.parse_string()?)?;
    c.expect_byte(b',')?;
    c.expect_key("support")?;
    let support = parse_support(&c.parse_string()?)?;
    c.expect_byte(b',')?;
    c.expect_key("promotion")?;
    let promotion = parse_promotion(&c.parse_string()?)?;
    c.expect_byte(b',')?;
    c.expect_key("receipt_hash")?;
    let receipt_hash = c.parse_string()?;
    c.expect_byte(b',')?;
    c.expect_key("findings")?;
    c.expect_byte(b'[')?;
    let mut findings = Vec::new();
    if c.peek() != Some(b']') {
        loop {
            c.expect_byte(b'{')?;
            c.expect_key("location")?;
            let location = c.parse_string()?;
            c.expect_byte(b',')?;
            c.expect_key("kind")?;
            let kind = ScanFindingKind::parse_name(&c.parse_string()?)
                .ok_or_else(|| WireCodecError::new("finding.kind", "unknown finding kind"))?;
            c.expect_byte(b',')?;
            c.expect_key("layer")?;
            let layer = EncodingLayer::parse_name(&c.parse_string()?)
                .ok_or_else(|| WireCodecError::new("finding.layer", "unknown encoding layer"))?;
            c.expect_byte(b',')?;
            c.expect_key("rule_id")?;
            let rule_id = c.parse_string()?;
            c.expect_byte(b',')?;
            c.expect_key("detail")?;
            let detail = c.parse_string()?;
            c.expect_byte(b'}')?;
            findings.push(ScanFinding {
                location,
                kind,
                layer,
                rule_id,
                detail,
            });
            if c.peek() == Some(b',') {
                c.expect_byte(b',')?;
            } else {
                break;
            }
        }
    }
    c.expect_byte(b']')?;
    c.expect_byte(b',')?;
    c.expect_key("entries")?;
    c.expect_byte(b'[')?;
    let mut entries = Vec::new();
    if c.peek() != Some(b']') {
        loop {
            entries.push(c.parse_share_entry()?);
            if c.peek() == Some(b',') {
                c.expect_byte(b',')?;
            } else {
                break;
            }
        }
    }
    c.expect_byte(b']')?;
    c.expect_byte(b'}')?;
    c.finish()?;
    Ok(ParsedPublicationReceiptSummary {
        policy_version,
        audience,
        decision,
        events_scanned,
        artifacts_scanned,
        bytes_scanned,
        truncated_findings,
        completeness,
        integrity,
        support,
        promotion,
        receipt_hash,
        findings,
        entries,
    })
}

/// Parse a human-readable [`PublicationScanReceipt::render_pretty`] summary fail-closed.
///
/// # Errors
/// [`WireCodecError`] on missing headers, count mismatch, unknown tags, or trailing lines.
pub fn parse_publication_receipt_pretty(
    text: &str,
) -> Result<ParsedPublicationReceiptSummary, WireCodecError> {
    let mut lines = text.lines();
    let header = lines
        .next()
        .ok_or_else(|| WireCodecError::new("pretty", "empty pretty receipt"))?;
    let ver_str = header
        .strip_prefix("PUBLICATION_SCAN_RECEIPT v")
        .ok_or_else(|| WireCodecError::new("pretty.header", "invalid pretty receipt header"))?;
    let policy_version = ver_str
        .parse::<u32>()
        .map_err(|_| WireCodecError::new("pretty.version", "invalid policy version"))?;
    if policy_version != SHARE_POLICY_VERSION {
        return Err(WireCodecError::new(
            "pretty.version",
            format!("unsupported policy version {policy_version}"),
        ));
    }

    let next_kv =
        |lines: &mut core::str::Lines<'_>, expected_key: &str| -> Result<String, WireCodecError> {
            let line = lines.next().ok_or_else(|| {
                WireCodecError::new(expected_key, format!("missing line for {expected_key}"))
            })?;
            let (k, v) = line
                .split_once('=')
                .ok_or_else(|| WireCodecError::new(expected_key, "missing '=' separator"))?;
            if k != expected_key {
                return Err(WireCodecError::new(
                    expected_key,
                    format!("expected key {expected_key}, got {k}"),
                ));
            }
            Ok(v.to_string())
        };

    let audience = ShareAudience::parse_name(&next_kv(&mut lines, "audience")?)
        .ok_or_else(|| WireCodecError::new("audience", "unknown audience"))?;
    let decision = PublicationScanDecision::parse_name(&next_kv(&mut lines, "decision")?)
        .ok_or_else(|| WireCodecError::new("decision", "unknown decision"))?;
    let events_scanned = next_kv(&mut lines, "events_scanned")?
        .parse::<usize>()
        .map_err(|_| WireCodecError::new("events_scanned", "invalid integer"))?;
    let artifacts_scanned = next_kv(&mut lines, "artifacts_scanned")?
        .parse::<usize>()
        .map_err(|_| WireCodecError::new("artifacts_scanned", "invalid integer"))?;
    let bytes_scanned = next_kv(&mut lines, "bytes_scanned")?
        .parse::<usize>()
        .map_err(|_| WireCodecError::new("bytes_scanned", "invalid integer"))?;
    let truncated_findings = next_kv(&mut lines, "truncated_findings")?
        .parse::<usize>()
        .map_err(|_| WireCodecError::new("truncated_findings", "invalid integer"))?;
    let completeness = parse_completeness(&next_kv(&mut lines, "completeness")?)?;
    let integrity = parse_integrity(&next_kv(&mut lines, "integrity")?)?;
    let support = parse_support(&next_kv(&mut lines, "support")?)?;
    let promotion = parse_promotion(&next_kv(&mut lines, "promotion")?)?;
    let receipt_hash = next_kv(&mut lines, "receipt_hash")?;
    let finding_count = next_kv(&mut lines, "findings")?
        .parse::<usize>()
        .map_err(|_| WireCodecError::new("findings", "invalid count"))?;

    let mut findings = Vec::with_capacity(finding_count);
    for idx in 0..finding_count {
        let line = lines
            .next()
            .ok_or_else(|| WireCodecError::new("finding", format!("missing finding row {idx}")))?;
        let parts: Vec<&str> = line.split('|').collect();
        if parts.len() != 6 || parts[0] != "finding" {
            return Err(WireCodecError::new("finding", "malformed finding row"));
        }
        findings.push(ScanFinding {
            location: unescape_pipe_field(parts[1])?,
            kind: ScanFindingKind::parse_name(parts[2])
                .ok_or_else(|| WireCodecError::new("finding.kind", "unknown finding kind"))?,
            layer: EncodingLayer::parse_name(parts[3])
                .ok_or_else(|| WireCodecError::new("finding.layer", "unknown encoding layer"))?,
            rule_id: unescape_pipe_field(parts[4])?,
            detail: unescape_pipe_field(parts[5])?,
        });
    }

    let entry_count = next_kv(&mut lines, "entries")?
        .parse::<usize>()
        .map_err(|_| WireCodecError::new("entries", "invalid count"))?;
    let mut entries = Vec::with_capacity(entry_count);
    for idx in 0..entry_count {
        let line = lines
            .next()
            .ok_or_else(|| WireCodecError::new("entry", format!("missing entry row {idx}")))?;
        let parts: Vec<&str> = line.split('|').collect();
        if parts.len() != 9 || parts[0] != "entry" {
            return Err(WireCodecError::new("entry", "malformed entry row"));
        }
        let path = unescape_pipe_field(parts[1])?;
        let sensitivity = parse_sensitivity(parts[2])?;
        let required_for_replay = match parts[3] {
            "true" => true,
            "false" => false,
            _ => return Err(WireCodecError::new("entry.required", "invalid bool")),
        };
        let retention = parse_retention_tag(&unescape_pipe_field(parts[4])?)?;
        let disclosure = match parts[5] {
            "plain" => Disclosure::Plain(decode_hex_strict(parts[6])?),
            "redacted" => Disclosure::Redacted {
                marker: unescape_pipe_field(parts[6])?,
                reason: ShareBlock::parse_name(parts[7])
                    .ok_or_else(|| WireCodecError::new("entry.reason", "unknown share block"))?,
                correlation: parse_correlation_tag(&unescape_pipe_field(parts[8])?)?,
            },
            "omitted" => Disclosure::Omitted {
                reason: ShareBlock::parse_name(parts[6])
                    .ok_or_else(|| WireCodecError::new("entry.reason", "unknown share block"))?,
            },
            _ => return Err(WireCodecError::new("entry.disclosure", "unknown kind")),
        };
        entries.push(ShareEntry {
            path,
            sensitivity,
            required_for_replay,
            disclosure,
            retention,
        });
    }
    if lines.next().is_some() {
        return Err(WireCodecError::new(
            "pretty",
            "unexpected trailing lines in pretty receipt",
        ));
    }
    Ok(ParsedPublicationReceiptSummary {
        policy_version,
        audience,
        decision,
        events_scanned,
        artifacts_scanned,
        bytes_scanned,
        truncated_findings,
        completeness,
        integrity,
        support,
        promotion,
        receipt_hash,
        findings,
        entries,
    })
}

/// Verify that [`PublicationScanReceipt::to_jsonl`] and
/// [`PublicationScanReceipt::render_pretty`] decode to the exact same typed
/// semantic summary as the in-memory receipt.
///
/// # Errors
/// [`WireCodecError`] if either surface fails to parse or diverges semantically.
pub fn verify_publication_receipt_parity(
    receipt: &PublicationScanReceipt,
) -> Result<(), WireCodecError> {
    let jsonl = receipt.to_jsonl();
    let pretty = receipt.render_pretty();
    let parsed_jsonl = parse_publication_receipt_jsonl(&jsonl)?;
    let parsed_pretty = parse_publication_receipt_pretty(&pretty)?;
    let expected = receipt.summary();
    if parsed_jsonl != expected {
        return Err(WireCodecError::new(
            "parity.jsonl",
            "JSONL parse diverged from in-memory receipt",
        ));
    }
    if parsed_pretty != expected {
        return Err(WireCodecError::new(
            "parity.pretty",
            "pretty parse diverged from in-memory receipt",
        ));
    }
    Ok(())
}
