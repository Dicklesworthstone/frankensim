//! fs-blake3 — in-house BLAKE3 content hashing (plan §11.2, Bet 10;
//! Decalogue P1/P9). Layer: UTIL.
//!
//! A pure safe-Rust implementation of the BLAKE3 hash function following the
//! reference algorithm: 1024-byte chunks compressed in 64-byte blocks by a
//! 7-round ChaCha-derived compression function, merged into a binary tree of
//! parent nodes. Output is the fixed 32-byte root hash used as artifact
//! identity everywhere in the workspace (the Design Ledger, evidence
//! packages, the standalone checker).
//!
//! This crate is the single algorithm owner (bead 7uq9): it was extracted
//! verbatim from `fs-ledger`, which now re-exports these types, so exactly
//! one BLAKE3 implementation exists in-tree. It has no dependencies, so
//! solver-free distribution cones (fs-checker's) stay solver-free.
//!
//! Verified against official BLAKE3 test vectors (including `tests/keyed_vectors.rs`,
//! fs-ledger's conformance suite `ledger_001`, and the unit tests here), across
//! single-chunk, multi-chunk, and multi-level tree boundaries. Plain hashing,
//! standard keyed hashing ([`hash_keyed`], [`KeyedHasher`], [`Key`]), and the
//! standard derive-key construction (used by [`hash_domain`] for public
//! identity namespaces) are implemented for the fixed 32-byte default output;
//! a public KDF API and extended (XOF) output remain no-claim (CONTRACT.md).
//!
//! Determinism class: pure function of the input bytes — bit-stable across
//! runs, thread counts, and ISAs.

use core::fmt;

pub mod identity;

/// Initialization vector (the SHA-256 IV words, per the BLAKE3 spec).
const IV: [u32; 8] = [
    0x6A09_E667,
    0xBB67_AE85,
    0x3C6E_F372,
    0xA54F_F53A,
    0x510E_527F,
    0x9B05_688C,
    0x1F83_D9AB,
    0x5BE0_CD19,
];

/// The fixed message-word permutation applied between rounds.
const MSG_PERMUTATION: [usize; 16] = [2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8];

const BLOCK_LEN: usize = 64;
const CHUNK_LEN: usize = 1024;

const CHUNK_START: u32 = 1 << 0;
const CHUNK_END: u32 = 1 << 1;
const PARENT: u32 = 1 << 2;
const ROOT: u32 = 1 << 3;
const KEYED_HASH: u32 = 1 << 4;
const DERIVE_KEY_CONTEXT: u32 = 1 << 5;
const DERIVE_KEY_MATERIAL: u32 = 1 << 6;

/// The quarter-round mixing function.
fn g(state: &mut [u32; 16], a: usize, b: usize, c: usize, d: usize, mx: u32, my: u32) {
    state[a] = state[a].wrapping_add(state[b]).wrapping_add(mx);
    state[d] = (state[d] ^ state[a]).rotate_right(16);
    state[c] = state[c].wrapping_add(state[d]);
    state[b] = (state[b] ^ state[c]).rotate_right(12);
    state[a] = state[a].wrapping_add(state[b]).wrapping_add(my);
    state[d] = (state[d] ^ state[a]).rotate_right(8);
    state[c] = state[c].wrapping_add(state[d]);
    state[b] = (state[b] ^ state[c]).rotate_right(7);
}

/// One full round: four column mixes then four diagonal mixes.
fn round(state: &mut [u32; 16], m: &[u32; 16]) {
    g(state, 0, 4, 8, 12, m[0], m[1]);
    g(state, 1, 5, 9, 13, m[2], m[3]);
    g(state, 2, 6, 10, 14, m[4], m[5]);
    g(state, 3, 7, 11, 15, m[6], m[7]);
    g(state, 0, 5, 10, 15, m[8], m[9]);
    g(state, 1, 6, 11, 12, m[10], m[11]);
    g(state, 2, 7, 8, 13, m[12], m[13]);
    g(state, 3, 4, 9, 14, m[14], m[15]);
}

fn permute(m: &mut [u32; 16]) {
    let mut permuted = [0u32; 16];
    for (dst, &src) in permuted.iter_mut().zip(MSG_PERMUTATION.iter()) {
        *dst = m[src];
    }
    *m = permuted;
}

/// The BLAKE3 compression function (7 rounds + feed-forward).
fn compress(
    chaining_value: &[u32; 8],
    block_words: &[u32; 16],
    counter: u64,
    block_len: u32,
    flags: u32,
) -> [u32; 16] {
    let mut state = [
        chaining_value[0],
        chaining_value[1],
        chaining_value[2],
        chaining_value[3],
        chaining_value[4],
        chaining_value[5],
        chaining_value[6],
        chaining_value[7],
        IV[0],
        IV[1],
        IV[2],
        IV[3],
        counter as u32,
        (counter >> 32) as u32,
        block_len,
        flags,
    ];
    let mut block = *block_words;
    round(&mut state, &block); // round 1
    permute(&mut block);
    round(&mut state, &block); // round 2
    permute(&mut block);
    round(&mut state, &block); // round 3
    permute(&mut block);
    round(&mut state, &block); // round 4
    permute(&mut block);
    round(&mut state, &block); // round 5
    permute(&mut block);
    round(&mut state, &block); // round 6
    permute(&mut block);
    round(&mut state, &block); // round 7
    for i in 0..8 {
        state[i] ^= state[i + 8];
        state[i + 8] ^= chaining_value[i];
    }
    state
}

/// Little-endian words from a (zero-padded) 64-byte block.
fn words_from_block(block: &[u8; BLOCK_LEN]) -> [u32; 16] {
    let mut words = [0u32; 16];
    let (quads, _) = block.as_chunks::<4>();
    for (word, bytes) in words.iter_mut().zip(quads) {
        *word = u32::from_le_bytes(*bytes);
    }
    words
}

fn first_8_words(compression_output: [u32; 16]) -> [u32; 8] {
    let mut cv = [0u32; 8];
    cv.copy_from_slice(&compression_output[..8]);
    cv
}

/// A pending compression whose ROOT flag decision is deferred until we know
/// whether it is the tree root (the reference implementation's `Output`).
struct Output {
    input_chaining_value: [u32; 8],
    block_words: [u32; 16],
    counter: u64,
    block_len: u32,
    flags: u32,
}

impl Output {
    fn chaining_value(&self) -> [u32; 8] {
        first_8_words(compress(
            &self.input_chaining_value,
            &self.block_words,
            self.counter,
            self.block_len,
            self.flags,
        ))
    }

    fn root_hash(&self) -> [u8; 32] {
        // Fixed 32-byte output: the first output block (counter 0) suffices.
        let words = compress(
            &self.input_chaining_value,
            &self.block_words,
            0,
            self.block_len,
            self.flags | ROOT,
        );
        let mut bytes = [0u8; 32];
        let (quads, _) = bytes.as_chunks_mut::<4>();
        for (chunk, word) in quads.iter_mut().zip(words.iter()) {
            *chunk = word.to_le_bytes();
        }
        bytes
    }
}

fn parent_output(
    key_words: [u32; 8],
    flags: u32,
    left_child_cv: [u32; 8],
    right_child_cv: [u32; 8],
) -> Output {
    let mut block_words = [0u32; 16];
    block_words[..8].copy_from_slice(&left_child_cv);
    block_words[8..].copy_from_slice(&right_child_cv);
    Output {
        input_chaining_value: key_words,
        block_words,
        counter: 0, // parent nodes always use counter 0
        block_len: BLOCK_LEN as u32,
        flags: flags | PARENT,
    }
}

/// Incremental state for one 1024-byte chunk.
struct ChunkState {
    chaining_value: [u32; 8],
    chunk_counter: u64,
    block: [u8; BLOCK_LEN],
    block_len: u8,
    blocks_compressed: u8,
    flags: u32,
}

impl ChunkState {
    fn new(key_words: [u32; 8], chunk_counter: u64, flags: u32) -> Self {
        ChunkState {
            chaining_value: key_words,
            chunk_counter,
            block: [0; BLOCK_LEN],
            block_len: 0,
            blocks_compressed: 0,
            flags,
        }
    }

    fn len(&self) -> usize {
        BLOCK_LEN * self.blocks_compressed as usize + self.block_len as usize
    }

    fn start_flag(&self) -> u32 {
        if self.blocks_compressed == 0 {
            self.flags | CHUNK_START
        } else {
            self.flags
        }
    }

    fn update(&mut self, mut input: &[u8]) {
        while !input.is_empty() {
            // Compress a full buffered block only once MORE input arrives, so
            // the final block (which needs CHUNK_END) is always identifiable.
            if self.block_len as usize == BLOCK_LEN {
                let block_words = words_from_block(&self.block);
                self.chaining_value = first_8_words(compress(
                    &self.chaining_value,
                    &block_words,
                    self.chunk_counter,
                    BLOCK_LEN as u32,
                    self.start_flag(),
                ));
                self.blocks_compressed += 1;
                self.block = [0; BLOCK_LEN];
                self.block_len = 0;
            }
            let want = BLOCK_LEN - self.block_len as usize;
            let take = want.min(input.len());
            self.block[self.block_len as usize..self.block_len as usize + take]
                .copy_from_slice(&input[..take]);
            self.block_len += take as u8;
            input = &input[take..];
        }
    }

    fn output(&self) -> Output {
        Output {
            input_chaining_value: self.chaining_value,
            block_words: words_from_block(&self.block),
            counter: self.chunk_counter,
            block_len: u32::from(self.block_len),
            flags: self.start_flag() | CHUNK_END,
        }
    }
}

/// Maximum tree depth: 2^54 chunks covers the largest input BLAKE3 defines
/// (and vastly exceeds fsqlite's 1 GB value limit).
const MAX_DEPTH: usize = 54;

/// Streaming BLAKE3 hasher (plain hash mode, 32-byte output).
///
/// Feed bytes with [`Blake3::update`] in any split pattern; the digest is
/// identical to hashing the concatenation in one call (property-tested).
pub struct Blake3 {
    key_words: [u32; 8],
    flags: u32,
    chunk_state: ChunkState,
    cv_stack: [[u32; 8]; MAX_DEPTH],
    cv_stack_len: u8,
}

impl Default for Blake3 {
    fn default() -> Self {
        Blake3::new()
    }
}

impl Blake3 {
    /// A fresh hasher.
    #[must_use]
    pub fn new() -> Self {
        Self::new_internal(IV, 0)
    }

    fn new_internal(key_words: [u32; 8], flags: u32) -> Self {
        Blake3 {
            key_words,
            flags,
            chunk_state: ChunkState::new(key_words, 0, flags),
            cv_stack: [[0u32; 8]; MAX_DEPTH],
            cv_stack_len: 0,
        }
    }

    fn push_stack(&mut self, cv: [u32; 8]) {
        self.cv_stack[self.cv_stack_len as usize] = cv;
        self.cv_stack_len += 1;
    }

    fn pop_stack(&mut self) -> [u32; 8] {
        self.cv_stack_len -= 1;
        self.cv_stack[self.cv_stack_len as usize]
    }

    /// Fold completed subtrees: a chunk count with k trailing zero bits has
    /// k completed subtrees to merge before its chaining value is pushed.
    fn add_chunk_chaining_value(&mut self, mut new_cv: [u32; 8], mut total_chunks: u64) {
        while total_chunks & 1 == 0 {
            new_cv = parent_output(self.key_words, self.flags, self.pop_stack(), new_cv)
                .chaining_value();
            total_chunks >>= 1;
        }
        self.push_stack(new_cv);
    }

    /// Absorb `input`.
    pub fn update(&mut self, mut input: &[u8]) {
        while !input.is_empty() {
            // Close a full chunk only once more input arrives, so the final
            // chunk (whose output may become the root) stays open.
            if self.chunk_state.len() == CHUNK_LEN {
                let chunk_cv = self.chunk_state.output().chaining_value();
                let total_chunks = self.chunk_state.chunk_counter + 1;
                self.add_chunk_chaining_value(chunk_cv, total_chunks);
                self.chunk_state = ChunkState::new(self.key_words, total_chunks, self.flags);
            }
            let want = CHUNK_LEN - self.chunk_state.len();
            let take = want.min(input.len());
            self.chunk_state.update(&input[..take]);
            input = &input[take..];
        }
    }

    /// The 32-byte root hash of everything absorbed so far.
    #[must_use]
    pub fn finalize(&self) -> ContentHash {
        let mut output = self.chunk_state.output();
        let mut remaining = self.cv_stack_len as usize;
        while remaining > 0 {
            remaining -= 1;
            output = parent_output(
                self.key_words,
                self.flags,
                self.cv_stack[remaining],
                output.chaining_value(),
            );
        }
        ContentHash(output.root_hash())
    }
}

/// Hash a byte slice in one call.
#[must_use]
pub fn hash_bytes(bytes: &[u8]) -> ContentHash {
    let mut hasher = Blake3::new();
    hasher.update(bytes);
    hasher.finalize()
}

/// Little-endian words from a 32-byte key or chaining value.
fn words_from_key(bytes: &[u8; 32]) -> [u32; 8] {
    let mut words = [0u32; 8];
    let (quads, _) = bytes.as_chunks::<4>();
    for (word, quad) in words.iter_mut().zip(quads) {
        *word = u32::from_le_bytes(*quad);
    }
    words
}

/// Error returned when constructing a [`Key`] from a byte slice whose length is
/// not exactly [`Key::LEN`] (32 bytes).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KeyLengthError {
    actual: usize,
}

impl KeyLengthError {
    /// Expected key length in bytes (always 32).
    #[must_use]
    pub const fn expected(self) -> usize {
        Key::LEN
    }

    /// Actual slice length supplied by the caller.
    #[must_use]
    pub const fn actual(self) -> usize {
        self.actual
    }
}

impl fmt::Display for KeyLengthError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "invalid BLAKE3 key length: expected {} bytes, got {}",
            Key::LEN,
            self.actual
        )
    }
}

impl core::error::Error for KeyLengthError {}

/// Exact 32-byte key for standard BLAKE3 keyed hashing ([`hash_keyed`] and
/// [`KeyedHasher`]).
///
/// The inner byte array is private and every constructor enforces an exact
/// 32-byte length; no other key length can be constructed. `Debug` output is
/// redacted so key material is not accidentally logged.
#[derive(Clone, PartialEq, Eq)]
pub struct Key([u8; 32]);

impl Key {
    /// Required key length in bytes per the BLAKE3 specification.
    pub const LEN: usize = 32;

    /// Construct a key from an exact 32-byte array.
    #[must_use]
    pub const fn from_bytes(bytes: [u8; Self::LEN]) -> Self {
        Self(bytes)
    }

    /// Construct a key from a byte slice, returning `None` unless
    /// `bytes.len() == 32`.
    #[must_use]
    pub fn from_slice(bytes: &[u8]) -> Option<Self> {
        let arr: [u8; Self::LEN] = bytes.try_into().ok()?;
        Some(Self(arr))
    }

    /// Borrow the raw 32 key bytes.
    #[must_use]
    pub const fn as_bytes(&self) -> &[u8; Self::LEN] {
        &self.0
    }
}

impl From<[u8; Key::LEN]> for Key {
    fn from(bytes: [u8; Key::LEN]) -> Self {
        Self::from_bytes(bytes)
    }
}

impl TryFrom<&[u8]> for Key {
    type Error = KeyLengthError;

    fn try_from(bytes: &[u8]) -> Result<Self, Self::Error> {
        Self::from_slice(bytes).ok_or(KeyLengthError {
            actual: bytes.len(),
        })
    }
}

impl fmt::Debug for Key {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("Key([REDACTED])")
    }
}

/// Streaming hasher for standard BLAKE3 keyed mode (fixed 32-byte output).
///
/// Implements the standard BLAKE3 `KEYED_HASH` mode using the 32-byte [`Key`]
/// (eight little-endian `u32` words) as the initial chaining value across every
/// chunk and parent compression. Chunk partitioning is nonsemantic and
/// [`KeyedHasher::finalize`] matches [`hash_keyed`] over the concatenated input
/// byte-for-byte.
pub struct KeyedHasher {
    inner: Blake3,
}

impl KeyedHasher {
    /// Start a keyed BLAKE3 hasher initialized with `key`.
    #[must_use]
    pub fn new(key: &Key) -> Self {
        Self {
            inner: Blake3::new_internal(words_from_key(key.as_bytes()), KEYED_HASH),
        }
    }

    /// Absorb one input chunk. Empty chunks are permitted and nonsemantic.
    pub fn update(&mut self, chunk: &[u8]) {
        self.inner.update(chunk);
    }

    /// Return the standard 32-byte keyed BLAKE3 digest of all absorbed bytes.
    ///
    /// Borrows immutably and may be called repeatedly or interleaved with
    /// further [`KeyedHasher::update`] calls.
    #[must_use]
    pub fn finalize(&self) -> ContentHash {
        self.inner.finalize()
    }
}

impl fmt::Write for KeyedHasher {
    fn write_str(&mut self, value: &str) -> fmt::Result {
        self.update(value.as_bytes());
        Ok(())
    }
}

impl fmt::Debug for KeyedHasher {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("KeyedHasher([REDACTED])")
    }
}

/// Compute the standard 32-byte keyed BLAKE3 hash of `bytes` under `key`.
///
/// Uses BLAKE3's `KEYED_HASH` flag with the 32-byte key as the initial chaining
/// value, producing the first 32 bytes (default output length) defined by the
/// BLAKE3 specification. Mode flags cryptographically separate keyed digests
/// from plain [`hash_bytes`] and derive-key [`hash_domain`] outputs.
#[must_use]
pub fn hash_keyed(key: &Key, bytes: &[u8]) -> ContentHash {
    let mut hasher = KeyedHasher::new(key);
    hasher.update(bytes);
    hasher.finalize()
}

/// Streaming material hasher for one public BLAKE3 derive-key domain.
///
/// This facade exposes only the standard domain-separated identity mode: the
/// caller chooses a public protocol domain and may stream payload chunks, but
/// cannot select raw BLAKE3 mode flags or switch to plain/keyed mode. Chunk
/// partitioning is nonsemantic and [`DomainHasher::finalize`] matches
/// [`hash_domain`] over the concatenated payload exactly.
pub struct DomainHasher {
    inner: Blake3,
}

/// A public derive-key context prepared for repeated independent payloads.
///
/// The prepared value holds only the context key. Each hasher starts with an
/// empty payload in the same domain as [`DomainHasher::new`].
pub struct PreparedDomain {
    key_words: [u32; 8],
}

impl PreparedDomain {
    /// Derive the material key for one public protocol domain.
    #[must_use]
    pub fn new(domain: &str) -> Self {
        let mut context = Blake3::new_internal(IV, DERIVE_KEY_CONTEXT);
        context.update(domain.as_bytes());
        Self {
            key_words: words_from_key(context.finalize().as_bytes()),
        }
    }

    /// Start an independent streaming payload in this domain.
    #[must_use]
    pub fn hasher(&self) -> DomainHasher {
        DomainHasher {
            inner: Blake3::new_internal(self.key_words, DERIVE_KEY_MATERIAL),
        }
    }
}

impl DomainHasher {
    /// Start hashing payload bytes under `domain`.
    #[must_use]
    pub fn new(domain: &str) -> Self {
        Self {
            inner: derive_key_hasher(domain),
        }
    }

    /// Absorb one payload chunk. Empty chunks are permitted and nonsemantic.
    pub fn update(&mut self, chunk: &[u8]) {
        self.inner.update(chunk);
    }

    /// Return the domain-separated 32-byte root of all absorbed payload bytes.
    /// This borrows immutably and may be repeated or followed by more updates.
    #[must_use]
    pub fn finalize(&self) -> ContentHash {
        self.inner.finalize()
    }
}

impl fmt::Write for DomainHasher {
    fn write_str(&mut self, value: &str) -> fmt::Result {
        self.update(value.as_bytes());
        Ok(())
    }
}

/// Hash `payload` under a BLAKE3 derive-key context: the canonical
/// domain-separation scheme for every typed 32-byte root in the workspace.
///
/// This is the standard BLAKE3 derive-key construction: `domain` is hashed
/// with `DERIVE_KEY_CONTEXT`, then that result keys the payload hash under
/// `DERIVE_KEY_MATERIAL`. The mode flags separate typed roots from plain
/// [`hash_bytes`] artifacts as well as from other domains.
#[must_use]
pub fn hash_domain(domain: &str, payload: &[u8]) -> ContentHash {
    let mut material_hasher = DomainHasher::new(domain);
    material_hasher.update(payload);
    material_hasher.finalize()
}

/// Start the material side of the standard BLAKE3 derive-key construction.
///
/// This stays crate-private so callers cannot select raw BLAKE3 mode flags.
/// The typed identity encoder uses it to hash a canonical preimage without
/// retaining that preimage in memory.
pub(crate) fn derive_key_hasher(domain: &str) -> Blake3 {
    PreparedDomain::new(domain).hasher().inner
}

/// A 32-byte BLAKE3 content hash: the identity of every content-addressed
/// artifact (ledger rows, evidence packages).
///
/// Stored as a 32-byte BLOB primary key; rendered as 64 lowercase hex chars.
#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ContentHash(pub [u8; 32]);

impl ContentHash {
    /// The raw 32 bytes (the database key).
    #[must_use]
    pub fn as_bytes(&self) -> &[u8; 32] {
        &self.0
    }

    /// Lowercase hex rendering (64 chars).
    #[must_use]
    pub fn to_hex(&self) -> String {
        use core::fmt::Write as _;
        let mut s = String::with_capacity(64);
        for b in &self.0 {
            let _ = write!(s, "{b:02x}");
        }
        s
    }

    /// Parse 64 hex chars (either case). Returns `None` on any malformation.
    #[must_use]
    pub fn from_hex(s: &str) -> Option<ContentHash> {
        let raw = s.as_bytes();
        if raw.len() != 64 {
            return None;
        }
        let mut out = [0u8; 32];
        let (pairs, _) = raw.as_chunks::<2>();
        for (dst, pair) in out.iter_mut().zip(pairs) {
            let hi = (pair[0] as char).to_digit(16)?;
            let lo = (pair[1] as char).to_digit(16)?;
            *dst = (hi * 16 + lo) as u8;
        }
        Some(ContentHash(out))
    }

    /// Construct from a raw 32-byte slice (e.g. a database BLOB column).
    #[must_use]
    pub fn from_slice(bytes: &[u8]) -> Option<ContentHash> {
        let arr: [u8; 32] = bytes.try_into().ok()?;
        Some(ContentHash(arr))
    }

    fn write_lower_hex(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        const DIGITS: &[u8; 16] = b"0123456789abcdef";
        let mut encoded = [0u8; 64];
        for (i, &byte) in self.0.iter().enumerate() {
            encoded[i * 2] = DIGITS[usize::from(byte >> 4)];
            encoded[i * 2 + 1] = DIGITS[usize::from(byte & 0x0f)];
        }
        let rendered = core::str::from_utf8(&encoded).map_err(|_| fmt::Error)?;
        f.write_str(rendered)
    }
}

impl fmt::Display for ContentHash {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.write_lower_hex(f)
    }
}

impl fmt::Debug for ContentHash {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("ContentHash(")?;
        self.write_lower_hex(f)?;
        f.write_str(")")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The official BLAKE3 empty-input digest (spec test vector).
    #[test]
    fn empty_input_matches_spec() {
        assert_eq!(
            hash_bytes(b"").to_hex(),
            "af1349b9f5f9a1a6a0404dea36dcc9499bcb25c9adc112b7cc9a93cae41f3262"
        );
    }

    #[test]
    fn abc_matches_oracle() {
        assert_eq!(
            hash_bytes(b"abc").to_hex(),
            "6437b3ac38465133ffb63b75273a8db548c558465d79db03fd359c6cd5bd9d85"
        );
    }

    #[test]
    fn hex_round_trip_and_rejection() {
        let h = hash_bytes(b"round trip");
        assert_eq!(ContentHash::from_hex(&h.to_hex()), Some(h));
        assert_eq!(ContentHash::from_hex("zz"), None);
        assert_eq!(ContentHash::from_hex(&"0".repeat(63)), None);
        assert_eq!(ContentHash::from_hex(&"g".repeat(64)), None);
        assert_eq!(ContentHash::from_slice(&[0u8; 31]), None);
        assert!(ContentHash::from_slice(&[0u8; 32]).is_some());
    }

    #[test]
    fn streaming_equals_one_shot_across_block_and_chunk_edges() {
        // Cover splits straddling block (64) and chunk (1024) boundaries.
        let data: Vec<u8> = (0..4099u32).map(|i| (i % 251) as u8).collect();
        let whole = hash_bytes(&data);
        for split in [0usize, 1, 63, 64, 65, 1023, 1024, 1025, 2048, 4098] {
            let mut h = Blake3::new();
            h.update(&data[..split]);
            h.update(&data[split..]);
            assert_eq!(h.finalize(), whole, "split at {split}");
        }
    }

    #[test]
    fn domain_separation_binds_the_tag_unambiguously() {
        // Different domains, same payload: unrelated digests.
        assert_ne!(hash_domain("a", b"payload"), hash_domain("b", b"payload"));
        // Context and material are distinct BLAKE3 modes, so boundary
        // reshuffling cannot imitate another domain.
        assert_ne!(hash_domain("ab", b"c"), hash_domain("a", b"bc"));
        assert_eq!(
            hash_domain("domain", b"payload").to_hex(),
            "4d50c6393be1879a9767b80ee406c4008d60abd2e76b4241dc97b2b41e2f6cd2"
        );

        // Regression: the old length-prefixed construction was also a valid
        // raw artifact preimage, so it collided across shared namespaces by
        // construction. Mode separation makes that require a hash break.
        let mut former_encoding = 6u64.to_le_bytes().to_vec();
        former_encoding.extend_from_slice(b"domainpayload");
        assert_ne!(
            hash_domain("domain", b"payload"),
            hash_bytes(&former_encoding)
        );
    }

    #[test]
    fn streaming_domain_hasher_matches_one_shot_for_every_split() {
        let data: Vec<u8> = (0..4099u32).map(|i| (i % 251) as u8).collect();
        let expected = hash_domain("org.frankensim.streaming-parity.v1", &data);
        for split in [0usize, 1, 63, 64, 65, 1023, 1024, 1025, 2048, 4098, 4099] {
            let mut hasher = DomainHasher::new("org.frankensim.streaming-parity.v1");
            hasher.update(&data[..split]);
            hasher.update(&[]);
            hasher.update(&data[split..]);
            assert_eq!(hasher.finalize(), expected, "split at {split}");
            assert_eq!(hasher.finalize(), expected, "repeat finalize at {split}");
        }
    }

    #[test]
    fn prepared_domain_has_independent_payloads() {
        const DOMAIN: &str = "domain";
        let domain = PreparedDomain::new(DOMAIN);
        let mut first = domain.hasher();
        let mut second = domain.hasher();
        first.update(b"pay");
        second.update(b"load");
        first.update(b"load");
        assert_eq!(
            first.finalize().to_hex(),
            "4d50c6393be1879a9767b80ee406c4008d60abd2e76b4241dc97b2b41e2f6cd2"
        );
        assert_eq!(second.finalize(), hash_domain(DOMAIN, b"load"));
        assert_eq!(domain.hasher().finalize(), hash_domain(DOMAIN, b""));
    }

    #[test]
    fn g0_formatted_domain_stream_matches_legacy_preimage_and_chunking() {
        use core::fmt::Write as _;

        const DOMAIN: &str = "org.frankensim.fs-blake3.fmt-write-parity.v1";
        const PREIMAGE: &str = "identity=000102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f;step=000000000000002a;label=normal";
        const DIGEST: &str = "43dad01b6c6725c5a4f90a1c4e3487dbc6041a41f1f29d2b79e98a26d00ff900";
        let identity = ContentHash(core::array::from_fn(|index| index as u8));
        let step = 42u64;
        let legacy = format!("identity={identity};step={step:016x};label=normal");
        assert_eq!(legacy, PREIMAGE);
        let expected = hash_domain(DOMAIN, legacy.as_bytes());
        assert_eq!(expected.to_hex(), DIGEST);

        let mut streamed = DomainHasher::new(DOMAIN);
        write!(
            streamed,
            "identity={identity};step={step:016x};label=normal"
        )
        .unwrap();
        assert_eq!(streamed.finalize(), expected);

        let mut partitioned = DomainHasher::new(DOMAIN);
        partitioned.write_str("identity=").unwrap();
        write!(partitioned, "{identity}").unwrap();
        partitioned.write_str(";step=").unwrap();
        write!(partitioned, "{step:016x}").unwrap();
        partitioned.write_str(";label=normal").unwrap();
        assert_eq!(partitioned.finalize(), expected);
    }

    #[test]
    #[ignore = "temporary optimization A/B"]
    fn pass6_optimization_micro_ab_formatted_domain_stream() {
        use core::fmt::Write as _;
        use std::hint::black_box;
        use std::time::{Duration, Instant};

        const DOMAIN: &str = "org.frankensim.fs-contact.normal-patch.v1";
        const ITERATIONS: usize = 32_768;
        let request_id = ContentHash(core::array::from_fn(|index| index as u8));

        let legacy = |approach: f64| {
            hash_domain(
                DOMAIN,
                format!(
                    concat!(
                        "elliptic-point|{}|{}|{:.17e}|{:.17e}|{:.17e}|{:.17e}|",
                        "{:.17e}|{:.17e}|{:.17e}|{:.17e}|{:.17e}|{:.17e}|",
                        "{:.17e}|{:.17e}|{:?}|{:.17e}|{:.17e}|{:.17e}|{:?}|{}|{}|{}"
                    ),
                    request_id.to_hex(),
                    "state/accepted",
                    approach,
                    4.875,
                    8.25e6,
                    0.03125,
                    7.5e-4,
                    4.0e-4,
                    1.875,
                    6.0e6,
                    2.5e-6,
                    8.0e-8,
                    1.0e-6,
                    3.0e-8,
                    (0.1f64, 0.2f64, 0.3f64),
                    1.0e-4,
                    2.0e-4,
                    3.0e-4,
                    "Estimate",
                    "disc|support",
                    "history/42",
                    "fixture",
                )
                .as_bytes(),
            )
        };
        let streamed = |approach: f64| {
            let mut hasher = DomainHasher::new(DOMAIN);
            write!(
                &mut hasher,
                concat!(
                    "elliptic-point|{}|{}|{:.17e}|{:.17e}|{:.17e}|{:.17e}|",
                    "{:.17e}|{:.17e}|{:.17e}|{:.17e}|{:.17e}|{:.17e}|",
                    "{:.17e}|{:.17e}|{:?}|{:.17e}|{:.17e}|{:.17e}|{:?}|{}|{}|{}"
                ),
                request_id,
                "state/accepted",
                approach,
                4.875,
                8.25e6,
                0.03125,
                7.5e-4,
                4.0e-4,
                1.875,
                6.0e6,
                2.5e-6,
                8.0e-8,
                1.0e-6,
                3.0e-8,
                (0.1f64, 0.2f64, 0.3f64),
                1.0e-4,
                2.0e-4,
                3.0e-4,
                "Estimate",
                "disc|support",
                "history/42",
                "fixture",
            )
            .unwrap();
            hasher.finalize()
        };
        assert_eq!(legacy(1.25e-6), streamed(1.25e-6));

        let measure = |candidate: &dyn Fn(f64) -> ContentHash| {
            let started = Instant::now();
            let mut checksum = 0u64;
            for iteration in 0..ITERATIONS {
                let approach = black_box(1.0e-6 + iteration as f64 * 1.0e-18);
                let digest = candidate(approach);
                checksum ^= u64::from_le_bytes(digest.0[..8].try_into().unwrap());
            }
            black_box(checksum);
            started.elapsed()
        };
        let mut legacy_total = Duration::ZERO;
        let mut streamed_total = Duration::ZERO;
        for round in 0..6 {
            let (legacy_elapsed, streamed_elapsed) = if round % 2 == 0 {
                (measure(&legacy), measure(&streamed))
            } else {
                let streamed_elapsed = measure(&streamed);
                (measure(&legacy), streamed_elapsed)
            };
            legacy_total += legacy_elapsed;
            streamed_total += streamed_elapsed;
            eprintln!(
                "pass6 round={round} legacy_s={:.6} streamed_s={:.6} ratio={:.6}",
                legacy_elapsed.as_secs_f64(),
                streamed_elapsed.as_secs_f64(),
                legacy_elapsed.as_secs_f64() / streamed_elapsed.as_secs_f64(),
            );
        }
        eprintln!(
            "pass6 aggregate legacy_s={:.6} streamed_s={:.6} ratio={:.6}",
            legacy_total.as_secs_f64(),
            streamed_total.as_secs_f64(),
            legacy_total.as_secs_f64() / streamed_total.as_secs_f64(),
        );
    }

    #[test]
    fn g0_content_hash_display_and_debug_are_exact_lowercase_hex() {
        const HEX: &str = "000102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f";
        const DEBUG: &str =
            "ContentHash(000102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f)";
        let hash = ContentHash(core::array::from_fn(|index| index as u8));
        assert_eq!(hash.to_hex(), HEX);
        assert_eq!(format!("{hash}"), HEX);
        assert_eq!(format!("{hash:?}"), DEBUG);
        assert_eq!(format!("{hash:#?}"), DEBUG);
    }

    #[test]
    fn derive_key_domain_matches_official_vectors() {
        for (len, expected) in [
            (
                0usize,
                "2cc39783c223154fea8dfb7c1b1660f2ac2dcbd1c1de8277b0b0dd39b7e50d7d",
            ),
            (
                64,
                "a5c4a7053fa86b64746d4bb688d06ad1f02a18fce9afd3e818fefaa7126bf73e",
            ),
            (
                1024,
                "7356cd7720d5b66b6d0697eb3177d9f8d73a4a5c5e968896eb6a689684302706",
            ),
            (
                1025,
                "effaa245f065fbf82ac186839a249707c3bddf6d3fdda22d1b95a3c970379bcb",
            ),
            (
                4097,
                "aca51029626b55fda7117b42a7c211f8c6e9ba4fe5b7a8ca922f34299500ead8",
            ),
        ] {
            let data: Vec<u8> = (0..len).map(|i| (i % 251) as u8).collect();
            assert_eq!(
                hash_domain("BLAKE3 2019-12-27 16:29:52 test vectors context", &data,).to_hex(),
                expected,
                "derive-key oracle length {len}"
            );
        }
    }

    #[test]
    fn key_enforces_exact_32_bytes_and_redacts_debug() {
        let raw = *b"whats the Elvish word for friend";
        let key = Key::from_bytes(raw);
        assert_eq!(key.as_bytes(), &raw);
        assert_eq!(Key::from(raw), key);
        assert_eq!(Key::from_slice(&raw), Some(key.clone()));
        assert_eq!(Key::try_from(raw.as_slice()), Ok(key.clone()));

        for bad_len in [0usize, 1, 16, 31, 33, 64] {
            let bytes = vec![0xABu8; bad_len];
            assert_eq!(Key::from_slice(&bytes), None, "len {bad_len}");
            let err = Key::try_from(bytes.as_slice()).unwrap_err();
            assert_eq!(err.expected(), 32);
            assert_eq!(err.actual(), bad_len);
            assert!(err.to_string().contains("32"));
        }

        let key_dbg = format!("{key:?}");
        assert_eq!(key_dbg, "Key([REDACTED])");
        assert!(!key_dbg.contains("Elvish"));

        let hasher_dbg = format!("{:?}", KeyedHasher::new(&key));
        assert_eq!(hasher_dbg, "KeyedHasher([REDACTED])");
    }

    #[test]
    fn keyed_hash_matches_official_vectors_and_streaming_parity() {
        use core::fmt::Write as _;

        let key = Key::from_bytes(*b"whats the Elvish word for friend");
        // Official BLAKE3-team/BLAKE3 test_vectors.json (first 32 bytes).
        for (len, expected) in [
            (
                0usize,
                "92b2b75604ed3c761f9d6f62392c8a9227ad0ea3f09573e783f1498a4ed60d26",
            ),
            (
                64,
                "ba8ced36f327700d213f120b1a207a3b8c04330528586f414d09f2f7d9ccb7e6",
            ),
            (
                1024,
                "75c46f6f3d9eb4f55ecaaee480db732e6c2105546f1e675003687c31719c7ba4",
            ),
            (
                1025,
                "357dc55de0c7e382c900fd6e320acc04146be01db6a8ce7210b7189bd664ea69",
            ),
            (
                4097,
                "00df940cd36bb9fa7cbbc3556744e0dbc8191401afe70520ba292ee3ca80abbc",
            ),
        ] {
            let data: Vec<u8> = (0..len).map(|i| (i % 251) as u8).collect();
            let one_shot = hash_keyed(&key, &data);
            assert_eq!(one_shot.to_hex(), expected, "keyed vector length {len}");
            assert_ne!(one_shot, hash_bytes(&data));
            assert_ne!(
                one_shot,
                hash_domain("whats the Elvish word for friend", &data)
            );
        }

        let data: Vec<u8> = (0..4099usize).map(|i| (i % 251) as u8).collect();
        let expected = hash_keyed(&key, &data);
        for split in [0usize, 1, 63, 64, 65, 1023, 1024, 1025, 2048, 4098, 4099] {
            let mut hasher = KeyedHasher::new(&key);
            hasher.update(&data[..split]);
            assert_eq!(hasher.finalize(), hash_keyed(&key, &data[..split]));
            hasher.update(&[]);
            hasher.update(&data[split..]);
            assert_eq!(hasher.finalize(), expected, "split at {split}");
            assert_eq!(hasher.finalize(), expected, "repeat finalize at {split}");
        }

        let mut writer = KeyedHasher::new(&key);
        write!(writer, "prefix-{}-suffix", 42u64).unwrap();
        assert_eq!(writer.finalize(), hash_keyed(&key, b"prefix-42-suffix"));
    }
}
