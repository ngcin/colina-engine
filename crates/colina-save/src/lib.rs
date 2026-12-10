//! Save-file container: one zstd frame around a length-framed sequence of
//! opaque blocks.
//!
//! The container is type-agnostic. A block body is a postcard byte string the
//! caller produces and consumes; the container records only the block type,
//! the block schema version and the body length, so block schemas can evolve
//! without touching this framing.
//!
//! Forward compatibility rests on skipping: a block whose type the caller does
//! not know, or whose version is newer than the caller accepts, is stepped
//! over using its length field and is not an error.
//!
//! A save file is external data, so every malformed input is reported as an
//! error value and never a panic. A damaged save either fails to decode or
//! decodes to exactly the bytes it was encoded from. Encoding always enables
//! the zstd content checksum and decoding refuses a frame that lacks it, so
//! that guarantee holds for anything this crate accepts. Decoding caps the
//! decompressed container at [`MAX_CONTAINER_BYTES`] so a small corrupt or
//! hostile input cannot force unbounded allocation, and reads one frame only:
//! bytes after the frame are ignored. The accepted block count is capped at
//! [`MAX_BLOCKS`] as well, so a stream inside that byte cap still cannot grow
//! an unbounded block vector.

use serde::de::DeserializeOwned;
use serde::Serialize;

/// Container magic, `CLN1` as a little-endian `u32`.
pub const MAGIC: u32 = 0x434C_4E31;

/// Container format version. The layout may change in a later version, so any
/// other value is rejected.
pub const CONTAINER_VERSION: u16 = 1;

/// Upper bound of the decompressed container byte stream: 256 MiB.
///
/// Decoding stops reading once the stream passes this bound, so a small
/// corrupt or hostile input cannot force unbounded allocation.
pub const MAX_CONTAINER_BYTES: usize = 256 * 1024 * 1024;

/// Upper bound of accepted blocks in one container: 65,536.
///
/// An engine save carries two blocks, so the cap only stops a hostile stream
/// of minimal block headers inside [`MAX_CONTAINER_BYTES`] from growing an
/// unbounded block vector.
pub const MAX_BLOCKS: usize = 65_536;

/// Magic number of a standard zstd frame, as it appears on the wire.
const ZSTD_FRAME_MAGIC: [u8; 4] = [0x28, 0xB5, 0x2F, 0xFD];
/// Bit 2 of the zstd frame header descriptor: the frame ends with its content
/// checksum.
const ZSTD_CHECKSUM_FLAG: u8 = 0x04;

/// Fixed container preamble: magic `u32` + container version `u16`.
const PREAMBLE_BYTES: usize = 6;

/// Fixed block header: block type `u32` + block version `u16` + body length
/// `u32`.
const BLOCK_HEADER_BYTES: usize = 10;

/// Failure while building or compressing a container.
#[derive(Debug, PartialEq, Eq)]
pub enum EncodeError {
    /// The convenience constructor could not postcard-serialize a block body.
    Postcard(String),
    /// A block body does not fit the `u32` length field.
    BlockTooLarge { block_type: u32, len: usize },
    /// The zstd compressor failed.
    Zstd(String),
}

impl std::fmt::Display for EncodeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            EncodeError::Postcard(err) => write!(f, "postcard serialization failed: {err}"),
            EncodeError::BlockTooLarge { block_type, len } => write!(
                f,
                "block type {block_type} body is {len} bytes, more than the length field can hold"
            ),
            EncodeError::Zstd(err) => write!(f, "zstd compression failed: {err}"),
        }
    }
}

impl std::error::Error for EncodeError {}

/// Failure while decompressing or parsing a container.
///
/// An unknown block type or a block version newer than the caller accepts is
/// skipped, not an error. Every variant here means the bytes are not a
/// container this engine can read.
#[derive(Debug, PartialEq, Eq)]
pub enum DecodeError {
    /// The container preamble does not start with [`MAGIC`].
    BadMagic { got: u32 },
    /// The container version is not [`CONTAINER_VERSION`].
    UnsupportedContainer { got: u16 },
    /// A fixed-size header needs `need` bytes from `at`, but the stream ends
    /// earlier.
    Truncated { at: usize, need: usize },
    /// A block body length reaches past the end of the container stream.
    BodyOutOfBounds {
        at: usize,
        declared: usize,
        remaining: usize,
    },
    /// The zstd layer failed, either on a corrupt frame or on a content
    /// checksum mismatch. The wrapped zstd API reports both as one I/O error.
    Zstd(String),
    /// The zstd frame does not end with a content checksum. Such a frame is
    /// never written by this crate, and damage in it can decode to different
    /// data without any error.
    MissingChecksum,
    /// The decompressed container stream exceeds the configured cap.
    TooLarge { limit: usize },
    /// The stream holds more accepted blocks than [`MAX_BLOCKS`]. Skipped
    /// blocks do not count toward the limit.
    TooManyBlocks { limit: usize },
}

impl std::fmt::Display for DecodeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            DecodeError::BadMagic { got } => {
                write!(f, "bad magic: 0x{got:08X} (expected 0x{MAGIC:08X})")
            }
            DecodeError::UnsupportedContainer { got } => write!(
                f,
                "unsupported container version {got} (expected {CONTAINER_VERSION})"
            ),
            DecodeError::Truncated { at, need } => {
                write!(f, "container truncated at byte {at}: {need} bytes needed")
            }
            DecodeError::BodyOutOfBounds {
                at,
                declared,
                remaining,
            } => write!(
                f,
                "block body at byte {at} declares {declared} bytes but only {remaining} remain"
            ),
            DecodeError::Zstd(err) => write!(f, "zstd decompression failed: {err}"),
            DecodeError::MissingChecksum => {
                write!(f, "the zstd frame has no content checksum")
            }
            DecodeError::TooLarge { limit } => {
                write!(f, "decompressed container exceeds the {limit}-byte limit")
            }
            DecodeError::TooManyBlocks { limit } => {
                write!(f, "container has more than {limit} accepted blocks")
            }
        }
    }
}

impl std::error::Error for DecodeError {}

/// One block to encode. `body` is already-serialized postcard data; the
/// container does not interpret it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Block {
    pub block_type: u32,
    pub version: u16,
    pub body: Vec<u8>,
}

/// Build a block by postcard-serializing `body`.
pub fn block<T: Serialize>(block_type: u32, version: u16, body: &T) -> Result<Block, EncodeError> {
    let body = postcard::to_stdvec(body).map_err(|err| EncodeError::Postcard(err.to_string()))?;
    Ok(Block {
        block_type,
        version,
        body,
    })
}

/// Encode blocks into one save image: the container stream wrapped in a single
/// zstd frame (no dictionary, single-threaded, content checksum enabled).
///
/// The same blocks and the same level always give the same bytes, which makes
/// byte comparison a valid consistency check.
pub fn encode(blocks: &[Block], zstd_level: i32) -> Result<Vec<u8>, EncodeError> {
    use std::io::Write as _;

    let mut raw = Vec::new();
    raw.extend_from_slice(&MAGIC.to_le_bytes());
    raw.extend_from_slice(&CONTAINER_VERSION.to_le_bytes());
    for block in blocks {
        let len = u32::try_from(block.body.len()).map_err(|_| EncodeError::BlockTooLarge {
            block_type: block.block_type,
            len: block.body.len(),
        })?;
        raw.extend_from_slice(&block.block_type.to_le_bytes());
        raw.extend_from_slice(&block.version.to_le_bytes());
        raw.extend_from_slice(&len.to_le_bytes());
        raw.extend_from_slice(&block.body);
    }

    let mut encoder = zstd::stream::write::Encoder::new(Vec::new(), zstd_level)
        .map_err(|err| EncodeError::Zstd(err.to_string()))?;
    encoder
        .include_checksum(true)
        .map_err(|err| EncodeError::Zstd(err.to_string()))?;
    encoder
        .write_all(&raw)
        .map_err(|err| EncodeError::Zstd(err.to_string()))?;
    encoder
        .finish()
        .map_err(|err| EncodeError::Zstd(err.to_string()))
}

/// One decoded block: metadata plus the body bytes, still serialized.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DecodedBlock {
    pub block_type: u32,
    pub version: u16,
    pub body: Vec<u8>,
}

/// Decode a save image: decompress the zstd frame, then parse the container
/// stream.
///
/// `accept` returns the highest block version this engine knows for a block
/// type, or `None` for an unknown type. A block of an unknown type, or one
/// whose version is above the accepted version, is skipped. Accepted blocks
/// are returned in stream order.
pub fn decode<F>(bytes: &[u8], accept: F) -> Result<Vec<DecodedBlock>, DecodeError>
where
    F: Fn(u32) -> Option<u16>,
{
    decode_with_limit(bytes, MAX_CONTAINER_BYTES, accept)
}

/// [`decode`] with an explicit decompressed-size cap.
///
/// `max_container_bytes` can only tighten [`MAX_CONTAINER_BYTES`]; a larger
/// value is clamped, so a caller cannot raise the product bound by accident.
/// Decoding stops once the stream passes the cap and returns
/// [`DecodeError::TooLarge`].
pub fn decode_with_limit<F>(
    bytes: &[u8],
    max_container_bytes: usize,
    accept: F,
) -> Result<Vec<DecodedBlock>, DecodeError>
where
    F: Fn(u32) -> Option<u16>,
{
    let raw = decompress(bytes, max_container_bytes)?;
    decode_raw(&raw, accept)
}

/// Postcard-deserialize a decoded block body into `T`.
pub fn decode_typed<T: DeserializeOwned>(block: &DecodedBlock) -> Result<T, postcard::Error> {
    postcard::from_bytes(&block.body)
}

fn decompress(bytes: &[u8], max_container_bytes: usize) -> Result<Vec<u8>, DecodeError> {
    use std::io::Read as _;

    // The image is one standard frame that carries its checksum. Check the
    // header before zstd reads anything: without the checksum a damaged frame
    // still decodes, just to different data.
    match bytes.get(..5) {
        Some([m0, m1, m2, m3, descriptor]) if [*m0, *m1, *m2, *m3] == ZSTD_FRAME_MAGIC => {
            if descriptor & ZSTD_CHECKSUM_FLAG == 0 {
                return Err(DecodeError::MissingChecksum);
            }
        }
        _ => return Err(DecodeError::Zstd("not a zstd frame".to_owned())),
    }

    let limit = max_container_bytes.min(MAX_CONTAINER_BYTES);
    // One frame only. Whatever follows it is not the save: a shorter image
    // written over a longer one leaves the old tail behind, and that must not
    // turn into blocks or into an error.
    let decoder = zstd::stream::read::Decoder::new(bytes)
        .map_err(|err| DecodeError::Zstd(err.to_string()))?
        .single_frame();
    // One byte past the cap is enough to tell an oversized stream from one
    // that ends exactly on the limit.
    let take_limit = u64::try_from(limit).unwrap_or(u64::MAX).saturating_add(1);
    let mut raw = Vec::new();
    decoder
        .take(take_limit)
        .read_to_end(&mut raw)
        .map_err(|err| DecodeError::Zstd(err.to_string()))?;
    if raw.len() > limit {
        return Err(DecodeError::TooLarge { limit });
    }
    Ok(raw)
}

fn decode_raw<F>(raw: &[u8], accept: F) -> Result<Vec<DecodedBlock>, DecodeError>
where
    F: Fn(u32) -> Option<u16>,
{
    let Some((magic_bytes, rest)) = raw.split_first_chunk::<4>() else {
        return Err(DecodeError::Truncated {
            at: 0,
            need: PREAMBLE_BYTES,
        });
    };
    let Some((version_bytes, mut cursor)) = rest.split_first_chunk::<2>() else {
        return Err(DecodeError::Truncated {
            at: 0,
            need: PREAMBLE_BYTES,
        });
    };
    let magic = u32::from_le_bytes(*magic_bytes);
    if magic != MAGIC {
        return Err(DecodeError::BadMagic { got: magic });
    }
    let container_version = u16::from_le_bytes(*version_bytes);
    if container_version != CONTAINER_VERSION {
        return Err(DecodeError::UnsupportedContainer {
            got: container_version,
        });
    }

    let mut blocks = Vec::new();
    while !cursor.is_empty() {
        let at = raw.len() - cursor.len();
        let Some((header, rest)) = cursor.split_first_chunk::<BLOCK_HEADER_BYTES>() else {
            return Err(DecodeError::Truncated {
                at,
                need: BLOCK_HEADER_BYTES,
            });
        };
        let [t0, t1, t2, t3, v0, v1, l0, l1, l2, l3] = *header;
        let block_type = u32::from_le_bytes([t0, t1, t2, t3]);
        let version = u16::from_le_bytes([v0, v1]);
        let declared = u32::from_le_bytes([l0, l1, l2, l3]) as usize;
        let Some((body, next)) = rest.split_at_checked(declared) else {
            return Err(DecodeError::BodyOutOfBounds {
                at: at + BLOCK_HEADER_BYTES,
                declared,
                remaining: rest.len(),
            });
        };
        if accept(block_type).is_some_and(|known| version <= known) {
            // Only accepted blocks count: skipping a block costs no vector
            // entry, so a hostile stream cannot spend the cap on skipped ones.
            if blocks.len() == MAX_BLOCKS {
                return Err(DecodeError::TooManyBlocks { limit: MAX_BLOCKS });
            }
            blocks.push(DecodedBlock {
                block_type,
                version,
                body: body.to_vec(),
            });
        }
        cursor = next;
    }
    Ok(blocks)
}
