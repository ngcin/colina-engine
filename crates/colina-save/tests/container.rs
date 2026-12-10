//! Container format tests: byte layout, forward-compatible skipping, every
//! malformed-input class at the decode entry point, the decompression cap and
//! the corruption guarantee (a damaged save either fails or decodes to exactly
//! the original bytes).

use colina_save::{
    block, decode, decode_typed, decode_with_limit, encode, Block, DecodeError, DecodedBlock,
    CONTAINER_VERSION, MAGIC, MAX_BLOCKS, MAX_CONTAINER_BYTES,
};
use serde::{Deserialize, Serialize};

#[derive(Debug, PartialEq, Serialize, Deserialize)]
struct Meta {
    tick: u64,
    name: String,
}

#[derive(Debug, PartialEq, Serialize, Deserialize)]
struct EntityRow {
    id: u64,
    hp: u32,
}

const BT_META: u32 = 1;
const BT_ENTITY: u32 = 2;
/// A block type the test accept table does not know.
const BT_UNKNOWN: u32 = 9_999;

fn accept_known(block_type: u32) -> Option<u16> {
    match block_type {
        BT_META | BT_ENTITY => Some(1),
        _ => None,
    }
}

fn sample_blocks() -> Vec<Block> {
    let meta = Meta {
        tick: 42,
        name: "wave three".to_owned(),
    };
    let row = EntityRow { id: 7, hp: 30 };
    vec![
        block(BT_META, 1, &meta).expect("postcard metadata"),
        block(BT_ENTITY, 1, &row).expect("postcard entity"),
    ]
}

/// The container byte stream these blocks must decompress to.
fn container_stream(blocks: &[Block]) -> Vec<u8> {
    craft_stream(blocks, MAGIC, CONTAINER_VERSION)
}

/// A one-frame stream with the given preamble values, for damage shapes that
/// the encoder never produces.
fn craft_stream(blocks: &[Block], magic: u32, container_version: u16) -> Vec<u8> {
    let mut raw = Vec::new();
    raw.extend_from_slice(&magic.to_le_bytes());
    raw.extend_from_slice(&container_version.to_le_bytes());
    for block in blocks {
        raw.extend_from_slice(&block.block_type.to_le_bytes());
        raw.extend_from_slice(&block.version.to_le_bytes());
        raw.extend_from_slice(&(block.body.len() as u32).to_le_bytes());
        raw.extend_from_slice(&block.body);
    }
    raw
}

/// A checksummed one-frame stream: the only kind of image the decoder reads.
fn compress(raw: &[u8]) -> Vec<u8> {
    use std::io::Write as _;

    let mut encoder = zstd::stream::write::Encoder::new(Vec::new(), 3).expect("test compression");
    encoder.include_checksum(true).expect("test checksum flag");
    encoder.write_all(raw).expect("test write");
    encoder.finish().expect("test frame")
}

#[test]
fn encode_writes_the_documented_layout() {
    let blocks = sample_blocks();
    let bytes = encode(&blocks, 3).expect("encode");
    let raw = zstd::decode_all(bytes.as_slice()).expect("one zstd frame");

    // "CLN1" little-endian, then container version 1 little-endian.
    let mut expected = vec![0x31, 0x4E, 0x4C, 0x43, 0x01, 0x00];
    for block in &blocks {
        expected.extend_from_slice(&block.block_type.to_le_bytes());
        expected.extend_from_slice(&block.version.to_le_bytes());
        expected.extend_from_slice(&(block.body.len() as u32).to_le_bytes());
        expected.extend_from_slice(&block.body);
    }
    assert_eq!(
        raw, expected,
        "magic + version + (type, version, length, body)*"
    );
}

#[test]
fn encode_enables_the_zstd_content_checksum() {
    let bytes = encode(&sample_blocks(), 3).expect("encode");
    assert_eq!(
        bytes[..4],
        [0x28, 0xB5, 0x2F, 0xFD],
        "a standard zstd frame magic"
    );
    // Frame_Header_Descriptor bit 2 is the content checksum flag.
    assert_ne!(bytes[4] & 0x04, 0, "content checksum flag must be set");
}

#[test]
fn encode_is_deterministic() {
    let blocks = sample_blocks();
    let first = encode(&blocks, 3).expect("first encode");
    let second = encode(&blocks, 3).expect("second encode");
    assert_eq!(
        first, second,
        "same blocks and level must give the same bytes"
    );
}

#[test]
fn empty_container_roundtrips_to_no_blocks() {
    let bytes = encode(&[], 3).expect("encode");
    assert_eq!(decode(&bytes, accept_known), Ok(Vec::new()));
}

#[test]
fn roundtrip_preserves_blocks_and_order() {
    let blocks = sample_blocks();
    let bytes = encode(&blocks, 3).expect("encode");
    let decoded = decode(&bytes, accept_known).expect("decode");
    let expected: Vec<DecodedBlock> = blocks
        .iter()
        .map(|block| DecodedBlock {
            block_type: block.block_type,
            version: block.version,
            body: block.body.clone(),
        })
        .collect();
    assert_eq!(decoded, expected);
}

#[test]
fn block_constructor_serializes_the_body() {
    let meta = Meta {
        tick: 3,
        name: "a".to_owned(),
    };
    let built = block(BT_META, 4, &meta).expect("postcard");
    assert_eq!(built.block_type, BT_META);
    assert_eq!(built.version, 4);
    assert_eq!(built.body, postcard::to_stdvec(&meta).expect("postcard"));
}

#[test]
fn decode_typed_deserializes_a_body() {
    let meta = Meta {
        tick: 5,
        name: "wave".to_owned(),
    };
    let blocks = [block(BT_META, 1, &meta).expect("postcard")];
    let bytes = encode(&blocks, 3).expect("encode");
    let decoded = decode(&bytes, accept_known).expect("decode");
    let restored: Meta = decode_typed(&decoded[0]).expect("postcard");
    assert_eq!(restored, meta);
}

#[test]
fn decode_skips_unknown_types_and_newer_versions() {
    let body = block(BT_ENTITY, 1, &EntityRow { id: 1, hp: 2 })
        .expect("postcard")
        .body;
    let known = Block {
        block_type: BT_ENTITY,
        version: 1,
        body: body.clone(),
    };
    let unknown = Block {
        block_type: BT_UNKNOWN,
        ..known.clone()
    };
    struct SkipCase {
        label: &'static str,
        blocks: Vec<Block>,
        expected: Vec<(u32, u16)>,
    }
    let cases = [
        SkipCase {
            label: "older version",
            blocks: vec![Block {
                version: 0,
                ..known.clone()
            }],
            expected: vec![(BT_ENTITY, 0)],
        },
        SkipCase {
            label: "known version",
            blocks: vec![known.clone()],
            expected: vec![(BT_ENTITY, 1)],
        },
        SkipCase {
            label: "newer version",
            blocks: vec![Block {
                version: 2,
                ..known.clone()
            }],
            expected: vec![],
        },
        SkipCase {
            label: "unknown type",
            blocks: vec![unknown.clone()],
            expected: vec![],
        },
        SkipCase {
            label: "unknown type before a known block",
            blocks: vec![unknown, known],
            expected: vec![(BT_ENTITY, 1)],
        },
    ];
    for case in cases {
        let bytes = encode(&case.blocks, 3).expect("encode");
        let decoded = decode(&bytes, accept_known).expect("decode");
        let got: Vec<(u32, u16)> = decoded
            .iter()
            .map(|block| (block.block_type, block.version))
            .collect();
        assert_eq!(got, case.expected, "{}", case.label);
        assert!(
            decoded.iter().all(|block| block.body == body),
            "{}: accepted bodies must be intact",
            case.label
        );
    }
}

#[test]
fn decode_rejects_bad_magic() {
    let bytes = compress(&craft_stream(&[], 0x1234_5678, CONTAINER_VERSION));
    assert_eq!(
        decode(&bytes, accept_known),
        Err(DecodeError::BadMagic { got: 0x1234_5678 })
    );
}

#[test]
fn decode_rejects_other_container_versions() {
    for container_version in [0u16, 2] {
        let bytes = compress(&craft_stream(&[], MAGIC, container_version));
        assert_eq!(
            decode(&bytes, accept_known),
            Err(DecodeError::UnsupportedContainer {
                got: container_version
            })
        );
    }
}

#[test]
fn decode_rejects_truncated_input() {
    let short = compress(&[0x4E, 0x4C, 0x43]);
    assert_eq!(
        decode(&short, accept_known),
        Err(DecodeError::Truncated { at: 0, need: 6 })
    );

    let mut cut_header = craft_stream(&[], MAGIC, CONTAINER_VERSION);
    cut_header.extend_from_slice(&[0u8; 9]);
    assert_eq!(
        decode(&compress(&cut_header), accept_known),
        Err(DecodeError::Truncated { at: 6, need: 10 })
    );
}

#[test]
fn decode_rejects_a_body_length_past_the_end() {
    let blocks = [Block {
        block_type: BT_META,
        version: 1,
        body: vec![1, 2, 3],
    }];
    let mut raw = craft_stream(&blocks, MAGIC, CONTAINER_VERSION);
    // The length field follows the 6-byte preamble and the 6 bytes of type
    // and version.
    raw[12..16].copy_from_slice(&100u32.to_le_bytes());
    assert_eq!(
        decode(&compress(&raw), accept_known),
        Err(DecodeError::BodyOutOfBounds {
            at: 16,
            declared: 100,
            remaining: 3
        })
    );
}

#[test]
fn decode_rejects_a_stream_outside_the_zstd_frame() {
    assert!(matches!(
        decode(b"not a save", accept_known),
        Err(DecodeError::Zstd(_))
    ));
}

#[test]
fn decode_verifies_the_content_checksum() {
    let mut bytes = encode(&sample_blocks(), 3).expect("encode");
    // The frame ends with the 4-byte content checksum; the last byte is theirs.
    let last = bytes.len() - 1;
    bytes[last] ^= 0xFF;
    assert!(matches!(
        decode(&bytes, accept_known),
        Err(DecodeError::Zstd(_))
    ));
}

#[test]
fn decode_rejects_a_frame_without_the_content_checksum() {
    // A stock zstd encoder omits the checksum. Damage in such a frame decodes
    // to different data without any error, so it cannot be trusted.
    let unchecked = zstd::encode_all(container_stream(&sample_blocks()).as_slice(), 3)
        .expect("checksum-less frame");
    assert_eq!(unchecked[4] & 0x04, 0, "fixture: no checksum flag");
    assert_eq!(
        decode(&unchecked, accept_known),
        Err(DecodeError::MissingChecksum)
    );
}

#[test]
fn decode_ignores_data_after_the_frame() {
    let blocks = sample_blocks();
    let original = decode(&encode(&blocks, 3).expect("encode"), accept_known).expect("decode");

    // A second frame that carries valid block framing of its own.
    let mut injected_stream = Vec::new();
    for body in [[9u8; 3], [8u8; 3]] {
        injected_stream.extend_from_slice(&BT_ENTITY.to_le_bytes());
        injected_stream.extend_from_slice(&1u16.to_le_bytes());
        injected_stream.extend_from_slice(&(body.len() as u32).to_le_bytes());
        injected_stream.extend_from_slice(&body);
    }

    struct TailCase {
        label: &'static str,
        tail: Vec<u8>,
    }
    let cases = [
        TailCase {
            label: "a second frame",
            tail: zstd::encode_all(injected_stream.as_slice(), 3).expect("second frame"),
        },
        TailCase {
            label: "zero padding",
            tail: vec![0u8; 8],
        },
        TailCase {
            label: "junk bytes",
            tail: b"junk".to_vec(),
        },
    ];
    for case in cases {
        let mut image = encode(&blocks, 3).expect("encode");
        image.extend_from_slice(&case.tail);
        assert_eq!(
            decode(&image, accept_known),
            Ok(original.clone()),
            "{}: only the first frame is the save",
            case.label
        );
    }
}

#[test]
fn decode_stops_at_the_decompressed_size_cap() {
    let bytes = encode(&sample_blocks(), 3).expect("encode");
    let raw_len = zstd::decode_all(bytes.as_slice())
        .expect("decompress")
        .len();
    assert!(
        decode_with_limit(&bytes, raw_len, accept_known).is_ok(),
        "a stream exactly at the cap is accepted"
    );
    assert_eq!(
        decode_with_limit(&bytes, raw_len - 1, accept_known),
        Err(DecodeError::TooLarge { limit: raw_len - 1 })
    );
}

#[test]
fn decode_caps_the_accepted_block_count() {
    let minimal = Block {
        block_type: BT_ENTITY,
        version: 1,
        body: Vec::new(),
    };

    let at_limit = vec![minimal.clone(); MAX_BLOCKS];
    let bytes = compress(&container_stream(&at_limit));
    assert_eq!(
        decode(&bytes, accept_known)
            .expect("a stream exactly at the cap decodes")
            .len(),
        MAX_BLOCKS
    );

    let over_limit = vec![minimal; MAX_BLOCKS + 1];
    let bytes = compress(&container_stream(&over_limit));
    assert_eq!(
        decode(&bytes, accept_known),
        Err(DecodeError::TooManyBlocks { limit: MAX_BLOCKS })
    );
}

#[test]
fn skipped_blocks_do_not_count_toward_the_block_cap() {
    let mut blocks = vec![
        Block {
            block_type: BT_UNKNOWN,
            version: 1,
            body: Vec::new(),
        };
        MAX_BLOCKS + 1
    ];
    blocks.push(Block {
        block_type: BT_ENTITY,
        version: 1,
        body: vec![7],
    });
    let bytes = compress(&container_stream(&blocks));
    let decoded = decode(&bytes, accept_known).expect("skipped blocks are not counted");
    assert_eq!(decoded.len(), 1, "only the known block comes back");
}

#[test]
fn max_container_bytes_is_256_mib() {
    assert_eq!(MAX_CONTAINER_BYTES, 256 * 1024 * 1024);
}

#[test]
fn flipping_any_single_byte_never_changes_the_decoded_data() {
    let blocks = sample_blocks();
    let bytes = encode(&blocks, 3).expect("encode");
    let original_stream = container_stream(&blocks);
    let original_blocks = decode(&bytes, accept_known).expect("decode original");

    for offset in 0..bytes.len() {
        let mut damaged = bytes.clone();
        damaged[offset] ^= 0xFF;
        let Ok(decoded) = decode(&damaged, accept_known) else {
            continue;
        };
        let stream = zstd::decode_all(damaged.as_slice())
            .expect("a successful decode means the zstd layer accepted the stream");
        assert_eq!(
            stream, original_stream,
            "byte {offset} flipped: the decompressed stream changed"
        );
        assert_eq!(
            decoded, original_blocks,
            "byte {offset} flipped: the decoded blocks changed"
        );
    }
}

#[test]
fn truncating_anywhere_never_yields_data() {
    let blocks = sample_blocks();
    let bytes = encode(&blocks, 3).expect("encode");
    let original_stream = container_stream(&blocks);
    let original_blocks = decode(&bytes, accept_known).expect("decode original");

    for cut in 0..bytes.len() {
        let damaged = &bytes[..cut];
        let Ok(decoded) = decode(damaged, accept_known) else {
            continue;
        };
        let stream = zstd::decode_all(damaged)
            .expect("a successful decode means the zstd layer accepted the stream");
        assert_eq!(
            stream, original_stream,
            "truncated at {cut}: the decompressed stream changed"
        );
        assert_eq!(
            decoded, original_blocks,
            "truncated at {cut}: the decoded blocks changed"
        );
    }
}
