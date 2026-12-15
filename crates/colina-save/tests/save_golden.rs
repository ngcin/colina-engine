//! Save-container serialization: one test file on two hosts — native
//! `cargo test` and wasm via wasm-bindgen-test (Node). Native compares the
//! encoded bytes against the fixture recorded from a deterministic in-memory
//! input (regenerated natively only); wasm checks two encodes on the same host
//! agree and can still decode the fixture.

#[cfg(not(target_arch = "wasm32"))]
use std::path::{Path, PathBuf};

// One test file, two hosts: native `cargo test` and wasm via wasm-bindgen-test (Node).
#[cfg(not(target_arch = "wasm32"))]
use core::prelude::v1::test;
#[cfg(target_arch = "wasm32")]
use wasm_bindgen_test::wasm_bindgen_test as test;

use colina_save::{block, decode, decode_typed, encode, Block, DecodedBlock};
use serde::{Deserialize, Serialize};

/// Compile-time copy: the tests do no file IO, only regeneration writes.
const GOLDEN: &[u8] = include_bytes!("fixtures/save_v1.bin");

/// The zstd level the fixture is recorded with.
const GOLDEN_LEVEL: i32 = 3;

const BT_META: u32 = 1;
const BT_ENTITIES: u32 = 2;
const BT_ECONOMY: u32 = 3;
/// A block type the accept table does not know.
const BT_UNKNOWN: u32 = 9_001;

fn accept_known(block_type: u32) -> Option<u16> {
    match block_type {
        BT_META | BT_ENTITIES | BT_ECONOMY => Some(1),
        _ => None,
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
struct MetaBlock {
    tick: u64,
    seed: u64,
    name: String,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
struct EntityRow {
    id: u64,
    px: f32,
    py: f32,
    hp: f32,
    kind: u16,
    counters: [u64; 3],
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
struct EntitiesBlock {
    rows: Vec<EntityRow>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
struct EconomyBlock {
    balances: Vec<u64>,
    totals: Vec<u64>,
}

/// The fixed input the fixture is recorded from.
struct FixtureInput {
    meta: MetaBlock,
    entities: EntitiesBlock,
    economy: EconomyBlock,
}

/// Counter-based generator: the same seed gives the same values on every host,
/// and no entropy source is involved, so the fixture stays reproducible.
struct Generator(u64);

impl Generator {
    fn next(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        self.0
    }

    /// A finite fraction in `[1.0, 2.0)`: the range keeps generated floats away
    /// from NaN and infinities, and their bits do not depend on the host.
    fn unit(&mut self) -> f32 {
        let mantissa = (self.next() >> 40) as u32 & 0x00FF_FFFF;
        1.0 + (mantissa as f32) / 16_777_216.0
    }
}

fn fixture_input() -> FixtureInput {
    let mut generator = Generator(0x5EED_5EED);
    let rows = (0..12)
        .map(|index| EntityRow {
            id: index + 1,
            px: generator.unit(),
            py: generator.unit(),
            hp: generator.unit() * 100.0,
            kind: (generator.next() % 8) as u16,
            counters: [
                generator.next() % 1_000,
                generator.next() % 1_000,
                generator.next() % 1_000,
            ],
        })
        .collect();
    let entities = EntitiesBlock { rows };
    let economy = EconomyBlock {
        balances: (0..8).map(|_| generator.next() % 100_000).collect(),
        totals: (0..3).map(|_| generator.next() % 1_000_000).collect(),
    };
    let meta = MetaBlock {
        tick: 900,
        seed: 0x5EED_5EED,
        name: "golden wave".to_owned(),
    };
    FixtureInput {
        meta,
        entities,
        economy,
    }
}

/// The fixture block stream: three blocks the accept table knows, then two it
/// must skip — an unknown block type and a known type at a newer version.
fn fixture_blocks(input: &FixtureInput) -> Vec<Block> {
    vec![
        block(BT_META, 1, &input.meta).expect("postcard metadata"),
        Block {
            block_type: BT_UNKNOWN,
            version: 1,
            body: vec![0xAB; 16],
        },
        block(BT_ENTITIES, 1, &input.entities).expect("postcard entities"),
        block(BT_ECONOMY, 1, &input.economy).expect("postcard economy"),
        block(BT_ENTITIES, 2, &input.entities).expect("postcard entities v2"),
    ]
}

fn fixture_bytes(input: &FixtureInput) -> Vec<u8> {
    encode(&fixture_blocks(input), GOLDEN_LEVEL).expect("the fixture input must encode")
}

fn accepted_block(blocks: &[DecodedBlock], block_type: u32) -> &DecodedBlock {
    blocks
        .iter()
        .find(|block| block.block_type == block_type)
        .unwrap_or_else(|| panic!("the fixture must carry an accepted block of type {block_type}"))
}

#[test]
fn encoded_fixture_matches_the_recorded_bytes() {
    let bytes = fixture_bytes(&fixture_input());
    #[cfg(not(target_arch = "wasm32"))]
    assert_eq!(
        bytes, GOLDEN,
        "the encoded fixture changed; re-record it natively and record the reason:\n\
         cargo test -p colina-save --test save_golden -- --ignored regenerate_golden"
    );
    #[cfg(target_arch = "wasm32")]
    assert_eq!(
        bytes,
        fixture_bytes(&fixture_input()),
        "two wasm encodes on the same host must agree"
    );
}

#[test]
fn decoding_the_fixture_returns_the_accepted_blocks_in_stream_order() {
    let input = fixture_input();
    let expected = vec![
        block(BT_META, 1, &input.meta).expect("postcard metadata"),
        block(BT_ENTITIES, 1, &input.entities).expect("postcard entities"),
        block(BT_ECONOMY, 1, &input.economy).expect("postcard economy"),
    ];
    let expected: Vec<DecodedBlock> = expected
        .into_iter()
        .map(|block| DecodedBlock {
            block_type: block.block_type,
            version: block.version,
            body: block.body,
        })
        .collect();
    let decoded = decode(GOLDEN, accept_known).expect("the fixture must decode");
    assert_eq!(
        decoded, expected,
        "the unknown type and the newer version are skipped, the rest keeps stream order"
    );
}

#[test]
fn typed_roundtrip_restores_the_recorded_values() {
    let input = fixture_input();
    let decoded = decode(GOLDEN, accept_known).expect("the fixture must decode");
    let meta: MetaBlock = decode_typed(accepted_block(&decoded, BT_META)).expect("typed meta");
    let entities: EntitiesBlock =
        decode_typed(accepted_block(&decoded, BT_ENTITIES)).expect("typed entities");
    let economy: EconomyBlock =
        decode_typed(accepted_block(&decoded, BT_ECONOMY)).expect("typed economy");
    assert_eq!(meta, input.meta);
    assert_eq!(entities, input.entities);
    assert_eq!(economy, input.economy);
}

#[cfg(not(target_arch = "wasm32"))]
fn fixture_path() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/save_v1.bin")
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
#[ignore = "regenerates tests/fixtures/save_v1.bin (native only)"]
fn regenerate_golden() {
    let bytes = fixture_bytes(&fixture_input());
    let path = fixture_path();
    std::fs::write(&path, &bytes).unwrap_or_else(|err| panic!("write {}: {err}", path.display()));
    println!("wrote {} ({} bytes)", path.display(), bytes.len());
}
