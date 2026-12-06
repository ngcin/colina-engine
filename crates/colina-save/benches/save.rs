//! Save roundtrip microbench: the judged operating point is a raw postcard
//! payload of at least 10 MiB, encoded at zstd level 3, decoded and
//! deserialized back into typed values (in memory).
//!
//! The payload lives here, never in product code: the container ships no save
//! schema. Run through `tools/bench-save.sh`, which gates the `roundtrip_l3`
//! median below 100 ms and checks the rest of the group as side evidence.

use std::hint::black_box;
use std::time::Duration;

use colina_save::{block, decode, decode_typed, encode, Block};
use criterion::{criterion_group, criterion_main, Criterion};
use serde::{Deserialize, Serialize};

/// The gate payload: the raw postcard encoding is at least this value. The
/// setup assertion guards against silent shrinkage.
const TARGET_BYTES: usize = 10 * 1024 * 1024;

const BT_ENTITIES: u32 = 1;
const BT_ECONOMY: u32 = 2;
const BT_META: u32 = 3;

fn accept_known(block_type: u32) -> Option<u16> {
    match block_type {
        BT_ENTITIES | BT_ECONOMY | BT_META => Some(1),
        _ => None,
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
struct EntityRow {
    id: u64,
    px: f32,
    py: f32,
    vx: f32,
    vy: f32,
    hp: f32,
    kind: u16,
    flags: u32,
    counters: [u64; 4],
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

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
struct MetaBlock {
    tick: u64,
    seed: u64,
    name: String,
}

/// Counter-based generator: the same seed gives the same payload, so runs are
/// comparable and a rerun does not silently change the workload.
struct Generator(u64);

impl Generator {
    fn new(seed: u64) -> Self {
        Self(seed | 1)
    }

    fn next(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        self.0
    }

    /// A finite fraction in `[1.0, 2.0)`: away from NaN and infinities, and
    /// cheap to derive from an integer word.
    fn unit(&mut self) -> f32 {
        let mantissa = (self.next() >> 40) as u32 & 0x00FF_FFFF;
        1.0 + (mantissa as f32) / 16_777_216.0
    }
}

fn generate_n(rows: usize, seed: u64) -> (EntitiesBlock, EconomyBlock, MetaBlock) {
    let mut generator = Generator::new(seed);
    let rows = (0..rows)
        .map(|index| EntityRow {
            id: index as u64 + 1,
            px: generator.unit(),
            py: generator.unit(),
            vx: generator.unit(),
            vy: generator.unit(),
            hp: generator.unit(),
            kind: (generator.next() % 64) as u16,
            flags: (generator.next() >> 32) as u32,
            counters: [
                generator.next() >> 11,
                generator.next() >> 11,
                generator.next() >> 11,
                generator.next() >> 11,
            ],
        })
        .collect();
    let economy = EconomyBlock {
        balances: (0..100_000).map(|_| generator.next() >> 11).collect(),
        totals: (0..25_000).map(|_| generator.next() >> 11).collect(),
    };
    let meta = MetaBlock {
        tick: 123_456_789,
        seed,
        name: "save-bench".to_owned(),
    };
    (EntitiesBlock { rows }, economy, meta)
}

fn raw_len(entities: &EntitiesBlock, economy: &EconomyBlock, meta: &MetaBlock) -> usize {
    postcard::to_stdvec(entities)
        .expect("entity serialization (setup)")
        .len()
        + postcard::to_stdvec(economy)
            .expect("economy serialization (setup)")
            .len()
        + postcard::to_stdvec(meta)
            .expect("metadata serialization (setup)")
            .len()
}

/// Generate a payload whose raw postcard encoding reaches `target_bytes`,
/// growing the row count by projection until the gate size is met.
fn generate(target_bytes: usize, seed: u64) -> (EntitiesBlock, EconomyBlock, MetaBlock) {
    // First estimate from the dominant row width, then project from the
    // measured size; the integer arithmetic keeps the row count reproducible.
    let mut rows = target_bytes / 65;
    loop {
        let (entities, economy, meta) = generate_n(rows, seed);
        let size = raw_len(&entities, &economy, &meta);
        if size >= target_bytes {
            return (entities, economy, meta);
        }
        rows = (rows * (target_bytes + target_bytes / 20) / size.max(1)).max(rows + 1);
    }
}

fn setup() -> (Vec<Block>, EntitiesBlock) {
    let (entities, economy, meta) = generate(TARGET_BYTES, 0x5EED_5EED);
    let raw_bytes = raw_len(&entities, &economy, &meta);
    assert!(
        raw_bytes >= TARGET_BYTES,
        "payload below the gate size: {raw_bytes} < {TARGET_BYTES}"
    );
    let blocks = vec![
        block(BT_ENTITIES, 1, &entities).expect("entity block (setup)"),
        block(BT_ECONOMY, 1, &economy).expect("economy block (setup)"),
        block(BT_META, 1, &meta).expect("metadata block (setup)"),
    ];
    eprintln!("save-bench: raw payload {raw_bytes} bytes (gate >= {TARGET_BYTES})");
    (blocks, entities)
}

/// Encode, decode, then deserialize the largest block back into typed values.
fn roundtrip(blocks: &[Block], level: i32) -> usize {
    let bytes = encode(blocks, level).expect("encode (bench)");
    let decoded = decode(&bytes, accept_known).expect("decode (bench)");
    let entities = decoded
        .iter()
        .find(|block| block.block_type == BT_ENTITIES)
        .expect("the entity block must survive the round trip");
    let restored: EntitiesBlock = decode_typed(entities).expect("typed entities (bench)");
    assert!(
        restored.rows.len() > 1,
        "the entity block must restore its rows"
    );
    black_box(restored.rows.len()) + black_box(bytes.len()) + black_box(decoded.len())
}

fn bench_save(c: &mut Criterion) {
    let mut group = c.benchmark_group("save");
    // 30 samples x at least one iteration: the round trip is tens of
    // milliseconds, and a 3 s window still yields 30 samples.
    group.sample_size(30);
    group.warm_up_time(Duration::from_millis(1_000));
    group.measurement_time(Duration::from_millis(3_000));

    let (blocks, entities) = setup();

    // Judged operating point: zstd level 3 is the engine-pinned level.
    group.bench_function("roundtrip_l3", |bencher| {
        bencher.iter(|| roundtrip(&blocks, 3));
    });
    // Side evidence: level 1 trades ratio for speed.
    group.bench_function("roundtrip_l1", |bencher| {
        bencher.iter(|| roundtrip(&blocks, 1));
    });

    // Decomposition: encode only, decode only, and raw postcard serialization.
    group.bench_function("encode_only_l3", |bencher| {
        bencher.iter(|| black_box(encode(&blocks, 3).expect("encode (bench)").len()));
    });
    let encoded_l3 = encode(&blocks, 3).expect("encode (setup)");
    group.bench_function("decode_only_l3", |bencher| {
        bencher.iter(|| {
            let decoded = decode(&encoded_l3, accept_known).expect("decode (bench)");
            black_box(decoded.len())
        });
    });
    group.bench_function("postcard_only_entities", |bencher| {
        bencher.iter(|| {
            black_box(
                postcard::to_stdvec(&entities)
                    .expect("entity serialization (bench)")
                    .len(),
            )
        });
    });
    group.finish();
}

criterion_group!(benches, bench_save);
criterion_main!(benches);
