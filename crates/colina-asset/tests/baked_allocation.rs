//! Allocation bound of the baked decoder on a hostile region table.
//!
//! This test binary owns a global allocator that counts live bytes, so it must
//! stay the only test here: a concurrent test would be counted as well.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering};

use colina_asset::baked::{BLOCK_TYPE, SINGLE_VERSION};
use colina_asset::{decode_baked, BakedError, TextureRegion, MAX_REGIONS};
use serde::Serialize;

struct CountingAllocator;

static LIVE: AtomicUsize = AtomicUsize::new(0);
static PEAK: AtomicUsize = AtomicUsize::new(0);

// unsafe-reason: a counting wrapper around the system allocator; every op
// forwards to System and only adjusts atomic byte counters.
unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let pointer = System.alloc(layout);
        if !pointer.is_null() {
            let live = LIVE.fetch_add(layout.size(), Ordering::SeqCst) + layout.size();
            PEAK.fetch_max(live, Ordering::SeqCst);
        }
        pointer
    }

    // unsafe-reason: forwards to the system deallocator after the counter drops.
    unsafe fn dealloc(&self, pointer: *mut u8, layout: Layout) {
        LIVE.fetch_sub(layout.size(), Ordering::SeqCst);
        System.dealloc(pointer, layout);
    }
}

#[global_allocator]
static ALLOCATOR: CountingAllocator = CountingAllocator;

/// The wire shape of a v2 block body, written by hand so the test can declare
/// a region table far above the cap while the body itself stays under the
/// container cap.
#[derive(Serialize)]
struct HostileBody {
    width: u32,
    height: u32,
    filter: u8,
    rgba: Vec<u8>,
    regions: Vec<TextureRegion>,
}

/// Three million all-zero regions: 12 MB on the wire, well inside the 20 MiB
/// container cap.
const HOSTILE_REGIONS: usize = 3_000_000;

/// Live-heap bound for one decode. Before the region cap the decoded table
/// alone materializes 48 MiB, and its last growth holds 32 MiB and 64 MiB of
/// capacity at once, so the decode peaks above 100 MiB together with the
/// decompressed stream and the block body copy. With the cap the table stops
/// at 64 Ki rows (1 MiB) and the stream plus body dominate, below 48 MiB.
/// 64 MiB sits above the fixed peak and well below the unfixed one.
const DECODE_HEAP_BOUND: usize = 64 * 1024 * 1024;

#[test]
fn a_region_table_over_the_cap_is_refused_with_a_bounded_heap() {
    let bytes = {
        let regions = vec![
            TextureRegion {
                x: 0,
                y: 0,
                width: 0,
                height: 0,
            };
            HOSTILE_REGIONS
        ];
        let body = HostileBody {
            width: 1,
            height: 1,
            filter: 0,
            rgba: vec![0, 0, 0, 255],
            regions,
        };
        let block = colina_save::block(BLOCK_TYPE, SINGLE_VERSION, &body).expect("block");
        drop(body);
        colina_save::encode(&[block], 3).expect("encode")
    };

    let baseline = LIVE.load(Ordering::SeqCst);
    PEAK.store(baseline, Ordering::SeqCst);
    let result = decode_baked(&bytes);
    let peak = PEAK.load(Ordering::SeqCst).saturating_sub(baseline);

    match result {
        Err(BakedError::BadShape(text)) => {
            assert!(text.contains(&MAX_REGIONS.to_string()), "{text}");
        }
        other => panic!("a region table over the cap must be refused, got {other:?}"),
    }
    assert!(
        peak < DECODE_HEAP_BOUND,
        "decode kept {peak} live bytes, above the {DECODE_HEAP_BOUND}-byte bound"
    );
}
