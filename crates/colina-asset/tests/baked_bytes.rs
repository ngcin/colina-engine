//! Cross-host bake determinism: three synthetic bake jobs must produce the
//! same `.baked` bytes on native and on wasm (Node).
//!
//! The fixtures under `tests/fixtures/` were recorded natively and are
//! checked in; the same test runs on both hosts and compares byte for byte.
//! The zstd frame and the container checksum are part of the output, so a
//! divergence in either host's compressor or serialization fails here.
//!
//! Regenerate (native only, never from wasm), when the bake format changes:
//!   cargo test -p colina-asset --test baked_bytes -- --ignored record_fixtures

#[cfg(not(target_arch = "wasm32"))]
use core::prelude::v1::test;
#[cfg(target_arch = "wasm32")]
use wasm_bindgen_test::wasm_bindgen_test as test;

use colina_asset::{bake_pack_from, bake_texture, PackMemberInput};

/// Encode one RGBA8 test PNG; `pixels` is row-major.
fn png(width: u32, height: u32, pixels: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    {
        let mut encoder = png::Encoder::new(&mut out, width, height);
        encoder.set_color(png::ColorType::Rgba);
        encoder.set_depth(png::BitDepth::Eight);
        let mut writer = encoder.write_header().expect("write header");
        writer.write_image_data(pixels).expect("write pixels");
        writer.finish().expect("finish PNG");
    }
    out
}

/// The 2x2 image every single-image case bakes: blue, red, yellow,
/// transparent.
fn single() -> Vec<u8> {
    png(
        2,
        2,
        &[
            54, 138, 221, 255, // blue
            226, 75, 74, 255, // red
            255, 211, 61, 255, // yellow
            0, 0, 0, 0, // transparent
        ],
    )
}

/// The two pack members and their settings: a 2x2 solid red and a 1x1 solid
/// green, both nearest and unsliced.
fn pack_members() -> (Vec<PackMemberInput>, Vec<Vec<u8>>) {
    let red = png(2, 2, &[255, 0, 0, 255].repeat(4));
    let green = png(1, 1, &[0, 255, 0, 255]);
    let member = |ordinal: u128| PackMemberInput {
        guid: format!("00000000-0000-7000-8000-{ordinal:012}"),
        filter: "nearest".to_owned(),
        columns: None,
        rows: None,
    };
    (vec![member(1), member(2)], vec![red, green])
}

const SINGLE: &[u8] = include_bytes!("fixtures/baked_single_v2.bin");
const GRID: &[u8] = include_bytes!("fixtures/baked_grid_v2.bin");
const PACK: &[u8] = include_bytes!("fixtures/baked_pack_v3.bin");

/// Rewrite the three fixtures from the native build. Ignored by default: a
/// fixture changes only when the bake format changes, never to make a red
/// comparison green. Recording runs natively only; the wasm copy is an
/// ignored no-op so both harnesses list it.
#[test]
#[ignore]
fn record_fixtures() {
    record_fixtures_native();
}

#[cfg(not(target_arch = "wasm32"))]
fn record_fixtures_native() {
    let (settings, pngs) = pack_members();
    let pack = bake_pack_from(&settings, &pngs).expect("pack");
    for (name, bytes) in [
        (
            "baked_single_v2.bin",
            bake_texture(&single(), "nearest", None, None).expect("single"),
        ),
        (
            "baked_grid_v2.bin",
            bake_texture(&single(), "linear", Some(2), Some(1)).expect("grid"),
        ),
        ("baked_pack_v3.bin", pack),
    ] {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures")
            .join(name);
        std::fs::write(&path, &bytes).expect("write fixture");
        eprintln!("recorded {} ({} bytes)", path.display(), bytes.len());
    }
}

#[cfg(target_arch = "wasm32")]
fn record_fixtures_native() {
    // Fixtures are recorded natively; nothing to write on wasm.
}

#[test]
fn a_single_image_bakes_to_the_same_bytes_on_every_host() {
    assert_eq!(
        bake_texture(&single(), "nearest", None, None).expect("single"),
        SINGLE
    );
}

#[test]
fn a_grid_sliced_image_bakes_to_the_same_bytes_on_every_host() {
    assert_eq!(
        bake_texture(&single(), "linear", Some(2), Some(1)).expect("grid"),
        GRID
    );
}

#[test]
fn a_pack_bakes_to_the_same_bytes_on_every_host() {
    let (settings, pngs) = pack_members();
    assert_eq!(bake_pack_from(&settings, &pngs).expect("pack"), PACK);
}
