//! Tile plane timing probe: the first fill of a 512 x 512 full single-layer
//! map, exercised through the public `EngineWorld` API.

use std::collections::{BTreeMap, BTreeSet};

use bevy_ecs::prelude::ChildOf;
use glam::Vec2;

use colina_engine::assets::{TextureBinding, TextureSlots};
use colina_engine::components::{TerrainCells, TerrainLayer, TileCells, TileLayer, Tilemap};
use colina_engine::data::{
    TerrainEntry, TerrainTileRef, TileSetEntry, TileSetSourceEntry, TileSetStore,
};
use colina_engine::identity::{AssetGuid, OrderSerial};
use colina_engine::ordering::RenderOrder;
use colina_engine::transform::{GlobalTransform, LocalTransform};
use colina_engine::{EngineWorld, TILE_CHUNK_BUDGET};

const TILESET_GUID: &str = "0193c0de-0000-7000-8000-0000000000a1";
const TEXTURE_GUID: &str = "0193c0de-0000-7000-8000-0000000000b1";

fn grid_uvs(columns: u32, rows: u32) -> Vec<[f32; 4]> {
    let mut uvs = Vec::new();
    for row in 0..rows {
        for col in 0..columns {
            uvs.push([
                col as f32 / columns as f32,
                row as f32 / rows as f32,
                (col + 1) as f32 / columns as f32,
                (row + 1) as f32 / rows as f32,
            ]);
        }
    }
    uvs
}

fn fixture(width: u32, height: u32, cells: Vec<u32>) -> EngineWorld {
    let mut world = EngineWorld::new();
    let entry = TileSetEntry {
        tile_size: [16, 16],
        solid: BTreeSet::new(),
        sources: vec![TileSetSourceEntry {
            texture: AssetGuid::parse(TEXTURE_GUID).expect("texture guid"),
            columns: 4,
            rows: 4,
        }],
        terrains: Vec::new(),
    };
    let mut entries = BTreeMap::new();
    entries.insert(
        AssetGuid::parse(TILESET_GUID).expect("tileset guid"),
        std::sync::Arc::new(entry),
    );
    world
        .world_mut()
        .insert_resource(TileSetStore::new(entries));
    let mut slots = TextureSlots::new();
    slots.set_binding(
        AssetGuid::parse(TEXTURE_GUID).expect("texture guid"),
        TextureBinding::with_regions(1, grid_uvs(4, 4)),
    );
    world.world_mut().insert_resource(slots);

    let map_local = LocalTransform::from_translation(Vec2::new(10.0, 20.0));
    let map = world
        .world_mut()
        .spawn((
            Tilemap {
                width,
                height,
                tile_size: 16,
            },
            map_local,
            GlobalTransform::from_local(map_local),
            RenderOrder {
                layer: 0,
                z: 0,
                y_sort: false,
            },
            OrderSerial(1),
        ))
        .id();
    let layer_local = LocalTransform::default();
    world.world_mut().spawn((
        TileLayer {
            tileset: TILESET_GUID.to_owned(),
            collision: false,
        },
        TileCells(cells),
        layer_local,
        GlobalTransform::from_local(layer_local),
        RenderOrder {
            layer: 0,
            z: 0,
            y_sort: false,
        },
        OrderSerial(2),
        ChildOf(map),
    ));
    world
}

#[test]
#[ignore = "timing probe; run with --ignored --nocapture"]
fn first_fill_512_full_map_timing() {
    let cells = vec![1u32; 512 * 512];
    let mut world = fixture(512, 512, cells);
    let started = std::time::Instant::now();
    world.refresh_tiles();
    let first = started.elapsed();
    let mut frames = 1u32;
    while world.tiles().expect("tile plane").pending_dirty() > 0 {
        world.refresh_tiles();
        frames += 1;
    }
    let elapsed = started.elapsed();
    let tiles = world.tiles().expect("tile plane");
    eprintln!(
        "tile first fill 512x512 full map: first frame {:.3} ms, {frames} frames, total {:.3} ms ({} rows, {} quads)",
        first.as_secs_f64() * 1000.0,
        elapsed.as_secs_f64() * 1000.0,
        tiles.len(),
        tiles.quad_count()
    );
    assert_eq!(
        frames,
        32 * 32 / TILE_CHUNK_BUDGET as u32,
        "the first fill respects the per-frame chunk budget"
    );
    assert_eq!(tiles.len(), 32 * 32, "every 16x16 chunk has a row");
    assert_eq!(tiles.quad_count(), 512 * 512, "every cell bakes a quad");
}

/// First layout of a 512 x 512 single-terrain layer over the 513 x 513 display
/// grid, spread over the 4-chunk frame budget: 33 x 33 = 1089 display chunks
/// and 273 frames.
#[test]
#[ignore = "timing probe; run with --ignored --nocapture"]
fn first_fill_512_terrain_layer_timing() {
    let mut tiles = [None; 16];
    for (code, slot) in tiles.iter_mut().enumerate().skip(1) {
        *slot = Some(TerrainTileRef {
            source: 0,
            col: (code % 4) as u8,
            row: (code / 4) as u8,
        });
    }
    let entry = TileSetEntry {
        tile_size: [16, 16],
        solid: BTreeSet::new(),
        sources: vec![TileSetSourceEntry {
            texture: AssetGuid::parse(TEXTURE_GUID).expect("texture guid"),
            columns: 4,
            rows: 4,
        }],
        terrains: vec![TerrainEntry {
            id: 1,
            name: "Grass".to_owned(),
            level: 0,
            blocking: false,
            tiles,
        }],
    };
    let mut world = EngineWorld::new();
    let mut entries = BTreeMap::new();
    entries.insert(
        AssetGuid::parse(TILESET_GUID).expect("tileset guid"),
        std::sync::Arc::new(entry),
    );
    world
        .world_mut()
        .insert_resource(TileSetStore::new(entries));
    let mut slots = TextureSlots::new();
    slots.set_binding(
        AssetGuid::parse(TEXTURE_GUID).expect("texture guid"),
        TextureBinding::with_regions(1, grid_uvs(4, 4)),
    );
    world.world_mut().insert_resource(slots);
    let map_local = LocalTransform::default();
    let map = world
        .world_mut()
        .spawn((
            Tilemap {
                width: 512,
                height: 512,
                tile_size: 16,
            },
            map_local,
            GlobalTransform::from_local(map_local),
            RenderOrder {
                layer: 0,
                z: 0,
                y_sort: false,
            },
            OrderSerial(1),
        ))
        .id();
    world.world_mut().spawn((
        TerrainLayer {
            tileset: TILESET_GUID.to_owned(),
            collision: false,
        },
        TerrainCells(vec![1u16; 512 * 512]),
        LocalTransform::default(),
        GlobalTransform::default(),
        RenderOrder {
            layer: 0,
            z: 0,
            y_sort: false,
        },
        OrderSerial(2),
        ChildOf(map),
    ));
    let started = std::time::Instant::now();
    world.refresh_tiles();
    let first = started.elapsed();
    let mut frames = 1u32;
    while world.tiles().expect("tile plane").pending_dirty() > 0 {
        world.refresh_tiles();
        frames += 1;
    }
    let elapsed = started.elapsed();
    let plane = world.tiles().expect("tile plane");
    eprintln!(
        "terrain first layout 512x512 one level: first frame {:.3} ms, {frames} frames, total {:.3} ms ({} rows, {} quads)",
        first.as_secs_f64() * 1000.0,
        elapsed.as_secs_f64() * 1000.0,
        plane.len(),
        plane.quad_count()
    );
    assert_eq!(frames, 1089 / TILE_CHUNK_BUDGET as u32 + 1);
    assert_eq!(plane.len(), 33 * 33, "every 16x16 display chunk has a row");
    assert_eq!(plane.quad_count(), 513 * 513, "every display cell draws");
}
