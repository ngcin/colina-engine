//! Terrain layer plane tests: degraded layers warn once instead of every
//! frame, and a node carrying both layer components resolves as a tile layer.

use std::collections::{BTreeMap, BTreeSet};

use serde_json::json;

use colina_engine::assets::{TextureBinding, TextureSlots};
use colina_engine::components::{TerrainCells, TerrainLayer, TileCells, TileLayer};
use colina_engine::data::{
    TerrainEntry, TerrainTileRef, TileSetEntry, TileSetSourceEntry, TileSetStore,
};
use colina_engine::edit::tile_layer_info;
use colina_engine::identity::{AssetGuid, EntityHandle};
use colina_engine::scene::{PrefabLibrary, SceneFile};
use colina_engine::EngineWorld;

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

fn blocking_terrain_tileset() -> TileSetEntry {
    let mut tiles = [None; 16];
    for (code, slot) in tiles.iter_mut().enumerate().skip(1) {
        *slot = Some(TerrainTileRef {
            source: 0,
            col: code as u8,
            row: 0,
        });
    }
    TileSetEntry {
        tile_size: [16, 16],
        solid: BTreeSet::new(),
        sources: vec![TileSetSourceEntry {
            texture: AssetGuid::parse(TEXTURE_GUID).expect("texture guid"),
            columns: 16,
            rows: 1,
        }],
        terrains: vec![
            TerrainEntry {
                id: 1,
                name: "Water".to_owned(),
                level: 0,
                blocking: true,
                tiles,
            },
            TerrainEntry {
                id: 2,
                name: "Dirt".to_owned(),
                level: 1,
                blocking: false,
                tiles,
            },
            TerrainEntry {
                id: 3,
                name: "Grass".to_owned(),
                level: 2,
                blocking: false,
                tiles,
            },
        ],
    }
}

fn terrain_scene(cells: &str) -> String {
    json!({
        "format": "colina",
        "version": 1,
        "kind": "scene",
        "next_local_id": 12,
        "nodes": [
            {
                "id": 10,
                "parent": null,
                "order": 0,
                "name": "Map",
                "components": {
                    "Transform": { "translation": [0, 0] },
                    "Tilemap": { "width": 4, "height": 2, "tile_size": 16 },
                },
            },
            {
                "id": 11,
                "parent": 10,
                "order": 0,
                "name": "Ground",
                "cells": cells,
                "components": {
                    "Transform": { "translation": [0, 0] },
                    "RenderOrder": { "layer": 0, "z": 0, "y_sort": false },
                    "TerrainLayer": { "tileset": TILESET_GUID, "collision": true },
                },
            },
        ],
    })
    .to_string()
}

fn tileset_world() -> EngineWorld {
    let mut world = EngineWorld::new();
    let mut entries = BTreeMap::new();
    entries.insert(
        AssetGuid::parse(TILESET_GUID).expect("tileset guid"),
        std::sync::Arc::new(blocking_terrain_tileset()),
    );
    world
        .world_mut()
        .insert_resource(TileSetStore::new(entries));
    world
}

/// The layer's row set (chunk index, sublayer, quad count) as the plane
/// exposes it this frame.
fn row_set(world: &EngineWorld) -> Vec<(u32, u16, u32)> {
    let tiles = world.tiles().expect("tile plane");
    let mut rows: Vec<(u32, u16, u32)> = tiles
        .rows()
        .iter()
        .map(|row| (row.chunk_index, row.sublayer, row.quad_count))
        .collect();
    rows.sort_unstable();
    rows
}

#[test]
fn a_broken_terrain_bake_warns_once_not_every_frame() {
    // The tileset loads but its source texture is absent from the texture
    // slots: the plan passes, every bake fails today.
    let mut world = tileset_world();
    world
        .spawn_scene_file(
            &terrain_scene("2x1;0;3;1;2x2;1"),
            AssetGuid::nil(),
            &PrefabLibrary::new(),
        )
        .expect("the scene loads");

    let mut total = 0usize;
    let mut first_rows: Option<Vec<(u32, u16, u32)>> = None;
    for frame in 0..6 {
        world.refresh_tiles();
        let rows = row_set(&world);
        if let Some(first) = &first_rows {
            assert_eq!(
                &rows, first,
                "frame {frame}: the row set must not change while the layer is degraded"
            );
        } else {
            first_rows = Some(rows.clone());
        }
        assert!(
            rows.is_empty(),
            "frame {frame}: a degraded layer bakes no rows"
        );
        let drained = world.drain_script_warnings();
        let terrain_lines = drained
            .iter()
            .filter(|line| line.contains("terrain layer") && line.contains("skipped"))
            .count();
        total += terrain_lines;
        if frame == 0 {
            assert!(
                terrain_lines >= 1,
                "the broken bake must warn at least once, got {drained:?}"
            );
        }
    }
    assert_eq!(
        total, 1,
        "the same broken bake must warn once, not once per frame"
    );
}

#[test]
fn a_terrain_tile_outside_the_loaded_atlas_grid_warns_once_not_every_frame() {
    // The texture loads with a 1 x 8 region list, but the tileset's terrain
    // tiles name columns up to 15: the plan passes, every bake fails today.
    let mut world = tileset_world();
    let mut slots = TextureSlots::new();
    slots.set_binding(
        AssetGuid::parse(TEXTURE_GUID).expect("texture guid"),
        TextureBinding::with_regions(1, vec![[0.0, 0.0, 1.0, 1.0]; 8]),
    );
    world.world_mut().insert_resource(slots);
    world
        .spawn_scene_file(
            &terrain_scene("2x1;0;3;1;2x2;1"),
            AssetGuid::nil(),
            &PrefabLibrary::new(),
        )
        .expect("the scene loads");

    let mut total = 0usize;
    let mut first_rows: Option<Vec<(u32, u16, u32)>> = None;
    for frame in 0..6 {
        world.refresh_tiles();
        let rows = row_set(&world);
        if let Some(first) = &first_rows {
            assert_eq!(
                &rows, first,
                "frame {frame}: the row set must not change while the layer is degraded"
            );
        } else {
            first_rows = Some(rows.clone());
        }
        assert!(
            rows.is_empty(),
            "frame {frame}: a degraded layer bakes no rows"
        );
        let drained = world.drain_script_warnings();
        total += drained
            .iter()
            .filter(|line| line.contains("terrain layer") && line.contains("skipped"))
            .count();
    }
    assert_eq!(
        total, 1,
        "a terrain tile outside the atlas grid must warn once, not once per frame"
    );
}

fn terrain(id: u16, level: u16, blocking: bool) -> TerrainEntry {
    let mut tiles = [None; 16];
    for (code, slot) in tiles.iter_mut().enumerate().skip(1) {
        *slot = Some(TerrainTileRef {
            source: 0,
            col: (code % 4) as u8,
            row: (code / 4) as u8,
        });
    }
    TerrainEntry {
        id,
        name: format!("Terrain {id}"),
        level,
        blocking,
        tiles,
    }
}

#[test]
fn a_node_with_both_layer_components_bakes_its_tile_layer_with_one_warning() {
    let scene = r#"{
        "format": "colina",
        "version": 1,
        "kind": "scene",
        "next_local_id": 3,
        "nodes": [
            {
                "id": 1,
                "parent": null,
                "order": 0,
                "name": "Map",
                "components": {
                    "Transform": {"translation": [0, 0]},
                    "Tilemap": {"width": 2, "height": 1, "tile_size": 16}
                }
            },
            {
                "id": 2,
                "parent": 1,
                "order": 0,
                "name": "Ground",
                "cells": "1;0",
                "components": {
                    "Transform": {"translation": [0, 0]},
                    "RenderOrder": {"layer": 0, "z": 0, "y_sort": false},
                    "TileLayer": {"tileset": "0193c0de-0000-7000-8000-0000000000a1", "collision": false},
                    "TerrainLayer": {"tileset": "0193c0de-0000-7000-8000-0000000000a1", "collision": true}
                }
            }
        ]
    }"#;
    let file = SceneFile::from_json_str(scene).expect("the dual-layer scene parses");
    let (mut world, report) = EngineWorld::from_scene_document(
        file,
        colina_engine::DEFAULT_SEED,
        u32::MAX,
        &PrefabLibrary::new(),
    )
    .expect("the dual-layer scene loads");
    assert_eq!(
        report.warnings.len(),
        1,
        "exactly one warning for the dual-layer node: {:?}",
        report.warnings
    );
    assert!(
        report.warnings[0].contains("node 2")
            && report.warnings[0].contains("TerrainLayer")
            && report.warnings[0].contains("tile layer wins"),
        "the warning names the node and says the tile layer wins: {:?}",
        report.warnings
    );

    // Give the world the tileset and the texture so a display is possible.
    let mut entries = BTreeMap::new();
    entries.insert(
        AssetGuid::parse(TILESET_GUID).expect("tileset guid"),
        std::sync::Arc::new(TileSetEntry {
            tile_size: [16, 16],
            solid: BTreeSet::new(),
            sources: vec![TileSetSourceEntry {
                texture: AssetGuid::parse(TEXTURE_GUID).expect("texture guid"),
                columns: 4,
                rows: 4,
            }],
            terrains: vec![terrain(1, 0, true)],
        }),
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

    loop {
        world.refresh_tiles();
        if world.tiles().is_none_or(|tiles| tiles.pending_dirty() == 0) {
            break;
        }
    }
    let tiles = world.tiles().expect("plane");
    assert!(!tiles.rows().is_empty(), "the tile layer bakes chunk rows");
    assert!(tiles.quad_count() > 0, "the tile layer bakes tile quads");
    assert!(
        world.drain_script_warnings().is_empty(),
        "refresh adds no warnings after the one load warning"
    );

    let ground = world
        .world()
        .iter_entities()
        .find(|entity| entity.get::<TileLayer>().is_some())
        .expect("the layer entity")
        .id();
    assert!(world.world().get::<TileCells>(ground).is_some());
    assert!(world.world().get::<TerrainCells>(ground).is_none());
    assert!(world.world().get::<TerrainLayer>(ground).is_some());

    let handle = EntityHandle::Runtime(colina_engine::EntityId::from_entity(ground));
    let info = tile_layer_info(world.world(), handle).expect("layer info");
    assert_eq!(info.kind, "tile");
    assert_eq!(info.cells.as_deref(), Some("1;0"));
    assert!(
        info.derived > 0,
        "the tile layer shows its baked derived count"
    );
}
