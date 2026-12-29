//! Read-only tilemap script surface (`engine.tile.blocked` / `engine.tile.size`),
//! the panel-layer viewport query (`engine.ui.viewport`), and the tile set
//! store carried across a scene switch.

use std::collections::BTreeMap;
use std::sync::Arc;

use serde_json::json;

use colina_binding::{AppSim, STEP};
use colina_engine::{
    AssetGuid, EngineWorld, PrefabLibrary, SceneFile, SceneStore, TextureBinding, TextureSlots,
    TileSetEntry, TileSetSourceEntry, TileSetStore, UiViewport, DEFAULT_SEED,
};

const TILESET_GUID: &str = "0193c0de-0000-7000-8000-000000000001";
const OTHER_TILESET_GUID: &str = "0193c0de-0000-7000-8000-000000000002";
const NIL_GUID: &str = "00000000-0000-0000-0000-000000000000";
const TEXTURE_GUID: &str = "0193c0de-0000-7000-8000-0000000000b1";

fn scene_json(nodes: Vec<serde_json::Value>) -> String {
    json!({
        "format": "colina",
        "version": 1,
        "kind": "scene",
        "next_local_id": 20,
        "nodes": nodes,
    })
    .to_string()
}

fn tilemap_scene() -> String {
    scene_json(vec![
        json!({
            "id": 10,
            "parent": null,
            "order": 0,
            "name": "Map",
            "components": {
                "Transform": { "translation": [0, 0] },
                "Tilemap": { "width": 4, "height": 2, "tile_size": 16 },
            },
        }),
        json!({
            "id": 11,
            "parent": 10,
            "order": 0,
            "name": "Ground",
            "cells": "3x5;0;4x2",
            "components": {
                "Transform": { "translation": [0, 0] },
                "TileLayer": { "tileset": TILESET_GUID, "collision": true },
            },
        }),
        json!({
            "id": 12,
            "parent": 10,
            "order": 1,
            "name": "Decor",
            "cells": "8x1",
            "components": {
                "Transform": { "translation": [0, 0] },
                "TileLayer": { "tileset": OTHER_TILESET_GUID, "collision": false },
            },
        }),
        json!({
            "id": 13,
            "parent": 10,
            "order": 2,
            "name": "Unbound",
            "cells": "8x5",
            "components": {
                "Transform": { "translation": [0, 0] },
                "TileLayer": { "tileset": NIL_GUID, "collision": true },
            },
        }),
        json!({
            "id": 14,
            "parent": 10,
            "order": 3,
            "name": "Blockers",
            "cells": "3x0;1;4x0",
            "components": {
                "Transform": { "translation": [0, 0] },
                "CollisionLayer": null,
            },
        }),
    ])
}

fn rotated_tilemap_scene() -> String {
    scene_json(vec![
        json!({
            "id": 10,
            "parent": null,
            "order": 0,
            "name": "Map",
            "components": {
                "Transform": {
                    "translation": [0, 0],
                    "rotation": std::f64::consts::FRAC_PI_2,
                    "scale": [1, 1],
                },
                "Tilemap": { "width": 4, "height": 4, "tile_size": 16 },
            },
        }),
        json!({
            "id": 11,
            "parent": 10,
            "order": 0,
            "name": "Blockers",
            "cells": "9x0;1;6x0",
            "components": {
                "Transform": { "translation": [0, 0] },
                "CollisionLayer": null,
            },
        }),
    ])
}

fn tile_set_store() -> TileSetStore {
    let mut solid = TileSetEntry {
        tile_size: [16, 16],
        ..TileSetEntry::default()
    };
    solid.solid.insert(TileSetEntry::solid_key(0, 4, 0));
    let mut other = TileSetEntry::default();
    other.solid.insert(TileSetEntry::solid_key(0, 0, 0));
    let mut entries = BTreeMap::new();
    entries.insert(
        AssetGuid::parse(TILESET_GUID).expect("guid"),
        Arc::new(solid),
    );
    entries.insert(
        AssetGuid::parse(OTHER_TILESET_GUID).expect("guid"),
        Arc::new(other),
    );
    TileSetStore::new(entries)
}

fn world_with_map() -> EngineWorld {
    let file = SceneFile::from_json_str(&tilemap_scene()).expect("scene parses");
    let (world, report) =
        EngineWorld::from_scene_document(file, DEFAULT_SEED, u32::MAX, &PrefabLibrary::new())
            .expect("the scene loads");
    assert!(report.warnings.is_empty(), "{:?}", report.warnings);
    let mut world = world;
    world.world_mut().insert_resource(tile_set_store());
    world
}

const QUERY_SCRIPT: &str = r#"
globalThis.mapId = engine.find("Map");
globalThis.groundId = engine.find("Ground");
function update(dt) {}
"#;

#[test]
fn tile_queried_through_the_shim_reads_the_map_and_store() {
    let mut sim = AppSim::resume(world_with_map(), QUERY_SCRIPT);
    assert_eq!(sim.script_error_count(), 0, "{:?}", sim.last_script_error());
    for (expr, expected) in [
        ("engine.tile.size(globalThis.mapId)[0]", 4.0),
        ("engine.tile.size(globalThis.mapId)[1]", 2.0),
        (
            "engine.tile.size(globalThis.groundId) === null ? 1 : 0",
            1.0,
        ),
        ("engine.tile.size(0) === null ? 1 : 0", 1.0),
        ("engine.tile.blocked(globalThis.mapId, 0, 0) ? 1 : 0", 1.0),
        ("engine.tile.blocked(globalThis.mapId, 3, 0) ? 1 : 0", 1.0),
        ("engine.tile.blocked(globalThis.mapId, 1, 1) ? 1 : 0", 0.0),
        ("engine.tile.blocked(globalThis.mapId, 4, 0) ? 1 : 0", 1.0),
        ("engine.tile.blocked(globalThis.mapId, -1, 0) ? 1 : 0", 1.0),
        (
            "engine.tile.blocked(globalThis.groundId, 0, 0) ? 1 : 0",
            0.0,
        ),
        ("engine.tile.blocked(0, 0, 0) ? 1 : 0", 0.0),
    ] {
        assert_eq!(
            sim.eval_script_f64(expr).expect("the query evaluates"),
            expected,
            "{expr}"
        );
    }
    assert_eq!(sim.script_error_count(), 0, "{:?}", sim.last_script_error());
}

#[test]
fn blocked_at_queries_a_rotated_map_from_script() {
    let file = SceneFile::from_json_str(&rotated_tilemap_scene()).expect("scene parses");
    let (world, report) =
        EngineWorld::from_scene_document(file, DEFAULT_SEED, u32::MAX, &PrefabLibrary::new())
            .expect("the scene loads");
    assert!(report.warnings.is_empty(), "{:?}", report.warnings);
    let script = r#"
globalThis.mapId = engine.find("Map");
function update(dt) {}
"#;
    let mut sim = AppSim::resume(world, script);
    assert_eq!(sim.script_error_count(), 0, "{:?}", sim.last_script_error());
    for (expr, expected) in [
        (
            "engine.tile.blockedAt(globalThis.mapId, -40, 24) ? 1 : 0",
            1.0,
        ),
        (
            "engine.tile.blockedAt(globalThis.mapId, -39.5, 24.5) ? 1 : 0",
            1.0,
        ),
        (
            "engine.tile.blockedAt(globalThis.mapId, -8, 8) ? 1 : 0",
            0.0,
        ),
        ("engine.tile.blocked(globalThis.mapId, 1, 2) ? 1 : 0", 1.0),
        ("engine.tile.blocked(globalThis.mapId, 0, 0) ? 1 : 0", 0.0),
    ] {
        assert_eq!(
            sim.eval_script_f64(expr).expect("the query evaluates"),
            expected,
            "{expr}"
        );
    }
    assert_eq!(sim.script_error_count(), 0, "{:?}", sim.last_script_error());
}

#[test]
fn tile_arguments_throw_english_errors_and_bad_values_are_refused() {
    let mut sim = AppSim::resume(world_with_map(), QUERY_SCRIPT);
    for (expr, message) in [
        (
            "engine.tile.size('x')",
            "engine.tile.size: id must be a number",
        ),
        (
            "engine.tile.size(1.5)",
            "engine.tile.size: id must be an integer",
        ),
        (
            "engine.tile.blocked('x', 0, 0)",
            "engine.tile.blocked: id must be a number",
        ),
        (
            "engine.tile.blocked(globalThis.mapId, 1.5, 0)",
            "engine.tile.blocked: x must be an integer",
        ),
        (
            "engine.tile.blocked(globalThis.mapId, 0, 'y')",
            "engine.tile.blocked: y must be an integer",
        ),
        (
            "engine.tile.blockedAt('x', 0, 0)",
            "engine.tile.blockedAt: id must be a number",
        ),
        (
            "engine.tile.blockedAt(globalThis.mapId, 'x', 0)",
            "engine.tile.blockedAt: worldX must be a number",
        ),
        (
            "engine.tile.blockedAt(globalThis.mapId, 0, 'y')",
            "engine.tile.blockedAt: worldY must be a number",
        ),
        (
            "engine.tile.blockedAt(1.5, 0, 0)",
            "engine.tile.blockedAt: id must be an integer",
        ),
    ] {
        let probe = format!(
            r#"(() => {{ try {{ {expr}; return 0; }} catch (error) {{ return error.message === "{message}" ? 1 : 2; }} }})()"#
        );
        assert_eq!(
            sim.eval_script_f64(&probe)
                .expect("the throw is catchable English text"),
            1.0,
            "{expr}"
        );
    }
}

#[test]
fn ui_viewport_reads_the_world_resource_and_defaults_to_zero() {
    let mut world = EngineWorld::with_seed(DEFAULT_SEED);
    world
        .world_mut()
        .insert_resource(UiViewport { w: 800.0, h: 560.0 });
    let script = r#"
globalThis.vw = 0;
globalThis.vh = 0;
function update(dt) {
    const view = engine.ui.viewport();
    globalThis.vw = view.w;
    globalThis.vh = view.h;
}
"#;
    let mut sim = AppSim::resume(world, script);
    sim.tick(STEP);
    assert_eq!(sim.eval_script_f64("globalThis.vw").unwrap(), 800.0);
    assert_eq!(sim.eval_script_f64("globalThis.vh").unwrap(), 560.0);
    sim.engine
        .borrow_mut()
        .world_mut()
        .insert_resource(UiViewport {
            w: 1280.0,
            h: 720.0,
        });
    sim.tick(STEP);
    assert_eq!(sim.eval_script_f64("globalThis.vw").unwrap(), 1280.0);
    assert_eq!(sim.eval_script_f64("globalThis.vh").unwrap(), 720.0);

    let mut plain = AppSim::resume(
        EngineWorld::with_seed(DEFAULT_SEED),
        "globalThis.w = engine.ui.viewport().w; function update(dt) {}",
    );
    assert_eq!(plain.eval_script_f64("globalThis.w").unwrap(), 0.0);
    assert_eq!(
        plain.script_error_count(),
        0,
        "{:?}",
        plain.last_script_error()
    );
}

#[test]
fn a_scene_switch_carries_the_tile_set_store() {
    let b_scene = SceneFile::from_json_str(&tilemap_scene()).expect("scene b parses");
    let mut entries = BTreeMap::new();
    entries.insert("b.scene".to_owned(), Arc::new(b_scene));
    let mut world = EngineWorld::with_seed(DEFAULT_SEED);
    world.world_mut().insert_resource(SceneStore::new(entries));
    world.world_mut().insert_resource(tile_set_store());
    let script = r#"
const S = engine.state.declare({ phase: 0, result: 0 });
globalThis.S = S;
function update(dt) {
    if (S.phase === 0) {
        S.phase = 1;
        engine.scene.load("b.scene");
        return;
    }
    if (S.result === 0) {
        const map = engine.find("Map");
        S.result = map !== 0 && engine.tile.blocked(map, 0, 0) ? 1 : -1;
    }
}
"#;
    let mut sim = AppSim::resume(world, script);
    sim.tick(STEP);
    sim.tick(STEP);
    sim.tick(STEP);
    assert_eq!(sim.script_error_count(), 0, "{:?}", sim.last_script_error());
    assert_eq!(sim.load_count(), 1, "the queued scene switch applied");
    assert_eq!(
        sim.eval_script_f64("globalThis.S.result").unwrap(),
        1.0,
        "the swapped world kept the tile set store and answers blocked"
    );
}

fn render_tile_set_store() -> TileSetStore {
    let texture = AssetGuid::parse(TEXTURE_GUID).expect("texture guid");
    let mut entries = BTreeMap::new();
    for guid in [TILESET_GUID, OTHER_TILESET_GUID] {
        let entry = TileSetEntry {
            tile_size: [16, 16],
            solid: Default::default(),
            sources: vec![TileSetSourceEntry {
                texture,
                columns: 8,
                rows: 4,
            }],
            terrains: Vec::new(),
        };
        entries.insert(
            AssetGuid::parse(guid).expect("tileset guid"),
            Arc::new(entry),
        );
    }
    TileSetStore::new(entries)
}

fn render_texture_slots() -> TextureSlots {
    let mut regions = Vec::new();
    for row in 0..4u32 {
        for col in 0..8u32 {
            regions.push([
                col as f32 / 8.0,
                row as f32 / 4.0,
                (col + 1) as f32 / 8.0,
                (row + 1) as f32 / 4.0,
            ]);
        }
    }
    let mut slots = TextureSlots::new();
    slots.set_binding(
        AssetGuid::parse(TEXTURE_GUID).expect("texture guid"),
        TextureBinding::with_regions(1, regions),
    );
    slots
}

#[test]
fn a_scene_switch_drops_the_previous_world_tile_rows() {
    let a_scene = SceneFile::from_json_str(&tilemap_scene()).expect("scene a parses");
    let b_scene = SceneFile::from_json_str(&scene_json(vec![json!({
        "id": 1,
        "parent": null,
        "order": 0,
        "name": "Empty",
        "components": { "Transform": { "translation": [0, 0] } },
    })]))
    .expect("scene b parses");
    let mut scenes = BTreeMap::new();
    scenes.insert("b.scene".to_owned(), Arc::new(b_scene));
    let (mut world, report) =
        EngineWorld::from_scene_document(a_scene, DEFAULT_SEED, u32::MAX, &PrefabLibrary::new())
            .expect("scene a loads");
    assert!(report.warnings.is_empty(), "{:?}", report.warnings);
    world.world_mut().insert_resource(SceneStore::new(scenes));
    world.world_mut().insert_resource(render_tile_set_store());
    world.world_mut().insert_resource(render_texture_slots());
    let script = r#"
const S = engine.state.declare({ phase: 0 });
globalThis.S = S;
function update(dt) {
    if (S.phase === 0) {
        S.phase = 1;
        engine.scene.load("b.scene");
    }
}
"#;
    let mut sim = AppSim::resume(world, script);
    sim.engine.borrow_mut().refresh_tiles();
    assert_eq!(
        sim.engine
            .borrow()
            .tiles()
            .expect("tile plane")
            .rows()
            .len(),
        2,
        "the tile scene baked its two layer chunks"
    );
    let metrics = sim.take_script_metrics();
    assert_eq!(metrics.tile_chunks, 2);
    assert_eq!(metrics.tile_dirty, 2);
    sim.tick(STEP);
    sim.tick(STEP);
    assert_eq!(sim.load_count(), 1, "the queued scene switch applied");
    sim.engine.borrow_mut().refresh_tiles();
    let engine = sim.engine.borrow();
    let tiles = engine.tiles().expect("tile plane");
    assert!(
        tiles.is_empty(),
        "the swapped world leaves no tile row from the previous world"
    );
    assert_eq!(tiles.quad_count(), 0);
    drop(engine);
    let metrics = sim.take_script_metrics();
    assert_eq!(metrics.tile_chunks, 0);
    assert_eq!(metrics.tile_dirty, 0);
    assert_eq!(sim.script_error_count(), 0, "{:?}", sim.last_script_error());
}
