//! Tilemap data batch: component registration chain, node-level `cells`
//! parsing and live-value export, `.tileset` sibling metadata is tested in
//! `colina-asset`.

use bevy_ecs::prelude::{ChildOf, Entity};
use glam::Vec2;
use serde_json::{json, Value};

use colina_engine::assets::{TextureBinding, TextureSlots};
use colina_engine::component::{ComponentRegistry, FieldValue};
use colina_engine::components::{
    CollisionCells, CollisionLayer, TerrainCells, TerrainLayer, TileCells, TileLayer, Tilemap,
};
use colina_engine::edit::{
    set_collision_cells, set_layer_cells, set_terrain_cells, set_tile_cells, tile_layer_info,
};
use colina_engine::pick::resolve_handle;
use colina_engine::scene::{PrefabLibrary, SceneFile, SceneKind, SceneNode};
use colina_engine::transform::{GlobalTransform, LocalTransform};
use colina_engine::{
    state_hash, AssetGuid, EngineWorld, EntityHandle, TerrainEntry, TerrainTileRef, TileSetEntry,
    TileSetSourceEntry, TileSetStore, UiViewport, WORLD_SAVE_VERSION,
};

const TILESET_GUID: &str = "0193c0de-0000-7000-8000-000000000001";
const OTHER_TILESET_GUID: &str = "0193c0de-0000-7000-8000-000000000002";
const NIL_GUID: &str = "00000000-0000-0000-0000-000000000000";

fn node(id: u32, parent: Option<u32>, order: u32, name: &str, components: Value) -> Value {
    json!({
        "id": id,
        "parent": parent,
        "order": order,
        "name": name,
        "components": components,
    })
}

fn scene_json(nodes: Vec<Value>) -> String {
    let next_local_id = nodes
        .iter()
        .filter_map(|node| node.get("id").and_then(Value::as_u64))
        .max()
        .unwrap_or(0)
        + 1;
    json!({
        "format": "colina",
        "version": 1,
        "kind": "scene",
        "next_local_id": next_local_id,
        "nodes": nodes,
    })
    .to_string()
}

fn tilemap_scene() -> String {
    scene_json(vec![
        node(
            10,
            None,
            0,
            "Map",
            json!({
                "Transform": { "translation": [0, 0] },
                "Tilemap": { "width": 4, "height": 2, "tile_size": 16 },
            }),
        ),
        node(
            11,
            Some(10),
            0,
            "Ground",
            json!({
                "Transform": { "translation": [0, 0] },
                "TileLayer": { "tileset": TILESET_GUID, "collision": true },
            }),
        ),
        node(
            12,
            Some(10),
            1,
            "Blockers",
            json!({
                "Transform": { "translation": [0, 0] },
                "CollisionLayer": null,
            }),
        ),
    ])
    .replace(
        "\"name\":\"Blockers\"",
        "\"name\":\"Blockers\",\"cells\":\"2;3x1;4x0\"",
    )
    .replace(
        "\"name\":\"Ground\"",
        "\"name\":\"Ground\",\"cells\":\"3x5;0;4x2\"",
    )
}

fn load(scene: &str) -> (EngineWorld, Vec<String>) {
    let mut world = EngineWorld::new();
    let report = world
        .spawn_scene_file(scene, AssetGuid::nil(), &PrefabLibrary::new())
        .expect("the scene loads");
    (world, report.warnings)
}

fn live(world: &EngineWorld, id: u32) -> Entity {
    resolve_handle(world.world(), EntityHandle::Local(id)).expect("the node is live")
}

#[test]
fn a_canonical_cells_string_round_trips_byte_for_byte() {
    let scene = tilemap_scene();
    let source = SceneFile::from_json_str(&scene).expect("the hand-written scene parses");
    assert_eq!(
        source.node(11).and_then(|row| row.cells.clone()),
        Some(Value::String("3x5;0;4x2".to_owned()))
    );
    assert_eq!(
        source.node(12).and_then(|row| row.cells.clone()),
        Some(Value::String("2;3x1;4x0".to_owned()))
    );

    let (world, warnings) = load(&scene);
    assert!(
        warnings.is_empty(),
        "valid cells must not warn: {warnings:?}"
    );
    assert_eq!(
        world.world().get::<TileCells>(live(&world, 11)),
        Some(&TileCells(vec![5, 5, 5, 0, 2, 2, 2, 2]))
    );
    assert_eq!(
        world.world().get::<CollisionCells>(live(&world, 12)),
        Some(&CollisionCells(vec![2, 1, 1, 1, 0, 0, 0, 0]))
    );

    let registry = ComponentRegistry::with_builtins();
    let exported = world
        .export_scene_file_with_warnings(&registry)
        .expect("the untouched world exports");
    assert!(exported.1.is_empty(), "{:?}", exported.1);
    let file = exported.0;
    assert_eq!(
        file.node(11).and_then(|row| row.cells.clone()),
        Some(Value::String("3x5;0;4x2".to_owned())),
        "the hand-written canonical cells string stays byte for byte"
    );
    assert_eq!(
        file.node(12).and_then(|row| row.cells.clone()),
        Some(Value::String("2;3x1;4x0".to_owned())),
        "the hand-written canonical collision cells string stays byte for byte"
    );

    let pretty = file.to_json_string_pretty().expect("the export serializes");
    let mut reloaded = EngineWorld::new();
    reloaded
        .spawn_scene_file(
            &format!("{pretty}\n"),
            AssetGuid::nil(),
            &PrefabLibrary::new(),
        )
        .expect("the exported scene reloads");
    let again = reloaded
        .export_scene_file(&registry)
        .expect("the reloaded world exports");
    assert_eq!(
        again
            .to_json_string_pretty()
            .expect("the export serializes"),
        pretty,
        "an exported canonical cells string is a fixed point"
    );
}

fn bad_cell_cases() -> Vec<(&'static str, String, &'static str)> {
    let layer = |cells: &str| {
        node(
            2,
            Some(1),
            0,
            "Layer",
            json!({
                "Transform": { "translation": [0, 0] },
                "TileLayer": { "tileset": NIL_GUID, "collision": true },
            }),
        )
        .to_string()
        .replacen(
            "\"name\":\"Layer\"",
            &format!("\"name\":\"Layer\",\"cells\":\"{cells}\""),
            1,
        )
    };
    let mut cases: Vec<(&'static str, String, &'static str)> = Vec::new();
    let mut add = |label: &'static str, map: Value, layers: Vec<String>, needle: &'static str| {
        let mut nodes = vec![node(
            1,
            None,
            0,
            "Map",
            json!({
                "Transform": { "translation": [0, 0] },
                "Tilemap": map,
            }),
        )];
        nodes.extend(layers.into_iter().map(|text| {
            serde_json::from_str::<Value>(&text).expect("generated layer JSON parses")
        }));
        cases.push((label, scene_json(nodes), needle));
    };

    add(
        "length mismatch",
        json!({ "width": 2, "height": 2, "tile_size": 16 }),
        vec![layer("3x1")],
        "does not match the Tilemap's 4 cells",
    );
    add(
        "bad RLE",
        json!({ "width": 2, "height": 2, "tile_size": 16 }),
        vec![layer("abc")],
        "cells dropped",
    );
    add(
        "non-numeric",
        json!({ "width": 2, "height": 2, "tile_size": 16 }),
        vec![layer("2xabc")],
        "not a number",
    );
    add(
        "over 2M cells",
        json!({ "width": 2, "height": 2, "tile_size": 16 }),
        vec![layer("2000001x0")],
        "more than 2000000 cells",
    );
    add(
        "zero run",
        json!({ "width": 2, "height": 2, "tile_size": 16 }),
        vec![layer("0x5")],
        "zero count",
    );
    add(
        "zero size map clamps",
        json!({ "width": 0, "height": 0, "tile_size": 16 }),
        vec![layer("1")],
        "clamped to 1",
    );
    let mut seventeen = Vec::new();
    for index in 0..17 {
        seventeen.push(
            node(
                2 + index,
                Some(1),
                index,
                "Layer",
                json!({
                    "Transform": { "translation": [0, 0] },
                    "TileLayer": { "tileset": NIL_GUID, "collision": true },
                }),
            )
            .to_string(),
        );
    }
    add(
        "17 layers",
        json!({ "width": 1, "height": 1, "tile_size": 16 }),
        seventeen,
        "more than 16 layers",
    );
    cases
}

#[test]
fn bad_cells_degrade_or_clamp_without_panicking() {
    for (label, scene, needle) in bad_cell_cases() {
        let (world, warnings) = load(&scene);
        assert!(
            warnings.iter().any(|warning| warning.contains(needle)),
            "{label}: {needle:?} not in {warnings:?}"
        );
        match label {
            "zero size map clamps" => {
                assert_eq!(
                    world.world().get::<Tilemap>(live(&world, 1)),
                    Some(&Tilemap {
                        width: 1,
                        height: 1,
                        tile_size: 16,
                    }),
                    "a zero-size map clamps to the nearest legal grid"
                );
                assert_eq!(
                    world.world().get::<TileCells>(live(&world, 2)),
                    Some(&TileCells(vec![1])),
                    "the layer keeps cells of the clamped grid"
                );
            }
            "17 layers" => {
                for id in 2..=17 {
                    assert!(
                        world.world().get::<TileCells>(live(&world, id)).is_some(),
                        "layer {id} is within the 16-layer cap"
                    );
                }
                assert!(
                    world.world().get::<TileCells>(live(&world, 18)).is_none(),
                    "the 17th layer has its cells dropped"
                );
            }
            _ => {
                assert!(
                    world.world().get::<TileCells>(live(&world, 2)).is_none(),
                    "{label}: the degraded layer carries no dense cells"
                );
            }
        }
    }
}

#[test]
fn a_layer_without_tilemap_ancestor_drops_cells_with_one_warning() {
    let mut orphan = node(
        1,
        None,
        0,
        "Orphan",
        json!({
            "Transform": { "translation": [0, 0] },
            "TileLayer": { "tileset": NIL_GUID, "collision": true },
        }),
    );
    orphan["cells"] = json!("1;1;1;1");
    let scene = scene_json(vec![orphan]);
    let (world, warnings) = load(&scene);
    assert_eq!(
        warnings
            .iter()
            .filter(|warning| warning.contains("no ancestor Tilemap"))
            .count(),
        1,
        "one SceneWarning for the orphan layer: {warnings:?}"
    );
    assert!(world.world().get::<TileCells>(live(&world, 1)).is_none());
    assert!(world.world().get::<TileLayer>(live(&world, 1)).is_some());
}

#[test]
fn a_layer_with_absent_cells_is_an_all_empty_layer() {
    let scene = scene_json(vec![
        node(
            1,
            None,
            0,
            "Map",
            json!({
                "Transform": { "translation": [0, 0] },
                "Tilemap": { "width": 3, "height": 2, "tile_size": 8 },
            }),
        ),
        node(
            2,
            Some(1),
            0,
            "Ground",
            json!({
                "Transform": { "translation": [0, 0] },
                "TileLayer": { "tileset": NIL_GUID, "collision": true },
            }),
        ),
    ]);
    let (world, warnings) = load(&scene);
    assert!(warnings.is_empty(), "{warnings:?}");
    assert_eq!(
        world.world().get::<TileCells>(live(&world, 2)),
        Some(&TileCells(vec![0; 6])),
        "an absent cells field is a valid all-empty layer of the map size"
    );
    let registry = ComponentRegistry::with_builtins();
    let exported = world
        .export_scene_file(&registry)
        .expect("the untouched scene exports");
    assert_eq!(
        exported.node(2).and_then(|row| row.cells.clone()),
        None,
        "an untouched absent cells field stays absent"
    );
    assert_eq!(
        world.world().get::<TileLayer>(live(&world, 2)),
        Some(&TileLayer {
            tileset: NIL_GUID.to_owned(),
            collision: true,
        })
    );
}

#[test]
fn live_cells_edits_export_through_the_three_export_paths() {
    let scene = tilemap_scene();
    let (mut world, warnings) = load(&scene);
    assert!(warnings.is_empty(), "{warnings:?}");
    let registry = ComponentRegistry::with_builtins();

    let edited: [u32; 8] = [7, 7, 0, 0, 0, 0, 0, 1];
    set_tile_cells(world.world_mut(), EntityHandle::Local(11), &edited)
        .expect("the tile cells edit applies");
    let edited_collision: [u8; 8] = [1, 0, 1, 0, 1, 0, 1, 0];
    set_collision_cells(
        world.world_mut(),
        EntityHandle::Local(12),
        &edited_collision,
    )
    .expect("the collision cells edit applies");

    let (file, warnings) = world
        .export_scene_file_with_warnings(&registry)
        .expect("the edited world exports");
    assert!(warnings.is_empty(), "{warnings:?}");
    assert_eq!(
        file.node(11).and_then(|row| row.cells.clone()),
        Some(Value::String("2x7;5x0;1".to_owned())),
        "export_scene_file_with_report writes the live tile cells"
    );
    assert_eq!(
        file.node(12).and_then(|row| row.cells.clone()),
        Some(Value::String("1;0;1;0;1;0;1;0".to_owned())),
        "export_scene_file_with_report writes the live collision cells"
    );

    let subtree = world
        .export_subtree(&registry, EntityHandle::Local(10))
        .expect("the tilemap subtree exports");
    let layer_row = subtree
        .nodes
        .iter()
        .find(|row| row.components.contains_key("TileLayer"))
        .expect("the subtree carries the tile layer");
    assert_eq!(
        layer_row.cells,
        Some(Value::String("2x7;5x0;1".to_owned())),
        "export_subtree writes the live cells, not the source row"
    );
    let collision_row = subtree
        .nodes
        .iter()
        .find(|row| row.components.contains_key("CollisionLayer"))
        .expect("the subtree carries the collision layer");
    assert_eq!(
        collision_row.cells,
        Some(Value::String("1;0;1;0;1;0;1;0".to_owned())),
        "export_subtree writes the live collision cells"
    );

    let report = world
        .duplicate_node(&registry, EntityHandle::Local(11), 20)
        .expect("the tile layer duplicates");
    assert!(report.warnings.is_empty(), "{:?}", report.warnings);
    let copy = live(&world, 20);
    assert_eq!(
        world.world().get::<TileCells>(copy),
        Some(&TileCells(edited.to_vec())),
        "the duplicated layer spawns with the live cells"
    );
    let exported = world
        .export_scene_file(&registry)
        .expect("the duplicated world exports");
    assert_eq!(
        exported.node(20).and_then(|row| row.cells.clone()),
        Some(Value::String("2x7;5x0;1".to_owned())),
        "the duplicated row carries the live cells"
    );
}

#[test]
fn pasted_layer_rows_parse_their_cells_under_the_live_tilemap() {
    let map_scene = scene_json(vec![node(
        10,
        None,
        0,
        "Map",
        json!({
            "Transform": { "translation": [0, 0] },
            "Tilemap": { "width": 4, "height": 2, "tile_size": 16 },
        }),
    )]);
    let (mut world, warnings) = load(&map_scene);
    assert!(warnings.is_empty(), "{warnings:?}");
    let registry = ComponentRegistry::with_builtins();
    let mut pasted = SceneFile::new(SceneKind::Scene);
    pasted.next_local_id = 2;
    pasted.nodes.push(SceneNode {
        id: 1,
        parent: None,
        order: 0,
        name: "Ground".to_owned(),
        visible: true,
        locked: false,
        components: json!({
            "Transform": { "translation": [0, 0] },
            "TileLayer": { "tileset": TILESET_GUID, "collision": true },
        })
        .as_object()
        .cloned()
        .expect("components object"),
        cells: Some(Value::String("2x7;5x0;1".to_owned())),
        prefab: None,
        extra: serde_json::Map::new(),
    });
    let document = pasted
        .to_json_string_pretty()
        .expect("the pasted document serializes");
    let report = world
        .paste_nodes(&registry, &document, Some(EntityHandle::Local(10)), 0, 30)
        .expect("the layer pastes under the map");
    assert!(report.warnings.is_empty(), "{:?}", report.warnings);
    assert_eq!(
        world.world().get::<TileCells>(live(&world, 30)),
        Some(&TileCells(vec![7, 7, 0, 0, 0, 0, 0, 1])),
        "paste_nodes reads the pasted cells against the live Tilemap"
    );
}

#[test]
fn tilemap_components_hash_snapshot_and_save_round_trip() {
    let scene = tilemap_scene();
    let (mut world, warnings) = load(&scene);
    assert!(warnings.is_empty(), "{warnings:?}");
    let digest = state_hash(world.world()).expect("the world hashes");

    let empty = EngineWorld::new();
    assert_ne!(
        digest,
        state_hash(empty.world()).expect("the empty world hashes"),
        "tilemap data is simulation state"
    );

    let copy = world.snapshot_world().expect("the world snapshots");
    assert_eq!(
        state_hash(copy.world()).expect("the copy hashes"),
        digest,
        "the play snapshot carries the tilemap and layer cells"
    );
    let copied_map = copy
        .world()
        .iter_entities()
        .find(|entity| entity.contains::<Tilemap>())
        .map(|entity| entity.id())
        .expect("the copy carries the tilemap");
    assert_eq!(
        copy.world().get::<Tilemap>(copied_map),
        Some(&Tilemap {
            width: 4,
            height: 2,
            tile_size: 16,
        })
    );
    let copied_tile_cells = copy
        .world()
        .iter_entities()
        .find(|entity| entity.contains::<TileCells>())
        .and_then(|entity| entity.get::<TileCells>().cloned());
    assert_eq!(
        copied_tile_cells,
        Some(TileCells(vec![5, 5, 5, 0, 2, 2, 2, 2]))
    );

    let body = world.save_body().expect("the world saves");
    let restored =
        EngineWorld::load_body(WORLD_SAVE_VERSION, &body).expect("the saved body restores");
    assert_eq!(
        state_hash(restored.world()).expect("the restored world hashes"),
        digest,
        "tilemap components and raw cells survive a save round trip"
    );
    let restored_tile_cells = restored
        .world()
        .iter_entities()
        .find(|entity| entity.contains::<TileCells>())
        .and_then(|entity| entity.get::<TileCells>().cloned());
    assert_eq!(
        restored_tile_cells,
        Some(TileCells(vec![5, 5, 5, 0, 2, 2, 2, 2]))
    );
    let restored_collision_cells = restored
        .world()
        .iter_entities()
        .find(|entity| entity.contains::<CollisionLayer>())
        .and_then(|entity| entity.get::<CollisionCells>().cloned());
    assert_eq!(
        restored_collision_cells,
        Some(CollisionCells(vec![2, 1, 1, 1, 0, 0, 0, 0]))
    );

    let ground = live(&world, 11);
    world
        .world_mut()
        .entity_mut(ground)
        .get_mut::<TileCells>()
        .expect("the ground layer has cells")
        .0[0] = 9;
    assert_ne!(
        state_hash(world.world()).expect("the world hashes"),
        digest,
        "changing one tile cell moves the digest"
    );
}

#[test]
fn tilemap_and_tile_layer_edit_through_the_registry() {
    let registry = ComponentRegistry::with_builtins();
    let scene = scene_json(vec![
        node(
            1,
            None,
            0,
            "Map",
            json!({
                "Transform": { "translation": [0, 0] },
                "Tilemap": { "width": 3, "height": 2, "tile_size": 16 },
            }),
        ),
        node(
            2,
            Some(1),
            0,
            "Ground",
            json!({
                "Transform": { "translation": [0, 0] },
                "TileLayer": { "tileset": TILESET_GUID, "collision": true },
            }),
        ),
    ]);
    let (mut world, warnings) = load(&scene);
    assert!(warnings.is_empty(), "{warnings:?}");
    world
        .set_field(
            &registry,
            EntityHandle::Local(2),
            "TileLayer",
            "collision",
            FieldValue::Bool(false),
        )
        .expect("the collision flag writes");
    world
        .set_field(
            &registry,
            EntityHandle::Local(2),
            "TileLayer",
            "tileset",
            FieldValue::String(OTHER_TILESET_GUID.to_owned()),
        )
        .expect("the tileset writes");
    world
        .set_field(
            &registry,
            EntityHandle::Local(1),
            "Tilemap",
            "width",
            FieldValue::I32(999),
        )
        .expect("an out-of-range width clamps");
    assert_eq!(
        world
            .world()
            .get::<Tilemap>(live(&world, 1))
            .map(|tilemap| (tilemap.width, tilemap.height, tilemap.tile_size)),
        Some((512, 2, 16)),
        "the write plane clamps into the legal range"
    );

    let file = world
        .export_scene_file(&registry)
        .expect("the edited world exports");
    let tilemap = &file.node(1).expect("the map row").components["Tilemap"];
    assert_eq!(tilemap["width"], json!(512));
    let layer = &file.node(2).expect("the layer row").components["TileLayer"];
    assert_eq!(layer["collision"], json!(false));
    assert_eq!(layer["tileset"], json!(OTHER_TILESET_GUID));

    let mut attached = EngineWorld::new();
    let entity = attached.world_mut().spawn_empty().id();
    let handle = EntityHandle::Runtime(colina_engine::EntityId::from_entity(entity));
    attached
        .add_component(&registry, handle, "CollisionLayer")
        .expect("the collision layer marker attaches");
    assert!(attached.world().get::<CollisionLayer>(entity).is_some());
    attached
        .remove_component(&registry, handle, "CollisionLayer")
        .expect("the collision layer marker detaches");
    assert!(attached.world().get::<CollisionLayer>(entity).is_none());
}

#[test]
fn a_malformed_tile_layer_degrades_and_keeps_its_warning() {
    let scene = scene_json(vec![
        node(
            1,
            None,
            0,
            "Map",
            json!({
                "Transform": { "translation": [0, 0] },
                "Tilemap": { "width": 2, "height": 1, "tile_size": 16 },
            }),
        ),
        node(
            2,
            Some(1),
            0,
            "Layer",
            json!({
                "Transform": { "translation": [0, 0] },
                "TileLayer": { "tileset": "not-a-guid", "collision": true },
            }),
        ),
    ]);
    let (world, warnings) = load(&scene);
    assert!(
        warnings
            .iter()
            .any(|warning| warning.contains("TileLayer") && warning.contains("UUID")),
        "{warnings:?}"
    );
    assert_eq!(
        world.world().get::<TileLayer>(live(&world, 2)),
        Some(&TileLayer::default()),
        "a malformed tile layer degrades to the unbound default"
    );
    assert_eq!(
        world.world().get::<TileCells>(live(&world, 2)),
        Some(&TileCells(vec![0, 0])),
        "the layer still gets the map's all-empty cells"
    );
}

#[test]
fn component_registration_pins_the_tilemap_descriptors() {
    let registry = ComponentRegistry::with_builtins();
    for id in ["Tilemap", "TileLayer", "TerrainLayer", "CollisionLayer"] {
        let descriptor = registry
            .get(id)
            .unwrap_or_else(|| panic!("{id} is registered"));
        assert_eq!(descriptor.version, 1);
    }
    let info: Value = serde_json::from_str(&colina_engine::inspect::component_info_json(&registry))
        .expect("the registry export is JSON");
    let ids: Vec<&str> = info
        .as_array()
        .expect("an array")
        .iter()
        .map(|component| component["id"].as_str().expect("an id"))
        .collect();
    assert!(
        ids.contains(&"Tilemap")
            && ids.contains(&"TileLayer")
            && ids.contains(&"TerrainLayer")
            && ids.contains(&"CollisionLayer")
    );
}

#[test]
fn blocked_composes_tile_and_collision_sources_and_outside_is_blocked() {
    let scene = scene_json(vec![
        node(
            10,
            None,
            0,
            "Map",
            json!({
                "Transform": { "translation": [0, 0] },
                "Tilemap": { "width": 4, "height": 2, "tile_size": 16 },
            }),
        ),
        node(
            11,
            Some(10),
            0,
            "Ground",
            json!({
                "Transform": { "translation": [0, 0] },
                "TileLayer": { "tileset": TILESET_GUID, "collision": true },
            }),
        ),
        node(
            12,
            Some(10),
            1,
            "Decor",
            json!({
                "Transform": { "translation": [0, 0] },
                "TileLayer": { "tileset": OTHER_TILESET_GUID, "collision": false },
            }),
        ),
        node(
            13,
            Some(10),
            2,
            "Unbound",
            json!({
                "Transform": { "translation": [0, 0] },
                "TileLayer": { "tileset": NIL_GUID, "collision": true },
            }),
        ),
        node(
            14,
            Some(10),
            3,
            "Blockers",
            json!({
                "Transform": { "translation": [0, 0] },
                "CollisionLayer": null,
            }),
        ),
    ])
    .replace(
        "\"name\":\"Ground\"",
        "\"name\":\"Ground\",\"cells\":\"3x5;0;4x2\"",
    )
    .replace("\"name\":\"Decor\"", "\"name\":\"Decor\",\"cells\":\"8x1\"")
    .replace(
        "\"name\":\"Unbound\"",
        "\"name\":\"Unbound\",\"cells\":\"8x5\"",
    )
    .replace(
        "\"name\":\"Blockers\"",
        "\"name\":\"Blockers\",\"cells\":\"3x0;1;4x0\"",
    );
    let (mut world, warnings) = load(&scene);
    assert!(warnings.is_empty(), "{warnings:?}");
    let map = live(&world, 10);
    let ground = live(&world, 11);
    let mut tile_set = TileSetEntry {
        tile_size: [16, 16],
        ..TileSetEntry::default()
    };
    // Tile key 5 decodes to source 0, col 4, row 0.
    tile_set.solid.insert(TileSetEntry::solid_key(0, 4, 0));
    let mut other_set = TileSetEntry::default();
    other_set.solid.insert(TileSetEntry::solid_key(0, 0, 0));
    let mut entries = std::collections::BTreeMap::new();
    entries.insert(
        AssetGuid::parse(TILESET_GUID).expect("guid"),
        std::sync::Arc::new(tile_set),
    );
    entries.insert(
        AssetGuid::parse(OTHER_TILESET_GUID).expect("guid"),
        std::sync::Arc::new(other_set),
    );
    world
        .world_mut()
        .insert_resource(TileSetStore::new(entries));

    assert!(
        world.blocked(map, 0, 0),
        "the solid tile on the collision-enabled bound layer blocks"
    );
    assert!(
        world.blocked(map, 3, 0),
        "the collision layer cell 1 blocks"
    );
    assert!(
        !world.blocked(map, 1, 1),
        "the off layer, unbound layer and non-solid tile contribute nothing"
    );
    assert!(world.blocked(map, 4, 0), "x right of the map is blocked");
    assert!(world.blocked(map, 0, 2), "y below the map is blocked");
    assert!(world.blocked(map, -1, 0), "x left of the map is blocked");
    assert!(
        !world.blocked(ground, 0, 0),
        "a non-Tilemap entity has no map and never blocks"
    );

    world.world_mut().remove_resource::<TileSetStore>();
    assert!(
        !world.blocked(map, 0, 0),
        "a missing tile set makes the bound layer contribute nothing"
    );
    assert!(
        world.blocked(map, 3, 0),
        "the collision layer still blocks without a tile set"
    );
    world.world_mut().entity_mut(ground).remove::<TileCells>();
    assert!(
        !world.blocked(map, 0, 0),
        "a degraded layer contributes nothing"
    );
}

/// A 4x2 map with a bound solid tile layer, an unbound solid tile layer and a
/// collision layer, with `plain_children` layerless children spawned between
/// the map and its layers. Returns `(world, map, ground layer)`.
fn layer_world(plain_children: usize) -> (EngineWorld, Entity, Entity) {
    let map_scene = scene_json(vec![node(
        10,
        None,
        0,
        "Map",
        json!({
            "Transform": { "translation": [0, 0] },
            "Tilemap": { "width": 4, "height": 2, "tile_size": 16 },
        }),
    )]);
    let (mut world, warnings) = load(&map_scene);
    assert!(warnings.is_empty(), "{warnings:?}");
    let map = live(&world, 10);
    for _ in 0..plain_children {
        world.world_mut().spawn(ChildOf(map));
    }
    let ground = world
        .world_mut()
        .spawn((
            ChildOf(map),
            TileLayer {
                tileset: TILESET_GUID.to_owned(),
                collision: true,
            },
            TileCells(vec![5, 0, 0, 0, 0, 0, 0, 0]),
        ))
        .id();
    world.world_mut().spawn((
        ChildOf(map),
        TileLayer {
            tileset: NIL_GUID.to_owned(),
            collision: true,
        },
        TileCells(vec![0, 5, 0, 0, 0, 0, 0, 0]),
    ));
    world.world_mut().spawn((
        ChildOf(map),
        CollisionLayer,
        CollisionCells(vec![0, 0, 0, 1, 0, 0, 0, 0]),
    ));
    let mut tile_set = TileSetEntry {
        tile_size: [16, 16],
        ..TileSetEntry::default()
    };
    // Tile key 5 decodes to source 0, col 4, row 0.
    tile_set.solid.insert(TileSetEntry::solid_key(0, 4, 0));
    let mut entries = std::collections::BTreeMap::new();
    entries.insert(
        AssetGuid::parse(TILESET_GUID).expect("guid"),
        std::sync::Arc::new(tile_set),
    );
    world
        .world_mut()
        .insert_resource(TileSetStore::new(entries));
    (world, map, ground)
}

#[test]
fn blocked_ignores_plain_entities_between_map_and_layers() {
    let (bare, bare_map, _) = layer_world(0);
    let (mut crowded, crowded_map, ground) = layer_world(2000);
    for y in -1..3 {
        for x in -1..5 {
            assert_eq!(
                crowded.blocked(crowded_map, x, y),
                bare.blocked(bare_map, x, y),
                "plain entities changed blocked at ({x}, {y})"
            );
        }
    }
    assert!(
        crowded.blocked(crowded_map, 0, 0),
        "the bound solid tile on the floor layer blocks"
    );
    assert!(
        crowded.blocked(crowded_map, 3, 0),
        "the collision layer cell 1 blocks"
    );
    assert!(
        !crowded.blocked(crowded_map, 1, 0),
        "an unbound layer contributes nothing"
    );
    assert!(!crowded.blocked(crowded_map, 1, 1), "free cells stay free");

    crowded.world_mut().entity_mut(ground).remove::<TileCells>();
    assert!(
        !crowded.blocked(crowded_map, 0, 0),
        "a degraded layer contributes nothing"
    );
    assert!(
        crowded.blocked(crowded_map, 3, 0),
        "the collision layer still blocks"
    );
}

#[test]
fn restoring_a_deleted_layer_under_a_live_tilemap_keeps_its_cells() {
    let scene = tilemap_scene();
    let (mut world, warnings) = load(&scene);
    assert!(warnings.is_empty(), "{warnings:?}");
    let map = live(&world, 10);
    let layer = EntityHandle::Local(11);
    world.despawn_node(layer).expect("the layer despawns");
    assert!(resolve_handle(world.world(), layer).is_none());

    let report = world
        .restore_node(layer, &PrefabLibrary::new())
        .expect("the layer restores");
    assert!(
        report.warnings.is_empty(),
        "the restored layer resolves its live Tilemap ancestor: {:?}",
        report.warnings
    );
    let restored = live(&world, 11);
    assert_eq!(
        world.world().get::<TileCells>(restored),
        Some(&TileCells(vec![5, 5, 5, 0, 2, 2, 2, 2])),
        "the restored layer keeps the cells it had"
    );
    assert_eq!(
        world.world().get::<ChildOf>(restored).map(ChildOf::parent),
        Some(map),
        "the restored layer is attached under the live Tilemap"
    );
}

#[test]
fn the_ui_viewport_is_display_only() {
    let scene = tilemap_scene();
    let (mut world, warnings) = load(&scene);
    assert!(warnings.is_empty(), "{warnings:?}");
    let before = state_hash(world.world()).expect("the world hashes");
    world
        .world_mut()
        .insert_resource(UiViewport { w: 800.0, h: 560.0 });
    assert_eq!(
        state_hash(world.world()).expect("the world hashes"),
        before,
        "the viewport is display data and never enters the state hash"
    );
    let copy = world.snapshot_world().expect("the world snapshots");
    assert_eq!(
        copy.world().get_resource::<UiViewport>().copied(),
        Some(UiViewport::default()),
        "a play snapshot starts with the default viewport"
    );
    let body = world.save_body().expect("the world saves");
    let restored =
        EngineWorld::load_body(WORLD_SAVE_VERSION, &body).expect("the saved body restores");
    assert_eq!(
        restored.world().get_resource::<UiViewport>().copied(),
        Some(UiViewport::default()),
        "a save carries no viewport"
    );
}

fn solid_tileset_store() -> TileSetStore {
    // Tile key 5 = 1 + packed 4 (source 0, row 0, col 4); key 9 = 1 + packed 8.
    let mut entry = TileSetEntry {
        tile_size: [16, 16],
        ..TileSetEntry::default()
    };
    entry.solid.insert(TileSetEntry::solid_key(0, 4, 0));
    entry.solid.insert(TileSetEntry::solid_key(0, 8, 0));
    let mut entries = std::collections::BTreeMap::new();
    entries.insert(
        AssetGuid::parse(TILESET_GUID).expect("fixed guid parses"),
        std::sync::Arc::new(entry),
    );
    TileSetStore::new(entries)
}

#[test]
fn resizing_a_tilemap_degrades_mismatched_layers_with_a_warning() {
    let scene = tilemap_scene();
    let (mut world, warnings) = load(&scene);
    assert!(warnings.is_empty(), "{warnings:?}");
    world.world_mut().insert_resource(solid_tileset_store());
    let registry = ComponentRegistry::with_builtins();
    let map = live(&world, 10);
    let ground = live(&world, 11);
    let blockers = live(&world, 12);
    assert!(world.blocked(map, 0, 0), "the painted tile blocks");
    assert!(world.blocked(map, 1, 0), "the collision cell blocks");
    assert!(
        world.blocked(map, 4, 0),
        "outside the 4-wide map is blocked"
    );

    world
        .set_field(
            &registry,
            EntityHandle::Local(10),
            "Tilemap",
            "tile_size",
            FieldValue::I32(32),
        )
        .expect("the tile size writes");
    world
        .set_field(
            &registry,
            EntityHandle::Local(10),
            "Tilemap",
            "width",
            FieldValue::I32(4),
        )
        .expect("the same width writes");
    assert!(
        world.drain_script_warnings().is_empty(),
        "a tile size write or an unchanged width never degrades layers"
    );
    assert!(world.world().get::<TileCells>(ground).is_some());
    assert!(world.world().get::<CollisionCells>(blockers).is_some());

    world
        .set_field(
            &registry,
            EntityHandle::Local(10),
            "Tilemap",
            "width",
            FieldValue::I32(8),
        )
        .expect("the width write applies");
    assert_eq!(
        world
            .world()
            .get::<Tilemap>(map)
            .map(|map| (map.width, map.height)),
        Some((8, 2))
    );
    let warnings = world.drain_script_warnings();
    assert_eq!(warnings.len(), 2, "{warnings:?}");
    assert!(
        warnings
            .iter()
            .any(|warning| warning.contains("Ground") && warning.contains("cells dropped")),
        "the tile layer warns naming its node: {warnings:?}"
    );
    assert!(
        warnings
            .iter()
            .any(|warning| warning.contains("Blockers") && warning.contains("cells dropped")),
        "the collision layer warns naming its node: {warnings:?}"
    );
    assert!(
        world.world().get::<TileCells>(ground).is_none(),
        "the tile layer loses its stale cells"
    );
    assert!(
        world.world().get::<CollisionCells>(blockers).is_none(),
        "the collision layer loses its stale cells"
    );
    assert!(!world.blocked(map, 0, 0), "the old paint no longer blocks");
    assert!(
        !world.blocked(map, 1, 0),
        "the old collision no longer blocks"
    );
    assert!(
        !world.blocked(map, 4, 0),
        "the never-painted cell inside the grown map is free"
    );

    // Height changes degrade the same way.
    let (mut tall, _warnings) = load(&scene);
    tall.set_field(
        &registry,
        EntityHandle::Local(10),
        "Tilemap",
        "height",
        FieldValue::I32(3),
    )
    .expect("the height write applies");
    assert_eq!(tall.drain_script_warnings().len(), 2);
    assert!(tall.world().get::<TileCells>(live(&tall, 11)).is_none());
}

#[test]
fn readding_a_tilemap_component_degrades_stale_layers() {
    let scene = tilemap_scene();
    let (mut world, warnings) = load(&scene);
    assert!(warnings.is_empty(), "{warnings:?}");
    world.world_mut().insert_resource(solid_tileset_store());
    let registry = ComponentRegistry::with_builtins();
    let map = live(&world, 10);
    assert!(
        world.blocked(map, 0, 0),
        "the painted tile blocks before removal"
    );

    world
        .remove_component(&registry, EntityHandle::Local(10), "Tilemap")
        .expect("the Tilemap component detaches");
    assert!(
        world.drain_script_warnings().is_empty(),
        "detaching the map itself warns nothing"
    );
    world
        .add_component(&registry, EntityHandle::Local(10), "Tilemap")
        .expect("the Tilemap component reattaches with defaults");
    assert_eq!(
        world.world().get::<Tilemap>(map).copied(),
        Some(Tilemap::default()),
        "the re-added map is the default 64x64 grid"
    );
    let warnings = world.drain_script_warnings();
    assert_eq!(warnings.len(), 2, "{warnings:?}");
    assert!(
        warnings
            .iter()
            .any(|warning| warning.contains("Ground") && warning.contains("cells dropped")),
        "{warnings:?}"
    );
    assert!(
        warnings
            .iter()
            .any(|warning| warning.contains("Blockers") && warning.contains("cells dropped")),
        "{warnings:?}"
    );
    assert!(world.world().get::<TileCells>(live(&world, 11)).is_none());
    assert!(world
        .world()
        .get::<CollisionCells>(live(&world, 12))
        .is_none());
    assert!(!world.blocked(map, 0, 0), "the old paint never answers");
    assert!(
        !world.blocked(map, 5, 0),
        "the old paint never reindexes on the default grid"
    );

    // Re-adding a map of the same size keeps matching cells.
    let same = scene_json(vec![
        node(
            1,
            None,
            0,
            "Map",
            json!({
                "Transform": { "translation": [0, 0] },
                "Tilemap": { "width": 64, "height": 64, "tile_size": 16 },
            }),
        ),
        {
            let mut layer = node(
                2,
                Some(1),
                0,
                "Ground",
                json!({
                    "Transform": { "translation": [0, 0] },
                    "TileLayer": { "tileset": NIL_GUID, "collision": true },
                }),
            );
            layer["cells"] = json!("4096x0");
            layer
        },
    ]);
    let (mut kept, warnings) = load(&same);
    assert!(warnings.is_empty(), "{warnings:?}");
    kept.remove_component(&registry, EntityHandle::Local(1), "Tilemap")
        .expect("the map detaches");
    kept.add_component(&registry, EntityHandle::Local(1), "Tilemap")
        .expect("the map reattaches");
    assert!(
        kept.drain_script_warnings().is_empty(),
        "a same-size re-add keeps matching cells"
    );
    assert_eq!(
        kept.world()
            .get::<TileCells>(live(&kept, 2))
            .map(|cells| cells.0.len()),
        Some(4096)
    );
}

#[test]
fn moving_a_layer_to_a_differently_sized_tilemap_degrades_stale_cells() {
    let mut ground = node(
        11,
        Some(10),
        0,
        "Ground",
        json!({
            "Transform": { "translation": [0, 0] },
            "TileLayer": { "tileset": TILESET_GUID, "collision": true },
        }),
    );
    ground["cells"] = json!("1x5;3x0;9;3x0");
    let scene = scene_json(vec![
        node(
            10,
            None,
            0,
            "Map",
            json!({
                "Transform": { "translation": [0, 0] },
                "Tilemap": { "width": 4, "height": 2, "tile_size": 16 },
            }),
        ),
        ground,
        node(
            20,
            None,
            1,
            "WideMap",
            json!({
                "Transform": { "translation": [0, 0] },
                "Tilemap": { "width": 8, "height": 2, "tile_size": 16 },
            }),
        ),
    ]);
    let (mut world, warnings) = load(&scene);
    assert!(warnings.is_empty(), "{warnings:?}");
    world.world_mut().insert_resource(solid_tileset_store());
    let map_a = live(&world, 10);
    let map_b = live(&world, 20);
    assert!(world.blocked(map_a, 0, 0), "the paint blocks on map A");
    assert!(world.blocked(map_a, 0, 1), "the paint blocks on row 1");

    world
        .move_node(EntityHandle::Local(11), Some(EntityHandle::Local(20)), 0)
        .expect("the layer moves under the wide map");
    let warnings = world.drain_script_warnings();
    assert_eq!(warnings.len(), 1, "{warnings:?}");
    assert!(
        warnings[0].contains("Ground") && warnings[0].contains("cells dropped"),
        "the moved layer warns naming its node: {warnings:?}"
    );
    assert!(
        world.world().get::<TileCells>(live(&world, 11)).is_none(),
        "the moved layer loses its stale cells"
    );
    assert!(!world.blocked(map_a, 0, 0), "map A stops blocking");
    assert!(
        !world.blocked(map_b, 4, 0),
        "the wall painted at (0,1) never answers at (4,0)"
    );
    assert!(
        !world.blocked(map_b, 0, 1),
        "the paint does not silently vanish into a reindexed answer"
    );
}

#[test]
fn saving_and_reloading_after_a_resize_keeps_a_consistent_document() {
    let scene = tilemap_scene();
    let (mut world, warnings) = load(&scene);
    assert!(warnings.is_empty(), "{warnings:?}");
    let registry = ComponentRegistry::with_builtins();
    world
        .set_field(
            &registry,
            EntityHandle::Local(10),
            "Tilemap",
            "width",
            FieldValue::I32(8),
        )
        .expect("the width write applies");
    assert_eq!(world.drain_script_warnings().len(), 2);

    let (file, export_warnings) = world
        .export_scene_file_with_warnings(&registry)
        .expect("the edited world exports");
    assert!(export_warnings.is_empty(), "{export_warnings:?}");
    assert!(
        file.node(11).and_then(|row| row.cells.clone()).is_none(),
        "the degraded tile layer exports an absent cells field"
    );
    assert!(
        file.node(12).and_then(|row| row.cells.clone()).is_none(),
        "the degraded collision layer exports an absent cells field"
    );

    let mut reloaded = EngineWorld::new();
    let report = reloaded
        .spawn_scene_file(
            &format!("{}\n", file.to_json_string_pretty().expect("serializes")),
            AssetGuid::nil(),
            &PrefabLibrary::new(),
        )
        .expect("the exported scene reloads");
    assert!(
        report.warnings.is_empty(),
        "the reloaded document is consistent: {:?}",
        report.warnings
    );
    assert_eq!(
        reloaded.world().get::<TileCells>(live(&reloaded, 11)),
        Some(&TileCells(vec![0; 16])),
        "the reloaded tile layer is all empty on the resized grid"
    );
    assert_eq!(
        reloaded.world().get::<CollisionCells>(live(&reloaded, 12)),
        Some(&CollisionCells(vec![0; 16])),
        "the reloaded collision layer is all empty on the resized grid"
    );
    let (again, again_warnings) = reloaded
        .export_scene_file_with_warnings(&registry)
        .expect("the reloaded world exports");
    assert!(again_warnings.is_empty(), "{again_warnings:?}");
    assert!(again.node(11).and_then(|row| row.cells.clone()).is_none());
    assert!(again.node(12).and_then(|row| row.cells.clone()).is_none());
}

#[test]
fn duplicating_a_layer_after_a_resize_produces_a_consistent_empty_copy() {
    let scene = tilemap_scene();
    let (mut world, warnings) = load(&scene);
    assert!(warnings.is_empty(), "{warnings:?}");
    let registry = ComponentRegistry::with_builtins();
    world
        .set_field(
            &registry,
            EntityHandle::Local(10),
            "Tilemap",
            "width",
            FieldValue::I32(8),
        )
        .expect("the width write applies");
    assert_eq!(world.drain_script_warnings().len(), 2);

    let report = world
        .duplicate_node(&registry, EntityHandle::Local(11), 20)
        .expect("the tile layer duplicates");
    assert!(
        report.warnings.is_empty(),
        "the source is already degraded, so the copy drops nothing: {:?}",
        report.warnings
    );
    assert_eq!(
        world.world().get::<TileCells>(live(&world, 20)),
        Some(&TileCells(vec![0; 16])),
        "the copy is an all-empty layer of the resized map"
    );
    let report = world
        .duplicate_node(&registry, EntityHandle::Local(12), 30)
        .expect("the collision layer duplicates");
    assert!(report.warnings.is_empty(), "{:?}", report.warnings);
    assert_eq!(
        world.world().get::<CollisionCells>(live(&world, 30)),
        Some(&CollisionCells(vec![0; 16])),
        "the collision copy is all empty of the resized map"
    );
}

fn hostile_layer_scene(width: u32, height: u32, cells: &str) -> String {
    let mut layer = node(
        2,
        Some(1),
        0,
        "Layer",
        json!({
            "Transform": { "translation": [0, 0] },
            "TileLayer": { "tileset": NIL_GUID, "collision": true },
        }),
    );
    layer["cells"] = Value::String(cells.to_owned());
    scene_json(vec![
        node(
            1,
            None,
            0,
            "Map",
            json!({
                "Transform": { "translation": [0, 0] },
                "Tilemap": { "width": width, "height": height, "tile_size": 16 },
            }),
        ),
        layer,
    ])
}

#[test]
fn capped_and_huge_rle_runs_decode_linearly_and_drop_the_layer() {
    let started = std::time::Instant::now();
    let (world, warnings) = load(&hostile_layer_scene(1, 1, "18446744073709551615x1"));
    let elapsed = started.elapsed();
    assert!(
        warnings
            .iter()
            .any(|warning| warning.contains("more than 2000000 cells")),
        "a u64::MAX run count is refused immediately: {warnings:?}"
    );
    assert!(world.world().get::<TileCells>(live(&world, 2)).is_none());
    assert!(
        elapsed.as_secs() < 10,
        "a huge run count must be refused quickly, took {elapsed:?}"
    );

    let started = std::time::Instant::now();
    let (world, warnings) = load(&hostile_layer_scene(1, 1, "2000000x1"));
    let elapsed = started.elapsed();
    assert!(
        warnings
            .iter()
            .any(|warning| warning.contains("does not match the Tilemap's 1 cells")),
        "the capped decode is refused on length: {warnings:?}"
    );
    assert!(world.world().get::<TileCells>(live(&world, 2)).is_none());
    assert!(
        elapsed.as_secs() < 10,
        "the 2M-cell decode must stay linear, took {elapsed:?}"
    );
}

fn transformed_tilemap_world(
    translation: [f32; 2],
    rotation: f32,
    scale: [f32; 2],
) -> (EngineWorld, Entity) {
    let scene = scene_json(vec![
        node(
            10,
            None,
            0,
            "Map",
            json!({
                "Transform": {
                    "translation": translation,
                    "rotation": rotation,
                    "scale": scale,
                },
                "Tilemap": { "width": 4, "height": 4, "tile_size": 16 },
            }),
        ),
        node(
            11,
            Some(10),
            0,
            "Ground",
            json!({
                "Transform": { "translation": [0, 0] },
                "TileLayer": { "tileset": TILESET_GUID, "collision": true },
            }),
        ),
    ])
    .replace(
        "\"name\":\"Ground\"",
        "\"name\":\"Ground\",\"cells\":\"9x0;5;6x0\"",
    );
    let (mut world, warnings) = load(&scene);
    assert!(warnings.is_empty(), "{warnings:?}");
    world.world_mut().insert_resource(solid_tileset_store());
    let map = live(&world, 10);
    (world, map)
}

fn transformed_cell_point(
    world: &EngineWorld,
    map: Entity,
    cell: (f32, f32),
    fraction: (f32, f32),
) -> (f32, f32) {
    let global = *world
        .world()
        .get::<GlobalTransform>(map)
        .expect("map global");
    let local = Vec2::new((cell.0 + fraction.0) * 16.0, (cell.1 + fraction.1) * 16.0);
    let world_point = global.transform_point(local);
    (world_point.x, world_point.y)
}

#[test]
fn blocked_at_follows_rotation_scale_and_mirror() {
    let solid_cell = (1.0_f32, 2.0_f32);
    let hollow_cells = [(0.0_f32, 0.0_f32), (3.0, 3.0), (2.0, 1.0)];
    let transforms = [
        (
            [32.0_f32, -8.0],
            std::f32::consts::FRAC_PI_2,
            [1.0_f32, 1.0],
        ),
        ([10.0, 20.0], 0.0, [2.0, 2.0]),
        ([10.0, 20.0], 0.0, [-1.0, 1.0]),
        ([10.0, 20.0], 0.0, [1.0, -1.0]),
        ([40.0, 10.0], std::f32::consts::FRAC_PI_2, [2.0, -2.0]),
    ];
    for (translation, rotation, scale) in transforms {
        let (world, map) = transformed_tilemap_world(translation, rotation, scale);
        for fraction in [(0.1_f32, 0.1_f32), (0.5, 0.5), (0.9, 0.9)] {
            let (x, y) = transformed_cell_point(&world, map, solid_cell, fraction);
            assert!(
                world.blocked_at(map, x, y),
                "solid cell {solid_cell:?} point {fraction:?} under {translation:?}/{rotation}/{scale:?} maps to ({x}, {y})"
            );
        }
        for cell in hollow_cells {
            let (x, y) = transformed_cell_point(&world, map, cell, (0.5, 0.5));
            assert!(
                !world.blocked_at(map, x, y),
                "hollow cell {cell:?} under {translation:?}/{rotation}/{scale:?} maps to ({x}, {y})"
            );
        }
        assert!(
            world.blocked(map, 1, 2),
            "blocked keeps cell coordinates under a transformed map"
        );
        assert!(!world.blocked(map, 0, 0));
    }
}

#[test]
fn blocked_at_answers_false_for_a_non_invertible_or_missing_transform() {
    let (world, map) = transformed_tilemap_world([10.0, 20.0], 0.3, [0.0, 2.0]);
    let (solid_x, solid_y) = transformed_cell_point(&world, map, (1.0, 2.0), (0.5, 0.5));
    assert!(
        !world.blocked_at(map, solid_x, solid_y),
        "a determinant-zero transform answers false"
    );

    let (world, map) = transformed_tilemap_world([10.0, 20.0], 0.0, [1e-5, 1e-5]);
    let (solid_x, solid_y) = transformed_cell_point(&world, map, (1.0, 2.0), (0.5, 0.5));
    assert!(
        !world.blocked_at(map, solid_x, solid_y),
        "a determinant below 1e-9 answers false"
    );

    let (mut world, map) = transformed_tilemap_world([10.0, 20.0], 0.0, [1.0, 1.0]);
    let (solid_x, solid_y) = transformed_cell_point(&world, map, (1.0, 2.0), (0.5, 0.5));
    assert!(
        !world.blocked_at(map, f32::NAN, solid_y),
        "NaN x answers false"
    );
    assert!(
        !world.blocked_at(map, solid_x, f32::INFINITY),
        "infinite y answers false"
    );
    let bare = world
        .world_mut()
        .spawn(Tilemap {
            width: 4,
            height: 4,
            tile_size: 16,
        })
        .id();
    assert!(
        !world.blocked_at(bare, solid_x, solid_y),
        "a missing transform answers false"
    );
    assert!(
        world.blocked_at(map, solid_x, solid_y),
        "the intact map still answers true"
    );
}

/// A tile set store whose single source names a 4 x 4 atlas grid.
fn grid_tileset_store() -> TileSetStore {
    let entry = TileSetEntry {
        tile_size: [16, 16],
        solid: std::collections::BTreeSet::new(),
        sources: vec![TileSetSourceEntry {
            texture: AssetGuid::parse("0193c0de-0000-7000-8000-0000000000a1")
                .expect("texture guid"),
            columns: 4,
            rows: 4,
        }],
        terrains: Vec::new(),
    };
    let mut entries = std::collections::BTreeMap::new();
    entries.insert(
        AssetGuid::parse(TILESET_GUID).expect("tileset guid"),
        std::sync::Arc::new(entry),
    );
    TileSetStore::new(entries)
}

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

/// Texture slots binding the source texture of `grid_tileset_store` to a
/// 4 x 4 sliced atlas, as a loaded host world carries them.
fn grid_texture_slots() -> TextureSlots {
    let mut slots = TextureSlots::new();
    slots.set_binding(
        AssetGuid::parse("0193c0de-0000-7000-8000-0000000000a1").expect("texture guid"),
        TextureBinding::with_regions(1, grid_uvs(4, 4)),
    );
    slots
}

#[test]
fn tile_layer_info_matrix_matches_the_tilemap_axes() {
    let cases = [
        (
            [32.0_f32, -8.0],
            std::f32::consts::FRAC_PI_2,
            [1.0_f32, 1.0],
        ),
        ([10.0, 20.0], 0.0, [-1.0, 1.0]),
        ([40.0, 10.0], std::f32::consts::FRAC_PI_2, [2.0, -2.0]),
    ];
    for (translation, rotation, scale) in cases {
        let (world, map) = transformed_tilemap_world(translation, rotation, scale);
        let global = *world
            .world()
            .get::<GlobalTransform>(map)
            .expect("map transform");
        let linear = global.linear();
        let origin = global.translation();
        let info = tile_layer_info(world.world(), EntityHandle::Local(11))
            .expect("Ground is a tile layer");
        assert_eq!(info.map, EntityHandle::Local(10));
        assert_eq!(info.kind, "tile");
        assert_eq!((info.width, info.height, info.tile_size), (4, 4, 16));
        assert_eq!(info.cells.as_deref(), Some("9x0;5;6x0"));
        assert_eq!(
            info.matrix,
            Some([
                linear.x_axis.x,
                linear.x_axis.y,
                linear.y_axis.x,
                linear.y_axis.y,
                origin.x,
                origin.y,
            ]),
            "matrix follows GlobalTransform axes under {translation:?}/{rotation}/{scale:?}"
        );
    }
}

#[test]
fn tile_layer_info_matrix_is_null_for_non_finite_and_singular_transforms() {
    for scale in [[0.0_f32, 2.0], [1e-5, 1e-5]] {
        let (world, _) = transformed_tilemap_world([10.0, 20.0], 0.3, scale);
        let info = tile_layer_info(world.world(), EntityHandle::Local(11))
            .expect("Ground is a tile layer");
        assert_eq!(
            info.matrix, None,
            "a singular scale {scale:?} gives a null matrix"
        );
    }

    let (mut world, map) = transformed_tilemap_world([10.0, 20.0], 0.0, [1.0, 1.0]);
    let non_finite = GlobalTransform(
        LocalTransform {
            translation: Vec2::new(f32::NAN, 0.0),
            ..LocalTransform::default()
        }
        .to_affine(),
    );
    world.world_mut().entity_mut(map).insert(non_finite);
    let info =
        tile_layer_info(world.world(), EntityHandle::Local(11)).expect("Ground is a tile layer");
    assert_eq!(
        info.matrix, None,
        "a non-finite Tilemap transform gives a null matrix"
    );
}

#[test]
fn tile_layer_info_reads_layers_unbound_missing_and_dropped() {
    let (world, warnings) = load(&tilemap_scene());
    assert!(warnings.is_empty(), "{warnings:?}");
    let blockers =
        tile_layer_info(world.world(), EntityHandle::Local(12)).expect("Blockers is a layer");
    assert_eq!(blockers.kind, "collision");
    assert_eq!(blockers.map, EntityHandle::Local(10));
    assert_eq!(blockers.cells.as_deref(), Some("2;3x1;4x0"));
    assert_eq!(
        blockers.matrix,
        Some([1.0, 0.0, 0.0, 1.0, 0.0, 0.0]),
        "an identity Tilemap gives the identity matrix"
    );
    assert_eq!(
        tile_layer_info(world.world(), EntityHandle::Local(10)),
        None,
        "a non-layer entity reads null"
    );

    let scene = scene_json(vec![
        node(
            10,
            None,
            0,
            "Map",
            json!({
                "Transform": { "translation": [0, 0] },
                "Tilemap": { "width": 4, "height": 2, "tile_size": 16 },
            }),
        ),
        node(
            11,
            Some(10),
            0,
            "Unbound",
            json!({
                "Transform": { "translation": [0, 0] },
                "TileLayer": { "tileset": NIL_GUID, "collision": true },
            }),
        ),
        node(
            12,
            Some(10),
            1,
            "Missing",
            json!({
                "Transform": { "translation": [0, 0] },
                "TileLayer": { "tileset": OTHER_TILESET_GUID, "collision": true },
            }),
        ),
        node(
            13,
            Some(10),
            2,
            "Broken",
            json!({
                "Transform": { "translation": [0, 0] },
                "TileLayer": { "tileset": TILESET_GUID, "collision": true },
            }),
        ),
    ])
    .replace(
        "\"name\":\"Unbound\"",
        "\"name\":\"Unbound\",\"cells\":\"8x0\"",
    )
    .replace(
        "\"name\":\"Missing\"",
        "\"name\":\"Missing\",\"cells\":\"8x0\"",
    )
    .replace(
        "\"name\":\"Broken\"",
        "\"name\":\"Broken\",\"cells\":\"3x1\"",
    );
    let (world, warnings) = load(&scene);
    assert_eq!(warnings.len(), 1, "{warnings:?}");
    for id in [11u32, 12u32] {
        let info = tile_layer_info(world.world(), EntityHandle::Local(id))
            .unwrap_or_else(|| panic!("layer {id} is a layer"));
        assert_eq!(
            info.cells.as_deref(),
            Some("8x0"),
            "layer {id} still reports canonical RLE"
        );
    }
    let broken =
        tile_layer_info(world.world(), EntityHandle::Local(13)).expect("Broken is a layer");
    assert_eq!(
        broken.cells, None,
        "a layer whose cells the engine dropped reads null cells"
    );
}

#[test]
fn set_layer_cells_refuses_every_bad_input_and_keeps_the_cells() {
    let (mut world, warnings) = load(&tilemap_scene());
    assert!(warnings.is_empty(), "{warnings:?}");
    world.world_mut().insert_resource(grid_tileset_store());
    let ground = EntityHandle::Local(11);
    let blockers = EntityHandle::Local(12);
    let original_tile = world
        .world()
        .get::<TileCells>(live(&world, 11))
        .expect("Ground cells")
        .0
        .clone();
    let original_collision = world
        .world()
        .get::<CollisionCells>(live(&world, 12))
        .expect("Blockers cells")
        .0
        .clone();
    assert!(
        set_layer_cells(world.world_mut(), ground, "8x1").is_err(),
        "a key whose source texture is not loaded is refused"
    );
    assert_eq!(
        world
            .world()
            .get::<TileCells>(live(&world, 11))
            .map(|cells| cells.0.clone()),
        Some(original_tile.clone()),
        "the refused key leaves the tile cells untouched"
    );
    world.world_mut().insert_resource(grid_texture_slots());

    let bad_tile = [
        ("7x0", "length shorter than the map"),
        ("9x0", "length longer than the map"),
        ("", "empty text"),
        ("8x", "missing value"),
        ("2x;6x0", "empty run"),
        ("eight", "not a number"),
        ("8x16777217", "key above MAX_TILE_KEY"),
        ("8x65537", "source past the tileset's sources"),
        ("8x5", "atlas cell outside the source grid"),
    ];
    for (rle, label) in bad_tile {
        assert!(
            set_layer_cells(world.world_mut(), ground, rle).is_err(),
            "{label}: {rle:?} is refused"
        );
        assert_eq!(
            world
                .world()
                .get::<TileCells>(live(&world, 11))
                .map(|cells| cells.0.clone()),
            Some(original_tile.clone()),
            "{label} leaves the tile cells untouched"
        );
    }

    let bad_collision = [
        ("8x2", "value 2"),
        ("8x255", "value 255"),
        ("7x0", "length mismatch"),
        ("", "empty text"),
        ("8x", "missing value"),
    ];
    for (rle, label) in bad_collision {
        assert!(
            set_layer_cells(world.world_mut(), blockers, rle).is_err(),
            "{label}: {rle:?} is refused"
        );
        assert_eq!(
            world
                .world()
                .get::<CollisionCells>(live(&world, 12))
                .map(|cells| cells.0.clone()),
            Some(original_collision.clone()),
            "{label} leaves the collision cells untouched"
        );
    }

    assert!(
        set_layer_cells(world.world_mut(), EntityHandle::Local(10), "8x0").is_err(),
        "a Tilemap is not a layer"
    );
    assert!(
        set_layer_cells(world.world_mut(), EntityHandle::Local(999), "8x0").is_err(),
        "a dead handle is refused"
    );

    let scene = scene_json(vec![
        node(
            1,
            None,
            0,
            "Map",
            json!({
                "Transform": { "translation": [0, 0] },
                "Tilemap": { "width": 4, "height": 2, "tile_size": 16 },
            }),
        ),
        node(
            2,
            Some(1),
            0,
            "Missing",
            json!({
                "Transform": { "translation": [0, 0] },
                "TileLayer": { "tileset": OTHER_TILESET_GUID, "collision": true },
            }),
        ),
        node(
            3,
            Some(1),
            1,
            "Unbound",
            json!({
                "Transform": { "translation": [0, 0] },
                "TileLayer": { "tileset": NIL_GUID, "collision": true },
            }),
        ),
    ]);
    let (mut world, warnings) = load(&scene);
    assert!(warnings.is_empty(), "{warnings:?}");
    world.world_mut().insert_resource(grid_tileset_store());
    world.world_mut().insert_resource(grid_texture_slots());
    for id in [2u32, 3u32] {
        assert!(
            set_layer_cells(world.world_mut(), EntityHandle::Local(id), "8x1").is_err(),
            "layer {id} has no loaded tileset for a non-zero key"
        );
        assert_eq!(
            world.world().get::<TileCells>(live(&world, id)),
            Some(&TileCells(vec![0; 8])),
            "layer {id} keeps its all-empty cells"
        );
    }
}

#[test]
fn set_layer_cells_replaces_valid_tile_and_collision_cells() {
    let (mut world, warnings) = load(&tilemap_scene());
    assert!(warnings.is_empty(), "{warnings:?}");
    world.world_mut().insert_resource(grid_tileset_store());
    world.world_mut().insert_resource(grid_texture_slots());

    set_layer_cells(world.world_mut(), EntityHandle::Local(11), "1;2;3;4;4x0")
        .expect("keys resolve inside the 4x4 source grid");
    assert_eq!(
        world.world().get::<TileCells>(live(&world, 11)),
        Some(&TileCells(vec![1, 2, 3, 4, 0, 0, 0, 0]))
    );
    let info =
        tile_layer_info(world.world(), EntityHandle::Local(11)).expect("Ground is a tile layer");
    assert_eq!(info.cells.as_deref(), Some("1;2;3;4;4x0"));

    set_layer_cells(world.world_mut(), EntityHandle::Local(12), "2x1;6x0")
        .expect("collision values 0 and 1 are accepted");
    assert_eq!(
        world.world().get::<CollisionCells>(live(&world, 12)),
        Some(&CollisionCells(vec![1, 1, 0, 0, 0, 0, 0, 0]))
    );
    let info =
        tile_layer_info(world.world(), EntityHandle::Local(12)).expect("Blockers is a layer");
    assert_eq!(info.cells.as_deref(), Some("2x1;6x0"));

    world.refresh_tiles();
    assert!(
        world.drain_script_warnings().is_empty(),
        "the accepted keys bake without degrading the layer"
    );

    let scene = scene_json(vec![
        node(
            1,
            None,
            0,
            "Map",
            json!({
                "Transform": { "translation": [0, 0] },
                "Tilemap": { "width": 4, "height": 2, "tile_size": 16 },
            }),
        ),
        node(
            2,
            Some(1),
            0,
            "Broken",
            json!({
                "Transform": { "translation": [0, 0] },
                "TileLayer": { "tileset": TILESET_GUID, "collision": false },
            }),
        ),
    ])
    .replace(
        "\"name\":\"Broken\"",
        "\"name\":\"Broken\",\"cells\":\"3x1\"",
    );
    let (mut world, warnings) = load(&scene);
    assert_eq!(warnings.len(), 1, "{warnings:?}");
    world.world_mut().insert_resource(grid_tileset_store());
    world.world_mut().insert_resource(grid_texture_slots());
    set_layer_cells(world.world_mut(), EntityHandle::Local(2), "8x1")
        .expect("a dropped layer accepts a valid replacement");
    assert_eq!(
        world.world().get::<TileCells>(live(&world, 2)),
        Some(&TileCells(vec![1; 8]))
    );
}

fn terrain_tileset_store(terrains: Vec<TerrainEntry>) -> TileSetStore {
    let entry = TileSetEntry {
        tile_size: [16, 16],
        solid: std::collections::BTreeSet::new(),
        sources: vec![TileSetSourceEntry {
            texture: AssetGuid::parse("0193c0de-0000-7000-8000-0000000000a1").expect("guid"),
            columns: 4,
            rows: 4,
        }],
        terrains,
    };
    let mut entries = std::collections::BTreeMap::new();
    entries.insert(
        AssetGuid::parse(TILESET_GUID).expect("fixed guid parses"),
        std::sync::Arc::new(entry),
    );
    TileSetStore::new(entries)
}

fn terrain_entry(id: u16, level: u16, blocking: bool) -> TerrainEntry {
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

fn terrain_scene(cells: &str, collision: bool) -> String {
    scene_json(vec![
        node(
            10,
            None,
            0,
            "Map",
            json!({
                "Transform": { "translation": [0, 0] },
                "Tilemap": { "width": 3, "height": 2, "tile_size": 16 },
            }),
        ),
        {
            let mut layer = node(
                11,
                Some(10),
                0,
                "Ground",
                json!({
                    "Transform": { "translation": [0, 0] },
                    "TerrainLayer": { "tileset": TILESET_GUID, "collision": collision },
                }),
            );
            layer["cells"] = json!(cells);
            layer
        },
    ])
}

#[test]
fn terrain_layer_parses_exports_hashes_snapshots_and_saves() {
    let scene = terrain_scene("2x3;65535;0;1;2", true);
    let (mut world, warnings) = load(&scene);
    assert!(warnings.is_empty(), "{warnings:?}");
    let layer = live(&world, 11);
    assert_eq!(
        world.world().get::<TerrainCells>(layer),
        Some(&TerrainCells(vec![3, 3, 65535, 0, 1, 2]))
    );
    assert_eq!(
        world.world().get::<TerrainLayer>(layer),
        Some(&TerrainLayer {
            tileset: TILESET_GUID.to_owned(),
            collision: true,
        })
    );
    assert!(world.world().get::<TileLayer>(layer).is_none());

    let registry = ComponentRegistry::with_builtins();
    let (file, export_warnings) = world
        .export_scene_file_with_warnings(&registry)
        .expect("the scene exports");
    assert!(export_warnings.is_empty(), "{export_warnings:?}");
    assert_eq!(
        file.node(11).and_then(|row| row.cells.clone()),
        Some(json!("2x3;65535;0;1;2"))
    );
    assert!(file
        .node(11)
        .expect("layer row")
        .components
        .contains_key("TerrainLayer"));

    let digest = state_hash(world.world()).expect("the world hashes");
    let copy = world.snapshot_world().expect("the world snapshots");
    assert_eq!(
        state_hash(copy.world()).expect("the copy hashes"),
        digest,
        "the play snapshot carries terrain components"
    );
    let copied_cells = copy
        .world()
        .iter_entities()
        .find(|entity| entity.contains::<TerrainCells>())
        .and_then(|entity| entity.get::<TerrainCells>().cloned());
    assert_eq!(copied_cells, Some(TerrainCells(vec![3, 3, 65535, 0, 1, 2])));

    let body = world.save_body().expect("the world saves");
    let restored_world =
        EngineWorld::load_body(WORLD_SAVE_VERSION, &body).expect("the saved body restores");
    assert_eq!(
        state_hash(restored_world.world()).expect("the restored world hashes"),
        digest,
        "terrain components and raw cells survive a save round trip"
    );
    let restored_layer = live(&restored_world, 11);
    assert_eq!(
        restored_world.world().get::<TerrainCells>(restored_layer),
        Some(&TerrainCells(vec![3, 3, 65535, 0, 1, 2]))
    );

    world
        .world_mut()
        .get_mut::<TerrainCells>(layer)
        .expect("the terrain layer carries cells")
        .0[0] = 9;
    assert_ne!(
        state_hash(world.world()).expect("the world hashes"),
        digest,
        "changing one terrain cell moves the digest"
    );
}

#[test]
fn a_terrain_layer_with_bad_cells_degrades_with_one_warning_and_no_collision() {
    for scene in [
        terrain_scene("5x1", true),
        terrain_scene("6x70000", true),
        terrain_scene("not rle", true),
    ] {
        let (mut world, warnings) = load(&scene);
        assert_eq!(warnings.len(), 1, "{warnings:?}");
        assert!(
            warnings[0].contains("TerrainLayer") && warnings[0].contains("cells dropped"),
            "{warnings:?}"
        );
        let layer = live(&world, 11);
        assert_eq!(
            world.world().get::<TerrainCells>(layer),
            None,
            "the bad cells are dropped"
        );
        world
            .world_mut()
            .insert_resource(terrain_tileset_store(vec![terrain_entry(1, 0, true)]));
        assert!(
            !world.blocked(live(&world, 10), 0, 0),
            "a layer without dense cells never collides"
        );
    }

    // A malformed TerrainLayer component itself degrades to the unbound
    // default and still gets the map's all-empty cells.
    let bad_component = scene_json(vec![
        node(
            1,
            None,
            0,
            "Map",
            json!({
                "Transform": { "translation": [0, 0] },
                "Tilemap": { "width": 2, "height": 1, "tile_size": 16 },
            }),
        ),
        node(
            2,
            Some(1),
            0,
            "Layer",
            json!({
                "Transform": { "translation": [0, 0] },
                "TerrainLayer": { "tileset": "not-a-guid", "collision": true },
            }),
        ),
    ]);
    let (world, warnings) = load(&bad_component);
    assert!(
        warnings
            .iter()
            .any(|warning| warning.contains("TerrainLayer") && warning.contains("UUID")),
        "{warnings:?}"
    );
    assert_eq!(
        world.world().get::<TerrainLayer>(live(&world, 2)),
        Some(&TerrainLayer::default())
    );
    assert_eq!(
        world.world().get::<TerrainCells>(live(&world, 2)),
        Some(&TerrainCells(vec![0, 0]))
    );
}

#[test]
fn blocked_composes_a_blocking_terrain_source() {
    let scene = scene_json(vec![
        node(
            10,
            None,
            0,
            "Map",
            json!({
                "Transform": { "translation": [0, 0] },
                "Tilemap": { "width": 4, "height": 2, "tile_size": 16 },
            }),
        ),
        {
            let mut layer = node(
                11,
                Some(10),
                0,
                "Ground",
                json!({
                    "Transform": { "translation": [0, 0] },
                    "TerrainLayer": { "tileset": TILESET_GUID, "collision": true },
                }),
            );
            layer["cells"] = json!("2x1;2;3;4x0");
            layer
        },
        {
            let mut off = node(
                12,
                Some(10),
                1,
                "Off",
                json!({
                    "Transform": { "translation": [0, 0] },
                    "TerrainLayer": { "tileset": TILESET_GUID, "collision": false },
                }),
            );
            off["cells"] = json!("8x1");
            off
        },
    ]);
    let (mut world, warnings) = load(&scene);
    assert!(warnings.is_empty(), "{warnings:?}");
    let map = live(&world, 10);
    let layer = live(&world, 11);
    world
        .world_mut()
        .insert_resource(terrain_tileset_store(vec![
            terrain_entry(1, 0, true),
            terrain_entry(2, 1, false),
        ]));
    assert!(world.blocked(map, 0, 0), "the blocking terrain cell blocks");
    assert!(world.blocked(map, 1, 0), "the blocking terrain cell blocks");
    assert!(!world.blocked(map, 2, 0), "a non-blocking terrain does not");
    assert!(!world.blocked(map, 3, 0), "an unknown id does not block");
    assert!(!world.blocked(map, 0, 1), "an unset cell does not block");
    assert!(
        !world.blocked(map, 1, 1),
        "a collision-off terrain layer contributes nothing"
    );
    assert!(world.blocked(map, 4, 0), "outside the map stays blocked");

    world.world_mut().remove_resource::<TileSetStore>();
    assert!(
        !world.blocked(map, 0, 0),
        "a missing tile set makes the terrain source contribute nothing"
    );
    world
        .world_mut()
        .insert_resource(terrain_tileset_store(vec![terrain_entry(1, 0, true)]));
    world.world_mut().entity_mut(layer).remove::<TerrainCells>();
    assert!(
        !world.blocked(map, 0, 0),
        "a degraded terrain layer contributes nothing"
    );
    let unbound = scene_json(vec![
        node(
            10,
            None,
            0,
            "Map",
            json!({
                "Transform": { "translation": [0, 0] },
                "Tilemap": { "width": 2, "height": 1, "tile_size": 16 },
            }),
        ),
        {
            let mut layer = node(
                11,
                Some(10),
                0,
                "Ground",
                json!({
                    "Transform": { "translation": [0, 0] },
                    "TerrainLayer": { "tileset": NIL_GUID, "collision": true },
                }),
            );
            layer["cells"] = json!("2x1");
            layer
        },
    ]);
    let (unbound, _) = load(&unbound);
    assert!(
        !unbound.blocked(live(&unbound, 10), 0, 0),
        "an unbound terrain layer never blocks"
    );
}

#[test]
fn blocked_answers_a_collision_cell_on_an_off_tile_layer_entity() {
    let scene = scene_json(vec![node(
        10,
        None,
        0,
        "Map",
        json!({
            "Transform": { "translation": [0, 0] },
            "Tilemap": { "width": 4, "height": 2, "tile_size": 16 },
        }),
    )]);
    let (mut world, warnings) = load(&scene);
    assert!(warnings.is_empty(), "{warnings:?}");
    let map = live(&world, 10);
    let mut entry = TileSetEntry::default();
    // Tile key 1 decodes to source 0, col 0, row 0.
    entry.solid.insert(TileSetEntry::solid_key(0, 0, 0));
    let mut entries = std::collections::BTreeMap::new();
    entries.insert(
        AssetGuid::parse(TILESET_GUID).expect("guid"),
        std::sync::Arc::new(entry),
    );
    world
        .world_mut()
        .insert_resource(TileSetStore::new(entries));
    world.world_mut().spawn((
        ChildOf(map),
        TileLayer {
            tileset: TILESET_GUID.to_owned(),
            collision: false,
        },
        TileCells(vec![1, 0, 0, 0, 0, 0, 0, 0]),
        CollisionLayer,
        CollisionCells(vec![0, 1, 0, 0, 0, 0, 0, 0]),
    ));
    assert!(
        world.blocked(map, 1, 0),
        "the CollisionLayer cell 1 blocks even though the entity also holds an off TileLayer"
    );
    assert!(
        !world.blocked(map, 0, 0),
        "the off TileLayer's solid key does not block"
    );
}

#[test]
fn terrain_layer_edits_accept_u16_cells_and_refuse_bad_input() {
    let scene = terrain_scene("6x0", true);
    let (mut world, warnings) = load(&scene);
    assert!(warnings.is_empty(), "{warnings:?}");
    world
        .world_mut()
        .insert_resource(terrain_tileset_store(vec![
            terrain_entry(1, 0, true),
            terrain_entry(300, 1, false),
            terrain_entry(65535, 2, false),
        ]));
    let handle = EntityHandle::Local(11);
    let layer = live(&world, 11);

    set_layer_cells(world.world_mut(), handle, "1;300;4x65535")
        .expect("values above 255 fit the u16 terrain plane");
    assert_eq!(
        world.world().get::<TerrainCells>(layer),
        Some(&TerrainCells(vec![1, 300, 65535, 65535, 65535, 65535]))
    );

    for (rle, needle) in [
        ("6x65536", "outside 0..=65535"),
        ("5x1", "length 5"),
        ("1;7;4x0", "no such terrain"),
    ] {
        let error = set_layer_cells(world.world_mut(), handle, rle)
            .expect_err("the bad terrain cells must be refused");
        assert!(
            error.to_string().contains(needle),
            "{needle:?} not in {error}"
        );
        assert_eq!(
            world.world().get::<TerrainCells>(layer),
            Some(&TerrainCells(vec![1, 300, 65535, 65535, 65535, 65535])),
            "a refused write leaves the cells untouched"
        );
    }

    let dense = vec![300u16; 6];
    set_terrain_cells(world.world_mut(), handle, &dense).expect("dense terrain cells apply");
    assert_eq!(
        world.world().get::<TerrainCells>(layer),
        Some(&TerrainCells(dense))
    );
    let error = set_terrain_cells(world.world_mut(), handle, &[1, 2])
        .expect_err("a short terrain plane is refused");
    assert!(error.to_string().contains("length 2"), "{error}");
}

#[test]
fn terrain_layer_edits_through_the_registry_and_exports_its_cells() {
    let scene = terrain_scene("6x1", true);
    let (mut world, warnings) = load(&scene);
    assert!(warnings.is_empty(), "{warnings:?}");
    let registry = ComponentRegistry::with_builtins();
    world
        .set_field(
            &registry,
            EntityHandle::Local(11),
            "TerrainLayer",
            "collision",
            FieldValue::Bool(false),
        )
        .expect("the terrain collision flag writes");
    world
        .set_field(
            &registry,
            EntityHandle::Local(11),
            "TerrainLayer",
            "tileset",
            FieldValue::String(OTHER_TILESET_GUID.to_owned()),
        )
        .expect("the terrain tileset writes");
    let file = world
        .export_scene_file(&registry)
        .expect("the edited world exports");
    let layer = &file.node(11).expect("layer row").components["TerrainLayer"];
    assert_eq!(layer["collision"], json!(false));
    assert_eq!(layer["tileset"], json!(OTHER_TILESET_GUID));

    let attached = world.world_mut().spawn_empty().id();
    let handle = EntityHandle::Runtime(colina_engine::EntityId::from_entity(attached));
    world
        .add_component(&registry, handle, "TerrainLayer")
        .expect("the terrain layer attaches");
    assert!(world.world().get::<TerrainLayer>(attached).is_some());
    world
        .remove_component(&registry, handle, "TerrainLayer")
        .expect("the terrain layer detaches");
    assert!(world.world().get::<TerrainLayer>(attached).is_none());
}

#[test]
fn a_world_without_a_terrain_layer_keeps_the_digest_it_had_before() {
    let scene = tilemap_scene();
    let (mut world, warnings) = load(&scene);
    assert!(warnings.is_empty(), "{warnings:?}");
    let baseline = state_hash(world.world()).expect("the world hashes");
    assert_eq!(
        baseline.to_hex(),
        "3a688ecd09425cb3f2f7891853f6ce13",
        "a world without a terrain layer hashes bit-identically to before terrain"
    );

    let layer = live(&world, 11);
    world
        .world_mut()
        .entity_mut(layer)
        .insert(TerrainLayer::default());
    assert_ne!(
        state_hash(world.world()).expect("the world hashes"),
        baseline,
        "attaching a terrain layer adds its block"
    );
    world
        .world_mut()
        .entity_mut(layer)
        .insert(TerrainCells(vec![1, 2, 3, 4, 5, 6, 7, 8]));
    assert_ne!(
        state_hash(world.world()).expect("the world hashes"),
        baseline
    );
    world.world_mut().entity_mut(layer).remove::<TerrainLayer>();
    world.world_mut().entity_mut(layer).remove::<TerrainCells>();
    assert_eq!(
        state_hash(world.world()).expect("the world hashes"),
        baseline,
        "removing the terrain blocks restores the exact digest"
    );
}
