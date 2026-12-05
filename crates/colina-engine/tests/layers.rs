//! Visibility-layer slots and mask: bit order, render-index filtering and
//! picking all answer from one mask, independently of the render order.

use bevy_ecs::prelude::*;
use serde_json::{json, Value};

use colina_engine::components::Velocity;
use colina_engine::layers::{
    layer_visible, LayerDef, LayerMask, VisibilityLayer, DEFAULT_LAYER, LAYERS, LAYER_COUNT,
    LAYER_MASK_ALL,
};
use colina_engine::ordering::RenderOrder;
use colina_engine::pick::resolve_handle;
use colina_engine::scene::PrefabLibrary;
use colina_engine::{AssetGuid, EngineWorld, EntityHandle, SceneFile};

/// A still sprite on the given render-order layer and visibility-layer slot;
/// the monster prefab supplies the transform, size and serial the columns and
/// picking need, and removing `Velocity` keeps it still across ticks.
fn sprite(
    world: &mut EngineWorld,
    x: f32,
    y: f32,
    render_order_layer: i16,
    visibility_slot: u8,
) -> Entity {
    let entity = world.spawn_monster(x, y);
    let mut entity_mut = world.world_mut().entity_mut(entity);
    entity_mut.remove::<Velocity>();
    entity_mut.insert(RenderOrder {
        layer: render_order_layer,
        ..RenderOrder::default()
    });
    entity_mut.insert(VisibilityLayer(visibility_slot));
    entity
}

fn row_of(world: &EngineWorld, entity: Entity) -> u32 {
    world
        .sprites()
        .row_of(entity)
        .expect("a spawned sprite has a column row")
}

/// One single-node scene; `visibility` is omitted when `None`.
fn scene_json(visibility: Option<Value>) -> String {
    let mut components = serde_json::Map::new();
    components.insert("Transform".to_owned(), json!({ "translation": [10, 20] }));
    components.insert("SpriteSize".to_owned(), json!(16));
    if let Some(value) = visibility {
        components.insert("VisibilityLayer".to_owned(), value);
    }
    json!({
        "format": "colina",
        "version": 1,
        "kind": "scene",
        "next_local_id": 2,
        "nodes": [{
            "id": 1,
            "parent": null,
            "order": 0,
            "name": "Probe",
            "components": components,
        }],
    })
    .to_string()
}

fn spawned_probe(json: &str) -> (EngineWorld, Entity, Vec<String>) {
    let mut world = EngineWorld::new();
    let report = world
        .spawn_scene_file(json, AssetGuid::nil(), &PrefabLibrary::new())
        .expect("the probe scene loads");
    assert_eq!(report.nodes, 1, "the node spawns even when a value is bad");
    let entity = resolve_handle(world.world(), EntityHandle::Local(1)).expect("node 1 is live");
    (world, entity, report.warnings)
}

fn component_slot(world: &EngineWorld, entity: Entity) -> Option<u8> {
    world
        .world()
        .get::<VisibilityLayer>(entity)
        .map(|layer| layer.0)
}

#[test]
fn slot_table_and_layer_info_are_pinned() {
    assert_eq!(LAYER_COUNT, 32, "one mask bit per fixed slot");
    assert_eq!(DEFAULT_LAYER, 0);
    assert_eq!(VisibilityLayer::default(), VisibilityLayer(DEFAULT_LAYER));
    assert_eq!(LAYER_MASK_ALL, u32::MAX);
    assert_eq!(
        LAYERS,
        [LayerDef {
            slot: DEFAULT_LAYER,
            name: "default"
        }],
        "only slot 0 is named until projects supply their own names"
    );
    for def in &LAYERS {
        assert!(def.slot < LAYER_COUNT, "{} is a maskable slot", def.name);
    }
    for pair in LAYERS.windows(2) {
        assert!(pair[0].slot < pair[1].slot, "slots ascend strictly");
        assert_ne!(pair[0].name, pair[1].name, "names are unique");
    }
    assert_eq!(
        colina_engine::inspect::layer_info_json(),
        r#"[{"slot":0,"name":"default"}]"#,
        "the host payload is the named slot table in slot order"
    );
    assert_eq!(
        LayerMask::default().0,
        LAYER_MASK_ALL,
        "the resource starts fully visible"
    );
    assert_eq!(
        EngineWorld::new().layer_mask(),
        LAYER_MASK_ALL,
        "a fresh world carries the fully visible mask"
    );
}

#[test]
fn mask_bits_follow_the_slot_number() {
    // One-bit mask: exactly the slot at that bit is visible.
    for slot in 0..LAYER_COUNT {
        let mask = 1u32 << slot;
        for probe in 0..LAYER_COUNT {
            assert_eq!(
                layer_visible(probe, mask),
                probe == slot,
                "mask {mask:#b}: slot {probe}"
            );
        }
    }
    // The empty mask hides every slot, ALL shows every one.
    for slot in 0..LAYER_COUNT {
        assert!(!layer_visible(slot, 0), "slot {slot} is hidden by zero");
        assert!(layer_visible(slot, LAYER_MASK_ALL));
    }
    // Slot numbers outside the fixed range ignore the mask entirely.
    for slot in [LAYER_COUNT, LAYER_COUNT + 1, u8::MAX] {
        for mask in [0u32, 1, LAYER_MASK_ALL, u32::MAX] {
            assert!(
                layer_visible(slot, mask),
                "out-of-range slot {slot} stays visible under {mask:#b}"
            );
        }
    }
}

#[test]
fn hiding_a_slot_filters_the_render_index_independently_of_render_order() {
    let mut world = EngineWorld::new();
    // Same visibility slot, different render-order layers, and vice versa.
    let low_default = sprite(&mut world, 100.0, 100.0, 0, 0);
    let low_second = sprite(&mut world, 110.0, 100.0, 0, 1);
    let high_default = sprite(&mut world, 120.0, 100.0, 5, 0);
    let high_second = sprite(&mut world, 130.0, 100.0, 5, 1);
    world.refresh_sprites();

    let row = |entity| row_of(&world, entity);
    let (low_default, low_second) = (row(low_default), row(low_second));
    let (high_default, high_second) = (row(high_default), row(high_second));
    assert_eq!(
        world.render_index(),
        &[low_default, low_second, high_default, high_second][..],
        "the full mask draws every row in render-order order"
    );

    // Slot 0 holds sprites on two different render-order layers: hiding it
    // removes both, while the two slot-1 sprites (also on different layers)
    // stay.
    world.set_layer_mask(LAYER_MASK_ALL & !1);
    assert_eq!(
        world.render_index(),
        &[low_second, high_second][..],
        "hiding slot 0 removes its rows whatever their render-order layer"
    );

    // Slot 1 holds one sprite on render-order layer 0 and one on layer 5:
    // hiding it removes exactly those two and leaves the slot-0 pair.
    world.set_layer_mask(LAYER_MASK_ALL & !2);
    assert_eq!(
        world.render_index(),
        &[low_default, high_default][..],
        "hiding slot 1 removes only the same-render-order partner"
    );

    assert_eq!(world.sprites().len(), 4, "rows never move, only the index");
    world.set_layer_mask(LAYER_MASK_ALL);
    assert_eq!(
        world.render_index(),
        &[low_default, low_second, high_default, high_second][..],
        "restoring the mask restores the draw order"
    );
}

#[test]
fn a_missing_visibility_component_reads_as_the_default_slot() {
    let mut world = EngineWorld::new();
    let entity = sprite(&mut world, 100.0, 100.0, 0, 3);
    world
        .world_mut()
        .entity_mut(entity)
        .remove::<VisibilityLayer>();
    world.refresh_sprites();

    // Columns, picking and the selection-ring rule all apply the same
    // fallback: no component means slot 0, not "always visible".
    assert_eq!(world.pick(100.0, 100.0), Some(entity));
    let row = row_of(&world, entity);
    assert_eq!(world.render_index(), &[row][..]);
    assert!(world.entity_layer_visible(entity));

    world.set_layer_mask(LAYER_MASK_ALL & !1);
    assert!(
        world.render_index().is_empty(),
        "a component-less row follows the slot-0 bit in the columns"
    );
    assert_eq!(
        world.pick(100.0, 100.0),
        None,
        "picking applies the same default slot"
    );
    assert!(
        !world.entity_layer_visible(entity),
        "the selection-ring rule applies the same default slot"
    );

    world.set_layer_mask(LAYER_MASK_ALL);
    assert_eq!(world.pick(100.0, 100.0), Some(entity));
    assert!(world.entity_layer_visible(entity));
}

#[test]
fn pick_skips_sprites_on_hidden_visibility_slots() {
    let mut world = EngineWorld::new();
    let top = sprite(&mut world, 100.0, 100.0, 0, 0);
    let bottom = sprite(&mut world, 100.0, 100.0, -1, 1);

    assert_eq!(
        world.pick(100.0, 100.0),
        Some(top),
        "under the full mask the render-order top sprite wins the overlap"
    );

    world.set_layer_mask(LAYER_MASK_ALL & !1);
    assert_eq!(
        world.pick(100.0, 100.0),
        Some(bottom),
        "a hidden visibility slot passes the click through to the sprite below"
    );

    world.set_layer_mask(0);
    assert_eq!(
        world.pick(100.0, 100.0),
        None,
        "with every slot hidden the point is empty space"
    );
}

#[test]
fn scene_files_read_visibility_layers_fail_soft() {
    type Case = (&'static str, Option<Value>, Option<u8>, bool);
    let cases: [Case; 5] = [
        ("valid", Some(json!(7)), Some(7), false),
        ("missing", None, Some(DEFAULT_LAYER), false),
        ("non-integer", Some(json!(1.5)), Some(DEFAULT_LAYER), true),
        ("negative", Some(json!(-1)), Some(DEFAULT_LAYER), true),
        ("out-of-range", Some(json!(32)), Some(DEFAULT_LAYER), true),
    ];
    for (label, value, expected_slot, warns) in cases {
        let (world, entity, warnings) = spawned_probe(&scene_json(value));
        assert_eq!(
            component_slot(&world, entity),
            expected_slot,
            "{label}: the slot value"
        );
        assert_eq!(
            warnings.len(),
            usize::from(warns),
            "{label}: warnings {warnings:?}"
        );
        if warns {
            assert!(
                warnings[0].contains("VisibilityLayer"),
                "{label}: the warning names the component, got {}",
                warnings[0]
            );
        }
    }
}

#[test]
fn both_spawn_paths_insert_the_default_visibility_layer() {
    // Scene path: `spawn_resolved_scene` adds the component to every node.
    let file = SceneFile::from_json_str(&scene_json(None)).expect("the probe scene parses");
    let resolved = file
        .resolve(AssetGuid::nil(), &PrefabLibrary::new())
        .expect("the probe scene resolves");
    let mut world = EngineWorld::new();
    let report = world.spawn_resolved_scene(&resolved);
    let scene_entity = report.by_local_id[&1];
    assert_eq!(
        component_slot(&world, scene_entity),
        Some(DEFAULT_LAYER),
        "scene nodes get the default slot"
    );

    // BSN path: `ensure_spawn_metadata` adds the component to the root and
    // walks `Children`, so the hitbox child gets it too.
    let root = world.spawn_monster(10.0, 10.0);
    let hitbox = world
        .world()
        .iter_entities()
        .find(|entity| entity.contains::<colina_engine::components::Hitbox>())
        .map(|entity| entity.id())
        .expect("the monster prefab spawns a hitbox child");
    for (label, entity) in [("root", root), ("child", hitbox)] {
        assert_eq!(
            component_slot(&world, entity),
            Some(DEFAULT_LAYER),
            "{label} gets the default slot"
        );
    }
}
