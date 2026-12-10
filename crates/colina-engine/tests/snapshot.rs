//! World snapshots: the copy a play session runs on.
//!
//! Fidelity is measured with the same digest and node table the host reads: the
//! copy must hash like the source, keep the authoring handles, and stay
//! independent in both directions. Raw entity numbers are deliberately not
//! preserved, so a `entity:` handle is normalized to a placeholder when two
//! worlds are compared.

use std::collections::BTreeMap;

use bevy_ecs::prelude::*;
use colina_engine::component::{ComponentRegistry, FieldValue};
use colina_engine::components::{Collider, ColliderShape, Team, Velocity};
use colina_engine::inspect::{self, HandleKind, NodeRow, SnapshotPayload};
use colina_engine::pick::resolve_handle;
use colina_engine::play::reconcile_play_exit;
use colina_engine::scene::PrefabLibrary;
use colina_engine::state_hash::entity_hashes;
use colina_engine::stats::GpuCounts;
use colina_engine::{
    state_hash, AssetGuid, EngineWorld, EntityHandle, EntityId, NewNode, StateDigest,
    StateHashError,
};

const SAMPLE: &str = include_str!("fixtures/nodes.scene");

fn load_sample(world: &mut EngineWorld) {
    world
        .spawn_scene_file(SAMPLE, AssetGuid::nil(), &PrefabLibrary::new())
        .expect("the sample scene loads");
}

/// A world carrying every registered component: scene nodes with a hierarchy,
/// prefab player and monster subtrees with their hitbox children, a generated
/// node, a reused entity number after clearing monsters and two field edits.
fn fixture() -> EngineWorld {
    let mut world = EngineWorld::new();
    load_sample(&mut world);
    world.spawn_player(100.0, 100.0);
    world.spawn_monster(200.0, 100.0);
    // Free the monster entities, then spawn again: the allocator reuses a
    // freed number, so a snapshot must not key on raw entity ids.
    world.clear_monsters();
    world.spawn_monster(300.0, 100.0);
    world
        .spawn_node(
            NewNode {
                id: 20,
                name: "Generated".to_owned(),
                prefab: None,
            },
            &PrefabLibrary::new(),
        )
        .expect("the generated node spawns");
    let registry = ComponentRegistry::with_builtins();
    world
        .set_field(
            &registry,
            EntityHandle::Local(5),
            "Transform",
            "rotation",
            FieldValue::F32(0.25),
        )
        .expect("the rotation writes");
    world
        .set_field(
            &registry,
            EntityHandle::Local(2),
            "Health",
            "current",
            FieldValue::F32(40.0),
        )
        .expect("the health writes");
    for _ in 0..3 {
        world.tick(1.0 / 60.0);
    }
    world
}

fn digest(world: &EngineWorld) -> StateDigest {
    state_hash(world.world()).expect("the fixture hashes cleanly")
}

/// Node rows with generated-entity handles renumbered in table order: raw
/// entity numbers are not part of the copy contract, every structural field,
/// authoring handle and generated parent relation still is.
fn normalized_rows(world: &EngineWorld) -> Vec<NodeRow> {
    let mut rows = inspect::node_rows(world.world());
    let mut ordinal: BTreeMap<String, String> = BTreeMap::new();
    for row in &rows {
        if row.handle.starts_with("entity:") && !ordinal.contains_key(&row.handle) {
            let next = ordinal.len();
            ordinal.insert(row.handle.clone(), format!("entity:{next}"));
        }
    }
    for row in &mut rows {
        if let Some(handle) = ordinal.get(&row.handle) {
            row.handle = handle.clone();
        }
        if let Some(parent) = &row.parent {
            if let Some(handle) = ordinal.get(parent) {
                row.parent = Some(handle.clone());
            }
        }
    }
    rows
}

#[test]
fn snapshot_keeps_digest_node_table_and_export_base() {
    let source = fixture();
    let copy = source.snapshot_world().expect("the fixture snapshots");
    assert_eq!(
        digest(&copy),
        digest(&source),
        "the copy must hash like the source"
    );
    assert_eq!(
        normalized_rows(&copy),
        normalized_rows(&source),
        "row order, names, kinds, authoring handles and child counts must survive"
    );
    let registry = ComponentRegistry::with_builtins();
    assert_eq!(
        copy.export_scene_text(&registry).expect("the copy exports"),
        source
            .export_scene_text(&registry)
            .expect("the source exports"),
        "the export-base document travels with the copy"
    );
}

#[test]
fn snapshot_rebuilds_child_links_in_source_children_order() {
    let mut source = EngineWorld::new();
    let parent = source.spawn_player(10.0, 10.0);
    for (speed, team) in [(8.0, 0u8), (9.0, 1)] {
        source.world_mut().spawn((
            ChildOf(parent),
            Velocity(glam::Vec2::new(speed, 0.0)),
            Team(team),
        ));
    }
    let copy = source.snapshot_world().expect("the fixture snapshots");
    assert_eq!(
        digest(&copy),
        digest(&source),
        "serial-less children are hashed in Children order, so the order must survive"
    );
}

#[test]
fn snapshot_carries_colliders_and_keeps_the_source_author_state() {
    let mut source = EngineWorld::new();
    let entity = source.spawn_monster(70.0, 80.0);
    source
        .world_mut()
        .entity_mut(entity)
        .insert(Collider::default());

    let mut copy = source.snapshot_world().expect("the world snapshots");
    assert_eq!(
        digest(&copy),
        digest(&source),
        "the collider block travels and hashes alike"
    );
    let copied = copy
        .world()
        .iter_entities()
        .find(|entity| entity.contains::<Collider>())
        .map(|entity| entity.id())
        .expect("the copy carries the collider");
    assert_eq!(
        copy.world().get::<Collider>(copied),
        Some(&Collider::default())
    );

    copy.world_mut().entity_mut(copied).insert(Collider {
        shape: ColliderShape::Circle { radius: 3.0 },
        offset: glam::Vec2::new(1.0, 2.0),
    });
    assert_eq!(
        source.world().get::<Collider>(entity),
        Some(&Collider::default()),
        "editing the play copy never reaches the author world"
    );
}

#[test]
fn snapshot_payload_splits_the_handle_namespace() {
    let mut world = fixture();
    let local = resolve_handle(world.world(), EntityHandle::Local(2)).expect("local:2 is live");
    let local_payload = SnapshotPayload::from(&world.snapshot(local).expect("local:2 snapshots"));
    assert_eq!(local_payload.handle_kind, HandleKind::Local);
    assert_eq!(local_payload.local_id, Some(2));
    assert_eq!(local_payload.entity_id, None);
    assert_eq!(local_payload.name.as_deref(), Some("Arena"));
    assert_eq!(
        local_payload.children, 2,
        "the cleared monster child is gone"
    );

    let generated = world.spawn_player(500.0, 500.0);
    let generated_payload =
        SnapshotPayload::from(&world.snapshot(generated).expect("the player snapshots"));
    assert_eq!(generated_payload.handle_kind, HandleKind::Entity);
    assert_eq!(generated_payload.local_id, None);
    assert_eq!(
        generated_payload.entity_id,
        Some(EntityId::from_entity(generated))
    );
    assert_eq!(generated_payload.name, None);
    assert_eq!(generated_payload.kind, "player");
    assert_eq!(generated_payload.children, 1);
}

#[test]
fn snapshot_copies_scalar_resources_so_identical_steps_stay_identical() {
    let mut source = fixture();
    let mut copy = source.snapshot_world().expect("the fixture snapshots");
    let registry = ComponentRegistry::with_builtins();
    for world in [&mut source, &mut copy] {
        for _ in 0..4 {
            world.tick(1.0 / 60.0);
        }
        world
            .spawn_node(
                NewNode {
                    id: 30,
                    name: "Later".to_owned(),
                    prefab: None,
                },
                &PrefabLibrary::new(),
            )
            .expect("the later node spawns");
        world
            .set_field(
                &registry,
                EntityHandle::Local(2),
                "Transform",
                "scale.x",
                FieldValue::F32(1.8),
            )
            .expect("the later field writes");
    }
    assert_eq!(
        copy.next_node_id(),
        source.next_node_id(),
        "the generated-node high-water mark travels"
    );
    assert_eq!(copy.sim_tick(), source.sim_tick(), "the tick travels");
    assert_eq!(
        digest(&copy),
        digest(&source),
        "tick, serial, RNG and node-id resources must travel with the copy"
    );
}

#[test]
fn snapshot_and_source_share_no_state() {
    type Mutation = fn(&mut EngineWorld);
    let mutations: [(&str, Mutation); 3] = [
        ("field write", |world| {
            let registry = ComponentRegistry::with_builtins();
            world
                .set_field(
                    &registry,
                    EntityHandle::Local(5),
                    "Transform",
                    "rotation",
                    FieldValue::F32(0.75),
                )
                .expect("the field writes");
        }),
        ("spawn", |world| {
            world.spawn_monster(400.0, 50.0);
        }),
        ("despawn", |world| {
            world
                .despawn_node(EntityHandle::Local(5))
                .expect("the node despawns");
        }),
    ];
    for (label, mutate) in mutations {
        let mut source = fixture();
        let mut copy = source.snapshot_world().expect("the fixture snapshots");
        let source_before = digest(&source);
        mutate(&mut copy);
        assert_eq!(
            digest(&source),
            source_before,
            "{label}: editing the copy reached the source"
        );
        let copy_before = digest(&copy);
        mutate(&mut source);
        assert_eq!(
            digest(&copy),
            copy_before,
            "{label}: editing the source reached the copy"
        );
    }
}

#[derive(Component)]
struct Uncovered;

#[test]
fn snapshot_reports_a_component_outside_the_copy_list() {
    let mut source = fixture();
    let entity = resolve_handle(source.world(), EntityHandle::Local(2)).expect("local:2 is live");
    source.world_mut().entity_mut(entity).insert(Uncovered);
    let expected = source
        .world()
        .component_id::<Uncovered>()
        .expect("the component is registered once inserted");
    let error = source
        .snapshot_world()
        .err()
        .expect("an uncopied component must be reported");
    match error {
        StateHashError::UncoveredComponent { ids, .. } => assert_eq!(ids, &[expected]),
        other => panic!("expected UncoveredComponent, got {other:?}"),
    }
}

#[test]
fn a_discarded_snapshot_leaves_every_entity_hash_unchanged() {
    let source = fixture();
    let before = entity_hashes(source.world()).expect("the fixture hashes");
    let mut copy = source.snapshot_world().expect("the fixture snapshots");
    let registry = ComponentRegistry::with_builtins();
    copy.set_field(
        &registry,
        EntityHandle::Local(5),
        "Transform",
        "translation.x",
        FieldValue::F32(320.0),
    )
    .expect("the copy field writes");
    for _ in 0..10 {
        copy.tick(1.0 / 60.0);
    }
    copy.spawn_monster(10.0, 10.0);
    drop(copy);

    let after = entity_hashes(source.world()).expect("the fixture still hashes");
    let gpu = GpuCounts::default();
    let exit = match reconcile_play_exit(&before, &after, gpu, gpu) {
        Ok(exit) => exit,
        Err(failure) => panic!("the authored state changed: {}", failure.error),
    };
    assert!(exit.ok);
    assert_eq!(exit.entities, after.len());
}

#[test]
fn entity_hashes_are_sorted_and_carry_both_handle_kinds() {
    let source = fixture();
    let rows = entity_hashes(source.world()).expect("the fixture hashes");
    let mut sorted = rows.clone();
    sorted.sort_by(|a, b| (&a.handle, &a.hash).cmp(&(&b.handle, &b.hash)));
    assert_eq!(rows, sorted, "rows are sorted by (handle, hash)");
    assert!(
        rows.iter().any(|row| row.handle.starts_with("local:")),
        "authoring handles appear"
    );
    assert!(
        rows.iter().any(|row| row.handle.starts_with("entity:")),
        "generated handles appear"
    );
    for row in &rows {
        assert_eq!(row.hash.len(), 32, "{}: {}", row.handle, row.hash);
        assert!(
            row.hash
                .chars()
                .all(|c| c.is_ascii_digit() || ('a'..='f').contains(&c)),
            "{}: {}",
            row.handle,
            row.hash
        );
    }
}

#[test]
fn entity_hashes_change_only_for_the_edited_entity() {
    let mut world = fixture();
    let before: BTreeMap<String, String> = entity_hashes(world.world())
        .expect("the fixture hashes")
        .into_iter()
        .map(|row| (row.handle, row.hash))
        .collect();
    let registry = ComponentRegistry::with_builtins();
    world
        .set_field(
            &registry,
            EntityHandle::Local(5),
            "Transform",
            "rotation",
            FieldValue::F32(0.75),
        )
        .expect("the rotation writes");
    let after: BTreeMap<String, String> = entity_hashes(world.world())
        .expect("the fixture still hashes")
        .into_iter()
        .map(|row| (row.handle, row.hash))
        .collect();

    let changed: Vec<&str> = before
        .iter()
        .filter(|(handle, hash)| after.get(*handle) != Some(*hash))
        .map(|(handle, _)| handle.as_str())
        .collect();
    assert_eq!(changed, ["local:5"], "exactly the edited entity changes");
}

#[test]
fn entity_hashes_report_an_uncovered_component() {
    let mut world = fixture();
    let entity = resolve_handle(world.world(), EntityHandle::Local(2)).expect("local:2 is live");
    world.world_mut().entity_mut(entity).insert(Uncovered);
    let expected = world
        .world()
        .component_id::<Uncovered>()
        .expect("the component is registered once inserted");
    let error = entity_hashes(world.world()).expect_err("an uncopied component must be reported");
    match error {
        StateHashError::UncoveredComponent { ids, .. } => assert_eq!(ids, &[expected]),
        other => panic!("expected UncoveredComponent, got {other:?}"),
    }
}
