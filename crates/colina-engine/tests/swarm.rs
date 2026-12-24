//! Swarm data plane: the authoring profile, the runtime member, formation
//! spawning and serial-ordered recycling.

use bevy_ecs::prelude::*;
use glam::Vec2;
use serde_json::{json, Value};

use colina_engine::components::{
    Collider, Health, SpriteAnchor, SpriteColor, SpriteRect, SwarmMember, SwarmProfile,
    SwarmStatus, SwarmStatusSlot, SwarmTally, SwarmVariant, Team, UserFields, Velocity, WorldWrap,
};
use colina_engine::identity::OrderSerialAllocator;
use colina_engine::layers::VisibilityLayer;
use colina_engine::ordering::RenderOrder;
use colina_engine::pick::resolve_handle;
use colina_engine::scene::{PrefabLibrary, SceneFile};
use colina_engine::state_hash::state_hash;
use colina_engine::transform::{GlobalTransform, LocalTransform};
#[cfg(not(target_arch = "wasm32"))]
use colina_engine::DET_SEED;
use colina_engine::{
    export_scene_file, Animator, AssetGuid, ComponentRegistry, EngineWorld, EntityHandle,
    FieldValue, OrderSerial, SceneNodeMeta, SpriteTexture, SwarmFilter, SwarmProfileOverrides,
    SwarmStatusDefs, SwarmStatusValues, MAX_SWARM_CIRCLES, MAX_SWARM_SPAWN, MAX_SWARM_VARIANTS,
    WORLD_SAVE_VERSION,
};

const PROFILE_SCENE: &str = r#"{
  "format": "colina",
  "version": 1,
  "kind": "scene",
  "next_local_id": 2,
  "nodes": [
    {
      "id": 1,
      "parent": null,
      "order": 0,
      "name": "Grunt",
      "components": {
        "Transform": { "translation": [0, 0] },
        "SwarmProfile": {
          "speed": 120, "health": 25, "damage": 3, "reach": 20,
          "attack_ticks": 6, "radius": 8, "separation": 16, "sight": 512
        }
      }
    }
  ]
}"#;

fn spawn_profile(world: &mut EngineWorld) -> Entity {
    let report = world
        .spawn_scene_file(PROFILE_SCENE, AssetGuid::nil(), &PrefabLibrary::new())
        .expect("the profile scene loads");
    assert!(report.warnings.is_empty(), "{:?}", report.warnings);
    resolve_handle(world.world(), EntityHandle::Local(1)).expect("the profile node is live")
}

fn world_with_profile() -> (EngineWorld, Entity) {
    let mut world = EngineWorld::new();
    let profile = spawn_profile(&mut world);
    (world, profile)
}

/// Every entity carrying `SwarmMember`, ascending by `OrderSerial`.
fn members(world: &EngineWorld) -> Vec<(u64, Entity)> {
    let mut rows: Vec<(u64, Entity)> = world
        .world()
        .iter_entities()
        .filter(|entity| entity.contains::<SwarmMember>())
        .map(|entity| {
            (
                entity.get::<OrderSerial>().expect("a member is keyed").0,
                entity.id(),
            )
        })
        .collect();
    rows.sort_unstable_by_key(|(serial, _)| *serial);
    rows
}

#[test]
fn a_scene_swarm_profile_round_trips_and_edits_through_the_registry() {
    let registry = ComponentRegistry::with_builtins();
    let source = SceneFile::from_json_str(PROFILE_SCENE).expect("the scene parses");
    let (mut world, profile) = world_with_profile();
    assert_eq!(
        world.world().get::<SwarmProfile>(profile),
        Some(&SwarmProfile {
            speed: 120.0,
            health: 25.0,
            damage: 3.0,
            reach: 20.0,
            attack_ticks: 6,
            radius: 8.0,
            separation: 16.0,
            sight: 512.0,
            ..SwarmProfile::DEFAULT
        })
    );
    let untouched = export_scene_file(world.world(), &registry, Some(&source), AssetGuid::nil())
        .expect("the export");
    assert_eq!(
        untouched, source,
        "an untouched profile block exports verbatim"
    );

    world
        .set_field(
            &registry,
            EntityHandle::Local(1),
            "SwarmProfile",
            "speed",
            FieldValue::F32(90.0),
        )
        .expect("the speed writes");
    let edited = export_scene_file(world.world(), &registry, Some(&source), AssetGuid::nil())
        .expect("the export");
    let block = &edited.node(1).expect("the node stays").components["SwarmProfile"];
    assert_eq!(block["speed"], json!(90.0));
    assert_eq!(
        block["attack_ticks"],
        json!(6),
        "the untouched leaves keep the author's text"
    );
    let text = edited
        .to_json_string_pretty()
        .expect("the export serializes");
    let mut reloaded = EngineWorld::new();
    reloaded
        .spawn_scene_file(&text, AssetGuid::nil(), &PrefabLibrary::new())
        .expect("the exported scene loads");
    let reloaded_profile =
        resolve_handle(reloaded.world(), EntityHandle::Local(1)).expect("the profile node reloads");
    assert_eq!(
        reloaded
            .world()
            .get::<SwarmProfile>(reloaded_profile)
            .map(|loaded| loaded.speed),
        Some(90.0)
    );
}

#[test]
fn malformed_swarm_profile_blocks_degrade_warn_and_stay_repairable() {
    let base = json!({
        "speed": 60, "health": 10, "damage": 1, "reach": 16,
        "attack_ticks": 10, "radius": 8, "separation": 16, "sight": 256
    });
    let fields = [
        "speed",
        "health",
        "damage",
        "reach",
        "attack_ticks",
        "radius",
        "separation",
        "sight",
    ];
    let mut cases: Vec<Value> = Vec::new();
    for field in fields {
        let mut missing = base.clone();
        missing.as_object_mut().expect("object").remove(field);
        cases.push(missing);

        let mut wrong = base.clone();
        wrong
            .as_object_mut()
            .expect("object")
            .insert(field.to_owned(), json!("bad"));
        cases.push(wrong);

        if field != "attack_ticks" {
            let mut overflow = base.clone();
            overflow
                .as_object_mut()
                .expect("object")
                .insert(field.to_owned(), json!(1e40));
            cases.push(overflow);
        }
    }
    for (field, value) in [
        ("speed", json!(-1)),
        ("speed", json!(2001)),
        ("health", json!(0)),
        ("health", json!(10_000_001)),
        ("damage", json!(-1)),
        ("damage", json!(10_000_001)),
        ("reach", json!(-1)),
        ("reach", json!(1025)),
        ("attack_ticks", json!(0)),
        ("attack_ticks", json!(65536)),
        ("radius", json!(0)),
        ("radius", json!(65)),
        ("separation", json!(-1)),
        ("separation", json!(257)),
        ("sight", json!(0)),
        ("sight", json!(1025)),
        ("splash", json!(-1)),
        ("splash", json!(129)),
        ("splash", json!("wide")),
        ("damage_type", json!(4)),
        ("damage_type", json!(1.5)),
        ("damage_type", json!("acid")),
        ("armor", json!(4)),
        ("armor", json!(-1)),
        ("armor", json!(true)),
        ("leak_damage", json!(-1)),
        ("leak_damage", json!(1_000_001)),
        ("leak_damage", json!("big")),
        ("leak_x", json!(-1_000_001)),
        ("leak_x", json!(1_000_001)),
        ("leak_x", json!(null)),
    ] {
        let mut out_of_range = base.clone();
        out_of_range
            .as_object_mut()
            .expect("object")
            .insert(field.to_owned(), value.clone());
        cases.push(out_of_range);
    }
    cases.push(json!([60, 10, 1, 16, 10, 8, 16, 256]));

    for block in cases {
        let scene = format!(
            r#"{{
                "format": "colina", "version": 1, "kind": "scene", "next_local_id": 2,
                "nodes": [
                    {{ "id": 1, "parent": null, "order": 0, "name": "Broken",
                       "components": {{ "Transform": {{ "translation": [0, 0] }},
                                       "SwarmProfile": {block} }} }}
                ]
            }}"#
        );
        let mut world = EngineWorld::new();
        let report = world
            .spawn_scene_file(&scene, AssetGuid::nil(), &PrefabLibrary::new())
            .expect("a malformed block does not fail the load");
        assert!(
            report.warnings.iter().any(
                |warning| warning.contains("\"SwarmProfile\"") && warning.contains("malformed")
            ),
            "{block}: {:?}",
            report.warnings
        );
        let entity =
            resolve_handle(world.world(), EntityHandle::Local(1)).expect("the node spawns");
        assert_eq!(
            world.world().get::<SwarmProfile>(entity),
            Some(&SwarmProfile::default()),
            "{block} degrades to the default profile"
        );
    }

    // A degraded block stays verbatim until an edit, and one leaf write repairs it.
    const BROKEN: &str = r#"{
        "format": "colina", "version": 1, "kind": "scene", "next_local_id": 2,
        "nodes": [
            { "id": 1, "parent": null, "order": 0, "name": "Broken",
              "components": { "Transform": { "translation": [0, 0] },
                              "SwarmProfile": {
                                "speed": 60, "health": 10, "damage": 1, "reach": 16,
                                "attack_ticks": 10, "radius": -1, "separation": 16, "sight": 256
                              } } }
        ]
    }"#;
    let registry = ComponentRegistry::with_builtins();
    let mut world = EngineWorld::new();
    let report = world
        .spawn_scene_file(BROKEN, AssetGuid::nil(), &PrefabLibrary::new())
        .expect("a malformed component does not fail the load");
    assert!(
        report
            .warnings
            .iter()
            .any(|warning| warning.contains("SwarmProfile")),
        "the malformed profile is reported: {:?}",
        report.warnings
    );
    let entity = resolve_handle(world.world(), EntityHandle::Local(1)).expect("the node spawns");
    assert_eq!(
        world.world().get::<SwarmProfile>(entity),
        Some(&SwarmProfile::default()),
        "the bad radius degrades the whole block to the defaults"
    );
    let untouched = world.export_scene_text(&registry).expect("the export");
    let file = SceneFile::from_json_str(&untouched).expect("the export parses");
    assert_eq!(
        file.node(1).expect("the node stays").components["SwarmProfile"]["radius"],
        json!(-1),
        "a degraded block stays verbatim until it is edited"
    );
    world
        .set_field(
            &registry,
            EntityHandle::Local(1),
            "SwarmProfile",
            "radius",
            FieldValue::F32(4.0),
        )
        .expect("the default profile is editable");
    let text = world.export_scene_text(&registry).expect("the export");
    let file = SceneFile::from_json_str(&text).expect("the export parses");
    let block = &file.node(1).expect("the node stays").components["SwarmProfile"];
    assert_eq!(block["radius"], json!(4.0));
    assert_eq!(
        block["speed"],
        json!(60.0),
        "a repaired degraded block is rewritten whole in the canonical shape"
    );
    assert_eq!(block["attack_ticks"], json!(10));
    for field in [
        "speed",
        "health",
        "damage",
        "reach",
        "attack_ticks",
        "radius",
        "separation",
        "sight",
    ] {
        assert!(block.get(field).is_some(), "the repaired block has {field}");
    }
    let mut reloaded = EngineWorld::new();
    reloaded
        .spawn_scene_file(&text, AssetGuid::nil(), &PrefabLibrary::new())
        .expect("the repaired scene loads");
    let entity =
        resolve_handle(reloaded.world(), EntityHandle::Local(1)).expect("the node reloads");
    assert_eq!(
        reloaded.world().get::<SwarmProfile>(entity),
        Some(&SwarmProfile {
            radius: 4.0,
            ..SwarmProfile::DEFAULT
        })
    );
}

#[test]
fn a_swarm_member_block_stays_an_unknown_component_in_scenes() {
    const SCENE: &str = r#"{
      "format": "colina",
      "version": 1,
      "kind": "scene",
      "next_local_id": 2,
      "nodes": [
        {
          "id": 1,
          "parent": null,
          "order": 0,
          "name": "Handwritten member",
          "components": {
            "Transform": { "translation": [10, 20] },
            "SwarmMember": { "profile": 1, "hp": 10, "cooldown": 0 }
          }
        }
      ]
    }"#;
    let registry = ComponentRegistry::with_builtins();
    assert!(
        registry.get("SwarmMember").is_none(),
        "SwarmMember is a runtime component, never an authoring one"
    );
    let info: Value = serde_json::from_str(&colina_engine::inspect::component_info_json(&registry))
        .expect("the registry export is JSON");
    assert!(
        info.as_array()
            .expect("an array of components")
            .iter()
            .all(|component| component["id"] != "SwarmMember"),
        "the Inspector metadata table omits SwarmMember"
    );

    let source = SceneFile::from_json_str(SCENE).expect("the scene parses");
    let mut world = EngineWorld::new();
    let report = world
        .spawn_scene_file(SCENE, AssetGuid::nil(), &PrefabLibrary::new())
        .expect("the scene loads");
    assert!(
        report
            .warnings
            .iter()
            .any(|warning| warning.contains("unknown component \"SwarmMember\"")),
        "the handwritten block is reported as unknown: {:?}",
        report.warnings
    );
    let entity = resolve_handle(world.world(), EntityHandle::Local(1)).expect("the node is live");
    assert!(
        world.world().get::<SwarmMember>(entity).is_none(),
        "the block is never instantiated"
    );
    assert!(world.world().get::<SwarmProfile>(entity).is_none());
    let exported = export_scene_file(world.world(), &registry, Some(&source), AssetGuid::nil())
        .expect("the export");
    assert_eq!(
        exported, source,
        "the unknown block stays verbatim in the document"
    );
    assert!(
        state_hash(world.world()).is_ok(),
        "the node itself still hashes cleanly"
    );
}

#[test]
fn adding_and_removing_swarm_components_moves_the_digest() {
    let mut world = EngineWorld::new();
    let player = world.spawn_player(10.0, 20.0);
    let baseline = state_hash(world.world()).expect("the world hashes");

    world
        .world_mut()
        .entity_mut(player)
        .insert(SwarmProfile::default());
    let with_profile = state_hash(world.world()).expect("the world hashes");
    assert_ne!(
        with_profile, baseline,
        "a swarm profile is simulation state"
    );
    world.world_mut().entity_mut(player).insert(SwarmProfile {
        attack_ticks: 11,
        ..SwarmProfile::DEFAULT
    });
    assert_ne!(
        state_hash(world.world()).expect("the world hashes"),
        with_profile,
        "every profile field is hashed"
    );
    world
        .world_mut()
        .entity_mut(player)
        .remove::<SwarmProfile>();
    assert_eq!(
        state_hash(world.world()).expect("the world hashes"),
        baseline,
        "removing the profile restores the digest"
    );

    let member = SwarmMember {
        profile: 1,
        hp: 10.0,
        cooldown: 0,
    };
    world.world_mut().entity_mut(player).insert(member);
    let with_member = state_hash(world.world()).expect("the world hashes");
    assert_ne!(with_member, baseline, "a swarm member is simulation state");
    world.world_mut().entity_mut(player).insert(SwarmMember {
        cooldown: 1,
        ..member
    });
    assert_ne!(
        state_hash(world.world()).expect("the world hashes"),
        with_member,
        "the cooldown is hashed"
    );
    world.world_mut().entity_mut(player).remove::<SwarmMember>();
    assert_eq!(
        state_hash(world.world()).expect("the world hashes"),
        baseline,
        "removing the member restores the digest"
    );
}

#[test]
fn the_play_snapshot_carries_the_swarm_profile_and_members() {
    let (mut world, profile) = world_with_profile();
    world
        .spawn_swarm(profile, 1, 4, 100.0, 200.0, None, None)
        .expect("the formation spawns");
    let mut copy = world.snapshot_world().expect("the world snapshots");
    assert_eq!(
        state_hash(copy.world()).expect("the copy hashes"),
        state_hash(world.world()).expect("the source hashes"),
        "the copy carries both swarm components"
    );
    assert_eq!(members(&copy).len(), 4, "every member travels");
    let copied_profile = copy
        .world()
        .iter_entities()
        .find_map(|entity| entity.get::<SwarmProfile>().copied());
    assert_eq!(
        copied_profile,
        Some(SwarmProfile {
            speed: 120.0,
            health: 25.0,
            damage: 3.0,
            reach: 20.0,
            attack_ticks: 6,
            radius: 8.0,
            separation: 16.0,
            sight: 512.0,
            ..SwarmProfile::DEFAULT
        })
    );

    let copied_member = members(&copy)[0].1;
    copy.world_mut()
        .get_mut::<SwarmMember>(copied_member)
        .expect("the copied member is mutable")
        .hp = 1.0;
    let source_member = members(&world)[0].1;
    assert_eq!(
        world
            .world()
            .get::<SwarmMember>(source_member)
            .map(|member| member.hp),
        Some(25.0),
        "editing the play copy never reaches the author world"
    );
}

#[test]
fn spawn_swarm_builds_the_deterministic_default_formation() {
    let (mut world, profile) = world_with_profile();
    let profile_serial = world
        .world()
        .get::<OrderSerial>(profile)
        .expect("the profile node is keyed")
        .0;
    let rev_before = world.structure_rev();
    let created = world
        .spawn_swarm(profile, 1, 5, 100.0, 200.0, None, None)
        .expect("the formation spawns");
    assert_eq!(created, 5);
    assert_eq!(
        world.structure_rev(),
        rev_before + 5,
        "every spawned member's LocalTransform bumps the sprite structure revision"
    );

    let rows = members(&world);
    assert_eq!(
        rows.len(),
        5,
        "exactly the spawned members carry SwarmMember"
    );
    let serials: Vec<u64> = rows.iter().map(|(serial, _)| *serial).collect();
    assert_eq!(
        serials,
        (profile_serial + 1..=profile_serial + 5).collect::<Vec<_>>(),
        "serials are consecutive in spawn order"
    );

    // count = 5 -> cols = ceil_sqrt(5) = 3, rows = 2, gap = 2 * radius = 16.
    let expected = [
        (84.0, 192.0),
        (100.0, 192.0),
        (116.0, 192.0),
        (84.0, 208.0),
        (100.0, 208.0),
    ];
    for ((serial, entity), (ex, ey)) in rows.iter().zip(expected) {
        let entity_ref = world
            .world()
            .get_entity(*entity)
            .expect("the member is live");
        let local = *entity_ref.get::<LocalTransform>().expect("LocalTransform");
        assert_eq!(local.translation, Vec2::new(ex, ey), "member {serial}");
        assert_eq!(local.rotation, 0.0);
        assert_eq!(local.scale, Vec2::ONE);
        let global = entity_ref
            .get::<GlobalTransform>()
            .expect("GlobalTransform");
        assert_eq!(global.translation(), Vec2::new(ex, ey));
        assert_eq!(
            entity_ref.get::<OrderSerial>().map(|value| value.0),
            Some(*serial)
        );
        assert_eq!(
            entity_ref.get::<RenderOrder>(),
            Some(&RenderOrder::default())
        );
        assert_eq!(
            entity_ref.get::<VisibilityLayer>(),
            Some(&VisibilityLayer::default())
        );
        assert_eq!(entity_ref.get::<Team>(), Some(&Team(1)));
        assert_eq!(entity_ref.get::<Velocity>(), Some(&Velocity(Vec2::ZERO)));
        assert_eq!(
            entity_ref.get::<SwarmMember>(),
            Some(&SwarmMember {
                profile: profile_serial,
                hp: 25.0,
                cooldown: 0,
            }),
            "profile serial, profile health and zero cooldown"
        );
        assert!(
            entity_ref.get::<SpriteTexture>().is_none(),
            "a profile without a texture produces members without SpriteTexture"
        );
        assert!(
            entity_ref.get::<SpriteRect>().is_none(),
            "a profile without a rectangle produces members without SpriteRect"
        );
        assert!(
            entity_ref.get::<SpriteAnchor>().is_none(),
            "a profile without an anchor produces members without SpriteAnchor"
        );
        assert!(
            entity_ref.get::<SpriteColor>().is_none(),
            "a profile without a colour produces members without SpriteColor"
        );
        assert!(
            entity_ref.get::<Animator>().is_none(),
            "a profile without an animator produces members without Animator"
        );
        assert!(
            entity_ref.get::<Health>().is_none(),
            "members never carry Health"
        );
    }
}

const PRESENTATION_PROFILE_SCENE: &str = r#"{
  "format": "colina",
  "version": 1,
  "kind": "scene",
  "next_local_id": 2,
  "nodes": [
    {
      "id": 1,
      "parent": null,
      "order": 0,
      "name": "Dressed",
      "visible": false,
      "components": {
        "Transform": { "translation": [0, 0] },
        "SwarmProfile": {
          "speed": 60, "health": 10, "damage": 1, "reach": 16,
          "attack_ticks": 10, "radius": 8, "separation": 16, "sight": 256
        },
        "SpriteTexture": {
          "guid": "0193c0de-0000-7000-8000-0000000000a0",
          "region": 68
        },
        "SpriteAnchor": [0.5, 1.0],
        "SpriteColor": { "r": 200, "g": 100, "b": 50, "a": 255 },
        "Animator": {
          "clip": "0193c0de-0000-7000-8000-000000000aa1",
          "set": "0193c0de-0000-7000-8000-000000000aa2",
          "speed": 250,
          "playing": false
        }
      }
    }
  ]
}"#;

/// A profile node carrying all five presentation components. The rectangle is
/// attached directly because it is not an authoring component.
fn spawn_presentation_profile(world: &mut EngineWorld) -> Entity {
    let report = world
        .spawn_scene_file(
            PRESENTATION_PROFILE_SCENE,
            AssetGuid::nil(),
            &PrefabLibrary::new(),
        )
        .expect("the presentation profile scene loads");
    assert!(report.warnings.is_empty(), "{:?}", report.warnings);
    let profile =
        resolve_handle(world.world(), EntityHandle::Local(1)).expect("the profile node is live");
    world.world_mut().entity_mut(profile).insert(SpriteRect {
        width: 16.0,
        height: 32.0,
    });
    profile
}

type DressedMember = (
    u64,
    Option<SpriteTexture>,
    Option<SpriteRect>,
    Option<SpriteAnchor>,
    Option<SpriteColor>,
    Option<Animator>,
);

fn dressed_members(world: &EngineWorld) -> Vec<DressedMember> {
    members(world)
        .into_iter()
        .map(|(serial, entity)| {
            let entity_ref = world
                .world()
                .get_entity(entity)
                .expect("the member is live");
            (
                serial,
                entity_ref.get::<SpriteTexture>().copied(),
                entity_ref.get::<SpriteRect>().copied(),
                entity_ref.get::<SpriteAnchor>().copied(),
                entity_ref.get::<SpriteColor>().copied(),
                entity_ref.get::<Animator>().copied(),
            )
        })
        .collect()
}

fn dressed_world(profile_phase: u64, count: u32) -> EngineWorld {
    let mut world = EngineWorld::new();
    let profile = spawn_presentation_profile(&mut world);
    world
        .world_mut()
        .get_mut::<Animator>(profile)
        .expect("the profile animator is live")
        .phase = profile_phase;
    world
        .spawn_swarm(profile, 1, count, 0.0, 0.0, None, None)
        .expect("the formation spawns");
    world
}

#[test]
fn spawn_swarm_copies_profile_scale_and_ignores_rotation() {
    let (mut world, profile) = world_with_profile();
    let scale = Vec2::new(0.25, 0.5);
    world
        .world_mut()
        .entity_mut(profile)
        .insert(LocalTransform {
            translation: Vec2::new(7.0, 8.0),
            rotation: 0.75,
            scale,
        });
    world
        .spawn_swarm(profile, 1, 3, 100.0, 200.0, None, None)
        .expect("the formation spawns");
    let rows = members(&world);
    assert_eq!(rows.len(), 3);
    for (serial, entity) in rows {
        let entity_ref = world
            .world()
            .get_entity(entity)
            .expect("the member is live");
        let local = *entity_ref.get::<LocalTransform>().expect("LocalTransform");
        assert_eq!(
            local.scale, scale,
            "member {serial} copies the profile scale"
        );
        assert_eq!(local.rotation, 0.0, "member {serial} keeps rotation zero");
        let global = *entity_ref
            .get::<GlobalTransform>()
            .expect("GlobalTransform");
        assert_eq!(global.scale(), scale, "member {serial} draws author-scale");
        assert_eq!(global.translation(), local.translation);
    }
}

#[test]
fn spawn_swarm_keeps_unit_scale_without_a_usable_profile_scale() {
    let cases: [Option<Vec2>; 4] = [
        None,
        Some(Vec2::new(0.0, 2.0)),
        Some(Vec2::new(f32::NAN, 2.0)),
        Some(Vec2::new(2.0, f32::INFINITY)),
    ];
    for case in cases {
        let (mut world, profile) = world_with_profile();
        match case {
            Some(scale) => {
                world
                    .world_mut()
                    .entity_mut(profile)
                    .insert(LocalTransform {
                        translation: Vec2::new(3.0, 4.0),
                        rotation: 0.5,
                        scale,
                    });
            }
            None => {
                world
                    .world_mut()
                    .entity_mut(profile)
                    .remove::<LocalTransform>();
            }
        }
        world
            .spawn_swarm(profile, 0, 2, 0.0, 0.0, None, None)
            .expect("the formation spawns");
        for (serial, entity) in members(&world) {
            let local = *world
                .world()
                .get::<LocalTransform>(entity)
                .expect("LocalTransform");
            assert_eq!(
                local.scale,
                Vec2::ONE,
                "member {serial} falls back to unit scale for {case:?}"
            );
            assert_eq!(local.rotation, 0.0);
        }
    }
}

#[test]
fn spawn_swarm_copies_profile_presentation_components_and_staggers_animators() {
    let mut world = EngineWorld::new();
    let profile = spawn_presentation_profile(&mut world);
    let texture = *world
        .world()
        .get::<SpriteTexture>(profile)
        .expect("the profile carries a texture");
    let rect = *world
        .world()
        .get::<SpriteRect>(profile)
        .expect("the profile carries a rectangle");
    let anchor = *world
        .world()
        .get::<SpriteAnchor>(profile)
        .expect("the profile carries an anchor");
    let color = *world
        .world()
        .get::<SpriteColor>(profile)
        .expect("the profile carries a colour");
    let template = *world
        .world()
        .get::<Animator>(profile)
        .expect("the profile carries an animator");
    let base_phase = 50u64;
    world
        .world_mut()
        .get_mut::<Animator>(profile)
        .expect("the profile animator is mutable")
        .phase = base_phase;
    world
        .spawn_swarm(profile, 1, 30, 100.0, 200.0, None, None)
        .expect("the formation spawns");

    let rows = dressed_members(&world);
    assert_eq!(rows.len(), 30);
    for (i, row) in rows.iter().enumerate() {
        assert_eq!(row.1, Some(texture), "member {i} copies SpriteTexture");
        assert_eq!(row.2, Some(rect), "member {i} copies SpriteRect");
        assert_eq!(row.3, Some(anchor), "member {i} copies SpriteAnchor");
        assert_eq!(row.4, Some(color), "member {i} copies SpriteColor");
        let animator = row.5.expect("every member copies the Animator");
        assert_eq!(animator.set, template.set, "member {i} keeps the set");
        assert_eq!(animator.clip, template.clip, "member {i} keeps the clip");
        assert_eq!(animator.speed, template.speed, "member {i} keeps the speed");
        assert_eq!(
            animator.playing, template.playing,
            "member {i} keeps the play state"
        );
        assert_eq!(
            animator.phase,
            base_phase + (i as u64 % 24) * 100,
            "member {i} phase is staggered by its formation index"
        );
    }
    let mut phases: Vec<u64> = rows[..24]
        .iter()
        .map(|row| row.5.expect("animator").phase)
        .collect();
    phases.sort_unstable();
    phases.dedup();
    assert_eq!(phases.len(), 24, "neighbouring members animate out of step");
    assert_eq!(
        rows[24].5.expect("animator").phase,
        rows[0].5.expect("animator").phase,
        "the phase offset wraps every 24 members"
    );

    // The same inputs produce the same presentation state field by field.
    let first = dressed_world(base_phase, 30);
    let second = dressed_world(base_phase, 30);
    assert_eq!(
        dressed_members(&first),
        dressed_members(&second),
        "dressed formations are reproducible"
    );
    assert_eq!(
        state_hash(first.world()).expect("the first dressed world hashes"),
        state_hash(second.world()).expect("the second dressed world hashes"),
        "the whole dressed world is reproducible"
    );

    // A profile phase near the top saturates instead of wrapping.
    let saturated = dressed_world(u64::MAX - 150, 3);
    let phases: Vec<u64> = dressed_members(&saturated)
        .iter()
        .map(|row| row.5.expect("animator").phase)
        .collect();
    assert_eq!(
        phases,
        vec![u64::MAX - 150, u64::MAX - 50, u64::MAX],
        "phase offsets saturate at u64::MAX"
    );
}

#[test]
fn spawn_swarm_honors_explicit_cols_and_gap_and_defaults_the_gap_from_radius() {
    let (mut world, profile) = world_with_profile();
    world
        .spawn_swarm(profile, 0, 4, 0.0, 0.0, Some(4), Some(10.0))
        .expect("the explicit formation spawns");
    let rows = members(&world);
    let xs: Vec<f32> = rows
        .iter()
        .map(|(_, entity)| {
            world
                .world()
                .get::<LocalTransform>(*entity)
                .expect("LocalTransform")
                .translation
                .x
        })
        .collect();
    assert_eq!(
        xs,
        vec![-15.0, -5.0, 5.0, 15.0],
        "cols = 4, rows = 1, gap 10 centred on x"
    );
    for (_, entity) in &rows {
        let local = world
            .world()
            .get::<LocalTransform>(*entity)
            .expect("LocalTransform");
        assert_eq!(local.translation.y, 0.0);
        assert_eq!(world.world().get::<Team>(*entity), Some(&Team(0)));
    }

    // The default gap follows the profile radius: radius 10 -> gap 20.
    world
        .world_mut()
        .get_mut::<SwarmProfile>(profile)
        .expect("the profile is live")
        .radius = 10.0;
    world
        .spawn_swarm(profile, 0, 2, 50.0, 60.0, None, None)
        .expect("the second formation spawns");
    let all = members(&world);
    assert_eq!(all.len(), 6);
    let second: Vec<(f32, f32)> = all[4..]
        .iter()
        .map(|(_, entity)| {
            let translation = world
                .world()
                .get::<LocalTransform>(*entity)
                .expect("LocalTransform")
                .translation;
            (translation.x, translation.y)
        })
        .collect();
    // count = 2 -> cols = ceil_sqrt(2) = 2, rows = 1, gap = 20.
    assert_eq!(second, vec![(40.0, 60.0), (60.0, 60.0)]);
}

#[test]
fn spawn_swarm_is_reproducible_for_the_same_inputs() {
    fn build() -> EngineWorld {
        let (mut world, profile) = world_with_profile();
        world
            .spawn_swarm(profile, 0, 6, 30.0, 40.0, Some(4), Some(12.0))
            .expect("the formation spawns");
        world
    }
    let first = build();
    let second = build();
    assert_eq!(
        state_hash(first.world()).expect("the first world hashes"),
        state_hash(second.world()).expect("the second world hashes"),
        "two identical worlds agree on every entity and resource"
    );
    let snapshot =
        |world: &EngineWorld| -> Vec<(u64, SwarmMember, LocalTransform, Team, Velocity)> {
            members(world)
                .into_iter()
                .map(|(serial, entity)| {
                    let entity_ref = world
                        .world()
                        .get_entity(entity)
                        .expect("the member is live");
                    (
                        serial,
                        *entity_ref.get::<SwarmMember>().expect("SwarmMember"),
                        *entity_ref.get::<LocalTransform>().expect("LocalTransform"),
                        *entity_ref.get::<Team>().expect("Team"),
                        *entity_ref.get::<Velocity>().expect("Velocity"),
                    )
                })
                .collect()
        };
    assert_eq!(
        snapshot(&first),
        snapshot(&second),
        "positions, serials and fields match field by field"
    );
}

fn assert_rejected(
    label: &str,
    reason: &str,
    setup: impl FnOnce(&mut EngineWorld) -> Entity,
    call: impl FnOnce(&mut EngineWorld, Entity) -> Result<usize, String>,
) {
    let mut world = EngineWorld::new();
    let target = setup(&mut world);
    let entities_before = world.world().iter_entities().count();
    let next_serial_before = world
        .world()
        .resource::<OrderSerialAllocator>()
        .next_value();
    let digest_before = state_hash(world.world()).ok();
    let error = call(&mut world, target).expect_err(label);
    assert!(
        error.contains(reason),
        "{label}: {error:?} must mention {reason:?}"
    );
    assert!(error.is_ascii(), "{label}: {error:?} must be English ASCII");
    assert_eq!(
        world.world().iter_entities().count(),
        entities_before,
        "{label}: no entity is created"
    );
    assert_eq!(
        world
            .world()
            .resource::<OrderSerialAllocator>()
            .next_value(),
        next_serial_before,
        "{label}: no serial is consumed"
    );
    assert_eq!(
        state_hash(world.world()).ok(),
        digest_before,
        "{label}: the digest is unchanged"
    );
}

#[test]
fn spawn_swarm_rejects_bad_parameters_and_leaves_the_world_untouched() {
    assert_rejected(
        "a dead profile entity",
        "not live",
        |world| {
            let profile = spawn_profile(world);
            world.world_mut().entity_mut(profile).despawn();
            profile
        },
        |world, profile| world.spawn_swarm(profile, 0, 1, 0.0, 0.0, None, None),
    );
    assert_rejected(
        "an entity without a profile",
        "no SwarmProfile",
        |world| world.spawn_player(0.0, 0.0),
        |world, profile| world.spawn_swarm(profile, 0, 1, 0.0, 0.0, None, None),
    );
    assert_rejected(
        "an out-of-range speed",
        "SwarmProfile.speed",
        |world| {
            let profile = spawn_profile(world);
            world
                .world_mut()
                .get_mut::<SwarmProfile>(profile)
                .expect("the profile is live")
                .speed = -1.0;
            profile
        },
        |world, profile| world.spawn_swarm(profile, 0, 1, 0.0, 0.0, None, None),
    );
    assert_rejected(
        "an out-of-range radius",
        "SwarmProfile.radius",
        |world| {
            let profile = spawn_profile(world);
            world
                .world_mut()
                .get_mut::<SwarmProfile>(profile)
                .expect("the profile is live")
                .radius = 0.0;
            profile
        },
        |world, profile| world.spawn_swarm(profile, 0, 1, 0.0, 0.0, None, None),
    );
    assert_rejected(
        "a profile without an order serial",
        "no OrderSerial",
        |world| world.world_mut().spawn(SwarmProfile::default()).id(),
        |world, profile| world.spawn_swarm(profile, 0, 1, 0.0, 0.0, None, None),
    );
    assert_rejected(
        "a team above 1",
        "team must be 0 or 1",
        spawn_profile,
        |world, profile| world.spawn_swarm(profile, 2, 1, 0.0, 0.0, None, None),
    );
    assert_rejected(
        "a zero count",
        "count must be in",
        spawn_profile,
        |world, profile| world.spawn_swarm(profile, 0, 0, 0.0, 0.0, None, None),
    );
    assert_rejected(
        "a count above the cap",
        "count must be in",
        spawn_profile,
        |world, profile| world.spawn_swarm(profile, 0, MAX_SWARM_SPAWN + 1, 0.0, 0.0, None, None),
    );
    assert_rejected(
        "zero cols",
        "cols must be in",
        spawn_profile,
        |world, profile| world.spawn_swarm(profile, 0, 5, 0.0, 0.0, Some(0), None),
    );
    assert_rejected(
        "more cols than members",
        "cols must be in",
        spawn_profile,
        |world, profile| world.spawn_swarm(profile, 0, 5, 0.0, 0.0, Some(6), None),
    );
    for gap in [-1.0, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        assert_rejected(
            "a bad gap",
            "gap must be a non-negative finite number",
            spawn_profile,
            move |world, profile| world.spawn_swarm(profile, 0, 5, 0.0, 0.0, None, Some(gap)),
        );
    }
    for (x, y) in [
        (f32::NAN, 0.0),
        (0.0, f32::INFINITY),
        (f32::NEG_INFINITY, 0.0),
    ] {
        assert_rejected(
            "a non-finite centre",
            "must be finite",
            spawn_profile,
            move |world, profile| world.spawn_swarm(profile, 0, 5, x, y, None, None),
        );
    }
}

#[derive(Resource, Default)]
struct RemovalLog(Vec<Entity>);

fn log_member_removal(trigger: On<Remove<SwarmMember>>, mut log: ResMut<RemovalLog>) {
    log.0.push(trigger.event().entity);
}

#[test]
fn recycle_swarm_reaps_in_serial_order_filters_teams_and_keeps_profiles() {
    let (mut world, profile) = world_with_profile();
    world
        .spawn_swarm(profile, 0, 3, 0.0, 0.0, None, None)
        .expect("team 0 spawns");
    world
        .spawn_swarm(profile, 1, 2, 100.0, 0.0, None, None)
        .expect("team 1 spawns");
    let team0: Vec<Entity> = members(&world)
        .into_iter()
        .filter(|(_, entity)| world.world().get::<Team>(*entity) == Some(&Team(0)))
        .map(|(_, entity)| entity)
        .collect();
    let team1: Vec<Entity> = members(&world)
        .into_iter()
        .filter(|(_, entity)| world.world().get::<Team>(*entity) == Some(&Team(1)))
        .map(|(_, entity)| entity)
        .collect();
    // Manual team-0 members spawned with descending explicit serials: the
    // recycle order must follow the serial, never the spawn order.
    let late = world
        .world_mut()
        .spawn((
            OrderSerial(20),
            SwarmMember {
                profile: 1,
                hp: 1.0,
                cooldown: 0,
            },
            Team(0),
        ))
        .id();
    let early = world
        .world_mut()
        .spawn((
            OrderSerial(15),
            SwarmMember {
                profile: 1,
                hp: 1.0,
                cooldown: 0,
            },
            Team(0),
        ))
        .id();
    // A member without Team matches only the unfiltered recycle.
    let unteamed = world
        .world_mut()
        .spawn((
            OrderSerial(11),
            SwarmMember {
                profile: 1,
                hp: 1.0,
                cooldown: 0,
            },
        ))
        .id();

    world.world_mut().insert_resource(RemovalLog::default());
    world.world_mut().add_observer(log_member_removal);

    assert_eq!(
        world.recycle_swarm(Some(0)),
        5,
        "three spawned plus two manual team-0 members"
    );
    let removed = {
        let mut log = world.world_mut().resource_mut::<RemovalLog>();
        std::mem::take(&mut log.0)
    };
    assert_eq!(
        removed,
        vec![team0[0], team0[1], team0[2], early, late],
        "despawned in ascending OrderSerial order"
    );
    assert_eq!(world.recycle_swarm(Some(0)), 0, "nothing left in team 0");
    assert!(world.world().get_entity(late).is_err());
    assert!(world.world().get_entity(early).is_err());
    assert_eq!(
        members(&world).len(),
        3,
        "team 1 and the unteamed member stay"
    );

    assert_eq!(world.recycle_swarm(Some(1)), 2);
    let removed = {
        let mut log = world.world_mut().resource_mut::<RemovalLog>();
        std::mem::take(&mut log.0)
    };
    assert_eq!(removed, team1);
    assert_eq!(
        members(&world).len(),
        1,
        "the unteamed member is not team 1"
    );
    assert_eq!(
        world.recycle_swarm(Some(1)),
        0,
        "an absent team reaps nothing"
    );

    assert_eq!(
        world.recycle_swarm(None),
        1,
        "the unfiltered recycle takes the rest"
    );
    assert_eq!(members(&world).len(), 0);
    assert_eq!(world.recycle_swarm(None), 0);
    assert!(world.world().get_entity(unteamed).is_err());

    assert_eq!(
        world.world().get::<SwarmProfile>(profile),
        Some(&SwarmProfile {
            speed: 120.0,
            health: 25.0,
            damage: 3.0,
            reach: 20.0,
            attack_ticks: 6,
            radius: 8.0,
            separation: 16.0,
            sight: 512.0,
            ..SwarmProfile::DEFAULT
        }),
        "the profile node is never reaped"
    );
    assert!(
        state_hash(world.world()).is_ok(),
        "the world still hashes after recycling"
    );
}

#[test]
fn members_hash_save_and_reload_after_the_profile_node_is_deleted() {
    let (mut world, profile) = world_with_profile();
    let profile_serial = world
        .world()
        .get::<OrderSerial>(profile)
        .expect("the profile node is keyed")
        .0;
    world
        .spawn_swarm(profile, 0, 3, 10.0, 20.0, None, None)
        .expect("the formation spawns");
    let expected_serials: Vec<u64> = members(&world).iter().map(|(serial, _)| *serial).collect();
    world.world_mut().entity_mut(profile).despawn();

    let digest = state_hash(world.world()).expect("dangling members still hash");
    let body = world.save_body().expect("the world saves");
    let restored = EngineWorld::load_body(WORLD_SAVE_VERSION, &body).expect("the body loads");
    assert_eq!(
        state_hash(restored.world()).expect("the restored world hashes"),
        digest,
        "the restored world keeps the same digest"
    );
    assert_eq!(
        restored.save_body().expect("the restored world saves"),
        body,
        "save -> load -> save is byte-identical"
    );
    let rows = members(&restored);
    assert_eq!(
        rows.iter().map(|(serial, _)| *serial).collect::<Vec<_>>(),
        expected_serials
    );
    for (_, entity) in rows {
        assert_eq!(
            restored.world().get::<SwarmMember>(entity),
            Some(&SwarmMember {
                profile: profile_serial,
                hp: 25.0,
                cooldown: 0,
            }),
            "the dangling profile serial travels unchanged"
        );
    }

    let copy = world
        .snapshot_world()
        .expect("the dangling world snapshots");
    assert_eq!(
        state_hash(copy.world()).expect("the copy hashes"),
        digest,
        "the play copy is just as unbothered"
    );
}

#[test]
fn track_is_idempotent_and_rejects_bad_profiles() {
    let (mut world, profile) = world_with_profile();
    assert!(
        world.world().get::<SwarmTally>(profile).is_none(),
        "a profile starts untracked"
    );
    world
        .track_swarm_profile(profile)
        .expect("the profile tracks");
    assert_eq!(
        world.world().get::<SwarmTally>(profile),
        Some(&SwarmTally::default()),
        "tracking inserts a zeroed tally"
    );

    let tally = SwarmTally {
        kills: [7, 11],
        deaths: [3, 5],
        leaks: [2, 4],
        damage: [12.5, 6.25],
    };
    world.world_mut().entity_mut(profile).insert(tally);
    world
        .track_swarm_profile(profile)
        .expect("a second track is accepted");
    assert_eq!(
        world.world().get::<SwarmTally>(profile),
        Some(&tally),
        "tracking an already tracked profile keeps its counts"
    );

    let dead = world.world_mut().spawn(SwarmProfile::default()).id();
    world.world_mut().entity_mut(dead).despawn();
    let error = world
        .track_swarm_profile(dead)
        .expect_err("a dead entity is refused");
    assert!(error.contains("not live"), "{error}");
    assert!(error.is_ascii(), "{error}");

    let player = world.spawn_player(0.0, 0.0);
    let error = world
        .track_swarm_profile(player)
        .expect_err("an entity without a profile is refused");
    assert!(error.contains("no SwarmProfile"), "{error}");
    assert!(error.is_ascii(), "{error}");
    assert!(
        world.world().get::<SwarmTally>(player).is_none(),
        "a refused track inserts nothing"
    );
}

#[test]
fn record_swarm_leak_counts_tracked_profiles_and_rejects_bad_members() {
    let (mut world, profile) = world_with_profile();
    let serial = world
        .world()
        .get::<OrderSerial>(profile)
        .expect("the profile node is keyed")
        .0;
    world
        .spawn_swarm(profile, 0, 1, 0.0, 0.0, None, None)
        .expect("team 0 spawns");
    world
        .spawn_swarm(profile, 1, 1, 10.0, 0.0, None, None)
        .expect("team 1 spawns");
    let rows = members(&world);
    let team0 = rows[0].1;
    let team1 = rows[1].1;

    assert_eq!(
        world.record_swarm_leak(team0),
        Ok(false),
        "an untracked profile is not counted"
    );
    assert!(world.world().get::<SwarmTally>(profile).is_none());

    world
        .track_swarm_profile(profile)
        .expect("the profile tracks");
    assert_eq!(world.record_swarm_leak(team0), Ok(true));
    assert_eq!(world.record_swarm_leak(team1), Ok(true));
    assert_eq!(world.record_swarm_leak(team1), Ok(true));
    assert_eq!(
        world.world().get::<SwarmTally>(profile).copied(),
        Some(SwarmTally {
            leaks: [1, 2],
            ..SwarmTally::default()
        }),
        "leaks land in the member's team slot"
    );
    assert!(world.world().get_entity(team0).is_ok());
    assert!(world.world().get_entity(team1).is_ok());

    let dead = world
        .world_mut()
        .spawn(SwarmMember {
            profile: serial,
            hp: 1.0,
            cooldown: 0,
        })
        .id();
    world.world_mut().entity_mut(dead).despawn();
    let error = world
        .record_swarm_leak(dead)
        .expect_err("a dead member is refused");
    assert!(error.contains("not live"), "{error}");
    assert!(error.is_ascii(), "{error}");

    let player = world.spawn_player(0.0, 0.0);
    let error = world
        .record_swarm_leak(player)
        .expect_err("an entity without SwarmMember is refused");
    assert!(error.contains("no SwarmMember"), "{error}");
    assert!(error.is_ascii(), "{error}");

    let no_team = world
        .world_mut()
        .spawn(SwarmMember {
            profile: serial,
            hp: 1.0,
            cooldown: 0,
        })
        .id();
    let error = world
        .record_swarm_leak(no_team)
        .expect_err("a member without Team is refused");
    assert!(error.contains("no Team"), "{error}");
    assert!(error.is_ascii(), "{error}");

    let bad_team = world
        .world_mut()
        .spawn((
            SwarmMember {
                profile: serial,
                hp: 1.0,
                cooldown: 0,
            },
            Team(2),
        ))
        .id();
    let error = world
        .record_swarm_leak(bad_team)
        .expect_err("a team above 1 is refused");
    assert!(error.contains("team must be 0 or 1"), "{error}");
    assert!(error.is_ascii(), "{error}");

    let orphan = world
        .world_mut()
        .spawn((
            SwarmMember {
                profile: serial + 999,
                hp: 1.0,
                cooldown: 0,
            },
            Team(0),
        ))
        .id();
    assert_eq!(
        world.record_swarm_leak(orphan),
        Ok(false),
        "an unresolved profile serial answers false"
    );

    let (mut untracked_world, untracked_profile) = world_with_profile();
    untracked_world
        .spawn_swarm(untracked_profile, 0, 1, 0.0, 0.0, None, None)
        .expect("the untracked team spawns");
    let untracked_member = members(&untracked_world)[0].1;
    assert_eq!(
        untracked_world.record_swarm_leak(untracked_member),
        Ok(false),
        "a profile without a tally is not counted"
    );

    world.world_mut().entity_mut(profile).despawn();
    assert_eq!(
        world.record_swarm_leak(team0),
        Ok(false),
        "a deleted profile node answers false"
    );
    assert!(world.world().get_entity(team0).is_ok());
}

#[test]
fn swarm_tally_hashes_snapshots_and_saves() {
    let (mut world, profile) = world_with_profile();
    let baseline = state_hash(world.world()).expect("the baseline hashes");
    world
        .track_swarm_profile(profile)
        .expect("the profile tracks");
    let zeroed = state_hash(world.world()).expect("the tracked world hashes");
    assert_ne!(
        zeroed, baseline,
        "inserting a zeroed tally changes the digest"
    );

    let tally = SwarmTally {
        kills: [3, 4],
        deaths: [5, 6],
        leaks: [7, 8],
        damage: [1.5, 2.25],
    };
    world.world_mut().entity_mut(profile).insert(tally);
    let digest = state_hash(world.world()).expect("the tallied world hashes");
    assert_ne!(digest, zeroed, "every tally field is part of the block");

    world.world_mut().entity_mut(profile).insert(SwarmTally {
        damage: [0.0, 2.25],
        ..tally
    });
    let positive = state_hash(world.world()).expect("the +0 world hashes");
    world.world_mut().entity_mut(profile).insert(SwarmTally {
        damage: [-0.0, 2.25],
        ..tally
    });
    assert_eq!(
        state_hash(world.world()).expect("the -0 world hashes"),
        positive,
        "-0 damage hashes as +0"
    );
    world.world_mut().entity_mut(profile).insert(tally);

    let copy = world.snapshot_world().expect("the world snapshots");
    assert_eq!(
        state_hash(copy.world()).expect("the copy hashes"),
        digest,
        "the play copy carries the tally and hashes like the source"
    );
    let copied = copy
        .world()
        .iter_entities()
        .find_map(|entity| entity.get::<SwarmTally>().copied());
    assert_eq!(copied, Some(tally), "the snapshot copies the tally");

    let body = world.save_body().expect("the world saves");
    let restored = EngineWorld::load_body(WORLD_SAVE_VERSION, &body).expect("the body loads");
    assert_eq!(
        state_hash(restored.world()).expect("the restored world hashes"),
        digest,
        "the save round trip preserves the digest"
    );
    let restored_tally = restored
        .world()
        .iter_entities()
        .find_map(|entity| entity.get::<SwarmTally>().copied());
    assert_eq!(restored_tally, Some(tally), "the tally record travels");
    assert_eq!(
        restored.save_body().expect("the restored world saves"),
        body,
        "save -> load -> save is byte-identical"
    );

    world.world_mut().entity_mut(profile).remove::<SwarmTally>();
    assert_eq!(
        state_hash(world.world()).expect("the untracked world hashes"),
        baseline,
        "removing the tally restores the digest"
    );
}

#[test]
fn swarm_member_count_counts_members_only() {
    let (mut world, profile) = world_with_profile();
    assert_eq!(world.swarm_member_count(), 0);
    world.spawn_player(0.0, 0.0);
    world.spawn_monster(5.0, 0.0);
    assert_eq!(
        world.swarm_member_count(),
        0,
        "other audited entities do not count"
    );
    world
        .spawn_swarm(profile, 0, 3, 0.0, 0.0, None, None)
        .expect("team 0 spawns");
    world
        .spawn_swarm(profile, 1, 2, 20.0, 0.0, None, None)
        .expect("team 1 spawns");
    assert_eq!(world.swarm_member_count(), 5);
    world.recycle_swarm(Some(0));
    assert_eq!(
        world.swarm_member_count(),
        2,
        "recycled members stop counting"
    );
    world.recycle_swarm(None);
    assert_eq!(world.swarm_member_count(), 0);
}

type DressedVariant = (
    Option<SpriteTexture>,
    Option<SpriteRect>,
    Option<SpriteAnchor>,
    Option<SpriteColor>,
    Option<Animator>,
);

fn variants_in_serial_order(world: &EngineWorld) -> Vec<(u64, Entity)> {
    let mut rows: Vec<(u64, Entity)> = world
        .world()
        .iter_entities()
        .filter(|entity| entity.contains::<SwarmVariant>())
        .map(|entity| {
            (
                entity.get::<OrderSerial>().expect("a variant is keyed").0,
                entity.id(),
            )
        })
        .collect();
    rows.sort_unstable_by_key(|(serial, _)| *serial);
    rows
}

#[test]
fn spawn_swarm_variant_copies_profile_presentation_scale_and_is_idempotent() {
    let mut world = EngineWorld::new();
    let base = spawn_presentation_profile(&mut world);
    world
        .world_mut()
        .get_mut::<Animator>(base)
        .expect("the profile animator is live")
        .phase = 50;
    let base_profile = SwarmProfile {
        speed: 60.0,
        health: 10.0,
        damage: 1.0,
        reach: 16.0,
        attack_ticks: 10,
        radius: 8.0,
        separation: 16.0,
        sight: 256.0,
        ..SwarmProfile::DEFAULT
    };
    let base_serial = world
        .world()
        .get::<OrderSerial>(base)
        .expect("the base node is keyed")
        .0;
    world.world_mut().entity_mut(base).insert((LocalTransform {
        translation: Vec2::new(7.0, 9.0),
        rotation: 0.5,
        scale: Vec2::new(2.0, 3.0),
    },));
    // Components the variant must never copy.
    world.world_mut().entity_mut(base).insert((
        Team(1),
        Health(5.0, 5.0),
        Velocity(Vec2::new(4.0, 5.0)),
        Collider::DEFAULT,
        WorldWrap::DEFAULT,
        UserFields::default(),
        SwarmTally::default(),
        SwarmMember {
            profile: 1,
            hp: 5.0,
            cooldown: 0,
        },
    ));
    let texture = *world
        .world()
        .get::<SpriteTexture>(base)
        .expect("the base carries a texture");
    let rect = *world
        .world()
        .get::<SpriteRect>(base)
        .expect("the base carries a rectangle");
    let anchor = *world
        .world()
        .get::<SpriteAnchor>(base)
        .expect("the base carries an anchor");
    let color = *world
        .world()
        .get::<SpriteColor>(base)
        .expect("the base carries a colour");
    let animator = *world
        .world()
        .get::<Animator>(base)
        .expect("the base carries an animator");
    let overrides = SwarmProfileOverrides {
        speed: Some(150.0),
        attack_ticks: Some(4),
        ..SwarmProfileOverrides::default()
    };
    let before = world.entity_count();
    let variant = world
        .spawn_swarm_variant(base, &overrides)
        .expect("the variant spawns");
    assert_ne!(variant, base);
    assert_eq!(world.entity_count(), before + 1);
    assert_eq!(variants_in_serial_order(&world).len(), 1);

    let entity = world
        .world()
        .get_entity(variant)
        .expect("the variant is live");
    let expected_profile = SwarmProfile {
        speed: 150.0,
        attack_ticks: 4,
        ..base_profile
    };
    assert_eq!(entity.get::<SwarmProfile>(), Some(&expected_profile));
    assert_eq!(
        entity.get::<SwarmVariant>(),
        Some(&SwarmVariant { base: base_serial })
    );
    let local = *entity
        .get::<LocalTransform>()
        .expect("the variant carries LocalTransform");
    assert_eq!(local.translation, Vec2::ZERO);
    assert_eq!(local.rotation, 0.0);
    assert_eq!(local.scale, Vec2::new(2.0, 3.0));
    assert_eq!(
        entity.get::<GlobalTransform>(),
        Some(&GlobalTransform::from_local(local))
    );
    let serial = entity.get::<OrderSerial>().expect("the variant is keyed").0;
    assert!(serial > base_serial, "the variant gets a fresh serial");
    assert_eq!(entity.get::<RenderOrder>(), Some(&RenderOrder::default()));
    assert_eq!(
        entity.get::<VisibilityLayer>(),
        Some(&VisibilityLayer::default())
    );
    assert_eq!(
        entity.get::<SceneNodeMeta>(),
        Some(&SceneNodeMeta {
            source_id: 0,
            source_asset: AssetGuid::nil(),
            local_id: 0,
            name: "SwarmVariant".to_owned(),
            order: 0,
            visible: false,
            locked: true,
            hidden: true,
            instance_of: None,
        })
    );
    let dressed: DressedVariant = (
        entity.get::<SpriteTexture>().copied(),
        entity.get::<SpriteRect>().copied(),
        entity.get::<SpriteAnchor>().copied(),
        entity.get::<SpriteColor>().copied(),
        entity.get::<Animator>().copied(),
    );
    assert_eq!(
        dressed,
        (
            Some(texture),
            Some(rect),
            Some(anchor),
            Some(color),
            Some(animator)
        ),
        "the variant copies presentation components verbatim"
    );
    assert!(entity.get::<Team>().is_none(), "a variant has no Team");
    assert!(entity.get::<Health>().is_none());
    assert!(entity.get::<Velocity>().is_none());
    assert!(entity.get::<Collider>().is_none());
    assert!(entity.get::<WorldWrap>().is_none());
    assert!(entity.get::<UserFields>().is_none());
    assert!(entity.get::<SwarmTally>().is_none());
    assert!(entity.get::<SwarmMember>().is_none());

    world.refresh_sprites();
    assert!(
        world.sprites().row_of(variant).is_none(),
        "a variant without Team stays out of the sprite columns"
    );

    let count = world.entity_count();
    let digest = state_hash(world.world()).expect("the variant world hashes");
    assert_eq!(
        world.spawn_swarm_variant(base, &overrides),
        Ok(variant),
        "the same resolved variant answers the existing node"
    );
    assert_eq!(
        world.entity_count(),
        count,
        "an idempotent call adds nothing"
    );
    assert_eq!(
        state_hash(world.world()).expect("the world still hashes"),
        digest,
        "an idempotent call leaves the digest alone"
    );

    // Changing copied presentation or scale makes a new variant.
    world
        .world_mut()
        .get_mut::<Animator>(base)
        .expect("the base animator is live")
        .phase = 51;
    let moved = world
        .spawn_swarm_variant(base, &overrides)
        .expect("the changed presentation variant spawns");
    assert_ne!(moved, variant);
    assert_eq!(world.entity_count(), count + 1);

    world.world_mut().entity_mut(base).insert(LocalTransform {
        translation: Vec2::new(7.0, 9.0),
        rotation: 0.5,
        scale: Vec2::new(2.0, 4.0),
    });
    let rescaled = world
        .spawn_swarm_variant(base, &overrides)
        .expect("the rescaled variant spawns");
    assert_ne!(rescaled, variant);
    assert_ne!(rescaled, moved);
    assert_eq!(world.entity_count(), count + 2);
}

#[test]
fn spawn_swarm_variant_rejects_bad_inputs_and_the_cap_without_touching_the_world() {
    let (mut world, base) = world_with_profile();
    let hero = world.spawn_player(0.0, 0.0);
    let dead = world.spawn_monster(5.0, 5.0);
    world.world_mut().entity_mut(dead).despawn();
    let before_count = world.entity_count();
    let before_hash = state_hash(world.world()).expect("the world hashes");
    let none = SwarmProfileOverrides::default();
    for (label, target, overrides, needle) in [
        ("dead base", dead, none, "not live"),
        ("non-profile entity", hero, none, "no SwarmProfile"),
        (
            "speed below zero",
            base,
            SwarmProfileOverrides {
                speed: Some(-1.0),
                ..none
            },
            "SwarmProfile.speed",
        ),
        (
            "speed not finite",
            base,
            SwarmProfileOverrides {
                speed: Some(f32::NAN),
                ..none
            },
            "SwarmProfile.speed",
        ),
        (
            "attack ticks zero",
            base,
            SwarmProfileOverrides {
                attack_ticks: Some(0),
                ..none
            },
            "SwarmProfile.attack_ticks",
        ),
        (
            "radius zero",
            base,
            SwarmProfileOverrides {
                radius: Some(0.0),
                ..none
            },
            "SwarmProfile.radius",
        ),
    ] {
        let error = world
            .spawn_swarm_variant(target, &overrides)
            .expect_err(label);
        assert!(error.contains(needle), "{label}: {error}");
        assert_eq!(world.entity_count(), before_count, "{label}");
        assert_eq!(
            state_hash(world.world()).expect("the world still hashes"),
            before_hash,
            "{label}"
        );
    }

    let mut unkeyed = EngineWorld::new();
    let base = spawn_profile(&mut unkeyed);
    unkeyed.world_mut().entity_mut(base).remove::<OrderSerial>();
    let count = unkeyed.entity_count();
    let error = unkeyed
        .spawn_swarm_variant(base, &none)
        .expect_err("a base without a serial is refused");
    assert!(error.contains("no OrderSerial"), "{error}");
    assert_eq!(unkeyed.entity_count(), count);
}

#[test]
fn swarm_variant_cap_refuses_new_variants_but_keeps_idempotent_hits() {
    let (mut world, base) = world_with_profile();
    let overrides = SwarmProfileOverrides::default();
    let existing = world
        .spawn_swarm_variant(base, &overrides)
        .expect("the first variant spawns");
    for _ in 1..MAX_SWARM_VARIANTS {
        let serial = world
            .world_mut()
            .resource_mut::<OrderSerialAllocator>()
            .alloc();
        world.world_mut().spawn((
            serial,
            SwarmVariant { base: u64::MAX },
            SwarmProfile::default(),
            LocalTransform::default(),
        ));
    }
    assert_eq!(variants_in_serial_order(&world).len(), MAX_SWARM_VARIANTS);
    let count = world.entity_count();
    let digest = state_hash(world.world()).expect("the full variant world hashes");

    let other = SwarmProfileOverrides {
        speed: Some(121.0),
        ..overrides
    };
    let error = world
        .spawn_swarm_variant(base, &other)
        .expect_err("the cap refuses a new variant");
    assert!(
        error.contains("limit") && error.contains("4096"),
        "the cap reason names the limit: {error}"
    );
    assert_eq!(world.entity_count(), count);
    assert_eq!(
        state_hash(world.world()).expect("the world still hashes"),
        digest
    );

    assert_eq!(
        world.spawn_swarm_variant(base, &overrides),
        Ok(existing),
        "an idempotent hit still answers the existing variant when full"
    );
    assert_eq!(world.entity_count(), count);
    assert_eq!(
        state_hash(world.world()).expect("the world still hashes"),
        digest
    );
}

#[test]
fn spawn_swarm_variant_scale_falls_back_to_one() {
    for scale in [
        None,
        Some(Vec2::new(0.0, 2.0)),
        Some(Vec2::new(2.0, 0.0)),
        Some(Vec2::new(f32::NAN, 2.0)),
        Some(Vec2::new(f32::INFINITY, 2.0)),
    ] {
        let (mut world, base) = world_with_profile();
        match scale {
            Some(scale) => {
                world
                    .world_mut()
                    .get_mut::<LocalTransform>(base)
                    .expect("the profile carries LocalTransform")
                    .scale = scale;
            }
            None => {
                world
                    .world_mut()
                    .entity_mut(base)
                    .remove::<LocalTransform>();
            }
        }
        let overrides = SwarmProfileOverrides::default();
        let variant = world
            .spawn_swarm_variant(base, &overrides)
            .expect("the variant spawns");
        assert_eq!(
            world
                .world()
                .get::<LocalTransform>(variant)
                .expect("the variant carries LocalTransform")
                .scale,
            Vec2::ONE,
            "scale {scale:?} falls back to ONE"
        );
        assert_eq!(
            world.spawn_swarm_variant(base, &overrides),
            Ok(variant),
            "the fallback scale still matches on the second call"
        );
    }
}

#[test]
fn swarm_profile_overrides_parse_strict_json_fail_soft() {
    let parsed = SwarmProfileOverrides::from_json(r#"{"speed":120,"attack_ticks":6}"#)
        .expect("a valid override object parses");
    assert_eq!(parsed.speed, Some(120.0));
    assert_eq!(parsed.attack_ticks, Some(6));
    assert_eq!(parsed.health, None);
    let resolved = parsed.apply(SwarmProfile::DEFAULT);
    assert_eq!(resolved.speed, 120.0);
    assert_eq!(resolved.attack_ticks, 6);
    assert_eq!(
        resolved.health,
        SwarmProfile::DEFAULT.health,
        "unset fields inherit the base"
    );

    let combat = SwarmProfileOverrides::from_json(
        r#"{"splash":60,"damage_type":2,"armor":1,"leak_damage":1.5,"leak_x":340}"#,
    )
    .expect("the five combat overrides parse");
    assert_eq!(combat.splash, Some(60.0));
    assert_eq!(combat.damage_type, Some(2));
    assert_eq!(combat.armor, Some(1));
    assert_eq!(combat.leak_damage, Some(1.5));
    assert_eq!(combat.leak_x, Some(340.0));
    assert_eq!(
        combat.apply(SwarmProfile::DEFAULT),
        SwarmProfile {
            splash: 60.0,
            damage_type: 2,
            armor: 1,
            leak_damage: 1.5,
            leak_x: 340.0,
            ..SwarmProfile::DEFAULT
        }
    );
    assert_eq!(
        SwarmProfileOverrides {
            speed: None,
            health: None,
            damage: Some(5.0),
            reach: None,
            attack_ticks: None,
            radius: None,
            separation: Some(0.0),
            sight: None,
            splash: Some(10.0),
            damage_type: Some(3),
            armor: Some(2),
            leak_damage: Some(2.0),
            leak_x: Some(-40.0),
        }
        .apply(SwarmProfile::DEFAULT),
        SwarmProfile {
            damage: 5.0,
            separation: 0.0,
            splash: 10.0,
            damage_type: 3,
            armor: 2,
            leak_damage: 2.0,
            leak_x: -40.0,
            ..SwarmProfile::DEFAULT
        },
        "apply resolves all thirteen fields"
    );

    assert_eq!(
        SwarmProfileOverrides::from_json("{}").expect("an empty object parses"),
        SwarmProfileOverrides::default()
    );

    for (json, needle) in [
        ("{oops", "not valid JSON"),
        ("null", "JSON object"),
        ("[1]", "JSON object"),
        ("7", "JSON object"),
        (r#"{"caster":1}"#, "unknown override field"),
        (r#"{"speed":"x"}"#, "must be a number"),
        (r#"{"speed":null}"#, "must be a number"),
        (r#"{"attack_ticks":1.5}"#, "must be an integer"),
        (r#"{"attack_ticks":"6"}"#, "must be a number"),
        (r#"{"attack_ticks":4294967296}"#, "[1, 65535]"),
        (r#"{"splash":"wide"}"#, "must be a number"),
        (r#"{"leak_damage":null}"#, "must be a number"),
        (r#"{"leak_x":"far"}"#, "must be a number"),
        (r#"{"damage_type":1.5}"#, "must be an integer"),
        (r#"{"damage_type":"2"}"#, "must be a number"),
        (r#"{"damage_type":1.0}"#, "must be an integer"),
        (r#"{"damage_type":256}"#, "[0, 3]"),
        (r#"{"armor":-1}"#, "[0, 3]"),
        (r#"{"armor":0.5}"#, "must be an integer"),
    ] {
        let error = SwarmProfileOverrides::from_json(json).expect_err(json);
        assert!(error.contains(needle), "{json}: {error}");
    }
    let too_high = SwarmProfileOverrides::from_json(r#"{"damage_type":4}"#)
        .expect("4 fits a byte and is refused by validate");
    assert!(too_high
        .apply(SwarmProfile::DEFAULT)
        .validate()
        .expect_err("4 is outside the damage type range")
        .contains("damage_type"));
}

#[test]
fn variants_from_different_bases_keep_separate_nodes_and_can_base_variants() {
    const TWO_PROFILES: &str = r#"{
      "format": "colina", "version": 1, "kind": "scene", "next_local_id": 3,
      "nodes": [
        {"id": 1, "parent": null, "order": 0, "name": "GruntA",
         "components": {"Transform": {"translation": [0, 0]},
           "SwarmProfile": {
             "speed": 60, "health": 10, "damage": 1, "reach": 16,
             "attack_ticks": 10, "radius": 8, "separation": 16, "sight": 256
           }}},
        {"id": 2, "parent": null, "order": 1, "name": "GruntB",
         "components": {"Transform": {"translation": [5, 0]},
           "SwarmProfile": {
             "speed": 60, "health": 10, "damage": 1, "reach": 16,
             "attack_ticks": 10, "radius": 8, "separation": 16, "sight": 256
           }}}
      ]
    }"#;
    let mut world = EngineWorld::new();
    let report = world
        .spawn_scene_file(TWO_PROFILES, AssetGuid::nil(), &PrefabLibrary::new())
        .expect("the two-profile scene loads");
    assert!(report.warnings.is_empty(), "{:?}", report.warnings);
    let a = resolve_handle(world.world(), EntityHandle::Local(1)).expect("GruntA is live");
    let b = resolve_handle(world.world(), EntityHandle::Local(2)).expect("GruntB is live");
    let serial_a = world.world().get::<OrderSerial>(a).expect("A is keyed").0;
    let serial_b = world.world().get::<OrderSerial>(b).expect("B is keyed").0;
    assert_ne!(serial_a, serial_b);
    let overrides = SwarmProfileOverrides {
        speed: Some(120.0),
        ..SwarmProfileOverrides::default()
    };
    let va = world
        .spawn_swarm_variant(a, &overrides)
        .expect("variant from A");
    let vb = world
        .spawn_swarm_variant(b, &overrides)
        .expect("variant from B");
    assert_ne!(va, vb, "same profile on different bases stays separate");
    assert_eq!(
        world.world().get::<SwarmVariant>(va),
        Some(&SwarmVariant { base: serial_a })
    );
    assert_eq!(
        world.world().get::<SwarmVariant>(vb),
        Some(&SwarmVariant { base: serial_b })
    );

    let overrides_child = SwarmProfileOverrides {
        damage: Some(5.0),
        ..SwarmProfileOverrides::default()
    };
    let va_serial = world.world().get::<OrderSerial>(va).expect("va is keyed").0;
    let vc = world
        .spawn_swarm_variant(va, &overrides_child)
        .expect("variant from a variant");
    assert_ne!(vc, va);
    assert_eq!(
        world.world().get::<SwarmVariant>(vc),
        Some(&SwarmVariant { base: va_serial }),
        "the child records the variant node's own serial as its base"
    );
    assert_eq!(
        world.world().get::<SwarmProfile>(vc).copied(),
        Some(SwarmProfile {
            speed: 120.0,
            damage: 5.0,
            ..SwarmProfile::DEFAULT
        }),
        "the child inherits the variant's resolved fields"
    );
    assert_eq!(world.spawn_swarm_variant(va, &overrides_child), Ok(vc));

    // A second matching variant on B with a higher serial never wins over vb.
    let resolved = SwarmProfile {
        speed: 120.0,
        ..SwarmProfile::DEFAULT
    };
    let duplicate_serial = world
        .world_mut()
        .resource_mut::<OrderSerialAllocator>()
        .alloc();
    world.world_mut().spawn((
        duplicate_serial,
        SwarmVariant { base: serial_b },
        resolved,
        LocalTransform::default(),
    ));
    assert!(
        duplicate_serial.0 > world.world().get::<OrderSerial>(vb).expect("vb is keyed").0,
        "the duplicate sorts after vb"
    );
    let count = world.entity_count();
    assert_eq!(
        world.spawn_swarm_variant(b, &overrides),
        Ok(vb),
        "the lowest OrderSerial matching variant wins deterministically"
    );
    assert_eq!(world.entity_count(), count);
    assert_eq!(world.spawn_swarm_variant(b, &overrides), Ok(vb));
}

#[test]
fn a_swarm_variant_block_stays_an_unknown_component_in_scenes() {
    const SCENE: &str = r#"{
      "format": "colina",
      "version": 1,
      "kind": "scene",
      "next_local_id": 2,
      "nodes": [
        {
          "id": 1,
          "parent": null,
          "order": 0,
          "name": "Handwritten variant",
          "components": {
            "Transform": { "translation": [10, 20] },
            "SwarmVariant": { "base": 1 }
          }
        }
      ]
    }"#;
    let registry = ComponentRegistry::with_builtins();
    assert!(
        registry.get("SwarmVariant").is_none(),
        "SwarmVariant is a runtime component, never an authoring one"
    );
    let info: Value = serde_json::from_str(&colina_engine::inspect::component_info_json(&registry))
        .expect("the registry export is JSON");
    assert!(
        info.as_array()
            .expect("an array of components")
            .iter()
            .all(|component| component["id"] != "SwarmVariant"),
        "the Inspector metadata table omits SwarmVariant"
    );

    let source = SceneFile::from_json_str(SCENE).expect("the scene parses");
    let mut world = EngineWorld::new();
    let report = world
        .spawn_scene_file(SCENE, AssetGuid::nil(), &PrefabLibrary::new())
        .expect("the scene loads");
    assert!(
        report
            .warnings
            .iter()
            .any(|warning| warning.contains("unknown component \"SwarmVariant\"")),
        "the handwritten block is reported as unknown: {:?}",
        report.warnings
    );
    let entity = resolve_handle(world.world(), EntityHandle::Local(1)).expect("the node is live");
    assert!(
        world.world().get::<SwarmVariant>(entity).is_none(),
        "the block is never instantiated"
    );
    assert!(world.world().get::<SwarmProfile>(entity).is_none());
    let exported = export_scene_file(world.world(), &registry, Some(&source), AssetGuid::nil())
        .expect("the export");
    assert_eq!(
        exported, source,
        "the unknown block stays verbatim in the document"
    );
    assert!(
        state_hash(world.world()).is_ok(),
        "the node itself still hashes cleanly"
    );
}

#[test]
fn swarm_variant_hashes_snapshots_and_saves() {
    let (mut world, base) = world_with_profile();
    let baseline = state_hash(world.world()).expect("the baseline hashes");
    let base_serial = world
        .world()
        .get::<OrderSerial>(base)
        .expect("base is keyed")
        .0;
    let overrides = SwarmProfileOverrides {
        speed: Some(120.0),
        health: Some(20.0),
        ..SwarmProfileOverrides::default()
    };
    let variant = world
        .spawn_swarm_variant(base, &overrides)
        .expect("the variant spawns");
    let resolved = *world
        .world()
        .get::<SwarmProfile>(variant)
        .expect("the variant carries a profile");
    let variant_serial = world
        .world()
        .get::<OrderSerial>(variant)
        .expect("the variant is keyed")
        .0;
    let digest = state_hash(world.world()).expect("the variant world hashes");
    assert_ne!(digest, baseline, "a variant node is simulation state");
    assert_eq!(
        world.world().get::<SwarmVariant>(variant),
        Some(&SwarmVariant { base: base_serial })
    );

    let copy = world.snapshot_world().expect("the world snapshots");
    assert_eq!(
        state_hash(copy.world()).expect("the copy hashes"),
        digest,
        "the snapshot carries the variant and hashes like the source"
    );
    let copied = copy.world().iter_entities().find_map(|entity| {
        entity
            .get::<SwarmVariant>()
            .copied()
            .map(|v| (v, entity.id()))
    });
    assert_eq!(
        copied.map(|(v, _)| v),
        Some(SwarmVariant { base: base_serial })
    );
    let copied_entity = copied.expect("the copy carries the variant").1;
    assert_eq!(
        copy.world().get::<SwarmProfile>(copied_entity),
        Some(&resolved)
    );
    assert_eq!(
        copy.world()
            .get::<SceneNodeMeta>(copied_entity)
            .map(|meta| meta.hidden),
        Some(true)
    );

    let body = world.save_body().expect("the world saves");
    let restored = EngineWorld::load_body(WORLD_SAVE_VERSION, &body).expect("the body loads");
    assert_eq!(
        state_hash(restored.world()).expect("the restored world hashes"),
        digest,
        "the save round trip preserves the digest"
    );
    let restored_variant = restored.world().iter_entities().find_map(|entity| {
        entity
            .get::<SwarmVariant>()
            .copied()
            .map(|v| (v, entity.id()))
    });
    assert_eq!(
        restored_variant.map(|(v, _)| v),
        Some(SwarmVariant { base: base_serial }),
        "the variant extension record travels"
    );
    let restored_entity = restored_variant
        .expect("the restored world carries the variant")
        .1;
    assert_eq!(
        restored.world().get::<SwarmProfile>(restored_entity),
        Some(&resolved)
    );
    assert_eq!(
        restored.save_body().expect("the restored world saves"),
        body,
        "save -> load -> save is byte-identical"
    );

    let created = world
        .spawn_swarm(variant, 0, 2, 10.0, 10.0, None, None)
        .expect("the variant serves as a spawn profile");
    assert_eq!(created, 2);
    let spawned = members(&world);
    assert_eq!(spawned.len(), 2);
    assert!(
        spawned.iter().all(|(_, entity)| {
            world
                .world()
                .get::<SwarmMember>(*entity)
                .is_some_and(|member| member.profile == variant_serial && member.hp == 20.0)
        }),
        "members spawned from the variant reference its serial and resolved profile"
    );

    let mut plain = EngineWorld::new();
    let player = plain.spawn_player(0.0, 0.0);
    let plain_baseline = state_hash(plain.world()).expect("the plain world hashes");
    plain
        .world_mut()
        .entity_mut(player)
        .insert(SwarmVariant { base: 5 });
    assert_ne!(
        state_hash(plain.world()).expect("the marked world hashes"),
        plain_baseline,
        "adding SwarmVariant moves the digest"
    );
    plain
        .world_mut()
        .entity_mut(player)
        .remove::<SwarmVariant>();
    assert_eq!(
        state_hash(plain.world()).expect("the restored world hashes"),
        plain_baseline,
        "removing SwarmVariant restores the digest"
    );
}

const COMBAT_PROFILE_SCENE: &str = r#"{
  "format": "colina", "version": 1, "kind": "scene", "next_local_id": 2,
  "nodes": [
    {"id": 1, "parent": null, "order": 0, "name": "Spitter",
     "components": {"Transform": {"translation": [0, 0]},
       "SwarmProfile": {
         "speed": 120, "health": 25, "damage": 3, "reach": 20,
         "attack_ticks": 6, "radius": 8, "separation": 16, "sight": 512,
         "splash": 60, "damage_type": 2, "armor": 1, "leak_damage": 1.5, "leak_x": 340
       }}}
  ]
}"#;

#[test]
fn combat_profile_fields_parse_default_degrade_and_export_only_non_default() {
    let registry = ComponentRegistry::with_builtins();
    let source = SceneFile::from_json_str(COMBAT_PROFILE_SCENE).expect("the scene parses");
    let mut world = EngineWorld::new();
    let report = world
        .spawn_scene_file(
            COMBAT_PROFILE_SCENE,
            AssetGuid::nil(),
            &PrefabLibrary::new(),
        )
        .expect("the combat profile scene loads");
    assert!(report.warnings.is_empty(), "{:?}", report.warnings);
    let entity = resolve_handle(world.world(), EntityHandle::Local(1)).expect("the node is live");
    let profile = *world
        .world()
        .get::<SwarmProfile>(entity)
        .expect("the node carries the profile");
    assert_eq!(profile.speed, 120.0);
    assert_eq!(profile.splash, 60.0);
    assert_eq!(profile.damage_type, 2);
    assert_eq!(profile.armor, 1);
    assert_eq!(profile.leak_damage, 1.5);
    assert_eq!(profile.leak_x, 340.0);

    let untouched = export_scene_file(world.world(), &registry, Some(&source), AssetGuid::nil())
        .expect("the export");
    assert_eq!(
        untouched, source,
        "an untouched combat block exports verbatim"
    );

    world
        .set_field(
            &registry,
            EntityHandle::Local(1),
            "SwarmProfile",
            "splash",
            FieldValue::F32(80.0),
        )
        .expect("splash writes");
    world
        .set_field(
            &registry,
            EntityHandle::Local(1),
            "SwarmProfile",
            "damage_type",
            FieldValue::U8(3),
        )
        .expect("damage_type writes");
    let edited = export_scene_file(world.world(), &registry, Some(&source), AssetGuid::nil())
        .expect("the export");
    let block = &edited.node(1).expect("the node stays").components["SwarmProfile"];
    assert_eq!(block["splash"], json!(80.0));
    assert_eq!(block["damage_type"], json!(3));
    assert_eq!(
        block["armor"],
        json!(1),
        "untouched combat keys keep the source"
    );
    assert_eq!(block["leak_damage"], json!(1.5));

    for (field, value) in [
        ("splash", FieldValue::F32(0.0)),
        ("damage_type", FieldValue::U8(0)),
        ("armor", FieldValue::U8(0)),
        ("leak_damage", FieldValue::F32(0.0)),
        ("leak_x", FieldValue::F32(0.0)),
    ] {
        world
            .set_field(
                &registry,
                EntityHandle::Local(1),
                "SwarmProfile",
                field,
                value,
            )
            .unwrap_or_else(|err| panic!("{field} resets: {err}"));
        let exported = export_scene_file(world.world(), &registry, Some(&source), AssetGuid::nil())
            .expect("the export");
        let block = &exported.node(1).expect("the node stays").components["SwarmProfile"];
        assert!(
            block.get(field).is_none(),
            "a default {field} is left out of the export: {block}"
        );
    }
    let live = *world
        .world()
        .get::<SwarmProfile>(entity)
        .expect("the live profile");
    assert_eq!(
        (
            live.splash,
            live.damage_type,
            live.armor,
            live.leak_damage,
            live.leak_x
        ),
        (0.0, 0, 0, 0.0, 0.0),
        "the live profile is back to all combat defaults"
    );

    // A newly added profile writes only the eight required fields; the
    // optional combat keys appear only when they hold a non-default value.
    const BARE: &str = r#"{
      "format": "colina", "version": 1, "kind": "scene", "next_local_id": 2,
      "nodes": [
        {"id": 1, "parent": null, "order": 0, "name": "Bare",
         "components": {"Transform": {"translation": [0, 0]}}}
      ]
    }"#;
    let bare_source = SceneFile::from_json_str(BARE).expect("the bare scene parses");
    let mut bare_world = EngineWorld::new();
    bare_world
        .spawn_scene_file(BARE, AssetGuid::nil(), &PrefabLibrary::new())
        .expect("the bare scene loads");
    bare_world
        .add_component(&registry, EntityHandle::Local(1), "SwarmProfile")
        .expect("the profile adds");
    let exported = export_scene_file(
        bare_world.world(),
        &registry,
        Some(&bare_source),
        AssetGuid::nil(),
    )
    .expect("the export");
    assert_eq!(
        exported.node(1).expect("the node stays").components["SwarmProfile"],
        json!({
            "speed": 60.0, "health": 10.0, "damage": 1.0, "reach": 16.0,
            "attack_ticks": 10, "radius": 8.0, "separation": 16.0, "sight": 256.0
        }),
        "a new profile writes only the eight required fields"
    );
    bare_world
        .set_field(
            &registry,
            EntityHandle::Local(1),
            "SwarmProfile",
            "splash",
            FieldValue::F32(60.0),
        )
        .expect("splash writes");
    bare_world
        .set_field(
            &registry,
            EntityHandle::Local(1),
            "SwarmProfile",
            "leak_x",
            FieldValue::F32(340.0),
        )
        .expect("leak_x writes");
    let exported = export_scene_file(
        bare_world.world(),
        &registry,
        Some(&bare_source),
        AssetGuid::nil(),
    )
    .expect("the export");
    let block = &exported.node(1).expect("the node stays").components["SwarmProfile"];
    assert_eq!(block["splash"], json!(60.0));
    assert_eq!(block["leak_x"], json!(340.0));
    for field in ["damage_type", "armor", "leak_damage"] {
        assert!(block.get(field).is_none(), "default {field} stays out");
    }
}

#[test]
fn swarm_combat_profile_hashes_snapshots_and_saves() {
    let (mut world, profile) = world_with_profile();
    let default_digest = state_hash(world.world()).expect("the world hashes");
    let combat = SwarmProfile {
        splash: 60.0,
        damage_type: 2,
        armor: 1,
        leak_damage: 1.5,
        leak_x: 340.0,
        ..SwarmProfile::DEFAULT
    };
    world.world_mut().entity_mut(profile).insert(combat);
    let digest = state_hash(world.world()).expect("the combat world hashes");
    assert_ne!(
        digest, default_digest,
        "non-default combat fields change the digest"
    );

    let copy = world.snapshot_world().expect("the world snapshots");
    assert_eq!(
        state_hash(copy.world()).expect("the copy hashes"),
        digest,
        "the snapshot carries the combat fields"
    );
    let copied_profile = copy
        .world()
        .iter_entities()
        .find_map(|entity| entity.get::<SwarmProfile>().copied())
        .expect("the copy carries the profile");
    assert_eq!(copied_profile, combat);

    let body = world.save_body().expect("the world saves");
    let restored = EngineWorld::load_body(WORLD_SAVE_VERSION, &body).expect("the body loads");
    assert_eq!(
        state_hash(restored.world()).expect("the restored world hashes"),
        digest,
        "the save round trip preserves the digest"
    );
    let restored_profile = restored
        .world()
        .iter_entities()
        .find_map(|entity| entity.get::<SwarmProfile>().copied())
        .expect("the restored world carries the profile");
    assert_eq!(restored_profile, combat, "all thirteen fields travel");
    assert_eq!(
        restored.save_body().expect("the restored world saves"),
        body,
        "save -> load -> save is byte-identical"
    );
}

#[test]
fn swarm_variant_overrides_cover_combat_fields_and_stay_distinct() {
    let (mut world, base) = world_with_profile();
    let combat = SwarmProfileOverrides {
        splash: Some(60.0),
        damage_type: Some(2),
        armor: Some(1),
        leak_damage: Some(1.5),
        leak_x: Some(340.0),
        ..SwarmProfileOverrides::default()
    };
    let base_profile = *world
        .world()
        .get::<SwarmProfile>(base)
        .expect("the base profile is live");
    let variant = world
        .spawn_swarm_variant(base, &combat)
        .expect("the combat variant spawns");
    let resolved = *world
        .world()
        .get::<SwarmProfile>(variant)
        .expect("the variant carries a profile");
    assert_eq!(resolved, combat.apply(base_profile));
    assert_eq!(resolved.splash, 60.0);
    assert_eq!(resolved.damage_type, 2);
    assert_eq!(resolved.armor, 1);
    assert_eq!(resolved.leak_damage, 1.5);
    assert_eq!(resolved.leak_x, 340.0);
    assert_eq!(
        world.spawn_swarm_variant(base, &combat),
        Ok(variant),
        "the same resolved combat fields answer the same variant"
    );

    let mut count = world.entity_count();
    for (label, changed) in [
        (
            "splash",
            SwarmProfileOverrides {
                splash: Some(61.0),
                ..combat
            },
        ),
        (
            "damage_type",
            SwarmProfileOverrides {
                damage_type: Some(3),
                ..combat
            },
        ),
        (
            "armor",
            SwarmProfileOverrides {
                armor: Some(2),
                ..combat
            },
        ),
        (
            "leak_damage",
            SwarmProfileOverrides {
                leak_damage: Some(1.6),
                ..combat
            },
        ),
        (
            "leak_x",
            SwarmProfileOverrides {
                leak_x: Some(341.0),
                ..combat
            },
        ),
    ] {
        let other = world
            .spawn_swarm_variant(base, &changed)
            .expect("a changed combat field spawns a new variant");
        assert_ne!(other, variant, "{label} takes part in variant identity");
        count += 1;
        assert_eq!(world.entity_count(), count, "{label}");
    }

    let before_count = world.entity_count();
    let before_hash = state_hash(world.world()).expect("the world hashes");
    for (label, overrides, needle) in [
        (
            "splash above the cap",
            SwarmProfileOverrides {
                splash: Some(129.0),
                ..SwarmProfileOverrides::default()
            },
            "SwarmProfile.splash",
        ),
        (
            "damage type above three",
            SwarmProfileOverrides {
                damage_type: Some(4),
                ..SwarmProfileOverrides::default()
            },
            "SwarmProfile.damage_type",
        ),
        (
            "armor above three",
            SwarmProfileOverrides {
                armor: Some(4),
                ..SwarmProfileOverrides::default()
            },
            "SwarmProfile.armor",
        ),
        (
            "non-finite leak damage",
            SwarmProfileOverrides {
                leak_damage: Some(f32::NAN),
                ..SwarmProfileOverrides::default()
            },
            "SwarmProfile.leak_damage",
        ),
        (
            "leak line out of range",
            SwarmProfileOverrides {
                leak_x: Some(-1_000_001.0),
                ..SwarmProfileOverrides::default()
            },
            "SwarmProfile.leak_x",
        ),
    ] {
        let error = world
            .spawn_swarm_variant(base, &overrides)
            .expect_err(label);
        assert!(error.contains(needle), "{label}: {error}");
        assert_eq!(world.entity_count(), before_count, "{label}");
        assert_eq!(
            state_hash(world.world()).expect("the world still hashes"),
            before_hash,
            "{label}"
        );
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn fnv1a64(bytes: &[u8]) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for &byte in bytes {
        hash ^= u64::from(byte);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn default_profiles_keep_the_pre_combat_digest_and_save_bytes() {
    // One node with the eight first-version fields at their default values.
    const SCENE: &str = r#"{
      "format": "colina", "version": 1, "kind": "scene", "next_local_id": 2,
      "nodes": [
        {"id": 1, "parent": null, "order": 0, "name": "Unit",
         "components": {"Transform": {"translation": [0, 0]},
           "SwarmProfile": {"speed": 60, "health": 10, "damage": 1, "reach": 16,
             "attack_ticks": 10, "radius": 8, "separation": 16, "sight": 256}}}
      ]
    }"#;
    let rows = [
        (
            "direct untracked",
            12u32,
            false,
            "45d46aa90dbf98a8a4394d4934de3342",
            2112usize,
            "41ceecf8c2fe5987",
        ),
        (
            "direct tracked",
            12,
            true,
            "d88dfd5272bd1fd1b71d6ccaaa614ce9",
            2135,
            "3ccc71fc6219aa59",
        ),
        (
            "coarse untracked",
            150,
            false,
            "91883621be5e97a41bb13347780af7dc",
            24643,
            "29288c21cf56a00d",
        ),
        (
            "coarse tracked",
            150,
            true,
            "5d967358b1990d328259c0cce2898ac6",
            24666,
            "fe63ceba523e0dd6",
        ),
    ];
    for (label, n, tracked, digest_hex, length, fnv_hex) in rows {
        let mut world = EngineWorld::with_seed(DET_SEED);
        world
            .spawn_scene_file(SCENE, AssetGuid::nil(), &PrefabLibrary::new())
            .expect("the probe scene loads");
        let unit = resolve_handle(world.world(), EntityHandle::Local(1))
            .expect("the profile node is live");
        if tracked {
            world.track_swarm_profile(unit).expect("the profile tracks");
        }
        world
            .spawn_swarm(unit, 0, n, 400.0, 360.0, None, None)
            .expect("team 0 spawns");
        world
            .spawn_swarm(unit, 1, n, 760.0, 360.0, None, None)
            .expect("team 1 spawns");
        for _ in 0..60 {
            world.tick(1.0 / 60.0);
        }
        let digest = state_hash(world.world()).expect("the probe world hashes");
        let body = world.save_body().expect("the probe world saves");
        assert_eq!(digest.to_hex(), digest_hex, "{label}: digest");
        assert_eq!(body.len(), length, "{label}: save length");
        assert_eq!(
            format!("{:016x}", fnv1a64(&body)),
            fnv_hex,
            "{label}: save FNV-1a"
        );
    }
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn statusless_worlds_keep_the_pre_status_digest_and_save_bytes() {
    const SCENE: &str = r#"{
      "format": "colina", "version": 1, "kind": "scene", "next_local_id": 2,
      "nodes": [
        {"id": 1, "parent": null, "order": 0, "name": "Unit",
         "components": {"Transform": {"translation": [0, 0]},
           "SwarmProfile": {"speed": 60, "health": 10, "damage": 1, "reach": 16,
             "attack_ticks": 10, "radius": 8, "separation": 16, "sight": 256}}}
      ]
    }"#;
    let rows = [
        (
            "forty untracked",
            40u32,
            120u32,
            false,
            "79cb363c42c7a7ef1b297929450f05a9",
            6648usize,
            "8b6882b21b13f522",
        ),
        (
            "forty tracked",
            40,
            120,
            true,
            "f7890f0e246d98f98a99aa787d541d69",
            6671,
            "f52b318b8a40289f",
        ),
        (
            "crowd untracked",
            300,
            30,
            false,
            "78b44e7544425caf307bb60309cfd796",
            49243,
            "afc724f3cd7d3ae9",
        ),
        (
            "crowd tracked",
            300,
            180,
            true,
            "e88ce0ed3c1598be4412d180e6beaa33",
            46240,
            "09c6e1e8793f1cde",
        ),
    ];
    for (label, n, ticks, tracked, digest_hex, length, fnv_hex) in rows {
        let mut world = EngineWorld::with_seed(DET_SEED);
        world
            .spawn_scene_file(SCENE, AssetGuid::nil(), &PrefabLibrary::new())
            .expect("the probe scene loads");
        let unit = resolve_handle(world.world(), EntityHandle::Local(1))
            .expect("the profile node is live");
        if tracked {
            world.track_swarm_profile(unit).expect("the profile tracks");
        }
        world
            .spawn_swarm(unit, 0, n, 400.0, 360.0, None, None)
            .expect("team 0 spawns");
        world
            .spawn_swarm(unit, 1, n, 760.0, 360.0, None, None)
            .expect("team 1 spawns");
        for _ in 0..ticks {
            world.tick(1.0 / 60.0);
        }
        let digest = state_hash(world.world()).expect("the probe world hashes");
        let body = world.save_body().expect("the probe world saves");
        assert_eq!(digest.to_hex(), digest_hex, "{label}: digest");
        assert_eq!(body.len(), length, "{label}: save length");
        assert_eq!(
            format!("{:016x}", fnv1a64(&body)),
            fnv_hex,
            "{label}: save FNV-1a"
        );
    }
}

fn test_tick(world: &mut EngineWorld, ticks: u32) {
    for _ in 0..ticks {
        world.tick(1.0 / 60.0);
    }
}

fn test_slot(state: u8, expires: u32) -> SwarmStatusSlot {
    SwarmStatusSlot { state, expires }
}

fn test_status(world: &EngineWorld, entity: Entity) -> Option<SwarmStatus> {
    world.world().get::<SwarmStatus>(entity).copied()
}

fn spawn_test_member(
    world: &mut EngineWorld,
    serial: u64,
    team: u8,
    profile: u64,
    x: f32,
    y: f32,
    hp: f32,
) -> Entity {
    let mut allocator = world.world_mut().resource_mut::<OrderSerialAllocator>();
    if allocator.next_value() <= serial {
        *allocator = OrderSerialAllocator::with_next(serial + 1);
    }
    let local = LocalTransform::from_translation(Vec2::new(x, y));
    world
        .world_mut()
        .spawn((
            local,
            GlobalTransform::from_local(local),
            OrderSerial(serial),
            Team(team),
            Velocity(Vec2::ZERO),
            SwarmMember {
                profile,
                hp,
                cooldown: 0,
            },
        ))
        .id()
}

#[test]
fn swarm_status_component_is_twenty_four_bytes() {
    assert_eq!(std::mem::size_of::<SwarmStatus>(), 24);
}

#[test]
fn swarm_filter_selects_circles_union_cap_and_lineage() {
    let (mut world, base) = world_with_profile();
    let base_serial = world
        .world()
        .get::<OrderSerial>(base)
        .expect("the base is keyed")
        .0;
    world
        .world_mut()
        .spawn((OrderSerial(20), SwarmVariant { base: base_serial }));
    world
        .world_mut()
        .spawn((OrderSerial(21), SwarmVariant { base: 20 }));
    {
        let mut allocator = world.world_mut().resource_mut::<OrderSerialAllocator>();
        *allocator = OrderSerialAllocator::with_next(22);
    }
    let a = spawn_test_member(&mut world, 10, 0, base_serial, 0.0, 0.0, 10.0);
    let b = spawn_test_member(&mut world, 11, 0, 20, 10.0, 0.0, 10.0);
    let c = spawn_test_member(&mut world, 12, 0, 21, 100.0, 0.0, 10.0);
    let _dead = spawn_test_member(&mut world, 13, 0, base_serial, 0.0, 0.0, 0.0);
    let _other_team = spawn_test_member(&mut world, 14, 1, base_serial, 0.0, 0.0, 10.0);
    let _bad_position = spawn_test_member(&mut world, 15, 0, base_serial, f32::NAN, 0.0, 10.0);
    world
        .define_swarm_status(1, SwarmStatusValues::default())
        .expect("slot 1 defines");

    let one_circle = SwarmFilter {
        team: 0,
        circles: vec![(0.0, 0.0, 5.0)],
        ..SwarmFilter::default()
    };
    assert_eq!(world.apply_swarm_status(&one_circle, 1, 10), Ok(1));
    assert!(test_status(&world, a).is_some());
    assert!(test_status(&world, b).is_none());
    assert!(test_status(&world, c).is_none());
    assert_eq!(world.clear_swarm_status(&one_circle, None), Ok(1));
    assert!(test_status(&world, a).is_none());

    let union = SwarmFilter {
        team: 0,
        circles: vec![(0.0, 0.0, 15.0), (100.0, 0.0, 5.0)],
        ..SwarmFilter::default()
    };
    assert_eq!(world.apply_swarm_status(&union, 1, 10), Ok(3));
    for entity in [a, b, c] {
        assert!(test_status(&world, entity).is_some());
    }
    let all_team0 = SwarmFilter {
        team: 0,
        ..SwarmFilter::default()
    };
    assert_eq!(world.clear_swarm_status(&all_team0, None), Ok(3));

    let capped = SwarmFilter {
        cap: Some(2),
        ..union.clone()
    };
    assert_eq!(world.apply_swarm_status(&capped, 1, 10), Ok(2));
    assert!(test_status(&world, a).is_some());
    assert!(test_status(&world, b).is_some());
    assert!(test_status(&world, c).is_none());
    assert_eq!(world.clear_swarm_status(&all_team0, None), Ok(2));

    let lineage_on = SwarmFilter {
        team: 0,
        profile: Some(base_serial),
        lineage: true,
        ..SwarmFilter::default()
    };
    assert_eq!(world.apply_swarm_status(&lineage_on, 1, 10), Ok(3));
    assert_eq!(world.clear_swarm_status(&lineage_on, None), Ok(3));
    let lineage_off = SwarmFilter {
        lineage: false,
        ..lineage_on
    };
    assert_eq!(world.apply_swarm_status(&lineage_off, 1, 10), Ok(1));
    assert!(test_status(&world, a).is_some());
    assert!(test_status(&world, b).is_none());
    assert!(test_status(&world, c).is_none());
    let from_variant = SwarmFilter {
        team: 0,
        profile: Some(20),
        ..SwarmFilter::default()
    };
    assert_eq!(world.apply_swarm_status(&from_variant, 1, 10), Ok(2));
    assert!(test_status(&world, b).is_some());
    assert!(test_status(&world, c).is_some());
}

#[test]
fn swarm_status_apply_refresh_evicts_earliest_and_clear_compacts() {
    let (mut world, base) = world_with_profile();
    let base_serial = world
        .world()
        .get::<OrderSerial>(base)
        .expect("the base is keyed")
        .0;
    let member = spawn_test_member(&mut world, 10, 0, base_serial, 0.0, 0.0, 10.0);
    for slot in 1..=4 {
        world
            .define_swarm_status(slot, SwarmStatusValues::default())
            .expect("the slot defines");
    }
    let filter = SwarmFilter {
        team: 0,
        ..SwarmFilter::default()
    };
    let slots = |world: &EngineWorld| test_status(world, member).map(|status| status.slots);
    let empty = SwarmStatusSlot::EMPTY;

    assert_eq!(world.apply_swarm_status(&filter, 1, 100), Ok(1));
    assert_eq!(slots(&world), Some([test_slot(1, 100), empty, empty]));
    assert_eq!(world.apply_swarm_status(&filter, 2, 200), Ok(1));
    assert_eq!(
        slots(&world),
        Some([test_slot(1, 100), test_slot(2, 200), empty])
    );
    assert_eq!(world.apply_swarm_status(&filter, 3, 300), Ok(1));
    assert_eq!(
        slots(&world),
        Some([test_slot(1, 100), test_slot(2, 200), test_slot(3, 300)])
    );
    assert_eq!(world.apply_swarm_status(&filter, 1, 400), Ok(1));
    assert_eq!(
        slots(&world),
        Some([test_slot(2, 200), test_slot(3, 300), test_slot(1, 400)]),
        "refreshing moves the slot to the newest position"
    );
    assert_eq!(world.apply_swarm_status(&filter, 4, 150), Ok(1));
    assert_eq!(
        slots(&world),
        Some([test_slot(3, 300), test_slot(1, 400), test_slot(4, 150)]),
        "a fourth status evicts the smallest expires before adding itself"
    );
    assert_eq!(world.clear_swarm_status(&filter, None), Ok(1));
    assert_eq!(
        slots(&world),
        None,
        "clearing the last slot removes the component"
    );

    assert_eq!(world.apply_swarm_status(&filter, 1, 100), Ok(1));
    assert_eq!(world.apply_swarm_status(&filter, 2, 100), Ok(1));
    assert_eq!(world.apply_swarm_status(&filter, 3, 300), Ok(1));
    assert_eq!(world.apply_swarm_status(&filter, 4, 500), Ok(1));
    assert_eq!(
        slots(&world),
        Some([test_slot(2, 100), test_slot(3, 300), test_slot(4, 500)]),
        "an expires tie evicts the earliest slot position"
    );
    assert_eq!(world.clear_swarm_status(&filter, Some(4)), Ok(1));
    assert_eq!(
        slots(&world),
        Some([test_slot(2, 100), test_slot(3, 300), empty])
    );
    assert_eq!(world.clear_swarm_status(&filter, Some(4)), Ok(0));
    assert_eq!(world.clear_swarm_status(&filter, Some(2)), Ok(1));
    assert_eq!(slots(&world), Some([test_slot(3, 300), empty, empty]));
    assert_eq!(world.clear_swarm_status(&filter, Some(9)), Ok(0));
    assert_eq!(world.clear_swarm_status(&filter, None), Ok(1));
    assert_eq!(world.clear_swarm_status(&filter, None), Ok(0));
    assert_eq!(slots(&world), None);
}

#[test]
fn swarm_status_saves_round_trips_layers_and_expires_after_load() {
    let (mut world, profile) = world_with_profile();
    world
        .define_swarm_status(
            1,
            SwarmStatusValues {
                speed: 2.0,
                damage: 1.5,
                attack_rate: 2.0,
                reach: 1.5,
                armor: 2,
            },
        )
        .expect("slot 1 defines");
    world
        .define_swarm_status(
            2,
            SwarmStatusValues {
                speed: 1.5,
                damage: 1.25,
                attack_rate: 0.5,
                reach: 1.0,
                armor: -1,
            },
        )
        .expect("slot 2 defines");
    assert_eq!(
        world.spawn_swarm(profile, 0, 2, 0.0, 0.0, None, None),
        Ok(2)
    );
    let filter = SwarmFilter {
        team: 0,
        ..SwarmFilter::default()
    };
    assert_eq!(world.apply_swarm_status(&filter, 1, 24), Ok(2));
    assert_eq!(world.apply_swarm_status(&filter, 2, 6), Ok(2));
    let digest = state_hash(world.world()).expect("the source hashes");
    let body = world.save_body().expect("the source saves");
    let mut restored =
        EngineWorld::load_body(WORLD_SAVE_VERSION, &body).expect("the status body loads");
    assert_eq!(
        state_hash(restored.world()).expect("the restored world hashes"),
        digest,
        "the save round trip preserves the status digest"
    );
    assert_eq!(
        restored.save_body().expect("the restored world saves"),
        body,
        "save -> load -> save is byte-identical"
    );
    let restored_members = members(&restored);
    assert_eq!(restored_members.len(), 2);
    for &(_, entity) in &restored_members {
        let status = test_status(&restored, entity).expect("both status layers travel");
        assert_eq!(
            status.slots,
            [test_slot(1, 24), test_slot(2, 6), SwarmStatusSlot::EMPTY]
        );
    }
    test_tick(&mut restored, 12);
    for &(_, entity) in &restored_members {
        let status = test_status(&restored, entity).expect("the longer layer stays");
        assert_eq!(
            status.slots,
            [
                test_slot(1, 24),
                SwarmStatusSlot::EMPTY,
                SwarmStatusSlot::EMPTY
            ],
            "the shorter layer expires in its own phase after load"
        );
    }
    test_tick(&mut restored, 18);
    for &(_, entity) in &restored_members {
        assert!(
            test_status(&restored, entity).is_none(),
            "the last layer removes the component"
        );
    }
}

#[test]
fn empty_status_component_is_never_hashed_or_saved() {
    let (mut world, profile) = world_with_profile();
    assert_eq!(
        world.spawn_swarm(profile, 0, 1, 10.0, 10.0, None, None),
        Ok(1)
    );
    let (_, entity) = members(&world)[0];
    let digest = state_hash(world.world()).expect("the world hashes");
    let body = world.save_body().expect("the world saves");
    world
        .world_mut()
        .entity_mut(entity)
        .insert(SwarmStatus::EMPTY);
    assert_eq!(
        state_hash(world.world()).expect("the marked world hashes"),
        digest,
        "an all-empty component writes no digest block"
    );
    assert_eq!(
        world.save_body().expect("the marked world saves"),
        body,
        "an all-empty component writes no save record"
    );
    assert_eq!(
        world.world().get::<SwarmStatus>(entity),
        Some(&SwarmStatus::EMPTY),
        "the manual component stays in the world"
    );
}

#[test]
fn swarm_status_primitives_reject_bad_arguments_without_changing_the_world() {
    let (mut world, base) = world_with_profile();
    let base_serial = world
        .world()
        .get::<OrderSerial>(base)
        .expect("the base is keyed")
        .0;
    let member = spawn_test_member(&mut world, 10, 0, base_serial, 0.0, 0.0, 10.0);
    let before = state_hash(world.world()).expect("the world hashes");
    let values = SwarmStatusValues {
        speed: 2.0,
        damage: 2.0,
        attack_rate: 2.0,
        reach: 2.0,
        armor: 1,
    };
    assert!(world.define_swarm_status(0, values).is_err());
    for bad in [
        SwarmStatusValues {
            speed: 0.0,
            ..values
        },
        SwarmStatusValues {
            speed: f32::NAN,
            ..values
        },
        SwarmStatusValues {
            damage: -1.0,
            ..values
        },
        SwarmStatusValues {
            attack_rate: f32::INFINITY,
            ..values
        },
        SwarmStatusValues {
            reach: 0.0,
            ..values
        },
        SwarmStatusValues {
            armor: -2,
            ..values
        },
        SwarmStatusValues { armor: 4, ..values },
    ] {
        assert!(world.define_swarm_status(1, bad).is_err(), "{bad:?}");
    }
    assert_eq!(
        world
            .world()
            .get_resource::<SwarmStatusDefs>()
            .and_then(|defs| defs.get(1)),
        None,
        "a refused definition leaves the table untouched"
    );
    world
        .define_swarm_status(1, values)
        .expect("slot 1 defines");
    assert!(world
        .define_swarm_status(1, SwarmStatusValues { armor: 4, ..values })
        .is_err());
    assert_eq!(
        world
            .world()
            .get_resource::<SwarmStatusDefs>()
            .and_then(|defs| defs.get(1)),
        Some(values),
        "a refused redefinition keeps the old values"
    );

    let filter = SwarmFilter {
        team: 0,
        ..SwarmFilter::default()
    };
    assert!(world.apply_swarm_status(&filter, 2, 10).is_err());
    assert!(world.apply_swarm_status(&filter, 1, 0).is_err());
    let mut many_circles = vec![(0.0, 0.0, 1.0); MAX_SWARM_CIRCLES];
    many_circles.push((0.0, 0.0, 1.0));
    for bad in [
        SwarmFilter {
            team: 2,
            ..SwarmFilter::default()
        },
        SwarmFilter {
            cap: Some(0),
            ..SwarmFilter::default()
        },
        SwarmFilter {
            circles: vec![(0.0, 0.0, 0.0)],
            ..SwarmFilter::default()
        },
        SwarmFilter {
            circles: vec![(0.0, 0.0, 1_000_001.0)],
            ..SwarmFilter::default()
        },
        SwarmFilter {
            circles: vec![(f32::NAN, 0.0, 1.0)],
            ..SwarmFilter::default()
        },
        SwarmFilter {
            circles: vec![(0.0, f32::INFINITY, 1.0)],
            ..SwarmFilter::default()
        },
        SwarmFilter {
            circles: many_circles,
            ..SwarmFilter::default()
        },
    ] {
        assert!(world.apply_swarm_status(&bad, 1, 10).is_err());
        assert!(world.clear_swarm_status(&bad, None).is_err());
    }
    assert!(world.clear_swarm_status(&filter, Some(0)).is_err());
    assert_eq!(world.clear_swarm_status(&filter, Some(9)), Ok(0));
    assert_eq!(world.clear_swarm_status(&filter, None), Ok(0));
    assert_eq!(
        world.world().get::<SwarmStatus>(member),
        None,
        "refused calls never attach a status"
    );
    assert_eq!(
        state_hash(world.world()).expect("the world still hashes"),
        before,
        "refused calls leave the world unchanged"
    );
    assert_eq!(world.apply_swarm_status(&filter, 1, 10), Ok(1));
    assert!(test_status(&world, member).is_some());
}
