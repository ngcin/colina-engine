//! Frame animation through the public engine surface: what the `animate`
//! system writes each tick, what stays still, and the two places an `Animator`
//! must travel — the play snapshot and a save.

use std::collections::BTreeSet;

use bevy_ecs::prelude::*;

use colina_engine::component::ComponentRegistry;
use colina_engine::pick::resolve_handle;
use colina_engine::scene::PrefabLibrary;
use colina_engine::{
    state_hash, AnimSetDef, AnimSetTable, Animator, AssetGuid, ClipDef, ClipTable, EngineWorld,
    EntityHandle, LoopMode, OrderSerial, ScriptApi, SpriteTexture, StateDigest, WORLD_SAVE_VERSION,
};

const SHEET: u128 = 0x000A_11CE;
const WALK: u128 = 0x0C11;
const HIT: u128 = 0x0C12;
const SET: u128 = 0x0A11;

fn guid(value: u128) -> AssetGuid {
    AssetGuid::from_u128(value)
}

/// A six-frame loop at 8 fps and a four-frame `once` clip at 60 fps, both on
/// one sheet: what a host installs after it loaded two `.clip` files.
fn table() -> ClipTable {
    let mut table = ClipTable::new();
    table.insert(
        guid(WALK),
        "anims/walk.clip",
        ClipDef {
            sheet: guid(SHEET),
            frames: (0..6).collect(),
            fps: 8,
            r#loop: LoopMode::Loop,
        },
    );
    table.insert(
        guid(HIT),
        "anims/hit.clip",
        ClipDef {
            sheet: guid(SHEET),
            frames: vec![6, 7, 8, 9],
            fps: 60,
            r#loop: LoopMode::Once,
        },
    );
    table
}

fn walker(world: &mut EngineWorld, animator: Animator, texture: SpriteTexture) -> Entity {
    let entity = world.spawn_monster(0.0, 0.0);
    world
        .world_mut()
        .entity_mut(entity)
        .insert((animator, texture));
    entity
}

fn state(world: &EngineWorld, entity: Entity) -> (Animator, Option<SpriteTexture>) {
    let entity = world
        .world()
        .get_entity(entity)
        .expect("the entity is alive");
    (
        *entity
            .get::<Animator>()
            .expect("the entity has an animator"),
        entity.get::<SpriteTexture>().copied(),
    )
}

fn texture_of(world: &EngineWorld, entity: Entity) -> SpriteTexture {
    state(world, entity)
        .1
        .expect("the entity has a sprite texture")
}

fn regions(world: &mut EngineWorld, entity: Entity, ticks: usize) -> Vec<u32> {
    (0..ticks)
        .map(|_| {
            world.tick(1.0 / 60.0);
            texture_of(world, entity).region
        })
        .collect()
}

fn digest(world: &EngineWorld) -> StateDigest {
    state_hash(world.world()).expect("the world hashes")
}

/// The entity carrying `serial`: the one handle a snapshot and a save keep.
fn by_serial(world: &EngineWorld, serial: OrderSerial) -> Entity {
    world
        .world()
        .iter_entities()
        .find(|entity| entity.get::<OrderSerial>() == Some(&serial))
        .expect("the keyed entity survives")
        .id()
}

fn ticks(world: &mut EngineWorld, count: usize) {
    for _ in 0..count {
        world.tick(1.0 / 60.0);
    }
}

#[test]
fn animate_walks_the_clip_and_writes_each_frame_into_the_texture() {
    let mut world = EngineWorld::new();
    world.world_mut().insert_resource(table());
    let entity = walker(
        &mut world,
        Animator::start(guid(WALK)),
        SpriteTexture {
            guid: guid(0xBEEF),
            region: 9,
        },
    );
    assert_eq!(
        regions(&mut world, entity, 45),
        [
            0, 0, 0, 0, 0, 0, 0, // ticks 1-7
            1, 1, 1, 1, 1, 1, 1, // ticks 8-14
            2, 2, 2, 2, 2, 2, 2, 2, // ticks 15-22
            3, 3, 3, 3, 3, 3, 3, // ticks 23-29
            4, 4, 4, 4, 4, 4, 4, 4, // ticks 30-37
            5, 5, 5, 5, 5, 5, 5, // ticks 38-44
            0, // tick 45: the lap starts over
        ],
        "8 fps at 60 ticks a second walks six frames in 45 ticks"
    );
    let texture = texture_of(&world, entity);
    assert_eq!(
        (texture.guid, texture.region),
        (guid(SHEET), 0),
        "the clip's sheet replaces whatever the sprite showed"
    );
    assert_eq!(state(&world, entity).0.phase, 45 * 100);
}

#[test]
fn a_nil_an_unloaded_or_a_paused_clip_leaves_the_animator_where_it_is() {
    let mut world = EngineWorld::new();
    world.world_mut().insert_resource(table());
    let shown = SpriteTexture {
        guid: guid(0xBEEF),
        region: 4,
    };
    let nil = walker(&mut world, Animator::default(), shown);
    let mut paused = Animator::start(guid(WALK));
    paused.playing = false;
    let paused_entity = walker(&mut world, paused, shown);
    let orphan = walker(&mut world, Animator::start(guid(0xDEAD)), shown);
    ticks(&mut world, 20);
    for entity in [nil, orphan] {
        let (animator, texture) = state(&world, entity);
        assert_eq!(animator.phase, 0, "nothing drives the phase");
        assert_eq!(texture, Some(shown), "the sprite keeps its binding");
    }
    let (animator, texture) = state(&world, paused_entity);
    assert_eq!(animator.phase, 0, "a paused animator does not move");
    assert_eq!(
        texture.map(|texture| texture.region),
        Some(0),
        "and still shows the frame it stands on"
    );

    // The host loads the missing clip: it starts from where the animator stood.
    let mut loaded = table();
    loaded.insert(
        guid(0xDEAD),
        "anims/late.clip",
        ClipDef {
            sheet: guid(SHEET),
            frames: vec![2, 3],
            fps: 60,
            r#loop: LoopMode::Loop,
        },
    );
    world.world_mut().insert_resource(loaded);
    assert_eq!(regions(&mut world, orphan, 3), [3, 2, 3]);
    assert_eq!(
        state(&world, nil).0.phase,
        0,
        "the nil clip still plays nothing"
    );
    assert_eq!(state(&world, paused_entity).0.phase, 0);

    // Taking the clip away again freezes it on the frame it shows.
    let frozen = texture_of(&world, orphan);
    world.world_mut().insert_resource(table());
    ticks(&mut world, 5);
    assert_eq!(
        state(&world, orphan),
        (
            Animator {
                phase: 300,
                ..Animator::start(guid(0xDEAD))
            },
            Some(frozen)
        )
    );
}

#[test]
fn an_animator_without_a_sprite_still_advances_and_once_stops_at_its_last_frame() {
    let mut world = EngineWorld::new();
    world.world_mut().insert_resource(table());
    let bare = world.spawn_monster(40.0, 0.0);
    world
        .world_mut()
        .entity_mut(bare)
        .insert(Animator::start(guid(WALK)));
    let hitter = walker(
        &mut world,
        Animator::start(guid(HIT)),
        SpriteTexture::default(),
    );
    assert_eq!(
        regions(&mut world, hitter, 6),
        [7, 8, 9, 9, 9, 9],
        "60 fps is one frame a tick; an `once` clip holds its last frame"
    );
    assert_eq!(
        state(&world, hitter).0.phase,
        400,
        "and its phase stops there"
    );
    assert_eq!(state(&world, bare).0.phase, 600);
    assert!(
        world
            .world()
            .get_entity(bare)
            .expect("alive")
            .get::<SpriteTexture>()
            .is_none(),
        "a sprite-less entity is not given a texture"
    );
}

#[test]
fn every_animator_field_moves_the_digest_and_the_snapshot_carries_the_component() {
    let mut world = EngineWorld::new();
    let mut table = table();
    table.insert(
        guid(0xDEAD),
        "anims/late.clip",
        ClipDef {
            sheet: guid(SHEET),
            frames: vec![1],
            fps: 8,
            r#loop: LoopMode::Loop,
        },
    );
    world.world_mut().insert_resource(table.clone());
    let entity = walker(
        &mut world,
        Animator::start(guid(WALK)),
        SpriteTexture::default(),
    );
    ticks(&mut world, 9);
    let original = state(&world, entity).0;
    let edits: [fn(&mut Animator); 5] = [
        |animator| animator.clip = guid(0xDEAD),
        |animator| animator.set = guid(SET),
        |animator| animator.speed = 50,
        |animator| animator.playing = false,
        |animator| animator.phase += 1,
    ];
    let mut digests = BTreeSet::from([digest(&world).0]);
    for edit in edits {
        {
            let mut row = world.world_mut().entity_mut(entity);
            edit(&mut row.get_mut::<Animator>().expect("the animator is there"));
        }
        digests.insert(digest(&world).0);
        let mut row = world.world_mut().entity_mut(entity);
        *row.get_mut::<Animator>().expect("the animator is there") = original;
    }
    assert_eq!(digests.len(), 6, "each field moves the digest on its own");

    // The clip table is host-owned: a copy starts without one, and its
    // animators only move once the host puts it back.
    let serial = *world
        .world()
        .get_entity(entity)
        .expect("alive")
        .get::<OrderSerial>()
        .expect("keyed");
    let mut copy = world.snapshot_world().expect("the world snapshots");
    assert_eq!(digest(&copy), digest(&world));
    assert!(
        copy.world().resource::<ClipTable>().is_empty(),
        "the table does not travel with a snapshot"
    );
    let copied = by_serial(&copy, serial);
    ticks(&mut copy, 5);
    assert_eq!(
        state(&copy, copied).0.phase,
        original.phase,
        "without its clips a copy does not animate"
    );
    copy.world_mut().insert_resource(table.clone());
    ticks(&mut copy, 2);
    assert_eq!(
        state(&copy, copied).0.phase,
        original.phase + 200,
        "and walks again once the host puts them back"
    );

    // A copy that gets the table before its first tick steps exactly like
    // the source.
    let mut twin = world.snapshot_world().expect("the world snapshots");
    twin.world_mut().insert_resource(table);
    ticks(&mut world, 30);
    ticks(&mut twin, 30);
    assert_eq!(
        digest(&twin),
        digest(&world),
        "with the table back, the copy steps like the source"
    );
}

#[test]
fn a_saved_world_carries_its_animators_and_resumes_them() {
    let mut world = EngineWorld::with_seed(7);
    let mut table = table();
    table.insert(
        guid(0xDEAD),
        "anims/late.clip",
        ClipDef {
            sheet: guid(SHEET),
            frames: vec![5, 4],
            fps: 8,
            r#loop: LoopMode::PingPong,
        },
    );
    world.world_mut().insert_resource(table.clone());
    let walker_entity = walker(
        &mut world,
        Animator::start(guid(WALK)),
        SpriteTexture::default(),
    );
    let mut paused = Animator::start(guid(0xDEAD));
    paused.speed = 250;
    paused.playing = false;
    walker(&mut world, paused, SpriteTexture::default());
    let serial = *world
        .world()
        .get_entity(walker_entity)
        .expect("alive")
        .get::<OrderSerial>()
        .expect("keyed");
    ticks(&mut world, 9);

    let body = world.save_body().expect("the world saves");
    let mut restored = EngineWorld::load_body(WORLD_SAVE_VERSION, &body).expect("v2 loads");
    assert_eq!(digest(&restored), digest(&world), "the digest verifies");
    assert_eq!(
        restored.save_body().expect("the restored world saves"),
        body,
        "save -> load -> save is byte-identical"
    );
    let restored_walker = by_serial(&restored, serial);
    assert_eq!(
        state(&restored, restored_walker).0,
        state(&world, walker_entity).0
    );
    assert!(
        restored.world().resource::<ClipTable>().is_empty(),
        "the table is not saved state"
    );
    restored.world_mut().insert_resource(table);
    ticks(&mut world, 20);
    ticks(&mut restored, 20);
    assert_eq!(digest(&restored), digest(&world));
    assert_eq!(
        texture_of(&restored, restored_walker),
        texture_of(&world, walker_entity)
    );
}

/// A role's set as a host installs it: `idle` names a clip the clip table
/// does not hold, `walk` and `hit` name loaded ones.
fn sets() -> AnimSetTable {
    let mut sets = AnimSetTable::new();
    sets.insert(
        guid(SET),
        "anims/hero.ani",
        AnimSetDef {
            segments: vec![
                ("idle".to_owned(), guid(0xDEAD)),
                ("walk".to_owned(), guid(WALK)),
                ("hit".to_owned(), guid(HIT)),
            ],
        },
    );
    sets
}

#[test]
fn a_bound_set_resolves_segment_names_before_clip_paths() {
    let mut world = EngineWorld::new();
    world.world_mut().insert_resource(table());
    world.world_mut().insert_resource(sets());
    let hero = walker(
        &mut world,
        Animator {
            set: guid(SET),
            ..Animator::start(guid(WALK))
        },
        SpriteTexture::default(),
    );
    let loner = walker(
        &mut world,
        Animator::start(guid(WALK)),
        SpriteTexture::default(),
    );
    let (hero_id, loner_id) = (hero.to_bits() as i64, loner.to_bits() as i64);

    // A bound entity answers its segment names, and a clip path still works.
    assert!(
        world.api_anim_play(hero_id, "hit"),
        "a segment of the bound set plays"
    );
    assert_eq!(state(&world, hero).0.clip, guid(HIT));
    assert!(world.api_anim_play(hero_id, "walk"));
    assert_eq!(state(&world, hero).0.clip, guid(WALK));
    assert!(
        world.api_anim_play(hero_id, "anims/hit.clip"),
        "a path is resolved when no segment is named"
    );
    assert_eq!(state(&world, hero).0.clip, guid(HIT));

    // A segment whose clip is not loaded is refused whole — it does not fall
    // through to the path — and a name that is neither leaves the clip alone.
    assert!(
        !world.api_anim_play(hero_id, "idle"),
        "the segment names a clip the table does not hold"
    );
    assert!(!world.api_anim_play(hero_id, "run"));
    assert_eq!(state(&world, hero).0.clip, guid(HIT));

    // An entity without a set only knows paths.
    assert!(!world.api_anim_play(loner_id, "walk"));
    assert!(world.api_anim_play(loner_id, "anims/walk.clip"));

    // `bind` moves the binding and nothing else: the clip it plays stays.
    assert!(world.api_anim_bind(loner_id, "anims/hero.ani"));
    assert_eq!(state(&world, loner).0.set, guid(SET));
    assert_eq!(
        state(&world, loner).0.clip,
        guid(WALK),
        "the clip it plays is left as it was"
    );
    assert!(world.api_anim_play(loner_id, "hit"));
    assert!(!world.api_anim_bind(loner_id, "anims/none.ani"));
    assert!(!world.api_anim_bind(-1, "anims/hero.ani"));
    assert_eq!(
        state(&world, loner).0.set,
        guid(SET),
        "a refused bind changes nothing"
    );

    // An entity without an animator gets one from `bind`; it plays nothing
    // until a clip is asked for.
    let bare = world.spawn_monster(40.0, 0.0);
    let bare_id = bare.to_bits() as i64;
    assert_eq!(world.api_anim_frame(bare_id), -1);
    assert!(world.api_anim_bind(bare_id, "anims/hero.ani"));
    assert_eq!(
        state(&world, bare).0,
        Animator {
            set: guid(SET),
            ..Animator::default()
        }
    );
    assert_eq!(world.api_anim_frame(bare_id), -1);

    // The binding is simulation state: unbinding moves the digest, and a
    // world of animators without one hashes as it did before sets existed.
    let bound = digest(&world);
    world
        .world_mut()
        .entity_mut(loner)
        .get_mut::<Animator>()
        .expect("the animator")
        .set = AssetGuid::nil();
    assert_ne!(digest(&world), bound, "the binding is hashed");
}

const SCENE: &str = r#"{
  "format": "colina",
  "version": 1,
  "kind": "scene",
  "next_local_id": 5,
  "nodes": [
    {
      "id": 1,
      "parent": null,
      "order": 0,
      "name": "Hero",
      "components": {
        "Animator": {
          "clip": "00000000-0000-0000-0000-000000000c11",
          "playing": true,
          "set": "00000000-0000-0000-0000-000000000a11",
          "speed": 100
        },
        "SpriteSize": 64,
        "SpriteTexture": {
          "guid": "00000000-0000-0000-0000-0000000a11ce",
          "region": 0
        },
        "Team": 0,
        "Transform": {
          "translation": [
            640,
            360
          ]
        }
      }
    },
    {
      "id": 2,
      "parent": null,
      "order": 1,
      "name": "Ghost",
      "components": {
        "Animator": {
          "clip": "00000000-0000-0000-0000-000000000c11"
        },
        "SpriteSize": 16,
        "Transform": {
          "translation": [
            0,
            0
          ]
        }
      }
    },
    {
      "id": 3,
      "parent": null,
      "order": 2,
      "name": "Broken",
      "components": {
        "Animator": {
          "clip": "not-a-uuid",
          "speed": 9999
        },
        "SpriteSize": 16,
        "Transform": {
          "translation": [
            8,
            0
          ]
        }
      }
    },
    {
      "id": 4,
      "parent": null,
      "order": 3,
      "name": "BrokenSet",
      "components": {
        "Animator": {
          "clip": "00000000-0000-0000-0000-000000000c11",
          "set": 7
        },
        "SpriteSize": 16,
        "Transform": {
          "translation": [
            16,
            0
          ]
        }
      }
    }
  ]
}"#;

/// The live entity of a scene node, by its authoring id.
fn live(world: &EngineWorld, local_id: u32) -> Entity {
    resolve_handle(world.world(), EntityHandle::Local(local_id)).expect("the node is live")
}

fn component<T>(world: &EngineWorld, entity: Entity) -> T
where
    T: Component + Clone,
{
    world
        .world()
        .get_entity(entity)
        .expect("the entity is alive")
        .get::<T>()
        .cloned()
        .expect("the component is present")
}

#[test]
fn a_scene_animator_round_trips_and_gets_its_sprite_texture() {
    let mut world = EngineWorld::new();
    let report = world
        .spawn_scene_file(SCENE, AssetGuid::nil(), &PrefabLibrary::new())
        .expect("the scene loads");
    assert_eq!(
        report.warnings.len(),
        2,
        "the two malformed animators are reported: {:?}",
        report.warnings
    );
    let (hero, ghost, broken) = (live(&world, 1), live(&world, 2), live(&world, 3));
    let broken_set = live(&world, 4);
    assert_eq!(
        (
            component::<Animator>(&world, hero),
            component::<SpriteTexture>(&world, hero),
        ),
        (
            Animator {
                set: guid(SET),
                ..Animator::start(guid(WALK))
            },
            SpriteTexture {
                guid: guid(SHEET),
                region: 0
            }
        )
    );
    assert_eq!(
        component::<SpriteTexture>(&world, ghost),
        SpriteTexture::default(),
        "an animator without a texture gets the nil binding"
    );
    assert_eq!(
        component::<Animator>(&world, broken),
        Animator::default(),
        "a malformed animator degrades to its default"
    );
    assert_eq!(
        component::<Animator>(&world, broken_set),
        Animator::default(),
        "a set that is not a UUID takes the whole animator down with it"
    );
    // Nothing was edited and the authoring world does not tick: the file
    // exports exactly as it was written, the nil binding included.
    let registry = ComponentRegistry::with_builtins();
    let text = world
        .export_scene_text(&registry)
        .expect("the scene exports");
    assert_eq!(
        text,
        format!("{SCENE}\n"),
        "an untouched document exports byte for byte, plus the trailing newline"
    );

    // With clips loaded the scene's animators walk as soon as the world ticks.
    world.world_mut().insert_resource(table());
    let hero = live(&world, 1);
    assert_eq!(
        regions(&mut world, hero, 8)[7],
        1,
        "the hero walks once the clips are loaded"
    );
}
