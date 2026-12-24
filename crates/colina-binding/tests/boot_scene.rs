//! The built-in boot scene document composes the same start world as
//! `boot.js`'s `init()`. The two spellings of the layout (the document and the
//! script) must stay equal: this test pins, per sprite, the kind, position,
//! drawn size, team, health, velocity and child count.
//!
//! The document side is the boot preset's play session as a host builds it:
//! the built-in document assembled through the engine's document constructor,
//! then the boot script mounted without `init`. The pin covers the real
//! assembly and not a copy of it.

use colina_binding::{AppSim, BOOT_JS};
use colina_engine::components::Velocity;
use colina_engine::inspect::node_rows;
use colina_engine::layers::LAYER_MASK_ALL;
use colina_engine::pick::{resolve_handle, snapshot};
use colina_engine::scene::{PrefabLibrary, SceneFile};
use colina_engine::{EngineWorld, EntityHandle, BOOT_SCENE, DEFAULT_SEED};

/// One sprite's fingerprint. The document spells `boot.js`'s 24 x 24 / 14 x 14
/// prefab rectangles as `Transform.scale` over the 16 x 16 untextured default,
/// so the size comes from the drawn quad, not the base rectangle. Floats are
/// compared by bit pattern; an optional is `None` when the component is absent,
/// so a missing component is a difference and not a default.
#[derive(Debug, PartialEq)]
struct SpriteFingerprint {
    kind: &'static str,
    x: u32,
    y: u32,
    width: u32,
    height: u32,
    team: u8,
    hp: (u32, u32),
    velocity: Option<(u32, u32)>,
    children: usize,
}

/// Every sprite of the world, sorted, so two worlds compare as multisets.
fn sprites(world: &EngineWorld) -> Vec<SpriteFingerprint> {
    let mut sprites = Vec::new();
    for row in node_rows(world.world()) {
        if row.kind != "player" && row.kind != "monster" {
            continue;
        }
        let handle = EntityHandle::parse(&row.handle)
            .unwrap_or_else(|| panic!("node row names a malformed handle: {}", row.handle));
        let entity = resolve_handle(world.world(), handle)
            .unwrap_or_else(|| panic!("node row {} has no live entity", row.handle));
        let snap = snapshot(world.world(), entity).expect("a live node snapshots");
        let quad = snap.quad.expect("a sprite carries a drawn quad");
        sprites.push(SpriteFingerprint {
            kind: snap.kind,
            x: snap.x.to_bits(),
            y: snap.y.to_bits(),
            width: (2.0 * quad.half_x.length()).to_bits(),
            height: (2.0 * quad.half_y.length()).to_bits(),
            team: snap.team,
            hp: (snap.hp.to_bits(), snap.hp_max.to_bits()),
            velocity: world
                .world()
                .get::<Velocity>(entity)
                .map(|velocity| (velocity.0.x.to_bits(), velocity.0.y.to_bits())),
            children: snap.children,
        });
    }
    sprites.sort_by_key(|sprite| format!("{sprite:?}"));
    sprites
}

/// The world `boot.js` composes: `init()` spawns the units through the prefabs.
fn scripted_world() -> AppSim {
    AppSim::boot(BOOT_JS)
}

/// The world the built-in document composes: what Play runs on the boot
/// preset, whose authoring world is the document with no script context.
fn documented_world() -> AppSim {
    let document = SceneFile::from_json_str(BOOT_SCENE).expect("the built-in boot scene parses");
    let (world, _report) = EngineWorld::from_scene_document(
        document,
        DEFAULT_SEED,
        LAYER_MASK_ALL,
        &PrefabLibrary::new(),
    )
    .expect("the built-in boot scene loads");
    AppSim::resume(world, BOOT_JS)
}

#[test]
fn boot_document_matches_the_script_world() {
    let scripted = scripted_world();
    let documented = documented_world();
    let expected = sprites(&scripted.engine.borrow());
    assert_eq!(expected.len(), 61, "one player and sixty monsters");
    // An optional that reads `None` on both sides would compare equal: pin
    // that the prefab really carries the component on the reference side.
    assert!(
        expected.iter().all(|sprite| sprite.velocity.is_some()),
        "every prefab unit carries a Velocity, so the pin compares one"
    );
    assert_eq!(
        sprites(&documented.engine.borrow()),
        expected,
        "the boot document must place the same sprites as boot.js init()"
    );
}
