//! Demo acceptance: nested prefabs + scene tree + save/reload, machine-checked.
//!
//! Fixture (fixed GUIDs, no file IO):
//! - `barrel.prefab`: one root `Barrel` (Transform scale 0.5 / Team / z=2);
//! - `turret.prefab`: root `Turret` (Transform scale 1.5 / Team / z=0) whose
//!   child `BarrelMount` instances `barrel` and overrides `Transform.scale`
//!   to 0.625;
//! - `scene.scene`: `Arena` with children `Tank` (instances `turret`, rotates
//!   the mount by PI/2) and `Turret2` (instances `turret` and overrides the
//!   mount scale back to 0.5 with a scene-level override).
//!
//! The resolved scene is a 5-node DFS tree; this test pins provenance, leaf
//! transforms, sprite scales, render order and the SoA render permutation.

use bevy_ecs::prelude::Entity;
use glam::Vec2;
use serde_json::{json, Map, Value};

use colina_engine::identity::AssetGuid;
use colina_engine::ordering::RenderOrder;
use colina_engine::scene::{
    PrefabLibrary, PrefabRef, PropertyOverride, ResolvedScene, SceneFile, SceneKind, SceneTree,
    SceneWarning, TreeNode,
};
use colina_engine::transform::{global_of, LocalTransform};
use colina_engine::EngineWorld;

const BARREL_GUID: &str = "018f0000-0000-7000-8000-0000000000b1";
const TURRET_GUID: &str = "018f0000-0000-7000-8000-0000000000b2";
const SCENE_GUID: &str = "018f0000-0000-7000-8000-0000000000b3";

fn guid(text: &str) -> AssetGuid {
    AssetGuid::parse(text).expect("fixed guid literal parses")
}

/// An instance transform: translation and rotation only, so a prefab root's
/// `scale` (an array, replaced wholesale on merge) survives instancing.
fn transform_value(x: f32, y: f32, rotation: f32) -> Value {
    json!({
        "translation": [x, y],
        "rotation": rotation,
    })
}

fn transform_scaled(x: f32, y: f32, rotation: f32, scale: [f32; 2]) -> Value {
    json!({
        "translation": [x, y],
        "rotation": rotation,
        "scale": scale,
    })
}

fn prefab_ref(asset: &str, overrides: Vec<PropertyOverride>) -> PrefabRef {
    PrefabRef {
        guid: guid(asset),
        overrides,
        added_components: Vec::new(),
        removed_components: Vec::new(),
        added_nodes: Vec::new(),
        extra: Map::new(),
    }
}

fn property_override(node: u32, component: &str, field: &str, value: Value) -> PropertyOverride {
    PropertyOverride {
        node,
        component: component.to_owned(),
        field: field.to_owned(),
        value,
        extra: Map::new(),
    }
}

fn barrel_prefab() -> SceneFile {
    let mut prefab = SceneFile::new(SceneKind::Prefab);
    let root = prefab.add_root("Barrel");
    prefab
        .set_component(
            root,
            "Transform",
            transform_scaled(0.0, 0.0, 0.0, [0.5, 0.5]),
        )
        .expect("barrel transform");
    prefab
        .set_component(root, "Team", json!(0))
        .expect("barrel team");
    prefab
        .set_component(
            root,
            "RenderOrder",
            json!({ "layer": 0, "z": 2, "y_sort": false }),
        )
        .expect("barrel render order");
    prefab
}

fn turret_prefab() -> SceneFile {
    let mut prefab = SceneFile::new(SceneKind::Prefab);
    let root = prefab.add_root("Turret");
    prefab
        .set_component(
            root,
            "Transform",
            transform_scaled(0.0, 0.0, 0.0, [1.5, 1.5]),
        )
        .expect("turret transform");
    prefab
        .set_component(root, "Team", json!(0))
        .expect("turret team");
    prefab
        .set_component(
            root,
            "RenderOrder",
            json!({ "layer": 0, "z": 0, "y_sort": false }),
        )
        .expect("turret render order");
    let mount = prefab.add_child(root, "BarrelMount");
    prefab
        .set_component(mount, "Transform", transform_value(12.0, 0.0, 0.0))
        .expect("mount transform");
    prefab.node_mut(mount).expect("mount node exists").prefab = Some(prefab_ref(
        BARREL_GUID,
        vec![
            property_override(1, "Transform", "scale.x", json!(0.625)),
            property_override(1, "Transform", "scale.y", json!(0.625)),
        ],
    ));
    prefab
}

fn demo_scene() -> SceneFile {
    let mut scene = SceneFile::new(SceneKind::Scene);
    let arena = scene.add_root("Arena");
    scene
        .set_component(arena, "Transform", transform_value(0.0, 0.0, 0.0))
        .expect("arena transform");

    let tank = scene.add_child(arena, "Tank");
    scene
        .set_component(
            tank,
            "Transform",
            transform_value(100.0, 50.0, std::f32::consts::FRAC_PI_2),
        )
        .expect("tank transform");
    scene.node_mut(tank).expect("tank node exists").prefab = Some(prefab_ref(
        TURRET_GUID,
        // Prefab-local node 2 = BarrelMount: spin the mount half a turn.
        vec![property_override(
            2,
            "Transform",
            "rotation",
            json!(std::f32::consts::FRAC_PI_2),
        )],
    ));

    let turret2 = scene.add_child(arena, "Turret2");
    scene
        .set_component(turret2, "Transform", transform_value(300.0, 50.0, 0.0))
        .expect("turret2 transform");
    scene.node_mut(turret2).expect("turret2 node exists").prefab = Some(prefab_ref(
        TURRET_GUID,
        // Scene-level override beats the turret prefab's nested
        // `BarrelMount -> barrel Transform.scale = [0.625, 0.625]` for this
        // instance only.
        vec![
            property_override(2, "Transform", "scale.x", json!(0.5)),
            property_override(2, "Transform", "scale.y", json!(0.5)),
        ],
    ));
    scene
}

fn demo_library() -> PrefabLibrary {
    let mut library = PrefabLibrary::new();
    library
        .insert(guid(BARREL_GUID), barrel_prefab())
        .expect("register barrel prefab");
    library
        .insert(guid(TURRET_GUID), turret_prefab())
        .expect("register turret prefab");
    library
}

fn demo_resolved() -> ResolvedScene {
    demo_scene()
        .resolve(guid(SCENE_GUID), &demo_library())
        .expect("demo scene resolves")
}

fn print_tree(label: &str, tree: &SceneTree) {
    println!("{label}:");
    for root in &tree.roots {
        print_tree_node(root, 1);
    }
}

fn print_tree_node(node: &TreeNode, depth: usize) {
    println!(
        "{}{} (id {}, order {})",
        "  ".repeat(depth),
        node.name,
        node.id,
        node.order
    );
    for child in &node.children {
        print_tree_node(child, depth + 1);
    }
}

fn assert_translation(world: &EngineWorld, entity: Entity, want: Vec2, context: &str) {
    let got = global_of(world.world(), entity)
        .unwrap_or_else(|| panic!("{context}: missing global transform"))
        .translation();
    assert!(
        (got - want).length() < 1e-4,
        "{context}: got {got:?}, want {want:?}"
    );
}

/// Rotation comparison wraps the difference, so `+PI` and `-PI` agree.
fn assert_rotation(world: &EngineWorld, entity: Entity, want: f32, context: &str) {
    let got = global_of(world.world(), entity)
        .unwrap_or_else(|| panic!("{context}: missing global transform"))
        .rotation();
    let difference = (got - want + std::f32::consts::PI).rem_euclid(std::f32::consts::TAU)
        - std::f32::consts::PI;
    assert!(
        difference.abs() < 1e-4,
        "{context}: rotation got {got} rad, want {want} rad"
    );
}

#[test]
fn save_reload_roundtrip_preserves_bytes_and_resolution() {
    let scene = demo_scene();
    let barrel = barrel_prefab();
    let turret = turret_prefab();

    let scene_json = scene.to_json_string_pretty().expect("write scene");
    let barrel_json = barrel.to_json_string_pretty().expect("write barrel prefab");
    let turret_json = turret.to_json_string_pretty().expect("write turret prefab");

    let parsed_scene = SceneFile::from_json_str(&scene_json).expect("reload scene");
    let parsed_barrel = SceneFile::from_json_str(&barrel_json).expect("reload barrel prefab");
    let parsed_turret = SceneFile::from_json_str(&turret_json).expect("reload turret prefab");
    assert_eq!(parsed_scene, scene, "scene roundtrip must keep every field");
    assert_eq!(parsed_barrel, barrel, "barrel prefab roundtrip");
    assert_eq!(parsed_turret, turret, "turret prefab roundtrip");

    let original = scene
        .resolve(guid(SCENE_GUID), &demo_library())
        .expect("resolve original assets");
    let mut reloaded_library = PrefabLibrary::new();
    reloaded_library
        .insert(guid(BARREL_GUID), parsed_barrel)
        .expect("register reloaded barrel prefab");
    reloaded_library
        .insert(guid(TURRET_GUID), parsed_turret)
        .expect("register reloaded turret prefab");
    let reloaded = parsed_scene
        .resolve(guid(SCENE_GUID), &reloaded_library)
        .expect("resolve reloaded assets");
    assert_eq!(
        reloaded, original,
        "reloaded assets must resolve to the same scene"
    );

    assert_eq!(
        parsed_scene
            .to_json_string_pretty()
            .expect("write reloaded scene"),
        scene_json,
        "a second write must be byte-identical (BTreeMap/struct order is fixed)"
    );

    println!(
        "save/reload: OK - scene {scene_json:?} remained byte-identical and resolved identically"
    );
}

#[test]
fn nested_prefab_expands_in_dfs_order() {
    let resolved = demo_resolved();

    assert!(
        resolved.warnings.is_empty(),
        "demo assets must resolve without warnings: {:?}",
        resolved.warnings
    );
    assert_eq!(
        resolved.nodes.len(),
        5,
        "3 scene nodes + 2 merged prefab roots"
    );
    assert_eq!(resolved.roots, vec![1]);

    let ids: Vec<u32> = resolved.nodes.iter().map(|node| node.local_id).collect();
    assert_eq!(ids, vec![1, 2, 3, 4, 5], "flat list is DFS, parents first");

    let by_name = |name: &str| {
        resolved
            .nodes
            .iter()
            .find(|node| node.name == name)
            .unwrap_or_else(|| panic!("resolved node \"{name}\" is missing"))
    };
    let arena = by_name("Arena");
    let tank = by_name("Tank");
    let turret2 = by_name("Turret2");
    // Both `BarrelMount` nodes keep the name declared by the turret prefab:
    // prefab descendants are not renamed per instance; the parent separates them.
    let mount = resolved
        .nodes
        .iter()
        .find(|node| node.name == "BarrelMount" && node.parent == Some(tank.local_id))
        .unwrap_or_else(|| panic!("BarrelMount under Tank is missing"));
    let mount2 = resolved
        .nodes
        .iter()
        .find(|node| node.name == "BarrelMount" && node.parent == Some(turret2.local_id))
        .unwrap_or_else(|| panic!("BarrelMount under Turret2 is missing"));

    assert_eq!((arena.local_id, arena.parent), (1, None));
    assert_eq!((tank.local_id, tank.parent), (2, Some(1)));
    assert_eq!((mount.local_id, mount.parent), (3, Some(2)));
    assert_eq!((turret2.local_id, turret2.parent), (4, Some(1)));
    assert_eq!((mount2.local_id, mount2.parent), (5, Some(4)));

    let scene_guid = guid(SCENE_GUID);
    let turret_guid = guid(TURRET_GUID);
    let barrel_guid = guid(BARREL_GUID);
    for node in [arena, tank, turret2] {
        assert_eq!(
            node.source_asset, scene_guid,
            "\"{}\" is declared by the scene",
            node.name
        );
    }
    for node in [mount, mount2] {
        assert_eq!(
            node.source_asset, turret_guid,
            "\"{}\" is declared by the turret prefab",
            node.name
        );
    }
    assert!(
        resolved
            .nodes
            .iter()
            .all(|node| node.source_asset != barrel_guid),
        "the barrel root merges into BarrelMount, so no node is declared by barrel itself"
    );

    assert_eq!(arena.prefab_path, Vec::new());
    assert_eq!(tank.prefab_path, vec![turret_guid]);
    assert_eq!(mount.prefab_path, vec![turret_guid, barrel_guid]);
    assert_eq!(turret2.prefab_path, vec![turret_guid]);
    assert_eq!(mount2.prefab_path, vec![turret_guid, barrel_guid]);
}

#[test]
fn authoring_and_resolved_trees_project_siblings_in_order() {
    let scene = demo_scene();
    let authoring = scene.tree().expect("authoring scene is valid");
    assert_eq!(authoring.roots.len(), 1);
    let arena = &authoring.roots[0];
    assert_eq!(arena.name, "Arena");
    let children: Vec<(&str, u32)> = arena
        .children
        .iter()
        .map(|child| (child.name.as_str(), child.order))
        .collect();
    assert_eq!(children, vec![("Tank", 0), ("Turret2", 1)]);
    print_tree("authoring tree", &authoring);

    let resolved = demo_resolved();
    let tree = resolved.tree();
    print_tree("resolved tree", &tree);

    assert_eq!(tree.roots.len(), 1);
    let arena = &tree.roots[0];
    assert_eq!((arena.name.as_str(), arena.id), ("Arena", 1));
    assert_eq!(arena.children.len(), 2);
    let tank = &arena.children[0];
    let turret2 = &arena.children[1];
    assert_eq!((tank.name.as_str(), tank.id), ("Tank", 2));
    assert_eq!((turret2.name.as_str(), turret2.id), ("Turret2", 4));
    assert_eq!(tank.children.len(), 1);
    assert_eq!(
        (tank.children[0].name.as_str(), tank.children[0].id),
        ("BarrelMount", 3)
    );
    assert_eq!(turret2.children.len(), 1);
    assert_eq!(
        (turret2.children[0].name.as_str(), turret2.children[0].id),
        ("BarrelMount", 5)
    );
}

#[test]
fn spawn_tick_world_transforms_and_render_index() {
    let resolved = demo_resolved();
    let mut world = EngineWorld::new();
    let report = world.spawn_resolved_scene(&resolved);

    assert!(
        report.warnings.is_empty(),
        "spawning the demo scene must not warn: {:?}",
        report.warnings
    );
    assert_eq!(report.by_local_id.len(), 5, "every resolved node spawns");
    assert_eq!(report.roots, vec![report.by_local_id[&1]]);

    world.tick(1.0 / 60.0);

    let entity = |local_id: u32| {
        *report
            .by_local_id
            .get(&local_id)
            .unwrap_or_else(|| panic!("local id {local_id} was not spawned"))
    };
    let (tank, mount, turret2, mount2) = (entity(2), entity(3), entity(4), entity(5));

    assert_translation(&world, tank, Vec2::new(100.0, 50.0), "Tank");
    assert_rotation(&world, tank, std::f32::consts::FRAC_PI_2, "Tank");
    assert_translation(
        &world,
        mount,
        Vec2::new(100.0, 68.0),
        "BarrelMount (local 3)",
    );
    assert_rotation(&world, mount, std::f32::consts::PI, "BarrelMount (local 3)");
    assert_translation(&world, turret2, Vec2::new(300.0, 50.0), "Turret2");
    assert_rotation(&world, turret2, 0.0, "Turret2");
    assert_translation(
        &world,
        mount2,
        Vec2::new(318.0, 50.0),
        "BarrelMount (local 5)",
    );
    assert_rotation(&world, mount2, 0.0, "BarrelMount (local 5)");

    for (name, entity, want_scale, want_z) in [
        ("Tank", tank, 1.5, 0),
        ("BarrelMount (local 3)", mount, 0.625, 2),
        ("Turret2", turret2, 1.5, 0),
        ("BarrelMount (local 5)", mount2, 0.5, 2),
    ] {
        let scale = world
            .world()
            .get::<LocalTransform>(entity)
            .map(|local| local.scale.x)
            .unwrap_or_else(|| panic!("{name}: missing LocalTransform"));
        assert_eq!(scale, want_scale, "{name} transform scale");
        let z = world
            .world()
            .get::<RenderOrder>(entity)
            .map(|order| order.z)
            .unwrap_or_else(|| panic!("{name}: missing RenderOrder"));
        assert_eq!(z, want_z, "{name} render order z");
    }

    let expected_entities = [tank, turret2, mount, mount2];
    let expected_rows: Vec<u32> = expected_entities
        .iter()
        .map(|entity| {
            world
                .sprites()
                .row_of(*entity)
                .unwrap_or_else(|| panic!("{entity:?} has no stable SoA row"))
        })
        .collect();
    assert_eq!(
        world.sprites().len(),
        4,
        "Arena has no Team and must stay out of the sprite SoA"
    );
    assert_eq!(
        world.render_index(),
        expected_rows.as_slice(),
        "render order: z=0 (Tank, Turret2) before z=2 (both BarrelMount instances)"
    );

    // Demo report (visible with `--nocapture`).
    println!("world transforms after one tick:");
    for (name, entity) in [
        ("Tank", tank),
        ("BarrelMount (local 3)", mount),
        ("Turret2", turret2),
        ("BarrelMount (local 5)", mount2),
    ] {
        let global = global_of(world.world(), entity).expect("propagated global");
        let size = world
            .world()
            .get::<LocalTransform>(entity)
            .map(|local| local.scale.x * 16.0)
            .unwrap_or_default();
        let z = world
            .world()
            .get::<RenderOrder>(entity)
            .map(|order| order.z)
            .unwrap_or_default();
        println!(
            "  {name}: translation {:?} rotation {:.5} size {size} z {z}",
            global.translation(),
            global.rotation()
        );
    }
    let mut row_to_local: Vec<(u32, u32)> = report
        .by_local_id
        .iter()
        .filter_map(|(&local_id, &entity)| {
            world.sprites().row_of(entity).map(|row| (row, local_id))
        })
        .collect();
    row_to_local.sort_unstable();
    let name_of = |local_id: u32| {
        resolved
            .nodes
            .iter()
            .find(|node| node.local_id == local_id)
            .map(|node| node.name.as_str())
            .unwrap_or("?")
    };
    println!(
        "render_index rows (expected [Tank, Turret2, BarrelMount#3, BarrelMount#5]): {:?}",
        world.render_index()
    );
    for &row in world.render_index() {
        match row_to_local
            .iter()
            .find(|(candidate, _)| *candidate == row)
            .map(|(_, local_id)| *local_id)
        {
            Some(local_id) => {
                println!("  row {row} -> local id {local_id} ({})", name_of(local_id))
            }
            None => println!("  row {row} -> ?"),
        }
    }
}

#[test]
fn malformed_transform_component_degrades_with_warning() {
    let mut scene = SceneFile::new(SceneKind::Scene);
    let broken = scene.add_root("Broken");
    scene
        .set_component(broken, "Transform", json!({ "translation": "bad" }))
        .expect("set broken transform");

    let resolved = scene
        .resolve(guid(SCENE_GUID), &PrefabLibrary::new())
        .expect("resolve does not parse component values");
    assert!(resolved.warnings.is_empty());

    let mut world = EngineWorld::new();
    let report = world.spawn_resolved_scene(&resolved);
    assert!(
        report.warnings.iter().any(|warning| matches!(
            warning,
            SceneWarning::MalformedComponent { node, component, .. }
                if *node == broken && component == "Transform"
        )),
        "expected a MalformedComponent warning, got {:?}",
        report.warnings
    );

    let entity = report.by_local_id[&broken];
    assert_eq!(
        world.world().get::<LocalTransform>(entity).copied(),
        Some(LocalTransform::default()),
        "a malformed Transform degrades to the default local transform"
    );
}
