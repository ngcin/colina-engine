//! Hand-runnable demo: nested prefab + scene tree + save/reload.
//!
//! Writes `barrel.prefab` / `turret.prefab` / `scene.scene` under
//! `.colina/p0-demo/`, reloads them from disk, resolves, spawns into an
//! `EngineWorld`, ticks once, and prints the authoring tree, resolved tree,
//! world transforms and the SoA render index.

use std::path::Path;

use bevy_ecs::prelude::Entity;
use glam::Vec2;
use serde_json::{json, Map, Value};

use colina_engine::identity::AssetGuid;
use colina_engine::ordering::RenderOrder;
use colina_engine::scene::{
    PrefabLibrary, PrefabRef, PropertyOverride, SceneFile, SceneKind, SceneTree, TreeNode,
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
        vec![property_override(
            1,
            "Transform",
            "scale",
            json!([0.625, 0.625]),
        )],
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
        vec![property_override(
            2,
            "Transform",
            "scale",
            json!([0.5, 0.5]),
        )],
    ));
    scene
}

fn write_scene(directory: &Path, name: &str, scene: &SceneFile) {
    let path = directory.join(name);
    let json = scene
        .to_json_string_pretty()
        .unwrap_or_else(|error| panic!("serialize {}: {error}", path.display()));
    std::fs::write(&path, json).unwrap_or_else(|error| panic!("write {}: {error}", path.display()));
    println!("wrote {}", path.display());
}

fn load_scene(path: &Path) -> SceneFile {
    let json = std::fs::read_to_string(path)
        .unwrap_or_else(|error| panic!("read {}: {error}", path.display()));
    SceneFile::from_json_str(&json)
        .unwrap_or_else(|error| panic!("parse {}: {error}", path.display()))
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

fn main() {
    let directory = Path::new(".colina/p0-demo");
    std::fs::create_dir_all(directory)
        .unwrap_or_else(|error| panic!("create {}: {error}", directory.display()));

    // Save.
    write_scene(directory, "barrel.prefab", &barrel_prefab());
    write_scene(directory, "turret.prefab", &turret_prefab());
    write_scene(directory, "scene.scene", &demo_scene());

    // Reload from disk.
    let barrel = load_scene(&directory.join("barrel.prefab"));
    let turret = load_scene(&directory.join("turret.prefab"));
    let scene = load_scene(&directory.join("scene.scene"));
    println!(
        "save/reload: OK - 3 files written and reloaded from {}",
        directory.display()
    );

    let mut library = PrefabLibrary::new();
    library
        .insert(guid(BARREL_GUID), barrel)
        .unwrap_or_else(|error| panic!("register barrel prefab: {error}"));
    library
        .insert(guid(TURRET_GUID), turret)
        .unwrap_or_else(|error| panic!("register turret prefab: {error}"));

    let authoring = scene
        .tree()
        .unwrap_or_else(|errors| panic!("authoring tree: {errors:?}"));
    print_tree("authoring tree", &authoring);

    let resolved = scene
        .resolve(guid(SCENE_GUID), &library)
        .unwrap_or_else(|errors| panic!("resolve: {errors:?}"));
    print_tree("resolved tree", &resolved.tree());
    println!(
        "resolved nodes: {} roots: {:?} warnings: {:?}",
        resolved.nodes.len(),
        resolved.roots,
        resolved.warnings
    );

    let mut world = EngineWorld::new();
    let report = world.spawn_resolved_scene(&resolved);
    println!("spawn warnings: {:?}", report.warnings);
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

    let expected_rows: Vec<u32> = [tank, turret2, mount, mount2]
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

    println!("p0 scene demo: OK");
}
