//! Built-in boot scene: the scene document a host's start world loads from.
//!
//! `boot.js` still composes the start world for the script self-boot path;
//! this document is the authoring form of the same layout — one `Player`
//! root and sixty `Monster` roots, each with a `Hitbox` child. Loading it
//! through the scene path gives every node an authoring row, so the start world
//! can be edited and exported like any other scene.
//!
//! The layout is pinned against `boot.js` by a test: the two spellings must
//! never drift apart. The file is generated from the same builder:
//!
//! ```sh
//! cargo test -p colina-engine --lib -- --ignored regenerate_boot_scene
//! ```

pub const BOOT_SCENE: &str = include_str!("../../../assets/scenes/boot.scene");

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scene::{SceneFile, SceneKind, SceneNode};
    use crate::world::EngineWorld;
    use crate::{AssetGuid, PrefabLibrary};
    use serde_json::{json, Value};

    /// Monster count of `boot.js::init()`.
    const MONSTER_COUNT: usize = 60;
    /// Playfield bounds the monster grid wraps inside.
    const ARENA_WIDTH: usize = 1280;
    const ARENA_HEIGHT: usize = 720;

    /// Monster grid position of one index, the same expression `init()` uses.
    fn monster_position(index: usize) -> (f32, f32) {
        (
            ((index * 53) % ARENA_WIDTH) as f32,
            ((index * 97) % ARENA_HEIGHT) as f32,
        )
    }

    fn transform(x: f32, y: f32, scale: f32) -> Value {
        json!({ "translation": [x, y], "scale": [scale, scale] })
    }

    fn insert(file: &mut SceneFile, id: u32, component: &str, value: Value) {
        file.set_component(id, component, value)
            .expect("the builder names a live node");
    }

    /// One root plus its hitbox child; `components` are the root's.
    fn add_unit(
        file: &mut SceneFile,
        name: &str,
        components: impl IntoIterator<Item = (&'static str, Value)>,
    ) {
        let root = file.add_root(name);
        for (component, value) in components {
            insert(file, root, component, value);
        }
        let hitbox = file.add_child(root, "Hitbox");
        insert(file, hitbox, "Hitbox", Value::Null);
    }

    /// The boot world as an authoring document. The rectangle a sprite draws at
    /// is 16 x 16 when it carries no texture, so `Transform.scale` carries the
    /// sizes `init()` gives its BSN prefabs: 24 for the player, 14 for a
    /// monster.
    fn boot_scene_file() -> SceneFile {
        let mut file = SceneFile::new(SceneKind::Scene);
        add_unit(
            &mut file,
            "Player",
            [
                ("Transform", transform(640.0, 360.0, 1.5)),
                ("Team", json!(0)),
                ("Health", json!([100.0, 100.0])),
                // The prefab gives the player a zero velocity: a script that
                // writes it later finds the component in place.
                ("Velocity", json!([0.0, 0.0])),
                ("Player", Value::Null),
            ],
        );
        for index in 0..MONSTER_COUNT {
            let (x, y) = monster_position(index);
            add_unit(
                &mut file,
                "Monster",
                [
                    ("Transform", transform(x, y, 0.875)),
                    ("Team", json!(1)),
                    ("Velocity", json!([-24.0, 18.0])),
                    ("Health", json!([6.0, 6.0])),
                    ("Monster", Value::Null),
                ],
            );
        }
        file
    }

    /// The file text: every node on one line, in table order.
    fn boot_scene_text() -> String {
        let file = boot_scene_file();
        let mut text = format!(
            "{{\n  \"format\": {},\n  \"version\": {},\n  \"kind\": {},\n  \"next_local_id\": {},\n  \"nodes\": [\n",
            serde_json::to_string(&file.format).expect("the format name is JSON text"),
            file.version,
            serde_json::to_string(&file.kind).expect("the scene kind is JSON text"),
            file.next_local_id,
        );
        let last = file.nodes.len().saturating_sub(1);
        for (index, node) in file.nodes.iter().enumerate() {
            text.push_str("    ");
            text.push_str(&serde_json::to_string(node).expect("a node is JSON text"));
            if index != last {
                text.push(',');
            }
            text.push('\n');
        }
        text.push_str("  ]\n}\n");
        text
    }

    fn root_nodes(file: &SceneFile) -> Vec<&SceneNode> {
        file.nodes
            .iter()
            .filter(|node| node.parent.is_none())
            .collect()
    }

    fn children_of(file: &SceneFile, parent: u32) -> Vec<&SceneNode> {
        file.nodes
            .iter()
            .filter(|node| node.parent == Some(parent))
            .collect()
    }

    #[test]
    fn boot_scene_document_composes_the_boot_world() {
        let file = SceneFile::from_json_str(BOOT_SCENE).expect("the built-in boot scene parses");
        file.validate().expect("the built-in boot scene validates");
        assert_eq!(file.kind, SceneKind::Scene);

        let roots = root_nodes(&file);
        assert_eq!(file.nodes.len(), 122, "61 roots plus one Hitbox child each");
        assert_eq!(roots.len(), 61, "one player and sixty monsters");
        assert_eq!(roots[0].name, "Player");
        assert!(roots[1..].iter().all(|node| node.name == "Monster"));

        let player = roots[0];
        assert_eq!(player.components["Team"], json!(0));
        assert_eq!(player.components["Health"], json!([100.0, 100.0]));
        assert_eq!(
            player.components["Transform"],
            json!({ "translation": [640.0, 360.0], "scale": [1.5, 1.5] })
        );
        assert_eq!(player.components["Velocity"], json!([0.0, 0.0]));
        assert_eq!(player.components["Player"], Value::Null);
        // The whole component set, so a component the prefab carries cannot go
        // missing from the document one at a time.
        let player_keys: Vec<&str> = player.components.keys().map(String::as_str).collect();
        assert_eq!(
            player_keys,
            ["Health", "Player", "Team", "Transform", "Velocity"]
        );

        for (index, monster) in roots[1..].iter().enumerate() {
            let (x, y) = monster_position(index);
            assert_eq!(monster.components["Team"], json!(1));
            assert_eq!(monster.components["Health"], json!([6.0, 6.0]));
            assert_eq!(monster.components["Velocity"], json!([-24.0, 18.0]));
            assert_eq!(
                monster.components["Transform"],
                json!({ "translation": [x, y], "scale": [0.875, 0.875] })
            );
            assert_eq!(monster.components["Monster"], Value::Null);
        }

        for root in &roots {
            let children = children_of(&file, root.id);
            assert_eq!(children.len(), 1, "every unit has one hitbox child");
            assert_eq!(children[0].name, "Hitbox");
            assert_eq!(children[0].components["Hitbox"], Value::Null);
        }
    }

    /// Spawning the document reports every node and not one warning: a
    /// malformed component would still load, silently degraded.
    #[test]
    fn boot_scene_document_spawns_without_a_warning() {
        let mut world = EngineWorld::new();
        let report = world
            .spawn_scene_file(BOOT_SCENE, AssetGuid::nil(), &PrefabLibrary::new())
            .expect("the built-in boot scene loads");
        assert_eq!(report.nodes, 122, "61 roots plus one Hitbox child each");
        assert!(
            report.warnings.is_empty(),
            "the document spawns without warnings: {:?}",
            report.warnings
        );
    }

    #[test]
    fn boot_scene_document_matches_its_builder() {
        let generated = boot_scene_text();
        let parsed =
            SceneFile::from_json_str(&generated).expect("the generated text is a valid scene");
        assert_eq!(parsed, boot_scene_file());
        assert_eq!(
            generated, BOOT_SCENE,
            "assets/scenes/boot.scene is stale: run `cargo test -p colina-engine --lib -- --ignored regenerate_boot_scene`"
        );
    }

    /// Writes the checked-in document. Ignored by default: a test run must
    /// never rewrite tracked files.
    #[test]
    #[ignore = "writes assets/scenes/boot.scene"]
    fn regenerate_boot_scene() {
        let path =
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../assets/scenes/boot.scene");
        std::fs::create_dir_all(path.parent().expect("the scene directory"))
            .expect("the scene directory is writable");
        std::fs::write(&path, boot_scene_text()).expect("the boot scene is writable");
    }
}
