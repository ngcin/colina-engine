//! Scene/prefab red tests: JSON roundtrip, structural validation, tree order,
//! nested prefab expansion, cycle / missing / orphan degradation.
//!
//! Pinned resolve semantics used by these tests:
//! - a scene node with `prefab` keeps its own scene id and name; the prefab root
//!   components merge into that instance node (root overrides + `overrides`);
//! - prefab-declared descendants are appended below the instance node;
//! - `source_asset` / `source_id` name the file that declares the node;
//! - `prefab_path` is the instance chain from the scene down to the node.

use serde_json::{json, Map, Value};

use colina_engine::scene::{
    PrefabLibrary, PrefabRef, PropertyOverride, SceneError, SceneFile, SceneKind, SceneNode,
    SceneWarning, MAX_RESOLVED_DEPTH, MAX_SCENE_DEPTH, SCENE_FORMAT, SCENE_VERSION,
};

const SCENE_GUID: &str = "018f0000-0000-7000-8000-000000000001";
const PREFAB_A: &str = "018f0000-0000-7000-8000-00000000000a";
const PREFAB_B: &str = "018f0000-0000-7000-8000-00000000000b";

fn guid(text: &str) -> colina_engine::AssetGuid {
    colina_engine::AssetGuid::parse(text).expect("fixed guid literal parses")
}

fn scene_guid() -> colina_engine::AssetGuid {
    guid(SCENE_GUID)
}

fn transform_value(x: f32, y: f32) -> Value {
    json!({
        "translation": [x, y],
        "rotation": 0.0,
        "scale": [1.0, 1.0],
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

/// Prefab A: root (id 1) + one child (id 2).
fn prefab_a() -> SceneFile {
    let mut prefab = SceneFile::new(SceneKind::Prefab);
    let root = prefab.add_root("A");
    prefab
        .set_component(root, "Transform", transform_value(1.0, 1.0))
        .expect("set A root transform");
    let child = prefab.add_child(root, "AChild");
    prefab
        .set_component(child, "Transform", transform_value(2.0, 2.0))
        .expect("set A child transform");
    prefab
}

/// Prefab B: root (id 1) + one child (id 2) that instances prefab A and
/// overrides A's root `Transform.translation.x` to 5.
fn prefab_b() -> SceneFile {
    let mut prefab = SceneFile::new(SceneKind::Prefab);
    let root = prefab.add_root("B");
    prefab
        .set_component(root, "Transform", transform_value(10.0, 10.0))
        .expect("set B root transform");
    let child = prefab.add_child(root, "BChild");
    prefab.node_mut(child).expect("B child exists").prefab = Some(prefab_ref(
        PREFAB_A,
        vec![property_override(
            1,
            "Transform",
            "translation.x",
            json!(5.0),
        )],
    ));
    prefab
}

/// Scene: root (id 1) + one child (id 2) that instances prefab B.
fn nested_scene() -> SceneFile {
    let mut scene = SceneFile::new(SceneKind::Scene);
    let root = scene.add_root("Root");
    let instance = scene.add_child(root, "BPrefab");
    scene.node_mut(instance).expect("instance exists").prefab = Some(prefab_ref(PREFAB_B, vec![]));
    scene
}

fn nested_library() -> PrefabLibrary {
    let mut library = PrefabLibrary::new();
    library
        .insert(guid(PREFAB_A), prefab_a())
        .expect("register prefab A");
    library
        .insert(guid(PREFAB_B), prefab_b())
        .expect("register prefab B");
    library
}

#[test]
fn scene_json_roundtrip_preserves_unknown_fields() {
    let input = r#"{
      "format": "colina",
      "version": 1,
      "kind": "scene",
      "next_local_id": 2,
      "nodes": [
        {
          "id": 1,
          "parent": null,
          "order": 0,
          "name": "Root",
          "components": {
            "Transform": {
              "translation": [1.0, 2.0],
              "rotation": 0.0,
              "scale": [1.0, 1.0],
              "future_field": true
            },
            "UserComponent": { "hp": 7, "nested": { "keep": "me" } }
          },
          "node_future": [1, 2, 3]
        }
      ],
      "root_future": { "keep": "yes" }
    }"#;

    let scene = SceneFile::from_json_str(input).expect("parse scene with unknown data");
    assert_eq!(scene.format, SCENE_FORMAT);
    assert_eq!(scene.version, SCENE_VERSION);
    assert_eq!(scene.extra["root_future"]["keep"], json!("yes"));

    let node = scene.node(1).expect("root node");
    assert_eq!(node.extra["node_future"], json!([1, 2, 3]));
    assert_eq!(
        node.components["UserComponent"]["nested"]["keep"],
        json!("me")
    );
    assert_eq!(node.components["Transform"]["future_field"], json!(true));

    let written = scene.to_json_string().expect("write scene");
    let reparsed = SceneFile::from_json_str(&written).expect("reparse written scene");
    assert_eq!(
        reparsed, scene,
        "roundtrip must preserve all authoring data"
    );
    assert_eq!(reparsed.extra["root_future"]["keep"], json!("yes"));
}

#[test]
fn duplicate_node_ids_are_rejected() {
    let input = r#"{
      "format": "colina",
      "version": 1,
      "kind": "scene",
      "next_local_id": 3,
      "nodes": [
        { "id": 1, "parent": null, "order": 0, "name": "a", "components": {} },
        { "id": 1, "parent": null, "order": 1, "name": "b", "components": {} }
      ]
    }"#;

    match SceneFile::from_json_str(input) {
        Err(SceneError::DuplicateNodeId(1)) => {}
        other => panic!("expected DuplicateNodeId(1), got {other:?}"),
    }
}

#[test]
fn parent_cycle_is_rejected() {
    let input = r#"{
      "format": "colina",
      "version": 1,
      "kind": "scene",
      "next_local_id": 3,
      "nodes": [
        { "id": 1, "parent": 2, "order": 0, "name": "a", "components": {} },
        { "id": 2, "parent": 1, "order": 0, "name": "b", "components": {} }
      ]
    }"#;

    match SceneFile::from_json_str(input) {
        Err(SceneError::ParentCycle { .. }) => {}
        other => panic!("expected ParentCycle, got {other:?}"),
    }
}

#[test]
fn tree_orders_siblings_by_order_then_id() {
    let mut scene = SceneFile::new(SceneKind::Scene);
    let root = scene.add_root("root");
    let b = scene.add_child(root, "b");
    let a = scene.add_child(root, "a");
    let c = scene.add_child(root, "c");
    scene.node_mut(b).expect("b").order = 20;
    scene.node_mut(a).expect("a").order = 10;
    scene.node_mut(c).expect("c").order = 10; // same order as `a`: id breaks the tie

    let tree = scene.tree().expect("valid scene projects a tree");
    assert_eq!(tree.roots.len(), 1);
    let root_node = &tree.roots[0];
    assert_eq!(root_node.id, root);
    let names: Vec<&str> = root_node
        .children
        .iter()
        .map(|child| child.name.as_str())
        .collect();
    assert_eq!(names, ["a", "c", "b"]);
}

#[test]
fn nested_prefab_expands_and_applies_overrides() {
    let scene = nested_scene();
    let library = nested_library();

    let resolved = scene
        .resolve(scene_guid(), &library)
        .expect("nested prefabs resolve");

    let by_name = |name: &str| {
        resolved
            .nodes
            .iter()
            .find(|node| node.name == name)
            .unwrap_or_else(|| panic!("resolved node \"{name}\" is missing"))
    };
    let root = by_name("Root");
    let instance_b = by_name("BPrefab");
    let instance_a = by_name("BChild");
    let a_child = by_name("AChild");

    assert_eq!(
        resolved.nodes.len(),
        4,
        "scene(2) + A child(1) + B child(1)"
    );
    assert_eq!(resolved.roots, vec![root.local_id]);
    assert_eq!(instance_b.parent, Some(root.local_id));
    assert_eq!(instance_a.parent, Some(instance_b.local_id));
    assert_eq!(a_child.parent, Some(instance_a.local_id));
    assert!(
        resolved.warnings.is_empty(),
        "warnings: {:?}",
        resolved.warnings
    );

    // Declaring-file provenance.
    assert_eq!(root.source_asset, scene_guid());
    assert_eq!(instance_a.source_asset, guid(PREFAB_B));
    assert_eq!(a_child.source_asset, guid(PREFAB_A));
    assert_eq!(a_child.source_id, 2);

    // Prefab instance chain.
    assert_eq!(instance_b.prefab_path, vec![guid(PREFAB_B)]);
    assert_eq!(instance_a.prefab_path, vec![guid(PREFAB_B), guid(PREFAB_A)]);
    assert_eq!(a_child.prefab_path, vec![guid(PREFAB_B), guid(PREFAB_A)]);

    // Root merge: B's root transform lands on the scene instance node.
    assert_eq!(
        instance_b.components["Transform"]["translation"],
        json!([10.0, 10.0])
    );
    // Two-level field override: only A root translation.x changes.
    assert_eq!(
        instance_a.components["Transform"]["translation"],
        json!([5.0, 1.0])
    );
    assert_eq!(
        a_child.components["Transform"]["translation"],
        json!([2.0, 2.0])
    );
}

#[test]
fn nested_prefab_cycle_is_warning_not_abort() {
    // A's child instances B, B's child instances A: expansion must stop.
    let mut prefab_cycle_a = SceneFile::new(SceneKind::Prefab);
    let a_root = prefab_cycle_a.add_root("CycleA");
    let a_child = prefab_cycle_a.add_child(a_root, "CycleAChild");
    prefab_cycle_a.node_mut(a_child).expect("a child").prefab = Some(prefab_ref(PREFAB_B, vec![]));

    let mut prefab_cycle_b = SceneFile::new(SceneKind::Prefab);
    let b_root = prefab_cycle_b.add_root("CycleB");
    let b_child = prefab_cycle_b.add_child(b_root, "CycleBChild");
    prefab_cycle_b.node_mut(b_child).expect("b child").prefab = Some(prefab_ref(PREFAB_A, vec![]));

    let mut library = PrefabLibrary::new();
    library
        .insert(guid(PREFAB_A), prefab_cycle_a)
        .expect("register cycle prefab A");
    library
        .insert(guid(PREFAB_B), prefab_cycle_b)
        .expect("register cycle prefab B");

    let mut scene = SceneFile::new(SceneKind::Scene);
    let root = scene.add_root("Root");
    let instance = scene.add_child(root, "CycleInstance");
    scene.node_mut(instance).expect("instance").prefab = Some(prefab_ref(PREFAB_A, vec![]));

    let resolved = scene
        .resolve(scene_guid(), &library)
        .expect("a prefab cycle degrades to warnings");
    assert!(
        resolved
            .warnings
            .iter()
            .any(|warning| matches!(warning, SceneWarning::PrefabCycle { guid: hit, .. } if *hit == guid(PREFAB_A))),
        "expected a PrefabCycle warning, got {:?}",
        resolved.warnings
    );
    assert!(
        resolved.nodes.len() <= 16,
        "cycle expansion must stay bounded, got {} nodes",
        resolved.nodes.len()
    );
}

#[test]
fn missing_prefab_becomes_placeholder_with_warning() {
    let mut scene = SceneFile::new(SceneKind::Scene);
    let root = scene.add_root("Root");
    let instance = scene.add_child(root, "MissingInstance");
    scene.node_mut(instance).expect("instance").prefab = Some(prefab_ref(PREFAB_A, vec![]));

    let library = PrefabLibrary::new(); // PREFAB_A is not registered
    let resolved = scene
        .resolve(scene_guid(), &library)
        .expect("a missing prefab degrades to a placeholder");

    assert!(
        resolved
            .warnings
            .iter()
            .any(|warning| matches!(warning, SceneWarning::MissingPrefab { guid: hit, node } if *hit == guid(PREFAB_A) && *node == instance)),
        "expected a MissingPrefab warning, got {:?}",
        resolved.warnings
    );
    assert_eq!(
        resolved.nodes.len(),
        2,
        "the instance node stays as a placeholder"
    );
    assert!(
        resolved
            .nodes
            .iter()
            .any(|node| node.name == "MissingInstance"),
        "placeholder keeps the scene node name"
    );
}

#[test]
fn orphan_override_is_warning_not_panic() {
    let mut scene = SceneFile::new(SceneKind::Scene);
    let root = scene.add_root("Root");
    let instance = scene.add_child(root, "Instance");
    scene.node_mut(instance).expect("instance").prefab = Some(prefab_ref(
        PREFAB_A,
        vec![property_override(
            999,
            "Transform",
            "translation.x",
            json!(3.0),
        )],
    ));

    let resolved = scene
        .resolve(scene_guid(), &nested_library())
        .expect("an orphan override is only a warning");

    assert!(
        resolved.warnings.iter().any(|warning| matches!(
            warning,
            SceneWarning::OrphanOverride {
                node: 999,
                component,
                field,
            } if component == "Transform" && field == "translation.x"
        )),
        "expected an OrphanOverride warning, got {:?}",
        resolved.warnings
    );
    // Scene root + A instance root (merged) + A child.
    assert_eq!(resolved.nodes.len(), 3);
}

#[test]
fn corrupt_scene_json_returns_error_without_panic() {
    let cases = [
        "{ not json",
        r#"{"format":"lemon","version":1,"kind":"scene","next_local_id":1,"nodes":[]}"#,
        r#"{"format":"colina","version":99,"kind":"scene","next_local_id":1,"nodes":[]}"#,
    ];

    for input in cases {
        let outcome = std::panic::catch_unwind(|| SceneFile::from_json_str(input));
        let result = outcome.expect("corrupt scene JSON must not panic");
        assert!(result.is_err(), "corrupt input must be Err: {input}");
    }
}

#[test]
fn next_local_id_high_water_mark() {
    let mut scene = SceneFile::new(SceneKind::Scene);
    assert_eq!(scene.add_root("root"), 1);
    assert_eq!(scene.add_child(1, "child"), 2);
    assert_eq!(scene.next_local_id, 3, "high-water mark tracks the last id");
    assert_eq!(scene.alloc_local_id(), 3);
    assert_eq!(scene.alloc_local_id(), 4);

    let stale = r#"{
      "format": "colina",
      "version": 1,
      "kind": "scene",
      "next_local_id": 3,
      "nodes": [
        { "id": 5, "parent": null, "order": 0, "name": "n", "components": {} }
      ]
    }"#;
    match SceneFile::from_json_str(stale) {
        Err(SceneError::NextLocalIdTooSmall {
            next_local_id: 3,
            max_id: 5,
        }) => {}
        other => panic!("expected NextLocalIdTooSmall, got {other:?}"),
    }
}

#[test]
fn resolve_is_deterministic() {
    let scene = nested_scene();
    let library = nested_library();

    let first = scene
        .resolve(scene_guid(), &library)
        .expect("first resolve");
    let second = scene
        .resolve(scene_guid(), &library)
        .expect("second resolve");

    assert_eq!(first.nodes, second.nodes);
    assert_eq!(first.roots, second.roots);
    assert_eq!(first.warnings, second.warnings);
}

/// A scene whose nodes form one parent chain `1 -> 2 -> ... -> depth`, built
/// directly because `add_child` counts siblings and would itself be quadratic.
fn deep_chain_scene(depth: usize) -> SceneFile {
    let mut scene = SceneFile::new(SceneKind::Scene);
    scene.nodes = (1..=depth as u32)
        .map(|id| SceneNode {
            id,
            parent: (id > 1).then_some(id - 1),
            order: 0,
            name: format!("n{id}"),
            visible: true,
            locked: false,
            components: Map::new(),
            cells: None,
            prefab: None,
            extra: Map::new(),
        })
        .collect();
    scene.next_local_id = depth as u32 + 1;
    scene
}

#[test]
fn deep_scene_chain_is_rejected_without_hanging() {
    let started = std::time::Instant::now();
    let chain = deep_chain_scene(50_000);
    let errors = chain.validate().expect_err("a 50k-deep chain is rejected");
    assert!(
        matches!(
            errors.first(),
            Some(SceneError::MaxDepthExceeded { depth, .. }) if *depth > MAX_SCENE_DEPTH
        ),
        "expected a depth error first, got {:?}",
        errors.first()
    );

    let json = chain.to_json_string().expect("deep chain serializes");
    assert!(
        matches!(
            SceneFile::from_json_str(&json),
            Err(SceneError::MaxDepthExceeded { .. })
        ),
        "from_json_str must reject a deep chain with a depth error"
    );

    // A ring longer than the cap is rejected by the same limit instead of
    // walking forever.
    let mut ring = deep_chain_scene(50_000);
    ring.nodes[0].parent = Some(50_000);
    let ring_errors = ring.validate().expect_err("a long parent ring is rejected");
    assert!(
        matches!(
            ring_errors.first(),
            Some(SceneError::MaxDepthExceeded { .. })
        ),
        "expected a depth error for a long ring, got {:?}",
        ring_errors.first()
    );

    assert!(
        started.elapsed() < std::time::Duration::from_secs(30),
        "deep chains must fail in bounded time, not walk quadratically: {:?}",
        started.elapsed()
    );
}

#[test]
fn shallow_scenes_and_prefabs_still_resolve() {
    // A legal ten-level declared scene chain is untouched by the cap.
    let mut scene = SceneFile::new(SceneKind::Scene);
    let root = scene.add_root("root");
    let mut parent = root;
    for level in 1..10 {
        parent = scene.add_child(parent, format!("level{level}"));
    }
    assert!(scene.validate().is_ok(), "ten levels stay under the cap");
    let resolved = scene
        .resolve(scene_guid(), &PrefabLibrary::new())
        .expect("a ten-level scene resolves");
    assert_eq!(resolved.nodes.len(), 10);
    assert!(resolved.warnings.is_empty(), "{:?}", resolved.warnings);

    // Ten nested prefabs: each root's child instances the next file.
    const LEVELS: usize = 10;
    let guids: Vec<colina_engine::AssetGuid> = (0..LEVELS).map(generated_guid).collect();
    let mut library = PrefabLibrary::new();
    for (index, &asset) in guids.iter().enumerate() {
        let mut prefab = SceneFile::new(SceneKind::Prefab);
        let prefab_root = prefab.add_root(format!("P{index}"));
        if index + 1 < LEVELS {
            let child = prefab.add_child(prefab_root, format!("P{index}Child"));
            prefab.node_mut(child).expect("child").prefab =
                Some(prefab_ref(&guids[index + 1].to_string(), vec![]));
        }
        library
            .insert(asset, prefab)
            .expect("shallow prefab inserts");
    }
    let mut scene = SceneFile::new(SceneKind::Scene);
    let root = scene.add_root("Root");
    let instance = scene.add_child(root, "DeepInstance");
    scene.node_mut(instance).expect("instance").prefab =
        Some(prefab_ref(&guids[0].to_string(), vec![]));
    let resolved = scene
        .resolve(scene_guid(), &library)
        .expect("ten nested prefabs resolve");
    assert!(resolved.warnings.is_empty(), "{:?}", resolved.warnings);
    assert_eq!(
        resolved.nodes.len(),
        2 + (LEVELS - 1),
        "scene root + instance + one node per nested prefab below the first"
    );
}

fn generated_guid(index: usize) -> colina_engine::AssetGuid {
    colina_engine::AssetGuid::from_u128(0x018f_0000_0000_7000_8000_0000_0000_0000 + index as u128)
}

#[test]
fn deep_prefab_nesting_degrades_to_bounded_placeholder() {
    const LEVELS: usize = 600;
    let guids: Vec<colina_engine::AssetGuid> = (0..LEVELS).map(generated_guid).collect();
    let mut library = PrefabLibrary::new();
    for (index, &asset) in guids.iter().enumerate() {
        let mut prefab = SceneFile::new(SceneKind::Prefab);
        let prefab_root = prefab.add_root(format!("P{index}"));
        if index + 1 < LEVELS {
            let child = prefab.add_child(prefab_root, format!("P{index}Child"));
            prefab.node_mut(child).expect("child").prefab =
                Some(prefab_ref(&guids[index + 1].to_string(), vec![]));
        }
        library.insert(asset, prefab).expect("prefab inserts");
    }
    let mut scene = SceneFile::new(SceneKind::Scene);
    let root = scene.add_root("Root");
    let instance = scene.add_child(root, "DeepInstance");
    scene.node_mut(instance).expect("instance").prefab =
        Some(prefab_ref(&guids[0].to_string(), vec![]));

    let resolved = scene
        .resolve(scene_guid(), &library)
        .expect("deep prefab nesting degrades, never aborts");
    assert!(
        resolved.warnings.iter().any(|warning| matches!(
            warning,
            SceneWarning::ResolveDepthExceeded { depth, .. } if *depth >= MAX_RESOLVED_DEPTH
        )),
        "expected a depth warning, got {:?}",
        resolved.warnings
    );
    assert!(
        resolved.nodes.len() <= MAX_RESOLVED_DEPTH / 2 + 4,
        "depth degradation must keep the node count bounded, got {}",
        resolved.nodes.len()
    );
}
