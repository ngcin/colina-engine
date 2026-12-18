//! Ordinary node and user-data query primitives: node positions, liveness
//! batches, raw user blocks and user-value search.

use std::collections::BTreeMap;

use colina_engine::{
    EngineWorld, OrderSerial, OrderSerialAllocator, ScriptApi, UserFields, UserValue,
};

fn spawn_with_serial(
    world: &mut EngineWorld,
    serial: Option<u64>,
    schema: &str,
    field: &str,
    value: UserValue,
) -> i64 {
    if let Some(serial) = serial {
        let mut allocator = world.world_mut().resource_mut::<OrderSerialAllocator>();
        if allocator.next_value() <= serial {
            *allocator = OrderSerialAllocator::with_next(serial + 1);
        }
    }
    let mut spawned = world.world_mut().spawn(UserFields {
        entries: BTreeMap::from([(schema.into(), BTreeMap::from([(field.into(), value)]))]),
    });
    if let Some(serial) = serial {
        spawned.insert(OrderSerial(serial));
    }
    spawned.id().to_bits() as i64
}

#[test]
fn user_find_orders_by_serial_then_bits_and_skips_mismatches() {
    let mut world = EngineWorld::new();
    let late = spawn_with_serial(&mut world, Some(9), "hero", "score", UserValue::Number(7.0));
    let tie_first = spawn_with_serial(&mut world, Some(2), "hero", "score", UserValue::Number(7.0));
    let tie_second =
        spawn_with_serial(&mut world, Some(2), "hero", "score", UserValue::Number(7.0));
    let serial_less = spawn_with_serial(&mut world, None, "hero", "score", UserValue::Number(7.0));
    let _other_value =
        spawn_with_serial(&mut world, Some(1), "hero", "score", UserValue::Number(8.0));
    let _other_field = spawn_with_serial(&mut world, Some(2), "hero", "hp", UserValue::Number(7.0));
    let _other_schema =
        spawn_with_serial(&mut world, Some(3), "loot", "score", UserValue::Number(7.0));
    let ready = spawn_with_serial(&mut world, Some(4), "hero", "ready", UserValue::Bool(true));
    let tag = spawn_with_serial(
        &mut world,
        Some(5),
        "hero",
        "tag",
        UserValue::String("run".into()),
    );

    let mut tied = [tie_first, tie_second];
    tied.sort_unstable();
    let expected = vec![tied[0], tied[1], late, serial_less];
    let found = world.user_find("hero", "score", &UserValue::Number(7.0));
    assert_eq!(found, expected);
    assert_eq!(
        world.api_user_find("hero", "score", &UserValue::Number(7.0)),
        found
    );

    assert!(world
        .user_find("hero", "score", &UserValue::Number(7.5))
        .is_empty());
    assert!(world
        .user_find("hero", "missing", &UserValue::Number(7.0))
        .is_empty());
    assert!(world
        .user_find("missing", "score", &UserValue::Number(7.0))
        .is_empty());
    assert_eq!(
        world.user_find("hero", "ready", &UserValue::Bool(true)),
        vec![ready]
    );
    assert!(world
        .user_find("hero", "ready", &UserValue::Bool(false))
        .is_empty());
    assert_eq!(
        world.user_find("hero", "tag", &UserValue::String("run".into())),
        vec![tag]
    );
    assert!(world
        .user_find("hero", "tag", &UserValue::String("other".into()))
        .is_empty());
}

#[test]
fn user_raw_reads_stored_data_without_a_declaration() {
    let mut world = EngineWorld::new();
    let plain = world.spawn_monster(1.0, 2.0);
    let plain_id = plain.to_bits() as i64;
    assert_eq!(world.user_raw(plain_id, "hero"), None);
    assert_eq!(world.api_user_raw(plain_id, "hero"), None);

    let spawned = world.world_mut().spawn(UserFields {
        entries: BTreeMap::from([(
            "hero".into(),
            BTreeMap::from([
                ("score".into(), UserValue::Number(12.5)),
                ("alive".into(), UserValue::Bool(true)),
                ("name".into(), UserValue::String("run".into())),
            ]),
        )]),
    });
    let raw_entity = spawned.id();
    let raw_id = raw_entity.to_bits() as i64;

    let raw = world.user_raw(raw_id, "hero").expect("stored block reads");
    let object: serde_json::Value = serde_json::from_str(&raw).expect("raw is JSON");
    assert_eq!(object["score"], 12.5);
    assert_eq!(object["alive"], true);
    assert_eq!(object["name"], "run");
    assert_eq!(object.as_object().expect("object").len(), 3);
    assert_eq!(world.user_raw(raw_id, "missing"), None);
    assert_eq!(world.api_user_raw(raw_id, "hero"), Some(raw.clone()));

    world
        .set_user_schema("hero", r#"{"score": "text"}"#)
        .expect("a conflicting declaration installs");
    assert_eq!(
        world.user_raw(raw_id, "hero"),
        Some(raw),
        "the raw read ignores the declaration"
    );

    assert_eq!(world.user_raw(0, "hero"), None);
    world.kill(raw_id);
    assert_eq!(world.user_raw(raw_id, "hero"), None);
}

#[test]
fn node_position_and_exist_follow_liveness() {
    let mut world = EngineWorld::new();
    let hero = world.spawn_player(12.5, -4.0);
    let hero_id = hero.to_bits() as i64;
    let monster = world.spawn_monster(3.0, 8.0);
    let monster_id = monster.to_bits() as i64;
    let dead = world.spawn_monster(1.0, 1.0);
    let dead_id = dead.to_bits() as i64;
    world.kill(dead_id);
    let bare = world.world_mut().spawn_empty().id();
    let bare_id = bare.to_bits() as i64;

    assert_eq!(world.node_position(hero_id), Some((12.5, -4.0)));
    assert_eq!(world.node_position(monster_id), Some((3.0, 8.0)));
    assert_eq!(world.node_position(dead_id), None);
    assert_eq!(world.node_position(0), None);
    assert_eq!(world.node_position(-7), None);
    assert_eq!(world.node_position(bare_id), None, "no global transform");
    assert_eq!(world.api_node(hero_id), Some((12.5, -4.0)));
    assert_eq!(world.api_node(0), None);

    let flags = world.entities_exist(&[hero_id, dead_id, 0, bare_id, monster_id, -1]);
    assert_eq!(flags, vec![true, false, false, true, true, false]);
    assert_eq!(world.entities_exist(&[]), Vec::<bool>::new());
    assert_eq!(world.api_exists(&[dead_id, monster_id]), vec![false, true]);
}
