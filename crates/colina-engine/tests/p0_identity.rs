//! Identity red tests: order serials, authoring ids, asset GUIDs, stale handles.
//!
//! These pin the identity contract from 01-Foundation §2; runtime `Entity`
//! handles must never leak into authoring data and stale handles must fail soft.

use std::collections::BTreeSet;

use colina_engine::identity::{AssetGuid, AuthoringId, EntityId, OrderSerialAllocator};
use colina_engine::EngineWorld;

const ASSET: &str = "018f0c2e-4a51-7b3c-9d5e-1f2a3b4c5d6e";

#[test]
fn order_serial_allocator_is_unique_and_monotonic() {
    let mut alloc = OrderSerialAllocator::new();
    let start = alloc.next_value();

    let mut seen = BTreeSet::new();
    let mut prev = None;
    for _ in 0..64 {
        let serial = alloc.alloc();
        assert!(
            seen.insert(serial),
            "order serial {serial:?} was handed out twice"
        );
        if let Some(prev) = prev {
            assert!(
                serial > prev,
                "order serials must increase: {prev:?} -> {serial:?}"
            );
        }
        prev = Some(serial);
    }

    assert_eq!(
        alloc.next_value(),
        start + 64,
        "one alloc must consume exactly one serial"
    );
}

#[test]
fn authoring_id_json_roundtrip() {
    let id = AuthoringId {
        asset: AssetGuid::parse(ASSET).expect("fixed guid parses"),
        local_id: 42,
    };

    let json = serde_json::to_string(&id).expect("serialize authoring id");
    assert!(
        json.contains("\"asset\""),
        "authoring id keeps the asset field"
    );
    assert!(
        json.contains("\"local_id\":42"),
        "authoring id keeps the local id"
    );

    let back: AuthoringId = serde_json::from_str(&json).expect("deserialize authoring id");
    assert_eq!(back, id);
}

#[test]
fn asset_guid_parse_and_display() {
    let guid = AssetGuid::parse(ASSET).expect("fixed guid parses");
    assert_eq!(
        guid.to_string(),
        ASSET,
        "display is the canonical hyphenated form"
    );
    assert_eq!(
        guid.as_uuid(),
        uuid::uuid!("018f0c2e-4a51-7b3c-9d5e-1f2a3b4c5d6e")
    );

    assert_eq!(AssetGuid::nil(), AssetGuid(uuid::Uuid::nil()));
    assert_eq!(AssetGuid::from_u128(7).as_uuid(), uuid::Uuid::from_u128(7));
    assert!(AssetGuid::parse("not-a-uuid").is_err());
}

#[test]
fn entity_id_rejects_stale_handle() {
    let mut world = EngineWorld::new();
    let entity = world.spawn_monster(10.0, 20.0);
    let id = EntityId::from_entity(entity);

    assert_eq!(id.bits(), entity.to_bits());
    assert_eq!(id.to_entity(), Some(entity));

    world.world_mut().entity_mut(entity).despawn();

    let resolved = id.to_entity();
    assert!(
        resolved.is_none_or(|stale| world.world().get_entity(stale).is_err()),
        "stale EntityId must not resolve to a live entity"
    );
    assert!(
        EntityId::from_bits(id.bits()).is_some(),
        "the opaque bits stay decodable after despawn"
    );
}
