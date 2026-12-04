//! Identity contract: authoring ids, order serials, runtime handles.
//!
//! Three namespaces stay separate: authoring data uses `(AssetGuid, local_id)`,
//! the runtime uses `bevy_ecs::Entity` (never serialized), and scripts see an
//! opaque [`EntityId`] that resolves to `None` once the entity is gone.

use bevy_ecs::prelude::*;
use serde::{Deserialize, Serialize};

/// Stable asset identity: UUID v7 in authoring data, never a runtime entity id.
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
#[serde(transparent)]
pub struct AssetGuid(pub uuid::Uuid);

impl AssetGuid {
    pub fn nil() -> Self {
        Self(uuid::Uuid::nil())
    }

    pub fn from_u128(v: u128) -> Self {
        Self(uuid::Uuid::from_u128(v))
    }

    pub fn parse(s: &str) -> Result<Self, uuid::Error> {
        uuid::Uuid::parse_str(s).map(Self)
    }

    pub fn as_uuid(&self) -> uuid::Uuid {
        self.0
    }
}

impl std::fmt::Display for AssetGuid {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.0)
    }
}

/// Authoring-space node identity: asset GUID + file-local node id.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct AuthoringId {
    pub asset: AssetGuid,
    pub local_id: u32,
}

/// Monotonic tie-break serial for anything that needs a stable total order
/// (render sorting, deterministic iteration, save order).
#[derive(
    Component, Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
#[serde(transparent)]
pub struct OrderSerial(pub u64);

/// Allocator for [`OrderSerial`]; lives in the world as a resource.
#[derive(Resource, Default, Debug, Clone, Copy)]
pub struct OrderSerialAllocator {
    next: u64,
}

impl OrderSerialAllocator {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn alloc(&mut self) -> OrderSerial {
        let serial = OrderSerial(self.next);
        // Saturating keeps the sequence monotonic at u64 exhaustion instead of
        // panicking; handing out duplicate serials at that point is unreachable
        // for real workloads.
        self.next = self.next.saturating_add(1);
        serial
    }

    pub fn next_value(&self) -> u64 {
        self.next
    }
}

/// Opaque runtime handle exposed to scripts. `None`/`Err` once stale.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct EntityId(u64);

impl EntityId {
    pub fn from_entity(entity: bevy_ecs::entity::Entity) -> Self {
        Self(entity.to_bits())
    }

    pub fn from_bits(bits: u64) -> Option<Self> {
        bevy_ecs::entity::Entity::try_from_bits(bits).map(|_| Self(bits))
    }

    pub fn bits(self) -> u64 {
        self.0
    }

    pub fn to_entity(self) -> Option<bevy_ecs::entity::Entity> {
        bevy_ecs::entity::Entity::try_from_bits(self.0)
    }
}
