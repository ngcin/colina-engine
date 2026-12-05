//! Identity contract: authoring ids, order serials, runtime handles.
//!
//! Three namespaces stay separate: authoring data uses `(AssetGuid, local_id)`,
//! the runtime uses `bevy_ecs::Entity` (never serialized), and scripts see an
//! opaque [`EntityId`] that resolves to `None` once the entity is gone.
//!
//! [`EntityHandle`] joins the authoring and runtime namespaces for host
//! selections: scene-file nodes answer with their file id, generated entities
//! with their generational id.

use bevy_ecs::prelude::*;
use schemars::JsonSchema;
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

    /// Allocator restored to `next`; a world snapshot copies the high-water
    /// mark so both worlds hand out the same serials afterwards.
    pub fn with_next(next: u64) -> Self {
        Self { next }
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
///
/// The raw bits travel as one integer; a host payload inlines the `bigint`
/// widening because a u64 can leave the JavaScript safe integer range.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
#[serde(transparent)]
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

/// A selection handle that survives a round trip through host text: either a
/// node declared by an open scene file or a generated runtime entity.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum EntityHandle {
    /// A node declared in the open scene file: its file-local node id
    /// (`ResolvedNode::source_id`).
    Local(u32),
    /// A generated entity: the generational entity id.
    Runtime(EntityId),
}

impl EntityHandle {
    /// Canonical text shared with hosts: `local:<id>` / `entity:<bits>`.
    pub fn to_text(self) -> String {
        match self {
            Self::Local(id) => format!("local:{id}"),
            Self::Runtime(entity_id) => format!("entity:{}", entity_id.bits()),
        }
    }

    /// Parse the canonical text; anything outside the grammar is `None`, never
    /// a panic. A bare decimal is not a handle.
    pub fn parse(text: &str) -> Option<Self> {
        // No trimming: surrounding whitespace is outside the grammar.
        let (prefix, digits) = text.split_once(':')?;
        match prefix {
            "local" => parse_decimals(digits, 10)
                .and_then(|value| u32::try_from(value).ok())
                .map(Self::Local),
            // `EntityId` keeps the raw bits: an out-of-range id still round-trips
            // as text and simply resolves to no live entity later.
            "entity" => parse_decimals(digits, 20).map(|bits| Self::Runtime(EntityId(bits))),
            _ => None,
        }
    }
}

/// 1–`max_digits` ASCII decimals, no leading zero (a lone `0` is fine); the
/// `checked` arithmetic rejects values above `u64::MAX`.
fn parse_decimals(digits: &str, max_digits: usize) -> Option<u64> {
    let bytes = digits.as_bytes();
    if bytes.is_empty() || bytes.len() > max_digits {
        return None;
    }
    if bytes.len() > 1 && bytes[0] == b'0' {
        return None;
    }
    let mut value: u64 = 0;
    for &byte in bytes {
        if !byte.is_ascii_digit() {
            return None;
        }
        value = value.checked_mul(10)?.checked_add(u64::from(byte - b'0'))?;
    }
    Some(value)
}
