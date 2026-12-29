//! Whole-world snapshot for a play session.
//!
//! [`EngineWorld::snapshot_world`] copies the audited simulation state into a
//! fresh world: every entity that is not a resource or an observer, the
//! component set the state digest covers, the `ChildOf` links in source
//! `Children` order and the scalar resources a simulation run reads. Raw entity
//! numbers are not preserved — bevy resources and observers are entities, so a
//! copy renumbers everything anyway, and an `entity:` handle only resolves
//! inside the world that minted it. `local:` handles travel with the authoring
//! metadata.
//!
//! The copy list mirrors the digest's component table. The alignment is checked
//! at run time and a source component outside the list degrades to
//! [`StateHashError::UncoveredComponent`] (red text, no panic) instead of a
//! copy the digest cannot vouch for.

use std::any::TypeId;
use std::collections::{BTreeMap, BTreeSet};

use bevy_ecs::component::ComponentId;
use bevy_ecs::prelude::*;

use crate::anim::Animator;
use crate::assets::SpriteTexture;
use crate::components::{
    Collider, CollisionCells, CollisionLayer, Health, Hitbox, Monster, Player, SpriteAnchor,
    SpriteColor, SpriteRect, SwarmMember, SwarmProfile, SwarmStatus, SwarmTally, SwarmVariant,
    Team, TerrainCells, TerrainLayer, TileCells, TileLayer, Tilemap, UserFields, Velocity,
    WorldWrap,
};
use crate::identity::{OrderSerial, OrderSerialAllocator};
use crate::layers::{LayerMask, VisibilityLayer};
use crate::ordering::RenderOrder;
use crate::rng::{SimRng, SimTick};
use crate::scene_runtime::SceneNodeMeta;
use crate::script_state::ScriptState;
use crate::sim::SimTime;
use crate::state_hash::{audited_entities, hashed_components, StateHashError};
use crate::swarm::SwarmStatusDefs;
use crate::transform::{GlobalTransform, LocalTransform};
use crate::user::UserSchemas;
use crate::world::{EngineWorld, LocalIdAllocator, SpawnCounter};

type CopyFn = fn(&World, &mut World, Entity, Entity);

struct CopyEntry {
    type_id: TypeId,
    copy: CopyFn,
}

/// Clone one component when the source entity carries it.
fn copy_component<T: Component + Clone>(
    source: &World,
    target: &mut World,
    from: Entity,
    to: Entity,
) {
    if let Some(value) = source.get::<T>(from) {
        target.entity_mut(to).insert(value.clone());
    }
}

const fn copy_entry<T: Component + Clone>() -> CopyEntry {
    CopyEntry {
        type_id: TypeId::of::<T>(),
        copy: copy_component::<T>,
    }
}

/// Components copied value by value. It is the digest's component table plus
/// the authoring metadata, minus `ChildOf`: links are rebuilt from `Children`
/// so their order survives, and `Children` itself is derived by bevy.
const COPY_TABLE: [CopyEntry; 32] = [
    copy_entry::<LocalTransform>(),
    copy_entry::<GlobalTransform>(),
    copy_entry::<SpriteRect>(),
    copy_entry::<Team>(),
    copy_entry::<Health>(),
    copy_entry::<Velocity>(),
    copy_entry::<RenderOrder>(),
    copy_entry::<VisibilityLayer>(),
    copy_entry::<OrderSerial>(),
    copy_entry::<Player>(),
    copy_entry::<Monster>(),
    copy_entry::<Hitbox>(),
    copy_entry::<SceneNodeMeta>(),
    copy_entry::<SpriteTexture>(),
    copy_entry::<Animator>(),
    copy_entry::<SpriteAnchor>(),
    copy_entry::<Collider>(),
    copy_entry::<UserFields>(),
    copy_entry::<SpriteColor>(),
    copy_entry::<WorldWrap>(),
    copy_entry::<SwarmProfile>(),
    copy_entry::<SwarmMember>(),
    copy_entry::<SwarmTally>(),
    copy_entry::<SwarmVariant>(),
    copy_entry::<SwarmStatus>(),
    copy_entry::<Tilemap>(),
    copy_entry::<TileLayer>(),
    copy_entry::<TileCells>(),
    copy_entry::<CollisionLayer>(),
    copy_entry::<CollisionCells>(),
    copy_entry::<TerrainLayer>(),
    copy_entry::<TerrainCells>(),
];

impl EngineWorld {
    /// Copy of the audited simulation state for a play session.
    ///
    /// The copy has its own raw entity numbers and the same seed, built-in
    /// observers and simulation schedule. Component values, `ChildOf` links in
    /// `Children` order, the scalar resources (`SimTick`, `SimRng`, `SimTime`,
    /// `OrderSerialAllocator`, `LocalIdAllocator`, `SpawnCounter`, `LayerMask`,
    /// `ScriptState`, `UserSchemas`, `SwarmStatusDefs`) and the export-base document are carried
    /// over; the column store is rebuilt once from the copy. `ScriptLog` and
    /// `StructureRev` stay with the host and the copy respectively.
    ///
    /// The per-entity name is `snapshot_world` because the per-entity pick
    /// read already owns `snapshot`.
    pub fn snapshot_world(&self) -> Result<EngineWorld, StateHashError> {
        let source = self.world();
        let copy_ids = copy_component_ids(source);
        check_copy_table(source, &copy_ids)?;
        let entities = audited_entities(source);
        audit_copy_components(source, &entities, &copy_ids)?;

        let mut target = EngineWorld::with_seed(self.seed());
        {
            let target_world = target.world_mut();
            let mut map: BTreeMap<Entity, Entity> = BTreeMap::new();
            for entity in &entities {
                map.insert(*entity, target_world.spawn_empty().id());
            }
            for (from, to) in &map {
                for entry in &COPY_TABLE {
                    (entry.copy)(source, target_world, *from, *to);
                }
            }
            copy_children(source, target_world, &map);
            copy_resources(source, target_world);
        }
        target.set_scene_source(self.scene_source().cloned(), self.scene_asset());
        target.refresh_sprites();
        Ok(target)
    }
}

/// Component ids the copy can carry: the copy table plus the relationship pair
/// it rebuilds itself instead of copying.
fn copy_component_ids(world: &World) -> BTreeSet<ComponentId> {
    let components = world.components();
    COPY_TABLE
        .iter()
        .map(|entry| entry.type_id)
        .chain([TypeId::of::<ChildOf>(), TypeId::of::<Children>()])
        .filter_map(|type_id| components.get_id(type_id))
        .collect()
}

/// Reject a component table entry with no copy path: a later registration must
/// not end up in the digest while the snapshot silently drops it.
fn check_copy_table(world: &World, copy_ids: &BTreeSet<ComponentId>) -> Result<(), StateHashError> {
    let ids: Vec<ComponentId> = hashed_components()
        .filter_map(|(_, type_id)| world.components().get_id(type_id))
        .filter(|id| !copy_ids.contains(id))
        .collect();
    if ids.is_empty() {
        return Ok(());
    }
    Err(uncovered(world, ids))
}

/// Reject source components outside the copy list (one report, all ids).
fn audit_copy_components(
    world: &World,
    entities: &[Entity],
    copy_ids: &BTreeSet<ComponentId>,
) -> Result<(), StateHashError> {
    let mut seen: BTreeSet<ComponentId> = BTreeSet::new();
    for entity in entities {
        let Ok(entity_ref) = world.get_entity(*entity) else {
            return Err(StateHashError::UnkeyedEntities { count: 1 });
        };
        seen.extend(entity_ref.archetype().components().iter().copied());
    }
    let ids: Vec<ComponentId> = seen.difference(copy_ids).copied().collect();
    if ids.is_empty() {
        return Ok(());
    }
    Err(uncovered(world, ids))
}

fn uncovered(world: &World, ids: Vec<ComponentId>) -> StateHashError {
    let names = ids
        .iter()
        .map(|&id| {
            world
                .components()
                .get_name(id)
                .map_or_else(|| "<unknown>".to_owned(), |name| name.to_string())
        })
        .collect();
    StateHashError::UncoveredComponent { ids, names }
}

/// Rebuild `ChildOf` links in source `Children` order: bevy derives each
/// parent's `Children` from the links as they are inserted, and the digest
/// reads that order.
fn copy_children(source: &World, target: &mut World, map: &BTreeMap<Entity, Entity>) {
    for (from, to_parent) in map {
        let Some(children) = source.get::<Children>(*from) else {
            continue;
        };
        for child in children.iter() {
            if let Some(to_child) = map.get(&child) {
                target.entity_mut(*to_child).insert(ChildOf(*to_parent));
            }
        }
    }
}

/// Scalar resources a simulation run reads. Component copies run first: the
/// lifecycle observers already maintain `SpawnCounter` in the target, and the
/// source value has the final word.
fn copy_resources(source: &World, target: &mut World) {
    copy_resource::<SimTick>(source, target);
    copy_resource::<SimRng>(source, target);
    if let Some(time) = source.get_resource::<SimTime>() {
        target.insert_resource(SimTime {
            dt: time.dt,
            elapsed: time.elapsed,
        });
    }
    copy_resource::<OrderSerialAllocator>(source, target);
    copy_resource::<LocalIdAllocator>(source, target);
    copy_resource::<SpawnCounter>(source, target);
    copy_resource::<LayerMask>(source, target);
    copy_resource::<ScriptState>(source, target);
    copy_resource::<UserSchemas>(source, target);
    copy_resource::<SwarmStatusDefs>(source, target);
}

fn copy_resource<R: Resource + Clone>(source: &World, target: &mut World) {
    if let Some(value) = source.get_resource::<R>() {
        target.insert_resource(value.clone());
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::components::UserValue;
    use crate::state_hash::state_hash;

    #[test]
    fn the_copy_table_carries_every_hashed_component() {
        assert_eq!(
            COPY_TABLE.len(),
            32,
            "the copy table tracks the digest's component table and tagged blocks"
        );
        let mut world = EngineWorld::new();
        let entity = world.spawn_player(1.0, 2.0);
        world.world_mut().entity_mut(entity).insert((
            SwarmProfile::default(),
            SwarmMember {
                profile: 3,
                hp: 4.0,
                cooldown: 5,
            },
            SwarmTally::default(),
            SwarmVariant { base: 9 },
            SwarmStatus {
                slots: [
                    crate::components::SwarmStatusSlot {
                        state: 2,
                        expires: 100,
                    },
                    crate::components::SwarmStatusSlot::EMPTY,
                    crate::components::SwarmStatusSlot::EMPTY,
                ],
            },
        ));
        let copy_ids = copy_component_ids(world.world());
        assert_eq!(
            check_copy_table(world.world(), &copy_ids),
            Ok(()),
            "every hashed component has a copy path"
        );
    }

    #[test]
    fn snapshot_copies_the_swarm_components() {
        let profile = SwarmProfile {
            speed: 120.0,
            health: 25.0,
            damage: 3.0,
            reach: 20.0,
            attack_ticks: 6,
            radius: 4.0,
            separation: 8.0,
            sight: 512.0,
            ..SwarmProfile::DEFAULT
        };
        let member = SwarmMember {
            profile: 41,
            hp: 22.5,
            cooldown: 3,
        };
        let variant = SwarmVariant { base: 17 };
        let status = SwarmStatus {
            slots: [
                crate::components::SwarmStatusSlot {
                    state: 2,
                    expires: 40,
                },
                crate::components::SwarmStatusSlot {
                    state: 3,
                    expires: 90,
                },
                crate::components::SwarmStatusSlot::EMPTY,
            ],
        };
        let mut source = EngineWorld::with_seed(7);
        let entity = source.spawn_player(1.0, 2.0);
        source
            .world_mut()
            .entity_mut(entity)
            .insert((profile, member, variant, status));
        source
            .define_swarm_status(
                2,
                crate::swarm::SwarmStatusValues {
                    speed: 2.0,
                    damage: 1.5,
                    attack_rate: 1.0,
                    reach: 1.0,
                    armor: -1,
                },
            )
            .expect("the status defines");

        let copy = source.snapshot_world().expect("the world snapshots");
        assert_eq!(
            state_hash(copy.world()).expect("the copy hashes"),
            state_hash(source.world()).expect("the source hashes"),
            "the copy must carry all three swarm components and hash like the source"
        );
        let copied = copy
            .world()
            .iter_entities()
            .find(|entity| entity.contains::<SwarmMember>())
            .map(|entity| entity.id())
            .expect("the copy carries the member");
        assert_eq!(copy.world().get::<SwarmProfile>(copied), Some(&profile));
        assert_eq!(copy.world().get::<SwarmMember>(copied), Some(&member));
        assert_eq!(copy.world().get::<SwarmVariant>(copied), Some(&variant));
        assert_eq!(copy.world().get::<SwarmStatus>(copied), Some(&status));
        assert_eq!(
            copy.world()
                .get_resource::<SwarmStatusDefs>()
                .and_then(|defs| defs.get(2)),
            Some(crate::swarm::SwarmStatusValues {
                speed: 2.0,
                damage: 1.5,
                attack_rate: 1.0,
                reach: 1.0,
                armor: -1,
            }),
            "the status definition table travels with the copy"
        );
    }

    fn fields(score: f64) -> UserFields {
        UserFields {
            entries: BTreeMap::from([(
                "hero".into(),
                BTreeMap::from([("score".into(), UserValue::Number(score))]),
            )]),
        }
    }

    #[test]
    fn snapshot_copies_user_fields_and_the_schema_table() {
        let mut source = EngineWorld::with_seed(7);
        let parent = source.spawn_player(1.0, 2.0);
        source.world_mut().entity_mut(parent).insert(fields(3.0));
        source.world_mut().spawn((ChildOf(parent), fields(4.0)));
        source
            .set_user_schema("hero", r#"{"score": 0}"#)
            .expect("the schema declares");

        let copy = source.snapshot_world().expect("the world snapshots");
        assert_eq!(
            state_hash(copy.world()).expect("the copy hashes"),
            state_hash(source.world()).expect("the source hashes"),
            "the copy must carry the user component and hash like the source"
        );
        assert!(
            copy.world().resource::<UserSchemas>().get("hero").is_some(),
            "the schema table travels with the copy"
        );

        let parent_serial = *source
            .world()
            .get::<OrderSerial>(parent)
            .expect("the parent is keyed");
        let mut found_parent = false;
        let mut found_child = false;
        for entity in copy.world().iter_entities() {
            if entity.get::<OrderSerial>() == Some(&parent_serial) {
                assert_eq!(entity.get::<UserFields>(), Some(&fields(3.0)));
                found_parent = true;
                for child in entity
                    .get::<Children>()
                    .map(|children| children.iter().collect::<Vec<_>>())
                    .unwrap_or_default()
                {
                    if let Some(copied) = copy.world().get::<UserFields>(child) {
                        assert_eq!(copied, &fields(4.0));
                        found_child = true;
                    }
                }
            }
        }
        assert!(found_parent, "the parent survived the copy");
        assert!(found_child, "the serial-less child kept its user component");
    }
}
