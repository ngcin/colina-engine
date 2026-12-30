//! Frame animation: clips, the `Animator` component and the `animate` system.
//!
//! Three things each own one part. A sprite sheet's `.meta` names its regions
//! and a `.clip` says which frames play in what order (both live in the asset
//! crate, which also resolves a clip into this module's numeric form);
//! [`Animator`] says which frame an entity shows now.
//!
//! Time is counted in simulation ticks. The phase is an integer that grows by
//! the speed every tick and the frame is a pure function of the phase: no
//! float, no platform libm, no accumulated error, so one phase is one frame on
//! every host and after every save.
//!
//! A `.ani` set names the segments of one role (`idle`, `walk`) and the clip
//! each plays; an entity binds a set and a script names its segments.
//!
//! [`ClipTable`] and [`AnimSetTable`] are host-owned like the texture slots.
//! They are asset data: they enter no digest, snapshot or save, and the host
//! reinstalls them into whichever world is active. [`Animator`] is simulation
//! state: it is hashed as a tagged block after the component table, copied
//! into a play snapshot and saved.

use bevy_ecs::prelude::*;

use crate::assets::SpriteTexture;
use crate::identity::AssetGuid;

/// Simulation tick rate: one tick is `1 / TICK_HZ` seconds and the animation
/// clock counts ticks. Bindings and hosts derive their step from it.
pub const TICK_HZ: u64 = 60;

/// Playback at real time: the phase grows by this much per tick.
const NORMAL_SPEED: u16 = 100;

/// Fastest playback, ten times real time.
pub const MAX_ANIM_SPEED: u16 = 1000;

/// Which clip an entity plays and how far it got. The five fields are the
/// whole state; the frame is derived from the phase.
#[derive(Component, Clone, Copy, Debug, PartialEq, Eq)]
pub struct Animator {
    /// The animation set whose segment names a play key is resolved against
    /// first; the nil GUID binds none, so every key is a clip path.
    pub set: AssetGuid,
    /// The clip asset; the nil GUID plays nothing.
    pub clip: AssetGuid,
    /// Playback speed in percent of real time, `0..=MAX_ANIM_SPEED`; 0 freezes.
    pub speed: u16,
    /// `false` pauses: the phase stands still.
    pub playing: bool,
    /// Playback phase in hundredths of a tick at real time.
    pub phase: u64,
}

impl Default for Animator {
    fn default() -> Self {
        Self {
            set: AssetGuid::nil(),
            clip: AssetGuid::nil(),
            speed: NORMAL_SPEED,
            playing: true,
            phase: 0,
        }
    }
}

impl Animator {
    /// `clip` from its first frame at real time.
    pub fn start(clip: AssetGuid) -> Self {
        Self {
            clip,
            ..Self::default()
        }
    }

    /// Whether `def` has run past its end at this animator's phase.
    pub fn finished(&self, def: &ClipDef) -> bool {
        def.sample(slots_at(self.phase, def.fps)).1
    }

    /// The frame of `def` this animator's phase shows.
    pub fn frame(&self, def: &ClipDef) -> usize {
        def.sample(slots_at(self.phase, def.fps)).0
    }
}

/// How a clip repeats.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LoopMode {
    /// The last frame is followed by the first.
    Loop,
    /// The clip stops on its last frame.
    Once,
    /// The clip plays forward, then back, starting and ending on frame 0.
    PingPong,
}

/// One clip in the engine's numeric form: every frame is a region of one sheet.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ClipDef {
    pub sheet: AssetGuid,
    /// Row-major region of the sheet per frame, in play order.
    pub frames: Vec<u32>,
    /// Frames per second at real time, `1..=60`.
    pub fps: u16,
    pub r#loop: LoopMode,
}

impl ClipDef {
    /// The frame `slots` frame slots into the clip, and whether the clip has
    /// run past its end (only an `once` clip ever does).
    pub fn sample(&self, slots: u128) -> (usize, bool) {
        sample(&self.frames, self.r#loop, slots)
    }
}

/// Frame slots a phase has reached: how many frame lengths fit in it.
pub fn slots_at(phase: u64, fps: u16) -> u128 {
    u128::from(phase) * u128::from(fps) / (u128::from(NORMAL_SPEED) * u128::from(TICK_HZ))
}

/// The frame index `slots` shows in a clip of `frames` frames, and whether the
/// clip ran past its end.
///
/// A clip always has at least one frame (the parser refuses an empty one); an
/// empty slice still answers frame 0 so a caller never indexes out of bounds.
pub fn sample(frames: &[u32], mode: LoopMode, slots: u128) -> (usize, bool) {
    let Some(last) = frames.len().checked_sub(1) else {
        return (0, false);
    };
    let count = frames.len() as u128;
    match mode {
        LoopMode::Loop => ((slots % count) as usize, false),
        LoopMode::Once => {
            let finished = slots >= count;
            (if finished { last } else { slots as usize }, finished)
        }
        // One frame has nothing to bounce between.
        LoopMode::PingPong if last == 0 => (0, false),
        LoopMode::PingPong => {
            let period = 2 * (count - 1);
            let position = slots % period;
            let frame = if position < count {
                position
            } else {
                period - position
            };
            (frame as usize, false)
        }
    }
}

/// One animation set in the engine's form: the segments of a role, each with
/// the clip it plays.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AnimSetDef {
    /// `(segment name, clip)`, in the order the file lists them.
    pub segments: Vec<(String, AssetGuid)>,
}

impl AnimSetDef {
    /// The clip of the segment called `name`; `None` when the set has no such
    /// segment. A set holds at most a few hundred segments and a script plays
    /// a few times a tick, so the scan is cheaper than a second index.
    pub fn clip_of(&self, name: &str) -> Option<AssetGuid> {
        self.segments
            .iter()
            .find(|(known, _)| known == name)
            .map(|(_, clip)| *clip)
    }
}

/// Animation assets keyed two ways: by GUID, sorted for lookups, and by the
/// project-relative path a script names an asset by. Shared with the sprite
/// key table in [`crate::assets`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct KeyedTable<T> {
    entries: Vec<(AssetGuid, T)>,
    /// `(path, GUID)`, sorted by path.
    paths: Vec<(String, AssetGuid)>,
}

impl<T> Default for KeyedTable<T> {
    /// Hand-written: the derived one would ask the asset type for a default.
    fn default() -> Self {
        Self {
            entries: Vec::new(),
            paths: Vec::new(),
        }
    }
}

impl<T> KeyedTable<T> {
    fn guid_index(&self, guid: AssetGuid) -> Result<usize, usize> {
        self.entries.binary_search_by(|(known, _)| known.cmp(&guid))
    }

    fn path_index(&self, path: &str) -> Result<usize, usize> {
        self.paths
            .binary_search_by(|(known, _)| known.as_str().cmp(path))
    }

    /// Add or replace one asset, keyed by its project-relative `path`. The
    /// asset and the path each lose the partner they had: an asset re-keyed
    /// under a new path is no longer found by the old one, and a path that
    /// names another asset drops that asset from the table. Every asset in
    /// the table is therefore keyed by exactly one path.
    pub(crate) fn insert(&mut self, guid: AssetGuid, path: impl Into<String>, value: T) {
        let path = path.into();
        if let Ok(index) = self.path_index(&path) {
            let displaced = self.paths[index].1;
            if displaced != guid {
                self.remove(displaced);
            }
        }
        self.paths.retain(|(_, keyed)| *keyed != guid);
        match self.path_index(&path) {
            Ok(index) => self.paths[index].1 = guid,
            Err(index) => self.paths.insert(index, (path, guid)),
        }
        match self.guid_index(guid) {
            Ok(index) => self.entries[index].1 = value,
            Err(index) => self.entries.insert(index, (guid, value)),
        }
    }

    /// Drop one asset and its path key; `false` when the table did not have it.
    pub(crate) fn remove(&mut self, guid: AssetGuid) -> bool {
        self.paths.retain(|(_, keyed)| *keyed != guid);
        match self.guid_index(guid) {
            Ok(index) => {
                self.entries.remove(index);
                true
            }
            Err(_) => false,
        }
    }

    pub(crate) fn get(&self, guid: AssetGuid) -> Option<&T> {
        self.guid_index(guid)
            .ok()
            .map(|index| &self.entries[index].1)
    }

    /// The path an asset is keyed by.
    fn path_of(&self, guid: AssetGuid) -> Option<&str> {
        self.paths
            .iter()
            .find(|(_, keyed)| *keyed == guid)
            .map(|(path, _)| path.as_str())
    }

    /// The asset a project-relative path keys.
    pub(crate) fn guid_of(&self, path: &str) -> Option<AssetGuid> {
        self.path_index(path).ok().map(|index| self.paths[index].1)
    }

    /// Every asset in path order: `(GUID, path, asset)`.
    fn iter(&self) -> impl Iterator<Item = (AssetGuid, &str, &T)> + '_ {
        self.paths.iter().map(|(path, guid)| {
            let value = self
                .get(*guid)
                .expect("a path key always names an asset in the table");
            (*guid, path.as_str(), value)
        })
    }

    pub(crate) fn len(&self) -> usize {
        self.entries.len()
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub(crate) fn clear(&mut self) {
        self.entries.clear();
        self.paths.clear();
    }
}

/// Runtime clip table: clip GUID -> resolved clip, plus the project-relative
/// path each clip is keyed by for scripts.
///
/// The host registers every clip it loaded and reinstalls the table into
/// whichever world is active, the same way it reinstalls the texture slots.
#[derive(Resource, Clone, Debug, Default, PartialEq, Eq)]
pub struct ClipTable(KeyedTable<ClipDef>);

impl ClipTable {
    pub fn new() -> Self {
        Self::default()
    }

    /// Add or replace one clip, keyed by its project-relative `path`. The
    /// clip and the path each lose the partner they had: a clip re-keyed
    /// under a new path is no longer found by the old one, and a path that
    /// names another clip drops that clip from the table.
    pub fn insert(&mut self, guid: AssetGuid, path: impl Into<String>, def: ClipDef) {
        self.0.insert(guid, path, def);
    }

    /// Drop one clip and its path key; `false` when the table did not have it.
    pub fn remove(&mut self, guid: AssetGuid) -> bool {
        self.0.remove(guid)
    }

    pub fn get(&self, guid: AssetGuid) -> Option<&ClipDef> {
        self.0.get(guid)
    }

    /// The path a clip is keyed by.
    pub fn path_of(&self, guid: AssetGuid) -> Option<&str> {
        self.0.path_of(guid)
    }

    /// The clip a project-relative path keys.
    pub fn guid_of(&self, path: &str) -> Option<AssetGuid> {
        self.0.guid_of(path)
    }

    /// Every clip in path order: `(GUID, path, clip)`.
    pub fn iter(&self) -> impl Iterator<Item = (AssetGuid, &str, &ClipDef)> + '_ {
        self.0.iter()
    }

    pub fn len(&self) -> usize {
        self.0.len()
    }

    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    pub fn clear(&mut self) {
        self.0.clear();
    }
}

/// Runtime set table: set GUID -> the segments of a role, plus the
/// project-relative path each set is keyed by for scripts. Host-owned and
/// reinstalled after a world swap exactly like [`ClipTable`]; a segment may
/// name a clip the clip table does not hold, which only makes that segment
/// unplayable (see [`crate::script::ScriptApi::api_anim_play`]).
#[derive(Resource, Clone, Debug, Default, PartialEq, Eq)]
pub struct AnimSetTable(KeyedTable<AnimSetDef>);

impl AnimSetTable {
    pub fn new() -> Self {
        Self::default()
    }

    /// Add or replace one set, keyed by its project-relative `path`, under the
    /// same one-partner rule as [`ClipTable::insert`].
    pub fn insert(&mut self, guid: AssetGuid, path: impl Into<String>, def: AnimSetDef) {
        self.0.insert(guid, path, def);
    }

    /// Drop one set and its path key; `false` when the table did not have it.
    pub fn remove(&mut self, guid: AssetGuid) -> bool {
        self.0.remove(guid)
    }

    pub fn get(&self, guid: AssetGuid) -> Option<&AnimSetDef> {
        self.0.get(guid)
    }

    /// The path a set is keyed by.
    pub fn path_of(&self, guid: AssetGuid) -> Option<&str> {
        self.0.path_of(guid)
    }

    /// The set a project-relative path keys.
    pub fn guid_of(&self, path: &str) -> Option<AssetGuid> {
        self.0.guid_of(path)
    }

    /// Every set in path order: `(GUID, path, set)`.
    pub fn iter(&self) -> impl Iterator<Item = (AssetGuid, &str, &AnimSetDef)> + '_ {
        self.0.iter()
    }

    pub fn len(&self) -> usize {
        self.0.len()
    }

    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    pub fn clear(&mut self) {
        self.0.clear();
    }
}

/// One tick of animation: advance every [`Animator`] and show its frame.
///
/// A paused animator, one without a clip and one whose clip is not in the
/// table do not move. A playing animator whose clip is loaded grows its phase
/// by its speed (an `once` clip stops growing where it ended), and an entity
/// with a [`SpriteTexture`] gets the frame's region written into it — only
/// when it differs, so a steady frame leaves the component untouched. The
/// system reads only the table and writes only the animator's own entity, so
/// the iteration order never matters.
pub fn animate(
    mut query: Query<(&mut Animator, Option<&mut SpriteTexture>)>,
    table: Res<ClipTable>,
) {
    for (mut animator, mut texture) in &mut query {
        step_animator(&mut animator, texture.as_deref_mut(), &table);
    }
}

/// Advance one animator by one tick against `table` and write the frame's
/// region into `texture` when it differs. Shared by the `animate` system and
/// the authoring world's animation-only tick, so both stay identical.
fn step_animator(animator: &mut Animator, texture: Option<&mut SpriteTexture>, table: &ClipTable) {
    let Some(def) = table.get(animator.clip) else {
        return;
    };
    if animator.playing && !(def.r#loop == LoopMode::Once && animator.finished(def)) {
        let step = u64::from(animator.speed.min(MAX_ANIM_SPEED));
        animator.phase = animator.phase.saturating_add(step);
    }
    let Some(texture) = texture else {
        return;
    };
    let target = SpriteTexture {
        guid: def.sheet,
        region: def.frames[animator.frame(def)],
    };
    if *texture != target {
        *texture = target;
    }
}

/// Run the animation step over `world` directly, outside the `Sim` schedule
/// (the authoring world's animation-only tick).
pub(crate) fn animate_world(world: &mut World) {
    world.resource_scope(|world, table: Mut<ClipTable>| {
        let mut query = world.query::<(&mut Animator, Option<&mut SpriteTexture>)>();
        for (mut animator, mut texture) in query.iter_mut(world) {
            step_animator(&mut animator, texture.as_deref_mut(), &table);
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    fn clip(fps: u16, frames: usize, mode: LoopMode) -> ClipDef {
        ClipDef {
            sheet: AssetGuid::from_u128(1),
            frames: (0..frames as u32).collect(),
            fps,
            r#loop: mode,
        }
    }

    fn sequence(def: &ClipDef, ticks: u64, speed: u16) -> Vec<usize> {
        (1..=ticks)
            .map(|tick| def.sample(slots_at(tick * u64::from(speed), def.fps)).0)
            .collect()
    }

    #[test]
    fn eight_fps_walks_six_frames_in_forty_five_ticks() {
        let walk = clip(8, 6, LoopMode::Loop);
        assert_eq!(
            sequence(&walk, 45, NORMAL_SPEED),
            [
                0, 0, 0, 0, 0, 0, 0, // ticks 1-7
                1, 1, 1, 1, 1, 1, 1, // ticks 8-14
                2, 2, 2, 2, 2, 2, 2, 2, // ticks 15-22
                3, 3, 3, 3, 3, 3, 3, // ticks 23-29
                4, 4, 4, 4, 4, 4, 4, 4, // ticks 30-37
                5, 5, 5, 5, 5, 5, 5, // ticks 38-44
                0, // tick 45: back to the first frame
            ],
            "frame lengths are 8, 7, 8, 7… ticks and one lap is exactly 45"
        );
        assert_eq!(walk.sample(0).0, 0);
    }

    #[test]
    fn once_clamps_to_the_last_frame_and_ping_pong_bounces() {
        let once = clip(8, 6, LoopMode::Once);
        assert_eq!(once.sample(5), (5, false));
        assert_eq!(
            once.sample(6),
            (5, true),
            "past the end it stays on the last frame"
        );
        assert_eq!(once.sample(1000), (5, true));

        let bounce = clip(8, 6, LoopMode::PingPong);
        let lap: Vec<usize> = (0..10).map(|slot| bounce.sample(slot).0).collect();
        assert_eq!(
            lap,
            [0, 1, 2, 3, 4, 5, 4, 3, 2, 1],
            "the period is ten frame slots"
        );
        assert_eq!(bounce.sample(10).0, 0, "and it starts over on frame 0");

        let single = clip(8, 1, LoopMode::PingPong);
        assert_eq!(
            (single.sample(0), single.sample(7)),
            ((0, false), (0, false))
        );
        assert_eq!(sample(&[], LoopMode::Loop, 3), (0, false));
    }

    #[test]
    fn speed_stretches_and_squeezes_time() {
        let walk = clip(8, 6, LoopMode::Loop);
        // Half speed: a frame lasts twice as long, so the first frame is
        // still showing at tick 14 and one lap is 90 ticks.
        assert_eq!(sequence(&walk, 14, 50), [0; 14]);
        assert_eq!(sequence(&walk, 15, 50)[14], 1);
        assert_eq!(sequence(&walk, 90, 50)[89], 0);
        // Real time at 60 fps is one frame slot a tick; top speed is ten.
        let fast = clip(60, 6, LoopMode::Loop);
        assert_eq!(sequence(&fast, 6, NORMAL_SPEED), [1, 2, 3, 4, 5, 0]);
        assert_eq!(sequence(&fast, 6, MAX_ANIM_SPEED), [4, 2, 0, 4, 2, 0]);
        // Speed 0 freezes on the current frame.
        assert_eq!(sequence(&walk, 5, 0), [0; 5]);
        // The product is computed wide: no phase can overflow it.
        assert_eq!(slots_at(u64::MAX, 60), u128::from(u64::MAX) / 100);
    }

    #[test]
    fn the_table_keys_clips_by_guid_and_by_path() {
        let mut table = ClipTable::new();
        assert!(table.is_empty());
        table.insert(
            AssetGuid::from_u128(2),
            "anims/b.clip",
            clip(8, 2, LoopMode::Loop),
        );
        table.insert(
            AssetGuid::from_u128(1),
            "anims/a.clip",
            clip(8, 6, LoopMode::Loop),
        );
        let paths: Vec<&str> = table.iter().map(|(_, path, _)| path).collect();
        assert_eq!(
            paths,
            ["anims/a.clip", "anims/b.clip"],
            "reports run in path order"
        );
        assert_eq!(table.guid_of("anims/b.clip"), Some(AssetGuid::from_u128(2)));
        assert_eq!(table.path_of(AssetGuid::from_u128(1)), Some("anims/a.clip"));
        assert_eq!(table.get(AssetGuid::nil()), None);

        // A clip that moved is keyed by its new path only; a path that now
        // names another clip keys that one only.
        table.insert(
            AssetGuid::from_u128(2),
            "anims/c.clip",
            clip(8, 3, LoopMode::Loop),
        );
        assert_eq!(table.guid_of("anims/b.clip"), None);
        assert_eq!(table.len(), 2);
        table.insert(
            AssetGuid::from_u128(3),
            "anims/c.clip",
            clip(8, 1, LoopMode::Once),
        );
        assert_eq!(table.path_of(AssetGuid::from_u128(2)), None);
        assert_eq!(
            table
                .get(AssetGuid::from_u128(3))
                .map(|def| def.frames.len()),
            Some(1)
        );
        // A path that names another clip drops the clip it named.
        assert_eq!(table.get(AssetGuid::from_u128(2)), None);
        assert_eq!(table.len(), 2);
        assert_eq!(table.iter().count(), table.len(), "one path key per clip");

        assert!(table.remove(AssetGuid::from_u128(3)));
        assert!(!table.remove(AssetGuid::from_u128(3)));
        assert_eq!(table.guid_of("anims/c.clip"), None);
        table.clear();
        assert!(table.is_empty());
    }
}
