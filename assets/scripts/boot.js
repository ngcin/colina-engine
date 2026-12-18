// colina boot script — runs on the QuickJS runtime VM.
//
// The `engine.*` table is installed by the binding layer (crates/binding).
// Scripts are plain ES2020; no engine internals leak through this surface.
//
//   engine.spawn(kind, x, y) -> entity id   (kind: "player" | "monster")
//   engine.kill(id)
//   engine.count(kind) -> number
//   engine.log(msg)
//   engine.rand(domain, key) -> number in [0, 1)
//   engine.tick() -> number
//   engine.positions() -> [x, y, id]   (read-only Float64Array views; id matches engine.spawn)
//   Call it again after a structural change; the old views are stale and throw.
//   Date is disabled (constructor and now); use engine.tick() for simulation time.
//
// Declarative game state (stored by the engine, part of the state digest;
// a hot reload keeps a field's value while its name and type survive):
//
//   const S = engine.state.declare({ gold: 0, level: 0, muted: false });
//   S.gold += 1;                     // number / boolean / string accessors
//
// The panel layer (a host draws it over the world; it enters no state hash):
//
//   engine.ui.panel(parent, style) -> node id
//   engine.ui.label(parent, style, content) -> node id
//   engine.ui.image(parent, style, image) -> node id
//   engine.ui.patch(node, style)   engine.ui.text(node, content)
//   engine.ui.setImage(node, image)   engine.ui.remove(node)
//
// `parent` 0 is the viewport. The tree belongs to the running script: build it
// at the top level, since a project script is evaluated without `init`.
//
// Frame animation. A clip is named by its project-relative path; `id` is the
// entity id `engine.spawn` returned (any sprite can be driven, components and
// all):
//
//   engine.anim.play(id, "anims/hero-walk.clip") -> bool   // from the first frame
//   engine.anim.pause(id) -> bool   engine.anim.resume(id) -> bool
//   engine.anim.frame(id) -> number        // -1 without a loaded clip
//   engine.anim.finished(id) -> bool       // true once an `once` clip ended
//
// A wrong id or an unknown key answers false and is logged; nothing throws.
//
// Camera (display only; the host applies the last target of a frame):
//
//   engine.camera.set(x, y, zoom?) -> bool   // centre, optional zoom
//
// A bad centre or zoom answers false and is logged; the camera is unchanged.
//
// Collision (queries read the world; they never change it):
//
//   engine.collider(id, shape, a?, b?) -> bool   // "box": width, height; "circle": radius; "none"
//   engine.overlaps() -> number[]               // flat pairs of entity ids, two per pair
//   engine.overlaps_with(id) -> number[]        // overlapping ids, ascending order
//
// A value a collider cannot take answers false and is logged; wrong argument
// types throw, and a query past the 4096-pair cap throws.
//
// Per-entity user components. Declare a schema once at the top level, attach
// it to an entity, then read or write fields by name (values are number,
// boolean or string; an unreadable field answers null):
//
//   engine.user.declare("hero", { score: 0, alive: true });
//   engine.user.attach(id, "hero", { score: 5 }) -> bool   // values optional, merges
//   engine.user.detach(id, "hero") -> bool   engine.user.has(id, "hero") -> bool
//   engine.user.get(id, "hero", "score") -> value | null
//   engine.user.set(id, "hero", "score", 7) -> bool
//
// Wrong argument types throw; a value the engine refuses answers false and
// is logged.
//
// Swarm (bulk spawn and recycle; a profile node carries SwarmProfile):
//
//   engine.swarm.spawn(profileId, team, count, x, y, cols?, gap?) -> bool
//   engine.swarm.recycle(team?) -> bool
//   engine.swarm.stats() -> { live, beats, unresolved, candidate_tests, dropped }
//
// Wrong argument types throw; a value the engine refuses answers false and
// is logged.
//
// Swarm statuses, batch primitives and the script event ring:
//
//   engine.swarm.state(slot, values?) -> bool
//   engine.swarm.apply(filter, slot, ticks) -> number
//   engine.swarm.clear(filter, slot?) -> number
//   engine.swarm.hit(filter, { damage, pct, damageType, by, byTeam }) -> number
//   engine.swarm.heal(filter, { damage, pct }) -> number
//   engine.swarm.query(filter) -> { count, hp, x, y }
//   engine.swarm.densest(team, radius) -> { x, y, count }
//   engine.swarm.events(cursor?) -> { events, next, dropped }
//   engine.swarm.profile(id) -> object | null
//   engine.swarm.lineage(id) -> number[]
//
// A filter is a plain object { team, profile?, lineage?, circles?, cap? };
// status values take speed / damage / attackRate / reach / armor. Wrong
// argument types throw; a refused value answers 0 / false (or an all-zero
// object) and is logged.
//
// Entity and data-plane queries:
//
//   engine.node(id) -> { x, y }                       // zeroes when unknown
//   engine.exists(ids) -> boolean[]                   // one flag per id
//   engine.state.extend(defaults) -> frozen view      // keeps current values
//   engine.user.raw(id, schema) -> object | null      // ignores declarations
//   engine.user.find(schema, field, value) -> number[]
//
// Wrong argument types throw; a missing entity or block answers null or zeros.

let tick = 0;
const state = engine.state.declare({ ticks: 0, spawned: 0 });

function init() {
    engine.log("boot.js: init");
    engine.spawn("player", 640, 360);
    for (let i = 0; i < 60; i++) {
        engine.spawn("monster", (i * 53) % 1280, (i * 97) % 720);
    }
}

function update(dt) {
    tick += 1;
    state.ticks = tick;
    if (tick === 180) {
        engine.log("t=3s monsters=" + engine.count("monster"));
    }
    if (tick % 240 === 0) {
        // trickle in new monsters from script space; the draw is addressed by
        // the current engine tick, so it depends on nothing but (seed, tick)
        const k = engine.tick();
        state.spawned = state.spawned + 1;
        engine.spawn("monster", engine.rand("spawn.x", k) * 1280, engine.rand("spawn.y", k) * 720);
    }
}

function report() {
    engine.log("final monsters=" + engine.count("monster"));
}
