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

let tick = 0;

function init() {
    engine.log("boot.js: init");
    engine.spawn("player", 640, 360);
    for (let i = 0; i < 60; i++) {
        engine.spawn("monster", (i * 53) % 1280, (i * 97) % 720);
    }
}

function update(dt) {
    tick += 1;
    if (tick === 180) {
        engine.log("t=3s monsters=" + engine.count("monster"));
    }
    if (tick % 240 === 0) {
        // trickle in new monsters from script space; the draw is addressed by
        // the current engine tick, so it depends on nothing but (seed, tick)
        const k = engine.tick();
        engine.spawn("monster", engine.rand("spawn.x", k) * 1280, engine.rand("spawn.y", k) * 720);
    }
}

function report() {
    engine.log("final monsters=" + engine.count("monster"));
}
