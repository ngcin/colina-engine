// colina UI kit — installed by the binding layer before any project script.
// `button` / `number` return ordinary node ids; `hover` / `active` stay on the
// button panel, where the panel layer applies them along the hit chain.
(function () {
  const ui = engine.ui;
  const setActive = globalThis.__colina_ui_kit_active;
  const buttons = new Map();
  const numbers = new Map();
  let active = false;

  const sync = () => {
    const now = buttons.size > 0 || numbers.size > 0;
    if (now !== active) {
      active = now;
      setActive(now);
    }
  };

  const message = (error) =>
    error && error.message !== undefined ? String(error.message) : String(error);

  // Half away from zero over the decimal string; NaN / infinities read "-".
  const format = (value, decimals) => {
    if (typeof value !== "number" || !Number.isFinite(value)) return "-";
    if (value === 0) return decimals === 0 ? "0" : "0." + "0".repeat(decimals);
    const negative = value < 0;
    let text = Math.abs(value).toString();
    let exponent = 0;
    const e = text.indexOf("e");
    if (e >= 0) {
      exponent = Number(text.slice(e + 1));
      text = text.slice(0, e);
    }
    const dot = text.indexOf(".");
    const digits = dot < 0 ? text : text.slice(0, dot) + text.slice(dot + 1);
    const keep = (dot < 0 ? text.length : dot) + exponent + decimals;
    let rounded;
    if (keep <= 0) {
      rounded = keep === 0 && digits.charCodeAt(0) >= 53 ? "1" : "0";
    } else if (keep >= digits.length) {
      rounded = digits + "0".repeat(keep - digits.length);
    } else if (digits.charCodeAt(keep) < 53) {
      rounded = digits.slice(0, keep);
    } else {
      rounded = digits.slice(0, keep);
      let i = rounded.length - 1;
      while (i >= 0 && rounded[i] === "9") i -= 1;
      rounded = i < 0
        ? "1" + "0".repeat(rounded.length)
        : rounded.slice(0, i) + String.fromCharCode(rounded.charCodeAt(i) + 1) + "0".repeat(rounded.length - i - 1);
    }
    if (decimals > 0) rounded = rounded.padStart(decimals + 1, "0");
    let whole = decimals > 0 ? rounded.slice(0, rounded.length - decimals) : rounded;
    const fraction = decimals > 0 ? rounded.slice(rounded.length - decimals) : "";
    whole = whole.replace(/^0+(?=\d)/, "").replace(/\B(?=(\d{3})+(?!\d))/g, ",");
    const body = decimals > 0 ? whole + "." + fraction : whole;
    return negative && /[1-9]/.test(rounded) ? "-" + body : body;
  };

  const refresh = (entry) => {
    let value;
    try {
      value = entry.getter();
    } catch (error) {
      throw new Error("engine.ui.number: the getter threw: " + message(error));
    }
    if (typeof value !== "number") throw new Error("engine.ui.number: the getter must return a number");
    if (value === entry.value || (value !== value && entry.value !== entry.value)) return;
    entry.value = value;
    const text = format(value, entry.decimals);
    if (text === entry.text) return;
    entry.text = text;
    ui.text(entry.node, text);
  };

  // Fills the panel, painted under the label.
  const FILL = { position: "absolute", inset: [0, 0, 0, 0], width: "100%", height: "100%" };

  ui.button = function button(parent, style, text, onClick) {
    if (style === null || typeof style !== "object" || Array.isArray(style)) throw new Error("engine.ui.button: style must be an object");
    if (typeof onClick !== "function") throw new Error("engine.ui.button: onClick must be a function");
    const panel = ui.panel(parent, style.panel);
    if (style.background !== undefined) ui.image(panel, FILL, style.background);
    const label = ui.label(panel, style.label, text);
    buttons.set(panel, { label, onClick });
    sync();
    return panel;
  };

  ui.number = function number(parent, style, getter, options) {
    if (typeof getter !== "function") throw new Error("engine.ui.number: getter must be a function");
    if (options !== undefined && (options === null || typeof options !== "object" || Array.isArray(options))) throw new Error("engine.ui.number: options must be an object");
    const decimals = options === undefined || options.decimals === undefined ? 0 : options.decimals;
    if (typeof decimals !== "number" || !Number.isInteger(decimals) || decimals < 0 || decimals > 6) throw new Error("engine.ui.number: decimals must be an integer in 0..6");
    let value;
    try {
      value = getter();
    } catch (error) {
      throw new Error("engine.ui.number: the getter threw: " + message(error));
    }
    if (typeof value !== "number") throw new Error("engine.ui.number: the getter must return a number");
    const text = format(value, decimals);
    const node = ui.label(parent, style, text);
    numbers.set(node, { node, getter, decimals, value, text });
    sync();
    return node;
  };

  ui.setText = function setText(node, text) {
    const button = buttons.get(node);
    return ui.text(button === undefined ? node : button.label, text);
  };

  // Unregister before the one public remove runs.
  const remove = ui.remove;
  ui.remove = function removeNode(node) {
    const button = buttons.delete(node);
    const number = numbers.delete(node);
    if (button || number) sync();
    return remove(node);
  };

  globalThis.__colina_ui_kit_dispatch = (json, removed) => {
    if (removed !== "[]") {
      for (const id of JSON.parse(removed)) {
        buttons.delete(id);
        numbers.delete(id);
      }
      sync();
    }
    const events = JSON.parse(json);
    const errors = [];
    for (const event of events) {
      if (event.type !== "click") continue;
      for (const [panel, entry] of buttons) {
        if (event.path.indexOf(panel) < 0) continue;
        try {
          entry.onClick();
        } catch (error) {
          errors.push("engine.ui.button: the click callback threw: " + message(error));
        }
      }
    }
    for (const entry of numbers.values()) {
      try {
        refresh(entry);
      } catch (error) {
        errors.push(message(error));
      }
    }
    if (errors.length > 0) throw new Error(errors.join("; "));
  };
})();
