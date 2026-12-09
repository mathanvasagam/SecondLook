// One state store for the app: get, set (a shallow patch), subscribe (called after every set whose keys it watches).
// Device preferences (theme, text size, sound, this device's display name) live in localStorage under "lv.ui."; rule levels, snoozes,
// camera names and consent records are kept by the service.

import { liveMutes } from "./lib/model.js";

export function createStore(initial = {}) {
  let state = { ...initial };
  const subs = new Set();
  return {
    get: () => state,
    set(patch) {
      const changed = Object.keys(patch).filter((k) => state[k] !== patch[k]);
      if (!changed.length) return;
      state = { ...state, ...patch };
      for (const s of [...subs]) if (!s.keys || s.keys.some((k) => changed.includes(k))) s.fn(state, changed);
    },
    /** fn(state, changedKeys); keys: only call when one of them changed. Returns the unsubscribe function. */
    subscribe(fn, keys = null) {
      const s = { fn, keys };
      subs.add(s);
      return () => subs.delete(s);
    },
  };
}

export const prefs = {
  get(k, dflt = null) {
    try { const v = localStorage.getItem(`lv.ui.${k}`); return v == null ? dflt : JSON.parse(v); } catch (e) { return dflt; }
  },
  set(k, v) {
    try { localStorage.setItem(`lv.ui.${k}`, JSON.stringify(v)); } catch (e) { /* private mode: not kept */ }
  },
};

/** The initial state of the app. */
export function initialState() {
  return {
    auth: "unknown",          // "unknown" | "in" | "out"
    status: null,             // GET /api/c/status
    controlReach: true,       // the control service answered the last poll
    liveReach: { ok: false, why: "" },      // the live service through the proxy: ok, or why not ("notrunning", "network", ...)
    state: null,              // the live state (/live/api/state, then the events socket's state messages)
    model: null,              // lib/model.js applyEvent output
    history: null,            // Activity: alerts from the history
    notify: null,             // GET notify/settings
    route: { name: "home", sub: "", query: {} },
    online: typeof navigator === "undefined" ? true : navigator.onLine,
    levels: prefs.get("levels", {}),      // only for a service without per-rule levels (POST rules/level answers 404)
    slots: null,              // GET cameras (camera slots 0-3) as lib/model.js slotList, or null on a one-camera service
    cam: 0,                   // the camera slot Rules and the composer act on
    camState: null,           // {cam, watch, faces}: the state of slot `cam` when it is not 0 (state?cam=<slot>)
    deviceName: prefs.get("deviceName", ""),      // shown when this device acknowledges an alert ("Anna is handling it")
    camNames: prefs.get("camNames", {}),
    removed: prefs.get("removed", []),
    mutes: liveMutes(prefs.get("mutes", {}), Date.now()),      // per-alert mutes of this device, kept across reloads
  };
}
