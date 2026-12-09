// The two APIs of the app, both on this origin: the control API (/api/c/*, session cookie + X-LV-CSRF on POST, as app.js) and the
// live service through the control proxy (/live/api/*; 503 {state} while it is not running, 503 {detail} for a feature off there). Errors carry the status and the body;
// a 401 anywhere means this device's session ended.
import { liveAllowed, liveFailure, browserZone } from "./lib/model.js";

export class ApiError extends Error {
  constructor(status, message, body, kind = "") { super(message); this.status = status; this.body = body || {}; this.kind = kind; }
  /** A 503 of the live service itself: the feature is switched off there (the service is up). */
  get off() { return this.kind === "off"; }
}

let csrf = "";
let hooks = { signedOut: () => {}, liveDown: () => {}, liveUp: () => {}, controlReach: () => {} };
export const setHooks = (h) => { hooks = { ...hooks, ...h }; };
export const setCsrf = (t) => { if (t) csrf = t; };
export const getCsrf = () => csrf;
/** The live service answered (an events state message): clears a "can't reach" banner. */
export const liveUp = () => hooks.liveUp();

async function readJson(r) {
  try { return await r.json(); } catch (e) { return null; }
}

async function refreshCsrf() {
  try { const j = await ctl("me"); if (j.csrf) csrf = j.csrf; } catch (e) { /* signed out: the POST answers 401 */ }
}

/** Control API: ctl("status"), ctl("start", {minutes: 60}). A body makes it a POST. */
export async function ctl(path, body, { retried = false } = {}) {
  const post = body !== undefined;
  if (post && !csrf && path !== "login" && path !== "pair/claim") await refreshCsrf();
  const headers = { Accept: "application/json" };
  if (post) { headers["Content-Type"] = "application/json"; headers["X-LV-CSRF"] = csrf; }
  const signal = !post && typeof AbortSignal !== "undefined" && AbortSignal.timeout ? AbortSignal.timeout(15000) : undefined;
  let r;
  try {
    r = await fetch(`/api/c/${path}`, { method: post ? "POST" : "GET", headers, credentials: "same-origin", cache: "no-store",
      body: post ? JSON.stringify(body || {}) : undefined, signal });
  } catch (e) {
    hooks.controlReach(false);
    throw new ApiError(0, "Can't reach the service. Check the connection.");
  }
  hooks.controlReach(true);
  const j = await readJson(r);
  if (r.status === 403 && post && !retried && path !== "login") {      // a stale token: fetch the session's token and try once more
    csrf = "";
    await refreshCsrf();
    if (csrf) return ctl(path, body, { retried: true });
  }
  if (r.status === 401 && path !== "login" && path !== "pair/claim") hooks.signedOut();
  if (!r.ok) throw new ApiError(r.status, (j && (j.detail || j.error || j.message)) || `${r.status}`, j);
  if (j && j.csrf) csrf = j.csrf;
  return j || {};
}

/** The URL of a live resource for <img src> and links: liveUrl("frame.jpg"); a live absolute path ("/api/history/...") is mapped. */
export function liveUrl(path) {
  const p = String(path || "");
  if (p.startsWith("/live/api/")) return p;
  if (p.startsWith("/api/")) return `/live${p}`;
  return `/live/api/${p.replace(/^\/+/, "")}`;
}

/** Live API through the proxy: live("state"), live("rules/remove", {body: {label}}), live("routines?id=x", {method: "DELETE"}).
 * raw: return the Response (blobs, CSV). */
export async function live(path, { body, method, raw = false, timeoutMs = 30000, retried = false } = {}) {
  if (!liveAllowed(path)) throw new ApiError(404, `not an allowed live route: ${path}`);
  const m = method || (body !== undefined ? "POST" : "GET");
  const headers = { Accept: raw ? "*/*" : "application/json" };
  const zone = browserZone();      // the IANA name the live service expects (never the numeric offset: it is not a zone)
  if (zone) headers["X-LV-TZ"] = zone;
  if (m !== "GET") {
    if (!csrf) await refreshCsrf();
    headers["X-LV-CSRF"] = csrf;
    if (body !== undefined) headers["Content-Type"] = "application/json";
  }
  const signal = typeof AbortSignal !== "undefined" && AbortSignal.timeout ? AbortSignal.timeout(timeoutMs) : undefined;
  let r;
  try {
    r = await fetch(liveUrl(path), { method: m, headers, credentials: "same-origin", cache: "no-store",
      body: body !== undefined ? JSON.stringify(body) : undefined, signal });
  } catch (e) {
    hooks.liveDown("network");
    throw new ApiError(0, "Can't reach the service. Check the connection.");
  }
  if (r.status === 401) { hooks.signedOut(); throw new ApiError(401, "Your session ended. Sign in again."); }
  if (r.status === 403 && m !== "GET" && !retried) {      // stale CSRF token: refresh once and retry (as ctl does)
    csrf = "";
    await refreshCsrf();
    if (csrf) return live(path, { body, method, raw, timeoutMs, retried: true });
  }
  const failure = liveFailure(r.status, null);
  if (failure) {
    const j = await readJson(r);
    const kind = liveFailure(r.status, j);
    if (kind === "off") {      // the live service answered: it is up, only this feature is off there
      hooks.liveUp();
      throw new ApiError(503, (j && j.detail) || "off", j, "off");
    }
    hooks.liveDown(kind, j && j.state);
    throw new ApiError(r.status, kind === "notrunning" ? "Not watching right now." : "The service did not answer in time.", j, kind);
  }
  hooks.liveUp();
  if (raw) {
    if (!r.ok) throw new ApiError(r.status, `${r.status}`);
    return r;
  }
  const j = await readJson(r);
  if (!r.ok) throw new ApiError(r.status, (j && (j.detail || j.error)) || `${r.status}`, j);
  return j || {};
}

/** Feature detection of a live route: true when it exists (any answer but 404 / 405). */
export async function liveHas(path, body = {}) {
  try { await live(path, { body }); return true; } catch (e) { return !(e.status === 404 || e.status === 405); }
}

/** A WebSocket URL on this origin: wsUrl("events") -> wss://host/live/ws/events */
export const wsUrl = (kind) => `${location.protocol === "https:" ? "wss:" : "ws:"}//${location.host}/live/ws/${kind}`;

/** Plain words for an error, for toasts and inline errors. */
export function explain(e, what = "That") {
  if (!(e instanceof ApiError)) return `${what} did not work.`;
  if (e.status === 0) return "Can't reach the service. Check the connection.";
  if (e.status === 401) return "Your session ended. Sign in again.";
  if (e.status === 403) return "This device is not allowed to do that. Sign in again.";
  if (e.status === 429) return "Too many tries. Wait a moment and try again.";
  if (e.off) return `${what} is off on this service.`;
  if (e.status === 503 && e.kind === "notrunning") return `${what} needs watching to be on. Start watching first.`;
  if (e.status === 503 || e.status === 502 || e.status === 504) return "The service did not answer in time. Try again.";
  if (e.status === 404 || e.status === 405) return `${what} is not available on this service yet.`;
  if (e.status === 409 && /budget/i.test(e.message)) return "No budget is set. Set one in Settings, Service.";
  const m = String(e.message || "").replace(/\.$/, "");
  return m && !/^\d+$/.test(m) ? `${m.charAt(0).toUpperCase()}${m.slice(1)}.` : `${what} did not work.`;
}
