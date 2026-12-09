// Pure data helpers of the app views (no DOM): routes, live events into the page model, rules and alerts in words, the Activity
// timeline, zones, CSV, the video message format. Importable in node (tests/unit/test_ui_app.py runs them).
import { levelFromRule, dayLabel, clock, pad2 } from "./format.js";

// ---- routes (#/home, #/activity, #/rules, #/settings/<section>, #/live/<camera>)
export const DESTS = ["home", "activity", "rules", "settings", "live"];
export const SETTINGS_SECTIONS = [
  ["cameras", "Cameras", "camera"], ["people", "People", "person"], ["notifications", "Notifications", "bell"],
  ["privacy", "Privacy and data", "lock"], ["sound", "Sound and voice", "mic"], ["service", "Service", "clock"],
  ["advanced", "Advanced", "info"],
];

/** "#/settings/people?x=1" -> {name: "settings", sub: "people", query: {x: "1"}}; anything unknown is Home. */
export function parseRoute(hash) {
  const raw = String(hash || "").replace(/^#\/?/, "");
  const [path, qs = ""] = raw.split("?");
  const parts = path.split("/").filter(Boolean).map((p) => { try { return decodeURIComponent(p); } catch (e) { return p; } });
  const name = DESTS.includes(parts[0]) ? parts[0] : "home";
  let sub = parts[1] || "";
  if (name === "settings" && sub && !SETTINGS_SECTIONS.some((s) => s[0] === sub)) sub = "";
  const query = {};
  for (const kv of qs.split("&").filter(Boolean)) {
    const [k, v = ""] = kv.split("=");
    try { query[decodeURIComponent(k)] = decodeURIComponent(v); } catch (e) { /* skipped */ }
  }
  return { name, sub, query };
}

export const routeHref = (name, sub = "") => `#/${name}${sub ? `/${encodeURIComponent(sub)}` : ""}`;

// ---- the live proxy allowlist (control/proxy.py EXACT and TREES; a test keeps them equal)
export const LIVE_EXACT = ["state", "frame.jpg", "calibration", "stop", "tts", "tts_stream"];
export const LIVE_TREES = ["instruct", "rules", "focus", "alerts", "history", "memory", "faces", "notify", "health", "zones", "routines",
  "recipes", "cameras"];

/** True when `path` (no leading slash, query allowed) may go through /live/api/. */
export function liveAllowed(path) {
  const p = String(path || "").split("?")[0];
  const segs = p.split("/");
  if (!segs.length || segs.length > 8 || segs.some((s) => !/^[A-Za-z0-9_.-]{1,128}$/.test(s) || /^\.+$/.test(s))) return false;
  return (segs.length === 1 && LIVE_EXACT.includes(segs[0])) || LIVE_TREES.includes(segs[0]);
}

// ---- small text helpers
export function durText(s) {
  const v = Math.round(Number(s) || 0);
  if (v < 120) return `${v} s`;
  if (v % 3600 === 0) return `${v / 3600} h`;
  if (v % 60 === 0) return `${v / 60} min`;
  return `${Math.round(v / 60)} min`;
}
export function hhmm(m) {
  const v = ((Math.round(Number(m) || 0) % 1440) + 1440) % 1440;
  return `${pad2(Math.floor(v / 60))}:${pad2(v % 60)}`;
}
export const listText = (xs) => (xs.length <= 1 ? xs.join("") : `${xs.slice(0, -1).join(", ")} and ${xs[xs.length - 1]}`);
export const cap = (s) => (s ? String(s).charAt(0).toUpperCase() + String(s).slice(1) : "");

/** Epoch seconds of an alert or row: `wall` (ISO or epoch s / ms), else `t_ms`, else null. */
export function wallSec(x) {
  if (!x) return null;
  const w = x.wall;
  if (typeof w === "number") return w > 1e11 ? w / 1000 : w;
  if (typeof w === "string") { const v = Date.parse(w); if (Number.isFinite(v)) return v / 1000; }
  if (Number.isFinite(x.t_ms)) return x.t_ms / 1000;
  if (Number.isFinite(x.start_ms)) return x.start_ms / 1000;
  return null;
}

// ---- people names (state.faces.names: label -> name, opt-in)
export const nameOf = (names, label) => (label && names && typeof names[label] === "string" && names[label]) || "";
export function whoText(names, scope, { anyone = "someone" } = {}) {
  if (!scope || scope === "everyone" || scope === "unassigned") return anyone;
  return nameOf(names, scope) || `the person marked ${scope}`;
}

// ---- rules (state.watch entries) in words
export const TIERS = [["high_recall", "More alerts (catches more, more false alarms)"], ["balanced", "Normal"],
  ["high_precision", "Fewer alerts (only when sure)"]];
export const tierWord = (t) => ({ high_recall: "More alerts", balanced: "Normal", high_precision: "Fewer alerts" }[t] || "Normal");

/** The condition chips of a rule: {when, hold} in words ("23:00-06:00", "for 15 s", "after 2 h with no one"). */
export function condWords(c) {
  const out = { when: "", hold: "" };
  if (!c) return out;
  const hours = (Array.isArray(c.hours) ? c.hours : []).filter((h) => Array.isArray(h) && h.length === 2);
  if (hours.length) out.when = hours.map((h) => `${hhmm(h[0])}-${hhmm(h[1])}`).join(", ");
  if (Number(c.hold_s) > 0) out.hold = `for ${durText(c.hold_s)}`;
  else if (Number(c.absent_s) > 0) out.hold = `after ${durText(c.absent_s)} with ${c.absent_kind === "motion" ? "no movement" : "no one"}`;
  return out;
}

const LEVEL_SET = ["urgent", "notice"];

/** A state.watch entry as the rule card's data. The level is the server's (`w.level`); `levels` ({label: level} kept on this device)
 * only for a service without per-rule levels. `now` (epoch s) tells a snooze that is over. */
export function ruleView(w, { names = {}, levels = {}, lastAlert = {}, zones = [], now = 0 } = {}) {
  const label = String(w.label || "");
  const who = whoText(names, w.scope);
  const c = condWords(w.cond || w.conditions || w);
  const zone = w.zone || (zones.find((z) => z.kind !== "ignore" && label.includes(z.name)) || {}).name || "";
  const sentence = `Tell me when ${who} ${label.replace(/^someone\s+/i, "")}`.trim();
  const paused = Number(w.paused_until) > (now || 0) ? Number(w.paused_until) : null;
  return {
    label, scope: w.scope || "everyone", sentence, when: c.when, hold: c.hold, where: zone ? `In ${zone}` : "",
    who: w.scope && w.scope !== "everyone" ? cap(who) : "", tier: w.tier || "balanced", sensitivity: tierWord(w.tier),
    level: LEVEL_SET.includes(w.level) ? w.level : levels[label] || levelFromRule({ label, question: w.question }),
    levelOnServer: LEVEL_SET.includes(w.level),
    pausedUntil: paused, lastAlert: lastAlert[label] || null, waiting: w.waiting === true,
  };
}

/** When a snooze ends, in words: "14:30" today, "midnight" (local midnight tonight), "tomorrow 09:00", or the date. */
export function snoozeText(until, now) {
  const day = (t) => { const d = new Date(t * 1000); return d.getFullYear() * 10000 + d.getMonth() * 100 + d.getDate(); };
  const c = clock(until);
  if (day(until) === day(now)) return c;
  if (day(until) === day(now + 86400)) return c === "00:00" ? "midnight" : `tomorrow ${c}`;
  return `${dayLabel(until, now)} ${c}`;
}

/** The body of POST rules/pause for a snooze choice: "30m", "2h", "tomorrow" (local midnight) or "resume". */
export function snoozeBody(label, choice, tzOffsetMin = 0) {
  if (choice === "tomorrow") return { label, until: "tomorrow", tz_offset_min: tzOffsetMin };
  return { label, minutes: { "30m": 30, "2h": 120 }[choice] || 0 };
}

/** The live path of a camera slot: camPath("state", 2) -> "state?cam=2"; slot 0 (or none) is the plain path (a one-camera service). */
export function camPath(path, cam) {
  const n = Number(cam);
  if (!Number.isInteger(n) || n <= 0) return path;
  return `${path}${String(path).includes("?") ? "&" : "?"}cam=${n}`;
}

/** The query of a camera slot for a live path written as `rules/tier?${camQs(cam)}`: "cam=2", or "" for slot 0 (a one-camera service). */
export const camQs = (cam) => (Number.isInteger(Number(cam)) && Number(cam) > 0 ? `cam=${Number(cam)}` : "");

/** The body of an acknowledgement: {by} when this device has a name (1-32 characters), else {}. */
export function ackBody(name) {
  const n = String(name || "").trim().replace(/\s+/g, " ");
  return n && n.length <= 32 ? { by: n } : {};
}

/** Who acknowledged, in words: a name, "Someone (from a message link)" for an ack link, else "Someone". */
export function ackWho(by) {
  if (by === "link") return "Someone (from a message link)";
  return by ? String(by) : "Someone";
}

/** The interpretation card's parts from a preview answer ({mode, rules: [{label, scope, zone, level, conditions}]}), or from the typed
 * text alone (no preview). -> {parts: [{key, label, value}], level, mode, labels, serverLevel} */
export function previewParts(text, res, { names = {} } = {}) {
  const r = res && Array.isArray(res.rules) ? res.rules[0] : null;
  if (!r) return { parts: [{ key: "what", label: "What", value: whatOf(text) }], level: levelFromRule({ text }), mode: res ? res.mode || "" : "",
    labels: [], serverLevel: null };
  const c = condWords(r.conditions || r);
  const parts = [{ key: "what", label: "What", value: String(r.label || text).replace(/\s*\(P\d+\)$/, "") }];
  if (r.scope && r.scope !== "everyone") parts.push({ key: "who", label: "Who", value: cap(whoText(names, r.scope)) });
  if (r.zone) parts.push({ key: "where", label: "Where", value: `the ${r.zone} zone` });
  if (c.when) parts.push({ key: "when", label: "When", value: c.when });
  if (c.hold) parts.push({ key: "hold", label: "How long", value: c.hold });
  const level = LEVEL_SET.includes(r.level) ? r.level : levelFromRule({ text, label: r.label, question: r.question });
  return { parts, level, mode: res.mode || "add", labels: res.rules.map((x) => x.label), serverLevel: LEVEL_SET.includes(r.level) ? r.level : null };
}

/** The instruction that puts a removed rule back (as dash.js reAddText). */
export function reAddText(r) {
  const lab = String(r.label || "").replace(/^someone\s+/i, "");
  return r.scope && r.scope !== "everyone" ? `${r.scope}: ${lab}` : `Tell me when someone ${lab}`;
}

/** The labels an `instruction` event added (the real event has plan.watch, the mock labels). */
export function instructionLabels(ev) {
  if (!ev || ev.type !== "instruction") return [];
  const mode = ev.mode || (ev.plan && ev.plan.mode);
  if (mode && mode !== "add" && mode !== "replace") return [];
  const fromPlan = ev.plan && Array.isArray(ev.plan.watch) ? ev.plan.watch.map((w) => w.label) : [];
  return (fromPlan.length ? fromPlan : ev.labels || []).filter(Boolean).map(String);
}

/** The confirmed card of an instruction event: [{label, chips: [..]}] and the time notes. */
export function instructionSummary(ev) {
  const conds = (ev && ev.conditions) || {};
  const rules = instructionLabels(ev).map((label) => {
    const c = condWords(conds[label]);
    return { label, chips: [c.when, c.hold].filter(Boolean), tier: (conds[label] || {}).tier || "" };
  });
  const notes = (Array.isArray(ev && ev.time_notes) ? ev.time_notes : []).filter((n) => typeof n === "string" && n).map(cap);
  return { rules, notes, mode: (ev && ev.mode) || "add" };
}

/** The "what" of a typed rule without its lead-in: "Tell me when someone falls" -> "someone falls". */
export const whatOf = (text) => String(text || "").trim().replace(/^(please\s+)?(tell|notify|alert|warn|ping)\s+me\s+(when|if|whenever)\s+/i, "")
  .replace(/^let me know\s+(when|if)\s+/i, "").replace(/[.!]+$/, "");

/** A pack rule's evidence in plain words: "GMDCSA-24 falls M205 (recall 28/30, 1/30 false)" -> "Tested on recorded clips: caught 28 of
 * 30, 1 false alarm in 30". */
export function evidenceText(ev) {
  const s = String(ev || "");
  if (!s || /not measured/i.test(s)) return "Not tested yet";
  const m = /recall (\d+)\/(\d+)(?:,\s*(\d+)\/(\d+) false)?/.exec(s);
  if (!m) return "Tested on recorded clips";
  const fa = m[3] != null ? `, ${m[3]} false ${m[3] === "1" ? "alarm" : "alarms"} in ${m[4]}` : "";
  return `Tested on recorded clips: caught ${m[1]} of ${m[2]}${fa}`;
}

/** A rough guess of a question ("did Mum take her pills", "how many times ..."): the ask bar answers these without a confirm card.
 * The server decides in the end; this only picks the path. */
export function looksLikeQuestion(text) {
  const t = String(text || "").trim().toLowerCase();
  if (!t) return false;
  if (/^(tell|notify|alert|warn|let me know|remind|watch|stop watching|ping|send)\b/.test(t)) return false;
  return t.endsWith("?") || /^(what|when|did|does|do|has|have|how|who|where|was|were|is|are|which|show me|list)\b/.test(t);
}

// ---- alerts and events
const RULE_PERSON = (e) => (e.person && e.person !== "unassigned" ? e.person : e.scope && e.scope !== "everyone" ? e.scope : "");

/** A live `alert` (or a history alert row) as the view's alert. */
export function alertView(e, { names = {}, levels = {}, cameras = {} } = {}) {
  const rule = String(e.rule || e.label || "");
  const person = RULE_PERSON(e);
  // 5 Dec 2026: the server names the person on the alert's own camera (person_name); the shown camera's names come next
  const who = person ? (typeof e.person_name === "string" && e.person_name.trim()) || nameOf(names, person) || person : "someone";
  const t = wallSec(e) ?? (Number(e.t) || 0);
  const verdict = e.rating && typeof e.rating === "object" ? e.rating.verdict : e.rating;
  const conf0 = e.confirm || (e.detail && e.detail.confirm) || null;
  // the server's certainty words (from the gate the alert passed) win; format.certainty computes them from the gate otherwise
  const ck = e.certainty && typeof e.certainty === "object" ? e.certainty.key : e.certainty;
  const confirm = ck ? { ...(conf0 || {}), certainty: ck } : conf0;
  return {
    id: String(e.id || ""), t, rule, person, who, cam: Number.isInteger(e.cam) ? e.cam : 0,
    what: `${who} ${rule.replace(/^someone\s+/i, "")}`.trim(),
    level: e.level || levels[rule] || levelFromRule({ label: rule, question: e.question }),
    confirm, camera: cameras[e.camera] || e.camera_name || e.camera || "Camera",
    thumb: e.thumb || (e.id ? `history/alerts/${encodeURIComponent(e.id)}/thumb.jpg` : ""),
    sentence: e.sentence || "", why: e.sentence || "",
    rating: verdict === "true" ? "right" : verdict === "false" ? "wrong" : null,
    note: e.rating && e.rating.note ? e.rating.note : "",
    suppressed: e.type === "alert_suppressed" || e.suppressed === true,
    ack: e.ack || (e.acked ? { by: e.acked_by || "Someone", t: Number(e.acked_at || 0) } : null), p: e.p ?? null, latency: e.latency_s ?? null, count: e.count || 1,
  };
}

/** An empty page model of the live events. */
export const emptyModel = () => ({ alerts: [], answers: [], instructions: [], planErrors: [], selections: [], asks: [], zones: null,
  routinesTick: 0, health: null, lastMissed: null });

/** Folds one live event into the model (a new object; lists newest first, at most 200). `mine(e)` marks this page's own sends. */
export function applyEvent(m, e, { names = {}, levels = {}, now = 0 } = {}) {
  if (!e || !e.type) return m;
  const out = { ...m };
  const upd = (id, fn) => { out.alerts = m.alerts.map((a) => (a.id === id ? fn({ ...a }) : a)); };
  switch (e.type) {
    case "alert":
    case "alert_suppressed": {
      if (m.alerts.some((a) => a.id === String(e.id))) return m;
      out.alerts = [alertView(e, { names, levels }), ...m.alerts].slice(0, 200);
      break;
    }
    case "alert_sentence":
      for (const id of e.ids || [e.id]) upd(String(id), (a) => ({ ...a, sentence: e.sentence, why: e.sentence }));
      if (!e.ids && !e.id) return m;
      break;
    case "alert_ack":
      upd(String(e.id), (a) => ({ ...a, ack: { by: ackWho(e.by), t: wallSec(e) ?? now } }));
      break;
    case "alert_feedback":
      upd(String(e.id), (a) => ({ ...a, rating: e.verdict === "true" ? "right" : e.verdict === "false" ? "wrong" : a.rating,
        suppressed: e.verdict === "true" ? false : a.suppressed, note: e.note || a.note }));
      break;
    case "event_update":
      upd(String(e.id), (a) => ({ ...a, count: e.count || a.count }));
      break;
    case "memory_answer":
      out.answers = [{ question: e.question || "", text: e.answer || "", observed: e.observed !== false, t: now,
        times: Array.isArray(e.times_ms) ? e.times_ms.map((x) => x / 1000) : null, asker: e.asker === true }, ...m.answers].slice(0, 50);
      break;
    case "instruction":
      out.instructions = [{ ...e, at: now }, ...m.instructions].slice(0, 20);
      break;
    case "auto_select":      // "track this person": selected without a tap (the server's `say`: "Following them as P1.")
      out.selections = [{ text: e.text || "", label: e.label || "", say: e.say || (e.label ? `Following them as ${e.label}.` : "Following them."),
        selectionOnly: e.selection_only !== false, waiting: e.waiting === true, cam: e.cam ?? 0, at: now }, ...(m.selections || [])].slice(0, 10);
      break;
    case "auto_select_ask":      // "I see 2 people ... Which one?": the candidates left to right
      out.asks = [{ text: e.text || "", say: e.say || "Which one do you mean?", cam: e.cam ?? 0, at: now,
        candidates: (Array.isArray(e.candidates) ? e.candidates : []).map((c) => ({ trackId: c.track_id, label: c.label || "", pos: c.pos || "" })) },
      ...(m.asks || [])].slice(0, 5);
      break;
    case "plan_error":
      out.planErrors = [{ text: e.text || "", why: e.say || e.error || "That could not be read.", at: now }, ...m.planErrors].slice(0, 10);
      break;
    case "zones_changed":
      if (Array.isArray(e.zones)) out.zones = e.zones;
      break;
    case "routine_missed":
      out.lastMissed = { name: e.name || e.what || "A routine", at: now };
      out.routinesTick = m.routinesTick + 1;
      break;
    case "routine_added":
      out.routinesTick = m.routinesTick + 1;
      break;
    case "camera_health":
      out.health = e;
      break;
    default:
      return m;
  }
  return out;
}

/** Unresolved alerts of Home: not acknowledged, not rated, not suppressed; Urgent first, then newest. */
export function unresolved(alerts) {
  const rank = { urgent: 0, notice: 1, info: 2, unsure: 3 };
  return alerts.filter((a) => !a.ack && !a.rating && !a.suppressed)
    .sort((a, b) => (rank[a.level] ?? 3) - (rank[b.level] ?? 3) || b.t - a.t);
}

/** Merges history alerts and live alerts by id (live wins: it carries the newest ack and rating). */
export function mergeAlerts(history, live) {
  const by = new Map(history.map((a) => [a.id, a]));
  for (const a of live) by.set(a.id, { ...(by.get(a.id) || {}), ...a });
  return [...by.values()].sort((a, b) => b.t - a.t);
}

// ---- Activity
/** items: [{kind: "alert" | "answer", t, ...}] -> filtered. f: {kind: "attention" | "all" | "alerts" | "answers" | "rule" | "person", value} */
export function filterItems(items, f = { kind: "all" }) {
  switch (f.kind) {
    case "attention": return items.filter((x) => x.kind === "alert" && !x.rating && !x.ack && !x.suppressed);
    case "alerts": return items.filter((x) => x.kind === "alert");
    case "answers": return items.filter((x) => x.kind === "answer");
    case "rule": return items.filter((x) => x.kind === "alert" && x.rule === f.value);
    case "person": return items.filter((x) => x.kind === "alert" && x.person === f.value);
    default: return items;
  }
}

/** Day groups, newest first: [{key, label, items}] (items newest first). */
export function groupByDay(items, now) {
  const groups = new Map();
  for (const it of [...items].sort((a, b) => b.t - a.t)) {
    const d = new Date(it.t * 1000);
    const key = `${d.getFullYear()}-${pad2(d.getMonth() + 1)}-${pad2(d.getDate())}`;
    if (!groups.has(key)) groups.set(key, { key, label: dayLabel(it.t, now), items: [] });
    groups.get(key).items.push(it);
  }
  return [...groups.values()];
}

/** The day's digest lines from its alerts when the server digest is not there: counts per rule, the first and last time. */
export function localDigest(items) {
  const al = items.filter((x) => x.kind === "alert" && !x.suppressed);
  if (!al.length) return [];
  const per = new Map();
  for (const a of al) per.set(a.rule, (per.get(a.rule) || 0) + 1);
  const lines = [...per.entries()].sort((a, b) => b[1] - a[1]).slice(0, 4)
    .map(([r, n]) => ({ iconName: "bell", text: `${cap(r)}: ${n === 1 ? "once" : `${n} times`}` }));
  const ts = al.map((a) => a.t).sort((a, b) => a - b);
  lines.push({ iconName: "clock", text: ts.length > 1 ? `First at ${clock(ts[0])}, last at ${clock(ts[ts.length - 1])}` : `At ${clock(ts[0])}` });
  const rated = al.filter((a) => a.rating === "wrong").length;
  if (rated) lines.push({ iconName: "x", text: `${rated} marked as false ${rated === 1 ? "alarm" : "alarms"}` });
  return lines;
}

/** The weekly summary card from GET history/summary. */
export function weekLines(s) {
  if (!s || !Number.isFinite(s.n_alerts)) return [];
  const out = [{ iconName: "bell", text: `${s.n_alerts} ${s.n_alerts === 1 ? "alert" : "alerts"} in ${s.days || 7} days, ${s.n_sessions || 0} watching ${s.n_sessions === 1 ? "session" : "sessions"}` }];
  const top = (s.per_rule || []).slice(0, 3).map((r) => `${r.rule} (${r.count})`);
  if (top.length) out.push({ iconName: "rules", text: `Most often: ${listText(top)}` });
  const ppl = (s.per_person || []).filter((p) => p.person !== "unassigned").slice(0, 3).map((p) => `${p.person} (${p.count})`);
  if (ppl.length) out.push({ iconName: "person", text: `People: ${listText(ppl)}` });
  const hours = new Map();
  for (const h of s.per_hour || []) { const k = new Date(h.hour).getHours(); hours.set(k, (hours.get(k) || 0) + h.count); }
  const busiest = [...hours.entries()].sort((a, b) => b[1] - a[1])[0];
  if (busiest) out.push({ iconName: "clock", text: `Busiest hour: ${pad2(busiest[0])}:00-${pad2((busiest[0] + 1) % 24)}:00` });
  return out;
}

/** CSV text with quoting (RFC 4180) of [header, ...rows]. */
export function toCsv(rows) {
  const q = (v) => { const s = v == null ? "" : String(v); return /[",\n\r]/.test(s) || /^[=+\-@]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s; };
  return rows.map((r) => r.map(q).join(",")).join("\r\n") + "\r\n";
}

export function alertsCsv(alerts) {
  const iso = (t) => new Date(t * 1000).toISOString();
  return toCsv([["time", "rule", "person", "level", "rating", "note", "sentence", "id"],
    ...alerts.map((a) => [iso(a.t), a.rule, a.person || "", a.level, a.rating || "", a.note || "", a.sentence || "", a.id])]);
}

/** Facts of the event sheet's Details: numbers only here. */
export function alertFacts(a, detail) {
  const c = (detail && detail.detail && detail.detail.confirm) || a.confirm || {};
  const f = (v, d = 2) => (Number.isFinite(Number(v)) && v !== null ? Number(v).toFixed(d) : "-");
  const out = [["Score", f(a.p)], ["Check score", f(c.p_x ?? c.p)]];
  if (c.gate) out.push(["Gate", `${c.gate.path || "-"} (min ${f(c.gate.min_p)})`]);
  if (a.latency != null) out.push(["Alert delay", `${f(a.latency, 1)} s`]);
  if (c.delay_s != null) out.push(["Check delay", `${f(c.delay_s, 1)} s`]);
  if (c.backend) out.push(["Checked by", String(c.backend)]);
  if (a.count > 1) out.push(["Times in this event", String(a.count)]);
  out.push(["Alert id", a.id]);
  return out;
}

// ---- zones (normalised 0..1 polygons, the live zone store's format)
export const zoneKey = (name) => String(name || "").trim().toLowerCase().replace(/\s+/g, " ");
export const ZONE_PRESETS = [
  ["whole", "Whole picture", [[0, 0], [1, 0], [1, 1], [0, 1]]],
  ["left", "Left half", [[0, 0], [0.5, 0], [0.5, 1], [0, 1]]],
  ["right", "Right half", [[0.5, 0], [1, 0], [1, 1], [0.5, 1]]],
  ["top", "Top half", [[0, 0], [1, 0], [1, 0.5], [0, 0.5]]],
  ["bottom", "Bottom half", [[0, 0.5], [1, 0.5], [1, 1], [0, 1]]],
  ["middle", "Middle", [[0.25, 0.25], [0.75, 0.25], [0.75, 0.75], [0.25, 0.75]]],
];
const r4 = (v) => Math.round(Math.min(1, Math.max(0, Number.isFinite(v) ? v : 0)) * 10000) / 10000;
export const zoneNorm = (x, y, w, h) => [r4(w > 0 ? x / w : 0), r4(h > 0 ? y / h : 0)];

/** Grid cells (indexes into a cols x rows grid, row-major) -> the rectangle that covers them, or null. */
export function gridRect(cells, cols = 4, rows = 4) {
  const xs = [], ys = [];
  for (const i of cells || []) {
    if (!Number.isInteger(i) || i < 0 || i >= cols * rows) continue;
    xs.push(i % cols); ys.push(Math.floor(i / cols));
  }
  if (!xs.length) return null;
  const x0 = Math.min(...xs) / cols, x1 = (Math.max(...xs) + 1) / cols, y0 = Math.min(...ys) / rows, y1 = (Math.max(...ys) + 1) / rows;
  return [[r4(x0), r4(y0)], [r4(x1), r4(y0)], [r4(x1), r4(y1)], [r4(x0), r4(y1)]];
}

/** Moves a polygon by (dx, dy) without leaving the picture. */
export function nudge(points, dx, dy) {
  const xs = points.map((p) => p[0]), ys = points.map((p) => p[1]);
  const ddx = Math.max(-Math.min(...xs), Math.min(1 - Math.max(...xs), dx));
  const ddy = Math.max(-Math.min(...ys), Math.min(1 - Math.max(...ys), dy));
  return points.map(([x, y]) => [r4(x + ddx), r4(y + ddy)]);
}

/** Why a shape cannot be added yet, or null. */
export function zoneProblem(name, points, zones) {
  const n = zoneKey(name);
  if (!/^[a-z0-9][a-z0-9 _-]{0,31}$/.test(n)) return "Give it a name (letters, digits, spaces).";
  if (!Array.isArray(points) || points.length < 3) return "Mark at least 3 corners, or pick a region.";
  if (points.length > 32) return "At most 32 corners.";
  if ((zones || []).some((z) => z.name === n)) return `There is already one named ${n}.`;
  return null;
}

export function zonesBody(zones) {
  return { zones: (zones || []).map((z) => ({ name: zoneKey(z.name), kind: z.kind === "ignore" ? "ignore" : "zone",
    points: z.points.map((p) => [p[0], p[1]]), ...(z.mode ? { mode: z.mode } : {}) })) };
}

// ---- cameras
/** "Android phone", "iPhone", "Chrome on Linux" from a browser agent string or a bridge name. */
export function deviceName(ua) {
  const s = String(ua || "");
  if (!s) return "Camera";
  if (/iPhone/.test(s)) return "iPhone";
  if (/iPad/.test(s)) return "iPad";
  if (/Android/.test(s)) return /Mobile|Pixel|SM-/.test(s) ? "Android phone" : "Android tablet";
  if (/^Mozilla\//.test(s)) return /Windows/.test(s) ? "Computer (Windows)" : /Mac OS/.test(s) ? "Computer (Mac)" : "Computer";
  return s.length > 40 ? `${s.slice(0, 37)}...` : s;
}

/** Cameras of the live state as tiles: [{id, name, active, paused, ageS, offline}]. The watched (active) camera takes the server's
 * name of slot 0 (`state.camera_names["0"]`); customNames ({id: name}, set on this device by an older version) come next. */
export function cameraList(state, customNames = {}) {
  const cams = Array.isArray(state && state.cameras) && state.cameras.length ? state.cameras
    : state && state.camera && state.camera.connected ? [{ id: "camera", device: state.camera.device, active: true, paused: state.camera.paused,
      last_frame_age_s: 0 }] : [];
  const slot0 = (state && state.camera_names && state.camera_names["0"]) || "";
  return cams.map((c) => ({ id: String(c.id), name: (c.active && slot0) || customNames[c.id] || c.name || deviceName(c.device), active: !!c.active,
    paused: !!c.paused, ageS: Number.isFinite(c.last_frame_age_s) ? c.last_frame_age_s : null, fps: c.fps || 0, slot: c.active ? 0 : null }));
}

/** The camera slots of GET cameras ({cameras: [{slot, name, device, connected, paused, last_frame_age_s}]}) as tiles, or null when the
 * service has no slot list. -> [{id: "<slot>", slot, name, active, paused, ageS, connected}] (at most 4). */
export function slotList(res) {
  const list = res && Array.isArray(res.cameras) ? res.cameras : null;
  if (!list) return null;
  return list.filter((c) => Number.isInteger(c.slot) && c.slot >= 0).slice(0, 4).map((c) => ({
    id: String(c.slot), slot: c.slot, name: c.name || (c.slot === 0 && c.device ? deviceName(c.device) : `Camera ${c.slot + 1}`),
    active: c.connected !== false, paused: !!c.paused, connected: c.connected !== false,
    ageS: Number.isFinite(c.last_frame_age_s) ? c.last_frame_age_s : null,
    offlineSince: Number.isFinite(c.offline_since) ? c.offline_since : null,      // wall s: its page left or its frames stopped
    pausedUntil: Number.isFinite(c.paused_until) ? c.paused_until : null }));      // wall s: "Pause watching" (POST cameras/pause)
}

/** The body of POST faces/alias: the name with its consent record ({by: "the person" | "guardian", date: "YYYY-MM-DD"}). */
export function aliasBody(ref, name, by, date) {
  return { ref, name, consent: { by: by === "guardian" ? "guardian" : "the person", date } };
}

/** Quiet hours in words: [[1320, 420]] -> "22:00-07:00"; none -> "". */
export const quietText = (q) => (Array.isArray(q) ? q.filter((w) => Array.isArray(w) && w.length === 2).map((w) => `${hhmm(w[0])}-${hhmm(w[1])}`).join(", ") : "");

// ---- first run
/** What the first-run checklist still needs. notify: GET notify/settings or null. */
export function firstRun({ state = null, notify = null, minutesSet = false } = {}) {
  const camera = cameraList(state).length > 0;
  const rule = Array.isArray(state && state.watch) && state.watch.length > 0;
  const recipient = !!(notify && notify.settings && (notify.settings.level1 || []).some((ch) => (notify.configured || {})[ch]));
  return { camera, rule, recipient, minutes: minutesSet, done: camera && rule && recipient };
}

// ---- answers
/** A memory/ask answer as the answer card's data. */
export function answerView(question, res) {
  if (!res) return { question, state: "error" };
  const times = res.path === "count" && Array.isArray(res.times_ms) ? res.times_ms.filter(Number.isFinite).map((x) => x / 1000) : null;
  const clips = Array.isArray(res.rows) ? res.rows.filter((r) => r && r.clip).length : Array.isArray(res.thumbs) ? res.thumbs.length : 0;
  const none = res.observed === false || (res.path === "count" && !res.count);
  return { question, text: res.answer || res.spoken || "", times, clips, state: none ? "none" : "answered" };
}

// ---- the /ws/video message: 4-byte big-endian header length N, N bytes of JSON {type:"frame", seq, t, w, h, ...}, the JPEG
export function parseVideoMessage(buf) {
  if (!buf || buf.byteLength < 4) return null;
  const n = new DataView(buf).getUint32(0, false);
  if (n < 1 || n > 1024 || buf.byteLength <= 4 + n) return null;
  let hdr;
  try { hdr = JSON.parse(new TextDecoder().decode(new Uint8Array(buf, 4, n))); } catch (e) { return null; }
  return hdr && hdr.type === "frame" && Number.isFinite(hdr.seq) ? { hdr, offset: 4 + n } : null;
}

/** The speech message of the events socket: 4-byte big-endian header length, JSON {type:"speech", seq, mime, dur_ms}, the audio. */
export function speechHeader(seq, mime, durMs) {
  const hdr = new TextEncoder().encode(JSON.stringify({ type: "speech", seq, mime: String(mime).split(";")[0], dur_ms: Math.round(durMs) }));
  const head = new Uint8Array(4 + hdr.length);
  new DataView(head.buffer).setUint32(0, hdr.length, false);
  head.set(hdr, 4);
  return head;
}

// ---- alert mutes of this device: {"<rule>|<person>": until ms}, kept in localStorage (store.js prefs "mutes")
export const muteKey = (a) => `${a.rule}|${a.person || ""}`;
/** The mutes still running at `nowMs` (expired ones dropped; anything malformed ignored). */
export function liveMutes(mutes, nowMs) {
  const out = {};
  if (!mutes || typeof mutes !== "object") return out;
  for (const [k, v] of Object.entries(mutes)) if (typeof k === "string" && k.length <= 300 && Number.isFinite(v) && v > nowMs) out[k] = v;
  return out;
}

/** The rules of a list that are Urgent: the service's own level first (ruleView), this device's choice only for an older service. */
export function urgentRules(watch, levels = {}) {
  return (watch || []).filter((w) => ruleView(w, { levels }).level === "urgent");
}

/** When a pairing code stops working, in ms on this device: `expires_in` (s), else the service's `expires` (epoch s, at most 10 min
 * ahead), else 2 minutes. */
export function pairUntil(j, nowMs) {
  const inS = Number(j && j.expires_in);
  if (inS > 0) return nowMs + inS * 1000;
  const at = Number(j && j.expires) * 1000;
  if (at > nowMs) return Math.min(at, nowMs + 600000);
  return nowMs + 120000;
}

/** The words for a failed sign-in: `kind` "key" (the access key) or "code" (a one-time code from another device). */
export function signinError(status, kind) {
  if (kind === "code" && (status === 400 || status === 401 || status === 404)) {
    return "That code is not right or has expired. Show a new code on the other device.";
  }
  if (kind === "key" && status === 401) return "That key is not right. Check it and try again.";
  return "";
}

/** The idle sleep choices of Settings: the service accepts 15-240 min; a value set elsewhere is listed as it is. */
export function idleOptions(current) {
  const opts = [[0, "Never (off)"], [15, "15 minutes"], [30, "30 minutes"], [60, "1 hour"], [120, "2 hours"], [240, "4 hours"]];
  const n = Number(current) || 0;
  if (!opts.some(([v]) => v === n)) opts.push([n, `${n} minutes`]);
  return opts;
}

// ---- what a failed live request means (api.js)
/** "notrunning": the proxy's 503 {state} (watching is off); "network": 502 / 504, or the proxy's 503 {state, detail} (not reached);
 * "off": a 503 {detail} from the live service itself (a feature switched off there, the service is up); null: any other status. */
export function liveFailure(status, body) {
  if (status === 502 || status === 504) return "network";
  if (status !== 503) return null;
  const j = body && typeof body === "object" ? body : {};
  if (j.state) return j.detail ? "network" : "notrunning";
  return "off";
}

/** The IANA zone of this device ("Europe/Berlin") for the X-LV-TZ header, or "" when the browser does not say (no header is sent). */
export function browserZone(intl = typeof Intl === "undefined" ? null : Intl) {
  try {
    const z = intl ? intl.DateTimeFormat().resolvedOptions().timeZone : "";
    return typeof z === "string" && /[A-Za-z]/.test(z) && z.length <= 64 ? z : "";
  } catch (e) { return ""; }
}

// ---- reconnect delays: 0.5 s doubling to `max`, jitter from `rand` (0..1)
export const backoff = (n, rand = 0.5, max = 15000) => Math.round(Math.min(max, 500 * 2 ** Math.max(0, n)) * (0.8 + 0.4 * rand));

/** What a socket close code means for the page. */
export function closeMeaning(code) {
  if (code === 4401) return "signedout";
  if (code === 4502) return "notrunning";
  if (code === 4429) return "toomany";
  if (code === 4403 || code === 4404) return "refused";
  if (code === 4503) return "stopping";
  return "network";
}

/** A throttle of announcements for live regions: the same text at most every `ms`, any text at most every `minMs`. */
export function makeThrottle(ms = 10000, minMs = 2000) {
  let last = "", at = -Infinity;
  return (text, now) => {
    if (!text) return false;
    if (now - at < minMs || (text === last && now - at < ms)) return false;
    last = text; at = now;
    return true;
  };
}
