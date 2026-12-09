// Pure text helpers of the UI (docs/UI_REDESIGN.md sections 4, 6 and 10). No DOM access: importable in node for tests.
// Times are epoch seconds (the services' `t`); `now` is passed in so every function is deterministic.

export const LEVELS = Object.freeze({
  urgent: { word: "Urgent", icon: "alert-triangle", tone: "urgent" },
  notice: { word: "Notice", icon: "bell", tone: "notice" },
  info: { word: "Info", icon: "dot", tone: "info" },
  unsure: { word: "Unsure", icon: "question", tone: "offline" },
});

export const CERTAINTY = Object.freeze({
  looks: { words: "Looks like", check: false },
  probably: { words: "Probably", check: false },
  possibly: { words: "Possibly", check: true },
});

const MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];

export const pad2 = (n) => String(n).padStart(2, "0");

/** "09:14" (24 h, local time) of epoch seconds. */
export function clock(t) {
  const d = new Date(t * 1000);
  return `${pad2(d.getHours())}:${pad2(d.getMinutes())}`;
}

function dayKey(t) {
  const d = new Date(t * 1000);
  return d.getFullYear() * 10000 + d.getMonth() * 100 + d.getDate();
}

/** "just now", "4 min ago", "3 h ago", "yesterday 21:05", "28 Nov 21:05". Future times read as "just now". */
export function relTime(t, now) {
  const s = Math.max(0, now - t);
  if (s < 60) return "just now";
  if (s < 3600) return `${Math.floor(s / 60)} min ago`;
  if (s < 6 * 3600) return `${Math.floor(s / 3600)} h ago`;
  if (dayKey(t) === dayKey(now)) return `today ${clock(t)}`;
  if (dayKey(t) === dayKey(now - 86400)) return `yesterday ${clock(t)}`;
  const d = new Date(t * 1000);
  return `${d.getDate()} ${MONTHS[d.getMonth()]} ${clock(t)}`;
}

/** Day heading of the Activity timeline: "Today", "Yesterday", "Mon 28 Nov". */
export function dayLabel(t, now) {
  if (dayKey(t) === dayKey(now)) return "Today";
  if (dayKey(t) === dayKey(now - 86400)) return "Yesterday";
  const d = new Date(t * 1000);
  return `${["Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat"][d.getDay()]} ${d.getDate()} ${MONTHS[d.getMonth()]}`;
}

/** Minutes as "45 min", "1 h", "1 h 30 min". */
export function duration(min) {
  const m = Math.max(0, Math.round(min));
  if (m < 60) return `${m} min`;
  const h = Math.floor(m / 60), r = m % 60;
  return r ? `${h} h ${r} min` : `${h} h`;
}

/** "$14" or "$2.50". */
export function money(usd) {
  const v = Number(usd) || 0;
  return Number.isInteger(v) || v >= 100 ? `$${Math.round(v)}` : `$${v.toFixed(2)}`;
}

/** The picture badge of section 6 from the age of the newest frame (s) or the time a camera went offline.
 * -> {kind: "live" | "delayed" | "stale" | "offline" | "none", text, dim, retry} */
export function pictureBadge({ ageS = null, offlineSince = null } = {}) {
  if (offlineSince != null) return { kind: "offline", text: `Offline since ${clock(offlineSince)}`, dim: true, retry: true };
  if (ageS == null || !Number.isFinite(ageS)) return { kind: "none", text: "No picture yet", dim: true, retry: false };
  const a = Math.max(0, ageS);
  if (a < 3) return { kind: "live", text: "Live", dim: false, retry: false };
  if (a < 60) return { kind: "delayed", text: `Delayed ${Math.round(a)} s`, dim: false, retry: false };
  if (a < 3600) return { kind: "stale", text: `Last image ${Math.floor(a / 60)} min ago`, dim: true, retry: false };
  return { kind: "stale", text: `Last image ${Math.floor(a / 3600)} h ago`, dim: true, retry: false };
}

/** Certainty words from the gate an alert passed (`detail.confirm`: {p_x, gate: {min_p, path}}), section 4:
 * score >= max(0.9, min_p) "Looks like", >= min_p "Probably", the joint path or no confirm "Possibly ... - please check".
 * A server-computed `certainty` ("looks" | "probably" | "possibly", or the alert's {key, words}) wins; the computation here is the
 * fallback for an older service. `what` is the noun phrase ("a fall"). */
export function certainty(confirm, what = "") {
  let key = "possibly";
  const server = confirm && (confirm.certainty && typeof confirm.certainty === "object" ? confirm.certainty.key : confirm.certainty);
  if (CERTAINTY[server]) key = server;      // the server's words (live loop: sensitivity.certainty), the same on every client
  else if (confirm && confirm.gate && confirm.gate.path !== "joint") {
    const p = Number(confirm.p_x ?? confirm.p);
    const minP = Number(confirm.gate.min_p);
    if (Number.isFinite(p) && Number.isFinite(minP)) {
      if (p >= Math.max(0.9, minP)) key = "looks";
      else if (p >= minP) key = "probably";
    }
  }
  const c = CERTAINTY[key];
  const head = what ? `${c.words} ${what}` : c.words;
  return { key, words: c.words, check: c.check, text: c.check ? `${head} - please check` : head };
}

const LIFE_SAFETY = /\b(fall|falls|fallen|falling|fell|fire|smoke|flames?|lying on the floor|on the floor|collaps\w*|unconscious|not moving|hasn'?t moved|choking|seizure|blood|no one for|nobody for|no one .* for \d+ ?h)/i;

/** Level of a rule: its own `level` when set, else Urgent for life-safety wording, else Notice. */
export function levelFromRule(rule) {
  const own = String(rule?.level || "").toLowerCase();
  if (own === "urgent" || own === "notice") return own;
  const text = [rule?.sentence, rule?.question, rule?.label, rule?.text].filter(Boolean).join(" ");
  return LIFE_SAFETY.test(text) ? "urgent" : "notice";
}

/** What a level does, for the interpretation card's consequence line (section 10). */
export function levelConsequence(level) {
  return {
    urgent: "Urgent: sent at once to your connected apps. Never held by quiet hours.",
    notice: "Notice: one alert on your phone. Held during quiet hours.",
    info: "Info: in the daily summary only, no alert.",
    unsure: "Unsure: kept in Alerts, no alert unless you choose one.",
  }[level] || "";
}

const plural = (n, one, many = `${one}s`) => `${n} ${n === 1 ? one : many}`;

/** The lifecycle banner of section 10 from the control status (`GET /api/c/status`) and what the page knows.
 * opts: {now, cameras, unresolved, reachable, hoursLeft, step, steps}
 * -> {state, tone, icon, text, action: {id, label} | null, progress: {step, steps} | null}
 * States: unreachable, setup, waking (live.woke), starting, ending, watching, stopping, budget (stop_reason "budget" or nothing left),
 * asleep (stop_reason "idle"), error (live.error of the last session), off. */
export function lifecycle(status, opts = {}) {
  const { now = 0, cameras = 0, unresolved = 0, reachable = true, hoursLeft = null } = opts;
  const mk = (state, tone, icon, text, action = null, progress = null) => ({ state, tone, icon, text, action, progress });
  if (!reachable || !status) {
    return mk("unreachable", "offline", "wifi-off", "Can't reach the service. Your rules keep running if it is watching.", { id: "retry", label: "Try again" });
  }
  const live = status.live || {}, setup = status.setup || {}, account = status.account || {}, spend = status.spend || {};
  const st = live.state || "stopped";
  // a session that runs is shown as such first: a setup job running or failed meanwhile does not hide it (R4 item 5)
  const session = ["starting", "warming", "ready", "stopping"].includes(st);
  if (!session && (account.verified === false || (setup.state && setup.state !== "done"))) {
    return mk("setup", "info", "settings", "Finish setup to start", { id: "setup", label: "Continue setup" });
  }
  if (st === "starting" || st === "warming") {
    if (live.woke) {
      return mk("waking", "notice", "clock", "Waking up, about 1 min. Events are missed until this finishes.", null,
        { step: opts.step ?? 1, steps: opts.steps ?? 3 });
    }
    return mk("starting", "info", "clock", "Starting, about 2 min. Alerts begin when this finishes.", null,
      { step: opts.step ?? (st === "warming" ? 2 : 1), steps: opts.steps ?? 3 });
  }
  if (st === "ready") {
    const leftMin = live.until ? (live.until - now) / 60 : Infinity;
    if (leftMin <= 15) {
      return mk("ending", "notice", "clock", `Watching stops in ${duration(Math.max(1, leftMin))}`, { id: "extend", label: "Add 30 min" });
    }
    const where = cameras ? ` ${plural(cameras, "camera")}` : "";
    const until = Number.isFinite(leftMin) ? ` until ${clock(live.until)}` : "";
    if (unresolved > 0) {
      return mk("watching", "urgent", "alert-triangle", `${plural(unresolved, "new alert")}. Watching${where}${until}`,
        { id: "alerts", label: "See alerts" });
    }
    return mk("watching", "ok", "check", `All quiet. Watching${where}${until}`, { id: "extend", label: "Add time" });
  }
  if (st === "stopping") return mk("stopping", "offline", "clock", "Stopping. Alerts end in a moment.");
  if (live.stop_reason === "budget" || (spend.left != null && spend.left <= 0)) {
    return mk("budget", "urgent", "lock", "Stopped: budget used up", { id: "budget", label: "Change budget" });
  }
  if (live.stop_reason === "idle") {
    const m = status.idle_sleep?.minutes;
    return mk("asleep", "notice", "moon", `Asleep: no one seen for ${m ? duration(m) : "a while"}. Events are missed while it wakes.`,
      { id: "wake", label: "Wake now" });
  }
  if (live.error) {      // the last session ended on a failure (start-up step, time-out, a stop that failed): say so, once stopped
    const why = String(live.error).replace(/\s+/g, " ").trim().slice(0, 160).replace(/\.$/, "");
    return mk("error", "urgent", "alert-triangle", `Watching stopped because of a problem: ${why}.`, { id: "start", label: "Start again" });
  }
  let text = "Not watching.";
  if (spend.left != null) text += ` ${money(spend.left)} left${hoursLeft != null ? ` (about ${Math.max(0, Math.floor(hoursLeft))} h)` : ""}`;
  return mk("off", "offline", "eye-off", text, { id: "start", label: "Start watching" });
}

/** "3 times: 08:02, 12:40, 19:15" for an answer that counts events. */
export function countLine(times) {
  const ts = (times || []).slice().sort((a, b) => a - b);
  if (!ts.length) return "Not seen";
  const head = ts.length === 1 ? "Once" : `${ts.length} times`;
  return `${head}: ${ts.map(clock).join(", ")}`;
}
