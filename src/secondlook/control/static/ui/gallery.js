// Component gallery (docs/UI_REDESIGN.md section 5): every component in every state, theme and text-size switches.
import { h, icon, $ } from "./lib/dom.js";
import { lifecycle } from "./lib/format.js";
import { button, iconButton, chip, field, disclosure, facts, segmented } from "./components/controls.js";
import { levelChip, certaintyLabel, statusBanner, appBar, offlineBanner, inlineError } from "./components/status.js";
import { navBar } from "./components/nav.js";
import { cameraTile, pictureBadgeEl } from "./components/camera.js";
import { alertCard, urgentScreen } from "./components/alerts.js";
import { eventRow, eventSheet, clipPlayer, rightWrong } from "./components/events.js";
import { ruleCard } from "./components/rules.js";
import { composer, interpretationCard, templateCard, voiceSheet } from "./components/composer.js";
import { askBar, answerCard, digestCard, personCard } from "./components/ask.js";
import { toast, confirmDialog, emptyState, skeleton } from "./components/feedback.js";

const NOW = Math.floor(Date.now() / 1000);
const ago = (s) => NOW - s;
const root = document.documentElement;
const store = {
  get(k) { try { return localStorage.getItem(k); } catch { return null; } },
  set(k, v) { try { if (v == null) localStorage.removeItem(k); else localStorage.setItem(k, v); } catch { /* storage off: nothing kept */ } },
};

// ---- sample data (plain words, as the app will show them)
const CONFIRM = {
  looks: { p_x: 0.95, gate: { tier: "safety", min_p: 0.6, path: "min_p" } },
  probably: { p_x: 0.72, gate: { tier: "safety", min_p: 0.6, path: "min_p" } },
  possibly: { p_x: 0.41, gate: { tier: "safety", min_p: 0.6, path: "joint" } },
};
const FALL = { id: "a1", level: "urgent", what: "a fall", confirm: CONFIRM.looks, camera: "Dad's room", t: ago(90), clipS: 8,
  why: "Dad went from standing to the floor in under 2 seconds and has not got up.",
  escalation: "Repeats every 2 min. Anna's phone at 03:15 if no one answers." };
const DOOR = { id: "a2", level: "notice", what: "someone at the front door", confirm: CONFIRM.probably, camera: "Front door", t: ago(600), clipS: 6,
  why: "A person stood at the door for 40 seconds after 22:00." };
const STATUS = {
  off: { account: { verified: true }, setup: { state: "done" }, live: { state: "stopped" }, spend: { left: 14 } },
  starting: { account: { verified: true }, setup: { state: "done" }, live: { state: "starting" } },
  watching: { account: { verified: true }, setup: { state: "done" }, live: { state: "ready", until: NOW + 3 * 3600 } },
  ending: { account: { verified: true }, setup: { state: "done" }, live: { state: "ready", until: NOW + 12 * 60 } },
  asleep: { account: { verified: true }, setup: { state: "done" }, live: { state: "stopped", stop_reason: "idle" }, idle_sleep: { minutes: 30 } },
  waking: { account: { verified: true }, setup: { state: "done" }, live: { state: "warming", woke: true } },
  budget: { account: { verified: true }, setup: { state: "done" }, live: { state: "stopped", stop_reason: "budget" }, spend: { left: 0 } },
  setup: { account: { verified: true }, setup: { state: "none" }, live: { state: "stopped" } },
  stopping: { account: { verified: true }, setup: { state: "done" }, live: { state: "stopping" } },
};

// ---- page scaffolding
function section(id, title, note, ...children) {
  return h("section.g-section", { id, aria: { labelledby: `${id}-h` } },
    h("h2", { id: `${id}-h`, text: title }), note && h("p", { text: note }), ...children);
}
const specimen = (label, ...el) => h("div.specimen", {}, h("span.specimen__label", { text: label }), ...el);
const grid = (mod, ...items) => h("div.g-grid", { class: mod ? `g-grid--${mod}` : "" }, ...items);
const toasts = () => $("#toasts");
const say = (text) => toast(toasts(), { text });

function controls() {
  const theme = store.get("lv.gallery.theme") || "system";
  const text = store.get("lv.gallery.text") || "normal";
  const applyTheme = (v) => { if (v === "system") delete root.dataset.theme; else root.dataset.theme = v; store.set("lv.gallery.theme", v === "system" ? null : v); };
  const applyText = (v) => { if (v === "large") root.dataset.text = "large"; else delete root.dataset.text; store.set("lv.gallery.text", v === "large" ? v : null); };
  applyTheme(theme); applyText(text);
  return [
    h("div.ctl", {}, h("span.t-small.t-strong", { text: "Theme" }),
      segmented({ label: "Theme", value: theme, onChange: applyTheme, options: [
        { value: "system", label: "System" }, { value: "dark", label: "Dark", iconName: "moon" },
        { value: "light", label: "Light", iconName: "sun" }, { value: "contrast", label: "High contrast", iconName: "contrast" }] })),
    h("div.ctl", {}, h("span.t-small.t-strong", { text: "Text size" }),
      segmented({ label: "Text size", value: text, onChange: applyText, options: [
        { value: "normal", label: "Normal" }, { value: "large", label: "Large (18 px)", iconName: "text-size" }] })),
  ];
}

// ---- sections
function foundations() {
  const sw = (cls, name) => h(`div.swatch.sw-${cls}`, {}, h("strong", { text: name }), h("code", { text: `--${cls}` }));
  const iconNames = ["home", "activity", "rules", "settings", "camera", "alert-triangle", "bell", "dot", "question", "check", "x", "mic", "send",
    "play", "pause", "stop", "step-back", "step-forward", "chevron", "more", "person", "zone", "lock", "eye-off", "clock", "wifi-off", "refresh",
    "phone", "plus", "trash", "undo", "sun", "moon", "contrast", "text-size", "info"];
  return section("foundations", "Foundations", "Colour roles, status roles, the type scale and the icon sprite. Status colours always come with an icon and a word.",
    h("div.g-swatches", {}, sw("bg", "Background"), sw("surface", "Surface"), sw("surface-2", "Surface 2"), sw("surface-3", "Surface 3"),
      sw("primary", "Primary"), sw("primary-soft", "Primary soft"),
      sw("urgent", "Urgent"), sw("urgent-soft", "Urgent soft"), sw("notice", "Notice"), sw("notice-soft", "Notice soft"),
      sw("ok", "OK"), sw("ok-soft", "OK soft"), sw("info", "Info"), sw("info-soft", "Info soft"), sw("offline", "Offline"), sw("offline-soft", "Offline soft")),
    h("div.type-scale", {},
      h("span.t-xl", { text: "28 · Is Dad all right?" }), h("span.t-lg", { text: "20 · All quiet. Watching 2 cameras" }),
      h("span.t-md", { text: "16 · Body text. Camera offline since 09:14." }), h("span.t-sm", { text: "14 · Secondary text and chips" }),
      h("span.t-xs", { text: "12 · Captions and badges" })),
    h("div.g-icons", {}, iconNames.map((n) => h("div.g-icon", {}, icon(n), h("span", { text: n })))));
}

function buttonsSection() {
  return section("buttons", "Buttons, chips and fields", "44 px targets. One primary action per surface.",
    grid("narrow",
      specimen("Primary", button({ label: "Start watching", iconName: "play", variant: "primary" })),
      specimen("Secondary", button({ label: "Add time", iconName: "plus" })),
      specimen("Quiet", button({ label: "See all", variant: "quiet" })),
      specimen("Danger", button({ label: "Remove", iconName: "trash", variant: "danger" })),
      specimen("Busy", button({ label: "Saving", variant: "primary", busy: true })),
      specimen("Disabled", button({ label: "Save rule", variant: "primary", disabled: true })),
      specimen("Icon buttons", h("div.cluster", {}, iconButton({ iconName: "mic", label: "Speak" }), iconButton({ iconName: "more", label: "More options" }),
        iconButton({ iconName: "refresh", label: "Retry", variant: "secondary" }))),
      specimen("Chips", h("div.cluster", {}, chip({ text: "22:00 - 07:00", iconName: "clock" }), chip({ text: "Hallway", iconName: "zone" }),
        chip({ text: "Anyone", iconName: "person" })))),
    grid("",
      specimen("Field", field({ label: "Camera name", value: "Front door", hint: "Shown on alerts and tiles." })),
      specimen("Field with error", field({ label: "Phone number for Urgent calls", value: "07700 90", error: "This number looks too short. Check the digits." })),
      specimen("Details disclosure", disclosure("Details", facts([["Confirm score", "0.95"], ["Gate", "min_p 0.60 (safety)"], ["Delay", "3.1 s"]]))),
      specimen("Segmented", segmented({ label: "Snooze", value: "2h", options: [{ value: "30m", label: "30 min" }, { value: "2h", label: "2 h" }, { value: "tomorrow", label: "Tomorrow" }] }))));
}

function statusSection() {
  const banner = (label, st, opts = {}) => specimen(label, statusBanner(lifecycle(st, { now: NOW, ...opts }), { onAction: (id) => say(`Action: ${id}`) }));
  return section("status", "App bar and status banner", "The service lifecycle in one vocabulary (section 10). The banner text is a polite live region.",
    specimen("App bar (Watching)", h("div.g-frame", {}, appBar({ title: "Home", banner: lifecycle(STATUS.watching, { now: NOW, cameras: 2 }) }))),
    grid("wide",
      banner("Off", STATUS.off, { hoursLeft: 9.3 }),
      banner("Starting", STATUS.starting, { step: 1, steps: 3 }),
      banner("Watching, all quiet", STATUS.watching, { cameras: 2 }),
      banner("Watching, alerts waiting", STATUS.watching, { cameras: 2, unresolved: 2 }),
      banner("Ending soon", STATUS.ending, { cameras: 2 }),
      banner("Asleep", STATUS.asleep),
      banner("Waking", STATUS.waking, { step: 2, steps: 3 }),
      banner("Budget used up", STATUS.budget),
      banner("Needs setup", STATUS.setup),
      banner("Stopping", STATUS.stopping),
      banner("Can't reach the service", null, { reachable: false }),
      specimen("Offline (this device)", offlineBanner({ since: "09:14", onRetry: () => say("Retrying") }))));
}

function navSection() {
  return section("nav", "Navigation", "Four destinations. A bottom bar below 720 px and a side rail from 720 px; this page uses the real one (resize to see it switch). The badge counts unresolved alerts.",
    grid("wide",
      specimen("Bottom bar", h("div.g-frame", {}, navBar({ current: "home", badges: { home: 2 } }))),
      specimen("Side rail", h("div.g-frame.g-frame--rail", {}, navBar({ current: "activity", badges: { home: 12 }, rail: true }), h("div.grow")))));
}

function cameraSection() {
  const open = () => say("Opens the live view");
  return section("cameras", "Camera tiles", "Every picture carries its age. Old pictures are dimmed; offline cameras offer Retry.",
    grid("",
      specimen("Live, watching", cameraTile({ name: "Living room", ageS: 1, onOpen: open })),
      specimen("Delayed", cameraTile({ name: "Front door", ageS: 12, onOpen: open })),
      specimen("Last image (dimmed)", cameraTile({ name: "Kitchen", ageS: 160, onOpen: open })),
      specimen("Offline + Retry", cameraTile({ name: "Garage", offlineSince: NOW - 3 * 3600, onOpen: open, onRetry: () => say("Retrying the Garage camera") })),
      specimen("Paused", cameraTile({ name: "Bedroom", ageS: 1, watch: "paused", watchDetail: "until 15:00", onOpen: open })),
      specimen("Privacy on", cameraTile({ name: "Bathroom door", ageS: 1, watch: "privacy", onOpen: open })),
      specimen("Loading", cameraTile({ loading: true }))),
    h("div.cluster", {}, ["live", "delayed", "stale", "offline", "none"].map((k) =>
      h("span.g-frame.is-media", { class: "badge-demo" }, pictureBadgeEl({ kind: k, text: { live: "Live", delayed: "Delayed 12 s", stale: "Last image 2 min ago", offline: "Offline since 09:14", none: "No picture yet" }[k] })))));
}

function alertSection() {
  const urgent = urgentScreen(FALL, { contact: { name: "Anna", phone: "+447700900123" }, onHandle: () => say("Marked as handled by you"), onFalse: () => say("Marked as a false alarm") });
  return section("alerts", "Alerts", "Level chip, certainty words, alert cards and the full-screen Urgent screen.",
    grid("narrow",
      specimen("Level chips", h("div.cluster", {}, levelChip("urgent"), levelChip("notice"), levelChip("info"), levelChip("unsure"))),
      specimen("Level chips, solid", h("div.cluster", {}, levelChip("urgent", { solid: true }), levelChip("notice", { solid: true }))),
      specimen("Certainty", h("div.stack.stack--tight", {}, certaintyLabel(CONFIRM.looks, "a fall"), certaintyLabel(CONFIRM.probably, "a fall"),
        certaintyLabel(CONFIRM.possibly, "a fall")))),
    grid("wide",
      specimen("Urgent, open", alertCard(FALL, { now: NOW, onAck: () => say("Acknowledged"), onWrong: () => say("Marked wrong"), onOpen: () => say("Opens the event") })),
      specimen("Notice, open", alertCard(DOOR, { now: NOW })),
      specimen("Possibly - please check (Urgent rule still alerts)", alertCard({ ...FALL, id: "a3", confirm: CONFIRM.possibly, t: ago(40) }, { now: NOW })),
      specimen("Acknowledged by someone", alertCard({ ...FALL, id: "a4", ack: { by: "Anna", t: ago(30) } }, { now: NOW })),
      specimen("Marked wrong", alertCard({ ...DOOR, id: "a5", wrong: true }, { now: NOW })),
      specimen("Loading", alertCard({}, { loading: true }))),
    specimen("Urgent screen (inline preview)", urgentScreen(FALL, { contact: { name: "Anna", phone: "+447700900123" }, inline: true })),
    h("div", {}, button({ label: "Open the Urgent screen", iconName: "alert-triangle", on: () => urgent.present() })));
}

function eventSection() {
  const ev = { ...FALL, rating: null, frames: 16, rule: "Tell me when Dad falls in his room (any time).",
    details: [["Confirm score", "0.95"], ["Gate", "min_p 0.60, safety tier"], ["Proposer score", "0.88"], ["Alert delay", "3.4 s"], ["Clip", "8 s, 16 frames"]] };
  const modal = eventSheet(ev);
  const list = h("ul.event-list", {},
    eventRow({ ...FALL, rating: "right" }, { onOpen: () => modal.present() }),
    eventRow({ ...DOOR, rating: "none" }, { onOpen: () => modal.present() }),
    eventRow({ level: "unsure", what: "someone lying on the sofa", confirm: CONFIRM.possibly, camera: "Living room", t: ago(7200), rating: "wrong" }),
    eventRow({ level: "info", sentence: "Mum took her pills (2 of 2 today)", camera: "Kitchen", t: ago(9000), confirm: CONFIRM.looks }));
  return section("events", "Activity: rows, clip player and event sheet", "Clip first, one plain \"why\", the rule, Right / Wrong; numbers stay under Details.",
    specimen("Event rows (right, not rated, wrong, info)", list),
    grid("wide",
      specimen("Clip player", clipPlayer({ frames: 16 })),
      specimen("Right / Wrong, not rated", rightWrong({})),
      specimen("Right / Wrong, wrong + What was it?", rightWrong({ value: "wrong" }))),
    specimen("Event sheet (inline preview)", eventSheet(ev, { inline: true })),
    h("div", {}, button({ label: "Open the event sheet", iconName: "play", on: () => modal.present() })));
}

function rulesSection() {
  const rule = { sentence: "Tell me when Dad falls in his room", when: "Any time", where: "Dad's room", who: "Dad", level: "urgent", sensitivity: "High", lastAlert: ago(86400 + 3600) };
  return section("rules", "Rule cards", "Each rule as a sentence: what, when, where, who, level, sensitivity, last alert. Snooze and Remove (with Undo).",
    grid("wide",
      specimen("Active, Urgent", ruleCard(rule, { now: NOW, onSnooze: (v) => say(`Snoozed: ${v}`), onRemove: () => removeWithUndo() })),
      specimen("Active, Notice, no alerts yet", ruleCard({ sentence: "Tell me when someone is at the front door after 22:00", when: "22:00 - 07:00", where: "Front door", who: "Anyone", hold: "For 20 s" }, { now: NOW })),
      specimen("Snoozed", ruleCard({ ...rule, snoozedUntil: "14:30" }, { now: NOW })),
      specimen("Camera offline", ruleCard({ ...rule, blockedBy: "Fall watching is off: Dad's room camera is offline since 09:14." }, { now: NOW })),
      specimen("Removed (restorable)", ruleCard({ ...rule, removed: true }, { onRestore: () => say("Rule restored") })),
      specimen("Loading", ruleCard({}, { loading: true }))));
}

function composerSection() {
  const templates = [
    { pack: "Caring for someone", sentence: "Tell me when Dad falls", evidence: "Tested on 120 clips", level: "urgent" },
    { pack: "Caring for someone", sentence: "Tell me if no one is seen in the kitchen by 10:00", evidence: "Routine check", level: "notice" },
    { pack: "Home", sentence: "Tell me when someone is at the front door at night", evidence: "Tested on 80 clips", level: "notice" },
    { pack: "Shop or lab", sentence: "Tell me when there is smoke or fire", evidence: "Tested on 45 clips", level: "urgent" },
  ];
  const parts = [{ key: "what", label: "What", value: "Dad is on the floor" }, { key: "where", label: "Where", value: "Living room" },
    { key: "when", label: "When", value: "Any time" }, { key: "who", label: "Tell", value: "Anna and Ben" }];
  const pick = (k) => say(`Change: ${k}`);
  const voiceModal = voiceSheet({ state: "hearing", transcript: "tell me when mum gets up at night", onStop: () => voiceModal.close() });
  return section("composer", "Composer", "Templates first, then words or voice, then the interpretation to confirm. Nothing is added silently.",
    specimen("Empty (templates first)", composer({ templates, state: "empty" })),
    grid("wide",
      specimen("Template card", templateCard(templates[0])),
      specimen("Reading the rule", interpretationCard({ state: "loading" })),
      specimen("Interpretation, Urgent", interpretationCard({ parts, level: "urgent", onEditPart: pick, onSave: () => say("Rule saved") })),
      specimen("Interpretation, Notice + idle sleep warning", interpretationCard({ parts, level: "notice", idleWarning: true, onEditPart: pick })),
      specimen("One question at a time", interpretationCard({ parts: parts.slice(0, 2), state: "question", question: { text: "Which room is \"the lounge\"?", choices: ["Living room", "Front room", "Somewhere else"] } })),
      specimen("Cannot be watched yet", interpretationCard({ state: "unsupported", unsupported: "Telling whether the oven is on needs a heat sensor; cameras only see what is visible." })),
      specimen("Could not read the words", composer({ text: "tel me wen", state: "error" }))),
    specimen("Typed and interpreted", composer({ text: "Tell me when Dad is on the floor in the living room", state: "interpreted", interpretation: { parts, level: "urgent", onEditPart: pick } })),
    grid("",
      specimen("Voice: listening", voiceSheet({ state: "listening", inline: true })),
      specimen("Voice: live transcript", voiceSheet({ state: "hearing", transcript: "tell me when mum gets up at night", inline: true })),
      specimen("Voice: done", voiceSheet({ state: "done", transcript: "Tell me when Mum gets up at night.", inline: true })),
      specimen("Voice: microphone blocked", voiceSheet({ state: "blocked", inline: true }))),
    h("div", {}, button({ label: "Open the voice sheet", iconName: "mic", on: () => voiceModal.present() })));
}

function askSection() {
  return section("ask", "Ask bar, answers, digest and people", "One input for rules and questions; answers cite their times.",
    grid("wide",
      specimen("Ask bar", askBar({ onSend: (q) => say(`Sent: ${q}`), onMic: () => say("Opens the voice sheet") })),
      specimen("Ask bar, sending", askBar({ value: "Did Mum take her pills today?", state: "sending" })),
      specimen("Ask bar, service unreachable", askBar({ state: "offline" }))),
    grid("wide",
      specimen("Answer with count and times", answerCard({ question: "Did Mum take her pills today?", text: "Yes, twice today.", times: [ago(9000), ago(30000)], clips: 2, onTime: () => say("Opens the clip") })),
      specimen("Answer: not seen", answerCard({ question: "Did anyone open the back door?", state: "none", text: "No one was seen at the back door today." })),
      specimen("Answer loading", answerCard({ question: "When did Dad get up?", state: "loading" })),
      specimen("Answer error", answerCard({ question: "When did Dad get up?", state: "error" }))),
    grid("wide",
      specimen("Daily digest", digestCard({ items: [
        { iconName: "alert-triangle", text: "1 Urgent alert, handled by Anna at 03:12" },
        { iconName: "bell", text: "2 Notices at the front door" },
        { iconName: "check", text: "Mum took her pills at 08:02 and 19:15" },
        { iconName: "clock", text: "Dad got up at 07:10" }] })),
      specimen("Weekly summary", digestCard({ title: "This week", kind: "week", items: [
        { iconName: "bell", text: "9 alerts, 2 reported as wrong" }, { iconName: "check", text: "Pills taken on 7 of 7 days" }] })),
      specimen("Digest, nothing yet", digestCard({ empty: true }))),
    grid("",
      specimen("Person: named with consent", personCard({ name: "Dad", consent: "given", by: "Dad", date: "12 Nov 2026" })),
      specimen("Person: waiting for consent", personCard({ name: "Mum", consent: "pending" })),
      specimen("Person: not named", personCard({ consent: "none" })),
      specimen("Person: visitor", personCard({ consent: "visitor" }))));
}

function removeWithUndo() {
  toast(toasts(), { text: "Rule removed.", undo: () => say("Rule restored") });
}

function feedbackSection() {
  const host = h("div.toast-host.toast-host--static");
  toast(host, { text: "Rule removed.", undo: () => {}, persist: true });
  toast(host, { text: "Test alert sent to Anna.", tone: "ok", persist: true });
  const ask = async () => {
    const ok = await confirmDialog({ title: "Remove this rule?", body: "\"Tell me when Dad falls\" stops at once. You can restore it from Rules." }).present();
    if (ok) removeWithUndo();
  };
  return section("feedback", "Feedback and states", "Toasts with Undo (10 s), confirm dialogs (focus stays inside and returns), empty, loading and error states.",
    grid("wide",
      specimen("Toasts", host),
      specimen("Confirm dialog (inline preview)", confirmDialog({ title: "Remove this rule?", body: "\"Tell me when Dad falls\" stops at once. You can restore it from Rules.", inline: true })),
      specimen("Live demos", h("div.cluster", {}, button({ label: "Remove a rule", iconName: "trash", on: ask }),
        button({ label: "Show a toast", on: () => say("Saved.") })))),
    grid("wide",
      specimen("Empty: Home, no cameras", emptyState({ iconName: "camera", title: "No cameras yet", text: "Add this phone, another phone, this computer or an IP camera.", actionLabel: "Add a camera" })),
      specimen("Empty: Activity", emptyState({ iconName: "activity", title: "Nothing has happened yet", text: "Alerts, answers and the daily summary appear here." })),
      specimen("Empty: Rules", emptyState({ iconName: "rules", title: "No rules yet", text: "Start from a common rule or say what to watch for.", actionLabel: "New rule" })),
      specimen("Skeleton", skeleton({ lines: 3, media: true })),
      specimen("Inline error", inlineError({ text: "The cameras could not be loaded: the service did not answer.", onAction: () => say("Retrying") }))));
}

// ---- mount
function mount() {
  $("#controls").append(...controls());
  $("#nav-slot").append(navBar({ current: "settings", badges: { home: 2 } }));
  $("#gallery").append(foundations(), statusSection(), navSection(), cameraSection(), alertSection(), eventSection(), rulesSection(),
    composerSection(), askSection(), buttonsSection(), feedbackSection());
}
mount();
