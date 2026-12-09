// Settings (section 3): Cameras, People, Notifications, Privacy and data, Sound and voice, Service, Advanced. A list of sections on
// phones (#/settings), one section per route (#/settings/<section>); on wide screens the list stays beside the section.
import { h, icon, nextId, clear } from "../lib/dom.js";
import { clock, money, duration, relTime } from "../lib/format.js";
import { SETTINGS_SECTIONS, cameraList, zonesBody, cap, listText, aliasBody, quietText, hhmm, camQs, urgentRules as urgentOf, idleOptions } from "../lib/model.js";
import { button, field, disclosure, facts, segmented, chip } from "../components/controls.js";
import { inlineError } from "../components/status.js";
import { personCard } from "../components/ask.js";
import { emptyState, skeleton } from "../components/feedback.js";
import { zoneEditor } from "../components/zones.js";
import { addCameraOptions, pairDialog } from "./onboarding.js";
import { serverForm } from "../lib/server.js";
import { prefs } from "../store.js";

const CHANNELS = { telegram: "Telegram", ntfy: "ntfy (phone app)", email: "Email", sms: "Text message (SMS)", call: "Phone call", discord: "Discord",
  slack: "Slack", webhook: "Webhook", push: "This app's push" };

// The apps alerts can go to, and what each needs (saved by the control service as the account's Secret lv-notify; never shown again)
const APPS = [
  { id: "discord", name: "Discord", channels: ["discord"],
    how: "In Discord: Server settings, Integrations, Webhooks, New webhook, then Copy webhook URL.",
    fields: [["LV_DISCORD_WEBHOOK", "Webhook URL", "discord.com/api/webhooks/…"]] },
  { id: "twilio", name: "Phone call and text message", channels: ["call", "sms"],
    how: "Uses a Twilio account (twilio.com). From the Twilio console: the Account SID, the Auth token and your Twilio phone number.",
    fields: [["LV_TWILIO_SID", "Account SID", "AC…"], ["LV_TWILIO_TOKEN", "Auth token", "", "password"],
      ["LV_TWILIO_FROM", "Your Twilio number", "+1…", "tel"], ["LV_TWILIO_TO", "Numbers to call and text", "+91…, +91…", "tel"]] },
  { id: "telegram", name: "Telegram", channels: ["telegram"],
    how: "Make a bot with @BotFather and copy its token; send your bot a message, then use your chat id (for example from @userinfobot).",
    fields: [["LV_TELEGRAM_TOKEN", "Bot token", "123456:ABC…", "password"], ["LV_TELEGRAM_CHAT", "Chat id", "123456789"]] },
  { id: "slack", name: "Slack", channels: ["slack"], how: "In Slack: create an Incoming Webhook for a channel and copy its URL.",
    fields: [["LV_SLACK_WEBHOOK", "Webhook URL", "hooks.slack.com/services/…"]] },
  { id: "ntfy", name: "ntfy (phone app)", channels: ["ntfy"], how: "Install ntfy and subscribe to a topic of your own. Type only the topic name. An access token is needed only for a protected topic.",
    fields: [["LV_NTFY_TOPIC", "Topic", "my-home-alerts"], ["LV_NTFY_TOKEN", "Access token (optional)", "tk_…", "password"], ["LV_NTFY_URL", "Server (optional)", "ntfy.sh"]] },
  { id: "email", name: "Email", channels: ["email"], how: "An SMTP server that can send mail, for example your mail provider's.",
    fields: [["LV_SMTP_HOST", "SMTP server", "smtp.gmail.com"], ["LV_SMTP_PORT", "Port (optional)", "587"], ["LV_SMTP_USER", "User (optional)", ""],
      ["LV_SMTP_PASS", "Password (optional)", "", "password"], ["LV_SMTP_FROM", "From", "alerts@example.com", "email"], ["LV_SMTP_TO", "To", "you@example.com", "email"]] },
  { id: "webhook", name: "Webhook (your own app)", channels: ["webhook"], how: "Each alert is sent as JSON to this address.",
    fields: [["LV_WEBHOOK_URL", "Address", "Your app’s address"]] },
];

/** "Connect your apps": one card per app; the settings go to the control service (they work at once while watching). */
function connectApps(ctx) {
  const { api, store } = ctx;
  const box = h("div.stack.stack--tight");
  let saved = { configured: {}, filled: [] };
  const draw = () => {
    clear(box);
    box.append(h("p.t-small.t-muted", { text: "Connect the apps you want alerts in. What you type is saved on your Modal account and never shown again." }));
    for (const app of APPS) {
      const on = app.channels.some((c) => saved.configured[c]);
      if (app.id === "twilio" && !on) continue;      // calls and texts are paid (Twilio): shown only once connected
      const inputs = app.fields.map(([key, label, ph, type]) => {
        const has = saved.filled.includes(key);
        const f = field({ label, placeholder: has ? "Saved. Type to change it." : ph, type: type || "text", autocomplete: "off" });
        f.querySelector("input").dataset.key = key;
        return f;
      });
      const save = async (clearAll) => {
        const values = {};
        for (const f of inputs) {
          const i = f.querySelector("input");
          if (clearAll) values[i.dataset.key] = "";
          else if (i.value.trim()) values[i.dataset.key] = i.value.trim();
        }
        if (!Object.keys(values).length) { ctx.toast("Type the settings first."); return; }
        try {
          const r = await api.ctl("notify/channels", { values });
          saved = r;
          const now = app.channels.some((c) => r.configured[c]);
          const working = r.live && app.channels.some((c) => r.live[c]);
          ctx.toast(clearAll ? `${app.name} disconnected.` : now ? (working ? `${app.name} connected. Send a test to check it.`
            : `${app.name} saved. It starts working when you start watching.`) : `${app.name} still needs: ${app.fields.filter(([k, l]) => !r.filled.includes(k) && !/optional/i.test(l)).map(([, l]) => l).join(", ")}.`,
          { tone: now || clearAll ? "ok" : undefined });
          draw();
          if (store.get().status?.live?.state === "ready") ctx.actions.loadNotify();
        } catch (e) { ctx.toast(api.explain(e, "Saving")); }
      };
      box.append(h("details.disclosure.app-card", {},
        h("summary.disclosure__summary", {}, h("span", { text: app.name }),
          h(`span.chip${on ? ".chip--ok" : ""}`, { text: on ? "Connected" : "Not connected" }), icon("chevron")),
        h("div.disclosure__body.stack.stack--tight", {}, h("p.t-small.t-muted", { text: app.how }), ...inputs,
          h("div.cluster", {}, button({ label: on ? "Save changes" : "Connect", iconName: "check", variant: "primary", on: () => save(false) }),
            on && button({ label: "Disconnect", iconName: "x", variant: "quiet", on: () => save(true) })))));
    }
  };
  draw();
  api.ctl("notify/channels").then((r) => { saved = r; draw(); }, () => {});
  return box;
}

function section(title, ...children) {
  const id = nextId("sec");
  return h("section.card.stack.settings-card", { aria: { labelledby: id } }, h("h2", { id, text: title }), ...children);
}
function toggle({ label, checked, hint = "", onChange }) {
  const id = nextId("tg");
  const input = h("input.switch__input", { id, type: "checkbox", role: "switch", on: { change: () => onChange(input.checked, input) } });
  input.checked = !!checked;
  return h("div.switch", {}, input, h("label.switch__label", { for: id }, h("span.t-strong", { text: label }), hint && h("span.t-small.t-muted", { text: hint })));
}
function selectField({ label, value, options, onChange, hint = "" }) {
  const id = nextId("sel");
  const sel = h("select.input.select", { id, on: { change: () => onChange(sel.value) } }, options.map(([v, t]) => h("option", { value: String(v), text: t })));
  sel.value = String(value);
  return h("div.field", {}, h("label.field__label", { for: id, text: label }), hint && h("p.field__hint", { text: hint }), sel);
}
function download(name, blob) {
  const a = h("a", { href: URL.createObjectURL(blob), download: name });
  document.body.append(a); a.click(); a.remove();
  setTimeout(() => URL.revokeObjectURL(a.href), 2000);
}
const needsLive = (ctx, what) => emptyState({ iconName: "eye-off", title: `${what} show while watching`, text: "These settings are kept by the watching service. Start it to change them.",
  actionLabel: "Start watching", actionIcon: "play", onAction: () => ctx.startDialog() });

// ---- Cameras
function cameras(ctx) {
  const { store, api } = ctx;
  const box = h("div.stack.stack--loose");
  const running = ["ready", "warming"].includes(store.get().status?.live?.state);
  const listBox = h("div.stack");
  /** A camera's name is kept by the service (POST cameras/name {cam: slot}); a service without it keeps it on this device. */
  async function saveName(c, name) {
    try {
      await api.live("cameras/name", { body: { cam: c.slot, name } });
      ctx.toast(name ? `Named ${name}.` : "Name removed.", { tone: "ok" });
      ctx.actions.loadState(); ctx.actions.loadSlots();
    } catch (e) {
      if (e.status !== 404 && e.status !== 405) { ctx.toast(api.explain(e, "Naming the camera")); return; }
      const camNames = { ...store.get().camNames, [c.id]: name || undefined };
      prefs.set("camNames", camNames); store.set({ camNames });
      ctx.toast("Name saved on this device.", { tone: "ok" });
    }
  }
  const renderList = () => {
    const st = store.get();
    const slots = st.slots && st.slots.length ? st.slots : null;
    const cams = slots || cameraList(st.state, st.camNames);
    clear(listBox);
    if (!cams.length) { listBox.append(h("p.t-muted", { text: st.state ? "No camera is connected." : "Cameras show while watching is on." })); return; }
    for (const c of cams) {
      const f = field({ label: "Name", value: c.name, hideLabel: false, attrs: { maxlength: 40 },
        hint: c.slot == null ? "Kept on this device: one camera is watched at a time." : "For example: Dad's room, Front door." });
      const inp = f.querySelector("input");
      inp.addEventListener("change", () => saveName(c.slot == null ? { id: c.id, slot: -1 } : c, inp.value.trim()));
      listBox.append(h("article.card.stack.stack--tight.camera-row", {},
        h("div.cluster.cluster--between", {}, h("h3", { text: c.name }),
          chip({ text: c.active ? (c.paused ? "Paused" : "Showing") : "Standby", tone: c.active && !c.paused ? "ok" : "offline", iconName: c.active ? "camera" : "pause" })),
        f,
        !c.active && button({ label: "Show this camera", iconName: "camera", variant: "secondary", on: () => {
          const ev = ctx.events();
          if (ev && ev.send({ type: "use_camera", id: c.id })) ctx.toast("Switching camera…"); else ctx.toast("Not connected right now.");
        } }),
        c.slot != null && running && (c.pausedUntil
          ? h("div.cluster", {}, h("p.t-small", { text: `Not watched until ${clock(c.pausedUntil)}.` }),
            button({ label: "Watch again", iconName: "play", variant: "secondary", on: () => ctx.actions.pauseCamera(c.slot, 0) }))
          : button({ label: "Pause watching 1 h", iconName: "pause", variant: "secondary", on: () => ctx.actions.pauseCamera(c.slot, 60) }))));
    }
  };
  const unsub = store.subscribe(() => { if (!listBox.contains(document.activeElement)) renderList(); }, ["state", "camNames", "slots"]);
  renderList();
  const zoneBox = h("div.stack");
  const darkBox = h("div");
  box.append(section("Your cameras", listBox),
    section("Add a camera", addCameraOptions(ctx, { running })),
    section("Zones and privacy masks", h("p.t-small.t-muted", { text: "A zone is a named area rules can use. A privacy mask is never looked at: nothing inside it is watched or kept." }), zoneBox),
    section("Picture checks", darkBox));
  // more than one camera: zones, masks and the picture check of one camera at a time (?cam=<slot>)
  const slotPick = h("div");
  let zoneCam = store.get().cam || 0, zoneUrl = "";
  const dropPic = () => { if (zoneUrl) { URL.revokeObjectURL(zoneUrl); zoneUrl = ""; } };
  async function loadZones() {
    if (!running) { zoneBox.replaceChildren(h("p.t-muted", { text: "Zones can be drawn while watching is on." })); return; }
    const n = zoneCam;
    zoneBox.replaceChildren(skeleton({ lines: 2, media: true, label: "Loading zones" }));
    let zones = [];
    try { zones = (await api.live(`zones?${camQs(n)}`)).zones || []; } catch (e) { zoneBox.replaceChildren(inlineError({ text: "Zones did not load.", actionLabel: "" })); return; }
    const img = h("img.zone-pic", { alt: "" });
    try {
      const r = await api.live(`frame.jpg?${camQs(n)}`, { raw: true });
      if (r.status === 200) { const url = URL.createObjectURL(await r.blob()); dropPic(); zoneUrl = url; img.src = url; }
    } catch (e) { /* no picture: shapes still draw */ }
    if (n !== zoneCam) return;      // another camera was picked meanwhile
    const ed = zoneEditor({ picture: img, zones, onSave: async (list) => (await api.live(`zones?${camQs(n)}`, { body: zonesBody(list) })).zones });
    zoneBox.replaceChildren(ed);
  }
  async function renderDark() {
    const n = zoneCam;
    let health = n > 0 ? {} : store.get().state?.camera_health || {};
    // the full state of the slot: the events socket's state has no camera_health, so the store's copy can be old
    if (running) { try { health = (await api.live(`state?${camQs(n)}`)).camera_health || health; } catch (e) { /* the default */ } }
    if (n !== zoneCam) return;
    darkBox.replaceChildren(toggle({ label: "Dark is normal at night", checked: !!health.dark_ok,
      hint: "No warning about a dark picture (a bedroom at night). Covered or frozen pictures are still reported.",
      onChange: async (on, input) => {
        try { await api.live(`health/settings?${camQs(n)}`, { body: { dark_ok: on } }); ctx.toast("Saved.", { tone: "ok" }); }
        catch (e) { input.checked = !on; ctx.toast(api.explain(e, "Saving")); }
      } }));
  }
  const slotsNow = store.get().slots || [];
  if (slotsNow.length > 1) {
    slotPick.append(h("div.scroll-x", {}, segmented({ label: "Camera", value: zoneCam,
      options: slotsNow.map((c) => ({ value: c.slot, label: c.name, iconName: "camera" })),
      onChange: (v) => { zoneCam = Number(v) || 0; loadZones(); renderDark(); } })));
  }
  zoneBox.before(slotPick);
  loadZones();
  renderDark();
  box.cleanup = () => { unsub(); dropPic(); };
  return box;
}

// ---- People
function people(ctx) {
  const { store, api } = ctx;
  const box = h("div.stack.stack--loose");
  const formBox = h("div");
  let lastKey = "";

  function nameForm(label, current = "") {
    const nameF = field({ label: `Name for ${label}`, value: current, attrs: { maxlength: 32 } });
    let by = "the person";
    const today = new Date();
    const dateF = field({ label: "Date of consent", type: "date", value: `${today.getFullYear()}-${String(today.getMonth() + 1).padStart(2, "0")}-${String(today.getDate()).padStart(2, "0")}` });
    const ok = h("input", { type: "checkbox", id: nextId("ok") });
    formBox.replaceChildren(h("form.card.stack", { on: { submit: async (e) => {
      e.preventDefault();
      const name = nameF.querySelector("input").value.trim(), date = dateF.querySelector("input").value;
      if (!name || !date || !ok.checked) { ctx.toast("Fill in the name and the date, and tick the box."); return; }
      try {
        await api.live("faces/alias", { body: aliasBody(label, name, by, date) });
        ctx.toast(`${label} is now ${name}.`, { tone: "ok" });
        formBox.replaceChildren();
        ctx.actions.loadState();
      } catch (err) { ctx.toast(api.explain(err, "Naming")); }
    } } }, nameF,
    h("div.field", {}, h("p.field__label", { text: "Who agreed to this name" }),
      segmented({ label: "Who agreed to this name", value: by, onChange: (v) => { by = v; },
        options: [{ value: "the person", label: "The person", iconName: "person" }, { value: "guardian", label: "Their guardian", iconName: "lock" }]}),
      h("p.field__hint", { text: "Name a person only with their consent (or their guardian's). Visitors are never named." })),
    dateF,
    h("div.check", {}, ok, h("label", { for: ok.id, text: "This person (or their guardian) agreed to be named, and knows the name can be forgotten at any time." })),
    h("div.cluster", {}, button({ label: "Save the name", iconName: "check", variant: "primary", type: "submit" }), button({ label: "Cancel", variant: "quiet", on: () => formBox.replaceChildren() }))));
    formBox.querySelector("input").focus();
  }

  function draw() {
    if (formBox.contains(document.activeElement)) return;
    const st = store.get();
    if (!st.state) {
      if (lastKey !== "off") { lastKey = "off"; box.replaceChildren(needsLive(ctx, "People")); }
      return;
    }
    const faces = st.state.faces || null;
    const namedFromApi = (faces && Array.isArray(faces.people_named) && faces.people_named.length)
      ? faces.people_named.map((p) => ({ name: p.name, ref: p.label || p.pid || p.name, consent: p.consent || null }))
      : Object.entries((faces && faces.names) || {}).map(([label, name]) => ({ name, ref: label, consent: null }));
    const liveNamedLabels = new Set(Object.keys((faces && faces.names) || {}));
    const focusLabels = (st.state.focus?.people || []).map((p) => p.label);
    const trackLabels = (st.state.tracks?.persons || []).map((p) => p.label).filter(Boolean);
    const inView = [...new Set([...focusLabels, ...trackLabels])].filter((l) => l && !liveNamedLabels.has(l));
    const ret = faces ? String(faces.retention || "off") : "off";
    const key = JSON.stringify([namedFromApi, inView, faces ? faces.people || 0 : null, ret]);
    if (key === lastKey) return;
    lastKey = key;

    const list = h("div.stack");
    for (const p of namedFromApi) {
      const c = p.consent;
      list.append(personCard({ name: p.name, consent: c ? "given" : "pending", by: c ? (c.by === "guardian" ? "a guardian" : p.name) : "", date: c ? c.date : "",
        onAsk: () => nameForm(p.ref, p.name),
        onRevoke: async () => {
          if (!(await ctx.confirm({ title: `Forget the name ${p.name}?`, body: "The name and its consent record are removed from every rule and from the history. This cannot be undone.", confirmLabel: "Forget the name" }))) return;
          try { await api.live("faces/forget_name", { body: { name: p.name } }); ctx.toast(`Forgot ${p.name}.`); ctx.actions.loadState(); }
          catch (e) { ctx.toast(api.explain(e, "Forgetting the name")); }
        } }));
    }
    box.replaceChildren(
      section("Named people",
        namedFromApi.length ? list : h("p.t-muted", { text: "No one is named. People are shown as \"a person\"." }),
        inView.length > 0 && h("div.stack.stack--tight", {}, h("p.t-small", { text: "People in view now:" }),
          h("div.cluster", {}, inView.map((l) => button({ label: `Name ${l}`, iconName: "plus", variant: "secondary", on: () => nameForm(l) })))),
        formBox),
      section("Face memory",
        h("p.t-small.t-muted", { text: "When on, faces of people in view are kept so a person is recognised after leaving and coming back." }),
        !faces ? h("p", { text: "Face memory is off on this service." }) : h("div.stack", {},
          h("p", { text: `Remembers ${faces.people || 0} ${faces.people === 1 ? "person" : "people"}. Kept for: ${ret}.` }),
          selectField({ label: "Keep faces for", value: /^\d+h$/.test(ret) ? "hours" : /^\d+d$/.test(ret) ? "days" : ret === "always" ? "always" : "week",
            options: [["hours", "6 hours"], ["days", "2 days"], ["week", "A week"], ["always", "Until forgotten"]],
            onChange: async (mode) => {
              try { await api.live("faces/retention", { body: { mode, value: mode === "hours" ? 6 : mode === "days" ? 2 : null } }); ctx.toast("Saved.", { tone: "ok" }); ctx.actions.loadState(); }
              catch (e) { ctx.toast(api.explain(e, "Saving")); }
            } }),
          h("div.cluster", {},
            button({ label: "Export", iconName: "send", variant: "secondary", on: async () => {
              try { download("face-memory-export.json", await (await api.live("faces/export", { raw: true })).blob()); } catch (e) { ctx.toast(api.explain(e, "Export")); }
            } }),
            button({ label: "Forget all faces", iconName: "trash", variant: "danger", on: async () => {
              if (!(await ctx.confirm({ title: "Forget every face?", body: "All stored faces are deleted. This cannot be undone.", confirmLabel: "Forget all" }))) return;
              try { const j = await api.live("faces/forget_all", { body: {} }); ctx.toast(`Forgot ${j.forgotten ?? "all"} people.`); ctx.actions.loadState(); } catch (e) { ctx.toast(api.explain(e, "Forgetting")); }
            } })))));
  }
  draw();
  box.cleanup = store.subscribe(draw, ["state"]);
  return box;
}

/** Quiet hours of the notifier (s.quiet: [[start_min, end_min]] local time): Notice alerts are held and summarised when they end;
 * Urgent alerts are never held. Shown only when the service has them. */
function quietBox(s) {
  if (!Array.isArray(s.quiet)) return null;
  const box = h("div.stack.stack--tight");
  const times = Array.from({ length: 48 }, (_, i) => [i * 30, hhmm(i * 30)]);
  const draw = () => {
    const on = s.quiet.length > 0;
    const w = s.quiet[0] || [22 * 60, 7 * 60];
    box.replaceChildren(
      toggle({ label: "Quiet hours", checked: on, hint: on ? `${quietText(s.quiet)}: Notice alerts wait and come as one summary when quiet hours end. Urgent alerts always come at once.`
        : "Hold Notice alerts at night. Urgent alerts always come at once.", onChange: (v) => { s.quiet = v ? [w] : []; draw(); } }),
      ...(on ? [h("div.cluster", {},      // native replaceChildren writes `false` as text: no times when quiet hours are off
        selectField({ label: "From", value: w[0], options: times, onChange: (v) => { s.quiet = [[Number(v), w[1]]]; draw(); } }),
        selectField({ label: "Until", value: w[1], options: times, onChange: (v) => { s.quiet = [[w[0], Number(v)]]; draw(); } }))] : []));
  };
  draw();
  return box;
}

// ---- Notifications
function notifications(ctx) {
  const { store, api } = ctx;
  const box = h("div.stack.stack--loose");
  const body = h("div.stack");
  const meF = field({ label: "Your name", value: store.get().deviceName || "", placeholder: "Anna", attrs: { maxlength: 32 },
    hint: "Shown to everyone when you acknowledge an alert from this device: \"Anna is handling it\"." });
  meF.querySelector("input").addEventListener("change", (e) => {
    const v = e.target.value.trim().replace(/\s+/g, " ").slice(0, 32);
    prefs.set("deviceName", v); store.set({ deviceName: v });
    ctx.toast(v ? `Alerts you acknowledge show "${v}".` : "Alerts you acknowledge show no name.", { tone: "ok" });
  });
  box.append(section("Connect your apps", connectApps(ctx)), section("Who gets alerts", body), section("Your name on this device", meF));
  const contactBox = h("div.stack");
  box.append(section("Call or text from an Urgent alert", contactBox));
  const c = prefs.get("contact", {}) || {};
  const nameF = field({ label: "Name", value: c.name || "", placeholder: "Anna" });
  const phoneF = field({ label: "Phone number", value: c.phone || "", type: "tel", autocomplete: "tel", placeholder: "+91…" });
  contactBox.append(h("p.t-small.t-muted", { text: "The Urgent pop-up gets Call and Text buttons for this number. Kept on this device only." }), nameF, phoneF,
    button({ label: "Save", iconName: "check", variant: "secondary", on: () => {
      prefs.set("contact", { name: nameF.querySelector("input").value.trim(), phone: phoneF.querySelector("input").value.trim() });
      ctx.toast("Saved on this device.", { tone: "ok" });
    } }));
  const render = (v) => {
    clear(body);
    if (!v || v.off) { body.append(v && v.off ? h("p", { text: "Notifications are off on this service (no history store)." }) : needsLive(ctx, "Notification settings")); return; }
    const s = { level1: [], level2: [], escalate_after_s: 300, include_image: true, notify_health: true, ...(v.settings || {}) };
    const conf = v.configured || {};
    const any = Object.values(conf).some(Boolean);
    body.append(h("p.t-small.t-muted", { text: !any ? "No app is connected yet. Connect one above, then choose here when it gets alerts."
      : "Alerts go at once to every app ticked here." }));
    const rows = h("div.stack.stack--tight");
    for (const ch of (v.channels || []).filter((c) => conf[c])) {
      const mk = (lv, label) => {
        const id = nextId("ch");
        const cb = h("input", { type: "checkbox", id, disabled: !conf[ch], dataset: { lv } });
        cb.checked = (s[lv] || []).includes(ch);
        cb.addEventListener("change", () => { s[lv] = cb.checked ? [...new Set([...(s[lv] || []), ch])] : (s[lv] || []).filter((x) => x !== ch); });
        return h("div.check", {}, cb, h("label", { for: id, text: label }));
      };
      rows.append(h("div.channel", {}, h("p.t-strong", {}, h("span", { text: CHANNELS[ch] || ch })),
        h("div.cluster", {}, mk("level1", "Send alerts here"))));
    }
    body.append(rows,
      toggle({ label: "Include a picture", checked: s.include_image, hint: "The alert message carries a still of the moment.", onChange: (on) => { s.include_image = on; } }),
      toggle({ label: "Camera problems", checked: s.notify_health, hint: "A message when a camera is covered, dark or stops sending.", onChange: (on) => { s.notify_health = on; } }),
      quietBox(s),
      h("div.cluster", {},
        button({ label: "Save", iconName: "check", variant: "primary", on: async () => {
          try {
            const out = await api.live("notify/settings", { body: { level1: s.level1, level2: s.level2, escalate_after_s: s.escalate_after_s,
              include_image: s.include_image, notify_health: s.notify_health,
              ...(Array.isArray(v.settings?.quiet) ? { quiet: s.quiet, quiet_tz_offset_min: new Date().getTimezoneOffset() } : {}) } });
            store.set({ notify: out }); ctx.toast("Saved.", { tone: "ok" });
          } catch (e) { ctx.toast(api.explain(e, "Saving")); }
        } }),
        button({ label: "Send a test", iconName: "send", variant: "secondary", disabled: !any, on: async () => {
          try {
            const r = (await api.live("notify/test", { body: {} })).results || {};
            const ok = Object.entries(r).filter(([, x]) => x && x.ok).map(([k]) => CHANNELS[k] || k);
            const bad = Object.entries(r).filter(([, x]) => x && !x.ok).map(([k, x]) => `${CHANNELS[k] || k} (${x.error || "failed"})`);
            ctx.toast(ok.length ? `Test sent to ${listText(ok)}.${bad.length ? ` Not sent to ${listText(bad)}.` : ""}`
              : `The test was not sent${bad.length ? `: ${listText(bad)}` : ""}. Check the channel setup.`);
          } catch (e) { ctx.toast(api.explain(e, "The test")); }
        } })));
  };
  const unsub = store.subscribe((st) => render(st.notify), ["notify"]);
  render(store.get().notify);
  if (["ready"].includes(store.get().status?.live?.state)) ctx.actions.loadNotify();
  box.cleanup = unsub;
  return box;
}

// ---- Privacy and data
function privacy(ctx) {
  const { api } = ctx;
  const box = h("div.stack.stack--loose");
  const retBox = h("div");
  box.append(section("How long things are kept", retBox));
  (async () => {
    try {
      const j = await api.live("history/retention");
      retBox.replaceChildren(selectField({ label: "Keep alerts, clips and the person history for", value: j.keep_days,
        options: [[1, "1 day"], [7, "7 days"], [30, "30 days"], [90, "90 days"], ...([1, 7, 30, 90].includes(j.keep_days) ? [] : [[j.keep_days, `${j.keep_days} days`]])],
        hint: "Anything older is deleted every day. Shorter takes effect at once.",
        onChange: async (v) => {
          try { const r = await api.live("history/retention", { body: { keep_days: Number(v) } }); ctx.toast(r.purging ? "Saved. Older items are being deleted." : "Saved.", { tone: "ok" }); }
          catch (e) { ctx.toast(api.explain(e, "Saving")); }
        } }));
    } catch (e) { retBox.replaceChildren(e.status === 503 && !e.off ? needsLive(ctx, "Privacy settings") : inlineError({ text: "Did not load.", actionLabel: "" })); }
  })();
  box.append(section("Forget",
    h("p.t-small.t-muted", { text: "Deletes the person history: what people did and when. Alerts and their clips stay until they expire." }),
    button({ label: "Forget the person history", iconName: "trash", variant: "danger", on: async () => {
      if (!(await ctx.confirm({ title: "Forget the whole person history?", body: "Every remembered action of every person is deleted. This cannot be undone.", confirmLabel: "Forget everything" }))) return;
      try { const j = await api.live("memory/forget", { body: { all: true } }); ctx.toast(`Forgot ${j.forgotten?.rows ?? 0} records.`); }
      catch (e) { ctx.toast(api.explain(e, "Forgetting")); }
    } })));
  const viewsBox = h("div");
  box.append(section("Who opened clips", h("p.t-small.t-muted", { text: "Every time an alert's clip is opened here, the service notes when and the name set on that device. Kept as long as the alerts." }), viewsBox));
  (async () => {
    try {
      const j = await api.live("history/clip_views?limit=50");
      const rows = j.views || [];
      const now = Date.now() / 1000;
      viewsBox.replaceChildren(rows.length ? h("ul.bullets", {}, ...rows.map((v) => h("li", {
        text: `${relTime(v.wall, now)}: ${v.viewer || "someone without a device name"} opened ${v.kind === "frame" ? "a still of" : "the clip of"} ${v.rule ? `"${v.rule}"` : "an alert"}` })))
        : h("p.t-small", { text: "No clip has been opened yet." }));
    } catch (e) { viewsBox.replaceChildren(e.status === 503 && !e.off ? needsLive(ctx, "The clip log") : inlineError({ text: "Did not load.", actionLabel: "" })); }
  })();
  box.append(section("What leaves this service",
    h("ul.bullets", {},
      h("li", { text: "Camera pictures and push-to-talk audio go only to the SecondLook service in your own cloud account; no outside AI service sees them. Audio is turned into text there and dropped." }),
      h("li", { text: "To the channels in Notifications (ntfy, Telegram, Slack, Discord, a webhook, email or SMS): alerts and their escalations (the rule, what it watches for, the person label such as P1 and the name you gave that person, the time and the confidence), camera and service problems (with the camera name), missed routine checks, the quiet-hours summary and test messages. A webhook also gets these as separate fields. A still picture goes only if you turned that on." }),
      h("li", { text: "If the service goes down or pauses when idle, the app sends a short notice to the same ntfy topic or webhook." }),
      h("li", { text: "The app's \"ready\" notice goes through your browser's push service (Google, Mozilla or Apple) and carries no content." }),
      h("li", { text: "Nothing else: pictures, clips and the history stay in your own cloud account. No advertising, no analytics." }),
      h("li", { text: "Faces are stored only when face memory is on, and only for the time you chose." })),
    disclosure("Sign text for a shop or lab",
      h("p.sign-text", { text: "Cameras in use. This area is watched by an automatic safety system for falls, smoke and unattended equipment. Pictures are kept for a limited time and are not shared. Ask staff for details." }))));
  return box;
}

// ---- Sound and voice (this device)
function sound(ctx) {
  const box = h("div.stack.stack--loose");
  const set = (k) => (on) => { prefs.set(k, on); ctx.toast("Saved on this device.", { tone: "ok" }); };
  box.append(section("Alerts on this device",
    toggle({ label: "Sound", checked: prefs.get("sound", true), hint: "A tone for each alert; three for Urgent.", onChange: set("sound") }),
    toggle({ label: "Vibrate", checked: prefs.get("vibrate", true), hint: "On phones that support it.", onChange: set("vibrate") })));
  const theme = prefs.get("theme", "system");
  box.append(section("Look",
    segmented({ label: "Theme", value: theme, options: [{ value: "system", label: "Automatic" }, { value: "dark", label: "Dark", iconName: "moon" },
      { value: "light", label: "Light", iconName: "sun" }, { value: "contrast", label: "High contrast", iconName: "contrast" }],
    onChange: (v) => { prefs.set("theme", v); if (v === "system") document.documentElement.removeAttribute("data-theme"); else document.documentElement.setAttribute("data-theme", v); } }),
    toggle({ label: "Larger text", checked: prefs.get("text", "normal") === "large", hint: "18 px body text.",
      onChange: (on) => { prefs.set("text", on ? "large" : "normal"); if (on) document.documentElement.setAttribute("data-text", "large"); else document.documentElement.removeAttribute("data-text"); } })));
  box.append(section("Voice",
    h("p.t-small.t-muted", { text: ctx.store.get().state?.stt ? "Speaking rules and questions is on: use the microphone button on Home and in New rule." : "Speaking rules and questions is off on this service. Typing works." })));
  return box;
}

// ---- Service (control service)
function service(ctx) {
  const { store, api, actions } = ctx;
  const box = h("div.stack.stack--loose");
  let lastKey = "";
  const auditBox = h("div.stack.stack--tight");
  const audit = disclosure("Activity log of this service", auditBox);
  audit.addEventListener("toggle", async () => {
    if (!audit.open || auditBox.childElementCount) return;
    try {
      const j = await api.ctl("audit");
      auditBox.append(h("ol.audit.plain-list", {}, (j.entries || []).slice(0, 50).map((e) => h("li.t-small", {},
        h("span.t-num.t-muted", { text: `${new Date((e.t || 0) * 1000).toLocaleString()} ` }), h("span", { text: `${e.what}${e.result && e.result !== "ok" ? `: ${e.result}` : ""}` })))));
    } catch (e) { auditBox.append(h("p.t-muted", { text: "The log did not load." })); }
  });
  // the cloud account (Modal token pair), the Hugging Face token and Setup: everything a new account needs, from this app
  const cloudBox = h("div.stack.stack--tight");
  const advDisc = disclosure("Cloud account and Setup", cloudBox);
  let lastCloud = "", setupPoll = null;
  function drawCloud(s) {
    const runningSetup = (s.setup || {}).state === "running";      // Setup's progress: the status every 10 s while it runs
    if (runningSetup && !setupPoll) setupPoll = setInterval(() => { if (!document.hidden) actions.refresh(); }, 10000);
    if (!runningSetup && setupPoll) { clearInterval(setupPoll); setupPoll = null; }
    const ae = document.activeElement;
    if (ae && cloudBox.contains(ae) && ae.tagName === "INPUT") return;      // never redrawn while a token is being typed
    const acc = s.account || {}, setup = s.setup || {}, job = s.job || null;
    const key = JSON.stringify([acc.workspace, acc.token_hint, acc.environment, acc.hf_ok, setup.state, setup.step, setup.error, job, setup.control_url, s.moved_to,
      setup.tests && setup.tests.passed, setup.tests && setup.tests.failed]);
    if (key === lastCloud) return;
    lastCloud = key;
    const idF = field({ label: "Modal token ID", autocomplete: "off", attrs: { spellcheck: "false", autocapitalize: "off" } });
    const secretF = field({ label: "Modal token secret", type: "password", autocomplete: "off" });
    const envF = field({ label: "Modal environment (optional)", value: acc.environment || "", hint: "Empty: the account's default environment." });
    const hfF = field({ label: "Hugging Face token", type: "password", autocomplete: "off",
      hint: "Read access to the private dataset (models, engines and the code every Setup and Start deploys)." });
    const v = (f) => f.querySelector("input").value.trim();
    const setupLine = setup.state === "running" ? `Setup is running${setup.step ? ` (${setup.step})` : ""}.`
      : setup.state === "done" ? `Setup done${setup.tests ? `: ${setup.tests.passed} tests passed` : ""}.`
      : setup.state === "failed" ? `Setup failed${setup.error ? `: ${setup.error}` : ""}.` : "Setup has not run on this account.";
    const canSetup = acc.verified && acc.hf_ok && !job && setup.state !== "running";
    cloudBox.replaceChildren(
      h("p.t-small", { text: acc.workspace ? `Modal workspace ${acc.workspace}${acc.environment ? `, environment ${acc.environment}` : ""}${acc.token_hint ? `, token ending ${acc.token_hint}` : ""}.`
        : "No Modal account is connected." }),
      h("p.t-small", { text: acc.hf_ok ? "A Hugging Face token is stored." : "No Hugging Face token is stored." }),
      h("form.stack.stack--tight", { on: { submit: async (e) => {
        e.preventDefault();
        if (!v(idF) || !v(secretF)) { ctx.toast("Enter the token ID and the token secret (modal.com, Settings, API tokens)."); return; }
        try {
          const j = await api.ctl("account", { token_id: v(idF), token_secret: v(secretF), ...(v(envF) ? { environment: v(envF) } : {}) });
          lastCloud = ""; ctx.toast(`Connected to Modal workspace ${j.account?.workspace || ""}.`, { tone: "ok" }); actions.refresh();
        } catch (err) { ctx.toast(api.explain(err, "Connecting the Modal account")); }
      } } }, idF, secretF, envF, h("div.cluster", {}, button({ label: acc.workspace ? "Switch Modal account" : "Connect Modal account", iconName: "check", variant: "secondary", type: "submit" }))),
      h("form.stack.stack--tight", { on: { submit: async (e) => {
        e.preventDefault();
        if (!v(hfF)) { ctx.toast("Enter the Hugging Face token."); return; }
        try { await api.ctl("hf", { token: v(hfF) }); lastCloud = ""; ctx.toast("Hugging Face token saved.", { tone: "ok" }); actions.refresh(); }
        catch (err) { ctx.toast(api.explain(err, "Saving the Hugging Face token")); }
      } } }, hfF, h("div.cluster", {}, button({ label: "Save Hugging Face token", iconName: "check", variant: "secondary", type: "submit" }))),
      h("p.t-small", { role: "status", text: setupLine }),
      h("div.cluster", {}, button({ label: "Run Setup", iconName: "play", variant: "primary", disabled: !canSetup, on: async () => {
        if (!(await ctx.confirm({ title: "Run Setup on this account?", confirmLabel: "Run Setup", danger: false,
          body: "Creates the secrets and storage, copies the models, engines and code from your private dataset, builds and deploys the live service and this app on the account, and runs the tests. It takes a while; watching is off meanwhile." }))) return;
        try { await api.ctl("setup", {}); lastCloud = ""; ctx.toast("Setup started.", { tone: "ok" }); actions.refresh(); }
        catch (err) { ctx.toast(api.explain(err, "Starting Setup")); }
      } })),
      ...(canSetup || setup.state === "running" ? [] : [h("p.t-small.t-muted", {      // native replaceChildren: no `false` items
        text: job ? `Another job is running (${job}).` : "Connect the Modal account and save the Hugging Face token first." })]),
      ...newAppLinks(s.moved_to || ""), serverForm());
  }
  // after a Setup on another Modal account: that account's own app (its address differs: the workspace is part of it)
  function newAppLinks(url) {
    let other = null;
    try { other = url ? new URL(url) : null; } catch (e) { other = null; }
    if (!other || other.protocol !== "https:" || other.host === location.host) return [];
    return [h("p.inline-note", { role: "note" }, h("span", { text: `This app moved to ${other.host}. Every device that opens this address is taken there, signed in, with its settings: nothing to type.` })),
      h("div.cluster", {}, button({ label: "Move this device now", iconName: "chevron", variant: "primary", on: () => { prefs.set("stayOn", ""); location.reload(); } }))];
  }
  function draw() {
    const ae = document.activeElement;
    if (ae && box.contains(ae) && ae.tagName === "INPUT") return;
    const st = store.get();
    const s = st.status || {};
    drawCloud(s);      // its own redraw key: Setup's progress shows even when nothing else changed
    const live = s.live || {}, spend = s.spend || {};
    const running = ["ready", "warming", "starting"].includes(live.state);
    const idle = s.idle_sleep?.minutes || 0;
    const urgentRules = urgentOf(store.get().state?.watch, store.get().levels);      // the service's level of each rule (w.level) first
    const key = JSON.stringify([live.state, live.until, spend.used, spend.budget, spend.left, idle, urgentRules.length, s.account?.workspace, s.account?.token_hint]);
    if (key === lastKey) return;
    lastKey = key;
    const budgetF = field({ label: "Budget in dollars", type: "number", value: spend.budget != null ? String(spend.budget) : "", attrs: { min: 1, step: 1, inputmode: "decimal" } });
    box.replaceChildren(
      section("Watching",
        h("p", { text: running ? `On${live.until ? ` until ${clock(live.until)}` : ""}.` : "Off." }),
        selectField({ label: "Start watching for", value: prefs.get("runMinutes", 60), options: [[30, "30 minutes"], [60, "1 hour"], [120, "2 hours"], [240, "4 hours"]],
          onChange: (v) => prefs.set("runMinutes", Number(v)) }),
        h("div.cluster", {},
          running ? button({ label: "Add 30 minutes", iconName: "plus", variant: "secondary", on: () => actions.extend(30) })
            : button({ label: "Start watching", iconName: "play", variant: "primary", on: () => ctx.startDialog() }),
          running && button({ label: "Stop watching", iconName: "stop", variant: "danger", on: () => actions.stop() }))),
      section("Budget",
        h("p", { text: spend.budget != null ? `${money(spend.used || 0)} of ${money(spend.budget)} used${spend.left != null ? `, ${money(spend.left)} left` : ""}.`
          : spend.left != null ? `${money(spend.left)} left.` : "No budget is set." }),
        h("form.stack.stack--tight", { on: { submit: async (e) => {
          e.preventDefault();
          const usd = Number(budgetF.querySelector("input").value);
          if (!(usd > 0)) { ctx.toast("Enter an amount in dollars."); return; }
          try { await api.ctl("budget", { usd }); budgetF.querySelector("input").blur(); ctx.toast("Budget saved.", { tone: "ok" }); actions.refresh(); } catch (err) { ctx.toast(api.explain(err, "Setting the budget")); }
        } } }, budgetF, h("div.cluster", {}, button({ label: "Save budget", iconName: "check", variant: "secondary", type: "submit" })))),
      section("Idle sleep",
        h("p.t-small.t-muted", { text: "Saves money: watching sleeps after a while with no one seen, and wakes when a camera bridge sees movement. Events are missed while it sleeps and wakes (about 2 minutes)." }),
        urgentRules.length > 0 && h("p.inline-note.inline-note--notice", { role: "note" }, icon("alert-triangle"),
          h("span", { text: `Safety: ${urgentRules.length === 1 ? "an Urgent rule is" : `${urgentRules.length} Urgent rules are`} not watched while asleep. Keep idle sleep off when someone could fall unseen.` })),
        selectField({ label: "Sleep after", value: idle, options: idleOptions(idle),
          onChange: async (v) => {
            try { await api.ctl("idle", { minutes: Number(v) }); ctx.toast(Number(v) ? `Idle sleep is on: ${duration(Number(v))}.` : "Idle sleep is off.", { tone: "ok" }); actions.refresh(); }
            catch (e) { ctx.toast(api.explain(e, "Idle sleep")); }
          } })),
      section("Devices and account",
        h("div.cluster", {},
          button({ label: "Add a device", iconName: "phone", variant: "secondary", on: () => pairDialog(ctx) }),
          button({ label: "Sign out", iconName: "x", variant: "secondary", on: async () => {
            if (!(await ctx.confirm({ title: "Sign out of this device?", body: "Watching goes on.", confirmLabel: "Sign out", danger: false }))) return;
            try { await api.ctl("logout", {}); } catch (e) { /* signed out anyway */ }
            store.set({ auth: "out" });
          } }),
          button({ label: "Sign out every device", iconName: "lock", variant: "quiet", className: "btn--danger-quiet", on: async () => {
            if (!(await ctx.confirm({ title: "Sign out every device?", body: "Every phone and computer must sign in again with the access key.", confirmLabel: "Sign out all" }))) return;
            try { await api.ctl("logout_all", {}); } catch (e) { /* this one too */ }
            store.set({ auth: "out" });
          } })),
        audit,
        advDisc));
  }
  draw();
  const unsubDraw = store.subscribe(draw, ["status", "state"]);
  box.cleanup = () => { unsubDraw(); if (setupPoll) { clearInterval(setupPoll); setupPoll = null; } };
  if (ctx.route.query.pair) setTimeout(() => pairDialog(ctx), 0);
  return box;
}

// ---- Advanced
function advanced(ctx) {
  const { store } = ctx;
  const box = h("div.stack.stack--loose");
  const diag = h("div");
  const render = () => {
    const st = store.get().state;
    if (!st) { diag.replaceChildren(h("p.t-muted", { text: "Numbers show while watching is on." })); return; }
    const r = st.camera?.rates || {};
    const f = (v, d = 1) => (Number.isFinite(Number(v)) ? Number(v).toFixed(d) : "-");
    const rows = [["Camera frames a second", f(r.camera_fps)], ["Tracker frames a second", f(r.tracker_fps)], ["Masks a second", f(r.mask_fps)],
      ["Checks a second", f(r.ai_checks_per_s)], ["Window length (median)", `${f(st.window_seconds_median)} s`],
      ["Reading a rule", st.plan_seconds ? `${listText(st.plan_seconds.map((x) => `${f(x)} s`))}` : "-"],
      ["Round trip to the camera", st.camera?.rtt_ms != null ? `${f(st.camera.rtt_ms, 0)} ms` : "-"],
      ["Checks sent / confirmed / vetoed", st.confirm ? `${st.confirm.sent} / ${st.confirm.confirmed} / ${st.confirm.vetoed}` : "-"],
      ["Alerts this session", String(st.n_alerts ?? "-")]];
    const lat = st.latency || st.latency_ms;
    if (lat && typeof lat === "object") for (const [k, v] of Object.entries(lat).slice(0, 8)) rows.push([`Latency ${k.replace(/_/g, " ")}`, typeof v === "object" ? JSON.stringify(v) : String(v)]);
    diag.replaceChildren(facts(rows));
  };
  const unsub = store.subscribe(render, ["state"]);
  render();
  box.append(section("Diagnostics", h("p.t-small.t-muted", { text: "For support. The GPU service's speeds and timings, updated every second." }), diag));
  box.cleanup = unsub;
  return box;
}

const SECTIONS = { cameras, people, notifications, privacy, sound, service, advanced };

export function mount(root, ctx) {
  const sub = ctx.route.sub;
  const nav = h("nav.settings-nav", { aria: { label: "Settings sections" } },
    h("ul.plain-list.settings-nav__list", {}, SETTINGS_SECTIONS.map(([id, label, ic]) => h("li", {},
      h("a.settings-nav__item", { href: `#/settings/${id}`, aria: { current: id === sub ? "page" : null } }, icon(ic), h("span.grow", { text: label }), icon("chevron"))))));
  if (!sub) {
    root.append(h("h1", { text: "Settings" }), nav);
    return null;
  }
  const label = SETTINGS_SECTIONS.find((s) => s[0] === sub)[1];
  const body = SECTIONS[sub](ctx);
  root.append(h("div.settings-layout", {}, h("div.settings-layout__nav", {}, nav),
    h("div.stack.settings-layout__main", {},
      h("a.back-link", { href: "#/settings" }, icon("chevron"), h("span", { text: "Settings" })),
      h("h1", { text: label }), body)));
  return () => { if (body.cleanup) body.cleanup(); };
}
