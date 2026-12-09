// Activity (section 3): one timeline by day, newest first, the day's digest first; filters (Needs attention / All / Alerts / Answers /
// a rule / a person / People); the event sheet (clip, why, rule, Right / Wrong with a note, Details, mute); alerts hidden as likely
// false alarms in a closed group with Undo; the weekly summary; export as CSV; the person timeline under People.
import { h, icon, nextId, openModal, clear } from "../lib/dom.js";
import { clock, certainty, relTime } from "../lib/format.js";
import { alertView, mergeAlerts, filterItems, groupByDay, localDigest, weekLines, alertsCsv, alertFacts, wallSec, cap, answerView } from "../lib/model.js";
import { eventRow, rightWrong } from "../components/events.js";
import { answerCard, digestCard } from "../components/ask.js";
import { button, iconButton, segmented, disclosure, facts, field } from "../components/controls.js";
import { levelChip, certaintyLabel, inlineError } from "../components/status.js";
import { emptyState, skeleton } from "../components/feedback.js";
import { barChart, lineChart, buckets, bucketOf } from "../components/charts.js";

const FILTERS = [["attention", "New"], ["all", "Everything"], ["alerts", "Alerts"], ["answers", "Answers"], ["people", "People"], ["insights", "Insights"]];

/** Loads the alerts of the last sessions from the history (at most 3 sessions). */
async function loadHistory(ctx) {
  const { api, store } = ctx;
  const ses = (await api.live("history/sessions")).sessions || [];
  const out = [];
  for (const s of ses.slice(0, 3)) {
    try {
      const d = await api.live(`history/sessions/${encodeURIComponent(s.id)}`);
      for (const a of d.alerts || []) out.push(alertView(a, { names: store.get().state?.faces?.names || {}, levels: store.get().levels }));
    } catch (e) { /* a session that does not load is skipped */ }
  }
  return out;
}

function findAlert(ctx, id) {
  const st = ctx.store.get();
  return (st.model?.alerts || []).find((a) => a.id === id) || (st.history || []).find((a) => a.id === id) || null;
}

/** The event sheet of one alert. rate: "wrong" opens with Wrong chosen and the note field focused. */
export async function openAlert(ctx, id, { rate = null } = {}) {
  const { api, actions } = ctx;
  let a = findAlert(ctx, id);
  let detail = null;
  try { detail = await api.live(`history/alerts/${encodeURIComponent(id)}`); } catch (e) { /* the sheet shows what the page has */ }
  if (!a && detail) a = alertView(detail, { levels: ctx.store.get().levels });
  if (!a) { ctx.toast("That alert is no longer in the history."); return; }
  if (/^P\d{1,2}$/.test(a.person || "")) ctx.store.set({ about: { label: a.person, cam: a.cam || 0, at: Date.now() } });      // "track this person" = them
  const c = certainty(a.confirm, a.what);
  const titleId = nextId("ev");
  const reduce = window.matchMedia && matchMedia("(prefers-reduced-motion: reduce)").matches;
  // the viewer's name ("Your name on this device") goes with the clip: the service keeps a log of clip views (Settings, Privacy)
  const me = (ctx.store.get().deviceName || "").trim().slice(0, 32);
  const byQuery = me ? `?by=${encodeURIComponent(me)}` : "";
  const clipUrl = api.liveUrl(`history/alerts/${encodeURIComponent(id)}/clip.webp`) + byQuery;
  const img = h("img.clip__img", { src: reduce ? api.liveUrl(a.thumb) : clipUrl, alt: `Clip: ${c.text}` });
  img.addEventListener("error", () => { img.hidden = true; ph.hidden = false; });
  const ph = h("div.clip__placeholder", { hidden: true }, h("p.t-small", { text: "The clip is not ready yet." }));
  const clip = h("figure.clip", {},
    h("div.clip__stage.is-media", {}, img, ph),
    reduce && h("figcaption.clip__controls", {}, button({ label: "Play the clip", iconName: "play", variant: "on-media", on: () => { img.src = clipUrl; } })));
  let verdict = a.rating === "right" ? "true" : a.rating === "wrong" ? "false" : null;
  const rw = rightWrong({ value: a.rating, whatWasIt: a.note || "", onRate: (v) => {
    verdict = v === "right" ? "true" : "false";
    actions.rate(id, verdict).then((ok) => { if (ok) saved.textContent = v === "right" ? "Saved: right. Thanks." : "Saved: wrong. Add what it was, if you like."; });
    if (v === "wrong") setTimeout(() => rw.querySelector("input").focus(), 0);
  } });
  const saved = h("p.t-small.t-muted", { role: "status" });
  const noteSave = button({ label: "Save the note", iconName: "check", variant: "secondary", on: async () => {
    const note = rw.querySelector("input").value.trim();
    if (await actions.rate(id, verdict || "false", note)) saved.textContent = "Note saved.";
  } });
  const rule = a.rule ? `Tell me when ${a.person ? a.who : "someone"} ${a.rule.replace(/^someone\s+/i, "")}` : "";
  const unresolvedNow = !a.ack && !a.rating;
  const sheet = h("dialog.sheet", { aria: { labelledby: titleId } },
    h("div.sheet__head", {},
      h("div.grow", {}, h("h2.sheet__title", { id: titleId, text: c.text }),
        h("p.t-small.t-muted", { text: `${a.camera} · ${clock(a.t)} (${relTime(a.t, ctx.nowS())})` })),
      iconButton({ iconName: "x", label: "Close", on: () => sheet.close() })),
    h("div.sheet__body.stack", {},
      clip,
      h("div.cluster", {}, levelChip(a.level), certaintyLabel(a.confirm, "")),
      a.why && h("div.why", {}, h("h3", { text: "Why" }), h("p", { text: a.why })),
      rule && h("p.rule-quote", {}, icon("rules"), h("span", { text: rule })),
      a.ack && h("p.alert-card__resolved", {}, icon("check"), h("span", { text: `${a.ack.by} is handling it${a.ack.t ? `, ${clock(a.ack.t)}` : ""}` })),
      rw,
      h("div.cluster", {}, noteSave),
      saved,
      disclosure("Details", facts(alertFacts(a, detail))),
      h("div.cluster", {},
        unresolvedNow && button({ label: "Dismiss", iconName: "check", variant: "secondary", on: () => { actions.ack(id); sheet.close(); } }),
        button({ label: "Mute this for 10 min", iconName: "bell", variant: "quiet", on: () => actions.mute(a, 10) }))));
  sheet.addEventListener("close", () => sheet.remove(), { once: true });
  openModal(sheet);
  if (rate === "wrong") rw.querySelector(".rate--wrong").click();
}

const ASK_EXAMPLES = ["What happened in the last hour?", "When did P1 last drink water?", "How many times did someone come in today?"];

/** Ask the history in your own words: always a question about what was seen (memory/ask), never a new rule. The answer, then the
 * moments it is based on, each with its clip. */
export function historyAsk(ctx) {
  const id = nextId("hq");
  const input = h("input.input.ask__input", { id, type: "text", autocomplete: "off", enterkeyhint: "search",
    placeholder: "Ask about anything that happened, e.g. when did P1 last drink water?" });
  const send = h("button.btn.btn--icon.btn--primary", { type: "submit", aria: { label: "Ask" }, title: "Ask" }, icon("send"));
  const out = h("div.stack", { aria: { live: "polite" } });
  const examples = h("div.cluster.history-ask__examples", {}, ASK_EXAMPLES.map((q) =>
    h("button.chip.chip--action", { type: "button", on: { click: () => { input.value = q; ask(q); } } }, h("span", { text: q }))));
  let seq = 0;
  async function ask(text) {
    const mine = ++seq;      // a slow answer to an earlier question never replaces a later one
    input.disabled = send.disabled = true;
    examples.hidden = true;
    out.replaceChildren(answerCard({ question: text, state: "loading" }));
    try {
      const res = await ctx.api.live("memory/ask", { body: { text, tz_offset_min: -new Date().getTimezoneOffset() }, timeoutMs: 60000 });
      if (mine !== seq) return;
      const rows = (res.rows || []).filter((r) => r && (r.start_ms || r.text));
      const clipNear = (tS) => {      // the clip of the counted moment nearest this time
        let best = null;
        for (const r of rows) if (r.clip && r.clip.alert_id && (!best || Math.abs(r.start_ms / 1000 - tS) < Math.abs(best.start_ms / 1000 - tS))) best = r;
        if (best) return best.clip.alert_id;
        const i = (res.times_ms || []).findIndex((x) => Math.abs(x / 1000 - tS) < 1);
        const m = /\/history\/alerts\/([^/]+)\/thumb\.jpg$/.exec((res.thumbs || [])[i] || "");
        return m ? decodeURIComponent(m[1]) : null;
      };
      const view = answerView(text, res);
      out.replaceChildren(answerCard({ ...view, clips: view.times && view.times.length ? view.clips : 0, onTime: (t) => { const aid = clipNear(t); if (aid) openAlert(ctx, aid); else ctx.toast("There is no clip of that moment."); } }));
      if (rows.length && res.path !== "count") {
        const shown = rows.slice().sort((x, y) => (y.start_ms || 0) - (x.start_ms || 0)).slice(0, 30);
        out.append(h("section.card.stack.stack--tight", {}, h("h2.t-h3", { text: rows.length === 1 ? "The moment it is based on" : rows.length > shown.length ? `The latest ${shown.length} of ${rows.length} moments it is based on` : `The ${rows.length} moments it is based on` }),
          h("ol.person-timeline", {}, shown.map((r) => {
            const aid = r.clip && r.clip.alert_id;
            const when = r.start_ms ? new Date(r.start_ms) : null;
            const day = when && when.toDateString() !== new Date().toDateString() ? `${when.toLocaleDateString([], { month: "short", day: "numeric" })} ` : "";
            return h("li", {}, h("span.t-num.t-small.t-muted", { text: when ? `${day}${clock(r.start_ms / 1000)}` : "" }),
              h("span.grow", { text: `${r.person ? `${r.person}: ` : ""}${cap(r.text || `${r.verb || ""} ${r.object || ""}`.trim())}` }),
              aid ? button({ label: "Watch", iconName: "play", variant: "quiet", on: () => openAlert(ctx, aid) }) : "");
          }))));
      }
    } catch (e) {
      if (mine !== seq) return;
      const off = ctx.store.get().status?.live?.state !== "ready";
      out.replaceChildren(off ? h("p.t-muted", { text: "Questions about the past are answered while watching is on. Start watching, then ask again." })
        : answerCard({ question: text, state: "error", onRetry: () => ask(text) }));
    } finally {
      if (mine === seq) { input.disabled = send.disabled = false; }
    }
  }
  const form = h("form.ask", { role: "search", aria: { label: "Ask the history" },
    on: { submit: (e) => { e.preventDefault(); const t = input.value.trim(); if (t) ask(t); } } },
    h("label.visually-hidden", { for: id, text: "Ask about anything that happened" }), input, send);
  return h("section.section.stack.stack--tight.history-ask", { aria: { label: "Ask the history" } }, form, examples, out);
}

export function mount(root, ctx) {
  const { store, api, actions } = ctx;
  let filter = { kind: ctx.route.query.filter || "attention", value: "" };
  let week = null, digest = null, loading = true, error = null;
  const titleId = nextId("act");
  const head = h("div.cluster.cluster--between", {}, h("h1", { id: titleId, text: "Alerts and history" }), overflow());
  const filters = h("div.stack.stack--tight");
  const weekBox = h("div");
  const list = h("div.stack.stack--loose", { aria: { live: "off" } });
  root.append(head, historyAsk(ctx), filters, list, weekBox);

  function overflow() {
    const menu = h("details.menu", {},
      h("summary.btn.btn--icon.btn--quiet", { aria: { label: "More for Activity" }, title: "More" }, icon("more")),
      h("div.menu__list.menu__list--end", { role: "group", aria: { label: "More for Activity" } },
        h("button.menu__item", { type: "button", on: { click: () => { menu.open = false; exportCsv(); } } }, h("span", { text: "Export as CSV" }))));
    return menu;
  }
  function allAlerts() { return mergeAlerts(store.get().history || [], store.get().model?.alerts || []); }
  function exportCsv() {
    const blob = new Blob([alertsCsv(allAlerts())], { type: "text/csv" });
    const a = h("a", { href: URL.createObjectURL(blob), download: `secondlook-activity-${new Date().toISOString().slice(0, 10)}.csv` });
    document.body.append(a); a.click(); a.remove();
    setTimeout(() => URL.revokeObjectURL(a.href), 2000);
    ctx.toast("The CSV file is saved in your downloads.");
  }

  function renderFilters() {
    const alerts = allAlerts();
    const rules = [...new Set(alerts.map((a) => a.rule).filter(Boolean))].sort();
    const people = [...new Set(alerts.map((a) => a.person).filter(Boolean))].sort();
    const seg = segmented({ label: "Show", value: ["rule", "person"].includes(filter.kind) ? "" : filter.kind,
      options: FILTERS.map(([value, label]) => ({ value, label })),
      onChange: (v) => { filter = { kind: v, value: "" }; render(); } });
    const pick = (label, kind, opts) => {
      const id = nextId("pick");
      const sel = h("select.input.select", { id, on: { change: () => { filter = sel.value ? { kind, value: sel.value } : { kind: "all", value: "" }; render(); } } },
        h("option", { value: "", text: `Any ${label.toLowerCase()}` }), opts.map((o) => h("option", { value: o, text: cap(o) })));
      sel.value = filter.kind === kind ? filter.value : "";
      return h("div.field.field--inline", {}, h("label.field__label", { for: id, text: label }), sel);
    };
    const picks = !["people", "insights"].includes(filter.kind);
    filters.replaceChildren(h("div.scroll-x", {}, seg), !picks ? "" : h("div.cluster", {}, rules.length > 0 && pick("Rule", "rule", rules), people.length > 0 && pick("Person", "person", people)));
  }

  function itemsNow() {
    const answers = (store.get().model?.answers || []).map((x) => ({ ...x, kind: "answer" }));
    return [...allAlerts().map((a) => ({ ...a, kind: "alert" })), ...answers];
  }

  function render() {
    renderFilters();
    clear(list);
    if (filter.kind === "people") { renderPeople(); return; }
    if (filter.kind === "insights") { renderInsights(); return; }
    weekBox.hidden = false;
    if (loading && !store.get().model) { list.append(skeleton({ lines: 4, media: true, label: "Loading activity" })); return; }
    if (error && !itemsNow().length) {
      list.append(store.get().status?.live?.state !== "ready"
        ? emptyState({ iconName: "eye-off", title: "Not watching", text: "Activity loads while watching is on.", actionLabel: "Start watching", actionIcon: "play", onAction: () => ctx.startDialog() })
        : inlineError({ text: "Activity did not load.", onAction: load }));
      return;
    }
    const items = itemsNow();
    const shown = filterItems(items.filter((x) => !(x.kind === "alert" && (x.suppressed || x.rating === "wrong")) || filter.kind === "alerts"), filter);
    const hidden = items.filter((x) => x.kind === "alert" && (x.suppressed || x.rating === "wrong"));
    const now = ctx.nowS();
    const groups = groupByDay(shown, now);
    if (!groups.length) {
      list.append(emptyState({ iconName: filter.kind === "attention" ? "check" : "activity",
        title: filter.kind === "attention" ? "No new alerts" : "Nothing here yet",
        text: filter.kind === "attention" ? "Every alert was dismissed or rated." : "Alerts and answers show here as they happen." }));
    }
    for (const g of groups) {
      const gid = nextId("day");
      const all = filterItems(items, { kind: "all" }).filter((x) => groupByDay([x], now)[0].key === g.key);
      const lines = g.label === "Today" && digest && digest.bullets && digest.bullets.length
        ? digest.bullets.slice(0, 5).map((b) => ({ iconName: b.alert_id ? "bell" : "person", text: b.text })) : localDigest(all);
      list.append(h("section.section", { aria: { labelledby: gid } },
        h("h2", { id: gid, text: g.label }),
        digestCard({ title: g.label === "Today" ? "Today so far" : `${g.label} in short`, items: lines, empty: !lines.length }),
        h("ul.event-list", {}, g.items.map((x) => x.kind === "alert"
          ? eventRow({ ...x, thumb: x.thumb ? api.liveUrl(x.thumb) : "" }, { onOpen: () => openAlert(ctx, x.id) })
          : h("li.event-list__answer", {}, answerCard({ question: x.question, text: x.text, times: x.times, state: x.observed ? "answered" : "none" }))))));
    }
    if (hidden.length && filter.kind !== "alerts") {
      list.append(h("details.disclosure.hidden-group", {},
        h("summary.disclosure__summary", {}, h("span", { text: `Hidden as likely false alarms (${hidden.length})` }), icon("chevron")),
        h("ul.event-list.disclosure__body", {}, hidden.slice(0, 50).map((a) => h("li.hidden-row", {},
          h("span.grow", {}, h("span.t-strong", { text: cap(a.what) }), h("span.t-small.t-muted", { text: ` · ${relTime(a.t, now)}` })),
          button({ label: "Undo", iconName: "undo", variant: "quiet", on: async () => { if (await actions.rate(a.id, "true")) ctx.toast("Moved back to the timeline."); } }),
          button({ label: "Open", variant: "quiet", on: () => openAlert(ctx, a.id) }))))));
    }
  }

  // ---- Insights: totals, alerts per rule, per person and over time, the watching sessions (history/summary, history/sessions)
  let days = 7, ins = null, insKey = 0;
  async function renderInsights() {
    weekBox.hidden = true;
    const names = store.get().state?.faces?.names || {};
    list.append(segmented({ label: "Period", value: days, options: [[1, "24 hours"], [7, "7 days"], [30, "30 days"]].map(([v, l]) => ({ value: v, label: l })),
      onChange: (v) => { days = Number(v); ins = null; clear(list); renderInsights(); } }));
    if (!ins || ins.days !== days) {
      const mine = ++insKey;
      list.append(skeleton({ lines: 4, label: "Loading insights" }));
      let sum = null, ses = [];
      try { [sum, ses] = await Promise.all([api.live(`history/summary?days=${days}`), api.live("history/sessions").then((j) => j.sessions || [], () => [])]); }
      catch (e) { sum = null; }
      if (mine !== insKey || filter.kind !== "insights") return;
      ins = { days, sum, ses };
      clear(list); renderInsights();
      return;
    }
    const { sum, ses } = ins;
    if (!sum) {
      list.append(store.get().status?.live?.state !== "ready"
        ? emptyState({ iconName: "eye-off", title: "Not watching", text: "Insights load while watching is on.", actionLabel: "Start watching", actionIcon: "play", onAction: () => ctx.startDialog() })
        : inlineError({ text: "Insights did not load.", onAction: () => { ins = null; clear(list); renderInsights(); } }));
      return;
    }
    const lat = sum.latency || {};
    const n = sum.n_events ?? sum.n_alerts ?? 0;
    const f1 = (v) => (v == null ? "-" : `${Math.round(v * 10) / 10} s`);
    list.append(h("div.kpis", {}, [[sum.n_events != null ? "Events" : "Alerts", String(n)], ["Watching sessions", String(sum.n_sessions ?? ses.length)],
      ["Alert delay, typical", f1(lat.p50)], ["Alert delay, slowest 5%", f1(lat.p95)]].map(([k, v]) =>
      h("div.kpi", {}, h("div.kpi__v", { text: v }), h("div.kpi__k", { text: k })))));
    const card = (title, body) => h("section.card.stack.stack--tight", {}, h("h2.t-h3", { text: title }), body);
    const daily = days > 7;
    const counts = new Map();
    for (const r of sum.per_hour || []) { const k = bucketOf(Date.parse(r.hour), daily); counts.set(k, (counts.get(k) || 0) + r.count); }
    list.append(card(daily ? "Alerts per day" : "Alerts per hour", lineChart(buckets(Date.now(), days, daily).map((x) => ({ x, y: counts.get(x) || 0 })), { daily })),
      h("div.grid.insight-grid", {},
        card("Alerts per rule", barChart((sum.per_rule || []).slice(0, 10).map((r) => ({ label: cap(r.rule), value: r.count })))),
        card("Alerts per person", barChart((sum.per_person || []).slice(0, 10).map((r) => ({
          label: r.person === "unassigned" ? "No one in particular" : names[r.person] ? `${names[r.person]} (${r.person})` : r.person, value: r.count }))))),
      card("Watching sessions", ses.length ? h("div.scroll-x", {}, h("table.session-table", {},
        h("thead", {}, h("tr", {}, h("th", { text: "Started" }), h("th", { text: "Length" }), h("th.num", { text: "Alerts" }))),
        h("tbody", {}, ses.slice(0, 20).map((x) => h("tr", {},
          h("td", { text: x.started ? new Date(x.started).toLocaleString([], { month: "short", day: "numeric", hour: "2-digit", minute: "2-digit" }) : "-" }),
          h("td", { text: x.ended ? dur(x.started, x.ended) : "Now" }),
          h("td.num", { text: x.n_alerts != null ? String(x.n_alerts) : "-" }))))))
        : h("p.t-small.t-muted", { text: "No sessions yet." })));
  }
  function dur(a, b) {
    const s = Math.max(0, (Date.parse(b) - Date.parse(a)) / 1000);
    if (!isFinite(s)) return "-";
    return s < 3600 ? `${Math.round(s / 60)} min` : `${Math.floor(s / 3600)} h ${Math.round((s % 3600) / 60)} min`;
  }

  // ---- People: the person timeline (memory/people, memory/query)
  let people = null, person = "", rows = null;
  async function renderPeople() {
    weekBox.hidden = true;
    if (!people) {
      list.append(skeleton({ lines: 3, label: "Loading people" }));
      try { people = (await api.live("memory/people")).people || []; } catch (e) { people = []; }
      if (filter.kind === "people") { clear(list); renderPeople(); }
      return;
    }
    if (!people.length) {
      list.append(emptyState({ iconName: "person", title: "No person history yet", text: "What people do is remembered while watching, for the time set in Privacy." }));
      return;
    }
    const names = store.get().state?.faces?.names || {};
    list.append(segmented({ label: "Person", value: person, options: people.map((p) => ({ value: p.person, label: names[p.person] || p.person })),
      onChange: async (v) => { person = v; rows = null; clear(list); renderPeople(); } }));
    if (!person) { list.append(h("p.t-muted", { text: "Choose a person to see what they did today." })); return; }
    if (!rows) {
      list.append(skeleton({ lines: 4, label: "Loading" }));
      const to = Date.now(), from = to - 86400000;
      try { rows = (await api.live(`memory/query?person=${encodeURIComponent(person)}&from=${from}&to=${to}&limit=200`)).rows || []; }
      catch (e) { rows = []; }
      clear(list); renderPeople();
      return;
    }
    if (!rows.length) { list.append(h("p.t-muted", { text: "Nothing recorded for this person in the last 24 hours." })); return; }
    list.append(h("ol.person-timeline", {}, rows.slice().sort((x, y) => (y.start_ms || 0) - (x.start_ms || 0)).map((r) => {
      const t = wallSec(r) || 0, aid = r.clip && r.clip.alert_id;
      return h("li", {}, h("span.t-num.t-small.t-muted", { text: clock(t) }), h("span.grow", { text: cap(r.text || `${r.verb || ""} ${r.object || ""}`.trim()) }),
        aid && button({ label: "Clip", iconName: "play", variant: "quiet", on: () => openAlert(ctx, aid) }));
    })));
  }

  async function load() {
    loading = true; error = null;
    try { store.set({ history: await loadHistory(ctx) }); } catch (e) { error = e; }
    loading = false;
    render();
    try {
      const d = new Date(); d.setHours(0, 0, 0, 0);
      digest = await api.live(`memory/digest?from_ms=${d.getTime()}&to_ms=${Date.now()}&tz_offset_min=${new Date().getTimezoneOffset()}`);
    } catch (e) { digest = null; }
    try { week = await api.live("history/summary?days=7"); } catch (e) { week = null; }
    const lines = weekLines(week);
    weekBox.replaceChildren(lines.length ? digestCard({ title: "This week", kind: "week", items: lines }) : "");
    render();
  }
  const unsub = store.subscribe(() => { if (filter.kind !== "people" && filter.kind !== "insights") render(); }, ["model"]);
  render();
  load();
  return () => unsub();
}
