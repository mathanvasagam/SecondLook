/* T228 "Show how it works": the live view's overlay and decisions panel, shared by the dashboard (dash.html) and the phone page (cam.html).
   The server sends {"type":"overlay"} (tracks, SAM 3 mask outlines, the frame time they belong to) and {"type":"decision","row":{...}}
   (one row per rule and person) after the page sent {"type":"overlay_sub","on":true}. Nothing here decides anything: it draws what the
   pipeline already has. The picture is a canvas over the video, redrawn by requestAnimationFrame only when the data or the size changed. */
(function (root) {
  "use strict";
  const RING = 16;               // overlays kept, to find the one of the frame on screen
  const FRAME_TOL_S = 1.5;       // an overlay further than this from the shown frame is not drawn
  const STALE_MS = 2500;         // no overlay for this long: the picture is cleared
  const PAIR_FRESH_MS = 1500;    // as the server: a mask this close to its frame is "fresh"
  const SAVED = "lv_how_it_works";
  const STATES = { idle: "idle", ongoing: "ongoing", alerted: "alerted" };
  const REASONS = { low_p_yes: "below the confirm minimum", opposite_higher: "the opposite answer scored higher", no_box: "no box for this person",
    attrib_error: "the person check failed", low_p: "below the person cutoff", none_above_thr: "nobody above the cutoff", "not gating": "the person check decides" };

  const el = (tag, cls, text) => { const e = document.createElement(tag); if (cls) e.className = cls; if (text != null) e.textContent = text; return e; };

  /* ---------------------------------------------------------------- pure helpers (tested with node) */
  function pointInPoly(poly, x, y) {
    let inside = false;
    for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) {
      const xi = poly[i][0], yi = poly[i][1], xj = poly[j][0], yj = poly[j][1];
      if ((yi > y) !== (yj > y) && x < ((xj - xi) * (y - yi)) / (yj - yi) + xi) inside = !inside;
    }
    return inside;
  }
  const inBox = (b, x, y) => x >= b[0] && x <= b[2] && y >= b[1] && y <= b[3];
  const area = (b) => (b[2] - b[0]) * (b[3] - b[1]);

  /* the overlay of the frame on screen: the one whose frame time is nearest to `ft` (within FRAME_TOL_S), else null; no `ft`: the newest */
  function pickOverlay(ring, ft) {
    if (!ring.length) return null;
    if (ft == null || !isFinite(ft)) return ring[ring.length - 1];
    let best = null, bd = Infinity;
    for (const m of ring) { const d = Math.abs(m.t - ft); if (d < bd) { bd = d; best = m; } }
    return bd <= FRAME_TOL_S ? best : null;
  }

  /* the person under a point (frame pixels): a mask outline first, then the smallest track box; null for nothing or an untracked detection */
  function hitTest(m, x, y) {
    if (!m) return null;
    for (const k of m.masks || []) {
      if (k.id != null && pointInPoly(k.poly, x, y)) return (m.tracks || []).find((t) => t.id === k.id) || { id: k.id, label: k.label };
    }
    const hit = (m.tracks || []).filter((t) => inBox(t.box, x, y)).sort((a, b) => area(a.box) - area(b.box));
    return hit[0] || null;
  }

  const fmtMs = (ms) => ms == null ? "-" : ms >= 1000 ? (ms / 1000).toFixed(1) + " s" : Math.round(ms) + " ms";
  const fmtP = (p) => p == null ? "-" : p.toFixed(2);
  const reasonText = (r) => REASONS[r] || String(r || "").replace(/_/g, " ");

  /* the confirm line of a row: "-" | "Confirm: yes (0.91)" | "Vetoed: <reason> (0.62 vs 0.70)" */
  function decisionText(row) {
    const c = row.confirm || {};
    if (!c.result) return "No confirm yet";
    const sh = c.shadow ? " (logged, not gating)" : "";
    if (c.result === "yes") return "Confirm: yes" + (c.p_x != null ? " (" + fmtP(c.p_x) + ")" : "") + sh;
    const vs = c.p_x != null ? " (" + fmtP(c.p_x) + (c.p_y != null ? " vs " + fmtP(c.p_y) : "") + ")" : "";
    return "Vetoed: " + reasonText(c.reason) + vs + sh;
  }

  /* the pipeline strip of a row: frame -> proposer -> person check -> confirm -> alert, with the ms of each stage */
  function stageList(row) {
    const s = row.stages || {};
    return [{ k: "frame", name: "frame", ms: null }, { k: "proposer", name: "proposer", ms: s.proposer_ms },
      { k: "check", name: "person check", ms: s.check_ms }, { k: "confirm", name: "confirm", ms: s.confirm_ms },
      { k: "alert", name: "alert sent", ms: s.alert_ms }];
  }

  /* rows in the panel's order: people by number, "everyone" rules last, then by rule */
  function sortRows(rows) {
    const num = (r) => r.person ? parseInt(String(r.person).slice(1), 10) || 99 : 1000;
    return [...rows].sort((a, b) => num(a) - num(b) || String(a.rule).localeCompare(String(b.rule)));
  }

  const hexToRgb = (c) => {
    c = String(c).trim();
    if (c[0] === "#") { const h = c.length === 4 ? c.slice(1).replace(/./g, "$&$&") : c.slice(1); return [parseInt(h.slice(0, 2), 16), parseInt(h.slice(2, 4), 16), parseInt(h.slice(4, 6), 16)]; }
    const m = c.match(/(\d+(?:\.\d+)?)\D+(\d+(?:\.\d+)?)\D+(\d+(?:\.\d+)?)/);
    return m ? [+m[1], +m[2], +m[3]] : [154, 164, 178];
  };

  /* the text colour of a label chip: the darker or the lighter of two, whichever has the higher contrast with the chip's colour (WCAG ratio) */
  function readableOn(color) {
    const lin = (v) => { v /= 255; return v <= 0.03928 ? v / 12.92 : Math.pow((v + 0.055) / 1.055, 2.4); };
    const [r, g, b] = hexToRgb(color), lum = 0.2126 * lin(r) + 0.7152 * lin(g) + 0.0722 * lin(b);
    return (lum + 0.05) / 0.054 >= 1.05 / (lum + 0.05) ? "#0b0d10" : "#ffffff";
  }

  /* ---------------------------------------------------------------- the panel's style (the tokens of tokens.css) */
    function injectCss() {      // a same-origin stylesheet: the strict CSP refuses an injected <style> (T233 finding)
    if (typeof document === "undefined" || document.getElementById("lv-how-css")) return;
    const l = document.createElement("link");
    l.id = "lv-how-css"; l.rel = "stylesheet"; l.href = "/static/overlay.css";
    document.head.appendChild(l);
  }

  /* ---------------------------------------------------------------- the controller */
  function create(o) {
    injectCss();
    const stage = o.stage, panel = o.panel;
    const rect = o.rect || (() => ({ x: 0, y: 0, w: stage.clientWidth, h: stage.clientHeight }));
    const cssVar = (n) => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
    const colorOf = (label) => {
      const n = /^P(\d+)$/.test(label || "") ? ((parseInt(label.slice(1), 10) - 1) % 4) + 1 : 0;
      return n ? cssVar("--p" + n) : cssVar("--none");
    };
    const cv = el("canvas", "lv-ov");
    cv.hidden = true;
    stage.insertBefore(cv, o.before || null);      // the phone page keeps its banner and "standby" cover above the picture
    const g = cv.getContext("2d");
    let on = false, ring = [], rows = new Map(), raf = 0, drawKey = "", panelDirty = false, lastRecv = 0, cur = null;
    const nodes = new Map();      // row key -> its element parts
    const list = el("div", "lv-how");
    panel.replaceChildren(list);

    function size() {
      const r = rect(), dpr = window.devicePixelRatio || 1;
      const w = Math.max(1, Math.round(r.w * dpr)), h = Math.max(1, Math.round(r.h * dpr));
      if (cv.width !== w || cv.height !== h) { cv.width = w; cv.height = h; }
      cv.style.left = r.x + "px"; cv.style.top = r.y + "px"; cv.style.width = r.w + "px"; cv.style.height = r.h + "px";
      return { w, h, dpr };
    }

    function chip(x, y, text, col, dpr, fg) {
      const pad = 5 * dpr, hgt = 18 * dpr;
      g.font = "600 " + 12 * dpr + "px " + (getComputedStyle(document.body).fontFamily || "sans-serif");
      const w = g.measureText(text).width + 2 * pad;
      const ty = y - hgt >= 0 ? y - hgt : y;
      g.fillStyle = col; g.fillRect(x, ty, w, hgt);
      g.fillStyle = fg || readableOn(col); g.textBaseline = "middle"; g.fillText(text, x + pad, ty + hgt / 2 + 0.5 * dpr);
    }

    function draw(m, sz) {
      g.clearRect(0, 0, cv.width, cv.height);
      if (!m || !m.w || !m.h) return;
      const sx = sz.w / m.w, sy = sz.h / m.h, u = sz.dpr;
      const masks = new Map((m.masks || []).map((k) => [k.label, k]));
      const none = cssVar("--none"), warn = cssVar("--warn");
      for (const k of m.masks || []) {      // the SAM 3 masks: translucent fill, outline
        const col = colorOf(k.label), [r, gr, b] = hexToRgb(col), fresh = Math.abs(k.age_ms) <= PAIR_FRESH_MS;
        g.beginPath();
        k.poly.forEach((p, i) => (i ? g.lineTo(p[0] * sx, p[1] * sy) : g.moveTo(p[0] * sx, p[1] * sy)));
        g.closePath();
        g.fillStyle = "rgba(" + r + "," + gr + "," + b + "," + (fresh ? 0.32 : 0.16) + ")"; g.fill();
        g.lineWidth = 2.5 * u; g.strokeStyle = col; g.globalAlpha = fresh ? 1 : 0.55; g.setLineDash(fresh ? [] : [4 * u, 3 * u]); g.stroke();
        g.globalAlpha = 1; g.setLineDash([]);
      }
      for (const t of m.tracks || []) {      // tracks: the label; a dashed box where there is no fresh mask
        const [x1, y1, x2, y2] = t.box, x = x1 * sx, y = y1 * sy;
        const col = t.selected ? colorOf(t.label) : none, k = masks.get(t.label);
        if (!(t.selected && t.fresh)) {
          g.lineWidth = (t.selected ? 2.5 : 1.5) * u; g.strokeStyle = col; g.globalAlpha = t.selected ? 1 : 0.8; g.setLineDash([7 * u, 5 * u]);
          g.strokeRect(x, y, (x2 - x1) * sx, (y2 - y1) * sy);
          g.setLineDash([]); g.globalAlpha = 1;
        }
        let text = t.label || "?";
        if (t.selected && k) text += "  mask " + Math.round(Math.abs(k.age_ms)) + " ms old";
        else if (t.selected) text += "  box only";
        chip(x, y, text, col, u);
      }
      for (const b of m.untracked || []) {      // a detection that got no track
        const x = b[0] * sx, y = b[1] * sy;
        g.lineWidth = 2 * u; g.strokeStyle = warn; g.setLineDash([2 * u, 4 * u]);
        g.strokeRect(x, y, (b[2] - b[0]) * sx, (b[3] - b[1]) * sy);
        g.setLineDash([]);
        chip(x, y, "not tracked", warn, u);
      }
    }

    function frame() {
      raf = 0;
      if (!on) return;
      const sz = size();
      const stale = performance.now() - lastRecv > STALE_MS;
      const m = stale ? null : pickOverlay(ring, o.frameT ? o.frameT() : null);
      const key = (m ? m.n : -1) + "|" + sz.w + "x" + sz.h;
      if (key !== drawKey) { drawKey = key; cur = m; draw(m, sz); }
      if (panelDirty) renderPanel();
      raf = requestAnimationFrame(frame);
    }
    const kick = () => { if (on && !raf && !document.hidden) raf = requestAnimationFrame(frame); };
    document.addEventListener("visibilitychange", () => { if (!document.hidden) { drawKey = ""; kick(); } else if (raf) { cancelAnimationFrame(raf); raf = 0; } });

    /* ---- the side panel */
    function bar(name, cut) {
      const d = el("div", "lv-bar"), tr = el("span", "lv-track"), fill = el("i", "lv-fill"), mark = el("u", "lv-cut"), v = el("span", "lv-v", "-");
      tr.append(fill, mark); mark.style.left = "calc(" + (cut * 100) + "% - 1px)";
      d.append(el("span", "", name), tr, v);
      return { d, fill, mark, v };
    }
    function build(key) {
      const root = el("div", "lv-row"), h = el("div", "lv-h"), sw = el("i", "lv-sw"), who = el("b", "lv-who"), rule = el("span", "lv-rule"), st = el("span", "lv-state");
      h.append(sw, who, rule, st);
      const prop = bar("Proposer", 0.5), chk = bar("Person check", 0.8);
      const dec = el("div", "lv-dec"), pipe = el("ol", "lv-pipe");
      root.append(h, prop.d, chk.d, dec, pipe);
      const n = { root, sw, who, rule, st, prop, chk, dec, pipe, sig: "" };
      nodes.set(key, n);
      return n;
    }
    function fillRow(n, r) {
      const who = r.person || "Everyone";
      n.who.textContent = who; n.sw.style.background = r.person ? colorOf(r.person) : cssVar("--none");
      n.rule.textContent = r.name || r.rule; n.rule.title = r.question || r.rule;
      n.st.textContent = STATES[r.state] || r.state; n.st.className = "lv-state " + (STATES[r.state] || "");
      const pr = r.proposer || {}, ck = r.check || {};
      n.prop.fill.style.width = pr.p == null ? "0" : Math.round(pr.p * 100) + "%"; n.prop.fill.classList.toggle("over", pr.p != null && pr.p > 0.5);
      n.prop.v.textContent = fmtP(pr.p);
      const thr = ck.thr != null ? ck.thr : 0.8;
      n.chk.mark.style.left = "calc(" + Math.round(thr * 100) + "% - 1px)"; n.chk.mark.title = "cutoff " + thr;
      n.chk.fill.style.width = ck.p == null ? "0" : Math.round(ck.p * 100) + "%"; n.chk.fill.classList.toggle("over", ck.p != null && ck.p >= thr);
      n.chk.v.textContent = fmtP(ck.p);
      n.dec.textContent = decisionText(r); n.dec.className = "lv-dec" + (r.confirm && r.confirm.result === "vetoed" ? " vetoed" : "");
      const sig = JSON.stringify(r.stages) + r.state;
      if (sig !== n.sig) {
        n.sig = sig; n.pipe.replaceChildren();
        const show = r.state !== "idle" || stageList(r).some((s) => s.ms != null);
        n.pipe.hidden = !show;
        for (const s of stageList(r)) { const li = el("li", s.ms == null ? "off" : ""); li.append(document.createTextNode(s.name), el("b", "", s.k === "frame" ? "" : fmtMs(s.ms))); n.pipe.append(li); }
      }
    }
    function renderPanel() {
      panelDirty = false;
      const sorted = sortRows([...rows.values()]);
      for (const k of [...nodes.keys()]) if (!rows.has(k)) { nodes.get(k).root.remove(); nodes.delete(k); }
      sorted.forEach((r, i) => {
        const n = nodes.get(r.key) || build(r.key);
        fillRow(n, r);
        if (list.children[i] !== n.root) list.insertBefore(n.root, list.children[i] || null);
      });
      let empty = list.querySelector(".lv-empty");
      if (!sorted.length) { if (!empty) { empty = el("div", "lv-empty", "No rules yet. Tell me what to watch for."); list.append(empty); } } else if (empty) empty.remove();
    }

    /* ---- messages from the server */
    function onMessage(m) {
      if (!on || !m) return;
      if (m.type === "overlay") {
        lastRecv = performance.now();
        ring.push(m); if (ring.length > RING) ring.shift();
        kick();
      } else if (m.type === "decision" && m.row) {
        if (m.row.removed) rows.delete(m.row.key); else rows.set(m.row.key, m.row);
        panelDirty = true; kick();
      }
    }
    function setOn(v, silent) {
      v = !!v;
      if (v === on && !silent) return;
      on = v;
      cv.hidden = !on; panel.hidden = !on;
      try { localStorage.setItem(SAVED, on ? "1" : "0"); } catch (e) { /* storage refused */ }
      if (!on) { ring = []; rows = new Map(); nodes.clear(); list.replaceChildren(); drawKey = ""; g.clearRect(0, 0, cv.width, cv.height); if (raf) { cancelAnimationFrame(raf); raf = 0; } }
      else { drawKey = ""; renderPanel(); kick(); }
      if (o.send) o.send({ type: "overlay_sub", on });
      if (o.onToggle) o.onToggle(on);
    }
    /* the phone page: a tap on a person in the picture */
    if (o.onPick) {
      cv.style.pointerEvents = "auto"; cv.style.touchAction = "manipulation";
      cv.addEventListener("click", (e) => {
        if (!cur) return;
        const r = cv.getBoundingClientRect();
        const hit = hitTest(cur, ((e.clientX - r.left) / r.width) * cur.w, ((e.clientY - r.top) / r.height) * cur.h);
        if (hit) o.onPick(hit);
      });
    }
    window.addEventListener("resize", () => { drawKey = ""; kick(); });
    panel.hidden = true;
    return { setOn, onMessage, resub: () => { if (on && o.send) o.send({ type: "overlay_sub", on: true }); }, isOn: () => on, resize: () => { drawKey = ""; kick(); },
      current: () => cur, rows: () => rows };
  }

  const saved = () => { try { return localStorage.getItem(SAVED) === "1"; } catch (e) { return false; } };
  const api = { create, saved, pointInPoly, pickOverlay, hitTest, decisionText, stageList, sortRows, reasonText, fmtMs, fmtP, hexToRgb, readableOn,
    FRAME_TOL_S, STALE_MS, PAIR_FRESH_MS };
  if (typeof module !== "undefined" && module.exports) module.exports = api; else root.LVOverlay = api;
})(typeof window !== "undefined" ? window : globalThis);
