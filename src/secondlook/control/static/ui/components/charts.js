// Small SVG charts in the app's colours (views.css .chart): horizontal bars (alerts per rule / person) and a line over time.
import { h } from "../lib/dom.js";
import { svg } from "./zones.js";

const clip = (s, n) => (s.length > n ? `${s.slice(0, n - 1)}…` : s);

/** rows: [{label, value}] -> an SVG bar chart, or a note when there is nothing. */
export function barChart(rows, { width = 380, empty = "Nothing in this period." } = {}) {
  if (!rows.length) return h("p.t-small.t-muted", { text: empty });
  const rh = 28, lw = 130, right = 36, top = 2, ht = top + rows.length * rh;
  const max = Math.max(...rows.map((r) => r.value), 1);
  return svg("svg", { class: "chart", viewBox: `0 0 ${width} ${ht}`, role: "img", "aria-label": rows.map((r) => `${r.label}: ${r.value}`).join(", ") },
    svg("line", { class: "chart__axis", x1: lw, x2: lw, y1: 0, y2: ht }),
    rows.map((r, i) => {
      const y = top + i * rh, bw = Math.max(2, ((width - lw - right) * r.value) / max);
      const t = svg("title"); t.textContent = `${r.label}: ${r.value}`;
      const lab = svg("text", { x: lw - 8, y: y + rh / 2 + 4, "text-anchor": "end" }); lab.textContent = clip(String(r.label), 22);
      const val = svg("text", { class: "chart__val", x: lw + bw + 6, y: y + rh / 2 + 4 }); val.textContent = String(r.value);
      return svg("g", {}, t, lab, svg("rect", { class: "chart__bar", x: lw, y: y + 6, width: bw, height: rh - 12, rx: 3 }), val);
    }));
}

const niceMax = (v) => { if (v <= 4) return 4; const p = 10 ** Math.floor(Math.log10(v)), f = v / p; return (f <= 2 ? 2 : f <= 4 ? 4 : f <= 8 ? 8 : 10) * p; };

/** pts: [{x: ms, y}] evenly spaced; daily: day ticks, else hours. */
export function lineChart(pts, { width = 900, height = 220, daily = false, empty = "No alerts in this period." } = {}) {
  if (!pts.length || pts.every((p) => !p.y)) return h("p.t-small.t-muted", { text: empty });
  const l = 32, r = 12, t = 10, b = 26;
  const ymax = niceMax(Math.max(...pts.map((p) => p.y)));
  const x0 = pts[0].x, x1 = pts[pts.length - 1].x || x0 + 1;
  const X = (x) => l + ((x - x0) / Math.max(1, x1 - x0)) * (width - l - r), Y = (y) => t + (1 - y / ymax) * (height - t - b);
  const kids = [];
  for (let i = 0; i <= 4; i++) {
    const v = (ymax * i) / 4;
    kids.push(svg("line", { class: i ? "chart__grid" : "chart__axis", x1: l, x2: width - r, y1: Y(v), y2: Y(v) }));
    const tx = svg("text", { x: l - 6, y: Y(v) + 4, "text-anchor": "end" }); tx.textContent = String(Math.round(v * 10) / 10); kids.push(tx);
  }
  const ticks = 4;
  for (let i = 0; i <= ticks; i++) {
    const x = x0 + ((x1 - x0) * i) / ticks, d = new Date(x);
    const tx = svg("text", { x: X(x), y: height - 6, "text-anchor": i === 0 ? "start" : i === ticks ? "end" : "middle" });
    tx.textContent = daily ? d.toLocaleDateString([], { month: "short", day: "numeric" }) : `${String(d.getHours()).padStart(2, "0")}:00`;
    kids.push(tx);
  }
  const line = pts.map((p, i) => `${i ? "L" : "M"}${X(p.x).toFixed(1)} ${Y(p.y).toFixed(1)}`).join(" ");
  kids.push(svg("path", { class: "chart__area", d: `${line} L${X(x1).toFixed(1)} ${Y(0)} L${X(x0).toFixed(1)} ${Y(0)} Z` }));
  kids.push(svg("path", { class: "chart__line", d: line }));
  return svg("svg", { class: "chart", viewBox: `0 0 ${width} ${height}`, role: "img", "aria-label": "Alerts over time" }, kids);
}

/** The hour or day buckets of the last `days` days ending now, local time. */
export function buckets(nowMs, days, daily) {
  const n = daily ? days : days * 24;
  return Array.from({ length: n }, (_, i) => {      // local calendar steps: a daylight-saving change keeps every day on midnight
    const d = new Date(nowMs);
    if (daily) { d.setHours(0, 0, 0, 0); d.setDate(d.getDate() - (n - 1 - i)); } else { d.setMinutes(0, 0, 0); d.setHours(d.getHours() - (n - 1 - i)); }
    return d.getTime();
  });
}
export function bucketOf(ms, daily) {
  const d = new Date(ms);
  if (daily) d.setHours(0, 0, 0, 0); else d.setMinutes(0, 0, 0);
  return d.getTime();
}
