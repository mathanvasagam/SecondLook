// Hash routes: #/home, #/activity, #/rules, #/settings[/section], #/live/<camera>. Views load on first use (dynamic import), so
// the first view's script stays small. A view module exports mount(root, ctx) -> unmount function.
import { parseRoute } from "./lib/model.js";

const LOADERS = {
  home: () => import("./views/home.js"),
  activity: () => import("./views/activity.js"),
  rules: () => import("./views/rules.js"),
  settings: () => import("./views/settings.js"),
  live: () => import("./views/live.js"),
};

export const TITLES = { home: "Home", activity: "Alerts", rules: "Watch list", settings: "Settings", live: "Live" };

export function startRouter({ root, ctx, onRoute }) {
  let unmount = null, seq = 0, current = "", stopped = false;
  async function show() {
    if (stopped) return;
    const route = parseRoute(location.hash);
    const key = `${route.name}/${route.sub}?${JSON.stringify(route.query)}`;
    if (key === current && unmount) { onRoute(route, false); return; }
    current = key;
    const mine = ++seq;
    if (unmount) { try { unmount(); } catch (e) { /* a view that failed to clean up */ } unmount = null; }
    onRoute(route, true);
    let mod;
    try { mod = await LOADERS[route.name](); } catch (e) { mod = null; }
    if (mine !== seq || stopped) return;
    root.replaceChildren();
    if (!mod) { root.append(ctx.loadError()); return; }
    unmount = mod.mount(root, { ...ctx, route }) || null;
    document.title = `${TITLES[route.name]} - SecondLook`;
    const h = root.querySelector("h1, h2");
    if (h && ctx.focusOnRoute()) { h.setAttribute("tabindex", "-1"); h.focus({ preventScroll: false }); }
  }
  window.addEventListener("hashchange", show);
  if (!location.hash) history.replaceState(null, "", "#/home");
  show();
  return {
    refresh: () => { current = ""; return show(); },
    /** Signed out: the view is unmounted (its timers and requests end) and nothing is shown until resume(). */
    stop: () => {
      stopped = true; seq++; current = "";
      if (unmount) { try { unmount(); } catch (e) { /* a view that failed to clean up */ } unmount = null; }
      root.replaceChildren();
    },
    resume: () => { if (!stopped) return; stopped = false; show(); },
  };
}

export const go = (hash) => { if (location.hash === hash) window.dispatchEvent(new HashChangeEvent("hashchange")); else location.hash = hash; };
