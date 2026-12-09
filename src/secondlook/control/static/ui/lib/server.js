// Which SecondLook server this device uses: the Android app's saved address (LVNative), else this page's address. A move to another Modal
// account (control/move.py) and the Server address field go through `useServer`.
import { h } from "./dom.js";
import { button, field } from "../components/controls.js";

const nat = () => (window.LVNative && typeof window.LVNative.setServer === "function" ? window.LVNative : null);

/** The https origin of `url`, or "" when it is not an https address (a bare host is read as https). */
export function originOf(url) {
  let s = String(url || "").trim();
  if (!s) return "";
  if (!/^[a-z]+:\/\//i.test(s)) s = `https:\/\/${s}`;
  try { const u = new URL(s); return u.protocol === "https:" && !u.username && !u.password ? u.origin : ""; } catch (e) { return ""; }
}

/** The address this device opens now. */
export function currentServer() {
  try { const n = nat(); if (n && typeof n.server === "function") { const s = originOf(n.server()); if (s) return s; } } catch (e) { /* page */ }
  return location.origin;
}

/** Open `url` from now on: the Android app saves it (its next start opens it); a browser or the desktop window goes there. */
export function useServer(url) {
  const n = nat();
  if (n) { try { n.setServer(url); return true; } catch (e) { /* an old app version: go there in this window */ } }
  location.replace(url);
  return true;
}

/** After a sign-in by a one-time code in the address (#pair=CODE), the Android app may have SAVED that address: save the clean one,
 * so later starts never retry a used code. True when the saved address was cleaned (the app reloads). */
export function cleanSavedAddress() {
  const n = nat();
  if (!n || typeof n.server !== "function") return false;
  let saved = "";
  try { saved = String(n.server() || ""); } catch (e) { return false; }
  if (!/#.*pair=|[?&]from=/.test(saved) || originOf(saved) !== location.origin) return false;      // a code, or a hop mark
  try { n.setServer(`${location.origin}/ui/`); return true; } catch (e) { return false; }
}

/** After a move to another Modal account (control/move.py): this signed-in device goes to the new app, signed in, with nothing to
 * type. `deps`: {api, h, button, prefs, root}. -> true when the device was sent there. */
export async function followMove(to, { api, h, button, prefs, root }) {
  if (!to || originOf(to) === location.origin || prefs.get("stayOn", "") === location.origin) return false;
  const line = h("p", { text: `Taking this device to ${new URL(to).host}, signed in. Nothing to type.` });
  root.hidden = false;
  root.replaceChildren(h("section.card.stack", { role: "status" }, h("h1", { text: "SecondLook moved to your new account" }), line,
    h("p.t-small.t-muted", { text: "Your settings come with it." })),
  button({ label: "Stay on this address", variant: "quiet", on: () => { prefs.set("stayOn", location.origin); location.reload(); } }));
  const done = () => { root.hidden = true; root.replaceChildren(); return false; };      // the app shows again, no leftover card
  for (let i = 0; i < 60; i++) {      // up to about 5 minutes: the new app may be updated first (202 "updating")
    try {
      const j = await api.ctl("forward", {});
      if (j.state === "home") return done();      // the other app moved back here: this one is home again
      if (j.state === "ready" && j.open) {
        // signed out HERE first: a later visit to this old address goes straight to the new one (signed in there), never another
        // code and session (a browser or desktop window cannot save the new address the way the Android app does)
        try { await api.ctl("logout", {}); } catch (e) { /* the move still goes on */ }
        useServer(j.open);
        return true;
      }
      line.textContent = "Getting the new app ready for this device (about 2 minutes, only once)...";
    } catch (e) { line.textContent = `${api.explain(e, "Moving")} Trying again...`; }
    await new Promise((r) => setTimeout(r, 5000));
  }
  line.textContent = "The new app did not answer. Use Server address in Settings, or try again later.";
  await new Promise((r) => setTimeout(r, 4000));
  return done();
}

/** "Server address": the SecondLook address this device uses (the Android app saves it; a browser goes there). */
export function serverForm({ note = "" } = {}) {
  const f = field({ label: "Server address", type: "url", value: currentServer(), autocomplete: "url",
    hint: note || "The address of your SecondLook app, for example name--lv-control-serve.us-east.modal.run" });
  const input = f.querySelector("input");
  const msg = h("p.t-small", { role: "status" });
  return h("form.card.stack", { aria: { label: "Server address" }, on: { submit: (ev) => {
    ev.preventDefault();
    const o = originOf(input.value);
    if (!o) { msg.textContent = "That is not an https address."; input.focus(); return; }
    if (o === location.origin) { msg.textContent = "This device already uses that address."; return; }
    msg.textContent = "Opening it...";
    useServer(`${o}/ui/`);
  } } }, f, button({ label: "Use this address", iconName: "check", variant: "secondary", type: "submit", block: true }), msg);
}

/** The sign-in screen's extras: where this address moved to, and the Server address field. A device that is not signed in here
 * goes on to the new address at once (it is signed in there after its move), unless it chose to stay on this one. */
export function signinExtras(box) {
  box.replaceChildren(serverForm());
  fetch("/api/c/moved", { cache: "no-store" }).then((r) => (r.ok ? r.json() : null)).then((j) => {
    const to = j && originOf(j.to);
    if (!to) return;
    let stay = "";
    try { stay = JSON.parse(localStorage.getItem("lv.ui.stayOn") || "\"\""); } catch (e) { stay = ""; }      // = prefs "stayOn"
    const hopped = new URLSearchParams(location.search).get("from") === new URL(to).host;      // came from there: never bounce back
    const go = () => useServer(`${to}/ui/?from=${encodeURIComponent(location.host)}`);
    if (stay !== location.origin && !hopped) {      // signed in there after its move: on in 3 s unless "Stay here"
      const t = setTimeout(go, 3000);
      box.prepend(h("section.card.stack", { role: "status" }, h("h2.t-subheading", { text: "SecondLook moved" }),
        h("p", { text: `Taking you to ${new URL(to).host}...` }),
        button({ label: "Stay here", variant: "quiet", on: () => {
          clearTimeout(t);
          try { localStorage.setItem("lv.ui.stayOn", JSON.stringify(location.origin)); } catch (e) { /* private mode */ }
          location.reload();
        } })));
      return;
    }
    box.prepend(h("section.card.stack", { role: "status" },
      h("h2.t-subheading", { text: "SecondLook moved" }),
      h("p", { text: `This address now leads to ${new URL(to).host}. Sign in there with the same access key, or a code from a signed-in device.` }),
      button({ label: "Go to the new address", iconName: "chevron", variant: "primary", block: true, on: go })));
  }).catch(() => {});
}
