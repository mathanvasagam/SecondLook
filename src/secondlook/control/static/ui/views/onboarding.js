// Sign-in (the access key, paste and password managers allowed; or a one-time code from a signed-in device, typed or scanned),
// "Add a device" (a QR code of a one-time code, from POST /api/c/pair), the IP camera command, and Home's first-run checklist.
import { h, icon, openModal, nextId } from "../lib/dom.js";
import { button, field, disclosure } from "../components/controls.js";
import { inlineError } from "../components/status.js";
import { pairUntil, signinError } from "../lib/model.js";

const PACKS = [["eldercare", "Caring for someone"], ["home_security", "Home"], ["shop_lab", "Shop or lab"]];
export const CAMERA_PAGE = "/api/c/handoff?to=cam";      // the control service opens the camera page of the running live service

// ---- sign-in
export function signinScreen(root, { ctl, setCsrf, explain, onDone }) {
  const keyField = field({ label: "Access key", type: "password", autocomplete: "current-password", name: "password",
    hint: "The key you were given when SecondLook was set up. Pasting works." });
  const keyInput = keyField.querySelector("input");
  const err = h("div");
  const codeField = field({ label: "Code from another device", name: "code", autocomplete: "one-time-code",
    hint: "On a signed-in device: Settings, Service, Add a device.", attrs: { inputmode: "text", autocapitalize: "characters" } });
  const codeInput = codeField.querySelector("input");
  const busy = (form, on) => { for (const b of form.querySelectorAll("button")) b.disabled = on; };
  const fail = (e, kind) => {      // kind: "key" or "code" (a wrong code answers 401 too: it is not a wrong key)
    err.replaceChildren(inlineError({ text: signinError(e.status, kind) || explain(e, "Signing in"), actionLabel: "" }));
  };
  const keyForm = h("form.stack", { on: { submit: async (ev) => {
    ev.preventDefault();
    if (!keyInput.value.trim()) { keyInput.focus(); return; }
    busy(keyForm, true);
    try { const j = await ctl("login", { key: keyInput.value.trim() }); setCsrf(j.csrf); keyInput.value = ""; onDone(); }
    catch (e) { fail(e, "key"); keyInput.focus(); } finally { busy(keyForm, false); }
  } } }, keyField, button({ label: "Sign in", iconName: "check", variant: "primary", type: "submit", block: true }));
  const claim = async (code) => {
    busy(codeForm, true);
    try { const j = await ctl("pair/claim", { code: code.trim().toUpperCase() }); setCsrf(j.csrf); onDone(); }
    catch (e) { fail(e, "code"); } finally { busy(codeForm, false); }
  };
  const scanBox = h("div.stack.stack--tight", { hidden: true });
  const codeForm = h("form.stack", { on: { submit: (ev) => { ev.preventDefault(); if (codeInput.value.trim()) claim(codeInput.value); } } },
    codeField,
    h("div.cluster", {},
      button({ label: "Join", iconName: "send", variant: "secondary", type: "submit" }),
      typeof window.BarcodeDetector === "function" && button({ label: "Scan the QR code", iconName: "camera", variant: "quiet",
        on: () => scanQr(scanBox, (code) => { codeInput.value = code; claim(code); }, fail) })),
    scanBox);
  const titleId = nextId("signin");
  root.replaceChildren(h("main.page.signin.stack.stack--loose", { id: "main", tabindex: "-1", aria: { labelledby: titleId } },
    h("div.cluster", {}, h("span.appbar__mark", { aria: { hidden: "true" } }, icon("camera")), h("p.t-heading", { text: "SecondLook" })),
    h("h1", { id: titleId, text: "Sign in" }),
    h("p.t-muted", { text: "Watches your cameras and tells you when something you asked about happens." }),
    err,
    h("section.card.stack", { aria: { label: "With the access key" } }, keyForm),
    h("section.card.stack", { aria: { label: "With a code" } }, h("h2.t-subheading", { text: "Or join from a signed-in device" }), codeForm),
    serverBox));
  keyInput.focus();
  // the Server address field, and where this address moved to (loaded on use: not part of the first screen's scripts)
  import("../lib/server.js").then((S) => S.signinExtras(serverBox)).catch(() => {});
}
const serverBox = h("div.stack");


async function scanQr(box, onCode, onFail) {
  let stream = null, timer = 0;
  const video = h("video.qr-video", { playsinline: true, muted: true, aria: { label: "Camera view for the QR code" } });
  const stop = () => { clearInterval(timer); if (stream) stream.getTracks().forEach((t) => t.stop()); box.hidden = true; box.replaceChildren(); };
  box.replaceChildren(video, button({ label: "Stop scanning", iconName: "x", variant: "quiet", on: stop }));
  box.hidden = false;
  try {
    stream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: { ideal: "environment" } }, audio: false });
    video.srcObject = stream;
    await video.play();
    const det = new window.BarcodeDetector({ formats: ["qr_code"] });
    timer = setInterval(async () => {
      try {
        const hit = (await det.detect(video))[0];
        if (!hit) return;
        const m = /pair=([A-Za-z0-9_-]{4,32})/.exec(hit.rawValue) || /^([A-Za-z0-9]{4,16})$/.exec(hit.rawValue.trim());
        stop();
        if (m) onCode(m[1]); else onFail({ status: 400 });
      } catch (e) { /* the next frame */ }
    }, 300);
  } catch (e) { stop(); onFail({ status: 0, message: "camera" }); }
}

// ---- a QR code drawn on a canvas (the control app's encoder, /app/qr.js, sets window.LVQR)
async function drawQr(canvas, text) {
  if (!window.LVQR) { try { await import("/app/qr.js"); } catch (e) { return false; } }
  try { window.LVQR.draw(canvas, text, 6); return true; } catch (e) { return false; }
}

/** "Add a device": a one-time code that signs another phone or computer in (2 minutes). */
export async function pairDialog(ctx, { forCamera = false } = {}) {
  const titleId = nextId("pair");
  const body = h("div.stack", {}, h("p.t-muted", { role: "status", text: "Making a code…" }));
  const dlg = h("dialog.dialog", { aria: { labelledby: titleId } },
    h("h2.dialog__title", { id: titleId, text: forCamera ? "Add another phone as a camera" : "Add a device" }),
    body,
    h("div.dialog__actions", {}, button({ label: "Done", variant: "primary", on: () => dlg.close() })));
  let timer = 0;
  dlg.addEventListener("close", () => { clearInterval(timer); dlg.remove(); }, { once: true });
  openModal(dlg);
  try {
    const j = await ctx.api.ctl("pair", {});
    const code = String(j.code || "");
    const link = `${location.origin}/ui/#pair=${encodeURIComponent(code)}`;
    const canvas = h("canvas.qr", { aria: { label: "QR code to sign the other device in" }, role: "img" });
    const left = h("p.t-small.t-muted", { aria: { live: "off" } });
    const until = pairUntil(j, Date.now());      // the service sends `expires` (epoch s)
    const tick = () => {
      const s = Math.max(0, Math.round((until - Date.now()) / 1000));
      left.textContent = s ? `Works once, for ${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")} more.` : "The code has expired. Close and try again.";
      if (!s) { clearInterval(timer); canvas.hidden = true; }
    };
    body.replaceChildren(
      h("p", { text: forCamera ? "Scan this with the other phone's camera. It opens signed in; then tap Add a camera, This phone."
        : "Scan this with the other device's camera. It opens already signed in." }),
      canvas,
      h("p", {}, h("span", { text: "Or type this code there: " }), h("strong.t-mono.pair-code", { text: code })),
      left);
    if (!(await drawQr(canvas, link))) canvas.hidden = true;
    tick();
    timer = setInterval(tick, 1000);
  } catch (e) {
    body.replaceChildren(inlineError({ text: ctx.api.explain(e, "Adding a device"), actionLabel: "" }));
  }
}

/** How to add an IP (RTSP) camera with lv-bridge. */
export function ipCameraHelp() {
  return disclosure("An IP camera (RTSP)",
    h("p", { text: "Run the camera bridge on a computer in the same network as the camera. It needs no graphics card." }),
    h("pre.code", {}, h("code", { text: "LV_LIVE_KEY=<access key> python scripts/lv_bridge.py \\\n  rtsp://user:pass@192.168.1.20:554/stream1 \\\n  --url <live service address> --name front-door --wake-url " + location.origin })),
    h("p.t-small.t-muted", { text: "With --wake-url the bridge wakes the service when it sees movement after an idle sleep." }));
}

/** Ways to add a camera: this phone, another phone (QR), this computer, an IP camera. */
export function addCameraOptions(ctx, { running = true } = {}) {
  return h("div.stack.stack--tight", {},
    !running && h("p.t-small.t-muted", { text: "A camera connects while watching is on. Start watching first." }),
    h("div.cluster", {},
      button({ label: "Use this device's camera", iconName: "camera", variant: "secondary", on: () => ctx.actions.useThisCamera() }),
      button({ label: "Add another phone", iconName: "plus", variant: "secondary", on: () => pairDialog(ctx, { forCamera: true }) })),
    ipCameraHelp());
}

/** Home's first-run checklist. fr: lib/model.js firstRun(). */
export function firstRunCard(ctx, fr, { running = false, until = "" } = {}) {
  const titleId = nextId("first");
  const step = (done, title, ...body) => h("li.checklist__item", { dataset: { done: String(!!done) } },
    h("span.checklist__mark", { aria: { hidden: "true" } }, icon(done ? "check" : "dot")),
    h("div.stack.stack--tight.grow", {}, h("h3", {}, h("span", { text: title }), done && h("span.visually-hidden", { text: " (done)" })), ...body));
  return h("section.card.checklist.stack", { aria: { labelledby: titleId } },
    h("h2", { id: titleId, text: "Get started" }),
    h("ol.checklist__list", {},
      step(fr.camera, "Add a camera", !fr.camera && addCameraOptions(ctx, { running })),
      step(fr.rule, "Pick what to watch for", !fr.rule && h("div.cluster", {}, PACKS.map(([id, label]) =>
        h("a.btn.btn--secondary", { href: `#/rules?new=1&pack=${id}` }, h("span", { text: label }))))),
      step(fr.recipient, "Choose who gets Urgent alerts", !fr.recipient && h("div.cluster", {},
        h("a.btn.btn--secondary", { href: "#/settings/notifications" }, icon("bell"), h("span", { text: "Set up alerts and send a test" })))),
      step(running, "Choose how long to watch", running ? h("p.t-small.t-muted", { text: until ? `Watching until ${until}.` : "Watching." })
        : h("div.cluster", {}, button({ label: "Start watching", iconName: "play", variant: "primary", on: () => ctx.startDialog() })))));
}
