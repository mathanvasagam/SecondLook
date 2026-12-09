// #/live/<camera>: the live picture is the live dock's, on screen beside every page. This address (old links, a camera tile of a
// standby camera) shows that camera there and lands on Home; a standby camera (one watched at a time) can be switched to here.
import { h, icon, nextId } from "../lib/dom.js";
import { cameraList } from "../lib/model.js";
import { button } from "../components/controls.js";

/** The camera a route names: a slot of GET cameras, else one of the live state's cameras. */
export function routeCamera(st, camId) {
  const slot = (st.slots || []).find((c) => c.id === camId) || null;
  const cam = slot || cameraList(st.state, st.camNames).find((c) => c.id === camId) || null;
  return { cam, isSlot: !!slot };
}

export function mount(root, ctx) {
  const { cam, isSlot } = routeCamera(ctx.store.get(), ctx.route.sub);
  if (cam && !isSlot && !cam.active) {      // one camera watched at a time: offer to switch
    const titleId = nextId("live");
    root.append(h("a.back-link", { href: "#/home" }, icon("chevron"), h("span", { text: "Home" })),
      h("h1", { id: titleId, text: cam.name }),
      h("div.card.stack.stack--tight", {}, h("p", { text: "This camera is on standby: one camera is watched at a time." }),
        button({ label: "Watch this camera instead", iconName: "camera", variant: "primary", on: () => {
          const ev = ctx.events(); if (ev) ev.send({ type: "use_camera", id: cam.id });
          ctx.actions.showCamera(cam.id); ctx.go("#/home");
        } })));
    return null;
  }
  if (cam) ctx.actions.showCamera(cam.id);
  setTimeout(() => { history.replaceState(null, "", "#/home"); window.dispatchEvent(new HashChangeEvent("hashchange")); }, 0);
  return null;
}
