/* SecondLook: the old app's service worker, retired (2 Dec 2026). The app is now the new one at /ui/; the old worker served the old
   page from its cache first, so an installed app kept showing it. A phone or browser that still runs the old worker fetches this file
   on its next open (it is served no-store); this worker then deletes every cache of the old shell, sends the open pages to /ui/ and
   unregisters itself. It answers no request: everything goes to the network. */
"use strict";
self.addEventListener("install", () => self.skipWaiting());
self.addEventListener("activate", (e) => {
  e.waitUntil((async () => {
    const keys = await caches.keys();
    await Promise.all(keys.filter((k) => k.startsWith("lv-shell-")).map((k) => caches.delete(k)));
    await self.clients.claim();
    const pages = await self.clients.matchAll({ type: "window", includeUncontrolled: true });
    await Promise.all(pages.map((c) => (c.navigate ? c.navigate(new URL("/ui/", self.location.origin).href).catch(() => null) : null)));
    await self.registration.unregister();
  })());
});
