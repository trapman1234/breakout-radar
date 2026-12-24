// Always try the internet first; fall back to the saved copy when offline.
self.addEventListener("fetch", e => {
  if (e.request.method !== "GET" || !e.request.url.startsWith(self.location.origin)) return;
  e.respondWith(fetch(e.request, {cache: "no-cache"}).then(r => {
    if (r.ok) { const copy = r.clone(); e.waitUntil(caches.open("radar").then(c => c.put(e.request, copy))); }
    return r;
  }).catch(() => caches.match(e.request).then(r => r || Response.error())));
});
