// The team notes app (examples/webapp) in SvelteKit: the server's API (CSRF token, JSON calls,
// the live list), the signed-in user and toasts, shared by the pages. Written by hand without a
// component library, as react/app.jsx.
let csrf = null;
export const app = $state({ user: undefined, toasts: [] });
export const session = async () => {
  const j = await (await fetch("/api/_session", { headers: { accept: "application/json" } })).json();
  csrf = j.csrf;
  return j.user;
};
export const post = async (path, body) => {
  if (csrf === null) await session();
  const r = await fetch(path, { method: "POST", headers: { "content-type": "application/json", accept: "application/json", "x-csrf-token": csrf ?? "" }, body: JSON.stringify(body) });
  const j = await r.json().catch(() => ({}));
  if (!r.ok) throw Object.assign(new Error(j.error ?? `the server answered ${r.status}`), { fields: j.fields ?? {} });
  return j;
};
export const toast = (t) => {
  const x = { id: Math.random(), t };
  app.toasts.push(x);
  setTimeout(() => { app.toasts = app.toasts.filter((y) => y.id !== x.id); }, 5000);
};
// the live list: rows as the server sends them (all of them, then what changed)
export function live(path, set) {
  const ctl = new AbortController();
  let raw = null;
  const keyOf = (r) => JSON.stringify(r.id);
  (async () => {
    if (csrf === null) await session();
    const r = await fetch(path, { method: "POST", signal: ctl.signal, headers: { "content-type": "application/json", accept: "text/event-stream", "x-csrf-token": csrf ?? "" }, body: "{}" });
    const rd = r.body.getReader(), dec = new TextDecoder();
    let buf = "";
    for (;;) {
      const { value, done } = await rd.read();
      if (done) break;
      buf += dec.decode(value, { stream: true });
      let i;
      while ((i = buf.indexOf("\n\n")) >= 0) {
        const ev = buf.slice(0, i);
        buf = buf.slice(i + 2);
        const data = ev.split("\n").filter((l) => l.startsWith("data:")).map((l) => l.slice(5).trim()).join("\n");
        if (!data) continue;
        const j = JSON.parse(data);
        if (j.t === "all") raw = j.v;
        else if (j.t === "diff") { const old = new Map((raw ?? []).map((x) => [keyOf(x), x])); raw = j.keys.map((k) => (Object.hasOwn(j.put, k) ? j.put[k] : old.get(k))); }
        set(raw);
      }
    }
  })().catch(() => {});
  return () => ctl.abort();
}
