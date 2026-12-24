"use client";
// The team notes app (examples/webapp) in Next.js: the server's API (CSRF token, JSON calls,
// the live list), the signed-in user, toasts and the parts the pages share. The same code a
// React developer writes by hand without a component library (as react/app.jsx).
import { createContext, useContext, useEffect, useState } from "react";
import Link from "next/link";
import { useRouter } from "next/navigation";

let csrf = null;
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
export function useLive(path) {
  const [rows, setRows] = useState(null);
  useEffect(() => {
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
          setRows(raw);
        }
      }
    })().catch(() => {});
    return () => ctl.abort();
  }, [path]);
  return rows;
}
// ---- the signed-in user and toasts, for every page
const Ctx = createContext(null);
export const useApp = () => useContext(Ctx);
export function Shell({ children }) {
  const [user, setUser] = useState(undefined);
  const [toasts, setToasts] = useState([]);
  useEffect(() => { session().then(setUser, () => setUser(null)); }, []);
  useEffect(() => { if (toasts.length) { const k = setTimeout(() => setToasts((l) => l.slice(1)), 5000); return () => clearTimeout(k); } }, [toasts]);
  const toast = (t) => setToasts((l) => [...l, { id: Math.random(), t }]);
  const out = async () => { await post("/api/_signout", {}); setUser(await session()); };
  return (
    <Ctx.Provider value={{ user, setUser, toast }}>
      <div className="app">
        <header>
          <h1>Team notes</h1>
          <nav><Link href="/">Notes</Link> <Link href="/new/">New</Link> <Link href="/admin/">Admin</Link></nav>
          {user && <><span className="who">{user.name}</span><button type="button" onClick={out}>Sign out</button></>}
        </header>
        <main>{children}</main>
        <div role="status" aria-live="polite" className="toasts">{toasts.map((x) => <div key={x.id}>{x.t}</div>)}</div>
      </div>
    </Ctx.Provider>
  );
}
// ---- sign-in
export function Field({ id, label, type = "text", value, onChange, error, autoComplete }) {
  return (
    <div className="field">
      <label htmlFor={id}>{label}</label>
      <input id={id} type={type} value={value} autoComplete={autoComplete} aria-invalid={error ? "true" : undefined} aria-describedby={error ? `${id}-e` : undefined} onChange={(e) => onChange(e.target.value)} />
      <span id={`${id}-e`} className="error">{error ?? ""}</span>
    </div>
  );
}
export function AuthForm({ title, path, fields, submit, onDone }) {
  const [v, setV] = useState({});
  const [errs, setErrs] = useState({});
  const [err, setErr] = useState("");
  const [busy, setBusy] = useState(false);
  const send = async (e) => {
    e.preventDefault();
    setBusy(true);
    setErr("");
    try { const j = await post(path, v); setErrs({}); onDone(j.user); } catch (x) { setErrs(x.fields); setErr(x.message); } finally { setBusy(false); }
  };
  return (
    <form onSubmit={send} aria-busy={busy || undefined} noValidate>
      <h2>{title}</h2>
      {fields.map(([k, label, type, ac]) => <Field key={k} id={`f-${k}`} label={label} type={type} autoComplete={ac} value={v[k] ?? ""} error={errs[k]} onChange={(x) => setV({ ...v, [k]: x })} />)}
      <p role="alert">{err}</p>
      <button type="submit" disabled={busy}>{submit}</button>
    </form>
  );
}
export function Guard({ role, children }) {
  const { user, setUser } = useApp();
  if (user === undefined) return null;
  if (user === null)
    return (
      <>
        <AuthForm title="Sign in" path="/auth/password/signin" submit="Sign in" fields={[["email", "Email", "email", "username"], ["password", "Password", "password", "current-password"]]} onDone={async () => setUser(await session())} />
        <p><Link href="/signup/">Make an account</Link></p>
      </>
    );
  if (role && !user.roles.includes(role)) return <p role="alert">This needs the role "{role}".</p>;
  return children;
}
export function SignUp() {
  const { setUser } = useApp();
  const router = useRouter();
  return <AuthForm title="Make an account" path="/auth/password/signup" submit="Make account" fields={[["name", "Name", "text", "name"], ["email", "Email", "email", "email"], ["password", "Password", "password", "new-password"]]} onDone={async () => { setUser(await session()); router.push("/"); }} />;
}
